"""
FastAPI Forensics Backend API for AI Deepfake Detection (Images & Text).
Endpoints:
- POST /predict/image: Binary classification for images (Real vs AI/StyleGAN/Diffusion) with Grad-CAM heatmap.
- POST /extract/text: Text of an uploaded PDF or DOCX file.
- POST /predict/text: Binary classification for text (Human vs LLM) with linguistic burstiness analysis.
- GET /health: Liveness + hardware telemetry.
- GET /ready: Readiness (models loaded) for orchestrators / load balancers.
- GET /config: Public client limits (upload size, text length, formats, thresholds) for front-end validation.
- POST /export/onnx: Triggers ONNX export (disabled unless FORENSICS_ENABLE_ONNX_EXPORT=1).

Operational settings (environment variables):
  FORENSICS_API_KEY              require X-API-Key on /predict/*, /extract/* and /export/* when set
  FORENSICS_ALLOWED_ORIGINS      comma-separated CORS origins (default "*")
  FORENSICS_MAX_UPLOAD_MB        image and document upload cap (default 15)
  FORENSICS_MAX_IMAGE_PIXELS     decompression-bomb guard (default 60,000,000)
  FORENSICS_MAX_TEXT_CHARS       text cap (default 30000)
  FORENSICS_RATE_LIMIT_PER_MIN   per-client /predict and /extract limit, 0 disables (default 120)
  FORENSICS_CACHE_SIZE           results kept in the SHA-256 keyed LRU cache, 0 disables (default 64)
  FORENSICS_ENABLE_ONNX_EXPORT   "1" to allow /export/onnx
"""

import os
import io
import re
import sys
import time
import uuid
import base64
import hashlib
import math
import logging
import threading
import collections
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, Dict, Any, List

try:
    import numpy as np
    from PIL import Image, ImageOps
    HAS_PIL_NUMPY = True
except ImportError:
    np = None
    Image = None
    ImageOps = None
    HAS_PIL_NUMPY = False

from pydantic import BaseModel, Field


# Ensure project root is accessible
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_pipeline.preprocess_image import ImageForensicAnalyzer, get_image_transforms, IMAGE_SIZE
from data_pipeline.preprocess_text import TextForensicAnalyzer, get_text_tokenizer
from data_pipeline.text_features import style_features
try:
    from models.text_lm_features import get_extractor
    from models.pretrained_image_detector import get_image_detector
    from models.face_specialist import get_face_specialist
except ImportError:
    get_extractor = lambda: None
    get_image_detector = lambda: None
    get_face_specialist = lambda: None
try:
    from models.image_classifier import EfficientNetB0DeepfakeClassifier
    from models.text_classifier import DebertaV3DeepfakeDetector
    from models.export_onnx import export_image_model_to_onnx, export_text_model_to_onnx
except ImportError:
    EfficientNetB0DeepfakeClassifier = None
    DebertaV3DeepfakeDetector = None
    export_image_model_to_onnx = None
    export_text_model_to_onnx = None


logger = logging.getLogger("ai_forensics_api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, Header, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse

from backend.doc_extract import extract_text


# ---------------------------------------------------------------------------
# Configuration (all overridable through environment variables)
# ---------------------------------------------------------------------------
SERVICE_VERSION = "2.0.0"
MAX_UPLOAD_BYTES = int(os.getenv("FORENSICS_MAX_UPLOAD_MB", "15")) * 1024 * 1024
MAX_IMAGE_PIXELS = int(os.getenv("FORENSICS_MAX_IMAGE_PIXELS", str(60_000_000)))
MAX_TEXT_CHARS = int(os.getenv("FORENSICS_MAX_TEXT_CHARS", "30000"))
RATE_LIMIT_PER_MIN = int(os.getenv("FORENSICS_RATE_LIMIT_PER_MIN", "120"))  # 0 disables
API_KEY = os.getenv("FORENSICS_API_KEY", "")  # empty -> auth disabled (local dev)
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("FORENSICS_ALLOWED_ORIGINS", "*").split(",") if o.strip()] or ["*"]
ENABLE_ONNX_EXPORT = os.getenv("FORENSICS_ENABLE_ONNX_EXPORT", "0") == "1"
CACHE_SIZE = max(0, int(os.getenv("FORENSICS_CACHE_SIZE", "64")))
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "GIF", "TIFF", "PPM"}
DISCLAIMER = "Automated detection is probabilistic and is not proof of origin; corroborate with other evidence."

if HAS_PIL_NUMPY:
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS  # decompression-bomb guard


class ResultCache:
    """Thread-safe LRU of finished analyses keyed by (modality, sha256 of the input).

    Inference is deterministic for identical bytes, so re-uploading or re-analysing the same
    evidence returns the stored result instantly instead of re-running every model.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self._data: "collections.OrderedDict[tuple, Dict[str, Any]]" = collections.OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple) -> Optional[Dict[str, Any]]:
        if self.capacity <= 0:
            return None
        with self._lock:
            item = self._data.get(key)
            if item is None:
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return dict(item)

    def put(self, key: tuple, value: Dict[str, Any]) -> None:
        if self.capacity <= 0:
            return
        with self._lock:
            self._data[key] = dict(value)
            self._data.move_to_end(key)
            while len(self._data) > self.capacity:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        return len(self._data)


result_cache = ResultCache(CACHE_SIZE)


def require_api_key(x_api_key: Optional[str] = Header(default=None)):
    """Optional shared-secret auth. Enabled only when FORENSICS_API_KEY is set."""
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header.")


# Global State Container
class ModelState:
    device = None
    image_model: Optional[Any] = None
    text_model: Optional[Any] = None
    text_tokenizer: Optional[Any] = None
    image_transforms = None
    text_detector: Optional[Any] = None
    lm_extractor: Optional[Any] = None
    pretrained_image: Optional[Any] = None
    face_specialist: Optional[Any] = None
    ready: bool = False
    load_seconds: float = 0.0


state = ModelState()
_init_lock = threading.Lock()
_infer_lock = threading.Lock()  # Grad-CAM hooks and shared torch models are not thread-safe

# Probability band treated as inconclusive instead of forcing a guess.
UNCERTAIN_LOW, UNCERTAIN_HIGH = 0.35, 0.65


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def blend_probs(parts: List[tuple]) -> float:
    """Weighted logit-space average of (prob, weight) pairs."""
    tw = sum(w for _, w in parts)
    z = sum(_logit(p) * w for p, w in parts) / tw
    return 1.0 / (1.0 + math.exp(-z))


# Per-modality AI cut-offs chosen from the holdout sweeps in evaluation/ (false accusations cost more
# than misses): text 0.70 -> FPR 6.7% / TPR 97%; image 0.65 -> FPR 14% / TPR 74%.
AI_CUTOFF = {"text": 0.70, "image": UNCERTAIN_HIGH}


def verdict_for(ai_prob: float, modality: str = "image") -> str:
    if ai_prob >= AI_CUTOFF.get(modality, UNCERTAIN_HIGH):
        return "AI"
    if ai_prob <= UNCERTAIN_LOW:
        return "REAL"
    return "INCONCLUSIVE"


def reliability_for(ai_prob: float, strong_detector: bool, input_too_small: bool) -> str:
    """Coarse trust level: distance from the decision band, strongest model present, input adequacy."""
    margin = abs(ai_prob - 0.5)
    if input_too_small:
        return "low"
    if margin >= 0.35 and strong_detector:
        return "high"
    if margin >= 0.20:
        return "medium"
    return "low"


def _initialize_engine_unlocked():
    """Loads models and selects hardware. Every model failure degrades gracefully to heuristics."""
    t0 = time.perf_counter()
    if not HAS_TORCH:
        logger.warning("PyTorch not installed. Running in heuristic simulation mode.")
        return

    if torch.cuda.is_available():
        state.device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        state.device = torch.device("mps")
    else:
        state.device = torch.device("cpu")

    logger.info(f"Initialized Forensics Engine on device: {state.device}")

    # The generic EfficientNet-B0 / DeBERTa classifiers have no trained serving checkpoints (holdout signal
    # AUC 0.50), so they are not loaded for inference; /export/onnx loads them on demand (_load_export_models).

    state.image_transforms = get_image_transforms(is_train=False)
    state.text_tokenizer = get_text_tokenizer()

    # Learned text detector (GPT-2 surprisal + stylometry, trained on HC3)
    try:
        import joblib
        det_path = PROJECT_ROOT / "checkpoints" / "text_detector.joblib"
        if det_path.exists():
            state.text_detector = joblib.load(det_path)["model"]
            state.lm_extractor = get_extractor()
            logger.info("Loaded learned text detector (GPT-2 surprisal + stylometry)")
    except Exception as e:
        logger.warning(f"Learned text detector unavailable, using heuristics: {e}")

    # Pretrained diffusion/GAN image detector ensemble (general AI images)
    state.pretrained_image = get_image_detector()
    # StyleGAN face specialist (EfficientNet-B0 trained on 140k Real-and-Fake-Faces, see models/face_specialist.py)
    state.face_specialist = get_face_specialist()
    state.load_seconds = round(time.perf_counter() - t0, 2)


def initialize_engine():
    """Idempotent, thread-safe model loader. Safe to call from startup and from request paths."""
    if state.ready:
        return
    with _init_lock:
        if state.ready:
            return
        try:
            _initialize_engine_unlocked()
        finally:
            state.ready = True


@asynccontextmanager
async def lifespan(_app):
    # Warm models at server start so the first user request is not slow.
    await run_in_threadpool(initialize_engine)
    yield


# App Setup
app = FastAPI(
    title="AI Deepfake Forensics API",
    description="Multimodal Forensics Pipeline for Real-Time AI Face, Image, and Text Deepfake Detection",
    version=SERVICE_VERSION,
    lifespan=lifespan,
)

# CORS: credentials are never combined with a wildcard origin (browsers reject it and it is unsafe).
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=ALLOWED_ORIGINS != ["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "X-Process-Time-ms"],
)

_rate_hits: Dict[str, collections.deque] = collections.defaultdict(collections.deque)
_rate_lock = threading.Lock()


def _rate_limited(client: str) -> bool:
    if RATE_LIMIT_PER_MIN <= 0:
        return False
    now = time.monotonic()
    with _rate_lock:
        q = _rate_hits[client]
        while q and now - q[0] > 60.0:
            q.popleft()
        if len(q) >= RATE_LIMIT_PER_MIN:
            return True
        q.append(now)
        if len(_rate_hits) > 10_000:  # bound memory under address churn
            for k in [k for k, v in _rate_hits.items() if not v or now - v[-1] > 60.0]:
                _rate_hits.pop(k, None)
    return False


@app.middleware("http")
async def request_guard(request: Request, call_next):
    """Request id, early upload-size rejection, rate limiting, timing and security headers."""
    rid = request.headers.get("x-request-id", "")[:64] or uuid.uuid4().hex[:16]
    t0 = time.perf_counter()
    client = request.client.host if request.client else "unknown"
    is_predict = request.url.path.startswith(("/predict", "/extract"))

    def reject(status: int, detail: str):
        return JSONResponse({"detail": detail, "request_id": rid}, status_code=status,
                            headers={"X-Request-ID": rid})

    if is_predict:
        if _rate_limited(client):
            return reject(429, "Rate limit exceeded. Retry shortly.")
        try:
            declared = int(request.headers.get("content-length", "0"))
        except ValueError:
            return reject(400, "Invalid Content-Length header.")
        if declared > MAX_UPLOAD_BYTES + 64 * 1024:
            return reject(413, f"Payload too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")

    try:
        response = await call_next(request)
    except Exception:
        logger.exception(f"[{rid}] unhandled error on {request.method} {request.url.path}")
        return reject(500, "Internal server error.")

    elapsed = (time.perf_counter() - t0) * 1000.0
    response.headers["X-Request-ID"] = rid
    response.headers["X-Process-Time-ms"] = f"{elapsed:.1f}"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    if is_predict:
        response.headers["Cache-Control"] = "no-store"
    logger.info(f"[{rid}] {request.method} {request.url.path} -> {response.status_code} in {elapsed:.0f}ms")
    return response


# Pydantic Schemas
class TextAnalysisRequest(BaseModel):
    text: str = Field(..., min_length=5, max_length=MAX_TEXT_CHARS,
                      description="Text snippet to analyze for AI generation")


class TokenSalience(BaseModel):
    word: str
    ai_score: float


class TextAnalysisResponse(BaseModel):
    prediction: str
    verdict: str = "INCONCLUSIVE"  # AI | REAL | INCONCLUSIVE
    reliability: str = "low"  # high | medium | low
    is_ai_generated: bool
    confidence: float
    probabilities: Dict[str, float]
    model_signals: Dict[str, float] = {}
    burstiness: float
    mean_sentence_length: float
    lexical_diversity_ttr: float
    token_salience: List[TokenSalience]
    forensic_summary: str
    warnings: List[str] = []
    sha256: str = ""
    word_count: int = 0
    char_count: int = 0
    sentence_count: int = 0
    detected_hallmarks: List[str] = []
    human_cues: Dict[str, int] = {}
    cached: bool = False
    processing_ms: float = 0.0
    model_version: str = SERVICE_VERSION
    disclaimer: str = DISCLAIMER


class ImageAnalysisResponse(BaseModel):
    prediction: str
    verdict: str = "INCONCLUSIVE"  # AI | REAL | INCONCLUSIVE
    reliability: str = "low"  # high | medium | low
    model_signals: Dict[str, float] = {}
    is_deepfake: bool
    confidence: float
    probabilities: Dict[str, float]
    noise_residual_variance: float
    spectral_energy_ratio: float
    facial_anomalies_detected: List[str]
    face_detected: bool = False
    face_box: Optional[Dict[str, int]] = None  # {x, y, w, h} in original-image pixels
    gradcam_heatmap_base64: Optional[str] = None
    forensic_summary: str
    warnings: List[str] = []
    image_width: int = 0
    image_height: int = 0
    sha256: str = ""
    file_name: Optional[str] = None
    file_size_bytes: int = 0
    image_format: Optional[str] = None
    metadata: Dict[str, Any] = {}
    forensic_details: Dict[str, float] = {}
    cached: bool = False
    processing_ms: float = 0.0
    model_version: str = SERVICE_VERSION
    disclaimer: str = DISCLAIMER


def generate_overlay_heatmap_base64(pil_img: Any, cam_matrix: Any) -> str:
    """Creates a colorized Grad-CAM heatmap overlaid onto the original image as base64 PNG."""
    try:
        cam = np.clip(cam_matrix, 0.0, 1.0)
        # Fast vectorised Jet colormap mapping
        r = np.clip(1.5 - np.abs(cam * 4.0 - 3.0), 0.0, 1.0)
        g = np.clip(1.5 - np.abs(cam * 4.0 - 2.0), 0.0, 1.0)
        b = np.clip(1.5 - np.abs(cam * 4.0 - 1.0), 0.0, 1.0)
        heatmap_arr = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)

        heatmap_img = Image.fromarray(heatmap_arr).resize(pil_img.size, Image.Resampling.BILINEAR)
        blended = Image.blend(pil_img.convert("RGBA"), heatmap_img.convert("RGBA"), alpha=0.45)

        buf = io.BytesIO()
        blended.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception as e:
        logger.warning(f"Grad-CAM overlay blending failed: {e}")
        return ""


HEATMAP_MAX_SIDE = 1024


def generate_masked_heatmap_base64(pil_img: Any, cam_full: Any) -> str:
    """Full-frame overlay: Jet colours blended in only where the CAM is active, so untouched regions keep the
    original pixels. Output keeps the input aspect ratio (longest side capped at HEATMAP_MAX_SIDE)."""
    try:
        img = pil_img.convert("RGB")
        scale = min(1.0, HEATMAP_MAX_SIDE / max(img.size))
        size = (max(1, round(img.size[0] * scale)), max(1, round(img.size[1] * scale)))
        img = img.resize(size, Image.Resampling.BILINEAR) if scale < 1.0 else img
        cam_img = Image.fromarray((np.clip(cam_full, 0, 1) * 255).astype(np.uint8)).resize(size, Image.Resampling.BILINEAR)
        cam = np.asarray(cam_img, dtype=np.float32) / 255.0
        r = np.clip(1.5 - np.abs(cam * 4.0 - 3.0), 0.0, 1.0)
        g = np.clip(1.5 - np.abs(cam * 4.0 - 2.0), 0.0, 1.0)
        b = np.clip(1.5 - np.abs(cam * 4.0 - 1.0), 0.0, 1.0)
        jet = np.stack([r, g, b], axis=-1) * 255.0
        alpha = (0.6 * np.power(cam, 0.7))[..., None]
        out = (np.asarray(img, dtype=np.float32) * (1 - alpha) + jet * alpha).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(out).save(buf, format="PNG", optimize=False)
        return base64.b64encode(buf.getvalue()).decode("utf-8")
    except Exception as e:
        logger.warning(f"Grad-CAM overlay failed: {e}")
        return ""


@app.get("/health")
def health_check():
    """Liveness + system telemetry. Always cheap; never triggers model loading."""
    return {
        "status": "healthy",
        "service": "AI Forensics Multimodal Deepfake Detector",
        "version": SERVICE_VERSION,
        "torch_available": HAS_TORCH,
        "hardware_acceleration": str(state.device) if state.device else "cpu/fallback",
        "pretrained_image_detector_loaded": state.pretrained_image is not None,
        "face_specialist_loaded": state.face_specialist is not None,
        "learned_text_detector_loaded": state.text_detector is not None,
        "models_ready": state.ready,
        "model_load_seconds": state.load_seconds,
        "auth_required": bool(API_KEY),
        "cache_entries": len(result_cache),
        "cache_hits": result_cache.hits,
    }


@app.get("/config")
def client_config():
    """Public limits so clients can validate input before uploading. Contains no secrets."""
    return {
        "version": SERVICE_VERSION,
        "max_upload_bytes": MAX_UPLOAD_BYTES,
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        "max_text_chars": MAX_TEXT_CHARS,
        "min_text_chars": 5,
        "reliable_min_words": 40,
        "reliable_min_image_px": 224,
        "allowed_image_formats": sorted(ALLOWED_IMAGE_FORMATS),
        "rate_limit_per_min": RATE_LIMIT_PER_MIN,
        "auth_required": bool(API_KEY),
        "thresholds": {"uncertain_low": UNCERTAIN_LOW, "ai_cutoff": AI_CUTOFF},
        "cache_enabled": CACHE_SIZE > 0,
    }


@app.get("/ready")
def readiness_check():
    """Readiness probe: 200 only after models finished loading."""
    if not state.ready:
        return JSONResponse({"ready": False}, status_code=503)
    return {"ready": True}


@app.post("/extract/text", dependencies=[Depends(require_api_key)])
async def extract_document_text(file: UploadFile = File(...)):
    """Returns the text of a PDF or DOCX upload so the dashboard can analyse it."""
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty upload.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")
    try:
        text, truncated = await run_in_threadpool(extract_text, file.filename or "", contents, MAX_TEXT_CHARS)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ImportError:
        raise HTTPException(status_code=503, detail="PDF reading requires the pypdf package.")
    return {"text": text, "truncated": truncated}


# ---------------------------------------------------------------------------
# Image pipeline
# ---------------------------------------------------------------------------
def _check_upload_size(contents: bytes) -> None:
    if not contents:
        raise HTTPException(status_code=400, detail="Empty upload.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Image too large (limit {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).")


# EXIF tags worth surfacing to an analyst (base IFD and Exif sub-IFD).
_EXIF_BASE_TAGS = {271: "make", 272: "model", 305: "software", 306: "datetime", 315: "artist",
                   33432: "copyright", 270: "image_description"}
_EXIF_SUB_TAGS = {36867: "datetime_original", 36868: "datetime_digitized", 42036: "lens_model",
                  33434: "exposure_time", 33437: "f_number", 34855: "iso"}
# PNG/WebP text chunks written by generators (A1111 "parameters", ComfyUI "prompt"/"workflow", ...).
_GENERATOR_TEXT_KEYS = {"parameters", "prompt", "workflow", "invokeai_metadata", "sd-metadata", "dream",
                        "generation_data", "comment", "description", "software", "source", "author", "title"}
_GENERATOR_RECORD_KEYS = {"parameters", "prompt", "workflow", "invokeai_metadata", "sd-metadata", "dream",
                          "generation_data"}
_META_VALUE_MAX = 300


def _clean_meta_value(value: Any) -> Optional[str]:
    """Bounded printable string for any metadata value (never raw bytes back to the client)."""
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    try:
        if hasattr(value, "numerator") and hasattr(value, "denominator") and value.denominator:
            value = round(float(value.numerator) / float(value.denominator), 4)
    except Exception:
        pass
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", str(value)).strip()
    if not text:
        return None
    return text[:_META_VALUE_MAX] + ("…" if len(text) > _META_VALUE_MAX else "")


def _extract_metadata(img: Any, contents: bytes) -> Dict[str, Any]:
    """Provenance-relevant metadata: EXIF camera fields, generator text chunks, C2PA presence."""
    meta: Dict[str, Any] = {"exif": {}, "text_chunks": {}, "has_gps": False,
                            "c2pa_manifest_detected": False}
    try:
        exif = img.getexif()
        for tag, name in _EXIF_BASE_TAGS.items():
            v = _clean_meta_value(exif.get(tag))
            if v:
                meta["exif"][name] = v
        try:
            sub = exif.get_ifd(0x8769)
            for tag, name in _EXIF_SUB_TAGS.items():
                v = _clean_meta_value(sub.get(tag))
                if v:
                    meta["exif"][name] = v
        except Exception:
            pass
        try:
            meta["has_gps"] = bool(exif.get_ifd(0x8825))
        except Exception:
            meta["has_gps"] = 0x8825 in exif
    except Exception:
        pass
    try:
        for key, val in (getattr(img, "info", None) or {}).items():
            if isinstance(key, str) and key.lower() in _GENERATOR_TEXT_KEYS and isinstance(val, (str, bytes)):
                v = _clean_meta_value(val)
                if v:
                    meta["text_chunks"][key] = v
            if len(meta["text_chunks"]) >= 8:
                break
    except Exception:
        pass
    # C2PA / Content Credentials manifests live in JUMBF boxes labelled "c2pa".
    head = contents[: 4 * 1024 * 1024]
    meta["c2pa_manifest_detected"] = b"c2pa" in head and (b"jumb" in head or b"jumd" in head)
    return meta


def _decode_image_with_meta(contents: bytes):
    """Validates and decodes an upload. Returns (rgb_image, format, metadata).

    Raises HTTPException with a precise reason on failure.
    """
    _check_upload_size(contents)
    try:
        probe = Image.open(io.BytesIO(contents))
        fmt = (probe.format or "").upper()
        probe.verify()  # structural integrity check
        img = Image.open(io.BytesIO(contents))  # verify() invalidates the handle; reopen
        meta = _extract_metadata(img, contents)
        img = ImageOps.exif_transpose(img)  # honour camera orientation
        img = img.convert("RGB")
    except Image.DecompressionBombError:
        raise HTTPException(status_code=413, detail="Image dimensions exceed the allowed pixel limit.")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid or corrupt image file: {e}")
    if fmt and fmt not in ALLOWED_IMAGE_FORMATS:
        raise HTTPException(status_code=415, detail=f"Unsupported image format: {fmt}.")
    return img, fmt or None, meta


def _decode_image(contents: bytes):
    """Validates and decodes an upload into an RGB image (kept for existing callers)."""
    return _decode_image_with_meta(contents)[0]


def _analyze_image_sync(contents: bytes, pil_img: Any) -> Dict[str, Any]:
    """CPU/GPU-bound image analysis. Runs in a worker thread, serialized by _infer_lock."""
    warnings: List[str] = []
    w, h = pil_img.size

    forensics = ImageForensicAnalyzer.analyze_image_forensics(contents)
    noise_var = forensics["noise_metrics"]["noise_residual_variance"]
    spectral_ratio = forensics["spectral_metrics"]["spectral_ratio"]
    spec_score = forensics["synthetic_spectral_score"]
    anomalies = list(forensics.get("forensic_explanations", []))

    ai_prob = spec_score
    heatmap_b64 = None
    face_box = None
    signals: Dict[str, float] = {"spectral_forensics": round(spec_score, 4)}
    general_prob: Optional[float] = None
    face_prob: Optional[float] = None

    with _infer_lock:
        # General AI-image ensemble (diffusion / GAN art and photos), stacked logistic calibration.
        if state.pretrained_image is not None:
            try:
                detail = state.pretrained_image.predict_detail(pil_img)
                general_prob = float(detail["ensemble"])
                for name, val in detail.items():
                    signals["detector_ensemble" if name == "ensemble" else f"detector_{name}"] = round(val, 4)
                anomalies.append(f"General AI-image ensemble scores {general_prob:.0%} synthetic")
            except Exception as e:
                logger.warning(f"Pretrained image detector failed: {e}")

        # Face specialist: catches GAN faces the general ensemble misses. Deterministic (fixed 10-view TTA),
        # so cached results stay valid.
        if state.face_specialist is not None:
            try:
                fr = state.face_specialist.analyze(pil_img)
                if fr is not None:
                    face_prob = float(fr["prob"])
                    face_box = {k: int(fr["box"][k]) for k in ("x", "y", "w", "h")}
                    signals["face_specialist"] = round(face_prob, 4)
                    anomalies.append(f"Face found ({face_box['w']}x{face_box['h']}px); "
                                     f"synthetic-face model scores {face_prob:.0%}")
                    try:
                        cam_full = state.face_specialist.gradcam_full_frame(pil_img, fr)
                        heatmap_b64 = generate_masked_heatmap_base64(pil_img, cam_full) or None
                    except Exception as cam_err:
                        logger.warning(f"Grad-CAM error: {cam_err}")
                else:
                    anomalies.append("No frontal face found; face-specific check skipped")
            except Exception as e:
                logger.warning(f"Face specialist failed: {e}")

    # Fusion, measured on data/holdout (StyleGAN faces + web AI-vs-real images): the face model is near-silent
    # on non-GAN content (99th percentile on real web photos 0.55), so the max lets it raise the score on GAN
    # faces (faces AUC 0.47 -> 0.98) while web-image AUC stays 0.87. The spectral heuristic (AUC 0.45) only
    # decides when no learned detector is available.
    learned = [p for p in (general_prob, face_prob) if p is not None]
    if learned:
        ai_prob = round(max(learned), 4)

    small = min(w, h) < 128
    if small:
        warnings.append(f"Small image ({w}x{h}): forensic traces are unreliable below 128px.")
        ai_prob = round(0.5 + (ai_prob - 0.5) * 0.6, 4)  # shrink toward uncertainty
    elif min(w, h) < 224:
        warnings.append(f"Low resolution ({w}x{h}): native-resolution crops unavailable, accuracy reduced.")
    if not learned:
        warnings.append("Learned image detectors unavailable; result relies on a weak spectral heuristic.")

    spec = forensics.get("spectral_metrics", {})
    noise = forensics.get("noise_metrics", {})
    periodic = forensics.get("periodic_metrics", {})
    details: Dict[str, float] = {}
    for key, val in (("spectral_ratio", spec.get("spectral_ratio")),
                     ("peak_to_average_ratio", spec.get("peak_to_average_ratio")),
                     ("high_freq_spikes", spec.get("high_freq_spikes")),
                     ("noise_residual_variance", noise.get("noise_residual_variance")),
                     ("flat_region_variance", noise.get("flat_region_variance")),
                     ("texture_disparity_ratio", noise.get("disparity_ratio")),
                     ("lag2_autocorrelation", periodic.get("lag2_autocorr")),
                     ("grid_spike_ratio", periodic.get("grid_spike_ratio")),
                     ("cfa_correlation", forensics.get("cfa_correlation"))):
        try:
            if val is not None and math.isfinite(float(val)):
                details[key] = round(float(val), 4)
        except (TypeError, ValueError):
            pass

    return {
        "ai_prob": float(ai_prob), "signals": signals, "anomalies": anomalies, "heatmap": heatmap_b64,
        "noise_var": noise_var, "spectral_ratio": spectral_ratio, "warnings": warnings,
        "size": (w, h), "small": small, "strong": bool(learned), "face_box": face_box,
        "details": details, "header_meta": forensics.get("metadata_metrics", {}),
    }


@app.post("/predict/image", response_model=ImageAnalysisResponse, dependencies=[Depends(require_api_key)])
async def predict_image(file: UploadFile = File(...)):
    """
    Analyzes an uploaded image (StyleGAN, Diffusion, face swap, or authentic).
    Extracts high-frequency noise residuals, 2D FFT spectral cues, and neural classification logits.
    """
    t0 = time.perf_counter()
    if not HAS_PIL_NUMPY:
        raise HTTPException(status_code=503, detail="Image analysis requires Pillow and NumPy.")

    contents = await file.read()
    _check_upload_size(contents)
    file_name = _clean_meta_value(getattr(file, "filename", None))
    digest = hashlib.sha256(contents).hexdigest()

    hit = result_cache.get(("image", digest))
    if hit is not None:
        hit.update(cached=True, file_name=file_name,
                   processing_ms=round((time.perf_counter() - t0) * 1000.0, 1))
        return ImageAnalysisResponse(**hit)

    await run_in_threadpool(initialize_engine)
    pil_img, img_format, file_meta = await run_in_threadpool(_decode_image_with_meta, contents)
    r = await run_in_threadpool(_analyze_image_sync, contents, pil_img)
    header_meta = r.get("header_meta") or {}
    file_meta["camera_brand"] = header_meta.get("camera_brand")
    file_meta["detected_ai_software"] = header_meta.get("detected_ai_software")
    file_meta["has_exif_marker"] = bool(header_meta.get("has_exif_marker")) or bool(file_meta["exif"])

    ai_prob = r["ai_prob"]
    anomalies = r["anomalies"]
    # Structured generator records (A1111 "parameters", ComfyUI "prompt"/"workflow", ...) are direct
    # provenance. Metadata can be planted, so it never forces an AI verdict on its own, but it must
    # not be contradicted by an AUTHENTIC verdict either: floor the score into the inconclusive band.
    gen_keys = sorted(k for k in file_meta.get("text_chunks", {}) if k.lower() in _GENERATOR_RECORD_KEYS)
    file_meta["generator_record_keys"] = gen_keys
    if gen_keys:
        r["warnings"].append(
            f"Generator metadata found ({', '.join(gen_keys)}): strong provenance evidence of AI generation "
            "that the pixel detectors did not confirm. Metadata can be forged; verify independently.")
        if ai_prob < 0.5:
            ai_prob = 0.5
            r["small"] = True  # forces reliability "low" for conflicting evidence
        anomalies.append(f"Generator metadata record present ({', '.join(gen_keys)})")
    verdict = verdict_for(ai_prob)
    real_prob = round(1.0 - ai_prob, 4)
    is_deepfake = ai_prob >= 0.50
    confidence = round((ai_prob if is_deepfake else real_prob) * 100.0, 2)

    reasons_str = "; ".join(anomalies) if anomalies else "Standard natural visual profile"
    label = {"AI": "SYNTHETIC DEEPFAKE", "REAL": "AUTHENTIC PHOTOGRAPH",
             "INCONCLUSIVE": "INCONCLUSIVE (leans " + ("synthetic" if is_deepfake else "authentic") + ")"}[verdict]
    summary = (
        f"Forensic Assessment: {label}. "
        f"Confidence: {confidence}%. Key findings: {reasons_str}."
    )

    response = ImageAnalysisResponse(
        prediction="Inconclusive" if verdict == "INCONCLUSIVE" else ("AI-Generated / Deepfake" if is_deepfake else "Authentic / Real"),
        verdict=verdict,
        reliability=reliability_for(ai_prob, r["strong"], r["small"]),
        model_signals=r["signals"],
        is_deepfake=is_deepfake,
        confidence=confidence,
        probabilities={"Real": real_prob, "AI_Generated": ai_prob},
        noise_residual_variance=r["noise_var"],
        spectral_energy_ratio=r["spectral_ratio"],
        facial_anomalies_detected=anomalies,
        face_detected=r["face_box"] is not None,
        face_box=r["face_box"],
        gradcam_heatmap_base64=r["heatmap"],
        forensic_summary=summary,
        warnings=r["warnings"],
        image_width=r["size"][0],
        image_height=r["size"][1],
        sha256=digest,
        file_name=file_name,
        file_size_bytes=len(contents),
        image_format=img_format,
        metadata=file_meta,
        forensic_details=r["details"],
        processing_ms=round((time.perf_counter() - t0) * 1000.0, 1),
    )
    result_cache.put(("image", digest), response.model_dump())
    return response


# ---------------------------------------------------------------------------
# Text pipeline
# ---------------------------------------------------------------------------
HALLMARK_SET = {
    "moreover", "furthermore", "additionally", "consequently", "ultimately", "overall",
    "testament", "tapestry", "delve", "multifaceted", "underscores", "intertwined",
    "beacon", "pivotal", "paramount", "vital", "crucial", "essential", "revolutionize",
    "transformative", "seamlessly", "foster", "fostering", "complexities", "serves",
    "fundamental", "sustaining", "optimizes", "ingenuity", "profound", "navigating"
}
HUMAN_MARKERS = {
    "i", "me", "my", "myself", "we", "our", "us", "don't", "can't", "didn't",
    "it's", "i'm", "we're", "they're", "wasn't", "wouldn't", "couldn't", "lol",
    "honestly", "actually", "hey", "yep", "kinda"
}


def _analyze_text_sync(text: str) -> Dict[str, Any]:
    """CPU/GPU-bound text analysis. Runs in a worker thread, serialized by _infer_lock."""
    linguistic = TextForensicAnalyzer.analyze(text)
    heuristic_prob = linguistic["calibrated_ai_prob"]
    reasons = list(linguistic.get("forensic_reasons", []))
    warnings: List[str] = []
    signals: Dict[str, float] = {"linguistic_heuristics": round(heuristic_prob, 4)}
    ai_prob = heuristic_prob
    lm_words = None
    strong = False

    # Learned detector: GPT-2 surprisal + stylometry (trained on HC3, locally produced checkpoint)
    if state.text_detector is not None and state.lm_extractor is not None:
        with _infer_lock:
            try:
                feats = np.concatenate([state.lm_extractor.features(text), style_features(text)])
                learned = float(state.text_detector.predict_proba(feats.reshape(1, -1))[0, 1])
                ai_prob = blend_probs([(learned, 0.8), (heuristic_prob, 0.2)])
                signals["lm_surprisal_detector"] = round(learned, 4)
                reasons.insert(0, f"Language-model predictability model scores {learned:.0%} AI")
                lm_words = state.lm_extractor.word_predictability(text)
                strong = True
            except Exception as e:
                logger.warning(f"Learned text detector failed, using heuristics: {e}")
    if not strong:
        warnings.append("Learned language-model detector unavailable; using linguistic heuristics only.")
    ai_prob = round(ai_prob, 4)

    n_words = len(text.split())
    short = n_words < 40
    if short:
        reasons.append(f"Short input ({n_words} words): detection is unreliable below ~40 words")
        warnings.append(f"Input has only {n_words} words; results below ~40 words are unreliable.")
        ai_prob = round(0.5 + (ai_prob - 0.5) * 0.6, 4)  # shrink toward uncertainty

    return {
        "linguistic": linguistic, "ai_prob": ai_prob, "reasons": reasons, "lm_words": lm_words,
        "signals": signals, "warnings": warnings, "short": short, "strong": strong,
    }


def _token_salience(text: str, lm_words, is_ai: bool) -> List[TokenSalience]:
    tokens_info: List[TokenSalience] = []
    if lm_words is not None:
        # Real per-word LM predictability, nudged by known AI/human lexical markers
        for w in lm_words:
            clean_w = w["word"].lower().strip(",.!?;:\"'()[]")
            s = w["ai_score"]
            if clean_w in HALLMARK_SET:
                s = max(s, 0.92)
            elif clean_w in HUMAN_MARKERS:
                s = min(s, 0.05)
            tokens_info.append(TokenSalience(word=w["word"], ai_score=round(s, 2)))
    else:
        for word in text.split()[:150]:
            clean_w = word.lower().strip(",.!?;:\"'()[]")
            if clean_w in HALLMARK_SET:
                score = 0.92
            elif clean_w in HUMAN_MARKERS:
                score = 0.05
            elif is_ai:
                score = 0.72 if len(clean_w) > 6 else 0.48
            else:
                score = 0.12
            tokens_info.append(TokenSalience(word=word, ai_score=round(score, 2)))
    return tokens_info


@app.post("/predict/text", response_model=TextAnalysisResponse, dependencies=[Depends(require_api_key)])
async def predict_text(request: TextAnalysisRequest):
    """
    Analyzes input text to determine whether it was generated by an LLM or written by a human.
    Extracts burstiness, contractions, personal perspective, and token salience.
    """
    t0 = time.perf_counter()
    text = request.text.strip()
    if len(text) == 0:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    if len(text) > MAX_TEXT_CHARS:
        raise HTTPException(status_code=413, detail=f"Text too long (limit {MAX_TEXT_CHARS} characters).")

    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    hit = result_cache.get(("text", digest))
    if hit is not None:
        hit.update(cached=True, processing_ms=round((time.perf_counter() - t0) * 1000.0, 1))
        return TextAnalysisResponse(**hit)

    await run_in_threadpool(initialize_engine)
    r = await run_in_threadpool(_analyze_text_sync, text)
    linguistic = r["linguistic"]
    ai_prob = r["ai_prob"]
    reasons = r["reasons"]

    verdict = verdict_for(ai_prob, "text")
    is_ai = ai_prob >= 0.50
    real_prob = round(1.0 - ai_prob, 4)
    confidence = round((ai_prob if is_ai else real_prob) * 100.0, 2)

    reasons_str = "; ".join(reasons) if reasons else "Consistent with natural human writing"
    label = {"AI": "LLM GENERATED (SYNTHETIC)", "REAL": "ORGANIC HUMAN AUTHORSHIP",
             "INCONCLUSIVE": "INCONCLUSIVE (leans " + ("AI" if is_ai else "human") + ")"}[verdict]
    summary = (
        f"Linguistic Forensics: {label}. "
        f"Confidence: {confidence}%. Key indicators: {reasons_str}."
    )

    human_cues = linguistic.get("human_cues") or {}
    response = TextAnalysisResponse(
        prediction="Inconclusive" if verdict == "INCONCLUSIVE" else ("AI-Generated" if is_ai else "Human-Written"),
        verdict=verdict,
        reliability=reliability_for(ai_prob, r["strong"], r["short"]),
        is_ai_generated=is_ai,
        confidence=confidence,
        probabilities={"Human": real_prob, "AI_Generated": ai_prob},
        model_signals=r["signals"],
        burstiness=linguistic["sentence_stats"]["burstiness"],
        mean_sentence_length=linguistic["sentence_stats"]["mean_sentence_len"],
        lexical_diversity_ttr=linguistic["lexical_stats"]["ttr"],
        token_salience=_token_salience(text, r["lm_words"], is_ai),
        forensic_summary=summary,
        warnings=r["warnings"],
        sha256=digest,
        word_count=len(text.split()),
        char_count=len(text),
        sentence_count=int(linguistic["sentence_stats"].get("count", 0) or 0),
        detected_hallmarks=[str(h) for h in (linguistic.get("ai_cues") or {}).get("detected_hallmarks", [])],
        human_cues={k: int(v) for k, v in human_cues.items() if isinstance(v, (int, float))},
        processing_ms=round((time.perf_counter() - t0) * 1000.0, 1),
    )
    result_cache.put(("text", digest), response.model_dump())
    return response


@app.get("/benchmarks")
def get_benchmarks():
    """Returns curated human and AI ground-truth benchmark pairs."""
    import json
    benchmark_dir = PROJECT_ROOT / "data" / "curated_benchmark"
    human_file = benchmark_dir / "human_texts.json"
    ai_file = benchmark_dir / "ai_texts.json"

    human_samples = json.loads(human_file.read_text(encoding="utf-8")) if human_file.exists() else []
    ai_samples = json.loads(ai_file.read_text(encoding="utf-8")) if ai_file.exists() else []

    return {
        "human_samples": human_samples,
        "ai_samples": ai_samples,
        "total_human": len(human_samples),
        "total_ai": len(ai_samples)
    }


def _load_export_models():
    """Loads exportable PyTorch classifiers on demand; they are not part of the serving path."""
    if not HAS_TORCH:
        return
    with _init_lock:
        if state.image_model is None and EfficientNetB0DeepfakeClassifier is not None:
            try:
                fs = state.face_specialist
                state.image_model = fs.model if fs is not None else EfficientNetB0DeepfakeClassifier(pretrained=False).eval()
            except Exception as e:
                logger.warning(f"Image export model unavailable: {e}")
        if state.text_model is None and DebertaV3DeepfakeDetector is not None:
            try:
                state.text_model = DebertaV3DeepfakeDetector(num_classes=2).eval()
            except Exception as e:
                logger.warning(f"Text export model unavailable: {e}")


@app.post("/export/onnx", dependencies=[Depends(require_api_key)])
def export_onnx_models():
    """Triggers export of current PyTorch models to ONNX. Disabled unless explicitly enabled."""
    if not ENABLE_ONNX_EXPORT:
        raise HTTPException(status_code=403, detail="ONNX export disabled. Set FORENSICS_ENABLE_ONNX_EXPORT=1.")
    initialize_engine()
    _load_export_models()
    exported = {}
    if state.image_model is not None and export_image_model_to_onnx:
        exported["image_onnx"] = export_image_model_to_onnx(state.image_model)
    if state.text_model is not None and export_text_model_to_onnx:
        exported["text_onnx"] = export_text_model_to_onnx(state.text_model)
    return {"status": "success", "exported_models": exported}


# Mount Frontend static files and HTML root
FRONTEND_DIR = PROJECT_ROOT / "frontend"
if FRONTEND_DIR.exists():
    @app.get("/", response_class=HTMLResponse)
    def serve_dashboard():
        index_file = FRONTEND_DIR / "index.html"
        if index_file.exists():
            return index_file.read_text(encoding="utf-8")
        return "<h1>AI Forensics Dashboard Backend Active. Access /docs for API.</h1>"

    @app.get("/download")
    @app.get("/download/zip")
    def download_project_zip():
        zip_file = PROJECT_ROOT / "ai-forensics-dashboard.zip"
        if zip_file.exists():
            return FileResponse(path=str(zip_file), filename="ai-forensics-dashboard.zip",
                                media_type="application/zip")
        raise HTTPException(status_code=404, detail="Archive not found")

    if (FRONTEND_DIR / "static").exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR / "static")), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=False)
