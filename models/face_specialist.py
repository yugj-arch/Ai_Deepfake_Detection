"""
Face specialist: detects GAN-synthesised faces (StyleGAN family) that the general AI-image ensemble misses.

Pipeline
  1. OpenCV Haar cascades find the largest frontal face (strict default cascade first, lenient alt2 as fallback).
  2. The face is re-framed the way the training data (FFHQ / 140k Real-and-Fake-Faces, 256x256) frames it:
     on that data the Haar box is ~0.68 of the frame width and the face centre sits ~5% below the frame centre.
  3. The crop is resized to 256 and scored by the EfficientNet-B0 trained in training/train_face_detector.py,
     using five 224 crops (centre + corners) and their horizontal flips; logits are averaged and passed through
     the Platt calibration stored in the checkpoint.

Returns None when no face is found, so callers can tell "no face" apart from "real face".
Checkpoint: checkpoints/face_detector.pt  {state_dict, platt:{a,b}, val_auc}
"""

import logging
import math
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)

CKPT_PATH = Path(__file__).resolve().parent.parent / "checkpoints" / "face_detector.pt"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
# Per cascade: (file, scaleFactor, minNeighbors, box width / frame width, face-centre offset below frame centre).
# Ratios are medians measured on the FFHQ-style holdout so a detected face is re-framed like the training data.
CASCADES = (
    ("haarcascade_frontalface_default.xml", 1.1, 6, 0.676, 0.049),
    ("haarcascade_frontalface_alt2.xml", 1.05, 3, 0.648, 0.041),
)
MIN_FACE_PX = 48  # below this the face carries too little texture to judge


class FaceSpecialist:
    def __init__(self, device: Optional[str] = None):
        import cv2
        import torch
        from models.image_classifier import EfficientNetB0DeepfakeClassifier

        self.cv2, self.torch = cv2, torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
        model = EfficientNetB0DeepfakeClassifier(pretrained=False, num_classes=2)
        model.load_state_dict(ckpt["state_dict"])
        self.model = model.to(self.device).eval()
        self.platt_a = float(ckpt["platt"]["a"])
        self.platt_b = float(ckpt["platt"]["b"])
        self.val_auc = float(ckpt.get("val_auc", 0.0))
        self.cascades = []
        for fname, sf, mn, ratio, off in CASCADES:
            c = cv2.CascadeClassifier(cv2.data.haarcascades + fname)
            if c.empty():
                raise RuntimeError(f"Haar face cascade {fname} failed to load")
            self.cascades.append((c, sf, mn, ratio, off))
        logger.info("Loaded face specialist (val AUC %.4f) on %s", self.val_auc, self.device)

    # ------------------------------------------------------------------ detection
    def find_face(self, pil_img) -> Optional[Dict[str, int]]:
        """Largest frontal face as {x, y, w, h, ratio, offset} in original pixel coordinates, or None."""
        cv2 = self.cv2
        rgb = np.asarray(pil_img.convert("RGB"))
        h0, w0 = rgb.shape[:2]
        scale = min(1.0, 1024.0 / max(h0, w0))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if scale < 1.0:
            gray = cv2.resize(gray, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)
        min_side = max(int(MIN_FACE_PX * scale), 24)
        for cascade, sf, mn, ratio, off in self.cascades:
            faces = cascade.detectMultiScale(gray, scaleFactor=sf, minNeighbors=mn, minSize=(min_side, min_side))
            if len(faces) == 0:
                continue
            x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
            x, y, w, h = (int(round(v / scale)) for v in (x, y, w, h))
            if min(w, h) >= MIN_FACE_PX:
                return {"x": x, "y": y, "w": w, "h": h, "ratio": ratio, "offset": off}
        return None

    @staticmethod
    def frame_square(box: Dict[str, Any]):
        """(left, top, side) of the training-style square frame around a face, in original pixels."""
        side = box["w"] / box["ratio"]
        cx = box["x"] + box["w"] / 2.0
        cy = box["y"] + box["h"] / 2.0 - box["offset"] * side
        return int(round(cx - side / 2)), int(round(cy - side / 2)), int(round(side))

    def frame_face(self, pil_img, box: Dict[str, Any]):
        """Square crop framed like the training data, padded with edge pixels if it leaves the image."""
        from PIL import Image

        left, top, side = self.frame_square(box)
        right, bottom = left + side, top + side
        W, H = pil_img.size
        pad = max(0, -left, -top, right - W, bottom - H)
        img = pil_img.convert("RGB")
        if pad:
            arr = np.pad(np.asarray(img), ((pad, pad), (pad, pad), (0, 0)), mode="edge")
            img = Image.fromarray(arr)
            left, top, right, bottom = left + pad, top + pad, right + pad, bottom + pad
        return img.crop((left, top, right, bottom))

    # ------------------------------------------------------------------ scoring
    def _tensor(self, crops):
        arr = np.stack([(np.asarray(c, dtype=np.float32) / 255.0 - MEAN) / STD for c in crops])
        # .contiguous(): an NHWC-strided view sends cuDNN down a slow layout path (~3s per call measured).
        return self.torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2))).to(self.device)

    def score_crop(self, face256) -> float:
        """Calibrated P(synthetic face) for an already framed 256x256 face image."""
        torch = self.torch
        views = []
        for img in (face256, face256.transpose(0)):  # 0 == FLIP_LEFT_RIGHT
            for (l, t) in ((16, 16), (0, 0), (32, 0), (0, 32), (32, 32)):
                views.append(img.crop((l, t, l + 224, t + 224)))
        with torch.no_grad():
            logits = self.model(self._tensor(views)).float()
        z = float((logits[:, 1] - logits[:, 0]).mean())
        return 1.0 / (1.0 + math.exp(-(self.platt_a * z + self.platt_b)))

    def analyze(self, pil_img) -> Optional[Dict[str, Any]]:
        """{'prob', 'box', 'frame', 'face_crop'} for the largest face, or None when no usable face is present.
        'frame' is (left, top, side) of the scored square in original pixels (may extend past the image)."""
        from PIL import Image

        box = self.find_face(pil_img)
        if box is None:
            return None
        crop = self.frame_face(pil_img, box)
        face256 = crop.resize((256, 256), Image.Resampling.BICUBIC)
        return {"prob": self.score_crop(face256), "box": box, "frame": self.frame_square(box), "face_crop": face256}

    def gradcam(self, face256):
        """Grad-CAM (0..1, 224x224) on the centre crop, explaining the 'synthetic' class."""
        x = self._tensor([face256.crop((16, 16, 240, 240))])
        return self.model.generate_gradcam(x, target_class=1)

    def gradcam_full_frame(self, pil_img, result: Dict[str, Any]):
        """Grad-CAM pasted back into a zero map the size of the original image (H x W, 0..1), so it stays
        aligned with the full frame. The CAM covers the centre 224/256 of the scored square."""
        from PIL import Image

        cam = self.gradcam(result["face_crop"])
        W, H = pil_img.size
        left, top, side = result["frame"]
        c_left = left + side * 16.0 / 256.0
        c_top = top + side * 16.0 / 256.0
        c_side = max(1, int(round(side * 224.0 / 256.0)))
        cam_img = Image.fromarray((np.clip(cam, 0, 1) * 255).astype(np.uint8)).resize(
            (c_side, c_side), Image.Resampling.BILINEAR)
        full = Image.new("L", (W, H), 0)
        full.paste(cam_img, (int(round(c_left)), int(round(c_top))))  # PIL clips out-of-bounds parts
        return np.asarray(full, dtype=np.float32) / 255.0


_specialist: Optional[FaceSpecialist] = None
_failed = False


def get_face_specialist() -> Optional[FaceSpecialist]:
    global _specialist, _failed
    if _specialist is None and not _failed:
        try:
            if not CKPT_PATH.exists():
                raise FileNotFoundError(CKPT_PATH)
            _specialist = FaceSpecialist()
        except Exception as e:
            _failed = True
            logger.warning(f"Face specialist unavailable: {e}")
    return _specialist
