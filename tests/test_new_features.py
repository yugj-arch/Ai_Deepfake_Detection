"""
Tests for the re-upload / provenance features: /config, SHA-256 hashing, metadata extraction,
forensic detail metrics, text statistics and the SHA-256 keyed result cache.
Run: python -m pytest tests/test_new_features.py -q
"""

import hashlib
import io
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

import backend.main as bm

HUMAN_TEXT = (
    "Honestly, I wasn't expecting much from the new coffee place on 4th street, but wow! "
    "The barista recommended an oat cortado with cardamom, and it was so good. My friend ordered "
    "the cold brew and thought it was a bit sour, but she's always super picky about her roast."
)


@pytest.fixture(scope="module")
def client():
    with TestClient(bm.app) as c:
        yield c


@pytest.fixture(autouse=True)
def fresh_cache():
    bm.result_cache.clear()
    bm._rate_hits.clear()
    yield
    bm.result_cache.clear()
    bm._rate_hits.clear()


def _png(size=(256, 256), color=(90, 120, 150), text_chunks=None) -> bytes:
    buf = io.BytesIO()
    info = None
    if text_chunks:
        info = PngImagePlugin.PngInfo()
        for k, v in text_chunks.items():
            info.add_text(k, v)
    Image.new("RGB", size, color).save(buf, format="PNG", pnginfo=info)
    return buf.getvalue()


def _jpeg_with_exif() -> bytes:
    img = Image.new("RGB", (300, 240), (30, 60, 90))
    exif = Image.Exif()
    exif[271] = "Canon"
    exif[272] = "EOS R5"
    exif[305] = "Firmware 1.8"
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes(), quality=90)
    return buf.getvalue()


# ---------------------------------------------------------------- /config
def test_config_exposes_limits_without_secrets(client, monkeypatch):
    monkeypatch.setattr(bm, "API_KEY", "super-secret")
    d = client.get("/config").json()
    assert d["max_upload_bytes"] == bm.MAX_UPLOAD_BYTES
    assert d["max_text_chars"] == bm.MAX_TEXT_CHARS
    assert "PNG" in d["allowed_image_formats"] and "JPEG" in d["allowed_image_formats"]
    assert d["auth_required"] is True
    assert "super-secret" not in client.get("/config").text
    assert d["thresholds"]["ai_cutoff"]["text"] == bm.AI_CUTOFF["text"]


def test_config_is_open_when_auth_enabled(client, monkeypatch):
    monkeypatch.setattr(bm, "API_KEY", "k")
    assert client.get("/config").status_code == 200


# ---------------------------------------------------------------- image provenance
def test_image_returns_hash_size_format_and_name(client):
    raw = _png()
    d = client.post("/predict/image", files={"file": ("evidence one.png", raw, "image/png")}).json()
    assert d["sha256"] == hashlib.sha256(raw).hexdigest()
    assert d["file_size_bytes"] == len(raw)
    assert d["image_format"] == "PNG"
    assert d["file_name"] == "evidence one.png"
    assert d["cached"] is False


def test_image_forensic_details_are_finite_numbers(client):
    d = client.post("/predict/image", files={"file": ("a.png", _png(), "image/png")}).json()
    det = d["forensic_details"]
    for key in ("spectral_ratio", "peak_to_average_ratio", "noise_residual_variance",
                "cfa_correlation", "lag2_autocorrelation", "grid_spike_ratio"):
        assert key in det, key
        assert isinstance(det[key], (int, float))


def test_exif_camera_fields_extracted(client):
    d = client.post("/predict/image", files={"file": ("cam.jpg", _jpeg_with_exif(), "image/jpeg")}).json()
    exif = d["metadata"]["exif"]
    assert exif.get("make") == "Canon"
    assert exif.get("model") == "EOS R5"
    assert d["metadata"]["has_exif_marker"] is True
    assert d["image_format"] == "JPEG"


def test_generator_png_text_chunk_extracted(client):
    raw = _png(text_chunks={"parameters": "a portrait, Steps: 30, Sampler: Euler a, Seed: 42",
                            "irrelevant_key": "ignored"})
    meta = client.post("/predict/image", files={"file": ("gen.png", raw, "image/png")}).json()["metadata"]
    assert "parameters" in meta["text_chunks"]
    assert "irrelevant_key" not in meta["text_chunks"]


def test_generator_record_prevents_authentic_verdict(client):
    raw = _png(color=(120, 90, 60), text_chunks={"parameters": "portrait, Steps: 30, Sampler: Euler a"})
    d = client.post("/predict/image", files={"file": ("gen.png", raw, "image/png")}).json()
    assert d["verdict"] != "REAL"
    assert d["probabilities"]["AI_Generated"] >= 0.5
    assert d["metadata"]["generator_record_keys"] == ["parameters"]
    assert any("Generator metadata" in w for w in d["warnings"])


def test_plain_comment_chunk_is_not_a_generator_record(client):
    raw = _png(color=(121, 91, 61), text_chunks={"comment": "holiday photo"})
    d = client.post("/predict/image", files={"file": ("c.png", raw, "image/png")}).json()
    assert d["metadata"]["generator_record_keys"] == []
    assert not any("Generator metadata" in w for w in d["warnings"])


def test_metadata_values_are_bounded_and_sanitised(client):
    raw = _png(text_chunks={"comment": "x\x01\x02" + "A" * 5000})
    v = client.post("/predict/image", files={"file": ("c.png", raw, "image/png")}).json()["metadata"]["text_chunks"]["comment"]
    assert "\x01" not in v and len(v) <= bm._META_VALUE_MAX + 1


def test_c2pa_flag_false_for_plain_image(client):
    meta = client.post("/predict/image", files={"file": ("p.png", _png(), "image/png")}).json()["metadata"]
    assert meta["c2pa_manifest_detected"] is False


# ---------------------------------------------------------------- re-upload cache
def test_reupload_same_image_hits_cache_with_identical_result(client):
    raw = _png(color=(10, 200, 30))
    first = client.post("/predict/image", files={"file": ("first.png", raw, "image/png")}).json()
    second = client.post("/predict/image", files={"file": ("renamed.png", raw, "image/png")}).json()
    assert first["cached"] is False and second["cached"] is True
    assert second["file_name"] == "renamed.png"  # name follows the new upload, not the cached one
    for key in ("sha256", "verdict", "confidence", "probabilities", "forensic_details", "metadata"):
        assert first[key] == second[key], key


def test_different_image_is_not_served_from_cache(client):
    a = client.post("/predict/image", files={"file": ("a.png", _png(color=(1, 2, 3)), "image/png")}).json()
    b = client.post("/predict/image", files={"file": ("b.png", _png(color=(200, 100, 50)), "image/png")}).json()
    assert a["sha256"] != b["sha256"] and b["cached"] is False


def test_cache_disabled_when_capacity_zero(client, monkeypatch):
    monkeypatch.setattr(bm, "result_cache", bm.ResultCache(0))
    raw = _png(color=(7, 7, 7))
    client.post("/predict/image", files={"file": ("a.png", raw, "image/png")})
    assert client.post("/predict/image", files={"file": ("a.png", raw, "image/png")}).json()["cached"] is False


def test_cache_does_not_bypass_validation(client):
    assert client.post("/predict/image", files={"file": ("a.png", b"", "image/png")}).status_code == 400
    assert client.post("/predict/image", files={"file": ("a.png", b"junk", "image/png")}).status_code == 400


def test_cache_does_not_bypass_auth(client, monkeypatch):
    raw = _png(color=(44, 44, 44))
    assert client.post("/predict/image", files={"file": ("a.png", raw, "image/png")}).status_code == 200
    monkeypatch.setattr(bm, "API_KEY", "secret")
    assert client.post("/predict/image", files={"file": ("a.png", raw, "image/png")}).status_code == 401


def test_cache_does_not_bypass_rate_limit(client, monkeypatch):
    monkeypatch.setattr(bm, "RATE_LIMIT_PER_MIN", 1)
    assert client.post("/predict/text", json={"text": HUMAN_TEXT}).status_code == 200
    assert client.post("/predict/text", json={"text": HUMAN_TEXT}).status_code == 429


def test_lru_evicts_oldest():
    c = bm.ResultCache(2)
    c.put(("t", "a"), {"v": 1})
    c.put(("t", "b"), {"v": 2})
    assert c.get(("t", "a")) == {"v": 1}  # touch a -> b is now oldest
    c.put(("t", "c"), {"v": 3})
    assert c.get(("t", "b")) is None
    assert c.get(("t", "a")) == {"v": 1} and c.get(("t", "c")) == {"v": 3}


def test_cache_returns_copies():
    c = bm.ResultCache(4)
    c.put(("t", "a"), {"v": 1})
    got = c.get(("t", "a"))
    got["v"] = 99
    assert c.get(("t", "a")) == {"v": 1}


# ---------------------------------------------------------------- text statistics
def test_text_stats_fields(client):
    d = client.post("/predict/text", json={"text": HUMAN_TEXT}).json()
    assert d["sha256"] == hashlib.sha256(HUMAN_TEXT.strip().encode("utf-8")).hexdigest()
    assert d["word_count"] == len(HUMAN_TEXT.split())
    assert d["char_count"] == len(HUMAN_TEXT.strip())
    assert d["sentence_count"] >= 2
    assert d["human_cues"].get("contraction_count", 0) >= 1
    assert isinstance(d["detected_hallmarks"], list)


def test_text_reanalysis_is_cached_and_whitespace_insensitive(client):
    first = client.post("/predict/text", json={"text": HUMAN_TEXT}).json()
    again = client.post("/predict/text", json={"text": "   " + HUMAN_TEXT + "\n\n"}).json()
    assert first["cached"] is False and again["cached"] is True
    assert first["confidence"] == again["confidence"] and first["sha256"] == again["sha256"]


def test_health_reports_cache(client):
    h = client.get("/health").json()
    assert "cache_entries" in h and "cache_hits" in h


def test_frontend_has_reupload_controls(client):
    html = client.get("/").text
    for marker in ('id="btnReplaceImage"', 'id="btnRemoveImage"', 'id="textFileInput"',
                   'id="history-tab"', 'id="imageQueue"'):
        assert marker in html, marker
