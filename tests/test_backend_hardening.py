"""
HTTP-level tests for backend hardening: validation, limits, auth, headers, readiness.
Run: python -m pytest tests/test_backend_hardening.py -q
"""

import io
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
from fastapi.testclient import TestClient
from PIL import Image

import backend.main as bm

AI_TEXT = (
    "Artificial intelligence continues to revolutionize modern society across diverse sectors. "
    "Moreover, the rapid advancement of neural networks underscores the profound potential of machine learning. "
    "Furthermore, it is crucial to recognize how automated systems optimize computational efficiency."
)


@pytest.fixture(scope="module")
def client():
    with TestClient(bm.app) as c:  # runs lifespan -> loads models once
        yield c


def _png(size=(256, 256), color=(120, 140, 160)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_ready_and_health(client):
    assert client.get("/ready").status_code == 200
    h = client.get("/health").json()
    assert h["status"] == "healthy" and h["models_ready"] is True


def test_headers_and_request_id(client):
    r = client.get("/health", headers={"X-Request-ID": "abc123"})
    assert r.headers["X-Request-ID"] == "abc123"
    assert "X-Process-Time-ms" in r.headers
    assert r.headers["X-Content-Type-Options"] == "nosniff"


def test_text_ok_has_new_fields(client):
    r = client.post("/predict/text", json={"text": AI_TEXT})
    assert r.status_code == 200
    d = r.json()
    assert d["verdict"] in ("AI", "REAL", "INCONCLUSIVE")
    assert d["reliability"] in ("high", "medium", "low")
    assert d["processing_ms"] > 0 and d["disclaimer"]
    assert r.headers["Cache-Control"] == "no-store"


def test_text_validation(client):
    assert client.post("/predict/text", json={"text": "hi"}).status_code == 422
    assert client.post("/predict/text", json={"text": "          "}).status_code == 400
    too_long = "word " * (bm.MAX_TEXT_CHARS // 4)
    assert client.post("/predict/text", json={"text": too_long}).status_code == 422


def test_short_text_is_flagged_unreliable(client):
    d = client.post("/predict/text", json={"text": "This is a short sentence."}).json()
    assert d["reliability"] == "low"
    assert any("Short input" in w or "words" in w for w in d["warnings"])


def test_image_ok(client):
    r = client.post("/predict/image", files={"file": ("a.png", _png(), "image/png")})
    assert r.status_code == 200
    d = r.json()
    assert d["image_width"] == 256 and d["image_height"] == 256
    assert d["verdict"] in ("AI", "REAL", "INCONCLUSIVE")
    assert abs(sum(d["probabilities"].values()) - 1.0) < 1e-3


def test_image_rejects_garbage_and_empty(client):
    assert client.post("/predict/image", files={"file": ("a.png", b"not an image", "image/png")}).status_code == 400
    assert client.post("/predict/image", files={"file": ("a.png", b"", "image/png")}).status_code == 400


def test_image_too_large_rejected_early(client, monkeypatch):
    monkeypatch.setattr(bm, "MAX_UPLOAD_BYTES", 1024)
    r = client.post("/predict/image", files={"file": ("a.png", _png((600, 600)), "image/png")})
    assert r.status_code == 413  # rejected after read (small body, under middleware slack)


def test_oversized_content_length_rejected_by_middleware(client):
    r = client.post("/predict/image", content=b"x",
                    headers={"Content-Length": str(bm.MAX_UPLOAD_BYTES + 10_000_000), "Content-Type": "image/png"})
    assert r.status_code in (413, 400)


def test_tiny_image_is_low_reliability(client):
    d = client.post("/predict/image", files={"file": ("a.png", _png((64, 64)), "image/png")}).json()
    assert d["reliability"] == "low"
    assert any("Small image" in w for w in d["warnings"])


def test_api_key_enforced(client, monkeypatch):
    monkeypatch.setattr(bm, "API_KEY", "secret")
    assert client.post("/predict/text", json={"text": AI_TEXT}).status_code == 401
    ok = client.post("/predict/text", json={"text": AI_TEXT}, headers={"X-API-Key": "secret"})
    assert ok.status_code == 200
    assert client.get("/health").status_code == 200  # probes stay open


def test_rate_limit(client, monkeypatch):
    monkeypatch.setattr(bm, "RATE_LIMIT_PER_MIN", 2)
    bm._rate_hits.clear()
    codes = [client.post("/predict/text", json={"text": AI_TEXT}).status_code for _ in range(4)]
    assert codes[:2] == [200, 200] and 429 in codes[2:]
    bm._rate_hits.clear()


def test_onnx_export_disabled_by_default(client):
    assert client.post("/export/onnx").status_code == 403
