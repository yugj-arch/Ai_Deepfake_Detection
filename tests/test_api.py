"""
End-to-End API and Forensic Testing Suite for AI Forensics Dashboard.
Tests:
- GET /health
- GET / (serves interactive frontend)
- POST /predict/text (AI text detection & burstiness calculation)
- POST /predict/image (Deepfake detection & spectral energy calculation)
"""

import os
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import asyncio
from backend.main import (
    app,
    health_check,
    predict_text,
    predict_image,
    TextAnalysisRequest,
    serve_dashboard
)


class DummyUploadFile:
    def __init__(self, filename: str, content: bytes):
        self.filename = filename
        self._content = content

    async def read(self):
        return self._content


def test_health_endpoint():
    data = health_check()
    assert data["status"] == "healthy"
    print(" [PASS] /health endpoint")


def test_frontend_serving():
    html_content = serve_dashboard()
    assert "AI Forensics Sentinel" in html_content or "Forensics" in html_content
    print(" [PASS] GET / frontend dashboard delivery")


def test_text_prediction():
    ai_sample = (
        "Artificial intelligence continues to revolutionize modern society across diverse sectors. "
        "Moreover, the rapid advancement of neural networks underscores the profound potential of machine learning. "
        "Furthermore, it is crucial to recognize how automated systems optimize computational efficiency. "
        "In conclusion, these transformative innovations serve as a testament to human ingenuity."
    )
    req = TextAnalysisRequest(text=ai_sample)
    resp = asyncio.run(predict_text(req))

    assert resp.prediction in ["AI-Generated", "Human-Written", "Inconclusive"]
    assert 0 <= resp.confidence <= 100
    assert resp.burstiness >= 0
    assert len(resp.token_salience) > 0
    print(f" [PASS] POST /predict/text -> Prediction: {resp.prediction}, Confidence: {resp.confidence}%, Burstiness: {resp.burstiness}")


def test_image_prediction():
    sample_img_path = PROJECT_ROOT / "data" / "sample_images" / "fake" / "fake_face_gan_000.ppm"
    if sample_img_path.exists():
        raw_bytes = sample_img_path.read_bytes()
    else:
        raw_bytes = b"P6\n224 224\n255\n" + (b"\x80\x80\x80" * (224 * 224))

    upload = DummyUploadFile(filename="face_test.ppm", content=raw_bytes)
    resp = asyncio.run(predict_image(upload))

    assert resp.prediction in ["AI-Generated / Deepfake", "Authentic / Real", "Inconclusive"]
    assert 0 <= resp.confidence <= 100
    assert resp.spectral_energy_ratio > 0
    assert resp.noise_residual_variance > 0
    print(f" [PASS] POST /predict/image -> Prediction: {resp.prediction}, Confidence: {resp.confidence}%, Spectral Ratio: {resp.spectral_energy_ratio}")



if __name__ == "__main__":
    print("\n--- RUNNING AI FORENSICS DASHBOARD VERIFICATION TESTS ---")
    test_health_endpoint()
    test_frontend_serving()
    test_text_prediction()
    test_image_prediction()
    print("--- ALL VERIFICATION TESTS PASSED SUCCESSFULLY! ---\n")
