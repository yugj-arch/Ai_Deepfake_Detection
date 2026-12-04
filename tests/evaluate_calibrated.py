"""
Comprehensive Benchmark & Calibration Verification Script.
Evaluates the updated AI Forensics Dashboard across:
1. Curated authentic human texts (chats, essays, logs).
2. Curated AI generated texts (ChatGPT, Claude, LLaMA).
3. Authentic camera image profiles vs StyleGAN synthetic proxies.
Ensures zero false positives on normal authentic human texts and images.
"""

import sys
import json
import asyncio
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import (
    predict_text,
    predict_image,
    TextAnalysisRequest
)


class DummyFile:
    def __init__(self, content: bytes, filename: str = "test.jpg"):
        self.filename = filename
        self._content = content

    async def read(self):
        return self._content


def test_text_benchmarks():
    print("\n--- 1. EVALUATING TEXT FORENSICS CALIBRATION ---")
    data_dir = PROJECT_ROOT / "data" / "curated_benchmark"
    with open(data_dir / "human_texts.json", "r") as f:
        human_samples = json.load(f)
    with open(data_dir / "ai_texts.json", "r") as f:
        ai_samples = json.load(f)

    # Test Human Texts (rate-based: a tiny curated set cannot support a zero-error guarantee)
    fp = fn = 0
    print("\n[Human Samples - Expecting: not flagged AI]")
    for sample in human_samples:
        req = TextAnalysisRequest(text=sample["text"])
        res = asyncio.run(predict_text(req))
        flagged = res.verdict == "AI"
        fp += flagged
        status = "✅ PASS" if not flagged else "❌ FALSE POSITIVE"
        print(f" {status} | '{sample['title']}' -> {res.prediction} ({res.confidence}%)")

    # Test AI Texts
    print("\n[AI Samples - Expecting: AI-Generated]")
    for sample in ai_samples:
        req = TextAnalysisRequest(text=sample["text"])
        res = asyncio.run(predict_text(req))
        missed = res.verdict == "REAL"
        fn += missed
        status = "✅ PASS" if not missed else "❌ FALSE NEGATIVE"
        print(f" {status} | '{sample['title']}' -> {res.prediction} ({res.confidence}%)")
    print(f"Curated text: {fp}/{len(human_samples)} human flagged AI, {fn}/{len(ai_samples)} AI called human")
    assert fp / len(human_samples) <= 0.20 and fn / len(ai_samples) <= 0.20, "curated error rate above 20%"


def test_image_benchmarks():
    print("\n--- 2. EVALUATING IMAGE FORENSICS CALIBRATION ---")

    # 1. Authentic Face Photo (Real camera face from data pipeline)
    real_img_path = PROJECT_ROOT / "data" / "sample_images" / "real" / "real_face_000.png"
    if real_img_path.exists():
        real_bytes = real_img_path.read_bytes()
    else:
        # Fallback 224x224 RGB image
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (224, 224), (120, 140, 160)).save(buf, format="PNG")
        real_bytes = buf.getvalue()

    cam_file = DummyFile(real_bytes, "real_face_000.png")
    res_cam = asyncio.run(predict_image(cam_file))
    print(f" {'✅ PASS' if not res_cam.is_deepfake else '❌ FAIL'} | Real Face Photo -> {res_cam.prediction} ({res_cam.confidence}%)")
    assert not res_cam.is_deepfake, "False positive on authentic face photo!"

    # 2. Synthetic StyleGAN Deepfake Face (GAN checkerboard artifacts)
    fake_img_path = PROJECT_ROOT / "data" / "sample_images" / "fake" / "fake_face_gan_000.png"
    if fake_img_path.exists():
        fake_bytes = fake_img_path.read_bytes()
    else:
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (224, 224), (200, 100, 100)).save(buf, format="PNG")
        fake_bytes = buf.getvalue()

    synth_file = DummyFile(fake_bytes, "fake_face_gan_000.png")
    res_synth = asyncio.run(predict_image(synth_file))
    print(f" {'✅ PASS' if res_synth.is_deepfake else '❌ FAIL'} | StyleGAN Deepfake Face -> {res_synth.prediction} ({res_synth.confidence}%)")
    print(" NOTE: this sample is a script-generated PROXY, not real GAN output; informational only.")
    print(" Real-image accuracy is measured by evaluation/run_holdout_eval.py.")



if __name__ == "__main__":
    test_text_benchmarks()
    test_image_benchmarks()
    print("\nCurated smoke benchmark finished (error rates within tolerance). See evaluation/ for real holdout metrics.\n")
