"""
Generates synthetic and sample benchmark data for immediate testing and verification
of the AI Forensics Dashboard pipeline without requiring multi-gigabyte downloads.
Creates:
1. Sample Real and Fake face/scene images with characteristic GAN noise patterns.
2. Sample Human vs AI-generated text passages.
"""

import os
import math
import random
import json
from pathlib import Path

try:
    import numpy as np
    from PIL import Image, ImageDraw
    HAS_PIL_NUMPY = True
except ImportError:
    HAS_PIL_NUMPY = False


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SAMPLE_IMG_DIR = DATA_DIR / "sample_images"
SAMPLE_TEXT_DIR = DATA_DIR / "sample_text"


def generate_sample_images(num_samples_per_class: int = 10):
    """
    Generates synthetic image samples:
    - Real: Natural gradients, smooth skin tones, natural high-frequency Poisson noise.
    - Fake (StyleGAN signature): Checkerboard transposed-convolution grid artifact,
      unnatural frequency peaks, asymmetric blurred regions.
    """
    real_dir = SAMPLE_IMG_DIR / "real"
    fake_dir = SAMPLE_IMG_DIR / "fake"
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)

    if HAS_PIL_NUMPY:
        np.random.seed(42)
        for i in range(num_samples_per_class):
            # 1. Generate Authentic Face Proxy
            img_arr = np.zeros((224, 224, 3), dtype=np.uint8)
            for y in range(224):
                img_arr[y, :, 0] = int(120 + 40 * np.sin(y / 30.0))
                img_arr[y, :, 1] = int(140 + 30 * np.cos(y / 40.0))
                img_arr[y, :, 2] = int(160 + 20 * np.sin(y / 20.0))

            real_img = Image.fromarray(img_arr)
            draw = ImageDraw.Draw(real_img)
            draw.ellipse([50, 40, 174, 190], fill=(220, 180, 150), outline=(180, 140, 110))
            draw.ellipse([75, 90, 95, 105], fill=(50, 40, 30))
            draw.ellipse([129, 90, 149, 105], fill=(50, 40, 30))
            draw.arc([85, 140, 139, 165], start=0, end=180, fill=(160, 50, 50), width=3)

            noise = np.random.normal(0, 4.0, (224, 224, 3))
            real_np = np.clip(np.array(real_img, dtype=float) + noise, 0, 255).astype(np.uint8)
            Image.fromarray(real_np).save(real_dir / f"real_face_{i:03d}.png")

            # 2. Generate StyleGAN Fake Proxy
            fake_img = Image.fromarray(img_arr.copy())
            f_draw = ImageDraw.Draw(fake_img)
            f_draw.ellipse([48, 42, 176, 188], fill=(225, 182, 152), outline=(190, 135, 105))
            f_draw.ellipse([72, 88, 97, 106], fill=(45, 35, 25))
            f_draw.ellipse([127, 93, 144, 104], fill=(55, 45, 35))
            f_draw.arc([87, 142, 137, 168], start=0, end=180, fill=(170, 60, 60), width=4)

            fake_np = np.array(fake_img, dtype=float)
            grid_y, grid_x = np.ogrid[:224, :224]
            checkerboard = 6.0 * np.sin(grid_y * np.pi / 2.0) * np.sin(grid_x * np.pi / 2.0)
            fake_np = np.clip(fake_np + checkerboard[..., None], 0, 255).astype(np.uint8)
            Image.fromarray(fake_np).save(fake_dir / f"fake_face_gan_{i:03d}.png")
    else:
        # Pure Python PPM fallback
        for i in range(num_samples_per_class):
            header = f"P6\n224 224\n255\n".encode("ascii")
            pixels_real = bytearray()
            pixels_fake = bytearray()
            for y in range(224):
                for x in range(224):
                    # Real: smooth gradient
                    r = int(128 + 60 * math.sin(x / 20.0)) % 256
                    g = int(140 + 50 * math.cos(y / 20.0)) % 256
                    b = 180
                    pixels_real.extend([r, g, b])

                    # Fake: high-frequency alternating checkerboard noise
                    chk = 30 if ((x // 4 + y // 4) % 2 == 0) else 0
                    pixels_fake.extend([(r + chk) % 256, (g + chk) % 256, b])

            with open(real_dir / f"real_face_{i:03d}.ppm", "wb") as f:
                f.write(header + pixels_real)
            with open(fake_dir / f"fake_face_gan_{i:03d}.ppm", "wb") as f:
                f.write(header + pixels_fake)


    print(f"[DATA] Generated {num_samples_per_class * 2} sample images in {SAMPLE_IMG_DIR}")


def generate_sample_texts():
    """Generates sample human and AI texts."""
    SAMPLE_TEXT_DIR.mkdir(parents=True, exist_ok=True)

    samples = [
        # AI Texts (Uniform sentence length, hallmark connectors, moderate burstiness)
        {
            "label": 1,
            "text": (
                "Artificial intelligence continues to revolutionize modern society across diverse sectors. "
                "Moreover, the rapid advancement of neural networks underscores the profound potential of machine learning. "
                "Furthermore, it is crucial to recognize how automated systems optimize computational efficiency. "
                "In conclusion, these transformative innovations serve as a testament to human ingenuity and algorithmic progress."
            )
        },
        {
            "label": 1,
            "text": (
                "Deep learning models have emerged as pivotal tools in digital forensic analysis. "
                "By leveraging convolutional layers and attention mechanisms, classifiers can detect subtle discrepancies. "
                "Additionally, the integration of transfer learning fosters high generalization accuracy. "
                "Therefore, researchers must remain vigilant against adversarial perturbations in synthetic media."
            )
        },
        # Human Texts (High burstiness, varied sentence lengths, natural idiosyncratic phrasing)
        {
            "label": 0,
            "text": (
                "Wait, did you see that photo? Total fake! "
                "Look at the earlobes on that guy; one of them literally melts straight into his shirt collar. "
                "I mean, honestly, who even falls for this stuff anymore? The lighting is completely off too, "
                "like the sun is shining from three directions at once."
            )
        },
        {
            "label": 0,
            "text": (
                "Spent the entire weekend hacking on OpenCV kernels. Exhausting! "
                "Turns out the bug was just an off-by-one error in my 2D stride calculation, which made the whole "
                "FFT ring look scrambled. Grabbed some coffee, rewrote the inner loop in C, and now it flies."
            )
        }
    ]

    import json
    with open(SAMPLE_TEXT_DIR / "sample_benchmark.json", "w") as f:
        json.dump(samples, f, indent=2)

    print(f"[DATA] Generated benchmark text samples in {SAMPLE_TEXT_DIR / 'sample_benchmark.json'}")


if __name__ == "__main__":
    generate_sample_images(12)
    generate_sample_texts()
