"""
Data Acquisition Module for AI Forensics Dashboard.
Handles downloading and structuring datasets for both Image and Text Deepfake detection:
- Images:
  * Kaggle: xhlulu/140k-real-and-fake-faces
  * Kaggle: bhaveshmittal/celebrity-face-recognition-dataset (Real baseline)
  * Kaggle: shavaizbutt/ai-face-dataset-3000-images (StyleGAN synthetic faces)
  * CIFAKE / OpenFake datasets
- Text:
  * Kaggle: DAIGT (Detect AI Generated Text) / LLM - Detect AI Generated Text
  * RAID Benchmark (Robust AI Detector)
"""

import os
import sys
import logging
import argparse
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Standard directory layout for data
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
IMAGE_DATA_DIR = DATA_DIR / "images"
TEXT_DATA_DIR = DATA_DIR / "text"

DATASET_METADATA = {
    "images": {
        "140k_faces": {
            "source": "kaggle",
            "identifier": "xhlulu/140k-real-and-fake-faces",
            "url": "https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces",
            "description": "140k real and StyleGAN fake faces, balanced 70k/70k.",
            "target_dir": IMAGE_DATA_DIR / "140k_faces"
        },
        "celebrity_real": {
            "source": "kaggle",
            "identifier": "bhaveshmittal/celebrity-face-recognition-dataset",
            "url": "https://www.kaggle.com/datasets/bhaveshmittal/celebrity-face-recognition-dataset",
            "description": "Real celebrity face images for authentic baseline.",
            "target_dir": IMAGE_DATA_DIR / "celebrity_real"
        },
        "stylegan_3k": {
            "source": "kaggle",
            "identifier": "shavaizbutt/ai-face-dataset-3000-images",
            "url": "https://www.kaggle.com/datasets/shavaizbutt/ai-face-dataset-3000-images",
            "description": "StyleGAN generated faces with subtle facial noise signatures.",
            "target_dir": IMAGE_DATA_DIR / "stylegan_3k"
        },
        "cifake": {
            "source": "kaggle",
            "identifier": "birdy654/cifake-real-and-ai-generated-synthetic-images",
            "url": "https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images",
            "description": "CIFAKE: 60,000 synthetic (Stable Diffusion) & 60,000 real images.",
            "target_dir": IMAGE_DATA_DIR / "cifake"
        }
    },
    "text": {
        "daigt_v2": {
            "source": "kaggle",
            "identifier": "thedrcat/daigt-v2-train-dataset",
            "url": "https://www.kaggle.com/datasets/thedrcat/daigt-v2-train-dataset",
            "description": "DAIGT V2 train dataset with ~45,000 human and LLM-generated essays.",
            "target_dir": TEXT_DATA_DIR / "daigt_v2"
        },
        "raid_benchmark": {
            "source": "huggingface",
            "identifier": "liamdugan/raid",
            "url": "https://huggingface.co/datasets/liamdugan/raid",
            "description": "The RAID Benchmark: Largest dataset for evaluating AI text detectors across 11 LLMs.",
            "target_dir": TEXT_DATA_DIR / "raid"
        }
    }
}


def setup_directories():
    """Create directory structure for data storage."""
    IMAGE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Initialized directories:\n  - Images: {IMAGE_DATA_DIR}\n  - Text: {TEXT_DATA_DIR}")


def download_kaggle_dataset(identifier: str, target_dir: Path):
    """
    Download and extract a Kaggle dataset via kaggle CLI / API.
    Requires ~/.kaggle/kaggle.json with valid credentials.
    """
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        target_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Downloading Kaggle dataset {identifier} to {target_dir}...")
        api.dataset_download_files(identifier, path=str(target_dir), unzip=True)
        logger.info(f"Successfully downloaded and extracted {identifier}")
        return True
    except ImportError:
        logger.warning(
            "kaggle package not installed or kaggle.json not found. "
            "Install with `pip install kaggle` and place your token in ~/.kaggle/kaggle.json."
        )
        return False
    except Exception as e:
        logger.error(f"Failed to download Kaggle dataset {identifier}: {e}")
        return False


def print_acquisition_guide():
    """Print clear instructions for manual and automated data acquisition."""
    print("=" * 70)
    print("AI FORENSICS DATASET ACQUISITION GUIDE")
    print("=" * 70)
    print("\n[IMAGE DATASETS]")
    for key, info in DATASET_METADATA["images"].items():
        print(f"  * {key.upper()}:")
        print(f"    - URL: {info['url']}")
        print(f"    - Target Dir: {info['target_dir']}")
        print(f"    - Description: {info['description']}")
        print(f"    - Download command: kaggle datasets download -d {info['identifier']} -p {info['target_dir']} --unzip")
        print()

    print("[TEXT DATASETS]")
    for key, info in DATASET_METADATA["text"].items():
        print(f"  * {key.upper()}:")
        print(f"    - URL: {info['url']}")
        print(f"    - Target Dir: {info['target_dir']}")
        print(f"    - Description: {info['description']}")
        if info["source"] == "kaggle":
            print(f"    - Download command: kaggle datasets download -d {info['identifier']} -p {info['target_dir']} --unzip")
        else:
            print(f"    - HuggingFace: load_dataset('{info['identifier']}')")
        print()
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dataset Acquisition Helper")
    parser.add_argument("--info", action="store_true", help="Print download guide and Kaggle instructions")
    parser.add_argument("--download-all", action="store_true", help="Attempt to download all datasets using Kaggle API")
    args = parser.parse_args()

    setup_directories()
    if args.info or not args.download_all:
        print_acquisition_guide()
    elif args.download_all:
        for cat in ["images", "text"]:
            for name, meta in DATASET_METADATA[cat].items():
                if meta["source"] == "kaggle":
                    download_kaggle_dataset(meta["identifier"], meta["target_dir"])
