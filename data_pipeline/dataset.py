"""
PyTorch Datasets & DataLoaders for Image and Text Deepfake Detection.
Supports folder-based image datasets (Real vs Fake / StyleGAN) and CSV/JSON text datasets.
"""

import os
from pathlib import Path
from typing import List, Tuple, Optional, Callable
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
try:
    import pandas as pd
except ImportError:
    pd = None



from .preprocess_image import get_image_transforms
from .preprocess_text import TextForensicAnalyzer


class DeepfakeImageDataset(Dataset):
    """
    Dataset for binary image classification (0: Real, 1: AI-Generated / Fake).
    Supports loading from:
    1. Directory with 'real' and 'fake' subfolders (e.g., CIFAKE, 140k faces).
    2. Explicit list of filepaths and integer labels.
    """

    def __init__(
        self,
        root_dir: Optional[str] = None,
        samples: Optional[List[Tuple[str, int]]] = None,
        transform: Optional[Callable] = None,
        is_train: bool = True
    ):
        self.samples: List[Tuple[str, int]] = []
        self.transform = transform or get_image_transforms(is_train=is_train)

        if samples is not None:
            self.samples = samples
        elif root_dir is not None:
            self._load_from_dir(Path(root_dir))

    def _load_from_dir(self, root: Path):
        """Scans directory looking for real/fake subfolders."""
        extensions = {".jpg", ".jpeg", ".png", ".webp"}
        for cls_name, label in [("real", 0), ("fake", 1), ("stylegan", 1), ("synthetic", 1)]:
            cls_dir = root / cls_name
            if cls_dir.exists():
                for p in cls_dir.rglob("*"):
                    if p.suffix.lower() in extensions:
                        self.samples.append((str(p), label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)


class DeepfakeTextDataset(Dataset):
    """
    Dataset for binary text classification (0: Human, 1: AI-Generated).
    Tokenizes text samples using HuggingFace Tokenizer (e.g. DeBERTa-v3).
    """

    def __init__(
        self,
        texts: List[str],
        labels: List[int],
        tokenizer=None,
        max_length: int = 512
    ):
        self.texts = [TextForensicAnalyzer.clean_text(t) for t in texts]
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        text = self.texts[idx]
        label = self.labels[idx]

        if self.tokenizer is not None:
            encoded = self.tokenizer(
                text,
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )
            item = {k: v.squeeze(0) for k, v in encoded.items()}
            item["labels"] = torch.tensor(label, dtype=torch.long)
            return item

        return {"text": text, "labels": torch.tensor(label, dtype=torch.long)}


def create_image_dataloaders(
    train_samples: List[Tuple[str, int]],
    val_samples: List[Tuple[str, int]],
    batch_size: int = 32,
    num_workers: int = 2
) -> Tuple[DataLoader, DataLoader]:
    """Creates train and validation PyTorch DataLoaders for images."""
    train_dataset = DeepfakeImageDataset(samples=train_samples, is_train=True)
    val_dataset = DeepfakeImageDataset(samples=val_samples, is_train=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available() or torch.backends.mps.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available() or torch.backends.mps.is_available()
    )

    return train_loader, val_loader
