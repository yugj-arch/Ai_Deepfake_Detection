"""
Training Pipeline for DeBERTa-v3 AI-Generated Text Detector.
Implements:
- microsoft/deberta-v3-base with classification head
- Weighted Cross Entropy
- AdamW + Cosine LR Scheduler with linear warmup
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.text_classifier import DebertaV3DeepfakeDetector
from models.loss_and_optimizer import (
    get_weighted_cross_entropy,
    configure_optimizer_and_scheduler,
    compute_binary_metrics
)
from data_pipeline.dataset import DeepfakeTextDataset
from data_pipeline.preprocess_text import get_text_tokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"


def run_text_training(
    dataset_path: str,
    epochs: int = 3,
    batch_size: int = 4,
    lr: float = 3e-5,
    max_length: int = 128
):
    """Runs fine-tuning for DeBERTa-v3 text detection."""
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    logger.info(f"Text training target device: {device}")

    # Load json/csv dataset
    data_file = Path(dataset_path)
    if not data_file.exists():
        logger.error(f"Dataset {data_file} not found. Generate sample data first.")
        return

    with open(data_file, "r") as f:
        raw_data = json.load(f)

    texts = [item["text"] for item in raw_data]
    labels = [item["label"] for item in raw_data]

    tokenizer = get_text_tokenizer()
    dataset = DeepfakeTextDataset(texts=texts, labels=labels, tokenizer=tokenizer, max_length=max_length)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = DebertaV3DeepfakeDetector(num_classes=2).to(device)
    criterion = get_weighted_cross_entropy(pos_weight=1.0, device=device)

    total_steps = epochs * len(dataloader)
    optimizer, scheduler = configure_optimizer_and_scheduler(
        model=model,
        lr=lr,
        total_steps=total_steps,
        warmup_steps=max(1, int(0.1 * total_steps))
    )

    logger.info(f"Training DeBERTa on {len(texts)} samples for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for batch in dataloader:
            optimizer.zero_grad()
            if "input_ids" in batch:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                targets = batch["labels"].to(device)
                logits = model(input_ids=input_ids, attention_mask=attention_mask)
            else:
                # Fallback dummy input if tokenizer not initialized
                dummy = torch.randint(0, 1000, (len(batch["labels"]), 16)).to(device)
                targets = batch["labels"].to(device)
                logits = model(input_ids=dummy)

            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        avg_loss = total_loss / max(1, len(dataloader))
        logger.info(f"Epoch {epoch:02d}/{epochs:02d} - Loss: {avg_loss:.4f}")

    checkpoint_file = CHECKPOINT_DIR / "deberta_v3_best.pt"
    torch.save({"model_state_dict": model.state_dict(), "architecture": "deberta-v3"}, checkpoint_file)
    logger.info(f"Saved text model checkpoint to {checkpoint_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DeBERTa Text Detector")
    sample_json = str(PROJECT_ROOT / "data" / "sample_text" / "sample_benchmark.json")
    parser.add_argument("--dataset", type=str, default=sample_json)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    run_text_training(args.dataset, epochs=args.epochs)
