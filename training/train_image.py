"""
Training Pipeline for Transfer Learning CNN Binary Classifier (EfficientNet-B0).
Pipeline specifications:
- Architecture: EfficientNet-B0 with Partial Fine-Tuning
- Loss: Weighted Cross Entropy (to balance Real vs Fake face distributions)
- Optimization: AdamW with Weight Decay
- Scheduling: Cosine Annealing Learning Rate Scheduler with Warmup
- Learning Process:
    1. Extracting hierarchical visual features (MBConv blocks)
    2. Computing classification error via Weighted Cross Entropy
    3. Backpropagating gradients through unfrozen stages
    4. Updating trainable weights iteratively
"""

import os
import sys
import time
import argparse
import logging
from pathlib import Path
from typing import Dict, Any, List
import torch

import torch.nn as nn
from torch.utils.data import DataLoader, random_split

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.image_classifier import EfficientNetB0DeepfakeClassifier
from models.loss_and_optimizer import (
    get_weighted_cross_entropy,
    configure_optimizer_and_scheduler,
    compute_binary_metrics
)
from data_pipeline.dataset import DeepfakeImageDataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    device: torch.device
) -> Dict[str, float]:
    """
    Executes one training epoch:
    1. Extracting hierarchical visual features
    2. Computing classification error
    3. Backpropagating gradients
    4. Updating trainable weights iteratively
    """
    model.train()
    running_loss = 0.0
    all_targets = []
    all_probs = []

    for batch_idx, (images, targets) in enumerate(dataloader):
        images = images.to(device)
        targets = targets.to(device)

        # Zero gradients
        optimizer.zero_grad()

        # Step 1: Extract hierarchical visual features and obtain classification logits
        logits = model(images)

        # Step 2: Compute classification error using Weighted Cross Entropy
        loss = criterion(logits, targets)

        # Step 3: Backpropagate gradients through trainable layers
        loss.backward()

        # Gradient clipping for training stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        # Step 4: Update trainable weights iteratively
        optimizer.step()
        scheduler.step()

        running_loss += loss.item() * images.size(0)

        probs = torch.softmax(logits, dim=1)[:, 1]
        all_targets.append(targets.detach())
        all_probs.append(probs.detach())

    total_samples = len(dataloader.dataset)
    epoch_loss = running_loss / total_samples

    y_true = torch.cat(all_targets)
    y_pred = torch.cat(all_probs)
    metrics = compute_binary_metrics(y_true, y_pred)
    metrics["loss"] = round(epoch_loss, 4)

    return metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Dict[str, float]:
    """Evaluates the model on validation/test set."""
    model.eval()
    running_loss = 0.0
    all_targets = []
    all_probs = []

    for images, targets in dataloader:
        images = images.to(device)
        targets = targets.to(device)

        logits = model(images)
        loss = criterion(logits, targets)

        running_loss += loss.item() * images.size(0)
        probs = torch.softmax(logits, dim=1)[:, 1]

        all_targets.append(targets)
        all_probs.append(probs)

    total_samples = len(dataloader.dataset)
    val_loss = running_loss / max(1, total_samples)

    y_true = torch.cat(all_targets) if all_targets else torch.empty(0)
    y_pred = torch.cat(all_probs) if all_probs else torch.empty(0)

    if len(y_true) > 0:
        metrics = compute_binary_metrics(y_true, y_pred)
    else:
        metrics = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    metrics["loss"] = round(val_loss, 4)
    return metrics


def run_training(
    data_dir: str,
    epochs: int = 5,
    batch_size: int = 8,
    lr: float = 2e-4,
    pos_weight: float = 1.2,
    unfreeze_from: int = 5
):
    """Orchestrates the complete training cycle."""
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # Detect compute hardware (Apple Silicon MPS, NVIDIA CUDA, or CPU)
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using NVIDIA CUDA acceleration: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using Apple Silicon MPS (Metal Performance Shaders) acceleration")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU execution")

    # Load Dataset
    logger.info(f"Loading image dataset from: {data_dir}")
    dataset = DeepfakeImageDataset(root_dir=data_dir, is_train=True)
    if len(dataset) == 0:
        logger.error(f"No image samples found in {data_dir}! Run synthetic_data_generator.py first.")
        return

    # Train/Val split (80% / 20%)
    val_size = max(1, int(0.2 * len(dataset)))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    logger.info(f"Dataset split: {train_size} training samples, {val_size} validation samples")

    # Instantiate Model with Partial Fine-Tuning
    model = EfficientNetB0DeepfakeClassifier(
        pretrained=True,
        unfreeze_blocks_from=unfreeze_from,
        num_classes=2
    ).to(device)

    # Weighted Cross Entropy Loss
    criterion = get_weighted_cross_entropy(pos_weight=pos_weight, device=device)

    # AdamW + Cosine LR Scheduler
    total_steps = epochs * len(train_loader)
    warmup_steps = int(0.1 * total_steps)
    optimizer, scheduler = configure_optimizer_and_scheduler(
        model=model,
        lr=lr,
        weight_decay=1e-2,
        total_steps=total_steps,
        warmup_steps=warmup_steps
    )

    logger.info(f"Starting training for {epochs} epochs (Total steps: {total_steps}, Warmup: {warmup_steps})...")

    best_f1 = -1.0
    best_checkpoint_path = CHECKPOINT_DIR / "efficientnet_b0_best.pt"

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, scheduler, device)
        val_metrics = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        logger.info(
            f"Epoch {epoch:02d}/{epochs:02d} [{elapsed:.1f}s] - "
            f"Train Loss: {train_metrics['loss']:.4f}, Train Acc: {train_metrics['accuracy']:.2%} | "
            f"Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.2%}, "
            f"Val F1: {val_metrics['f1']:.4f}"
        )

        # Save best checkpoint
        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "model_architecture": "efficientnet-b0"
            }, best_checkpoint_path)
            logger.info(f" Saved new best model checkpoint to {best_checkpoint_path} (F1: {best_f1:.4f})")

    logger.info(f"Training complete! Best Checkpoint saved at: {best_checkpoint_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train EfficientNet-B0 Deepfake Classifier")
    default_img_dir = str(PROJECT_ROOT / "data" / "sample_images")
    parser.add_argument("--data-dir", type=str, default=default_img_dir, help="Path to images directory (with real/fake folders)")


    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-4, help="Peak learning rate for AdamW")
    parser.add_argument("--pos-weight", type=float, default=1.0, help="Weight for fake class in Cross Entropy")
    parser.add_argument("--unfreeze-from", type=int, default=5, help="Unfreeze EfficientNet blocks from this stage index")
    args = parser.parse_args()

    run_training(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        pos_weight=args.pos_weight,
        unfreeze_from=args.unfreeze_from
    )
