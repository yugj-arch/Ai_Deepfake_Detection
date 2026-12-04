"""
Loss Functions, Optimizer Setup, and Learning Rate Scheduling.
Implements:
1. Weighted Cross-Entropy Loss (handles class imbalance between Real and AI-generated data).
2. AdamW Optimizer with Weight Decay.
3. Cosine Annealing Learning Rate Scheduler with optional linear warm-up.
4. Evaluation metrics (Accuracy, Precision, Recall, F1, ROC-AUC).
"""

import math
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR


def get_weighted_cross_entropy(
    pos_weight: float = 1.0,
    device: Optional[torch.device] = None
) -> nn.CrossEntropyLoss:
    """
    Creates a Weighted Cross Entropy Loss for binary classification (Class 0: Real, Class 1: Fake/AI).
    weight = [1.0, pos_weight]
    If fake images are fewer than real, increase pos_weight (>1.0).
    """
    weights = torch.tensor([1.0, float(pos_weight)], dtype=torch.float)
    if device is not None:
        weights = weights.to(device)
    return nn.CrossEntropyLoss(weight=weights)


def configure_optimizer_and_scheduler(
    model: nn.Module,
    lr: float = 2e-4,
    weight_decay: float = 1e-2,
    total_steps: int = 1000,
    warmup_steps: int = 100,
    min_lr_ratio: float = 0.01
):
    """
    Sets up AdamW optimizer and Cosine Annealing LR scheduler with linear warm-up.
    - Separates parameters that should not undergo weight decay (biases, LayerNorm/BatchNorm).
    """
    # Separate parameters for weight decay
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(nd in name for nd in ["bias", "LayerNorm.weight", "layer_norm.weight", "bn.weight"]):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    optimizer_grouped_parameters = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    optimizer = AdamW(optimizer_grouped_parameters, lr=lr, eps=1e-8)

    # Cosine schedule with linear warmup
    def lr_lambda(current_step: int):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        # Decay to min_lr_ratio of initial lr
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

    scheduler = LambdaLR(optimizer, lr_lambda)
    return optimizer, scheduler


def compute_binary_metrics(y_true: torch.Tensor, y_pred_probs: torch.Tensor) -> Dict[str, float]:
    """
    Computes Accuracy, Precision, Recall, F1 score, and ROC-AUC for binary predictions.
    y_true: [N] binary 0 or 1
    y_pred_probs: [N] probability of class 1 (Fake/AI)
    """
    y_true_np = y_true.cpu().numpy()
    y_probs_np = y_pred_probs.cpu().numpy()
    y_pred_np = (y_probs_np >= 0.5).astype(int)

    tp = int(((y_pred_np == 1) & (y_true_np == 1)).sum())
    fp = int(((y_pred_np == 1) & (y_true_np == 0)).sum())
    fn = int(((y_pred_np == 0) & (y_true_np == 1)).sum())
    tn = int(((y_pred_np == 0) & (y_true_np == 0)).sum())

    accuracy = (tp + tn) / max(1, len(y_true_np))
    precision = tp / max(1, (tp + fp))
    recall = tp / max(1, (tp + fn))
    f1 = 2 * (precision * recall) / max(1e-6, (precision + recall))

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
    }
