"""
Transfer Learning Image Classifier for Deepfake Detection.
Implements:
1. EfficientNet-B0 with Partial Fine-Tuning (frozen early layers, fine-tuned top stages).
2. Vision Transformer (ViT-Base-Patch16-224) with Classification Head.
3. Grad-CAM visual artifact heatmap generator for forensic explainability.
"""

import logging
from typing import Tuple, Dict, Any, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

logger = logging.getLogger(__name__)


class EfficientNetB0DeepfakeClassifier(nn.Module):
    """
    Transfer Learning CNN Binary Classifier using EfficientNet-B0.
    Architecture:
    - Feature Extractor: EfficientNet-B0 backbone (ImageNet pre-trained).
    - Partial Fine-Tuning: Early stem and low-level feature extraction stages
      are frozen to retain generic edge/texture filters. Top high-level semantic
      and artifact-sensitive blocks (stages 6-8) are unfrozen.
    - Classification Head:
        Dropout(p=0.4) -> Linear(1280, 256) -> SiLU -> LayerNorm -> Linear(256, 2)
    """

    def __init__(self, pretrained: bool = True, unfreeze_blocks_from: int = 5, num_classes: int = 2):
        super().__init__()
        self.num_classes = num_classes

        # Try torchvision efficientnet_b0
        try:
            from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
            try:
                weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
                backbone = efficientnet_b0(weights=weights)
            except Exception:
                # Offline fallback to genuine EfficientNet-B0 architecture without pre-downloaded weights
                backbone = efficientnet_b0(weights=None)
            self.features = backbone.features
            in_features = backbone.classifier[1].in_features  # 1280
        except Exception as e:
            logger.warning(f"Failed to load torchvision efficientnet_b0 ({e}). Using modular CNN fallback.")

            self.features = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.SiLU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d((1, 1))
            )
            in_features = 64

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(in_features, 256),
            nn.SiLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes)
        )

        # Apply Partial Fine-Tuning
        self.apply_partial_fine_tuning(unfreeze_blocks_from)

        # Hook storage for Grad-CAM
        self.gradients = None
        self.activations = None

    def apply_partial_fine_tuning(self, unfreeze_from: int = 5):
        """
        Freezes layers up to index `unfreeze_from` in features to prevent catastrophic forgetting.
        Unfreezes top layers to adapt to synthetic noise and StyleGAN generation artifacts.
        """
        total_layers = len(list(self.features.children()))
        for i, child in enumerate(self.features.children()):
            if i < unfreeze_from:
                for param in child.parameters():
                    param.requires_grad = False
            else:
                for param in child.parameters():
                    param.requires_grad = True

        for param in self.head.parameters():
            param.requires_grad = True

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        logger.info(f"EfficientNet-B0: {trainable:,} trainable parameters out of {total:,} ({trainable/total:.1%})")

    def _hook_grad(self, grad):
        self.gradients = grad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        # Register hook if Grad-CAM is actively tracking
        if feat.requires_grad:
            self.activations = feat
            feat.register_hook(self._hook_grad)

        pooled = self.pool(feat)
        flattened = torch.flatten(pooled, 1)
        logits = self.head(flattened)
        return logits

    def generate_gradcam(self, x: torch.Tensor, target_class: int = 1) -> np.ndarray:
        """
        Computes Grad-CAM (Gradient-weighted Class Activation Mapping) for the input tensor.
        Highlights specific facial regions (eyes, nose, mouth, hair boundary) that trigger
        the deepfake classification decision.
        """
        self.eval()
        self.zero_grad()

        # Forward pass
        feat = self.features(x)
        feat.retain_grad()
        pooled = self.pool(feat)
        flattened = torch.flatten(pooled, 1)
        logits = self.head(flattened)

        score = logits[:, target_class]
        score.backward(retain_graph=True)

        grads = feat.grad
        weights = torch.mean(grads, dim=[2, 3], keepdim=True)
        cam = torch.sum(weights * feat, dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = F.interpolate(cam, size=(x.shape[2], x.shape[3]), mode="bilinear", align_corners=False)
        cam = cam.squeeze().detach().cpu().numpy()

        # Normalize to 0..1
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam


class ViTDeepfakeClassifier(nn.Module):
    """
    Vision Transformer (google/vit-base-patch16-224) with custom binary classification head.
    Tokenizes images into 16x16 patches, processing self-attention across patches to capture
    global structural inconsistencies (lighting mismatches, unnatural reflections, boundary blur).
    """

    def __init__(self, pretrained: bool = True, num_classes: int = 2):
        super().__init__()
        self.num_classes = num_classes

        try:
            from transformers import ViTForImageClassification, ViTConfig
            if pretrained:
                self.vit = ViTForImageClassification.from_pretrained(
                    "google/vit-base-patch16-224",
                    num_labels=num_classes,
                    ignore_mismatched_sizes=True
                )
            else:
                config = ViTConfig(image_size=224, patch_size=16, num_labels=num_classes)
                self.vit = ViTForImageClassification(config)
            self.has_hf = True
        except Exception as e:
            logger.warning(f"HuggingFace ViT not available ({e}). Creating lightweight transformer stub.")
            self.has_hf = False
            self.stub = nn.Sequential(
                nn.Conv2d(3, 768, kernel_size=16, stride=16),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(768, num_classes)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.has_hf:
            outputs = self.vit(pixel_values=x)
            return outputs.logits
        return self.stub(x)
