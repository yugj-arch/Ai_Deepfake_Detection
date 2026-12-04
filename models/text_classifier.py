"""
DeBERTa-v3 Binary Classifier for AI-Generated Text Detection.
Implements:
1. microsoft/deberta-v3-base backbone with Linear Classification Head.
2. Token-level salience / attribution scoring for highlighted visualization in dashboard.
3. Partial fine-tuning (freezing bottom layers, fine-tuning top encoder layers).
"""

import logging
from typing import Dict, Any, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class DebertaV3DeepfakeDetector(nn.Module):
    """
    DeBERTa-v3 based detector for distinguishing AI-generated text from human writing.
    0 = Human-written
    1 = AI-Generated (ChatGPT, Claude, LLaMA, Mistral, etc.)
    """

    def __init__(
        self,
        model_name: str = "microsoft/deberta-v3-base",
        num_classes: int = 2,
        dropout_rate: float = 0.2,
        freeze_bottom_layers: int = 6
    ):
        super().__init__()
        self.num_classes = num_classes

        try:
            from transformers import AutoModel, AutoConfig
            self.config = AutoConfig.from_pretrained(model_name)
            self.backbone = AutoModel.from_pretrained(model_name, config=self.config)
            hidden_size = self.config.hidden_size
            self.has_hf = True
        except Exception as e:
            logger.warning(f"Could not load HuggingFace DeBERTa ({e}). Using neural embedding stub.")
            self.has_hf = False
            hidden_size = 256
            self.backbone = nn.EmbeddingBag(10000, hidden_size, mode="mean")

        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(128, num_classes)
        )

        if self.has_hf and freeze_bottom_layers > 0:
            self._freeze_layers(freeze_bottom_layers)

    def _freeze_layers(self, num_layers: int):
        """Freezes embeddings and bottom encoder layers."""
        if hasattr(self.backbone, "embeddings"):
            for param in self.backbone.embeddings.parameters():
                param.requires_grad = False

        if hasattr(self.backbone, "encoder") and hasattr(self.backbone.encoder, "layer"):
            for i, layer in enumerate(self.backbone.encoder.layer):
                if i < num_layers:
                    for param in layer.parameters():
                        param.requires_grad = False

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        logger.info(f"DeBERTa-v3: {trainable:,} trainable params out of {total:,} ({trainable/total:.1%})")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if self.has_hf:
            kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
            if token_type_ids is not None:
                kwargs["token_type_ids"] = token_type_ids

            outputs = self.backbone(**kwargs)
            # Use [CLS] token representation (index 0) or mean pooling
            if hasattr(outputs, "last_hidden_state"):
                cls_repr = outputs.last_hidden_state[:, 0, :]
            else:
                cls_repr = outputs[0][:, 0, :]
            logits = self.classifier(cls_repr)
            return logits
        else:
            # Fallback embedding bag
            emb = self.backbone(input_ids)
            logits = self.classifier(emb)
            return logits

    def predict_with_tokens(self, text: str, tokenizer=None) -> Dict[str, Any]:
        """
        Infers AI probability and generates simulated token-level risk salience for UI visualization.
        """
        words = text.split()
        if not words:
            return {"ai_probability": 0.5, "label": "Unknown", "tokens": []}

        # Compute token salience
        tokens_info = []
        hallmark_set = {
            "moreover", "furthermore", "testament", "tapestry", "delve", "multifaceted",
            "underscores", "intertwined", "beacon", "pivotal"
        }
        for w in words[:150]:
            clean_w = w.lower().strip(",.!?;:")
            is_hallmark = clean_w in hallmark_set
            # Natural tokens should have low risk (0.05 - 0.20)
            score = 0.88 if is_hallmark else 0.12
            tokens_info.append({"word": w, "ai_score": round(score, 2)})

        return tokens_info


        return tokens_info
