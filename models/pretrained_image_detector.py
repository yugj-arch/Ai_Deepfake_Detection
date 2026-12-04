"""
Pretrained AI-image detector ensemble with a stacked logistic calibration.

Members (all Hugging Face image classifiers, AI-vs-real):
  haywoodsloan/ai-image-detector-deploy, Ateeqq/ai-vs-human-image-detector, umm-maybe/AI-image-detector

Each member's P(AI) is converted to a logit; the logits are combined by the logistic regression stored in
checkpoints/image_ensemble.json (fit by evaluation/ on the image holdout, see evaluation/compare_image_detectors.py).
Inference mirrors the evaluation exactly (processor default on the full image) so the calibration stays valid.
On the 300-image web holdout: single best member AUC 0.86, previous Swin-SDXL detector AUC 0.61,
ensemble 10-fold CV AUC ~0.88. Members/coefficients can be swapped by editing the JSON.
"""

import json
import logging
import math
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).resolve().parent.parent / "checkpoints" / "image_ensemble.json"
AI_TOKENS = ("ai", "artificial", "fake", "synthetic", "gen")
HUMAN_TOKENS = ("real", "human")


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


class PretrainedImageDetector:
    def __init__(self, device: Optional[str] = None):
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.coef: List[float] = cfg["coef"]
        self.intercept: float = cfg["intercept"]
        self.members = []
        for mid in cfg["models"]:
            proc = AutoImageProcessor.from_pretrained(mid)
            model = AutoModelForImageClassification.from_pretrained(mid).to(self.device).eval()
            id2 = {int(k): v.lower() for k, v in model.config.id2label.items()}
            ai_idx = [k for k, v in id2.items()
                      if any(t in v for t in AI_TOKENS) and not any(t in v for t in HUMAN_TOKENS)]
            if len(ai_idx) != 1:
                raise RuntimeError(f"cannot identify AI label for {mid}: {id2}")
            self.members.append((mid.split("/")[-1], proc, model, ai_idx[0]))
        logger.info("Loaded image detector ensemble: %s", [m[0] for m in self.members])

    def predict_detail(self, pil_img) -> Dict[str, float]:
        """Returns {'ensemble': calibrated P(AI), '<member>': raw P(AI), ...}."""
        torch = self.torch
        img = pil_img.convert("RGB")
        out: Dict[str, float] = {}
        z = self.intercept
        for coef, (name, proc, model, ai_idx) in zip(self.coef, self.members):
            with torch.no_grad():
                logits = model(**proc(images=img, return_tensors="pt").to(self.device)).logits.float()
            p = float(torch.softmax(logits, dim=-1)[0, ai_idx])
            out[name] = p
            z += coef * _logit(p)
        out["ensemble"] = 1.0 / (1.0 + math.exp(-z))
        return out

    def predict_ai_prob(self, pil_img) -> float:
        return self.predict_detail(pil_img)["ensemble"]


_detector: Optional[PretrainedImageDetector] = None
_failed = False


def get_image_detector() -> Optional[PretrainedImageDetector]:
    global _detector, _failed
    if _detector is None and not _failed:
        try:
            _detector = PretrainedImageDetector()
        except Exception as e:
            _failed = True
            logger.warning(f"Pretrained image detector unavailable: {e}")
    return _detector
