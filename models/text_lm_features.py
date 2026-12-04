"""
Language-model surprisal features for AI-text detection.

A causal LM (GPT-2) scores every token of the input. LLM output is statistically
"expected" text: high mean log-probability, low-rank tokens, low entropy, and a
flat surprisal curve. Human writing has heavier tails and burstier surprisal.
"""

import logging
import math
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

LM_NAME = "openai-community/gpt2"
MAX_TOKENS = 256
LM_FEATURE_NAMES = [
    "lm_mean_logprob", "lm_std_logprob", "lm_mean_entropy", "lm_mean_logrank",
    "lm_top1_frac", "lm_top10_frac", "lm_top100_frac", "lm_logprob_minus_entropy",
    "lm_p10_logprob", "lm_p90_logprob", "lm_surprisal_burst", "lm_n_tokens",
    # Binoculars-style: observer/performer cross-perplexity (generator-agnostic signal)
    "lm_bino", "lm_xppl", "lm_perf_logprob", "lm_logprob_gap",
]
PERFORMER_NAME = "openai-community/gpt2-medium"


class LMFeatureExtractor:
    """Lazy GPT-2 wrapper producing per-text surprisal statistics."""

    def __init__(self, device: Optional[str] = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(LM_NAME)
        self.lm = AutoModelForCausalLM.from_pretrained(LM_NAME).to(self.device).eval()
        self.perf = AutoModelForCausalLM.from_pretrained(PERFORMER_NAME).to(self.device).eval()
        if self.device == "cuda":
            self.lm.half()
            self.perf.half()
        self.bos = self.tok.bos_token_id

    def _encode(self, text: str) -> List[int]:
        ids = self.tok(text, add_special_tokens=False, truncation=True,
                       max_length=MAX_TOKENS - 1)["input_ids"]
        return [self.bos] + ids

    def features_batch(self, texts: List[str]) -> np.ndarray:
        torch = self.torch
        encoded = [self._encode(t) for t in texts]
        out = np.zeros((len(texts), len(LM_FEATURE_NAMES)), dtype=np.float64)
        max_len = max(len(e) for e in encoded)
        ids = torch.full((len(texts), max_len), self.bos, dtype=torch.long)
        mask = torch.zeros((len(texts), max_len), dtype=torch.long)
        for i, e in enumerate(encoded):
            ids[i, : len(e)] = torch.tensor(e)
            mask[i, : len(e)] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        with torch.no_grad():
            logits = self.lm(input_ids=ids, attention_mask=mask).logits.float()
        with torch.no_grad():
            perf_logits = self.perf(input_ids=ids, attention_mask=mask).logits.float()
        logp = torch.log_softmax(logits[:, :-1], dim=-1)
        perf_logp = torch.log_softmax(perf_logits[:, :-1], dim=-1)
        xent = -(perf_logp.exp() * logp).sum(-1)  # cross-perplexity per position
        perf_tok_lp = perf_logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        tgt = ids[:, 1:]
        tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        ent = -(logp.exp() * logp).sum(-1)
        rank = (logp > tok_lp.unsqueeze(-1)).sum(-1) + 1
        m = mask[:, 1:].bool()
        for i in range(len(texts)):
            sel = m[i]
            lp = tok_lp[i][sel].cpu().numpy()
            en = ent[i][sel].cpu().numpy()
            rk = rank[i][sel].cpu().numpy().astype(np.float64)
            if len(lp) < 3:
                continue
            surprisal = -lp
            out[i] = [
                lp.mean(), lp.std(), en.mean(), np.log(rk).mean(),
                (rk == 1).mean(), (rk <= 10).mean(), (rk <= 100).mean(),
                (lp + en).mean(),  # mean(logp) - (-entropy): zero-ish when token matches expectation
                np.percentile(lp, 10), np.percentile(lp, 90),
                surprisal.std() / (surprisal.mean() + 1e-6), float(len(lp)),
            ] + self._bino(surprisal, xent[i][sel].cpu().numpy(), perf_tok_lp[i][sel].cpu().numpy(), lp)
        return out

    @staticmethod
    def _bino(surprisal, xent, perf_lp, lp):
        x = float(xent.mean())
        return [float(surprisal.mean() / (x + 1e-6)), x, float(perf_lp.mean()), float((perf_lp - lp).mean())]

    def features(self, text: str) -> np.ndarray:
        return self.features_batch([text])[0]

    def word_predictability(self, text: str, max_words: int = 150) -> List[Dict]:
        """Per-word LM predictability in [0,1]; high = the LM expected this word (AI-like)."""
        import re
        torch = self.torch
        enc = self.tok(text, add_special_tokens=False, truncation=True,
                       max_length=MAX_TOKENS - 1, return_offsets_mapping=True)
        ids = [self.bos] + enc["input_ids"]
        offsets = enc["offset_mapping"]
        with torch.no_grad():
            logits = self.lm(input_ids=torch.tensor([ids], device=self.device)).logits.float()[0, :-1]
        logp = torch.log_softmax(logits, dim=-1)
        tgt = torch.tensor(ids[1:], device=self.device)
        tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        rank = ((logp > tok_lp.unsqueeze(-1)).sum(-1) + 1).cpu().numpy()

        def score(r):
            return 0.95 if r == 1 else 0.70 if r <= 10 else 0.35 if r <= 100 else 0.10

        tok_scores = [score(int(r)) for r in rank]
        words = []
        for m in re.finditer(r"\S+", text):
            if len(words) >= max_words:
                break
            sc = [s for (a, b), s in zip(offsets, tok_scores) if a < m.end() and b > m.start()]
            words.append({"word": m.group(), "ai_score": round(float(np.mean(sc)), 2) if sc else 0.5})
        return words


_extractor: Optional[LMFeatureExtractor] = None


def get_extractor() -> Optional[LMFeatureExtractor]:
    global _extractor
    if _extractor is None:
        try:
            _extractor = LMFeatureExtractor()
        except Exception as e:  # offline / no torch
            logger.warning(f"LM feature extractor unavailable: {e}")
            return None
    return _extractor
