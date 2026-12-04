"""Numeric stylometric feature vector for the learned text detector."""

import re
from typing import List

import numpy as np

from data_pipeline.preprocess_text import TextForensicAnalyzer

STYLE_FEATURE_NAMES = [
    "burstiness", "mean_sent_len", "std_sent_len", "sent_span", "ttr", "word_entropy",
    "contraction_density", "first_person_density", "hallmarks_per_100w",
    "conv_punct_per_sent", "avg_word_len", "comma_rate", "starter_diversity",
    "log_n_words", "digit_rate", "upper_rate", "paren_rate", "newline_rate",
]


def style_features(text: str) -> np.ndarray:
    cleaned = TextForensicAnalyzer.clean_text(text)
    words = cleaned.split()
    n = max(1, len(words))
    b = TextForensicAnalyzer.compute_sentence_burstiness(cleaned)
    lex = TextForensicAnalyzer.compute_lexical_diversity(cleaned)
    hum = TextForensicAnalyzer.evaluate_human_cues(cleaned)
    ai = TextForensicAnalyzer.evaluate_ai_hallmarks(cleaned)
    sents = [s.strip() for s in re.split(r"[.!?]+", cleaned) if len(s.strip()) > 2]
    starters = [s.split()[0].lower() for s in sents if s.split()]
    starter_div = len(set(starters)) / max(1, len(starters))
    chars = max(1, len(cleaned))
    return np.array([
        b["burstiness"], b["mean_sentence_len"], b["std_sentence_len"], b["span"],
        lex["ttr"], lex["entropy"], hum["contraction_density"], hum["first_person_density"],
        100.0 * ai["ai_hallmark_count"] / n, hum["conversational_punct_count"] / max(1, len(sents)),
        sum(len(w) for w in words) / n, cleaned.count(",") / n, starter_div,
        float(np.log(n)), sum(c.isdigit() for c in cleaned) / chars,
        sum(c.isupper() for c in cleaned) / chars,
        (cleaned.count("(") + cleaned.count(")")) / chars,
        text.count("\n") / chars,
    ], dtype=np.float64)


def style_features_batch(texts: List[str]) -> np.ndarray:
    return np.stack([style_features(t) for t in texts])
