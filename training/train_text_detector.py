"""
Train + honestly evaluate the learned text detector on data/corpus/corpus.jsonl.

Features = GPT-2 surprisal + Binoculars-style cross-perplexity + stylometry.
Model    = gradient boosting with isotonic probability calibration.

Evaluation is out-of-distribution by construction (train never sees the held-out group):
  * random split (in-distribution reference)
  * hold out generator  qwen0.5b   (unseen LLM)
  * hold out generator  chatgpt    (unseen LLM family)
  * hold out domain     review     (unseen genre)
  * hold out domain     hc3_*      (unseen Q&A genre)
Final shipped model is refit on everything.

Run:  python -m training.train_text_detector
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data_pipeline.text_features import STYLE_FEATURE_NAMES, style_features_batch
from models.text_lm_features import LM_FEATURE_NAMES, LMFeatureExtractor

FEATURE_NAMES = LM_FEATURE_NAMES + STYLE_FEATURE_NAMES
CACHE = ROOT / "data" / "corpus" / "features.npz"


def featurize(lm, texts, bs=16):
    parts = []
    for i in range(0, len(texts), bs):
        parts.append(lm.features_batch(texts[i:i + bs]))
        if (i // bs) % 40 == 0:
            print(f"  featurized {i}/{len(texts)}", flush=True)
    return np.hstack([np.vstack(parts), style_features_batch(texts)])


def make_model():
    base = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_depth=4,
                                          l2_regularization=2.0, random_state=0)
    return CalibratedClassifierCV(base, method="isotonic", cv=4)


def score(name, y, p):
    acc = accuracy_score(y, (p >= 0.5).astype(int))
    auc = roc_auc_score(y, p) if len(set(y)) > 1 else float("nan")
    print(f"{name:42s} acc={acc:.3f} auc={auc:.3f} n={len(y)}", flush=True)
    return acc, auc


def balanced_eval(df, X, tr_mask, te_mask, name, cols=None):
    """Train on tr_mask, test on te_mask. Test is rebalanced so accuracy isn't a base-rate artifact."""
    Xc = X if cols is None else X[:, cols]
    m = make_model().fit(Xc[tr_mask], df.label[tr_mask])
    p = m.predict_proba(Xc[te_mask])[:, 1]
    y = df.label[te_mask].values
    # balance by weighted accuracy (mean of TPR and TNR)
    tpr = ((p >= 0.5) & (y == 1)).sum() / max(1, (y == 1).sum())
    tnr = ((p < 0.5) & (y == 0)).sum() / max(1, (y == 0).sum())
    auc = roc_auc_score(y, p) if len(set(y)) > 1 else float("nan")
    print(f"{name:46s} bal_acc={(tpr + tnr) / 2:.3f} TPR={tpr:.3f} TNR={tnr:.3f} auc={auc:.3f} "
          f"n={len(y)}", flush=True)
    return (tpr + tnr) / 2


def main():
    df = pd.read_json(ROOT / "data" / "corpus" / "corpus.jsonl", lines=True)
    df = df.drop_duplicates("text").reset_index(drop=True)
    print(df.groupby(["domain", "generator"]).size().to_string())

    if CACHE.exists() and len(np.load(CACHE)["X"]) == len(df):
        X = np.load(CACHE)["X"]
    else:
        lm = LMFeatureExtractor()
        X = featurize(lm, df.text.tolist())
        np.savez(CACHE, X=X)
    X = np.nan_to_num(X)

    rng = np.random.RandomState(0)
    rand_te = rng.rand(len(df)) < 0.2
    is_hc3 = df.domain.str.startswith("hc3_")
    print("\n=== Evaluation (train never sees held-out group) ===")
    balanced_eval(df, X, ~rand_te, rand_te, "random split (in-distribution)")
    # unseen generators: remove ALL their AI text from train; humans from same domain split by half
    for gen in ["qwen0.5b", "chatgpt"]:
        te = ((df.generator == gen) | ((df.label == 0) & rand_te)).values
        tr = ((df.generator != gen) & ~te).values
        balanced_eval(df, X, tr, te, f"unseen generator: {gen}")
    te = (df.domain == "review").values & (rng.rand(len(df)) < 1.0)
    balanced_eval(df, X, ~te, te, "unseen domain: movie reviews")
    te = is_hc3.values
    balanced_eval(df, X, ~te, te, "unseen domain: HC3 Q&A (ChatGPT)")
    te = (df.domain == "news").values
    balanced_eval(df, X, ~te, te, "unseen domain: news")

    nlm = len(LM_FEATURE_NAMES)
    print("\n=== Ablation on random split ===")
    balanced_eval(df, X, ~rand_te, rand_te, "LM+Binoculars only", cols=list(range(nlm)))
    balanced_eval(df, X, ~rand_te, rand_te, "stylometry only", cols=list(range(nlm, X.shape[1])))
    balanced_eval(df, X, ~rand_te, rand_te, "no Binoculars", cols=[i for i in range(X.shape[1]) if FEATURE_NAMES[i] not in ("lm_bino", "lm_xppl", "lm_perf_logprob", "lm_logprob_gap")])

    final = make_model().fit(X, df.label)
    out = ROOT / "checkpoints" / "text_detector.joblib"
    joblib.dump({"model": final, "feature_names": FEATURE_NAMES}, out)
    print("\nsaved", out)


if __name__ == "__main__":
    main()
