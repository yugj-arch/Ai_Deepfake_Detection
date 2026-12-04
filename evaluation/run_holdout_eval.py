"""
Honest holdout evaluation of the live backend pipeline.

Text : data/holdout/text.jsonl   (build_text_holdout.py; unseen domain + unseen generator)
Image: data/holdout/images/{ai,real}  (fetch_image_holdout.py; web AI art vs real art)

Reports per modality: AUC, accuracy at the 0.5 threshold, abstention rate (INCONCLUSIVE),
accuracy on decided samples only, false-positive rate (human/real flagged AI), and
the best-threshold accuracy to show how far calibration is from optimal.

Run: python evaluation/run_holdout_eval.py [--max-images 300] [--text] [--image]
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.metrics import roc_auc_score
import backend.main as bm


class _F:
    def __init__(self, b): self._b = b
    async def read(self): return self._b


def report(name, y, p, verdicts):
    y, p = np.array(y), np.array(p)
    pred = (p >= 0.5).astype(int)
    dec = np.array([v != "INCONCLUSIVE" for v in verdicts])
    vpred = np.array([1 if v == "AI" else 0 for v in verdicts])
    ths = np.linspace(0.05, 0.95, 91)
    best_t = max(ths, key=lambda t: ((p >= t).astype(int) == y).mean())
    print(f"\n=== {name}  (n={len(y)}: {int((y==0).sum())} human/real, {int((y==1).sum())} AI) ===")
    print(f" AUC                       {roc_auc_score(y, p):.3f}")
    print(f" accuracy @0.5             {(pred == y).mean():.3f}")
    print(f" TPR (AI caught)           {pred[y==1].mean():.3f}")
    print(f" FPR (human flagged AI)    {pred[y==0].mean():.3f}")
    print(f" abstain (INCONCLUSIVE)    {1 - dec.mean():.3f}")
    if dec.any():
        print(f" accuracy on decided       {(vpred[dec] == y[dec]).mean():.3f}   FPR decided {vpred[dec][y[dec]==0].mean() if (y[dec]==0).any() else float('nan'):.3f}")
    print(f" best threshold {best_t:.2f}      acc {((p >= best_t).astype(int) == y).mean():.3f}")
    return {"auc": roc_auc_score(y, p), "acc": float((pred == y).mean()), "fpr": float(pred[y == 0].mean())}


def eval_text():
    rows = [json.loads(l) for l in (ROOT / "data/holdout/text.jsonl").read_text(encoding="utf-8").splitlines()]
    y, p, v = [], [], []
    for i, r in enumerate(rows):
        res = asyncio.run(bm.predict_text(bm.TextAnalysisRequest(text=r["text"])))
        y.append(r["label"]); p.append(res.probabilities["AI_Generated"]); v.append(res.verdict)
        if i % 50 == 0: print("text", i, flush=True)
    json.dump({"y": y, "p": p}, open(ROOT / "evaluation" / "text_raw.json", "w"))
    return report("TEXT: CNN news vs SmolLM2-360M (unseen domain+generator)", y, p, v)


def eval_image(max_n, folder="images"):
    import random
    y, p, v, sigs = [], [], [], []
    items = []
    for lab, d in ((0, "real"), (1, "ai")):
        fs = sorted((ROOT / "data/holdout" / folder / d).iterdir())
        random.Random(1).shuffle(fs)
        items += [(lab, f) for f in fs[:max_n]]
    skipped = 0
    for i, (lab, f) in enumerate(items):
        try:
            res = asyncio.run(bm.predict_image(_F(f.read_bytes())))
        except Exception:
            skipped += 1
            continue
        y.append(lab); p.append(res.probabilities["AI_Generated"]); v.append(res.verdict); sigs.append(res.model_signals)
        if i % 50 == 0: print("img", i, flush=True)
    print("skipped undecodable:", skipped)
    for k in sorted({k for s_ in sigs for k in s_}):
        idx = [i for i, s_ in enumerate(sigs) if k in s_]
        print(f" signal AUC {k:22s} {roc_auc_score([y[i] for i in idx], [sigs[i][k] for i in idx]):.3f}")
    json.dump({"y": y, "p": p, "sigs": sigs}, open(ROOT / "evaluation" / f"{folder}_raw.json", "w"))
    title = "StyleGAN faces vs real FFHQ faces" if folder == "faces" else "web AI art vs real art"
    return report(f"IMAGE ({folder}): {title}", y, p, v)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-images", type=int, default=250)
    ap.add_argument("--text", action="store_true"); ap.add_argument("--image", action="store_true")
    ap.add_argument("--faces", action="store_true")
    a = ap.parse_args()
    both = not (a.text or a.image or a.faces)
    bm.initialize_engine()
    out = {}
    if a.text or both: out["text"] = eval_text()
    if a.image or both: out["image"] = eval_image(a.max_images)
    if a.faces or both: out["faces"] = eval_image(a.max_images, "faces")
    (ROOT / "evaluation" / "last_results.json").write_text(json.dumps(out, indent=2))
