"""Score candidate HF image detectors on the image holdout (same 150+150 sample as run_holdout_eval)."""
import random, sys, json
from pathlib import Path
import numpy as np, torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from transformers import AutoImageProcessor, AutoModelForImageClassification

ROOT = Path(__file__).resolve().parent.parent
items = []
for lab, d in ((0, "real"), (1, "ai")):
    fs = sorted((ROOT / "data/holdout/images" / d).iterdir()); random.Random(1).shuffle(fs)
    items += [(lab, f) for f in fs[:150]]
dev = "cuda" if torch.cuda.is_available() else "cpu"
out = {}
for mid in sys.argv[1:]:
    try:
        proc = AutoImageProcessor.from_pretrained(mid); m = AutoModelForImageClassification.from_pretrained(mid).to(dev).eval()
    except Exception as e:
        print(mid, "LOAD FAIL", str(e)[:100]); continue
    id2 = {int(k): v.lower() for k, v in m.config.id2label.items()}
    ai_idx = [k for k, v in id2.items() if any(t in v for t in ("ai", "artificial", "fake", "synthetic", "gen")) and "real" not in v and "human" not in v]
    if len(ai_idx) != 1: print(mid, "ambiguous labels", id2); continue
    ys, ps = [], []
    for lab, f in items:
        try:
            im = Image.open(f).convert("RGB")
            with torch.no_grad():
                lg = m(**proc(images=im, return_tensors="pt").to(dev)).logits.float()
            ps.append(float(torch.softmax(lg, -1)[0, ai_idx[0]])); ys.append(lab)
        except Exception:
            pass
    ys, ps = np.array(ys), np.array(ps)
    print(f"{mid:50s} labels={id2} n={len(ys)} AUC={roc_auc_score(ys, ps):.3f} acc@.5={((ps>=.5)==ys).mean():.3f} FPR={(ps[ys==0]>=.5).mean():.3f} TPR={(ps[ys==1]>=.5).mean():.3f}", flush=True)
    out[mid] = {"y": ys.tolist(), "p": ps.tolist()}
    del m; torch.cuda.empty_cache()
json.dump(out, open(ROOT / "evaluation" / "candidates_raw.json", "w"))
