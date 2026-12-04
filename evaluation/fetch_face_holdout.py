"""Fetch a face holdout (StyleGAN fakes vs real FFHQ photos) into data/holdout/faces/{ai,real}.
Source: TheKernel01/140k-Real-and-Fake-Faces, one test parquet shard (balanced sample per class).
Run: python evaluation/fetch_face_holdout.py [--n 150]"""
import argparse
import io
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

REPO = "TheKernel01/140k-Real-and-Fake-Faces"
OUT = Path(__file__).resolve().parent.parent / "data" / "holdout" / "faces"

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=150)
n = ap.parse_args().n

df = pd.read_parquet(hf_hub_download(REPO, "data/test-00000-of-00002.parquet", repo_type="dataset"))
print("columns:", list(df.columns), "rows:", len(df))
img_col = next(c for c in df.columns if df[c].iloc[0] is not None and isinstance(df[c].iloc[0], dict) and "bytes" in df[c].iloc[0])
lab_col = next(c for c in df.columns if c != img_col)
print("label values:", df[lab_col].value_counts().to_dict())

# README ClassLabel names: label 0 = real, 1 = fake (generator StyleGAN).
for lab, name in ((0, "real"), (1, "ai")):
    (OUT / name).mkdir(parents=True, exist_ok=True)
    sub = df[df[lab_col] == lab].sample(n=n, random_state=11)
    for i, row in enumerate(sub[img_col]):
        Image.open(io.BytesIO(row["bytes"])).convert("RGB").save(OUT / name / f"{name}_{i:03d}.png")
    print(name, len(list((OUT / name).iterdir())))
