"""
Train a StyleGAN-face detector (EfficientNet-B0) on TheKernel01/140k-Real-and-Fake-Faces.

Train/val come from ONE train shard (disjoint samples); the evaluation holdout
(data/holdout/faces, from the TEST split) is never touched here.
Augmentation: random 224 crop of the native 256px image, horizontal flip, random JPEG recompression
(so the detector does not rely on pristine-PNG artefacts only).
Output: checkpoints/face_detector.pt  {state_dict, platt:{a,b}, val_auc}

Run: python -m training.train_face_detector [--n 3000 --epochs 4]
"""
import argparse
import io
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from models.image_classifier import EfficientNetB0DeepfakeClassifier

REPO = "TheKernel01/140k-Real-and-Fake-Faces"
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def jpeg(img: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=q)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


class Faces(Dataset):
    def __init__(self, blobs, labels, train):
        self.blobs, self.labels, self.train = blobs, labels, train
        self.crop = T.RandomCrop(224) if train else T.CenterCrop(224)
        self.post = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.blobs)

    def __getitem__(self, i):
        img = Image.open(io.BytesIO(self.blobs[i])).convert("RGB")
        if self.train:
            if random.random() < 0.4:
                img = jpeg(img, random.randint(55, 95))
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
        return self.post(self.crop(img)), self.labels[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--val", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()
    random.seed(0); torch.manual_seed(0)

    df = pd.read_parquet(hf_hub_download(REPO, "data/train-00000-of-00006.parquet", repo_type="dataset"))
    parts_tr, parts_va = [], []
    for lab in (0, 1):
        sub = df[df["label"] == lab].sample(n=a.n + a.val, random_state=5)
        parts_tr.append(sub.iloc[: a.n]); parts_va.append(sub.iloc[a.n:])
    tr, va = pd.concat(parts_tr), pd.concat(parts_va)
    blobs = lambda d: [x["bytes"] for x in d["image"]]
    dl_tr = DataLoader(Faces(blobs(tr), tr["label"].tolist(), True), batch_size=a.bs, shuffle=True, num_workers=0)
    dl_va = DataLoader(Faces(blobs(va), va["label"].tolist(), False), batch_size=64)
    del df

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = EfficientNetB0DeepfakeClassifier(pretrained=True, unfreeze_blocks_from=2, num_classes=2).to(dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * len(dl_tr))
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    lossf = nn.CrossEntropyLoss()

    def evaluate():
        model.eval(); ps, ys = [], []
        with torch.no_grad():
            for x, y in dl_va:
                with torch.autocast(dev, enabled=dev == "cuda"):
                    lg = model(x.to(dev)).float()
                ps.append((lg[:, 1] - lg[:, 0]).cpu().numpy()); ys.append(y.numpy())
        return np.concatenate(ps), np.concatenate(ys)

    best = 0.0
    for ep in range(a.epochs):
        model.train()
        for i, (x, y) in enumerate(dl_tr):
            x, y = x.to(dev), y.to(dev)
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = lossf(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            if i % 50 == 0:
                print(f"ep{ep} it{i}/{len(dl_tr)} loss {loss.item():.3f}", flush=True)
        z, y = evaluate()
        auc = roc_auc_score(y, z)
        print(f"== epoch {ep} val AUC {auc:.4f} acc {((z > 0) == y).mean():.4f}", flush=True)
        if auc >= best:
            best = auc
            platt = LogisticRegression().fit(z.reshape(-1, 1), y)
            torch.save({"state_dict": model.state_dict(),
                        "platt": {"a": float(platt.coef_[0, 0]), "b": float(platt.intercept_[0])},
                        "val_auc": float(auc)}, ROOT / "checkpoints" / "face_detector.pt")
            print("saved", flush=True)


if __name__ == "__main__":
    main()
