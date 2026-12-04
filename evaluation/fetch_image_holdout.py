"""Download an out-of-training image holdout (AI art vs real art) into data/holdout/images/{ai,real}.
Source: Hemg/AI-Generated-vs-Real-Images-Datasets (web-scraped; labels come from folder names)."""
import shutil
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

REPO = "Hemg/AI-Generated-vs-Real-Images-Datasets"
OUT = Path(__file__).resolve().parent.parent / "data" / "holdout" / "images"
files = [s.rfilename for s in HfApi().dataset_info(REPO).siblings]
for folder, cls in (("AiArtData/AiArtData/", "ai"), ("RealArt/RealArt/", "real")):
    (OUT / cls).mkdir(parents=True, exist_ok=True)
    for f in [f for f in files if f.startswith(folder)]:
        dst = OUT / cls / Path(f).name
        if dst.exists():
            continue
        try:
            shutil.copy(hf_hub_download(REPO, f, repo_type="dataset"), dst)
        except Exception as e:
            print("skip", f, e)
    print(cls, len(list((OUT / cls).iterdir())))
