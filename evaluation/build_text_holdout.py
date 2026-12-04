"""Build an out-of-training text holdout -> data/holdout/text.jsonl {text,label,domain,generator}.
Human: CNN/DailyMail articles (not in detector training: IMDB, AG News, HC3).
AI:    SmolLM2-360M-Instruct (a generator the detector never saw), topic-matched to the human lead.
Run: python evaluation/build_text_holdout.py [--n 150]"""
import argparse, json, random, re
from pathlib import Path
import pandas as pd
import torch
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = Path(__file__).resolve().parent.parent / "data" / "holdout"
OUT.mkdir(parents=True, exist_ok=True)
GEN = "HuggingFaceTB/SmolLM2-360M-Instruct"

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=150); n = ap.parse_args().n
repo = "abisee/cnn_dailymail"
f = next(s.rfilename for s in HfApi().dataset_info(repo).siblings if s.rfilename.endswith(".parquet") and "validation" in s.rfilename)
df = pd.read_parquet(hf_hub_download(repo, f, repo_type="dataset"))
clean = lambda t: re.sub(r"\s+", " ", re.sub(r"^.*?\(CNN\)\s*(--)?\s*", "", t[:3000])).strip()
arts = [clean(a) for a in df["article"]]
arts = [" ".join(a.split()[:180]) for a in arts if len(a.split()) >= 120]
random.Random(7).shuffle(arts)
human = arts[:n]

dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(GEN); lm = AutoModelForCausalLM.from_pretrained(GEN, torch_dtype=torch.float32).to(dev).eval()
tok.padding_side = "left"
rows = [{"text": h, "label": 0, "domain": "news", "generator": "human"} for h in human]
prompts = [tok.apply_chat_template([{"role": "user", "content": f"Write a news article of about 150 words on this topic: {' '.join(h.split()[:14])}"}], tokenize=False, add_generation_prompt=True) for h in human]
for i in range(0, n, 8):
    enc = tok(prompts[i:i + 8], return_tensors="pt", padding=True).to(dev)
    with torch.no_grad():
        o = lm.generate(**enc, max_new_tokens=230, do_sample=True, temperature=0.8, top_p=0.95, pad_token_id=tok.eos_token_id)
    for t in tok.batch_decode(o[:, enc.input_ids.shape[1]:], skip_special_tokens=True):
        t = re.sub(r"\s+", " ", t).strip()
        if len(t.split()) >= 60:
            rows.append({"text": t, "label": 1, "domain": "news", "generator": "smollm2-360m"})
    print(i, flush=True)
(OUT / "text.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
print("human", sum(r["label"] == 0 for r in rows), "ai", sum(r["label"] == 1 for r in rows))
