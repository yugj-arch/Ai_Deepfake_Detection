"""
Build a multi-domain, multi-generator corpus for AI-text detection.

Human:   IMDB reviews, AG News articles, HC3 human answers.
AI:      ChatGPT answers (HC3) + local instruct LLMs (Qwen2.5-1.5B and Qwen2.5-0.5B)
         prompted from the SAME topics as the human samples, so topic/length are matched
         and the detector cannot cheat on subject matter.

Output: data/corpus/corpus.jsonl  rows {text,label,domain,generator}
Run:    python -m training.build_text_corpus [--n 600]
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from huggingface_hub import hf_hub_download

OUT = ROOT / "data" / "corpus"
OUT.mkdir(parents=True, exist_ok=True)


def load_parquet(repo, pattern_hint):
    from huggingface_hub import HfApi
    files = [s.rfilename for s in HfApi().dataset_info(repo).siblings
             if s.rfilename.endswith(".parquet") and pattern_hint in s.rfilename]
    return pd.read_parquet(hf_hub_download(repo, files[0], repo_type="dataset"))


def clean(t):
    t = re.sub(r"<br\s*/?>", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def human_pools(n, rng):
    pools = {}
    imdb = load_parquet("stanfordnlp/imdb", "train")
    rev = [clean(t) for t in imdb["text"]]
    rev = [t for t in rev if 60 <= len(t.split()) <= 260]
    rng.shuffle(rev)
    pools["review"] = rev[:n]
    news = load_parquet("fancyzhx/ag_news", "train")
    art = [clean(t) for t in news["text"]]
    art = [t for t in art if len(t.split()) >= 30]
    rng.shuffle(art)
    pools["news"] = art[:n]
    return pools


def prompt_for(domain, human_text):
    words = human_text.split()
    seed = " ".join(words[:12])
    if domain == "review":
        return f"Write a movie review of about {rng_len()} words. It should be about a film like this one that begins: \"{seed}\""
    return f"Write a short news article of about {rng_len()} words on the same subject as this opening: \"{seed}\""


_lenrng = random.Random(1)
def rng_len():
    return _lenrng.choice([80, 120, 160, 200])


def generate(model_id, prompts, max_new=230, bs=12):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).cuda().eval()
    outs = []
    for i in range(0, len(prompts), bs):
        batch = prompts[i:i + bs]
        chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=True) for p in batch]
        enc = tok(chats, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=0.8,
                               top_p=0.95, pad_token_id=tok.eos_token_id)
        outs += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  {model_id}: {len(outs)}/{len(prompts)}", flush=True)
    del model
    torch.cuda.empty_cache()
    return [clean(o) for o in outs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    a = ap.parse_args()
    rng = random.Random(0)
    rows = []

    pools = human_pools(a.n, rng)
    for dom, texts in pools.items():
        rows += [{"text": t, "label": 0, "domain": dom, "generator": "human"} for t in texts]

    # HC3 (human + ChatGPT), across its sub-domains
    hc3 = []
    with open(ROOT / "data" / "hc3" / "all.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            for t in d["human_answers"][:1]:
                hc3.append({"text": clean(t), "label": 0, "domain": "hc3_" + d["source"], "generator": "human"})
            for t in d["chatgpt_answers"][:1]:
                hc3.append({"text": clean(t), "label": 1, "domain": "hc3_" + d["source"], "generator": "chatgpt"})
    hc3 = [r for r in hc3 if len(r["text"].split()) >= 30]
    rng.shuffle(hc3)
    rows += hc3[: 2 * a.n]

    for gen_name, model_id in [("qwen1.5b", "Qwen/Qwen2.5-1.5B-Instruct"), ("qwen0.5b", "Qwen/Qwen2.5-0.5B-Instruct")]:
        for dom, texts in pools.items():
            prompts = [prompt_for(dom, t) for t in texts[: a.n // 2]]
            outs = generate(model_id, prompts)
            rows += [{"text": o, "label": 1, "domain": dom, "generator": gen_name}
                     for o in outs if len(o.split()) >= 30]

    with open(OUT / "corpus.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    df = pd.DataFrame(rows)
    print(df.groupby(["domain", "generator"]).size())


if __name__ == "__main__":
    main()
