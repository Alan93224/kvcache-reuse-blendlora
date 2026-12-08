"""
Build the chunked-Quoref benchmark (Quoref, Dasigi et al. 2019 - coreference-heavy reading comprehension;
not used in the CacheBlend paper).

  * each Wikipedia passage is split at sentence boundaries into ~W=60-word chunks (RAG-style chunking);
    every chunk = one document (title = article title), in original order
  * questions require resolving references that often span chunks -> tests what independent chunk
    encoding loses
  * test = 500 questions from the official validation split, <=2 per passage (seed 0);
    train = 3000 from the train split, <=1 per passage (seed 0); metric = best_subspan_em over answer texts
"""
import json, random, re, os, pandas as pd

D = "/root/blendlora/data/quoref"
W = int(os.environ.get("W", "60"))


def chunks(ctx):
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z\"(])", ctx.strip())
    out, cur = [], []
    for s in sents:
        cur.append(s)
        if sum(len(x.split()) for x in cur) >= W: out.append(" ".join(cur)); cur = []
    if cur:
        if out and sum(len(x.split()) for x in cur) < W // 3: out[-1] += " " + " ".join(cur)
        else: out.append(" ".join(cur))
    return out


for split, n, per, name in (("validation", 500, 2, "quoref_test"), ("train", 3000, 1, "quoref_train")):
    d = pd.read_parquet(f"{D}/default/{split}/0000.parquet").sample(frac=1, random_state=0)
    cnt, out = {}, []
    for _, r in d.iterrows():
        if cnt.get(r["context"], 0) >= per: continue
        cnt[r["context"]] = cnt.get(r["context"], 0) + 1
        out.append(dict(docs=[(r["title"], c) for c in chunks(r["context"])], question=r["question"],
                        answers=sorted(set(r["answers"]["text"].tolist())), task="qa", qtype="quoref"))
        if len(out) == n: break
    with open(f"{D}/{name}.jsonl", "w") as f:
        for e in out: f.write(json.dumps(e, ensure_ascii=False) + "\n")
    nc = [len(e["docs"]) for e in out]
    print(name, len(out), "chunks/q mean", sum(nc) / len(nc), "min", min(nc), "max", max(nc))
