"""
Build the WikiHop benchmark (QAngaroo, Welbl et al. 2018; not used in the CacheBlend paper).

  * query "relation subject" -> natural question "What is the <relation> of <subject>?" + candidate list
  * each support document = one chunk (natural multi-document setting, docs order as given)
  * filter: 4-20 supports, <=2500 words total, <=15 candidates (keeps prompts ~1-4k tokens)
  * test = 500 from the official validation split (seed 0); train = 3000 from the train split (seed 0)
  * metric (wikihop_em): the candidate mentioned earliest in the response must equal the gold answer
"""
import json, random, pandas as pd

D = "/root/blendlora/data/wikihop"


def conv(r):
    rel, *subj = r["query"].split()
    subj, rel = " ".join(subj), rel.replace("_", " ")
    cands = list(r["candidates"])
    q = (f"What is the {rel} of {subj}? Choose one of the following options: " + "; ".join(cands) +
         ". Answer with the option only.")
    return dict(docs=[("Wikipedia", s) for s in r["supports"]], question=q, answers=[r["answer"]],
                candidates=cands, task="qa", qtype=rel, id=r["id"])


def ok(r):
    return 4 <= len(r["supports"]) <= 20 and sum(len(s.split()) for s in r["supports"]) <= 2500 and len(r["candidates"]) <= 15


for split, n, name in (("validation", 500, "wikihop_test"), ("train", 3000, "wikihop_train")):
    d = pd.read_parquet(f"{D}/wikihop/{split}-00000-of-00001.parquet")
    rows = [conv(r) for _, r in d.iterrows() if ok(r)]
    random.Random(0).shuffle(rows)
    with open(f"{D}/{name}.jsonl", "w") as f:
        for e in rows[:n]: f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(split, "eligible", len(rows), "written", min(n, len(rows)))
