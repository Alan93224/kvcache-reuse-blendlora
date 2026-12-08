import json, re
import numpy as np
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("/root/blendlora/models/Llama-3.2-1B-Instruct")
D = "/opt/blendlora/data"
for name in ["dureader", "multifieldqa_zh", "qasper", "multifieldqa_en", "qmsum", "gov_report", "vcsum", "narrativeqa"]:
    rows = [json.loads(l) for l in open(f"{D}/longbench/data/{name}.jsonl")]
    L = [len(tok(r["context"], add_special_tokens=False)["input_ids"]) for r in rows]
    nd = [len(re.findall(r"文章\d+|Passage \d+", r["context"])) for r in rows]
    print(f"{name:16s} n={len(rows)} lang={rows[0]['language']} ctx_tok mean={np.mean(L):.0f} p50={np.median(L):.0f} "
          f"p90={np.percentile(L, 90):.0f} max={max(L)} | doc-markers mean={np.mean(nd):.1f} | "
          f"q={rows[0]['input'][:50]!r} ans={str(rows[0]['answers'])[:50]}")
print(repr(json.loads(open(f"{D}/longbench/data/dureader.jsonl").readline())["context"][:200]))
q = json.load(open(f"{D}/multihoprag/MultiHopRAG.json"))
c = json.load(open(f"{D}/multihoprag/corpus.json"))
types = sorted(set(x["question_type"] for x in q))
print("MultiHopRAG queries", len(q), "corpus", len(c), list(q[0].keys()),
      {t: sum(1 for x in q if x["question_type"] == t) for t in types})
ev = [len(x["evidence_list"]) for x in q]
print("evidence per query mean %.2f max %d" % (np.mean(ev), max(ev)))
el = [len(tok(e["fact"], add_special_tokens=False)["input_ids"]) for x in q[:300] for e in x["evidence_list"]]
print("evidence fact tokens mean %.0f" % np.mean(el))
bl = [len(tok(d["body"], add_special_tokens=False)["input_ids"]) for d in c[:300]]
print("corpus article tokens mean %.0f p90 %.0f" % (np.mean(bl), np.percentile(bl, 90)))
print(q[0]["query"][:200], "->", q[0]["answer"])
