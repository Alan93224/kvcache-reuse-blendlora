"""
Build the new-dataset benchmark from MultiHopRAG (Tang & Yang 2024; not used in the CacheBlend paper).

  * null_query (answer "Insufficient information.") removed -> 2255 queries
  * every corpus article split into ~150-word passages (no overlap)
  * gold passages: for each evidence item, the passage of that article (matched by url) with the
    highest word overlap with the evidence "fact"
  * distractors: BM25 top passages for the query (gold excluded), filled up to K=10 passages
  * passage order shuffled per query (seed = query index)
  * split (seed 0): 500 test / rest train (questions disjoint; articles shared - same corpus)
"""
import json, math, random, re, collections

D = "/root/blendlora/data/multihoprag"
import os
K, W = int(os.environ.get("K", "10")), 150
qs = [q for q in json.load(open(f"{D}/MultiHopRAG.json")) if q["question_type"] != "null_query"]
corpus = json.load(open(f"{D}/corpus.json"))
tokz = lambda s: re.findall(r"[a-z0-9]+", s.lower())

P = []  # (url, title, text)
for a in corpus:
    w = a["body"].split()
    for i in range(0, len(w), W):
        P.append((a["url"], a["title"], " ".join(w[i:i + W])))
by_url = collections.defaultdict(list)
for j, p in enumerate(P): by_url[p[0]].append(j)
toks = [tokz(p[2]) for p in P]
df = collections.Counter(t for tk in toks for t in set(tk))
N = len(P); avgdl = sum(map(len, toks)) / N
idf = {t: math.log(1 + (N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
tfs = [collections.Counter(tk) for tk in toks]


def bm25(q):
    qt = set(tokz(q)); k1, b = 1.5, 0.75
    sc = []
    for j in range(N):
        tf, dl = tfs[j], len(toks[j]); s = 0.0
        for t in qt:
            f = tf.get(t)
            if f: s += idf[t] * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avgdl))
        sc.append(s)
    return sc


out, miss = [], 0
for qi, q in enumerate(qs):
    gold = []
    for ev in q["evidence_list"]:
        cand = by_url.get(ev["url"], [])
        if not cand: miss += 1; continue
        ft = set(tokz(ev["fact"]))
        j = max(cand, key=lambda c: len(ft & set(toks[c])))
        if j not in gold: gold.append(j)
    sc = bm25(q["query"])
    order = sorted(range(N), key=lambda j: -sc[j])
    sel = gold[:K] + [j for j in order if j not in gold][: max(0, K - len(gold))]
    random.Random(qi).shuffle(sel)
    out.append(dict(docs=[(P[j][1], P[j][2]) for j in sel], question=q["query"], answers=[q["answer"]],
                    task="qa", qtype=q["question_type"], n_gold=len(gold),
                    gold_pos=[sel.index(j) for j in gold]))
random.Random(0).shuffle(out)
test, train = out[:500], out[500:]
for name, part in ((("test", test), ("train", train)) if K == 10 else ((f"test_k{K}", test),)):
    with open(f"{D}/mhrag_{name}.jsonl", "w") as f:
        for e in part: f.write(json.dumps(e, ensure_ascii=False) + "\n")
print("queries", len(out), "test", len(test), "train", len(train), "evidence w/o article", miss)
print("test qtypes", collections.Counter(e["qtype"] for e in test))
print("test answers", collections.Counter(e["answers"][0] for e in test).most_common(6))
print("mean gold", sum(e["n_gold"] for e in out) / len(out))
