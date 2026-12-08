"""
Build the ConcurrentQA benchmark (Arora et al. 2022; HotpotQA-style multi-hop over Wikipedia + Enron emails;
not used in the CacheBlend paper).

  * gold = the 2 supporting passages ("sp") of each question (full passage, all sentences)
  * passage pool = every unique sp passage in train+dev+test (by title); distractors = BM25 top passages for
    the question (gold excluded), filled up to K=10; order shuffled per question
  * test = 500 from the official test split (seed 0); train = 3000 from the train split (seed 0)
  * email passages (title like e123_p4) are shown with title "Email", wiki passages with their title
"""
import json, math, random, re, collections

D = "/root/blendlora/data/concurrentqa"
K = 10
load = lambda f: [json.loads(l) for l in open(f"{D}/{f}") if l.strip()]
splits = {s: load(f"CQA_{s}_all.json") for s in ("train", "dev", "test")}
tokz = lambda s: re.findall(r"[a-z0-9]+", s.lower())
pool = {}
for s in splits.values():
    for q in s:
        for p in q["sp"]: pool.setdefault(p["title"], " ".join(p["sents"]))
titles = list(pool); idx = {t: i for i, t in enumerate(titles)}
toks = [tokz(pool[t]) for t in titles]
N = len(titles); avgdl = sum(map(len, toks)) / N
df = collections.Counter(w for tk in toks for w in set(tk))
idf = {w: math.log(1 + (N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
inv = collections.defaultdict(list)
for j, tk in enumerate(toks):
    for w, f in collections.Counter(tk).items(): inv[w].append((j, f))


def bm25(q):
    sc = collections.defaultdict(float); k1, b = 1.5, 0.75
    for w in set(tokz(q)):
        for j, f in inv.get(w, ()):
            sc[j] += idf[w] * f * (k1 + 1) / (f + k1 * (1 - b + b * len(toks[j]) / avgdl))
    return sorted(sc, key=lambda j: -sc[j])


show = lambda t: "Email" if re.fullmatch(r"e\d+_p\d+", t) else t


def conv(qi, q):
    gold = [idx[p["title"]] for p in q["sp"]]
    gold = list(dict.fromkeys(gold))
    sel = gold + [j for j in bm25(q["question"]) if j not in gold][:K - len(gold)]
    random.Random(qi).shuffle(sel)
    return dict(docs=[(show(titles[j]), pool[titles[j]]) for j in sel], question=q["question"],
                answers=[q["answer"]], task="qa", qtype=q["type"], domain=q["domain"],
                gold_pos=[sel.index(j) for j in gold])


print("pool", N, {k: len(v) for k, v in splits.items()})
for split, n, name in (("test", 500, "cqa_test"), ("train", 3000, "cqa_train")):
    qs = splits[split][:]; random.Random(0).shuffle(qs)
    out = [conv(i, q) for i, q in enumerate(qs[:n])]
    with open(f"{D}/{name}.jsonl", "w") as f:
        for e in out: f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(name, len(out), collections.Counter(e["qtype"] for e in out), collections.Counter(str(e["domain"]) for e in out).most_common(4))
