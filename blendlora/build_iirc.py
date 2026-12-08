"""
Build the IIRC benchmark (Ferguson et al. 2020, incomplete-information reading comprehension over linked
Wikipedia articles; not used in the CacheBlend paper).

  * keep span-answer questions (value / binary / none dropped)
  * docs = main passage (title = article title) + the evidence snippets the answerer selected from linked
    articles (title = linked article) + BM25 distractor snippets from the pool of all linked-article
    snippets of the split (gold excluded), up to K=10 docs; order shuffled per question
  * test = official dev split (all span questions, up to 500, seed 0); train = up to 3000 from train split
  * metric = best_subspan_em over answer span texts
"""
import json, math, random, re, collections

D = "/root/blendlora/data/iirc"
K = 10
tokz = lambda s: re.findall(r"[a-z0-9]+", s.lower())


def build(split, n, name):
    ps = json.load(open(f"{D}/voidful/{split}.json"))
    pool = {}
    for p in ps:
        for q in p["questions"]:
            for c in q["context"]:
                if c["passage"] != "main": pool.setdefault((c["passage"], c["text"].strip()), None)
    keys = list(pool); idx = {k: i for i, k in enumerate(keys)}
    toks = [tokz(k[1]) for k in keys]; N = len(keys); avgdl = sum(map(len, toks)) / N
    df = collections.Counter(w for tk in toks for w in set(tk))
    idf = {w: math.log(1 + (N - c + 0.5) / (c + 0.5)) for w, c in df.items()}
    inv = collections.defaultdict(list)
    for j, tk in enumerate(toks):
        for w, f in collections.Counter(tk).items(): inv[w].append((j, f))

    def bm25(q):
        sc = collections.defaultdict(float)
        for w in set(tokz(q)):
            for j, f in inv.get(w, ()): sc[j] += idf[w] * f * 2.5 / (f + 1.5 * (0.25 + 0.75 * len(toks[j]) / avgdl))
        return sorted(sc, key=lambda j: -sc[j])

    out = []
    for p in ps:
        for q in p["questions"]:
            if q["answer"]["type"] != "span": continue
            gold = list(dict.fromkeys(idx[(c["passage"], c["text"].strip())] for c in q["context"] if c["passage"] != "main"))
            if not gold: continue
            gold = gold[:K - 1]
            sel = gold + [j for j in bm25(q["question"]) if j not in gold][:K - 1 - len(gold)]
            docs = [(keys[j][0], keys[j][1]) for j in sel] + [(p["title"], p["text"])]
            random.Random(len(out)).shuffle(docs)
            out.append(dict(docs=docs, question=q["question"], task="qa", qtype="iirc_span",
                            answers=sorted({s["text"] for s in q["answer"]["answer_spans"]})))
    random.Random(0).shuffle(out)
    out = out[:n]
    with open(f"{D}/{name}.jsonl", "w") as f:
        for e in out: f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(name, len(out), "pool", N, "words/q", sum(sum(len(d[1].split()) for d in e["docs"]) for e in out) / len(out))


build("dev", 500, "iirc_test")
build("train", 3000, "iirc_train")
