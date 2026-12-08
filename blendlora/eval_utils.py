"""
Shared data loaders and metrics for all evaluation / training / analysis scripts.

load_examples(name) returns a list of {docs: [(title, text)], question, answers: [...], task: "qa"|"sum"}.
Datasets: iirc / iirc_train (our new benchmark, build_iirc.py), musique, 2wiki, hotpotqa, nq,
cb_musique / cb_wikimqa / samsum (CacheBlend's evaluation inputs), and the screened candidates
mhrag, wikihop, cqa, quoref (+ their _train splits).
Metrics: best_subspan_em (accuracy), SQuAD word-F1, Rouge-L (same as CacheBlend utils.compute_rl),
wikihop_em, mhrag_em.
"""
import ast, collections, json, os, re, string
from typing import Dict, List

DATA = os.environ.get("DATA_DIR", "/root/blendlora/data")
CB_INPUTS = "/root/cacheblend_repro/CacheBlend/inputs"
MAX_SEG = 40

# ---------------- metrics ----------------
def normalize_answer(s: str) -> str:  # SQuAD normalisation
    def remove_articles(t): return re.sub(r"\b(a|an|the)\b", " ", t)
    def white_space_fix(t): return " ".join(t.split())
    def remove_punc(t): return "".join(ch for ch in t if ch not in set(string.punctuation))
    return white_space_fix(remove_articles(remove_punc(s.lower())))

def best_subspan_em(prediction: str, ground_truths: List[str]) -> float:  # Liu et al. 2023 (lost in the middle)
    n = normalize_answer(prediction)
    for gt in ground_truths:
        if normalize_answer(gt).lower() in n.lower():
            return 1.0
    return 0.0

def wikihop_em(prediction: str, ground_truths: List[str], candidates: List[str]) -> float:
    """the candidate mentioned earliest in the response (longest on ties) must equal the gold"""
    p = " " + normalize_answer(prediction) + " "
    best = None
    for c in candidates:
        i = p.find(" " + normalize_answer(c) + " ")
        if i >= 0 and (best is None or (i, -len(c)) < best[0]): best = ((i, -len(c)), c)
    return float(best is not None and normalize_answer(best[1]) in {normalize_answer(g) for g in ground_truths})


def mhrag_em(prediction: str, ground_truths: List[str]) -> float:
    """MultiHopRAG: yes/no golds -> first yes/no word of the prediction must match
    (plain substring match would count "no" inside "not ..." / "know"); other golds -> best_subspan_em."""
    g = normalize_answer(ground_truths[0]).lower()
    if g in ("yes", "no"):
        for w in normalize_answer(prediction).lower().split():
            if w in ("yes", "no"):
                return float(w == g)
        return 0.0
    return best_subspan_em(prediction, ground_truths)

def f1_word(pred: str, gold: str) -> float:
    pt, gt = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common = collections.Counter(pt) & collections.Counter(gt)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    pr, rc = ns / len(pt), ns / len(gt)
    return 2 * pr * rc / (pr + rc)

_rouge = None
def rouge_l(pred: str, gold: str) -> float:  # same as CacheBlend utils.compute_rl
    global _rouge
    if _rouge is None:
        from rouge_score import rouge_scorer
        _rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return _rouge.score(gold, pred)["rougeL"].fmeasure

# ---------------- data adapters -> {docs:[(title,text)], question, answers:[...], task} ----------------
def _lit(x):
    return ast.literal_eval(x) if isinstance(x, str) else x

def load_examples(name: str, sample: int = 0, limit: int = 0, pos: int = 0) -> List[Dict]:
    """sample: random subset (seed 0), applied before limit; pos: NQ gold-document position."""
    out = []
    if name in ("iirc", "iirc_train"):
        for l in open(f"{DATA}/iirc/{'iirc_test' if name == 'iirc' else name}.jsonl"):
            e = json.loads(l)
            out.append(dict(docs=[tuple(d) for d in e["docs"]], question=e["question"], answers=e["answers"],
                            task="qa", qtype=e["qtype"]))
        return _subset(out, sample, limit)
    if name in ("quoref", "quoref_train"):
        for l in open(f"{DATA}/quoref/{'quoref_test' if name == 'quoref' else name}.jsonl"):
            e = json.loads(l)
            out.append(dict(docs=[tuple(d) for d in e["docs"]], question=e["question"], answers=e["answers"],
                            task="qa", qtype=e["qtype"]))
        return _subset(out, sample, limit)
    if name in ("cqa", "cqa_train"):
        for l in open(f"{DATA}/concurrentqa/{'cqa_test' if name == 'cqa' else name}.jsonl"):
            e = json.loads(l)
            out.append(dict(docs=[tuple(d) for d in e["docs"]], question=e["question"], answers=e["answers"],
                            task="qa", qtype=e["qtype"]))
        return _subset(out, sample, limit)
    if name.startswith("wikihop"):
        fn = {"wikihop": "wikihop_test", "wikihop_train": "wikihop_train",
              "wikihop_open": "wikihop_open_test", "wikihop_open_train": "wikihop_open_train"}[name]
        for l in open(f"{DATA}/wikihop/{fn}.jsonl"):
            e = json.loads(l)
            out.append(dict(docs=[tuple(d) for d in e["docs"]], question=e["question"], answers=e["answers"],
                            candidates=e["candidates"], task="qa", qtype=e["qtype"]))
        return _subset(out, sample, limit)
    if name in ("mhrag", "mhrag_train", "mhrag_k20"):
        fn = {"mhrag": "mhrag_test", "mhrag_train": "mhrag_train", "mhrag_k20": "mhrag_test_k20"}[name]
        for l in open(f"{DATA}/multihoprag/{fn}.jsonl"):
            e = json.loads(l)
            out.append(dict(docs=[tuple(d) for d in e["docs"]], question=e["question"], answers=e["answers"],
                            task="qa", qtype=e["qtype"]))
    elif name == "musique":
        for l in open(f"{DATA}/musique/musique_ans_v1.0_dev.jsonl"):
            e = json.loads(l)
            out.append(dict(docs=[(q["title"], q["paragraph_text"]) for q in e["paragraphs"]],
                            question=e["question"], answers=[e["answer"]], task="qa"))
    elif name == "hotpotqa":
        import pandas as pd
        df = pd.read_parquet(f"{DATA}/hotpotqa/distractor/validation-00000-of-00001.parquet")
        for _, r in df.iterrows():
            c = r["context"]
            out.append(dict(docs=[(t, "".join(s)) for t, s in zip(c["title"], c["sentences"])],
                            question=r["question"], answers=[r["answer"]], task="qa"))
    elif name == "2wiki":
        for e in json.load(open(f"{DATA}/2wiki/dev.json")):
            ctx = e["context"]
            out.append(dict(docs=[(ctx[j][0], " ".join(ctx[j][1])) for j in range(0, 10)],
                            question=e["question"], answers=[e["answer"]], task="qa"))
    elif name == "nq":
        for l in open(f"{DATA}/nq/nq-open-10_0.jsonl"):
            e = json.loads(l)
            docs = [(e["ctxs"][x]["title"], e["ctxs"][x]["text"]) for x in range(10)]
            g = docs.pop(0); docs.insert(pos, g)
            out.append(dict(docs=docs, question=e["question"], answers=e["answers"], task="qa"))
        out = out[:500]
    elif name in ("cb_musique", "cb_wikimqa"):
        f = "musique_s.json" if name == "cb_musique" else "wikimqa_s.json"
        for e in json.load(open(f"{CB_INPUTS}/{f}")):
            ans = _lit(e["answers"])
            ans = [a for x in ans for a in (x if isinstance(x, list) else [x])]
            out.append(dict(docs=[(c["title"], c["text"]) for c in _lit(e["ctxs"])],
                            question=e["question"], answers=ans, task="qa"))
    elif name == "samsum":
        for e in json.load(open(f"{CB_INPUTS}/samsum.json")):
            texts = [c["text"] for c in _lit(e["ctxs"])]
            # SAMSum has 10-92 few-shot examples; consecutive examples are packed into <=MAX_SEG
            # segments (same chunking for all methods).
            if len(texts) > MAX_SEG:
                k = -(-len(texts) // MAX_SEG)
                texts = ["".join(texts[i:i + k]) for i in range(0, len(texts), k)]
            out.append(dict(docs=[("", t) for t in texts],
                            question=e["question"], answers=_lit(e["answers"]), task="sum"))
    return _subset(out, sample, limit)


def _subset(out, sample, limit):
    """random subset (seed 0) of `sample` examples, then the first `limit`."""
    if sample and sample < len(out):
        import random
        idx = sorted(random.Random(0).sample(range(len(out)), sample))
        out = [dict(o, orig_idx=k) for k, o in zip(idx, (out[k] for k in idx))]
    if limit:
        out = out[:limit]
    return out
