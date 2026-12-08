"""
Stage C: unified comparison  — same model / data / prompt / metric, different KV-reuse methods.

  python stagec_eval.py --model_path models/Llama-3.2-1B-Instruct --dataset cb_musique \
      --methods full,concat,blend:0.05,blend:0.15 --chunk_bos 1 --out results/C_base_cbmusique

Data loading / metrics are imported from eval_utils.py.
Doc chunks are encoded (isolated) inside every prefill call; this offline cost is excluded from TTFT.
TTFT here = cache assembly (RoPE re-rotation) + online computation up to the first token's logits,
with KV already in GPU memory (same convention as the CacheBlend repo).
"""
import argparse, json, os, sys, time
import torch

sys.path.insert(0, "/root/blendlora")
p = argparse.ArgumentParser()
p.add_argument("--model_path", required=True)
p.add_argument("--dataset", required=True)
p.add_argument("--methods", default="full,concat,blend:0.05,blend:0.15")
p.add_argument("--chunk_bos", type=int, default=1)
p.add_argument("--sample", type=int, default=0)
p.add_argument("--limit", type=int, default=0)
p.add_argument("--pos", type=int, default=0, help="NQ gold position")
p.add_argument("--max_new_tokens", type=int, default=200)
p.add_argument("--out", required=True)
a = p.parse_args()

import eval_utils as KE
from transformers import AutoTokenizer, AutoModelForCausalLM
from kvreuse import Engine, build_pieces, generate

tok = AutoTokenizer.from_pretrained("/root/blendlora/models/Llama-3.2-1B-Instruct")
model = AutoModelForCausalLM.from_pretrained(a.model_path, torch_dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
eng = Engine(model)
exs = KE.load_examples(a.dataset, sample=a.sample, limit=a.limit, pos=a.pos)
methods = a.methods.split(",")
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
fo = open(a.out + ".jsonl", "w")
agg = {m: dict(acc=0., f1=0., rougeL=0., ttft=0., frac=0.) for m in methods}
t0 = time.time()
for i, ex in enumerate(exs):
    pieces = build_pieces(ex, tok)
    rec = dict(idx=ex.get("orig_idx", i), answers=ex["answers"])
    for m in methods:
        r, st = generate(eng, tok, pieces, m, chunk_bos=bool(a.chunk_bos), max_new_tokens=a.max_new_tokens)
        s = dict(response=r, ttft_s=st["ttft_s"], recompute_frac=st["recompute_frac"], n_tokens=st["n_tokens"])
        if ex["task"] == "qa":
            s["acc"] = KE.wikihop_em(r, ex["answers"], ex["candidates"]) if a.dataset.startswith("wikihop") else (KE.mhrag_em if a.dataset.startswith("mhrag") else KE.best_subspan_em)(r, ex["answers"]); s["f1"] = max(KE.f1_word(r, g) for g in ex["answers"])
            agg[m]["acc"] += s["acc"]; agg[m]["f1"] += s["f1"]
        else:
            s["rougeL"] = max(KE.rouge_l(r, g) for g in ex["answers"]); agg[m]["rougeL"] += s["rougeL"]
        agg[m]["ttft"] += st["ttft_s"]; agg[m]["frac"] += st["recompute_frac"]
        rec[m] = s
    fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); fo.flush()
    if i % 25 == 0:
        n = i + 1
        print(f"[{n}/{len(exs)}] {time.time()-t0:.0f}s " + " | ".join(
            f"{m}: acc={v['acc']/n:.3f} f1={v['f1']/n:.3f} rl={v['rougeL']/n:.3f} ttft={v['ttft']/n*1000:.0f}ms"
            for m, v in agg.items()), flush=True)
n = len(exs)
summ = dict(vars(a), n=n, seconds=time.time() - t0,
            results={m: {k: v / n for k, v in d.items()} for m, d in agg.items()})
json.dump(summ, open(a.out + ".summary.json", "w"), indent=1)
print("SUMMARY", json.dumps(summ))
