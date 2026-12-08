"""Isolated TTFT benchmark (prefill only, GPU must be otherwise idle). Median over samples, after warmup."""
import sys, json, time, statistics, torch
DS, MODEL, BOS, N, METHODS = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split(",")
sys.path.insert(0, "/root/blendlora")
import eval_utils as KE
from transformers import AutoTokenizer, AutoModelForCausalLM
from kvreuse import Engine, build_pieces
tok = AutoTokenizer.from_pretrained("/root/blendlora/models/Llama-3.2-1B-Instruct")
m = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
e = Engine(m); exs = KE.load_examples(DS, sample=500 if DS in ("musique", "nq") else 0, pos=4)[:N]
T = {mt: [] for mt in METHODS}; F = {mt: [] for mt in METHODS}; lens = []
for i, ex in enumerate(exs):
    p = build_pieces(ex, tok)
    for mt in METHODS:
        _, _, _, st = e.prefill(p, mt, chunk_bos=bool(BOS))
        if i >= 3: T[mt].append(st["ttft_s"] * 1000); F[mt].append(st["recompute_frac"])
    if i >= 3: lens.append(st["n_tokens"])
print(f"== {DS} {MODEL.split('/')[-1]} n={len(lens)} tokens median={statistics.median(lens):.0f}")
base = statistics.median(T["full"]) if "full" in T else None
for mt in METHODS:
    md = statistics.median(T[mt])
    print(f"  {mt:12s} TTFT median {md:7.1f} ms  frac {statistics.mean(F[mt]):.3f}" + (f"  speedup vs full {base/md:5.2f}x" if base else ""))
