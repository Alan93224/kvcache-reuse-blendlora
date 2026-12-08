"""Upper-ish estimate for LEARNED per-layer scaling: greedy coordinate descent on per-layer (T_l, a_l)
minimising mean KL(full||method) on TRAIN samples, then report KL on held-out TEST samples."""
import sys, torch, statistics
DS, MODEL, BOS, NTR, NTE = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
sys.path.insert(0, "/root/blendlora")
import eval_utils as KE
from transformers import AutoTokenizer, AutoModelForCausalLM
from kvreuse import Engine, build_pieces
tok = AutoTokenizer.from_pretrained("/root/blendlora/models/Llama-3.2-1B-Instruct")
m = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
e = Engine(m); allx = KE.load_examples(DS, pos=4)
tr, te = allx[-(NTR + NTE):-NTE], allx[-NTE:]
def prep(xs):
    out = []
    for ex in xs:
        p = build_pieces(ex, tok); _, _, lf, _ = e.prefill(p, "full"); out.append((p, lf.log_softmax(-1)))
    return out
TR, TE = prep(tr), prep(te)
def kl(data, T, A):
    meth = "kvsl:" + "_".join(f"{x:g}" for x in T) + ":" + "_".join(f"{x:g}" for x in A)
    r = []
    for p, pf in data:
        _, _, l, _ = e.prefill(p, meth, chunk_bos=bool(BOS)); pl = l.log_softmax(-1)
        r.append((pf.exp() * (pf - pl)).sum().item())
    return statistics.mean(r)
nl = e.nl; T = [1.0] * nl; A = [1.0] * nl
base_tr, base_te = kl(TR, T, A), kl(TE, T, A)
best = base_tr
for rnd in range(2):
    for li in range(nl):
        for which, cands in (("A", [0.3, 0.5, 0.7, 0.85, 1.0, 1.2]), ("T", [0.8, 0.9, 1.0, 1.1, 1.25])):
            cur = (A if which == "A" else T)[li]; bestv = cur
            for c in cands:
                if c == cur: continue
                (A if which == "A" else T)[li] = c; v = kl(TR, T, A)
                if v < best: best, bestv = v, c
            (A if which == "A" else T)[li] = bestv
    print(f"round {rnd}: train KL {base_tr:.3f} -> {best:.3f} | test KL {base_te:.3f} -> {kl(TE, T, A):.3f}", flush=True)
print("T", T); print("A", A)
