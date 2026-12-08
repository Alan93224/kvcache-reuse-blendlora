"""Cheap probe: KL(full || method) of the next-token distribution at the last prompt token, mean over N samples.
Uses samples [500:500+N] of the dataset ordering (disjoint from the 500-sample eval sets where possible)."""
import sys, torch, statistics
DS, MODEL, BOS, N, METHODS = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5].split(",")
sys.path.insert(0, "/root/blendlora")
import eval_utils as KE
from transformers import AutoTokenizer, AutoModelForCausalLM
from kvreuse import Engine, build_pieces
tok = AutoTokenizer.from_pretrained("/root/blendlora/models/Llama-3.2-1B-Instruct")
m = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
e = Engine(m); allx = KE.load_examples(DS, pos=4)
exs = allx[-N:]   # tail of the dataset (NQ: 500 total -> overlaps; noted)
KL = {mt: [] for mt in METHODS}; AG = {mt: 0 for mt in METHODS}
for ex in exs:
    p = build_pieces(ex, tok)
    _, _, lf, _ = e.prefill(p, "full"); pf = lf.log_softmax(-1)
    for mt in METHODS:
        _, _, l, _ = e.prefill(p, mt, chunk_bos=bool(BOS)); pl = l.log_softmax(-1)
        KL[mt].append((pf.exp() * (pf - pl)).sum().item()); AG[mt] += int(l.argmax() == lf.argmax())
print(f"== {DS} {MODEL.split('/')[-1]} n={len(exs)}")
for mt in sorted(METHODS, key=lambda x: statistics.mean(KL[x])):
    print(f"  {mt:14s} KL {statistics.mean(KL[mt]):.3f}  top1-agree {AG[mt]/len(exs):.2f}")
