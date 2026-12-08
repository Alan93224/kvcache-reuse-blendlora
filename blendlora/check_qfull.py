import sys, torch
sys.path.insert(0, "/root/blendlora")
from transformers import AutoTokenizer, AutoModelForCausalLM
from kvreuse import Engine, build_pieces
import eval_utils as KE
tok = AutoTokenizer.from_pretrained("models/Llama-3.2-1B-Instruct")
m = AutoModelForCausalLM.from_pretrained("models/Llama-3.2-1B-Instruct", torch_dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
e = Engine(m); ex = KE.load_examples("cb_musique")[0]; p = build_pieces(ex, tok)
_, _, lf, _ = e.prefill(p, "full")
for meth in ["concat", "kvs:1:1", "kvs:0.8:1", "kvs:1:0.5", "carve"]:
    _, _, l, st = e.prefill(p, meth)
    print(meth, "max|dlogit| %.3f" % (l - lf).abs().max().item(), bool(l.argmax() == lf.argmax()), "frac %.3f" % st["recompute_frac"])
# overlap between selections
ids = [t for x, _ in p for t in x]; qs = len(ids) - len(p[-1][0])
sq = e.qfull_scores(ids, qs, len(ids))[:qs]
print("qfull score: top1%% mass %.3f, first-token mass %.3f" % (sq.topk(max(1, qs // 100)).values.sum() / sq.sum(), sq[0] / sq.sum()))
