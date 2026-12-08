import json, sys, torch
sys.path.insert(0, "/root/blendlora")
from transformers import AutoTokenizer, AutoModelForCausalLM
from kvreuse import Engine, build_pieces

M = sys.argv[1] if len(sys.argv) > 1 else "/root/blendlora/models/Llama-3.2-1B-Instruct"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
tok = AutoTokenizer.from_pretrained("/root/blendlora/models/Llama-3.2-1B-Instruct")
model = AutoModelForCausalLM.from_pretrained(M, torch_dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
eng = Engine(model)
exs = []
for l in open("/root/blendlora/data/musique/musique_ans_v1.0_dev.jsonl"):
    e = json.loads(l)
    exs.append(dict(docs=[(p["title"], p["paragraph_text"]) for p in e["paragraphs"]], question=e["question"],
                    answers=[e["answer"]], task="qa"))
    if len(exs) >= N: break

# 1) engine 'full' == HF forward
pieces = build_pieces(exs[0], tok)
ids, _, lg, st = eng.prefill(pieces, "full")
with torch.no_grad():
    ref = model(torch.tensor([ids]).cuda(), num_logits_to_keep=1).logits[0, -1].float()
print("[1] full vs HF: max|dlogit| =", (lg - ref).abs().max().item(), "argmax same:", lg.argmax().item() == ref.argmax().item())
# 2) blend:1.0 == full
_, _, lg2, st2 = eng.prefill(pieces, "blend:1.0")
print("[2] blend:1.0 vs full: max|dlogit| =", (lg2 - lg).abs().max().item(), "recompute_frac", st2["recompute_frac"])
_, _, lg3, st3 = eng.prefill(pieces, "concat")
_, _, lg4, st4 = eng.prefill(pieces, "blend:0.15")
print("    concat recompute_frac %.3f, blend:0.15 recompute_frac %.3f, |d| vs full: concat %.2f blend %.2f" % (
    st3["recompute_frac"], st4["recompute_frac"], (lg3 - lg).abs().max(), (lg4 - lg).abs().max()))
