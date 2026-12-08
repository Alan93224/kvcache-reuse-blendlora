import json, sys, math, statistics as S
sys.path.insert(0, "/root/blendlora")
import eval_utils as KE
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/root/blendlora/models/Llama-3.2-1B-Instruct")
L = lambda f: [json.loads(l) for l in open("/root/blendlora/" + f)]
def ta(rec, m, n=32):
    ids = tok(rec[m]["response"], add_special_tokens=False)["input_ids"][:n]
    return KE.best_subspan_em(tok.decode(ids), rec["answers"])
def p_sign(a, b):
    w = sum(x > y for x, y in zip(a, b)); l = sum(x < y for x, y in zip(a, b)); n = w + l
    if n == 0: return 1.0, 0, 0
    z = (abs(w - l) - 1) / math.sqrt(n); return math.erfc(z / math.sqrt(2)), w, l
base = L("results/W_probe_iirc_base.jsonl"); idx = [x["idx"] for x in base]
C = {"base full": [x["full"]["acc"] for x in base], "base concat": [x["concat"]["acc"] for x in base],
     "base blend.15 (CacheBlend)": [x["blend:0.15"]["acc"] for x in base]}
for f, m, name in [("results/I_qlora_iirc.jsonl", "concat", "LoRA(concat-trained) concat"),
                   ("results/I_qlora_iirc.jsonl", "blend:0.15", "LoRA(concat-trained) +blend.15"),
                   ("results/I_blendlora_iirc.jsonl", "blend:0.15", "BlendLoRA +blend.15"),
                   ("results/I_blendlora_iirc.jsonl", "concat", "BlendLoRA concat")]:
    r = L(f); assert [x["idx"] for x in r] == idx, f
    C[name] = [ta(x, m) for x in r]
for k, v in C.items(): print(f"{k:34s} @32 {100*S.mean(v):5.1f}")
B = "BlendLoRA +blend.15"
for o in ["base blend.15 (CacheBlend)", "base full", "base concat", "LoRA(concat-trained) concat", "LoRA(concat-trained) +blend.15"]:
    p, w, l = p_sign(C[B], C[o]); print(f"{B} vs {o}: p={p:.4f} win {w} lose {l}")
p, w, l = p_sign(C["BlendLoRA concat"], C["base concat"]); print(f"BlendLoRA concat vs base concat: p={p:.4f} win {w} lose {l}")
