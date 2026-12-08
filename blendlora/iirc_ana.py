import json, sys, math, statistics as S
import eval_utils as KE
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/root/blendlora/models/Llama-3.2-1B-Instruct")
L = lambda f: [json.loads(l) for l in open(f)]
base = L("results/W_probe_iirc_base.jsonl")
def trunc_acc(rec, m, n=32):
    r = rec[m]["response"]; ids = tok(r, add_special_tokens=False)["input_ids"][:n]
    return KE.best_subspan_em(tok.decode(ids), rec["answers"])
cols = {"base full": [x["full"]["acc"] for x in base], "base concat": [x["concat"]["acc"] for x in base],
        "base blend.15": [x["blend:0.15"]["acc"] for x in base]}
for f, m, name in [("results/I_qlora_iirc.jsonl", "concat", "LoRA-iirc concat"), ("results/I_qlora_iirc.jsonl", "blend:0.15", "LoRA-iirc +blend.15"),
                   ("results/I_qlora_mus_iirc.jsonl", "concat", "LoRA-musique concat")]:
    r = L(f); assert [x["idx"] for x in r] == [x["idx"] for x in base]
    cols[name + " @32"] = [trunc_acc(x, m) for x in r]
    cols[name + " @200"] = [x[m]["acc"] for x in r]
def p_sign(a, b):
    w = sum(x > y for x, y in zip(a, b)); l = sum(x < y for x, y in zip(a, b)); n = w + l
    if n == 0: return 1.0
    z = (abs(w - l) - 1) / math.sqrt(n); return math.erfc(z / math.sqrt(2))
F, C = cols["base full"], cols["base concat"]
for k, v in cols.items():
    print(f"{k:28s} {100*S.mean(v):5.1f}   vs concat p={p_sign(v, C):.4f}   vs full p={p_sign(v, F):.4f}")
