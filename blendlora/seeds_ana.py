import json, sys, statistics as S
import eval_utils as KE
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/root/blendlora/models/Llama-3.2-1B-Instruct")
L = lambda f: [json.loads(l) for l in open(f)]
base = L("results/W_probe_iirc_base.jsonl"); F = [x["full"]["acc"] for x in base]; C = [x["concat"]["acc"] for x in base]
def t32(x, m):
    return KE.best_subspan_em(tok.decode(tok(x[m]["response"], add_special_tokens=False)["input_ids"][:32]), x["answers"])
import math
def p(a, b):
    w = sum(x > y for x, y in zip(a, b)); l = sum(x < y for x, y in zip(a, b)); n = w + l
    return 1.0 if n == 0 else math.erfc((abs(w - l) - 1) / math.sqrt(n) / math.sqrt(2))
acc32, acc200 = [], []
for f in ["results/I_qlora_iirc.jsonl", "results/I_qlora_iirc_s1.jsonl", "results/I_qlora_iirc_s2.jsonl"]:
    r = L(f); a = [t32(x, "concat") for x in r]
    acc32.append(100 * S.mean(a)); acc200.append(100 * S.mean(x["concat"]["acc"] for x in r))
    print(f, "@32 %.1f  @200 %.1f  vs concat p=%.4f  vs full p=%.4f  gap closed %.0f%%" % (acc32[-1], acc200[-1], p(a, C), p(a, F), 100 * (S.mean(a) - S.mean(C)) / (S.mean(F) - S.mean(C))))
print("mean@32 %.1f ± %.1f   mean@200 %.1f ± %.1f" % (S.mean(acc32), S.stdev(acc32), S.mean(acc200), S.stdev(acc200)))
