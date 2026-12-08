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
C = {"full": [ta(x, "full") for x in base], "concat": [ta(x, "concat") for x in base], "CB15": [ta(x, "blend:0.15") for x in base]}
for f, m, k in [("results/I_base_blend05_iirc.jsonl", "blend:0.05", "CB05"),
                ("results/I_blendlora_iirc.jsonl", "blend:0.15", "BL15_s0"),
                ("results/I_blendlora_iirc_s1.jsonl", "blend:0.15", "BL15_s1"),
                ("results/I_blendlora_iirc_s2.jsonl", "blend:0.15", "BL15_s2"),
                ("results/I_blendlora05_iirc.jsonl", "blend:0.05", "BL05train_at05"),
                ("results/I_blendlora_at05_iirc.jsonl", "blend:0.05", "BL15train_at05"),
                ("results/I_qlora_iirc.jsonl", "concat", "LoRAconcat_s0")]:
    r = L(f); assert [x["idx"] for x in r] == idx, f
    C[k] = [ta(x, m) for x in r]; C[k + "@200"] = [x[m]["acc"] for x in r]
for k, v in C.items(): print(f"{k:22s} {100*S.mean(v):5.1f}")
s = [100 * S.mean(C[f"BL15_s{i}"]) for i in range(3)]
print("BL15 3 seeds mean %.1f std %.1f" % (S.mean(s), S.stdev(s)))
gap = 100 * (S.mean(C["full"]) - S.mean(C["CB15"]))
print("gap closed per seed", [round((x - 100 * S.mean(C["CB15"])) / gap * 100) for x in s])
for a, b in [("BL15_s0", "CB15"), ("BL15_s1", "CB15"), ("BL15_s2", "CB15"), ("BL15_s1", "full"), ("BL15_s2", "full"), ("BL15_s0", "full"),
             ("CB05", "CB15"), ("CB05", "concat"), ("CB05", "full"),
             ("BL05train_at05", "CB05"), ("BL05train_at05", "CB15"), ("BL05train_at05", "full"),
             ("BL15train_at05", "CB05"), ("BL15train_at05", "full"), ("BL05train_at05", "BL15_s0")]:
    p, w, l = p_sign(C[a], C[b]); print(f"{a} vs {b}: p={p:.4f} ({w}/{l})")
