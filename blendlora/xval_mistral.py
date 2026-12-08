"""
Cross-validation: our HF CacheBlend (kvreuse.Engine) vs the original vllm_blend, in CacheBlend's OWN setting
(Mistral-7B-Instruct-v0.2, CacheBlend inputs/*.json, same prompts / chunking / metric as example/blend_*.py).
Reference numbers (vllm_blend, our earlier repro, /root/cacheblend_repro/REPRO.md):
  musique (ratio 0.16 default)  F1 blend 0.284 / full 0.280 ; ratio 0.05 -> 0.237
  wikimqa (ratio 0.18)          F1 blend 0.234 / full 0.239
  samsum  (ratio 0.18)          RL blend 0.390 / full 0.391

Fidelity to example/blend_*.py:
  * chunk 0 = BOS + [INST] + prefix_prompt (exact prefix); each doc encoded alone after BOS, BOS dropped;
  * QA: the question chunk q_ids+[/INST] is CACHED like a doc, only its LAST token is fresh (suffix_len=1);
    samsum: the question chunk is the suffix (fresh) and middle examples are dropped above 3400 tokens;
  * greedy, 32 (QA) / 128 (samsum) new tokens; first line; F1 = CacheBlend's tokenizer-based compute_f1;
  * selection: layer 0 all tokens, layer 1 top-r by ||dV||^2 over all non-suffix tokens (as vllm_blend).
"""
import argparse, json, sys, time
from itertools import chain
import torch

sys.path.insert(0, "/root/blendlora")
sys.path.insert(0, "/root/cacheblend_repro/CacheBlend/example")
import kvreuse
from kvreuse import Engine
from utils import normalize_question, build_qa_prompt, build_fewshot_prompt, compute_f1, compute_rl
from transformers import AutoTokenizer, AutoModelForCausalLM

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True, choices=["musique", "wikimqa", "samsum"])
p.add_argument("--methods", default="full,blend:0.16")
p.add_argument("--limit", type=int, default=0)
p.add_argument("--out", required=True)
a = p.parse_args()

MP = "/root/cacheblend_repro/models/Mistral-7B-Instruct-v0.2"
tok = AutoTokenizer.from_pretrained(MP)
model = AutoModelForCausalLM.from_pretrained(MP, torch_dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
kvreuse.BOS = tok.bos_token_id  # engine's BOS for isolated chunk encoding (Mistral: 1)
eng = Engine(model)

PROMPTS = {
    "musique": ("You will be asked a question after reading several passages. Please directly answer the question based on the given passages. Do NOT repeat the question. The answer should be within 5 words..\nPassages:\n",
                "\n\nAnswer the question directly based on the given passages. Do NOT repeat the question. The answer should be within 5 words. \nQuestion:"),
    "wikimqa": ("Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n",
                "\n\nAnswer the question based on the given passages. Answer the question within 5 words. Do NOT repeat the question or output any other words. Question: "),
    "samsum": ("Summarize the dialogue into a few short sentences. The following are some examples.\n\n", None),
}
data = json.load(open(f"/root/cacheblend_repro/CacheBlend/inputs/{ 'musique_s' if a.dataset=='musique' else 'wikimqa_s' if a.dataset=='wikimqa' else 'samsum'}.json"))
if a.limit: data = data[:a.limit]
enc = lambda s: tok.encode(s)[1:]
prefix_prompt, query_prompt = PROMPTS[a.dataset]


def pieces_for(ex):
    if a.dataset == "samsum":
        docs, q = build_fewshot_prompt(ex)
        d_ids = [enc(d) for d in docs]
        while len(list(chain.from_iterable(d_ids))) > 3400:
            del d_ids[int(len(d_ids) / 2)]
        if not d_ids: return None
        pre = [tok.bos_token_id] + enc(prefix_prompt)
        return [(pre, "prefix")] + [(d, "doc") for d in d_ids] + [(enc(q), "fresh")]
    docs, q = build_qa_prompt(ex, query_prompt)
    pre = [tok.bos_token_id, 733, 16289, 28793] + enc(prefix_prompt)
    qs = enc(q) + [733, 28748, 16289, 28793]
    return [(pre, "prefix")] + [(enc(d), "doc") for d in docs] + [(qs[:-1], "doc"), (qs[-1:], "fresh")]


@torch.no_grad()
def gen(pieces, m, max_new):
    ids, cache, logits, st = eng.prefill(pieces, m, chunk_bos=True)
    cache.crop(len(ids) - 1)
    inp = torch.tensor([ids], device=eng.dev)
    out = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), past_key_values=cache, use_cache=True,
                         do_sample=False, num_beams=1, max_new_tokens=max_new, eos_token_id=tok.eos_token_id,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, len(ids):], skip_special_tokens=True), st


methods = a.methods.split(",")
agg = {m: dict(score=0., ttft=0., frac=0.) for m in methods}
fo = open(a.out + ".jsonl", "w"); n = 0; t0 = time.time()
for i, ex in enumerate(data):
    pcs = pieces_for(ex)
    if pcs is None: continue
    n += 1; rec = dict(idx=i)
    for m in methods:
        r, st = gen(pcs, m, 128 if a.dataset == "samsum" else 32)
        if a.dataset == "samsum":
            r = r.lstrip("\n").split("\n")[0]
            s = max(compute_rl(r, g) for g in ex["answers"])
        elif a.dataset == "wikimqa":
            s = max(compute_f1(r, g[0], tok) for g in ex["answers"])
        else:
            s = max(compute_f1(r, g, tok) for g in ex["answers"])
        agg[m]["score"] += s; agg[m]["ttft"] += st["ttft_s"]; agg[m]["frac"] += st["recompute_frac"]
        rec[m] = dict(response=r, score=s, ttft_s=st["ttft_s"], n_tokens=st["n_tokens"])
    fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); fo.flush()
    if n % 25 == 1:
        print(f"[{n}/{len(data)}] {time.time()-t0:.0f}s " + " | ".join(
            f"{m}: {v['score']/n:.3f} ttft={v['ttft']/n*1000:.0f}ms" for m, v in agg.items()), flush=True)
summ = dict(vars(a), n=n, seconds=time.time() - t0, metric="RougeL" if a.dataset == "samsum" else "F1(CacheBlend)",
            results={m: {k: v / n for k, v in d.items()} for m, d in agg.items()})
json.dump(summ, open(a.out + ".summary.json", "w"), indent=1)
print("SUMMARY", json.dumps(summ))
