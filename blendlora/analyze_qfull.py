"""Does Q-full's selection have a pattern usable WITHOUT a full prefill?
For each sample (budget r = 5% of reused doc tokens):
  gold_share   : share of doc tokens that belong to gold/supporting docs (= random baseline)
  qfull_gold   : share of Q-full's top-r tokens lying in gold docs
  qfull_mass_gold : share of Q-full score mass on gold docs
  edge_recall  : |Q-full top-r ∩ EPIC first-tokens set| / |top-r|
  qpic_recall  : |Q-full top-r ∩ qpic top-r| / |top-r|   (qpic = question attention over the CONCAT cache: deployable)
  rand_recall  : r (expected overlap of a random set)
  doc_hit      : does qpic's highest-mass doc == Q-full's highest-mass doc
"""
import sys, json, math, random, torch
DS, MODEL, BOS, N = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
POS = 4
sys.path.insert(0, "/root/blendlora")
import eval_utils as KE
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.llama.modeling_llama import repeat_kv
from kvreuse import Engine, build_pieces

tok = AutoTokenizer.from_pretrained("/root/blendlora/models/Llama-3.2-1B-Instruct")
m = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
e = Engine(m)
exs = KE.load_examples(DS, sample=500, pos=POS)[:N]

# gold docs
if DS == "nq":
    golds = [{POS} for _ in exs]
else:  # musique: supporting paragraphs from raw file, same sample indices
    raw = [json.loads(l) for l in open(f"{KE.DATA}/musique/musique_ans_v1.0_dev.jsonl")]
    golds = [{j for j, p in enumerate(raw[x["orig_idx"]]["paragraphs"]) if p["is_supporting"]} for x in exs]


@torch.no_grad()
def qpic_scores(pieces):
    """question-token attention computed over the CONCAT (per-chunk) cache: what a deployable selector sees."""
    ids, kinds, bounds = [], [], []
    for p_ids, kind in pieces:
        bounds.append((len(ids), len(ids) + len(p_ids), kind)); ids += list(p_ids); kinds += [kind] * len(p_ids)
    L = len(ids); dev = e.dev
    ck = [torch.zeros(1, e.nkv, L, e.hd, device=dev, dtype=e.dtype) for _ in range(e.nl)]
    cv = [torch.zeros_like(ck[0]) for _ in range(e.nl)]
    pre_end = bounds[0][1]
    ks, vs = e.encode_chunk(ids[:pre_end], bos=False)
    for li in range(e.nl): ck[li][:, :, :pre_end] = ks[li]; cv[li][:, :, :pre_end] = vs[li]
    for s, t, kind in bounds[1:]:
        if kind == "doc":
            ks, vs = e.encode_chunk(ids[s:t], bos=bool(BOS))
            for li in range(e.nl): ck[li][:, :, s:t] = ks[li]; cv[li][:, :, s:t] = vs[li]
    pos = torch.arange(L, device=dev); cs = e.cos_sin(pos)
    fresh = torch.tensor([k == "fresh" for k in kinds], device=dev); sel = fresh.nonzero()[:, 0]
    qs, qe, _ = bounds[-1]; qloc = (sel >= qs).nonzero()[:, 0]
    h = e.m.embed_tokens(torch.tensor(ids, device=dev)[sel])[None]
    score = torch.zeros(L, device=dev); g = e.nh // e.nkv
    mask = (pos[None, :] <= sel[:, None])[None, None]
    for li, layer in enumerate(e.m.layers):
        q, k, v = e.qkv(layer, h)
        c2 = (cs[0][:, :, sel], cs[1][:, :, sel]); q = e.rope(q, c2); k = e.rope(k, c2)
        K = e.rope(ck[li], cs).clone(); V = cv[li].clone(); K[:, :, sel] = k; V[:, :, sel] = v
        att = (q[:, :, qloc].float() @ repeat_kv(K, g).float().transpose(-1, -2)) / math.sqrt(e.hd)
        att = att.masked_fill(~mask[:, :, qloc], float("-inf")).softmax(-1)
        score += att.mean(dim=(0, 1, 2))
        h = e.finish(layer, h, q, K, V, mask=mask)
    return ids, bounds, score / e.nl


R = 0.05
agg = {k: 0.0 for k in ["gold_share", "qfull_gold", "qfull_mass_gold", "qpic_gold", "edge_recall", "qpic_recall", "rand_recall", "doc_hit"]}
for i, ex in enumerate(exs):
    pieces = build_pieces(ex, tok)
    ids, bounds, sp = qpic_scores(pieces)
    qs, qe, _ = bounds[-1]
    sf = e.qfull_scores(ids, qs, qe)
    docs = [(s, t) for s, t, k in bounds if k == "doc"]
    doc_tok = torch.cat([torch.arange(s, t) for s, t in docs]).to(e.dev)
    gold_tok = torch.cat([torch.arange(*docs[j]) for j in golds[i]]).to(e.dev) if golds[i] else doc_tok[:0]
    n = max(1, int(len(doc_tok) * R))
    top_f = set(doc_tok[sf[doc_tok].topk(n).indices].tolist())
    top_p = set(doc_tok[sp[doc_tok].topk(n).indices].tolist())
    gset = set(gold_tok.tolist())
    # EPIC set with the same budget: first ceil(n/#docs) tokens of each doc
    kfirst = -(-n // len(docs)); edge = {s + j for s, t in docs for j in range(min(kfirst, t - s))}
    mass_doc_f = torch.stack([sf[s:t].sum() for s, t in docs]); mass_doc_p = torch.stack([sp[s:t].sum() for s, t in docs])
    agg["gold_share"] += len(gset) / len(doc_tok)
    agg["qfull_gold"] += len(top_f & gset) / n
    agg["qpic_gold"] += len(top_p & gset) / n
    agg["qfull_mass_gold"] += (sf[gold_tok].sum() / sf[doc_tok].sum()).item() if len(gset) else 0
    agg["edge_recall"] += len(top_f & edge) / n
    agg["qpic_recall"] += len(top_f & top_p) / n
    agg["rand_recall"] += R
    agg["doc_hit"] += float(mass_doc_f.argmax() == mass_doc_p.argmax())
print(f"== {DS} model={MODEL.split('/')[-1]} n={len(exs)} budget={R}")
for k, v in agg.items():
    print(f"  {k:16s} {v/len(exs):.3f}")
