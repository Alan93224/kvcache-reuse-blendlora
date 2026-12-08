"""
Plan 2 (Attuner-style): q_proj LoRA, distill full-attention teacher -> concat (PIC) student.

Student forward == kvreuse "concat" exactly (built from the same Engine primitives):
  prefix          : causal among itself, positions 0..
  doc chunk [s,e) : a sink BOS at position s-1 + doc tokens s..e-1; attends only own sink + own chunk (causal)
  fresh (question + gen prefix + answer) : attends prefix, all doc tokens (not sinks), earlier fresh
Teacher: same model with LoRA disabled, plain causal full attention over the plain prompt.
Loss: KL(teacher || student) over next-token distributions at fresh positions (question..answer).
LoRA weights merged into q_proj at the end -> plain HF model dir usable by stagec_eval.py.

usage: python train_qlora.py OUT_DIR N_TRAIN [rank] [lr] [accum]
"""
import json, math, random, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, "/root/blendlora")
from transformers import AutoTokenizer, AutoModelForCausalLM
from kvreuse import Engine, build_pieces, BOS

OUT, NTR = sys.argv[1], int(sys.argv[2])
RANK = int(sys.argv[3]) if len(sys.argv) > 3 else 16
LR = float(sys.argv[4]) if len(sys.argv) > 4 else 2e-4
ACC = int(sys.argv[5]) if len(sys.argv) > 5 else 8
ALPHA = 2 * RANK
LOSS_SCALE = 1024.0
import os
SEED = int(os.environ.get("SEED", "0"))      # LoRA init + data order
LOSS = os.environ.get("LOSS", "kl")          # kl: distill full teacher | ce: SFT on gold answer (student only)
TARGETS = os.environ.get("TARGETS", "q")
STUDENT = os.environ.get("STUDENT", "concat")  # concat | blend:<r> (CacheBlend-aware student)     # q: q_proj only | qkv: q_proj,k_proj,v_proj
torch.manual_seed(SEED)
print("SEED", SEED, "LOSS", LOSS, "TARGETS", TARGETS, "STUDENT", STUDENT, flush=True)

tok = AutoTokenizer.from_pretrained("/root/blendlora/models/Llama-3.2-1B-Instruct")
MODEL = os.environ.get("MODEL", "/root/blendlora/models/Llama-3.2-1B-Instruct")
CB = bool(int(os.environ.get("CHUNK_BOS", "1")))
print("MODEL", MODEL, "CHUNK_BOS", CB, flush=True)
model = AutoModelForCausalLM.from_pretrained(MODEL,
                                             torch_dtype=torch.float16, attn_implementation="sdpa").cuda()
model.requires_grad_(False)


class LoRA(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features, device="cuda") / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device="cuda"))
        self.s = alpha / r
        self.on = True

    def forward(self, x):
        y = self.base(x)
        if self.on:
            y = y + ((x.float() @ self.A.t()) @ self.B.t() * self.s).to(y.dtype)
        return y


loras, slots = [], []
for layer in model.model.layers:
    for nm in (["q_proj"] if TARGETS == "q" else ["q_proj", "k_proj", "v_proj"]):
        l = LoRA(getattr(layer.self_attn, nm), RANK, ALPHA)
        setattr(layer.self_attn, nm, l)
        loras.append(l); slots.append((layer.self_attn, nm))
params = [p for l in loras for p in (l.A, l.B)]
print("trainable params", sum(p.numel() for p in params), "=",
      f"{100 * sum(p.numel() for p in params) / 1.236e9:.3f}% of 1.24B", flush=True)
eng = Engine(model)


def set_lora(on):
    for l in loras: l.on = on


def layout(pieces, ans_ids):
    """returns plain ids, student ids/pos/mask, and index lists (teacher idx, student idx) of supervised positions"""
    pieces = list(pieces[:-1]) + [(list(pieces[-1][0]) + ans_ids, "fresh")]
    plain, s_ids, s_pos, kind, grp = [], [], [], [], []  # grp: chunk id for doc/sink tokens
    sup_t, sup_s = [], []
    for ci, (p_ids, k) in enumerate(pieces):
        g0 = len(plain)
        if k == "doc" and CB:
            s_ids.append(BOS); s_pos.append(g0 - 1); kind.append("sink"); grp.append(ci)
        for j, t in enumerate(p_ids):
            if k == "fresh" and ci == len(pieces) - 1:
                sup_t.append(len(plain)); sup_s.append(len(s_ids))
            plain.append(t); s_ids.append(t); s_pos.append(g0 + j); kind.append(k); grp.append(ci)
    T = len(s_ids)
    dev = "cuda"
    gid = torch.tensor(grp, device=dev)
    kd = {"prefix": 0, "doc": 1, "sink": 2, "fresh": 3}
    kt = torch.tensor([kd[k] for k in kind], device=dev)
    ar = torch.arange(T, device=dev)
    causal = ar[None, :] <= ar[:, None]
    qk, kk = kt[:, None], kt[None, :]
    same = gid[:, None] == gid[None, :]
    allow = torch.zeros(T, T, dtype=torch.bool, device=dev)
    allow |= (qk == 0) & (kk == 0)                                   # prefix -> prefix
    allow |= ((qk == 1) | (qk == 2)) & ((kk == 1) | (kk == 2)) & same  # doc/sink -> own chunk (+sink)
    allow |= (qk == 3) & (kk != 2)                                    # fresh -> everything but sinks
    allow &= causal
    mask = torch.zeros(T, T, dtype=torch.float16, device=dev).masked_fill(~allow, torch.finfo(torch.float16).min)
    # supervise next-token predictions inside fresh span (drop the last token: no target / not needed)
    ns = torch.tensor([i for i, k in enumerate(kind) if k != "sink"], device=dev)
    pf = torch.tensor([k == "fresh" for k in kind if k != "sink"], device=dev)
    return (torch.tensor(plain, device=dev), torch.tensor(s_ids, device=dev), torch.tensor(s_pos, device=dev),
            mask[None, None], sup_t[:-1], sup_s[:-1], ns, pf)


def run(ids, pos, mask, sel, grad):
    cs = eng.cos_sin(pos)
    h = eng.m.embed_tokens(ids)[None]

    def blk(layer, h):
        q, k, v = eng.qkv(layer, h)
        return eng.finish(layer, h, eng.rope(q, cs), eng.rope(k, cs), v, mask=mask, causal=mask is None)

    for layer in eng.m.layers:
        h = checkpoint(blk, layer, h, use_reentrant=False) if grad else blk(layer, h)
    return model.lm_head(eng.m.norm(h[0, sel])).float()


def run_kv(ids, pos, mask, grad):
    """concat-student forward (isolated chunks) returning per-layer K (no RoPE), V of every student token
    == the offline doc/prefix caches the engine builds, but computed with LoRA on and differentiable."""
    cs = eng.cos_sin(pos)
    h = eng.m.embed_tokens(ids)[None]

    def blk(layer, h):
        q, k, v = eng.qkv(layer, h)
        return eng.finish(layer, h, eng.rope(q, cs), eng.rope(k, cs), v, mask=mask), k, v

    ks, vs = [], []
    for layer in eng.m.layers:
        h, k, v = checkpoint(blk, layer, h, use_reentrant=False) if grad else blk(layer, h)
        ks.append(k); vs.append(v)
    return ks, vs


def run_blend(plain, ks, vs, ns, pf, ratio, sup, grad):
    """differentiable copy of Engine.prefill(method='blend:<ratio>'): layers 0-1 recompute all tokens,
    select top-ratio reused tokens by ||V1_fresh - V1_cached||^2 at layer 1 (no grad through selection),
    layers >=2 recompute only selected + fresh tokens over the cached K/V."""
    L = len(plain); pos = torch.arange(L, device="cuda"); cs_all = eng.cos_sin(pos)
    Kc = [eng.rope(k[:, :, ns], cs_all) for k in ks]; Vc = [v[:, :, ns] for v in vs]
    fresh_idx = pf.nonzero()[:, 0]; reused_idx = (~pf).nonzero()[:, 0]

    def blk(layer, h, Kl, Vl, sel_in, sel_out, sub):
        q, k, v = eng.qkv(layer, h)
        c = (cs_all[0][:, :, sel_in], cs_all[1][:, :, sel_in])
        q = eng.rope(q, c); k = eng.rope(k, c)
        K = Kl.index_copy(2, sel_in, k); V = Vl.index_copy(2, sel_in, v)
        if sub:
            keep = torch.searchsorted(sel_in, sel_out); q = q[:, :, keep]; h = h[:, keep]
        m = (pos[None, :] <= sel_out[:, None])[None, None]
        return eng.finish(layer, h, q, K, V, mask=m)

    h = eng.m.embed_tokens(plain)[None]; sel = pos
    for li, layer in enumerate(eng.m.layers):
        sel_out, sub = sel, False
        if li == 1:
            with torch.no_grad():
                x = layer.input_layernorm(h)
                v1 = layer.self_attn.v_proj(x).view(1, L, eng.nkv, eng.hd).transpose(1, 2)
                diff = ((v1[:, :, reused_idx] - Vc[1][:, :, reused_idx]).float() ** 2).sum(dim=(0, 1, 3))
                n_sel = int(len(reused_idx) * ratio)
                top = reused_idx[torch.topk(diff, k=n_sel).indices] if n_sel > 0 else reused_idx[:0]
                sel_out = torch.sort(torch.cat([top, fresh_idx])).values; sub = True
        args = (layer, h, Kc[li], Vc[li], sel, sel_out, sub)
        h = checkpoint(blk, *args, use_reentrant=False) if grad else blk(*args)
        sel = sel_out
    rows = torch.searchsorted(sel, torch.as_tensor(sup, device="cuda"))
    return model.lm_head(eng.m.norm(h[0, rows])).float()


def student(plain, sid, spos, mask, ss, st, ns, pf, grad):
    if STUDENT == "concat":
        return run(sid, spos, mask, ss, grad)
    ks, vs = run_kv(sid, spos, mask, grad)
    return run_blend(plain, ks, vs, ns, pf, float(STUDENT.split(":")[1]), st, grad)


def kl_loss(ex, mode=None):
    mode = mode or LOSS
    pieces = build_pieces(ex, tok)
    ans = tok(ex["answers"][0], add_special_tokens=False)["input_ids"] + [tok.convert_tokens_to_ids("<|eot_id|>")]
    plain, sid, spos, mask, st, ss, ns, pf = layout(pieces, ans)
    if mode == "ce":  # predictions at the last len(ans) supervised positions target the answer tokens
        sl = run(sid, spos, mask, ss[-len(ans):], torch.is_grad_enabled())
        tgt = plain[torch.tensor(st[-len(ans):], device="cuda") + 1]
        return F.cross_entropy(sl, tgt)
    with torch.no_grad():
        set_lora(False)
        tl = run(plain, torch.arange(len(plain), device="cuda"), None, st, False)
        set_lora(True)
    sl = student(plain, sid, spos, mask, ss, st, ns, pf, torch.is_grad_enabled())
    return F.kl_div(F.log_softmax(sl, -1), F.log_softmax(tl, -1), log_target=True, reduction="batchmean")


def load(path, n=None, skip_long=3200):
    out = []
    for l in open(path):
        e = json.loads(l)
        out.append(dict(docs=[(q["title"], q["paragraph_text"]) for q in e["paragraphs"]],
                        question=e["question"], answers=[e["answer"]], task="qa"))
    return out


TRAIN_FILE = sys.argv[6] if len(sys.argv) > 6 else "musique"
if TRAIN_FILE == "musique":
    train = load("/root/blendlora/data/musique/musique_ans_v1.0_train.jsonl")
    random.Random(0).shuffle(train)
    train = train[:NTR]
    dev = load("/root/blendlora/data/musique/musique_ans_v1.0_dev.jsonl")[-40:]
else:  # prebuilt jsonl (docs/question/answers); last 40 held out as dev; cycle to NTR samples
    allx = [json.loads(l) for l in open(TRAIN_FILE)]
    for e in allx: e["docs"] = [tuple(d) for d in e["docs"]]
    dev, pool = allx[-40:], allx[:-40]
    rng = random.Random(SEED); train = []
    while len(train) < NTR:
        ep = pool[:]; rng.shuffle(ep); train += ep
    train = train[:NTR]
print("train", len(train), "dev", len(dev), "from", TRAIN_FILE, flush=True)


def dev_kl():
    with torch.no_grad():
        v = [kl_loss(e, "kl").item() for e in dev]
    return sum(v) / len(v)


# sanity: with LoRA off, student forward == engine concat at the last prompt token
with torch.no_grad():
    set_lora(False)
    ex = dev[0]
    pieces = build_pieces(ex, tok)
    plain, sid, spos, mask, st, ss, ns, pf = layout(pieces, [])
    _, _, lg, _ = eng.prefill(pieces, "concat", chunk_bos=CB)
    mine = run(sid, spos, mask, [len(sid) - 1], False)[0]
    print("sanity max|dlogit| student-vs-engine concat:", (mine - lg).abs().max().item(), flush=True)
    _, _, lgf, _ = eng.prefill(pieces, "full", chunk_bos=CB)
    mine = run(plain, torch.arange(len(plain), device="cuda"), None, [len(plain) - 1], False)[0]
    print("sanity max|dlogit| teacher-vs-engine full:", (mine - lgf).abs().max().item(), flush=True)
    if STUDENT != "concat":
        for ex in dev[:5]:
            pieces = build_pieces(ex, tok)
            plain, sid, spos, mask, st, ss, ns, pf = layout(pieces, [])
            mine = student(plain, sid, spos, mask, ss, [len(plain) - 1], ns, pf, False)[0]
            _, _, lgb, _ = eng.prefill(pieces, STUDENT, chunk_bos=CB)
            print("sanity blend-student-vs-engine max|dlogit| %.4f argmax same %s" % ((mine - lgb).abs().max().item(),
                  bool(mine.argmax() == lgb.argmax())), flush=True)
    set_lora(True)

print("dev KL before", round(dev_kl(), 4), flush=True)
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
nupd = math.ceil(len(train) / ACC)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda u: min(1.0, (u + 1) / 20) * 0.5 * (1 + math.cos(math.pi * min(u, nupd) / nupd)))
t0 = time.time(); run_loss = 0.0; skipped = 0; upd = 0
for i, ex in enumerate(train):
    try:
        loss = kl_loss(ex)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache(); skipped += 1; continue
    (loss * LOSS_SCALE / ACC).backward()
    run_loss += loss.item()
    if (i + 1) % ACC == 0 or i + 1 == len(train):
        ok = all(torch.isfinite(p.grad).all() for p in params if p.grad is not None)
        if ok:
            for p in params: p.grad /= LOSS_SCALE
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        else:
            skipped += 1
        opt.zero_grad(set_to_none=True); sched.step(); upd += 1
    if (i + 1) % 100 == 0:
        print(f"[{i+1}/{len(train)}] {time.time()-t0:.0f}s train KL {run_loss/100:.4f} lr {sched.get_last_lr()[0]:.2e} skipped {skipped}",
              flush=True)
        run_loss = 0.0
    if (i + 1) % 1000 == 0:
        print("  dev KL", round(dev_kl(), 4), flush=True)
print("dev KL after", round(dev_kl(), 4), flush=True)

# merge and save
if OUT == "none":
    sys.exit(0)
with torch.no_grad():
    for (attn, nm), l in zip(slots, loras):
        W = l.base.weight
        W += (l.B @ l.A * l.s).to(W.dtype)
        setattr(attn, nm, l.base)
model.save_pretrained(OUT, safe_serialization=True)
print("SAVED", OUT, flush=True)
