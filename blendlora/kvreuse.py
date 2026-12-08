"""
kvreuse.py — one HF-transformers engine for full prefill / direct KV concat / CacheBlend
(Llama-family models, e.g. Llama-3.2-1B-Instruct with "llama3" RoPE scaling; fp16 on V100).

Idea: every method is "which tokens are (re)computed at which layer" on top of per-chunk KV caches.

  pieces: list of (token_ids, kind)   kind in {"prefix", "doc", "fresh"}
     prefix : true prefix of the prompt (system prompt...). Its KV is exact -> computed once, cached.
     doc    : reusable chunk. KV computed ISOLATED (optionally after a BOS "attention sink" that is
              dropped afterwards), stored WITHOUT RoPE, re-rotated to its global position at assembly.
     fresh  : never cached (question, generation prompt): computed online.

  methods:
     full            : all tokens computed with normal causal attention (no cache).            [upper bound]
     concat          : prefix+doc KV reused as is, only fresh tokens computed.                 [no recompute]
     blend:<r>       : CacheBlend. layer 0 recomputes all tokens; at layer 1 all tokens' K/V are
                       recomputed and the r fraction of reused tokens with the largest
                       ||V_fresh - V_cached||^2 are selected; from layer 1 on only selected + fresh
                       tokens are recomputed (their K/V overwrite the cache), the rest keep cached K/V.
                       (= vllm_blend check_layers=[1], xformers.py:209 selection rule)

  All online computation uses a causal mask by GLOBAL position (a recomputed/fresh token attends to
  every token at an earlier position, whose K/V are cached or recomputed).
"""
import math, time
from typing import List, Tuple, Optional

import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.models.llama.modeling_llama import rotate_half, repeat_kv

BOS = 128000


class Engine:
    def __init__(self, model):
        self.model = model
        self.m = model.model
        cfg = model.config
        self.nh = cfg.num_attention_heads
        self.nkv = cfg.num_key_value_heads
        self.hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.nh
        self.nl = cfg.num_hidden_layers
        self.dev = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype

    # ---------------- primitives ----------------
    def cos_sin(self, pos: torch.Tensor):
        x = torch.zeros(1, dtype=self.dtype, device=self.dev)
        cos, sin = self.m.rotary_emb(x, pos[None])  # handles llama3 rope scaling
        return cos[:, None], sin[:, None]  # [1,1,T,hd]

    @staticmethod
    def rope(x, cs):
        cos, sin = cs
        return x * cos + rotate_half(x) * sin

    def qkv(self, layer, h):
        a = layer.self_attn
        x = layer.input_layernorm(h)
        T = h.shape[1]
        q = a.q_proj(x).view(1, T, self.nh, self.hd).transpose(1, 2)
        k = a.k_proj(x).view(1, T, self.nkv, self.hd).transpose(1, 2)
        v = a.v_proj(x).view(1, T, self.nkv, self.hd).transpose(1, 2)
        return q, k, v  # k without RoPE

    def finish(self, layer, h, q, K, V, mask=None, causal=False):
        g = self.nh // self.nkv
        o = F.scaled_dot_product_attention(q, repeat_kv(K, g), repeat_kv(V, g),
                                           attn_mask=mask, is_causal=causal)
        o = o.transpose(1, 2).reshape(1, q.shape[2], -1)
        h = h + layer.self_attn.o_proj(o)
        return h + layer.mlp(layer.post_attention_layernorm(h))

    # ---------------- offline: isolated chunk encoding ----------------
    @torch.no_grad()
    def encode_chunk(self, ids: List[int], bos: bool):
        """Return per-layer (K_noRoPE [1,nkv,T,hd], V) of `ids` encoded in isolation."""
        full = ([BOS] if bos else []) + list(ids)
        t = torch.tensor(full, device=self.dev)
        pos = torch.arange(len(full), device=self.dev)
        cs = self.cos_sin(pos)
        h = self.m.embed_tokens(t)[None]
        ks, vs = [], []
        s = 1 if bos else 0
        for layer in self.m.layers:
            q, k, v = self.qkv(layer, h)
            ks.append(k[:, :, s:].clone()); vs.append(v[:, :, s:].clone())
            h = self.finish(layer, h, self.rope(q, cs), self.rope(k, cs), v, causal=True)
        return ks, vs

    @torch.no_grad()
    def qfull_scores(self, ids, qs, qe):
        """Q-full oracle: mean attention prob from question tokens [qs,qe) to every token under FULL prefill,
        averaged over layers, heads and question tokens (ProphetKV rule on full KV)."""
        L = len(ids); ids_t = torch.tensor(ids, device=self.dev)
        pos = torch.arange(L, device=self.dev); cs = self.cos_sin(pos)
        h = self.m.embed_tokens(ids_t)[None]
        score = torch.zeros(L, device=self.dev); g = self.nh // self.nkv
        qpos = torch.arange(qs, qe, device=self.dev)
        cmask = pos[None, :] <= qpos[:, None]
        for layer in self.m.layers:
            q, k, v = self.qkv(layer, h)
            q = self.rope(q, cs); k = self.rope(k, cs)
            att = (q[:, :, qs:qe].float() @ repeat_kv(k, g).float().transpose(-1, -2)) / math.sqrt(self.hd)
            att = att.masked_fill(~cmask[None, None], float("-inf")).softmax(-1)
            score += att.mean(dim=(0, 1, 2))
            h = self.finish(layer, h, q, k, v, causal=True)
        return score / self.nl

    # ---------------- online ----------------
    @torch.no_grad()
    def prefill(self, pieces: List[Tuple[List[int], str]], method: str, chunk_bos: bool = True,
                doc_cache: Optional[dict] = None):
        """Returns (ids, DynamicCache over all tokens, last-token logits, stats).
        doc_cache: optional dict piece_index -> (ks, vs) precomputed by encode_chunk (offline).
        Timing (stats['ttft_s']) covers cache assembly + online computation, not offline chunk encoding."""
        ids, kinds, bounds = [], [], []
        for p_ids, kind in pieces:
            bounds.append((len(ids), len(ids) + len(p_ids), kind))
            ids += list(p_ids); kinds += [kind] * len(p_ids)
        L = len(ids)
        ids_t = torch.tensor(ids, device=self.dev)
        fresh = torch.tensor([k == "fresh" for k in kinds], device=self.dev)
        stats = dict(n_tokens=L, n_fresh=int(fresh.sum()))

        if method == "full":
            torch.cuda.synchronize(); t0 = time.perf_counter()
            pos = torch.arange(L, device=self.dev); cs = self.cos_sin(pos)
            h = self.m.embed_tokens(ids_t)[None]
            cache = DynamicCache()
            for li, layer in enumerate(self.m.layers):
                q, k, v = self.qkv(layer, h)
                k = self.rope(k, cs)
                cache.update(k, v, li)
                h = self.finish(layer, h, self.rope(q, cs), k, v, causal=True)
            logits = self.model.lm_head(self.m.norm(h[:, -1:]))[0, -1].float()
            torch.cuda.synchronize(); stats["ttft_s"] = time.perf_counter() - t0
            stats["recompute_frac"] = 1.0
            return ids, cache, logits, stats

        # ---- offline part: KV of prefix (exact, as a real prefix cache) and docs (isolated) ----
        pre_k = [None] * self.nl; pre_v = [None] * self.nl
        cached_k = [torch.zeros(1, self.nkv, L, self.hd, device=self.dev, dtype=self.dtype) for _ in range(self.nl)]
        cached_v = [torch.zeros_like(cached_k[0]) for _ in range(self.nl)]
        # prefix: all leading "prefix" pieces encoded together, no extra BOS (contains its own)
        pre_end = 0
        for s, e, kind in bounds:
            if kind != "prefix": break
            pre_end = e
        if pre_end:
            ks, vs = self.encode_chunk(ids[:pre_end], bos=False)
            for li in range(self.nl):
                cached_k[li][:, :, :pre_end] = ks[li]; cached_v[li][:, :, :pre_end] = vs[li]
        for pi, (s, e, kind) in enumerate(bounds):
            if kind == "doc" or (kind == "prefix" and s >= pre_end):
                ks, vs = (doc_cache or {}).get(pi) or self.encode_chunk(ids[s:e], bos=chunk_bos)
                for li in range(self.nl):
                    cached_k[li][:, :, s:e] = ks[li]; cached_v[li][:, :, s:e] = vs[li]

        # ---- training-free cache calibration (no recompute; applied to reused DOC tokens only) ----
        #   kvs:T:a  -> doc K scaled by 1/T (attention temperature on doc keys, APE-style) and doc V scaled by a
        #   carve    -> doc V of chunk i scaled by |C_i| / (#non-fresh tokens up to end of C_i)  (CARVE-style)
        _mn = method.split(":")[0]
        if _mn in ("kvs", "carve", "kvsl"):
            seen = 0
            for s_, e_, kind in bounds:
                if kind == "fresh":
                    continue
                seen += e_ - s_
                if kind != "doc":
                    continue
                if _mn == "kvs":
                    T_, a_ = float(method.split(":")[1]), float(method.split(":")[2])
                    kf, vf = 1.0 / T_, a_
                elif _mn == "kvsl":   # per-layer: kvsl:T0_..._T15:a0_..._a15
                    Ts = [float(x) for x in method.split(":")[1].split("_")]; As = [float(x) for x in method.split(":")[2].split("_")]
                    for li in range(self.nl):
                        cached_k[li][:, :, s_:e_] *= 1.0 / Ts[li]; cached_v[li][:, :, s_:e_] *= As[li]
                    continue
                else:
                    kf, vf = 1.0, (e_ - s_) / seen
                for li in range(self.nl):
                    cached_k[li][:, :, s_:e_] *= kf; cached_v[li][:, :, s_:e_] *= vf
        # ---- oracle scores (offline, untimed): true per-token KV deviation vs full prefill ----
        mname = method.split(":")[0]
        score = None
        if mname in ("oracle", "oracle0"):
            _, fcache, _, _ = self.prefill(pieces, "full", chunk_bos=chunk_bos)
            pos0 = torch.arange(L, device=self.dev); cs0 = self.cos_sin(pos0)
            score = torch.zeros(L, device=self.dev)
            for li in range(self.nl):
                Kf, Vf = fcache.key_cache[li], fcache.value_cache[li]
                d = ((Kf - self.rope(cached_k[li], cs0)).float() ** 2).sum(dim=(0, 1, 3))                     + ((Vf - cached_v[li]).float() ** 2).sum(dim=(0, 1, 3))
                score += d / d.mean().clamp_min(1e-12)   # per-layer normalised
            del fcache
        elif mname in ("qfull", "qfull0"):
            qs, qe, _ = bounds[-1]
            score = self.qfull_scores(ids, qs, qe)
            score[:pre_end] = -1.0   # exact prefix KV: never worth recomputing
        elif mname == "edge0":   # EPIC-style static: first tokens of every reused piece
            score = torch.zeros(L, device=self.dev)
            for s_, e_, kind in bounds:
                if kind != "fresh":
                    score[s_:e_] = -torch.arange(e_ - s_, device=self.dev, dtype=torch.float)

        # ---- online part ----
        torch.cuda.synchronize(); t0 = time.perf_counter()
        pos = torch.arange(L, device=self.dev)
        cs_all = self.cos_sin(pos)
        Kc = [self.rope(k, cs_all) for k in cached_k]  # re-rotate cached K to global positions
        Vc = cached_v
        if mname == "qpic0":   # deployable: question attention over the CONCAT cache (timed, counted in TTFT)
            fsel = fresh.nonzero()[:, 0]; qs_, qe_, _ = bounds[-1]; qloc = (fsel >= qs_).nonzero()[:, 0]
            hq = self.m.embed_tokens(ids_t[fsel])[None]; g_ = self.nh // self.nkv
            fmask = (pos[None, :] <= fsel[:, None])[None, None]
            score = torch.zeros(L, device=self.dev)
            for li, layer in enumerate(self.m.layers):
                q_, k_, v_ = self.qkv(layer, hq)
                c2 = (cs_all[0][:, :, fsel], cs_all[1][:, :, fsel]); q_ = self.rope(q_, c2); k_ = self.rope(k_, c2)
                K_ = Kc[li].clone(); V_ = Vc[li].clone(); K_[:, :, fsel] = k_; V_[:, :, fsel] = v_
                att = (q_[:, :, qloc] @ repeat_kv(K_, g_).transpose(-1, -2)).float() / math.sqrt(self.hd)
                score += att.masked_fill(~fmask[:, :, qloc], float("-inf")).softmax(-1).mean(dim=(0, 1, 2))
                if li < self.nl - 1:
                    hq = self.finish(layer, hq, q_, K_, V_, mask=fmask)
            score[:pre_end] = -1.0
            scoring_layers = len(fsel) * self.nl
        blend = mname in ("blend", "oracle", "qfull")          # schedule: layers 0-1 full, select at layer 1
        early = mname in ("oracle0", "edge0", "qfull0", "qpic0")         # schedule: select from layer 0 (no full layers)
        ratio = float(method.split(":")[1]) if (blend or early) else 0.0
        fresh_idx = fresh.nonzero()[:, 0]
        reused_idx = (~fresh).nonzero()[:, 0]
        if early:
            n_sel = int(len(reused_idx) * ratio)
            top = reused_idx[torch.topk(score[reused_idx], k=n_sel).indices] if n_sel > 0 else reused_idx[:0]
            sel = torch.sort(torch.cat([top, fresh_idx])).values
            stats["selected_reused"] = int(n_sel)
        else:
            sel = torch.arange(L, device=self.dev) if blend else fresh_idx  # layer-0 set
        h = self.m.embed_tokens(ids_t[sel])[None]
        cache = DynamicCache()
        token_layers = 0
        for li, layer in enumerate(self.m.layers):
            q, k, v = self.qkv(layer, h)
            cs = (cs_all[0][:, :, sel], cs_all[1][:, :, sel])
            q = self.rope(q, cs); k = self.rope(k, cs)
            K = Kc[li].clone(); V = Vc[li].clone()
            K[:, :, sel] = k; V[:, :, sel] = v
            token_layers += len(sel)
            if blend and li == 1:
                # CacheBlend token selection on layer 1 (all tokens' K/V fresh here)
                n_sel = int(len(reused_idx) * ratio)
                diff = score[reused_idx] if mname in ("oracle", "qfull") else                     ((v[:, :, reused_idx] - Vc[li][:, :, reused_idx]).float() ** 2).sum(dim=(0, 1, 3))
                top = reused_idx[torch.topk(diff, k=n_sel).indices] if n_sel > 0 else reused_idx[:0]
                new_sel = torch.sort(torch.cat([top, fresh_idx])).values
                keep = torch.searchsorted(sel, new_sel)  # positions of new_sel inside current sel
                q = q[:, :, keep]; h = h[:, keep]; sel = new_sel
                stats["selected_reused"] = int(n_sel)
            mask = (pos[None, :] <= sel[:, None])[None, None]  # causal by global position
            h = self.finish(layer, h, q, K, V, mask=mask)
            cache.update(K, V, li)
        logits = self.model.lm_head(self.m.norm(h[:, -1:]))[0, -1].float()
        torch.cuda.synchronize(); stats["ttft_s"] = time.perf_counter() - t0
        if mname == "qpic0": token_layers += scoring_layers
        stats["recompute_frac"] = token_layers / (L * self.nl)
        return ids, cache, logits, stats


# ---------------- prompt builder ----------------
SYSTEM_QA = ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are a intelligent AI assistant. "
             "Please answer questions based on the user's instruction. Below are some reference documents that may "
             "help you in answering the user's question.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n")
SUM_INSTR = "Summarize the dialogue into a few short sentences. The following are some examples.\n\n"
GEN_PREFIX = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"


def build_pieces(ex, tok):
    """system prompt (prefix) + one "doc" piece per document + question and generation prompt (fresh)."""
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    sys_ids = enc(SYSTEM_QA) + (enc(SUM_INSTR) if ex["task"] == "sum" else [])
    if ex["task"] == "sum":
        mem = [f"{t}\n" for _, t in ex["docs"]]
    else:
        mem = [f"Document [{j+1}](Title: {t}) {x}\n" for j, (t, x) in enumerate(ex["docs"])]
    pieces = [(sys_ids, "prefix")]
    for m in mem:
        pieces.append((enc(m), "doc"))
    pieces.append((enc(ex["question"]) + enc(GEN_PREFIX), "fresh"))
    return pieces


@torch.no_grad()
def generate(engine, tok, pieces, method, chunk_bos=True, max_new_tokens=200):
    """Prefill with `method`, then greedy decode with HF generate (greedy, stop at <|eot_id|>)."""
    from transformers import GenerationConfig
    ids, cache, logits, stats = engine.prefill(pieces, method, chunk_bos=chunk_bos)
    stats["first_token"] = int(logits.argmax())
    cache.crop(len(ids) - 1)  # let generate recompute the last prompt token from the cache
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    gcfg = GenerationConfig(do_sample=False, num_beams=1, max_new_tokens=max_new_tokens,
                            stop_strings=["<|end_of_text|>", "<|eot_id|>"],
                            pad_token_id=128004, eos_token_id=eot)
    inp = torch.tensor([ids], device=engine.dev)
    out = engine.model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), past_key_values=cache,
                                use_cache=True, generation_config=gcfg, tokenizer=tok)
    gen = out[0, len(ids):].tolist()
    stats["first_token_match"] = bool(gen and gen[0] == stats["first_token"])
    txt = tok.decode(gen)
    return txt.split("<|eot_id|>")[0].strip(), stats
