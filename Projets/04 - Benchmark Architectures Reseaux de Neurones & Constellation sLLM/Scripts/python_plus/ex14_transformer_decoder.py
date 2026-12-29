"""
EX14 — Transformer Décodeur sLLM (Llama/SmolLM : GQA 8Q/2KV + RoPE + SwiGLU + KV-Cache + LoRA) (Python+).
4 couches (D=256, 8Q/2KV, HD=32, FFN=512, Vocab=64).
Prefill 32 + Decode streaming 64 tokens B=1 (KV-Cache) + Batch (2× B8×48 tok) + LoRA r=8 (4 steps B=4, L=32).
"""

from __future__ import annotations

import time
import numpy as np
from numba import njit
import nn_common as C

N_LAYERS = 4
D = 256
N_Q = 8
N_KV = 2
GQA_G = N_Q // N_KV  # 4
HD = D // N_Q  # 32
KV_D = N_KV * HD  # 64
FFN = 512
VOCAB = 64
L_PROMPT = 32
DECODE_B1 = 64
MAX_SEQ = 96
BATCH_B = 8
BATCH_DEC = 16
BATCH_REPS = 2
TRAIN_B = 4
L_TRN = 32
TRAIN_STEPS = 4
LORA_R = 8
LORA_SCALE = np.float32(2.0)
EPS = np.float32(1e-5)


def build_rope_tables(max_seq: int) -> tuple[np.ndarray, np.ndarray]:
    half = HD // 2
    cos_t = np.empty((max_seq, half), dtype=np.float32)
    sin_t = np.empty((max_seq, half), dtype=np.float32)
    for pos in range(max_seq):
        for i in range(half):
            freq = 1.0 / (10000.0 ** ((2.0 * i) / HD))
            ang = pos * freq
            cos_t[pos, i] = np.float32(np.cos(ang))
            sin_t[pos, i] = np.float32(np.sin(ang))
    return cos_t, sin_t


@njit(cache=True)
def rmsnorm_2d(x: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    n, d = x.shape
    out = np.empty_like(x)
    inv_d = np.float32(1.0 / d)
    for i in range(n):
        ss = np.float32(0.0)
        for j in range(d):
            v = x[i, j]
            ss += v * v
        r = np.float32(1.0 / np.sqrt(ss * inv_d + EPS))
        for j in range(d):
            out[i, j] = x[i, j] * r * gamma[j]
    return out


@njit(cache=True)
def apply_rope_inplace(x: np.ndarray, cos_t: np.ndarray, sin_t: np.ndarray, start_pos: int, n_heads: int) -> None:
    # x: [B, L, n_heads * HD]
    b, l, _ = x.shape
    half = HD // 2
    for bi in range(b):
        for t in range(l):
            pos = start_pos + t
            for h in range(n_heads):
                ho = h * HD
                for i in range(half):
                    c = cos_t[pos, i]
                    s = sin_t[pos, i]
                    x0 = x[bi, t, ho + 2 * i]
                    x1 = x[bi, t, ho + 2 * i + 1]
                    x[bi, t, ho + 2 * i] = x0 * c - x1 * s
                    x[bi, t, ho + 2 * i + 1] = x0 * s + x1 * c


@njit(cache=True)
def gqa_causal_cached(
    q: np.ndarray, k_cache: np.ndarray, v_cache: np.ndarray, start_pos: int, cur_len: int
) -> np.ndarray:
    # q: [B, L, D]; k_cache, v_cache: [B, MAX_SEQ, KV_D] (déjà remplis jusqu'à start_pos + cur_len)
    b, l, _ = q.shape
    out = np.empty((b, l, D), dtype=np.float32)
    scale = np.float32(1.0 / np.sqrt(float(HD)))
    scores = np.empty(MAX_SEQ, dtype=np.float32)
    for bi in range(b):
        for h in range(N_Q):
            kvh = h // GQA_G
            qho = h * HD
            kho = kvh * HD
            for ti in range(l):
                max_t = start_pos + ti + 1
                mx = np.float32(-1e30)
                for tj in range(max_t):
                    s = np.float32(0.0)
                    for k_i in range(HD):
                        s += q[bi, ti, qho + k_i] * k_cache[bi, tj, kho + k_i]
                    s *= scale
                    scores[tj] = s
                    if s > mx:
                        mx = s
                es = np.float32(0.0)
                for tj in range(max_t):
                    e = np.float32(np.exp(scores[tj] - mx))
                    scores[tj] = e
                    es += e
                inv_e = np.float32(1.0 / es)
                for k_i in range(HD):
                    acc = np.float32(0.0)
                    for tj in range(max_t):
                        acc += (scores[tj] * inv_e) * v_cache[bi, tj, kho + k_i]
                    out[bi, ti, qho + k_i] = acc
    return out


@njit(cache=True)
def gqa_causal_train_fwd(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b, l, _ = q.shape
    out = np.empty((b, l, D), dtype=np.float32)
    probs = np.zeros((b, N_Q, l, l), dtype=np.float32)
    scale = np.float32(1.0 / np.sqrt(float(HD)))
    for bi in range(b):
        for h in range(N_Q):
            kvh = h // GQA_G
            qho = h * HD
            kho = kvh * HD
            for ti in range(l):
                mx = np.float32(-1e30)
                for tj in range(ti + 1):
                    s = np.float32(0.0)
                    for k_i in range(HD):
                        s += q[bi, ti, qho + k_i] * k[bi, tj, kho + k_i]
                    s *= scale
                    probs[bi, h, ti, tj] = s
                    if s > mx:
                        mx = s
                es = np.float32(0.0)
                for tj in range(ti + 1):
                    e = np.float32(np.exp(probs[bi, h, ti, tj] - mx))
                    probs[bi, h, ti, tj] = e
                    es += e
                inv_e = np.float32(1.0 / es)
                for tj in range(ti + 1):
                    probs[bi, h, ti, tj] *= inv_e
                for k_i in range(HD):
                    acc = np.float32(0.0)
                    for tj in range(ti + 1):
                        acc += probs[bi, h, ti, tj] * v[bi, tj, kho + k_i]
                    out[bi, ti, qho + k_i] = acc
    return out, probs


@njit(cache=True)
def gqa_causal_train_bwd(
    d_out: np.ndarray, q: np.ndarray, k: np.ndarray, v: np.ndarray, probs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b, l, _ = q.shape
    dq = np.zeros_like(q)
    dk = np.zeros_like(k)
    dv = np.zeros_like(v)
    scale = np.float32(1.0 / np.sqrt(float(HD)))
    d_probs = np.empty(l, dtype=np.float32)
    for bi in range(b):
        for h in range(N_Q):
            kvh = h // GQA_G
            qho = h * HD
            kho = kvh * HD
            for ti in range(l):
                dot_dp = np.float32(0.0)
                for tj in range(ti + 1):
                    p = probs[bi, h, ti, tj]
                    dp = np.float32(0.0)
                    for k_i in range(HD):
                        do_v = d_out[bi, ti, qho + k_i]
                        dp += do_v * v[bi, tj, kho + k_i]
                        dv[bi, tj, kho + k_i] += p * do_v
                    d_probs[tj] = dp
                    dot_dp += p * dp
                for tj in range(ti + 1):
                    ds = probs[bi, h, ti, tj] * (d_probs[tj] - dot_dp) * scale
                    for k_i in range(HD):
                        dq[bi, ti, qho + k_i] += ds * k[bi, tj, kho + k_i]
                        dk[bi, tj, kho + k_i] += ds * q[bi, ti, qho + k_i]
    return dq, dk, dv


@njit(cache=True)
def swiglu_2d(g: np.ndarray, u: np.ndarray) -> np.ndarray:
    out = np.empty_like(g)
    gf, uf, of = g.ravel(), u.ravel(), out.ravel()
    for i in range(gf.size):
        gv = gf[i]
        of[i] = (gv / (np.float32(1.0) + np.float32(np.exp(-gv)))) * uf[i]
    return out


@njit(cache=True)
def ce_seq_fwd_bwd(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
    n, c = logits.shape
    dl = np.empty_like(logits)
    loss = 0.0
    inv_n = np.float32(1.0 / n)
    for i in range(n):
        mx = logits[i, 0]
        for j in range(1, c):
            if logits[i, j] > mx:
                mx = logits[i, j]
        s = np.float32(0.0)
        for j in range(c):
            e = np.float32(np.exp(logits[i, j] - mx))
            dl[i, j] = e
            s += e
        inv_s = np.float32(1.0 / s)
        t = targets[i]
        for j in range(c):
            p = dl[i, j] * inv_s
            if j == t:
                loss -= float(np.log(max(float(p), 1e-12)))
                dl[i, j] = (p - np.float32(1.0)) * inv_n
            else:
                dl[i, j] = p * inv_n
    return loss / n, dl


@njit(cache=True)
def adamw_inplace(w: np.ndarray, g: np.ndarray, m: np.ndarray, v: np.ndarray, lr: np.float32, wd: np.float32, step: int) -> None:
    b1, b2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-8)
    bc1 = np.float32(1.0 - (0.9 ** step))
    bc2 = np.float32(1.0 - (0.999 ** step))
    step_lr = lr / bc1
    inv_sqrt_bc2 = np.float32(1.0 / np.sqrt(bc2))
    decay = np.float32(1.0) - lr * wd
    wf, gf, mf, vf = w.ravel(), g.ravel(), m.ravel(), v.ravel()
    for i in range(wf.size):
        gi = gf[i]
        mi = b1 * mf[i] + (np.float32(1.0) - b1) * gi
        vi = b2 * vf[i] + (np.float32(1.0) - b2) * gi * gi
        mf[i], vf[i] = mi, vi
        wf[i] = wf[i] * decay - step_lr * mi / (np.float32(np.sqrt(vi)) * inv_sqrt_bc2 + eps)


class DecLayer:
    def __init__(self, idx: int) -> None:
        base = 0x1810 + idx * 32
        self.g1 = np.ones(D, dtype=np.float32)
        self.wq = C.init_uniform((D, D), 0.08, base + 1)
        self.wk = C.init_uniform((KV_D, D), 0.08, base + 2)
        self.wv = C.init_uniform((KV_D, D), 0.08, base + 3)
        self.wo = C.init_uniform((D, D), 0.06, base + 4)
        self.g2 = np.ones(D, dtype=np.float32)
        self.w_gate = C.init_uniform((FFN, D), 0.08, base + 5)
        self.w_up = C.init_uniform((FFN, D), 0.08, base + 6)
        self.w_down = C.init_uniform((D, FFN), 0.06, base + 7)
        self.has_lora = idx >= 2
        if self.has_lora:
            self.aq = C.init_uniform((LORA_R, D), 0.05, base + 20)
            self.bq = np.zeros((D, LORA_R), dtype=np.float32)
            self.av = C.init_uniform((LORA_R, D), 0.05, base + 21)
            self.bv = np.zeros((KV_D, LORA_R), dtype=np.float32)

    def forward_cached(
        self, x: np.ndarray, k_cache: np.ndarray, v_cache: np.ndarray, cos_t: np.ndarray, sin_t: np.ndarray, start_pos: int
    ) -> np.ndarray:
        b, l, _ = x.shape
        u2 = rmsnorm_2d(x.reshape(b * l, D), self.g1)
        q2 = u2 @ self.wq.T
        k2 = u2 @ self.wk.T
        v2 = u2 @ self.wv.T
        if self.has_lora:
            q2 = q2 + LORA_SCALE * ((u2 @ self.aq.T) @ self.bq.T)
            v2 = v2 + LORA_SCALE * ((u2 @ self.av.T) @ self.bv.T)
        q = np.ascontiguousarray(q2.reshape(b, l, D))
        k = np.ascontiguousarray(k2.reshape(b, l, KV_D))
        v = np.ascontiguousarray(v2.reshape(b, l, KV_D))
        apply_rope_inplace(q, cos_t, sin_t, start_pos, N_Q)
        apply_rope_inplace(k, cos_t, sin_t, start_pos, N_KV)
        k_cache[:, start_pos : start_pos + l, :] = k
        v_cache[:, start_pos : start_pos + l, :] = v
        attn = gqa_causal_cached(q, k_cache, v_cache, start_pos, l)
        h = x + (attn.reshape(b * l, D) @ self.wo.T).reshape(b, l, D)

        u_f = rmsnorm_2d(h.reshape(b * l, D), self.g2)
        mid = swiglu_2d(u_f @ self.w_gate.T, u_f @ self.w_up.T)
        return h + (mid @ self.w_down.T).reshape(b, l, D)

    def forward_train(self, x: np.ndarray, cos_t: np.ndarray, sin_t: np.ndarray, save_cache: bool):
        b, l, _ = x.shape
        u2 = rmsnorm_2d(x.reshape(b * l, D), self.g1)
        q2 = u2 @ self.wq.T
        k2 = u2 @ self.wk.T
        v2 = u2 @ self.wv.T
        hq, hv = None, None
        if self.has_lora:
            hq = u2 @ self.aq.T
            hv = u2 @ self.av.T
            q2 = q2 + LORA_SCALE * (hq @ self.bq.T)
            v2 = v2 + LORA_SCALE * (hv @ self.bv.T)
        q = np.ascontiguousarray(q2.reshape(b, l, D))
        k = np.ascontiguousarray(k2.reshape(b, l, KV_D))
        v = np.ascontiguousarray(v2.reshape(b, l, KV_D))
        apply_rope_inplace(q, cos_t, sin_t, 0, N_Q)
        apply_rope_inplace(k, cos_t, sin_t, 0, N_KV)
        attn, probs = gqa_causal_train_fwd(q, k, v)
        h = x + (attn.reshape(b * l, D) @ self.wo.T).reshape(b, l, D)
        u_f = rmsnorm_2d(h.reshape(b * l, D), self.g2)
        mid = swiglu_2d(u_f @ self.w_gate.T, u_f @ self.w_up.T)
        out = h + (mid @ self.w_down.T).reshape(b, l, D)
        return out, (u2, q, k, v, probs, hq, hv) if save_cache else None


class DecoderModel:
    def __init__(self) -> None:
        self.cos_t, self.sin_t = build_rope_tables(MAX_SEQ)
        self.emb = C.init_uniform((VOCAB, D), 0.5, 0x1801)
        self.layers = [DecLayer(i) for i in range(N_LAYERS)]
        self.gf = np.ones(D, dtype=np.float32)
        self.w_head = C.init_uniform((VOCAB, D), 0.12, 0x18F0)

    def lora_params(self) -> list[np.ndarray]:
        ps = []
        for lyr in self.layers:
            if lyr.has_lora:
                ps.extend([lyr.aq, lyr.bq, lyr.av, lyr.bv])
        ps.append(self.w_head)
        return ps

    def init_kv(self, b: int):
        ks = [np.zeros((b, MAX_SEQ, KV_D), dtype=np.float32) for _ in range(N_LAYERS)]
        vs = [np.zeros((b, MAX_SEQ, KV_D), dtype=np.float32) for _ in range(N_LAYERS)]
        return ks, vs

    def forward_tokens(self, tok_ids: np.ndarray, ks, vs, start_pos: int) -> np.ndarray:
        # tok_ids: [B, L] -> logits for last position [B, VOCAB]
        b, l = tok_ids.shape
        h = self.emb[tok_ids]  # [B, L, D]
        for idx, lyr in enumerate(self.layers):
            h = lyr.forward_cached(h, ks[idx], vs[idx], self.cos_t, self.sin_t, start_pos)
        last = rmsnorm_2d(np.ascontiguousarray(h[:, -1, :]), self.gf)
        return last @ self.w_head.T

    def train_lora_step(self, tok_in: np.ndarray, tok_tgt: np.ndarray, m_buf, v_buf, step: int) -> float:
        b, l = tok_in.shape
        bl = b * l
        h = self.emb[tok_in]
        caches = []
        for i, lyr in enumerate(self.layers):
            h, c = lyr.forward_train(h, self.cos_t, self.sin_t, i >= 2)
            caches.append(c)
        hf = rmsnorm_2d(h.reshape(bl, D), self.gf)
        logits = hf @ self.w_head.T
        loss, dlogits = ce_seq_fwd_bwd(logits, tok_tgt.reshape(bl))

        dw_head = dlogits.T @ hf
        dh = (dlogits @ self.w_head).reshape(b, l, D)

        lora_grads = []
        for idx in (3, 2):
            lyr = self.layers[idx]
            u2, q, k, v, probs, hq, hv = caches[idx]
            d_attn = (dh.reshape(bl, D) @ lyr.wo).reshape(b, l, D)
            dq, dk, dv = gqa_causal_train_bwd(d_attn, q, k, v, probs)
            dq2 = dq.reshape(bl, D)
            dv2 = dv.reshape(bl, KV_D)
            dbq = (LORA_SCALE * dq2).T @ hq
            dhq = (LORA_SCALE * dq2) @ lyr.bq
            daq = dhq.T @ u2
            dbv = (LORA_SCALE * dv2).T @ hv
            dhv = (LORA_SCALE * dv2) @ lyr.bv
            dav = dhv.T @ u2
            lora_grads.append([daq, dbq, dav, dbv])
            if idx == 3:
                dh = dh + (dq2 @ lyr.wq + dk.reshape(bl, KV_D) @ lyr.wk + dv2 @ lyr.wv).reshape(b, l, D)
        lora_grads.reverse()

        grads = lora_grads[0] + lora_grads[1] + [dw_head]
        lr, wd = np.float32(4e-3), np.float32(1e-3)
        for p, g, mb, vb in zip(self.lora_params(), grads, m_buf, v_buf):
            adamw_inplace(p, g, mb, vb, lr, wd, step)
        return loss


def warmup() -> None:
    C.warmup_common()
    cos_t, sin_t = build_rope_tables(MAX_SEQ)
    x = np.ones((1, 4, D), dtype=np.float32)
    kv = np.ones((1, 4, KV_D), dtype=np.float32)
    _ = rmsnorm_2d(x.reshape(4, D), np.ones(D, dtype=np.float32))
    apply_rope_inplace(x.copy(), cos_t, sin_t, 0, N_Q)
    kc = np.zeros((1, MAX_SEQ, KV_D), dtype=np.float32)
    _ = gqa_causal_cached(x, kc, kc, 0, 4)
    o, p = gqa_causal_train_fwd(x, kv, kv)
    _ = gqa_causal_train_bwd(o, x, kv, kv, p)
    _ = swiglu_2d(np.ones((2, 4), dtype=np.float32), np.ones((2, 4), dtype=np.float32))
    _ = ce_seq_fwd_bwd(np.ones((2, 4), dtype=np.float32), np.array([0, 1], dtype=np.int64))
    w = np.ones(4, dtype=np.float32)
    adamw_inplace(w, w, np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float32), np.float32(1e-3), np.float32(1e-3), 1)


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    warmup()

    model = DecoderModel()
    prompt_b1 = (C.fill_u64(L_PROMPT, np.uint64(0x1901)) % np.uint64(VOCAB)).astype(np.int64).reshape(1, L_PROMPT)
    prompt_b = (C.fill_u64(BATCH_B * L_PROMPT, np.uint64(0x1902)) % np.uint64(VOCAB)).astype(np.int64).reshape(BATCH_B, L_PROMPT)
    trn_seq = (C.fill_u64(TRAIN_B * (L_TRN + 1), np.uint64(0x1903)) % np.uint64(VOCAB)).astype(np.int64).reshape(TRAIN_B, L_TRN + 1)
    m_buf = [np.zeros_like(p) for p in model.lora_params()]
    v_buf = [np.zeros_like(p) for p in model.lora_params()]

    t0 = time.perf_counter_ns()

    # Phase 1 : Prefill L=32 + Streaming Decode 64 tokens (B=1, KV-Cache)
    ks1, vs1 = model.init_kv(1)
    logits = model.forward_tokens(prompt_b1, ks1, vs1, 0)
    next_tok = int(np.argmax(logits[0]))
    exact_vals = [next_tok]
    b1_lat_us: list[float] = []
    for step_d in range(DECODE_B1):
        ts = time.perf_counter_ns()
        tok_arr = np.array([[next_tok]], dtype=np.int64)
        logits = model.forward_tokens(tok_arr, ks1, vs1, L_PROMPT + step_d)
        next_tok = int(np.argmax(logits[0]))
        b1_lat_us.append((time.perf_counter_ns() - ts) / 1_000.0)
        exact_vals.append(next_tok)

    # Phase 2 : Batch Prefill + Decode
    tb = time.perf_counter_ns()
    logb = np.empty((BATCH_B, VOCAB), dtype=np.float32)
    for _ in range(BATCH_REPS):
        ksb, vsb = model.init_kv(BATCH_B)
        logb = model.forward_tokens(prompt_b, ksb, vsb, 0)
        cur = np.argmax(logb, axis=1).astype(np.int64).reshape(BATCH_B, 1)
        for sd in range(BATCH_DEC):
            logb = model.forward_tokens(cur, ksb, vsb, L_PROMPT + sd)
            cur = np.argmax(logb, axis=1).astype(np.int64).reshape(BATCH_B, 1)
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0
    for i in range(BATCH_B):
        exact_vals.append(int(np.argmax(logb[i])))
    batch_norm = C.l2_norm_f64(logb)

    # Phase 3 : LoRA Fine-Tuning
    tt = time.perf_counter_ns()
    loss_init = 0.0
    loss_final = 0.0
    for step in range(1, TRAIN_STEPS + 1):
        loss = model.train_lora_step(trn_seq[:, :-1], trn_seq[:, 1:], m_buf, v_buf, step)
        if step == 1: loss_init = loss
        loss_final = loss
    train_ms = (time.perf_counter_ns() - tt) / 1_000_000.0

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    h_exact = f"{C.fnv1a_u64_ints(exact_vals):016x}"
    chk = C.format_validation(h_exact, loss_init, loss_final, batch_norm)
    throughput = (BATCH_B * (L_PROMPT + BATCH_DEC) * BATCH_REPS) / (batch_ms / 1000.0)
    C.print_result(
        "ex14_transformer_decoder", n_threads, elapsed_ms, chk,
        b1_p50_us=C.percentile_us(b1_lat_us, 50.0),
        b1_p99_us=C.percentile_us(b1_lat_us, 99.0),
        batch_ms=batch_ms, train_ms=train_ms, throughput=throughput, unit="tok/s",
    )


if __name__ == "__main__":
    main()
