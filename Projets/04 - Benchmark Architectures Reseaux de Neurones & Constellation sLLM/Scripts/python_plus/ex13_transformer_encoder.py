"""
EX13 — Transformer Encodeur (BERT / MiniLM + LoRA r=8) (Python+ : NumPy / Numba).
4 couches (D=256, 4 têtes HD=64, FFN=512, L=64) + MeanPool + L2-Norm + tête 16 classes.
Inférence B=1 (32 docs) + Batch (2× B16×L64) + Fine-tuning LoRA r=8 (6 steps B=8, L=32).
"""

from __future__ import annotations

import time
import numpy as np
from numba import njit
import nn_common as C

N_LAYERS = 4
D = 256
N_HEADS = 4
HD = D // N_HEADS  # 64
FFN = 512
N_CLS = 16
L_INF = 64
B1_N = 32
BATCH_B = 16
BATCH_REPS = 2
TRAIN_B = 8
L_TRN = 32
TRAIN_STEPS = 6
LORA_R = 8
LORA_SCALE = np.float32(2.0)  # alpha=16 / r=8
EPS = np.float32(1e-5)


@njit(cache=True)
def layernorm_3d(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray) -> np.ndarray:
    b, l, d = x.shape
    out = np.empty_like(x)
    inv_d = np.float32(1.0 / d)
    for bi in range(b):
        for t in range(l):
            m = np.float32(0.0)
            for j in range(d):
                m += x[bi, t, j]
            m *= inv_d
            v = np.float32(0.0)
            for j in range(d):
                df = x[bi, t, j] - m
                v += df * df
            r = np.float32(1.0 / np.sqrt(v * inv_d + EPS))
            for j in range(d):
                out[bi, t, j] = (x[bi, t, j] - m) * r * gamma[j] + beta[j]
    return out


@njit(cache=True)
def gelu_3d(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    xf, of = x.ravel(), out.ravel()
    k0, k1 = np.float32(0.7978845608), np.float32(0.044715)
    for i in range(xf.size):
        v = xf[i]
        c = k0 * (v + k1 * v * v * v)
        of[i] = np.float32(0.5) * v * (np.float32(1.0) + np.float32(np.tanh(c)))
    return out


@njit(cache=True)
def mha_bidir_fwd(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # q, k, v: [B, L, D] -> out: [B, L, D], probs: [B, H, L, L]
    b, l, d = q.shape
    out = np.empty((b, l, d), dtype=np.float32)
    probs = np.empty((b, N_HEADS, l, l), dtype=np.float32)
    scale = np.float32(1.0 / np.sqrt(float(HD)))
    for bi in range(b):
        for h in range(N_HEADS):
            ho = h * HD
            for ti in range(l):
                mx = np.float32(-1e30)
                for tj in range(l):
                    s = np.float32(0.0)
                    for k_i in range(HD):
                        s += q[bi, ti, ho + k_i] * k[bi, tj, ho + k_i]
                    s *= scale
                    probs[bi, h, ti, tj] = s
                    if s > mx:
                        mx = s
                es = np.float32(0.0)
                for tj in range(l):
                    e = np.float32(np.exp(probs[bi, h, ti, tj] - mx))
                    probs[bi, h, ti, tj] = e
                    es += e
                inv_e = np.float32(1.0 / es)
                for tj in range(l):
                    probs[bi, h, ti, tj] *= inv_e
                for k_i in range(HD):
                    acc = np.float32(0.0)
                    for tj in range(l):
                        acc += probs[bi, h, ti, tj] * v[bi, tj, ho + k_i]
                    out[bi, ti, ho + k_i] = acc
    return out, probs


@njit(cache=True)
def mha_bidir_bwd(
    d_out: np.ndarray, q: np.ndarray, k: np.ndarray, v: np.ndarray, probs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b, l, d = q.shape
    dq = np.zeros_like(q)
    dk = np.zeros_like(k)
    dv = np.zeros_like(v)
    scale = np.float32(1.0 / np.sqrt(float(HD)))
    d_probs = np.empty(l, dtype=np.float32)
    for bi in range(b):
        for h in range(N_HEADS):
            ho = h * HD
            for ti in range(l):
                dot_dp = np.float32(0.0)
                for tj in range(l):
                    p = probs[bi, h, ti, tj]
                    dp = np.float32(0.0)
                    for k_i in range(HD):
                        do_v = d_out[bi, ti, ho + k_i]
                        dp += do_v * v[bi, tj, ho + k_i]
                        dv[bi, tj, ho + k_i] += p * do_v
                    d_probs[tj] = dp
                    dot_dp += p * dp
                for tj in range(l):
                    ds = probs[bi, h, ti, tj] * (d_probs[tj] - dot_dp) * scale
                    for k_i in range(HD):
                        dq[bi, ti, ho + k_i] += ds * k[bi, tj, ho + k_i]
                        dk[bi, tj, ho + k_i] += ds * q[bi, ti, ho + k_i]
    return dq, dk, dv


@njit(cache=True)
def ce_fwd_bwd(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
    b, c = logits.shape
    dl = np.empty_like(logits)
    loss = 0.0
    inv_b = np.float32(1.0 / b)
    for i in range(b):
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
                dl[i, j] = (p - np.float32(1.0)) * inv_b
            else:
                dl[i, j] = p * inv_b
    return loss / b, dl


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


class EncLayer:
    def __init__(self, idx: int) -> None:
        base = 0x1610 + idx * 32
        self.g1 = np.ones(D, dtype=np.float32)
        self.b1 = np.zeros(D, dtype=np.float32)
        self.wq = C.init_uniform((D, D), 0.08, base + 1)
        self.wk = C.init_uniform((D, D), 0.08, base + 2)
        self.wv = C.init_uniform((D, D), 0.08, base + 3)
        self.wo = C.init_uniform((D, D), 0.06, base + 4)
        self.g2 = np.ones(D, dtype=np.float32)
        self.b2 = np.zeros(D, dtype=np.float32)
        self.w1 = C.init_uniform((FFN, D), 0.08, base + 5)
        self.bf1 = C.init_uniform((FFN,), 0.01, base + 6)
        self.w2 = C.init_uniform((D, FFN), 0.06, base + 7)
        self.bf2 = C.init_uniform((D,), 0.01, base + 8)
        # LoRA sur Q et V (actif sur toutes les couches, entraîné sur les 2 dernières)
        self.has_lora = idx >= 2
        if self.has_lora:
            self.aq = C.init_uniform((LORA_R, D), 0.05, base + 20)
            self.bq = np.zeros((D, LORA_R), dtype=np.float32)
            self.av = C.init_uniform((LORA_R, D), 0.05, base + 21)
            self.bv = np.zeros((D, LORA_R), dtype=np.float32)

    def forward(self, x: np.ndarray, save_cache: bool):
        b, l, _ = x.shape
        u = layernorm_3d(x, self.g1, self.b1)
        u2 = u.reshape(b * l, D)
        q2 = u2 @ self.wq.T
        k2 = u2 @ self.wk.T
        v2 = u2 @ self.wv.T
        hq = None
        hv = None
        if self.has_lora:
            hq = u2 @ self.aq.T
            hv = u2 @ self.av.T
            q2 = q2 + LORA_SCALE * (hq @ self.bq.T)
            v2 = v2 + LORA_SCALE * (hv @ self.bv.T)
        q = q2.reshape(b, l, D)
        k = k2.reshape(b, l, D)
        v = v2.reshape(b, l, D)
        attn_out, probs = mha_bidir_fwd(q, k, v)
        h = x + (attn_out.reshape(b * l, D) @ self.wo.T).reshape(b, l, D)

        u_ffn = layernorm_3d(h, self.g2, self.b2)
        ff1 = (u_ffn.reshape(b * l, D) @ self.w1.T + self.bf1).reshape(b, l, FFN)
        a_ff = gelu_3d(ff1)
        ff2 = (a_ff.reshape(b * l, FFN) @ self.w2.T + self.bf2).reshape(b, l, D)
        out = h + ff2
        if not save_cache:
            return out, None
        return out, (u2, q, k, v, probs, hq, hv, ff1, a_ff)


class EncoderModel:
    def __init__(self) -> None:
        self.layers = [EncLayer(i) for i in range(N_LAYERS)]
        self.gf = np.ones(D, dtype=np.float32)
        self.bf = np.zeros(D, dtype=np.float32)
        self.w_cls = C.init_uniform((N_CLS, D), 0.12, 0x16F0)
        self.b_cls = C.init_uniform((N_CLS,), 0.02, 0x16F1)

    def lora_params(self) -> list[np.ndarray]:
        ps = []
        for lyr in self.layers:
            if lyr.has_lora:
                ps.extend([lyr.aq, lyr.bq, lyr.av, lyr.bv])
        ps.extend([self.w_cls, self.b_cls])
        return ps

    def forward_infer(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = x
        for lyr in self.layers:
            h, _ = lyr.forward(h, False)
        hf = layernorm_3d(h, self.gf, self.bf)
        pooled = hf.mean(axis=1)
        norms = np.sqrt(np.sum(pooled * pooled, axis=1, keepdims=True) + np.float32(1e-8))
        emb = pooled / norms
        return emb @ self.w_cls.T + self.b_cls, emb

    def train_lora_step(self, x: np.ndarray, targets: np.ndarray, m_buf, v_buf, step: int) -> float:
        # Forward complet (couches 0..1 gelées, LoRA sur couches 2..3 + tête)
        b, l, _ = x.shape
        h = x
        caches = []
        for i, lyr in enumerate(self.layers):
            h, c = lyr.forward(h, i >= 2)
            caches.append(c)
        hf = layernorm_3d(h, self.gf, self.bf)
        pooled = hf.mean(axis=1)
        norms = np.sqrt(np.sum(pooled * pooled, axis=1, keepdims=True) + np.float32(1e-8))
        emb = pooled / norms
        logits = emb @ self.w_cls.T + self.b_cls
        loss, dlogits = ce_fwd_bwd(logits, targets)

        dw_cls = dlogits.T @ emb
        db_cls = dlogits.sum(axis=0)
        demb = dlogits @ self.w_cls
        # Gradient through L2-norm + mean-pool (approximation exacte sur emb normalisé)
        dot_ep = np.sum(demb * emb, axis=1, keepdims=True)
        dpooled = (demb - emb * dot_ep) / norms
        dh = np.broadcast_to((dpooled * np.float32(1.0 / l))[:, None, :], (b, l, D)).copy()

        # Rétroprop à travers les 2 couches LoRA (2 et 3) sur le chemin résiduel + Attention Q/V
        lora_grads: list[list[np.ndarray]] = []
        for idx in (3, 2):
            lyr = self.layers[idx]
            u2, q, k, v, probs, hq, hv, _ff1, _a_ff = caches[idx]
            # Backprop dans la branche Attention (skip + Wo)
            d_attn_out = (dh.reshape(b * l, D) @ lyr.wo).reshape(b, l, D)
            dq, dk, dv = mha_bidir_bwd(d_attn_out, q, k, v, probs)
            dq2 = dq.reshape(b * l, D)
            dv2 = dv.reshape(b * l, D)

            dbq = (LORA_SCALE * dq2).T @ hq
            dhq = (LORA_SCALE * dq2) @ lyr.bq
            daq = dhq.T @ u2

            dbv = (LORA_SCALE * dv2).T @ hv
            dhv = (LORA_SCALE * dv2) @ lyr.bv
            dav = dhv.T @ u2

            lora_grads.append([daq, dbq, dav, dbv])
            # Propagate residual + attn grad to layer 2
            if idx == 3:
                dh = dh + (dq2 @ lyr.wq + dk.reshape(b * l, D) @ lyr.wk + dv2 @ lyr.wv).reshape(b, l, D)
        lora_grads.reverse()

        grads = lora_grads[0] + lora_grads[1] + [dw_cls, db_cls]
        lr, wd = np.float32(5e-3), np.float32(1e-3)
        for p, g, mb, vb in zip(self.lora_params(), grads, m_buf, v_buf):
            adamw_inplace(p, g, mb, vb, lr, wd, step)
        return loss


def warmup() -> None:
    C.warmup_common()
    x = np.ones((1, 4, D), dtype=np.float32)
    g = np.ones(D, dtype=np.float32)
    b = np.zeros(D, dtype=np.float32)
    _ = layernorm_3d(x, g, b)
    _ = gelu_3d(x)
    o, p = mha_bidir_fwd(x, x, x)
    _ = mha_bidir_bwd(o, x, x, x, p)
    _ = ce_fwd_bwd(np.ones((2, 4), dtype=np.float32), np.array([0, 1], dtype=np.int64))
    adamw_inplace(g, b, np.zeros(D, dtype=np.float32), np.zeros(D, dtype=np.float32), np.float32(1e-3), np.float32(1e-3), 1)


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    warmup()

    model = EncoderModel()
    x_b1 = C.init_uniform((B1_N, L_INF, D), 0.8, 0x1701)
    x_batch = C.init_uniform((BATCH_B, L_INF, D), 0.8, 0x1702)
    x_train = C.init_uniform((TRAIN_B, L_TRN, D), 0.8, 0x1703)
    y_train = np.array([(i * 5 + 2) % N_CLS for i in range(TRAIN_B)], dtype=np.int64)
    m_buf = [np.zeros_like(p) for p in model.lora_params()]
    v_buf = [np.zeros_like(p) for p in model.lora_params()]

    t0 = time.perf_counter_ns()
    b1_lat_us: list[float] = []
    exact_vals: list[int] = []
    for i in range(B1_N):
        ts = time.perf_counter_ns()
        log1, _ = model.forward_infer(x_b1[i : i + 1])
        b1_lat_us.append((time.perf_counter_ns() - ts) / 1_000.0)
        exact_vals.append(int(np.argmax(log1[0])))

    tb = time.perf_counter_ns()
    logb = np.empty((BATCH_B, N_CLS), dtype=np.float32)
    for _ in range(BATCH_REPS):
        logb, _ = model.forward_infer(x_batch)
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0
    for i in range(BATCH_B):
        exact_vals.append(int(np.argmax(logb[i])))
    batch_norm = C.l2_norm_f64(logb)

    tt = time.perf_counter_ns()
    loss_init = 0.0
    loss_final = 0.0
    for step in range(1, TRAIN_STEPS + 1):
        loss = model.train_lora_step(x_train, y_train, m_buf, v_buf, step)
        if step == 1: loss_init = loss
        loss_final = loss
    train_ms = (time.perf_counter_ns() - tt) / 1_000_000.0

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    h_exact = f"{C.fnv1a_u64_ints(exact_vals):016x}"
    chk = C.format_validation(h_exact, loss_init, loss_final, batch_norm)
    throughput = (BATCH_B * BATCH_REPS) / (batch_ms / 1000.0)
    C.print_result(
        "ex13_transformer_encoder", n_threads, elapsed_ms, chk,
        b1_p50_us=C.percentile_us(b1_lat_us, 50.0),
        b1_p99_us=C.percentile_us(b1_lat_us, 99.0),
        batch_ms=batch_ms, train_ms=train_ms, throughput=throughput, unit="docs/s",
    )


if __name__ == "__main__":
    main()
