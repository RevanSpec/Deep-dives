"""
EX16 — Cross-Attention / Perceiver IO (L_in=256 -> M=32 Latents -> 16 Outputs) (Python+).
Cross-Attention Encode (256->32) + 2× Latent Self-Attention (32×32) + Cross-Attention Decode (32->16).
Inférence B=1 (32 req) + Batch (4× B16).
"""

from __future__ import annotations

import time
import numpy as np
from numba import njit
import nn_common as C

L_IN = 256
D_IN = 128
M_LAT = 32
D = 192
N_HEADS = 4
HD = D // N_HEADS  # 48
FFN = 384
N_OUT = 16
B1_N = 32
BATCH_B = 16
BATCH_REPS = 4
EPS = np.float32(1e-5)


@njit(cache=True)
def rmsnorm_3d(x: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    b, l, d = x.shape
    out = np.empty_like(x)
    inv_d = np.float32(1.0 / d)
    for bi in range(b):
        for t in range(l):
            ss = np.float32(0.0)
            for j in range(d):
                v = x[bi, t, j]
                ss += v * v
            r = np.float32(1.0 / np.sqrt(ss * inv_d + EPS))
            for j in range(d):
                out[bi, t, j] = x[bi, t, j] * r * gamma[j]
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
def mha_cross_fwd(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    # q: [B, Lq, D], k, v: [B, Lkv, D] -> out: [B, Lq, D]
    b, lq, _ = q.shape
    lkv = k.shape[1]
    out = np.empty((b, lq, D), dtype=np.float32)
    scale = np.float32(1.0 / np.sqrt(float(HD)))
    scores = np.empty(lkv, dtype=np.float32)
    for bi in range(b):
        for h in range(N_HEADS):
            ho = h * HD
            for ti in range(lq):
                mx = np.float32(-1e30)
                for tj in range(lkv):
                    s = np.float32(0.0)
                    for ki in range(HD):
                        s += q[bi, ti, ho + ki] * k[bi, tj, ho + ki]
                    s *= scale
                    scores[tj] = s
                    if s > mx:
                        mx = s
                es = np.float32(0.0)
                for tj in range(lkv):
                    e = np.float32(np.exp(scores[tj] - mx))
                    scores[tj] = e
                    es += e
                inv_e = np.float32(1.0 / es)
                for ki in range(HD):
                    acc = np.float32(0.0)
                    for tj in range(lkv):
                        acc += (scores[tj] * inv_e) * v[bi, tj, ho + ki]
                    out[bi, ti, ho + ki] = acc
    return out


class PerceiverIO:
    def __init__(self) -> None:
        self.latents = C.init_uniform((M_LAT, D), 0.4, 0x2201)
        self.out_queries = C.init_uniform((N_OUT, D), 0.4, 0x2202)

        # Cross-Attention Encode (Q from latents D, K/V from input D_IN)
        self.enc_gq = np.ones(D, dtype=np.float32)
        self.enc_gk = np.ones(D_IN, dtype=np.float32)
        self.enc_wq = C.init_uniform((D, D), 0.08, 0x2210)
        self.enc_wk = C.init_uniform((D, D_IN), 0.10, 0x2211)
        self.enc_wv = C.init_uniform((D, D_IN), 0.10, 0x2212)
        self.enc_wo = C.init_uniform((D, D), 0.07, 0x2213)
        self.enc_gf = np.ones(D, dtype=np.float32)
        self.enc_w1 = C.init_uniform((FFN, D), 0.08, 0x2214)
        self.enc_w2 = C.init_uniform((D, FFN), 0.07, 0x2215)

        # 2x Latent Self-Attention
        self.sa_blocks = []
        for idx in range(2):
            base = 0x2230 + idx * 16
            self.sa_blocks.append(
                {
                    "g1": np.ones(D, dtype=np.float32),
                    "wq": C.init_uniform((D, D), 0.08, base + 1),
                    "wk": C.init_uniform((D, D), 0.08, base + 2),
                    "wv": C.init_uniform((D, D), 0.08, base + 3),
                    "wo": C.init_uniform((D, D), 0.07, base + 4),
                    "g2": np.ones(D, dtype=np.float32),
                    "w1": C.init_uniform((FFN, D), 0.08, base + 5),
                    "w2": C.init_uniform((D, FFN), 0.07, base + 6),
                }
            )

        # Cross-Attention Decode
        self.dec_gq = np.ones(D, dtype=np.float32)
        self.dec_gk = np.ones(D, dtype=np.float32)
        self.dec_wq = C.init_uniform((D, D), 0.08, 0x2260)
        self.dec_wk = C.init_uniform((D, D), 0.08, 0x2261)
        self.dec_wv = C.init_uniform((D, D), 0.08, 0x2262)
        self.dec_wo = C.init_uniform((D, D), 0.07, 0x2263)
        self.w_readout = C.init_uniform((D,), 0.15, 0x2270)

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        b = x.shape[0]
        z = np.broadcast_to(self.latents[None, :, :], (b, M_LAT, D)).copy()
        zq = rmsnorm_3d(z, self.enc_gq).reshape(b * M_LAT, D)
        xk = rmsnorm_3d(x, self.enc_gk).reshape(b * L_IN, D_IN)
        q = (zq @ self.enc_wq.T).reshape(b, M_LAT, D)
        k = (xk @ self.enc_wk.T).reshape(b, L_IN, D)
        v = (xk @ self.enc_wv.T).reshape(b, L_IN, D)
        ca = mha_cross_fwd(q, k, v)
        z = z + (ca.reshape(b * M_LAT, D) @ self.enc_wo.T).reshape(b, M_LAT, D)
        zf = rmsnorm_3d(z, self.enc_gf).reshape(b * M_LAT, D)
        z = z + (gelu_3d((zf @ self.enc_w1.T).reshape(b, M_LAT, FFN)).reshape(b * M_LAT, FFN) @ self.enc_w2.T).reshape(b, M_LAT, D)

        for blk in self.sa_blocks:
            u = rmsnorm_3d(z, blk["g1"]).reshape(b * M_LAT, D)
            qs = (u @ blk["wq"].T).reshape(b, M_LAT, D)
            ks = (u @ blk["wk"].T).reshape(b, M_LAT, D)
            vs = (u @ blk["wv"].T).reshape(b, M_LAT, D)
            sa = mha_cross_fwd(qs, ks, vs)
            z = z + (sa.reshape(b * M_LAT, D) @ blk["wo"].T).reshape(b, M_LAT, D)
            uf = rmsnorm_3d(z, blk["g2"]).reshape(b * M_LAT, D)
            z = z + (gelu_3d((uf @ blk["w1"].T).reshape(b, M_LAT, FFN)).reshape(b * M_LAT, FFN) @ blk["w2"].T).reshape(b, M_LAT, D)

        oq = np.broadcast_to(self.out_queries[None, :, :], (b, N_OUT, D)).copy()
        qd = (rmsnorm_3d(oq, self.dec_gq).reshape(b * N_OUT, D) @ self.dec_wq.T).reshape(b, N_OUT, D)
        zn = rmsnorm_3d(z, self.dec_gk).reshape(b * M_LAT, D)
        kd = (zn @ self.dec_wk.T).reshape(b, M_LAT, D)
        vd = (zn @ self.dec_wv.T).reshape(b, M_LAT, D)
        dec = oq + (mha_cross_fwd(qd, kd, vd).reshape(b * N_OUT, D) @ self.dec_wo.T).reshape(b, N_OUT, D)
        logits = (dec.reshape(b * N_OUT, D) @ self.w_readout).reshape(b, N_OUT)
        return logits, z


def warmup() -> None:
    C.warmup_common()
    x = np.ones((1, 4, D), dtype=np.float32)
    _ = rmsnorm_3d(x, np.ones(D, dtype=np.float32))
    _ = gelu_3d(x)
    _ = mha_cross_fwd(x, x, x)


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    warmup()

    model = PerceiverIO()
    x_b1 = C.init_uniform((B1_N, L_IN, D_IN), 0.9, 0x2301)
    x_batch = C.init_uniform((BATCH_B, L_IN, D_IN), 0.9, 0x2302)

    t0 = time.perf_counter_ns()
    b1_lat_us: list[float] = []
    exact_vals: list[int] = []
    z_last = np.empty((1, M_LAT, D), dtype=np.float32)
    for i in range(B1_N):
        ts = time.perf_counter_ns()
        log1, z_last = model.forward(x_b1[i : i + 1])
        b1_lat_us.append((time.perf_counter_ns() - ts) / 1_000.0)
        exact_vals.append(int(np.argmax(log1[0])))

    tb = time.perf_counter_ns()
    logb = np.empty((BATCH_B, N_OUT), dtype=np.float32)
    for _ in range(BATCH_REPS):
        logb, _ = model.forward(x_batch)
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0
    for i in range(BATCH_B):
        exact_vals.append(int(np.argmax(logb[i])))

    v0 = C.l2_norm_f64(z_last)
    v1 = float(np.mean(logb.astype(np.float64)))
    v2 = C.l2_norm_f64(logb)

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    h_exact = f"{C.fnv1a_u64_ints(exact_vals):016x}"
    chk = C.format_validation(h_exact, v0, v1, v2)
    throughput = (BATCH_B * BATCH_REPS) / (batch_ms / 1000.0)
    C.print_result(
        "ex16_perceiver_cross_attn", n_threads, elapsed_ms, chk,
        b1_p50_us=C.percentile_us(b1_lat_us, 50.0),
        b1_p99_us=C.percentile_us(b1_lat_us, 99.0),
        batch_ms=batch_ms, train_ms=0.0, throughput=throughput, unit="samples/s",
    )


if __name__ == "__main__":
    main()
