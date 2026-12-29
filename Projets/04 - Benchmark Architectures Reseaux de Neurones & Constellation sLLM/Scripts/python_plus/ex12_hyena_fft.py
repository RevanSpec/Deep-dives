"""
EX12 — Hyena / Long-Conv FFT (Convolutions Globales O(L log L)) (Python+ : NumPy / SciPy / Numba).
4 couches Hyena (D=128, L=1024, N_FFT=2048) : projections v,x1,x2 + conv courte K=3 + conv longue FFT causale + gate.
Inférence B=1 (16 séquences L=1024) + Batch (2× B8×L1024).
"""

from __future__ import annotations

import time
import numpy as np
from numba import njit
import nn_common as C

N_LAYERS = 4
D = 128
L = 1024
N_FFT = 2048
N_CLS = 16
B1_N = 16
BATCH_B = 8
BATCH_REPS = 2
EPS = np.float32(1e-5)


@njit(cache=True)
def rmsnorm_bcl(x: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    # x: [B, D, L]
    b, d, l = x.shape
    out = np.empty_like(x)
    inv_d = np.float32(1.0 / d)
    for bi in range(b):
        for t in range(l):
            ss = np.float32(0.0)
            for c in range(d):
                v = x[bi, c, t]
                ss += v * v
            r = np.float32(1.0 / np.sqrt(ss * inv_d + EPS))
            for c in range(d):
                out[bi, c, t] = x[bi, c, t] * r * gamma[c]
    return out


@njit(cache=True)
def short_dw_conv1d(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    # x: [B, D, L], w: [D, 3] causal
    b, d, l = x.shape
    out = np.empty_like(x)
    for bi in range(b):
        for c in range(d):
            w0, w1, w2 = w[c, 0], w[c, 1], w[c, 2]
            for t in range(l):
                acc = w0 * x[bi, c, t]
                if t >= 1:
                    acc += w1 * x[bi, c, t - 1]
                if t >= 2:
                    acc += w2 * x[bi, c, t - 2]
                out[bi, c, t] = acc
    return out


class HyenaLayer:
    def __init__(self, idx: int) -> None:
        base = 0x1410 + idx * 32
        self.gamma = np.ones(D, dtype=np.float32)
        self.w_proj = C.init_uniform((3 * D, D), 0.10, base + 1)
        self.w_short = C.init_uniform((3 * D, 3), 0.30, base + 2)
        # Filtre implicite amorti h[c, t] = exp(-decay_c * t) * cos(freq_c * t) * amp_c
        decays = (np.abs(C.init_uniform((D,), 0.04, base + 3)) + np.float32(0.01)).astype(np.float32)
        freqs = C.init_uniform((D,), 0.15, base + 4)
        amps = C.init_uniform((D,), 0.12, base + 5)
        t_idx = np.arange(L, dtype=np.float32)[None, :]
        h_time = (np.exp(-decays[:, None] * t_idx) * np.cos(freqs[:, None] * t_idx) * amps[:, None]).astype(np.float32)
        # Pré-calcul spectre RFFT [D, N_FFT//2 + 1]
        self.h_freq = np.fft.rfft(h_time, n=N_FFT, axis=1).astype(np.complex64)
        self.w_out = C.init_uniform((D, D), 0.08, base + 6)

    def forward(self, x: np.ndarray) -> np.ndarray:
        b = x.shape[0]
        u = rmsnorm_bcl(x, self.gamma)
        # Pointwise 1x1 : [B, D, L] -> [B, 3D, L]
        u_2d = u.transpose(1, 0, 2).reshape(D, b * L)
        proj = (self.w_proj @ u_2d).reshape(3 * D, b, L).transpose(1, 0, 2)
        proj = np.ascontiguousarray(proj, dtype=np.float32)
        sc = short_dw_conv1d(proj, self.w_short)
        v = sc[:, 0:D, :]
        x1 = sc[:, D : 2 * D, :]
        x2 = sc[:, 2 * D : 3 * D, :]

        vx1 = v * x1
        spec = np.fft.rfft(vx1, n=N_FFT, axis=2)
        conv = np.fft.irfft(spec * self.h_freq[None, :, :], n=N_FFT, axis=2)[:, :, :L].astype(np.float32)
        y = conv * x2
        y_2d = y.transpose(1, 0, 2).reshape(D, b * L)
        delta = (self.w_out @ y_2d).reshape(D, b, L).transpose(1, 0, 2)
        return np.ascontiguousarray(x + np.float32(0.5) * delta, dtype=np.float32)


class HyenaModel:
    def __init__(self) -> None:
        self.layers = [HyenaLayer(i) for i in range(N_LAYERS)]
        self.w_cls = C.init_uniform((N_CLS, D), 0.14, 0x14F0)
        self.b_cls = C.init_uniform((N_CLS,), 0.02, 0x14F1)

    def forward(self, x: np.ndarray) -> np.ndarray:
        h = x
        for lyr in self.layers:
            h = lyr.forward(h)
        pooled = h.mean(axis=2)
        return pooled @ self.w_cls.T + self.b_cls


def warmup() -> None:
    C.warmup_common()
    x = np.ones((1, 4, 8), dtype=np.float32)
    g = np.ones(4, dtype=np.float32)
    _ = rmsnorm_bcl(x, g)
    _ = short_dw_conv1d(x, np.ones((4, 3), dtype=np.float32))
    _ = np.fft.irfft(np.fft.rfft(x, n=16, axis=2), n=16, axis=2)


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    warmup()

    model = HyenaModel()
    x_b1 = C.init_uniform((B1_N, D, L), 1.0, 0x1501)
    x_batch = C.init_uniform((BATCH_B, D, L), 1.0, 0x1502)

    t0 = time.perf_counter_ns()
    b1_lat_us: list[float] = []
    exact_vals: list[int] = []
    log1_last = np.empty((1, N_CLS), dtype=np.float32)
    for i in range(B1_N):
        ts = time.perf_counter_ns()
        log1_last = model.forward(x_b1[i : i + 1])
        b1_lat_us.append((time.perf_counter_ns() - ts) / 1_000.0)
        exact_vals.append(int(np.argmax(log1_last[0])))

    tb = time.perf_counter_ns()
    logb = np.empty((BATCH_B, N_CLS), dtype=np.float32)
    for _ in range(BATCH_REPS):
        logb = model.forward(x_batch)
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0
    for i in range(BATCH_B):
        exact_vals.append(int(np.argmax(logb[i])))

    v0 = C.l2_norm_f64(log1_last)
    v1 = float(np.mean(logb.astype(np.float64)))
    v2 = C.l2_norm_f64(logb)

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    h_exact = f"{C.fnv1a_u64_ints(exact_vals):016x}"
    chk = C.format_validation(h_exact, v0, v1, v2)
    throughput = (BATCH_B * BATCH_REPS * L) / (batch_ms / 1000.0)
    C.print_result(
        "ex12_hyena_fft", n_threads, elapsed_ms, chk,
        b1_p50_us=C.percentile_us(b1_lat_us, 50.0),
        b1_p99_us=C.percentile_us(b1_lat_us, 99.0),
        batch_ms=batch_ms, train_ms=0.0, throughput=throughput, unit="tok/s",
    )


if __name__ == "__main__":
    main()
