"""
EX22 — Neural ODE / Liquid Time-Constant Network (LTC + RK4 sur Δt irréguliers) (Python+ : Numba).
D=128, IN_DIM=64, T_STEPS=32 pas irréguliers Δt ∈ [0.02, 0.25], RK4 4e ordre.
Streaming 64×B=1 + Batch B=32 (4 reps).
"""

from __future__ import annotations

import math
import time
import numpy as np
from numba import njit, prange
import nn_common as C

D = 128
IN_DIM = 64
N_CLS = 16
T_STEPS = 32
B1_N = 64
BATCH = 32
BATCH_REPS = 4


@njit(cache=True)
def ltc_rhs(h: np.ndarray, u: np.ndarray, w_rec: np.ndarray, inv_tau: np.ndarray, eq_a: np.ndarray, out: np.ndarray) -> None:
    for r in range(D):
        acc = u[r]
        for c in range(D):
            acc += w_rec[r, c] * h[c]
        f = np.float32(1.0 / (1.0 + math.exp(-float(acc))))
        out[r] = -(inv_tau[r] + f) * h[r] + f * eq_a[r]


@njit(cache=True)
def ltc_forward_sample(
    x_seq: np.ndarray,
    dt_seq: np.ndarray,
    w_in: np.ndarray,
    b_in: np.ndarray,
    w_rec: np.ndarray,
    inv_tau: np.ndarray,
    eq_a: np.ndarray,
    w_out: np.ndarray,
    h_out: np.ndarray,
    logits_out: np.ndarray,
) -> None:
    h = np.zeros(D, dtype=np.float32)
    u = np.empty(D, dtype=np.float32)
    k1 = np.empty(D, dtype=np.float32)
    k2 = np.empty(D, dtype=np.float32)
    k3 = np.empty(D, dtype=np.float32)
    k4 = np.empty(D, dtype=np.float32)
    tmp = np.empty(D, dtype=np.float32)

    for t in range(T_STEPS):
        dt = dt_seq[t]
        half_dt = np.float32(0.5) * dt
        sixth_dt = dt / np.float32(6.0)
        for r in range(D):
            acc = b_in[r]
            for c in range(IN_DIM):
                acc += w_in[r, c] * x_seq[t, c]
            u[r] = acc

        ltc_rhs(h, u, w_rec, inv_tau, eq_a, k1)
        for i in range(D):
            tmp[i] = h[i] + half_dt * k1[i]
        ltc_rhs(tmp, u, w_rec, inv_tau, eq_a, k2)
        for i in range(D):
            tmp[i] = h[i] + half_dt * k2[i]
        ltc_rhs(tmp, u, w_rec, inv_tau, eq_a, k3)
        for i in range(D):
            tmp[i] = h[i] + dt * k3[i]
        ltc_rhs(tmp, u, w_rec, inv_tau, eq_a, k4)
        for i in range(D):
            h[i] += sixth_dt * (k1[i] + np.float32(2.0) * (k2[i] + k3[i]) + k4[i])

    for i in range(D):
        h_out[i] = h[i]
    for r in range(N_CLS):
        acc = np.float32(0.0)
        for c in range(D):
            acc += w_out[r, c] * h[c]
        logits_out[r] = acc


@njit(cache=True)
def ltc_batch_seq(x_b, dt_b, w_in, b_in, w_rec, inv_tau, eq_a, w_out):
    b = x_b.shape[0]
    hb = np.empty((b, D), dtype=np.float32)
    lg = np.empty((b, N_CLS), dtype=np.float32)
    for i in range(b):
        ltc_forward_sample(x_b[i], dt_b[i], w_in, b_in, w_rec, inv_tau, eq_a, w_out, hb[i], lg[i])
    return hb, lg


@njit(cache=True, parallel=True)
def ltc_batch_par(x_b, dt_b, w_in, b_in, w_rec, inv_tau, eq_a, w_out):
    b = x_b.shape[0]
    hb = np.empty((b, D), dtype=np.float32)
    lg = np.empty((b, N_CLS), dtype=np.float32)
    for i in prange(b):
        ltc_forward_sample(x_b[i], dt_b[i], w_in, b_in, w_rec, inv_tau, eq_a, w_out, hb[i], lg[i])
    return hb, lg


def warmup() -> None:
    C.warmup_common()
    xb = np.zeros((2, T_STEPS, IN_DIM), dtype=np.float32)
    dtb = np.full((2, T_STEPS), 0.1, dtype=np.float32)
    wi = np.zeros((D, IN_DIM), dtype=np.float32)
    bi = np.zeros(D, dtype=np.float32)
    wr = np.zeros((D, D), dtype=np.float32)
    it = np.ones(D, dtype=np.float32)
    ea = np.ones(D, dtype=np.float32)
    wo = np.zeros((N_CLS, D), dtype=np.float32)
    _ = ltc_batch_seq(xb, dtb, wi, bi, wr, it, ea, wo)
    _ = ltc_batch_par(xb, dtb, wi, bi, wr, it, ea, wo)


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    warmup()

    w_in = C.init_uniform((D, IN_DIM), 0.15, 0x2210)
    b_in = C.init_uniform((D,), 0.1, 0x2211)
    w_rec = C.init_uniform((D, D), 0.10, 0x2212)
    inv_tau = (np.float32(1.0) + C.init_uniform((D,), 0.45, 0x2213)).astype(np.float32)
    eq_a = C.init_uniform((D,), 1.2, 0x2214)
    w_out = C.init_uniform((N_CLS, D), 0.12, 0x2215)

    x_b1 = C.init_normal((B1_N, T_STEPS, IN_DIM), 0.6, 0x2201)
    dt_b1 = (np.float32(0.135) + C.init_uniform((B1_N, T_STEPS), 0.115, 0x2202)).astype(np.float32)
    x_batch = C.init_normal((BATCH, T_STEPS, IN_DIM), 0.6, 0x2203)
    dt_batch = (np.float32(0.135) + C.init_uniform((BATCH, T_STEPS), 0.115, 0x2204)).astype(np.float32)

    h1 = np.empty(D, dtype=np.float32)
    log1 = np.empty(N_CLS, dtype=np.float32)
    t0 = time.perf_counter_ns()
    b1_lat_us: list[float] = []
    exact_vals: list[int] = []
    b1_norm_sum = 0.0
    for i in range(B1_N):
        ts = time.perf_counter_ns()
        ltc_forward_sample(x_b1[i], dt_b1[i], w_in, b_in, w_rec, inv_tau, eq_a, w_out, h1, log1)
        b1_lat_us.append((time.perf_counter_ns() - ts) / 1_000.0)
        exact_vals.append(int(np.argmax(log1)))
        b1_norm_sum += C.l2_norm_f64(log1)

    tb = time.perf_counter_ns()
    batch_fn = ltc_batch_par if n_threads > 1 else ltc_batch_seq
    hb = np.empty((BATCH, D), dtype=np.float32)
    lg = np.empty((BATCH, N_CLS), dtype=np.float32)
    for _ in range(BATCH_REPS):
        hb, lg = batch_fn(x_batch, dt_batch, w_in, b_in, w_rec, inv_tau, eq_a, w_out)
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0
    for i in range(BATCH):
        exact_vals.append(int(np.argmax(lg[i])))

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    h_exact = f"{C.fnv1a_u64_ints(exact_vals):016x}"
    v0 = b1_norm_sum / B1_N
    v1 = C.l2_norm_f64(hb)
    v2 = C.l2_norm_f64(lg)
    chk = C.format_validation(h_exact, v0, v1, v2)
    throughput = ((B1_N + BATCH * BATCH_REPS) * T_STEPS) / (elapsed_ms / 1000.0)
    C.print_result(
        "ex22_neural_ode_ltc", n_threads, elapsed_ms, chk,
        b1_p50_us=C.percentile_us(b1_lat_us, 50.0),
        b1_p99_us=C.percentile_us(b1_lat_us, 99.0),
        batch_ms=batch_ms, train_ms=0.0, throughput=throughput, unit="rk4-steps/s",
    )


if __name__ == "__main__":
    main()
