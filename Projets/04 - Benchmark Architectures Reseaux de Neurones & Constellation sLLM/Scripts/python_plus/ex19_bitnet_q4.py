"""
EX19 — BitNet 1.58-bit ({-1, 0, +1}) & INT4 Q4_0 (Python+ : NumPy + Numba bit-packé).
4 couches (2× BitNet 1.58-bit packé 2 bits/poids sans multiplication + 2× INT4 Q4_0 groupes de 32),
D=512, H=1024, tête N_CLS=16. Streaming 64×B=1 + Batch B=32 (4 reps).
"""

from __future__ import annotations

import math
import time
import numpy as np
from numba import njit, prange
import nn_common as C

D = 512
H = 1024
Q_GRP = 32
N_CLS = 16
B1_N = 64
BATCH = 32
BATCH_REPS = 4


@njit(cache=True)
def pack_bitnet_weights(out_dim: int, in_dim: int, seed: np.uint64) -> tuple[np.ndarray, np.ndarray]:
    n_bytes = in_dim // 4
    packed = np.empty((out_dim, n_bytes), dtype=np.uint8)
    scales = np.empty(out_dim, dtype=np.float32)
    state = seed
    inv_u53 = np.float64(1.0 / 9007199254740992.0)
    base_scale = 1.0 / math.sqrt(float(in_dim))
    for r in range(out_dim):
        state, su = C.splitmix64_next(state)
        u01 = np.float64(su >> np.uint64(11)) * inv_u53
        scales[r] = np.float32(base_scale * (0.8 + 0.4 * u01))
        for b in range(n_bytes):
            byte_val = np.uint8(0)
            for k in range(4):
                state, u = C.splitmix64_next(state)
                code = np.uint8(u % np.uint64(3))  # 0->0, 1->+1, 2->-1
                byte_val = np.uint8(byte_val | (code << np.uint8(2 * k)))
            packed[r, b] = byte_val
    return packed, scales


@njit(cache=True)
def pack_q4_0_weights(out_dim: int, in_dim: int, seed: np.uint64) -> tuple[np.ndarray, np.ndarray]:
    n_bytes = in_dim // 2
    n_grps = in_dim // Q_GRP
    packed = np.empty((out_dim, n_bytes), dtype=np.uint8)
    scales = np.empty((out_dim, n_grps), dtype=np.float32)
    state = seed
    inv_u53 = np.float64(1.0 / 9007199254740992.0)
    base_scale = 0.25 / math.sqrt(float(in_dim))
    for r in range(out_dim):
        for g in range(n_grps):
            state, su = C.splitmix64_next(state)
            u01 = np.float64(su >> np.uint64(11)) * inv_u53
            scales[r, g] = np.float32(base_scale * (0.7 + 0.6 * u01))
            base_b = g * (Q_GRP // 2)
            for k in range(Q_GRP // 2):
                state, u0 = C.splitmix64_next(state)
                state, u1 = C.splitmix64_next(state)
                q0 = np.uint8(u0 & np.uint64(15))
                q1 = np.uint8(u1 & np.uint64(15))
                packed[r, base_b + k] = np.uint8(q0 | (q1 << np.uint8(4)))
    return packed, scales


@njit(cache=True)
def rms_norm_1d(x: np.ndarray, gamma: np.ndarray, out: np.ndarray) -> None:
    n = x.shape[0]
    ss = np.float32(0.0)
    for i in range(n):
        ss += x[i] * x[i]
    inv = np.float32(1.0 / math.sqrt(float(ss) / float(n) + 1e-5))
    for i in range(n):
        out[i] = x[i] * inv * gamma[i]


@njit(cache=True)
def bitnet_matvec(packed: np.ndarray, scales: np.ndarray, x: np.ndarray, out: np.ndarray) -> None:
    out_dim, n_bytes = packed.shape
    for r in range(out_dim):
        acc = np.float32(0.0)
        for b in range(n_bytes):
            bv = packed[r, b]
            c = b * 4
            c0 = bv & np.uint8(3)
            if c0 == 1:
                acc += x[c]
            elif c0 == 2:
                acc -= x[c]
            c1 = (bv >> np.uint8(2)) & np.uint8(3)
            if c1 == 1:
                acc += x[c + 1]
            elif c1 == 2:
                acc -= x[c + 1]
            c2 = (bv >> np.uint8(4)) & np.uint8(3)
            if c2 == 1:
                acc += x[c + 2]
            elif c2 == 2:
                acc -= x[c + 2]
            c3 = (bv >> np.uint8(6)) & np.uint8(3)
            if c3 == 1:
                acc += x[c + 3]
            elif c3 == 2:
                acc -= x[c + 3]
        out[r] = acc * scales[r]


@njit(cache=True)
def q4_0_matvec(packed: np.ndarray, scales: np.ndarray, x: np.ndarray, out: np.ndarray) -> None:
    out_dim, n_grps = scales.shape
    half_g = Q_GRP // 2
    for r in range(out_dim):
        total = np.float32(0.0)
        for g in range(n_grps):
            g_acc = np.float32(0.0)
            base_b = g * half_g
            base_c = g * Q_GRP
            for k in range(half_g):
                bv = packed[r, base_b + k]
                q0 = np.float32(int(bv & np.uint8(15)) - 8)
                q1 = np.float32(int((bv >> np.uint8(4)) & np.uint8(15)) - 8)
                g_acc += q0 * x[base_c + 2 * k] + q1 * x[base_c + 2 * k + 1]
            total += g_acc * scales[r, g]
        out[r] = total


@njit(cache=True)
def forward_sample(
    x_in: np.ndarray,
    g0: np.ndarray, bu0: np.ndarray, bsu0: np.ndarray, bd0: np.ndarray, bsd0: np.ndarray,
    g1: np.ndarray, bu1: np.ndarray, bsu1: np.ndarray, bd1: np.ndarray, bsd1: np.ndarray,
    g2: np.ndarray, qu2: np.ndarray, qsu2: np.ndarray, qd2: np.ndarray, qsd2: np.ndarray,
    g3: np.ndarray, qu3: np.ndarray, qsu3: np.ndarray, qd3: np.ndarray, qsd3: np.ndarray,
    w_out: np.ndarray,
    h_cur: np.ndarray, h_norm: np.ndarray, mid: np.ndarray, delta: np.ndarray,
    h_mid_out: np.ndarray, logits_out: np.ndarray,
) -> None:
    for i in range(D):
        h_cur[i] = x_in[i]

    # Layer 0 (BitNet 1.58-bit + ReLU^2)
    rms_norm_1d(h_cur, g0, h_norm)
    bitnet_matvec(bu0, bsu0, h_norm, mid)
    for i in range(H):
        v = mid[i]
        mid[i] = v * v if v > np.float32(0.0) else np.float32(0.0)
    bitnet_matvec(bd0, bsd0, mid, delta)
    for i in range(D):
        h_cur[i] += delta[i]

    # Layer 1 (BitNet 1.58-bit + ReLU^2)
    rms_norm_1d(h_cur, g1, h_norm)
    bitnet_matvec(bu1, bsu1, h_norm, mid)
    for i in range(H):
        v = mid[i]
        mid[i] = v * v if v > np.float32(0.0) else np.float32(0.0)
    bitnet_matvec(bd1, bsd1, mid, delta)
    for i in range(D):
        h_cur[i] += delta[i]
        h_mid_out[i] = h_cur[i]

    # Layer 2 (INT4 Q4_0 + SiLU)
    rms_norm_1d(h_cur, g2, h_norm)
    q4_0_matvec(qu2, qsu2, h_norm, mid)
    for i in range(H):
        v = mid[i]
        mid[i] = np.float32(float(v) / (1.0 + math.exp(-float(v))))
    q4_0_matvec(qd2, qsd2, mid, delta)
    for i in range(D):
        h_cur[i] += delta[i]

    # Layer 3 (INT4 Q4_0 + SiLU)
    rms_norm_1d(h_cur, g3, h_norm)
    q4_0_matvec(qu3, qsu3, h_norm, mid)
    for i in range(H):
        v = mid[i]
        mid[i] = np.float32(float(v) / (1.0 + math.exp(-float(v))))
    q4_0_matvec(qd3, qsd3, mid, delta)
    for i in range(D):
        h_cur[i] += delta[i]

    # Output head
    for r in range(N_CLS):
        acc = np.float32(0.0)
        for c in range(D):
            acc += w_out[r, c] * h_cur[c]
        logits_out[r] = acc


@njit(cache=True)
def forward_batch_seq(
    xb: np.ndarray,
    g0: np.ndarray, bu0: np.ndarray, bsu0: np.ndarray, bd0: np.ndarray, bsd0: np.ndarray,
    g1: np.ndarray, bu1: np.ndarray, bsu1: np.ndarray, bd1: np.ndarray, bsd1: np.ndarray,
    g2: np.ndarray, qu2: np.ndarray, qsu2: np.ndarray, qd2: np.ndarray, qsd2: np.ndarray,
    g3: np.ndarray, qu3: np.ndarray, qsu3: np.ndarray, qd3: np.ndarray, qsd3: np.ndarray,
    w_out: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    b = xb.shape[0]
    h_mid = np.empty((b, D), dtype=np.float32)
    logits = np.empty((b, N_CLS), dtype=np.float32)
    h_cur = np.empty(D, dtype=np.float32)
    h_norm = np.empty(D, dtype=np.float32)
    mid = np.empty(H, dtype=np.float32)
    delta = np.empty(D, dtype=np.float32)
    for i in range(b):
        forward_sample(
            xb[i], g0, bu0, bsu0, bd0, bsd0, g1, bu1, bsu1, bd1, bsd1,
            g2, qu2, qsu2, qd2, qsd2, g3, qu3, qsu3, qd3, qsd3,
            w_out, h_cur, h_norm, mid, delta, h_mid[i], logits[i],
        )
    return h_mid, logits


@njit(cache=True, parallel=True)
def forward_batch_par(
    xb: np.ndarray,
    g0: np.ndarray, bu0: np.ndarray, bsu0: np.ndarray, bd0: np.ndarray, bsd0: np.ndarray,
    g1: np.ndarray, bu1: np.ndarray, bsu1: np.ndarray, bd1: np.ndarray, bsd1: np.ndarray,
    g2: np.ndarray, qu2: np.ndarray, qsu2: np.ndarray, qd2: np.ndarray, qsd2: np.ndarray,
    g3: np.ndarray, qu3: np.ndarray, qsu3: np.ndarray, qd3: np.ndarray, qsd3: np.ndarray,
    w_out: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    b = xb.shape[0]
    h_mid = np.empty((b, D), dtype=np.float32)
    logits = np.empty((b, N_CLS), dtype=np.float32)
    for i in prange(b):
        h_cur = np.empty(D, dtype=np.float32)
        h_norm = np.empty(D, dtype=np.float32)
        mid = np.empty(H, dtype=np.float32)
        delta = np.empty(D, dtype=np.float32)
        forward_sample(
            xb[i], g0, bu0, bsu0, bd0, bsd0, g1, bu1, bsu1, bd1, bsd1,
            g2, qu2, qsu2, qd2, qsd2, g3, qu3, qsu3, qd3, qsd3,
            w_out, h_cur, h_norm, mid, delta, h_mid[i], logits[i],
        )
    return h_mid, logits


def warmup() -> None:
    C.warmup_common()
    bu, bsu = pack_bitnet_weights(H, D, np.uint64(1))
    bd, bsd = pack_bitnet_weights(D, H, np.uint64(2))
    qu, qsu = pack_q4_0_weights(H, D, np.uint64(3))
    qd, qsd = pack_q4_0_weights(D, H, np.uint64(4))
    g = np.ones(D, dtype=np.float32)
    wo = np.ones((N_CLS, D), dtype=np.float32)
    xb = np.ones((2, D), dtype=np.float32)
    _ = forward_batch_seq(xb, g, bu, bsu, bd, bsd, g, bu, bsu, bd, bsd, g, qu, qsu, qd, qsd, g, qu, qsu, qd, qsd, wo)
    _ = forward_batch_par(xb, g, bu, bsu, bd, bsd, g, bu, bsu, bd, bsd, g, qu, qsu, qd, qsd, g, qu, qsu, qd, qsd, wo)


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    warmup()

    g0 = np.ones(D, dtype=np.float32)
    g1 = np.ones(D, dtype=np.float32)
    g2 = np.ones(D, dtype=np.float32)
    g3 = np.ones(D, dtype=np.float32)
    bu0, bsu0 = pack_bitnet_weights(H, D, np.uint64(0x1910))
    bd0, bsd0 = pack_bitnet_weights(D, H, np.uint64(0x1911))
    bu1, bsu1 = pack_bitnet_weights(H, D, np.uint64(0x1912))
    bd1, bsd1 = pack_bitnet_weights(D, H, np.uint64(0x1913))
    qu2, qsu2 = pack_q4_0_weights(H, D, np.uint64(0x1920))
    qd2, qsd2 = pack_q4_0_weights(D, H, np.uint64(0x1921))
    qu3, qsu3 = pack_q4_0_weights(H, D, np.uint64(0x1922))
    qd3, qsd3 = pack_q4_0_weights(D, H, np.uint64(0x1923))
    w_out = C.init_uniform((N_CLS, D), 0.05, 0x1930)

    x_b1 = C.init_normal((B1_N, D), 0.5, 0x1901)
    x_batch = C.init_normal((BATCH, D), 0.5, 0x1902)

    h_cur = np.empty(D, dtype=np.float32)
    h_norm = np.empty(D, dtype=np.float32)
    mid = np.empty(H, dtype=np.float32)
    delta = np.empty(D, dtype=np.float32)
    h_mid_1 = np.empty(D, dtype=np.float32)
    log_1 = np.empty(N_CLS, dtype=np.float32)

    t0 = time.perf_counter_ns()
    b1_lat_us: list[float] = []
    exact_vals: list[int] = []
    b1_norm_sum = 0.0
    for i in range(B1_N):
        ts = time.perf_counter_ns()
        forward_sample(
            x_b1[i], g0, bu0, bsu0, bd0, bsd0, g1, bu1, bsu1, bd1, bsd1,
            g2, qu2, qsu2, qd2, qsd2, g3, qu3, qsu3, qd3, qsd3,
            w_out, h_cur, h_norm, mid, delta, h_mid_1, log_1,
        )
        b1_lat_us.append((time.perf_counter_ns() - ts) / 1_000.0)
        exact_vals.append(int(np.argmax(log_1)))
        b1_norm_sum += C.l2_norm_f64(log_1)

    tb = time.perf_counter_ns()
    batch_fn = forward_batch_par if n_threads > 1 else forward_batch_seq
    h_mid = np.empty((BATCH, D), dtype=np.float32)
    logits = np.empty((BATCH, N_CLS), dtype=np.float32)
    for _ in range(BATCH_REPS):
        h_mid, logits = batch_fn(
            x_batch, g0, bu0, bsu0, bd0, bsd0, g1, bu1, bsu1, bd1, bsd1,
            g2, qu2, qsu2, qd2, qsd2, g3, qu3, qsu3, qd3, qsd3, w_out,
        )
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0
    for i in range(BATCH):
        exact_vals.append(int(np.argmax(logits[i])))

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    h_exact = f"{C.fnv1a_u64_ints(exact_vals):016x}"
    v0 = b1_norm_sum / B1_N
    v1 = C.l2_norm_f64(h_mid)
    v2 = C.l2_norm_f64(logits)
    chk = C.format_validation(h_exact, v0, v1, v2)
    throughput = (B1_N + BATCH * BATCH_REPS) / (elapsed_ms / 1000.0)
    C.print_result(
        "ex19_bitnet_q4", n_threads, elapsed_ms, chk,
        b1_p50_us=C.percentile_us(b1_lat_us, 50.0),
        b1_p99_us=C.percentile_us(b1_lat_us, 99.0),
        batch_ms=batch_ms, train_ms=0.0, throughput=throughput, unit="tok/s",
    )


if __name__ == "__main__":
    main()
