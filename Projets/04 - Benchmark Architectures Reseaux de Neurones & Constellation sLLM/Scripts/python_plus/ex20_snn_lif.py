"""
EX20 — SNN (Spiking Neural Network LIF événementiel creux) (Python+ : Numba).
256 -> 512 -> 256 -> 16, T=64 pas, propagation événementielle creuse (~10% spikes).
Streaming 64×B=1 + Batch B=32 (4 reps).
"""

from __future__ import annotations

import time
import numpy as np
from numba import njit, prange
import nn_common as C

D0 = 256
D1 = 512
D2 = 256
D3 = 16
T_STEPS = 64
B1_N = 64
BATCH = 32
BATCH_REPS = 4
DECAY = np.float32(0.85)
DECAY_OUT = np.float32(0.92)
V_TH = np.float32(1.0)
I_BIAS1 = np.float32(0.09)
I_BIAS2 = np.float32(0.08)


@njit(cache=True)
def snn_forward_sample(
    rates: np.ndarray,
    w01: np.ndarray,
    w12: np.ndarray,
    w23: np.ndarray,
    out_logits: np.ndarray,
) -> np.int64:
    u_in = np.zeros(D0, dtype=np.float32)
    v1 = np.zeros(D1, dtype=np.float32)
    v2 = np.zeros(D2, dtype=np.float32)
    v3 = np.zeros(D3, dtype=np.float32)
    acc = np.zeros(D3, dtype=np.float32)
    s0 = np.empty(D0, dtype=np.int32)
    s1 = np.empty(D1, dtype=np.int32)
    s2 = np.empty(D2, dtype=np.int32)
    total_spikes = np.int64(0)

    for _t in range(T_STEPS):
        # 1) Encodeur de spikes d'entrée (Integrate-and-Fire déterministe)
        n0 = 0
        for i in range(D0):
            val = u_in[i] + rates[i]
            if val >= V_TH:
                val -= V_TH
                s0[n0] = i
                n0 += 1
            u_in[i] = val

        # 2) Couche cachée 1 (LIF + propagation événementielle creuse)
        for j in range(D1):
            v1[j] = v1[j] * DECAY + I_BIAS1
        for k in range(n0):
            src = s0[k]
            for j in range(D1):
                v1[j] += w01[src, j]
        n1 = 0
        for j in range(D1):
            if v1[j] >= V_TH:
                v1[j] -= V_TH
                s1[n1] = j
                n1 += 1
        total_spikes += n1

        # 3) Couche cachée 2 (LIF + propagation événementielle creuse)
        for j in range(D2):
            v2[j] = v2[j] * DECAY + I_BIAS2
        for k in range(n1):
            src = s1[k]
            for j in range(D2):
                v2[j] += w12[src, j]
        n2 = 0
        for j in range(D2):
            if v2[j] >= V_TH:
                v2[j] -= V_TH
                s2[n2] = j
                n2 += 1
        total_spikes += n2

        # 4) Readout membranaire non-spiking
        for c in range(D3):
            v3[c] = v3[c] * DECAY_OUT
        for k in range(n2):
            src = s2[k]
            for c in range(D3):
                v3[c] += w23[src, c]
        for c in range(D3):
            acc[c] += v3[c]

    inv_t = np.float32(1.0 / T_STEPS)
    for c in range(D3):
        out_logits[c] = acc[c] * inv_t
    return total_spikes


@njit(cache=True)
def snn_batch_seq(rates_b: np.ndarray, w01: np.ndarray, w12: np.ndarray, w23: np.ndarray) -> np.ndarray:
    b = rates_b.shape[0]
    out = np.empty((b, D3), dtype=np.float32)
    for i in range(b):
        _ = snn_forward_sample(rates_b[i], w01, w12, w23, out[i])
    return out


@njit(cache=True, parallel=True)
def snn_batch_par(rates_b: np.ndarray, w01: np.ndarray, w12: np.ndarray, w23: np.ndarray) -> np.ndarray:
    b = rates_b.shape[0]
    out = np.empty((b, D3), dtype=np.float32)
    for i in prange(b):
        _ = snn_forward_sample(rates_b[i], w01, w12, w23, out[i])
    return out


def warmup() -> None:
    C.warmup_common()
    r = np.full((2, D0), 0.1, dtype=np.float32)
    w01 = np.full((D0, D1), 0.05, dtype=np.float32)
    w12 = np.full((D1, D2), 0.05, dtype=np.float32)
    w23 = np.full((D2, D3), 0.05, dtype=np.float32)
    _ = snn_batch_seq(r, w01, w12, w23)
    _ = snn_batch_par(r, w01, w12, w23)


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    warmup()

    w01 = C.init_uniform((D0, D1), 0.28, 0x2010)
    w12 = C.init_uniform((D1, D2), 0.24, 0x2011)
    w23 = C.init_uniform((D2, D3), 0.30, 0x2012)
    r_b1 = (np.float32(0.11) + C.init_uniform((B1_N, D0), 0.07, 0x2001)).astype(np.float32)
    r_batch = (np.float32(0.11) + C.init_uniform((BATCH, D0), 0.07, 0x2002)).astype(np.float32)

    out1 = np.empty(D3, dtype=np.float32)
    t0 = time.perf_counter_ns()
    b1_lat_us: list[float] = []
    exact_vals: list[int] = []
    b1_norm_sum = 0.0
    total_spikes_b1 = 0
    for i in range(B1_N):
        ts = time.perf_counter_ns()
        sp = int(snn_forward_sample(r_b1[i], w01, w12, w23, out1))
        b1_lat_us.append((time.perf_counter_ns() - ts) / 1_000.0)
        total_spikes_b1 += sp
        exact_vals.append(int(np.argmax(out1)))
        b1_norm_sum += C.l2_norm_f64(out1)

    tb = time.perf_counter_ns()
    batch_fn = snn_batch_par if n_threads > 1 else snn_batch_seq
    bout = np.empty((BATCH, D3), dtype=np.float32)
    for _ in range(BATCH_REPS):
        bout = batch_fn(r_batch, w01, w12, w23)
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0
    for i in range(BATCH):
        exact_vals.append(int(np.argmax(bout[i])))
    exact_vals.append(total_spikes_b1)

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    h_exact = f"{C.fnv1a_u64_ints(exact_vals):016x}"
    v0 = total_spikes_b1 / float(B1_N * T_STEPS * (D1 + D2))
    v1 = b1_norm_sum / B1_N
    v2 = C.l2_norm_f64(bout)
    chk = C.format_validation(h_exact, v0, v1, v2)
    throughput = ((B1_N + BATCH * BATCH_REPS) * T_STEPS) / (elapsed_ms / 1000.0)
    C.print_result(
        "ex20_snn_lif", n_threads, elapsed_ms, chk,
        b1_p50_us=C.percentile_us(b1_lat_us, 50.0),
        b1_p99_us=C.percentile_us(b1_lat_us, 99.0),
        batch_ms=batch_ms, train_ms=0.0, throughput=throughput, unit="steps/s",
    )


if __name__ == "__main__":
    main()
