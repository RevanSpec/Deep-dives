#!/usr/bin/env python3
"""EX15 - Machine Learning : Transformer Causal Multi-Head Self-Attention + LayerNorm - Python+ (Numba @njit + BLAS)."""

import math
import time

import numba as nb
import numpy as np

SEQ_LEN = 96
D_MODEL = 64
N_HEADS = 4
D_HEAD = 16
N_BATCHES = 16
LN_EPS = 1.0e-5


@nb.njit(cache=True)
def init_matrix(rows: int, cols: int, state: np.uint64, scale_amp: float) -> tuple[np.uint64, np.ndarray]:
    mult = np.uint64(2685821657736338717)
    s12 = np.uint64(12)
    s25 = np.uint64(25)
    s27 = np.uint64(27)
    s11 = np.uint64(11)
    scale = 1.0 / 9007199254740992.0

    mat = np.empty((rows, cols), dtype=np.float64)
    for r in range(rows):
        for c in range(cols):
            state ^= state >> s12
            state ^= state << s25
            state ^= state >> s27
            v = state * mult
            mat[r, c] = ((np.float64(v >> s11) * scale) * 2.0 - 1.0) * scale_amp
    return state, mat


@nb.njit(cache=True)
def init_all() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    state = np.uint64(0x5452414E53464F52)
    w_scale = math.sqrt(6.0 / (D_MODEL + D_MODEL))
    state, wq = init_matrix(D_MODEL, D_MODEL, state, w_scale)
    state, wk = init_matrix(D_MODEL, D_MODEL, state, w_scale)
    state, wv = init_matrix(D_MODEL, D_MODEL, state, w_scale)
    state, wo = init_matrix(D_MODEL, D_MODEL, state, w_scale)

    batches = np.empty((N_BATCHES, SEQ_LEN, D_MODEL), dtype=np.float64)
    for b in range(N_BATCHES):
        state, xb = init_matrix(SEQ_LEN, D_MODEL, state, 1.0)
        batches[b] = xb
    return batches, wq, wk, wv, wo


@nb.njit(cache=True)
def run_transformer_batches(
    batches: np.ndarray,
    wq: np.ndarray,
    wk: np.ndarray,
    wv: np.ndarray,
    wo: np.ndarray,
) -> tuple[int, float, float]:
    n_b = batches.shape[0]
    inv_sqrt_dk = 1.0 / math.sqrt(float(D_HEAD))
    inv_d = 1.0 / D_MODEL

    norm_ok = 1
    total_energy = 0.0
    weighted_acc = 0.0

    attn_out = np.empty((SEQ_LEN, D_MODEL), dtype=np.float64)
    y = np.empty((SEQ_LEN, D_MODEL), dtype=np.float64)
    scores = np.empty(SEQ_LEN, dtype=np.float64)

    for b_idx in range(n_b):
        x = np.ascontiguousarray(batches[b_idx])
        q = np.dot(x, wq)
        k = np.dot(x, wk)
        v = np.dot(x, wv)

        for i in range(SEQ_LEN):
            for d in range(D_MODEL):
                attn_out[i, d] = 0.0

        for h in range(N_HEADS):
            h_off = h * D_HEAD
            for i in range(SEQ_LEN):
                max_s = -1.0e300
                for j in range(i + 1):
                    dot = 0.0
                    for d in range(D_HEAD):
                        dot += q[i, h_off + d] * k[j, h_off + d]
                    s = dot * inv_sqrt_dk
                    scores[j] = s
                    if s > max_s:
                        max_s = s

                sum_w = 0.0
                for j in range(i + 1):
                    w = math.exp(scores[j] - max_s)
                    scores[j] = w
                    sum_w += w
                inv_sum = 1.0 / sum_w

                for j in range(i + 1):
                    wj = scores[j] * inv_sum
                    for d in range(D_HEAD):
                        attn_out[i, h_off + d] += wj * v[j, h_off + d]

        proj = np.dot(attn_out, wo)

        for i in range(SEQ_LEN):
            mean = 0.0
            for d in range(D_MODEL):
                val = x[i, d] + proj[i, d]
                y[i, d] = val
                mean += val
            mean *= inv_d
            var = 0.0
            for d in range(D_MODEL):
                diff = y[i, d] - mean
                var += diff * diff
            inv_std = 1.0 / math.sqrt(var * inv_d + LN_EPS)
            for d in range(D_MODEL):
                y[i, d] = (y[i, d] - mean) * inv_std

        # Verification invariants LayerNorm sur dernier token
        m = 0.0
        for d in range(D_MODEL):
            m += y[SEQ_LEN - 1, d]
        m *= inv_d
        vr = 0.0
        for d in range(D_MODEL):
            df = y[SEQ_LEN - 1, d] - m
            vr += df * df
        vr *= inv_d
        if abs(m) > 1.0e-6 or abs(vr - 1.0) > 1.0e-3:
            norm_ok = 0

        idx = 0
        for i in range(SEQ_LEN):
            for d in range(D_MODEL):
                val = y[i, d]
                total_energy += val * val
                weighted_acc += val * (((idx + b_idx) % 11) - 5)
                idx += 1

    return norm_ok, total_energy, weighted_acc


def main() -> None:
    batches, wq, wk, wv, wo = init_all()
    # Chauffe JIT + BLAS hors chrono
    _ = run_transformer_batches(batches[:1], wq, wk, wv, wo)

    t0 = time.perf_counter_ns()
    norm_ok, total_energy, weighted_acc = run_transformer_batches(batches, wq, wk, wv, wo)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    en_q = int(total_energy * 10.0 + 0.5)
    wa_q = int(abs(weighted_acc) * 100.0 + 0.5)
    print(f"RESULT|exercise=ex15_ml_attention|lang=python_plus|elapsed_ms={elapsed_ms:.6f}|checksum={norm_ok}:{en_q}:{wa_q}")


if __name__ == "__main__":
    main()
