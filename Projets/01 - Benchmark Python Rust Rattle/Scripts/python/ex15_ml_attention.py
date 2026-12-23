#!/usr/bin/env python3
"""EX15 - Machine Learning : Transformer Causal Multi-Head Self-Attention + LayerNorm - Python."""

import math
import time

SEQ_LEN = 96
D_MODEL = 64
N_HEADS = 4
D_HEAD = 16
N_BATCHES = 16
LN_EPS = 1.0e-5
MASK64 = 0xFFFFFFFFFFFFFFFF
MULT = 2685821657736338717
SCALE = 1.0 / 9007199254740992.0


def init_matrix(rows: int, cols: int, state: int, scale: float) -> tuple[int, list[float]]:
    mat = [0.0] * (rows * cols)
    for idx in range(rows * cols):
        state ^= state >> 12
        state = (state ^ (state << 25)) & MASK64
        state ^= state >> 27
        r = (state * MULT) & MASK64
        mat[idx] = (((r >> 11) * SCALE) * 2.0 - 1.0) * scale
    return state, mat


def matmul(a: list[float], b: list[float], m: int, k_dim: int, n: int) -> list[float]:
    out = [0.0] * (m * n)
    for i in range(m):
        a_off = i * k_dim
        o_off = i * n
        for k in range(k_dim):
            aik = a[a_off + k]
            b_off = k * n
            for j in range(n):
                out[o_off + j] += aik * b[b_off + j]
    return out


def transformer_block(
    x: list[float], wq: list[float], wk: list[float], wv: list[float], wo: list[float]
) -> list[float]:
    q = matmul(x, wq, SEQ_LEN, D_MODEL, D_MODEL)
    k = matmul(x, wk, SEQ_LEN, D_MODEL, D_MODEL)
    v = matmul(x, wv, SEQ_LEN, D_MODEL, D_MODEL)

    attn_out = [0.0] * (SEQ_LEN * D_MODEL)
    inv_sqrt_dk = 1.0 / math.sqrt(D_HEAD)
    exp = math.exp
    scores = [0.0] * SEQ_LEN

    for h in range(N_HEADS):
        h_off = h * D_HEAD
        for i in range(SEQ_LEN):
            qi_off = i * D_MODEL + h_off
            max_s = -1.0e300
            # Masque causal auto-regressif : seuls j <= i sont visibles
            for j in range(i + 1):
                kj_off = j * D_MODEL + h_off
                dot = 0.0
                for d in range(D_HEAD):
                    dot += q[qi_off + d] * k[kj_off + d]
                s = dot * inv_sqrt_dk
                scores[j] = s
                if s > max_s:
                    max_s = s

            sum_w = 0.0
            for j in range(i + 1):
                w = exp(scores[j] - max_s)
                scores[j] = w
                sum_w += w
            inv_sum = 1.0 / sum_w

            out_off = i * D_MODEL + h_off
            for j in range(i + 1):
                wj = scores[j] * inv_sum
                vj_off = j * D_MODEL + h_off
                for d in range(D_HEAD):
                    attn_out[out_off + d] += wj * v[vj_off + d]

    proj = matmul(attn_out, wo, SEQ_LEN, D_MODEL, D_MODEL)

    # Connexion residuelle + LayerNorm par token
    y = [0.0] * (SEQ_LEN * D_MODEL)
    inv_d = 1.0 / D_MODEL
    sqrt = math.sqrt
    for i in range(SEQ_LEN):
        off = i * D_MODEL
        mean = 0.0
        for d in range(D_MODEL):
            val = x[off + d] + proj[off + d]
            y[off + d] = val
            mean += val
        mean *= inv_d
        var = 0.0
        for d in range(D_MODEL):
            diff = y[off + d] - mean
            var += diff * diff
        inv_std = 1.0 / sqrt(var * inv_d + LN_EPS)
        for d in range(D_MODEL):
            y[off + d] = (y[off + d] - mean) * inv_std

    return y


def main() -> None:
    state = 0x5452414E53464F52
    w_scale = math.sqrt(6.0 / (D_MODEL + D_MODEL))
    state, wq = init_matrix(D_MODEL, D_MODEL, state, w_scale)
    state, wk = init_matrix(D_MODEL, D_MODEL, state, w_scale)
    state, wv = init_matrix(D_MODEL, D_MODEL, state, w_scale)
    state, wo = init_matrix(D_MODEL, D_MODEL, state, w_scale)

    batches: list[list[float]] = []
    for _ in range(N_BATCHES):
        state, xb = init_matrix(SEQ_LEN, D_MODEL, state, 1.0)
        batches.append(xb)

    t0 = time.perf_counter_ns()
    norm_ok = 1
    total_energy = 0.0
    weighted_acc = 0.0

    for b_idx in range(N_BATCHES):
        out = transformer_block(batches[b_idx], wq, wk, wv, wo)
        # Verification des invariants LayerNorm (moyenne ~ 0, variance ~ 1) sur le dernier token
        last_off = (SEQ_LEN - 1) * D_MODEL
        m = sum(out[last_off : last_off + D_MODEL]) / D_MODEL
        v = sum((out[last_off + d] - m) ** 2 for d in range(D_MODEL)) / D_MODEL
        if abs(m) > 1.0e-6 or abs(v - 1.0) > 1.0e-3:
            norm_ok = 0
        for idx, val in enumerate(out):
            total_energy += val * val
            weighted_acc += val * (((idx + b_idx) % 11) - 5)

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    en_q = int(total_energy * 10.0 + 0.5)
    wa_q = int(abs(weighted_acc) * 100.0 + 0.5)
    print(f"RESULT|exercise=ex15_ml_attention|lang=python|elapsed_ms={elapsed_ms:.6f}|checksum={norm_ok}:{en_q}:{wa_q}")


if __name__ == "__main__":
    main()
