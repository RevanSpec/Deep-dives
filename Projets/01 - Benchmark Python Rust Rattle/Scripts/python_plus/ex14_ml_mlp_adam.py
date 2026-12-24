#!/usr/bin/env python3
"""EX14 - Machine Learning : Reseau de Neurones MLP (16->48->4) + Backprop + Adam - Python+ (Numba @njit + BLAS)."""

import math
import time

import numba as nb
import numpy as np

N_SAMPLES = 512
D_IN = 16
D_HID = 48
D_OUT = 4
EPOCHS = 120
LR = 0.015
BETA1 = 0.9
BETA2 = 0.999
EPS = 1.0e-8


@nb.njit(cache=True)
def generate_nonlinear_4class(n: int, d_in: int) -> tuple[np.ndarray, np.ndarray]:
    state = np.uint64(0x4D4C505F4144414D)
    mult = np.uint64(2685821657736338717)
    s12 = np.uint64(12)
    s25 = np.uint64(25)
    s27 = np.uint64(27)
    s11 = np.uint64(11)
    scale = 1.0 / 9007199254740992.0

    x = np.empty((n, d_in), dtype=np.float64)
    y = np.empty(n, dtype=np.int64)

    for i in range(n):
        state ^= state >> s12
        state ^= state << s25
        state ^= state >> s27
        u0 = np.float64((state * mult) >> s11) * scale

        state ^= state >> s12
        state ^= state << s25
        state ^= state >> s27
        u1 = np.float64((state * mult) >> s11) * scale

        px = u0 * 4.0 - 2.0
        py = u1 * 4.0 - 2.0
        r2 = px * px + py * py
        xor_bit = 1 if (px * py >= 0.0) else 0
        ring_bit = 1 if (r2 >= 1.6) else 0
        y[i] = (ring_bit << 1) | xor_bit

        x[i, 0] = px
        x[i, 1] = py
        x[i, 2] = px * px - py * py
        x[i, 3] = px * py
        for j in range(4, d_in):
            state ^= state >> s12
            state ^= state << s25
            state ^= state >> s27
            uj = np.float64((state * mult) >> s11) * scale
            noise = uj * 0.5 - 0.25
            x[i, j] = 0.4 * px * ((j % 3) - 1) - 0.3 * py * ((j % 2) * 2 - 1) + noise

    return x, y


@nb.njit(cache=True, inline="always")
def adam_step_1d(
    param: np.ndarray,
    grad: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    lr_corr: float,
    inv_bc2_sqrt: float,
) -> None:
    one_m_b1 = 1.0 - BETA1
    one_m_b2 = 1.0 - BETA2
    for idx in range(param.shape[0]):
        g = grad[idx]
        mi = BETA1 * m[idx] + one_m_b1 * g
        vi = BETA2 * v[idx] + one_m_b2 * (g * g)
        m[idx] = mi
        v[idx] = vi
        param[idx] -= lr_corr * mi / (math.sqrt(vi) * inv_bc2_sqrt + EPS)


@nb.njit(cache=True)
def eval_loss_acc(
    x: np.ndarray,
    y: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
) -> tuple[float, int]:
    n = x.shape[0]
    h_pre = np.dot(x, w1)
    h_act = np.empty_like(h_pre)
    for i in range(n):
        for j in range(D_HID):
            s = h_pre[i, j] + b1[j]
            h_act[i, j] = s if s > 0.0 else 0.01 * s

    logits = np.dot(h_act, w2)
    loss = 0.0
    correct = 0
    for i in range(n):
        l0 = logits[i, 0] + b2[0]
        l1 = logits[i, 1] + b2[1]
        l2 = logits[i, 2] + b2[2]
        l3 = logits[i, 3] + b2[3]

        max_l = l0
        best_c = 0
        if l1 > max_l:
            max_l = l1
            best_c = 1
        if l2 > max_l:
            max_l = l2
            best_c = 2
        if l3 > max_l:
            max_l = l3
            best_c = 3

        yi = y[i]
        if best_c == yi:
            correct += 1
        sum_exp = math.exp(l0 - max_l) + math.exp(l1 - max_l) + math.exp(l2 - max_l) + math.exp(l3 - max_l)
        ly = l0 if yi == 0 else (l1 if yi == 1 else (l2 if yi == 2 else l3))
        loss -= (ly - max_l) - math.log(sum_exp)

    return loss / n, correct


@nb.njit(cache=True)
def train_mlp(x: np.ndarray, y: np.ndarray, epochs: int) -> tuple[int, float, float, float]:
    n = x.shape[0]
    state = np.uint64(0x9988776655443322)
    mult = np.uint64(2685821657736338717)
    s12 = np.uint64(12)
    s25 = np.uint64(25)
    s27 = np.uint64(27)
    s11 = np.uint64(11)
    scale = 1.0 / 9007199254740992.0

    s1 = math.sqrt(6.0 / (D_IN + D_HID))
    s2 = math.sqrt(6.0 / (D_HID + D_OUT))

    w1 = np.empty((D_IN, D_HID), dtype=np.float64)
    for k in range(D_IN):
        for j in range(D_HID):
            state ^= state >> s12
            state ^= state << s25
            state ^= state >> s27
            u = np.float64((state * mult) >> s11) * scale
            w1[k, j] = (u * 2.0 - 1.0) * s1
    b1 = np.zeros(D_HID, dtype=np.float64)

    w2 = np.empty((D_HID, D_OUT), dtype=np.float64)
    for j in range(D_HID):
        for c in range(D_OUT):
            state ^= state >> s12
            state ^= state << s25
            state ^= state >> s27
            u = np.float64((state * mult) >> s11) * scale
            w2[j, c] = (u * 2.0 - 1.0) * s2
    b2 = np.zeros(D_OUT, dtype=np.float64)

    init_loss, _ = eval_loss_acc(x, y, w1, b1, w2, b2)

    w1_flat = w1.ravel()
    w2_flat = w2.ravel()
    mw1 = np.zeros(D_IN * D_HID, dtype=np.float64)
    vw1 = np.zeros(D_IN * D_HID, dtype=np.float64)
    mb1 = np.zeros(D_HID, dtype=np.float64)
    vb1 = np.zeros(D_HID, dtype=np.float64)
    mw2 = np.zeros(D_HID * D_OUT, dtype=np.float64)
    vw2 = np.zeros(D_HID * D_OUT, dtype=np.float64)
    mb2 = np.zeros(D_OUT, dtype=np.float64)
    vb2 = np.zeros(D_OUT, dtype=np.float64)

    h_pre = np.empty((n, D_HID), dtype=np.float64)
    h_act = np.empty((n, D_HID), dtype=np.float64)
    dlogits = np.empty((n, D_OUT), dtype=np.float64)
    dh = np.empty((n, D_HID), dtype=np.float64)
    db1 = np.empty(D_HID, dtype=np.float64)
    db2 = np.empty(D_OUT, dtype=np.float64)

    xt = np.ascontiguousarray(x.T)
    b1_pow = 1.0
    b2_pow = 1.0
    inv_n = 1.0 / n

    for _ in range(epochs):
        # Forward couche 1 (DGEMM) + LeakyReLU
        z1 = np.dot(x, w1)
        for i in range(n):
            for j in range(D_HID):
                s = z1[i, j] + b1[j]
                h_pre[i, j] = s
                h_act[i, j] = s if s > 0.0 else 0.01 * s

        # Forward couche 2 (DGEMM) + Softmax stable
        z2 = np.dot(h_act, w2)
        db2[0] = 0.0
        db2[1] = 0.0
        db2[2] = 0.0
        db2[3] = 0.0
        for i in range(n):
            l0 = z2[i, 0] + b2[0]
            l1 = z2[i, 1] + b2[1]
            l2 = z2[i, 2] + b2[2]
            l3 = z2[i, 3] + b2[3]
            max_l = l0
            if l1 > max_l:
                max_l = l1
            if l2 > max_l:
                max_l = l2
            if l3 > max_l:
                max_l = l3
            e0 = math.exp(l0 - max_l)
            e1 = math.exp(l1 - max_l)
            e2 = math.exp(l2 - max_l)
            e3 = math.exp(l3 - max_l)
            inv_s = 1.0 / (e0 + e1 + e2 + e3)
            d0 = e0 * inv_s * inv_n
            d1 = e1 * inv_s * inv_n
            d2 = e2 * inv_s * inv_n
            d3 = e3 * inv_s * inv_n
            yi = y[i]
            if yi == 0:
                d0 -= inv_n
            elif yi == 1:
                d1 -= inv_n
            elif yi == 2:
                d2 -= inv_n
            else:
                d3 -= inv_n
            dlogits[i, 0] = d0
            dlogits[i, 1] = d1
            dlogits[i, 2] = d2
            dlogits[i, 3] = d3
            db2[0] += d0
            db2[1] += d1
            db2[2] += d2
            db2[3] += d3

        # Backward couche 2 (DGEMM)
        dw2 = np.dot(np.ascontiguousarray(h_act.T), dlogits)
        dh_act = np.dot(dlogits, np.ascontiguousarray(w2.T))

        for j in range(D_HID):
            db1[j] = 0.0
        for i in range(n):
            for j in range(D_HID):
                v = dh_act[i, j] if h_pre[i, j] > 0.0 else 0.01 * dh_act[i, j]
                dh[i, j] = v
                db1[j] += v

        # Backward couche 1 (DGEMM)
        dw1 = np.dot(xt, dh)

        b1_pow *= BETA1
        b2_pow *= BETA2
        lr_corr = LR / (1.0 - b1_pow)
        inv_bc2_sqrt = 1.0 / math.sqrt(1.0 - b2_pow)

        adam_step_1d(w1_flat, dw1.ravel(), mw1, vw1, lr_corr, inv_bc2_sqrt)
        adam_step_1d(b1, db1, mb1, vb1, lr_corr, inv_bc2_sqrt)
        adam_step_1d(w2_flat, dw2.ravel(), mw2, vw2, lr_corr, inv_bc2_sqrt)
        adam_step_1d(b2, db2, mb2, vb2, lr_corr, inv_bc2_sqrt)

    final_loss, correct = eval_loss_acc(x, y, w1, b1, w2, b2)
    wn2 = 0.0
    for idx in range(w1_flat.shape[0]):
        wn2 += w1_flat[idx] * w1_flat[idx]
    for idx in range(w2_flat.shape[0]):
        wn2 += w2_flat[idx] * w2_flat[idx]
    return correct, init_loss, final_loss, math.sqrt(wn2)


def main() -> None:
    x, y = generate_nonlinear_4class(N_SAMPLES, D_IN)
    # Chauffe JIT + BLAS hors chrono
    _ = train_mlp(x[:32], y[:32], 1)

    t0 = time.perf_counter_ns()
    correct, init_l, final_l, w_norm = train_mlp(x, y, EPOCHS)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    il_q = int(init_l * 10_000.0 + 0.5)
    fl_q = int(final_l * 10_000.0 + 0.5)
    wn_q = int(w_norm * 10_000.0 + 0.5)
    print(f"RESULT|exercise=ex14_ml_mlp_adam|lang=python_plus|elapsed_ms={elapsed_ms:.6f}|checksum={correct}:{il_q}:{fl_q}:{wn_q}")


if __name__ == "__main__":
    main()
