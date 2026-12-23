#!/usr/bin/env python3
"""EX14 - Machine Learning : Reseau de Neurones MLP (16->48->4) + Backprop + Adam - Python."""

import math
import time

N_SAMPLES = 512
D_IN = 16
D_HID = 48
D_OUT = 4
EPOCHS = 120
LR = 0.015
BETA1 = 0.9
BETA2 = 0.999
EPS = 1.0e-8
MASK64 = 0xFFFFFFFFFFFFFFFF
MULT = 2685821657736338717
SCALE = 1.0 / 9007199254740992.0


def next_u01(state: int) -> tuple[int, float]:
    state ^= state >> 12
    state = (state ^ (state << 25)) & MASK64
    state ^= state >> 27
    r = (state * MULT) & MASK64
    return state, (r >> 11) * SCALE


def generate_nonlinear_4class(n: int, d_in: int) -> tuple[list[float], list[int]]:
    state = 0x4D4C505F4144414D
    x = [0.0] * (n * d_in)
    y = [0] * n

    for i in range(n):
        row = i * d_in
        state, u0 = next_u01(state)
        state, u1 = next_u01(state)
        px = u0 * 4.0 - 2.0
        py = u1 * 4.0 - 2.0
        r2 = px * px + py * py
        xor_bit = 1 if (px * py >= 0.0) else 0
        ring_bit = 1 if (r2 >= 1.6) else 0
        y[i] = (ring_bit << 1) | xor_bit

        x[row + 0] = px
        x[row + 1] = py
        x[row + 2] = px * px - py * py
        x[row + 3] = px * py
        for j in range(4, d_in):
            state, uj = next_u01(state)
            noise = uj * 0.5 - 0.25
            x[row + j] = 0.4 * px * (((j % 3) - 1)) - 0.3 * py * ((j % 2) * 2 - 1) + noise

    return x, y


def adam_step(
    param: list[float],
    grad: list[float],
    m: list[float],
    v: list[float],
    lr_corr: float,
    b1: float,
    b2: float,
    inv_bc2_sqrt: float,
) -> None:
    sqrt = math.sqrt
    one_m_b1 = 1.0 - b1
    one_m_b2 = 1.0 - b2
    for idx in range(len(param)):
        g = grad[idx]
        mi = b1 * m[idx] + one_m_b1 * g
        vi = b2 * v[idx] + one_m_b2 * (g * g)
        m[idx] = mi
        v[idx] = vi
        param[idx] -= lr_corr * mi / (sqrt(vi) * inv_bc2_sqrt + EPS)


def eval_loss_acc(
    x: list[float], y: list[int], w1: list[float], b1: list[float], w2: list[float], b2: list[float]
) -> tuple[float, int]:
    exp = math.exp
    ln = math.log
    loss = 0.0
    correct = 0

    for i in range(N_SAMPLES):
        x_off = i * D_IN
        h = [0.0] * D_HID
        for j in range(D_HID):
            s = b1[j]
            for k in range(D_IN):
                s += x[x_off + k] * w1[k * D_HID + j]
            h[j] = s if s > 0.0 else 0.01 * s

        logits = [0.0] * D_OUT
        max_l = -1.0e300
        best_c = 0
        for c in range(D_OUT):
            s = b2[c]
            for j in range(D_HID):
                s += h[j] * w2[j * D_OUT + c]
            logits[c] = s
            if s > max_l:
                max_l = s
                best_c = c

        if best_c == y[i]:
            correct += 1
        sum_exp = 0.0
        for c in range(D_OUT):
            sum_exp += exp(logits[c] - max_l)
        log_prob = (logits[y[i]] - max_l) - ln(sum_exp)
        loss -= log_prob

    return loss / N_SAMPLES, correct


def train_mlp(x: list[float], y: list[int]) -> tuple[int, float, float, float]:
    state = 0x9988776655443322
    s1 = math.sqrt(6.0 / (D_IN + D_HID))
    s2 = math.sqrt(6.0 / (D_HID + D_OUT))

    w1 = [0.0] * (D_IN * D_HID)
    for idx in range(len(w1)):
        state, u = next_u01(state)
        w1[idx] = (u * 2.0 - 1.0) * s1
    b1 = [0.0] * D_HID

    w2 = [0.0] * (D_HID * D_OUT)
    for idx in range(len(w2)):
        state, u = next_u01(state)
        w2[idx] = (u * 2.0 - 1.0) * s2
    b2 = [0.0] * D_OUT

    init_loss, _ = eval_loss_acc(x, y, w1, b1, w2, b2)

    mw1, vw1 = [0.0] * len(w1), [0.0] * len(w1)
    mb1, vb1 = [0.0] * len(b1), [0.0] * len(b1)
    mw2, vw2 = [0.0] * len(w2), [0.0] * len(w2)
    mb2, vb2 = [0.0] * len(b2), [0.0] * len(b2)

    h_pre = [0.0] * (N_SAMPLES * D_HID)
    h_act = [0.0] * (N_SAMPLES * D_HID)
    dlogits = [0.0] * D_OUT
    dh = [0.0] * D_HID

    b1_pow = 1.0
    b2_pow = 1.0
    inv_n = 1.0 / N_SAMPLES
    exp = math.exp

    for _ in range(EPOCHS):
        dw1 = [0.0] * len(w1)
        db1 = [0.0] * len(b1)
        dw2 = [0.0] * len(w2)
        db2 = [0.0] * len(b2)

        for i in range(N_SAMPLES):
            x_off = i * D_IN
            h_off = i * D_HID

            # Forward couche 1
            for j in range(D_HID):
                s = b1[j]
                for k in range(D_IN):
                    s += x[x_off + k] * w1[k * D_HID + j]
                h_pre[h_off + j] = s
                h_act[h_off + j] = s if s > 0.0 else 0.01 * s

            # Forward couche 2 + Softmax stable
            logits0 = b2[0]
            logits1 = b2[1]
            logits2 = b2[2]
            logits3 = b2[3]
            for j in range(D_HID):
                hj = h_act[h_off + j]
                w_off = j * D_OUT
                logits0 += hj * w2[w_off]
                logits1 += hj * w2[w_off + 1]
                logits2 += hj * w2[w_off + 2]
                logits3 += hj * w2[w_off + 3]

            max_l = logits0
            if logits1 > max_l:
                max_l = logits1
            if logits2 > max_l:
                max_l = logits2
            if logits3 > max_l:
                max_l = logits3

            e0 = exp(logits0 - max_l)
            e1 = exp(logits1 - max_l)
            e2 = exp(logits2 - max_l)
            e3 = exp(logits3 - max_l)
            inv_s = 1.0 / (e0 + e1 + e2 + e3)

            dlogits[0] = e0 * inv_s * inv_n
            dlogits[1] = e1 * inv_s * inv_n
            dlogits[2] = e2 * inv_s * inv_n
            dlogits[3] = e3 * inv_s * inv_n
            dlogits[y[i]] -= inv_n

            # Backward couche 2
            for c in range(D_OUT):
                db2[c] += dlogits[c]
            for j in range(D_HID):
                hj = h_act[h_off + j]
                w_off = j * D_OUT
                s_dh = 0.0
                for c in range(D_OUT):
                    dl = dlogits[c]
                    dw2[w_off + c] += hj * dl
                    s_dh += dl * w2[w_off + c]
                dh[j] = s_dh if h_pre[h_off + j] > 0.0 else 0.01 * s_dh

            # Backward couche 1
            for j in range(D_HID):
                db1[j] += dh[j]
            for k in range(D_IN):
                xk = x[x_off + k]
                w1_off = k * D_HID
                for j in range(D_HID):
                    dw1[w1_off + j] += xk * dh[j]

        b1_pow *= BETA1
        b2_pow *= BETA2
        lr_corr = LR / (1.0 - b1_pow)
        inv_bc2_sqrt = 1.0 / math.sqrt(1.0 - b2_pow)

        adam_step(w1, dw1, mw1, vw1, lr_corr, BETA1, BETA2, inv_bc2_sqrt)
        adam_step(b1, db1, mb1, vb1, lr_corr, BETA1, BETA2, inv_bc2_sqrt)
        adam_step(w2, dw2, mw2, vw2, lr_corr, BETA1, BETA2, inv_bc2_sqrt)
        adam_step(b2, db2, mb2, vb2, lr_corr, BETA1, BETA2, inv_bc2_sqrt)

    final_loss, correct = eval_loss_acc(x, y, w1, b1, w2, b2)
    w_norm = math.sqrt(sum(v * v for v in w1) + sum(v * v for v in w2))
    return correct, init_loss, final_loss, w_norm


def main() -> None:
    x, y = generate_nonlinear_4class(N_SAMPLES, D_IN)
    t0 = time.perf_counter_ns()
    correct, init_l, final_l, w_norm = train_mlp(x, y)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    il_q = int(init_l * 10_000.0 + 0.5)
    fl_q = int(final_l * 10_000.0 + 0.5)
    wn_q = int(w_norm * 10_000.0 + 0.5)
    print(f"RESULT|exercise=ex14_ml_mlp_adam|lang=python|elapsed_ms={elapsed_ms:.6f}|checksum={correct}:{il_q}:{fl_q}:{wn_q}")


if __name__ == "__main__":
    main()
