#!/usr/bin/env python3
"""EX11 - Machine Learning : Regression Logistique L2 Mini-Batch SGD (N=4000, D=32, 120 epochs) - Python."""

import math
import time

N_SAMPLES = 4000
D_FEATURES = 32
EPOCHS = 120
BATCH_SIZE = 64
LR = 0.08
L2_REG = 0.001
MASK64 = 0xFFFFFFFFFFFFFFFF
MULT = 2685821657736338717
SCALE = 1.0 / 9007199254740992.0


def generate_dataset(n: int, d: int) -> tuple[list[float], list[float]]:
    state = 0x4D4C5F4C4F475245
    w_true = [(((j * 17) % 13) - 6) * 0.35 for j in range(d)]
    b_true = -0.25

    x = [0.0] * (n * d)
    y = [0.0] * n

    for i in range(n):
        row = i * d
        dot = b_true
        is_outlier = (i % 125 == 0)
        for j in range(d):
            state ^= state >> 12
            state = (state ^ (state << 25)) & MASK64
            state ^= state >> 27
            r = (state * MULT) & MASK64
            u = (r >> 11) * SCALE
            val = (u * 4.0 - 2.0) * (120.0 if (is_outlier and j < 4) else 1.0)
            x[row + j] = val
            dot += w_true[j] * val

        state ^= state >> 12
        state = (state ^ (state << 25)) & MASK64
        state ^= state >> 27
        rn = (state * MULT) & MASK64
        noise = ((rn >> 11) * SCALE) * 1.6 - 0.8
        y[i] = 1.0 if (dot + noise) > 0.0 else 0.0

    return x, y


def train_logreg(x: list[float], y: list[float], n: int, d: int) -> tuple[list[float], float, int, float]:
    w = [0.0] * d
    b = 0.0
    grad_w = [0.0] * d
    exp = math.exp
    ln = math.log

    for _ in range(EPOCHS):
        start = 0
        while start < n:
            end = start + BATCH_SIZE
            if end > n:
                end = n
            bsz = end - start
            inv_b = 1.0 / bsz
            for j in range(d):
                grad_w[j] = 0.0
            grad_b = 0.0

            for i in range(start, end):
                row = i * d
                z = b
                for j in range(d):
                    z += w[j] * x[row + j]
                # Sigmoide numeriquement stable contre exp(+750) / exp(-750)
                if z >= 0.0:
                    p = 1.0 / (1.0 + exp(-z))
                else:
                    ez = exp(z)
                    p = ez / (1.0 + ez)
                err = p - y[i]
                grad_b += err
                for j in range(d):
                    grad_w[j] += err * x[row + j]

            for j in range(d):
                w[j] -= LR * (grad_w[j] * inv_b + L2_REG * w[j])
            b -= LR * (grad_b * inv_b)
            start = end

    # Evaluation finale : Log-Loss regularisee stable + accuracy
    loss_sum = 0.0
    correct = 0
    for i in range(n):
        row = i * d
        z = b
        for j in range(d):
            z += w[j] * x[row + j]
        az = abs(z)
        softplus = (z if z > 0.0 else 0.0) + ln(1.0 + exp(-az))
        loss_sum += softplus - y[i] * z
        pred = 1.0 if z >= 0.0 else 0.0
        if pred == y[i]:
            correct += 1

    w_norm2 = sum(wj * wj for wj in w)
    final_loss = (loss_sum / n) + 0.5 * L2_REG * w_norm2
    return w, b, correct, final_loss


def main() -> None:
    x, y = generate_dataset(N_SAMPLES, D_FEATURES)
    t0 = time.perf_counter_ns()
    w, _b, correct, final_loss = train_logreg(x, y, N_SAMPLES, D_FEATURES)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    w_norm = math.sqrt(sum(wj * wj for wj in w))
    loss_q = int(final_loss * 1_000_000.0 + 0.5)
    wnorm_q = int(w_norm * 100_000.0 + 0.5)
    print(f"RESULT|exercise=ex11_ml_logreg|lang=python|elapsed_ms={elapsed_ms:.6f}|checksum={correct}:{loss_q}:{wnorm_q}")


if __name__ == "__main__":
    main()
