#!/usr/bin/env python3
"""EX11 - Machine Learning : Regression Logistique L2 Mini-Batch SGD (N=4000, D=32, 120 epochs) - Python+ (Numba @njit)."""

import math
import time

import numba as nb
import numpy as np

N_SAMPLES = 4000
D_FEATURES = 32
EPOCHS = 120
BATCH_SIZE = 64
LR = 0.08
L2_REG = 0.001


@nb.njit(cache=True)
def generate_dataset(n: int, d: int) -> tuple[np.ndarray, np.ndarray]:
    state = np.uint64(0x4D4C5F4C4F475245)
    mult = np.uint64(2685821657736338717)
    s12 = np.uint64(12)
    s25 = np.uint64(25)
    s27 = np.uint64(27)
    s11 = np.uint64(11)
    scale = 1.0 / 9007199254740992.0

    w_true = np.empty(d, dtype=np.float64)
    for j in range(d):
        w_true[j] = (((j * 17) % 13) - 6) * 0.35
    b_true = -0.25

    x = np.empty((n, d), dtype=np.float64)
    y = np.empty(n, dtype=np.float64)

    for i in range(n):
        dot = b_true
        is_outlier = (i % 125) == 0
        for j in range(d):
            state ^= state >> s12
            state ^= state << s25
            state ^= state >> s27
            r = state * mult
            u = np.float64(r >> s11) * scale
            val = (u * 4.0 - 2.0) * (120.0 if (is_outlier and j < 4) else 1.0)
            x[i, j] = val
            dot += w_true[j] * val

        state ^= state >> s12
        state ^= state << s25
        state ^= state >> s27
        rn = state * mult
        noise = (np.float64(rn >> s11) * scale) * 1.6 - 0.8
        y[i] = 1.0 if (dot + noise) > 0.0 else 0.0

    return x, y


@nb.njit(cache=True)
def train_logreg(x: np.ndarray, y: np.ndarray, epochs: int) -> tuple[np.ndarray, float, int, float]:
    n = x.shape[0]
    d = x.shape[1]
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    grad_w = np.zeros(d, dtype=np.float64)

    for _ in range(epochs):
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
                z = b
                for j in range(d):
                    z += w[j] * x[i, j]
                if z >= 0.0:
                    p = 1.0 / (1.0 + math.exp(-z))
                else:
                    ez = math.exp(z)
                    p = ez / (1.0 + ez)
                err = p - y[i]
                grad_b += err
                for j in range(d):
                    grad_w[j] += err * x[i, j]

            for j in range(d):
                w[j] -= LR * (grad_w[j] * inv_b + L2_REG * w[j])
            b -= LR * (grad_b * inv_b)
            start = end

    loss_sum = 0.0
    correct = 0
    for i in range(n):
        z = b
        for j in range(d):
            z += w[j] * x[i, j]
        az = abs(z)
        softplus = (z if z > 0.0 else 0.0) + math.log(1.0 + math.exp(-az))
        loss_sum += softplus - y[i] * z
        pred = 1.0 if z >= 0.0 else 0.0
        if pred == y[i]:
            correct += 1

    w_norm2 = 0.0
    for j in range(d):
        w_norm2 += w[j] * w[j]
    final_loss = (loss_sum / n) + 0.5 * L2_REG * w_norm2
    return w, b, correct, final_loss


def main() -> None:
    x, y = generate_dataset(N_SAMPLES, D_FEATURES)
    # Chauffe JIT hors chrono
    _ = train_logreg(x[:128], y[:128], 1)

    t0 = time.perf_counter_ns()
    w, _b, correct, final_loss = train_logreg(x, y, EPOCHS)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    w_norm = math.sqrt(float(np.dot(w, w)))
    loss_q = int(final_loss * 1_000_000.0 + 0.5)
    wnorm_q = int(w_norm * 100_000.0 + 0.5)
    print(f"RESULT|exercise=ex11_ml_logreg|lang=python_plus|elapsed_ms={elapsed_ms:.6f}|checksum={correct}:{loss_q}:{wnorm_q}")


if __name__ == "__main__":
    main()
