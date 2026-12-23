#!/usr/bin/env python3
"""EX23 (Angle mort #3) : Contrats formels & SIMD explicite (RBF K-Means D=32)."""

import math
import time

MASK64 = (1 << 64) - 1
N = 2_048
D = 32
K = 16
ITERS = 15
SCALE = 1.0 / 9007199254740992.0


def next_f64(state: int) -> tuple[int, float]:
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    u = (z ^ (z >> 31)) & MASK64
    return state, ((u >> 11) * SCALE) * 3.0 - 1.5


def run_benchmark() -> str:
    state = 0x2323232323232323
    x_data = [0.0] * (N * D)
    for idx in range(N * D):
        state, x_data[idx] = next_f64(state)
    c_data = [0.0] * (K * D)
    for idx in range(K * D):
        state, c_data[idx] = next_f64(state)

    argmin_sum = 0
    total_score = 0.0
    exp_fn = math.exp

    for it in range(ITERS):
        gamma = 0.08 + it * 0.0003
        for i in range(N):
            bx = i * D
            best_k = 0
            best_d = 1e300
            for k in range(K):
                bc = k * D
                d2 = 0.0
                for j in range(D):
                    diff = x_data[bx + j] - c_data[bc + j]
                    d2 += diff * diff
                if d2 < best_d:
                    best_d = d2
                    best_k = k
                total_score += exp_fn(-gamma * d2)
            argmin_sum += best_k

    quant = int(total_score * 100.0 + 0.5)
    return f"{argmin_sum}:{quant}"


def main() -> None:
    t0 = time.perf_counter_ns()
    checksum = run_benchmark()
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    print(f"RESULT|exercise=ex23_am_simd_contracts|lang=python|elapsed_ms={elapsed_ms:.3f}|checksum={checksum}")


if __name__ == "__main__":
    main()
