#!/usr/bin/env python3
"""EX04 - Simulation Monte Carlo Pi (N = 5_000_000 tirages, Xorshift64*) - Python+ (Numba @njit)."""

import time

import numba as nb
import numpy as np

N = 5_000_000


@nb.njit(cache=True)
def run_montecarlo(n: int) -> int:
    state = np.uint64(0x2545F4914F6CDD1D)
    mult = np.uint64(2685821657736338717)
    s12 = np.uint64(12)
    s25 = np.uint64(25)
    s27 = np.uint64(27)
    s11 = np.uint64(11)
    scale = 1.0 / 9007199254740992.0  # 2^-53
    inside = np.int64(0)

    for _ in range(n):
        state ^= state >> s12
        state ^= state << s25
        state ^= state >> s27
        r1 = state * mult
        x = np.float64(r1 >> s11) * scale

        state ^= state >> s12
        state ^= state << s25
        state ^= state >> s27
        r2 = state * mult
        y = np.float64(r2 >> s11) * scale

        if x * x + y * y <= 1.0:
            inside += 1
    return int(inside)


def main() -> None:
    # Chauffe JIT hors chrono
    _ = run_montecarlo(100)

    t0 = time.perf_counter_ns()
    inside = run_montecarlo(N)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    pi_est = 4.0 * inside / N
    print(f"RESULT|exercise=ex04_montecarlo|lang=python_plus|elapsed_ms={elapsed_ms:.6f}|checksum={inside}:{pi_est:.6f}")


if __name__ == "__main__":
    main()
