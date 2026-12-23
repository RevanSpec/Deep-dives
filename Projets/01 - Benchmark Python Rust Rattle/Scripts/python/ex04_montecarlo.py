#!/usr/bin/env python3
"""EX04 - Simulation Monte Carlo Pi (N = 5_000_000 tirages, Xorshift64*) - Python."""

import time

N = 5_000_000
MASK64 = 0xFFFFFFFFFFFFFFFF
MULT = 2685821657736338717
SCALE = 1.0 / 9007199254740992.0  # 2^-53


def run_montecarlo(n: int) -> int:
    state = 0x2545F4914F6CDD1D
    inside = 0
    mask = MASK64
    mult = MULT
    scale = SCALE

    for _ in range(n):
        state ^= state >> 12
        state = (state ^ (state << 25)) & mask
        state ^= state >> 27
        r1 = (state * mult) & mask
        x = (r1 >> 11) * scale

        state ^= state >> 12
        state = (state ^ (state << 25)) & mask
        state ^= state >> 27
        r2 = (state * mult) & mask
        y = (r2 >> 11) * scale

        if x * x + y * y <= 1.0:
            inside += 1
    return inside


def main() -> None:
    t0 = time.perf_counter_ns()
    inside = run_montecarlo(N)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    pi_est = 4.0 * inside / N
    print(f"RESULT|exercise=ex04_montecarlo|lang=python|elapsed_ms={elapsed_ms:.6f}|checksum={inside}:{pi_est:.6f}")


if __name__ == "__main__":
    main()
