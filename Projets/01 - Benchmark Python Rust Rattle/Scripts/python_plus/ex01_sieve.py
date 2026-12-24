#!/usr/bin/env python3
"""EX01 - Crible d'Eratosthene (N = 5_000_000) - Python+ (Numba @njit)."""

import time

import numba as nb
import numpy as np

N = 5_000_000


@nb.njit(cache=True)
def run_sieve(n: int) -> tuple[int, int]:
    is_prime = np.ones(n + 1, dtype=np.uint8)
    is_prime[0] = 0
    is_prime[1] = 0

    p = 2
    while p * p <= n:
        if is_prime[p] == 1:
            j = p * p
            while j <= n:
                is_prime[j] = 0
                j += p
        p += 1

    count = np.int64(0)
    total = np.int64(0)
    for i in range(2, n + 1):
        if is_prime[i] == 1:
            count += 1
            total += i
    return int(count), int(total)


def main() -> None:
    # Chauffe JIT hors chrono
    _ = run_sieve(1_000)

    t0 = time.perf_counter_ns()
    count, total = run_sieve(N)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    print(f"RESULT|exercise=ex01_sieve|lang=python_plus|elapsed_ms={elapsed_ms:.6f}|checksum={count}:{total}")


if __name__ == "__main__":
    main()
