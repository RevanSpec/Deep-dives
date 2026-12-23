#!/usr/bin/env python3
"""EX01 - Crible d'Eratosthene (N = 5_000_000) - Python."""

import time

N = 5_000_000


def run_sieve(n: int) -> tuple[int, int]:
    is_prime = bytearray(b"\x01") * (n + 1)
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

    count = 0
    total = 0
    for i in range(2, n + 1):
        if is_prime[i] == 1:
            count += 1
            total += i
    return count, total


def main() -> None:
    t0 = time.perf_counter_ns()
    count, total = run_sieve(N)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    print(f"RESULT|exercise=ex01_sieve|lang=python|elapsed_ms={elapsed_ms:.6f}|checksum={count}:{total}")


if __name__ == "__main__":
    main()
