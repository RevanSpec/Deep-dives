#!/usr/bin/env python3
"""EX21 (Angle mort #1) : Parallélisme Multi-Thread, Atomiques & Contention Mutex."""

from concurrent.futures import ThreadPoolExecutor
import threading
import time

MASK64 = (1 << 64) - 1
N_THREADS = 8
CPU_ITERS = 500_000
LOCK_ITERS = 25_000
SCALE = 1.0 / 9007199254740992.0


def splitmix64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, (z ^ (z >> 31)) & MASK64


def run_benchmark() -> str:
    accounts = [1_000_000, 1_000_000, 1_000_000, 1_000_000]
    acc_locks = [threading.Lock() for _ in range(4)]
    ops_lock = threading.Lock()
    ops_count = [0]

    def worker(tid: int) -> tuple[int, int]:
        # Phase A : calcul CPU parallèle pur (exposé au GIL en CPython)
        state = (((tid + 1) * 0x9E3779B97F4A7C15) ^ 0xD1B54A32D192ED03) & MASK64
        hits = 0
        mix = 0
        scale = SCALE
        mask = MASK64
        for _ in range(CPU_ITERS):
            state = (state + 0x9E3779B97F4A7C15) & mask
            z = state
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
            u1 = (z ^ (z >> 31)) & mask

            state = (state + 0x9E3779B97F4A7C15) & mask
            z = state
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
            u2 = (z ^ (z >> 31)) & mask

            x = (u1 >> 11) * scale
            y = (u2 >> 11) * scale
            if x * x + y * y <= 1.0:
                hits += 1
            mix ^= ((u1 ^ u2) * 0x517CC1B727220A95) & mask

        # Phase B : transferts sous verrous hiérarchiques (sans deadlock) + compteur partagé
        for i in range(LOCK_ITERS):
            a = (tid + i) & 3
            b = (tid + i * 3 + 1) & 3
            if a == b:
                b = (a + 1) & 3
            amt = (i & 15) + 1
            if a < b:
                with acc_locks[a]:
                    with acc_locks[b]:
                        accounts[a] -= amt
                        accounts[b] += amt
            else:
                with acc_locks[b]:
                    with acc_locks[a]:
                        accounts[a] -= amt
                        accounts[b] += amt
            with ops_lock:
                ops_count[0] += 1

        return hits, mix

    with ThreadPoolExecutor(max_workers=N_THREADS) as ex:
        results = list(ex.map(worker, range(N_THREADS)))

    total_hits = sum(r[0] for r in results)
    total_mix = 0
    for _, m in results:
        total_mix ^= m

    return (
        f"{total_hits}:{ops_count[0]}:"
        f"{accounts[0]}:{accounts[1]}:{accounts[2]}:{accounts[3]}:"
        f"{total_mix:016x}"
    )


def main() -> None:
    t0 = time.perf_counter_ns()
    checksum = run_benchmark()
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    print(f"RESULT|exercise=ex21_am_multithread|lang=python|elapsed_ms={elapsed_ms:.3f}|checksum={checksum}")


if __name__ == "__main__":
    main()
