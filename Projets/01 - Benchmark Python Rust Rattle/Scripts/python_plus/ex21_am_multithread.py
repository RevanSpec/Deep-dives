#!/usr/bin/env python3
"""EX21 (Angle mort #1) : Parallelisme Multi-Thread, Atomiques & Contention Mutex - Python+ (Numba nogil=True + threading.Lock)."""

from concurrent.futures import ThreadPoolExecutor
import threading
import time

import numba as nb
import numpy as np

N_THREADS = 8
CPU_ITERS = 500_000
LOCK_ITERS = 25_000


@nb.njit(nogil=True, cache=True)
def phase_a_cpu_worker(tid: int, iters: int) -> tuple[int, np.uint64]:
    # Phase A : calcul CPU parallele pur hors GIL (nogil=True) sur 8 threads OS
    c_add = np.uint64(0x9E3779B97F4A7C15)
    c_m1 = np.uint64(0xBF58476D1CE4E5B9)
    c_m2 = np.uint64(0x94D049BB133111EB)
    c_mix = np.uint64(0x517CC1B727220A95)
    s30 = np.uint64(30)
    s27 = np.uint64(27)
    s31 = np.uint64(31)
    s11 = np.uint64(11)
    scale = 1.0 / 9007199254740992.0

    state = (np.uint64(tid + 1) * c_add) ^ np.uint64(0xD1B54A32D192ED03)
    hits = np.int64(0)
    mix = np.uint64(0)

    for _ in range(iters):
        state = state + c_add
        z = state
        z = (z ^ (z >> s30)) * c_m1
        z = (z ^ (z >> s27)) * c_m2
        u1 = z ^ (z >> s31)

        state = state + c_add
        z = state
        z = (z ^ (z >> s30)) * c_m1
        z = (z ^ (z >> s27)) * c_m2
        u2 = z ^ (z >> s31)

        x = np.float64(u1 >> s11) * scale
        y = np.float64(u2 >> s11) * scale
        if x * x + y * y <= 1.0:
            hits += 1
        mix ^= (u1 ^ u2) * c_mix

    return int(hits), mix


def run_benchmark() -> str:
    accounts = [1_000_000, 1_000_000, 1_000_000, 1_000_000]
    acc_locks = [threading.Lock() for _ in range(4)]
    ops_lock = threading.Lock()
    ops_count = [0]

    def worker(tid: int) -> tuple[int, int]:
        hits, mix = phase_a_cpu_worker(tid, CPU_ITERS)

        # Phase B : transferts reels sous verrous hierarchiques + compteur partage
        # (NumPy/SciPy/Numba n'exposent pas de Mutex/Atomiques natifs hors GIL)
        l0, l1, l2, l3 = acc_locks
        locks = (l0, l1, l2, l3)
        ol = ops_lock
        for i in range(LOCK_ITERS):
            a = (tid + i) & 3
            b = (tid + i * 3 + 1) & 3
            if a == b:
                b = (a + 1) & 3
            amt = (i & 15) + 1
            if a < b:
                with locks[a]:
                    with locks[b]:
                        accounts[a] -= amt
                        accounts[b] += amt
            else:
                with locks[b]:
                    with locks[a]:
                        accounts[a] -= amt
                        accounts[b] += amt
            with ol:
                ops_count[0] += 1

        return hits, int(mix)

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
    # Chauffe JIT hors chrono
    _ = phase_a_cpu_worker(0, 16)

    t0 = time.perf_counter_ns()
    checksum = run_benchmark()
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    print(f"RESULT|exercise=ex21_am_multithread|lang=python_plus|elapsed_ms={elapsed_ms:.3f}|checksum={checksum}")


if __name__ == "__main__":
    main()
