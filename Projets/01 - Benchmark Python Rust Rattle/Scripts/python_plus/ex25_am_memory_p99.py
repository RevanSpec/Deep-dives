#!/usr/bin/env python3
"""EX25 (Angle mort #5) : Empreinte Memoire (Max RSS), Fragmentation du Tas & Latence Tail (P99) - Python+ (Numba NRT malloc/free)."""

import time

import numba as nb
from numba.typed import List as TypedList
import numpy as np

SLOTS = 12_000
TICKS = 1_500
OPS_PER_TICK = 40
PURGE_EVERY = 150
PURGE_COUNT = 2_000


@nb.njit(cache=True, inline="always")
def splitmix64(state: np.uint64) -> tuple[np.uint64, np.uint64]:
    state = state + np.uint64(0x9E3779B97F4A7C15)
    z = state
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return state, z ^ (z >> np.uint64(31))


@nb.njit(cache=True, inline="always")
def make_payload(state: np.uint64) -> tuple[np.uint64, np.ndarray]:
    state, u = splitmix64(state)
    size = 32 + np.int64((u >> np.uint64(20)) & np.uint64(63)) * 32
    buf = np.zeros(size, dtype=np.uint8)
    buf[0] = np.uint8(u & np.uint64(0xFF))
    buf[size >> 1] = np.uint8((u >> np.uint64(8)) & np.uint64(0xFF))
    buf[size - 1] = np.uint8((u >> np.uint64(16)) & np.uint64(0xFF))
    return state, buf


@nb.njit(cache=True)
def init_pool(slots: int, state_arr: np.ndarray):
    state = state_arr[0]
    pool = TypedList()
    for _ in range(slots):
        state, buf = make_payload(state)
        pool.append(buf)
    state_arr[0] = state
    return pool


@nb.njit(cache=True)
def run_tick(
    pool,
    state_arr: np.ndarray,
    tick: int,
    slots: int,
    ops_per_tick: int,
    purge_every: int,
    purge_count: int,
    empty_buf: np.ndarray,
) -> None:
    state = state_arr[0]
    slots_u = np.uint64(slots)
    for _ in range(ops_per_tick):
        state, r = splitmix64(state)
        idx = np.int64(r % slots_u)
        state, buf = make_payload(state)
        pool[idx] = buf

    if (tick + 1) % purge_every == 0:
        burst_idx = tick // purge_every
        start = (burst_idx * 1_000) % (slots - purge_count)
        for j in range(start, start + purge_count):
            pool[j] = empty_buf
        for j in range(start, start + purge_count):
            state, buf = make_payload(state)
            pool[j] = buf

    state_arr[0] = state


@nb.njit(cache=True)
def finalize_pool(pool) -> tuple[int, np.uint64]:
    total_bytes = np.int64(0)
    h = np.uint64(0xCBF29CE484222325)
    prime = np.uint64(0x100000001B3)
    for i in range(len(pool)):
        buf = pool[i]
        n = buf.shape[0]
        total_bytes += n
        h = (h ^ np.uint64(n & 0xFF)) * prime
        h = (h ^ np.uint64(buf[0])) * prime
        h = (h ^ np.uint64(buf[n >> 1])) * prime
        h = (h ^ np.uint64(buf[n - 1])) * prime
    return int(total_bytes), h


def run_benchmark() -> tuple[str, float, float, float, float]:
    state_arr = np.array([0x2525252525252525], dtype=np.uint64)
    empty_buf = np.empty(0, dtype=np.uint8)
    pool = init_pool(SLOTS, state_arr)

    latencies_us = np.empty(TICKS, dtype=np.float64)
    perf_ns = time.perf_counter_ns

    for tick in range(TICKS):
        t_tick = perf_ns()
        run_tick(pool, state_arr, tick, SLOTS, OPS_PER_TICK, PURGE_EVERY, PURGE_COUNT, empty_buf)
        latencies_us[tick] = (perf_ns() - t_tick) / 1_000.0

    total_bytes, h = finalize_pool(pool)
    latencies_us.sort()
    p50 = float(latencies_us[int(TICKS * 0.50)])
    p95 = float(latencies_us[int(TICKS * 0.95)])
    p99 = float(latencies_us[int(TICKS * 0.99)])
    pmax = float(latencies_us[-1])

    return f"{total_bytes}:{int(h):016x}", p50, p95, p99, pmax


def main() -> None:
    # Chauffe JIT hors chrono
    w_empty = np.empty(0, dtype=np.uint8)
    w_st = np.array([1], dtype=np.uint64)
    w_pool = init_pool(16, w_st)
    run_tick(w_pool, w_st, 0, 16, 2, 2, 4, w_empty)
    _ = finalize_pool(w_pool)

    t0 = time.perf_counter_ns()
    checksum, p50, p95, p99, pmax = run_benchmark()
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    print(f"EXTRA|p50_us={p50:.2f}|p95_us={p95:.2f}|p99_us={p99:.2f}|max_us={pmax:.2f}")
    print(f"RESULT|exercise=ex25_am_memory_p99|lang=python_plus|elapsed_ms={elapsed_ms:.3f}|checksum={checksum}")


if __name__ == "__main__":
    main()
