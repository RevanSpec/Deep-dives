#!/usr/bin/env python3
"""EX25 (Angle mort #5) : Empreinte Mémoire (Max RSS), Fragmentation du Tas & Latence Tail (P99)."""

import time

MASK64 = (1 << 64) - 1
SLOTS = 12_000
TICKS = 1_500
OPS_PER_TICK = 40
PURGE_EVERY = 150
PURGE_COUNT = 2_000


def splitmix64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return state, (z ^ (z >> 31)) & MASK64


def make_payload(state: int) -> tuple[int, bytearray]:
    state, u = splitmix64(state)
    size = 32 + (((u >> 20) & 63) * 32)
    buf = bytearray(size)
    buf[0] = u & 0xFF
    buf[size >> 1] = (u >> 8) & 0xFF
    buf[size - 1] = (u >> 16) & 0xFF
    return state, buf


def run_benchmark() -> tuple[str, float, float, float, float]:
    state = 0x2525252525252525
    pool: list[bytearray | None] = [None] * SLOTS
    for i in range(SLOTS):
        state, pool[i] = make_payload(state)

    latencies_us: list[float] = [0.0] * TICKS
    perf_ns = time.perf_counter_ns

    for tick in range(TICKS):
        t_tick = perf_ns()
        for _ in range(OPS_PER_TICK):
            state, r = splitmix64(state)
            idx = r % SLOTS
            state, pool[idx] = make_payload(state)

        if (tick + 1) % PURGE_EVERY == 0:
            burst_idx = tick // PURGE_EVERY
            start = (burst_idx * 1_000) % (SLOTS - PURGE_COUNT)
            for j in range(start, start + PURGE_COUNT):
                pool[j] = None
            for j in range(start, start + PURGE_COUNT):
                state, pool[j] = make_payload(state)

        latencies_us[tick] = (perf_ns() - t_tick) / 1_000.0

    total_bytes = 0
    h = 0xCBF29CE484222325
    for buf in pool:
        assert buf is not None
        n = len(buf)
        total_bytes += n
        h = ((h ^ (n & 0xFF)) * 0x100000001B3) & MASK64
        h = ((h ^ buf[0]) * 0x100000001B3) & MASK64
        h = ((h ^ buf[n >> 1]) * 0x100000001B3) & MASK64
        h = ((h ^ buf[n - 1]) * 0x100000001B3) & MASK64

    latencies_us.sort()
    p50 = latencies_us[int(TICKS * 0.50)]
    p95 = latencies_us[int(TICKS * 0.95)]
    p99 = latencies_us[int(TICKS * 0.99)]
    pmax = latencies_us[-1]

    return f"{total_bytes}:{h:016x}", p50, p95, p99, pmax


def main() -> None:
    t0 = time.perf_counter_ns()
    checksum, p50, p95, p99, pmax = run_benchmark()
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    print(f"EXTRA|p50_us={p50:.2f}|p95_us={p95:.2f}|p99_us={p99:.2f}|max_us={pmax:.2f}")
    print(f"RESULT|exercise=ex25_am_memory_p99|lang=python|elapsed_ms={elapsed_ms:.3f}|checksum={checksum}")


if __name__ == "__main__":
    main()
