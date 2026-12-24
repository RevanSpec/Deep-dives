#!/usr/bin/env python3
"""EX22 (Angle mort #2) : Asynchronisme, Coroutines & Annulation - Python+ (coroutines natives async/await + poll manuel).

NumPy/SciPy/Numba ne compilent pas les coroutines async/await ; la meilleure optimisation
honnete en Python standard consiste a piloter les 20 000 coroutines natives `async def`
via une boucle de poll cooperative minimale (equivalent direct du `Waker::noop()` de Rust/Rattle),
sans la surcharge de la boucle evenementielle I/O `asyncio`.
"""

import time
import types

MASK64 = (1 << 64) - 1
N_TASKS = 20_000
MAX_ROUNDS = 16


@types.coroutine
def yield_once():
    yield


async def worker(tid: int, steps: int) -> int:
    acc = ((tid + 1) * 0x9E3779B97F4A7C15) & MASK64
    for s in range(1, steps + 1):
        acc = (acc * 6364136223846793005 + (s ^ tid)) & MASK64
        await yield_once()
    return acc


def run_async_poll() -> str:
    tasks = [worker(i, 4 + (i % 20)) for i in range(N_TASKS)]

    completed = 0
    total_sum = 0
    total_xor = 0

    for _ in range(MAX_ROUNDS + 1):
        waiting = []
        append = waiting.append
        for coro in tasks:
            try:
                coro.send(None)
                append(coro)
            except StopIteration as stop:
                val = stop.value
                completed += 1
                total_sum = (total_sum + val) & MASK64
                total_xor ^= val
        tasks = waiting

    cancelled = len(tasks)
    for coro in tasks:
        coro.close()

    return f"{completed}:{cancelled}:{total_sum:016x}:{total_xor:016x}"


def main() -> None:
    t0 = time.perf_counter_ns()
    checksum = run_async_poll()
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    print(f"RESULT|exercise=ex22_am_async_pin|lang=python_plus|elapsed_ms={elapsed_ms:.3f}|checksum={checksum}")


if __name__ == "__main__":
    main()
