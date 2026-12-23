#!/usr/bin/env python3
"""EX22 (Angle mort #2) : Asynchronisme, Coroutines (asyncio) & Annulation."""

import asyncio
import time

MASK64 = (1 << 64) - 1
N_TASKS = 20_000
MAX_ROUNDS = 16


async def worker(tid: int, steps: int) -> int:
    acc = ((tid + 1) * 0x9E3779B97F4A7C15) & MASK64
    for s in range(1, steps + 1):
        acc = (acc * 6364136223846793005 + (s ^ tid)) & MASK64
        await asyncio.sleep(0)
    return acc


async def run_async() -> str:
    tasks = [asyncio.create_task(worker(i, 4 + (i % 20))) for i in range(N_TASKS)]

    # Chaque tour laisse chaque coroutine active exécuter 1 step + 1 await asyncio.sleep(0)
    for _ in range(MAX_ROUNDS + 1):
        await asyncio.sleep(0)

    completed = 0
    cancelled = 0
    total_sum = 0
    total_xor = 0
    pending = []
    for t in tasks:
        if t.done():
            val = t.result()
            completed += 1
            total_sum = (total_sum + val) & MASK64
            total_xor ^= val
        else:
            t.cancel()
            pending.append(t)

    if pending:
        await asyncio.gather(*pending, return_exceptions=True)
        cancelled = len(pending)

    return f"{completed}:{cancelled}:{total_sum:016x}:{total_xor:016x}"


def main() -> None:
    t0 = time.perf_counter_ns()
    checksum = asyncio.run(run_async())
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    print(f"RESULT|exercise=ex22_am_async_pin|lang=python|elapsed_ms={elapsed_ms:.3f}|checksum={checksum}")


if __name__ == "__main__":
    main()
