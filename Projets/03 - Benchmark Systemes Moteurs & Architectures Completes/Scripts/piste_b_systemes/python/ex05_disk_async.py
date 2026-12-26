#!/usr/bin/env python3
"""
LAB-03 Piste B — EX05 : Stockage Asynchrone O_DIRECT (Python asyncio / uvloop + ThreadPoolExecutor + pread/pwrite).
Modes : asyncio_pool | uvloop_pool
"""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import mmap
import os
from pathlib import Path
import resource
import struct
import time

BLOCK_SIZE = 4096
FILE_BLOCKS = 65_536
READ_BLOCKS = 52_428
WRITE_BLOCKS = 13_108
TOTAL_OPS = 100_000
MASK64 = 0xFFFFFFFFFFFFFFFF
UNPACK_64_WORDS = struct.Struct("<" + "Q56x" * 64)


def splitmix64(x: int) -> int:
    x = (x * 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return (x ^ (x >> 31)) & MASK64


def fnv1a_block(buf: bytes | bytearray | memoryview) -> int:
    h = 0xCBF29CE484222325
    for w in UNPACK_64_WORDS.unpack_from(buf, 0):
        h = ((h ^ w) * 0x100000001B3) & MASK64
    return h


def make_schedule(n_ops: int) -> list[tuple[bool, int]]:
    sched = []
    for op in range(n_ops):
        z = splitmix64(op + 1)
        if op % 5 == 4:
            sched.append((True, (READ_BLOCKS + (z % WRITE_BLOCKS)) * BLOCK_SIZE))
        else:
            sched.append((False, (z % READ_BLOCKS) * BLOCK_SIZE))
    return sched


def make_write_block() -> mmap.mmap:
    m = mmap.mmap(-1, BLOCK_SIZE)
    base = ((0xDEAD_BEEF * 0x9E3779B97F4A7C15) & MASK64) ^ 0x517CC1B727220A95
    words = [(base + j * 0xBF58476D1CE4E5B9) & MASK64 for j in range(512)]
    m[:BLOCK_SIZE] = struct.pack("<512Q", *words)
    return m


def percentile(sorted_vals: list[float], p: float) -> float:
    n = len(sorted_vals)
    idx = (p / 100.0) * (n - 1)
    lo = int(idx)
    hi = min(n - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def get_rusage_us() -> tuple[float, float]:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime * 1e6, ru.ru_stime * 1e6


def run_benchmark(fd: int, ops: int, qd: int, use_uvloop: bool) -> dict[str, float | int]:
    sched = make_schedule(ops)
    w_buf = make_write_block()
    # 1 buffer aligne page (mmap) par slot QD pour zero reallocation + compatibilite O_DIRECT
    slots_buf = [mmap.mmap(-1, BLOCK_SIZE) for _ in range(qd)]
    slot_pool: list[int] = list(range(qd))

    def do_one(op: int, is_w: bool, offset: int, slot: int) -> tuple[float, int, int]:
        ts = time.perf_counter_ns()
        if is_w:
            n = os.pwrite(fd, w_buf, offset)
            assert n == BLOCK_SIZE
            dt_us = (time.perf_counter_ns() - ts) / 1000.0
            return dt_us, 0, 0
        else:
            # os.preadv permet de lire directement dans un buffer mmap aligne 4 KiB (requis par O_DIRECT)
            buf = slots_buf[slot]
            n = os.preadv(fd, [buf], offset)
            assert n == BLOCK_SIZE
            dt_us = (time.perf_counter_ns() - ts) / 1000.0
            h = fnv1a_block(buf)
            return dt_us, h ^ ((op * 0x9E3779B97F4A7C15) & MASK64), h

    async def runner():
        loop = asyncio.get_running_loop()
        n_workers = min(qd, 16)
        exec_pool = ThreadPoolExecutor(max_workers=n_workers)
        lats: list[float] = [0.0] * ops
        acc_xor = 0
        acc_sum = 0
        next_op = 0

        async def worker_slot(slot: int):
            nonlocal next_op, acc_xor, acc_sum
            while True:
                if next_op >= ops:
                    return
                op = next_op
                next_op += 1
                is_w, off = sched[op]
                dt_us, hx, hs = await loop.run_in_executor(exec_pool, do_one, op, is_w, off, slot)
                lats[op] = dt_us
                if not is_w:
                    acc_xor ^= hx
                    acc_sum = (acc_sum + hs) & MASK64

        u0, s0 = get_rusage_us()
        t0 = time.perf_counter()
        await asyncio.gather(*(worker_slot(s) for s in range(qd)))
        elapsed_s = time.perf_counter() - t0
        u1, s1 = get_rusage_us()
        exec_pool.shutdown(wait=True)
        return elapsed_s, lats, acc_xor, acc_sum, u1 - u0, s1 - s0

    if use_uvloop:
        import uvloop
        elapsed_s, lats, acc_xor, acc_sum, du, ds = uvloop.run(runner())
    else:
        elapsed_s, lats, acc_xor, acc_sum, du, ds = asyncio.run(runner())

    for m in slots_buf:
        m.close()
    w_buf.close()

    lats.sort()
    wall_us = elapsed_s * 1e6
    return {
        "elapsed_ms": elapsed_s * 1000.0,
        "iops": ops / elapsed_s,
        "mbs": (ops * BLOCK_SIZE) / (elapsed_s * 1024.0 * 1024.0),
        "p50_us": percentile(lats, 50.0),
        "p99_us": percentile(lats, 99.0),
        "p999_us": percentile(lats, 99.9),
        "user_pct": 100.0 * du / max(wall_us, 1.0),
        "sys_pct": 100.0 * ds / max(wall_us, 1.0),
        "acc_xor": acc_xor,
        "acc_sum": acc_sum,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["asyncio_pool", "uvloop_pool"], default="asyncio_pool")
    ap.add_argument("--ops", type=int, default=TOTAL_OPS)
    ap.add_argument("--qd", type=int, default=64)
    ap.add_argument("--no-sweep", action="store_true")
    args = ap.parse_args()

    data_path = Path.home() / ".cache" / "lab03_piste_b_io" / "ex05_data.bin"
    if not data_path.is_file():
        raise FileNotFoundError(f"Fichier de donnees absent : {data_path} (lancer rust --init-only d'abord)")

    use_uvloop = args.mode == "uvloop_pool"
    fd = os.open(str(data_path), os.O_RDWR | os.O_DIRECT)
    try:
        st = run_benchmark(fd, args.ops, args.qd, use_uvloop)
        if not args.no_sweep:
            s1 = run_benchmark(fd, 4_000, 1, use_uvloop)["iops"]
            s16 = run_benchmark(fd, 20_000, 16, use_uvloop)["iops"]
            s256 = run_benchmark(fd, 25_000, 256, use_uvloop)["iops"]
        else:
            s1 = s16 = s256 = 0.0
    finally:
        os.close(fd)

    lang = f"python_{args.mode}"
    print(
        f"EXTRA|iops={st['iops']:.1f}|mbs={st['mbs']:.2f}|p50_us={st['p50_us']:.2f}"
        f"|p99_us={st['p99_us']:.2f}|p999_us={st['p999_us']:.2f}|syscalls_per_op=1.0000"
        f"|user_pct={st['user_pct']:.1f}|sys_pct={st['sys_pct']:.1f}"
        f"|iops_qd1={s1:.1f}|iops_qd16={s16:.1f}|iops_qd64={st['iops']:.1f}|iops_qd256={s256:.1f}"
    )
    print(
        f"RESULT|exercise=ex05_disk_async|lang={lang}|kernel_ms={st['elapsed_ms']:.6f}"
        f"|e2e_ms={st['elapsed_ms']:.6f}|vram_mb=0.00|metric_name=IOPS|metric_val={st['iops']:.1f}"
        f"|checksum=exact:{st['acc_xor']:016x}:{st['acc_sum']:016x}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
