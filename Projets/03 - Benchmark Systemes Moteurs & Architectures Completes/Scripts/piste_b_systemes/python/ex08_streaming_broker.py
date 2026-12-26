#!/usr/bin/env python3
"""
LAB-03 Piste B — EX08 : Broker de Streaming Persistant (Python mmap, os.sendfile & crc32c).
Modes : copy | sendfile
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import mmap
import os
from pathlib import Path
import resource
import shutil
import socket
import struct
import time

import crc32c

NUM_STREAMS = 4
SEGS_PER_STREAM = 2
SEG_MAX_BYTES = 64 * 1024 * 1024
HDR_STRUCT = struct.Struct("<QII")
HDR_SIZE = 16
PAYLOAD_SIZES = (256, 1024, 4096, 16384, 65536)
MASK64 = 0xFFFFFFFFFFFFFFFF


def get_rusage_full() -> tuple[float, float, int, int]:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime * 1e6, ru.ru_stime * 1e6, ru.ru_minflt, ru.ru_majflt


def build_pattern_buf() -> bytes:
    return bytes(((i * 131 + 17) & 0xFF) for i in range(65536))


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    idx = (p / 100.0) * (n - 1)
    lo = int(idx)
    hi = min(n - 1, lo + 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def recover_segment(path: Path, valid_size_hint: int) -> tuple[int, bool]:
    fd = os.open(str(path), os.O_RDWR)
    try:
        length = os.fstat(fd).st_size
        mm = mmap.mmap(fd, length, access=mmap.ACCESS_READ)
        try:
            mm.madvise(mmap.MADV_SEQUENTIAL)
            mv = memoryview(mm)
            pos = 0
            truncated = False
            while pos < length:
                if pos + HDR_SIZE > length:
                    truncated = True
                    break
                _, plen, exp_crc = HDR_STRUCT.unpack_from(mv, pos)
                if pos + HDR_SIZE + plen > length:
                    truncated = True
                    break
                if crc32c.crc32c(mv[pos + HDR_SIZE : pos + HDR_SIZE + plen]) != exp_crc:
                    truncated = True
                    break
                pos += HDR_SIZE + plen
            mv.release()
        finally:
            mm.close()
        if truncated:
            os.ftruncate(fd, pos)
        assert pos == valid_size_hint, f"recovery mismatch: {pos} != {valid_size_hint}"
        return pos, truncated
    finally:
        os.close(fd)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["copy", "sendfile"], default="sendfile")
    args = ap.parse_args()
    use_sendfile = args.mode == "sendfile"

    work_dir = Path.home() / ".cache" / "lab03_piste_b_io" / f"ex08_py_{args.mode}"
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    pat = build_pattern_buf()
    pat_views = {sz: pat[:sz] for sz in PAYLOAD_SIZES}
    pat_crcs = {sz: crc32c.crc32c(pat_views[sz]) for sz in PAYLOAD_SIZES}
    u0, s0, min0, maj0 = get_rusage_full()

    # Phase 1 : Ingestion (4 producteurs concurrents x 2 segments de 64 MiB)
    def produce_stream(p: int) -> list[tuple[Path, int, int]]:
        segs = []
        logical_off = 0
        pack_hdr = HDR_STRUCT.pack
        idx_struct = struct.Struct("<QQ")
        for s in range(SEGS_PER_STREAM):
            seg_path = work_dir / f"stream{p}_seg{s}.log"
            idx_path = work_dir / f"stream{p}_seg{s}.idx"
            seg_bytes = 0
            seg_recs = 0
            out_chunk = bytearray()
            idx_chunk = bytearray()
            with open(seg_path, "wb") as f:
                while True:
                    plen = PAYLOAD_SIZES[(logical_off + p) % 5]
                    if seg_bytes + HDR_SIZE + plen > SEG_MAX_BYTES:
                        break
                    crc = crc32c.crc32c(pat_views[plen])
                    if (seg_recs & 63) == 0:
                        idx_chunk += idx_struct.pack(logical_off, seg_bytes)
                    out_chunk += pack_hdr(logical_off, plen, crc)
                    out_chunk += pat_views[plen]
                    if len(out_chunk) >= 524288:
                        f.write(out_chunk)
                        out_chunk.clear()
                    seg_bytes += HDR_SIZE + plen
                    logical_off += 1
                    seg_recs += 1
                if out_chunk:
                    f.write(out_chunk)
                if p == 0 and s == SEGS_PER_STREAM - 1:
                    f.write(b"\xaa" * 23)
            with open(idx_path, "wb") as idxf:
                idxf.write(idx_chunk)
            segs.append((seg_path, seg_bytes, seg_recs))
        return segs

    t_ing = time.perf_counter()
    with ThreadPoolExecutor(max_workers=NUM_STREAMS) as pool:
        seg_infos = list(pool.map(produce_stream, range(NUM_STREAMS)))
    ingest_s = time.perf_counter() - t_ing

    # Phase 1b : Reprise apres coupure CRC32C
    last_seg = seg_infos[0][SEGS_PER_STREAM - 1]
    _, recovered = recover_segment(last_seg[0], last_seg[1])
    recovered_flag = 1 if recovered else 0

    # Phase 2 : Diffusion sur 4 paires de sockets Unix (copy vs os.sendfile)
    total_wire_bytes = sum(x[1] for stream in seg_infos for x in stream)

    def run_stream_pair(p: int) -> tuple[int, int, int, list[float]]:
        tx, rx = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        segs = seg_infos[p]

        def broker_send():
            tx_fd = tx.fileno()
            try:
                for path, valid_len, _ in segs:
                    fd = os.open(str(path), os.O_RDONLY)
                    try:
                        if use_sendfile:
                            off = 0
                            rem = valid_len
                            while rem > 0:
                                n = os.sendfile(tx_fd, fd, off, min(rem, 4 * 1024 * 1024))
                                assert n > 0
                                off += n
                                rem -= n
                        else:
                            rem = valid_len
                            while rem > 0:
                                chunk = os.read(fd, min(rem, 262144))
                                assert chunk
                                tx.sendall(chunk)
                                rem -= len(chunk)
                    finally:
                        os.close(fd)
            finally:
                tx.shutdown(socket.SHUT_WR)
                tx.close()

        import threading
        t_b = threading.Thread(target=broker_send)
        t_b.start()

        f_rx = rx.makefile("rb", buffering=262144)
        exp_off = 0
        recs = 0
        pbytes = 0
        xcrc = 0
        lats: list[float] = []
        unpack_hdr = HDR_STRUCT.unpack
        calc_crc = crc32c.crc32c
        read_fn = f_rx.read
        try:
            while True:
                ts = time.perf_counter_ns()
                hdr = read_fn(HDR_SIZE)
                if not hdr:
                    break
                assert len(hdr) == HDR_SIZE
                off, plen, crc = unpack_hdr(hdr)
                assert off == exp_off
                payload = read_fn(plen)
                assert len(payload) == plen
                assert calc_crc(payload) == crc
                if (recs & 15) == 0:
                    lats.append((time.perf_counter_ns() - ts) / 1000.0)
                exp_off += 1
                recs += 1
                pbytes += plen
                xcrc ^= crc ^ ((off * 0x9E3779B97F4A7C15) & MASK64)
        finally:
            f_rx.close()
            rx.close()
            t_b.join()
        return recs, pbytes, xcrc, lats

    t_deliv = time.perf_counter()
    with ThreadPoolExecutor(max_workers=NUM_STREAMS) as pool:
        outs = list(pool.map(run_stream_pair, range(NUM_STREAMS)))
    deliv_s = time.perf_counter() - t_deliv
    u1, s1, min1, maj1 = get_rusage_full()

    shutil.rmtree(work_dir, ignore_errors=True)

    recs = sum(o[0] for o in outs)
    pbytes = sum(o[1] for o in outs)
    xcrc = 0
    lats_all: list[float] = []
    for o in outs:
        xcrc ^= o[2]
        lats_all.extend(o[3])
    lats_all.sort()
    p50 = percentile(lats_all, 50.0)
    p99 = percentile(lats_all, 99.0)

    total_s = ingest_s + deliv_s
    wire_gb = total_wire_bytes / (1024.0 ** 3)
    ingest_gbs = wire_gb / ingest_s
    deliv_gbs = wire_gb / deliv_s
    wall_us = total_s * 1e6
    user_pct = 100.0 * (u1 - u0) / max(wall_us, 1.0)
    sys_pct = 100.0 * (s1 - s0) / max(wall_us, 1.0)
    lang = f"python_{args.mode}"

    print(
        f"EXTRA|ingest_gbs={ingest_gbs:.3f}|deliv_gbs={deliv_gbs:.3f}|p50_us={p50:.2f}|p99_us={p99:.2f}"
        f"|user_pct={user_pct:.1f}|sys_pct={sys_pct:.1f}|minflt={max(0, min1 - min0)}|majflt={max(0, maj1 - maj0)}"
        f"|recovered={recovered_flag}"
    )
    print(
        f"RESULT|exercise=ex08_streaming_broker|lang={lang}|kernel_ms={deliv_s * 1000.0:.6f}"
        f"|e2e_ms={total_s * 1000.0:.6f}|vram_mb=0.00|metric_name=GB/s|metric_val={deliv_gbs:.3f}"
        f"|checksum=exact:{recs}:{pbytes}:{xcrc:016x}:{recovered_flag}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
