#!/usr/bin/env python3
"""EX24 (Angle mort #4) : Entrées/Sorties Système (Disque), Parsing CSV & Compression LZ77."""

import os
import tempfile
import time

MASK64 = (1 << 64) - 1
CSV_ROWS = 150_000
LZ_SIZE = 1_048_576  # 1 MiB
LZ_WINDOW = 4095
LZ_HASH_SIZE = 4096


def fnv1a_64(data: bytes | bytearray) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & MASK64
    return h


def build_lz_input() -> bytearray:
    tokens = [
        b"INFO:sensor=001;",
        b"WARN:temp=42.5C;",
        b"DATA:pressure=99",
        b"OK:checksum=1234",
        b"NODE:cluster=EU;",
        b"SYNC:epoch=9981;",
        b"FLOW:rate=1024b;",
        b"STAT:idle=0.012;",
    ]
    out = bytearray(LZ_SIZE)
    pos = 0
    state = 0x2424242424242424
    while pos < LZ_SIZE:
        state = (state * 6364136223846793005 + 1442695040888963407) & MASK64
        tok = tokens[(state >> 32) & 7]
        n = min(16, LZ_SIZE - pos)
        out[pos : pos + n] = tok[:n]
        if n == 16 and ((state >> 24) & 3) == 0:
            out[pos + 12] = 48 + ((state >> 16) % 10)
            out[pos + 13] = 48 + ((state >> 8) % 10)
        pos += n
    return out


def lz77_compress(src: bytearray) -> bytearray:
    n = len(src)
    head = [-1] * LZ_HASH_SIZE
    out = bytearray()
    pos = 0
    while pos < n:
        best_len = 0
        best_dist = 0
        if pos + 4 <= n:
            h = ((src[pos] * 31 + src[pos + 1]) * 31 + src[pos + 2]) & 4095
            prev = head[h]
            head[h] = pos
            if prev >= 0 and pos - prev <= LZ_WINDOW:
                max_l = 18 if (n - pos) >= 18 else (n - pos)
                mlen = 0
                while mlen < max_l and src[prev + mlen] == src[pos + mlen]:
                    mlen += 1
                if mlen >= 4:
                    best_len = mlen
                    best_dist = pos - prev
        if best_len >= 4:
            out.append(0xFF)
            out.append((best_dist >> 4) & 0xFF)
            out.append(((best_dist & 0xF) << 4) | (best_len - 4))
            pos += best_len
        else:
            b = src[pos]
            if b == 0xFF:
                out.append(0xFF)
                out.append(0x00)
                out.append(0x00)
            else:
                out.append(b)
            pos += 1
    return out


def lz77_decompress(comp: bytes | bytearray) -> bytearray:
    out = bytearray()
    i = 0
    n = len(comp)
    while i < n:
        b = comp[i]
        i += 1
        if b == 0xFF:
            hi = comp[i]
            lo = comp[i + 1]
            i += 2
            dist = (hi << 4) | (lo >> 4)
            if dist == 0:
                out.append(0xFF)
            else:
                mlen = (lo & 0xF) + 4
                start = len(out) - dist
                for k in range(mlen):
                    out.append(out[start + k])
        else:
            out.append(b)
    return out


def run_benchmark() -> str:
    tmp_dir = tempfile.gettempdir()
    csv_path = os.path.join(tmp_dir, "lab01_ex24_python.csv")
    lz_path = os.path.join(tmp_dir, "lab01_ex24_python.lz")

    # Phase A : écriture streaming CSV puis lecture + parsing manuel
    with open(csv_path, "wb", buffering=65536) as f:
        lines = []
        for i in range(CSV_ROWS):
            sensor = i & 63
            v1 = ((i * 2654435761) >> 12) & 0xFFFF
            v2 = ((i * 2246822519) >> 12) & 0xFFFF
            lines.append(f"{i},{sensor},{v1},{v2}\n".encode("ascii"))
            if len(lines) >= 2048:
                f.write(b"".join(lines))
                lines.clear()
        if lines:
            f.write(b"".join(lines))

    csv_rows = 0
    csv_sum = 0
    with open(csv_path, "rb", buffering=65536) as f:
        for line in f:
            parts = line.strip().split(b",")
            rid = int(parts[0])
            sensor = int(parts[1])
            v1 = int(parts[2])
            v2 = int(parts[3])
            csv_sum = (csv_sum + rid + sensor * 7 + v1 * 13 + v2 * 29) & MASK64
            csv_rows += 1
    os.remove(csv_path)

    # Phase B : compression LZ77 + aller-retour disque + décompression + vérification FNV-1a
    orig = build_lz_input()
    comp = lz77_compress(orig)
    with open(lz_path, "wb", buffering=65536) as f:
        f.write(comp)
    with open(lz_path, "rb", buffering=65536) as f:
        comp_read = f.read()
    os.remove(lz_path)

    decomp = lz77_decompress(comp_read)
    h_orig = fnv1a_64(orig)
    h_dec = fnv1a_64(decomp)
    return f"{csv_rows}:{csv_sum}:{len(comp_read)}:{h_orig:016x}:{h_dec:016x}"


def main() -> None:
    t0 = time.perf_counter_ns()
    checksum = run_benchmark()
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    print(f"RESULT|exercise=ex24_am_io_compression|lang=python|elapsed_ms={elapsed_ms:.3f}|checksum={checksum}")


if __name__ == "__main__":
    main()
