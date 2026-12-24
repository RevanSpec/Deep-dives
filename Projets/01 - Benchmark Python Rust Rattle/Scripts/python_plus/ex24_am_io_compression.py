#!/usr/bin/env python3
"""EX24 (Angle mort #4) : Entrees/Sorties Systeme (Disque), Parsing CSV & Compression LZ77 - Python+ (Numba @njit + I/O disque)."""

import os
import tempfile
import time

import numba as nb
import numpy as np

CSV_ROWS = 150_000
LZ_SIZE = 1_048_576  # 1 MiB
LZ_WINDOW = 4095
LZ_HASH_SIZE = 4096

TOKENS_ARR = np.frombuffer(
    b"INFO:sensor=001;"
    b"WARN:temp=42.5C;"
    b"DATA:pressure=99"
    b"OK:checksum=1234"
    b"NODE:cluster=EU;"
    b"SYNC:epoch=9981;"
    b"FLOW:rate=1024b;"
    b"STAT:idle=0.012;",
    dtype=np.uint8,
).reshape(8, 16).copy()


@nb.njit(cache=True, inline="always")
def _write_u64_ascii(buf: np.ndarray, pos: int, val: np.uint64) -> int:
    u0 = np.uint64(0)
    u10 = np.uint64(10)
    if val == u0:
        buf[pos] = np.uint8(48)
        return pos + 1
    start = pos
    while val > u0:
        buf[pos] = np.uint8(48 + np.int64(val % u10))
        val = val // u10
        pos += 1
    # Inversion en place des chiffres
    lo = start
    hi = pos - 1
    while lo < hi:
        t = buf[lo]
        buf[lo] = buf[hi]
        buf[hi] = t
        lo += 1
        hi -= 1
    return pos


@nb.njit(cache=True)
def format_csv_bytes(n_rows: int) -> np.ndarray:
    buf = np.empty(n_rows * 28, dtype=np.uint8)
    pos = 0
    m1 = np.uint64(2654435761)
    m2 = np.uint64(2246822519)
    s12 = np.uint64(12)
    mask63 = np.uint64(63)
    mask16 = np.uint64(0xFFFF)
    comma = np.uint8(44)
    nl = np.uint8(10)

    for i in range(n_rows):
        iu = np.uint64(i)
        sensor = iu & mask63
        v1 = ((iu * m1) >> s12) & mask16
        v2 = ((iu * m2) >> s12) & mask16
        pos = _write_u64_ascii(buf, pos, iu)
        buf[pos] = comma
        pos += 1
        pos = _write_u64_ascii(buf, pos, sensor)
        buf[pos] = comma
        pos += 1
        pos = _write_u64_ascii(buf, pos, v1)
        buf[pos] = comma
        pos += 1
        pos = _write_u64_ascii(buf, pos, v2)
        buf[pos] = nl
        pos += 1
    return buf[:pos]


@nb.njit(cache=True)
def parse_csv_bytes(data: np.ndarray) -> tuple[int, np.uint64]:
    n = data.shape[0]
    rows = 0
    csv_sum = np.uint64(0)
    u7 = np.uint64(7)
    u13 = np.uint64(13)
    u29 = np.uint64(29)
    u10 = np.uint64(10)

    pos = 0
    while pos < n:
        v0 = np.uint64(0)
        v1 = np.uint64(0)
        v2 = np.uint64(0)
        v3 = np.uint64(0)
        col = 0
        acc = np.uint64(0)
        has_any = False
        while pos < n:
            b = data[pos]
            pos += 1
            if b == 10:  # '\n'
                has_any = True
                break
            elif b == 44:  # ','
                if col == 0:
                    v0 = acc
                elif col == 1:
                    v1 = acc
                elif col == 2:
                    v2 = acc
                col += 1
                acc = np.uint64(0)
            elif 48 <= b <= 57:
                acc = acc * u10 + np.uint64(b - 48)
                has_any = True
        if has_any:
            v3 = acc
            csv_sum = csv_sum + v0 + v1 * u7 + v2 * u13 + v3 * u29
            rows += 1
    return rows, csv_sum


@nb.njit(cache=True)
def build_lz_input(size: int, tokens: np.ndarray) -> np.ndarray:
    out = np.empty(size, dtype=np.uint8)
    pos = 0
    state = np.uint64(0x2424242424242424)
    c_mul = np.uint64(6364136223846793005)
    c_add = np.uint64(1442695040888963407)
    s32 = np.uint64(32)
    s24 = np.uint64(24)
    s16 = np.uint64(16)
    s8 = np.uint64(8)
    u7 = np.uint64(7)
    u3 = np.uint64(3)
    u10 = np.uint64(10)
    u0 = np.uint64(0)

    while pos < size:
        state = state * c_mul + c_add
        tidx = np.int64((state >> s32) & u7)
        rem = size - pos
        n = 16 if rem >= 16 else rem
        for k in range(n):
            out[pos + k] = tokens[tidx, k]
        if n == 16 and ((state >> s24) & u3) == u0:
            out[pos + 12] = np.uint8(48 + np.int64((state >> s16) % u10))
            out[pos + 13] = np.uint8(48 + np.int64((state >> s8) % u10))
        pos += n
    return out


@nb.njit(cache=True)
def lz77_compress(src: np.ndarray) -> np.ndarray:
    n = src.shape[0]
    head = np.full(LZ_HASH_SIZE, -1, dtype=np.int32)
    out = np.empty(n * 2 + 16, dtype=np.uint8)
    out_len = 0
    pos = 0

    while pos < n:
        best_len = 0
        best_dist = 0
        if pos + 4 <= n:
            h = ((int(src[pos]) * 31 + int(src[pos + 1])) * 31 + int(src[pos + 2])) & 4095
            prev = head[h]
            head[h] = pos
            if prev >= 0 and pos - prev <= LZ_WINDOW:
                rem = n - pos
                max_l = 18 if rem >= 18 else rem
                mlen = 0
                while mlen < max_l and src[prev + mlen] == src[pos + mlen]:
                    mlen += 1
                if mlen >= 4:
                    best_len = mlen
                    best_dist = pos - prev

        if best_len >= 4:
            out[out_len] = np.uint8(0xFF)
            out[out_len + 1] = np.uint8((best_dist >> 4) & 0xFF)
            out[out_len + 2] = np.uint8(((best_dist & 0xF) << 4) | (best_len - 4))
            out_len += 3
            pos += best_len
        else:
            b = src[pos]
            if b == 0xFF:
                out[out_len] = np.uint8(0xFF)
                out[out_len + 1] = np.uint8(0)
                out[out_len + 2] = np.uint8(0)
                out_len += 3
            else:
                out[out_len] = b
                out_len += 1
            pos += 1
    return out[:out_len]


@nb.njit(cache=True)
def lz77_decompress(comp: np.ndarray, expected_size: int) -> np.ndarray:
    out = np.empty(expected_size + 64, dtype=np.uint8)
    out_len = 0
    i = 0
    n = comp.shape[0]
    while i < n:
        b = comp[i]
        i += 1
        if b == 0xFF:
            hi = int(comp[i])
            lo = int(comp[i + 1])
            i += 2
            dist = (hi << 4) | (lo >> 4)
            if dist == 0:
                out[out_len] = np.uint8(0xFF)
                out_len += 1
            else:
                mlen = (lo & 0xF) + 4
                start = out_len - dist
                for k in range(mlen):
                    out[out_len] = out[start + k]
                    out_len += 1
        else:
            out[out_len] = b
            out_len += 1
    return out[:out_len]


@nb.njit(cache=True)
def fnv1a_64(data: np.ndarray) -> np.uint64:
    h = np.uint64(0xCBF29CE484222325)
    prime = np.uint64(0x100000001B3)
    for i in range(data.shape[0]):
        h = (h ^ np.uint64(data[i])) * prime
    return h


def run_benchmark() -> str:
    tmp_dir = tempfile.gettempdir()
    csv_path = os.path.join(tmp_dir, "lab01_ex24_pyplus.csv")
    lz_path = os.path.join(tmp_dir, "lab01_ex24_pyplus.lz")

    # Phase A : generation CSV + ecriture disque + lecture disque + parsing manuel
    csv_bytes = format_csv_bytes(CSV_ROWS)
    with open(csv_path, "wb", buffering=65536) as f:
        f.write(memoryview(csv_bytes))
    with open(csv_path, "rb", buffering=65536) as f:
        csv_read = np.frombuffer(f.read(), dtype=np.uint8)
    os.remove(csv_path)
    csv_rows, csv_sum = parse_csv_bytes(csv_read)

    # Phase B : compression LZ77 + aller-retour disque + decompression + FNV-1a
    orig = build_lz_input(LZ_SIZE, TOKENS_ARR)
    comp = lz77_compress(orig)
    with open(lz_path, "wb", buffering=65536) as f:
        f.write(memoryview(comp))
    with open(lz_path, "rb", buffering=65536) as f:
        comp_read = np.frombuffer(f.read(), dtype=np.uint8)
    os.remove(lz_path)

    decomp = lz77_decompress(comp_read, LZ_SIZE)
    h_orig = fnv1a_64(orig)
    h_dec = fnv1a_64(decomp)
    return f"{csv_rows}:{int(csv_sum)}:{comp_read.shape[0]}:{int(h_orig):016x}:{int(h_dec):016x}"


def main() -> None:
    # Chauffe JIT hors chrono
    w_csv = format_csv_bytes(16)
    _ = parse_csv_bytes(w_csv)
    w_lz = build_lz_input(256, TOKENS_ARR)
    w_c = lz77_compress(w_lz)
    w_d = lz77_decompress(w_c, 256)
    _ = fnv1a_64(w_d)

    t0 = time.perf_counter_ns()
    checksum = run_benchmark()
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    print(f"RESULT|exercise=ex24_am_io_compression|lang=python_plus|elapsed_ms={elapsed_ms:.3f}|checksum={checksum}")


if __name__ == "__main__":
    main()
