#!/usr/bin/env python3
"""EX08 - Mandelbrot profond & Torture IEEE-754 (NaN, +-Inf, -0.0, subnormaux, Neumaier) - Python+ (Numba @njit)."""

import math
import struct
import time

import numba as nb
import numpy as np

GRID = 200
MAX_ITER = 1000
STREAM_LEN = 1_600_000


@nb.njit(cache=True)
def run_mandelbrot(grid: int, max_iter: int) -> tuple[int, int]:
    cx = -0.743643887037151
    cy = 0.131825904205330
    span = 1.0e-7
    inv_g = 1.0 / (grid - 1)

    total_iters = np.int64(0)
    interior = np.int64(0)

    for py in range(grid):
        ci = cy + (py * inv_g - 0.5) * span
        for px in range(grid):
            cr = cx + (px * inv_g - 0.5) * span
            zr = 0.0
            zi = 0.0
            it = 0
            while it < max_iter:
                zr2 = zr * zr
                zi2 = zi * zi
                if zr2 + zi2 > 4.0:
                    break
                zi = 2.0 * zr * zi + ci
                zr = zr2 - zi2 + cr
                it += 1
            total_iters += it
            if it == max_iter:
                interior += 1
    return int(total_iters), int(interior)


@nb.njit(cache=True)
def run_ieee754_torture(
    n: int,
    min_sub: float,
    max_sub: float,
    dbl_min_normal: float,
) -> tuple[int, int, int, int, int]:
    pos_inf = np.inf
    neg_inf = -np.inf
    nan_val = np.nan
    neg_zero = -0.0
    spike = 1125899906842624.0
    unit_small = 1.0 / 512.0

    nan_count = np.int64(0)
    inf_count = np.int64(0)
    neg_zero_count = np.int64(0)
    subnormal_count = np.int64(0)

    acc_sum = 0.0
    acc_comp = 0.0

    for i in range(n):
        slot = i & 15
        if slot == 0:
            v = nan_val + float(i)
        elif slot == 1:
            v = pos_inf + neg_inf
        elif slot == 2:
            v = pos_inf * 2.0
        elif slot == 3:
            v = neg_zero * float((i % 7) + 1)
        elif slot == 4:
            v = min_sub * 0.5
        elif slot == 5:
            v = min_sub * float((i % 1024) + 1) if ((max_sub * 0.5) * 2.0 == dbl_min_normal) else nan_val
        elif slot == 6:
            v = spike
        elif slot == 7:
            v = -spike
        else:
            v = float((i % 64) + 1) * unit_small

        if math.isnan(v):
            nan_count += 1
            continue
        if math.isinf(v):
            inf_count += 1
            continue
        if v == 0.0:
            if math.copysign(1.0, v) < 0.0:
                neg_zero_count += 1
            continue
        av = abs(v)
        if 0.0 < av < dbl_min_normal:
            subnormal_count += 1
            continue

        t = acc_sum + v
        if abs(acc_sum) >= av:
            acc_comp += (acc_sum - t) + v
        else:
            acc_comp += (v - t) + acc_sum
        acc_sum = t

    exact_recovered = np.int64((acc_sum + acc_comp) * 512.0 + 0.5)
    return int(nan_count), int(inf_count), int(neg_zero_count), int(subnormal_count), int(exact_recovered)


def main() -> None:
    min_sub = struct.unpack("<d", struct.pack("<Q", 1))[0]
    max_sub = struct.unpack("<d", struct.pack("<Q", 0x000FFFFFFFFFFFFF))[0]
    dbl_min_normal = struct.unpack("<d", struct.pack("<Q", 0x0010000000000000))[0]

    # Chauffe JIT hors chrono
    _ = run_mandelbrot(8, 16)
    _ = run_ieee754_torture(32, min_sub, max_sub, dbl_min_normal)

    t0 = time.perf_counter_ns()
    iters, interior = run_mandelbrot(GRID, MAX_ITER)
    nan_c, inf_c, nz_c, sub_c, recovered = run_ieee754_torture(STREAM_LEN, min_sub, max_sub, dbl_min_normal)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    chk = f"{iters}:{interior}:{nan_c}:{inf_c}:{nz_c}:{sub_c}:{recovered}"
    print(f"RESULT|exercise=ex08_ieee754_mandelbrot|lang=python_plus|elapsed_ms={elapsed_ms:.6f}|checksum={chk}")


if __name__ == "__main__":
    main()
