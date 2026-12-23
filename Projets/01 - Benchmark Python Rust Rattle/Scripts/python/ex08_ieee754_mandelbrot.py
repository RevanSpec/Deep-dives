#!/usr/bin/env python3
"""EX08 - Mandelbrot profond & Torture IEEE-754 (NaN, +-Inf, -0.0, subnormaux, Neumaier) - Python."""

import math
import struct
import time

GRID = 200
MAX_ITER = 1000
STREAM_LEN = 1_600_000  # Multiple exact de 16 (100_000 cycles)


def run_mandelbrot() -> tuple[int, int]:
    cx = -0.743643887037151
    cy = 0.131825904205330
    span = 1.0e-7
    inv_g = 1.0 / (GRID - 1)

    total_iters = 0
    interior = 0

    for py in range(GRID):
        ci = cy + (py * inv_g - 0.5) * span
        for px in range(GRID):
            cr = cx + (px * inv_g - 0.5) * span
            zr = 0.0
            zi = 0.0
            it = 0
            while it < MAX_ITER:
                zr2 = zr * zr
                zi2 = zi * zi
                if zr2 + zi2 > 4.0:
                    break
                zi = 2.0 * zr * zi + ci
                zr = zr2 - zi2 + cr
                it += 1
            total_iters += it
            if it == MAX_ITER:
                interior += 1
    return total_iters, interior


def run_ieee754_torture(n: int) -> tuple[int, int, int, int, int]:
    pos_inf = float("inf")
    neg_inf = float("-inf")
    nan_val = float("nan")
    neg_zero = -0.0
    min_sub = struct.unpack("<d", struct.pack("<Q", 1))[0]
    max_sub = struct.unpack("<d", struct.pack("<Q", 0x000FFFFFFFFFFFFF))[0]
    dbl_min_normal = struct.unpack("<d", struct.pack("<Q", 0x0010000000000000))[0]
    spike = 1125899906842624.0  # 2^50 exact
    unit_small = 1.0 / 512.0    # 2^-9 exact (ecart d'exposant 59 > 53 bits de mantisse !)

    nan_count = 0
    inf_count = 0
    neg_zero_count = 0
    subnormal_count = 0

    acc_sum = 0.0
    acc_comp = 0.0

    isnan = math.isnan
    isinf = math.isinf
    copysign = math.copysign

    for i in range(n):
        slot = i & 15
        if slot == 0:
            v = nan_val + float(i)
        elif slot == 1:
            v = pos_inf + neg_inf  # NaN IEEE-754
        elif slot == 2:
            v = pos_inf * 2.0
        elif slot == 3:
            v = neg_zero * float((i % 7) + 1)
        elif slot == 4:
            v = min_sub * 0.5  # Underflow vers +0.0
        elif slot == 5:
            # Vrai subnormal materiel + verification que (max_sub * 0.5) * 2.0 franchit DBL_MIN par ties-to-even
            v = min_sub * float((i % 1024) + 1) if ((max_sub * 0.5) * 2.0 == dbl_min_normal) else nan_val
        elif slot == 6:
            v = spike
        elif slot == 7:
            v = -spike
        else:
            v = float((i % 64) + 1) * unit_small

        if isnan(v):
            nan_count += 1
            continue
        if isinf(v):
            inf_count += 1
            continue
        if v == 0.0:
            if copysign(1.0, v) < 0.0:
                neg_zero_count += 1
            continue
        av = abs(v)
        if 0.0 < av < dbl_min_normal:
            subnormal_count += 1
            continue

        # Sommation compensee de Neumaier sur les termes finis normaux
        t = acc_sum + v
        if abs(acc_sum) >= av:
            acc_comp += (acc_sum - t) + v
        else:
            acc_comp += (v - t) + acc_sum
        acc_sum = t

    exact_recovered = int((acc_sum + acc_comp) * 512.0 + 0.5)
    return nan_count, inf_count, neg_zero_count, subnormal_count, exact_recovered


def main() -> None:
    t0 = time.perf_counter_ns()
    iters, interior = run_mandelbrot()
    nan_c, inf_c, nz_c, sub_c, recovered = run_ieee754_torture(STREAM_LEN)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    chk = f"{iters}:{interior}:{nan_c}:{inf_c}:{nz_c}:{sub_c}:{recovered}"
    print(f"RESULT|exercise=ex08_ieee754_mandelbrot|lang=python|elapsed_ms={elapsed_ms:.6f}|checksum={chk}")


if __name__ == "__main__":
    main()
