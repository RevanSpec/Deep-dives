#!/usr/bin/env python3
"""EX03 - Tri Quicksort iteratif (N = 300_000 entiers u64) - Python+ (Numba @njit)."""

import time

import numba as nb
import numpy as np

N = 300_000


@nb.njit(cache=True)
def generate_data(n: int) -> np.ndarray:
    state = np.uint64(0x9E3779B97F4A7C15)
    c_add = np.uint64(0x9E3779B97F4A7C15)
    c_m1 = np.uint64(0xBF58476D1CE4E5B9)
    c_m2 = np.uint64(0x94D049BB133111EB)
    s30 = np.uint64(30)
    s27 = np.uint64(27)
    s31 = np.uint64(31)
    arr = np.empty(n, dtype=np.uint64)
    for i in range(n):
        state = state + c_add
        z = state
        z = (z ^ (z >> s30)) * c_m1
        z = (z ^ (z >> s27)) * c_m2
        arr[i] = z ^ (z >> s31)
    return arr


@nb.njit(cache=True)
def quicksort_iterative(arr: np.ndarray) -> None:
    n = arr.shape[0]
    if n <= 1:
        return
    stack_lo = np.empty(64, dtype=np.int64)
    stack_hi = np.empty(64, dtype=np.int64)
    sp = 1
    stack_lo[0] = 0
    stack_hi[0] = n - 1

    while sp > 0:
        sp -= 1
        lo = stack_lo[sp]
        hi = stack_hi[sp]
        while hi - lo > 16:
            mid = lo + ((hi - lo) >> 1)
            if arr[mid] < arr[lo]:
                arr[lo], arr[mid] = arr[mid], arr[lo]
            if arr[hi] < arr[lo]:
                arr[lo], arr[hi] = arr[hi], arr[lo]
            if arr[hi] < arr[mid]:
                arr[mid], arr[hi] = arr[hi], arr[mid]
            pivot = arr[mid]

            i = lo
            j = hi
            while True:
                while arr[i] < pivot:
                    i += 1
                while arr[j] > pivot:
                    j -= 1
                if i >= j:
                    break
                arr[i], arr[j] = arr[j], arr[i]
                i += 1
                j -= 1

            left_len = j - lo
            right_len = hi - (j + 1)
            if left_len > right_len:
                if j > lo:
                    stack_lo[sp] = lo
                    stack_hi[sp] = j
                    sp += 1
                lo = j + 1
            else:
                if hi > j + 1:
                    stack_lo[sp] = j + 1
                    stack_hi[sp] = hi
                    sp += 1
                hi = j

        for k in range(lo + 1, hi + 1):
            key = arr[k]
            m = k
            while m > lo and arr[m - 1] > key:
                arr[m] = arr[m - 1]
                m -= 1
            arr[m] = key


@nb.njit(cache=True)
def checksum_array(arr: np.ndarray) -> tuple[int, np.uint64]:
    sorted_ok = 1
    for i in range(1, arr.shape[0]):
        if arr[i - 1] > arr[i]:
            sorted_ok = 0
            break
    h = np.uint64(0xCBF29CE484222325)
    prime = np.uint64(0x100000001B3)
    for i in range(arr.shape[0]):
        h = (h ^ arr[i]) * prime
    return sorted_ok, h


def main() -> None:
    # Chauffe JIT hors chrono
    warm = generate_data(64)
    quicksort_iterative(warm)
    _ = checksum_array(warm)

    arr = generate_data(N)
    t0 = time.perf_counter_ns()
    quicksort_iterative(arr)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    sorted_ok, h = checksum_array(arr)
    print(f"RESULT|exercise=ex03_sort|lang=python_plus|elapsed_ms={elapsed_ms:.6f}|checksum={sorted_ok}:{int(h):016x}")


if __name__ == "__main__":
    main()
