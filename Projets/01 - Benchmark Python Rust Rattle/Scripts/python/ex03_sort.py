#!/usr/bin/env python3
"""EX03 - Tri Quicksort iteratif (N = 300_000 entiers u64) - Python."""

import time

N = 300_000
MASK64 = 0xFFFFFFFFFFFFFFFF


def generate_data(n: int) -> list[int]:
    state = 0x9E3779B97F4A7C15
    arr = [0] * n
    for i in range(n):
        state = (state + 0x9E3779B97F4A7C15) & MASK64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        arr[i] = (z ^ (z >> 31)) & MASK64
    return arr


def quicksort_iterative(arr: list[int]) -> None:
    n = len(arr)
    if n <= 1:
        return
    stack: list[tuple[int, int]] = [(0, n - 1)]
    while stack:
        lo, hi = stack.pop()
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
                    stack.append((lo, j))
                lo = j + 1
            else:
                if hi > j + 1:
                    stack.append((j + 1, hi))
                hi = j

        for k in range(lo + 1, hi + 1):
            key = arr[k]
            m = k
            while m > lo and arr[m - 1] > key:
                arr[m] = arr[m - 1]
                m -= 1
            arr[m] = key


def checksum_array(arr: list[int]) -> str:
    sorted_ok = 1
    for i in range(1, len(arr)):
        if arr[i - 1] > arr[i]:
            sorted_ok = 0
            break
    h = 0xCBF29CE484222325
    for x in arr:
        h = ((h ^ x) * 0x100000001B3) & MASK64
    return f"{sorted_ok}:{h:016x}"


def main() -> None:
    arr = generate_data(N)
    t0 = time.perf_counter_ns()
    quicksort_iterative(arr)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    chk = checksum_array(arr)
    print(f"RESULT|exercise=ex03_sort|lang=python|elapsed_ms={elapsed_ms:.6f}|checksum={chk}")


if __name__ == "__main__":
    main()
