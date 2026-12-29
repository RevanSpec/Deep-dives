"""
Bibliothèque commune LAB-04 (Python+ : NumPy · SciPy · Numba).
Fournit :
- PRNG SplitMix64 bit-identique à Rust et Rattle
- Initialisation déterministe des poids/entrées FP32
- Gestion des threads (LAB04_THREADS : 1T vs MT)
- Primitives NN (RMSNorm, LayerNorm, Softmax, SiLU, GELU, AdamW)
- Statistiques de latence (P50 / P99) & formatage RESULT / EXTRA unifié
"""

from __future__ import annotations

import os
import time
import numpy as np
from numba import njit, set_num_threads, get_num_threads


def get_threads() -> int:
    val = int(os.environ.get("LAB04_THREADS", "8"))
    return max(1, val)


def get_mode(n_threads: int) -> str:
    return "1t" if n_threads <= 1 else "mt"


def configure_threads(n_threads: int) -> None:
    try:
        set_num_threads(n_threads)
    except Exception:
        pass


@njit(cache=True)
def splitmix64_next(state: np.uint64) -> tuple[np.uint64, np.uint64]:
    state = state + np.uint64(0x9E3779B97F4A7C15)
    z = state
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    out = z ^ (z >> np.uint64(31))
    return state, out


@njit(cache=True)
def fill_uniform_f32(n: int, scale: np.float32, seed: np.uint64) -> np.ndarray:
    arr = np.empty(n, dtype=np.float32)
    state = np.uint64(seed)
    inv = np.float64(1.0 / 9007199254740992.0)
    sc = np.float64(scale)
    for i in range(n):
        state, u = splitmix64_next(state)
        v = ((np.float64(u >> np.uint64(11)) * inv) * 2.0 - 1.0) * sc
        arr[i] = np.float32(v)
    return arr


@njit(cache=True)
def fill_normal_approx_f32(n: int, std: np.float32, seed: np.uint64) -> np.ndarray:
    """Somme Irwin-Hall (6 uniformes [0,1] - 3.0) * sqrt(2) * std -> moyenne 0, var std^2, bit-identique."""
    arr = np.empty(n, dtype=np.float32)
    state = np.uint64(seed)
    inv = np.float64(1.0 / 9007199254740992.0)
    mult = np.float64(1.4142135623730951) * np.float64(std)
    for i in range(n):
        s = 0.0
        for _ in range(6):
            state, u = splitmix64_next(state)
            s += np.float64(u >> np.uint64(11)) * inv
        arr[i] = np.float32((s - 3.0) * mult)
    return arr


@njit(cache=True)
def fill_u64(n: int, seed: np.uint64) -> np.ndarray:
    arr = np.empty(n, dtype=np.uint64)
    state = np.uint64(seed)
    for i in range(n):
        state, u = splitmix64_next(state)
        arr[i] = u
    return arr


def init_uniform(shape: tuple[int, ...], scale: float, seed: int) -> np.ndarray:
    n = 1
    for d in shape:
        n *= d
    return fill_uniform_f32(n, np.float32(scale), np.uint64(seed)).reshape(shape)


def init_normal(shape: tuple[int, ...], std: float, seed: int) -> np.ndarray:
    n = 1
    for d in shape:
        n *= d
    return fill_normal_approx_f32(n, np.float32(std), np.uint64(seed)).reshape(shape)


def warmup_common() -> None:
    _ = fill_uniform_f32(4, np.float32(1.0), np.uint64(1))
    _ = fill_normal_approx_f32(4, np.float32(1.0), np.uint64(1))
    _ = fill_u64(4, np.uint64(1))


def percentile_us(samples_us: list[float], p: float) -> float:
    if not samples_us:
        return 0.0
    s = sorted(samples_us)
    idx = int((p / 100.0) * (len(s) - 1))
    idx = max(0, min(len(s) - 1, idx))
    return float(s[idx])


def l2_norm_f64(arr: np.ndarray) -> float:
    a = arr.ravel().astype(np.float64, copy=False)
    return float(np.sqrt(np.dot(a, a)))


def fnv1a_u64_ints(vals) -> int:
    h = np.uint64(0xCBF29CE484222325)
    prime = np.uint64(0x100000001B3)
    for v in vals:
        h = (h ^ np.uint64(int(v) & 0xFFFFFFFFFFFFFFFF)) * prime
    return int(h)


def format_validation(exact: int | str, v0: float, v1: float, v2: float) -> str:
    return f"exact={exact},v0={v0:.5f},v1={v1:.5f},v2={v2:.5f}"


def print_result(
    exercise: str,
    n_threads: int,
    elapsed_ms: float,
    checksum: str,
    b1_p50_us: float = 0.0,
    b1_p99_us: float = 0.0,
    batch_ms: float = 0.0,
    train_ms: float = 0.0,
    throughput: float = 0.0,
    unit: str = "samples/s",
) -> None:
    mode = get_mode(n_threads)
    print(
        f"RESULT|exercise={exercise}|lang=python_plus|mode={mode}|elapsed_ms={elapsed_ms:.3f}|checksum={checksum}"
    )
    print(
        f"EXTRA|b1_p50_us={b1_p50_us:.2f}|b1_p99_us={b1_p99_us:.2f}|batch_ms={batch_ms:.3f}|"
        f"train_ms={train_ms:.3f}|throughput={throughput:.2f}|unit={unit}"
    )
