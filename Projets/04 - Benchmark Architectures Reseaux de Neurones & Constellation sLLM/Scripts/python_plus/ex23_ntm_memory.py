"""
EX23 — Neural Turing Machine / Mémoire Épisodique Différentiable (Python+ : Numba).
M=256 slots × D=128, adressage cosinus + sharpness + interpolation shift + erase/add in-place.
Streaming B=1 (64 pas séquentiels) + Batch B=16 agents × 32 pas.
"""

from __future__ import annotations

import math
import time
import numpy as np
from numba import njit, prange
import nn_common as C

M_SLOTS = 256
D_MEM = 128
H_CTRL = 128
N_CLS = 16
T_B1 = 64
BATCH = 16
T_BATCH = 32


@njit(cache=True)
def softplus_f32(x: float) -> np.float32:
    if x > 20.0:
        return np.float32(x)
    return np.float32(math.log(1.0 + math.exp(x)))


@njit(cache=True)
def matvec_nt(w: np.ndarray, x: np.ndarray, b: np.ndarray, out: np.ndarray) -> None:
    m, k = w.shape
    for r in range(m):
        acc = b[r]
        for c in range(k):
            acc += w[r, c] * x[c]
        out[r] = acc


@njit(cache=True)
def matvec_nt_nb(w: np.ndarray, x: np.ndarray, out: np.ndarray) -> None:
    m, k = w.shape
    for r in range(m):
        acc = np.float32(0.0)
        for c in range(k):
            acc += w[r, c] * x[c]
        out[r] = acc


@njit(cache=True)
def cosine_address(mem: np.ndarray, key: np.ndarray, beta: np.float32, w_out: np.ndarray) -> None:
    kn = np.float32(0.0)
    for d in range(D_MEM):
        kn += key[d] * key[d]
    kn = np.float32(math.sqrt(float(kn)) + 1e-6)
    mx = np.float32(-1e30)
    for m in range(M_SLOTS):
        dot = np.float32(0.0)
        mn = np.float32(0.0)
        for d in range(D_MEM):
            mv = mem[m, d]
            dot += mv * key[d]
            mn += mv * mv
        val = beta * (dot / (np.float32(math.sqrt(float(mn))) * kn + np.float32(1e-6)))
        w_out[m] = val
        if val > mx:
            mx = val
    sm = np.float32(0.0)
    for m in range(M_SLOTS):
        ev = np.float32(math.exp(float(w_out[m] - mx)))
        w_out[m] = ev
        sm += ev
    inv = np.float32(1.0) / sm
    for m in range(M_SLOTS):
        w_out[m] *= inv


@njit(cache=True)
def ntm_step(
    x_t: np.ndarray,
    mem: np.ndarray,
    r_prev: np.ndarray,
    ww_prev: np.ndarray,
    wc: np.ndarray, bc: np.ndarray,
    w_kr: np.ndarray, w_kw: np.ndarray,
    w_e: np.ndarray, w_a: np.ndarray,
    w_sc: np.ndarray,
    w_out: np.ndarray,
    logits_out: np.ndarray,
) -> None:
    inp = np.empty(D_MEM * 2, dtype=np.float32)
    for d in range(D_MEM):
        inp[d] = x_t[d]
        inp[D_MEM + d] = r_prev[d]
    h = np.empty(H_CTRL, dtype=np.float32)
    matvec_nt(wc, inp, bc, h)
    for i in range(H_CTRL):
        h[i] = np.float32(math.tanh(float(h[i])))

    kr = np.empty(D_MEM, dtype=np.float32)
    kw = np.empty(D_MEM, dtype=np.float32)
    er = np.empty(D_MEM, dtype=np.float32)
    ad = np.empty(D_MEM, dtype=np.float32)
    matvec_nt_nb(w_kr, h, kr)
    matvec_nt_nb(w_kw, h, kw)
    matvec_nt_nb(w_e, h, er)
    matvec_nt_nb(w_a, h, ad)
    for d in range(D_MEM):
        er[d] = np.float32(1.0 / (1.0 + math.exp(-float(er[d]))))
        ad[d] = np.float32(math.tanh(float(ad[d])))

    sc_val = np.empty(3, dtype=np.float32)
    matvec_nt_nb(w_sc, h, sc_val)
    beta_r = softplus_f32(float(sc_val[0])) + np.float32(1.0)
    beta_w = softplus_f32(float(sc_val[1])) + np.float32(1.0)
    g_w = np.float32(1.0 / (1.0 + math.exp(-float(sc_val[2]))))

    # Write addressing (content + shifted previous weight interpolation)
    ww_c = np.empty(M_SLOTS, dtype=np.float32)
    cosine_address(mem, kw, beta_w, ww_c)
    ww = np.empty(M_SLOTS, dtype=np.float32)
    one_m_g = np.float32(1.0) - g_w
    for m in range(M_SLOTS):
        prev_m = (m + M_SLOTS - 1) % M_SLOTS
        ww[m] = g_w * ww_c[m] + one_m_g * ww_prev[prev_m]
    for m in range(M_SLOTS):
        ww_prev[m] = ww[m]

    # Memory Erase + Add in-place
    for m in range(M_SLOTS):
        wm = ww[m]
        for d in range(D_MEM):
            mem[m, d] = mem[m, d] * (np.float32(1.0) - wm * er[d]) + wm * ad[d]

    # Read addressing + weighted read
    wr = np.empty(M_SLOTS, dtype=np.float32)
    cosine_address(mem, kr, beta_r, wr)
    for d in range(D_MEM):
        r_prev[d] = np.float32(0.0)
    for m in range(M_SLOTS):
        wm = wr[m]
        for d in range(D_MEM):
            r_prev[d] += wm * mem[m, d]

    comb = np.empty(D_MEM, dtype=np.float32)
    for d in range(D_MEM):
        comb[d] = h[d] + r_prev[d]
    matvec_nt_nb(w_out, comb, logits_out)


@njit(cache=True)
def ntm_batch_seq(x_b, mem_init, wc, bc, w_kr, w_kw, w_e, w_a, w_sc, w_out):
    b = x_b.shape[0]
    out = np.empty((b, N_CLS), dtype=np.float32)
    for i in range(b):
        mem = mem_init.copy()
        r_prev = np.zeros(D_MEM, dtype=np.float32)
        ww_prev = np.zeros(M_SLOTS, dtype=np.float32)
        ww_prev[0] = np.float32(1.0)
        for t in range(T_BATCH):
            ntm_step(x_b[i, t], mem, r_prev, ww_prev, wc, bc, w_kr, w_kw, w_e, w_a, w_sc, w_out, out[i])
    return out


@njit(cache=True, parallel=True)
def ntm_batch_par(x_b, mem_init, wc, bc, w_kr, w_kw, w_e, w_a, w_sc, w_out):
    b = x_b.shape[0]
    out = np.empty((b, N_CLS), dtype=np.float32)
    for i in prange(b):
        mem = mem_init.copy()
        r_prev = np.zeros(D_MEM, dtype=np.float32)
        ww_prev = np.zeros(M_SLOTS, dtype=np.float32)
        ww_prev[0] = np.float32(1.0)
        for t in range(T_BATCH):
            ntm_step(x_b[i, t], mem, r_prev, ww_prev, wc, bc, w_kr, w_kw, w_e, w_a, w_sc, w_out, out[i])
    return out


def warmup() -> None:
    C.warmup_common()
    xb = np.zeros((2, T_BATCH, D_MEM), dtype=np.float32)
    mi = np.full((M_SLOTS, D_MEM), 0.1, dtype=np.float32)
    wc = np.zeros((H_CTRL, D_MEM * 2), dtype=np.float32)
    bc = np.zeros(H_CTRL, dtype=np.float32)
    w = np.zeros((D_MEM, H_CTRL), dtype=np.float32)
    wsc = np.zeros((3, H_CTRL), dtype=np.float32)
    wo = np.zeros((N_CLS, D_MEM), dtype=np.float32)
    _ = ntm_batch_seq(xb, mi, wc, bc, w, w, w, w, wsc, wo)
    _ = ntm_batch_par(xb, mi, wc, bc, w, w, w, w, wsc, wo)


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    warmup()

    mem_init = C.init_uniform((M_SLOTS, D_MEM), 0.25, 0x2300)
    wc = C.init_uniform((H_CTRL, D_MEM * 2), 0.08, 0x2310)
    bc = np.zeros(H_CTRL, dtype=np.float32)
    w_kr = C.init_uniform((D_MEM, H_CTRL), 0.10, 0x2311)
    w_kw = C.init_uniform((D_MEM, H_CTRL), 0.10, 0x2312)
    w_e = C.init_uniform((D_MEM, H_CTRL), 0.10, 0x2313)
    w_a = C.init_uniform((D_MEM, H_CTRL), 0.10, 0x2314)
    w_sc = C.init_uniform((3, H_CTRL), 0.12, 0x2315)
    w_out = C.init_uniform((N_CLS, D_MEM), 0.12, 0x2316)

    x_b1 = C.init_normal((T_B1, D_MEM), 0.5, 0x2301)
    x_batch = C.init_normal((BATCH, T_BATCH, D_MEM), 0.5, 0x2302)

    mem_b1 = mem_init.copy()
    r_prev = np.zeros(D_MEM, dtype=np.float32)
    ww_prev = np.zeros(M_SLOTS, dtype=np.float32)
    ww_prev[0] = np.float32(1.0)
    log1 = np.empty(N_CLS, dtype=np.float32)

    t0 = time.perf_counter_ns()
    b1_lat_us: list[float] = []
    exact_vals: list[int] = []
    b1_norm_sum = 0.0
    for t in range(T_B1):
        ts = time.perf_counter_ns()
        ntm_step(x_b1[t], mem_b1, r_prev, ww_prev, wc, bc, w_kr, w_kw, w_e, w_a, w_sc, w_out, log1)
        b1_lat_us.append((time.perf_counter_ns() - ts) / 1_000.0)
        exact_vals.append(int(np.argmax(log1)))
        b1_norm_sum += C.l2_norm_f64(log1)

    tb = time.perf_counter_ns()
    batch_fn = ntm_batch_par if n_threads > 1 else ntm_batch_seq
    bout = batch_fn(x_batch, mem_init, wc, bc, w_kr, w_kw, w_e, w_a, w_sc, w_out)
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0
    for i in range(BATCH):
        exact_vals.append(int(np.argmax(bout[i])))

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    h_exact = f"{C.fnv1a_u64_ints(exact_vals):016x}"
    v0 = b1_norm_sum / T_B1
    v1 = C.l2_norm_f64(mem_b1)
    v2 = C.l2_norm_f64(bout)
    chk = C.format_validation(h_exact, v0, v1, v2)
    throughput = (T_B1 + BATCH * T_BATCH) / (elapsed_ms / 1000.0)
    C.print_result(
        "ex23_ntm_memory", n_threads, elapsed_ms, chk,
        b1_p50_us=C.percentile_us(b1_lat_us, 50.0),
        b1_p99_us=C.percentile_us(b1_lat_us, 99.0),
        batch_ms=batch_ms, train_ms=0.0, throughput=throughput, unit="mem-ops/s",
    )


if __name__ == "__main__":
    main()
