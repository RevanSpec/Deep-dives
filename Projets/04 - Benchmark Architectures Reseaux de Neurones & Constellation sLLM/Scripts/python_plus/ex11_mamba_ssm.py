"""
EX11 — Mamba (Selective State Space Model S6) (Python+ : NumPy / Numba).
4 couches Mamba (D=256, E=512, N=16, DT_RANK=32, Conv1D K=4, scan sélectif Δ,B,C).
Inférence streaming B=1 (64 pas état O(1)) + Batch scan séquentiel (2× B8×L64).
"""

from __future__ import annotations

import time
import numpy as np
from numba import njit, prange
import nn_common as C

N_LAYERS = 4
D = 256
E = 512
N_ST = 16
DT_RANK = 32
CONV_K = 4
VOCAB = 64
B1_TOKS = 64
BATCH_B = 8
BATCH_L = 64
BATCH_REPS = 2
EPS = np.float32(1e-5)


@njit(cache=True)
def rmsnorm_2d(x: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    b, d = x.shape
    out = np.empty_like(x)
    inv_d = np.float32(1.0 / d)
    for i in range(b):
        ss = np.float32(0.0)
        for j in range(d):
            v = x[i, j]
            ss += v * v
        r = np.float32(1.0 / np.sqrt(ss * inv_d + EPS))
        for j in range(d):
            out[i, j] = x[i, j] * r * gamma[j]
    return out


@njit(cache=True)
def mamba_conv_silu_step(x_br: np.ndarray, conv_buf: np.ndarray, w_conv: np.ndarray, b_conv: np.ndarray) -> np.ndarray:
    # x_br: [B, E], conv_buf: [B, E, CONV_K-1] (derniers 3 états)
    b, e = x_br.shape
    out = np.empty((b, e), dtype=np.float32)
    for bi in range(b):
        for ch in range(e):
            v0 = conv_buf[bi, ch, 0]
            v1 = conv_buf[bi, ch, 1]
            v2 = conv_buf[bi, ch, 2]
            v3 = x_br[bi, ch]
            conv_buf[bi, ch, 0] = v1
            conv_buf[bi, ch, 1] = v2
            conv_buf[bi, ch, 2] = v3
            acc = b_conv[ch] + w_conv[ch, 0] * v0 + w_conv[ch, 1] * v1 + w_conv[ch, 2] * v2 + w_conv[ch, 3] * v3
            out[bi, ch] = acc / (np.float32(1.0) + np.float32(np.exp(-acc)))
    return out


@njit(cache=True)
def mamba_ssm_step(
    x_conv: np.ndarray,
    z_gate: np.ndarray,
    dt_raw: np.ndarray,
    b_t: np.ndarray,
    c_t: np.ndarray,
    a_mat: np.ndarray,
    d_skip: np.ndarray,
    ssm_state: np.ndarray,
) -> np.ndarray:
    # x_conv, z_gate, dt_raw: [B, E]; b_t, c_t: [B, N_ST]; a_mat: [E, N_ST]; ssm_state: [B, E, N_ST]
    b, e = x_conv.shape
    n = b_t.shape[1]
    out = np.empty((b, e), dtype=np.float32)
    for bi in range(b):
        for ch in range(e):
            dt_v = dt_raw[bi, ch]
            if dt_v > np.float32(20.0):
                dt = dt_v
            elif dt_v < np.float32(-20.0):
                dt = np.float32(np.exp(dt_v))
            else:
                dt = np.float32(np.log(np.float32(1.0) + np.float32(np.exp(dt_v))))
            xc = x_conv[bi, ch]
            acc = d_skip[ch] * xc
            for k in range(n):
                da = np.float32(np.exp(dt * a_mat[ch, k]))
                sn = da * ssm_state[bi, ch, k] + dt * b_t[bi, k] * xc
                ssm_state[bi, ch, k] = sn
                acc += sn * c_t[bi, k]
            zv = z_gate[bi, ch]
            z_silu = zv / (np.float32(1.0) + np.float32(np.exp(-zv)))
            out[bi, ch] = acc * z_silu
    return out


@njit(cache=True, parallel=True)
def mamba_ssm_step_par(
    x_conv: np.ndarray,
    z_gate: np.ndarray,
    dt_raw: np.ndarray,
    b_t: np.ndarray,
    c_t: np.ndarray,
    a_mat: np.ndarray,
    d_skip: np.ndarray,
    ssm_state: np.ndarray,
) -> np.ndarray:
    b, e = x_conv.shape
    n = b_t.shape[1]
    out = np.empty((b, e), dtype=np.float32)
    for bi in prange(b):
        for ch in range(e):
            dt_v = dt_raw[bi, ch]
            if dt_v > np.float32(20.0):
                dt = dt_v
            elif dt_v < np.float32(-20.0):
                dt = np.float32(np.exp(dt_v))
            else:
                dt = np.float32(np.log(np.float32(1.0) + np.float32(np.exp(dt_v))))
            xc = x_conv[bi, ch]
            acc = d_skip[ch] * xc
            for k in range(n):
                da = np.float32(np.exp(dt * a_mat[ch, k]))
                sn = da * ssm_state[bi, ch, k] + dt * b_t[bi, k] * xc
                ssm_state[bi, ch, k] = sn
                acc += sn * c_t[bi, k]
            zv = z_gate[bi, ch]
            z_silu = zv / (np.float32(1.0) + np.float32(np.exp(-zv)))
            out[bi, ch] = acc * z_silu
    return out


class MambaLayer:
    def __init__(self, idx: int) -> None:
        base = 0x1210 + idx * 32
        self.gamma = np.ones(D, dtype=np.float32)
        self.w_in = C.init_uniform((2 * E, D), 0.08, base + 1)
        self.w_conv = C.init_uniform((E, CONV_K), 0.20, base + 2)
        self.b_conv = C.init_uniform((E,), 0.02, base + 3)
        self.w_xproj = C.init_uniform((DT_RANK + 2 * N_ST, E), 0.06, base + 4)
        self.w_dt = C.init_uniform((E, DT_RANK), 0.08, base + 5)
        self.b_dt = np.full(E, -2.0, dtype=np.float32)
        a_row = np.array([-0.25 * (k + 1) for k in range(N_ST)], dtype=np.float32)
        self.a_mat = np.broadcast_to(a_row[None, :], (E, N_ST)).copy()
        self.d_skip = np.ones(E, dtype=np.float32)
        self.w_out = C.init_uniform((D, E), 0.05, base + 6)

    def step(self, x: np.ndarray, state: dict[str, np.ndarray], n_threads: int) -> np.ndarray:
        u = rmsnorm_2d(x, self.gamma)
        xz = u @ self.w_in.T
        x_br = np.ascontiguousarray(xz[:, :E])
        z_gate = np.ascontiguousarray(xz[:, E:])
        x_conv = mamba_conv_silu_step(x_br, state["conv"], self.w_conv, self.b_conv)
        proj = x_conv @ self.w_xproj.T
        dt_low = proj[:, :DT_RANK]
        b_t = np.ascontiguousarray(proj[:, DT_RANK : DT_RANK + N_ST])
        c_t = np.ascontiguousarray(proj[:, DT_RANK + N_ST :])
        dt_raw = dt_low @ self.w_dt.T + self.b_dt
        if n_threads > 1 and x.shape[0] >= 4:
            y = mamba_ssm_step_par(x_conv, z_gate, dt_raw, b_t, c_t, self.a_mat, self.d_skip, state["ssm"])
        else:
            y = mamba_ssm_step(x_conv, z_gate, dt_raw, b_t, c_t, self.a_mat, self.d_skip, state["ssm"])
        return x + y @ self.w_out.T


class MambaModel:
    def __init__(self) -> None:
        self.emb = C.init_uniform((VOCAB, D), 0.5, 0x1201)
        self.layers = [MambaLayer(i) for i in range(N_LAYERS)]
        self.g_f = np.ones(D, dtype=np.float32)
        self.w_head = C.init_uniform((VOCAB, D), 0.12, 0x12F0)

    def init_states(self, b: int) -> list[dict[str, np.ndarray]]:
        return [
            {
                "conv": np.zeros((b, E, CONV_K - 1), dtype=np.float32),
                "ssm": np.zeros((b, E, N_ST), dtype=np.float32),
            }
            for _ in range(N_LAYERS)
        ]

    def step_tokens(self, x: np.ndarray, states: list[dict[str, np.ndarray]], n_threads: int) -> np.ndarray:
        h = x
        for lyr, st in zip(self.layers, states):
            h = lyr.step(h, st, n_threads)
        hf = rmsnorm_2d(h, self.g_f)
        return hf @ self.w_head.T


def warmup() -> None:
    C.warmup_common()
    x = np.ones((2, 4), dtype=np.float32)
    g = np.ones(4, dtype=np.float32)
    _ = rmsnorm_2d(x, g)
    cb = np.zeros((2, 4, 3), dtype=np.float32)
    wc = np.ones((4, 4), dtype=np.float32)
    _ = mamba_conv_silu_step(x, cb, wc, g)
    b_t = np.ones((2, 4), dtype=np.float32)
    a_m = np.full((4, 4), -0.5, dtype=np.float32)
    st = np.zeros((2, 4, 4), dtype=np.float32)
    _ = mamba_ssm_step(x, x, x, b_t, b_t, a_m, g, st)
    _ = mamba_ssm_step_par(x, x, x, b_t, b_t, a_m, g, st)


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    warmup()

    model = MambaModel()
    tok_batch = (C.fill_u64(BATCH_L * BATCH_B, np.uint64(0x1302)) % np.uint64(VOCAB)).reshape(BATCH_L, BATCH_B)

    t0 = time.perf_counter_ns()

    st_b1 = model.init_states(1)
    b1_lat_us: list[float] = []
    exact_vals: list[int] = []
    cur_tok = 5
    log1 = np.empty((1, VOCAB), dtype=np.float32)
    for _ in range(B1_TOKS):
        ts = time.perf_counter_ns()
        log1 = model.step_tokens(model.emb[cur_tok : cur_tok + 1], st_b1, n_threads)
        cur_tok = int(np.argmax(log1[0]))
        b1_lat_us.append((time.perf_counter_ns() - ts) / 1_000.0)
        exact_vals.append(cur_tok)
    ssm_norm = C.l2_norm_f64(st_b1[-1]["ssm"])
    log1_norm = C.l2_norm_f64(log1)

    tb = time.perf_counter_ns()
    logb = np.empty((BATCH_B, VOCAB), dtype=np.float32)
    for _ in range(BATCH_REPS):
        st_b = model.init_states(BATCH_B)
        for t in range(BATCH_L):
            logb = model.step_tokens(model.emb[tok_batch[t]], st_b, n_threads)
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0
    for i in range(BATCH_B):
        exact_vals.append(int(np.argmax(logb[i])))
    logb_norm = C.l2_norm_f64(logb)

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    h_exact = f"{C.fnv1a_u64_ints(exact_vals):016x}"
    chk = C.format_validation(h_exact, ssm_norm, log1_norm, logb_norm)
    throughput = (BATCH_B * BATCH_L * BATCH_REPS) / (batch_ms / 1000.0)
    C.print_result(
        "ex11_mamba_ssm", n_threads, elapsed_ms, chk,
        b1_p50_us=C.percentile_us(b1_lat_us, 50.0),
        b1_p99_us=C.percentile_us(b1_lat_us, 99.0),
        batch_ms=batch_ms, train_ms=0.0, throughput=throughput, unit="tok/s",
    )


if __name__ == "__main__":
    main()
