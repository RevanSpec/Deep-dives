"""
EX10 — RWKV (Linear Attention Time-Mix WKV + Channel-Mix — État O(1)) (Python+ : NumPy / Numba).
4 couches RWKV (D=256, FFN=512, Vocab=64).
Streaming autoregressif B=1 (64 tokens, état O(1)) + Batch séquences (4× B16×L32).
"""

from __future__ import annotations

import time
import numpy as np
from numba import njit
import nn_common as C

N_LAYERS = 4
D = 256
FFN = 512
VOCAB = 64
B1_TOKS = 64
BATCH_B = 16
BATCH_L = 32
BATCH_REPS = 4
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
def rwkv_wkv_step(
    r_raw: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    u_bonus: np.ndarray,
    w_decay: np.ndarray,
    num: np.ndarray,
    den: np.ndarray,
    max_p: np.ndarray,
) -> np.ndarray:
    b, d = k.shape
    out = np.empty((b, d), dtype=np.float32)
    for i in range(b):
        for j in range(d):
            rv = np.float32(1.0 / (1.0 + np.exp(-r_raw[i, j])))
            kv = k[i, j]
            vv = v[i, j]
            mp = max_p[i, j]
            ww = u_bonus[j] + kv
            p = mp if mp > ww else ww
            e1 = np.float32(np.exp(mp - p))
            e2 = np.float32(np.exp(ww - p))
            wkv = (e1 * num[i, j] + e2 * vv) / (e1 * den[i, j] + e2 + np.float32(1e-6))
            out[i, j] = rv * wkv

            ww2 = mp - w_decay[j]
            q = ww2 if ww2 > kv else kv
            e1 = np.float32(np.exp(ww2 - q))
            e2 = np.float32(np.exp(kv - q))
            num[i, j] = e1 * num[i, j] + e2 * vv
            den[i, j] = e1 * den[i, j] + e2
            max_p[i, j] = q
    return out


@njit(cache=True)
def sq_relu(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    xf, of = x.ravel(), out.ravel()
    for i in range(xf.size):
        v = xf[i]
        of[i] = v * v if v > np.float32(0.0) else np.float32(0.0)
    return out


@njit(cache=True)
def sigmoid_mul(r_raw: np.ndarray, y: np.ndarray) -> np.ndarray:
    out = np.empty_like(y)
    rf, yf, of = r_raw.ravel(), y.ravel(), out.ravel()
    for i in range(rf.size):
        of[i] = np.float32(1.0 / (1.0 + np.exp(-rf[i]))) * yf[i]
    return out


class RWKVLayer:
    def __init__(self, idx: int) -> None:
        base = 0x1010 + idx * 32
        self.g1 = np.ones(D, dtype=np.float32)
        self.mu_r = np.full(D, 0.5, dtype=np.float32)
        self.mu_k = np.full(D, 0.6, dtype=np.float32)
        self.mu_v = np.full(D, 0.4, dtype=np.float32)
        self.u_bonus = C.init_uniform((D,), 0.2, base + 1)
        self.w_decay = (np.abs(C.init_uniform((D,), 0.4, base + 2)) + np.float32(0.15)).astype(np.float32)
        self.w_r = C.init_uniform((D, D), 0.08, base + 3)
        self.w_k = C.init_uniform((D, D), 0.08, base + 4)
        self.w_v = C.init_uniform((D, D), 0.08, base + 5)
        self.w_o = C.init_uniform((D, D), 0.06, base + 6)

        self.g2 = np.ones(D, dtype=np.float32)
        self.mu_rc = np.full(D, 0.5, dtype=np.float32)
        self.mu_kc = np.full(D, 0.5, dtype=np.float32)
        self.w_rc = C.init_uniform((D, D), 0.08, base + 7)
        self.w_kc = C.init_uniform((FFN, D), 0.08, base + 8)
        self.w_vc = C.init_uniform((D, FFN), 0.06, base + 9)

    def step(self, x: np.ndarray, state: dict[str, np.ndarray]) -> np.ndarray:
        xn = rmsnorm_2d(x, self.g1)
        px = state["prev_tm"]
        xr = xn * self.mu_r + px * (np.float32(1.0) - self.mu_r)
        xk = xn * self.mu_k + px * (np.float32(1.0) - self.mu_k)
        xv = xn * self.mu_v + px * (np.float32(1.0) - self.mu_v)
        state["prev_tm"][:] = xn

        r_raw = xr @ self.w_r.T
        k = xk @ self.w_k.T
        v = xv @ self.w_v.T
        rwkv = rwkv_wkv_step(r_raw, k, v, self.u_bonus, self.w_decay, state["num"], state["den"], state["max_p"])
        x = x + rwkv @ self.w_o.T

        xn2 = rmsnorm_2d(x, self.g2)
        pxc = state["prev_cm"]
        xrc = xn2 * self.mu_rc + pxc * (np.float32(1.0) - self.mu_rc)
        xkc = xn2 * self.mu_kc + pxc * (np.float32(1.0) - self.mu_kc)
        state["prev_cm"][:] = xn2

        rc_raw = xrc @ self.w_rc.T
        kc = sq_relu(xkc @ self.w_kc.T)
        vc = kc @ self.w_vc.T
        return x + sigmoid_mul(rc_raw, vc)


class RWKVModel:
    def __init__(self) -> None:
        self.emb = C.init_uniform((VOCAB, D), 0.5, 0x1001)
        self.layers = [RWKVLayer(i) for i in range(N_LAYERS)]
        self.g_f = np.ones(D, dtype=np.float32)
        self.w_head = C.init_uniform((VOCAB, D), 0.12, 0x10F0)

    def init_states(self, b: int) -> list[dict[str, np.ndarray]]:
        return [
            {
                "prev_tm": np.zeros((b, D), dtype=np.float32),
                "num": np.zeros((b, D), dtype=np.float32),
                "den": np.zeros((b, D), dtype=np.float32),
                "max_p": np.full((b, D), -1e30, dtype=np.float32),
                "prev_cm": np.zeros((b, D), dtype=np.float32),
            }
            for _ in range(N_LAYERS)
        ]

    def step_tokens(self, x: np.ndarray, states: list[dict[str, np.ndarray]]) -> np.ndarray:
        h = x
        for lyr, st in zip(self.layers, states):
            h = lyr.step(h, st)
        hf = rmsnorm_2d(h, self.g_f)
        return hf @ self.w_head.T


def warmup() -> None:
    C.warmup_common()
    x = np.ones((2, 4), dtype=np.float32)
    g = np.ones(4, dtype=np.float32)
    _ = rmsnorm_2d(x, g)
    _ = rwkv_wkv_step(x, x, x, g, g, np.zeros_like(x), np.zeros_like(x), np.full_like(x, -1e30))
    _ = sq_relu(x)
    _ = sigmoid_mul(x, x)


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    warmup()

    model = RWKVModel()
    tok_batch = (C.fill_u64(BATCH_L * BATCH_B, np.uint64(0x1102)) % np.uint64(VOCAB)).reshape(BATCH_L, BATCH_B)

    t0 = time.perf_counter_ns()

    # Phase 1 : Autoregressive B=1 streaming (64 tokens, état O(1))
    st_b1 = model.init_states(1)
    b1_lat_us: list[float] = []
    exact_vals: list[int] = []
    cur_tok = 3
    logits_last = np.empty((1, VOCAB), dtype=np.float32)
    for _ in range(B1_TOKS):
        ts = time.perf_counter_ns()
        x = model.emb[cur_tok : cur_tok + 1]
        logits_last = model.step_tokens(x, st_b1)
        cur_tok = int(np.argmax(logits_last[0]))
        b1_lat_us.append((time.perf_counter_ns() - ts) / 1_000.0)
        exact_vals.append(cur_tok)

    state_norm = C.l2_norm_f64(st_b1[-1]["num"])
    log1_norm = C.l2_norm_f64(logits_last)

    # Phase 2 : Batch sequence inference
    tb = time.perf_counter_ns()
    logb = np.empty((BATCH_B, VOCAB), dtype=np.float32)
    for _ in range(BATCH_REPS):
        st_b = model.init_states(BATCH_B)
        for t in range(BATCH_L):
            xt = model.emb[tok_batch[t]]
            logb = model.step_tokens(xt, st_b)
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0
    for i in range(BATCH_B):
        exact_vals.append(int(np.argmax(logb[i])))
    logb_norm = C.l2_norm_f64(logb)

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    h_exact = f"{C.fnv1a_u64_ints(exact_vals):016x}"
    chk = C.format_validation(h_exact, state_norm, log1_norm, logb_norm)
    throughput = (BATCH_B * BATCH_L * BATCH_REPS) / (batch_ms / 1000.0)
    C.print_result(
        "ex10_rwkv", n_threads, elapsed_ms, chk,
        b1_p50_us=C.percentile_us(b1_lat_us, 50.0),
        b1_p99_us=C.percentile_us(b1_lat_us, 99.0),
        batch_ms=batch_ms, train_ms=0.0, throughput=throughput, unit="tok/s",
    )


if __name__ == "__main__":
    main()
