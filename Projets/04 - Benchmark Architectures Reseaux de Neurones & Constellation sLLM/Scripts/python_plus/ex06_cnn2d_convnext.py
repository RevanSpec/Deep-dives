"""
EX06 — CNN 2D Moderne (Depthwise-Separable / ConvNeXt-MobileNet) (Python+ : NumPy / Numba).
32×32×3 -> Stem 3×3 s2 (32, 16×16) -> 2× DW-Sep(32) -> Down 3×3 s2 (64, 8×8) -> 2× DW-Sep(64) -> GAP -> 16 classes.
Inférence B=1 (32 images) + Batch (4×B16) + Backprop complète + AdamW (4 steps B=8).
"""

from __future__ import annotations

import time
import numpy as np
from numba import njit, prange
import nn_common as C

IMG_H, IMG_W = 32, 32
C0, C1, C2 = 3, 32, 64
N_CLS = 16
B1_N = 32
BATCH_B = 16
BATCH_REPS = 4
TRAIN_B = 8
TRAIN_STEPS = 4


@njit(cache=True)
def conv2d_3x3_s2_fwd(x: np.ndarray, w: np.ndarray, bias: np.ndarray) -> np.ndarray:
    b, cin, h, ww = x.shape
    cout = w.shape[0]
    oh, ow = h // 2, ww // 2
    out = np.empty((b, cout, oh, ow), dtype=np.float32)
    for bi in range(b):
        for co in range(cout):
            bv = bias[co]
            for oy in range(oh):
                iy0 = oy * 2 - 1
                for ox in range(ow):
                    ix0 = ox * 2 - 1
                    acc = bv
                    for ci in range(cin):
                        for ky in range(3):
                            iy = iy0 + ky
                            if 0 <= iy < h:
                                for kx in range(3):
                                    ix = ix0 + kx
                                    if 0 <= ix < ww:
                                        acc += w[co, ci, ky, kx] * x[bi, ci, iy, ix]
                    out[bi, co, oy, ox] = acc
    return out


@njit(cache=True, parallel=True)
def conv2d_3x3_s2_fwd_par(x: np.ndarray, w: np.ndarray, bias: np.ndarray) -> np.ndarray:
    b, cin, h, ww = x.shape
    cout = w.shape[0]
    oh, ow = h // 2, ww // 2
    out = np.empty((b, cout, oh, ow), dtype=np.float32)
    for bi in prange(b):
        for co in range(cout):
            bv = bias[co]
            for oy in range(oh):
                iy0 = oy * 2 - 1
                for ox in range(ow):
                    ix0 = ox * 2 - 1
                    acc = bv
                    for ci in range(cin):
                        for ky in range(3):
                            iy = iy0 + ky
                            if 0 <= iy < h:
                                for kx in range(3):
                                    ix = ix0 + kx
                                    if 0 <= ix < ww:
                                        acc += w[co, ci, ky, kx] * x[bi, ci, iy, ix]
                    out[bi, co, oy, ox] = acc
    return out


@njit(cache=True)
def conv2d_3x3_s2_bwd(dy: np.ndarray, x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b, cin, h, ww = x.shape
    _, cout, oh, ow = dy.shape
    dx = np.zeros_like(x)
    dw = np.zeros_like(w)
    db = np.zeros(cout, dtype=np.float32)
    for bi in range(b):
        for co in range(cout):
            sb = np.float32(0.0)
            for oy in range(oh):
                iy0 = oy * 2 - 1
                for ox in range(ow):
                    dval = dy[bi, co, oy, ox]
                    sb += dval
                    ix0 = ox * 2 - 1
                    for ci in range(cin):
                        for ky in range(3):
                            iy = iy0 + ky
                            if 0 <= iy < h:
                                for kx in range(3):
                                    ix = ix0 + kx
                                    if 0 <= ix < ww:
                                        dw[co, ci, ky, kx] += dval * x[bi, ci, iy, ix]
                                        dx[bi, ci, iy, ix] += dval * w[co, ci, ky, kx]
            db[co] += sb
    return dx, dw, db


@njit(cache=True)
def dwconv3x3_fwd(x: np.ndarray, w: np.ndarray, bias: np.ndarray) -> np.ndarray:
    b, ch, h, ww = x.shape
    out = np.empty_like(x)
    for bi in range(b):
        for c in range(ch):
            bv = bias[c]
            for y in range(h):
                for ox in range(ww):
                    acc = bv
                    for ky in range(3):
                        iy = y + ky - 1
                        if 0 <= iy < h:
                            for kx in range(3):
                                ix = ox + kx - 1
                                if 0 <= ix < ww:
                                    acc += w[c, ky, kx] * x[bi, c, iy, ix]
                    out[bi, c, y, ox] = acc
    return out


@njit(cache=True, parallel=True)
def dwconv3x3_fwd_par(x: np.ndarray, w: np.ndarray, bias: np.ndarray) -> np.ndarray:
    b, ch, h, ww = x.shape
    out = np.empty_like(x)
    for bi in prange(b):
        for c in range(ch):
            bv = bias[c]
            for y in range(h):
                for ox in range(ww):
                    acc = bv
                    for ky in range(3):
                        iy = y + ky - 1
                        if 0 <= iy < h:
                            for kx in range(3):
                                ix = ox + kx - 1
                                if 0 <= ix < ww:
                                    acc += w[c, ky, kx] * x[bi, c, iy, ix]
                    out[bi, c, y, ox] = acc
    return out


@njit(cache=True)
def dwconv3x3_bwd(dy: np.ndarray, x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b, ch, h, ww = x.shape
    dx = np.zeros_like(x)
    dw = np.zeros_like(w)
    db = np.zeros(ch, dtype=np.float32)
    for bi in range(b):
        for c in range(ch):
            sb = np.float32(0.0)
            for y in range(h):
                for ox in range(ww):
                    dval = dy[bi, c, y, ox]
                    sb += dval
                    for ky in range(3):
                        iy = y + ky - 1
                        if 0 <= iy < h:
                            for kx in range(3):
                                ix = ox + kx - 1
                                if 0 <= ix < ww:
                                    dw[c, ky, kx] += dval * x[bi, c, iy, ix]
                                    dx[bi, c, iy, ix] += dval * w[c, ky, kx]
            db[c] += sb
    return dx, dw, db


@njit(cache=True)
def gelu_fwd(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    xf, of = x.ravel(), out.ravel()
    k0 = np.float32(0.7978845608)
    k1 = np.float32(0.044715)
    for i in range(xf.size):
        v = xf[i]
        c = k0 * (v + k1 * v * v * v)
        of[i] = np.float32(0.5) * v * (np.float32(1.0) + np.float32(np.tanh(c)))
    return out


@njit(cache=True)
def gelu_bwd(dy: np.ndarray, x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    df, xf, of = dy.ravel(), x.ravel(), out.ravel()
    k0 = np.float32(0.7978845608)
    k1 = np.float32(0.044715)
    for i in range(xf.size):
        v = xf[i]
        c = k0 * (v + k1 * v * v * v)
        th = np.float32(np.tanh(c))
        sech2 = np.float32(1.0) - th * th
        dc = k0 * (np.float32(1.0) + np.float32(3.0) * k1 * v * v)
        of[i] = df[i] * (np.float32(0.5) * (np.float32(1.0) + th) + np.float32(0.5) * v * sech2 * dc)
    return out


@njit(cache=True)
def ce_fwd_bwd(logits: np.ndarray, targets: np.ndarray) -> tuple[float, np.ndarray]:
    b, c = logits.shape
    dl = np.empty_like(logits)
    loss = 0.0
    inv_b = np.float32(1.0 / b)
    for i in range(b):
        mx = logits[i, 0]
        for j in range(1, c):
            if logits[i, j] > mx:
                mx = logits[i, j]
        s = np.float32(0.0)
        for j in range(c):
            e = np.float32(np.exp(logits[i, j] - mx))
            dl[i, j] = e
            s += e
        inv_s = np.float32(1.0 / s)
        t = targets[i]
        for j in range(c):
            p = dl[i, j] * inv_s
            if j == t:
                loss -= float(np.log(max(float(p), 1e-12)))
                dl[i, j] = (p - np.float32(1.0)) * inv_b
            else:
                dl[i, j] = p * inv_b
    return loss / b, dl


@njit(cache=True)
def adamw_inplace(w: np.ndarray, g: np.ndarray, m: np.ndarray, v: np.ndarray, lr: np.float32, wd: np.float32, step: int) -> None:
    b1, b2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-8)
    bc1 = np.float32(1.0 - (0.9 ** step))
    bc2 = np.float32(1.0 - (0.999 ** step))
    step_lr = lr / bc1
    inv_sqrt_bc2 = np.float32(1.0 / np.sqrt(bc2))
    decay = np.float32(1.0) - lr * wd
    wf, gf, mf, vf = w.ravel(), g.ravel(), m.ravel(), v.ravel()
    for i in range(wf.size):
        gi = gf[i]
        mi = b1 * mf[i] + (np.float32(1.0) - b1) * gi
        vi = b2 * vf[i] + (np.float32(1.0) - b2) * gi * gi
        mf[i] = mi
        vf[i] = vi
        wf[i] = wf[i] * decay - step_lr * mi / (np.float32(np.sqrt(vi)) * inv_sqrt_bc2 + eps)


def pw1x1_fwd(x: np.ndarray, w: np.ndarray, bias: np.ndarray) -> np.ndarray:
    b, cin, h, ww = x.shape
    cout = w.shape[0]
    x2 = x.transpose(0, 2, 3, 1).reshape(b * h * ww, cin)
    y2 = x2 @ w.T + bias
    return np.ascontiguousarray(y2.reshape(b, h, ww, cout).transpose(0, 3, 1, 2), dtype=np.float32)


def pw1x1_bwd(dy: np.ndarray, x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b, cin, h, ww = x.shape
    cout = w.shape[0]
    dy2 = dy.transpose(0, 2, 3, 1).reshape(b * h * ww, cout)
    x2 = x.transpose(0, 2, 3, 1).reshape(b * h * ww, cin)
    dw = dy2.T @ x2
    db = dy2.sum(axis=0)
    dx2 = dy2 @ w
    dx = np.ascontiguousarray(dx2.reshape(b, h, ww, cin).transpose(0, 3, 1, 2), dtype=np.float32)
    return dx, dw, db


class DWBlock:
    def __init__(self, ch: int, seed: int) -> None:
        self.ch = ch
        self.dw_w = C.init_uniform((ch, 3, 3), 0.18, seed + 1)
        self.dw_b = C.init_uniform((ch,), 0.01, seed + 2)
        self.pw1_w = C.init_uniform((ch * 2, ch), float(0.14 / np.sqrt(ch / 32.0)), seed + 3)
        self.pw1_b = C.init_uniform((ch * 2,), 0.01, seed + 4)
        self.pw2_w = C.init_uniform((ch, ch * 2), float(0.10 / np.sqrt(ch / 32.0)), seed + 5)
        self.pw2_b = C.init_uniform((ch,), 0.01, seed + 6)

    def params(self) -> list[np.ndarray]:
        return [self.dw_w, self.dw_b, self.pw1_w, self.pw1_b, self.pw2_w, self.pw2_b]

    def forward(self, x: np.ndarray, use_par: bool):
        dw = dwconv3x3_fwd_par(x, self.dw_w, self.dw_b) if use_par else dwconv3x3_fwd(x, self.dw_w, self.dw_b)
        p1 = pw1x1_fwd(dw, self.pw1_w, self.pw1_b)
        a1 = gelu_fwd(p1)
        p2 = pw1x1_fwd(a1, self.pw2_w, self.pw2_b)
        out = x + np.float32(0.5) * p2
        return out, (x, dw, p1, a1)

    def backward(self, dy: np.ndarray, cache):
        x, dw, p1, a1 = cache
        dp2 = np.float32(0.5) * dy
        da1, dpw2_w, dpw2_b = pw1x1_bwd(dp2, a1, self.pw2_w)
        dp1 = gelu_bwd(da1, p1)
        ddw, dpw1_w, dpw1_b = pw1x1_bwd(dp1, dw, self.pw1_w)
        dx_br, ddw_w, ddw_b = dwconv3x3_bwd(ddw, x, self.dw_w)
        return dy + dx_br, [ddw_w, ddw_b, dpw1_w, dpw1_b, dpw2_w, dpw2_b]


class ModernCNN2D:
    def __init__(self) -> None:
        self.stem_w = C.init_uniform((C1, C0, 3, 3), 0.20, 0x801)
        self.stem_b = C.init_uniform((C1,), 0.02, 0x802)
        self.st1 = [DWBlock(C1, 0x810), DWBlock(C1, 0x820)]
        self.down_w = C.init_uniform((C2, C1, 3, 3), 0.08, 0x830)
        self.down_b = C.init_uniform((C2,), 0.02, 0x831)
        self.st2 = [DWBlock(C2, 0x840), DWBlock(C2, 0x850)]
        self.w_cls = C.init_uniform((N_CLS, C2), 0.12, 0x8F0)
        self.b_cls = C.init_uniform((N_CLS,), 0.02, 0x8F1)

    def params(self) -> list[np.ndarray]:
        ps = [self.stem_w, self.stem_b]
        for blk in self.st1:
            ps.extend(blk.params())
        ps.extend([self.down_w, self.down_b])
        for blk in self.st2:
            ps.extend(blk.params())
        ps.extend([self.w_cls, self.b_cls])
        return ps

    def forward_infer(self, x: np.ndarray, n_threads: int) -> np.ndarray:
        use_par = n_threads > 1 and x.shape[0] >= 4
        h = conv2d_3x3_s2_fwd_par(x, self.stem_w, self.stem_b) if use_par else conv2d_3x3_s2_fwd(x, self.stem_w, self.stem_b)
        h = gelu_fwd(h)
        for blk in self.st1:
            h, _ = blk.forward(h, use_par)
        h = conv2d_3x3_s2_fwd_par(h, self.down_w, self.down_b) if use_par else conv2d_3x3_s2_fwd(h, self.down_w, self.down_b)
        h = gelu_fwd(h)
        for blk in self.st2:
            h, _ = blk.forward(h, use_par)
        pooled = h.mean(axis=(2, 3))
        return pooled @ self.w_cls.T + self.b_cls

    def train_step(self, x: np.ndarray, targets: np.ndarray, m_buf, v_buf, step: int, n_threads: int) -> float:
        use_par = n_threads > 1 and x.shape[0] >= 4
        s0 = conv2d_3x3_s2_fwd_par(x, self.stem_w, self.stem_b) if use_par else conv2d_3x3_s2_fwd(x, self.stem_w, self.stem_b)
        h = gelu_fwd(s0)
        c1 = []
        for blk in self.st1:
            h, cc = blk.forward(h, use_par)
            c1.append(cc)
        h_before_down = h
        d0 = conv2d_3x3_s2_fwd_par(h_before_down, self.down_w, self.down_b) if use_par else conv2d_3x3_s2_fwd(h_before_down, self.down_w, self.down_b)
        h = gelu_fwd(d0)
        c2 = []
        for blk in self.st2:
            h, cc = blk.forward(h, use_par)
            c2.append(cc)
        pooled = h.mean(axis=(2, 3))
        logits = pooled @ self.w_cls.T + self.b_cls
        loss, dlogits = ce_fwd_bwd(logits, targets)

        dw_cls = dlogits.T @ pooled
        db_cls = dlogits.sum(axis=0)
        dpooled = dlogits @ self.w_cls
        b, ch, hh, ww = h.shape
        dh = np.broadcast_to((dpooled * np.float32(1.0 / (hh * ww)))[:, :, None, None], (b, ch, hh, ww)).copy()

        g_st2 = []
        for idx in range(len(self.st2) - 1, -1, -1):
            dh, gs = self.st2[idx].backward(dh, c2[idx])
            g_st2.append(gs)
        g_st2.reverse()

        dd0 = gelu_bwd(dh, d0)
        dh, ddown_w, ddown_b = conv2d_3x3_s2_bwd(dd0, h_before_down, self.down_w)

        g_st1 = []
        for idx in range(len(self.st1) - 1, -1, -1):
            dh, gs = self.st1[idx].backward(dh, c1[idx])
            g_st1.append(gs)
        g_st1.reverse()

        ds0 = gelu_bwd(dh, s0)
        _, dstem_w, dstem_b = conv2d_3x3_s2_bwd(ds0, x, self.stem_w)

        grads = [dstem_w, dstem_b]
        for gs in g_st1:
            grads.extend(gs)
        grads.extend([ddown_w, ddown_b])
        for gs in g_st2:
            grads.extend(gs)
        grads.extend([dw_cls, db_cls])

        lr, wd = np.float32(2e-3), np.float32(1e-3)
        for p, g_arr, mb, vb in zip(self.params(), grads, m_buf, v_buf):
            adamw_inplace(p, g_arr, mb, vb, lr, wd, step)
        return loss


def warmup() -> None:
    C.warmup_common()
    x = np.ones((2, 4, 8, 8), dtype=np.float32)
    w = np.ones((4, 4, 3, 3), dtype=np.float32)
    b = np.zeros(4, dtype=np.float32)
    y = conv2d_3x3_s2_fwd(x, w, b)
    _ = conv2d_3x3_s2_fwd_par(x, w, b)
    _ = conv2d_3x3_s2_bwd(y, x, w)
    dw = np.ones((4, 3, 3), dtype=np.float32)
    yd = dwconv3x3_fwd(x, dw, b)
    _ = dwconv3x3_fwd_par(x, dw, b)
    _ = dwconv3x3_bwd(yd, x, dw)
    g = gelu_fwd(y)
    _ = gelu_bwd(g, y)
    _ = ce_fwd_bwd(np.ones((2, 4), dtype=np.float32), np.array([0, 1], dtype=np.int64))
    adamw_inplace(b, b, np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float32), np.float32(1e-3), np.float32(1e-3), 1)


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    warmup()

    model = ModernCNN2D()
    x_b1 = C.init_uniform((B1_N, C0, IMG_H, IMG_W), 1.0, 0x901)
    x_batch = C.init_uniform((BATCH_B, C0, IMG_H, IMG_W), 1.0, 0x902)
    x_train = C.init_uniform((TRAIN_B, C0, IMG_H, IMG_W), 1.0, 0x903)
    y_train = np.array([(i * 3 + 2) % N_CLS for i in range(TRAIN_B)], dtype=np.int64)
    m_buf = [np.zeros_like(p) for p in model.params()]
    v_buf = [np.zeros_like(p) for p in model.params()]

    t0 = time.perf_counter_ns()

    b1_lat_us: list[float] = []
    exact_vals: list[int] = []
    for i in range(B1_N):
        ts = time.perf_counter_ns()
        log1 = model.forward_infer(x_b1[i : i + 1], n_threads)
        b1_lat_us.append((time.perf_counter_ns() - ts) / 1_000.0)
        exact_vals.append(int(np.argmax(log1[0])))

    tb = time.perf_counter_ns()
    logb = np.empty((BATCH_B, N_CLS), dtype=np.float32)
    for _ in range(BATCH_REPS):
        logb = model.forward_infer(x_batch, n_threads)
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0
    for i in range(BATCH_B):
        exact_vals.append(int(np.argmax(logb[i])))
    batch_norm = C.l2_norm_f64(logb)

    tt = time.perf_counter_ns()
    loss_init = 0.0
    loss_final = 0.0
    for step in range(1, TRAIN_STEPS + 1):
        loss = model.train_step(x_train, y_train, m_buf, v_buf, step, n_threads)
        if step == 1:
            loss_init = loss
        loss_final = loss
    train_ms = (time.perf_counter_ns() - tt) / 1_000_000.0

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    h_exact = f"{C.fnv1a_u64_ints(exact_vals):016x}"
    chk = C.format_validation(h_exact, loss_init, loss_final, batch_norm)
    throughput = (BATCH_B * BATCH_REPS) / (batch_ms / 1000.0)
    C.print_result(
        "ex06_cnn2d_convnext",
        n_threads,
        elapsed_ms,
        chk,
        b1_p50_us=C.percentile_us(b1_lat_us, 50.0),
        b1_p99_us=C.percentile_us(b1_lat_us, 99.0),
        batch_ms=batch_ms,
        train_ms=train_ms,
        throughput=throughput,
        unit="images/s",
    )


if __name__ == "__main__":
    main()
