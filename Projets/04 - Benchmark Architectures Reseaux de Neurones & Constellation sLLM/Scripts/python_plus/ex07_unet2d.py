"""
EX07 — U-Net 2D (Encodeur-Décodeur + Skip Connections + Bilinear Upsampling) (Python+ : NumPy / Numba).
32×32×3 -> Enc1(16) -> Pool(16×16) -> Enc2(32) -> Pool(8×8) -> Bottleneck(64) -> Up+Skip2(96->32) -> Up+Skip1(48->16) -> 1×1(4).
Inférence B=1 (16 images) + Batch (4×B8).
"""

from __future__ import annotations

import time
import numpy as np
from numba import njit, prange
import nn_common as C

IMG_H, IMG_W = 32, 32
C_IN = 3
C_OUT = 4
B1_N = 16
BATCH_B = 8
BATCH_REPS = 4


@njit(cache=True)
def conv3x3_relu_fwd(x: np.ndarray, w: np.ndarray, bias: np.ndarray) -> np.ndarray:
    b, cin, h, ww = x.shape
    cout = w.shape[0]
    out = np.empty((b, cout, h, ww), dtype=np.float32)
    for bi in range(b):
        for co in range(cout):
            bv = bias[co]
            for y in range(h):
                for ox in range(ww):
                    acc = bv
                    for ci in range(cin):
                        for ky in range(3):
                            iy = y + ky - 1
                            if 0 <= iy < h:
                                for kx in range(3):
                                    ix = ox + kx - 1
                                    if 0 <= ix < ww:
                                        acc += w[co, ci, ky, kx] * x[bi, ci, iy, ix]
                    out[bi, co, y, ox] = acc if acc > np.float32(0.0) else np.float32(0.0)
    return out


@njit(cache=True, parallel=True)
def conv3x3_relu_fwd_par(x: np.ndarray, w: np.ndarray, bias: np.ndarray) -> np.ndarray:
    b, cin, h, ww = x.shape
    cout = w.shape[0]
    out = np.empty((b, cout, h, ww), dtype=np.float32)
    for bi in prange(b):
        for co in range(cout):
            bv = bias[co]
            for y in range(h):
                for ox in range(ww):
                    acc = bv
                    for ci in range(cin):
                        for ky in range(3):
                            iy = y + ky - 1
                            if 0 <= iy < h:
                                for kx in range(3):
                                    ix = ox + kx - 1
                                    if 0 <= ix < ww:
                                        acc += w[co, ci, ky, kx] * x[bi, ci, iy, ix]
                    out[bi, co, y, ox] = acc if acc > np.float32(0.0) else np.float32(0.0)
    return out


@njit(cache=True)
def maxpool2x2(x: np.ndarray) -> np.ndarray:
    b, ch, h, ww = x.shape
    oh, ow = h // 2, ww // 2
    out = np.empty((b, ch, oh, ow), dtype=np.float32)
    for bi in range(b):
        for c in range(ch):
            for oy in range(oh):
                y0 = oy * 2
                for ox in range(ow):
                    x0 = ox * 2
                    m = x[bi, c, y0, x0]
                    v = x[bi, c, y0, x0 + 1]
                    if v > m:
                        m = v
                    v = x[bi, c, y0 + 1, x0]
                    if v > m:
                        m = v
                    v = x[bi, c, y0 + 1, x0 + 1]
                    if v > m:
                        m = v
                    out[bi, c, oy, ox] = m
    return out


@njit(cache=True)
def upsample2x_concat(x: np.ndarray, skip: np.ndarray) -> np.ndarray:
    # Bilinear 2x align_corners=False (ou half-pixel) + concat avec skip le long des canaux
    b, cx, h, ww = x.shape
    cs = skip.shape[1]
    oh, ow = h * 2, ww * 2
    out = np.empty((b, cx + cs, oh, ow), dtype=np.float32)
    for bi in range(b):
        for c in range(cx):
            for oy in range(oh):
                sy = (np.float32(oy) + np.float32(0.5)) * np.float32(0.5) - np.float32(0.5)
                y0 = int(np.floor(sy))
                wy = sy - np.float32(y0)
                if y0 < 0:
                    y0 = 0
                    wy = np.float32(0.0)
                y1 = y0 + 1 if y0 + 1 < h else h - 1
                for ox in range(ow):
                    sx = (np.float32(ox) + np.float32(0.5)) * np.float32(0.5) - np.float32(0.5)
                    x0 = int(np.floor(sx))
                    wx = sx - np.float32(x0)
                    if x0 < 0:
                        x0 = 0
                        wx = np.float32(0.0)
                    x1 = x0 + 1 if x0 + 1 < ww else ww - 1
                    v00 = x[bi, c, y0, x0]
                    v01 = x[bi, c, y0, x1]
                    v10 = x[bi, c, y1, x0]
                    v11 = x[bi, c, y1, x1]
                    top = v00 + wx * (v01 - v00)
                    bot = v10 + wx * (v11 - v10)
                    out[bi, c, oy, ox] = top + wy * (bot - top)
        for c in range(cs):
            for oy in range(oh):
                for ox in range(ow):
                    out[bi, cx + c, oy, ox] = skip[bi, c, oy, ox]
    return out


class UNet2D:
    def __init__(self) -> None:
        self.e1_w1 = C.init_uniform((16, 3, 3, 3), 0.25, 0xA01)
        self.e1_b1 = C.init_uniform((16,), 0.02, 0xA02)
        self.e1_w2 = C.init_uniform((16, 16, 3, 3), 0.12, 0xA03)
        self.e1_b2 = C.init_uniform((16,), 0.02, 0xA04)

        self.e2_w1 = C.init_uniform((32, 16, 3, 3), 0.12, 0xA11)
        self.e2_b1 = C.init_uniform((32,), 0.02, 0xA12)
        self.e2_w2 = C.init_uniform((32, 32, 3, 3), 0.09, 0xA13)
        self.e2_b2 = C.init_uniform((32,), 0.02, 0xA14)

        self.bn_w1 = C.init_uniform((64, 32, 3, 3), 0.09, 0xA21)
        self.bn_b1 = C.init_uniform((64,), 0.02, 0xA22)
        self.bn_w2 = C.init_uniform((64, 64, 3, 3), 0.07, 0xA23)
        self.bn_b2 = C.init_uniform((64,), 0.02, 0xA24)

        self.d2_w1 = C.init_uniform((32, 96, 3, 3), 0.06, 0xA31)
        self.d2_b1 = C.init_uniform((32,), 0.02, 0xA32)
        self.d2_w2 = C.init_uniform((32, 32, 3, 3), 0.09, 0xA33)
        self.d2_b2 = C.init_uniform((32,), 0.02, 0xA34)

        self.d1_w1 = C.init_uniform((16, 48, 3, 3), 0.08, 0xA41)
        self.d1_b1 = C.init_uniform((16,), 0.02, 0xA42)
        self.d1_w2 = C.init_uniform((16, 16, 3, 3), 0.12, 0xA43)
        self.d1_b2 = C.init_uniform((16,), 0.02, 0xA44)

        self.head_w = C.init_uniform((C_OUT, 16), 0.25, 0xA51)
        self.head_b = C.init_uniform((C_OUT,), 0.02, 0xA52)

    def forward(self, x: np.ndarray, n_threads: int) -> np.ndarray:
        c3 = conv3x3_relu_fwd_par if (n_threads > 1 and x.shape[0] >= 4) else conv3x3_relu_fwd
        s1 = c3(c3(x, self.e1_w1, self.e1_b1), self.e1_w2, self.e1_b2)
        p1 = maxpool2x2(s1)
        s2 = c3(c3(p1, self.e2_w1, self.e2_b1), self.e2_w2, self.e2_b2)
        p2 = maxpool2x2(s2)
        bn = c3(c3(p2, self.bn_w1, self.bn_b1), self.bn_w2, self.bn_b2)
        u2 = upsample2x_concat(bn, s2)
        d2 = c3(c3(u2, self.d2_w1, self.d2_b1), self.d2_w2, self.d2_b2)
        u1 = upsample2x_concat(d2, s1)
        d1 = c3(c3(u1, self.d1_w1, self.d1_b1), self.d1_w2, self.d1_b2)
        b, ch, h, ww = d1.shape
        out2d = d1.transpose(0, 2, 3, 1).reshape(b * h * ww, ch) @ self.head_w.T + self.head_b
        return np.ascontiguousarray(out2d.reshape(b, h, ww, C_OUT).transpose(0, 3, 1, 2), dtype=np.float32)


def warmup() -> None:
    C.warmup_common()
    x = np.ones((2, 4, 4, 4), dtype=np.float32)
    w = np.ones((4, 4, 3, 3), dtype=np.float32)
    b = np.zeros(4, dtype=np.float32)
    y = conv3x3_relu_fwd(x, w, b)
    _ = conv3x3_relu_fwd_par(x, w, b)
    p = maxpool2x2(y)
    _ = upsample2x_concat(p, y)


def main() -> None:
    n_threads = C.get_threads()
    C.configure_threads(n_threads)
    warmup()

    model = UNet2D()
    x_b1 = C.init_uniform((B1_N, C_IN, IMG_H, IMG_W), 1.0, 0xB01)
    x_batch = C.init_uniform((BATCH_B, C_IN, IMG_H, IMG_W), 1.0, 0xB02)

    t0 = time.perf_counter_ns()
    b1_lat_us: list[float] = []
    exact_vals: list[int] = []
    out_last = np.empty((1, C_OUT, IMG_H, IMG_W), dtype=np.float32)
    for i in range(B1_N):
        ts = time.perf_counter_ns()
        out_last = model.forward(x_b1[i : i + 1], n_threads)
        b1_lat_us.append((time.perf_counter_ns() - ts) / 1_000.0)
        cls_map = np.argmax(out_last[0], axis=0)
        for c in range(C_OUT):
            exact_vals.append(int(np.sum(cls_map == c)))

    tb = time.perf_counter_ns()
    out_b = np.empty((BATCH_B, C_OUT, IMG_H, IMG_W), dtype=np.float32)
    for _ in range(BATCH_REPS):
        out_b = model.forward(x_batch, n_threads)
    batch_ms = (time.perf_counter_ns() - tb) / 1_000_000.0
    for bi in range(BATCH_B):
        cls_map = np.argmax(out_b[bi], axis=0)
        for c in range(C_OUT):
            exact_vals.append(int(np.sum(cls_map == c)))

    v0 = C.l2_norm_f64(out_last)
    v1 = float(np.mean(out_b.astype(np.float64)))
    v2 = C.l2_norm_f64(out_b)

    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    h_exact = f"{C.fnv1a_u64_ints(exact_vals):016x}"
    chk = C.format_validation(h_exact, v0, v1, v2)
    throughput = (BATCH_B * BATCH_REPS) / (batch_ms / 1000.0)
    C.print_result(
        "ex07_unet2d",
        n_threads,
        elapsed_ms,
        chk,
        b1_p50_us=C.percentile_us(b1_lat_us, 50.0),
        b1_p99_us=C.percentile_us(b1_lat_us, 99.0),
        batch_ms=batch_ms,
        train_ms=0.0,
        throughput=throughput,
        unit="images/s",
    )


if __name__ == "__main__":
    main()
