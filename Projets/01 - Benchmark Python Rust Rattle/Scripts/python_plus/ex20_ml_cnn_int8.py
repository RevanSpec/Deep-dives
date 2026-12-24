#!/usr/bin/env python3
"""EX20 - Machine Learning : Vision CNN 2D + Inference Quantifiee INT8 -> INT32 (TinyML) - Python+ (Numba @njit)."""

import time

import numba as nb
import numpy as np

N_IMAGES = 96
IMG_H = 28
IMG_W = 28
C1_OUT = 8
C2_OUT = 16
N_CLASSES = 10
FLAT_DIM = C2_OUT * 7 * 7  # 784


@nb.njit(cache=True, inline="always")
def quantize_sym_i8(val: float, inv_scale: float) -> np.int8:
    scaled = val * inv_scale
    if scaled >= 0.0:
        q = int(scaled + 0.5)
    else:
        q = -int(-scaled + 0.5)
    if q > 127:
        return np.int8(127)
    if q < -127:
        return np.int8(-127)
    return np.int8(q)


@nb.njit(cache=True)
def init_cnn_and_images():
    state = np.uint64(0x434E4E5F494E5438)
    mult = np.uint64(2685821657736338717)
    s12 = np.uint64(12)
    s25 = np.uint64(25)
    s27 = np.uint64(27)
    s11 = np.uint64(11)
    scale = 1.0 / 9007199254740992.0

    w1 = np.empty((C1_OUT, 1, 3, 3), dtype=np.float64)
    w1_flat = w1.ravel()
    for i in range(w1_flat.shape[0]):
        state ^= state >> s12
        state ^= state << s25
        state ^= state >> s27
        w1_flat[i] = ((np.float64((state * mult) >> s11) * scale) * 2.0 - 1.0) * 0.45

    b1 = np.empty(C1_OUT, dtype=np.float64)
    for i in range(C1_OUT):
        state ^= state >> s12
        state ^= state << s25
        state ^= state >> s27
        b1[i] = ((np.float64((state * mult) >> s11) * scale) * 2.0 - 1.0) * 0.1

    w2 = np.empty((C2_OUT, C1_OUT, 3, 3), dtype=np.float64)
    w2_flat = w2.ravel()
    for i in range(w2_flat.shape[0]):
        state ^= state >> s12
        state ^= state << s25
        state ^= state >> s27
        w2_flat[i] = ((np.float64((state * mult) >> s11) * scale) * 2.0 - 1.0) * 0.25

    b2 = np.empty(C2_OUT, dtype=np.float64)
    for i in range(C2_OUT):
        state ^= state >> s12
        state ^= state << s25
        state ^= state >> s27
        b2[i] = ((np.float64((state * mult) >> s11) * scale) * 2.0 - 1.0) * 0.1

    w_fc_fp = np.empty((N_CLASSES, FLAT_DIM), dtype=np.float64)
    w_fc_flat = w_fc_fp.ravel()
    max_w = 0.0
    for i in range(w_fc_flat.shape[0]):
        state ^= state >> s12
        state ^= state << s25
        state ^= state >> s27
        v = ((np.float64((state * mult) >> s11) * scale) * 2.0 - 1.0) * 0.18
        w_fc_flat[i] = v
        av = abs(v)
        if av > max_w:
            max_w = av

    b_fc = np.empty(N_CLASSES, dtype=np.float64)
    for i in range(N_CLASSES):
        state ^= state >> s12
        state ^= state << s25
        state ^= state >> s27
        b_fc[i] = ((np.float64((state * mult) >> s11) * scale) * 2.0 - 1.0) * 0.05

    scale_w = max_w / 127.0
    inv_sw = 1.0 / scale_w
    w_fc_q = np.empty((N_CLASSES, FLAT_DIM), dtype=np.int8)
    for c in range(N_CLASSES):
        for k in range(FLAT_DIM):
            w_fc_q[c, k] = quantize_sym_i8(w_fc_fp[c, k], inv_sw)

    images = np.empty((N_IMAGES, 1, IMG_H, IMG_W), dtype=np.float64)
    for img in range(N_IMAGES):
        cls = img % N_CLASSES
        for r in range(IMG_H):
            for c in range(IMG_W):
                state ^= state >> s12
                state ^= state << s25
                state ^= state >> s27
                u = np.float64((state * mult) >> s11) * scale
                px = (u * 0.3) - 0.15
                if cls == 0 and (r == 4 or r == 23 or c == 4 or c == 23):
                    px += 1.2
                elif cls == 1 and abs(c - 14) <= 1:
                    px += 1.3
                elif cls == 2 and abs(r - 14) <= 1:
                    px += 1.3
                elif cls == 3 and abs(r - c) <= 1:
                    px += 1.25
                elif cls == 4 and abs(r + c - 27) <= 1:
                    px += 1.25
                elif cls == 5 and (abs(c - 14) <= 1 or abs(r - 14) <= 1):
                    px += 1.15
                elif cls == 6 and 20 <= (r - 14) * (r - 14) + (c - 14) * (c - 14) <= 45:
                    px += 1.2
                elif cls == 7 and (r % 6 == 0):
                    px += 1.0
                elif cls == 8 and (c % 6 == 0):
                    px += 1.0
                elif cls == 9 and ((r + c) % 5 == 0):
                    px += 0.95
                images[img, 0, r, c] = px

    return images, w1, b1, w2, b2, w_fc_q, scale_w, b_fc


@nb.njit(cache=True)
def conv3x3_relu_maxpool2(
    inp: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    pad: np.ndarray,
    out: np.ndarray,
) -> None:
    c_in = inp.shape[0]
    h_in = inp.shape[1]
    w_in = inp.shape[2]
    c_out = weight.shape[0]
    h_out = h_in // 2
    w_out = w_in // 2

    # Copie avec zero-padding de 1 pixel -> boucle interne 3x3 sans aucun branchement
    for ic in range(c_in):
        for r in range(h_in + 2):
            for c in range(w_in + 2):
                pad[ic, r, c] = 0.0
        for r in range(h_in):
            for c in range(w_in):
                pad[ic, r + 1, c + 1] = inp[ic, r, c]

    for oc in range(c_out):
        b_val = bias[oc]
        for pr in range(h_out):
            r0 = pr * 2
            for pc in range(w_out):
                c0 = pc * 2
                max_pool = 0.0
                for dr in range(2):
                    r = r0 + dr
                    for dc in range(2):
                        c = c0 + dc
                        acc = b_val
                        for ic in range(c_in):
                            acc += (
                                pad[ic, r, c] * weight[oc, ic, 0, 0]
                                + pad[ic, r, c + 1] * weight[oc, ic, 0, 1]
                                + pad[ic, r, c + 2] * weight[oc, ic, 0, 2]
                                + pad[ic, r + 1, c] * weight[oc, ic, 1, 0]
                                + pad[ic, r + 1, c + 1] * weight[oc, ic, 1, 1]
                                + pad[ic, r + 1, c + 2] * weight[oc, ic, 1, 2]
                                + pad[ic, r + 2, c] * weight[oc, ic, 2, 0]
                                + pad[ic, r + 2, c + 1] * weight[oc, ic, 2, 1]
                                + pad[ic, r + 2, c + 2] * weight[oc, ic, 2, 2]
                            )
                        if acc > max_pool:
                            max_pool = acc
                out[oc, pr, pc] = max_pool


@nb.njit(cache=True)
def infer_batch(
    images: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    w_fc_q: np.ndarray,
    scale_w: float,
    b_fc: np.ndarray,
) -> tuple[int, np.ndarray, float]:
    n_imgs = images.shape[0]
    hist = np.zeros(N_CLASSES, dtype=np.int64)
    bounds_ok = 1
    logits_l1 = 0.0

    pad1 = np.zeros((1, 30, 30), dtype=np.float64)
    p1 = np.empty((C1_OUT, 14, 14), dtype=np.float64)
    pad2 = np.zeros((C1_OUT, 16, 16), dtype=np.float64)
    p2 = np.empty((C2_OUT, 7, 7), dtype=np.float64)
    qx = np.empty(FLAT_DIM, dtype=np.int8)

    for idx in range(n_imgs):
        conv3x3_relu_maxpool2(images[idx], w1, b1, pad1, p1)
        conv3x3_relu_maxpool2(p1, w2, b2, pad2, p2)

        p2_flat = p2.ravel()
        max_act = 0.0
        for k in range(FLAT_DIM):
            av = abs(p2_flat[k])
            if av > max_act:
                max_act = av
        scale_x = (max_act / 127.0) if max_act > 1.0e-12 else 1.0
        inv_sx = 1.0 / scale_x
        for k in range(FLAT_DIM):
            q = quantize_sym_i8(p2_flat[k], inv_sx)
            if q < -127 or q > 127:
                bounds_ok = 0
            qx[k] = q

        dequant = scale_x * scale_w
        best_c = 0
        best_logit = -1.0e300
        for c in range(N_CLASSES):
            acc_i32 = np.int32(0)
            for k in range(FLAT_DIM):
                acc_i32 += np.int32(qx[k]) * np.int32(w_fc_q[c, k])
            logit = float(acc_i32) * dequant + b_fc[c]
            logits_l1 += abs(logit)
            if logit > best_logit:
                best_logit = logit
                best_c = c
        hist[best_c] += 1

    return bounds_ok, hist, logits_l1


def main() -> None:
    images, w1, b1, w2, b2, w_fc_q, scale_w, b_fc = init_cnn_and_images()
    # Chauffe JIT hors chrono
    _ = infer_batch(images[:1], w1, b1, w2, b2, w_fc_q, scale_w, b_fc)

    t0 = time.perf_counter_ns()
    bounds_ok, hist, logits_l1 = infer_batch(images, w1, b1, w2, b2, w_fc_q, scale_w, b_fc)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    h = 0xCBF29CE484222325
    mask64 = 0xFFFFFFFFFFFFFFFF
    for cnt in hist:
        h = ((h ^ int(cnt)) * 0x100000001B3) & mask64
    l1_q = int(logits_l1 * 100.0 + 0.5)
    print(f"RESULT|exercise=ex20_ml_cnn_int8|lang=python_plus|elapsed_ms={elapsed_ms:.6f}|checksum={bounds_ok}:{h:016x}:{l1_q}")


if __name__ == "__main__":
    main()
