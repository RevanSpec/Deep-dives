#!/usr/bin/env python3
"""EX20 - Machine Learning : Vision CNN 2D + Inference Quantifiee INT8 -> INT32 (TinyML) - Python."""

import time

N_IMAGES = 96
IMG_H = 28
IMG_W = 28
C1_OUT = 8
C2_OUT = 16
N_CLASSES = 10
FLAT_DIM = C2_OUT * 7 * 7  # 784
MASK64 = 0xFFFFFFFFFFFFFFFF
MULT = 2685821657736338717
SCALE = 1.0 / 9007199254740992.0


def next_u01(state: int) -> tuple[int, float]:
    state ^= state >> 12
    state = (state ^ (state << 25)) & MASK64
    state ^= state >> 27
    r = (state * MULT) & MASK64
    return state, (r >> 11) * SCALE


def quantize_sym_i8(val: float, inv_scale: float) -> int:
    scaled = val * inv_scale
    if scaled >= 0.0:
        q = int(scaled + 0.5)
    else:
        q = -int(-scaled + 0.5)
    if q > 127:
        return 127
    if q < -127:
        return -127
    return q


def init_cnn_and_images() -> tuple[
    list[float], list[float], list[float], list[float], list[float], list[int], float, list[float]
]:
    state = 0x434E4E5F494E5438

    def rand_vec(sz: int, amp: float) -> list[float]:
        nonlocal state
        out = [0.0] * sz
        for i in range(sz):
            state, u = next_u01(state)
            out[i] = (u * 2.0 - 1.0) * amp
        return out

    w1 = rand_vec(C1_OUT * 1 * 3 * 3, 0.45)
    b1 = rand_vec(C1_OUT, 0.1)
    w2 = rand_vec(C2_OUT * C1_OUT * 3 * 3, 0.25)
    b2 = rand_vec(C2_OUT, 0.1)
    w_fc_fp = rand_vec(N_CLASSES * FLAT_DIM, 0.18)
    b_fc = rand_vec(N_CLASSES, 0.05)

    # Pre-quantification symetrique INT8 des poids de la couche dense finale
    max_w = max(abs(v) for v in w_fc_fp)
    scale_w = max_w / 127.0
    inv_sw = 1.0 / scale_w
    w_fc_q = [quantize_sym_i8(v, inv_sw) for v in w_fc_fp]

    # Generation de 96 images 28x28 avec motifs geometriques (croix, cadres, barres, diagonales) + bruit
    images = [0.0] * (N_IMAGES * IMG_H * IMG_W)
    for img in range(N_IMAGES):
        cls = img % N_CLASSES
        off = img * IMG_H * IMG_W
        for r in range(IMG_H):
            for c in range(IMG_W):
                state, u = next_u01(state)
                px = (u * 0.3) - 0.15
                if cls == 0 and (r in (4, 23) or c in (4, 23)):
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
                elif cls == 6 and 20 <= (r - 14) ** 2 + (c - 14) ** 2 <= 45:
                    px += 1.2
                elif cls == 7 and (r % 6 == 0):
                    px += 1.0
                elif cls == 8 and (c % 6 == 0):
                    px += 1.0
                elif cls == 9 and ((r + c) % 5 == 0):
                    px += 0.95
                images[off + r * IMG_W + c] = px

    return images, w1, b1, w2, b2, w_fc_q, scale_w, b_fc


def conv3x3_relu_maxpool2(
    inp: list[float], c_in: int, h_in: int, w_in: int, weight: list[float], bias: list[float], c_out: int
) -> list[float]:
    h_out = h_in // 2
    w_out = w_in // 2
    out = [0.0] * (c_out * h_out * w_out)

    for oc in range(c_out):
        b_val = bias[oc]
        w_oc_off = oc * c_in * 9
        out_oc_off = oc * h_out * w_out

        for pr in range(h_out):
            r0 = pr * 2
            for pc in range(w_out):
                c0 = pc * 2
                max_pool = 0.0  # Apres ReLU, toute activation est >= 0.0

                for dr in range(2):
                    r = r0 + dr
                    for dc in range(2):
                        c = c0 + dc
                        acc = b_val
                        for ic in range(c_in):
                            in_ic_off = ic * h_in * w_in
                            w_k_off = w_oc_off + ic * 9
                            for kh in range(3):
                                rr = r + kh - 1
                                if 0 <= rr < h_in:
                                    in_row = in_ic_off + rr * w_in
                                    wk_row = w_k_off + kh * 3
                                    for kw in range(3):
                                        cc = c + kw - 1
                                        if 0 <= cc < w_in:
                                            acc += inp[in_row + cc] * weight[wk_row + kw]
                        if acc > max_pool:
                            max_pool = acc

                out[out_oc_off + pr * w_out + pc] = max_pool
    return out


def infer_batch(
    images: list[float],
    w1: list[float],
    b1: list[float],
    w2: list[float],
    b2: list[float],
    w_fc_q: list[int],
    scale_w: float,
    b_fc: list[float],
) -> tuple[int, list[int], float]:
    hist = [0] * N_CLASSES
    bounds_ok = 1
    logits_l1 = 0.0
    img_sz = IMG_H * IMG_W

    for idx in range(N_IMAGES):
        img = images[idx * img_sz : (idx + 1) * img_sz]
        p1 = conv3x3_relu_maxpool2(img, 1, 28, 28, w1, b1, C1_OUT)
        p2 = conv3x3_relu_maxpool2(p1, C1_OUT, 14, 14, w2, b2, C2_OUT)

        # Quantification dynamique FP64 -> INT8 des 784 activations
        max_act = 0.0
        for val in p2:
            if abs(val) > max_act:
                max_act = abs(val)
        scale_x = (max_act / 127.0) if max_act > 1.0e-12 else 1.0
        inv_sx = 1.0 / scale_x
        qx = [0] * FLAT_DIM
        for k in range(FLAT_DIM):
            q = quantize_sym_i8(p2[k], inv_sx)
            if q < -127 or q > 127:
                bounds_ok = 0
            qx[k] = q

        # Produit matriciel entier INT8 x INT8 -> accumulateur INT32 + de-quantification
        dequant = scale_x * scale_w
        best_c = 0
        best_logit = -1.0e300
        for c in range(N_CLASSES):
            w_off = c * FLAT_DIM
            acc_i32 = 0
            for k in range(FLAT_DIM):
                acc_i32 += qx[k] * w_fc_q[w_off + k]
            logit = acc_i32 * dequant + b_fc[c]
            logits_l1 += abs(logit)
            if logit > best_logit:
                best_logit = logit
                best_c = c
        hist[best_c] += 1

    return bounds_ok, hist, logits_l1


def main() -> None:
    images, w1, b1, w2, b2, w_fc_q, scale_w, b_fc = init_cnn_and_images()
    t0 = time.perf_counter_ns()
    bounds_ok, hist, logits_l1 = infer_batch(images, w1, b1, w2, b2, w_fc_q, scale_w, b_fc)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    h = 0xCBF29CE484222325
    for cnt in hist:
        h = ((h ^ cnt) * 0x100000001B3) & MASK64
    l1_q = int(logits_l1 * 100.0 + 0.5)
    print(f"RESULT|exercise=ex20_ml_cnn_int8|lang=python|elapsed_ms={elapsed_ms:.6f}|checksum={bounds_ok}:{h:016x}:{l1_q}")


if __name__ == "__main__":
    main()
