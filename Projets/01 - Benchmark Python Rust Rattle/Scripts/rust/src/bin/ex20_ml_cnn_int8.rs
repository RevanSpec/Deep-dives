// EX20 - Machine Learning : Vision CNN 2D + Inference Quantifiee INT8 -> INT32 (TinyML) - Rust.

use std::time::Instant;

const N_IMAGES: usize = 96;
const IMG_H: usize = 28;
const IMG_W: usize = 28;
const C1_OUT: usize = 8;
const C2_OUT: usize = 16;
const N_CLASSES: usize = 10;
const FLAT_DIM: usize = C2_OUT * 7 * 7;
const MULT: u64 = 2685821657736338717;
const SCALE: f64 = 1.0 / 9007199254740992.0;

#[inline]
fn next_u01(state: &mut u64) -> f64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    let r = state.wrapping_mul(MULT);
    ((r >> 11) as f64) * SCALE
}

#[inline]
fn quantize_sym_i8(val: f64, inv_scale: f64) -> i8 {
    let scaled = val * inv_scale;
    let q = if scaled >= 0.0 {
        (scaled + 0.5) as i32
    } else {
        -((-scaled + 0.5) as i32)
    };
    if q > 127 {
        127
    } else if q < -127 {
        -127
    } else {
        q as i8
    }
}

fn rand_vec(sz: usize, amp: f64, state: &mut u64) -> Vec<f64> {
    let mut out = vec![0.0f64; sz];
    for val in out.iter_mut() {
        *val = (next_u01(state) * 2.0 - 1.0) * amp;
    }
    out
}

fn init_cnn_and_images() -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<i8>, f64, Vec<f64>) {
    let mut state: u64 = 0x434E4E5F494E5438;
    let w1 = rand_vec(C1_OUT * 9, 0.45, &mut state);
    let b1 = rand_vec(C1_OUT, 0.1, &mut state);
    let w2 = rand_vec(C2_OUT * C1_OUT * 9, 0.25, &mut state);
    let b2 = rand_vec(C2_OUT, 0.1, &mut state);
    let w_fc_fp = rand_vec(N_CLASSES * FLAT_DIM, 0.18, &mut state);
    let b_fc = rand_vec(N_CLASSES, 0.05, &mut state);

    let mut max_w = 0.0f64;
    for &v in &w_fc_fp {
        if v.abs() > max_w {
            max_w = v.abs();
        }
    }
    let scale_w = max_w / 127.0;
    let inv_sw = 1.0 / scale_w;
    let w_fc_q: Vec<i8> = w_fc_fp.iter().map(|&v| quantize_sym_i8(v, inv_sw)).collect();

    let mut images = vec![0.0f64; N_IMAGES * IMG_H * IMG_W];
    for img in 0..N_IMAGES {
        let cls = img % N_CLASSES;
        let off = img * IMG_H * IMG_W;
        for r in 0..IMG_H {
            let ri = r as isize;
            for c in 0..IMG_W {
                let ci = c as isize;
                let mut px = next_u01(&mut state) * 0.3 - 0.15;
                let d2 = (ri - 14) * (ri - 14) + (ci - 14) * (ci - 14);
                if cls == 0 && (r == 4 || r == 23 || c == 4 || c == 23) {
                    px += 1.2;
                } else if cls == 1 && (ci - 14).abs() <= 1 {
                    px += 1.3;
                } else if cls == 2 && (ri - 14).abs() <= 1 {
                    px += 1.3;
                } else if cls == 3 && (ri - ci).abs() <= 1 {
                    px += 1.25;
                } else if cls == 4 && (ri + ci - 27).abs() <= 1 {
                    px += 1.25;
                } else if cls == 5 && ((ci - 14).abs() <= 1 || (ri - 14).abs() <= 1) {
                    px += 1.15;
                } else if cls == 6 && (20..=45).contains(&d2) {
                    px += 1.2;
                } else if cls == 7 && r % 6 == 0 {
                    px += 1.0;
                } else if cls == 8 && c % 6 == 0 {
                    px += 1.0;
                } else if cls == 9 && (r + c) % 5 == 0 {
                    px += 0.95;
                }
                images[off + r * IMG_W + c] = px;
            }
        }
    }

    (images, w1, b1, w2, b2, w_fc_q, scale_w, b_fc)
}

fn conv3x3_relu_maxpool2(
    inp: &[f64],
    c_in: usize,
    h_in: usize,
    w_in: usize,
    weight: &[f64],
    bias: &[f64],
    c_out: usize,
    out: &mut [f64],
) {
    let h_out = h_in / 2;
    let w_out = w_in / 2;
    let hi_s = h_in as isize;
    let wi_s = w_in as isize;

    for oc in 0..c_out {
        let b_val = bias[oc];
        let w_oc_off = oc * c_in * 9;
        let out_oc_off = oc * h_out * w_out;

        for pr in 0..h_out {
            let r0 = pr * 2;
            for pc in 0..w_out {
                let c0 = pc * 2;
                let mut max_pool = 0.0f64;

                for dr in 0..2 {
                    let r = (r0 + dr) as isize;
                    for dc in 0..2 {
                        let c = (c0 + dc) as isize;
                        let mut acc = b_val;
                        for ic in 0..c_in {
                            let in_ic_off = ic * h_in * w_in;
                            let w_k_off = w_oc_off + ic * 9;
                            for kh in 0..3isize {
                                let rr = r + kh - 1;
                                if rr >= 0 && rr < hi_s {
                                    let in_row = in_ic_off + (rr as usize) * w_in;
                                    let wk_row = w_k_off + (kh as usize) * 3;
                                    for kw in 0..3isize {
                                        let cc = c + kw - 1;
                                        if cc >= 0 && cc < wi_s {
                                            acc += inp[in_row + (cc as usize)] * weight[wk_row + (kw as usize)];
                                        }
                                    }
                                }
                            }
                        }
                        if acc > max_pool {
                            max_pool = acc;
                        }
                    }
                }
                out[out_oc_off + pr * w_out + pc] = max_pool;
            }
        }
    }
}

fn infer_batch(
    images: &[f64],
    w1: &[f64],
    b1: &[f64],
    w2: &[f64],
    b2: &[f64],
    w_fc_q: &[i8],
    scale_w: f64,
    b_fc: &[f64],
) -> (u8, [usize; N_CLASSES], f64) {
    let mut hist = [0usize; N_CLASSES];
    let bounds_ok: u8 = 1;
    let mut logits_l1 = 0.0f64;
    let img_sz = IMG_H * IMG_W;

    let mut p1 = vec![0.0f64; C1_OUT * 14 * 14];
    let mut p2 = vec![0.0f64; FLAT_DIM];
    let mut qx = [0i8; FLAT_DIM];

    for idx in 0..N_IMAGES {
        let img = &images[idx * img_sz..(idx + 1) * img_sz];
        conv3x3_relu_maxpool2(img, 1, 28, 28, w1, b1, C1_OUT, &mut p1);
        conv3x3_relu_maxpool2(&p1, C1_OUT, 14, 14, w2, b2, C2_OUT, &mut p2);

        let mut max_act = 0.0f64;
        for &val in &p2 {
            if val.abs() > max_act {
                max_act = val.abs();
            }
        }
        let scale_x = if max_act > 1.0e-12 { max_act / 127.0 } else { 1.0 };
        let inv_sx = 1.0 / scale_x;
        for k in 0..FLAT_DIM {
            qx[k] = quantize_sym_i8(p2[k], inv_sx);
        }

        let dequant = scale_x * scale_w;
        let mut best_c = 0usize;
        let mut best_logit = -1.0e300f64;
        for c in 0..N_CLASSES {
            let w_off = c * FLAT_DIM;
            let mut acc_i32: i32 = 0;
            for k in 0..FLAT_DIM {
                acc_i32 += (qx[k] as i32) * (w_fc_q[w_off + k] as i32);
            }
            let logit = (acc_i32 as f64) * dequant + b_fc[c];
            logits_l1 += logit.abs();
            if logit > best_logit {
                best_logit = logit;
                best_c = c;
            }
        }
        hist[best_c] += 1;
    }

    (bounds_ok, hist, logits_l1)
}

fn main() {
    let (images, w1, b1, w2, b2, w_fc_q, scale_w, b_fc) = init_cnn_and_images();
    let t0 = Instant::now();
    let (bounds_ok, hist, logits_l1) = infer_batch(&images, &w1, &b1, &w2, &b2, &w_fc_q, scale_w, &b_fc);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut h: u64 = 0xCBF29CE484222325;
    for cnt in hist {
        h = (h ^ (cnt as u64)).wrapping_mul(0x100000001B3);
    }
    let l1_q = (logits_l1 * 100.0 + 0.5) as i64;
    println!(
        "RESULT|exercise=ex20_ml_cnn_int8|lang=rust|elapsed_ms={:.6}|checksum={}:{:016x}:{}",
        elapsed_ms, bounds_ok, h, l1_q
    );
}
