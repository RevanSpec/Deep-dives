//! EX07 — U-Net 2D (Encodeur-Décodeur + Skip Connections + Bilinear Upsampling) (Rust natif : AVX2 + Rayon).

use lab04_nn as C;
use rayon::prelude::*;
use std::time::Instant;

const IMG_H: usize = 32;
const IMG_W: usize = 32;
const C_IN: usize = 3;
const C_OUT: usize = 4;
const B1_N: usize = 16;
const BATCH_B: usize = 8;
const BATCH_REPS: usize = 4;

fn conv3x3_relu_sample(x: &[f32], w: &[f32], bias: &[f32], out: &mut [f32], cin: usize, cout: usize, h: usize, ww: usize) {
    let hw = h * ww;
    for co in 0..cout {
        let bv = bias[co];
        let or = &mut out[co * hw..(co + 1) * hw];
        for y in 0..h {
            for ox in 0..ww {
                let mut acc = bv;
                for ci in 0..cin {
                    let wb = (co * cin + ci) * 9;
                    let cb = ci * hw;
                    for ky in 0..3isize {
                        let iy = y as isize + ky - 1;
                        if iy >= 0 && (iy as usize) < h {
                            let yoff = cb + (iy as usize) * ww;
                            let kr = wb + (ky as usize) * 3;
                            for kx in 0..3isize {
                                let ix = ox as isize + kx - 1;
                                if ix >= 0 && (ix as usize) < ww {
                                    acc += w[kr + kx as usize] * x[yoff + ix as usize];
                                }
                            }
                        }
                    }
                }
                or[y * ww + ox] = if acc > 0.0 { acc } else { 0.0 };
            }
        }
    }
}

fn conv3x3_relu(x: &[f32], w: &[f32], bias: &[f32], b: usize, cin: usize, cout: usize, h: usize, ww: usize, n_threads: usize) -> Vec<f32> {
    let in_s = cin * h * ww;
    let out_s = cout * h * ww;
    let mut out = vec![0.0_f32; b * out_s];
    if n_threads > 1 && b >= 4 {
        out.par_chunks_mut(out_s).enumerate().for_each(|(bi, os)| {
            conv3x3_relu_sample(&x[bi * in_s..(bi + 1) * in_s], w, bias, os, cin, cout, h, ww);
        });
    } else if n_threads > 1 && b == 1 && cout >= 16 && cin * h * ww >= 4096 {
        let hw = h * ww;
        out.par_chunks_mut(hw).enumerate().for_each(|(co, or)| {
            let bv = bias[co];
            for y in 0..h {
                for ox in 0..ww {
                    let mut acc = bv;
                    for ci in 0..cin {
                        let wb = (co * cin + ci) * 9;
                        let cb = ci * hw;
                        for ky in 0..3isize {
                            let iy = y as isize + ky - 1;
                            if iy >= 0 && (iy as usize) < h {
                                let yoff = cb + (iy as usize) * ww;
                                let kr = wb + (ky as usize) * 3;
                                for kx in 0..3isize {
                                    let ix = ox as isize + kx - 1;
                                    if ix >= 0 && (ix as usize) < ww {
                                        acc += w[kr + kx as usize] * x[yoff + ix as usize];
                                    }
                                }
                            }
                        }
                    }
                    or[y * ww + ox] = if acc > 0.0 { acc } else { 0.0 };
                }
            }
        });
    } else {
        for bi in 0..b {
            conv3x3_relu_sample(&x[bi * in_s..(bi + 1) * in_s], w, bias, &mut out[bi * out_s..(bi + 1) * out_s], cin, cout, h, ww);
        }
    }
    out
}

fn maxpool2x2(x: &[f32], b: usize, ch: usize, h: usize, ww: usize) -> Vec<f32> {
    let oh = h / 2;
    let ow = ww / 2;
    let mut out = vec![0.0_f32; b * ch * oh * ow];
    for bi in 0..b {
        for c in 0..ch {
            let xb = (bi * ch + c) * h * ww;
            let ob = (bi * ch + c) * oh * ow;
            for oy in 0..oh {
                let y0 = oy * 2;
                for ox in 0..ow {
                    let x0 = ox * 2;
                    let mut m = x[xb + y0 * ww + x0];
                    let v1 = x[xb + y0 * ww + x0 + 1];
                    let v2 = x[xb + (y0 + 1) * ww + x0];
                    let v3 = x[xb + (y0 + 1) * ww + x0 + 1];
                    if v1 > m { m = v1; }
                    if v2 > m { m = v2; }
                    if v3 > m { m = v3; }
                    out[ob + oy * ow + ox] = m;
                }
            }
        }
    }
    out
}

fn upsample2x_concat(x: &[f32], skip: &[f32], b: usize, cx: usize, cs: usize, h: usize, ww: usize) -> Vec<f32> {
    let oh = h * 2;
    let ow = ww * 2;
    let oc = cx + cs;
    let mut out = vec![0.0_f32; b * oc * oh * ow];
    for bi in 0..b {
        for c in 0..cx {
            let xb = (bi * cx + c) * h * ww;
            let ob = (bi * oc + c) * oh * ow;
            for oy in 0..oh {
                let sy = (oy as f32 + 0.5_f32) * 0.5_f32 - 0.5_f32;
                let mut y0 = sy.floor() as isize;
                let mut wy = sy - (y0 as f32);
                if y0 < 0 { y0 = 0; wy = 0.0; }
                let y0u = y0 as usize;
                let y1u = if y0u + 1 < h { y0u + 1 } else { h - 1 };
                for ox in 0..ow {
                    let sx = (ox as f32 + 0.5_f32) * 0.5_f32 - 0.5_f32;
                    let mut x0 = sx.floor() as isize;
                    let mut wx = sx - (x0 as f32);
                    if x0 < 0 { x0 = 0; wx = 0.0; }
                    let x0u = x0 as usize;
                    let x1u = if x0u + 1 < ww { x0u + 1 } else { ww - 1 };
                    let v00 = x[xb + y0u * ww + x0u];
                    let v01 = x[xb + y0u * ww + x1u];
                    let v10 = x[xb + y1u * ww + x0u];
                    let v11 = x[xb + y1u * ww + x1u];
                    let top = v00 + wx * (v01 - v00);
                    let bot = v10 + wx * (v11 - v10);
                    out[ob + oy * ow + ox] = top + wy * (bot - top);
                }
            }
        }
        for c in 0..cs {
            let sb = (bi * cs + c) * oh * ow;
            let ob = (bi * oc + cx + c) * oh * ow;
            out[ob..ob + oh * ow].copy_from_slice(&skip[sb..sb + oh * ow]);
        }
    }
    out
}

struct UNet2D {
    e1_w1: Vec<f32>, e1_b1: Vec<f32>, e1_w2: Vec<f32>, e1_b2: Vec<f32>,
    e2_w1: Vec<f32>, e2_b1: Vec<f32>, e2_w2: Vec<f32>, e2_b2: Vec<f32>,
    bn_w1: Vec<f32>, bn_b1: Vec<f32>, bn_w2: Vec<f32>, bn_b2: Vec<f32>,
    d2_w1: Vec<f32>, d2_b1: Vec<f32>, d2_w2: Vec<f32>, d2_b2: Vec<f32>,
    d1_w1: Vec<f32>, d1_b1: Vec<f32>, d1_w2: Vec<f32>, d1_b2: Vec<f32>,
    head_w: Vec<f32>, head_b: Vec<f32>,
}

impl UNet2D {
    fn new() -> Self {
        Self {
            e1_w1: C::init_uniform(16 * 3 * 9, 0.25, 0xA01), e1_b1: C::init_uniform(16, 0.02, 0xA02),
            e1_w2: C::init_uniform(16 * 16 * 9, 0.12, 0xA03), e1_b2: C::init_uniform(16, 0.02, 0xA04),
            e2_w1: C::init_uniform(32 * 16 * 9, 0.12, 0xA11), e2_b1: C::init_uniform(32, 0.02, 0xA12),
            e2_w2: C::init_uniform(32 * 32 * 9, 0.09, 0xA13), e2_b2: C::init_uniform(32, 0.02, 0xA14),
            bn_w1: C::init_uniform(64 * 32 * 9, 0.09, 0xA21), bn_b1: C::init_uniform(64, 0.02, 0xA22),
            bn_w2: C::init_uniform(64 * 64 * 9, 0.07, 0xA23), bn_b2: C::init_uniform(64, 0.02, 0xA24),
            d2_w1: C::init_uniform(32 * 96 * 9, 0.06, 0xA31), d2_b1: C::init_uniform(32, 0.02, 0xA32),
            d2_w2: C::init_uniform(32 * 32 * 9, 0.09, 0xA33), d2_b2: C::init_uniform(32, 0.02, 0xA34),
            d1_w1: C::init_uniform(16 * 48 * 9, 0.08, 0xA41), d1_b1: C::init_uniform(16, 0.02, 0xA42),
            d1_w2: C::init_uniform(16 * 16 * 9, 0.12, 0xA43), d1_b2: C::init_uniform(16, 0.02, 0xA44),
            head_w: C::init_uniform(C_OUT * 16, 0.25, 0xA51), head_b: C::init_uniform(C_OUT, 0.02, 0xA52),
        }
    }

    fn forward(&self, x: &[f32], b: usize, n_threads: usize) -> Vec<f32> {
        let t1 = conv3x3_relu(x, &self.e1_w1, &self.e1_b1, b, 3, 16, 32, 32, n_threads);
        let s1 = conv3x3_relu(&t1, &self.e1_w2, &self.e1_b2, b, 16, 16, 32, 32, n_threads);
        let p1 = maxpool2x2(&s1, b, 16, 32, 32);
        let t2 = conv3x3_relu(&p1, &self.e2_w1, &self.e2_b1, b, 16, 32, 16, 16, n_threads);
        let s2 = conv3x3_relu(&t2, &self.e2_w2, &self.e2_b2, b, 32, 32, 16, 16, n_threads);
        let p2 = maxpool2x2(&s2, b, 32, 16, 16);
        let tb1 = conv3x3_relu(&p2, &self.bn_w1, &self.bn_b1, b, 32, 64, 8, 8, n_threads);
        let bn = conv3x3_relu(&tb1, &self.bn_w2, &self.bn_b2, b, 64, 64, 8, 8, n_threads);
        let u2 = upsample2x_concat(&bn, &s2, b, 64, 32, 8, 8);
        let td2 = conv3x3_relu(&u2, &self.d2_w1, &self.d2_b1, b, 96, 32, 16, 16, n_threads);
        let d2 = conv3x3_relu(&td2, &self.d2_w2, &self.d2_b2, b, 32, 32, 16, 16, n_threads);
        let u1 = upsample2x_concat(&d2, &s1, b, 32, 16, 16, 16);
        let td1 = conv3x3_relu(&u1, &self.d1_w1, &self.d1_b1, b, 48, 16, 32, 32, n_threads);
        let d1 = conv3x3_relu(&td1, &self.d1_w2, &self.d1_b2, b, 16, 16, 32, 32, n_threads);

        let hw = IMG_H * IMG_W;
        let mut out = vec![0.0_f32; b * C_OUT * hw];
        for bi in 0..b {
            for co in 0..C_OUT {
                let or = &mut out[(bi * C_OUT + co) * hw..(bi * C_OUT + co + 1) * hw];
                or.fill(self.head_b[co]);
                for ci in 0..16 {
                    let wv = self.head_w[co * 16 + ci];
                    let xr = &d1[(bi * 16 + ci) * hw..(bi * 16 + ci + 1) * hw];
                    for p in 0..hw { or[p] += wv * xr[p]; }
                }
            }
        }
        out
    }
}

fn hash_class_counts(out: &[f32], b: usize, mut h: u64) -> u64 {
    let hw = IMG_H * IMG_W;
    for bi in 0..b {
        let mut counts = [0u64; C_OUT];
        for p in 0..hw {
            let mut best = 0;
            let mut bv = out[(bi * C_OUT) * hw + p];
            for c in 1..C_OUT {
                let v = out[(bi * C_OUT + c) * hw + p];
                if v > bv { bv = v; best = c; }
            }
            counts[best] += 1;
        }
        for c in 0..C_OUT { h = C::fnv1a_u64_step(h, counts[c]); }
    }
    h
}

fn main() {
    let n_threads = C::get_threads();
    C::init_rayon(n_threads);

    let model = UNet2D::new();
    let x_b1 = C::init_uniform(B1_N * C_IN * IMG_H * IMG_W, 1.0, 0xB01);
    let x_batch = C::init_uniform(BATCH_B * C_IN * IMG_H * IMG_W, 1.0, 0xB02);
    let img_sz = C_IN * IMG_H * IMG_W;

    let t0 = Instant::now();
    let mut b1_lat_us = Vec::with_capacity(B1_N);
    let mut exact_hash: u64 = 0xCBF29CE484222325;
    let mut out_last = Vec::new();
    for i in 0..B1_N {
        let ts = Instant::now();
        out_last = model.forward(&x_b1[i * img_sz..(i + 1) * img_sz], 1, n_threads);
        b1_lat_us.push(ts.elapsed().as_secs_f64() * 1_000_000.0);
        exact_hash = hash_class_counts(&out_last, 1, exact_hash);
    }

    let tb = Instant::now();
    let mut out_b = Vec::new();
    for _ in 0..BATCH_REPS { out_b = model.forward(&x_batch, BATCH_B, n_threads); }
    let batch_ms = tb.elapsed().as_secs_f64() * 1000.0;
    exact_hash = hash_class_counts(&out_b, BATCH_B, exact_hash);

    let v0 = C::l2_norm_f64(&out_last);
    let mut sum_b = 0.0_f64;
    for &v in &out_b { sum_b += v as f64; }
    let v1 = sum_b / (out_b.len() as f64);
    let v2 = C::l2_norm_f64(&out_b);

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let exact_str = format!("{exact_hash:016x}");
    let chk = C::format_validation(&exact_str, v0, v1, v2);
    let throughput = ((BATCH_B * BATCH_REPS) as f64) / (batch_ms / 1000.0);
    let p50 = C::percentile_us(&mut b1_lat_us, 50.0);
    let p99 = C::percentile_us(&mut b1_lat_us, 99.0);
    C::print_result("ex07_unet2d", n_threads, elapsed_ms, &chk, p50, p99, batch_ms, 0.0, throughput, "images/s");
}
