//! EX06 — CNN 2D Moderne (Depthwise-Separable / ConvNeXt) (Rust natif : AVX2 + Rayon).

use lab04_nn as C;
use rayon::prelude::*;
use std::time::Instant;

const IMG_H: usize = 32;
const IMG_W: usize = 32;
const C0: usize = 3;
const C1: usize = 32;
const C2: usize = 64;
const N_CLS: usize = 16;
const B1_N: usize = 32;
const BATCH_B: usize = 16;
const BATCH_REPS: usize = 4;
const TRAIN_B: usize = 8;
const TRAIN_STEPS: usize = 4;

fn conv2d_3x3_s2_sample(x: &[f32], w: &[f32], bias: &[f32], out: &mut [f32], cin: usize, cout: usize, h: usize, ww: usize) {
    let oh = h / 2;
    let ow = ww / 2;
    for co in 0..cout {
        let bv = bias[co];
        for oy in 0..oh {
            let iy0 = (oy * 2) as isize - 1;
            for ox in 0..ow {
                let ix0 = (ox * 2) as isize - 1;
                let mut acc = bv;
                for ci in 0..cin {
                    let wb = (co * cin + ci) * 9;
                    let xb = ci * h * ww;
                    for ky in 0..3isize {
                        let iy = iy0 + ky;
                        if iy >= 0 && (iy as usize) < h {
                            let yoff = xb + (iy as usize) * ww;
                            let krow = wb + (ky as usize) * 3;
                            for kx in 0..3isize {
                                let ix = ix0 + kx;
                                if ix >= 0 && (ix as usize) < ww {
                                    acc += w[krow + kx as usize] * x[yoff + ix as usize];
                                }
                            }
                        }
                    }
                }
                out[(co * oh + oy) * ow + ox] = acc;
            }
        }
    }
}

fn conv2d_3x3_s2_fwd(x: &[f32], w: &[f32], bias: &[f32], out: &mut [f32], b: usize, cin: usize, cout: usize, h: usize, ww: usize, n_threads: usize) {
    let in_s = cin * h * ww;
    let out_s = cout * (h / 2) * (ww / 2);
    if n_threads > 1 && b >= 4 {
        out.par_chunks_mut(out_s).enumerate().for_each(|(bi, os)| {
            conv2d_3x3_s2_sample(&x[bi * in_s..(bi + 1) * in_s], w, bias, os, cin, cout, h, ww);
        });
    } else {
        for bi in 0..b {
            conv2d_3x3_s2_sample(&x[bi * in_s..(bi + 1) * in_s], w, bias, &mut out[bi * out_s..(bi + 1) * out_s], cin, cout, h, ww);
        }
    }
}

fn conv2d_3x3_s2_bwd(dy: &[f32], x: &[f32], w: &[f32], dx: &mut [f32], dw: &mut [f32], db: &mut [f32], b: usize, cin: usize, cout: usize, h: usize, ww: usize) {
    dx.fill(0.0);
    dw.fill(0.0);
    db.fill(0.0);
    let oh = h / 2;
    let ow = ww / 2;
    let in_s = cin * h * ww;
    let out_s = cout * oh * ow;
    for bi in 0..b {
        let xb = &x[bi * in_s..(bi + 1) * in_s];
        let dxb = &mut dx[bi * in_s..(bi + 1) * in_s];
        let dyb = &dy[bi * out_s..(bi + 1) * out_s];
        for co in 0..cout {
            let mut sb = 0.0_f32;
            for oy in 0..oh {
                let iy0 = (oy * 2) as isize - 1;
                for ox in 0..ow {
                    let dval = dyb[(co * oh + oy) * ow + ox];
                    sb += dval;
                    let ix0 = (ox * 2) as isize - 1;
                    for ci in 0..cin {
                        let wb = (co * cin + ci) * 9;
                        let cb = ci * h * ww;
                        for ky in 0..3isize {
                            let iy = iy0 + ky;
                            if iy >= 0 && (iy as usize) < h {
                                let yoff = cb + (iy as usize) * ww;
                                let krow = wb + (ky as usize) * 3;
                                for kx in 0..3isize {
                                    let ix = ix0 + kx;
                                    if ix >= 0 && (ix as usize) < ww {
                                        let wi = krow + kx as usize;
                                        let xi = yoff + ix as usize;
                                        dw[wi] += dval * xb[xi];
                                        dxb[xi] += dval * w[wi];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            db[co] += sb;
        }
    }
}

fn dwconv3x3_sample(x: &[f32], w: &[f32], bias: &[f32], out: &mut [f32], ch: usize, h: usize, ww: usize) {
    let hw = h * ww;
    for c in 0..ch {
        let xr = &x[c * hw..(c + 1) * hw];
        let or = &mut out[c * hw..(c + 1) * hw];
        let wb = c * 9;
        let bv = bias[c];
        for y in 0..h {
            for ox in 0..ww {
                let mut acc = bv;
                for ky in 0..3isize {
                    let iy = y as isize + ky - 1;
                    if iy >= 0 && (iy as usize) < h {
                        let yoff = (iy as usize) * ww;
                        let kr = wb + (ky as usize) * 3;
                        for kx in 0..3isize {
                            let ix = ox as isize + kx - 1;
                            if ix >= 0 && (ix as usize) < ww {
                                acc += w[kr + kx as usize] * xr[yoff + ix as usize];
                            }
                        }
                    }
                }
                or[y * ww + ox] = acc;
            }
        }
    }
}

fn dwconv3x3_fwd(x: &[f32], w: &[f32], bias: &[f32], out: &mut [f32], b: usize, ch: usize, h: usize, ww: usize, n_threads: usize) {
    let s = ch * h * ww;
    if n_threads > 1 && b >= 4 {
        out.par_chunks_mut(s).enumerate().for_each(|(bi, os)| {
            dwconv3x3_sample(&x[bi * s..(bi + 1) * s], w, bias, os, ch, h, ww);
        });
    } else {
        for bi in 0..b {
            dwconv3x3_sample(&x[bi * s..(bi + 1) * s], w, bias, &mut out[bi * s..(bi + 1) * s], ch, h, ww);
        }
    }
}

fn dwconv3x3_bwd(dy: &[f32], x: &[f32], w: &[f32], dx: &mut [f32], dw: &mut [f32], db: &mut [f32], b: usize, ch: usize, h: usize, ww: usize) {
    dx.fill(0.0);
    dw.fill(0.0);
    db.fill(0.0);
    let hw = h * ww;
    let s = ch * hw;
    for bi in 0..b {
        for c in 0..ch {
            let xr = &x[bi * s + c * hw..bi * s + (c + 1) * hw];
            let dxr = &mut dx[bi * s + c * hw..bi * s + (c + 1) * hw];
            let dyr = &dy[bi * s + c * hw..bi * s + (c + 1) * hw];
            let wb = c * 9;
            let mut sb = 0.0_f32;
            for y in 0..h {
                for ox in 0..ww {
                    let dval = dyr[y * ww + ox];
                    sb += dval;
                    for ky in 0..3isize {
                        let iy = y as isize + ky - 1;
                        if iy >= 0 && (iy as usize) < h {
                            let yoff = (iy as usize) * ww;
                            let kr = wb + (ky as usize) * 3;
                            for kx in 0..3isize {
                                let ix = ox as isize + kx - 1;
                                if ix >= 0 && (ix as usize) < ww {
                                    let wi = kr + kx as usize;
                                    let xi = yoff + ix as usize;
                                    dw[wi] += dval * xr[xi];
                                    dxr[xi] += dval * w[wi];
                                }
                            }
                        }
                    }
                }
            }
            db[c] += sb;
        }
    }
}

fn pw1x1_fwd(x: &[f32], w: &[f32], bias: &[f32], out: &mut [f32], b: usize, cin: usize, cout: usize, hw: usize, n_threads: usize) {
    let in_s = cin * hw;
    let out_s = cout * hw;
    if n_threads > 1 && b >= 4 {
        out.par_chunks_mut(out_s).enumerate().for_each(|(bi, os)| {
            let xs = &x[bi * in_s..(bi + 1) * in_s];
            for co in 0..cout {
                let or = &mut os[co * hw..(co + 1) * hw];
                or.fill(bias[co]);
                for ci in 0..cin {
                    let wv = w[co * cin + ci];
                    let xr = &xs[ci * hw..(ci + 1) * hw];
                    for p in 0..hw { or[p] += wv * xr[p]; }
                }
            }
        });
    } else {
        for bi in 0..b {
            let xs = &x[bi * in_s..(bi + 1) * in_s];
            let os = &mut out[bi * out_s..(bi + 1) * out_s];
            for co in 0..cout {
                let or = &mut os[co * hw..(co + 1) * hw];
                or.fill(bias[co]);
                for ci in 0..cin {
                    let wv = w[co * cin + ci];
                    let xr = &xs[ci * hw..(ci + 1) * hw];
                    for p in 0..hw { or[p] += wv * xr[p]; }
                }
            }
        }
    }
}

fn pw1x1_bwd(dy: &[f32], x: &[f32], w: &[f32], dx: &mut [f32], dw: &mut [f32], db: &mut [f32], b: usize, cin: usize, cout: usize, hw: usize) {
    dx.fill(0.0);
    dw.fill(0.0);
    db.fill(0.0);
    let in_s = cin * hw;
    let out_s = cout * hw;
    for bi in 0..b {
        let xs = &x[bi * in_s..(bi + 1) * in_s];
        let dxs = &mut dx[bi * in_s..(bi + 1) * in_s];
        let dys = &dy[bi * out_s..(bi + 1) * out_s];
        for co in 0..cout {
            let dyr = &dys[co * hw..(co + 1) * hw];
            let mut sb = 0.0_f32;
            for &v in dyr { sb += v; }
            db[co] += sb;
            for ci in 0..cin {
                let xr = &xs[ci * hw..(ci + 1) * hw];
                let dxr = &mut dxs[ci * hw..(ci + 1) * hw];
                dw[co * cin + ci] += C::dot_f32(dyr, xr);
                let wv = w[co * cin + ci];
                for p in 0..hw { dxr[p] += wv * dyr[p]; }
            }
        }
    }
}

fn gelu_vec(x: &[f32], out: &mut [f32]) {
    for i in 0..x.len() { out[i] = C::gelu_tanh(x[i]); }
}

fn gelu_bwd_vec(dy: &[f32], x: &[f32], dx: &mut [f32]) {
    let k0 = 0.7978845608_f32;
    let k1 = 0.044715_f32;
    for i in 0..x.len() {
        let v = x[i];
        let c = k0 * (v + k1 * v * v * v);
        let th = c.tanh();
        let sech2 = 1.0_f32 - th * th;
        let dc = k0 * (1.0_f32 + 3.0_f32 * k1 * v * v);
        dx[i] = dy[i] * (0.5_f32 * (1.0_f32 + th) + 0.5_f32 * v * sech2 * dc);
    }
}

struct Param { w: Vec<f32>, m: Vec<f32>, v: Vec<f32> }
impl Param {
    fn new(w: Vec<f32>) -> Self { let n = w.len(); Self { w, m: vec![0.0; n], v: vec![0.0; n] } }
    fn step(&mut self, g: &[f32], lr: f32, wd: f32, step: usize) { C::adamw_step(&mut self.w, g, &mut self.m, &mut self.v, lr, wd, step); }
}

struct DWBlock { ch: usize, dw_w: Param, dw_b: Param, pw1_w: Param, pw1_b: Param, pw2_w: Param, pw2_b: Param }
struct DWCache { x: Vec<f32>, dw: Vec<f32>, p1: Vec<f32>, a1: Vec<f32> }

impl DWBlock {
    fn new(ch: usize, seed: u64) -> Self {
        let sc = (ch as f32 / 32.0_f32).sqrt();
        Self {
            ch,
            dw_w: Param::new(C::init_uniform(ch * 9, 0.18, seed + 1)),
            dw_b: Param::new(C::init_uniform(ch, 0.01, seed + 2)),
            pw1_w: Param::new(C::init_uniform(ch * 2 * ch, 0.14 / sc, seed + 3)),
            pw1_b: Param::new(C::init_uniform(ch * 2, 0.01, seed + 4)),
            pw2_w: Param::new(C::init_uniform(ch * ch * 2, 0.10 / sc, seed + 5)),
            pw2_b: Param::new(C::init_uniform(ch, 0.01, seed + 6)),
        }
    }

    fn forward(&self, x: &[f32], b: usize, h: usize, ww: usize, n_threads: usize) -> (Vec<f32>, DWCache) {
        let hw = h * ww;
        let mut dw = vec![0.0_f32; b * self.ch * hw];
        dwconv3x3_fwd(x, &self.dw_w.w, &self.dw_b.w, &mut dw, b, self.ch, h, ww, n_threads);
        let mut p1 = vec![0.0_f32; b * self.ch * 2 * hw];
        pw1x1_fwd(&dw, &self.pw1_w.w, &self.pw1_b.w, &mut p1, b, self.ch, self.ch * 2, hw, n_threads);
        let mut a1 = vec![0.0_f32; p1.len()];
        gelu_vec(&p1, &mut a1);
        let mut p2 = vec![0.0_f32; b * self.ch * hw];
        pw1x1_fwd(&a1, &self.pw2_w.w, &self.pw2_b.w, &mut p2, b, self.ch * 2, self.ch, hw, n_threads);
        for i in 0..p2.len() { p2[i] = x[i] + 0.5_f32 * p2[i]; }
        (p2, DWCache { x: x.to_vec(), dw, p1, a1 })
    }

    fn backward_and_step(&mut self, dy: &[f32], c: &DWCache, b: usize, h: usize, ww: usize, lr: f32, wd: f32, step: usize) -> Vec<f32> {
        let hw = h * ww;
        let dp2: Vec<f32> = dy.iter().map(|&v| 0.5_f32 * v).collect();
        let mut da1 = vec![0.0_f32; c.a1.len()];
        let mut dpw2_w = vec![0.0_f32; self.pw2_w.w.len()];
        let mut dpw2_b = vec![0.0_f32; self.pw2_b.w.len()];
        pw1x1_bwd(&dp2, &c.a1, &self.pw2_w.w, &mut da1, &mut dpw2_w, &mut dpw2_b, b, self.ch * 2, self.ch, hw);

        let mut dp1 = vec![0.0_f32; c.p1.len()];
        gelu_bwd_vec(&da1, &c.p1, &mut dp1);

        let mut ddw = vec![0.0_f32; c.dw.len()];
        let mut dpw1_w = vec![0.0_f32; self.pw1_w.w.len()];
        let mut dpw1_b = vec![0.0_f32; self.pw1_b.w.len()];
        pw1x1_bwd(&dp1, &c.dw, &self.pw1_w.w, &mut ddw, &mut dpw1_w, &mut dpw1_b, b, self.ch, self.ch * 2, hw);

        let mut dx_br = vec![0.0_f32; c.x.len()];
        let mut ddw_w = vec![0.0_f32; self.dw_w.w.len()];
        let mut ddw_b = vec![0.0_f32; self.dw_b.w.len()];
        dwconv3x3_bwd(&ddw, &c.x, &self.dw_w.w, &mut dx_br, &mut ddw_w, &mut ddw_b, b, self.ch, h, ww);

        self.dw_w.step(&ddw_w, lr, wd, step);
        self.dw_b.step(&ddw_b, lr, wd, step);
        self.pw1_w.step(&dpw1_w, lr, wd, step);
        self.pw1_b.step(&dpw1_b, lr, wd, step);
        self.pw2_w.step(&dpw2_w, lr, wd, step);
        self.pw2_b.step(&dpw2_b, lr, wd, step);

        for i in 0..dx_br.len() { dx_br[i] += dy[i]; }
        dx_br
    }
}

struct ModernCNN2D {
    stem_w: Param, stem_b: Param,
    st1: Vec<DWBlock>,
    down_w: Param, down_b: Param,
    st2: Vec<DWBlock>,
    w_cls: Param, b_cls: Param,
}

impl ModernCNN2D {
    fn new() -> Self {
        Self {
            stem_w: Param::new(C::init_uniform(C1 * C0 * 9, 0.20, 0x801)),
            stem_b: Param::new(C::init_uniform(C1, 0.02, 0x802)),
            st1: vec![DWBlock::new(C1, 0x810), DWBlock::new(C1, 0x820)],
            down_w: Param::new(C::init_uniform(C2 * C1 * 9, 0.08, 0x830)),
            down_b: Param::new(C::init_uniform(C2, 0.02, 0x831)),
            st2: vec![DWBlock::new(C2, 0x840), DWBlock::new(C2, 0x850)],
            w_cls: Param::new(C::init_uniform(N_CLS * C2, 0.12, 0x8F0)),
            b_cls: Param::new(C::init_uniform(N_CLS, 0.02, 0x8F1)),
        }
    }

    fn forward_infer(&self, x: &[f32], b: usize, logits: &mut [f32], n_threads: usize) {
        let mut s0 = vec![0.0_f32; b * C1 * 16 * 16];
        conv2d_3x3_s2_fwd(x, &self.stem_w.w, &self.stem_b.w, &mut s0, b, C0, C1, IMG_H, IMG_W, n_threads);
        let mut h = vec![0.0_f32; s0.len()];
        gelu_vec(&s0, &mut h);
        for blk in &self.st1 { let (nh, _) = blk.forward(&h, b, 16, 16, n_threads); h = nh; }
        let mut d0 = vec![0.0_f32; b * C2 * 8 * 8];
        conv2d_3x3_s2_fwd(&h, &self.down_w.w, &self.down_b.w, &mut d0, b, C1, C2, 16, 16, n_threads);
        let mut h2 = vec![0.0_f32; d0.len()];
        gelu_vec(&d0, &mut h2);
        for blk in &self.st2 { let (nh, _) = blk.forward(&h2, b, 8, 8, n_threads); h2 = nh; }
        let mut pooled = vec![0.0_f32; b * C2];
        let inv_hw = 1.0_f32 / 64.0_f32;
        for bi in 0..b {
            for c in 0..C2 {
                let mut s = 0.0_f32;
                let base = (bi * C2 + c) * 64;
                for p in 0..64 { s += h2[base + p]; }
                pooled[bi * C2 + c] = s * inv_hw;
            }
        }
        C::gemm_nt(&pooled, &self.w_cls.w, Some(&self.b_cls.w), logits, b, C2, N_CLS, n_threads);
    }

    fn train_step(&mut self, x: &[f32], targets: &[usize], step: usize, n_threads: usize) -> f64 {
        let b = TRAIN_B;
        let mut s0 = vec![0.0_f32; b * C1 * 16 * 16];
        conv2d_3x3_s2_fwd(x, &self.stem_w.w, &self.stem_b.w, &mut s0, b, C0, C1, IMG_H, IMG_W, n_threads);
        let mut h = vec![0.0_f32; s0.len()];
        gelu_vec(&s0, &mut h);
        let mut c1 = Vec::with_capacity(2);
        for blk in &self.st1 { let (nh, cc) = blk.forward(&h, b, 16, 16, n_threads); h = nh; c1.push(cc); }
        let h_before_down = h;
        let mut d0 = vec![0.0_f32; b * C2 * 8 * 8];
        conv2d_3x3_s2_fwd(&h_before_down, &self.down_w.w, &self.down_b.w, &mut d0, b, C1, C2, 16, 16, n_threads);
        let mut h2 = vec![0.0_f32; d0.len()];
        gelu_vec(&d0, &mut h2);
        let mut c2 = Vec::with_capacity(2);
        for blk in &self.st2 { let (nh, cc) = blk.forward(&h2, b, 8, 8, n_threads); h2 = nh; c2.push(cc); }

        let mut pooled = vec![0.0_f32; b * C2];
        let inv_hw = 1.0_f32 / 64.0_f32;
        for bi in 0..b {
            for c in 0..C2 {
                let mut s = 0.0_f32;
                let base = (bi * C2 + c) * 64;
                for p in 0..64 { s += h2[base + p]; }
                pooled[bi * C2 + c] = s * inv_hw;
            }
        }
        let mut logits = vec![0.0_f32; b * N_CLS];
        C::gemm_nt(&pooled, &self.w_cls.w, Some(&self.b_cls.w), &mut logits, b, C2, N_CLS, n_threads);

        let mut dlogits = vec![0.0_f32; b * N_CLS];
        let mut loss = 0.0_f64;
        let inv_b = 1.0_f32 / (b as f32);
        for i in 0..b {
            let row = &logits[i * N_CLS..(i + 1) * N_CLS];
            let drow = &mut dlogits[i * N_CLS..(i + 1) * N_CLS];
            let mut mx = row[0];
            for j in 1..N_CLS { if row[j] > mx { mx = row[j]; } }
            let mut s = 0.0_f32;
            for j in 0..N_CLS { let e = (row[j] - mx).exp(); drow[j] = e; s += e; }
            let inv_s = 1.0_f32 / s;
            for j in 0..N_CLS {
                let p = drow[j] * inv_s;
                if j == targets[i] { loss -= (p as f64).max(1e-12).ln(); drow[j] = (p - 1.0_f32) * inv_b; }
                else { drow[j] = p * inv_b; }
            }
        }
        loss /= b as f64;

        let lr = 2e-3_f32;
        let wd = 1e-3_f32;
        let mut dw_cls = vec![0.0_f32; N_CLS * C2];
        C::gemm_tn(&dlogits, &pooled, &mut dw_cls, N_CLS, b, C2, n_threads);
        let mut db_cls = vec![0.0_f32; N_CLS];
        for i in 0..b { for j in 0..N_CLS { db_cls[j] += dlogits[i * N_CLS + j]; } }
        let mut dpooled = vec![0.0_f32; b * C2];
        C::gemm(&dlogits, &self.w_cls.w, None, &mut dpooled, b, N_CLS, C2, n_threads);

        let mut dh = vec![0.0_f32; b * C2 * 64];
        for bi in 0..b {
            for c in 0..C2 {
                dh[(bi * C2 + c) * 64..(bi * C2 + c + 1) * 64].fill(dpooled[bi * C2 + c] * inv_hw);
            }
        }
        for idx in (0..2).rev() {
            dh = self.st2[idx].backward_and_step(&dh, &c2[idx], b, 8, 8, lr, wd, step);
        }
        let mut dd0 = vec![0.0_f32; dh.len()];
        gelu_bwd_vec(&dh, &d0, &mut dd0);
        let mut dh1 = vec![0.0_f32; h_before_down.len()];
        let mut ddown_w = vec![0.0_f32; self.down_w.w.len()];
        let mut ddown_b = vec![0.0_f32; C2];
        conv2d_3x3_s2_bwd(&dd0, &h_before_down, &self.down_w.w, &mut dh1, &mut ddown_w, &mut ddown_b, b, C1, C2, 16, 16);
        self.down_w.step(&ddown_w, lr, wd, step);
        self.down_b.step(&ddown_b, lr, wd, step);

        for idx in (0..2).rev() {
            dh1 = self.st1[idx].backward_and_step(&dh1, &c1[idx], b, 16, 16, lr, wd, step);
        }
        let mut ds0 = vec![0.0_f32; dh1.len()];
        gelu_bwd_vec(&dh1, &s0, &mut ds0);
        let mut dx_dummy = vec![0.0_f32; x.len()];
        let mut dstem_w = vec![0.0_f32; self.stem_w.w.len()];
        let mut dstem_b = vec![0.0_f32; C1];
        conv2d_3x3_s2_bwd(&ds0, x, &self.stem_w.w, &mut dx_dummy, &mut dstem_w, &mut dstem_b, b, C0, C1, IMG_H, IMG_W);
        self.stem_w.step(&dstem_w, lr, wd, step);
        self.stem_b.step(&dstem_b, lr, wd, step);
        self.w_cls.step(&dw_cls, lr, wd, step);
        self.b_cls.step(&db_cls, lr, wd, step);
        loss
    }
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0; let mut bv = row[0];
    for i in 1..row.len() { if row[i] > bv { bv = row[i]; best = i; } }
    best
}

fn main() {
    let n_threads = C::get_threads();
    C::init_rayon(n_threads);

    let mut model = ModernCNN2D::new();
    let x_b1 = C::init_uniform(B1_N * C0 * IMG_H * IMG_W, 1.0, 0x901);
    let x_batch = C::init_uniform(BATCH_B * C0 * IMG_H * IMG_W, 1.0, 0x902);
    let x_train = C::init_uniform(TRAIN_B * C0 * IMG_H * IMG_W, 1.0, 0x903);
    let y_train: Vec<usize> = (0..TRAIN_B).map(|i| (i * 3 + 2) % N_CLS).collect();

    let t0 = Instant::now();
    let mut b1_lat_us = Vec::with_capacity(B1_N);
    let mut exact_hash: u64 = 0xCBF29CE484222325;
    let mut log1 = vec![0.0_f32; N_CLS];
    let img_sz = C0 * IMG_H * IMG_W;
    for i in 0..B1_N {
        let ts = Instant::now();
        model.forward_infer(&x_b1[i * img_sz..(i + 1) * img_sz], 1, &mut log1, n_threads);
        b1_lat_us.push(ts.elapsed().as_secs_f64() * 1_000_000.0);
        exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&log1) as u64);
    }

    let tb = Instant::now();
    let mut logb = vec![0.0_f32; BATCH_B * N_CLS];
    for _ in 0..BATCH_REPS { model.forward_infer(&x_batch, BATCH_B, &mut logb, n_threads); }
    let batch_ms = tb.elapsed().as_secs_f64() * 1000.0;
    for i in 0..BATCH_B { exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&logb[i * N_CLS..(i + 1) * N_CLS]) as u64); }
    let batch_norm = C::l2_norm_f64(&logb);

    let tt = Instant::now();
    let mut loss_init = 0.0_f64;
    let mut loss_final = 0.0_f64;
    for step in 1..=TRAIN_STEPS {
        let loss = model.train_step(&x_train, &y_train, step, n_threads);
        if step == 1 { loss_init = loss; }
        loss_final = loss;
    }
    let train_ms = tt.elapsed().as_secs_f64() * 1000.0;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let exact_str = format!("{exact_hash:016x}");
    let chk = C::format_validation(&exact_str, loss_init, loss_final, batch_norm);
    let throughput = ((BATCH_B * BATCH_REPS) as f64) / (batch_ms / 1000.0);
    let p50 = C::percentile_us(&mut b1_lat_us, 50.0);
    let p99 = C::percentile_us(&mut b1_lat_us, 99.0);
    C::print_result("ex06_cnn2d_convnext", n_threads, elapsed_ms, &chk, p50, p99, batch_ms, train_ms, throughput, "images/s");
}
