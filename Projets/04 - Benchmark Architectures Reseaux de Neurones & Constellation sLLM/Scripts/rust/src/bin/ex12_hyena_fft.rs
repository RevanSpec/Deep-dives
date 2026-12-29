//! EX12 — Hyena / Long-Conv FFT (Cooley-Tukey Radix-2 natif) (Rust natif : AVX2 + Rayon).

use lab04_nn as C;
use rayon::prelude::*;
use std::time::Instant;

const N_LAYERS: usize = 4;
const D: usize = 128;
const L: usize = 1024;
const N_FFT: usize = 2048;
const N_CLS: usize = 16;
const B1_N: usize = 16;
const BATCH_B: usize = 8;
const BATCH_REPS: usize = 2;
const EPS: f32 = 1e-5;
const TWO_PI: f64 = 6.28318530717958647692;

struct FftTables {
    bitrev: Vec<usize>,
    tw_fwd_re: Vec<f32>,
    tw_fwd_im: Vec<f32>,
    tw_inv_re: Vec<f32>,
    tw_inv_im: Vec<f32>,
}

impl FftTables {
    fn new(n: usize) -> Self {
        let logn = n.trailing_zeros() as usize;
        let mut bitrev = vec![0usize; n];
        for i in 0..n {
            let mut x = i;
            let mut r = 0usize;
            for _ in 0..logn {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            bitrev[i] = r;
        }
        let half = n / 2;
        let mut tw_fwd_re = vec![0.0_f32; half];
        let mut tw_fwd_im = vec![0.0_f32; half];
        let mut tw_inv_re = vec![0.0_f32; half];
        let mut tw_inv_im = vec![0.0_f32; half];
        for k in 0..half {
            let ang = -TWO_PI * (k as f64) / (n as f64);
            let c = ang.cos() as f32;
            let s = ang.sin() as f32;
            tw_fwd_re[k] = c;
            tw_fwd_im[k] = s;
            tw_inv_re[k] = c;
            tw_inv_im[k] = -s;
        }
        Self { bitrev, tw_fwd_re, tw_fwd_im, tw_inv_re, tw_inv_im }
    }

    fn fft_inplace(&self, re: &mut [f32], im: &mut [f32], inverse: bool) {
        let n = N_FFT;
        for i in 0..n {
            let j = self.bitrev[i];
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let (tw_re, tw_im) = if inverse { (&self.tw_inv_re, &self.tw_inv_im) } else { (&self.tw_fwd_re, &self.tw_fwd_im) };
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let step = n / len;
            let mut i = 0usize;
            while i < n {
                for j in 0..half {
                    let wr = tw_re[j * step];
                    let wi = tw_im[j * step];
                    let u_r = re[i + j];
                    let u_i = im[i + j];
                    let v_r = re[i + j + half];
                    let v_i = im[i + j + half];
                    let t_r = wr * v_r - wi * v_i;
                    let t_i = wr * v_i + wi * v_r;
                    re[i + j] = u_r + t_r;
                    im[i + j] = u_i + t_i;
                    re[i + j + half] = u_r - t_r;
                    im[i + j + half] = u_i - t_i;
                }
                i += len;
            }
            len <<= 1;
        }
        if inverse {
            let inv_n = 1.0_f32 / (n as f32);
            for i in 0..n {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }
}

struct HyenaLayer {
    gamma: Vec<f32>,
    w_proj: Vec<f32>,  // [3D, D]
    w_short: Vec<f32>, // [3D, 3]
    h_re: Vec<f32>,    // [D, N_FFT]
    h_im: Vec<f32>,    // [D, N_FFT]
    w_out: Vec<f32>,   // [D, D]
}

impl HyenaLayer {
    fn new(idx: usize, tbl: &FftTables) -> Self {
        let base = 0x1410 + (idx as u64) * 32;
        let w_proj = C::init_uniform(3 * D * D, 0.10, base + 1);
        let w_short = C::init_uniform(3 * D * 3, 0.30, base + 2);
        let decays: Vec<f32> = C::init_uniform(D, 0.04, base + 3).iter().map(|&v| v.abs() + 0.01_f32).collect();
        let freqs = C::init_uniform(D, 0.15, base + 4);
        let amps = C::init_uniform(D, 0.12, base + 5);
        let mut h_re = vec![0.0_f32; D * N_FFT];
        let mut h_im = vec![0.0_f32; D * N_FFT];
        for c in 0..D {
            let off = c * N_FFT;
            for t in 0..L {
                let tf = t as f32;
                h_re[off + t] = (-decays[c] * tf).exp() * (freqs[c] * tf).cos() * amps[c];
            }
            tbl.fft_inplace(&mut h_re[off..off + N_FFT], &mut h_im[off..off + N_FFT], false);
        }
        Self {
            gamma: vec![1.0; D],
            w_proj,
            w_short,
            h_re,
            h_im,
            w_out: C::init_uniform(D * D, 0.08, base + 6),
        }
    }

    fn forward_sample(&self, xs: &[f32], out_s: &mut [f32], tbl: &FftTables) {
        // xs: [D, L]
        let mut u = vec![0.0_f32; D * L];
        let inv_d = 1.0_f32 / (D as f32);
        for t in 0..L {
            let mut ss = 0.0_f32;
            for c in 0..D { let v = xs[c * L + t]; ss += v * v; }
            let r = 1.0_f32 / (ss * inv_d + EPS).sqrt();
            for c in 0..D { u[c * L + t] = xs[c * L + t] * r * self.gamma[c]; }
        }
        let mut proj = vec![0.0_f32; 3 * D * L];
        for co in 0..3 * D {
            let or = &mut proj[co * L..(co + 1) * L];
            for ci in 0..D {
                C::axpy_f32(self.w_proj[co * D + ci], &u[ci * L..(ci + 1) * L], or);
            }
        }
        let mut sc = vec![0.0_f32; 3 * D * L];
        for c in 0..3 * D {
            let w0 = self.w_short[c * 3];
            let w1 = self.w_short[c * 3 + 1];
            let w2 = self.w_short[c * 3 + 2];
            let pr = &proj[c * L..(c + 1) * L];
            let sr = &mut sc[c * L..(c + 1) * L];
            C::axpy_f32(w0, pr, sr);
            C::axpy_f32(w1, &pr[..L - 1], &mut sr[1..L]);
            C::axpy_f32(w2, &pr[..L - 2], &mut sr[2..L]);
        }

        let mut y = vec![0.0_f32; D * L];
        let mut re = vec![0.0_f32; N_FFT];
        let mut im = vec![0.0_f32; N_FFT];
        for c in 0..D {
            let vr = &sc[c * L..(c + 1) * L];
            let x1r = &sc[(D + c) * L..(D + c + 1) * L];
            let x2r = &sc[(2 * D + c) * L..(2 * D + c + 1) * L];
            for t in 0..L { re[t] = vr[t] * x1r[t]; }
            for t in L..N_FFT { re[t] = 0.0; }
            im.fill(0.0);
            tbl.fft_inplace(&mut re, &mut im, false);
            let h_off = c * N_FFT;
            for k in 0..N_FFT {
                let ar = re[k]; let ai = im[k];
                let br = self.h_re[h_off + k]; let bi = self.h_im[h_off + k];
                re[k] = ar * br - ai * bi;
                im[k] = ar * bi + ai * br;
            }
            tbl.fft_inplace(&mut re, &mut im, true);
            let yr = &mut y[c * L..(c + 1) * L];
            for t in 0..L { yr[t] = re[t] * x2r[t]; }
        }

        out_s.copy_from_slice(xs);
        for co in 0..D {
            let or = &mut out_s[co * L..(co + 1) * L];
            for ci in 0..D {
                C::axpy_f32(0.5_f32 * self.w_out[co * D + ci], &y[ci * L..(ci + 1) * L], or);
            }
        }
    }

    fn forward(&self, x: &[f32], b: usize, tbl: &FftTables, n_threads: usize) -> Vec<f32> {
        let s = D * L;
        let mut out = vec![0.0_f32; b * s];
        if n_threads > 1 && b >= 4 {
            out.par_chunks_mut(s).enumerate().for_each(|(bi, os)| {
                self.forward_sample(&x[bi * s..(bi + 1) * s], os, tbl);
            });
        } else {
            for bi in 0..b {
                self.forward_sample(&x[bi * s..(bi + 1) * s], &mut out[bi * s..(bi + 1) * s], tbl);
            }
        }
        out
    }
}

struct HyenaModel {
    tbl: FftTables,
    layers: Vec<HyenaLayer>,
    w_cls: Vec<f32>,
    b_cls: Vec<f32>,
}

impl HyenaModel {
    fn new() -> Self {
        let tbl = FftTables::new(N_FFT);
        let layers = (0..N_LAYERS).map(|i| HyenaLayer::new(i, &tbl)).collect();
        Self {
            tbl,
            layers,
            w_cls: C::init_uniform(N_CLS * D, 0.14, 0x14F0),
            b_cls: C::init_uniform(N_CLS, 0.02, 0x14F1),
        }
    }

    fn forward(&self, x: &[f32], b: usize, logits: &mut [f32], n_threads: usize) {
        let mut h = x.to_vec();
        for lyr in &self.layers {
            h = lyr.forward(&h, b, &self.tbl, n_threads);
        }
        let mut pooled = vec![0.0_f32; b * D];
        let inv_l = 1.0_f32 / (L as f32);
        for bi in 0..b {
            for c in 0..D {
                let mut s = 0.0_f32;
                let base = (bi * D + c) * L;
                for t in 0..L { s += h[base + t]; }
                pooled[bi * D + c] = s * inv_l;
            }
        }
        C::gemm_nt(&pooled, &self.w_cls, Some(&self.b_cls), logits, b, D, N_CLS, n_threads);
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

    let model = HyenaModel::new();
    let x_b1 = C::init_uniform(B1_N * D * L, 1.0, 0x1501);
    let x_batch = C::init_uniform(BATCH_B * D * L, 1.0, 0x1502);

    let t0 = Instant::now();
    let mut b1_lat_us = Vec::with_capacity(B1_N);
    let mut exact_hash: u64 = 0xCBF29CE484222325;
    let mut log1 = vec![0.0_f32; N_CLS];
    for i in 0..B1_N {
        let ts = Instant::now();
        model.forward(&x_b1[i * D * L..(i + 1) * D * L], 1, &mut log1, n_threads);
        b1_lat_us.push(ts.elapsed().as_secs_f64() * 1_000_000.0);
        exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&log1) as u64);
    }

    let tb = Instant::now();
    let mut logb = vec![0.0_f32; BATCH_B * N_CLS];
    for _ in 0..BATCH_REPS { model.forward(&x_batch, BATCH_B, &mut logb, n_threads); }
    let batch_ms = tb.elapsed().as_secs_f64() * 1000.0;
    for i in 0..BATCH_B { exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&logb[i * N_CLS..(i + 1) * N_CLS]) as u64); }

    let v0 = C::l2_norm_f64(&log1);
    let mut sum_b = 0.0_f64;
    for &v in &logb { sum_b += v as f64; }
    let v1 = sum_b / (logb.len() as f64);
    let v2 = C::l2_norm_f64(&logb);

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let exact_str = format!("{exact_hash:016x}");
    let chk = C::format_validation(&exact_str, v0, v1, v2);
    let throughput = ((BATCH_B * BATCH_REPS * L) as f64) / (batch_ms / 1000.0);
    let p50 = C::percentile_us(&mut b1_lat_us, 50.0);
    let p99 = C::percentile_us(&mut b1_lat_us, 99.0);
    C::print_result("ex12_hyena_fft", n_threads, elapsed_ms, &chk, p50, p99, batch_ms, 0.0, throughput, "tok/s");
}
