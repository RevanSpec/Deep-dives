//! EX16 — Cross-Attention / Perceiver IO (L_in=256 -> M=32 Latents -> 16 Outputs) (Rust natif).

use lab04_nn as C;
use rayon::prelude::*;
use std::time::Instant;

const L_IN: usize = 256;
const D_IN: usize = 128;
const M_LAT: usize = 32;
const D: usize = 192;
const N_HEADS: usize = 4;
const HD: usize = D / N_HEADS;
const FFN: usize = 384;
const N_OUT: usize = 16;
const B1_N: usize = 32;
const BATCH_B: usize = 16;
const BATCH_REPS: usize = 4;
const EPS: f32 = 1e-5;

fn rmsnorm_rows(x: &[f32], gamma: &[f32], out: &mut [f32], rows: usize, dim: usize) {
    for r in 0..rows {
        C::rms_norm_row(&x[r * dim..(r + 1) * dim], gamma, &mut out[r * dim..(r + 1) * dim], EPS);
    }
}

fn mha_cross_sample(q: &[f32], k: &[f32], v: &[f32], out: &mut [f32], lq: usize, lkv: usize) {
    let scale = 1.0_f32 / (HD as f32).sqrt();
    let mut scores = vec![0.0_f32; lkv];
    for h in 0..N_HEADS {
        let ho = h * HD;
        for ti in 0..lq {
            let qr = &q[ti * D + ho..ti * D + ho + HD];
            let mut mx = f32::NEG_INFINITY;
            for tj in 0..lkv {
                let s = C::dot_f32(qr, &k[tj * D + ho..tj * D + ho + HD]) * scale;
                scores[tj] = s;
                if s > mx { mx = s; }
            }
            let mut es = 0.0_f32;
            for tj in 0..lkv { let e = (scores[tj] - mx).exp(); scores[tj] = e; es += e; }
            let inv = 1.0_f32 / es;
            let or = &mut out[ti * D + ho..ti * D + ho + HD];
            or.fill(0.0);
            for tj in 0..lkv {
                C::axpy_f32(scores[tj] * inv, &v[tj * D + ho..tj * D + ho + HD], or);
            }
        }
    }
}

fn mha_cross_fwd(q: &[f32], k: &[f32], v: &[f32], out: &mut [f32], b: usize, lq: usize, lkv: usize, n_threads: usize) {
    let qs = lq * D;
    let ks = lkv * D;
    if n_threads > 1 && b >= 4 && lq * lkv >= 2048 {
        out.par_chunks_mut(qs).enumerate().for_each(|(bi, os)| {
            mha_cross_sample(&q[bi * qs..(bi + 1) * qs], &k[bi * ks..(bi + 1) * ks], &v[bi * ks..(bi + 1) * ks], os, lq, lkv);
        });
    } else {
        for bi in 0..b {
            mha_cross_sample(&q[bi * qs..(bi + 1) * qs], &k[bi * ks..(bi + 1) * ks], &v[bi * ks..(bi + 1) * ks], &mut out[bi * qs..(bi + 1) * qs], lq, lkv);
        }
    }
}

struct SABlock { g1: Vec<f32>, wq: Vec<f32>, wk: Vec<f32>, wv: Vec<f32>, wo: Vec<f32>, g2: Vec<f32>, w1: Vec<f32>, w2: Vec<f32> }

struct PerceiverIO {
    latents: Vec<f32>,
    out_queries: Vec<f32>,
    enc_gq: Vec<f32>, enc_gk: Vec<f32>,
    enc_wq: Vec<f32>, enc_wk: Vec<f32>, enc_wv: Vec<f32>, enc_wo: Vec<f32>,
    enc_gf: Vec<f32>, enc_w1: Vec<f32>, enc_w2: Vec<f32>,
    sa_blocks: Vec<SABlock>,
    dec_gq: Vec<f32>, dec_gk: Vec<f32>,
    dec_wq: Vec<f32>, dec_wk: Vec<f32>, dec_wv: Vec<f32>, dec_wo: Vec<f32>,
    w_readout: Vec<f32>,
}

impl PerceiverIO {
    fn new() -> Self {
        let mut sa_blocks = Vec::with_capacity(2);
        for idx in 0..2 {
            let base = 0x2230 + (idx as u64) * 16;
            sa_blocks.push(SABlock {
                g1: vec![1.0; D],
                wq: C::init_uniform(D * D, 0.08, base + 1),
                wk: C::init_uniform(D * D, 0.08, base + 2),
                wv: C::init_uniform(D * D, 0.08, base + 3),
                wo: C::init_uniform(D * D, 0.07, base + 4),
                g2: vec![1.0; D],
                w1: C::init_uniform(FFN * D, 0.08, base + 5),
                w2: C::init_uniform(D * FFN, 0.07, base + 6),
            });
        }
        Self {
            latents: C::init_uniform(M_LAT * D, 0.4, 0x2201),
            out_queries: C::init_uniform(N_OUT * D, 0.4, 0x2202),
            enc_gq: vec![1.0; D], enc_gk: vec![1.0; D_IN],
            enc_wq: C::init_uniform(D * D, 0.08, 0x2210),
            enc_wk: C::init_uniform(D * D_IN, 0.10, 0x2211),
            enc_wv: C::init_uniform(D * D_IN, 0.10, 0x2212),
            enc_wo: C::init_uniform(D * D, 0.07, 0x2213),
            enc_gf: vec![1.0; D],
            enc_w1: C::init_uniform(FFN * D, 0.08, 0x2214),
            enc_w2: C::init_uniform(D * FFN, 0.07, 0x2215),
            sa_blocks,
            dec_gq: vec![1.0; D], dec_gk: vec![1.0; D],
            dec_wq: C::init_uniform(D * D, 0.08, 0x2260),
            dec_wk: C::init_uniform(D * D, 0.08, 0x2261),
            dec_wv: C::init_uniform(D * D, 0.08, 0x2262),
            dec_wo: C::init_uniform(D * D, 0.07, 0x2263),
            w_readout: C::init_uniform(D, 0.15, 0x2270),
        }
    }

    fn forward(&self, x: &[f32], b: usize, logits: &mut [f32], n_threads: usize) -> Vec<f32> {
        let bm = b * M_LAT;
        let bl = b * L_IN;
        let mut z = vec![0.0_f32; bm * D];
        for bi in 0..b { z[bi * M_LAT * D..(bi + 1) * M_LAT * D].copy_from_slice(&self.latents); }

        let mut zq = vec![0.0_f32; bm * D];
        let mut xk = vec![0.0_f32; bl * D_IN];
        rmsnorm_rows(&z, &self.enc_gq, &mut zq, bm, D);
        rmsnorm_rows(x, &self.enc_gk, &mut xk, bl, D_IN);

        let mut q = vec![0.0_f32; bm * D];
        let mut k = vec![0.0_f32; bl * D];
        let mut v = vec![0.0_f32; bl * D];
        C::gemm_nt(&zq, &self.enc_wq, None, &mut q, bm, D, D, n_threads);
        C::gemm_nt(&xk, &self.enc_wk, None, &mut k, bl, D_IN, D, n_threads);
        C::gemm_nt(&xk, &self.enc_wv, None, &mut v, bl, D_IN, D, n_threads);

        let mut ca = vec![0.0_f32; bm * D];
        mha_cross_fwd(&q, &k, &v, &mut ca, b, M_LAT, L_IN, n_threads);
        let mut delta = vec![0.0_f32; bm * D];
        C::gemm_nt(&ca, &self.enc_wo, None, &mut delta, bm, D, D, n_threads);
        for i in 0..bm * D { z[i] += delta[i]; }

        let mut ff1 = vec![0.0_f32; bm * FFN];
        rmsnorm_rows(&z, &self.enc_gf, &mut zq, bm, D);
        C::gemm_nt(&zq, &self.enc_w1, None, &mut ff1, bm, D, FFN, n_threads);
        for val in &mut ff1 { *val = C::gelu_tanh(*val); }
        C::gemm_nt(&ff1, &self.enc_w2, None, &mut delta, bm, FFN, D, n_threads);
        for i in 0..bm * D { z[i] += delta[i]; }

        let mut ks = vec![0.0_f32; bm * D];
        let mut vs = vec![0.0_f32; bm * D];
        for blk in &self.sa_blocks {
            rmsnorm_rows(&z, &blk.g1, &mut zq, bm, D);
            C::gemm_nt(&zq, &blk.wq, None, &mut q, bm, D, D, n_threads);
            C::gemm_nt(&zq, &blk.wk, None, &mut ks, bm, D, D, n_threads);
            C::gemm_nt(&zq, &blk.wv, None, &mut vs, bm, D, D, n_threads);
            mha_cross_fwd(&q, &ks, &vs, &mut ca, b, M_LAT, M_LAT, n_threads);
            C::gemm_nt(&ca, &blk.wo, None, &mut delta, bm, D, D, n_threads);
            for i in 0..bm * D { z[i] += delta[i]; }

            rmsnorm_rows(&z, &blk.g2, &mut zq, bm, D);
            C::gemm_nt(&zq, &blk.w1, None, &mut ff1, bm, D, FFN, n_threads);
            for val in &mut ff1 { *val = C::gelu_tanh(*val); }
            C::gemm_nt(&ff1, &blk.w2, None, &mut delta, bm, FFN, D, n_threads);
            for i in 0..bm * D { z[i] += delta[i]; }
        }

        let bo = b * N_OUT;
        let mut oq = vec![0.0_f32; bo * D];
        for bi in 0..b { oq[bi * N_OUT * D..(bi + 1) * N_OUT * D].copy_from_slice(&self.out_queries); }
        let mut oqn = vec![0.0_f32; bo * D];
        rmsnorm_rows(&oq, &self.dec_gq, &mut oqn, bo, D);
        rmsnorm_rows(&z, &self.dec_gk, &mut zq, bm, D);
        let mut qd = vec![0.0_f32; bo * D];
        C::gemm_nt(&oqn, &self.dec_wq, None, &mut qd, bo, D, D, n_threads);
        C::gemm_nt(&zq, &self.dec_wk, None, &mut ks, bm, D, D, n_threads);
        C::gemm_nt(&zq, &self.dec_wv, None, &mut vs, bm, D, D, n_threads);
        let mut cad = vec![0.0_f32; bo * D];
        mha_cross_fwd(&qd, &ks, &vs, &mut cad, b, N_OUT, M_LAT, n_threads);
        let mut dec = vec![0.0_f32; bo * D];
        C::gemm_nt(&cad, &self.dec_wo, None, &mut dec, bo, D, D, n_threads);
        for i in 0..bo * D { dec[i] += oq[i]; }
        for r in 0..bo {
            logits[r] = C::dot_f32(&dec[r * D..(r + 1) * D], &self.w_readout);
        }
        z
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

    let model = PerceiverIO::new();
    let x_b1 = C::init_uniform(B1_N * L_IN * D_IN, 0.9, 0x2301);
    let x_batch = C::init_uniform(BATCH_B * L_IN * D_IN, 0.9, 0x2302);

    let t0 = Instant::now();
    let mut b1_lat_us = Vec::with_capacity(B1_N);
    let mut exact_hash: u64 = 0xCBF29CE484222325;
    let mut log1 = vec![0.0_f32; N_OUT];
    let mut z_last = Vec::new();
    for i in 0..B1_N {
        let ts = Instant::now();
        z_last = model.forward(&x_b1[i * L_IN * D_IN..(i + 1) * L_IN * D_IN], 1, &mut log1, n_threads);
        b1_lat_us.push(ts.elapsed().as_secs_f64() * 1_000_000.0);
        exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&log1) as u64);
    }

    let tb = Instant::now();
    let mut logb = vec![0.0_f32; BATCH_B * N_OUT];
    for _ in 0..BATCH_REPS { let _ = model.forward(&x_batch, BATCH_B, &mut logb, n_threads); }
    let batch_ms = tb.elapsed().as_secs_f64() * 1000.0;
    for i in 0..BATCH_B { exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&logb[i * N_OUT..(i + 1) * N_OUT]) as u64); }

    let v0 = C::l2_norm_f64(&z_last);
    let mut sb = 0.0_f64;
    for &v in &logb { sb += v as f64; }
    let v1 = sb / (logb.len() as f64);
    let v2 = C::l2_norm_f64(&logb);

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let exact_str = format!("{exact_hash:016x}");
    let chk = C::format_validation(&exact_str, v0, v1, v2);
    let throughput = ((BATCH_B * BATCH_REPS) as f64) / (batch_ms / 1000.0);
    let p50 = C::percentile_us(&mut b1_lat_us, 50.0);
    let p99 = C::percentile_us(&mut b1_lat_us, 99.0);
    C::print_result("ex16_perceiver_cross_attn", n_threads, elapsed_ms, &chk, p50, p99, batch_ms, 0.0, throughput, "samples/s");
}
