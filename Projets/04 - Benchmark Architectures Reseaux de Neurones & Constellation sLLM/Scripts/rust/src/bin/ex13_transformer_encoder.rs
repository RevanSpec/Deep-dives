//! EX13 — Transformer Encodeur (BERT / MiniLM + LoRA r=8) (Rust natif : AVX2 + Rayon).

use lab04_nn as C;
use rayon::prelude::*;
use std::time::Instant;

const N_LAYERS: usize = 4;
const D: usize = 256;
const N_HEADS: usize = 4;
const HD: usize = D / N_HEADS;
const FFN: usize = 512;
const N_CLS: usize = 16;
const L_INF: usize = 64;
const B1_N: usize = 32;
const BATCH_B: usize = 16;
const BATCH_REPS: usize = 2;
const TRAIN_B: usize = 8;
const L_TRN: usize = 32;
const TRAIN_STEPS: usize = 6;
const LORA_R: usize = 8;
const LORA_SCALE: f32 = 2.0;
const EPS: f32 = 1e-5;

struct Param { w: Vec<f32>, m: Vec<f32>, v: Vec<f32> }
impl Param {
    fn new(w: Vec<f32>) -> Self { let n = w.len(); Self { w, m: vec![0.0; n], v: vec![0.0; n] } }
    fn step(&mut self, g: &[f32], lr: f32, wd: f32, step: usize) { C::adamw_step(&mut self.w, g, &mut self.m, &mut self.v, lr, wd, step); }
}

fn layernorm_bl(x: &[f32], gamma: &[f32], beta: &[f32], out: &mut [f32], rows: usize) {
    for r in 0..rows {
        C::layer_norm_row(&x[r * D..(r + 1) * D], gamma, beta, &mut out[r * D..(r + 1) * D], EPS);
    }
}

fn mha_bidir_sample(q: &[f32], k: &[f32], v: &[f32], out: &mut [f32], probs: &mut [f32], l: usize) {
    let scale = 1.0_f32 / (HD as f32).sqrt();
    for h in 0..N_HEADS {
        let ho = h * HD;
        let pb = h * l * l;
        for ti in 0..l {
            let qr = &q[ti * D + ho..ti * D + ho + HD];
            let pr = &mut probs[pb + ti * l..pb + (ti + 1) * l];
            let mut mx = f32::NEG_INFINITY;
            for tj in 0..l {
                let s = C::dot_f32(qr, &k[tj * D + ho..tj * D + ho + HD]) * scale;
                pr[tj] = s;
                if s > mx { mx = s; }
            }
            let mut es = 0.0_f32;
            for tj in 0..l { let e = (pr[tj] - mx).exp(); pr[tj] = e; es += e; }
            let inv = 1.0_f32 / es;
            for tj in 0..l { pr[tj] *= inv; }
            let or = &mut out[ti * D + ho..ti * D + ho + HD];
            or.fill(0.0);
            for tj in 0..l {
                C::axpy_f32(pr[tj], &v[tj * D + ho..tj * D + ho + HD], or);
            }
        }
    }
}

fn mha_bidir_fwd(q: &[f32], k: &[f32], v: &[f32], out: &mut [f32], probs: &mut [f32], b: usize, l: usize, n_threads: usize) {
    let s = l * D;
    let ps = N_HEADS * l * l;
    if n_threads > 1 && b >= 4 {
        out.par_chunks_mut(s).zip(probs.par_chunks_mut(ps)).enumerate().for_each(|(bi, (os, prs))| {
            mha_bidir_sample(&q[bi * s..(bi + 1) * s], &k[bi * s..(bi + 1) * s], &v[bi * s..(bi + 1) * s], os, prs, l);
        });
    } else {
        for bi in 0..b {
            mha_bidir_sample(
                &q[bi * s..(bi + 1) * s],
                &k[bi * s..(bi + 1) * s],
                &v[bi * s..(bi + 1) * s],
                &mut out[bi * s..(bi + 1) * s],
                &mut probs[bi * ps..(bi + 1) * ps],
                l,
            );
        }
    }
}

fn mha_bidir_bwd(d_out: &[f32], q: &[f32], k: &[f32], v: &[f32], probs: &[f32], b: usize, l: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut dq = vec![0.0_f32; b * l * D];
    let mut dk = vec![0.0_f32; b * l * D];
    let mut dv = vec![0.0_f32; b * l * D];
    let scale = 1.0_f32 / (HD as f32).sqrt();
    let s = l * D;
    let ps = N_HEADS * l * l;
    let mut d_probs = vec![0.0_f32; l];
    for bi in 0..b {
        for h in 0..N_HEADS {
            let ho = h * HD;
            let pb = bi * ps + h * l * l;
            for ti in 0..l {
                let dor = &d_out[bi * s + ti * D + ho..bi * s + ti * D + ho + HD];
                let mut dot_dp = 0.0_f32;
                for tj in 0..l {
                    let p = probs[pb + ti * l + tj];
                    let vr = &v[bi * s + tj * D + ho..bi * s + tj * D + ho + HD];
                    let dp = C::dot_f32(dor, vr);
                    C::axpy_f32(p, dor, &mut dv[bi * s + tj * D + ho..bi * s + tj * D + ho + HD]);
                    d_probs[tj] = dp;
                    dot_dp += p * dp;
                }
                for tj in 0..l {
                    let ds = probs[pb + ti * l + tj] * (d_probs[tj] - dot_dp) * scale;
                    let kr = &k[bi * s + tj * D + ho..bi * s + tj * D + ho + HD];
                    let qr = &q[bi * s + ti * D + ho..bi * s + ti * D + ho + HD];
                    C::axpy_f32(ds, kr, &mut dq[bi * s + ti * D + ho..bi * s + ti * D + ho + HD]);
                    C::axpy_f32(ds, qr, &mut dk[bi * s + tj * D + ho..bi * s + tj * D + ho + HD]);
                }
            }
        }
    }
    (dq, dk, dv)
}

struct EncCache { u2: Vec<f32>, q: Vec<f32>, k: Vec<f32>, v: Vec<f32>, probs: Vec<f32>, hq: Vec<f32>, hv: Vec<f32> }

struct EncLayer {
    g1: Vec<f32>, b1: Vec<f32>,
    wq: Vec<f32>, wk: Vec<f32>, wv: Vec<f32>, wo: Vec<f32>,
    g2: Vec<f32>, b2: Vec<f32>,
    w1: Vec<f32>, bf1: Vec<f32>, w2: Vec<f32>, bf2: Vec<f32>,
    has_lora: bool,
    aq: Param, bq: Param, av: Param, bv: Param,
}

impl EncLayer {
    fn new(idx: usize) -> Self {
        let base = 0x1610 + (idx as u64) * 32;
        let has_lora = idx >= 2;
        Self {
            g1: vec![1.0; D], b1: vec![0.0; D],
            wq: C::init_uniform(D * D, 0.08, base + 1),
            wk: C::init_uniform(D * D, 0.08, base + 2),
            wv: C::init_uniform(D * D, 0.08, base + 3),
            wo: C::init_uniform(D * D, 0.06, base + 4),
            g2: vec![1.0; D], b2: vec![0.0; D],
            w1: C::init_uniform(FFN * D, 0.08, base + 5),
            bf1: C::init_uniform(FFN, 0.01, base + 6),
            w2: C::init_uniform(D * FFN, 0.06, base + 7),
            bf2: C::init_uniform(D, 0.01, base + 8),
            has_lora,
            aq: Param::new(if has_lora { C::init_uniform(LORA_R * D, 0.05, base + 20) } else { Vec::new() }),
            bq: Param::new(if has_lora { vec![0.0; D * LORA_R] } else { Vec::new() }),
            av: Param::new(if has_lora { C::init_uniform(LORA_R * D, 0.05, base + 21) } else { Vec::new() }),
            bv: Param::new(if has_lora { vec![0.0; D * LORA_R] } else { Vec::new() }),
        }
    }

    fn forward(&self, x: &[f32], b: usize, l: usize, save_cache: bool, n_threads: usize) -> (Vec<f32>, Option<EncCache>) {
        let bl = b * l;
        let mut u = vec![0.0_f32; bl * D];
        layernorm_bl(x, &self.g1, &self.b1, &mut u, bl);
        let mut q = vec![0.0_f32; bl * D];
        let mut k = vec![0.0_f32; bl * D];
        let mut v = vec![0.0_f32; bl * D];
        C::gemm_nt(&u, &self.wq, None, &mut q, bl, D, D, n_threads);
        C::gemm_nt(&u, &self.wk, None, &mut k, bl, D, D, n_threads);
        C::gemm_nt(&u, &self.wv, None, &mut v, bl, D, D, n_threads);

        let mut hq = Vec::new();
        let mut hv = Vec::new();
        if self.has_lora {
            hq = vec![0.0_f32; bl * LORA_R];
            hv = vec![0.0_f32; bl * LORA_R];
            let mut dq_l = vec![0.0_f32; bl * D];
            let mut dv_l = vec![0.0_f32; bl * D];
            C::gemm_nt(&u, &self.aq.w, None, &mut hq, bl, D, LORA_R, n_threads);
            C::gemm_nt(&u, &self.av.w, None, &mut hv, bl, D, LORA_R, n_threads);
            C::gemm_nt(&hq, &self.bq.w, None, &mut dq_l, bl, LORA_R, D, n_threads);
            C::gemm_nt(&hv, &self.bv.w, None, &mut dv_l, bl, LORA_R, D, n_threads);
            for i in 0..bl * D { q[i] += LORA_SCALE * dq_l[i]; v[i] += LORA_SCALE * dv_l[i]; }
        }
        let mut attn_out = vec![0.0_f32; bl * D];
        let mut probs = vec![0.0_f32; b * N_HEADS * l * l];
        mha_bidir_fwd(&q, &k, &v, &mut attn_out, &mut probs, b, l, n_threads);
        let mut h = vec![0.0_f32; bl * D];
        C::gemm_nt(&attn_out, &self.wo, None, &mut h, bl, D, D, n_threads);
        for i in 0..bl * D { h[i] += x[i]; }

        let mut u_ffn = vec![0.0_f32; bl * D];
        layernorm_bl(&h, &self.g2, &self.b2, &mut u_ffn, bl);
        let mut ff1 = vec![0.0_f32; bl * FFN];
        C::gemm_nt(&u_ffn, &self.w1, Some(&self.bf1), &mut ff1, bl, D, FFN, n_threads);
        for val in &mut ff1 { *val = C::gelu_tanh(*val); }
        let mut ff2 = vec![0.0_f32; bl * D];
        C::gemm_nt(&ff1, &self.w2, Some(&self.bf2), &mut ff2, bl, FFN, D, n_threads);
        for i in 0..bl * D { h[i] += ff2[i]; }

        let cache = if save_cache { Some(EncCache { u2: u, q, k, v, probs, hq, hv }) } else { None };
        (h, cache)
    }
}

struct EncoderModel { layers: Vec<EncLayer>, gf: Vec<f32>, bf: Vec<f32>, w_cls: Param, b_cls: Param }

impl EncoderModel {
    fn new() -> Self {
        Self {
            layers: (0..N_LAYERS).map(EncLayer::new).collect(),
            gf: vec![1.0; D], bf: vec![0.0; D],
            w_cls: Param::new(C::init_uniform(N_CLS * D, 0.12, 0x16F0)),
            b_cls: Param::new(C::init_uniform(N_CLS, 0.02, 0x16F1)),
        }
    }

    fn forward_infer(&self, x: &[f32], b: usize, l: usize, logits: &mut [f32], n_threads: usize) {
        let mut h = x.to_vec();
        for lyr in &self.layers {
            let (nh, _) = lyr.forward(&h, b, l, false, n_threads);
            h = nh;
        }
        let mut hf = vec![0.0_f32; b * l * D];
        layernorm_bl(&h, &self.gf, &self.bf, &mut hf, b * l);
        let mut emb = vec![0.0_f32; b * D];
        let inv_l = 1.0_f32 / (l as f32);
        for bi in 0..b {
            let er = &mut emb[bi * D..(bi + 1) * D];
            for t in 0..l {
                let row = &hf[(bi * l + t) * D..(bi * l + t + 1) * D];
                for j in 0..D { er[j] += row[j]; }
            }
            for j in 0..D { er[j] *= inv_l; }
            let inv_n = 1.0_f32 / (C::dot_f32(er, er) + 1e-8_f32).sqrt();
            for j in 0..D { er[j] *= inv_n; }
        }
        C::gemm_nt(&emb, &self.w_cls.w, Some(&self.b_cls.w), logits, b, D, N_CLS, n_threads);
    }

    fn train_lora_step(&mut self, x: &[f32], targets: &[usize], step: usize, n_threads: usize) -> f64 {
        let b = TRAIN_B;
        let l = L_TRN;
        let bl = b * l;
        let mut h = x.to_vec();
        let mut caches: Vec<Option<EncCache>> = Vec::with_capacity(N_LAYERS);
        for (i, lyr) in self.layers.iter().enumerate() {
            let (nh, c) = lyr.forward(&h, b, l, i >= 2, n_threads);
            h = nh;
            caches.push(c);
        }
        let mut hf = vec![0.0_f32; bl * D];
        layernorm_bl(&h, &self.gf, &self.bf, &mut hf, bl);
        let mut emb = vec![0.0_f32; b * D];
        let mut norms = vec![0.0_f32; b];
        let inv_l = 1.0_f32 / (l as f32);
        for bi in 0..b {
            let er = &mut emb[bi * D..(bi + 1) * D];
            for t in 0..l {
                let row = &hf[(bi * l + t) * D..(bi * l + t + 1) * D];
                for j in 0..D { er[j] += row[j]; }
            }
            for j in 0..D { er[j] *= inv_l; }
            let nm = (C::dot_f32(er, er) + 1e-8_f32).sqrt();
            norms[bi] = nm;
            let inv_n = 1.0_f32 / nm;
            for j in 0..D { er[j] *= inv_n; }
        }
        let mut logits = vec![0.0_f32; b * N_CLS];
        C::gemm_nt(&emb, &self.w_cls.w, Some(&self.b_cls.w), &mut logits, b, D, N_CLS, n_threads);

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

        let mut dw_cls = vec![0.0_f32; N_CLS * D];
        C::gemm_tn(&dlogits, &emb, &mut dw_cls, N_CLS, b, D, n_threads);
        let mut db_cls = vec![0.0_f32; N_CLS];
        for i in 0..b { for j in 0..N_CLS { db_cls[j] += dlogits[i * N_CLS + j]; } }
        let mut demb = vec![0.0_f32; b * D];
        C::gemm(&dlogits, &self.w_cls.w, None, &mut demb, b, N_CLS, D, n_threads);

        let mut dh = vec![0.0_f32; bl * D];
        for bi in 0..b {
            let er = &emb[bi * D..(bi + 1) * D];
            let der = &demb[bi * D..(bi + 1) * D];
            let dot_ep = C::dot_f32(der, er);
            let inv_n = 1.0_f32 / norms[bi];
            for t in 0..l {
                for j in 0..D {
                    dh[(bi * l + t) * D + j] = (der[j] - er[j] * dot_ep) * inv_n * inv_l;
                }
            }
        }

        let lr = 5e-3_f32;
        let wd = 1e-3_f32;
        for &idx in &[3usize, 2usize] {
            let c = caches[idx].as_ref().unwrap();
            let mut d_attn = vec![0.0_f32; bl * D];
            C::gemm(&dh, &self.layers[idx].wo, None, &mut d_attn, bl, D, D, n_threads);
            let (dq, dk, dv) = mha_bidir_bwd(&d_attn, &c.q, &c.k, &c.v, &c.probs, b, l);

            let dq_s: Vec<f32> = dq.iter().map(|&v| v * LORA_SCALE).collect();
            let dv_s: Vec<f32> = dv.iter().map(|&v| v * LORA_SCALE).collect();
            let mut dbq = vec![0.0_f32; D * LORA_R];
            let mut dhq = vec![0.0_f32; bl * LORA_R];
            let mut daq = vec![0.0_f32; LORA_R * D];
            C::gemm_tn(&dq_s, &c.hq, &mut dbq, D, bl, LORA_R, n_threads);
            C::gemm(&dq_s, &self.layers[idx].bq.w, None, &mut dhq, bl, D, LORA_R, n_threads);
            C::gemm_tn(&dhq, &c.u2, &mut daq, LORA_R, bl, D, n_threads);

            let mut dbv = vec![0.0_f32; D * LORA_R];
            let mut dhv = vec![0.0_f32; bl * LORA_R];
            let mut dav = vec![0.0_f32; LORA_R * D];
            C::gemm_tn(&dv_s, &c.hv, &mut dbv, D, bl, LORA_R, n_threads);
            C::gemm(&dv_s, &self.layers[idx].bv.w, None, &mut dhv, bl, D, LORA_R, n_threads);
            C::gemm_tn(&dhv, &c.u2, &mut dav, LORA_R, bl, D, n_threads);

            if idx == 3 {
                let mut t1 = vec![0.0_f32; bl * D];
                let mut t2 = vec![0.0_f32; bl * D];
                let mut t3 = vec![0.0_f32; bl * D];
                C::gemm(&dq, &self.layers[idx].wq, None, &mut t1, bl, D, D, n_threads);
                C::gemm(&dk, &self.layers[idx].wk, None, &mut t2, bl, D, D, n_threads);
                C::gemm(&dv, &self.layers[idx].wv, None, &mut t3, bl, D, D, n_threads);
                for i in 0..bl * D { dh[i] += t1[i] + t2[i] + t3[i]; }
            }
            self.layers[idx].aq.step(&daq, lr, wd, step);
            self.layers[idx].bq.step(&dbq, lr, wd, step);
            self.layers[idx].av.step(&dav, lr, wd, step);
            self.layers[idx].bv.step(&dbv, lr, wd, step);
        }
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

    let mut model = EncoderModel::new();
    let x_b1 = C::init_uniform(B1_N * L_INF * D, 0.8, 0x1701);
    let x_batch = C::init_uniform(BATCH_B * L_INF * D, 0.8, 0x1702);
    let x_train = C::init_uniform(TRAIN_B * L_TRN * D, 0.8, 0x1703);
    let y_train: Vec<usize> = (0..TRAIN_B).map(|i| (i * 5 + 2) % N_CLS).collect();

    let t0 = Instant::now();
    let mut b1_lat_us = Vec::with_capacity(B1_N);
    let mut exact_hash: u64 = 0xCBF29CE484222325;
    let mut log1 = vec![0.0_f32; N_CLS];
    for i in 0..B1_N {
        let ts = Instant::now();
        model.forward_infer(&x_b1[i * L_INF * D..(i + 1) * L_INF * D], 1, L_INF, &mut log1, n_threads);
        b1_lat_us.push(ts.elapsed().as_secs_f64() * 1_000_000.0);
        exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&log1) as u64);
    }

    let tb = Instant::now();
    let mut logb = vec![0.0_f32; BATCH_B * N_CLS];
    for _ in 0..BATCH_REPS { model.forward_infer(&x_batch, BATCH_B, L_INF, &mut logb, n_threads); }
    let batch_ms = tb.elapsed().as_secs_f64() * 1000.0;
    for i in 0..BATCH_B { exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&logb[i * N_CLS..(i + 1) * N_CLS]) as u64); }
    let batch_norm = C::l2_norm_f64(&logb);

    let tt = Instant::now();
    let mut loss_init = 0.0_f64;
    let mut loss_final = 0.0_f64;
    for step in 1..=TRAIN_STEPS {
        let loss = model.train_lora_step(&x_train, &y_train, step, n_threads);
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
    C::print_result("ex13_transformer_encoder", n_threads, elapsed_ms, &chk, p50, p99, batch_ms, train_ms, throughput, "docs/s");
}
