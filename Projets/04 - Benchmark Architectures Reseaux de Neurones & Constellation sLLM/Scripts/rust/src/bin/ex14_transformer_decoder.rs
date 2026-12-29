//! EX14 — Transformer Décodeur sLLM (GQA 8Q/2KV + RoPE + SwiGLU + KV-Cache + LoRA r=8) (Rust natif).

use lab04_nn as C;
use rayon::prelude::*;
use std::time::Instant;

const N_LAYERS: usize = 4;
const D: usize = 256;
const N_Q: usize = 8;
const N_KV: usize = 2;
const GQA_G: usize = N_Q / N_KV;
const HD: usize = D / N_Q;
const KV_D: usize = N_KV * HD;
const FFN: usize = 512;
const VOCAB: usize = 64;
const L_PROMPT: usize = 32;
const DECODE_B1: usize = 64;
const MAX_SEQ: usize = 96;
const BATCH_B: usize = 8;
const BATCH_DEC: usize = 16;
const BATCH_REPS: usize = 2;
const TRAIN_B: usize = 4;
const L_TRN: usize = 32;
const TRAIN_STEPS: usize = 4;
const LORA_R: usize = 8;
const LORA_SCALE: f32 = 2.0;
const EPS: f32 = 1e-5;

struct Param { w: Vec<f32>, m: Vec<f32>, v: Vec<f32> }
impl Param {
    fn new(w: Vec<f32>) -> Self { let n = w.len(); Self { w, m: vec![0.0; n], v: vec![0.0; n] } }
    fn step(&mut self, g: &[f32], lr: f32, wd: f32, step: usize) { C::adamw_step(&mut self.w, g, &mut self.m, &mut self.v, lr, wd, step); }
}

fn build_rope_tables() -> (Vec<f32>, Vec<f32>) {
    let half = HD / 2;
    let mut cos_t = vec![0.0_f32; MAX_SEQ * half];
    let mut sin_t = vec![0.0_f32; MAX_SEQ * half];
    for pos in 0..MAX_SEQ {
        for i in 0..half {
            let freq = 1.0_f64 / 10000.0_f64.powf((2.0 * (i as f64)) / (HD as f64));
            let ang = (pos as f64) * freq;
            cos_t[pos * half + i] = ang.cos() as f32;
            sin_t[pos * half + i] = ang.sin() as f32;
        }
    }
    (cos_t, sin_t)
}

fn apply_rope(x: &mut [f32], cos_t: &[f32], sin_t: &[f32], b: usize, l: usize, start_pos: usize, n_heads: usize) {
    let half = HD / 2;
    let dim = n_heads * HD;
    for bi in 0..b {
        for t in 0..l {
            let pos = start_pos + t;
            let base = (bi * l + t) * dim;
            for h in 0..n_heads {
                let ho = base + h * HD;
                for i in 0..half {
                    let c = cos_t[pos * half + i];
                    let s = sin_t[pos * half + i];
                    let x0 = x[ho + 2 * i];
                    let x1 = x[ho + 2 * i + 1];
                    x[ho + 2 * i] = x0 * c - x1 * s;
                    x[ho + 2 * i + 1] = x0 * s + x1 * c;
                }
            }
        }
    }
}

fn gqa_cached_sample(q: &[f32], kc: &[f32], vc: &[f32], out: &mut [f32], l: usize, start_pos: usize) {
    let scale = 1.0_f32 / (HD as f32).sqrt();
    let mut scores = [0.0_f32; MAX_SEQ];
    for h in 0..N_Q {
        let kvh = h / GQA_G;
        let qho = h * HD;
        let kho = kvh * HD;
        for ti in 0..l {
            let max_t = start_pos + ti + 1;
            let qr = &q[ti * D + qho..ti * D + qho + HD];
            let mut mx = f32::NEG_INFINITY;
            for tj in 0..max_t {
                let s = C::dot_f32(qr, &kc[tj * KV_D + kho..tj * KV_D + kho + HD]) * scale;
                scores[tj] = s;
                if s > mx { mx = s; }
            }
            let mut es = 0.0_f32;
            for tj in 0..max_t { let e = (scores[tj] - mx).exp(); scores[tj] = e; es += e; }
            let inv = 1.0_f32 / es;
            let or = &mut out[ti * D + qho..ti * D + qho + HD];
            or.fill(0.0);
            for tj in 0..max_t {
                C::axpy_f32(scores[tj] * inv, &vc[tj * KV_D + kho..tj * KV_D + kho + HD], or);
            }
        }
    }
}

fn gqa_causal_cached(q: &[f32], kc: &[f32], vc: &[f32], out: &mut [f32], b: usize, l: usize, start_pos: usize, n_threads: usize) {
    let qs = l * D;
    let ks = MAX_SEQ * KV_D;
    if n_threads > 1 && b >= 4 && l >= 4 {
        out.par_chunks_mut(qs).enumerate().for_each(|(bi, os)| {
            gqa_cached_sample(&q[bi * qs..(bi + 1) * qs], &kc[bi * ks..(bi + 1) * ks], &vc[bi * ks..(bi + 1) * ks], os, l, start_pos);
        });
    } else {
        for bi in 0..b {
            gqa_cached_sample(
                &q[bi * qs..(bi + 1) * qs],
                &kc[bi * ks..(bi + 1) * ks],
                &vc[bi * ks..(bi + 1) * ks],
                &mut out[bi * qs..(bi + 1) * qs],
                l,
                start_pos,
            );
        }
    }
}

fn gqa_train_fwd(q: &[f32], k: &[f32], v: &[f32], b: usize, l: usize) -> (Vec<f32>, Vec<f32>) {
    let mut out = vec![0.0_f32; b * l * D];
    let mut probs = vec![0.0_f32; b * N_Q * l * l];
    let scale = 1.0_f32 / (HD as f32).sqrt();
    for bi in 0..b {
        for h in 0..N_Q {
            let kvh = h / GQA_G;
            let qho = h * HD;
            let kho = kvh * HD;
            let pb = (bi * N_Q + h) * l * l;
            for ti in 0..l {
                let qr = &q[(bi * l + ti) * D + qho..(bi * l + ti) * D + qho + HD];
                let mut mx = f32::NEG_INFINITY;
                for tj in 0..=ti {
                    let s = C::dot_f32(qr, &k[(bi * l + tj) * KV_D + kho..(bi * l + tj) * KV_D + kho + HD]) * scale;
                    probs[pb + ti * l + tj] = s;
                    if s > mx { mx = s; }
                }
                let mut es = 0.0_f32;
                for tj in 0..=ti { let e = (probs[pb + ti * l + tj] - mx).exp(); probs[pb + ti * l + tj] = e; es += e; }
                let inv = 1.0_f32 / es;
                for tj in 0..=ti { probs[pb + ti * l + tj] *= inv; }
                let or = &mut out[(bi * l + ti) * D + qho..(bi * l + ti) * D + qho + HD];
                for tj in 0..=ti {
                    C::axpy_f32(probs[pb + ti * l + tj], &v[(bi * l + tj) * KV_D + kho..(bi * l + tj) * KV_D + kho + HD], or);
                }
            }
        }
    }
    (out, probs)
}

fn gqa_train_bwd(d_out: &[f32], q: &[f32], k: &[f32], v: &[f32], probs: &[f32], b: usize, l: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut dq = vec![0.0_f32; b * l * D];
    let mut dk = vec![0.0_f32; b * l * KV_D];
    let mut dv = vec![0.0_f32; b * l * KV_D];
    let scale = 1.0_f32 / (HD as f32).sqrt();
    let mut d_probs = vec![0.0_f32; l];
    for bi in 0..b {
        for h in 0..N_Q {
            let kvh = h / GQA_G;
            let qho = h * HD;
            let kho = kvh * HD;
            let pb = (bi * N_Q + h) * l * l;
            for ti in 0..l {
                let dor = &d_out[(bi * l + ti) * D + qho..(bi * l + ti) * D + qho + HD];
                let mut dot_dp = 0.0_f32;
                for tj in 0..=ti {
                    let p = probs[pb + ti * l + tj];
                    let vr = &v[(bi * l + tj) * KV_D + kho..(bi * l + tj) * KV_D + kho + HD];
                    let dp = C::dot_f32(dor, vr);
                    C::axpy_f32(p, dor, &mut dv[(bi * l + tj) * KV_D + kho..(bi * l + tj) * KV_D + kho + HD]);
                    d_probs[tj] = dp;
                    dot_dp += p * dp;
                }
                for tj in 0..=ti {
                    let ds = probs[pb + ti * l + tj] * (d_probs[tj] - dot_dp) * scale;
                    let kr = &k[(bi * l + tj) * KV_D + kho..(bi * l + tj) * KV_D + kho + HD];
                    let qr = &q[(bi * l + ti) * D + qho..(bi * l + ti) * D + qho + HD];
                    C::axpy_f32(ds, kr, &mut dq[(bi * l + ti) * D + qho..(bi * l + ti) * D + qho + HD]);
                    C::axpy_f32(ds, qr, &mut dk[(bi * l + tj) * KV_D + kho..(bi * l + tj) * KV_D + kho + HD]);
                }
            }
        }
    }
    (dq, dk, dv)
}

struct DecCache { u2: Vec<f32>, q: Vec<f32>, k: Vec<f32>, v: Vec<f32>, probs: Vec<f32>, hq: Vec<f32>, hv: Vec<f32> }

struct DecLayer {
    g1: Vec<f32>,
    wq: Vec<f32>, wk: Vec<f32>, wv: Vec<f32>, wo: Vec<f32>,
    g2: Vec<f32>,
    w_gate: Vec<f32>, w_up: Vec<f32>, w_down: Vec<f32>,
    has_lora: bool,
    aq: Param, bq: Param, av: Param, bv: Param,
}

impl DecLayer {
    fn new(idx: usize) -> Self {
        let base = 0x1810 + (idx as u64) * 32;
        let has_lora = idx >= 2;
        Self {
            g1: vec![1.0; D],
            wq: C::init_uniform(D * D, 0.08, base + 1),
            wk: C::init_uniform(KV_D * D, 0.08, base + 2),
            wv: C::init_uniform(KV_D * D, 0.08, base + 3),
            wo: C::init_uniform(D * D, 0.06, base + 4),
            g2: vec![1.0; D],
            w_gate: C::init_uniform(FFN * D, 0.08, base + 5),
            w_up: C::init_uniform(FFN * D, 0.08, base + 6),
            w_down: C::init_uniform(D * FFN, 0.06, base + 7),
            has_lora,
            aq: Param::new(if has_lora { C::init_uniform(LORA_R * D, 0.05, base + 20) } else { Vec::new() }),
            bq: Param::new(if has_lora { vec![0.0; D * LORA_R] } else { Vec::new() }),
            av: Param::new(if has_lora { C::init_uniform(LORA_R * D, 0.05, base + 21) } else { Vec::new() }),
            bv: Param::new(if has_lora { vec![0.0; KV_D * LORA_R] } else { Vec::new() }),
        }
    }

    fn forward_cached(&self, x: &mut [f32], kc: &mut [f32], vc: &mut [f32], cos_t: &[f32], sin_t: &[f32], b: usize, l: usize, start_pos: usize, n_threads: usize) {
        let bl = b * l;
        let mut u = vec![0.0_f32; bl * D];
        for i in 0..bl { C::rms_norm_row(&x[i * D..(i + 1) * D], &self.g1, &mut u[i * D..(i + 1) * D], EPS); }
        let mut q = vec![0.0_f32; bl * D];
        let mut k = vec![0.0_f32; bl * KV_D];
        let mut v = vec![0.0_f32; bl * KV_D];
        C::gemm_nt(&u, &self.wq, None, &mut q, bl, D, D, n_threads);
        C::gemm_nt(&u, &self.wk, None, &mut k, bl, D, KV_D, n_threads);
        C::gemm_nt(&u, &self.wv, None, &mut v, bl, D, KV_D, n_threads);
        if self.has_lora {
            let mut hq = vec![0.0_f32; bl * LORA_R];
            let mut hv = vec![0.0_f32; bl * LORA_R];
            let mut dq_l = vec![0.0_f32; bl * D];
            let mut dv_l = vec![0.0_f32; bl * KV_D];
            C::gemm_nt(&u, &self.aq.w, None, &mut hq, bl, D, LORA_R, n_threads);
            C::gemm_nt(&u, &self.av.w, None, &mut hv, bl, D, LORA_R, n_threads);
            C::gemm_nt(&hq, &self.bq.w, None, &mut dq_l, bl, LORA_R, D, n_threads);
            C::gemm_nt(&hv, &self.bv.w, None, &mut dv_l, bl, LORA_R, KV_D, n_threads);
            for i in 0..bl * D { q[i] += LORA_SCALE * dq_l[i]; }
            for i in 0..bl * KV_D { v[i] += LORA_SCALE * dv_l[i]; }
        }
        apply_rope(&mut q, cos_t, sin_t, b, l, start_pos, N_Q);
        apply_rope(&mut k, cos_t, sin_t, b, l, start_pos, N_KV);
        for bi in 0..b {
            for t in 0..l {
                let dst = (bi * MAX_SEQ + start_pos + t) * KV_D;
                let src = (bi * l + t) * KV_D;
                kc[dst..dst + KV_D].copy_from_slice(&k[src..src + KV_D]);
                vc[dst..dst + KV_D].copy_from_slice(&v[src..src + KV_D]);
            }
        }
        let mut attn = vec![0.0_f32; bl * D];
        gqa_causal_cached(&q, kc, vc, &mut attn, b, l, start_pos, n_threads);
        let mut delta = vec![0.0_f32; bl * D];
        C::gemm_nt(&attn, &self.wo, None, &mut delta, bl, D, D, n_threads);
        for i in 0..bl * D { x[i] += delta[i]; }

        for i in 0..bl { C::rms_norm_row(&x[i * D..(i + 1) * D], &self.g2, &mut u[i * D..(i + 1) * D], EPS); }
        let mut g = vec![0.0_f32; bl * FFN];
        let mut up = vec![0.0_f32; bl * FFN];
        C::gemm_nt(&u, &self.w_gate, None, &mut g, bl, D, FFN, n_threads);
        C::gemm_nt(&u, &self.w_up, None, &mut up, bl, D, FFN, n_threads);
        for i in 0..bl * FFN { g[i] = C::silu(g[i]) * up[i]; }
        C::gemm_nt(&g, &self.w_down, None, &mut delta, bl, FFN, D, n_threads);
        for i in 0..bl * D { x[i] += delta[i]; }
    }

    fn forward_train(&self, x: &mut [f32], cos_t: &[f32], sin_t: &[f32], b: usize, l: usize, save_cache: bool, n_threads: usize) -> Option<DecCache> {
        let bl = b * l;
        let mut u = vec![0.0_f32; bl * D];
        for i in 0..bl { C::rms_norm_row(&x[i * D..(i + 1) * D], &self.g1, &mut u[i * D..(i + 1) * D], EPS); }
        let mut q = vec![0.0_f32; bl * D];
        let mut k = vec![0.0_f32; bl * KV_D];
        let mut v = vec![0.0_f32; bl * KV_D];
        C::gemm_nt(&u, &self.wq, None, &mut q, bl, D, D, n_threads);
        C::gemm_nt(&u, &self.wk, None, &mut k, bl, D, KV_D, n_threads);
        C::gemm_nt(&u, &self.wv, None, &mut v, bl, D, KV_D, n_threads);
        let mut hq = Vec::new();
        let mut hv = Vec::new();
        if self.has_lora {
            hq = vec![0.0_f32; bl * LORA_R];
            hv = vec![0.0_f32; bl * LORA_R];
            let mut dq_l = vec![0.0_f32; bl * D];
            let mut dv_l = vec![0.0_f32; bl * KV_D];
            C::gemm_nt(&u, &self.aq.w, None, &mut hq, bl, D, LORA_R, n_threads);
            C::gemm_nt(&u, &self.av.w, None, &mut hv, bl, D, LORA_R, n_threads);
            C::gemm_nt(&hq, &self.bq.w, None, &mut dq_l, bl, LORA_R, D, n_threads);
            C::gemm_nt(&hv, &self.bv.w, None, &mut dv_l, bl, LORA_R, KV_D, n_threads);
            for i in 0..bl * D { q[i] += LORA_SCALE * dq_l[i]; }
            for i in 0..bl * KV_D { v[i] += LORA_SCALE * dv_l[i]; }
        }
        apply_rope(&mut q, cos_t, sin_t, b, l, 0, N_Q);
        apply_rope(&mut k, cos_t, sin_t, b, l, 0, N_KV);
        let (attn, probs) = gqa_train_fwd(&q, &k, &v, b, l);
        let mut delta = vec![0.0_f32; bl * D];
        C::gemm_nt(&attn, &self.wo, None, &mut delta, bl, D, D, n_threads);
        for i in 0..bl * D { x[i] += delta[i]; }

        let mut u2_f = vec![0.0_f32; bl * D];
        for i in 0..bl { C::rms_norm_row(&x[i * D..(i + 1) * D], &self.g2, &mut u2_f[i * D..(i + 1) * D], EPS); }
        let mut g = vec![0.0_f32; bl * FFN];
        let mut up = vec![0.0_f32; bl * FFN];
        C::gemm_nt(&u2_f, &self.w_gate, None, &mut g, bl, D, FFN, n_threads);
        C::gemm_nt(&u2_f, &self.w_up, None, &mut up, bl, D, FFN, n_threads);
        for i in 0..bl * FFN { g[i] = C::silu(g[i]) * up[i]; }
        C::gemm_nt(&g, &self.w_down, None, &mut delta, bl, FFN, D, n_threads);
        for i in 0..bl * D { x[i] += delta[i]; }

        if save_cache { Some(DecCache { u2: u, q, k, v, probs, hq, hv }) } else { None }
    }
}

struct DecoderModel {
    cos_t: Vec<f32>, sin_t: Vec<f32>,
    emb: Vec<f32>,
    layers: Vec<DecLayer>,
    gf: Vec<f32>,
    w_head: Param,
}

impl DecoderModel {
    fn new() -> Self {
        let (cos_t, sin_t) = build_rope_tables();
        Self {
            cos_t, sin_t,
            emb: C::init_uniform(VOCAB * D, 0.5, 0x1801),
            layers: (0..N_LAYERS).map(DecLayer::new).collect(),
            gf: vec![1.0; D],
            w_head: Param::new(C::init_uniform(VOCAB * D, 0.12, 0x18F0)),
        }
    }

    fn init_kv(&self, b: usize) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let ks = (0..N_LAYERS).map(|_| vec![0.0_f32; b * MAX_SEQ * KV_D]).collect();
        let vs = (0..N_LAYERS).map(|_| vec![0.0_f32; b * MAX_SEQ * KV_D]).collect();
        (ks, vs)
    }

    fn forward_tokens(&self, tok_ids: &[usize], b: usize, l: usize, ks: &mut [Vec<f32>], vs: &mut [Vec<f32>], start_pos: usize, logits: &mut [f32], n_threads: usize) {
        let mut h = vec![0.0_f32; b * l * D];
        for i in 0..b * l {
            let tid = tok_ids[i];
            h[i * D..(i + 1) * D].copy_from_slice(&self.emb[tid * D..(tid + 1) * D]);
        }
        for idx in 0..N_LAYERS {
            self.layers[idx].forward_cached(&mut h, &mut ks[idx], &mut vs[idx], &self.cos_t, &self.sin_t, b, l, start_pos, n_threads);
        }
        let mut last = vec![0.0_f32; b * D];
        for bi in 0..b {
            let src = &h[(bi * l + l - 1) * D..(bi * l + l) * D];
            C::rms_norm_row(src, &self.gf, &mut last[bi * D..(bi + 1) * D], EPS);
        }
        C::gemm_nt(&last, &self.w_head.w, None, logits, b, D, VOCAB, n_threads);
    }

    fn train_lora_step(&mut self, tok_in: &[usize], tok_tgt: &[usize], step: usize, n_threads: usize) -> f64 {
        let b = TRAIN_B;
        let l = L_TRN;
        let bl = b * l;
        let mut h = vec![0.0_f32; bl * D];
        for i in 0..bl {
            let tid = tok_in[i];
            h[i * D..(i + 1) * D].copy_from_slice(&self.emb[tid * D..(tid + 1) * D]);
        }
        let mut caches = Vec::with_capacity(N_LAYERS);
        for i in 0..N_LAYERS {
            let c = self.layers[i].forward_train(&mut h, &self.cos_t, &self.sin_t, b, l, i >= 2, n_threads);
            caches.push(c);
        }
        let mut hf = vec![0.0_f32; bl * D];
        for i in 0..bl { C::rms_norm_row(&h[i * D..(i + 1) * D], &self.gf, &mut hf[i * D..(i + 1) * D], EPS); }
        let mut logits = vec![0.0_f32; bl * VOCAB];
        C::gemm_nt(&hf, &self.w_head.w, None, &mut logits, bl, D, VOCAB, n_threads);

        let mut dlogits = vec![0.0_f32; bl * VOCAB];
        let mut loss = 0.0_f64;
        let inv_n = 1.0_f32 / (bl as f32);
        for i in 0..bl {
            let row = &logits[i * VOCAB..(i + 1) * VOCAB];
            let drow = &mut dlogits[i * VOCAB..(i + 1) * VOCAB];
            let mut mx = row[0];
            for j in 1..VOCAB { if row[j] > mx { mx = row[j]; } }
            let mut s = 0.0_f32;
            for j in 0..VOCAB { let e = (row[j] - mx).exp(); drow[j] = e; s += e; }
            let inv_s = 1.0_f32 / s;
            for j in 0..VOCAB {
                let p = drow[j] * inv_s;
                if j == tok_tgt[i] { loss -= (p as f64).max(1e-12).ln(); drow[j] = (p - 1.0_f32) * inv_n; }
                else { drow[j] = p * inv_n; }
            }
        }
        loss /= bl as f64;

        let mut dw_head = vec![0.0_f32; VOCAB * D];
        C::gemm_tn(&dlogits, &hf, &mut dw_head, VOCAB, bl, D, n_threads);
        let mut dh = vec![0.0_f32; bl * D];
        C::gemm(&dlogits, &self.w_head.w, None, &mut dh, bl, VOCAB, D, n_threads);

        let lr = 4e-3_f32;
        let wd = 1e-3_f32;
        for &idx in &[3usize, 2usize] {
            let c = caches[idx].as_ref().unwrap();
            let mut d_attn = vec![0.0_f32; bl * D];
            C::gemm(&dh, &self.layers[idx].wo, None, &mut d_attn, bl, D, D, n_threads);
            let (dq, dk, dv) = gqa_train_bwd(&d_attn, &c.q, &c.k, &c.v, &c.probs, b, l);
            let dq_s: Vec<f32> = dq.iter().map(|&v| v * LORA_SCALE).collect();
            let dv_s: Vec<f32> = dv.iter().map(|&v| v * LORA_SCALE).collect();

            let mut dbq = vec![0.0_f32; D * LORA_R];
            let mut dhq = vec![0.0_f32; bl * LORA_R];
            let mut daq = vec![0.0_f32; LORA_R * D];
            C::gemm_tn(&dq_s, &c.hq, &mut dbq, D, bl, LORA_R, n_threads);
            C::gemm(&dq_s, &self.layers[idx].bq.w, None, &mut dhq, bl, D, LORA_R, n_threads);
            C::gemm_tn(&dhq, &c.u2, &mut daq, LORA_R, bl, D, n_threads);

            let mut dbv = vec![0.0_f32; KV_D * LORA_R];
            let mut dhv = vec![0.0_f32; bl * LORA_R];
            let mut dav = vec![0.0_f32; LORA_R * D];
            C::gemm_tn(&dv_s, &c.hv, &mut dbv, KV_D, bl, LORA_R, n_threads);
            C::gemm(&dv_s, &self.layers[idx].bv.w, None, &mut dhv, bl, KV_D, LORA_R, n_threads);
            C::gemm_tn(&dhv, &c.u2, &mut dav, LORA_R, bl, D, n_threads);

            if idx == 3 {
                let mut t1 = vec![0.0_f32; bl * D];
                let mut t2 = vec![0.0_f32; bl * D];
                let mut t3 = vec![0.0_f32; bl * D];
                C::gemm(&dq, &self.layers[idx].wq, None, &mut t1, bl, D, D, n_threads);
                C::gemm(&dk, &self.layers[idx].wk, None, &mut t2, bl, KV_D, D, n_threads);
                C::gemm(&dv, &self.layers[idx].wv, None, &mut t3, bl, KV_D, D, n_threads);
                for i in 0..bl * D { dh[i] += t1[i] + t2[i] + t3[i]; }
            }
            self.layers[idx].aq.step(&daq, lr, wd, step);
            self.layers[idx].bq.step(&dbq, lr, wd, step);
            self.layers[idx].av.step(&dav, lr, wd, step);
            self.layers[idx].bv.step(&dbv, lr, wd, step);
        }
        self.w_head.step(&dw_head, lr, wd, step);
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

    let mut model = DecoderModel::new();
    let prompt_b1: Vec<usize> = C::init_u64(L_PROMPT, 0x1901).iter().map(|&u| (u as usize) % VOCAB).collect();
    let prompt_b: Vec<usize> = C::init_u64(BATCH_B * L_PROMPT, 0x1902).iter().map(|&u| (u as usize) % VOCAB).collect();
    let trn_raw: Vec<usize> = C::init_u64(TRAIN_B * (L_TRN + 1), 0x1903).iter().map(|&u| (u as usize) % VOCAB).collect();
    let mut trn_in = Vec::with_capacity(TRAIN_B * L_TRN);
    let mut trn_tgt = Vec::with_capacity(TRAIN_B * L_TRN);
    for bi in 0..TRAIN_B {
        let off = bi * (L_TRN + 1);
        trn_in.extend_from_slice(&trn_raw[off..off + L_TRN]);
        trn_tgt.extend_from_slice(&trn_raw[off + 1..off + L_TRN + 1]);
    }

    let t0 = Instant::now();

    let (mut ks1, mut vs1) = model.init_kv(1);
    let mut log1 = vec![0.0_f32; VOCAB];
    model.forward_tokens(&prompt_b1, 1, L_PROMPT, &mut ks1, &mut vs1, 0, &mut log1, n_threads);
    let mut next_tok = argmax(&log1);
    let mut exact_hash: u64 = C::fnv1a_u64_step(0xCBF29CE484222325, next_tok as u64);
    let mut b1_lat_us = Vec::with_capacity(DECODE_B1);
    for sd in 0..DECODE_B1 {
        let ts = Instant::now();
        model.forward_tokens(&[next_tok], 1, 1, &mut ks1, &mut vs1, L_PROMPT + sd, &mut log1, n_threads);
        next_tok = argmax(&log1);
        b1_lat_us.push(ts.elapsed().as_secs_f64() * 1_000_000.0);
        exact_hash = C::fnv1a_u64_step(exact_hash, next_tok as u64);
    }

    let tb = Instant::now();
    let mut logb = vec![0.0_f32; BATCH_B * VOCAB];
    let mut cur_toks = vec![0usize; BATCH_B];
    for _ in 0..BATCH_REPS {
        let (mut ksb, mut vsb) = model.init_kv(BATCH_B);
        model.forward_tokens(&prompt_b, BATCH_B, L_PROMPT, &mut ksb, &mut vsb, 0, &mut logb, n_threads);
        for i in 0..BATCH_B { cur_toks[i] = argmax(&logb[i * VOCAB..(i + 1) * VOCAB]); }
        for sd in 0..BATCH_DEC {
            model.forward_tokens(&cur_toks, BATCH_B, 1, &mut ksb, &mut vsb, L_PROMPT + sd, &mut logb, n_threads);
            for i in 0..BATCH_B { cur_toks[i] = argmax(&logb[i * VOCAB..(i + 1) * VOCAB]); }
        }
    }
    let batch_ms = tb.elapsed().as_secs_f64() * 1000.0;
    for i in 0..BATCH_B { exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&logb[i * VOCAB..(i + 1) * VOCAB]) as u64); }
    let batch_norm = C::l2_norm_f64(&logb);

    let tt = Instant::now();
    let mut loss_init = 0.0_f64;
    let mut loss_final = 0.0_f64;
    for step in 1..=TRAIN_STEPS {
        let loss = model.train_lora_step(&trn_in, &trn_tgt, step, n_threads);
        if step == 1 { loss_init = loss; }
        loss_final = loss;
    }
    let train_ms = tt.elapsed().as_secs_f64() * 1000.0;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let exact_str = format!("{exact_hash:016x}");
    let chk = C::format_validation(&exact_str, loss_init, loss_final, batch_norm);
    let throughput = ((BATCH_B * (L_PROMPT + BATCH_DEC) * BATCH_REPS) as f64) / (batch_ms / 1000.0);
    let p50 = C::percentile_us(&mut b1_lat_us, 50.0);
    let p99 = C::percentile_us(&mut b1_lat_us, 99.0);
    C::print_result("ex14_transformer_decoder", n_threads, elapsed_ms, &chk, p50, p99, batch_ms, train_ms, throughput, "tok/s");
}
