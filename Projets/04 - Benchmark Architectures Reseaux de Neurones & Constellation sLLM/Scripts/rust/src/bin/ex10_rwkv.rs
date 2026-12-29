//! EX10 — RWKV (Linear Attention Time-Mix WKV + Channel-Mix — État O(1)) (Rust natif : AVX2 + Rayon).

use lab04_nn as C;
use std::time::Instant;

const N_LAYERS: usize = 4;
const D: usize = 256;
const FFN: usize = 512;
const VOCAB: usize = 64;
const B1_TOKS: usize = 64;
const BATCH_B: usize = 16;
const BATCH_L: usize = 32;
const BATCH_REPS: usize = 4;
const EPS: f32 = 1e-5;

struct RWKVState {
    prev_tm: Vec<f32>,
    num: Vec<f32>,
    den: Vec<f32>,
    max_p: Vec<f32>,
    prev_cm: Vec<f32>,
}

impl RWKVState {
    fn new(b: usize) -> Self {
        Self {
            prev_tm: vec![0.0; b * D],
            num: vec![0.0; b * D],
            den: vec![0.0; b * D],
            max_p: vec![-1e30_f32; b * D],
            prev_cm: vec![0.0; b * D],
        }
    }
}

struct RWKVLayer {
    g1: Vec<f32>,
    u_bonus: Vec<f32>,
    w_decay: Vec<f32>,
    w_r: Vec<f32>,
    w_k: Vec<f32>,
    w_v: Vec<f32>,
    w_o: Vec<f32>,
    g2: Vec<f32>,
    w_rc: Vec<f32>,
    w_kc: Vec<f32>,
    w_vc: Vec<f32>,
}

impl RWKVLayer {
    fn new(idx: usize) -> Self {
        let base = 0x1010 + (idx as u64) * 32;
        let u_bonus = C::init_uniform(D, 0.2, base + 1);
        let raw_w = C::init_uniform(D, 0.4, base + 2);
        let w_decay: Vec<f32> = raw_w.iter().map(|&v| v.abs() + 0.15_f32).collect();
        Self {
            g1: vec![1.0; D],
            u_bonus,
            w_decay,
            w_r: C::init_uniform(D * D, 0.08, base + 3),
            w_k: C::init_uniform(D * D, 0.08, base + 4),
            w_v: C::init_uniform(D * D, 0.08, base + 5),
            w_o: C::init_uniform(D * D, 0.06, base + 6),
            g2: vec![1.0; D],
            w_rc: C::init_uniform(D * D, 0.08, base + 7),
            w_kc: C::init_uniform(FFN * D, 0.08, base + 8),
            w_vc: C::init_uniform(D * FFN, 0.06, base + 9),
        }
    }

    fn step(&self, x: &mut [f32], st: &mut RWKVState, b: usize, n_threads: usize) {
        let mut xn = vec![0.0_f32; b * D];
        for i in 0..b { C::rms_norm_row(&x[i * D..(i + 1) * D], &self.g1, &mut xn[i * D..(i + 1) * D], EPS); }
        let mut xr = vec![0.0_f32; b * D];
        let mut xk = vec![0.0_f32; b * D];
        let mut xv = vec![0.0_f32; b * D];
        for i in 0..b * D {
            let cur = xn[i];
            let prv = st.prev_tm[i];
            xr[i] = cur * 0.5_f32 + prv * 0.5_f32;
            xk[i] = cur * 0.6_f32 + prv * 0.4_f32;
            xv[i] = cur * 0.4_f32 + prv * 0.6_f32;
            st.prev_tm[i] = cur;
        }
        let mut r_raw = vec![0.0_f32; b * D];
        let mut k = vec![0.0_f32; b * D];
        let mut v = vec![0.0_f32; b * D];
        C::gemm_nt(&xr, &self.w_r, None, &mut r_raw, b, D, D, n_threads);
        C::gemm_nt(&xk, &self.w_k, None, &mut k, b, D, D, n_threads);
        C::gemm_nt(&xv, &self.w_v, None, &mut v, b, D, D, n_threads);

        let mut rwkv = vec![0.0_f32; b * D];
        for bi in 0..b {
            let off = bi * D;
            for j in 0..D {
                let idx = off + j;
                let rv = C::sigmoid(r_raw[idx]);
                let kv = k[idx];
                let vv = v[idx];
                let mp = st.max_p[idx];
                let ww = self.u_bonus[j] + kv;
                let p = if mp > ww { mp } else { ww };
                let e1 = (mp - p).exp();
                let e2 = (ww - p).exp();
                let wkv = (e1 * st.num[idx] + e2 * vv) / (e1 * st.den[idx] + e2 + 1e-6_f32);
                rwkv[idx] = rv * wkv;

                let ww2 = mp - self.w_decay[j];
                let q = if ww2 > kv { ww2 } else { kv };
                let e1b = (ww2 - q).exp();
                let e2b = (kv - q).exp();
                st.num[idx] = e1b * st.num[idx] + e2b * vv;
                st.den[idx] = e1b * st.den[idx] + e2b;
                st.max_p[idx] = q;
            }
        }
        let mut delta = vec![0.0_f32; b * D];
        C::gemm_nt(&rwkv, &self.w_o, None, &mut delta, b, D, D, n_threads);
        for i in 0..b * D { x[i] += delta[i]; }

        for i in 0..b { C::rms_norm_row(&x[i * D..(i + 1) * D], &self.g2, &mut xn[i * D..(i + 1) * D], EPS); }
        for i in 0..b * D {
            let cur = xn[i];
            let prv = st.prev_cm[i];
            let mix = cur * 0.5_f32 + prv * 0.5_f32;
            xr[i] = mix;
            xk[i] = mix;
            st.prev_cm[i] = cur;
        }
        C::gemm_nt(&xr, &self.w_rc, None, &mut r_raw, b, D, D, n_threads);
        let mut kc = vec![0.0_f32; b * FFN];
        C::gemm_nt(&xk, &self.w_kc, None, &mut kc, b, D, FFN, n_threads);
        for v in &mut kc { *v = if *v > 0.0 { *v * *v } else { 0.0 }; }
        C::gemm_nt(&kc, &self.w_vc, None, &mut delta, b, FFN, D, n_threads);
        for i in 0..b * D { x[i] += C::sigmoid(r_raw[i]) * delta[i]; }
    }
}

struct RWKVModel {
    emb: Vec<f32>,
    layers: Vec<RWKVLayer>,
    g_f: Vec<f32>,
    w_head: Vec<f32>,
}

impl RWKVModel {
    fn new() -> Self {
        Self {
            emb: C::init_uniform(VOCAB * D, 0.5, 0x1001),
            layers: (0..N_LAYERS).map(RWKVLayer::new).collect(),
            g_f: vec![1.0; D],
            w_head: C::init_uniform(VOCAB * D, 0.12, 0x10F0),
        }
    }

    fn init_states(&self, b: usize) -> Vec<RWKVState> {
        (0..N_LAYERS).map(|_| RWKVState::new(b)).collect()
    }

    fn step_tokens(&self, x: &mut [f32], states: &mut [RWKVState], b: usize, logits: &mut [f32], n_threads: usize) {
        for (lyr, st) in self.layers.iter().zip(states.iter_mut()) {
            lyr.step(x, st, b, n_threads);
        }
        let mut hf = vec![0.0_f32; b * D];
        for i in 0..b { C::rms_norm_row(&x[i * D..(i + 1) * D], &self.g_f, &mut hf[i * D..(i + 1) * D], EPS); }
        C::gemm_nt(&hf, &self.w_head, None, logits, b, D, VOCAB, n_threads);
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

    let model = RWKVModel::new();
    let tok_u64 = C::init_u64(BATCH_L * BATCH_B, 0x1102);
    let tok_batch: Vec<usize> = tok_u64.iter().map(|&u| (u as usize) % VOCAB).collect();

    let t0 = Instant::now();

    let mut st_b1 = model.init_states(1);
    let mut b1_lat_us = Vec::with_capacity(B1_TOKS);
    let mut exact_hash: u64 = 0xCBF29CE484222325;
    let mut cur_tok = 3usize;
    let mut x1 = vec![0.0_f32; D];
    let mut log1 = vec![0.0_f32; VOCAB];
    for _ in 0..B1_TOKS {
        let ts = Instant::now();
        x1.copy_from_slice(&model.emb[cur_tok * D..(cur_tok + 1) * D]);
        model.step_tokens(&mut x1, &mut st_b1, 1, &mut log1, n_threads);
        cur_tok = argmax(&log1);
        b1_lat_us.push(ts.elapsed().as_secs_f64() * 1_000_000.0);
        exact_hash = C::fnv1a_u64_step(exact_hash, cur_tok as u64);
    }
    let state_norm = C::l2_norm_f64(&st_b1[N_LAYERS - 1].num);
    let log1_norm = C::l2_norm_f64(&log1);

    let tb = Instant::now();
    let mut xb = vec![0.0_f32; BATCH_B * D];
    let mut logb = vec![0.0_f32; BATCH_B * VOCAB];
    for _ in 0..BATCH_REPS {
        let mut st_b = model.init_states(BATCH_B);
        for t in 0..BATCH_L {
            for bi in 0..BATCH_B {
                let tid = tok_batch[t * BATCH_B + bi];
                xb[bi * D..(bi + 1) * D].copy_from_slice(&model.emb[tid * D..(tid + 1) * D]);
            }
            model.step_tokens(&mut xb, &mut st_b, BATCH_B, &mut logb, n_threads);
        }
    }
    let batch_ms = tb.elapsed().as_secs_f64() * 1000.0;
    for i in 0..BATCH_B { exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&logb[i * VOCAB..(i + 1) * VOCAB]) as u64); }
    let logb_norm = C::l2_norm_f64(&logb);

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let exact_str = format!("{exact_hash:016x}");
    let chk = C::format_validation(&exact_str, state_norm, log1_norm, logb_norm);
    let throughput = ((BATCH_B * BATCH_L * BATCH_REPS) as f64) / (batch_ms / 1000.0);
    let p50 = C::percentile_us(&mut b1_lat_us, 50.0);
    let p99 = C::percentile_us(&mut b1_lat_us, 99.0);
    C::print_result("ex10_rwkv", n_threads, elapsed_ms, &chk, p50, p99, batch_ms, 0.0, throughput, "tok/s");
}
