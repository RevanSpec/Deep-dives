//! EX11 — Mamba (Selective State Space Model S6) (Rust natif : AVX2 + Rayon).

use lab04_nn as C;
use rayon::prelude::*;
use std::time::Instant;

const N_LAYERS: usize = 4;
const D: usize = 256;
const E: usize = 512;
const N_ST: usize = 16;
const DT_RANK: usize = 32;
const CONV_K: usize = 4;
const VOCAB: usize = 64;
const B1_TOKS: usize = 64;
const BATCH_B: usize = 8;
const BATCH_L: usize = 64;
const BATCH_REPS: usize = 2;
const EPS: f32 = 1e-5;

#[inline(always)]
fn softplus(v: f32) -> f32 {
    if v > 20.0 { v } else if v < -20.0 { v.exp() } else { (1.0_f32 + v.exp()).ln() }
}

struct MambaState {
    conv: Vec<f32>, // [B, E, 3]
    ssm: Vec<f32>,  // [B, E, N_ST]
}

impl MambaState {
    fn new(b: usize) -> Self {
        Self { conv: vec![0.0; b * E * (CONV_K - 1)], ssm: vec![0.0; b * E * N_ST] }
    }
}

struct MambaLayer {
    gamma: Vec<f32>,
    w_in: Vec<f32>,    // [2*E, D]
    w_conv: Vec<f32>,  // [E, 4]
    b_conv: Vec<f32>,  // [E]
    w_xproj: Vec<f32>, // [DT_RANK + 2*N_ST, E]
    w_dt: Vec<f32>,    // [E, DT_RANK]
    b_dt: Vec<f32>,    // [E]
    a_row: [f32; N_ST],
    d_skip: Vec<f32>,  // [E]
    w_out: Vec<f32>,   // [D, E]
}

impl MambaLayer {
    fn new(idx: usize) -> Self {
        let base = 0x1210 + (idx as u64) * 32;
        let mut a_row = [0.0_f32; N_ST];
        for k in 0..N_ST { a_row[k] = -0.25_f32 * ((k + 1) as f32); }
        Self {
            gamma: vec![1.0; D],
            w_in: C::init_uniform(2 * E * D, 0.08, base + 1),
            w_conv: C::init_uniform(E * CONV_K, 0.20, base + 2),
            b_conv: C::init_uniform(E, 0.02, base + 3),
            w_xproj: C::init_uniform((DT_RANK + 2 * N_ST) * E, 0.06, base + 4),
            w_dt: C::init_uniform(E * DT_RANK, 0.08, base + 5),
            b_dt: vec![-2.0_f32; E],
            a_row,
            d_skip: vec![1.0_f32; E],
            w_out: C::init_uniform(D * E, 0.05, base + 6),
        }
    }

    fn step(&self, x: &mut [f32], st: &mut MambaState, b: usize, n_threads: usize) {
        let mut u = vec![0.0_f32; b * D];
        for i in 0..b { C::rms_norm_row(&x[i * D..(i + 1) * D], &self.gamma, &mut u[i * D..(i + 1) * D], EPS); }
        let mut xz = vec![0.0_f32; b * 2 * E];
        C::gemm_nt(&u, &self.w_in, None, &mut xz, b, D, 2 * E, n_threads);

        let mut x_conv = vec![0.0_f32; b * E];
        let mut z_gate = vec![0.0_f32; b * E];
        for bi in 0..b {
            let xzr = &xz[bi * 2 * E..(bi + 1) * 2 * E];
            z_gate[bi * E..(bi + 1) * E].copy_from_slice(&xzr[E..2 * E]);
            for ch in 0..E {
                let c_off = (bi * E + ch) * 3;
                let v0 = st.conv[c_off];
                let v1 = st.conv[c_off + 1];
                let v2 = st.conv[c_off + 2];
                let v3 = xzr[ch];
                st.conv[c_off] = v1;
                st.conv[c_off + 1] = v2;
                st.conv[c_off + 2] = v3;
                let wb = ch * 4;
                let acc = self.b_conv[ch]
                    + self.w_conv[wb] * v0
                    + self.w_conv[wb + 1] * v1
                    + self.w_conv[wb + 2] * v2
                    + self.w_conv[wb + 3] * v3;
                x_conv[bi * E + ch] = C::silu(acc);
            }
        }

        let pd = DT_RANK + 2 * N_ST;
        let mut proj = vec![0.0_f32; b * pd];
        C::gemm_nt(&x_conv, &self.w_xproj, None, &mut proj, b, E, pd, n_threads);
        let mut dt_low = vec![0.0_f32; b * DT_RANK];
        for bi in 0..b {
            dt_low[bi * DT_RANK..(bi + 1) * DT_RANK].copy_from_slice(&proj[bi * pd..bi * pd + DT_RANK]);
        }
        let mut dt_raw = vec![0.0_f32; b * E];
        C::gemm_nt(&dt_low, &self.w_dt, Some(&self.b_dt), &mut dt_raw, b, DT_RANK, E, n_threads);

        let mut y = vec![0.0_f32; b * E];
        let a_row = self.a_row;
        let d_skip = &self.d_skip;
        if n_threads > 1 && b >= 4 {
            y.par_chunks_mut(E)
                .zip(st.ssm.par_chunks_mut(E * N_ST))
                .enumerate()
                .for_each(|(bi, (y_b, s_b))| {
                    let b_t = &proj[bi * pd + DT_RANK..bi * pd + DT_RANK + N_ST];
                    let c_t = &proj[bi * pd + DT_RANK + N_ST..(bi + 1) * pd];
                    let xc_b = &x_conv[bi * E..(bi + 1) * E];
                    let zg_b = &z_gate[bi * E..(bi + 1) * E];
                    let dt_b = &dt_raw[bi * E..(bi + 1) * E];
                    for ch in 0..E {
                        let dt = softplus(dt_b[ch]);
                        let xc = xc_b[ch];
                        let s_ch = &mut s_b[ch * N_ST..(ch + 1) * N_ST];
                        let mut acc = d_skip[ch] * xc;
                        for k in 0..N_ST {
                            let da = (dt * a_row[k]).exp();
                            let sn = da * s_ch[k] + dt * b_t[k] * xc;
                            s_ch[k] = sn;
                            acc += sn * c_t[k];
                        }
                        y_b[ch] = acc * C::silu(zg_b[ch]);
                    }
                });
        } else {
            for bi in 0..b {
                let b_t = &proj[bi * pd + DT_RANK..bi * pd + DT_RANK + N_ST];
                let c_t = &proj[bi * pd + DT_RANK + N_ST..(bi + 1) * pd];
                for ch in 0..E {
                    let dt = softplus(dt_raw[bi * E + ch]);
                    let xc = x_conv[bi * E + ch];
                    let s_off = (bi * E + ch) * N_ST;
                    let mut acc = d_skip[ch] * xc;
                    for k in 0..N_ST {
                        let da = (dt * a_row[k]).exp();
                        let sn = da * st.ssm[s_off + k] + dt * b_t[k] * xc;
                        st.ssm[s_off + k] = sn;
                        acc += sn * c_t[k];
                    }
                    y[bi * E + ch] = acc * C::silu(z_gate[bi * E + ch]);
                }
            }
        }

        let mut delta = vec![0.0_f32; b * D];
        C::gemm_nt(&y, &self.w_out, None, &mut delta, b, E, D, n_threads);
        for i in 0..b * D { x[i] += delta[i]; }
    }
}

struct MambaModel {
    emb: Vec<f32>,
    layers: Vec<MambaLayer>,
    g_f: Vec<f32>,
    w_head: Vec<f32>,
}

impl MambaModel {
    fn new() -> Self {
        Self {
            emb: C::init_uniform(VOCAB * D, 0.5, 0x1201),
            layers: (0..N_LAYERS).map(MambaLayer::new).collect(),
            g_f: vec![1.0; D],
            w_head: C::init_uniform(VOCAB * D, 0.12, 0x12F0),
        }
    }

    fn init_states(&self, b: usize) -> Vec<MambaState> {
        (0..N_LAYERS).map(|_| MambaState::new(b)).collect()
    }

    fn step_tokens(&self, x: &mut [f32], states: &mut [MambaState], b: usize, logits: &mut [f32], n_threads: usize) {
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

    let model = MambaModel::new();
    let tok_u64 = C::init_u64(BATCH_L * BATCH_B, 0x1302);
    let tok_batch: Vec<usize> = tok_u64.iter().map(|&u| (u as usize) % VOCAB).collect();

    let t0 = Instant::now();

    let mut st_b1 = model.init_states(1);
    let mut b1_lat_us = Vec::with_capacity(B1_TOKS);
    let mut exact_hash: u64 = 0xCBF29CE484222325;
    let mut cur_tok = 5usize;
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
    let ssm_norm = C::l2_norm_f64(&st_b1[N_LAYERS - 1].ssm);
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
    let chk = C::format_validation(&exact_str, ssm_norm, log1_norm, logb_norm);
    let throughput = ((BATCH_B * BATCH_L * BATCH_REPS) as f64) / (batch_ms / 1000.0);
    let p50 = C::percentile_us(&mut b1_lat_us, 50.0);
    let p99 = C::percentile_us(&mut b1_lat_us, 99.0);
    C::print_result("ex11_mamba_ssm", n_threads, elapsed_ms, &chk, p50, p99, batch_ms, 0.0, throughput, "tok/s");
}
