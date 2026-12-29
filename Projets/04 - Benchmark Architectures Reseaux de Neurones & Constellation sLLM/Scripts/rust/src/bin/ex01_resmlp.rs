//! EX01 — ResMLP / SwiGLU + RMSNorm (Rust natif : -C target-cpu=native + Rayon).
//! 4 blocs résiduels SwiGLU (d=256, h=512), RMSNorm, tête 16 classes.
//! Inférence streaming B=1 (64 req) + Batch (8×B64) + Entraînement Backprop + AdamW (8 steps B=32).

use lab04_nn as C;
use std::time::Instant;

const IN_DIM: usize = 128;
const D: usize = 256;
const H: usize = 512;
const N_BLOCKS: usize = 4;
const N_CLS: usize = 16;
const B1_N: usize = 64;
const BATCH_B: usize = 64;
const BATCH_REPS: usize = 8;
const TRAIN_B: usize = 32;
const TRAIN_STEPS: usize = 8;
const EPS: f32 = 1e-5;

struct Block {
    gamma: Vec<f32>,
    w_gate: Vec<f32>, // [H, D]
    w_up: Vec<f32>,   // [H, D]
    w_down: Vec<f32>, // [D, H]
}

struct BlockState {
    m_gamma: Vec<f32>,
    v_gamma: Vec<f32>,
    m_gate: Vec<f32>,
    v_gate: Vec<f32>,
    m_up: Vec<f32>,
    v_up: Vec<f32>,
    m_down: Vec<f32>,
    v_down: Vec<f32>,
}

struct BlockCache {
    h_in: Vec<f32>,
    u: Vec<f32>,
    inv: Vec<f32>,
    g: Vec<f32>,
    v: Vec<f32>,
    mid: Vec<f32>,
}

struct ResMLP {
    w_in: Vec<f32>, // [D, IN_DIM]
    b_in: Vec<f32>, // [D]
    blocks: Vec<Block>,
    gamma_f: Vec<f32>,
    w_cls: Vec<f32>, // [N_CLS, D]
    b_cls: Vec<f32>, // [N_CLS]
}

struct OptState {
    m_win: Vec<f32>,
    v_win: Vec<f32>,
    m_bin: Vec<f32>,
    v_bin: Vec<f32>,
    blocks: Vec<BlockState>,
    m_gf: Vec<f32>,
    v_gf: Vec<f32>,
    m_wcls: Vec<f32>,
    v_wcls: Vec<f32>,
    m_bcls: Vec<f32>,
    v_bcls: Vec<f32>,
}

fn rmsnorm_batch(x: &[f32], gamma: &[f32], out: &mut [f32], inv: &mut [f32], b: usize, d: usize) {
    for i in 0..b {
        inv[i] = C::rms_norm_row(
            &x[i * d..(i + 1) * d],
            gamma,
            &mut out[i * d..(i + 1) * d],
            EPS,
        );
    }
}

fn rmsnorm_bwd_batch(
    d_out: &[f32],
    x: &[f32],
    gamma: &[f32],
    inv: &[f32],
    dx: &mut [f32],
    dgamma: &mut [f32],
    b: usize,
    d: usize,
) {
    dgamma.fill(0.0);
    let inv_d = 1.0_f32 / (d as f32);
    for i in 0..b {
        let r = inv[i];
        let base = i * d;
        let mut dot_val = 0.0_f32;
        for j in 0..d {
            let dy = d_out[base + j];
            let xv = x[base + j];
            dot_val += dy * gamma[j] * xv;
            dgamma[j] += dy * xv * r;
        }
        let c = dot_val * r * r * r * inv_d;
        for j in 0..d {
            dx[base + j] = d_out[base + j] * gamma[j] * r - x[base + j] * c;
        }
    }
}

fn cross_entropy_fwd_bwd(logits: &[f32], targets: &[usize], dlogits: &mut [f32], b: usize) -> f64 {
    let mut loss = 0.0_f64;
    let inv_b = 1.0_f32 / (b as f32);
    for i in 0..b {
        let base = i * N_CLS;
        let row = &logits[base..base + N_CLS];
        let drow = &mut dlogits[base..base + N_CLS];
        let mut mx = row[0];
        for j in 1..N_CLS {
            if row[j] > mx {
                mx = row[j];
            }
        }
        let mut s = 0.0_f32;
        for j in 0..N_CLS {
            let e = (row[j] - mx).exp();
            drow[j] = e;
            s += e;
        }
        let inv_s = 1.0_f32 / s;
        let t = targets[i];
        for j in 0..N_CLS {
            let p = drow[j] * inv_s;
            if j == t {
                let p64 = (p as f64).max(1e-12);
                loss -= p64.ln();
                drow[j] = (p - 1.0_f32) * inv_b;
            } else {
                drow[j] = p * inv_b;
            }
        }
    }
    loss / (b as f64)
}

impl ResMLP {
    fn new() -> Self {
        let w_in = C::init_uniform(D * IN_DIM, 0.12, 0x101);
        let b_in = C::init_uniform(D, 0.02, 0x102);
        let mut blocks = Vec::with_capacity(N_BLOCKS);
        for l in 0..N_BLOCKS {
            let base = 0x110 + (l as u64) * 16;
            blocks.push(Block {
                gamma: vec![1.0_f32; D],
                w_gate: C::init_uniform(H * D, 0.08, base + 1),
                w_up: C::init_uniform(H * D, 0.08, base + 2),
                w_down: C::init_uniform(D * H, 0.06, base + 3),
            });
        }
        let gamma_f = vec![1.0_f32; D];
        let w_cls = C::init_uniform(N_CLS * D, 0.10, 0x1F0);
        let b_cls = C::init_uniform(N_CLS, 0.02, 0x1F1);
        Self {
            w_in,
            b_in,
            blocks,
            gamma_f,
            w_cls,
            b_cls,
        }
    }

    fn new_opt(&self) -> OptState {
        let blocks = (0..N_BLOCKS)
            .map(|_| BlockState {
                m_gamma: vec![0.0; D],
                v_gamma: vec![0.0; D],
                m_gate: vec![0.0; H * D],
                v_gate: vec![0.0; H * D],
                m_up: vec![0.0; H * D],
                v_up: vec![0.0; H * D],
                m_down: vec![0.0; D * H],
                v_down: vec![0.0; D * H],
            })
            .collect();
        OptState {
            m_win: vec![0.0; D * IN_DIM],
            v_win: vec![0.0; D * IN_DIM],
            m_bin: vec![0.0; D],
            v_bin: vec![0.0; D],
            blocks,
            m_gf: vec![0.0; D],
            v_gf: vec![0.0; D],
            m_wcls: vec![0.0; N_CLS * D],
            v_wcls: vec![0.0; N_CLS * D],
            m_bcls: vec![0.0; N_CLS],
            v_bcls: vec![0.0; N_CLS],
        }
    }

    fn forward_infer(&self, x: &[f32], b: usize, logits: &mut [f32], n_threads: usize) {
        let mut h = vec![0.0_f32; b * D];
        let mut u = vec![0.0_f32; b * D];
        let mut inv = vec![0.0_f32; b];
        let mut g = vec![0.0_f32; b * H];
        let mut v = vec![0.0_f32; b * H];
        let mut mid = vec![0.0_f32; b * H];
        let mut delta = vec![0.0_f32; b * D];

        C::gemm_nt(x, &self.w_in, Some(&self.b_in), &mut h, b, IN_DIM, D, n_threads);
        for blk in &self.blocks {
            rmsnorm_batch(&h, &blk.gamma, &mut u, &mut inv, b, D);
            C::gemm_nt(&u, &blk.w_gate, None, &mut g, b, D, H, n_threads);
            C::gemm_nt(&u, &blk.w_up, None, &mut v, b, D, H, n_threads);
            for idx in 0..b * H {
                mid[idx] = C::silu(g[idx]) * v[idx];
            }
            C::gemm_nt(&mid, &blk.w_down, None, &mut delta, b, H, D, n_threads);
            for idx in 0..b * D {
                h[idx] += delta[idx];
            }
        }
        rmsnorm_batch(&h, &self.gamma_f, &mut u, &mut inv, b, D);
        C::gemm_nt(&u, &self.w_cls, Some(&self.b_cls), logits, b, D, N_CLS, n_threads);
    }

    fn train_step(
        &mut self,
        x: &[f32],
        targets: &[usize],
        opt: &mut OptState,
        step: usize,
        n_threads: usize,
    ) -> f64 {
        let b = TRAIN_B;
        let mut h = vec![0.0_f32; b * D];
        C::gemm_nt(x, &self.w_in, Some(&self.b_in), &mut h, b, IN_DIM, D, n_threads);

        let mut caches = Vec::with_capacity(N_BLOCKS);
        let mut delta = vec![0.0_f32; b * D];
        for blk in &self.blocks {
            let h_in = h.clone();
            let mut u = vec![0.0_f32; b * D];
            let mut inv = vec![0.0_f32; b];
            let mut g = vec![0.0_f32; b * H];
            let mut v = vec![0.0_f32; b * H];
            let mut mid = vec![0.0_f32; b * H];
            rmsnorm_batch(&h_in, &blk.gamma, &mut u, &mut inv, b, D);
            C::gemm_nt(&u, &blk.w_gate, None, &mut g, b, D, H, n_threads);
            C::gemm_nt(&u, &blk.w_up, None, &mut v, b, D, H, n_threads);
            for idx in 0..b * H {
                mid[idx] = C::silu(g[idx]) * v[idx];
            }
            C::gemm_nt(&mid, &blk.w_down, None, &mut delta, b, H, D, n_threads);
            for idx in 0..b * D {
                h[idx] = h_in[idx] + delta[idx];
            }
            caches.push(BlockCache { h_in, u, inv, g, v, mid });
        }

        let mut hf = vec![0.0_f32; b * D];
        let mut inv_f = vec![0.0_f32; b];
        rmsnorm_batch(&h, &self.gamma_f, &mut hf, &mut inv_f, b, D);
        let mut logits = vec![0.0_f32; b * N_CLS];
        C::gemm_nt(&hf, &self.w_cls, Some(&self.b_cls), &mut logits, b, D, N_CLS, n_threads);

        let mut dlogits = vec![0.0_f32; b * N_CLS];
        let loss = cross_entropy_fwd_bwd(&logits, targets, &mut dlogits, b);

        // Head gradients
        let mut dw_cls = vec![0.0_f32; N_CLS * D];
        C::gemm_tn(&dlogits, &hf, &mut dw_cls, N_CLS, b, D, n_threads);
        let mut db_cls = vec![0.0_f32; N_CLS];
        for i in 0..b {
            for c in 0..N_CLS {
                db_cls[c] += dlogits[i * N_CLS + c];
            }
        }
        let mut dhf = vec![0.0_f32; b * D];
        C::gemm(&dlogits, &self.w_cls, None, &mut dhf, b, N_CLS, D, n_threads);

        let mut dh = vec![0.0_f32; b * D];
        let mut dgamma_f = vec![0.0_f32; D];
        rmsnorm_bwd_batch(&dhf, &h, &self.gamma_f, &inv_f, &mut dh, &mut dgamma_f, b, D);

        let lr = 2e-3_f32;
        let wd = 1e-2_f32;

        // Backprop blocks (store grads before updating weights)
        let mut dmid = vec![0.0_f32; b * H];
        let mut dg = vec![0.0_f32; b * H];
        let mut dv = vec![0.0_f32; b * H];
        let mut du = vec![0.0_f32; b * D];
        let mut du2 = vec![0.0_f32; b * D];
        let mut dh_norm = vec![0.0_f32; b * D];
        let mut dw_down = vec![0.0_f32; D * H];
        let mut dw_gate = vec![0.0_f32; H * D];
        let mut dw_up = vec![0.0_f32; H * D];
        let mut dgamma = vec![0.0_f32; D];

        for l in (0..N_BLOCKS).rev() {
            let cache = &caches[l];
            C::gemm_tn(&dh, &cache.mid, &mut dw_down, D, b, H, n_threads);
            C::gemm(&dh, &self.blocks[l].w_down, None, &mut dmid, b, D, H, n_threads);
            for idx in 0..b * H {
                let dm = dmid[idx];
                let gv = cache.g[idx];
                let uv = cache.v[idx];
                let sig = C::sigmoid(gv);
                let silu = gv * sig;
                let dsilu = sig * (1.0_f32 + gv * (1.0_f32 - sig));
                dv[idx] = dm * silu;
                dg[idx] = dm * uv * dsilu;
            }
            C::gemm_tn(&dg, &cache.u, &mut dw_gate, H, b, D, n_threads);
            C::gemm_tn(&dv, &cache.u, &mut dw_up, H, b, D, n_threads);
            C::gemm(&dg, &self.blocks[l].w_gate, None, &mut du, b, H, D, n_threads);
            C::gemm(&dv, &self.blocks[l].w_up, None, &mut du2, b, H, D, n_threads);
            for idx in 0..b * D {
                du[idx] += du2[idx];
            }
            rmsnorm_bwd_batch(
                &du,
                &cache.h_in,
                &self.blocks[l].gamma,
                &cache.inv,
                &mut dh_norm,
                &mut dgamma,
                b,
                D,
            );
            for idx in 0..b * D {
                dh[idx] += dh_norm[idx];
            }
            // Safe to update block l weights now (already propagated past block l)
            let blk = &mut self.blocks[l];
            let st = &mut opt.blocks[l];
            C::adamw_step(&mut blk.gamma, &dgamma, &mut st.m_gamma, &mut st.v_gamma, lr, wd, step);
            C::adamw_step(&mut blk.w_gate, &dw_gate, &mut st.m_gate, &mut st.v_gate, lr, wd, step);
            C::adamw_step(&mut blk.w_up, &dw_up, &mut st.m_up, &mut st.v_up, lr, wd, step);
            C::adamw_step(&mut blk.w_down, &dw_down, &mut st.m_down, &mut st.v_down, lr, wd, step);
        }

        let mut dw_in = vec![0.0_f32; D * IN_DIM];
        C::gemm_tn(&dh, x, &mut dw_in, D, b, IN_DIM, n_threads);
        let mut db_in = vec![0.0_f32; D];
        for i in 0..b {
            for j in 0..D {
                db_in[j] += dh[i * D + j];
            }
        }

        C::adamw_step(&mut self.w_in, &dw_in, &mut opt.m_win, &mut opt.v_win, lr, wd, step);
        C::adamw_step(&mut self.b_in, &db_in, &mut opt.m_bin, &mut opt.v_bin, lr, wd, step);
        C::adamw_step(&mut self.gamma_f, &dgamma_f, &mut opt.m_gf, &mut opt.v_gf, lr, wd, step);
        C::adamw_step(&mut self.w_cls, &dw_cls, &mut opt.m_wcls, &mut opt.v_wcls, lr, wd, step);
        C::adamw_step(&mut self.b_cls, &db_cls, &mut opt.m_bcls, &mut opt.v_bcls, lr, wd, step);

        loss
    }
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = row[0];
    for i in 1..row.len() {
        if row[i] > best_v {
            best_v = row[i];
            best = i;
        }
    }
    best
}

fn main() {
    let n_threads = C::get_threads();
    C::init_rayon(n_threads);

    let mut model = ResMLP::new();
    let mut opt = model.new_opt();
    let x_b1 = C::init_uniform(B1_N * IN_DIM, 1.0, 0x201);
    let x_batch = C::init_uniform(BATCH_B * IN_DIM, 1.0, 0x202);
    let x_train = C::init_uniform(TRAIN_B * IN_DIM, 1.0, 0x203);
    let y_train: Vec<usize> = (0..TRAIN_B).map(|i| (i * 7 + 3) % N_CLS).collect();

    let t0 = Instant::now();

    // Phase 1 : Streaming B=1
    let mut b1_lat_us = Vec::with_capacity(B1_N);
    let mut exact_hash: u64 = 0xCBF29CE484222325;
    let mut logits_1 = vec![0.0_f32; N_CLS];
    for i in 0..B1_N {
        let ts = Instant::now();
        model.forward_infer(&x_b1[i * IN_DIM..(i + 1) * IN_DIM], 1, &mut logits_1, n_threads);
        b1_lat_us.push(ts.elapsed().as_secs_f64() * 1_000_000.0);
        exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&logits_1) as u64);
    }

    // Phase 2 : Batch
    let tb = Instant::now();
    let mut logits_b = vec![0.0_f32; BATCH_B * N_CLS];
    for _ in 0..BATCH_REPS {
        model.forward_infer(&x_batch, BATCH_B, &mut logits_b, n_threads);
    }
    let batch_ms = tb.elapsed().as_secs_f64() * 1000.0;
    for i in 0..BATCH_B {
        exact_hash = C::fnv1a_u64_step(exact_hash, argmax(&logits_b[i * N_CLS..(i + 1) * N_CLS]) as u64);
    }
    let batch_norm = C::l2_norm_f64(&logits_b);

    // Phase 3 : Training
    let tt = Instant::now();
    let mut loss_init = 0.0_f64;
    let mut loss_final = 0.0_f64;
    for step in 1..=TRAIN_STEPS {
        let loss = model.train_step(&x_train, &y_train, &mut opt, step, n_threads);
        if step == 1 {
            loss_init = loss;
        }
        loss_final = loss;
    }
    let train_ms = tt.elapsed().as_secs_f64() * 1000.0;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let exact_str = format!("{exact_hash:016x}");
    let chk = C::format_validation(&exact_str, loss_init, loss_final, batch_norm);
    let throughput = ((BATCH_B * BATCH_REPS) as f64) / (batch_ms / 1000.0);

    let p50 = C::percentile_us(&mut b1_lat_us, 50.0);
    let p99 = C::percentile_us(&mut b1_lat_us, 99.0);
    C::print_result(
        "ex01_resmlp",
        n_threads,
        elapsed_ms,
        &chk,
        p50,
        p99,
        batch_ms,
        train_ms,
        throughput,
        "samples/s",
    );
}
