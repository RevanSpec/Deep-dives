//! EX02 — Autoencodeur Variationnel (VAE) (Rust natif : AVX2 + Rayon).

use lab04_nn as C;
use std::time::Instant;

const IN_DIM: usize = 256;
const H_DIM: usize = 128;
const Z_DIM: usize = 32;
const B1_N: usize = 64;
const BATCH_B: usize = 64;
const BATCH_REPS: usize = 16;
const TRAIN_B: usize = 64;
const TRAIN_STEPS: usize = 8;
const BETA: f32 = 0.05;
const EPS: f32 = 1e-5;
const OOD_THRESH: f32 = 0.35;

fn ln_gelu_fwd(
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    out: &mut [f32],
    y: &mut [f32],
    xn: &mut [f32],
    inv_std: &mut [f32],
    b: usize,
    d: usize,
) {
    let inv_d = 1.0_f32 / (d as f32);
    let k0 = 0.7978845608_f32;
    let k1 = 0.044715_f32;
    for i in 0..b {
        let base = i * d;
        let mut m = 0.0_f32;
        for j in 0..d {
            m += x[base + j];
        }
        m *= inv_d;
        let mut var = 0.0_f32;
        for j in 0..d {
            let df = x[base + j] - m;
            var += df * df;
        }
        let r = 1.0_f32 / (var * inv_d + EPS).sqrt();
        inv_std[i] = r;
        for j in 0..d {
            let nv = (x[base + j] - m) * r;
            xn[base + j] = nv;
            let yv = nv * gamma[j] + beta[j];
            y[base + j] = yv;
            let c = k0 * (yv + k1 * yv * yv * yv);
            out[base + j] = 0.5_f32 * yv * (1.0_f32 + c.tanh());
        }
    }
}

fn ln_gelu_bwd(
    d_out: &[f32],
    y: &[f32],
    xn: &[f32],
    inv_std: &[f32],
    gamma: &[f32],
    dx: &mut [f32],
    dgamma: &mut [f32],
    dbeta: &mut [f32],
    b: usize,
    d: usize,
) {
    dgamma.fill(0.0);
    dbeta.fill(0.0);
    let inv_d = 1.0_f32 / (d as f32);
    let k0 = 0.7978845608_f32;
    let k1 = 0.044715_f32;
    let mut dxn_buf = vec![0.0_f32; d];
    for i in 0..b {
        let base = i * d;
        let mut s_dy = 0.0_f32;
        let mut s_dy_xn = 0.0_f32;
        for j in 0..d {
            let yv = y[base + j];
            let c = k0 * (yv + k1 * yv * yv * yv);
            let th = c.tanh();
            let sech2 = 1.0_f32 - th * th;
            let dc = k0 * (1.0_f32 + 3.0_f32 * k1 * yv * yv);
            let dgelu = 0.5_f32 * (1.0_f32 + th) + 0.5_f32 * yv * sech2 * dc;
            let dy = d_out[base + j] * dgelu;
            dgamma[j] += dy * xn[base + j];
            dbeta[j] += dy;
            let dxn = dy * gamma[j];
            dxn_buf[j] = dxn;
            s_dy += dxn;
            s_dy_xn += dxn * xn[base + j];
        }
        let r = inv_std[i];
        for j in 0..d {
            dx[base + j] = (dxn_buf[j] - (s_dy + xn[base + j] * s_dy_xn) * inv_d) * r;
        }
    }
}

struct Param {
    w: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl Param {
    fn new(w: Vec<f32>) -> Self {
        let n = w.len();
        Self { w, m: vec![0.0; n], v: vec![0.0; n] }
    }
    fn step(&mut self, g: &[f32], lr: f32, wd: f32, step: usize) {
        C::adamw_step(&mut self.w, g, &mut self.m, &mut self.v, lr, wd, step);
    }
}

struct VAE {
    w_e1: Param,
    b_e1: Param,
    g_e1: Param,
    bt_e1: Param,
    w_mu: Param,
    b_mu: Param,
    w_lv: Param,
    b_lv: Param,
    w_d1: Param,
    b_d1: Param,
    g_d1: Param,
    bt_d1: Param,
    w_d2: Param,
    b_d2: Param,
}

impl VAE {
    fn new() -> Self {
        Self {
            w_e1: Param::new(C::init_uniform(H_DIM * IN_DIM, 0.10, 0x201)),
            b_e1: Param::new(C::init_uniform(H_DIM, 0.02, 0x202)),
            g_e1: Param::new(vec![1.0_f32; H_DIM]),
            bt_e1: Param::new(vec![0.0_f32; H_DIM]),
            w_mu: Param::new(C::init_uniform(Z_DIM * H_DIM, 0.10, 0x203)),
            b_mu: Param::new(C::init_uniform(Z_DIM, 0.02, 0x204)),
            w_lv: Param::new(C::init_uniform(Z_DIM * H_DIM, 0.08, 0x205)),
            b_lv: Param::new(vec![-0.5_f32; Z_DIM]),
            w_d1: Param::new(C::init_uniform(H_DIM * Z_DIM, 0.14, 0x206)),
            b_d1: Param::new(C::init_uniform(H_DIM, 0.02, 0x207)),
            g_d1: Param::new(vec![1.0_f32; H_DIM]),
            bt_d1: Param::new(vec![0.0_f32; H_DIM]),
            w_d2: Param::new(C::init_uniform(IN_DIM * H_DIM, 0.10, 0x208)),
            b_d2: Param::new(C::init_uniform(IN_DIM, 0.02, 0x209)),
        }
    }

    fn forward_infer(&self, x: &[f32], eps: &[f32], b: usize, x_hat: &mut [f32], mu: &mut [f32], n_threads: usize) {
        let mut h1 = vec![0.0_f32; b * H_DIM];
        let mut a1 = vec![0.0_f32; b * H_DIM];
        let mut y1 = vec![0.0_f32; b * H_DIM];
        let mut xn1 = vec![0.0_f32; b * H_DIM];
        let mut inv1 = vec![0.0_f32; b];
        let mut lv_raw = vec![0.0_f32; b * Z_DIM];
        let mut z = vec![0.0_f32; b * Z_DIM];
        let mut h2 = vec![0.0_f32; b * H_DIM];
        let mut a2 = vec![0.0_f32; b * H_DIM];

        C::gemm_nt(x, &self.w_e1.w, Some(&self.b_e1.w), &mut h1, b, IN_DIM, H_DIM, n_threads);
        ln_gelu_fwd(&h1, &self.g_e1.w, &self.bt_e1.w, &mut a1, &mut y1, &mut xn1, &mut inv1, b, H_DIM);
        C::gemm_nt(&a1, &self.w_mu.w, Some(&self.b_mu.w), mu, b, H_DIM, Z_DIM, n_threads);
        C::gemm_nt(&a1, &self.w_lv.w, Some(&self.b_lv.w), &mut lv_raw, b, H_DIM, Z_DIM, n_threads);
        for i in 0..b * Z_DIM {
            let lv = lv_raw[i].clamp(-6.0, 4.0);
            z[i] = mu[i] + (0.5_f32 * lv).exp() * eps[i];
        }
        C::gemm_nt(&z, &self.w_d1.w, Some(&self.b_d1.w), &mut h2, b, Z_DIM, H_DIM, n_threads);
        ln_gelu_fwd(&h2, &self.g_d1.w, &self.bt_d1.w, &mut a2, &mut y1, &mut xn1, &mut inv1, b, H_DIM);
        C::gemm_nt(&a2, &self.w_d2.w, Some(&self.b_d2.w), x_hat, b, H_DIM, IN_DIM, n_threads);
    }

    fn train_step(&mut self, x: &[f32], eps: &[f32], step: usize, n_threads: usize) -> f64 {
        let b = TRAIN_B;
        let mut h1 = vec![0.0_f32; b * H_DIM];
        let mut a1 = vec![0.0_f32; b * H_DIM];
        let mut y1 = vec![0.0_f32; b * H_DIM];
        let mut xn1 = vec![0.0_f32; b * H_DIM];
        let mut inv1 = vec![0.0_f32; b];
        let mut mu = vec![0.0_f32; b * Z_DIM];
        let mut lv_raw = vec![0.0_f32; b * Z_DIM];
        let mut lv = vec![0.0_f32; b * Z_DIM];
        let mut std_z = vec![0.0_f32; b * Z_DIM];
        let mut z = vec![0.0_f32; b * Z_DIM];
        let mut h2 = vec![0.0_f32; b * H_DIM];
        let mut a2 = vec![0.0_f32; b * H_DIM];
        let mut y2 = vec![0.0_f32; b * H_DIM];
        let mut xn2 = vec![0.0_f32; b * H_DIM];
        let mut inv2 = vec![0.0_f32; b];
        let mut x_hat = vec![0.0_f32; b * IN_DIM];

        C::gemm_nt(x, &self.w_e1.w, Some(&self.b_e1.w), &mut h1, b, IN_DIM, H_DIM, n_threads);
        ln_gelu_fwd(&h1, &self.g_e1.w, &self.bt_e1.w, &mut a1, &mut y1, &mut xn1, &mut inv1, b, H_DIM);
        C::gemm_nt(&a1, &self.w_mu.w, Some(&self.b_mu.w), &mut mu, b, H_DIM, Z_DIM, n_threads);
        C::gemm_nt(&a1, &self.w_lv.w, Some(&self.b_lv.w), &mut lv_raw, b, H_DIM, Z_DIM, n_threads);
        for i in 0..b * Z_DIM {
            let v = lv_raw[i].clamp(-6.0, 4.0);
            lv[i] = v;
            let s = (0.5_f32 * v).exp();
            std_z[i] = s;
            z[i] = mu[i] + s * eps[i];
        }
        C::gemm_nt(&z, &self.w_d1.w, Some(&self.b_d1.w), &mut h2, b, Z_DIM, H_DIM, n_threads);
        ln_gelu_fwd(&h2, &self.g_d1.w, &self.bt_d1.w, &mut a2, &mut y2, &mut xn2, &mut inv2, b, H_DIM);
        C::gemm_nt(&a2, &self.w_d2.w, Some(&self.b_d2.w), &mut x_hat, b, H_DIM, IN_DIM, n_threads);

        let mut recon = 0.0_f64;
        let mut dx_hat = vec![0.0_f32; b * IN_DIM];
        let rec_scale = 2.0_f32 / ((b * IN_DIM) as f32);
        for i in 0..b * IN_DIM {
            let df = x_hat[i] - x[i];
            recon += (df as f64) * (df as f64);
            dx_hat[i] = rec_scale * df;
        }
        recon /= (b * IN_DIM) as f64;

        let mut kl = 0.0_f64;
        let mut exp_lv = vec![0.0_f32; b * Z_DIM];
        for i in 0..b * Z_DIM {
            let el = lv[i].exp();
            exp_lv[i] = el;
            kl += (1.0_f32 + lv[i] - mu[i] * mu[i] - el) as f64;
        }
        kl = -0.5 * kl / ((b * Z_DIM) as f64);
        let elbo = recon + (BETA as f64) * kl;

        let mut dw_d2 = vec![0.0_f32; IN_DIM * H_DIM];
        C::gemm_tn(&dx_hat, &a2, &mut dw_d2, IN_DIM, b, H_DIM, n_threads);
        let mut db_d2 = vec![0.0_f32; IN_DIM];
        for i in 0..b {
            for j in 0..IN_DIM { db_d2[j] += dx_hat[i * IN_DIM + j]; }
        }
        let mut da2 = vec![0.0_f32; b * H_DIM];
        C::gemm(&dx_hat, &self.w_d2.w, None, &mut da2, b, IN_DIM, H_DIM, n_threads);
        let mut dh2 = vec![0.0_f32; b * H_DIM];
        let mut dg_d1 = vec![0.0_f32; H_DIM];
        let mut dbt_d1 = vec![0.0_f32; H_DIM];
        ln_gelu_bwd(&da2, &y2, &xn2, &inv2, &self.g_d1.w, &mut dh2, &mut dg_d1, &mut dbt_d1, b, H_DIM);
        let mut dw_d1 = vec![0.0_f32; H_DIM * Z_DIM];
        C::gemm_tn(&dh2, &z, &mut dw_d1, H_DIM, b, Z_DIM, n_threads);
        let mut db_d1 = vec![0.0_f32; H_DIM];
        for i in 0..b {
            for j in 0..H_DIM { db_d1[j] += dh2[i * H_DIM + j]; }
        }
        let mut dz = vec![0.0_f32; b * Z_DIM];
        C::gemm(&dh2, &self.w_d1.w, None, &mut dz, b, H_DIM, Z_DIM, n_threads);

        let kl_scale = BETA / ((b * Z_DIM) as f32);
        let mut dmu = vec![0.0_f32; b * Z_DIM];
        let mut dlv = vec![0.0_f32; b * Z_DIM];
        for i in 0..b * Z_DIM {
            dmu[i] = dz[i] + kl_scale * mu[i];
            let g_lv = dz[i] * (0.5_f32 * std_z[i] * eps[i]) + 0.5_f32 * kl_scale * (exp_lv[i] - 1.0_f32);
            dlv[i] = if lv_raw[i] > -6.0 && lv_raw[i] < 4.0 { g_lv } else { 0.0 };
        }
        let mut dw_mu = vec![0.0_f32; Z_DIM * H_DIM];
        C::gemm_tn(&dmu, &a1, &mut dw_mu, Z_DIM, b, H_DIM, n_threads);
        let mut db_mu = vec![0.0_f32; Z_DIM];
        let mut dw_lv = vec![0.0_f32; Z_DIM * H_DIM];
        C::gemm_tn(&dlv, &a1, &mut dw_lv, Z_DIM, b, H_DIM, n_threads);
        let mut db_lv = vec![0.0_f32; Z_DIM];
        for i in 0..b {
            for j in 0..Z_DIM {
                db_mu[j] += dmu[i * Z_DIM + j];
                db_lv[j] += dlv[i * Z_DIM + j];
            }
        }
        let mut da1 = vec![0.0_f32; b * H_DIM];
        let mut da1_b = vec![0.0_f32; b * H_DIM];
        C::gemm(&dmu, &self.w_mu.w, None, &mut da1, b, Z_DIM, H_DIM, n_threads);
        C::gemm(&dlv, &self.w_lv.w, None, &mut da1_b, b, Z_DIM, H_DIM, n_threads);
        for i in 0..b * H_DIM { da1[i] += da1_b[i]; }

        let mut dh1 = vec![0.0_f32; b * H_DIM];
        let mut dg_e1 = vec![0.0_f32; H_DIM];
        let mut dbt_e1 = vec![0.0_f32; H_DIM];
        ln_gelu_bwd(&da1, &y1, &xn1, &inv1, &self.g_e1.w, &mut dh1, &mut dg_e1, &mut dbt_e1, b, H_DIM);
        let mut dw_e1 = vec![0.0_f32; H_DIM * IN_DIM];
        C::gemm_tn(&dh1, x, &mut dw_e1, H_DIM, b, IN_DIM, n_threads);
        let mut db_e1 = vec![0.0_f32; H_DIM];
        for i in 0..b {
            for j in 0..H_DIM { db_e1[j] += dh1[i * H_DIM + j]; }
        }

        let lr = 3e-3_f32;
        let wd = 1e-3_f32;
        self.w_e1.step(&dw_e1, lr, wd, step);
        self.b_e1.step(&db_e1, lr, wd, step);
        self.g_e1.step(&dg_e1, lr, wd, step);
        self.bt_e1.step(&dbt_e1, lr, wd, step);
        self.w_mu.step(&dw_mu, lr, wd, step);
        self.b_mu.step(&db_mu, lr, wd, step);
        self.w_lv.step(&dw_lv, lr, wd, step);
        self.b_lv.step(&db_lv, lr, wd, step);
        self.w_d1.step(&dw_d1, lr, wd, step);
        self.b_d1.step(&db_d1, lr, wd, step);
        self.g_d1.step(&dg_d1, lr, wd, step);
        self.bt_d1.step(&dbt_d1, lr, wd, step);
        self.w_d2.step(&dw_d2, lr, wd, step);
        self.b_d2.step(&db_d2, lr, wd, step);

        elbo
    }
}

fn main() {
    let n_threads = C::get_threads();
    C::init_rayon(n_threads);

    let mut model = VAE::new();
    let x_b1 = C::init_uniform(B1_N * IN_DIM, 1.0, 0x301);
    let eps_b1 = C::init_normal(B1_N * Z_DIM, 1.0, 0x302);
    let x_batch = C::init_uniform(BATCH_B * IN_DIM, 1.0, 0x303);
    let eps_batch = C::init_normal(BATCH_B * Z_DIM, 1.0, 0x304);
    let x_train = C::init_uniform(TRAIN_B * IN_DIM, 1.0, 0x305);
    let eps_train = C::init_normal(TRAIN_B * Z_DIM, 1.0, 0x306);

    let t0 = Instant::now();

    let mut b1_lat_us = Vec::with_capacity(B1_N);
    let mut exact_hash: u64 = 0xCBF29CE484222325;
    let mut xh_1 = vec![0.0_f32; IN_DIM];
    let mut mu_1 = vec![0.0_f32; Z_DIM];
    for i in 0..B1_N {
        let ts = Instant::now();
        let xin = &x_b1[i * IN_DIM..(i + 1) * IN_DIM];
        model.forward_infer(xin, &eps_b1[i * Z_DIM..(i + 1) * Z_DIM], 1, &mut xh_1, &mut mu_1, n_threads);
        let mut s = 0.0_f32;
        for j in 0..IN_DIM {
            let d = xh_1[j] - xin[j];
            s += d * d;
        }
        let mse = s / (IN_DIM as f32);
        b1_lat_us.push(ts.elapsed().as_secs_f64() * 1_000_000.0);
        exact_hash = C::fnv1a_u64_step(exact_hash, if mse > OOD_THRESH { 1 } else { 0 });
    }

    let tb = Instant::now();
    let mut xh_b = vec![0.0_f32; BATCH_B * IN_DIM];
    let mut mu_b = vec![0.0_f32; BATCH_B * Z_DIM];
    for _ in 0..BATCH_REPS {
        model.forward_infer(&x_batch, &eps_batch, BATCH_B, &mut xh_b, &mut mu_b, n_threads);
    }
    let batch_ms = tb.elapsed().as_secs_f64() * 1000.0;
    for i in 0..BATCH_B {
        let row = &mu_b[i * Z_DIM..(i + 1) * Z_DIM];
        let mut best = 0usize;
        let mut bv = row[0].abs();
        for j in 1..Z_DIM {
            let av = row[j].abs();
            if av > bv { bv = av; best = j; }
        }
        exact_hash = C::fnv1a_u64_step(exact_hash, best as u64);
    }
    let batch_norm = C::l2_norm_f64(&xh_b);

    let tt = Instant::now();
    let mut elbo_init = 0.0_f64;
    let mut elbo_final = 0.0_f64;
    for step in 1..=TRAIN_STEPS {
        let loss = model.train_step(&x_train, &eps_train, step, n_threads);
        if step == 1 { elbo_init = loss; }
        elbo_final = loss;
    }
    let train_ms = tt.elapsed().as_secs_f64() * 1000.0;

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let exact_str = format!("{exact_hash:016x}");
    let chk = C::format_validation(&exact_str, elbo_init, elbo_final, batch_norm);
    let throughput = ((BATCH_B * BATCH_REPS) as f64) / (batch_ms / 1000.0);

    let p50 = C::percentile_us(&mut b1_lat_us, 50.0);
    let p99 = C::percentile_us(&mut b1_lat_us, 99.0);
    C::print_result("ex02_vae", n_threads, elapsed_ms, &chk, p50, p99, batch_ms, train_ms, throughput, "samples/s");
}
