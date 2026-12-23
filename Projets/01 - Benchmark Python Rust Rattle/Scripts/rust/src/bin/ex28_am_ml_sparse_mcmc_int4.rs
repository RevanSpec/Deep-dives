use std::time::Instant;

const SCALE: f64 = 1.0 / 9007199254740992.0;
const TWO_PI: f64 = 6.283185307179586;

const GNN_V: usize = 2_048;
const GNN_DEG: usize = 12;
const GNN_F0: usize = 16;
const GNN_F1: usize = 16;
const GNN_F2: usize = 8;

const MCMC_CHAINS: usize = 8;
const MCMC_STEPS: usize = 6_000;
const MCMC_BURN: usize = 1_000;

const Q4_M: usize = 256;
const Q4_K: usize = 256;
const Q4_GROUP: usize = 32;
const Q4_VECS: usize = 32;

#[inline(always)]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

#[inline(always)]
fn next_u01(state: &mut u64) -> f64 {
    (splitmix64(state) >> 11) as f64 * SCALE
}

#[inline(always)]
fn round_i64(x: f64) -> i64 {
    if x >= 0.0 {
        (x + 0.5) as i64
    } else {
        (x - 0.5) as i64
    }
}

#[inline(always)]
fn log_posterior_4d(x0: f64, x1: f64, x2: f64, x3: f64) -> f64 {
    let d1 = x1 - 0.5 * x0 * x0;
    let d2 = x2 - 0.3 * x1;
    -0.5 * (x0 * x0 + 4.0 * d1 * d1 + 2.0 * d2 * d2 + x3 * x3)
}

fn run_benchmark() -> String {
    let mut state: u64 = 0x2828282828282828;

    // BLOC 1 : GNN Creux (2 couches GCN : SpMM CSR + MatMul + ReLU)
    let n_edges = GNN_V * GNN_DEG;
    let mut row_ptr = vec![0usize; GNN_V + 1];
    for u in 0..=GNN_V {
        row_ptr[u] = u * GNN_DEG;
    }
    let mut col_idx = vec![0usize; n_edges];
    let edge_val = vec![1.0_f64 / (GNN_DEG as f64); n_edges];
    for e in 0..n_edges {
        col_idx[e] = (splitmix64(&mut state) as usize) % GNN_V;
    }

    let mut h0 = vec![0.0_f64; GNN_V * GNN_F0];
    for v in &mut h0 {
        *v = next_u01(&mut state) * 2.0 - 1.0;
    }
    let mut w1 = vec![0.0_f64; GNN_F0 * GNN_F1];
    for v in &mut w1 {
        *v = (next_u01(&mut state) * 2.0 - 1.0) * 0.35;
    }
    let mut w2 = vec![0.0_f64; GNN_F1 * GNN_F2];
    for v in &mut w2 {
        *v = (next_u01(&mut state) * 2.0 - 1.0) * 0.35;
    }

    let mut agg1 = vec![0.0_f64; GNN_V * GNN_F0];
    for u in 0..GNN_V {
        let base_u = u * GNN_F0;
        for e in row_ptr[u]..row_ptr[u + 1] {
            let base_v = col_idx[e] * GNN_F0;
            let w = edge_val[e];
            for f in 0..GNN_F0 {
                agg1[base_u + f] += w * h0[base_v + f];
            }
        }
    }

    let mut h1 = vec![0.0_f64; GNN_V * GNN_F1];
    for u in 0..GNN_V {
        let bu = u * GNN_F0;
        let bo = u * GNN_F1;
        for o in 0..GNN_F1 {
            let mut s = 0.0_f64;
            for f in 0..GNN_F0 {
                s += agg1[bu + f] * w1[f * GNN_F1 + o];
            }
            h1[bo + o] = if s > 0.0 { s } else { 0.0 };
        }
    }

    let mut agg2 = vec![0.0_f64; GNN_V * GNN_F1];
    for u in 0..GNN_V {
        let base_u = u * GNN_F1;
        for e in row_ptr[u]..row_ptr[u + 1] {
            let base_v = col_idx[e] * GNN_F1;
            let w = edge_val[e];
            for f in 0..GNN_F1 {
                agg2[base_u + f] += w * h1[base_v + f];
            }
        }
    }

    let mut gnn_sum = 0.0_f64;
    for u in 0..GNN_V {
        let bu = u * GNN_F1;
        for o in 0..GNN_F2 {
            let mut s = 0.0_f64;
            for f in 0..GNN_F1 {
                s += agg2[bu + f] * w2[f * GNN_F2 + o];
            }
            if s > 0.0 {
                gnn_sum += s;
            }
        }
    }
    let gnn_q = round_i64(gnn_sum * 100.0);

    // BLOC 2 : MCMC Bayésien 4D (Metropolis-Hastings)
    let mut mcmc_accept: usize = 0;
    let mut post_sum = 0.0_f64;
    let mut post_n: usize = 0;

    for c in 0..MCMC_CHAINS {
        let cf = c as f64;
        let mut x0 = -0.8 + cf * 0.25;
        let mut x1 = 0.2 * cf - 0.7;
        let mut x2 = 0.1 * cf;
        let mut x3 = -0.3 + 0.08 * cf;
        let mut lp = log_posterior_4d(x0, x1, x2, x3);

        for step in 0..MCMC_STEPS {
            let mut u1 = next_u01(&mut state);
            let u2 = next_u01(&mut state);
            let mut u3 = next_u01(&mut state);
            let u4 = next_u01(&mut state);
            let mut ua = next_u01(&mut state);

            if u1 < 1e-12 {
                u1 = 1e-12;
            }
            if u3 < 1e-12 {
                u3 = 1e-12;
            }
            if ua < 1e-12 {
                ua = 1e-12;
            }

            let r1 = (-2.0 * u1.ln()).sqrt() * 0.35;
            let t1 = TWO_PI * u2;
            let r2 = (-2.0 * u3.ln()).sqrt() * 0.35;
            let t2 = TWO_PI * u4;

            let p0 = x0 + r1 * t1.cos();
            let p1 = x1 + r1 * t1.sin();
            let p2 = x2 + r2 * t2.cos();
            let p3 = x3 + r2 * t2.sin();

            let lp_new = log_posterior_4d(p0, p1, p2, p3);
            if ua.ln() < lp_new - lp {
                x0 = p0;
                x1 = p1;
                x2 = p2;
                x3 = p3;
                lp = lp_new;
                mcmc_accept += 1;
            }

            if step >= MCMC_BURN {
                post_sum += x0 + x1 + x2 + x3;
                post_n += 1;
            }
        }
    }
    let mcmc_q = round_i64((post_sum / (post_n as f64)) * 1000.0);

    // BLOC 3 : GEMV Quantifié INT4 Bit-Packé (Q4_0)
    let mut packed = vec![0u8; Q4_M * (Q4_K / 2)];
    for b in &mut packed {
        *b = (splitmix64(&mut state) & 0xFF) as u8;
    }
    let n_groups = Q4_K / Q4_GROUP;
    let mut scales = vec![0.0_f64; Q4_M * n_groups];
    for s in &mut scales {
        *s = 0.02 + next_u01(&mut state) * 0.08;
    }
    let mut acts = vec![0.0_f64; Q4_VECS * Q4_K];
    for a in &mut acts {
        *a = next_u01(&mut state) * 2.0 - 1.0;
    }

    let mut int4_sum = 0.0_f64;
    for b in 0..Q4_VECS {
        let a_base = b * Q4_K;
        for m in 0..Q4_M {
            let w_row = m * (Q4_K / 2);
            let s_row = m * n_groups;
            let mut acc = 0.0_f64;
            for g in 0..n_groups {
                let sc = scales[s_row + g];
                let p_off = w_row + g * 16;
                let a_off = a_base + g * 32;
                let mut g_acc = 0.0_f64;
                for j in 0..16 {
                    let byte = packed[p_off + j];
                    let w_lo = ((byte & 0x0F) as i32 - 8) as f64;
                    let w_hi = (((byte >> 4) & 0x0F) as i32 - 8) as f64;
                    g_acc += w_lo * acts[a_off + 2 * j] + w_hi * acts[a_off + 2 * j + 1];
                }
                acc += g_acc * sc;
            }
            int4_sum += acc;
        }
    }

    let int4_q = round_i64(int4_sum * 10.0);
    format!("{gnn_q}:{mcmc_accept}:{mcmc_q}:{int4_q}")
}

fn main() {
    let t0 = Instant::now();
    let checksum = run_benchmark();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "RESULT|exercise=ex28_am_ml_sparse_mcmc_int4|lang=rust|elapsed_ms={:.3}|checksum={}",
        elapsed_ms, checksum
    );
}
