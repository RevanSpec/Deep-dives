// EX17 - Machine Learning : PCA / SVD Spectrale (Power Iteration + Gram-Schmidt + Deflation) - Rust.

use std::time::Instant;

const N_SAMPLES: usize = 2400;
const D_DIM: usize = 40;
const K_COMP: usize = 8;
const POWER_ITERS: usize = 60;
const MULT: u64 = 2685821657736338717;
const SCALE: f64 = 1.0 / 9007199254740992.0;

#[inline]
fn next_u01(state: &mut u64) -> f64 {
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    let r = state.wrapping_mul(MULT);
    ((r >> 11) as f64) * SCALE
}

fn generate_low_rank_data(n: usize, d: usize) -> Vec<f64> {
    let mut state: u64 = 0x5043415F53564431;
    let scales: [f64; 8] = [12.0, 8.5, 6.0, 4.2, 2.8, 1.9, 1.2, 0.7];
    let n_lat = scales.len();

    let mut basis = vec![0.0f64; n_lat * d];
    for val in basis.iter_mut() {
        *val = next_u01(&mut state) * 2.0 - 1.0;
    }

    let mut x = vec![0.0f64; n * d];
    let mut z_lat = [0.0f64; 8];
    for i in 0..n {
        let row = i * d;
        for k in 0..n_lat {
            z_lat[k] = (next_u01(&mut state) * 2.0 - 1.0) * scales[k];
        }
        for j in 0..d {
            let un = next_u01(&mut state);
            let mut val = (un * 2.0 - 1.0) * 0.15 + (((j % 5) as isize - 2) as f64) * 1.3;
            for k in 0..n_lat {
                val += z_lat[k] * basis[k * d + j];
            }
            x[row + j] = val;
        }
    }
    x
}

fn run_pca(x_in: &[f64], n: usize, d: usize, k_comp: usize) -> (u8, f64, f64) {
    let mut xc = x_in.to_vec();
    let mut means = vec![0.0f64; d];
    for i in 0..n {
        let row = i * d;
        for j in 0..d {
            means[j] += xc[row + j];
        }
    }
    let inv_n = 1.0 / (n as f64);
    for j in 0..d {
        means[j] *= inv_n;
    }
    for i in 0..n {
        let row = i * d;
        for j in 0..d {
            xc[row + j] -= means[j];
        }
    }

    let mut cov = vec![0.0f64; d * d];
    let inv_nm1 = 1.0 / ((n - 1) as f64);
    for i in 0..n {
        let row = i * d;
        for r in 0..d {
            let xir = xc[row + r];
            let c_off = r * d;
            for c in r..d {
                cov[c_off + c] += xir * xc[row + c];
            }
        }
    }
    let mut total_var = 0.0f64;
    for r in 0..d {
        for c in r..d {
            let val = cov[r * d + c] * inv_nm1;
            cov[r * d + c] = val;
            cov[c * d + r] = val;
        }
        total_var += cov[r * d + r];
    }

    let mut cov_work = cov;
    let mut comps = vec![0.0f64; k_comp * d];
    let mut eigvals = vec![0.0f64; k_comp];

    for comp in 0..k_comp {
        let mut v: Vec<f64> = (0..d)
            .map(|j| 1.0 / (d as f64).sqrt() + 0.01 * (((j * (comp + 3)) % 7) as f64))
            .collect();
        let mut w = vec![0.0f64; d];

        for _ in 0..POWER_ITERS {
            for r in 0..d {
                let r_off = r * d;
                let mut s = 0.0f64;
                for c in 0..d {
                    s += cov_work[r_off + c] * v[c];
                }
                w[r] = s;
            }
            for prev in 0..comp {
                let p_off = prev * d;
                let mut dot = 0.0f64;
                for j in 0..d {
                    dot += w[j] * comps[p_off + j];
                }
                for j in 0..d {
                    w[j] -= dot * comps[p_off + j];
                }
            }
            let mut norm2 = 0.0f64;
            for j in 0..d {
                norm2 += w[j] * w[j];
            }
            let inv_norm = 1.0 / norm2.sqrt();
            for j in 0..d {
                v[j] = w[j] * inv_norm;
            }
        }

        let mut max_idx = 0usize;
        let mut max_abs = v[0].abs();
        for j in 1..d {
            if v[j].abs() > max_abs {
                max_abs = v[j].abs();
                max_idx = j;
            }
        }
        if v[max_idx] < 0.0 {
            for val in v.iter_mut() {
                *val = -*val;
            }
        }

        let mut lam = 0.0f64;
        for r in 0..d {
            let r_off = r * d;
            let mut s = 0.0f64;
            for c in 0..d {
                s += cov_work[r_off + c] * v[c];
            }
            lam += v[r] * s;
        }
        eigvals[comp] = lam;

        let dst_off = comp * d;
        for j in 0..d {
            comps[dst_off + j] = v[j];
        }
        for r in 0..d {
            let vr = lam * v[r];
            let r_off = r * d;
            for c in 0..d {
                cov_work[r_off + c] -= vr * v[c];
            }
        }
    }

    let mut ortho_ok: u8 = 1;
    for a in 0..k_comp {
        for b in 0..k_comp {
            let mut dot = 0.0f64;
            for j in 0..d {
                dot += comps[a * d + j] * comps[b * d + j];
            }
            let target = if a == b { 1.0 } else { 0.0 };
            if (dot - target).abs() > 1.0e-7 {
                ortho_ok = 0;
            }
        }
    }

    let mut recon_err = 0.0f64;
    let mut scores = vec![0.0f64; k_comp];
    for i in 0..n {
        let row = i * d;
        for comp in 0..k_comp {
            let c_off = comp * d;
            let mut s = 0.0f64;
            for j in 0..d {
                s += xc[row + j] * comps[c_off + j];
            }
            scores[comp] = s;
        }
        for j in 0..d {
            let mut rec = 0.0f64;
            for comp in 0..k_comp {
                rec += scores[comp] * comps[comp * d + j];
            }
            let diff = xc[row + j] - rec;
            recon_err += diff * diff;
        }
    }

    let mut eig_sum = 0.0f64;
    for &ev in &eigvals {
        eig_sum += ev;
    }
    let explained_ratio = eig_sum / total_var;
    let recon_mse = recon_err / ((n * d) as f64);
    (ortho_ok, explained_ratio, recon_mse)
}

fn main() {
    let x = generate_low_rank_data(N_SAMPLES, D_DIM);
    let t0 = Instant::now();
    let (ortho_ok, explained, recon_mse) = run_pca(&x, N_SAMPLES, D_DIM, K_COMP);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let exp_q = (explained * 10_000.0 + 0.5) as i64;
    let mse_q = (recon_mse * 100_000.0 + 0.5) as i64;
    println!(
        "RESULT|exercise=ex17_ml_pca_svd|lang=rust|elapsed_ms={:.6}|checksum={}:{}:{}",
        elapsed_ms, ortho_ok, exp_q, mse_q
    );
}
