use std::thread;
use std::time::Instant;

const BATCH: usize = 4;
const SEQ: usize = 2048;
const M: usize = BATCH * SEQ; // 8192 tokens
const D: usize = 4096; // Llama-3 8B hidden dim
const HALF_D: usize = D / 2;
const EPS: f32 = 1.0e-6;

fn build_inputs() -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let total = M * D;
    let mut x = vec![0.0f32; total];
    let mut u = vec![0.0f32; total];
    for t in 0..M {
        let base = t * D;
        let row_scale = if t % 64 == 0 {
            1.0e-4f32
        } else if t % 97 == 0 {
            10.0f32
        } else {
            1.0f32
        };
        for d in 0..D {
            let idx = (base + d) as u32;
            x[base + d] = ((idx.wrapping_mul(2654435761) >> 24) as i32 - 128) as f32 * 0.02 * row_scale;
            u[base + d] = ((idx.wrapping_mul(2246822519) >> 24) as i32 - 128) as f32 * 0.02;
        }
    }
    let mut gamma = vec![0.0f32; D];
    for d in 0..D {
        gamma[d] = 0.75 + (((d as u32).wrapping_mul(17) & 63) as f32) * 0.01;
    }
    let mut cos_tab = vec![0.0f32; SEQ * HALF_D];
    let mut sin_tab = vec![0.0f32; SEQ * HALF_D];
    let mut inv_freq = vec![0.0f64; HALF_D];
    for k in 0..HALF_D {
        inv_freq[k] = 10000.0f64.powf(-(2.0 * k as f64) / (D as f64));
    }
    for pos in 0..SEQ {
        let row = pos * HALF_D;
        let pf = pos as f64;
        for k in 0..HALF_D {
            let ang = pf * inv_freq[k];
            cos_tab[row + k] = ang.cos() as f32;
            sin_tab[row + k] = ang.sin() as f32;
        }
    }
    (x, u, gamma, cos_tab, sin_tab)
}

fn main() {
    let (x, u, gamma, cos_tab, sin_tab) = build_inputs();
    let mut y = vec![0.0f32; M * D];
    let n_threads = thread::available_parallelism().map(|v| v.get()).unwrap_or(8);
    let chunk_rows = (M + n_threads - 1) / n_threads;

    let t0 = Instant::now();
    thread::scope(|s| {
        for (tid, y_chunk) in y.chunks_mut(chunk_rows * D).enumerate() {
            let r0 = tid * chunk_rows;
            let x_ref = &x;
            let u_ref = &u;
            let g_ref = &gamma;
            let c_ref = &cos_tab;
            let s_ref = &sin_tab;
            s.spawn(move || {
                let n_rows = y_chunk.len() / D;
                for lr in 0..n_rows {
                    let t = r0 + lr;
                    let base = t * D;
                    let x_row = &x_ref[base..base + D];
                    let u_row = &u_ref[base..base + D];
                    let y_row = &mut y_chunk[lr * D..(lr + 1) * D];

                    let mut ss = 0.0f32;
                    for &v in x_row {
                        ss += v * v;
                    }
                    let inv_rms = 1.0f32 / (ss / (D as f32) + EPS).sqrt();

                    let pos = t % SEQ;
                    let cs_row = &c_ref[pos * HALF_D..(pos + 1) * HALF_D];
                    let sn_row = &s_ref[pos * HALF_D..(pos + 1) * HALF_D];

                    for k in 0..HALF_D {
                        let d0 = 2 * k;
                        let d1 = d0 + 1;
                        let x0 = x_row[d0] * inv_rms * g_ref[d0];
                        let x1 = x_row[d1] * inv_rms * g_ref[d1];
                        let cs = cs_row[k];
                        let sn = sn_row[k];
                        let r0_v = x0 * cs - x1 * sn;
                        let r1_v = x0 * sn + x1 * cs;
                        y_row[d0] = (r0_v / (1.0 + (-r0_v).exp())) * u_row[d0];
                        y_row[d1] = (r1_v / (1.0 + (-r1_v).exp())) * u_row[d1];
                    }
                }
            });
        }
    });
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &y {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let bytes = (3.0 * (M as f64) * (D as f64) + 2.0 * (SEQ as f64) * (HALF_D as f64)) * 4.0;
    let gbs = bytes / (ms * 1.0e6);

    println!(
        "RESULT|exercise=ex10_llm_block_fused|lang=rust_cpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb=0.00|metric_name=GB/s|metric_val={:.3}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}:{:.5}",
        ms,
        ms,
        gbs,
        l2,
        sum,
        y[0],
        y[64 * D + 1],
        y[97 * D + 2048],
        y[(M - 1) * D + D - 1]
    );
}
