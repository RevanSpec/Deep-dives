use std::time::Instant;

const N: usize = 2_048;
const D: usize = 32;
const K: usize = 16;
const ITERS: usize = 15;
const SCALE: f64 = 1.0 / 9007199254740992.0;

#[inline(always)]
fn next_f64(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    let u = z ^ (z >> 31);
    ((u >> 11) as f64 * SCALE) * 3.0 - 1.5
}

#[inline(always)]
fn dist2_32(x: &[f64], c: &[f64]) -> f64 {
    let mut acc0 = 0.0_f64;
    let mut acc1 = 0.0_f64;
    let mut acc2 = 0.0_f64;
    let mut acc3 = 0.0_f64;
    let mut j = 0;
    while j < D {
        let d0 = x[j] - c[j];
        let d1 = x[j + 1] - c[j + 1];
        let d2 = x[j + 2] - c[j + 2];
        let d3 = x[j + 3] - c[j + 3];
        acc0 += d0 * d0;
        acc1 += d1 * d1;
        acc2 += d2 * d2;
        acc3 += d3 * d3;
        j += 4;
    }
    (acc0 + acc1) + (acc2 + acc3)
}

fn run_benchmark() -> String {
    let mut state: u64 = 0x2323232323232323;
    let mut x_data = vec![0.0_f64; N * D];
    for v in &mut x_data {
        *v = next_f64(&mut state);
    }
    let mut c_data = vec![0.0_f64; K * D];
    for v in &mut c_data {
        *v = next_f64(&mut state);
    }

    let mut argmin_sum: u64 = 0;
    let mut total_score: f64 = 0.0;

    for it in 0..ITERS {
        let gamma = 0.08 + (it as f64) * 0.0003;
        for i in 0..N {
            let x_slice = &x_data[i * D..(i + 1) * D];
            let mut best_k: usize = 0;
            let mut best_d: f64 = 1e300;
            let mut d_buf = [0.0_f64; K];
            for k in 0..K {
                let c_slice = &c_data[k * D..(k + 1) * D];
                let d2 = dist2_32(x_slice, c_slice);
                d_buf[k] = d2;
                if d2 < best_d {
                    best_d = d2;
                    best_k = k;
                }
            }
            argmin_sum += best_k as u64;
            for k in 0..K {
                total_score += (-gamma * d_buf[k]).exp();
            }
        }
    }

    let quant = (total_score * 100.0 + 0.5) as i64;
    format!("{argmin_sum}:{quant}")
}

fn main() {
    let t0 = Instant::now();
    let checksum = run_benchmark();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "RESULT|exercise=ex23_am_simd_contracts|lang=rust|elapsed_ms={:.3}|checksum={}",
        elapsed_ms, checksum
    );
}
