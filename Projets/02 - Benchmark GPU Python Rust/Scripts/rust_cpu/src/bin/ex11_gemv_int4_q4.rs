use std::thread;
use std::time::Instant;

const OUT: usize = 11_008; // Llama-7B FFN gate_proj
const IN: usize = 4_096;
const GROUP: usize = 32;
const NB: usize = IN / GROUP; // 128
const WORDS_PER_BLK: usize = 4; // 32 nibbles = 4 u32
const ITERS: usize = 10;

fn build_q4() -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let n_words = OUT * NB * WORDS_PER_BLK;
    let n_blks = OUT * NB;
    let mut qs = vec![0u32; n_words];
    let mut scales = vec![0.0f32; n_blks];
    let mut x0 = vec![0.0f32; IN];

    for w in 0..n_words {
        qs[w] = (w as u32).wrapping_mul(2654435761) ^ 0xA5A5_5A5A;
    }
    for b in 0..n_blks {
        scales[b] = 0.005 + ((b as u32).wrapping_mul(2246822519) >> 24) as f32 * 0.0001;
    }
    for c in 0..IN {
        x0[c] = (((c as u32).wrapping_mul(3266489917) >> 24) as i32 - 128) as f32 * 0.01;
    }
    (qs, scales, x0)
}

fn main() {
    let (qs, scales, x0) = build_q4();
    let mut x = x0.clone();
    let mut y = vec![0.0f32; OUT];
    let n_threads = thread::available_parallelism().map(|v| v.get()).unwrap_or(8);
    let chunk = (OUT + n_threads - 1) / n_threads;

    let t0 = Instant::now();
    for _ in 0..ITERS {
        thread::scope(|s| {
            for (tid, y_c) in y.chunks_mut(chunk).enumerate() {
                let r0 = tid * chunk;
                let qs_ref = &qs;
                let sc_ref = &scales;
                let x_ref = &x;
                s.spawn(move || {
                    for lr in 0..y_c.len() {
                        let r = r0 + lr;
                        let blk_base = r * NB;
                        let mut row_acc = 0.0f32;
                        for b in 0..NB {
                            let sc = sc_ref[blk_base + b];
                            let w_base = (blk_base + b) * WORDS_PER_BLK;
                            let x_base = b * GROUP;
                            let mut blk_acc = 0.0f32;
                            for j in 0..WORDS_PER_BLK {
                                let word = qs_ref[w_base + j];
                                let xb = x_base + j * 8;
                                for n in 0..8 {
                                    let q = (((word >> (n * 4)) & 0xF) as f32) - 8.0;
                                    blk_acc += q * x_ref[xb + n];
                                }
                            }
                            row_acc += blk_acc * sc;
                        }
                        y_c[lr] = row_acc;
                    }
                });
            }
        });
        for i in 0..IN {
            x[i] = x0[i] + 0.001 * y[i];
        }
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &y {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let bytes = (ITERS as f64) * ((OUT * IN / 2 + OUT * NB * 4) as f64);
    let gbs = bytes / (ms * 1.0e6);
    let eff_fp32_gbs = ((ITERS as f64) * (OUT * IN * 4) as f64) / (ms * 1.0e6);

    println!("EXTRA|effective_fp32_gbs={:.2}", eff_fp32_gbs);
    println!(
        "RESULT|exercise=ex11_gemv_int4_q4|lang=rust_cpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb=0.00|metric_name=GB/s|metric_val={:.3}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}",
        ms,
        ms,
        gbs,
        l2,
        sum,
        y[0],
        y[OUT / 2],
        y[OUT - 1]
    );
}
