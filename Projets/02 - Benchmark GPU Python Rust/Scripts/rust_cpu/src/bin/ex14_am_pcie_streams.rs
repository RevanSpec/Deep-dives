use std::thread;
use std::time::Instant;

const TOTAL_N: usize = 16_777_216; // 64 MiB
const ITERS: usize = 16;

fn build_input() -> Vec<f32> {
    let mut inp = vec![0.0f32; TOTAL_N];
    for i in 0..TOTAL_N {
        inp[i] = (((i as u32).wrapping_mul(2654435761) >> 24) as i32 - 128) as f32 * 0.02;
    }
    inp
}

fn main() {
    let inp = build_input();
    let mut out = vec![0.0f32; TOTAL_N];
    let n_threads = thread::available_parallelism().map(|v| v.get()).unwrap_or(8);
    let chunk = (TOTAL_N + n_threads - 1) / n_threads;

    let t0 = Instant::now();
    thread::scope(|s| {
        for (i_c, o_c) in inp.chunks(chunk).zip(out.chunks_mut(chunk)) {
            s.spawn(move || {
                for (&iv, ov) in i_c.iter().zip(o_c.iter_mut()) {
                    let mut v = iv;
                    for _ in 0..ITERS {
                        v = v * 0.92 + 0.08 * (v * 1.5 + 0.3).sin();
                    }
                    *ov = v;
                }
            });
        }
    });
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &out {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let bytes = 2.0 * (TOTAL_N as f64) * 4.0;
    let gbs = bytes / (ms * 1.0e6);

    println!(
        "RESULT|exercise=ex14_am_pcie_streams|lang=rust_cpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb=0.00|metric_name=GB/s|metric_val={:.3}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}",
        ms, ms, gbs, l2, sum, out[0], out[TOTAL_N / 2], out[TOTAL_N - 1]
    );
}
