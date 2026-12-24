use std::thread;
use std::time::Instant;

const N: usize = 2049; // 2048 + 1 (non-multiple de 16/32/64/128)

fn build_matrices() -> (Vec<f32>, Vec<f32>) {
    let mut a = vec![0.0f32; N * N];
    let mut b = vec![0.0f32; N * N];
    for r in 0..N {
        let row = r * N;
        for c in 0..N {
            a[row + c] = (((r * 31 + c * 17) % 97) as i32 - 48) as f32 * 0.01;
            b[row + c] = (((r * 13 + c * 29) % 89) as i32 - 44) as f32 * 0.01;
        }
    }
    (a, b)
}

fn matmul_cpu(a: &[f32], b: &[f32], c: &mut [f32]) {
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let rows_per_t = (N + n_threads - 1) / n_threads;
    thread::scope(|s| {
        for (t, c_chunk) in c.chunks_mut(rows_per_t * N).enumerate() {
            let r_start = t * rows_per_t;
            let n_rows = c_chunk.len() / N;
            s.spawn(move || {
                c_chunk.fill(0.0);
                for lr in 0..n_rows {
                    let a_row = &a[(r_start + lr) * N..(r_start + lr + 1) * N];
                    let c_row = &mut c_chunk[lr * N..(lr + 1) * N];
                    for k in 0..N {
                        let aik = a_row[k];
                        let b_row = &b[k * N..(k + 1) * N];
                        for j in 0..N {
                            c_row[j] += aik * b_row[j];
                        }
                    }
                }
            });
        }
    });
}

fn main() {
    let (a, b) = build_matrices();
    let mut c = vec![0.0f32; N * N];

    let t0 = Instant::now();
    matmul_cpu(&a, &b, &mut c);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut sum_sq = 0.0f64;
    for &v in &c {
        let vf = v as f64;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let flops = 2.0 * (N as f64) * (N as f64) * (N as f64);
    let tflops = flops / (ms * 1.0e9);
    let chk = format!(
        "fp:{:.4}:{:.4}:{:.4}:{:.4}:{:.4}",
        l2,
        c[0],
        c[N - 1],
        c[(N - 1) * N],
        c[N * N - 1]
    );
    println!(
        "RESULT|exercise=ex02_gemm_dense|lang=rust_cpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb=0.00|metric_name=TFLOP/s|metric_val={:.4}|checksum={}",
        ms, ms, tflops, chk
    );
}
