use std::thread;
use std::time::Instant;

const N: usize = 16_777_217; // 2^24 + 1 (tail effect impair)

fn build_inputs() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut a = vec![0.0f32; N];
    let mut b = vec![0.0f32; N];
    let mut c = vec![0.0f32; N];
    for i in 0..N {
        a[i] = ((((i.wrapping_mul(17).wrapping_add(3)) & 1023) as i32) - 512) as f32 * 0.015625;
        b[i] = ((((i.wrapping_mul(31).wrapping_add(7)) & 1023) as i32) - 512) as f32 * 0.015625;
        c[i] = ((((i.wrapping_mul(13).wrapping_add(11)) & 255) as i32) - 128) as f32 * 0.0078125;
    }
    a[0] = 0.0;
    b[0] = 0.0;
    c[0] = -0.0;
    a[1] = 10.0;
    b[1] = 0.0;
    c[1] = 0.5;
    a[N - 1] = -10.0;
    b[N - 1] = 0.0;
    c[N - 1] = -0.5;
    (a, b, c)
}

fn run_cpu(a: &[f32], b: &[f32], c: &[f32], y: &mut [f32]) {
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let chunk = (N + n_threads - 1) / n_threads;
    thread::scope(|s| {
        for (t, y_chunk) in y.chunks_mut(chunk).enumerate() {
            let start = t * chunk;
            let end = start + y_chunk.len();
            let a_c = &a[start..end];
            let b_c = &b[start..end];
            let c_c = &c[start..end];
            s.spawn(move || {
                for i in 0..y_chunk.len() {
                    let z = 1.75f32 * a_c[i] - 0.65f32 * b_c[i] + c_c[i];
                    let sv = z / (1.0f32 + (-z).exp());
                    y_chunk[i] = sv * sv + 0.125f32 * z;
                }
            });
        }
    });
}

fn main() {
    let (a, b, c) = build_inputs();
    let mut y = vec![0.0f32; N];
    // Chauffe
    run_cpu(&a, &b, &c, &mut y);

    let t0 = Instant::now();
    run_cpu(&a, &b, &c, &mut y);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut sum_y = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &y {
        let vf = v as f64;
        sum_y += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let gbs = (16.0 * N as f64) / (ms * 1.0e6);
    let chk = format!(
        "fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}:{:.5}",
        sum_y,
        l2,
        y[0],
        y[1],
        y[N / 2],
        y[N - 1]
    );
    println!(
        "RESULT|exercise=ex01_bandwidth_fusion|lang=rust_cpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb=0.00|metric_name=GB/s|metric_val={:.3}|checksum={}",
        ms, ms, gbs, chk
    );
}
