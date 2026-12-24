use std::hint::black_box;
use std::time::Instant;

const N: usize = 4096;
const LAUNCHES: usize = 10_000;

fn main() {
    let mut x = vec![0.0f32; N];
    let mut y = vec![0.0f32; N];
    let a = vec![0.9995f32; N];
    let mut b = vec![0.0f32; N];
    for i in 0..N {
        x[i] = 0.5 + ((i & 31) as f32) * 0.01;
        b[i] = 0.001 + ((i % 17) as f32) * 0.0001;
    }

    let t0 = Instant::now();
    for _ in 0..LAUNCHES {
        let xr = black_box(&x);
        for i in 0..N {
            y[i] = b[i] + xr[i] * a[i];
        }
        std::mem::swap(&mut x, &mut y);
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &x {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();
    let k_launches_s = (LAUNCHES as f64) / ms;
    let us_per = (ms * 1000.0) / (LAUNCHES as f64);

    println!("EXTRA|us_per_launch={:.3}", us_per);
    println!(
        "RESULT|exercise=ex13_am_launch_overhead|lang=rust_cpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb=0.00|metric_name=kLaunches/s|metric_val={:.2}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}",
        ms, ms, k_launches_s, l2, sum, x[0], x[N / 2], x[N - 1]
    );
}
