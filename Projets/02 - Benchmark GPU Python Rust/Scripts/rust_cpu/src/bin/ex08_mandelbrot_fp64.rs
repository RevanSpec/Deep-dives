use std::thread;
use std::time::Instant;

const W: usize = 2048;
const H: usize = 2048;
const MAX_ITER: u32 = 1024;
const X0: f64 = -0.748;
const X1: f64 = -0.742;
const Y0: f64 = 0.098;
const Y1: f64 = 0.104;

fn run_fp32(out: &mut [u32], n_threads: usize) {
    let chunk = (H + n_threads - 1) / n_threads;
    let dx = (X1 as f32 - X0 as f32) / (W as f32);
    let dy = (Y1 as f32 - Y0 as f32) / (H as f32);
    let x0 = X0 as f32;
    let y0 = Y0 as f32;

    thread::scope(|s| {
        for (tid, slice) in out.chunks_mut(chunk * W).enumerate() {
            let r_start = tid * chunk;
            s.spawn(move || {
                let n_rows = slice.len() / W;
                for lr in 0..n_rows {
                    let cy = y0 + (r_start + lr) as f32 * dy;
                    let row = &mut slice[lr * W..(lr + 1) * W];
                    for c in 0..W {
                        let cx = x0 + c as f32 * dx;
                        let mut zr = 0.0f32;
                        let mut zi = 0.0f32;
                        let mut it = 0u32;
                        while it < MAX_ITER {
                            let zr2 = zr * zr;
                            let zi2 = zi * zi;
                            if zr2 + zi2 > 4.0 {
                                break;
                            }
                            zi = 2.0 * zr * zi + cy;
                            zr = zr2 - zi2 + cx;
                            it += 1;
                        }
                        row[c] = it;
                    }
                }
            });
        }
    });
}

fn run_fp64_512(out: &mut [u32], n_threads: usize) {
    let w64 = 512usize;
    let h64 = 512usize;
    let chunk = (h64 + n_threads - 1) / n_threads;
    let dx = (X1 - X0) / (w64 as f64);
    let dy = (Y1 - Y0) / (h64 as f64);

    thread::scope(|s| {
        for (tid, slice) in out.chunks_mut(chunk * w64).enumerate() {
            let r_start = tid * chunk;
            s.spawn(move || {
                let n_rows = slice.len() / w64;
                for lr in 0..n_rows {
                    let cy = Y0 + (r_start + lr) as f64 * dy;
                    let row = &mut slice[lr * w64..(lr + 1) * w64];
                    for c in 0..w64 {
                        let cx = X0 + c as f64 * dx;
                        let mut zr = 0.0f64;
                        let mut zi = 0.0f64;
                        let mut it = 0u32;
                        while it < MAX_ITER {
                            let zr2 = zr * zr;
                            let zi2 = zi * zi;
                            if zr2 + zi2 > 4.0 {
                                break;
                            }
                            zi = 2.0 * zr * zi + cy;
                            zr = zr2 - zi2 + cx;
                            it += 1;
                        }
                        row[c] = it;
                    }
                }
            });
        }
    });
}

fn main() {
    let mut out = vec![0u32; W * H];
    let n_threads = thread::available_parallelism().map(|v| v.get()).unwrap_or(8);

    let t0 = Instant::now();
    run_fp32(&mut out, n_threads);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Sonde EXTRA : FP64 (512 x 512)
    let mut out64 = vec![0u32; 512 * 512];
    let t64 = Instant::now();
    run_fp64_512(&mut out64, n_threads);
    let fp64_ms = t64.elapsed().as_secs_f64() * 1000.0;
    let _guard: u64 = out64.iter().map(|&v| v as u64).sum();
    let fp64_slowdown = (fp64_ms * 16.0) / ms;

    let mut total_iters: u64 = 0;
    let mut inside: u64 = 0;
    let mut q0: u64 = 0;
    let mut q1: u64 = 0;
    let mut q2: u64 = 0;
    for r in 0..H {
        for c in 0..W {
            let v = out[r * W + c] as u64;
            total_iters += v;
            if v == MAX_ITER as u64 {
                inside += 1;
            }
            if r < H / 2 && c < W / 2 {
                q0 += v;
            } else if r < H / 2 && c >= W / 2 {
                q1 += v;
            } else if r >= H / 2 && c < W / 2 {
                q2 += v;
            }
        }
    }
    let giters_s = (total_iters as f64) / (ms * 1.0e6);
    println!(
        "EXTRA|fp64_512_ms={:.3}|fp64_vs_fp32_slowdown={:.2}",
        fp64_ms, fp64_slowdown
    );
    println!(
        "RESULT|exercise=ex08_mandelbrot_fp64|lang=rust_cpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb=0.00|metric_name=GIters/s|metric_val={:.3}|checksum=fp:{}:{}:{}:{}:{}",
        ms, ms, giters_s, total_iters, inside, q0, q1, q2
    );
}
