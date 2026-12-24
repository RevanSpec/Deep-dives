use std::thread;
use std::time::Instant;

const N: usize = 16_387; // 2^14 + 3 (non-multiple de 256)
const EPS2: f32 = 1.0e-5;

fn build_bodies() -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut px = vec![0.0f32; N];
    let mut py = vec![0.0f32; N];
    let mut pz = vec![0.0f32; N];
    let mut mass = vec![0.0f32; N];
    let inv = 1.0f32 / 16_777_216.0f32;
    for i in 0..N {
        if i < 4 {
            px[i] = if (i & 1) == 0 { -5.0 } else { 5.0 };
            py[i] = if (i & 2) == 0 { -5.0 } else { 5.0 };
            pz[i] = 0.0;
            mass[i] = 10_000.0;
        } else if i < 20 {
            px[i] = 0.5 + (i - 4) as f32 * 0.0002;
            py[i] = -0.5 + ((i * 7) % 11) as f32 * 0.0002;
            pz[i] = 0.25 + ((i * 3) % 5) as f32 * 0.0002;
            mass[i] = 1.0;
        } else {
            let iu = i as u32;
            let h1 = (iu.wrapping_mul(2654435761) >> 8) as f32 * inv;
            let h2 = (iu.wrapping_mul(2246822519) >> 8) as f32 * inv;
            let h3 = (iu.wrapping_mul(3266489917) >> 8) as f32 * inv;
            let h4 = (iu.wrapping_mul(668265263) >> 8) as f32 * inv;
            px[i] = h1 * 20.0 - 10.0;
            py[i] = h2 * 20.0 - 10.0;
            pz[i] = h3 * 20.0 - 10.0;
            mass[i] = 0.1 + 0.9 * h4;
        }
    }
    (px, py, pz, mass)
}

fn main() {
    let (px, py, pz, mass) = build_bodies();
    let mut ax = vec![0.0f32; N];
    let mut ay = vec![0.0f32; N];
    let mut az = vec![0.0f32; N];

    let n_threads = thread::available_parallelism().map(|v| v.get()).unwrap_or(8);
    let chunk = (N + n_threads - 1) / n_threads;

    let t0 = Instant::now();
    thread::scope(|s| {
        for (tid, ((ax_c, ay_c), az_c)) in ax
            .chunks_mut(chunk)
            .zip(ay.chunks_mut(chunk))
            .zip(az.chunks_mut(chunk))
            .enumerate()
        {
            let i0 = tid * chunk;
            let px_ref = &px;
            let py_ref = &py;
            let pz_ref = &pz;
            let m_ref = &mass;
            s.spawn(move || {
                for local in 0..ax_c.len() {
                    let i = i0 + local;
                    let xi = px_ref[i];
                    let yi = py_ref[i];
                    let zi = pz_ref[i];
                    let mut fx = 0.0f32;
                    let mut fy = 0.0f32;
                    let mut fz = 0.0f32;
                    for j in 0..N {
                        let dx = px_ref[j] - xi;
                        let dy = py_ref[j] - yi;
                        let dz = pz_ref[j] - zi;
                        let d2 = dx * dx + dy * dy + dz * dz + EPS2;
                        let inv_d = 1.0f32 / d2.sqrt();
                        let s_val = m_ref[j] * inv_d * inv_d * inv_d;
                        fx += dx * s_val;
                        fy += dy * s_val;
                        fz += dz * s_val;
                    }
                    ax_c[local] = fx;
                    ay_c[local] = fy;
                    az_c[local] = fz;
                }
            });
        }
    });
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let l2_ax = ax.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    let l2_ay = ay.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    let l2_az = az.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    let flops = 20.0 * (N as f64) * (N as f64);
    let tflops = flops / (ms * 1.0e9);

    println!(
        "RESULT|exercise=ex05_nbody_3d|lang=rust_cpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb=0.00|metric_name=TFLOP/s|metric_val={:.4}|checksum=fp:{:.4}:{:.4}:{:.4}:{:.4}:{:.4}:{:.4}",
        ms, ms, tflops, l2_ax, l2_ay, l2_az, ax[0], ay[4], az[N - 1]
    );
}
