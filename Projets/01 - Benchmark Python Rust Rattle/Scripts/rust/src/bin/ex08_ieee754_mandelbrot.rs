// EX08 - Mandelbrot profond & Torture IEEE-754 (NaN, +-Inf, -0.0, subnormaux, Neumaier) - Rust.

use std::time::Instant;

const GRID: usize = 200;
const MAX_ITER: u64 = 1000;
const STREAM_LEN: usize = 1_600_000;

fn run_mandelbrot() -> (u64, u64) {
    let cx: f64 = -0.743643887037151;
    let cy: f64 = 0.131825904205330;
    let span: f64 = 1.0e-7;
    let inv_g: f64 = 1.0 / ((GRID - 1) as f64);

    let mut total_iters: u64 = 0;
    let mut interior: u64 = 0;

    for py in 0..GRID {
        let ci = cy + ((py as f64) * inv_g - 0.5) * span;
        for px in 0..GRID {
            let cr = cx + ((px as f64) * inv_g - 0.5) * span;
            let mut zr = 0.0f64;
            let mut zi = 0.0f64;
            let mut it: u64 = 0;
            while it < MAX_ITER {
                let zr2 = zr * zr;
                let zi2 = zi * zi;
                if zr2 + zi2 > 4.0 {
                    break;
                }
                zi = 2.0 * zr * zi + ci;
                zr = zr2 - zi2 + cr;
                it += 1;
            }
            total_iters += it;
            if it == MAX_ITER {
                interior += 1;
            }
        }
    }
    (total_iters, interior)
}

fn run_ieee754_torture(n: usize) -> (u64, u64, u64, u64, i64) {
    let pos_inf = f64::INFINITY;
    let neg_inf = -f64::INFINITY;
    let nan_val = f64::NAN;
    let neg_zero = -0.0f64;
    let min_sub = f64::from_bits(1);
    let max_sub = f64::from_bits(0x000FFFFFFFFFFFFF);
    let dbl_min_normal = f64::from_bits(0x0010000000000000);
    let spike = 1125899906842624.0f64;
    let unit_small = 1.0f64 / 512.0f64;

    let mut nan_count: u64 = 0;
    let mut inf_count: u64 = 0;
    let mut neg_zero_count: u64 = 0;
    let mut subnormal_count: u64 = 0;

    let mut acc_sum: f64 = 0.0;
    let mut acc_comp: f64 = 0.0;

    for i in 0..n {
        let slot = i & 15;
        let v: f64 = if slot == 0 {
            nan_val + (i as f64)
        } else if slot == 1 {
            pos_inf + neg_inf
        } else if slot == 2 {
            pos_inf * 2.0
        } else if slot == 3 {
            neg_zero * (((i % 7) + 1) as f64)
        } else if slot == 4 {
            min_sub * 0.5
        } else if slot == 5 {
            if (max_sub * 0.5) * 2.0 == dbl_min_normal {
                min_sub * (((i % 1024) + 1) as f64)
            } else {
                nan_val
            }
        } else if slot == 6 {
            spike
        } else if slot == 7 {
            -spike
        } else {
            (((i % 64) + 1) as f64) * unit_small
        };

        if v.is_nan() {
            nan_count += 1;
            continue;
        }
        if v.is_infinite() {
            inf_count += 1;
            continue;
        }
        if v == 0.0 {
            if v.is_sign_negative() {
                neg_zero_count += 1;
            }
            continue;
        }
        let av = v.abs();
        if av > 0.0 && av < dbl_min_normal {
            subnormal_count += 1;
            continue;
        }

        let t = acc_sum + v;
        if acc_sum.abs() >= av {
            acc_comp += (acc_sum - t) + v;
        } else {
            acc_comp += (v - t) + acc_sum;
        }
        acc_sum = t;
    }

    let exact_recovered = ((acc_sum + acc_comp) * 512.0 + 0.5) as i64;
    (nan_count, inf_count, neg_zero_count, subnormal_count, exact_recovered)
}

fn main() {
    let t0 = Instant::now();
    let (iters, interior) = run_mandelbrot();
    let (nan_c, inf_c, nz_c, sub_c, recovered) = run_ieee754_torture(STREAM_LEN);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!(
        "RESULT|exercise=ex08_ieee754_mandelbrot|lang=rust|elapsed_ms={:.6}|checksum={}:{}:{}:{}:{}:{}:{}",
        elapsed_ms, iters, interior, nan_c, inf_c, nz_c, sub_c, recovered
    );
}
