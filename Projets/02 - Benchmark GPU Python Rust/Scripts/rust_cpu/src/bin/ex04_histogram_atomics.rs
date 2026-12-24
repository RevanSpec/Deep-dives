use std::thread;
use std::time::Instant;

const N: usize = 33_554_432; // 32 MiB par phase (64 MiB total)

fn build_inputs() -> (Vec<u8>, Vec<u8>) {
    let mut uni = vec![0u8; N];
    let mut hot = vec![0u8; N];
    for i in 0..N {
        let iu = i as u32;
        uni[i] = (iu.wrapping_mul(2654435761) >> 24) as u8;
        let r = iu.wrapping_mul(2246822519) >> 22;
        hot[i] = if (r % 10) != 0 {
            (r & 3) as u8
        } else {
            ((r >> 2) & 255) as u8
        };
    }
    (uni, hot)
}

fn histogram_cpu(data: &[u8]) -> [u32; 256] {
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let chunk = (data.len() + n_threads - 1) / n_threads;
    let n_chunks = (data.len() + chunk - 1) / chunk;
    let mut locals = vec![[0u32; 256]; n_chunks];

    thread::scope(|s| {
        for (t, loc) in locals.iter_mut().enumerate() {
            let start = t * chunk;
            let end = (start + chunk).min(data.len());
            let slice = &data[start..end];
            s.spawn(move || {
                for &b in slice {
                    loc[b as usize] += 1;
                }
            });
        }
    });

    let mut total = [0u32; 256];
    for loc in &locals {
        for i in 0..256 {
            total[i] += loc[i];
        }
    }
    total
}

fn main() {
    let (uni, hot) = build_inputs();
    let _ = histogram_cpu(&uni);

    let t0 = Instant::now();
    let hist_a = histogram_cpu(&uni);
    let uni_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t1 = Instant::now();
    let hist_b = histogram_cpu(&hot);
    let hot_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let ms = uni_ms + hot_ms;

    let mut h: u64 = 0xCBF29CE484222325;
    let mut sum_a: u64 = 0;
    let mut sum_b: u64 = 0;
    for &c in &hist_a {
        sum_a += c as u64;
        h = (h ^ (c as u64)).wrapping_mul(0x100000001B3);
    }
    for &c in &hist_b {
        sum_b += c as u64;
        h = (h ^ (c as u64)).wrapping_mul(0x100000001B3);
    }
    let gbs = (2.0 * N as f64) / (ms * 1.0e6);
    println!("EXTRA|uniform_ms={:.3}|hotspot_ms={:.3}", uni_ms, hot_ms);
    println!(
        "RESULT|exercise=ex04_histogram_atomics|lang=rust_cpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb=0.00|metric_name=GB/s|metric_val={:.3}|checksum=exact:{}:{}:{}:{:016x}",
        ms, ms, gbs, sum_a, sum_b, hist_b[0], h
    );
}
