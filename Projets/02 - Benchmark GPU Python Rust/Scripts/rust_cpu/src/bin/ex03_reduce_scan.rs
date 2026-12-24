use std::thread;
use std::time::Instant;

const N: usize = 16_777_213; // 2^24 - 3 (non puissance de 2)

fn build_input() -> Vec<u32> {
    let mut inp = vec![0u32; N];
    for i in 0..N {
        inp[i] = ((i as u32).wrapping_mul(2654435761) >> 28) & 15;
    }
    inp
}

fn exclusive_scan_cpu(inp: &[u32], out: &mut [u32]) -> u64 {
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
    let chunk = (N + n_threads - 1) / n_threads;
    let n_chunks = (N + chunk - 1) / chunk;
    let mut block_sums = vec![0u32; n_chunks];

    // Passe 1 : sommes par bloc en parallele
    thread::scope(|s| {
        for (t, bs) in block_sums.iter_mut().enumerate() {
            let start = t * chunk;
            let end = (start + chunk).min(N);
            let slice = &inp[start..end];
            s.spawn(move || {
                let mut acc = 0u32;
                for &v in slice {
                    acc += v;
                }
                *bs = acc;
            });
        }
    });

    // Prefix sum des sommes de blocs
    let mut offsets = vec![0u32; n_chunks];
    let mut running = 0u64;
    for t in 0..n_chunks {
        offsets[t] = running as u32;
        running += block_sums[t] as u64;
    }

    // Passe 2 : scan exclusif par bloc en parallele
    thread::scope(|s| {
        for (t, out_chunk) in out.chunks_mut(chunk).enumerate() {
            let start = t * chunk;
            let end = start + out_chunk.len();
            let in_slice = &inp[start..end];
            let base = offsets[t];
            s.spawn(move || {
                let mut acc = base;
                for i in 0..out_chunk.len() {
                    out_chunk[i] = acc;
                    acc += in_slice[i];
                }
            });
        }
    });

    running
}

fn checksum_scan(out: &[u32], total: u64) -> String {
    let mut h: u64 = 0xCBF29CE484222325;
    for k in 0..4096usize {
        let idx = if k == 0 {
            0
        } else if k == 4095 {
            N - 1
        } else {
            (k * 4099) % N
        };
        h = (h ^ (out[idx] as u64)).wrapping_mul(0x100000001B3);
    }
    format!("exact:{}:{:016x}", total, h)
}

fn main() {
    let inp = build_input();
    let mut out = vec![0u32; N];
    let _ = exclusive_scan_cpu(&inp, &mut out);

    let t0 = Instant::now();
    let total = exclusive_scan_cpu(&inp, &mut out);
    let ms = t0.elapsed().as_secs_f64() * 1000.0;

    let gbs = (8.0 * N as f64) / (ms * 1.0e6);
    let chk = checksum_scan(&out, total);
    println!(
        "RESULT|exercise=ex03_reduce_scan|lang=rust_cpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb=0.00|metric_name=GB/s|metric_val={:.3}|checksum={}",
        ms, ms, gbs, chk
    );
}
