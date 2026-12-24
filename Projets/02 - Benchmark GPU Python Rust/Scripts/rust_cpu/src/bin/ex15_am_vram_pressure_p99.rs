use std::thread;
use std::time::Instant;

const RESIDENT_FLOATS: usize = 2048 * 262_144; // 2.0 GiB resident
const RING: usize = 12;
const STEPS: usize = 120;
const SIZES_MB: [usize; 8] = [8, 32, 96, 16, 128, 24, 64, 48];
const CHK_N: usize = 65_536;

fn main() {
    // 2.0 GiB de memoire residente (modele charge en RAM)
    let mut resident = vec![0.0f32; RESIDENT_FLOATS];
    resident[0] = 0.25;
    resident[RESIDENT_FLOATS - 1] = 0.25;
    let res_val = resident[0];

    let mut ring: Vec<Vec<f32>> = (0..RING).map(|_| Vec::new()).collect();
    let mut lats = Vec::with_capacity(STEPS);
    let n_threads = thread::available_parallelism().map(|v| v.get()).unwrap_or(8);

    let t_total = Instant::now();
    for s in 0..STEPS {
        let ts = Instant::now();
        let slot = s % RING;
        ring[slot] = Vec::new(); // free
        let sz_mb = SIZES_MB[(s * 5 + 3) % 8];
        let n_elems = sz_mb * 262_144;
        let mut buf = vec![0.0f32; n_elems];
        let seed = (s as u32).wrapping_mul(2246822519);
        let chunk = (n_elems + n_threads - 1) / n_threads;
        thread::scope(|sc| {
            for (tid, sl) in buf.chunks_mut(chunk).enumerate() {
                let i0 = tid * chunk;
                sc.spawn(move || {
                    for (j, dst) in sl.iter_mut().enumerate() {
                        let i = (i0 + j) as u32;
                        *dst = (((i.wrapping_mul(2654435761) ^ seed) >> 24) as f32) * 0.001 + res_val;
                    }
                });
            }
        });
        ring[slot] = buf;
        lats.push(ts.elapsed().as_secs_f64() * 1000.0);
    }
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    let last = &ring[(STEPS - 1) % RING];
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in &last[..CHK_N] {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
    }
    let l2 = sum_sq.sqrt();

    lats.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = lats[STEPS / 2];
    let p99 = lats[(STEPS * 99) / 100];
    let max_l = *lats.last().unwrap();
    let ops_s = (STEPS as f64) * 1000.0 / total_ms;

    println!("EXTRA|p50_ms={:.3}|p99_ms={:.3}|max_ms={:.3}", p50, p99, max_l);
    println!(
        "RESULT|exercise=ex15_am_vram_pressure_p99|lang=rust_cpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb=0.00|metric_name=ops/s|metric_val={:.2}|checksum=fp:{:.4}:{:.4}:{:.5}:{:.5}:{:.5}",
        total_ms, total_ms, ops_s, l2, sum, last[0], last[CHK_N / 2], last[CHK_N - 1]
    );
}
