use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Instant;

const N_THREADS: usize = 8;
const CPU_ITERS: usize = 500_000;
const LOCK_ITERS: usize = 25_000;
const SCALE: f64 = 1.0 / 9007199254740992.0;

#[inline(always)]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

fn run_benchmark() -> String {
    let accounts = [
        Mutex::new(1_000_000_i64),
        Mutex::new(1_000_000_i64),
        Mutex::new(1_000_000_i64),
        Mutex::new(1_000_000_i64),
    ];
    let ops_count = AtomicU64::new(0);

    let mut total_hits: u64 = 0;
    let mut total_mix: u64 = 0;

    thread::scope(|s| {
        let mut handles = Vec::with_capacity(N_THREADS);
        for tid in 0..N_THREADS {
            let acc_ref = &accounts;
            let ops_ref = &ops_count;
            handles.push(s.spawn(move || {
                // Phase A : calcul CPU parallèle pur sur 8 cœurs
                let mut state = ((tid as u64) + 1)
                    .wrapping_mul(0x9E3779B97F4A7C15)
                    ^ 0xD1B54A32D192ED03;
                let mut hits: u64 = 0;
                let mut mix: u64 = 0;
                for _ in 0..CPU_ITERS {
                    let u1 = splitmix64(&mut state);
                    let u2 = splitmix64(&mut state);
                    let x = (u1 >> 11) as f64 * SCALE;
                    let y = (u2 >> 11) as f64 * SCALE;
                    if x * x + y * y <= 1.0 {
                        hits += 1;
                    }
                    mix ^= (u1 ^ u2).wrapping_mul(0x517CC1B727220A95);
                }

                // Phase B : transferts sous verrous hiérarchiques + atomiques Relaxed
                for i in 0..LOCK_ITERS {
                    let a = (tid + i) & 3;
                    let mut b = (tid + i * 3 + 1) & 3;
                    if a == b {
                        b = (a + 1) & 3;
                    }
                    let amt = ((i & 15) + 1) as i64;
                    if a < b {
                        let mut ga = acc_ref[a].lock().unwrap();
                        let mut gb = acc_ref[b].lock().unwrap();
                        *ga -= amt;
                        *gb += amt;
                    } else {
                        let mut gb = acc_ref[b].lock().unwrap();
                        let mut ga = acc_ref[a].lock().unwrap();
                        *ga -= amt;
                        *gb += amt;
                    }
                    ops_ref.fetch_add(1, Ordering::Relaxed);
                }
                (hits, mix)
            }));
        }

        for h in handles {
            let (hits, mix) = h.join().unwrap();
            total_hits += hits;
            total_mix ^= mix;
        }
    });

    let b0 = *accounts[0].lock().unwrap();
    let b1 = *accounts[1].lock().unwrap();
    let b2 = *accounts[2].lock().unwrap();
    let b3 = *accounts[3].lock().unwrap();
    let ops = ops_count.load(Ordering::Relaxed);

    format!("{total_hits}:{ops}:{b0}:{b1}:{b2}:{b3}:{total_mix:016x}")
}

fn main() {
    let t0 = Instant::now();
    let checksum = run_benchmark();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "RESULT|exercise=ex21_am_multithread|lang=rust|elapsed_ms={:.3}|checksum={}",
        elapsed_ms, checksum
    );
}
