use std::time::Instant;

const SLOTS: usize = 12_000;
const TICKS: usize = 1_500;
const OPS_PER_TICK: usize = 40;
const PURGE_EVERY: usize = 150;
const PURGE_COUNT: usize = 2_000;

#[inline(always)]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

#[inline(always)]
fn make_payload(state: &mut u64) -> Vec<u8> {
    let u = splitmix64(state);
    let size = 32 + (((u >> 20) & 63) as usize) * 32;
    let mut buf = vec![0u8; size];
    buf[0] = (u & 0xFF) as u8;
    buf[size >> 1] = ((u >> 8) & 0xFF) as u8;
    buf[size - 1] = ((u >> 16) & 0xFF) as u8;
    buf
}

fn run_benchmark() -> (String, f64, f64, f64, f64) {
    let mut state: u64 = 0x2525252525252525;
    let mut pool: Vec<Option<Vec<u8>>> = Vec::with_capacity(SLOTS);
    for _ in 0..SLOTS {
        pool.push(Some(make_payload(&mut state)));
    }

    let mut latencies_us = vec![0.0_f64; TICKS];

    for tick in 0..TICKS {
        let t_tick = Instant::now();
        for _ in 0..OPS_PER_TICK {
            let idx = (splitmix64(&mut state) as usize) % SLOTS;
            pool[idx] = Some(make_payload(&mut state));
        }

        if (tick + 1) % PURGE_EVERY == 0 {
            let burst_idx = tick / PURGE_EVERY;
            let start = (burst_idx * 1_000) % (SLOTS - PURGE_COUNT);
            for j in start..(start + PURGE_COUNT) {
                pool[j] = None;
            }
            for j in start..(start + PURGE_COUNT) {
                pool[j] = Some(make_payload(&mut state));
            }
        }

        latencies_us[tick] = t_tick.elapsed().as_nanos() as f64 / 1_000.0;
    }

    let mut total_bytes: usize = 0;
    let mut h: u64 = 0xCBF29CE484222325;
    for slot in &pool {
        if let Some(buf) = slot {
            let n = buf.len();
            total_bytes += n;
            h = (h ^ ((n & 0xFF) as u64)).wrapping_mul(0x100000001B3);
            h = (h ^ (buf[0] as u64)).wrapping_mul(0x100000001B3);
            h = (h ^ (buf[n >> 1] as u64)).wrapping_mul(0x100000001B3);
            h = (h ^ (buf[n - 1] as u64)).wrapping_mul(0x100000001B3);
        }
    }

    latencies_us.sort_by(|a, b| a.total_cmp(b));
    let p50 = latencies_us[TICKS * 50 / 100];
    let p95 = latencies_us[TICKS * 95 / 100];
    let p99 = latencies_us[TICKS * 99 / 100];
    let pmax = latencies_us[TICKS - 1];

    (format!("{total_bytes}:{h:016x}"), p50, p95, p99, pmax)
}

fn main() {
    let t0 = Instant::now();
    let (checksum, p50, p95, p99, pmax) = run_benchmark();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "EXTRA|p50_us={:.2}|p95_us={:.2}|p99_us={:.2}|max_us={:.2}",
        p50, p95, p99, pmax
    );
    println!(
        "RESULT|exercise=ex25_am_memory_p99|lang=rust|elapsed_ms={:.3}|checksum={}",
        elapsed_ms, checksum
    );
}
