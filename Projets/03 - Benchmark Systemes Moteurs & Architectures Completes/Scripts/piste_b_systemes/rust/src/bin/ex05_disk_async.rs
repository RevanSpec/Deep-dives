use io_uring::{opcode, types, IoUring};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

const BLOCK_SIZE: usize = 4096;
const FILE_BLOCKS: usize = 65_536; // 256 MiB
const READ_BLOCKS: u64 = 52_428;   // 80% read-only region
const WRITE_BLOCKS: u64 = 13_108;  // 20% write region
const TOTAL_OPS: usize = 100_000;

#[inline(always)]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_mul(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D049BB133111EB);
    x ^ (x >> 31)
}

#[inline(always)]
fn op_spec(op: usize) -> (bool, u64) {
    let z = splitmix64((op as u64).wrapping_add(1));
    if op % 5 == 4 {
        (true, READ_BLOCKS + (z % WRITE_BLOCKS))
    } else {
        (false, z % READ_BLOCKS)
    }
}

#[inline(always)]
fn fnv1a_block(buf: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF29CE484222325;
    for k in 0..64 {
        let off = k * 64;
        let w = u64::from_le_bytes([
            buf[off], buf[off + 1], buf[off + 2], buf[off + 3],
            buf[off + 4], buf[off + 5], buf[off + 6], buf[off + 7],
        ]);
        h = (h ^ w).wrapping_mul(0x100000001B3);
    }
    h
}

fn fill_block(buf: &mut [u8], b: u64) {
    let base = b.wrapping_mul(0x9E3779B97F4A7C15) ^ 0x517CC1B727220A95;
    for j in 0..512usize {
        let w = base.wrapping_add((j as u64).wrapping_mul(0xBF58476D1CE4E5B9));
        let le = w.to_le_bytes();
        let off = j * 8;
        buf[off..off + 8].copy_from_slice(&le);
    }
}

struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
    layout: Layout,
}

unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    fn new(len: usize) -> Self {
        let layout = Layout::from_size_align(len, BLOCK_SIZE).expect("layout");
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "OOM aligned alloc");
        Self { ptr, len, layout }
    }
    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, self.layout) };
    }
}

fn get_rusage_us() -> (f64, f64) {
    unsafe {
        let mut ru: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut ru);
        let u = (ru.ru_utime.tv_sec as f64) * 1e6 + (ru.ru_utime.tv_usec as f64);
        let s = (ru.ru_stime.tv_sec as f64) * 1e6 + (ru.ru_stime.tv_usec as f64);
        (u, s)
    }
}

fn ensure_data_file(path: &PathBuf) {
    let expected = (FILE_BLOCKS * BLOCK_SIZE) as u64;
    if let Ok(md) = fs::metadata(path) {
        if md.len() == expected {
            return;
        }
    }
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).unwrap();
    }
    let mut f = OpenOptions::new().create(true).write(true).truncate(true).open(path).unwrap();
    let chunk_blocks = 256usize; // 1 MiB chunks
    let mut chunk = vec![0u8; chunk_blocks * BLOCK_SIZE];
    for start in (0..FILE_BLOCKS).step_by(chunk_blocks) {
        let cnt = (FILE_BLOCKS - start).min(chunk_blocks);
        for k in 0..cnt {
            fill_block(&mut chunk[k * BLOCK_SIZE..(k + 1) * BLOCK_SIZE], (start + k) as u64);
        }
        f.write_all(&chunk[..cnt * BLOCK_SIZE]).unwrap();
    }
    f.sync_all().unwrap();
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (p / 100.0) * ((sorted.len() - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

struct RunStats {
    elapsed_ms: f64,
    iops: f64,
    mbs: f64,
    p50_us: f64,
    p99_us: f64,
    p999_us: f64,
    syscalls_per_op: f64,
    user_pct: f64,
    sys_pct: f64,
    acc_xor: u64,
    acc_sum: u64,
}

fn run_io_uring(fd: i32, ops: usize, qd: usize, fixed: bool) -> RunStats {
    let ring_size = (qd * 2).max(32).next_power_of_two() as u32;
    let mut ring = IoUring::new(ring_size).expect("io_uring_setup");

    // 1 bloc write pre-rempli + qd blocs de travail alignes 4 KiB
    let bufs: Vec<AlignedBuf> = (0..qd).map(|_| AlignedBuf::new(BLOCK_SIZE)).collect();
    let mut w_buf = AlignedBuf::new(BLOCK_SIZE);
    fill_block(w_buf.as_mut_slice(), 0xDEAD_BEEF);

    if fixed {
        ring.submitter().register_files(&[fd]).expect("register_files");
        let mut iovecs: Vec<libc::iovec> = Vec::with_capacity(qd + 1);
        for b in &bufs {
            iovecs.push(libc::iovec { iov_base: b.ptr as *mut _, iov_len: BLOCK_SIZE });
        }
        iovecs.push(libc::iovec { iov_base: w_buf.ptr as *mut _, iov_len: BLOCK_SIZE });
        unsafe { ring.submitter().register_buffers(&iovecs).expect("register_buffers") };
    }

    let mut slot_start = vec![Instant::now(); qd];
    let mut slot_op = vec![0usize; qd];
    let mut slot_is_write = vec![false; qd];
    let mut free_slots: Vec<usize> = (0..qd).rev().collect();
    let mut lats_us: Vec<f64> = Vec::with_capacity(ops);

    let mut next_op = 0usize;
    let mut completed = 0usize;
    let mut syscalls = 0usize;
    let mut acc_xor: u64 = 0;
    let mut acc_sum: u64 = 0;

    let (u0, s0) = get_rusage_us();
    let t0 = Instant::now();

    while completed < ops {
        // Remplir le submission queue jusqu'a QD en vol
        let mut queued = 0usize;
        while next_op < ops && !free_slots.is_empty() {
            let slot = free_slots.pop().unwrap();
            let (is_w, blk) = op_spec(next_op);
            let offset = blk * (BLOCK_SIZE as u64);
            slot_op[slot] = next_op;
            slot_is_write[slot] = is_w;
            slot_start[slot] = Instant::now();

            let sqe = if fixed {
                if is_w {
                    opcode::WriteFixed::new(types::Fixed(0), w_buf.ptr, BLOCK_SIZE as u32, qd as u16)
                        .offset(offset)
                        .build()
                        .user_data(slot as u64)
                } else {
                    opcode::ReadFixed::new(types::Fixed(0), bufs[slot].ptr, BLOCK_SIZE as u32, slot as u16)
                        .offset(offset)
                        .build()
                        .user_data(slot as u64)
                }
            } else if is_w {
                opcode::Write::new(types::Fd(fd), w_buf.ptr, BLOCK_SIZE as u32)
                    .offset(offset)
                    .build()
                    .user_data(slot as u64)
            } else {
                opcode::Read::new(types::Fd(fd), bufs[slot].ptr, BLOCK_SIZE as u32)
                    .offset(offset)
                    .build()
                    .user_data(slot as u64)
            };

            unsafe {
                if ring.submission().push(&sqe).is_err() {
                    free_slots.push(slot);
                    break;
                }
            }
            next_op += 1;
            queued += 1;
        }

        let in_flight = qd - free_slots.len();
        let want = if next_op >= ops {
            in_flight.min(16).max(1)
        } else if qd == 1 {
            1
        } else {
            (qd / 4).max(1).min(in_flight)
        };
        let _ = queued;
        ring.submit_and_wait(want).expect("submit_and_wait");
        syscalls += 1;

        let now = Instant::now();
        let mut cqe_slots = Vec::with_capacity(qd);
        for cqe in ring.completion() {
            let res = cqe.result();
            assert_eq!(res, BLOCK_SIZE as i32, "io_uring I/O error: {}", res);
            cqe_slots.push(cqe.user_data() as usize);
        }
        for slot in cqe_slots {
            let dt_us = now.duration_since(slot_start[slot]).as_secs_f64() * 1e6;
            lats_us.push(dt_us);
            if !slot_is_write[slot] {
                let op = slot_op[slot];
                let h = fnv1a_block(bufs[slot].as_slice());
                acc_xor ^= h ^ (op as u64).wrapping_mul(0x9E3779B97F4A7C15);
                acc_sum = acc_sum.wrapping_add(h);
            }
            free_slots.push(slot);
            completed += 1;
        }
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    let (u1, s1) = get_rusage_us();
    lats_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let wall_us = elapsed_s * 1e6;

    RunStats {
        elapsed_ms: elapsed_s * 1000.0,
        iops: (ops as f64) / elapsed_s,
        mbs: ((ops * BLOCK_SIZE) as f64) / (elapsed_s * 1024.0 * 1024.0),
        p50_us: percentile(&lats_us, 50.0),
        p99_us: percentile(&lats_us, 99.0),
        p999_us: percentile(&lats_us, 99.9),
        syscalls_per_op: (syscalls as f64) / (ops as f64),
        user_pct: 100.0 * (u1 - u0) / wall_us.max(1.0),
        sys_pct: 100.0 * (s1 - s0) / wall_us.max(1.0),
        acc_xor,
        acc_sum,
    }
}

fn run_pread_threads(fd: i32, ops: usize, qd: usize) -> RunStats {
    let n_threads = qd.min(16).max(1);
    let next_op = Arc::new(AtomicUsize::new(0));
    let acc_xor = Arc::new(AtomicU64::new(0));
    let acc_sum = Arc::new(AtomicU64::new(0));
    let mut w_buf = AlignedBuf::new(BLOCK_SIZE);
    fill_block(w_buf.as_mut_slice(), 0xDEAD_BEEF);
    let w_buf = Arc::new(w_buf);

    let (u0, s0) = get_rusage_us();
    let t0 = Instant::now();

    let all_lats: Vec<Vec<f64>> = std::thread::scope(|sc| {
        let mut handles = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            let next_op = next_op.clone();
            let acc_xor = acc_xor.clone();
            let acc_sum = acc_sum.clone();
            let w_buf = w_buf.clone();
            handles.push(sc.spawn(move || {
                let r_buf = AlignedBuf::new(BLOCK_SIZE);
                let mut local_lats = Vec::with_capacity(ops / n_threads + 64);
                let mut lx: u64 = 0;
                let mut ls: u64 = 0;
                loop {
                    let op = next_op.fetch_add(1, Ordering::Relaxed);
                    if op >= ops {
                        break;
                    }
                    let (is_w, blk) = op_spec(op);
                    let off = (blk * BLOCK_SIZE as u64) as libc::off_t;
                    let ts = Instant::now();
                    let ret = unsafe {
                        if is_w {
                            libc::pwrite(fd, w_buf.ptr as *const _, BLOCK_SIZE, off)
                        } else {
                            libc::pread(fd, r_buf.ptr as *mut _, BLOCK_SIZE, off)
                        }
                    };
                    assert_eq!(ret, BLOCK_SIZE as isize, "pread/pwrite err");
                    local_lats.push(ts.elapsed().as_secs_f64() * 1e6);
                    if !is_w {
                        let h = fnv1a_block(r_buf.as_slice());
                        lx ^= h ^ (op as u64).wrapping_mul(0x9E3779B97F4A7C15);
                        ls = ls.wrapping_add(h);
                    }
                }
                acc_xor.fetch_xor(lx, Ordering::Relaxed);
                acc_sum.fetch_add(ls, Ordering::Relaxed);
                local_lats
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let elapsed_s = t0.elapsed().as_secs_f64();
    let (u1, s1) = get_rusage_us();
    let mut lats_us: Vec<f64> = all_lats.into_iter().flatten().collect();
    lats_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let wall_us = elapsed_s * 1e6;

    RunStats {
        elapsed_ms: elapsed_s * 1000.0,
        iops: (ops as f64) / elapsed_s,
        mbs: ((ops * BLOCK_SIZE) as f64) / (elapsed_s * 1024.0 * 1024.0),
        p50_us: percentile(&lats_us, 50.0),
        p99_us: percentile(&lats_us, 99.0),
        p999_us: percentile(&lats_us, 99.9),
        syscalls_per_op: 1.0,
        user_pct: 100.0 * (u1 - u0) / wall_us.max(1.0),
        sys_pct: 100.0 * (s1 - s0) / wall_us.max(1.0),
        acc_xor: acc_xor.load(Ordering::Relaxed),
        acc_sum: acc_sum.load(Ordering::Relaxed),
    }
}

fn run_tokio_fs(fd: i32, ops: usize, qd: usize) -> RunStats {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(6)
        .max_blocking_threads(qd.min(64).max(1))
        .enable_all()
        .build()
        .unwrap();

    let mut w_buf = AlignedBuf::new(BLOCK_SIZE);
    fill_block(w_buf.as_mut_slice(), 0xDEAD_BEEF);
    let w_buf = Arc::new(w_buf);

    let (u0, s0) = get_rusage_us();
    let t0 = Instant::now();

    let (mut lats_us, acc_xor, acc_sum) = rt.block_on(async move {
        let sem = Arc::new(tokio::sync::Semaphore::new(qd));
        let mut handles = Vec::with_capacity(ops);
        for op in 0..ops {
            let permit = sem.clone().acquire_owned().await.unwrap();
            let w_buf = w_buf.clone();
            handles.push(tokio::task::spawn_blocking(move || {
                let _p = permit;
                let (is_w, blk) = op_spec(op);
                let off = (blk * BLOCK_SIZE as u64) as libc::off_t;
                let r_buf = AlignedBuf::new(BLOCK_SIZE);
                let ts = Instant::now();
                let ret = unsafe {
                    if is_w {
                        libc::pwrite(fd, w_buf.ptr as *const _, BLOCK_SIZE, off)
                    } else {
                        libc::pread(fd, r_buf.ptr as *mut _, BLOCK_SIZE, off)
                    }
                };
                assert_eq!(ret, BLOCK_SIZE as isize, "tokio spawn_blocking I/O err");
                let dt_us = ts.elapsed().as_secs_f64() * 1e6;
                if !is_w {
                    let h = fnv1a_block(r_buf.as_slice());
                    (dt_us, h ^ (op as u64).wrapping_mul(0x9E3779B97F4A7C15), h)
                } else {
                    (dt_us, 0u64, 0u64)
                }
            }));
        }
        let mut lats = Vec::with_capacity(ops);
        let mut ax = 0u64;
        let mut asum = 0u64;
        for h in handles {
            let (dt, x, s) = h.await.unwrap();
            lats.push(dt);
            ax ^= x;
            asum = asum.wrapping_add(s);
        }
        (lats, ax, asum)
    });

    let elapsed_s = t0.elapsed().as_secs_f64();
    let (u1, s1) = get_rusage_us();
    lats_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let wall_us = elapsed_s * 1e6;

    RunStats {
        elapsed_ms: elapsed_s * 1000.0,
        iops: (ops as f64) / elapsed_s,
        mbs: ((ops * BLOCK_SIZE) as f64) / (elapsed_s * 1024.0 * 1024.0),
        p50_us: percentile(&lats_us, 50.0),
        p99_us: percentile(&lats_us, 99.0),
        p999_us: percentile(&lats_us, 99.9),
        syscalls_per_op: 1.0,
        user_pct: 100.0 * (u1 - u0) / wall_us.max(1.0),
        sys_pct: 100.0 * (s1 - s0) / wall_us.max(1.0),
        acc_xor,
        acc_sum,
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut mode = "io_uring_fixed".to_string();
    let mut ops = TOTAL_OPS;
    let mut qd = 64usize;
    let mut sweep = true;
    let mut init_only = false;
    let mut idx = 1;
    while idx < args.len() {
        match args[idx].as_str() {
            "--mode" if idx + 1 < args.len() => { mode = args[idx + 1].clone(); idx += 2; }
            "--ops" if idx + 1 < args.len() => { ops = args[idx + 1].parse().unwrap_or(TOTAL_OPS); idx += 2; }
            "--qd" if idx + 1 < args.len() => { qd = args[idx + 1].parse().unwrap_or(64); idx += 2; }
            "--no-sweep" => { sweep = false; idx += 1; }
            "--init-only" => { init_only = true; idx += 1; }
            _ => idx += 1,
        }
    }

    let home = env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    let data_path = PathBuf::from(home).join(".cache/lab03_piste_b_io/ex05_data.bin");
    ensure_data_file(&data_path);
    if init_only {
        println!("INIT_OK|path={}", data_path.display());
        return;
    }

    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_DIRECT)
        .open(&data_path)
        .expect("open O_DIRECT");
    let fd = file.as_raw_fd();

    let dispatch = |n_ops: usize, cur_qd: usize| -> RunStats {
        match mode.as_str() {
            "io_uring_fixed" => run_io_uring(fd, n_ops, cur_qd, true),
            "io_uring" => run_io_uring(fd, n_ops, cur_qd, false),
            "tokio_fs" => run_tokio_fs(fd, n_ops, cur_qd),
            "pread_threads" => run_pread_threads(fd, n_ops, cur_qd),
            other => panic!("mode inconnu: {}", other),
        }
    };

    // Mesure principale : 100 000 I/O a QD=64 (O_DIRECT)
    let main_st = dispatch(ops, qd);

    // Sonde balayage QD (1, 16, 256)
    let (iops_1, iops_16, iops_256) = if sweep {
        let s1 = dispatch(4_000, 1);
        let s16 = dispatch(20_000, 16);
        let s256 = dispatch(25_000, 256);
        (s1.iops, s16.iops, s256.iops)
    } else {
        (0.0, 0.0, 0.0)
    };

    let lang = format!("rust_{}", mode);
    println!(
        "EXTRA|iops={:.1}|mbs={:.2}|p50_us={:.2}|p99_us={:.2}|p999_us={:.2}|syscalls_per_op={:.4}|user_pct={:.1}|sys_pct={:.1}|iops_qd1={:.1}|iops_qd16={:.1}|iops_qd64={:.1}|iops_qd256={:.1}",
        main_st.iops, main_st.mbs, main_st.p50_us, main_st.p99_us, main_st.p999_us,
        main_st.syscalls_per_op, main_st.user_pct, main_st.sys_pct,
        iops_1, iops_16, main_st.iops, iops_256
    );
    println!(
        "RESULT|exercise=ex05_disk_async|lang={}|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb=0.00|metric_name=IOPS|metric_val={:.1}|checksum=exact:{:016x}:{:016x}",
        lang, main_st.elapsed_ms, main_st.elapsed_ms, main_st.iops, main_st.acc_xor, main_st.acc_sum
    );
}
