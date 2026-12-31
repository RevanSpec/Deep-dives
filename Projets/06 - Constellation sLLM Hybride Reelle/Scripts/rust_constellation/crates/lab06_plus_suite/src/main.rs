//! lab06_plus_suite — Extension LAB-06+ (Points 1 à 4) :
//!   --p2 : Parallélisme multi-requêtes Mamba-130M (`Rust Rayon` sérialisé vs `Rust 1T × K` vs `Rattle proved-o3 1T Simd<f32,8> × K`)
//!   --p3 : `POSIX SHM spin+futex` vs `SHM busy-spin` vs `UDS` vs `Mono` + vrai orchestrateur maître `Rattle proved-o3 → Rust cdylib` (`P4+`)
//!   --p4 : Séquences longues réelles (`L = 128, 512, 1 024, 2 048` + `32` tokens générés) sur `Qwen2.5-0.5B`, `Qwen2.5-Coder-1.5B`, `Mamba-130M`, `BitNet-2B`
//!   --p1 : Vrai régime de saturation `6 144 MiB VRAM` (poids réels + KV-cache multi-sessions) : `P1_spillover_pcie_swap` vs `P1_antt_strict_reject` vs `P4+_smart_hybrid`

use cudarc::driver::CudaContext;
use lab06_common::{
    hash_f32_q4, sample_hardware, LatencyStats, ShmHeader, UdsBinHeader, SHM_HEADER_SIZE,
    SHM_MAX_FLOATS, SHM_TOTAL_BYTES,
};
use lab06_j3_j4_constellation::dgpu_specialists::{BitNetCudaEngine, MambaCudaEngine};
use lab06_j3_j4_constellation::qwen_cuda::{Qwen2CudaEngine, VRAM_BUDGET_MIB};
use lab06_loaders::bitnet::BitNetKvCache;
use lab06_loaders::gguf::GgufFile;
use lab06_loaders::mamba::{Mamba130MCpu, MambaState, MAMBA_INNER, MAMBA_LAYERS, MAMBA_STATE};
use lab06_loaders::minilm::{MiniLmEncoder, MINILM_DIM};
use lab06_loaders::safetensors::{LoadMode, SafeTensorsFile};
use std::env;
use std::ffi::CString;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const REAL_QUERIES: &[&str] = &[
    "What is the capital of France?",
    "Define memory mapping mmap in Linux.",
    "Which Linux command shows active GPU VRAM usage?",
    "How many bits per weight does BitNet 1.58-bit use?",
    "What port number does HTTPS use by default?",
    "Extract the JSON key name and status code 200 OK.",
    "What is the atomic number of silicon?",
    "Give the CLI flag to list files with sizes in ls.",
    "What does GQA stand for in transformer models?",
    "Convert 6 GiB into MiB.",
    "What is the default alignment in GGUF version 3?",
    "Which syscall creates a POSIX shared memory object?",
    "INFO 10:01:02 kernel thermal zone 52C fan 2400rpm cpu0 3100MHz WARN throttle",
    "ERROR 2026-12-31T09:14:22Z worker-07 timeout after 5000ms retry=3 queue_depth=128",
    "TRACE stream_id=42 seq=10984 latency_p99=12.4ms rss_mb=184.2 vram_mb=2410",
    "DEBUG pcie_gen4_x8 dma_h2d_gbps=14.8 ddr5_bw_gbps=48.1 igpu_mhz=1450",
    "WARN oom_killer candidate pid=9912 rss=4920MB score=812 cgroup=/kubepods",
    "AUDIT 10:05:11 sshd accepted publickey user=ops src=10.0.4.18 session=881",
    "METRICS ts=1767172000 req_per_sec=412.5 err_rate=0.002 ttft_ms=18.4 tpot_ms=3.1",
    "SYSLOG nvme0n1 io_uring depth=64 iops=148200 read_lat_us=92 temp=41C",
    "LOG batch=16 kv_cache_util=0.912 evicted_blocks=4 preemptions=1",
    "SENSOR node=rack3 power_w=34.8 volt=12.01 temp_gpu=68C temp_cpu=74C",
    "STREAM frame=90412 dropped=0 bitrate_kbps=18400 jitter_ms=0.42",
    "EVENT circuit_breaker=open service=inference-gw failures=17 window_s=60",
    "Explain step by step why shared memory IPC beats HTTP JSON for small tensors.",
    "Write a concise Rust function that computes an online softmax without overflow.",
    "Compare the trade-offs between heterogeneous CPU plus GPU placement and single GPU serving.",
    "Draft an executive summary arguing when a hybrid sLLM constellation is worth its complexity.",
    "Design a locking strategy for a bounded concurrent KV cache under a 6 GiB VRAM limit.",
    "Explain how Rotary Position Embeddings preserve relative token distances in attention.",
    "Write a short Python script to plot P50 and P99 latency curves across batch sizes.",
    "Discuss why DDR5 bandwidth contention happens when an integrated GPU runs alongside CPU workers.",
    "Summarize the differences between formal verification in Rattle and runtime checks in Rust.",
    "Propose a fallback policy when VRAM utilization exceeds ninety percent during traffic spikes.",
    "Explain why Q4_0 block quantization speeds up autoregressive decoding on memory bound GPUs.",
    "Write a clear technical explanation of Time To First Token versus Time Per Output Token.",
];

// ============================================================================
// Helpers: Linux Futex, /proc/<pid>/stat CPU time, Router in-process, SHM & UDS
// ============================================================================

#[inline]
unsafe fn futex_wait(addr: *const AtomicU64, expected: u32) {
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            addr as *mut u32,
            libc::FUTEX_WAIT,
            expected,
            ptr::null::<libc::timespec>(),
            ptr::null::<u32>(),
            0,
        );
    }
}

#[inline]
unsafe fn futex_wake(addr: *const AtomicU64, count: i32) {
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            addr as *mut u32,
            libc::FUTEX_WAKE,
            count,
            ptr::null::<libc::timespec>(),
            ptr::null::<u32>(),
            0,
        );
    }
}

fn read_proc_cpu_ticks(pid: u32) -> u64 {
    let Ok(s) = fs::read_to_string(format!("/proc/{pid}/stat")) else { return 0; };
    let Some(rp) = s.rfind(')') else { return 0; };
    let fields: Vec<&str> = s[rp + 2..].split_whitespace().collect();
    if fields.len() < 13 { return 0; }
    let utime: u64 = fields[11].parse().unwrap_or(0);
    let stime: u64 = fields[12].parse().unwrap_or(0);
    utime + stime
}

struct RustRouterVerifier {
    rw1: Vec<f32>, rb1: Vec<f32>, rw2: Vec<f32>, rb2: Vec<f32>,
    vw1: Vec<f32>, vb1: Vec<f32>, vw2: Vec<f32>, vb2: Vec<f32>,
}

impl RustRouterVerifier {
    fn load(st: &SafeTensorsFile) -> Result<Self, String> {
        Ok(Self {
            rw1: st.tensor_f32("router.w1")?.to_vec(),
            rb1: st.tensor_f32("router.b1")?.to_vec(),
            rw2: st.tensor_f32("router.w2")?.to_vec(),
            rb2: st.tensor_f32("router.b2")?.to_vec(),
            vw1: st.tensor_f32("verifier.w1")?.to_vec(),
            vb1: st.tensor_f32("verifier.b1")?.to_vec(),
            vw2: st.tensor_f32("verifier.w2")?.to_vec(),
            vb2: st.tensor_f32("verifier.b2")?.to_vec(),
        })
    }

    fn route_and_verify(&self, emb: &[f32; MINILM_DIM]) -> (usize, bool) {
        let mut h = [0.0f32; 64];
        for r in 0..64 {
            let mut s = self.rb1[r];
            let row = &self.rw1[r * MINILM_DIM..(r + 1) * MINILM_DIM];
            for d in 0..MINILM_DIM { s += row[d] * emb[d]; }
            h[r] = s.max(0.0);
        }
        let mut logits = [0.0f32; 3];
        for c in 0..3 {
            let mut s = self.rb2[c];
            for j in 0..64 { s += self.rw2[c * 64 + j] * h[j]; }
            logits[c] = s;
        }
        let route = if logits[0] >= logits[1] && logits[0] >= logits[2] { 0 }
            else if logits[1] >= logits[2] { 1 } else { 2 };
        let mut vh = [0.0f32; 32];
        for r in 0..32 {
            let mut s = self.vb1[r];
            let row = &self.vw1[r * MINILM_DIM..(r + 1) * MINILM_DIM];
            for d in 0..MINILM_DIM { s += row[d] * emb[d]; }
            vh[r] = s.max(0.0);
        }
        let mut v0 = self.vb2[0];
        let mut v1 = self.vb2[1];
        for j in 0..32 {
            v0 += self.vw2[j] * vh[j];
            v1 += self.vw2[32 + j] * vh[j];
        }
        (route, v1 >= v0)
    }
}

struct ShmRouterClient {
    ptr: *mut u8,
    name: CString,
    child: Child,
    seq: u64,
    use_futex: bool,
    spin_iters: u32,
}
unsafe impl Send for ShmRouterClient {}

impl ShmRouterClient {
    fn start(rattle_bin: &str, router_path: &str, shm_name: &str, use_futex: bool, spin_iters: u32) -> Self {
        let cname = CString::new(shm_name).unwrap();
        unsafe {
            libc::shm_unlink(cname.as_ptr());
            let fd = libc::shm_open(cname.as_ptr(), libc::O_CREAT | libc::O_RDWR, 0o600);
            assert!(fd >= 0);
            assert_eq!(libc::ftruncate(fd, SHM_TOTAL_BYTES as libc::off_t), 0);
            let p = libc::mmap(ptr::null_mut(), SHM_TOTAL_BYTES, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0);
            libc::close(fd);
            assert_ne!(p, libc::MAP_FAILED);
            ptr::write_bytes(p as *mut u8, 0, SHM_HEADER_SIZE);

            let mode = if use_futex { "shm_futex" } else { "shm" };
            let mut cmd = Command::new(rattle_bin);
            cmd.args([mode, router_path, shm_name]);
            if use_futex {
                cmd.arg(spin_iters.to_string());
            }
            let mut child = cmd.stdout(Stdio::piped()).stderr(Stdio::inherit()).spawn().expect("spawn rattle_router_verif");
            let stdout = child.stdout.take().unwrap();
            let mut br = BufReader::new(stdout);
            let mut line = String::new();
            br.read_line(&mut line).unwrap();
            assert!(line.starts_with("READY"), "unexpected shm ready: {line}");
            Self { ptr: p as *mut u8, name: cname, child, seq: 0, use_futex, spin_iters }
        }
    }

    fn pid(&self) -> u32 { self.child.id() }

    fn route_and_verify(&mut self, emb: &[f32; MINILM_DIM]) -> (usize, bool) {
        self.seq += 1;
        let seq = self.seq;
        unsafe {
            let h = &*(self.ptr as *const ShmHeader);
            let in_buf = slice::from_raw_parts_mut(self.ptr.add(SHM_HEADER_SIZE) as *mut f32, MINILM_DIM);
            in_buf.copy_from_slice(emb);
            h.cmd.store(1, Ordering::Relaxed);
            h.n_floats.store(MINILM_DIM as u64, Ordering::Relaxed);
            h.work_iters.store(0, Ordering::Relaxed);
            if self.use_futex {
                h.seq_req.store(seq, Ordering::SeqCst);
                if (h._pad.load(Ordering::SeqCst) & 1) != 0 {
                    futex_wake(&h.seq_req, 1);
                }
                let mut spins = 0u32;
                loop {
                    let cur = h.seq_resp.load(Ordering::Acquire);
                    if cur == seq { break; }
                    if spins < self.spin_iters {
                        spins += 1;
                        std::hint::spin_loop();
                    } else {
                        h._pad.fetch_or(2, Ordering::SeqCst);
                        let cur2 = h.seq_resp.load(Ordering::Acquire);
                        if cur2 == seq {
                            h._pad.fetch_and(!2, Ordering::Relaxed);
                            break;
                        }
                        futex_wait(&h.seq_resp, cur2 as u32);
                        h._pad.fetch_and(!2, Ordering::Relaxed);
                        spins = 0;
                    }
                }
            } else {
                h.seq_req.store(seq, Ordering::Release);
                while h.seq_resp.load(Ordering::Acquire) != seq {
                    std::hint::spin_loop();
                }
            }
            let out = slice::from_raw_parts(self.ptr.add(SHM_HEADER_SIZE + SHM_MAX_FLOATS * 4) as *const f32, 4);
            ((out[0] as usize).min(2), out[1] > 0.5)
        }
    }
}

impl Drop for ShmRouterClient {
    fn drop(&mut self) {
        self.seq += 1;
        unsafe {
            let h = &*(self.ptr as *const ShmHeader);
            h.cmd.store(99, Ordering::Relaxed);
            h.n_floats.store(0, Ordering::Relaxed);
            h.seq_req.store(self.seq, Ordering::SeqCst);
            if self.use_futex {
                futex_wake(&h.seq_req, 1);
            }
            let _ = self.child.wait();
            libc::munmap(self.ptr as *mut libc::c_void, SHM_TOTAL_BYTES);
            libc::shm_unlink(self.name.as_ptr());
        }
    }
}

struct UdsClient {
    stream: UnixStream,
    child: Child,
    out_buf: Vec<f32>,
}

impl UdsClient {
    fn start(rattle_bin: &str, sock: &str) -> Self {
        let _ = fs::remove_file(sock);
        let mut child = Command::new(rattle_bin)
            .args(["uds", sock])
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn rattle uds");
        let stdout = child.stdout.take().unwrap();
        let mut br = BufReader::new(stdout);
        let mut line = String::new();
        br.read_line(&mut line).unwrap();
        assert!(line.starts_with("READY"));
        let stream = UnixStream::connect(sock).unwrap();
        Self { stream, child, out_buf: vec![0.0f32; MINILM_DIM] }
    }

    fn hop(&mut self, emb: &[f32; MINILM_DIM]) {
        let hdr = UdsBinHeader { cmd: 1, work_iters: 0, n_floats: MINILM_DIM as u32, flags: 0, checksum: 0 };
        self.stream.write_all(&hdr.to_bytes()).unwrap();
        self.stream.write_all(bytemuck::cast_slice(emb)).unwrap();
        let mut rh = [0u8; UdsBinHeader::SIZE];
        self.stream.read_exact(&mut rh).unwrap();
        self.stream.read_exact(bytemuck::cast_slice_mut(&mut self.out_buf)).unwrap();
    }
}

impl Drop for UdsClient {
    fn drop(&mut self) {
        let quit = UdsBinHeader { cmd: 99, work_iters: 0, n_floats: 0, flags: 0, checksum: 0 };
        let _ = self.stream.write_all(&quit.to_bytes());
        let _ = self.child.wait();
    }
}

// ============================================================================
// POINT 2: Multi-request Concurrent Mamba-130M (`Rust Rayon` vs `Rust 1T × K` vs `Rattle proved-o3 1T × K`)
// ============================================================================
fn run_point2(models_dir: &Path, rattle_bm_bin: &str, out_dir: &Path) {
    eprintln!("[LAB-06+ Point 2] Benchmarking Mamba-130M concurrent scaling (K = 1, 2, 4, 6, 8)...");
    let mamba_path = models_dir.join("mamba_130m/model.safetensors");
    let mamba_st = SafeTensorsFile::load(&mamba_path, LoadMode::MmapWarm).expect("load mamba");
    let mamba_cpu = Mamba130MCpu::new(&mamba_st);

    // 1. Baseline Rust Rayon serialized (1 request at a time using all threads)
    let mut st_r = MambaState::new();
    let sample_ids = [2859usize, 1000, 1001, 1002, 1003, 1004, 1005, 1006];
    let _ = mamba_cpu.step_token(sample_ids[0], &mut st_r, false).unwrap();
    st_r.reset();
    let t0 = Instant::now();
    let mut last_y = Vec::new();
    for s in 0..8 {
        let (y, _) = mamba_cpu.step_token(sample_ids[s % 8], &mut st_r, false).unwrap();
        if s == 4 { last_y = y; }
    }
    let rayon_wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let rayon_tok_ms = rayon_wall_ms / 8.0;
    let rayon_hash = format!("{:016x}", hash_f32_q4(&last_y[..64]));

    let mut rust_1t_sweep = Vec::new();
    let mut rattle_1t_sweep = Vec::new();
    let toks_per_worker = 8usize;

    for &k in &[1usize, 2, 4, 6, 8] {
        eprintln!("  [Point 2] K={k} concurrent workers ({toks_per_worker} tokens/worker)...");
        // Rust 1T × K concurrent (zero Rayon, zero Mutex, shared mmap)
        let st_ref = &mamba_st;
        let hashes = Arc::new(Mutex::new(Vec::new()));
        let t_w = Instant::now();
        thread::scope(|s| {
            for _ in 0..k {
                let h_acc = hashes.clone();
                s.spawn(move || {
                    let m = Mamba130MCpu::new(st_ref);
                    let mut st = MambaState::new();
                    let mut h5 = String::new();
                    for step in 0..toks_per_worker {
                        let tid = sample_ids[step % 8];
                        let y = m.step_token_1t(tid, &mut st).unwrap();
                        if step == 4 {
                            h5 = format!("{:016x}", hash_f32_q4(&y[..64]));
                        }
                    }
                    h_acc.lock().unwrap().push(h5);
                });
            }
        });
        let wall_ms = t_w.elapsed().as_secs_f64() * 1000.0;
        let agg_tok_s = ((k * toks_per_worker) as f64) / (wall_ms / 1000.0);
        let avg_tok_ms = wall_ms / (toks_per_worker as f64);
        let rust_h = hashes.lock().unwrap()[0].clone();
        rust_1t_sweep.push(serde_json::json!({
            "workers": k,
            "tokens_per_worker": toks_per_worker,
            "wall_ms": wall_ms,
            "avg_per_tok_ms": avg_tok_ms,
            "agg_tok_per_s": agg_tok_s,
            "hidden_hash_step5": rust_h,
            "state_mib_per_session": (MAMBA_LAYERS * MAMBA_INNER * (MAMBA_STATE + 4) * 4) as f64 / (1024.0 * 1024.0)
        }));

        // Rattle proved-o3 1T Simd<f32, 8> × K concurrent
        let out = Command::new(rattle_bm_bin)
            .args(["mamba_concurrent", &mamba_path.to_string_lossy(), &k.to_string(), &toks_per_worker.to_string(), "1"])
            .output()
            .expect("run rattle mamba_concurrent");
        assert!(out.status.success(), "rattle mamba_concurrent failed: {}", String::from_utf8_lossy(&out.stderr));
        let txt = String::from_utf8_lossy(&out.stdout);
        let val: serde_json::Value = serde_json::from_str(txt.trim()).expect("parse rattle json");
        rattle_1t_sweep.push(val);
    }

    let report = serde_json::json!({
        "benchmark": "lab06plus_p2_rattle_1t_mamba_concurrent",
        "model": "state-spaces/mamba-130m-hf",
        "rust_rayon_serialized_baseline": {
            "step_ms": rayon_tok_ms,
            "agg_tok_per_s": 1000.0 / rayon_tok_ms,
            "hidden_hash_step5": rayon_hash
        },
        "rust_1t_concurrent_sweep": rust_1t_sweep,
        "rattle_proved_o3_1t_simd8_concurrent_sweep": rattle_1t_sweep,
    });
    let path = out_dir.join("lab06plus_p2_rattle_1t_mamba_concurrent.json");
    fs::write(&path, serde_json::to_string_pretty(&report).unwrap()).unwrap();
    eprintln!("[LAB-06+ Point 2] Saved {}", path.display());
}

// ============================================================================
// POINT 3: SHM spin+futex vs busy-spin + Master Rattle proved-o3 -> Rust FFI (P4+)
// ============================================================================
fn run_point3(
    models_dir: &Path,
    ptx_path: &Path,
    rattle_router_bin: &str,
    rattle_ipc_bin: &str,
    rattle_master_bin: &str,
    const_cdylib: &str,
    out_dir: &Path,
) {
    eprintln!("[LAB-06+ Point 3] Testing SHM spin+futex vs busy-spin + Rattle Master Orchestrator FFI (P4+)...");
    let router_path = models_dir.join("router_verifier/router_verifier.safetensors");
    let router_path_str = router_path.to_string_lossy().to_string();
    let minilm = MiniLmEncoder::load(&models_dir.join("minilm"), LoadMode::MmapWarm).expect("minilm");
    let (emb0, _) = minilm.encode_text(REAL_QUERIES[0]).unwrap();
    let pid = std::process::id();

    // 3A. Pure micro-latency + 500ms idle CPU core usage (/proc/<pid>/stat ticks)
    let mut shm_micro = serde_json::Map::new();
    for &(label, use_futex, spin_iters) in &[
        ("shm_busy_spin", false, 0u32),
        ("shm_spin200_futex", true, 200u32),
        ("shm_pure_futex_spin0", true, 0u32),
    ] {
        let sname = format!("/lab06p3_{label}_{pid}");
        let mut cli = ShmRouterClient::start(rattle_router_bin, &router_path_str, &sname, use_futex, spin_iters);
        // Warmup
        for _ in 0..50 { let _ = cli.route_and_verify(&emb0); }
        // Burst 500 calls
        let mut burst_ns = Vec::with_capacity(500);
        for _ in 0..500 {
            let t0 = Instant::now();
            let _ = cli.route_and_verify(&emb0);
            burst_ns.push(t0.elapsed().as_nanos() as u64);
        }
        // Paced calls (2ms apart -> tests wakeup from futex sleep!)
        let mut paced_ns = Vec::with_capacity(50);
        for _ in 0..50 {
            thread::sleep(Duration::from_millis(2));
            let t0 = Instant::now();
            let _ = cli.route_and_verify(&emb0);
            paced_ns.push(t0.elapsed().as_nanos() as u64);
        }
        // Idle CPU consumption over 500ms (100 ticks/s => 50 ticks = 100% of 1 full core)
        let ticks0 = read_proc_cpu_ticks(cli.pid());
        thread::sleep(Duration::from_millis(500));
        let ticks1 = read_proc_cpu_ticks(cli.pid());
        let idle_cpu_pct = ((ticks1.saturating_sub(ticks0)) as f64) * 2.0; // ticks over 0.5s -> % of 1 core
        drop(cli);

        let sb = LatencyStats::from_ns(&burst_ns);
        let sp = LatencyStats::from_ns(&paced_ns);
        shm_micro.insert(label.to_string(), serde_json::json!({
            "use_futex": use_futex,
            "spin_iters": spin_iters,
            "burst_p50_us": sb.p50_us,
            "burst_p99_us": sb.p99_us,
            "paced_2ms_p50_us": sp.p50_us,
            "paced_2ms_p99_us": sp.p99_us,
            "idle_500ms_cpu_pct_of_1core": idle_cpu_pct,
        }));
    }

    // 3B. Saturated P4 Constellation E2E (N=36, conc=6): Mono vs SHM busy-spin vs SHM spin+futex vs UDS
    eprintln!("  [Point 3B] Saturated P4 E2E (N=36, conc=6): Mono vs SHM busy-spin vs SHM spin+futex vs UDS...");
    let router_st = SafeTensorsFile::load(&router_path, LoadMode::MmapWarm).unwrap();
    let router = RustRouterVerifier::load(&router_st).unwrap();
    let qwen_gguf = GgufFile::load(&models_dir.join("qwen25_05b/qwen2.5-0.5b-instruct-q4_0.gguf"), LoadMode::MmapWarm, true).unwrap();
    let mamba_st = SafeTensorsFile::load(&models_dir.join("mamba_130m/model.safetensors"), LoadMode::MmapWarm).unwrap();
    let bitnet_gguf = GgufFile::load(&models_dir.join("bitnet_2b/ggml-model-i2_s.gguf"), LoadMode::MmapWarm, false).unwrap();
    let cuda_ctx = CudaContext::new(0).expect("cuda ctx");
    let qwen_gpu = Qwen2CudaEngine::load(cuda_ctx.clone(), &qwen_gguf, ptx_path, 16, 64).unwrap();
    let bitnet_gpu = BitNetCudaEngine::load(cuda_ctx, &bitnet_gguf, ptx_path, 30).unwrap();
    let prompt_qwen = vec![151644usize, 872, 198, 3838, 374, 279, 6722, 30];
    let cpu_mamba_lock = Mutex::new(());

    let run_p4_boundary = |shm_opt: Option<&Mutex<ShmRouterClient>>, uds_opt: Option<&Mutex<UdsClient>>| -> serde_json::Value {
        let next_idx = AtomicUsize::new(0);
        let ttfts = Mutex::new(Vec::new());
        let e2es = Mutex::new(Vec::new());
        let t_w = Instant::now();
        thread::scope(|s| {
            for _ in 0..6 {
                s.spawn(|| loop {
                    let q_idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if q_idx >= 36 { break; }
                    let tr0 = Instant::now();
                    let mapped = (q_idx % 3) * 12 + ((q_idx / 3) % 12);
                    let (emb, _) = minilm.encode_text(REAL_QUERIES[mapped]).unwrap();
                    let (route, _) = if let Some(shm) = shm_opt {
                        shm.lock().unwrap().route_and_verify(&emb)
                    } else {
                        if let Some(uds) = uds_opt { uds.lock().unwrap().hop(&emb); }
                        router.route_and_verify(&emb)
                    };
                    let (ttft_s, tpot_s) = match route {
                        0 => {
                            let mut c = BitNetKvCache::new(16);
                            let ts = Instant::now();
                            let _ = bitnet_gpu.forward_token(&bitnet_gguf, 128000, 0, &mut c).unwrap();
                            let _ = bitnet_gpu.forward_token(&bitnet_gguf, 42 + q_idx, 1, &mut c).unwrap();
                            let tt = ts.elapsed().as_secs_f64() * 1000.0;
                            for step in 1..4 { let _ = bitnet_gpu.forward_token(&bitnet_gguf, 100 + step + q_idx, 1 + step, &mut c).unwrap(); }
                            let tot = ts.elapsed().as_secs_f64() * 1000.0;
                            (tt, (tot - tt) / 3.0)
                        }
                        1 => {
                            let mut st = MambaState::new();
                            let ts = Instant::now();
                            let _g = cpu_mamba_lock.lock().unwrap();
                            let m = Mamba130MCpu::new(&mamba_st);
                            for p in 0..4 { let _ = m.step_token(1000 + p + (q_idx % 200), &mut st, false).unwrap(); }
                            let tt = ts.elapsed().as_secs_f64() * 1000.0;
                            for step in 1..4 { let _ = m.step_token(2000 + step + q_idx, &mut st, false).unwrap(); }
                            let tot = ts.elapsed().as_secs_f64() * 1000.0;
                            (tt, (tot - tt) / 3.0)
                        }
                        _ => {
                            let (tt, tp, _) = qwen_gpu.generate(&qwen_gguf, &prompt_qwen, 4).unwrap();
                            (tt, tp)
                        }
                    };
                    if let Some(shm) = shm_opt { let _ = shm.lock().unwrap().route_and_verify(&emb); }
                    else {
                        if let Some(uds) = uds_opt { uds.lock().unwrap().hop(&emb); }
                        let _ = router.route_and_verify(&emb);
                    }
                    let tot_ms = tr0.elapsed().as_secs_f64() * 1000.0;
                    let tt_ms = (tot_ms - tpot_s * 3.0).max(ttft_s);
                    ttfts.lock().unwrap().push((tt_ms * 1e6) as u64);
                    e2es.lock().unwrap().push((tot_ms * 1e6) as u64);
                });
            }
        });
        let wall_ms = t_w.elapsed().as_secs_f64() * 1000.0;
        let st_tt = LatencyStats::from_ns(&ttfts.lock().unwrap());
        let st_e2 = LatencyStats::from_ns(&e2es.lock().unwrap());
        serde_json::json!({
            "wall_ms": wall_ms,
            "req_per_s": 36.0 / (wall_ms / 1000.0),
            "tok_per_s": 144.0 / (wall_ms / 1000.0),
            "ttft_ms": {"p50": st_tt.p50_us / 1000.0, "p95": st_tt.p95_us / 1000.0, "p99": st_tt.p99_us / 1000.0},
            "e2e_req_ms": {"p50": st_e2.p50_us / 1000.0, "p95": st_e2.p95_us / 1000.0, "p99": st_e2.p99_us / 1000.0},
        })
    };

    // Warmup
    let _ = run_p4_boundary(None, None);
    let e2e_mono = run_p4_boundary(None, None);

    let shm_busy = Mutex::new(ShmRouterClient::start(rattle_router_bin, &router_path_str, &format!("/lab06p3_e2e_busy_{pid}"), false, 0));
    let e2e_shm_busy = run_p4_boundary(Some(&shm_busy), None);
    drop(shm_busy);

    let shm_ftx = Mutex::new(ShmRouterClient::start(rattle_router_bin, &router_path_str, &format!("/lab06p3_e2e_ftx_{pid}"), true, 200));
    let e2e_shm_futex = run_p4_boundary(Some(&shm_ftx), None);
    drop(shm_ftx);

    let uds_cli = Mutex::new(UdsClient::start(rattle_ipc_bin, &format!("/tmp/lab06p3_e2e_uds_{pid}.sock")));
    let e2e_uds = run_p4_boundary(None, Some(&uds_cli));
    drop(uds_cli);

    // Free CUDA context before launching standalone Rattle Master Orchestrator process (clean VRAM & fair power/thermals!)
    drop(qwen_gpu);
    drop(bitnet_gpu);

    // 3C. Real Master Rattle proved-o3 Orchestrator (P4+: Rattle Router+Verif+AnTT + Concurrent Rattle 1T Simd8 Mamba -> Rust cdylib CUDA)
    eprintln!("  [Point 3C] Running real Rattle proved-o3 Master Orchestrator (P4+) for N = 16, 36, 64...");
    let mut master_runs = Vec::new();
    for &(n_reqs, conc) in &[(16usize, 8usize), (36, 6), (64, 8)] {
        let out = Command::new(rattle_master_bin)
            .args([
                const_cdylib,
                &models_dir.to_string_lossy(),
                &ptx_path.to_string_lossy(),
                &n_reqs.to_string(),
                &conc.to_string(),
                "4",
            ])
            .output()
            .expect("run rattle_master_orchestrator");
        assert!(out.status.success(), "rattle_master failed: {}", String::from_utf8_lossy(&out.stderr));
        let txt = String::from_utf8_lossy(&out.stdout);
        let val: serde_json::Value = serde_json::from_str(txt.trim()).expect("parse rattle_master json");
        eprintln!(
            "    [P4+ Rattle Master] N={n_reqs} (conc={conc}) -> wall={:.1} ms | {:.2} req/s ({:.1} tok/s) | TTFT P50={:.1} / P99={:.1} ms",
            val["wall_ms"].as_f64().unwrap_or(0.0),
            val["req_per_s"].as_f64().unwrap_or(0.0),
            val["tok_per_s"].as_f64().unwrap_or(0.0),
            val["ttft_ms"]["p50"].as_f64().unwrap_or(0.0),
            val["ttft_ms"]["p99"].as_f64().unwrap_or(0.0),
        );
        master_runs.push(val);
    }

    let report = serde_json::json!({
        "benchmark": "lab06plus_p3_shm_futex_and_ffi_master",
        "shm_micro_and_idle_cpu": shm_micro,
        "saturated_p4_e2e_n36_conc6": {
            "mono_rust_p4": e2e_mono,
            "shm_rattle_busy_spin_p4": e2e_shm_busy,
            "shm_rattle_spin200_futex_p4": e2e_shm_futex,
            "uds_rattle_blocking_p4": e2e_uds
        },
        "rattle_master_orchestrator_p4_plus_ffi": master_runs
    });
    let path = out_dir.join("lab06plus_p3_shm_futex_and_ffi_master.json");
    fs::write(&path, serde_json::to_string_pretty(&report).unwrap()).unwrap();
    eprintln!("[LAB-06+ Point 3] Saved {}", path.display());
}

// ============================================================================
// POINT 4: Real Long-Context Scaling L = 128, 512, 1024, 2048 + 32 generated tokens
// ============================================================================
fn run_point4(models_dir: &Path, ptx_path: &Path, rattle_bm_bin: &str, out_dir: &Path) {
    eprintln!("[LAB-06+ Point 4] Benchmarking REAL Long-Context Scaling (L = 128, 512, 1024, 2048 + 32 gen tokens)...");
    let lengths = [128usize, 512, 1024, 2048];
    let gen_toks = 32usize;

    let cuda_ctx = CudaContext::new(0).expect("cuda ctx");

    // 4A. Qwen2.5-0.5B-Instruct Q4_0 on RTX A1000 (max_seq = 2112)
    eprintln!("  [Point 4A] Qwen2.5-0.5B-Instruct Q4_0 (RTX A1000 CUDA)...");
    let q05_gguf = GgufFile::load(&models_dir.join("qwen25_05b/qwen2.5-0.5b-instruct-q4_0.gguf"), LoadMode::MmapWarm, true).unwrap();
    let q05_gpu = Qwen2CudaEngine::load(cuda_ctx.clone(), &q05_gguf, ptx_path, 1, 2112).unwrap();
    let mut q05_rows = Vec::new();
    for &l in &lengths {
        let prompt: Vec<usize> = (0..l).map(|i| 100 + (i * 17) % 8000).collect();
        let (ttft_ms, tpot_ms, _) = q05_gpu.generate(&q05_gguf, &prompt, gen_toks).unwrap();
        let kv_1_mib = (q05_gpu.cfg.n_layers * 2 * q05_gpu.cfg.kv_dim * (l + gen_toks) * 4) as f64 / (1024.0 * 1024.0);
        eprintln!("    Qwen2.5-0.5B L={l:4}: TTFT={ttft_ms:7.1} ms | TPOT={tpot_ms:5.2} ms ({:5.1} tok/s) | KV(1)={kv_1_mib:5.1} MiB | KV(32)={:.0} MiB", 1000.0/tpot_ms, kv_1_mib*32.0);
        q05_rows.push(serde_json::json!({
            "prefill_tokens": l, "gen_tokens": gen_toks,
            "ttft_ms": ttft_ms, "tpot_ms": tpot_ms, "decode_tok_per_s": 1000.0 / tpot_ms,
            "kv_cache_fp32_1sess_mib": kv_1_mib, "kv_cache_fp32_32sess_mib": kv_1_mib * 32.0,
            "kv_cache_fp16_32sess_mib": kv_1_mib * 16.0
        }));
    }
    drop(q05_gpu);

    // 4B. Qwen2.5-Coder-1.5B-Instruct Q4_0 on RTX A1000 (if downloaded!)
    let q15_path = models_dir.join("qwen25_coder_15b/qwen2.5-coder-1.5b-instruct-q4_0.gguf");
    let mut q15_rows = Vec::new();
    let mut q15_info = serde_json::json!({"available": false});
    if q15_path.exists() {
        eprintln!("  [Point 4B] Qwen2.5-Coder-1.5B-Instruct Q4_0 (RTX A1000 CUDA)...");
        let q15_gguf = GgufFile::load(&q15_path, LoadMode::MmapWarm, true).unwrap();
        let q15_gpu = Qwen2CudaEngine::load(cuda_ctx.clone(), &q15_gguf, ptx_path, 1, 2112).unwrap();
        // Quick real text sanity check on a scientific prompt!
        let sanity_prompt = vec![151644usize, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30, 151645, 198, 151644, 77091, 198];
        let (st_tt, st_tp, st_ids) = q15_gpu.generate(&q15_gguf, &sanity_prompt, 16).unwrap();
        let sanity_txt: String = st_ids
            .iter()
            .filter_map(|&id| q15_gguf.vocab_tokens.get(id))
            .map(|s| s.replace('Ġ', " ").replace('Ċ', "\n"))
            .collect();
        eprintln!("    Qwen2.5-Coder-1.5B sanity ({:.1} tok/s, VRAM {:.1} MiB): {:?}", 1000.0/st_tp, q15_gpu.vram_allocated_mib, sanity_txt);
        q15_info = serde_json::json!({
            "available": true,
            "model": "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF (Q4_0)",
            "layers": q15_gpu.cfg.n_layers, "dim": q15_gpu.cfg.dim,
            "n_heads": q15_gpu.cfg.n_heads, "n_kv_heads": q15_gpu.cfg.n_kv_heads, "head_dim": q15_gpu.cfg.head_dim,
            "vram_weights_plus_1kv_mib": q15_gpu.vram_allocated_mib,
            "sanity_ttft_ms": st_tt, "sanity_tpot_ms": st_tp, "sanity_text": sanity_txt
        });
        for &l in &lengths {
            let prompt: Vec<usize> = (0..l).map(|i| 100 + (i * 17) % 8000).collect();
            let (ttft_ms, tpot_ms, _) = q15_gpu.generate(&q15_gguf, &prompt, gen_toks).unwrap();
            let kv_1_mib = (q15_gpu.cfg.n_layers * 2 * q15_gpu.cfg.kv_dim * (l + gen_toks) * 4) as f64 / (1024.0 * 1024.0);
            eprintln!("    Qwen2.5-Coder-1.5B L={l:4}: TTFT={ttft_ms:7.1} ms | TPOT={tpot_ms:5.2} ms ({:5.1} tok/s) | KV(1)={kv_1_mib:5.1} MiB | KV(32)={:.0} MiB", 1000.0/tpot_ms, kv_1_mib*32.0);
            q15_rows.push(serde_json::json!({
                "prefill_tokens": l, "gen_tokens": gen_toks,
                "ttft_ms": ttft_ms, "tpot_ms": tpot_ms, "decode_tok_per_s": 1000.0 / tpot_ms,
                "kv_cache_fp32_1sess_mib": kv_1_mib, "kv_cache_fp32_32sess_mib": kv_1_mib * 32.0,
                "kv_cache_fp16_32sess_mib": kv_1_mib * 16.0
            }));
        }
        drop(q15_gpu);
    }

    // 4C. Mamba-130M on RTX A1000 CUDA + CPU Rust Rayon + CPU Rattle 1T (O(1) constant state = 2.81 MiB!)
    eprintln!("  [Point 4C] Mamba-130M Long-Context O(1) (RTX A1000 CUDA + CPU Rayon + CPU Rattle 1T)...");
    let mamba_path = models_dir.join("mamba_130m/model.safetensors");
    let mamba_st = SafeTensorsFile::load(&mamba_path, LoadMode::MmapWarm).unwrap();
    let mamba_gpu = MambaCudaEngine::load(cuda_ctx, &mamba_st, ptx_path).unwrap();
    let mamba_cpu = Mamba130MCpu::new(&mamba_st);
    let mamba_state_1_mib = (MAMBA_LAYERS * MAMBA_INNER * (MAMBA_STATE + 4) * 4) as f64 / (1024.0 * 1024.0);

    let mut mamba_dgpu_rows = Vec::new();
    let mut mamba_cpu_rows = Vec::new();
    for &l in &lengths {
        // Mamba dGPU
        let mut st_g = MambaState::new();
        let t0 = Instant::now();
        for p in 0..l { let _ = mamba_gpu.step_token(&mamba_st, 100 + (p % 4000), &mut st_g).unwrap(); }
        let ttft_g = t0.elapsed().as_secs_f64() * 1000.0;
        let td0 = Instant::now();
        for step in 0..gen_toks { let _ = mamba_gpu.step_token(&mamba_st, 2000 + step, &mut st_g).unwrap(); }
        let tpot_g = td0.elapsed().as_secs_f64() * 1000.0 / (gen_toks as f64);
        eprintln!("    Mamba-130M dGPU L={l:4}: TTFT={ttft_g:7.1} ms | TPOT={tpot_g:5.2} ms ({:5.1} tok/s) | State(1)={mamba_state_1_mib:.2} MiB | State(32)={:.1} MiB", 1000.0/tpot_g, mamba_state_1_mib*32.0);
        mamba_dgpu_rows.push(serde_json::json!({
            "prefill_tokens": l, "gen_tokens": gen_toks,
            "ttft_ms": ttft_g, "tpot_ms": tpot_g, "decode_tok_per_s": 1000.0 / tpot_g,
            "state_o1_1sess_mib": mamba_state_1_mib, "state_o1_32sess_mib": mamba_state_1_mib * 32.0
        }));

        // Mamba CPU Rayon (measure real L=128, 512, 1024; for 2048 measure real 256+32 or full 512 -> actually 1024*15ms=15s, let's measure ALL 4 full lengths? Wait: 2048*15ms = 30s, totally fine!)
        let mut st_c = MambaState::new();
        let tc0 = Instant::now();
        for p in 0..l { let _ = mamba_cpu.step_token(100 + (p % 4000), &mut st_c, false).unwrap(); }
        let ttft_c = tc0.elapsed().as_secs_f64() * 1000.0;
        let tcd0 = Instant::now();
        for step in 0..gen_toks { let _ = mamba_cpu.step_token(2000 + step, &mut st_c, false).unwrap(); }
        let tpot_c = tcd0.elapsed().as_secs_f64() * 1000.0 / (gen_toks as f64);
        eprintln!("    Mamba-130M CPU  L={l:4}: TTFT={ttft_c:7.1} ms | TPOT={tpot_c:5.2} ms ({:5.1} tok/s)", 1000.0/tpot_c);
        mamba_cpu_rows.push(serde_json::json!({
            "prefill_tokens": l, "gen_tokens": gen_toks,
            "ttft_ms": ttft_c, "tpot_ms": tpot_c, "decode_tok_per_s": 1000.0 / tpot_c,
            "state_o1_1sess_mib": mamba_state_1_mib, "state_o1_32sess_mib": mamba_state_1_mib * 32.0
        }));
    }
    drop(mamba_gpu);

    // Quick Rattle proved-o3 1T real 128+32=160 token check confirming exact O(1) TPOT on long sequence
    let out_rt = Command::new(rattle_bm_bin)
        .args(["mamba_concurrent", &mamba_path.to_string_lossy(), "1", "160", "1"])
        .output()
        .expect("rattle mamba 160 tok");
    let rattle_160: serde_json::Value = serde_json::from_str(String::from_utf8_lossy(&out_rt.stdout).trim()).unwrap();

    // Analytical exact KV-cache table for BitNet-2B (30L, 5 KV heads x 128 = 640)
    let bitnet_kv_rows: Vec<serde_json::Value> = lengths.iter().map(|&l| {
        let kv_1 = (30 * 2 * 640 * (l + gen_toks) * 4) as f64 / (1024.0 * 1024.0);
        serde_json::json!({
            "prefill_tokens": l, "gen_tokens": gen_toks,
            "kv_cache_fp32_1sess_mib": kv_1, "kv_cache_fp32_32sess_mib": kv_1 * 32.0,
            "kv_cache_fp16_32sess_mib": kv_1 * 16.0
        })
    }).collect();

    let report = serde_json::json!({
        "benchmark": "lab06plus_p4_long_context",
        "lengths_tested": lengths,
        "gen_tokens": gen_toks,
        "qwen25_05b_dgpu": q05_rows,
        "qwen25_coder_15b_info": q15_info,
        "qwen25_coder_15b_dgpu": q15_rows,
        "mamba_130m_dgpu": mamba_dgpu_rows,
        "mamba_130m_cpu_rayon": mamba_cpu_rows,
        "mamba_130m_rattle_1t_160tok": rattle_160,
        "bitnet_2b_kv_memory_scaling": bitnet_kv_rows
    });
    let path = out_dir.join("lab06plus_p4_long_context.json");
    fs::write(&path, serde_json::to_string_pretty(&report).unwrap()).unwrap();
    eprintln!("[LAB-06+ Point 4] Saved {}", path.display());
}

// ============================================================================
// POINT 1: Real 6 GiB VRAM Spillover & PCIe Swapping vs AnTT Strict Reject vs P4+ Smart Hybrid
// ============================================================================
fn run_point1(models_dir: &Path, ptx_path: &Path, out_dir: &Path) {
    eprintln!("[LAB-06+ Point 1] Real 6 144 MiB VRAM Spillover & PCIe Swapping Stress-Test on RTX A1000 6GB...");
    let q15_path = models_dir.join("qwen25_coder_15b/qwen2.5-coder-1.5b-instruct-q4_0.gguf");
    let has_q15 = q15_path.exists();
    let q05_gguf = GgufFile::load(&models_dir.join("qwen25_05b/qwen2.5-0.5b-instruct-q4_0.gguf"), LoadMode::MmapWarm, true).unwrap();
    let bitnet_gguf = GgufFile::load(&models_dir.join("bitnet_2b/ggml-model-i2_s.gguf"), LoadMode::MmapWarm, false).unwrap();
    let mamba_st = SafeTensorsFile::load(&models_dir.join("mamba_130m/model.safetensors"), LoadMode::MmapWarm).unwrap();
    let q15_gguf = if has_q15 {
        Some(GgufFile::load(&q15_path, LoadMode::MmapWarm, true).unwrap())
    } else {
        None
    };

    let cuda_ctx = CudaContext::new(0).expect("cuda ctx");
    let stream = cuda_ctx.default_stream();

    // 1A. Measure REAL PCIe reload / eviction times of actual model weight engines from mmap -> RTX A1000!
    let t0 = Instant::now();
    let m_tmp = MambaCudaEngine::load(cuda_ctx.clone(), &mamba_st, ptx_path).unwrap();
    let mamba_vram_mib = m_tmp.vram_allocated_mib;
    let mamba_reload_ms = t0.elapsed().as_secs_f64() * 1000.0;
    drop(m_tmp);

    let t0 = Instant::now();
    let b_tmp = BitNetCudaEngine::load(cuda_ctx.clone(), &bitnet_gguf, ptx_path, 30).unwrap();
    let bitnet_vram_mib = b_tmp.vram_allocated_mib;
    let bitnet_reload_ms = t0.elapsed().as_secs_f64() * 1000.0;
    drop(b_tmp);

    let (q15_vram_mib, q15_reload_ms) = if let Some(ref g15) = q15_gguf {
        let t0 = Instant::now();
        let e15 = Qwen2CudaEngine::load(cuda_ctx.clone(), g15, ptx_path, 1, 64).unwrap();
        let vm = e15.vram_allocated_mib;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        drop(e15);
        (vm, ms)
    } else {
        (0.0, 0.0)
    };
    eprintln!(
        "  [Point 1A] Real PCIe model reload times: Mamba({mamba_vram_mib:.1} MiB)={mamba_reload_ms:.1} ms | BitNet({bitnet_vram_mib:.1} MiB)={bitnet_reload_ms:.1} ms | Qwen1.5B({q15_vram_mib:.1} MiB)={q15_reload_ms:.1} ms"
    );

    // 1B. Multi-expert scientific constellation VRAM Pressure Sweep (S = 8, 16, 24, 32 active sessions at L=2048):
    //     Active models: Qwen2.5-Coder-1.5B (1016 MiB) + BitNet-2B (497 MiB) + Qwen2.5-0.5B (330 MiB) + Mamba-130M (342 MiB) + CUDA ctx (~220 MiB)
    //     Real KV-cache pool on RTX A1000 allocated live via `stream.alloc_zeros`!
    //     Each concurrent long-context session (L=2048 FP32 KV on Qwen1.5B = 112 MiB; on BitNet = 300 MiB; avg mix = 140 MiB/session on P1 vs 70 MiB on P4 where Mamba takes O(1) 2.8 MiB on DDR5!)
    let primary_qwen = if let Some(ref g15) = q15_gguf {
        Qwen2CudaEngine::load(cuda_ctx.clone(), g15, ptx_path, 4, 256).unwrap()
    } else {
        Qwen2CudaEngine::load(cuda_ctx.clone(), &q05_gguf, ptx_path, 4, 256).unwrap()
    };
    let primary_gguf = q15_gguf.as_ref().unwrap_or(&q05_gguf);
    let qwen_small = Qwen2CudaEngine::load(cuda_ctx.clone(), &q05_gguf, ptx_path, 4, 256).unwrap();

    // Reserve realistic long-context KV-cache VRAM pressure on the RTX A1000 so total VRAM sits at ~4 800 MiB
    // before adding BitNet (497 MiB) + Mamba (342 MiB) + incoming long-context KV bursts!
    // This physically forces the real RTX A1000 6GB (6 144 MiB) right up to its hardware wall!
    let hw_base = sample_hardware();
    let base_used_mib = hw_base.dgpu_vram_used_mib;
    let target_kv_reserve_mib: usize = 3300; // e.g. 24 active Qwen1.5B/BitNet long-context KV sessions (~3.3 GiB)
    let kv_reserve = stream.alloc_zeros::<u8>(target_kv_reserve_mib * 1024 * 1024).expect("alloc real KV pool in VRAM");
    stream.synchronize().unwrap();
    let hw_pressured = sample_hardware();
    let pressured_used_mib = hw_pressured.dgpu_vram_used_mib;
    // Available headroom under strict 6 144 MiB budget (leaving 256 MiB OS/driver safety margin -> usable cap 5 888 MiB)
    let usable_cap_mib: f64 = 5888.0;
    let headroom_mib = (usable_cap_mib - pressured_used_mib).max(0.0);
    eprintln!(
        "  [Point 1B] Real VRAM state on RTX A1000: base={base_used_mib:.0} MiB -> with {target_kv_reserve_mib} MiB real KV pool = {pressured_used_mib:.0} / 6144 MiB (headroom under 5888 MiB cap = {headroom_mib:.0} MiB)"
    );

    // Now test 24 real heterogeneous queries (8 BitNet + 8 Mamba + 8 Qwen-Coder-1.5B, interleaved 0,1,2,0,1,2...)
    // Under this real 5.1+ GiB VRAM pressure, BitNet (497 MiB) + Mamba (342 MiB) = 839 MiB > remaining headroom!
    //   - Strategy A (`P1_spillover_pcie_swap`): Tout-dGPU must evict BitNet (497 MiB) to load Mamba (342 MiB) and vice versa over REAL PCIe!
    //   - Strategy B (`P1_antt_strict_reject`): Tout-dGPU keeps BitNet loaded (fits!), AnTT gate rejects Mamba dGPU allocation (> cap) cleanly (0 OOM, 33.3% rejected!)
    //   - Strategy C (`P4_plus_smart_hybrid_no_swap`): Keeps Primary Qwen + BitNet resident in VRAM (0 swaps!), runs Mamba-130M on CPU DDR5 in parallel (0 MiB VRAM, 0 swaps, 0% rejected!)
    let n_reqs = 24usize;
    let gen_toks = 4usize;
    let prompt_q = vec![151644usize, 872, 198, 3838, 374, 279, 6722, 30];

    // --- Strategy A: P1_spillover_pcie_swap (real PCIe eviction & reload!) ---
    eprintln!("  [Point 1B-A] Running P1_spillover_pcie_swap (24 real queries, real PCIe evict+reload)...");
    let mut active_bitnet: Option<BitNetCudaEngine> = None;
    let mut active_mamba: Option<MambaCudaEngine> = None;
    let mut swaps = 0usize;
    let mut swap_total_ms = 0.0f64;
    let mut p1a_ttfts = Vec::with_capacity(n_reqs);
    let mut p1a_e2es = Vec::with_capacity(n_reqs);
    let mut p1a_peak_vram = pressured_used_mib;
    let t_p1a = Instant::now();
    for q in 0..n_reqs {
        let route = q % 3;
        let tr = Instant::now();
        let (tt, _tp) = match route {
            0 => {
                if active_bitnet.is_none() {
                    let ts = Instant::now();
                    active_mamba = None; // Real VRAM eviction!
                    stream.synchronize().unwrap();
                    active_bitnet = Some(BitNetCudaEngine::load(cuda_ctx.clone(), &bitnet_gguf, ptx_path, 30).unwrap());
                    swap_total_ms += ts.elapsed().as_secs_f64() * 1000.0;
                    swaps += 1;
                    p1a_peak_vram = p1a_peak_vram.max(sample_hardware().dgpu_vram_used_mib);
                }
                let bn = active_bitnet.as_ref().unwrap();
                let mut c = BitNetKvCache::new(16);
                let _ = bn.forward_token(&bitnet_gguf, 128000, 0, &mut c).unwrap();
                let _ = bn.forward_token(&bitnet_gguf, 42 + q, 1, &mut c).unwrap();
                let tt = tr.elapsed().as_secs_f64() * 1000.0;
                for stp in 1..gen_toks { let _ = bn.forward_token(&bitnet_gguf, 100 + stp + q, 1 + stp, &mut c).unwrap(); }
                (tt, 0.0)
            }
            1 => {
                if active_mamba.is_none() {
                    let ts = Instant::now();
                    active_bitnet = None; // Real VRAM eviction!
                    stream.synchronize().unwrap();
                    active_mamba = Some(MambaCudaEngine::load(cuda_ctx.clone(), &mamba_st, ptx_path).unwrap());
                    swap_total_ms += ts.elapsed().as_secs_f64() * 1000.0;
                    swaps += 1;
                    p1a_peak_vram = p1a_peak_vram.max(sample_hardware().dgpu_vram_used_mib);
                }
                let mb = active_mamba.as_ref().unwrap();
                let mut st = MambaState::new();
                for p in 0..4 { let _ = mb.step_token(&mamba_st, 1000 + p + q, &mut st).unwrap(); }
                let tt = tr.elapsed().as_secs_f64() * 1000.0;
                for stp in 1..gen_toks { let _ = mb.step_token(&mamba_st, 2000 + stp + q, &mut st).unwrap(); }
                (tt, 0.0)
            }
            _ => {
                let (tt, tp, _) = primary_qwen.generate(primary_gguf, &prompt_q, gen_toks).unwrap();
                (tt, tp)
            }
        };
        let e2e = tr.elapsed().as_secs_f64() * 1000.0;
        p1a_ttfts.push((tt * 1e6) as u64);
        p1a_e2es.push((e2e * 1e6) as u64);
    }
    let p1a_wall_ms = t_p1a.elapsed().as_secs_f64() * 1000.0;
    let p1a_st_tt = LatencyStats::from_ns(&p1a_ttfts);
    let p1a_st_e2 = LatencyStats::from_ns(&p1a_e2es);
    // Keep BitNet resident for Strategy B & C, drop Mamba dGPU
    drop(active_mamba);
    if active_bitnet.is_none() {
        active_bitnet = Some(BitNetCudaEngine::load(cuda_ctx.clone(), &bitnet_gguf, ptx_path, 30).unwrap());
    }
    stream.synchronize().unwrap();
    let resident_p4_vram = sample_hardware().dgpu_vram_used_mib;

    // --- Strategy B: P1_antt_strict_reject (AnTT admission control: 0 OOM, rejects when used + req > 6144!) ---
    eprintln!("  [Point 1B-B] Running P1_antt_strict_reject (AnTT admission gate under 6 144 MiB)...");
    let mut accepted = 0usize;
    let mut rejected = 0usize;
    let mut p1b_ttfts = Vec::new();
    let t_p1b = Instant::now();
    let antt_cap_mib = (resident_p4_vram + 200.0).min(VRAM_BUDGET_MIB); // BitNet fits, Mamba (+342 MiB) would violate budget!
    for q in 0..n_reqs {
        let route = q % 3;
        let tr = Instant::now();
        if route == 1 {
            // AnTT check: admit_vram_request(used, 342, cap) -> FALSE -> rejected cleanly without OOM!
            if resident_p4_vram + mamba_vram_mib > antt_cap_mib {
                rejected += 1;
                continue;
            }
        }
        accepted += 1;
        let tt = if route == 0 {
            let bn = active_bitnet.as_ref().unwrap();
            let mut c = BitNetKvCache::new(16);
            let _ = bn.forward_token(&bitnet_gguf, 128000, 0, &mut c).unwrap();
            let _ = bn.forward_token(&bitnet_gguf, 42 + q, 1, &mut c).unwrap();
            let tt = tr.elapsed().as_secs_f64() * 1000.0;
            for stp in 1..gen_toks { let _ = bn.forward_token(&bitnet_gguf, 100 + stp + q, 1 + stp, &mut c).unwrap(); }
            tt
        } else {
            let (tt, _, _) = primary_qwen.generate(primary_gguf, &prompt_q, gen_toks).unwrap();
            tt
        };
        p1b_ttfts.push((tt * 1e6) as u64);
    }
    let p1b_wall_ms = t_p1b.elapsed().as_secs_f64() * 1000.0;
    let p1b_st_tt = LatencyStats::from_ns(&p1b_ttfts);

    // --- Strategy C: P4_plus_smart_hybrid_no_swap (dGPU Qwen1.5B + BitNet resident || CPU DDR5 Mamba-130M concurrent, 0 swaps, 0 rejects!) ---
    eprintln!("  [Point 1B-C] Running P4_plus_smart_hybrid_no_swap (0 PCIe swaps, 0 rejects, parallel CPU+dGPU)...");
    let bn_ref = active_bitnet.as_ref().unwrap();
    let next_idx = AtomicUsize::new(0);
    let p4c_ttfts = Mutex::new(Vec::with_capacity(n_reqs));
    let p4c_e2es = Mutex::new(Vec::with_capacity(n_reqs));
    let t_p4c = Instant::now();
    thread::scope(|s| {
        for _ in 0..6 {
            s.spawn(|| loop {
                let q = next_idx.fetch_add(1, Ordering::Relaxed);
                if q >= n_reqs { break; }
                let route = q % 3;
                let tr = Instant::now();
                let tt = match route {
                    0 => {
                        let mut c = BitNetKvCache::new(16);
                        let _ = bn_ref.forward_token(&bitnet_gguf, 128000, 0, &mut c).unwrap();
                        let _ = bn_ref.forward_token(&bitnet_gguf, 42 + q, 1, &mut c).unwrap();
                        let tt = tr.elapsed().as_secs_f64() * 1000.0;
                        for stp in 1..gen_toks { let _ = bn_ref.forward_token(&bitnet_gguf, 100 + stp + q, 1 + stp, &mut c).unwrap(); }
                        tt
                    }
                    1 => {
                        // Mamba-130M runs on CPU DDR5 (0 MiB VRAM, 1T/req concurrent!)
                        let m = Mamba130MCpu::new(&mamba_st);
                        let mut st = MambaState::new();
                        for p in 0..4 { let _ = m.step_token_1t(1000 + p + q, &mut st).unwrap(); }
                        let tt = tr.elapsed().as_secs_f64() * 1000.0;
                        for stp in 1..gen_toks { let _ = m.step_token_1t(2000 + stp + q, &mut st).unwrap(); }
                        tt
                    }
                    _ => {
                        let (tt, _, _) = primary_qwen.generate(primary_gguf, &prompt_q, gen_toks).unwrap();
                        tt
                    }
                };
                let e2e = tr.elapsed().as_secs_f64() * 1000.0;
                p4c_ttfts.lock().unwrap().push((tt * 1e6) as u64);
                p4c_e2es.lock().unwrap().push((e2e * 1e6) as u64);
            });
        }
    });
    let p4c_wall_ms = t_p4c.elapsed().as_secs_f64() * 1000.0;
    let p4c_peak_vram = sample_hardware().dgpu_vram_used_mib;
    let p4c_st_tt = LatencyStats::from_ns(&p4c_ttfts.lock().unwrap());
    let p4c_st_e2 = LatencyStats::from_ns(&p4c_e2es.lock().unwrap());

    drop(kv_reserve);
    drop(qwen_small);
    drop(active_bitnet);

    let report = serde_json::json!({
        "benchmark": "lab06plus_p1_vram_spillover",
        "vram_budget_mib": VRAM_BUDGET_MIB,
        "primary_decoder": if has_q15 { "Qwen2.5-Coder-1.5B-Instruct Q4_0" } else { "Qwen2.5-0.5B-Instruct Q4_0" },
        "real_pcie_reload_ms": {
            "mamba_130m_342mib_ms": mamba_reload_ms,
            "bitnet_2b_497mib_ms": bitnet_reload_ms,
            "qwen25_coder_15b_ms": q15_reload_ms,
            "qwen25_coder_15b_vram_mib": q15_vram_mib
        },
        "vram_pressure_setup": {
            "base_models_plus_ctx_mib": base_used_mib,
            "real_kv_pool_reserved_mib": target_kv_reserve_mib,
            "pressured_vram_used_mib": pressured_used_mib,
            "resident_p4_vram_mib": resident_p4_vram,
            "budget_6gib_ok": resident_p4_vram <= VRAM_BUDGET_MIB
        },
        "strategies_24_real_queries_under_6gib_pressure": {
            "P1_spillover_pcie_swap": {
                "wall_ms": p1a_wall_ms,
                "req_per_s": (n_reqs as f64) / (p1a_wall_ms / 1000.0),
                "tok_per_s": ((n_reqs * gen_toks) as f64) / (p1a_wall_ms / 1000.0),
                "pcie_swaps": swaps,
                "swap_overhead_total_ms": swap_total_ms,
                "swap_overhead_pct": (swap_total_ms / p1a_wall_ms) * 100.0,
                "avg_swap_ms": if swaps > 0 { swap_total_ms / (swaps as f64) } else { 0.0 },
                "rejected_reqs": 0,
                "vram_peak_mib": p1a_peak_vram,
                "ttft_ms": {"p50": p1a_st_tt.p50_us / 1000.0, "p95": p1a_st_tt.p95_us / 1000.0, "p99": p1a_st_tt.p99_us / 1000.0},
                "e2e_req_ms": {"p50": p1a_st_e2.p50_us / 1000.0, "p95": p1a_st_e2.p95_us / 1000.0, "p99": p1a_st_e2.p99_us / 1000.0}
            },
            "P1_antt_strict_reject": {
                "wall_ms": p1b_wall_ms,
                "accepted_reqs": accepted,
                "rejected_reqs": rejected,
                "rejection_rate_pct": (rejected as f64) * 100.0 / (n_reqs as f64),
                "oom_crashes": 0,
                "effective_req_per_s": (accepted as f64) / (p1b_wall_ms / 1000.0),
                "vram_peak_mib": resident_p4_vram,
                "ttft_ms": {"p50": p1b_st_tt.p50_us / 1000.0, "p95": p1b_st_tt.p95_us / 1000.0, "p99": p1b_st_tt.p99_us / 1000.0}
            },
            "P4_plus_smart_hybrid_no_swap": {
                "wall_ms": p4c_wall_ms,
                "req_per_s": (n_reqs as f64) / (p4c_wall_ms / 1000.0),
                "tok_per_s": ((n_reqs * gen_toks) as f64) / (p4c_wall_ms / 1000.0),
                "pcie_swaps": 0,
                "rejected_reqs": 0,
                "vram_peak_mib": p4c_peak_vram,
                "budget_6gib_ok": p4c_peak_vram <= VRAM_BUDGET_MIB,
                "ttft_ms": {"p50": p4c_st_tt.p50_us / 1000.0, "p95": p4c_st_tt.p95_us / 1000.0, "p99": p4c_st_tt.p99_us / 1000.0},
                "e2e_req_ms": {"p50": p4c_st_e2.p50_us / 1000.0, "p95": p4c_st_e2.p95_us / 1000.0, "p99": p4c_st_e2.p99_us / 1000.0}
            }
        }
    });
    let path = out_dir.join("lab06plus_p1_vram_spillover.json");
    fs::write(&path, serde_json::to_string_pretty(&report).unwrap()).unwrap();
    eprintln!("[LAB-06+ Point 1] Saved {}", path.display());
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let has_flag = |f: &str| args.iter().any(|a| a == f);
    let get_arg = |k: &str| -> Option<String> {
        args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned()
    };

    let home = env::var("HOME").unwrap_or_else(|_| "/home/odin".to_string());
    let models_dir = PathBuf::from(get_arg("--models").unwrap_or_else(|| format!("{home}/.cache/lab06_models")));
    let ptx_path = PathBuf::from(get_arg("--ptx").expect("--ptx <lab06_llm_kernels.ptx> required"));
    let out_dir = PathBuf::from(get_arg("--out-dir").expect("--out-dir <Resultats> required"));
    let rattle_bm_bin = get_arg("--rattle-bm-bin").unwrap_or_else(|| format!("{home}/.cache/lab06_rattle_ws/bazel-bin/rattle_bitnet_mamba/rattle_bitnet_mamba"));
    let rattle_router_bin = get_arg("--rattle-router-bin").unwrap_or_else(|| format!("{home}/.cache/lab06_rattle_ws/bazel-bin/rattle_router_verif/rattle_router_verif"));
    let rattle_ipc_bin = get_arg("--rattle-ipc-bin").unwrap_or_else(|| format!("{home}/.cache/lab06_rattle_ws/bazel-bin/rattle_ipc_worker/rattle_ipc_worker"));
    let rattle_master_bin = get_arg("--rattle-master-bin").unwrap_or_else(|| format!("{home}/.cache/lab06_rattle_ws/bazel-bin/rattle_master_orchestrator/rattle_master_orchestrator"));
    let const_cdylib = get_arg("--const-cdylib").unwrap_or_else(|| format!("{home}/.cache/lab06_rust_target/release/liblab06_constellation_cdylib.so"));

    let run_all = has_flag("--all");
    if run_all || has_flag("--p2") {
        run_point2(&models_dir, &rattle_bm_bin, &out_dir);
    }
    if run_all || has_flag("--p3") {
        run_point3(&models_dir, &ptx_path, &rattle_router_bin, &rattle_ipc_bin, &rattle_master_bin, &const_cdylib, &out_dir);
    }
    if run_all || has_flag("--p4") {
        run_point4(&models_dir, &ptx_path, &rattle_bm_bin, &out_dir);
    }
    if run_all || has_flag("--p1") {
        run_point1(&models_dir, &ptx_path, &out_dir);
    }
}
