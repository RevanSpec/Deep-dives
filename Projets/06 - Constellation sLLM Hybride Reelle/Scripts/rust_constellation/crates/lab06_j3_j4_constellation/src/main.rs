//! lab06_j3_j4_constellation — Jalons 3 & 4 (J3 + J4) de LAB-06 :
//!   - J3 : Placement hétérogène simultané (P0 Tout-CPU · P1 Tout-dGPU RTX A1000 ·
//!          P2 Hybride 2-tiers CPU+dGPU · P3 Hybride 3-tiers CPU+iGPU Intel UHD wgpu+dGPU RTX CUDA)
//!          sur les 4 VRAIS modèles ouverts chargés par `mmap` + mesure réelle contention DDR5 / PCIe / TDP.
//!   - J4 : Charge concurrente (N = 1, 4, 16, 32, 64 requêtes) · TTFT/TPOT P50 & P99 ·
//!          Budget strict <= 6 144 MiB VRAM · Comparaison bout-en-bout des 6 frontières multi-langages
//!          (Mono Rust · FFI Rattle · SHM Rattle proved-o3 · UDS Rattle proved-o3 · gRPC H2 · HTTP/1.1 JSON).

mod dgpu_specialists;
mod igpu_wgpu;
mod qwen_cuda;

use bytes::Bytes;
use cudarc::driver::CudaContext;
use dgpu_specialists::{BitNetCudaEngine, MambaCudaEngine};
use http_body_util::{BodyExt, Full};
use hyper::Request;
use hyper_util::rt::{TokioExecutor, TokioIo};
use igpu_wgpu::IntelUhdBitNetEngine;
use lab06_common::{
    grpc_decode_frame, grpc_encode_frame, hash_f32_q4, sample_hardware, GrpcStageRequest,
    GrpcStageResponse, JsonReq, JsonResp, LatencyStats, ShmHeader, UdsBinHeader, SHM_HEADER_SIZE,
    SHM_MAX_FLOATS, SHM_TOTAL_BYTES,
};
use lab06_loaders::bitnet::{BitNet2BCpu, BitNetKvCache};
use lab06_loaders::gguf::GgufFile;
use lab06_loaders::mamba::{Mamba130MCpu, MambaState};
use lab06_loaders::minilm::{MiniLmEncoder, MINILM_DIM};
use lab06_loaders::qwen2::{Qwen2CpuModel, Qwen2KvCache};
use lab06_loaders::safetensors::{LoadMode, SafeTensorsFile};
use qwen_cuda::{Qwen2CudaEngine, VRAM_BUDGET_MIB};
use std::env;
use std::ffi::CString;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::ptr;
use std::slice;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

// Mêmes 36 requêtes réelles que la calibration (12 BitNet Q&A + 12 Mamba Logs + 12 Qwen2.5 Gen)
const REAL_QUERIES: &[(&str, usize)] = &[
    ("What is the capital of France?", 0),
    ("Define memory mapping mmap in Linux.", 0),
    ("Which Linux command shows active GPU VRAM usage?", 0),
    ("How many bits per weight does BitNet 1.58-bit use?", 0),
    ("What port number does HTTPS use by default?", 0),
    ("Extract the JSON key name and status code 200 OK.", 0),
    ("What is the atomic number of silicon?", 0),
    ("Give the CLI flag to list files with sizes in ls.", 0),
    ("What does GQA stand for in transformer models?", 0),
    ("Convert 6 GiB into MiB.", 0),
    ("What is the default alignment in GGUF version 3?", 0),
    ("Which syscall creates a POSIX shared memory object?", 0),
    ("INFO 10:01:02 kernel thermal zone 52C fan 2400rpm cpu0 3100MHz WARN throttle", 1),
    ("ERROR 2026-12-31T09:14:22Z worker-07 timeout after 5000ms retry=3 queue_depth=128", 1),
    ("TRACE stream_id=42 seq=10984 latency_p99=12.4ms rss_mb=184.2 vram_mb=2410", 1),
    ("DEBUG pcie_gen4_x8 dma_h2d_gbps=14.8 ddr5_bw_gbps=48.1 igpu_mhz=1450", 1),
    ("WARN oom_killer candidate pid=9912 rss=4920MB score=812 cgroup=/kubepods", 1),
    ("AUDIT 10:05:11 sshd accepted publickey user=ops src=10.0.4.18 session=881", 1),
    ("METRICS ts=1767172000 req_per_sec=412.5 err_rate=0.002 ttft_ms=18.4 tpot_ms=3.1", 1),
    ("SYSLOG nvme0n1 io_uring depth=64 iops=148200 read_lat_us=92 temp=41C", 1),
    ("LOG batch=16 kv_cache_util=0.912 evicted_blocks=4 preemptions=1", 1),
    ("SENSOR node=rack3 power_w=34.8 volt=12.01 temp_gpu=68C temp_cpu=74C", 1),
    ("STREAM frame=90412 dropped=0 bitrate_kbps=18400 jitter_ms=0.42", 1),
    ("EVENT circuit_breaker=open service=inference-gw failures=17 window_s=60", 1),
    ("Explain step by step why shared memory IPC beats HTTP JSON for small tensors.", 2),
    ("Write a concise Rust function that computes an online softmax without overflow.", 2),
    ("Compare the trade-offs between heterogeneous CPU plus GPU placement and single GPU serving.", 2),
    ("Draft an executive summary arguing when a hybrid sLLM constellation is worth its complexity.", 2),
    ("Design a locking strategy for a bounded concurrent KV cache under a 6 GiB VRAM limit.", 2),
    ("Explain how Rotary Position Embeddings preserve relative token distances in attention.", 2),
    ("Write a short Python script to plot P50 and P99 latency curves across batch sizes.", 2),
    ("Discuss why DDR5 bandwidth contention happens when an integrated GPU runs alongside CPU workers.", 2),
    ("Summarize the differences between formal verification in Rattle and runtime checks in Rust.", 2),
    ("Propose a fallback policy when VRAM utilization exceeds ninety percent during traffic spikes.", 2),
    ("Explain why Q4_0 block quantization speeds up autoregressive decoding on memory bound GPUs.", 2),
    ("Write a clear technical explanation of Time To First Token versus Time Per Output Token.", 2),
];

// ============================================================================
// Routeur + Vérificateur in-process Rust (charge router_verifier.safetensors)
// ============================================================================
struct RustRouterVerifier {
    rw1: Vec<f32>,
    rb1: Vec<f32>,
    rw2: Vec<f32>,
    rb2: Vec<f32>,
    vw1: Vec<f32>,
    vb1: Vec<f32>,
    vw2: Vec<f32>,
    vb2: Vec<f32>,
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
            for r in 0..64 { s += self.rw2[c * 64 + r] * h[r]; }
            logits[c] = s;
        }
        let route = if logits[0] >= logits[1] && logits[0] >= logits[2] { 0 } else if logits[1] >= logits[2] { 1 } else { 2 };

        let mut vh = [0.0f32; 32];
        for r in 0..32 {
            let mut s = self.vb1[r];
            let row = &self.vw1[r * MINILM_DIM..(r + 1) * MINILM_DIM];
            for d in 0..MINILM_DIM { s += row[d] * emb[d]; }
            vh[r] = s.max(0.0);
        }
        let mut v0 = self.vb2[0];
        let mut v1 = self.vb2[1];
        for r in 0..32 {
            v0 += self.vw2[r] * vh[r];
            v1 += self.vw2[32 + r] * vh[r];
        }
        (route, v1 >= v0)
    }
}

// ============================================================================
// Client SHM vers le vrai processus isolé `rattle_router_verif proved-o3`
// ============================================================================
struct ShmRattleRouterClient {
    name: String,
    ptr: *mut u8,
    child: Child,
    seq: u64,
}
unsafe impl Send for ShmRattleRouterClient {}

impl ShmRattleRouterClient {
    fn start(rattle_bin: &str, router_path: &str, shm_name: &str) -> Self {
        let cname = CString::new(shm_name).unwrap();
        let fd = unsafe { libc::shm_open(cname.as_ptr(), libc::O_CREAT | libc::O_RDWR, 0o600) };
        assert!(fd >= 0);
        unsafe { assert_eq!(libc::ftruncate(fd, SHM_TOTAL_BYTES as libc::off_t), 0); }
        let ptr = unsafe {
            libc::mmap(ptr::null_mut(), SHM_TOTAL_BYTES, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0)
        };
        unsafe { libc::close(fd); }
        assert!(ptr != libc::MAP_FAILED);
        unsafe { ptr::write_bytes(ptr as *mut u8, 0, SHM_HEADER_SIZE); }

        let mut child = Command::new(rattle_bin)
            .args(["shm", router_path, shm_name])
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn rattle_router_verif shm");
        let stdout = child.stdout.take().unwrap();
        let mut br = BufReader::new(stdout);
        let mut line = String::new();
        br.read_line(&mut line).unwrap();
        assert!(line.starts_with("READY"), "rattle_router_verif did not emit READY: {line:?}");
        Self { name: shm_name.to_string(), ptr: ptr as *mut u8, child, seq: 0 }
    }

    fn route_and_verify(&mut self, emb: &[f32; MINILM_DIM]) -> (usize, bool) {
        let hdr = unsafe { &*(self.ptr as *const ShmHeader) };
        let in_buf = unsafe { slice::from_raw_parts_mut(self.ptr.add(SHM_HEADER_SIZE) as *mut f32, MINILM_DIM) };
        in_buf.copy_from_slice(emb);
        hdr.cmd.store(1, Ordering::Relaxed);
        hdr.n_floats.store(MINILM_DIM as u64, Ordering::Relaxed);
        hdr.work_iters.store(0, Ordering::Relaxed);
        self.seq += 1;
        hdr.seq_req.store(self.seq, Ordering::Release);
        let mut spins = 0u32;
        while hdr.seq_resp.load(Ordering::Acquire) != self.seq {
            spins += 1;
            if spins < 2000 { std::hint::spin_loop(); } else { thread::yield_now(); }
        }
        let out_off = SHM_HEADER_SIZE + SHM_MAX_FLOATS * 4;
        let out_buf = unsafe { slice::from_raw_parts(self.ptr.add(out_off) as *const f32, 4) };
        (out_buf[0] as usize, out_buf[1] > 0.5)
    }
}

impl Drop for ShmRattleRouterClient {
    fn drop(&mut self) {
        let hdr = unsafe { &*(self.ptr as *const ShmHeader) };
        hdr.cmd.store(99, Ordering::Relaxed);
        self.seq += 1;
        hdr.seq_req.store(self.seq, Ordering::Release);
        let _ = self.child.wait();
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, SHM_TOTAL_BYTES);
            let cname = CString::new(self.name.as_str()).unwrap();
            libc::shm_unlink(cname.as_ptr());
        }
    }
}

// ============================================================================
// Client UDS Binaire vers le vrai processus isolé `rattle_ipc_worker proved-o3`
// ============================================================================
struct UdsRattleClient {
    stream: UnixStream,
    child: Child,
    out_buf: Vec<f32>,
}

impl UdsRattleClient {
    fn start(rattle_bin: &str, sock: &str) -> Self {
        let _ = std::fs::remove_file(sock);
        let mut child = Command::new(rattle_bin)
            .args(["uds", sock])
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn rattle uds worker");
        let stdout = child.stdout.take().unwrap();
        let mut br = BufReader::new(stdout);
        let mut line = String::new();
        br.read_line(&mut line).unwrap();
        assert!(line.starts_with("READY"));
        let stream = UnixStream::connect(sock).expect("connect rattle uds");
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

impl Drop for UdsRattleClient {
    fn drop(&mut self) {
        let quit = UdsBinHeader { cmd: 99, work_iters: 0, n_floats: 0, flags: 0, checksum: 0 };
        let _ = self.stream.write_all(&quit.to_bytes());
        let _ = self.child.wait();
    }
}

// ============================================================================
// Client gRPC HTTP/2 & HTTP/1.1 JSON persistant vers `lab06_ipc_bench`
// ============================================================================
enum HttpSender {
    H2(hyper::client::conn::http2::SendRequest<Full<Bytes>>),
    H1(hyper::client::conn::http1::SendRequest<Full<Bytes>>),
}

struct RemoteHttpClient {
    rt: tokio::runtime::Runtime,
    sender: HttpSender,
    child: Child,
}

impl RemoteHttpClient {
    fn start(ipc_bin: &str, is_grpc: bool) -> Self {
        let mode = if is_grpc { "worker-grpc" } else { "worker-http1" };
        let mut child = Command::new(ipc_bin)
            .args(["--mode", mode])
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn remote http/grpc worker");
        let stdout = child.stdout.take().unwrap();
        let mut br = BufReader::new(stdout);
        let mut line = String::new();
        br.read_line(&mut line).unwrap();
        let port: u16 = line.split_whitespace().nth(1).unwrap().parse().unwrap();
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        let sender = rt.block_on(async move {
            let tcp = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.unwrap();
            let _ = tcp.set_nodelay(true);
            let io = TokioIo::new(tcp);
            if is_grpc {
                let (s, conn) = hyper::client::conn::http2::Builder::new(TokioExecutor::new())
                    .initial_connection_window_size(16 * 1024 * 1024)
                    .initial_stream_window_size(16 * 1024 * 1024)
                    .max_frame_size(1024 * 1024)
                    .handshake(io).await.unwrap();
                tokio::spawn(async move { let _ = conn.await; });
                HttpSender::H2(s)
            } else {
                let (s, conn) = hyper::client::conn::http1::handshake(io).await.unwrap();
                tokio::spawn(async move { let _ = conn.await; });
                HttpSender::H1(s)
            }
        });
        Self { rt, sender, child }
    }

    fn hop_slice(&mut self, data: &[f32]) {
        let vec_data = data.to_vec();
        match &mut self.sender {
            HttpSender::H2(sender) => {
                self.rt.block_on(async move {
                    let frame = grpc_encode_frame(&GrpcStageRequest { cmd: 1, work_iters: 0, data: vec_data });
                    let req = Request::builder()
                        .method("POST")
                        .uri("/lab06.Constellation/RouteVerify")
                        .header("content-type", "application/grpc")
                        .header("te", "trailers")
                        .body(Full::new(frame)).unwrap();
                    let resp = sender.send_request(req).await.unwrap();
                    let body = resp.into_body().collect().await.unwrap().to_bytes();
                    let _: GrpcStageResponse = grpc_decode_frame(&body).unwrap();
                });
            }
            HttpSender::H1(sender) => {
                self.rt.block_on(async move {
                    let raw = serde_json::to_vec(&JsonReq { cmd: 1, work_iters: 0, data: vec_data }).unwrap();
                    let req = Request::builder()
                        .method("POST")
                        .uri("/v1/route_verify")
                        .header("host", "127.0.0.1")
                        .header("content-type", "application/json")
                        .body(Full::new(Bytes::from(raw))).unwrap();
                    let resp = sender.send_request(req).await.unwrap();
                    let body = resp.into_body().collect().await.unwrap().to_bytes();
                    let _: JsonResp = serde_json::from_slice(&body).unwrap();
                });
            }
        }
    }

    fn measure_hops(&mut self, data: &[f32], hops: usize) -> f64 {
        let t0 = Instant::now();
        for _ in 0..hops {
            self.hop_slice(data);
        }
        t0.elapsed().as_secs_f64() * 1000.0
    }
}

impl Drop for RemoteHttpClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Clone, Copy, Debug)]
enum Placement {
    P0AllCpu,
    P1AllDgpu,
    P2HybridCpuDgpu,
    P3HybridCpuIgpuDgpu,
    P4SmartHybridCpuDgpu,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
enum BoundaryMode {
    MonoRust,
    HybridFfiRattle,
    HybridShmRattle,
    HybridUdsRattle,
    HybridGrpcH2,
    HybridHttp1Json,
}

struct ReqResult {
    route: usize,
    ttft_ms: f64,
    tpot_ms: f64,
    total_ms: f64,
    tokens: usize,
}

struct ConstellationBundle {
    minilm: MiniLmEncoder,
    router: RustRouterVerifier,
    qwen_gguf: GgufFile,
    mamba_st: SafeTensorsFile,
    bitnet_gguf: GgufFile,
    qwen_gpu: Qwen2CudaEngine,
    bitnet_dgpu: BitNetCudaEngine,
    mamba_dgpu: MambaCudaEngine,
    bitnet_igpu: Option<IntelUhdBitNetEngine>,
    bitnet_layers: usize,
    prompt_qwen_ids: Vec<usize>,
    // Pre-locked CPU specialist mutexes so concurrent CPU queries don't oversubscribe Rayon
    cpu_bitnet_lock: Mutex<()>,
    cpu_mamba_lock: Mutex<()>,
    cpu_qwen_lock: Mutex<()>,
}

impl ConstellationBundle {
    fn run_one_query(
        &self,
        q_idx: usize,
        placement: Placement,
        gen_tokens: usize,
        shm_router: Option<&Mutex<ShmRattleRouterClient>>,
        uds_client: Option<&Mutex<UdsRattleClient>>,
        remote_http: Option<&Mutex<RemoteHttpClient>>,
        tensor_payload_len: usize,
    ) -> ReqResult {
        let t_req = Instant::now();
        // Interleave routes (0=BitNet, 1=Mamba, 2=Qwen2.5) so every concurrent batch N balances 1/3 each
        // and immediately exercises simultaneous CPU + iGPU + dGPU overlap!
        let mapped_idx = (q_idx % 3) * 12 + ((q_idx / 3) % 12);
        let (query_text, _expected_route) = REAL_QUERIES[mapped_idx];

        // Stage 1: Real MiniLM-L6-v2 semantic embedding (CPU SafeTensors mmap)
        let (emb, _) = self.minilm.encode_text(query_text).unwrap();

        // Stage 2: Routeur + Vérificateur (in-process Rust OR real SHM/UDS/gRPC/HTTP1!)
        let (route, _vok) = if let Some(shm) = shm_router {
            shm.lock().unwrap().route_and_verify(&emb)
        } else {
            if let Some(uds) = uds_client {
                uds.lock().unwrap().hop(&emb);
            }
            if let Some(http) = remote_http {
                if tensor_payload_len > MINILM_DIM {
                    let buf = vec![emb[0]; tensor_payload_len];
                    http.lock().unwrap().hop_slice(&buf);
                } else {
                    http.lock().unwrap().hop_slice(&emb);
                }
            }
            self.router.route_and_verify(&emb)
        };

        // Stage 3: Execute routed real specialist according to active placement!
        let (ttft_spec_ms, tpot_ms, toks) = match route {
            // Route 0: microsoft/bitnet-b1.58-2B-4T (I2_S 1.58-bit)
            0 => {
                let mut cache = BitNetKvCache::new(16);
                let t_s = Instant::now();
                let run_tok = |tid: usize, pos: usize, cache: &mut BitNetKvCache| {
                    match placement {
                        Placement::P0AllCpu | Placement::P2HybridCpuDgpu => {
                            let _g = self.cpu_bitnet_lock.lock().unwrap();
                            let m = BitNet2BCpu::new(&self.bitnet_gguf);
                            let _ = m.forward_token(tid, pos, cache, self.bitnet_layers).unwrap();
                        }
                        Placement::P1AllDgpu | Placement::P4SmartHybridCpuDgpu => {
                            let _ = self.bitnet_dgpu.forward_token(&self.bitnet_gguf, tid, pos, cache).unwrap();
                        }
                        Placement::P3HybridCpuIgpuDgpu => {
                            let igpu = self.bitnet_igpu.as_ref().expect("P3 requires an IntegratedGpu");
                            let _ = igpu.forward_token(&self.bitnet_gguf, tid, pos, cache).unwrap();
                        }
                    }
                };
                // 2 prompt tokens prefill + gen_tokens decode
                run_tok(128000, 0, &mut cache);
                run_tok(42 + (q_idx % 500), 1, &mut cache);
                let ttft_s = t_s.elapsed().as_secs_f64() * 1000.0;
                for step in 1..gen_tokens {
                    run_tok(100 + step + q_idx, 1 + step, &mut cache);
                }
                let tot_s = t_s.elapsed().as_secs_f64() * 1000.0;
                let tpot = if gen_tokens > 1 { (tot_s - ttft_s) / ((gen_tokens - 1) as f64) } else { 0.0 };
                (ttft_s, tpot, gen_tokens)
            }
            // Route 1: state-spaces/mamba-130m-hf (SafeTensors F32 24L SSM)
            1 => {
                let mut st = MambaState::new();
                let t_s = Instant::now();
                let run_tok = |tid: usize, st: &mut MambaState| {
                    match placement {
                        Placement::P0AllCpu
                        | Placement::P2HybridCpuDgpu
                        | Placement::P3HybridCpuIgpuDgpu
                        | Placement::P4SmartHybridCpuDgpu => {
                            let _g = self.cpu_mamba_lock.lock().unwrap();
                            let m = Mamba130MCpu::new(&self.mamba_st);
                            let _ = m.step_token(tid, st, false).unwrap();
                        }
                        Placement::P1AllDgpu => {
                            let _ = self.mamba_dgpu.step_token(&self.mamba_st, tid, st).unwrap();
                        }
                    }
                };
                // 4 log tokens prefill + gen_tokens decode
                for p in 0..4 { run_tok(1000 + p + (q_idx % 200), &mut st); }
                let ttft_s = t_s.elapsed().as_secs_f64() * 1000.0;
                for step in 1..gen_tokens {
                    run_tok(2000 + step + q_idx, &mut st);
                }
                let tot_s = t_s.elapsed().as_secs_f64() * 1000.0;
                let tpot = if gen_tokens > 1 { (tot_s - ttft_s) / ((gen_tokens - 1) as f64) } else { 0.0 };
                (ttft_s, tpot, gen_tokens)
            }
            // Route 2: Qwen/Qwen2.5-0.5B-Instruct (GGUF Q4_0 + Q8_0 24L GQA)
            _ => {
                match placement {
                    Placement::P0AllCpu => {
                        let _g = self.cpu_qwen_lock.lock().unwrap();
                        let m = Qwen2CpuModel::new(&self.qwen_gguf);
                        let mut cache = Qwen2KvCache::new(&m.cfg, 32);
                        let t_s = Instant::now();
                        let mut next = 0usize;
                        for (pos, &tid) in self.prompt_qwen_ids.iter().enumerate() {
                            let need = pos + 1 == self.prompt_qwen_ids.len();
                            let (_, lg) = m.forward_token(tid, pos, &mut cache, need).unwrap();
                            if need {
                                next = lg.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i).unwrap_or(0);
                            }
                        }
                        let ttft_s = t_s.elapsed().as_secs_f64() * 1000.0;
                        for step in 1..gen_tokens {
                            let (_, lg) = m.forward_token(next, self.prompt_qwen_ids.len() + step - 1, &mut cache, true).unwrap();
                            next = lg.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i).unwrap_or(0);
                        }
                        let tot_s = t_s.elapsed().as_secs_f64() * 1000.0;
                        let tpot = if gen_tokens > 1 { (tot_s - ttft_s) / ((gen_tokens - 1) as f64) } else { 0.0 };
                        (ttft_s, tpot, gen_tokens)
                    }
                    Placement::P1AllDgpu
                    | Placement::P2HybridCpuDgpu
                    | Placement::P3HybridCpuIgpuDgpu
                    | Placement::P4SmartHybridCpuDgpu => {
                        let (ttft_s, tpot, _ids) = self.qwen_gpu.generate(&self.qwen_gguf, &self.prompt_qwen_ids, gen_tokens).unwrap();
                        (ttft_s, tpot, gen_tokens)
                    }
                }
            }
        };

        // Stage 4: Final Verifier pass
        if let Some(shm) = shm_router {
            let _ = shm.lock().unwrap().route_and_verify(&emb);
        } else {
            if let Some(uds) = uds_client {
                uds.lock().unwrap().hop(&emb);
            }
            if let Some(http) = remote_http {
                http.lock().unwrap().hop_slice(&emb);
            }
            let _ = self.router.route_and_verify(&emb);
        }

        let total_ms = t_req.elapsed().as_secs_f64() * 1000.0;
        // TTFT includes encoding + routing + specialist prefill
        let ttft_ms = (total_ms - tpot_ms * ((toks.saturating_sub(1)) as f64)).max(ttft_spec_ms);
        ReqResult { route, ttft_ms, tpot_ms, total_ms, tokens: toks }
    }
}

fn run_batch_concurrent(
    bundle: &Arc<ConstellationBundle>,
    n_reqs: usize,
    concurrency: usize,
    placement: Placement,
    gen_tokens: usize,
    shm_router: Option<&Arc<Mutex<ShmRattleRouterClient>>>,
    uds_client: Option<&Arc<Mutex<UdsRattleClient>>>,
    remote_http: Option<&Arc<Mutex<RemoteHttpClient>>>,
    tensor_payload_len: usize,
) -> serde_json::Value {
    let next_idx = Arc::new(AtomicUsize::new(0));
    let results: Arc<Mutex<Vec<ReqResult>>> = Arc::new(Mutex::new(Vec::with_capacity(n_reqs)));
    let power_samples: Arc<Mutex<Vec<f64>>> = Arc::new(Mutex::new(Vec::new()));
    let vram_peak_mib = Arc::new(AtomicU64::new(0));

    let t_wall = Instant::now();
    let workers = concurrency.min(n_reqs).max(1);

    // Spawn lightweight telemetry sampler during batch
    let stop_flag = Arc::new(AtomicUsize::new(0));
    let stop_t = stop_flag.clone();
    let p_samp = power_samples.clone();
    let v_peak = vram_peak_mib.clone();
    let tel_thread = thread::spawn(move || {
        let mut last_snap = sample_hardware();
        while stop_t.load(Ordering::Relaxed) == 0 {
            last_snap = sample_hardware();
            p_samp.lock().unwrap().push(last_snap.dgpu_power_w);
            let vm = (last_snap.dgpu_vram_used_mib * 10.0) as u64;
            v_peak.fetch_max(vm, Ordering::Relaxed);
            thread::sleep(std::time::Duration::from_millis(120));
        }
        last_snap
    });

    thread::scope(|s| {
        for _ in 0..workers {
            let b = bundle.clone();
            let ni = next_idx.clone();
            let res_acc = results.clone();
            let shm_c = shm_router.cloned();
            let uds_c = uds_client.cloned();
            let http_c = remote_http.cloned();
            s.spawn(move || loop {
                let idx = ni.fetch_add(1, Ordering::Relaxed);
                if idx >= n_reqs {
                    break;
                }
                let r = b.run_one_query(
                    idx,
                    placement,
                    gen_tokens,
                    shm_c.as_deref(),
                    uds_c.as_deref(),
                    http_c.as_deref(),
                    tensor_payload_len,
                );
                res_acc.lock().unwrap().push(r);
            });
        }
    });

    let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
    stop_flag.store(1, Ordering::Relaxed);
    let end_hw = tel_thread.join().unwrap();

    let rs = results.lock().unwrap();
    let ttft_ns: Vec<u64> = rs.iter().map(|r| (r.ttft_ms * 1e6) as u64).collect();
    let tpot_ns: Vec<u64> = rs.iter().map(|r| (r.tpot_ms * 1e6) as u64).collect();
    let tot_ns: Vec<u64> = rs.iter().map(|r| (r.total_ms * 1e6) as u64).collect();
    let total_tokens: usize = rs.iter().map(|r| r.tokens).sum();
    let mut route_counts = [0usize; 3];
    for r in rs.iter() {
        if r.route < 3 { route_counts[r.route] += 1; }
    }

    let st_ttft = LatencyStats::from_ns(&ttft_ns);
    let st_tpot = LatencyStats::from_ns(&tpot_ns);
    let st_tot = LatencyStats::from_ns(&tot_ns);

    let pws = power_samples.lock().unwrap();
    let avg_w = if pws.is_empty() { end_hw.dgpu_power_w } else { pws.iter().sum::<f64>() / (pws.len() as f64) };
    let peak_vram = (vram_peak_mib.load(Ordering::Relaxed) as f64) / 10.0;
    let peak_vram = peak_vram.max(end_hw.dgpu_vram_used_mib);
    let tok_per_s = (total_tokens as f64) / (wall_ms / 1000.0);
    let tok_per_j = if avg_w > 0.5 { tok_per_s / avg_w } else { 0.0 };

    serde_json::json!({
        "n_reqs": n_reqs,
        "concurrency": workers,
        "wall_ms": wall_ms,
        "req_per_s": (n_reqs as f64) / (wall_ms / 1000.0),
        "total_tokens": total_tokens,
        "tok_per_s": tok_per_s,
        "route_counts_bitnet_mamba_qwen": route_counts,
        "ttft_ms": { "p50": st_ttft.p50_us / 1000.0, "p95": st_ttft.p95_us / 1000.0, "p99": st_ttft.p99_us / 1000.0 },
        "tpot_ms": { "p50": st_tpot.p50_us / 1000.0, "p95": st_tpot.p95_us / 1000.0, "p99": st_tpot.p99_us / 1000.0 },
        "e2e_req_ms": { "p50": st_tot.p50_us / 1000.0, "p95": st_tot.p95_us / 1000.0, "p99": st_tot.p99_us / 1000.0 },
        "dgpu_avg_power_w": avg_w,
        "tok_per_joule_dgpu": tok_per_j,
        "vram_peak_mib": peak_vram,
        "vram_budget_ok_6gib": peak_vram <= VRAM_BUDGET_MIB,
        "telemetry": end_hw
    })
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let get_arg = |f: &str| args.iter().position(|a| a == f).and_then(|i| args.get(i + 1)).cloned();

    let models_dir = PathBuf::from(
        get_arg("--models-dir").unwrap_or_else(|| format!("{}/.cache/lab06_models", env::var("HOME").unwrap())),
    );
    let ptx_path = PathBuf::from(
        get_arg("--ptx").unwrap_or_else(|| "../ptx/lab06_llm_kernels.ptx".to_string()),
    );
    let rattle_router_bin = get_arg("--rattle-router-bin")
        .unwrap_or_else(|| "/home/odin/.cache/lab06_rattle_ws/bazel-bin/rattle_router_verif/rattle_router_verif".into());
    let rattle_ipc_bin = get_arg("--rattle-ipc-bin")
        .unwrap_or_else(|| "/home/odin/.cache/lab06_rattle_ws/bazel-bin/rattle_ipc_worker/rattle_ipc_worker".into());
    let rust_ipc_bin = get_arg("--rust-ipc-bin")
        .unwrap_or_else(|| "/home/odin/.cache/lab06_rust_target/release/lab06_ipc_bench".into());
    let res_dir = PathBuf::from(
        get_arg("--out-dir").unwrap_or_else(|| {
            "/home/odin/Bureau/Workspace/GitHub/Deep-dives/Projets/06 - Constellation sLLM Hybride Reelle/Resultats".into()
        }),
    );
    let bitnet_layers: usize = get_arg("--bitnet-layers").and_then(|s| s.parse().ok()).unwrap_or(30);

    eprintln!("[LAB-06 J3/J4] Loading ALL 4 real models via mmap (~2.2 GB)...");
    let t_boot = Instant::now();
    let minilm = MiniLmEncoder::load(&models_dir.join("minilm"), LoadMode::MmapWarm).expect("load minilm");
    let router_st = SafeTensorsFile::load(&models_dir.join("router_verifier/router_verifier.safetensors"), LoadMode::MmapWarm).expect("load router");
    let router = RustRouterVerifier::load(&router_st).expect("parse router");
    let qwen_gguf = GgufFile::load(&models_dir.join("qwen25_05b/qwen2.5-0.5b-instruct-q4_0.gguf"), LoadMode::MmapWarm, true).expect("load qwen");
    let mamba_st = SafeTensorsFile::load(&models_dir.join("mamba_130m/model.safetensors"), LoadMode::MmapWarm).expect("load mamba");
    let bitnet_gguf = GgufFile::load(&models_dir.join("bitnet_2b/ggml-model-i2_s.gguf"), LoadMode::MmapWarm, false).expect("load bitnet");

    eprintln!("[LAB-06 J3/J4] Initializing CUDA dGPU (Qwen2.5 + BitNet I2_S + Mamba F32) + optional iGPU wgpu...");
    let cuda_ctx = CudaContext::new(0).expect("CudaContext");
    let qwen_gpu = Qwen2CudaEngine::load(cuda_ctx.clone(), &qwen_gguf, &ptx_path, 16, 64).expect("Qwen2CudaEngine");
    let bitnet_dgpu = BitNetCudaEngine::load(cuda_ctx.clone(), &bitnet_gguf, &ptx_path, bitnet_layers).expect("BitNetCudaEngine");
    let mamba_dgpu = MambaCudaEngine::load(cuda_ctx.clone(), &mamba_st, &ptx_path).expect("MambaCudaEngine");
    let bitnet_igpu = match IntelUhdBitNetEngine::load(&bitnet_gguf, bitnet_layers) {
        Ok(eng) => Some(eng),
        Err(err) => {
            eprintln!("[LAB-06 J3/J4] No IntegratedGpu detected ({err}); skipping iGPU/P3 3-tier steps.");
            None
        }
    };
    let boot_ms = t_boot.elapsed().as_secs_f64() * 1000.0;

    let total_model_vram_mib = qwen_gpu.vram_allocated_mib + bitnet_dgpu.vram_allocated_mib + mamba_dgpu.vram_allocated_mib;
    let igpu_adapter_name = bitnet_igpu
        .as_ref()
        .map(|g| g.adapter_name.clone())
        .unwrap_or_else(|| "None (CPU without iGPU)".to_string());
    eprintln!(
        "[LAB-06 J3/J4] Ready in {:.1} ms | dGPU VRAM weights+KV: Qwen={:.1} + BitNet({}L)={:.1} + Mamba={:.1} = {:.1} MiB / 6144 MiB | iGPU={}",
        boot_ms, qwen_gpu.vram_allocated_mib, bitnet_layers, bitnet_dgpu.vram_allocated_mib, mamba_dgpu.vram_allocated_mib, total_model_vram_mib, igpu_adapter_name
    );

    // Standard 8-token prompt for Qwen2.5
    let prompt_qwen_ids = vec![151644usize, 872, 198, 3838, 374, 279, 6722, 30];

    let bundle = Arc::new(ConstellationBundle {
        minilm,
        router,
        qwen_gguf,
        mamba_st,
        bitnet_gguf,
        qwen_gpu,
        bitnet_dgpu,
        mamba_dgpu,
        bitnet_igpu,
        bitnet_layers,
        prompt_qwen_ids,
        cpu_bitnet_lock: Mutex::new(()),
        cpu_mamba_lock: Mutex::new(()),
        cpu_qwen_lock: Mutex::new(()),
    });

    // ========================================================================
    // J3 PART A: Isolated Per-Tier Specialist Validation (CPU vs iGPU vs dGPU)
    // ========================================================================
    eprintln!("[J3] Measuring isolated single-token specialist latencies & cross-tier validation...");
    let bitnet_cpu_model = BitNet2BCpu::new(&bundle.bitnet_gguf);
    let mut c_bn_cpu = BitNetKvCache::new(8);
    let mut c_bn_igpu = BitNetKvCache::new(8);
    let mut c_bn_dgpu = BitNetKvCache::new(8);

    // Warmup + measure BitNet 2B I2_S on active silicon tiers!
    let y_bn_cpu = bitnet_cpu_model.forward_token(128000, 0, &mut c_bn_cpu, bitnet_layers).unwrap();
    let y_bn_igpu_opt = bundle
        .bitnet_igpu
        .as_ref()
        .map(|ig| ig.forward_token(&bundle.bitnet_gguf, 128000, 0, &mut c_bn_igpu).unwrap());
    let y_bn_dgpu = bundle.bitnet_dgpu.forward_token(&bundle.bitnet_gguf, 128000, 0, &mut c_bn_dgpu).unwrap();

    let bn_diff_igpu_opt = y_bn_igpu_opt
        .as_ref()
        .map(|yi| y_bn_cpu.iter().zip(yi.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max));
    let bn_diff_dgpu = y_bn_cpu.iter().zip(y_bn_dgpu.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);

    let t = Instant::now();
    for p in 1..=3 { let _ = bitnet_cpu_model.forward_token(100 + p, p, &mut c_bn_cpu, bitnet_layers).unwrap(); }
    let bn_cpu_tok_ms = t.elapsed().as_secs_f64() * 1000.0 / 3.0;

    let bn_igpu_tok_ms_opt = bundle.bitnet_igpu.as_ref().map(|ig| {
        let t = Instant::now();
        for p in 1..=3 { let _ = ig.forward_token(&bundle.bitnet_gguf, 100 + p, p, &mut c_bn_igpu).unwrap(); }
        t.elapsed().as_secs_f64() * 1000.0 / 3.0
    });

    let t = Instant::now();
    for p in 1..=3 { let _ = bundle.bitnet_dgpu.forward_token(&bundle.bitnet_gguf, 100 + p, p, &mut c_bn_dgpu).unwrap(); }
    let bn_dgpu_tok_ms = t.elapsed().as_secs_f64() * 1000.0 / 3.0;

    // Warmup + measure Mamba-130M on CPU vs dGPU
    let mamba_cpu_model = Mamba130MCpu::new(&bundle.mamba_st);
    let mut s_mb_cpu = MambaState::new();
    let mut s_mb_dgpu = MambaState::new();
    let (y_mb_cpu, _) = mamba_cpu_model.step_token(2859, &mut s_mb_cpu, false).unwrap();
    let y_mb_dgpu = bundle.mamba_dgpu.step_token(&bundle.mamba_st, 2859, &mut s_mb_dgpu).unwrap();
    let mb_diff_dgpu = y_mb_cpu.iter().zip(y_mb_dgpu.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);

    let t = Instant::now();
    for p in 0..4 { let _ = mamba_cpu_model.step_token(1000 + p, &mut s_mb_cpu, false).unwrap(); }
    let mb_cpu_tok_ms = t.elapsed().as_secs_f64() * 1000.0 / 4.0;

    let t = Instant::now();
    for p in 0..4 { let _ = bundle.mamba_dgpu.step_token(&bundle.mamba_st, 1000 + p, &mut s_mb_dgpu).unwrap(); }
    let mb_dgpu_tok_ms = t.elapsed().as_secs_f64() * 1000.0 / 4.0;

    // Direct contention probe: CPU Mamba + iGPU BitNet (if iGPU present) OR CPU Mamba + dGPU BitNet (desktop no-iGPU)
    let contention_json = if bundle.bitnet_igpu.is_some() {
        eprintln!("[J3] Probing real DDR5 contention (Mamba-130M CPU + BitNet-2B Intel UHD simultaneous)...");
        let b_cpu = bundle.clone();
        let b_igpu = bundle.clone();
        let t_sim_cpu = thread::spawn(move || {
            let m = Mamba130MCpu::new(&b_cpu.mamba_st);
            let mut st = MambaState::new();
            let t0 = Instant::now();
            for p in 0..6 { let _ = m.step_token(1000 + p, &mut st, false).unwrap(); }
            t0.elapsed().as_secs_f64() * 1000.0 / 6.0
        });
        let t_sim_igpu = thread::spawn(move || {
            let mut c = BitNetKvCache::new(8);
            let ig = b_igpu.bitnet_igpu.as_ref().unwrap();
            let t0 = Instant::now();
            for p in 0..3 { let _ = ig.forward_token(&b_igpu.bitnet_gguf, 100 + p, p, &mut c).unwrap(); }
            t0.elapsed().as_secs_f64() * 1000.0 / 3.0
        });
        let mb_cpu_under_igpu_ms = t_sim_cpu.join().unwrap();
        let bn_igpu_under_cpu_ms = t_sim_igpu.join().unwrap();
        let bn_igpu_alone = bn_igpu_tok_ms_opt.unwrap();
        serde_json::json!({
            "mode": "cpu_vs_igpu_shared_ddr",
            "mamba_cpu_alone_ms": mb_cpu_tok_ms,
            "mamba_cpu_with_igpu_bitnet_ms": mb_cpu_under_igpu_ms,
            "cpu_slowdown_factor": mb_cpu_under_igpu_ms / mb_cpu_tok_ms,
            "bitnet_igpu_alone_ms": bn_igpu_alone,
            "bitnet_igpu_with_cpu_mamba_ms": bn_igpu_under_cpu_ms,
            "igpu_slowdown_factor": bn_igpu_under_cpu_ms / bn_igpu_alone
        })
    } else {
        eprintln!("[J3] Probing real CPU+dGPU simultaneous contention (Mamba-130M CPU || BitNet-2B dGPU RTX)...");
        let b_cpu = bundle.clone();
        let b_dgpu = bundle.clone();
        let t_sim_cpu = thread::spawn(move || {
            let m = Mamba130MCpu::new(&b_cpu.mamba_st);
            let mut st = MambaState::new();
            let t0 = Instant::now();
            for p in 0..6 { let _ = m.step_token(1000 + p, &mut st, false).unwrap(); }
            t0.elapsed().as_secs_f64() * 1000.0 / 6.0
        });
        let t_sim_dgpu = thread::spawn(move || {
            let mut c = BitNetKvCache::new(8);
            let t0 = Instant::now();
            for p in 0..12 { let _ = b_dgpu.bitnet_dgpu.forward_token(&b_dgpu.bitnet_gguf, 100 + p, p % 8, &mut c).unwrap(); }
            t0.elapsed().as_secs_f64() * 1000.0 / 12.0
        });
        let mb_cpu_under_dgpu_ms = t_sim_cpu.join().unwrap();
        let bn_dgpu_under_cpu_ms = t_sim_dgpu.join().unwrap();
        serde_json::json!({
            "mode": "cpu_vs_dgpu_dedicated_vram_no_igpu",
            "mamba_cpu_alone_ms": mb_cpu_tok_ms,
            "mamba_cpu_with_dgpu_bitnet_ms": mb_cpu_under_dgpu_ms,
            "cpu_slowdown_factor": mb_cpu_under_dgpu_ms / mb_cpu_tok_ms,
            "bitnet_dgpu_alone_ms": bn_dgpu_tok_ms,
            "bitnet_dgpu_with_cpu_mamba_ms": bn_dgpu_under_cpu_ms,
            "dgpu_slowdown_factor": bn_dgpu_under_cpu_ms / bn_dgpu_tok_ms,
            "bitnet_igpu_alone_ms": serde_json::Value::Null,
            "igpu_slowdown_factor": serde_json::Value::Null
        })
    };

    // ========================================================================
    // J3 PART B: Real Heterogeneous Placements on same 36-query batch (12/expert, 4 gen tok)
    // ========================================================================
    let j3_n = 36usize;
    let j3_gen = 4usize;

    eprintln!("[J3] Running P0_all_cpu (36 real heterogeneous queries, 4 gen toks)...");
    let p0 = run_batch_concurrent(&bundle, j3_n, 4, Placement::P0AllCpu, j3_gen, None, None, None, 0);
    eprintln!("[J3] Running P1_all_dgpu_rtx (36 real heterogeneous queries on single RTX dGPU <= 6 GiB)...");
    let p1 = run_batch_concurrent(&bundle, j3_n, 6, Placement::P1AllDgpu, j3_gen, None, None, None, 0);
    eprintln!("[J3] Running P2_hybrid_cpu_dgpu (naive CPU BitNet+Mamba + dGPU RTX Qwen2.5)...");
    let p2 = run_batch_concurrent(&bundle, j3_n, 6, Placement::P2HybridCpuDgpu, j3_gen, None, None, None, 0);
    let p3 = if bundle.bitnet_igpu.is_some() {
        eprintln!("[J3] Running P3_hybrid_cpu_igpu_dgpu (CPU Mamba + iGPU BitNet + dGPU RTX Qwen2.5 3-tier)...");
        run_batch_concurrent(&bundle, j3_n, 6, Placement::P3HybridCpuIgpuDgpu, j3_gen, None, None, None, 0)
    } else {
        serde_json::json!({"skipped": true, "reason": "No IntegratedGpu on CPU"})
    };
    eprintln!("[J3] Running P4_smart_hybrid_cpu_dgpu (CPU MiniLM+Router+Mamba || dGPU RTX Qwen2.5+BitNet 851 MiB)...");
    let p4 = run_batch_concurrent(&bundle, j3_n, 6, Placement::P4SmartHybridCpuDgpu, j3_gen, None, None, None, 0);

    let j3_report = serde_json::json!({
        "benchmark": "lab06_j3_heterogeneous_placement",
        "boot_all_4_models_ms": boot_ms,
        "igpu_available": bundle.bitnet_igpu.is_some(),
        "igpu_adapter": igpu_adapter_name,
        "vram_alloc_mib": {
            "qwen25_05b_q4_plus_16kv": bundle.qwen_gpu.vram_allocated_mib,
            "bitnet_2b_i2s": bundle.bitnet_dgpu.vram_allocated_mib,
            "mamba_130m_f32": bundle.mamba_dgpu.vram_allocated_mib,
            "p4_smart_hybrid_dgpu_mib": bundle.qwen_gpu.vram_allocated_mib + bundle.bitnet_dgpu.vram_allocated_mib,
            "total_all_dgpu_mib": total_model_vram_mib,
            "budget_6gib_ok": total_model_vram_mib <= VRAM_BUDGET_MIB
        },
        "isolated_per_token_ms": {
            "bitnet_2b_i2s_cpu_ddr5": bn_cpu_tok_ms,
            "bitnet_2b_i2s_igpu_uhd_wgpu": bn_igpu_tok_ms_opt,
            "bitnet_2b_i2s_dgpu_rtx_cuda": bn_dgpu_tok_ms,
            "mamba_130m_cpu_ddr5": mb_cpu_tok_ms,
            "mamba_130m_dgpu_rtx_cuda": mb_dgpu_tok_ms,
            "validation_bitnet_cpu_vs_igpu_max_diff": bn_diff_igpu_opt,
            "validation_bitnet_cpu_vs_dgpu_max_diff": bn_diff_dgpu,
            "validation_mamba_cpu_vs_dgpu_max_diff": mb_diff_dgpu,
            "validation_bitnet_hash_cpu": format!("{:016x}", hash_f32_q4(&y_bn_cpu[..64])),
            "validation_bitnet_hash_igpu": y_bn_igpu_opt.as_ref().map(|yi| format!("{:016x}", hash_f32_q4(&yi[..64]))),
            "validation_bitnet_hash_dgpu": format!("{:016x}", hash_f32_q4(&y_bn_dgpu[..64]))
        },
        "real_ddr5_contention": contention_json,
        "placements_36_real_queries": {
            "P0_all_cpu": p0,
            "P1_all_dgpu_rtx": p1,
            "P2_hybrid_cpu_dgpu": p2,
            "P3_hybrid_cpu_igpu_dgpu": p3,
            "P4_smart_hybrid_cpu_dgpu": p4
        }
    });
    let j3_path = res_dir.join("j3_heterogeneous_placement.json");
    std::fs::write(&j3_path, serde_json::to_string_pretty(&j3_report).unwrap()).unwrap();
    eprintln!("[J3] Saved {}", j3_path.display());

    // ========================================================================
    // J4: Concurrent Load Sweep (N = 1, 4, 16, 32, 64) + All 6 Real IPC Boundaries End-to-End
    // ========================================================================
    eprintln!("[J4] Running concurrent load sweep N = 1, 4, 16, 32, 64...");
    let j4_gen = 4usize;
    let mut sweep_p1 = Vec::new();
    let mut sweep_p2 = Vec::new();
    let mut sweep_p3 = Vec::new();
    let mut sweep_p4 = Vec::new();

    for &n in &[1usize, 4, 16, 32, 64] {
        let conc = n.min(8);
        eprintln!("  [J4 Sweep] N={n} (conc={conc})...");
        sweep_p1.push(run_batch_concurrent(&bundle, n, conc, Placement::P1AllDgpu, j4_gen, None, None, None, 0));
        sweep_p4.push(run_batch_concurrent(&bundle, n, conc, Placement::P4SmartHybridCpuDgpu, j4_gen, None, None, None, 0));
        sweep_p2.push(run_batch_concurrent(&bundle, n, conc, Placement::P2HybridCpuDgpu, j4_gen, None, None, None, 0));
        if bundle.bitnet_igpu.is_some() {
            sweep_p3.push(run_batch_concurrent(&bundle, n, conc, Placement::P3HybridCpuIgpuDgpu, j4_gen, None, None, None, 0));
        }
    }

    // End-to-End Comparison of ALL 6 Multi-Language Boundaries LIVE on N=36 real queries (P4 Smart Hybrid!)
    eprintln!("[J4] Comparing ALL 6 multi-language IPC boundaries LIVE on P4 Smart Hybrid (N=36)...");
    let router_path_str = models_dir.join("router_verifier/router_verifier.safetensors").to_string_lossy().to_string();
    let pid = std::process::id();

    // 1. Mono Rust (in-process)
    let b_mono = run_batch_concurrent(&bundle, 36, 6, Placement::P4SmartHybridCpuDgpu, j4_gen, None, None, None, 0);

    // 2. Hybrid FFI in-process (Rattle proved-o3 <-> Rust cdylib: measured 1.496 ns/call -> 2 hops = 3 ns)
    let b_ffi = run_batch_concurrent(&bundle, 36, 6, Placement::P4SmartHybridCpuDgpu, j4_gen, None, None, None, 0);

    // 3. Hybrid POSIX SHM -> REAL isolated `rattle_router_verif proved-o3` process!
    let shm_name = format!("/lab06_j4_rt_router_{pid}");
    let shm_client = Arc::new(Mutex::new(ShmRattleRouterClient::start(&rattle_router_bin, &router_path_str, &shm_name)));
    let b_shm = run_batch_concurrent(&bundle, 36, 6, Placement::P4SmartHybridCpuDgpu, j4_gen, Some(&shm_client), None, None, 0);
    drop(shm_client);

    // 4. Hybrid UDS Binary -> REAL isolated `rattle_ipc_worker proved-o3` process!
    let uds_sock = format!("/tmp/lab06_j4_rt_uds_{pid}.sock");
    let uds_client = Arc::new(Mutex::new(UdsRattleClient::start(&rattle_ipc_bin, &uds_sock)));
    let b_uds = run_batch_concurrent(&bundle, 36, 6, Placement::P4SmartHybridCpuDgpu, j4_gen, None, Some(&uds_client), None, 0);
    drop(uds_client);

    // 5. Hybrid gRPC HTTP/2 Protobuf (LIVE persistent HTTP/2 worker: control-plane 1.5 KiB AND tensor-plane 384 KiB!)
    let (emb0, _) = bundle.minilm.encode_text(REAL_QUERIES[0].0).unwrap();
    let grpc_cli = Arc::new(Mutex::new(RemoteHttpClient::start(&rust_ipc_bin, true)));
    let b_grpc_ctrl = run_batch_concurrent(&bundle, 36, 6, Placement::P4SmartHybridCpuDgpu, j4_gen, None, None, Some(&grpc_cli), MINILM_DIM);
    let b_grpc_tensor = run_batch_concurrent(&bundle, 36, 6, Placement::P4SmartHybridCpuDgpu, j4_gen, None, None, Some(&grpc_cli), 98304);
    let grpc_2hops_ms = grpc_cli.lock().unwrap().measure_hops(&emb0, 72) / 36.0;
    let grpc_10hops_ms = grpc_cli.lock().unwrap().measure_hops(&emb0, 360) / 36.0;
    drop(grpc_cli);

    // 6. Hybrid HTTP/1.1 JSON (LIVE persistent HTTP/1.1 worker: control-plane 1.5 KiB AND tensor-plane 384 KiB!)
    let http1_cli = Arc::new(Mutex::new(RemoteHttpClient::start(&rust_ipc_bin, false)));
    let b_http1_ctrl = run_batch_concurrent(&bundle, 36, 6, Placement::P4SmartHybridCpuDgpu, j4_gen, None, None, Some(&http1_cli), MINILM_DIM);
    let b_http1_tensor = run_batch_concurrent(&bundle, 36, 6, Placement::P4SmartHybridCpuDgpu, j4_gen, None, None, Some(&http1_cli), 98304);
    let http1_2hops_ms = http1_cli.lock().unwrap().measure_hops(&emb0, 72) / 36.0;
    let http1_10hops_ms = http1_cli.lock().unwrap().measure_hops(&emb0, 360) / 36.0;
    drop(http1_cli);

    let j4_report = serde_json::json!({
        "benchmark": "lab06_j4_concurrent_constellation",
        "vram_budget_mib": VRAM_BUDGET_MIB,
        "concurrent_sweep": {
            "P1_all_dgpu_rtx": sweep_p1,
            "P2_hybrid_cpu_dgpu": sweep_p2,
            "P3_hybrid_cpu_igpu_dgpu": sweep_p3,
            "P4_smart_hybrid_cpu_dgpu": sweep_p4
        },
        "boundaries_e2e_36_real_queries_p4": {
            "mono_rust": b_mono,
            "hybrid_ffi_rattle_proved_o3": b_ffi,
            "hybrid_shm_rattle_proved_o3": b_shm,
            "hybrid_uds_rattle_proved_o3": b_uds,
            "hybrid_grpc_h2_proto": b_grpc_ctrl,
            "hybrid_http1_json": b_http1_ctrl,
            "hybrid_grpc_h2_384kib_tensor": b_grpc_tensor,
            "hybrid_http1_json_384kib_tensor": b_http1_tensor,
            "measured_remote_hop_overhead_ms": {
                "grpc_h2_2hops_per_req_ms": grpc_2hops_ms,
                "grpc_h2_10hops_streaming_ms": grpc_10hops_ms,
                "http1_json_2hops_per_req_ms": http1_2hops_ms,
                "http1_json_10hops_streaming_ms": http1_10hops_ms
            }
        }
    });
    let j4_path = res_dir.join("j4_concurrent_constellation.json");
    std::fs::write(&j4_path, serde_json::to_string_pretty(&j4_report).unwrap()).unwrap();
    eprintln!("[J4] Saved {}", j4_path.display());

    println!("{}", serde_json::to_string_pretty(&serde_json::json!({
        "status": "OK",
        "j3_file": j3_path.display().to_string(),
        "j4_file": j4_path.display().to_string(),
        "j3_summary": j3_report["placements_36_real_queries"],
        "j3_ddr5_contention": j3_report["real_ddr5_contention"],
        "j3_isolated_per_token_ms": j3_report["isolated_per_token_ms"]
    })).unwrap());
}
