//! lab06_constellation_cdylib — Backend Rust (MiniLM CPU + RTX A1000 CUDA Qwen2.5 & BitNet-2B)
//! exposé en C-ABI zéro-copie (`liblab06_constellation_cdylib.so`) pour l'orchestrateur maître
//! `Rattle proved-o3` (`rattle_master_orchestrator`).

use cudarc::driver::CudaContext;
use lab06_j3_j4_constellation::dgpu_specialists::BitNetCudaEngine;
use lab06_j3_j4_constellation::qwen_cuda::Qwen2CudaEngine;
use lab06_loaders::bitnet::BitNetKvCache;
use lab06_loaders::gguf::GgufFile;
use lab06_loaders::minilm::{MiniLmEncoder, MINILM_DIM};
use lab06_loaders::safetensors::LoadMode;
use std::path::PathBuf;
use std::slice;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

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

struct ConstBackend {
    minilm: MiniLmEncoder,
    qwen_gguf: GgufFile,
    bitnet_gguf: GgufFile,
    qwen_gpu: Qwen2CudaEngine,
    bitnet_gpu: BitNetCudaEngine,
    prompt_qwen_ids: Vec<usize>,
}

static BACKEND: OnceLock<Arc<ConstBackend>> = OnceLock::new();

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lab06_const_init(
    models_ptr: *const u8,
    models_len: usize,
    ptx_ptr: *const u8,
    ptx_len: usize,
) -> i32 {
    if models_ptr.is_null() || ptx_ptr.is_null() {
        return -1;
    }
    let models_str = unsafe { std::str::from_utf8(slice::from_raw_parts(models_ptr, models_len)) };
    let ptx_str = unsafe { std::str::from_utf8(slice::from_raw_parts(ptx_ptr, ptx_len)) };
    let (Ok(mdir_s), Ok(ptx_s)) = (models_str, ptx_str) else { return -2; };
    let mdir = PathBuf::from(mdir_s);
    let ptx = PathBuf::from(ptx_s);

    let Ok(minilm) = MiniLmEncoder::load(&mdir.join("minilm"), LoadMode::MmapWarm) else { return -3; };
    let Ok(qwen_gguf) = GgufFile::load(&mdir.join("qwen25_05b/qwen2.5-0.5b-instruct-q4_0.gguf"), LoadMode::MmapWarm, true) else { return -4; };
    let Ok(bitnet_gguf) = GgufFile::load(&mdir.join("bitnet_2b/ggml-model-i2_s.gguf"), LoadMode::MmapWarm, false) else { return -5; };
    let Ok(ctx) = CudaContext::new(0) else { return -6; };
    let Ok(qwen_gpu) = Qwen2CudaEngine::load(ctx.clone(), &qwen_gguf, &ptx, 16, 64) else { return -7; };
    let Ok(bitnet_gpu) = BitNetCudaEngine::load(ctx, &bitnet_gguf, &ptx, 30) else { return -8; };

    let b = Arc::new(ConstBackend {
        minilm,
        qwen_gguf,
        bitnet_gguf,
        qwen_gpu,
        bitnet_gpu,
        prompt_qwen_ids: vec![151644, 872, 198, 3838, 374, 279, 6722, 30],
    });
    let _ = BACKEND.set(b);
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lab06_const_encode_minilm(
    q_idx: usize,
    out_emb: *mut f32,
    out_len: usize,
) -> i32 {
    let Some(b) = BACKEND.get() else { return -1; };
    if out_emb.is_null() || out_len < MINILM_DIM {
        return -2;
    }
    let mapped = (q_idx % 3) * 12 + ((q_idx / 3) % 12);
    let Ok((emb, _)) = b.minilm.encode_text(REAL_QUERIES[mapped]) else { return -3; };
    let out = unsafe { slice::from_raw_parts_mut(out_emb, MINILM_DIM) };
    out.copy_from_slice(&emb);
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lab06_const_exec_dgpu(
    q_idx: usize,
    route: usize,
    gen_tokens: usize,
    out_stats: *mut f64,
    out_len: usize,
) -> i32 {
    let Some(b) = BACKEND.get() else { return -1; };
    if out_stats.is_null() || out_len < 3 {
        return -2;
    }
    let stats = unsafe { slice::from_raw_parts_mut(out_stats, 3) };
    if route == 0 {
        let mut cache = BitNetKvCache::new(16);
        let t0 = Instant::now();
        if b.bitnet_gpu.forward_token(&b.bitnet_gguf, 128000, 0, &mut cache).is_err() { return -3; }
        if b.bitnet_gpu.forward_token(&b.bitnet_gguf, 42 + (q_idx % 500), 1, &mut cache).is_err() { return -3; }
        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
        for step in 1..gen_tokens {
            if b.bitnet_gpu.forward_token(&b.bitnet_gguf, 100 + step + q_idx, 1 + step, &mut cache).is_err() { return -3; }
        }
        let tot_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let tpot_ms = if gen_tokens > 1 { (tot_ms - ttft_ms) / ((gen_tokens - 1) as f64) } else { 0.0 };
        stats[0] = ttft_ms;
        stats[1] = tpot_ms;
        stats[2] = tot_ms;
        0
    } else {
        let Ok((ttft_ms, tpot_ms, _)) = b.qwen_gpu.generate(&b.qwen_gguf, &b.prompt_qwen_ids, gen_tokens) else { return -4; };
        stats[0] = ttft_ms;
        stats[1] = tpot_ms;
        stats[2] = ttft_ms + tpot_ms * ((gen_tokens.saturating_sub(1)) as f64);
        0
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn lab06_const_free() {
    // OnceLock releases cleanly at process teardown
}
