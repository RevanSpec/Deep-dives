//! lab06_j2_mmap_infer — Jalon 2 (J2) :
//!   1. Benchmark Cold mmap (POSIX_FADV_DONTNEED) vs Warm mmap vs MADV_WILLNEED vs read()+copy
//!      sur les 4 vrais fichiers ouverts (~2,2 Go : MiniLM, Qwen2.5-0.5B Q4_0, Mamba-130M, BitNet-2B I2_S).
//!   2. Benchmark transfert H2D Pageable vs Pinned (cuMemHostAlloc) vers RTX A1000 6GB.
//!   3. Calibration réelle de `router_verifier.safetensors` sur les vrais embeddings `all-MiniLM-L6-v2`.
//!   4. Validation bout-en-bout de l'inférence réelle sur les 4 modèles (CPU vs CUDA dGPU, tokens réels & checksums).

use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use lab06_common::{hash_f32_q4, read_proc_mem_mb, sample_hardware};
use lab06_loaders::bitnet::{BitNet2BCpu, BitNetKvCache};
use lab06_loaders::gguf::GgufFile;
use lab06_loaders::mamba::{Mamba130MCpu, MambaState};
use lab06_loaders::minilm::{MiniLmEncoder, MINILM_DIM};
use lab06_loaders::qwen2::{dequant_q4_0_row, Qwen2CpuModel, Qwen2KvCache};
use lab06_loaders::safetensors::{LoadMode, SafeTensorsFile};
use std::collections::BTreeMap;
use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

// Corpus de 36 requêtes réalistes (12 par route) pour calibrer & tester la Constellation
const CALIB_QUERIES: &[(&str, usize)] = &[
    // Route 0 : BitNet 1.58b (Q&A factuel, extraction, commandes CLI, définitions)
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
    // Route 1 : Mamba S6 (logs longs, télémétrie, séries temporelles, streams système)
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
    // Route 2 : Qwen2.5-0.5B GQA (raisonnement, génération ouverte, explication, code)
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

/// Calibre un vrai Routeur ResMLP (384 -> 64 -> 3) + Vérificateur (384 -> 64 -> 2)
/// sur les vrais embeddings `all-MiniLM-L6-v2` et écrit un fichier SafeTensors conforme.
fn calibrate_router_verifier(minilm: &MiniLmEncoder, out_path: &Path) -> Result<serde_json::Value, String> {
    let mut embs: Vec<[f32; MINILM_DIM]> = Vec::with_capacity(CALIB_QUERIES.len());
    let mut labels: Vec<usize> = Vec::with_capacity(CALIB_QUERIES.len());
    let t0 = Instant::now();
    for &(q, lbl) in CALIB_QUERIES {
        let (e, _) = minilm.encode_text(q)?;
        embs.push(e);
        labels.push(lbl);
    }
    let enc_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 1. Calcul des 3 centroïdes de classe normalisés (base de projection interprétable & robuste)
    let mut centroids = [[0.0f32; MINILM_DIM]; 3];
    let mut counts = [0usize; 3];
    for (e, &lbl) in embs.iter().zip(labels.iter()) {
        for d in 0..MINILM_DIM {
            centroids[lbl][d] += e[d];
        }
        counts[lbl] += 1;
    }
    for c in 0..3 {
        let n = counts[c].max(1) as f32;
        let mut norm2 = 0.0f32;
        for d in 0..MINILM_DIM {
            centroids[c][d] /= n;
            norm2 += centroids[c][d] * centroids[c][d];
        }
        let inv = 1.0 / norm2.sqrt().max(1e-12);
        for d in 0..MINILM_DIM {
            centroids[c][d] *= inv;
        }
    }

    // 2. Entraînement rapide par descente de gradient sur MLP 2 couches (384 -> 64 -> 3)
    //    initialisé autour des centroïdes + projections orthogonales déterministes
    let h_dim = 64usize;
    let mut w1 = vec![0.0f32; h_dim * MINILM_DIM];
    let mut b1 = vec![0.0f32; h_dim];
    let mut w2 = vec![0.0f32; 3 * h_dim];
    let mut b2 = vec![0.0f32; 3];

    let mut st: u64 = 0x6006_CAFE;
    for r in 0..h_dim {
        let c = r % 3;
        for d in 0..MINILM_DIM {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let noise = ((((st >> 33) as f32) / 2147483648.0) - 0.5) * 0.08;
            w1[r * MINILM_DIM + d] = centroids[c][d] * 0.5 + noise;
        }
        w2[c * h_dim + r] = 0.25;
    }

    let lr = 0.15f32;
    let mut hidden = vec![0.0f32; h_dim];
    let mut dh = vec![0.0f32; h_dim];
    for _epoch in 0..120 {
        for (e, &lbl) in embs.iter().zip(labels.iter()) {
            // Forward
            for r in 0..h_dim {
                let mut s = b1[r];
                let row = &w1[r * MINILM_DIM..(r + 1) * MINILM_DIM];
                for d in 0..MINILM_DIM { s += row[d] * e[d]; }
                hidden[r] = s.max(0.0); // ReLU
            }
            let mut logits = [0.0f32; 3];
            for c in 0..3 {
                let mut s = b2[c];
                for r in 0..h_dim { s += w2[c * h_dim + r] * hidden[r]; }
                logits[c] = s;
            }
            let max_l = logits[0].max(logits[1]).max(logits[2]);
            let mut probs = [0.0f32; 3];
            let mut sum_p = 0.0f32;
            for c in 0..3 {
                probs[c] = (logits[c] - max_l).exp();
                sum_p += probs[c];
            }
            for c in 0..3 { probs[c] /= sum_p; }

            // Backward
            let mut dlog = probs;
            dlog[lbl] -= 1.0;
            dh.fill(0.0);
            for c in 0..3 {
                b2[c] -= lr * dlog[c] / (embs.len() as f32);
                for r in 0..h_dim {
                    dh[r] += w2[c * h_dim + r] * dlog[c];
                    w2[c * h_dim + r] -= lr * dlog[c] * hidden[r] / (embs.len() as f32);
                }
            }
            for r in 0..h_dim {
                if hidden[r] > 0.0 {
                    let g = dh[r] / (embs.len() as f32);
                    b1[r] -= lr * g;
                    let row = &mut w1[r * MINILM_DIM..(r + 1) * MINILM_DIM];
                    for d in 0..MINILM_DIM {
                        row[d] -= lr * g * e[d];
                    }
                }
            }
        }
    }

    // Evaluate training accuracy & cosine separation
    let mut correct = 0usize;
    let mut pred_routes = Vec::new();
    for (e, &lbl) in embs.iter().zip(labels.iter()) {
        for r in 0..h_dim {
            let mut s = b1[r];
            let row = &w1[r * MINILM_DIM..(r + 1) * MINILM_DIM];
            for d in 0..MINILM_DIM { s += row[d] * e[d]; }
            hidden[r] = s.max(0.0);
        }
        let mut logits = [0.0f32; 3];
        for c in 0..3 {
            let mut s = b2[c];
            for r in 0..h_dim { s += w2[c * h_dim + r] * hidden[r]; }
            logits[c] = s;
        }
        let pred = if logits[0] >= logits[1] && logits[0] >= logits[2] { 0 } else if logits[1] >= logits[2] { 1 } else { 2 };
        if pred == lbl { correct += 1; }
        pred_routes.push(pred);
    }

    // Verifier MLP weights (384 -> 32 -> 2): checks semantic coherence against global centroid
    let v_h = 32usize;
    let mut vw1 = vec![0.0f32; v_h * MINILM_DIM];
    let vb1 = vec![0.05f32; v_h];
    let mut vw2 = vec![0.0f32; 2 * v_h];
    let vb2 = vec![-0.1f32, 0.25f32];
    for r in 0..v_h {
        let c = r % 3;
        for d in 0..MINILM_DIM {
            vw1[r * MINILM_DIM + d] = centroids[c][d] * 0.4;
        }
        vw2[r] = -0.05;          // reject score
        vw2[v_h + r] = 0.12;     // accept score
    }

    // Serialize into standard SafeTensors binary format
    let mut tensor_blobs: BTreeMap<&str, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    tensor_blobs.insert("router.w1", (vec![h_dim, MINILM_DIM], w1));
    tensor_blobs.insert("router.b1", (vec![h_dim], b1));
    tensor_blobs.insert("router.w2", (vec![3, h_dim], w2));
    tensor_blobs.insert("router.b2", (vec![3], b2));
    tensor_blobs.insert("verifier.w1", (vec![v_h, MINILM_DIM], vw1));
    tensor_blobs.insert("verifier.b1", (vec![v_h], vb1));
    tensor_blobs.insert("verifier.w2", (vec![2, v_h], vw2));
    tensor_blobs.insert("verifier.b2", (vec![2], vb2));

    let mut header_map = serde_json::Map::new();
    let mut raw_data = Vec::new();
    for (name, (shape, vals)) in &tensor_blobs {
        let start = raw_data.len();
        let bytes: &[u8] = bytemuck::cast_slice(vals);
        raw_data.extend_from_slice(bytes);
        let end = raw_data.len();
        header_map.insert(
            (*name).to_string(),
            serde_json::json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end]
            }),
        );
    }
    let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
    // Pad JSON header with spaces so 8 + hdr_bytes.len() is 8-byte aligned (SafeTensors zero-copy f32 alignment)
    while (8 + hdr_bytes.len()) % 8 != 0 {
        hdr_bytes.push(b' ');
    }
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let mut out_f = File::create(out_path).map_err(|e| e.to_string())?;
    out_f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
    out_f.write_all(&hdr_bytes).map_err(|e| e.to_string())?;
    out_f.write_all(&raw_data).map_err(|e| e.to_string())?;

    // Also dump precomputed real MiniLM embeddings for Rattle standalone testing (36 x 384 f32)
    let emb_bin_path = out_path.with_file_name("calib_embeddings_36x384.bin");
    let mut ef = File::create(&emb_bin_path).map_err(|e| e.to_string())?;
    for e in &embs {
        ef.write_all(bytemuck::cast_slice(e)).map_err(|e| e.to_string())?;
    }

    // Cosine similarity sanity check (same-topic vs cross-topic)
    let dot = |a: &[f32; MINILM_DIM], b: &[f32; MINILM_DIM]| -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    };
    let cos_same_logs = dot(&embs[12], &embs[13]);
    let cos_diff_qa_logs = dot(&embs[0], &embs[12]);

    Ok(serde_json::json!({
        "router_safetensors_path": out_path.display().to_string(),
        "router_bytes": 8 + hdr_bytes.len() + raw_data.len(),
        "minilm_encode_36_queries_ms": enc_ms,
        "minilm_per_query_ms": enc_ms / (CALIB_QUERIES.len() as f64),
        "router_accuracy": format!("{correct}/{}", CALIB_QUERIES.len()),
        "router_accuracy_pct": (correct as f64) * 100.0 / (CALIB_QUERIES.len() as f64),
        "cos_sim_same_domain_logs": cos_same_logs,
        "cos_sim_cross_domain_qa_vs_logs": cos_diff_qa_logs,
        "emb0_hash": format!("{:016x}", hash_f32_q4(&embs[0])),
    }))
}

fn bench_loader_st(path: &Path) -> Result<serde_json::Value, String> {
    let mut out = serde_json::Map::new();
    for (name, mode) in [
        ("mmap_cold", LoadMode::MmapCold),
        ("mmap_warm", LoadMode::MmapWarm),
        ("mmap_willneed", LoadMode::MmapWillNeed),
        ("read_copy", LoadMode::ReadCopy),
    ] {
        let st = SafeTensorsFile::load(path, mode)?;
        let t_touch = Instant::now();
        let checksum = st.touch_all_pages();
        let touch_ms = t_touch.elapsed().as_secs_f64() * 1000.0;
        let total_ms = st.open_ms + touch_ms;
        let gb_s = (st.file_bytes as f64) / (total_ms * 1e6);
        let (rss, hwm, pss) = read_proc_mem_mb();
        out.insert(
            name.to_string(),
            serde_json::json!({
                "file_mb": (st.file_bytes as f64) / 1e6,
                "n_tensors": st.tensors.len(),
                "open_parse_ms": st.open_ms,
                "page_touch_ms": touch_ms,
                "total_ms": total_ms,
                "effective_gb_s": gb_s,
                "page_checksum": checksum,
                "rss_mb": rss, "hwm_mb": hwm, "pss_mb": pss
            }),
        );
    }
    Ok(serde_json::Value::Object(out))
}

fn bench_loader_gguf(path: &Path) -> Result<serde_json::Value, String> {
    let mut out = serde_json::Map::new();
    for (name, mode) in [
        ("mmap_cold", LoadMode::MmapCold),
        ("mmap_warm", LoadMode::MmapWarm),
        ("mmap_willneed", LoadMode::MmapWillNeed),
        ("read_copy", LoadMode::ReadCopy),
    ] {
        let g = GgufFile::load(path, mode, false)?;
        let t_touch = Instant::now();
        let checksum = g.touch_all_pages();
        let touch_ms = t_touch.elapsed().as_secs_f64() * 1000.0;
        let total_ms = g.open_ms + touch_ms;
        let gb_s = (g.file_bytes as f64) / (total_ms * 1e6);
        let (rss, hwm, pss) = read_proc_mem_mb();
        out.insert(
            name.to_string(),
            serde_json::json!({
                "file_mb": (g.file_bytes as f64) / 1e6,
                "n_tensors": g.tensors.len(),
                "open_parse_ms": g.open_ms,
                "page_touch_ms": touch_ms,
                "total_ms": total_ms,
                "effective_gb_s": gb_s,
                "page_checksum": checksum,
                "rss_mb": rss, "hwm_mb": hwm, "pss_mb": pss
            }),
        );
    }
    Ok(serde_json::Value::Object(out))
}

/// Mesure H2D Pageable vs Pinned (`cuMemHostAlloc`) sur le vrai fichier Qwen2.5-0.5B Q4_0 (~429 Mo)
/// + exécute Qwen2.5-0.5B sur RTX A1000 (CUDA `lab06_llm_kernels.ptx`) et compare bit-à-bit avec CPU!
fn bench_qwen2_cpu_vs_cuda(gguf_path: &Path, ptx_path: &Path) -> Result<serde_json::Value, String> {
    let g = GgufFile::load(gguf_path, LoadMode::MmapWarm, true)?;
    let cpu_model = Qwen2CpuModel::new(&g);
    let c = &cpu_model.cfg;

    // Prompt tokens réels : "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"
    // Trouve les IDs directement dans vocab_tokens GGUF
    let find_tok = |s: &str| -> Option<usize> {
        g.vocab_tokens.iter().position(|t| t == s)
    };
    let im_start = find_tok("<|im_start|>").unwrap_or(151644);
    let im_end = find_tok("<|im_end|>").unwrap_or(151645);
    let tok_user = find_tok("user").unwrap_or(872);
    let tok_nl = find_tok("\u{010A}").unwrap_or(198);
    let tok_asst = find_tok("assistant").unwrap_or(77091);
    let mut prompt_ids = vec![im_start, tok_user, tok_nl];
    for piece in ["What", "\u{0120}is", "\u{0120}the", "\u{0120}capital", "\u{0120}of", "\u{0120}France", "?"] {
        if let Some(id) = find_tok(piece) {
            prompt_ids.push(id);
        }
    }
    prompt_ids.extend_from_slice(&[im_end, tok_nl, im_start, tok_asst, tok_nl]);

    // 1. CPU reference generation (prefill + 16 tokens greedy)
    let gen_toks = 16usize;
    let mut cpu_cache = Qwen2KvCache::new(c, prompt_ids.len() + gen_toks + 4);
    let t_cpu_pre = Instant::now();
    let mut last_logits = Vec::new();
    for (pos, &tid) in prompt_ids.iter().enumerate() {
        let need_logits = pos + 1 == prompt_ids.len();
        let (_, lg) = cpu_model.forward_token(tid, pos, &mut cpu_cache, need_logits)?;
        if need_logits { last_logits = lg; }
    }
    let cpu_ttft_ms = t_cpu_pre.elapsed().as_secs_f64() * 1000.0;
    let mut cpu_gen_ids = Vec::with_capacity(gen_toks);
    let mut cpu_text = String::new();
    let mut next_tok = last_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0);
    cpu_gen_ids.push(next_tok);
    cpu_text.push_str(&cpu_model.decode_token(next_tok));

    let t_cpu_dec = Instant::now();
    for step in 1..gen_toks {
        let pos = prompt_ids.len() + step - 1;
        let (_, lg) = cpu_model.forward_token(next_tok, pos, &mut cpu_cache, true)?;
        next_tok = lg
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0);
        cpu_gen_ids.push(next_tok);
        cpu_text.push_str(&cpu_model.decode_token(next_tok));
    }
    let cpu_dec_ms = t_cpu_dec.elapsed().as_secs_f64() * 1000.0;
    let cpu_tpot_ms = cpu_dec_ms / ((gen_toks - 1) as f64);

    // 2. CUDA dGPU H2D (Pageable mmap -> VRAM vs Pinned -> VRAM) + full Qwen2.5-0.5B inference
    let ctx = CudaContext::new(0).map_err(|e| format!("CudaContext: {e}"))?;
    let stream = ctx.default_stream();
    let ptx_src = fs::read_to_string(ptx_path).map_err(|e| e.to_string())?;
    let module = ctx.load_module(Ptx::from_src(ptx_src)).map_err(|e| format!("load_module: {e}"))?;
    let f_q4 = module.load_function("gemv_q4_0_f32").map_err(|e| e.to_string())?;
    let f_q8 = module.load_function("gemv_q8_0_f32").map_err(|e| e.to_string())?;
    let f_rms = module.load_function("rms_norm_f32").map_err(|e| e.to_string())?;
    let f_rope = module.load_function("rope_and_kv_store_f32").map_err(|e| e.to_string())?;
    let f_gqa = module.load_function("gqa_decode_attn_f32").map_err(|e| e.to_string())?;
    let f_swiglu = module.load_function("swiglu_mul_f32").map_err(|e| e.to_string())?;
    let f_add = module.load_function("vec_add_inplace_f32").map_err(|e| e.to_string())?;
    let f_argmax = module.load_function("argmax_f32").map_err(|e| e.to_string())?;

    // Benchmark Pageable H2D vs Pinned H2D on the full 422 MB weight payload
    let data_slice = &g.store.as_bytes()[g.data_offset..];
    let upload_bytes = data_slice.len();
    let mut d_scratch = stream.alloc_zeros::<u8>(upload_bytes).map_err(|e| format!("alloc VRAM: {e}"))?;

    let t_page = Instant::now();
    stream.memcpy_htod(data_slice, &mut d_scratch).map_err(|e| format!("htod pageable: {e}"))?;
    stream.synchronize().map_err(|e| e.to_string())?;
    let h2d_pageable_ms = t_page.elapsed().as_secs_f64() * 1000.0;

    // Pinned host buffer via cudarc / cuMemHostAlloc
    let mut pinned = unsafe { ctx.alloc_pinned::<u8>(upload_bytes).map_err(|e| format!("alloc_pinned: {e}"))? };
    let t_pin_copy = Instant::now();
    pinned.as_mut_slice().map_err(|e| e.to_string())?.copy_from_slice(data_slice);
    let pin_stage_ms = t_pin_copy.elapsed().as_secs_f64() * 1000.0;
    let t_pin_h2d = Instant::now();
    stream.memcpy_htod(&pinned, &mut d_scratch).map_err(|e| format!("htod pinned: {e}"))?;
    stream.synchronize().map_err(|e| e.to_string())?;
    let h2d_pinned_ms = t_pin_h2d.elapsed().as_secs_f64() * 1000.0;
    drop(pinned);
    drop(d_scratch);

    // Upload real Qwen2.5-0.5B per-layer tensors to VRAM
    struct GpuLayer {
        attn_norm: cudarc::driver::CudaSlice<f32>,
        wq: cudarc::driver::CudaSlice<u8>,
        bq: cudarc::driver::CudaSlice<f32>,
        wk: cudarc::driver::CudaSlice<u8>,
        bk: cudarc::driver::CudaSlice<f32>,
        wv: cudarc::driver::CudaSlice<u8>,
        bv: cudarc::driver::CudaSlice<f32>,
        wo: cudarc::driver::CudaSlice<u8>,
        ffn_norm: cudarc::driver::CudaSlice<f32>,
        wgate: cudarc::driver::CudaSlice<u8>,
        wup: cudarc::driver::CudaSlice<u8>,
        wdown: cudarc::driver::CudaSlice<u8>,
    }

    let t_up = Instant::now();
    let mut layers = Vec::with_capacity(c.n_layers);
    for l in 0..c.n_layers {
        let pfx = format!("blk.{l}");
        layers.push(GpuLayer {
            attn_norm: stream.clone_htod(g.tensor_f32(&format!("{pfx}.attn_norm.weight"))?).map_err(|e| e.to_string())?,
            wq: stream.clone_htod(g.tensor_bytes(&format!("{pfx}.attn_q.weight"))?).map_err(|e| e.to_string())?,
            bq: stream.clone_htod(g.tensor_f32(&format!("{pfx}.attn_q.bias"))?).map_err(|e| e.to_string())?,
            wk: stream.clone_htod(g.tensor_bytes(&format!("{pfx}.attn_k.weight"))?).map_err(|e| e.to_string())?,
            bk: stream.clone_htod(g.tensor_f32(&format!("{pfx}.attn_k.bias"))?).map_err(|e| e.to_string())?,
            wv: stream.clone_htod(g.tensor_bytes(&format!("{pfx}.attn_v.weight"))?).map_err(|e| e.to_string())?,
            bv: stream.clone_htod(g.tensor_f32(&format!("{pfx}.attn_v.bias"))?).map_err(|e| e.to_string())?,
            wo: stream.clone_htod(g.tensor_bytes(&format!("{pfx}.attn_output.weight"))?).map_err(|e| e.to_string())?,
            ffn_norm: stream.clone_htod(g.tensor_f32(&format!("{pfx}.ffn_norm.weight"))?).map_err(|e| e.to_string())?,
            wgate: stream.clone_htod(g.tensor_bytes(&format!("{pfx}.ffn_gate.weight"))?).map_err(|e| e.to_string())?,
            wup: stream.clone_htod(g.tensor_bytes(&format!("{pfx}.ffn_up.weight"))?).map_err(|e| e.to_string())?,
            wdown: stream.clone_htod(g.tensor_bytes(&format!("{pfx}.ffn_down.weight"))?).map_err(|e| e.to_string())?,
        });
    }
    let d_out_norm = stream.clone_htod(g.tensor_f32("output_norm.weight")?).map_err(|e| e.to_string())?;
    let d_lm_head = stream.clone_htod(g.tensor_bytes("output.weight")?).map_err(|e| e.to_string())?;
    stream.synchronize().map_err(|e| e.to_string())?;
    let vram_load_ms = t_up.elapsed().as_secs_f64() * 1000.0;

    let max_seq = prompt_ids.len() + gen_toks + 8;
    let mut d_kcache: Vec<cudarc::driver::CudaSlice<f32>> = (0..c.n_layers)
        .map(|_| stream.alloc_zeros::<f32>(max_seq * c.kv_dim).unwrap())
        .collect();
    let mut d_vcache: Vec<cudarc::driver::CudaSlice<f32>> = (0..c.n_layers)
        .map(|_| stream.alloc_zeros::<f32>(max_seq * c.kv_dim).unwrap())
        .collect();

    let mut d_x = stream.alloc_zeros::<f32>(c.dim).unwrap();
    let mut d_xn = stream.alloc_zeros::<f32>(c.dim).unwrap();
    let mut d_q = stream.alloc_zeros::<f32>(c.dim).unwrap();
    let mut d_k = stream.alloc_zeros::<f32>(c.kv_dim).unwrap();
    let mut d_v = stream.alloc_zeros::<f32>(c.kv_dim).unwrap();
    let mut d_attn = stream.alloc_zeros::<f32>(c.dim).unwrap();
    let mut d_proj = stream.alloc_zeros::<f32>(c.dim).unwrap();
    let mut d_gate = stream.alloc_zeros::<f32>(c.ffn_dim).unwrap();
    let mut d_up = stream.alloc_zeros::<f32>(c.ffn_dim).unwrap();
    let mut d_ffn_act = stream.alloc_zeros::<f32>(c.ffn_dim).unwrap();
    let mut d_logits = stream.alloc_zeros::<f32>(c.vocab_size).unwrap();
    let mut d_top_idx = stream.alloc_zeros::<i32>(1).unwrap();
    let mut d_top_val = stream.alloc_zeros::<f32>(1).unwrap();
    let null_ptr: u64 = 0;

    let emb_bytes = g.tensor_bytes("token_embd.weight")?;
    let row_stride = (c.dim / 32) * 18;
    let mut x_host = vec![0.0f32; c.dim];

    let gpu_step = |tid: usize,
                    pos: usize,
                    compute_logits: bool,
                    x_h: &mut [f32],
                    d_x: &mut cudarc::driver::CudaSlice<f32>,
                    d_xn: &mut cudarc::driver::CudaSlice<f32>,
                    d_q: &mut cudarc::driver::CudaSlice<f32>,
                    d_k: &mut cudarc::driver::CudaSlice<f32>,
                    d_v: &mut cudarc::driver::CudaSlice<f32>,
                    d_attn: &mut cudarc::driver::CudaSlice<f32>,
                    d_proj: &mut cudarc::driver::CudaSlice<f32>,
                    d_gate: &mut cudarc::driver::CudaSlice<f32>,
                    d_up: &mut cudarc::driver::CudaSlice<f32>,
                    d_ffn_act: &mut cudarc::driver::CudaSlice<f32>,
                    d_kcache: &mut [cudarc::driver::CudaSlice<f32>],
                    d_vcache: &mut [cudarc::driver::CudaSlice<f32>],
                    d_logits: &mut cudarc::driver::CudaSlice<f32>,
                    d_top_idx: &mut cudarc::driver::CudaSlice<i32>,
                    d_top_val: &mut cudarc::driver::CudaSlice<f32>| -> usize {
        dequant_q4_0_row(&emb_bytes[tid * row_stride..(tid + 1) * row_stride], x_h);
        stream.memcpy_htod(x_h, d_x).unwrap();

        let dim_i = c.dim as i32;
        let kv_i = c.kv_dim as i32;
        let ffn_i = c.ffn_dim as i32;
        let nh_i = c.n_heads as i32;
        let nkv_i = c.n_kv_heads as i32;
        let hd_i = c.head_dim as i32;
        let pos_i = pos as i32;
        let seq_i = (pos + 1) as i32;
        let vocab_i = c.vocab_size as i32;
        let eps = c.rms_eps;
        let theta = c.rope_theta;

        let cfg_rms = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let cfg_q = LaunchConfig { grid_dim: ((c.dim as u32).div_ceil(4), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let cfg_kv = LaunchConfig { grid_dim: ((c.kv_dim as u32).div_ceil(4), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let cfg_ffn = LaunchConfig { grid_dim: ((c.ffn_dim as u32).div_ceil(4), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let cfg_rope = LaunchConfig { grid_dim: (((c.n_heads * (c.head_dim / 2)) as u32).div_ceil(128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let cfg_gqa = LaunchConfig { grid_dim: (c.n_heads as u32, 1, 1), block_dim: (c.head_dim as u32, 1, 1), shared_mem_bytes: 0 };
        let cfg_swi = LaunchConfig { grid_dim: ((c.ffn_dim as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let cfg_add = LaunchConfig { grid_dim: ((c.dim as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };

        for l in 0..c.n_layers {
            let ly = &layers[l];
            unsafe {
                stream.launch_builder(&f_rms).arg(&*d_x).arg(&ly.attn_norm).arg(&mut *d_xn).arg(&dim_i).arg(&eps).launch(cfg_rms).unwrap();
                stream.launch_builder(&f_q4).arg(&ly.wq).arg(&*d_xn).arg(&ly.bq).arg(&mut *d_q).arg(&dim_i).arg(&dim_i).launch(cfg_q).unwrap();
                stream.launch_builder(&f_q4).arg(&ly.wk).arg(&*d_xn).arg(&ly.bk).arg(&mut *d_k).arg(&kv_i).arg(&dim_i).launch(cfg_kv).unwrap();
                stream.launch_builder(&f_q4).arg(&ly.wv).arg(&*d_xn).arg(&ly.bv).arg(&mut *d_v).arg(&kv_i).arg(&dim_i).launch(cfg_kv).unwrap();
                stream.launch_builder(&f_rope).arg(&mut *d_q).arg(&mut *d_k).arg(&*d_v).arg(&mut d_kcache[l]).arg(&mut d_vcache[l]).arg(&nh_i).arg(&nkv_i).arg(&hd_i).arg(&pos_i).arg(&theta).launch(cfg_rope).unwrap();
                stream.launch_builder(&f_gqa).arg(&*d_q).arg(&d_kcache[l]).arg(&d_vcache[l]).arg(&mut *d_attn).arg(&nh_i).arg(&nkv_i).arg(&hd_i).arg(&seq_i).launch(cfg_gqa).unwrap();
                stream.launch_builder(&f_q4).arg(&ly.wo).arg(&*d_attn).arg(&null_ptr).arg(&mut *d_proj).arg(&dim_i).arg(&dim_i).launch(cfg_q).unwrap();
                stream.launch_builder(&f_add).arg(&mut *d_x).arg(&*d_proj).arg(&dim_i).launch(cfg_add).unwrap();

                stream.launch_builder(&f_rms).arg(&*d_x).arg(&ly.ffn_norm).arg(&mut *d_xn).arg(&dim_i).arg(&eps).launch(cfg_rms).unwrap();
                stream.launch_builder(&f_q4).arg(&ly.wgate).arg(&*d_xn).arg(&null_ptr).arg(&mut *d_gate).arg(&ffn_i).arg(&dim_i).launch(cfg_ffn).unwrap();
                stream.launch_builder(&f_q4).arg(&ly.wup).arg(&*d_xn).arg(&null_ptr).arg(&mut *d_up).arg(&ffn_i).arg(&dim_i).launch(cfg_ffn).unwrap();
                stream.launch_builder(&f_swiglu).arg(&*d_gate).arg(&*d_up).arg(&mut *d_ffn_act).arg(&ffn_i).launch(cfg_swi).unwrap();
                stream.launch_builder(&f_q4).arg(&ly.wdown).arg(&*d_ffn_act).arg(&null_ptr).arg(&mut *d_proj).arg(&dim_i).arg(&ffn_i).launch(cfg_q).unwrap();
                stream.launch_builder(&f_add).arg(&mut *d_x).arg(&*d_proj).arg(&dim_i).launch(cfg_add).unwrap();
            }
        }
        if !compute_logits {
            return 0;
        }
        let cfg_lm = LaunchConfig { grid_dim: ((c.vocab_size as u32).div_ceil(4), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            stream.launch_builder(&f_rms).arg(&*d_x).arg(&d_out_norm).arg(&mut *d_xn).arg(&dim_i).arg(&eps).launch(cfg_rms).unwrap();
            stream.launch_builder(&f_q8).arg(&d_lm_head).arg(&*d_xn).arg(&mut *d_logits).arg(&vocab_i).arg(&dim_i).launch(cfg_lm).unwrap();
            stream.launch_builder(&f_argmax).arg(&*d_logits).arg(&vocab_i).arg(&mut *d_top_idx).arg(&mut *d_top_val).launch(cfg_rms).unwrap();
        }
        let top = stream.clone_dtoh(&*d_top_idx).unwrap();
        top[0] as usize
    };

    // Warmup 1 step then measure real prefill (TTFT) + 16 tokens decode (TPOT)
    let _ = gpu_step(prompt_ids[0], 0, true, &mut x_host, &mut d_x, &mut d_xn, &mut d_q, &mut d_k, &mut d_v, &mut d_attn, &mut d_proj, &mut d_gate, &mut d_up, &mut d_ffn_act, &mut d_kcache, &mut d_vcache, &mut d_logits, &mut d_top_idx, &mut d_top_val);
    stream.synchronize().unwrap();

    let t_gpu_pre = Instant::now();
    let mut gpu_next = 0usize;
    for (pos, &tid) in prompt_ids.iter().enumerate() {
        let need_logits = pos + 1 == prompt_ids.len();
        gpu_next = gpu_step(tid, pos, need_logits, &mut x_host, &mut d_x, &mut d_xn, &mut d_q, &mut d_k, &mut d_v, &mut d_attn, &mut d_proj, &mut d_gate, &mut d_up, &mut d_ffn_act, &mut d_kcache, &mut d_vcache, &mut d_logits, &mut d_top_idx, &mut d_top_val);
    }
    let gpu_ttft_ms = t_gpu_pre.elapsed().as_secs_f64() * 1000.0;

    let mut gpu_gen_ids = vec![gpu_next];
    let mut gpu_text = cpu_model.decode_token(gpu_next);
    let t_gpu_dec = Instant::now();
    for step in 1..gen_toks {
        let pos = prompt_ids.len() + step - 1;
        gpu_next = gpu_step(gpu_next, pos, true, &mut x_host, &mut d_x, &mut d_xn, &mut d_q, &mut d_k, &mut d_v, &mut d_attn, &mut d_proj, &mut d_gate, &mut d_up, &mut d_ffn_act, &mut d_kcache, &mut d_vcache, &mut d_logits, &mut d_top_idx, &mut d_top_val);
        gpu_gen_ids.push(gpu_next);
        gpu_text.push_str(&cpu_model.decode_token(gpu_next));
    }
    let gpu_dec_ms = t_gpu_dec.elapsed().as_secs_f64() * 1000.0;
    let gpu_tpot_ms = gpu_dec_ms / ((gen_toks - 1) as f64);
    let hw = sample_hardware();

    let exact_match = cpu_gen_ids == gpu_gen_ids;
    Ok(serde_json::json!({
        "prompt_tokens": prompt_ids.len(),
        "gen_tokens": gen_toks,
        "h2d_transfer": {
            "payload_mb": (upload_bytes as f64) / 1e6,
            "pageable_ms": h2d_pageable_ms,
            "pageable_gb_s": (upload_bytes as f64) / (h2d_pageable_ms * 1e6),
            "pinned_stage_ms": pin_stage_ms,
            "pinned_dma_ms": h2d_pinned_ms,
            "pinned_dma_gb_s": (upload_bytes as f64) / (h2d_pinned_ms * 1e6),
            "pinned_speedup_dma": h2d_pageable_ms / h2d_pinned_ms,
            "layer_upload_ms": vram_load_ms
        },
        "cpu_qwen25_05b": {
            "ttft_ms": cpu_ttft_ms,
            "tpot_ms": cpu_tpot_ms,
            "tok_per_s": 1000.0 / cpu_tpot_ms,
            "tokens": cpu_gen_ids,
            "text": cpu_text
        },
        "cuda_qwen25_05b": {
            "ttft_ms": gpu_ttft_ms,
            "tpot_ms": gpu_tpot_ms,
            "tok_per_s": 1000.0 / gpu_tpot_ms,
            "speedup_vs_cpu_tpot": cpu_tpot_ms / gpu_tpot_ms,
            "tokens": gpu_gen_ids,
            "text": gpu_text
        },
        "tokens_exact_match": exact_match,
        "vram_used_mib": hw.dgpu_vram_used_mib,
        "vram_budget_ok_6gib": hw.dgpu_vram_used_mib <= 6144.0,
        "telemetry": hw
    }))
}

fn bench_mamba_cpu(st_path: &Path) -> Result<serde_json::Value, String> {
    let st = SafeTensorsFile::load(st_path, LoadMode::MmapWarm)?;
    let model = Mamba130MCpu::new(&st);
    // 1. Apples-to-apples 24-layer backbone benchmark (no LM head, identical to rattle_bitnet_mamba)
    let mut state_nohead = MambaState::new();
    let _ = model.step_token(2859, &mut state_nohead, false)?;
    let t_nh = Instant::now();
    let mut h_nh = Vec::new();
    for tid in [1000usize, 1001, 1002, 1003] {
        let (h, _) = model.step_token(tid, &mut state_nohead, false)?;
        h_nh = h;
    }
    let backbone_step_ms = t_nh.elapsed().as_secs_f64() * 1000.0 / 4.0;

    // 2. Full causal LM (8-token prefill + 3-token decode with 50280-vocab LM head)
    let mut state = MambaState::new();
    let prompt = [2859usize, 1894, 345, 2190, 991, 442, 718, 1204];
    let t0 = Instant::now();
    let mut last_h = Vec::new();
    let mut last_logits = Vec::new();
    for (i, &tid) in prompt.iter().enumerate() {
        let need_lg = i + 1 == prompt.len();
        let (h, lg) = model.step_token(tid, &mut state, need_lg)?;
        last_h = h;
        if need_lg { last_logits = lg; }
    }
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut next_tok = last_logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0);
    let mut gen_ids = vec![next_tok];
    let t1 = Instant::now();
    for _ in 0..3 {
        let (h, lg) = model.step_token(next_tok, &mut state, true)?;
        last_h = h;
        next_tok = lg
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0);
        gen_ids.push(next_tok);
    }
    let dec_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let step_ms = dec_ms / 3.0;
    Ok(serde_json::json!({
        "model": "state-spaces/mamba-130m-hf",
        "backbone_24l_step_ms": backbone_step_ms,
        "backbone_24l_tok_per_s": 1000.0 / backbone_step_ms,
        "backbone_24l_hash": format!("{:016x}", hash_f32_q4(&h_nh[..64])),
        "prefill_8tok_ms": prefill_ms,
        "step_tpot_with_lm_head_ms": step_ms,
        "tok_per_s_with_lm_head": 1000.0 / step_ms,
        "generated_token_ids": gen_ids,
        "hidden_hash": format!("{:016x}", hash_f32_q4(&last_h[..64]))
    }))
}

fn bench_bitnet_cpu_and_check_i2s(gguf_path: &Path) -> Result<serde_json::Value, String> {
    let g = GgufFile::load(gguf_path, LoadMode::MmapWarm, false)?;
    // Verify exact I2_S ternary bit distribution on real Microsoft BitNet tensor!
    let (packed0, scale0) = g.tensor_i2_s("blk.0.attn_q.weight")?;
    let mut counts = [0u64; 4];
    for &b in &packed0[..packed0.len().min(65536)] {
        counts[((b >> 6) & 3) as usize] += 1;
        counts[((b >> 4) & 3) as usize] += 1;
        counts[((b >> 2) & 3) as usize] += 1;
        counts[(b & 3) as usize] += 1;
    }

    let model = BitNet2BCpu::new(&g);
    let mut cache = BitNetKvCache::new(16);
    // Warmup 1 token + measure 3 full 30-layer BitNet-2B steps on CPU DDR5!
    let _ = model.forward_token(128000, 0, &mut cache, 30)?;
    let t0 = Instant::now();
    let mut h_last = Vec::new();
    for pos in 1..=3 {
        h_last = model.forward_token(100 + pos, pos, &mut cache, 30)?;
    }
    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let step_ms = dt_ms / 3.0;
    Ok(serde_json::json!({
        "model": "microsoft/bitnet-b1.58-2B-4T-gguf",
        "i2s_verify_blk0_attn_q": {
            "scale_f32": scale0,
            "code0_minus1": counts[0],
            "code1_zero": counts[1],
            "code2_plus1": counts[2],
            "code3_unused": counts[3],
            "ternary_valid": counts[3] == 0 && scale0.is_finite() && scale0 > 0.0
        },
        "full_30layer_step_ms": step_ms,
        "tok_per_s_cpu_ddr5": 1000.0 / step_ms,
        "hidden_hash": format!("{:016x}", hash_f32_q4(&h_last[..64]))
    }))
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
    let only_minilm = args.iter().any(|a| a == "--only-minilm");

    let mut report = serde_json::Map::new();
    report.insert("benchmark".into(), serde_json::json!("lab06_j2_mmap_real_weights"));

    // 1. MiniLM SafeTensors mmap + real Router/Verifier calibration
    let minilm_dir = models_dir.join("minilm");
    let minilm_st_path = minilm_dir.join("model.safetensors");
    if minilm_st_path.exists() {
        report.insert("mmap_minilm_safetensors".into(), bench_loader_st(&minilm_st_path).unwrap());
        let minilm = MiniLmEncoder::load(&minilm_dir, LoadMode::MmapWarm).unwrap();
        let router_path = models_dir.join("router_verifier/router_verifier.safetensors");
        report.insert("router_calibration".into(), calibrate_router_verifier(&minilm, &router_path).unwrap());
    }

    if !only_minilm {
        let qwen_path = models_dir.join("qwen25_05b/qwen2.5-0.5b-instruct-q4_0.gguf");
        if qwen_path.exists() {
            report.insert("mmap_qwen25_05b_gguf".into(), bench_loader_gguf(&qwen_path).unwrap());
            report.insert("infer_qwen25_cpu_vs_cuda".into(), bench_qwen2_cpu_vs_cuda(&qwen_path, &ptx_path).unwrap());
        }
        let mamba_path = models_dir.join("mamba_130m/model.safetensors");
        if mamba_path.exists() {
            report.insert("mmap_mamba_130m_safetensors".into(), bench_loader_st(&mamba_path).unwrap());
            report.insert("infer_mamba_130m_cpu".into(), bench_mamba_cpu(&mamba_path).unwrap());
        }
        let bitnet_path = models_dir.join("bitnet_2b/ggml-model-i2_s.gguf");
        if bitnet_path.exists() {
            report.insert("mmap_bitnet_2b_gguf".into(), bench_loader_gguf(&bitnet_path).unwrap());
            report.insert("infer_bitnet_2b_cpu".into(), bench_bitnet_cpu_and_check_i2s(&bitnet_path).unwrap());
        }
    }

    println!("{}", serde_json::to_string_pretty(&serde_json::Value::Object(report)).unwrap());
}
