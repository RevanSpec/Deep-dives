// LAB-03 Piste C - EX10 : KV-Cache Pagine (PagedAttention) & Continuous Batching (Rust + CUDA NVRTC)
// Modes : cuda_paged (allocateur de pages natif Rust + kernels PagedAttention GQA 4:1 SRAM/registres)

use cudarc::driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use half::f16;
use std::time::Instant;

const N_LAYERS: usize = 24;
const N_Q_HEADS: usize = 32;
const N_KV_HEADS: usize = 8;
const GQA_RATIO: usize = N_Q_HEADS / N_KV_HEADS;
const HEAD_DIM: usize = 128;
const BLOCK_SIZE: usize = 16;
const MAX_SEQ_LEN: usize = 2048;
const TABLE_SIZE: usize = 2048;
const POOL_BLOCKS: usize = 800; // 800 * 1.5 MiB = 1200 MiB pool physique fixe

const REQUESTS_SPEC: [(usize, usize, usize); 32] = [
    (0, 128, 64), (0, 1024, 320), (0, 96, 48), (0, 512, 160),
    (2, 64, 32), (2, 1536, 512), (4, 192, 80), (4, 384, 128),
    (6, 144, 64), (8, 1280, 384), (8, 80, 40), (10, 640, 192),
    (12, 224, 96), (12, 1152, 352), (14, 112, 48), (16, 448, 144),
    (18, 160, 72), (20, 1408, 448), (20, 96, 36), (22, 704, 224),
    (24, 208, 88), (26, 320, 112), (28, 128, 56), (30, 1344, 416),
    (32, 72, 32), (34, 576, 176), (36, 176, 80), (38, 768, 256),
    (40, 240, 96), (44, 480, 160), (48, 136, 64), (52, 608, 208),
];

const CUDA_SRC: &str = r#"
#include <cuda_fp16.h>

extern "C" __global__ void write_kv_paged_f16(
    const __half* __restrict__ k_tab,
    const __half* __restrict__ v_tab,
    __half* __restrict__ k_pool,
    __half* __restrict__ v_pool,
    const int* __restrict__ tab_idx,
    const int* __restrict__ phys_blk,
    const int* __restrict__ blk_off,
    float layer_scale,
    int layer_idx,
    int n_tokens
) {
    int tok_i = blockIdx.x;
    int kv_h = blockIdx.y;
    int d = threadIdx.x;
    if (tok_i >= n_tokens) return;

    int tidx = tab_idx[tok_i];
    int pblk = phys_blk[tok_i];
    int boff = blk_off[tok_i];

    size_t src_off = ((size_t)tidx * 8 + kv_h) * 128 + d;
    size_t dst_off = (((((size_t)layer_idx * 800 + pblk) * 8 + kv_h) * 16) + boff) * 128 + d;

    float kv = __half2float(k_tab[src_off]) * layer_scale;
    float vv = __half2float(v_tab[src_off]) * layer_scale;
    k_pool[dst_off] = __float2half(kv);
    v_pool[dst_off] = __float2half(vv);
}

// Kernel PagedAttention ultra-optimise GQA 4:1 :
// 1 bloc = 128 threads = 4 warps = les 4 tetes Q partageant la MEME tete KV (kvh = blockIdx.y) !
// Charge chaque bloc physique K[16][128] & V[16][128] UNE SEULE FOIS en shared memory via uint4 (16 octets)
// -> reduction 4x des lectures DRAM + 0 sync interne par token (dot product pur warp-shuffle) !
extern "C" __global__ void paged_attention_f16(
    const __half* __restrict__ q_tab,
    const __half* __restrict__ k_pool,
    const __half* __restrict__ v_pool,
    const int* __restrict__ tab_idx,
    const int* __restrict__ block_table,
    const int* __restrict__ ctx_lens,
    const int* __restrict__ req_ids,
    __half* __restrict__ out,
    float* __restrict__ req_sum,
    float* __restrict__ req_l2,
    float layer_scale,
    float inv_sqrt_d,
    int layer_idx,
    int max_blks,
    int pool_blocks,
    int accum_stats
) {
    __shared__ __half sK[16][128]; // 4 KiB
    __shared__ __half sV[16][128]; // 4 KiB

    int b = blockIdx.x;
    int kvh = blockIdx.y;   // 0..7
    int tid = threadIdx.x;  // 0..127
    int wid = tid >> 5;     // 0..3 -> 1 tete Q dans le groupe GQA 4:1
    int lane = tid & 31;    // 0..31 -> 4 dimensions [lane*4 .. lane*4+3]
    int qh = (kvh << 2) + wid;

    int ctx_len = ctx_lens[b];
    int tidx = tab_idx[b];
    size_t q_base = ((size_t)tidx * 32 + qh) * 128 + lane * 4;
    float qsc = layer_scale * inv_sqrt_d;
    float q0 = __half2float(q_tab[q_base + 0]) * qsc;
    float q1 = __half2float(q_tab[q_base + 1]) * qsc;
    float q2 = __half2float(q_tab[q_base + 2]) * qsc;
    float q3 = __half2float(q_tab[q_base + 3]) * qsc;

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    int num_blks = (ctx_len + 15) >> 4;
    size_t base_l = (size_t)layer_idx * (size_t)pool_blocks;

    // 16*128 halfs = 2048 halfs = 256 uint4 -> 2 uint4 par thread (tid et tid+128)
    uint4* sK4 = reinterpret_cast<uint4*>(&sK[0][0]);
    uint4* sV4 = reinterpret_cast<uint4*>(&sV[0][0]);

    for (int lb = 0; lb < num_blks; lb++) {
        int pblk = block_table[b * max_blks + lb];
        int rem = ctx_len - (lb << 4);
        int n_tok = rem < 16 ? rem : 16;

        size_t blk_base = (((base_l + (size_t)pblk) * 8 + (size_t)kvh) * 16) * 128;
        const uint4* gK4 = reinterpret_cast<const uint4*>(k_pool + blk_base);
        const uint4* gV4 = reinterpret_cast<const uint4*>(v_pool + blk_base);
        sK4[tid]       = gK4[tid];
        sK4[tid + 128] = gK4[tid + 128];
        sV4[tid]       = gV4[tid];
        sV4[tid + 128] = gV4[tid + 128];
        __syncthreads();

        int d0 = lane * 4;
        if (n_tok == 16) {
            #pragma unroll
            for (int t = 0; t < 16; t++) {
                const __half2* kr2 = reinterpret_cast<const __half2*>(&sK[t][d0]);
                float2 k01 = __half22float2(kr2[0]);
                float2 k23 = __half22float2(kr2[1]);
                float dot = q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y;
                dot += __shfl_xor_sync(0xffffffff, dot, 16);
                dot += __shfl_xor_sync(0xffffffff, dot, 8);
                dot += __shfl_xor_sync(0xffffffff, dot, 4);
                dot += __shfl_xor_sync(0xffffffff, dot, 2);
                dot += __shfl_xor_sync(0xffffffff, dot, 1);
                float m_new = fmaxf(m_i, dot);
                float alpha = __expf(m_i - m_new);
                float p = __expf(dot - m_new);
                l_i = l_i * alpha + p;
                const __half2* vr2 = reinterpret_cast<const __half2*>(&sV[t][d0]);
                float2 v01 = __half22float2(vr2[0]);
                float2 v23 = __half22float2(vr2[1]);
                a0 = a0 * alpha + p * v01.x;
                a1 = a1 * alpha + p * v01.y;
                a2 = a2 * alpha + p * v23.x;
                a3 = a3 * alpha + p * v23.y;
                m_i = m_new;
            }
        } else {
            for (int t = 0; t < n_tok; t++) {
                const __half2* kr2 = reinterpret_cast<const __half2*>(&sK[t][d0]);
                float2 k01 = __half22float2(kr2[0]);
                float2 k23 = __half22float2(kr2[1]);
                float dot = q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y;
                dot += __shfl_xor_sync(0xffffffff, dot, 16);
                dot += __shfl_xor_sync(0xffffffff, dot, 8);
                dot += __shfl_xor_sync(0xffffffff, dot, 4);
                dot += __shfl_xor_sync(0xffffffff, dot, 2);
                dot += __shfl_xor_sync(0xffffffff, dot, 1);
                float m_new = fmaxf(m_i, dot);
                float alpha = __expf(m_i - m_new);
                float p = __expf(dot - m_new);
                l_i = l_i * alpha + p;
                const __half2* vr2 = reinterpret_cast<const __half2*>(&sV[t][d0]);
                float2 v01 = __half22float2(vr2[0]);
                float2 v23 = __half22float2(vr2[1]);
                a0 = a0 * alpha + p * v01.x;
                a1 = a1 * alpha + p * v01.y;
                a2 = a2 * alpha + p * v23.x;
                a3 = a3 * alpha + p * v23.y;
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    float inv_l = 1.0f / l_i;
    __half h0 = __float2half(a0 * inv_l);
    __half h1 = __float2half(a1 * inv_l);
    __half h2 = __float2half(a2 * inv_l);
    __half h3 = __float2half(a3 * inv_l);
    size_t ob = ((size_t)b * 32 + qh) * 128 + lane * 4;
    out[ob + 0] = h0;
    out[ob + 1] = h1;
    out[ob + 2] = h2;
    out[ob + 3] = h3;

    if (accum_stats) {
        float f0 = __half2float(h0), f1 = __half2float(h1), f2 = __half2float(h2), f3 = __half2float(h3);
        float s1 = f0 + f1 + f2 + f3;
        float s2 = f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
        for (int off = 16; off > 0; off >>= 1) {
            s1 += __shfl_down_sync(0xffffffff, s1, off);
            s2 += __shfl_down_sync(0xffffffff, s2, off);
        }
        if (lane == 0) {
            atomicAdd(&req_sum[req_ids[b]], s1);
            atomicAdd(&req_l2[req_ids[b]], s2);
        }
    }
}
"#;

#[derive(Clone)]
struct SeqState {
    req_id: usize,
    arrive_iter: usize,
    prompt_len: usize,
    target_gen: usize,
    generated: usize,
    blocks: Vec<i32>,
}

impl SeqState {
    fn cur_len(&self) -> usize {
        self.prompt_len + self.generated
    }
}

fn build_tables_host() -> (Vec<f16>, Vec<f16>, Vec<f16>, Vec<f32>) {
    let mut q_tab = vec![f16::ZERO; TABLE_SIZE * N_Q_HEADS * HEAD_DIM];
    let mut k_tab = vec![f16::ZERO; TABLE_SIZE * N_KV_HEADS * HEAD_DIM];
    let mut v_tab = vec![f16::ZERO; TABLE_SIZE * N_KV_HEADS * HEAD_DIM];

    for p in 0..TABLE_SIZE {
        let pf = p as f32;
        for h in 0..N_Q_HEADS {
            let hf = h as f32;
            let base = (p * N_Q_HEADS + h) * HEAD_DIM;
            for d in 0..HEAD_DIM {
                let arg = pf * 0.0173 + hf * 0.131 + (d as f32) * 0.029;
                q_tab[base + d] = f16::from_f32(0.35 * arg.sin() + 0.15 * (arg * 1.7).cos());
            }
        }
        for h in 0..N_KV_HEADS {
            let hf = h as f32;
            let base = (p * N_KV_HEADS + h) * HEAD_DIM;
            for d in 0..HEAD_DIM {
                let df = d as f32;
                let ka = pf * 0.0137 + hf * 0.193 + df * 0.037;
                k_tab[base + d] = f16::from_f32(0.35 * ka.cos() + 0.15 * (ka * 1.3).sin());
                let va = pf * 0.0191 + hf * 0.157 + df * 0.023;
                v_tab[base + d] = f16::from_f32(0.40 * va.sin() - 0.10 * (va * 2.1).cos());
            }
        }
    }
    let layer_scales: Vec<f32> = (0..N_LAYERS)
        .map(|l| f16::from_f32(0.85 + 0.012 * (l as f32)).to_f32())
        .collect();
    (q_tab, k_tab, v_tab, layer_scales)
}

fn verify_paged_vs_contiguous(
    q_tab_h: &[f16],
    k_tab_h: &[f16],
    v_tab_h: &[f16],
    scale0: f32,
    q_tab_d: &CudaSlice<f16>,
    fn_attn: &cudarc::driver::CudaFunction,
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
) -> f32 {
    let test_lens = [17usize, 64, 131, 513];
    let b_sz = test_lens.len();
    let max_blks = (*test_lens.iter().max().unwrap() + BLOCK_SIZE - 1) / BLOCK_SIZE;
    let pool_b = 128usize;
    let mut k_pool_h = vec![f16::ZERO; pool_b * N_KV_HEADS * BLOCK_SIZE * HEAD_DIM];
    let mut v_pool_h = vec![f16::ZERO; pool_b * N_KV_HEADS * BLOCK_SIZE * HEAD_DIM];
    let mut bt_h = vec![0i32; b_sz * max_blks];
    let mut tq_h = vec![0i32; b_sz];
    let mut ctx_h = vec![0i32; b_sz];
    let rids_h = vec![0i32; b_sz];
    let inv_sqrt_d = 1.0f32 / (HEAD_DIM as f32).sqrt();

    let mut ptr = 0usize;
    let mut ref_out = vec![0.0f32; b_sz * N_Q_HEADS * HEAD_DIM];
    for (bi, &len) in test_lens.iter().enumerate() {
        let req_id = bi * 5 + 3;
        ctx_h[bi] = len as i32;
        let q_idx = (req_id * 67 + (len - 1)) % TABLE_SIZE;
        tq_h[bi] = q_idx as i32;

        let n_b = (len + BLOCK_SIZE - 1) / BLOCK_SIZE;
        for lb in 0..n_b {
            let pb = (ptr * 37 + 11) % pool_b;
            ptr += 1;
            bt_h[bi * max_blks + lb] = pb as i32;
            let s0 = lb * BLOCK_SIZE;
            let s1 = len.min(s0 + BLOCK_SIZE);
            for pos in s0..s1 {
                let tidx = (req_id * 67 + pos) % TABLE_SIZE;
                let boff = pos - s0;
                for h in 0..N_KV_HEADS {
                    let src = (tidx * N_KV_HEADS + h) * HEAD_DIM;
                    let dst = ((pb * N_KV_HEADS + h) * BLOCK_SIZE + boff) * HEAD_DIM;
                    for d in 0..HEAD_DIM {
                        k_pool_h[dst + d] = f16::from_f32(k_tab_h[src + d].to_f32() * scale0);
                        v_pool_h[dst + d] = f16::from_f32(v_tab_h[src + d].to_f32() * scale0);
                    }
                }
            }
        }
        // Reference CPU contigue FP32
        for qh in 0..N_Q_HEADS {
            let kvh = qh / GQA_RATIO;
            let q_base = (q_idx * N_Q_HEADS + qh) * HEAD_DIM;
            let mut scores = vec![0.0f32; len];
            let mut m = f32::NEG_INFINITY;
            for pos in 0..len {
                let tidx = (req_id * 67 + pos) % TABLE_SIZE;
                let k_base = (tidx * N_KV_HEADS + kvh) * HEAD_DIM;
                let mut dot = 0.0f32;
                for d in 0..HEAD_DIM {
                    let qv = q_tab_h[q_base + d].to_f32() * scale0 * inv_sqrt_d;
                    let kv = f16::from_f32(k_tab_h[k_base + d].to_f32() * scale0).to_f32();
                    dot += qv * kv;
                }
                scores[pos] = dot;
                if dot > m { m = dot; }
            }
            let mut lsum = 0.0f32;
            for s in &mut scores {
                *s = (*s - m).exp();
                lsum += *s;
            }
            let o_base = (bi * N_Q_HEADS + qh) * HEAD_DIM;
            for pos in 0..len {
                let w = scores[pos] / lsum;
                let tidx = (req_id * 67 + pos) % TABLE_SIZE;
                let v_base = (tidx * N_KV_HEADS + kvh) * HEAD_DIM;
                for d in 0..HEAD_DIM {
                    let vv = f16::from_f32(v_tab_h[v_base + d].to_f32() * scale0).to_f32();
                    ref_out[o_base + d] += w * vv;
                }
            }
        }
    }

    let k_pool_d = stream.clone_htod(&k_pool_h).unwrap();
    let v_pool_d = stream.clone_htod(&v_pool_h).unwrap();
    let tq_d = stream.clone_htod(&tq_h).unwrap();
    let bt_d = stream.clone_htod(&bt_h).unwrap();
    let ctx_d = stream.clone_htod(&ctx_h).unwrap();
    let rids_d = stream.clone_htod(&rids_h).unwrap();
    let mut out_d: CudaSlice<f16> = stream.alloc_zeros(b_sz * N_Q_HEADS * HEAD_DIM).unwrap();
    let mut dummy_s: CudaSlice<f32> = stream.alloc_zeros(b_sz).unwrap();
    let mut dummy_l2: CudaSlice<f32> = stream.alloc_zeros(b_sz).unwrap();

    let cfg = LaunchConfig {
        grid_dim: (b_sz as u32, N_KV_HEADS as u32, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    let l0 = 0i32;
    let mb_i = max_blks as i32;
    let pb_i = pool_b as i32;
    let acc_off = 0i32;
    unsafe {
        stream.launch_builder(fn_attn)
            .arg(q_tab_d).arg(&k_pool_d).arg(&v_pool_d)
            .arg(&tq_d).arg(&bt_d).arg(&ctx_d).arg(&rids_d)
            .arg(&mut out_d).arg(&mut dummy_s).arg(&mut dummy_l2)
            .arg(&scale0).arg(&inv_sqrt_d).arg(&l0).arg(&mb_i).arg(&pb_i).arg(&acc_off)
            .launch(cfg).unwrap();
    }
    let out_h = stream.clone_dtoh(&out_d).unwrap();
    let mut max_diff = 0.0f32;
    let mut max_ref = 1e-6f32;
    for i in 0..ref_out.len() {
        let d = (out_h[i].to_f32() - ref_out[i]).abs();
        if d > max_diff { max_diff = d; }
        if ref_out[i].abs() > max_ref { max_ref = ref_out[i].abs(); }
    }
    max_diff / max_ref
}

struct SimResult {
    total_ms: f64,
    tok_s: f64,
    p50_ms: f64,
    p99_ms: f64,
    useful_vram_pct: f64,
    sched_us: f64,
    preemptions: usize,
    max_batch: usize,
    iters: usize,
    chk_sum: f64,
    chk_l2: f64,
    chk_first: f64,
    chk_last: f64,
}

fn run_simulation(
    q_tab_d: &CudaSlice<f16>,
    k_tab_d: &CudaSlice<f16>,
    v_tab_d: &CudaSlice<f16>,
    k_pool_d: &mut CudaSlice<f16>,
    v_pool_d: &mut CudaSlice<f16>,
    layer_scales: &[f32],
    fn_write: &cudarc::driver::CudaFunction,
    fn_attn: &cudarc::driver::CudaFunction,
    stream: &std::sync::Arc<cudarc::driver::CudaStream>,
) -> SimResult {
    let inv_sqrt_d = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let n_reqs = REQUESTS_SPEC.len();
    let all_reqs: Vec<SeqState> = REQUESTS_SPEC
        .iter()
        .enumerate()
        .map(|(i, &(arr, pl, gl))| SeqState {
            req_id: i,
            arrive_iter: arr,
            prompt_len: pl,
            target_gen: gl,
            generated: 0,
            blocks: Vec::with_capacity(128),
        })
        .collect();

    let mut waiting: Vec<SeqState> = Vec::with_capacity(n_reqs);
    let mut running: Vec<SeqState> = Vec::with_capacity(n_reqs);
    let mut free_blocks: Vec<i32> = (0..POOL_BLOCKS as i32).rev().collect();
    let mut finished_cnt = 0usize;
    let mut next_arrival = 0usize;
    let mut preemptions = 0usize;
    let mut total_gen_tokens = 0usize;
    let mut total_useful_tok_iters = 0usize;
    let mut total_alloc_cap_iters = 0usize;
    let mut max_concurrent = 0usize;
    let mut sched_times_us: Vec<f64> = Vec::with_capacity(1024);
    let mut iter_times_ms: Vec<f64> = Vec::with_capacity(1024);

    let mut out_d: CudaSlice<f16> = stream.alloc_zeros(n_reqs * N_Q_HEADS * HEAD_DIM).unwrap();
    let mut req_sum_d: CudaSlice<f32> = stream.alloc_zeros(n_reqs).unwrap();
    let mut req_l2_d: CudaSlice<f32> = stream.alloc_zeros(n_reqs).unwrap();

    // Buffers pre-alloues sur GPU (evite tout malloc CUDA dans la boucle !)
    let mut pf_tidx_d: CudaSlice<i32> = stream.alloc_zeros(16384).unwrap();
    let mut pf_pblk_d: CudaSlice<i32> = stream.alloc_zeros(16384).unwrap();
    let mut pf_boff_d: CudaSlice<i32> = stream.alloc_zeros(16384).unwrap();
    let mut dec_tidx_d: CudaSlice<i32> = stream.alloc_zeros(n_reqs).unwrap();
    let mut dec_pblk_d: CudaSlice<i32> = stream.alloc_zeros(n_reqs).unwrap();
    let mut dec_boff_d: CudaSlice<i32> = stream.alloc_zeros(n_reqs).unwrap();
    let mut bt_d: CudaSlice<i32> = stream.alloc_zeros(n_reqs * (MAX_SEQ_LEN / BLOCK_SIZE)).unwrap();
    let mut ctx_d: CudaSlice<i32> = stream.alloc_zeros(n_reqs).unwrap();
    let mut rids_d: CudaSlice<i32> = stream.alloc_zeros(n_reqs).unwrap();

    let mut pf_tidx_h: Vec<i32> = Vec::with_capacity(4096);
    let mut pf_pblk_h: Vec<i32> = Vec::with_capacity(4096);
    let mut pf_boff_h: Vec<i32> = Vec::with_capacity(4096);
    let mut dec_tidx_h: Vec<i32> = Vec::with_capacity(n_reqs);
    let mut dec_pblk_h: Vec<i32> = Vec::with_capacity(n_reqs);
    let mut dec_boff_h: Vec<i32> = Vec::with_capacity(n_reqs);
    let mut bt_h: Vec<i32> = Vec::with_capacity(n_reqs * 128);
    let mut ctx_h: Vec<i32> = Vec::with_capacity(n_reqs);
    let mut rids_h: Vec<i32> = Vec::with_capacity(n_reqs);

    stream.synchronize().unwrap();
    let t_total_0 = Instant::now();
    let mut step = 0usize;

    while finished_cnt < n_reqs {
        let t_iter_0 = Instant::now();
        let t_sched_0 = Instant::now();

        while next_arrival < n_reqs && all_reqs[next_arrival].arrive_iter <= step {
            waiting.push(all_reqs[next_arrival].clone());
            next_arrival += 1;
        }

        // Allocation bloc decode + preemption FCFS (identique a Python)
        let mut i = 0usize;
        while i < running.len() {
            let needed = (running[i].cur_len() + 1 + BLOCK_SIZE - 1) / BLOCK_SIZE;
            let mut self_preempted = false;
            while running[i].blocks.len() < needed {
                if let Some(blk) = free_blocks.pop() {
                    running[i].blocks.push(blk);
                } else {
                    let is_self = i == running.len() - 1;
                    let mut victim = running.pop().unwrap();
                    free_blocks.extend(victim.blocks.drain(..));
                    waiting.insert(0, victim);
                    preemptions += 1;
                    if is_self {
                        self_preempted = true;
                        break;
                    }
                }
            }
            if !self_preempted {
                i += 1;
            }
        }

        // Admission
        pf_tidx_h.clear();
        pf_pblk_h.clear();
        pf_boff_h.clear();
        while !waiting.is_empty() {
            let need_toks = waiting[0].cur_len() + 1;
            let need_blks = (need_toks + BLOCK_SIZE - 1) / BLOCK_SIZE;
            let reserve = if running.is_empty() { 0 } else { 2 };
            if free_blocks.len() >= need_blks + reserve {
                let mut cand = waiting.remove(0);
                for _ in 0..need_blks {
                    cand.blocks.push(free_blocks.pop().unwrap());
                }
                let n_pf = cand.cur_len();
                let rid = cand.req_id;
                for pos in 0..n_pf {
                    pf_tidx_h.push(((rid * 67 + pos) % TABLE_SIZE) as i32);
                    pf_pblk_h.push(cand.blocks[pos / BLOCK_SIZE]);
                    pf_boff_h.push((pos % BLOCK_SIZE) as i32);
                }
                running.push(cand);
            } else {
                break;
            }
        }

        let b_sz = running.len();
        if b_sz == 0 {
            step += 1;
            continue;
        }
        if b_sz > max_concurrent {
            max_concurrent = b_sz;
        }

        let max_blks = running.iter().map(|s| s.blocks.len()).max().unwrap();
        dec_tidx_h.clear();
        dec_pblk_h.clear();
        dec_boff_h.clear();
        ctx_h.clear();
        rids_h.clear();
        bt_h.clear();
        bt_h.resize(b_sz * max_blks, 0);

        for (bi, seq) in running.iter().enumerate() {
            let new_pos = seq.cur_len();
            dec_tidx_h.push(((seq.req_id * 67 + new_pos) % TABLE_SIZE) as i32);
            dec_pblk_h.push(seq.blocks[new_pos / BLOCK_SIZE]);
            dec_boff_h.push((new_pos % BLOCK_SIZE) as i32);
            let c_len = new_pos + 1;
            ctx_h.push(c_len as i32);
            rids_h.push(seq.req_id as i32);
            let row = bi * max_blks;
            for (lb, &pb) in seq.blocks.iter().enumerate() {
                bt_h[row + lb] = pb;
            }
            total_useful_tok_iters += c_len;
            total_alloc_cap_iters += seq.blocks.len() * BLOCK_SIZE;
        }

        sched_times_us.push(t_sched_0.elapsed().as_secs_f64() * 1e6);

        // H2D copies (slices stricts, zero allocation GPU)
        let n_pf_tot = pf_tidx_h.len();
        if n_pf_tot > 0 {
            stream.memcpy_htod(&pf_tidx_h, &mut pf_tidx_d.slice_mut(0..n_pf_tot)).unwrap();
            stream.memcpy_htod(&pf_pblk_h, &mut pf_pblk_d.slice_mut(0..n_pf_tot)).unwrap();
            stream.memcpy_htod(&pf_boff_h, &mut pf_boff_d.slice_mut(0..n_pf_tot)).unwrap();
        }
        stream.memcpy_htod(&dec_tidx_h, &mut dec_tidx_d.slice_mut(0..b_sz)).unwrap();
        stream.memcpy_htod(&dec_pblk_h, &mut dec_pblk_d.slice_mut(0..b_sz)).unwrap();
        stream.memcpy_htod(&dec_boff_h, &mut dec_boff_d.slice_mut(0..b_sz)).unwrap();
        stream.memcpy_htod(&bt_h, &mut bt_d.slice_mut(0..b_sz * max_blks)).unwrap();
        stream.memcpy_htod(&ctx_h, &mut ctx_d.slice_mut(0..b_sz)).unwrap();
        stream.memcpy_htod(&rids_h, &mut rids_d.slice_mut(0..b_sz)).unwrap();

        let cfg_pf = LaunchConfig {
            grid_dim: (n_pf_tot as u32, N_KV_HEADS as u32, 1),
            block_dim: (HEAD_DIM as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg_dec = LaunchConfig {
            grid_dim: (b_sz as u32, N_KV_HEADS as u32, 1),
            block_dim: (HEAD_DIM as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let cfg_attn = LaunchConfig {
            grid_dim: (b_sz as u32, N_KV_HEADS as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let n_pf_i = n_pf_tot as i32;
        let b_i = b_sz as i32;
        let mb_i = max_blks as i32;
        let pb_i = POOL_BLOCKS as i32;
        let acc_on = 1i32;

        for l_idx in 0..N_LAYERS {
            let l_i = l_idx as i32;
            let sc = layer_scales[l_idx];
            if n_pf_tot > 0 {
                unsafe {
                    stream.launch_builder(fn_write)
                        .arg(k_tab_d).arg(v_tab_d).arg(&mut *k_pool_d).arg(&mut *v_pool_d)
                        .arg(&pf_tidx_d).arg(&pf_pblk_d).arg(&pf_boff_d)
                        .arg(&sc).arg(&l_i).arg(&n_pf_i)
                        .launch(cfg_pf).unwrap();
                }
            }
            unsafe {
                stream.launch_builder(fn_write)
                    .arg(k_tab_d).arg(v_tab_d).arg(&mut *k_pool_d).arg(&mut *v_pool_d)
                    .arg(&dec_tidx_d).arg(&dec_pblk_d).arg(&dec_boff_d)
                    .arg(&sc).arg(&l_i).arg(&b_i)
                    .launch(cfg_dec).unwrap();
                stream.launch_builder(fn_attn)
                    .arg(q_tab_d).arg(&*k_pool_d).arg(&*v_pool_d)
                    .arg(&dec_tidx_d).arg(&bt_d).arg(&ctx_d).arg(&rids_d)
                    .arg(&mut out_d).arg(&mut req_sum_d).arg(&mut req_l2_d)
                    .arg(&sc).arg(&inv_sqrt_d).arg(&l_i).arg(&mb_i).arg(&pb_i).arg(&acc_on)
                    .launch(cfg_attn).unwrap();
            }
        }

        stream.synchronize().unwrap();
        iter_times_ms.push(t_iter_0.elapsed().as_secs_f64() * 1000.0);

        let mut next_running = Vec::with_capacity(running.len());
        for mut seq in running.drain(..) {
            seq.generated += 1;
            total_gen_tokens += 1;
            if seq.generated >= seq.target_gen {
                free_blocks.extend(seq.blocks.drain(..));
                finished_cnt += 1;
            } else {
                next_running.push(seq);
            }
        }
        running = next_running;
        step += 1;
    }

    let total_ms = t_total_0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(free_blocks.len(), POOL_BLOCKS, "Fuite de blocs KV");

    iter_times_ms.sort_by(|a, b| a.total_cmp(b));
    sched_times_us.sort_by(|a, b| a.total_cmp(b));
    let p50_ms = iter_times_ms[iter_times_ms.len() / 2];
    let p99_ms = iter_times_ms[((iter_times_ms.len() as f64) * 0.99).min((iter_times_ms.len() - 1) as f64) as usize];
    let sched_us = sched_times_us[sched_times_us.len() / 2];

    let sum_h = stream.clone_dtoh(&req_sum_d).unwrap();
    let l2_h = stream.clone_dtoh(&req_l2_d).unwrap();
    let chk_sum: f64 = sum_h.iter().map(|&x| x as f64).sum();
    let chk_l2: f64 = l2_h.iter().map(|&x| x as f64).sum::<f64>().sqrt();

    SimResult {
        total_ms,
        tok_s: (total_gen_tokens as f64) / (total_ms / 1000.0),
        p50_ms,
        p99_ms,
        useful_vram_pct: 100.0 * (total_useful_tok_iters as f64) / (total_alloc_cap_iters.max(1) as f64),
        sched_us,
        preemptions,
        max_batch: max_concurrent,
        iters: iter_times_ms.len(),
        chk_sum,
        chk_l2,
        chk_first: sum_h[0] as f64,
        chk_last: sum_h[n_reqs - 1] as f64,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut warmup = 1usize;
    let mut runs = 1usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--warmup" => { warmup = args[i + 1].parse().unwrap(); i += 2; }
            "--runs" => { runs = args[i + 1].parse().unwrap(); i += 2; }
            _ => { i += 1; }
        }
    }

    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let mut opts = CompileOptions::default();
    opts.arch = Some("sm_86");
    if let Ok(extra) = std::env::var("CUDA_INCLUDE_DIR") {
        if !extra.is_empty() {
            opts.include_paths.push(extra);
        }
    }
    opts.include_paths.push("/home/odin/.venvs/lab02_gpu/lib/python3.14/site-packages/nvidia/cu13/include".to_string());
    opts.include_paths.push("/home/odin/ComfyUI/venv/lib/python3.14/site-packages/nvidia/cu13/include".to_string());
    opts.include_paths.push("/usr/local/cuda/include".to_string());
    let ptx = compile_ptx_with_opts(CUDA_SRC, opts).unwrap();
    let module = ctx.load_module(ptx).unwrap();
    let fn_write = module.load_function("write_kv_paged_f16").unwrap();
    let fn_attn = module.load_function("paged_attention_f16").unwrap();

    let (q_h, k_h, v_h, layer_scales) = build_tables_host();
    let q_tab_d = stream.clone_htod(&q_h).unwrap();
    let k_tab_d = stream.clone_htod(&k_h).unwrap();
    let v_tab_d = stream.clone_htod(&v_h).unwrap();

    let paged_err = verify_paged_vs_contiguous(&q_h, &k_h, &v_h, layer_scales[0], &q_tab_d, &fn_attn, &stream);
    assert!(paged_err < 1e-3, "Echec validation PagedAttention Rust CUDA: {}", paged_err);

    let pool_elems = N_LAYERS * POOL_BLOCKS * N_KV_HEADS * BLOCK_SIZE * HEAD_DIM;
    let mut k_pool_d: CudaSlice<f16> = stream.alloc_zeros(pool_elems).unwrap();
    let mut v_pool_d: CudaSlice<f16> = stream.alloc_zeros(pool_elems).unwrap();

    for _ in 0..warmup {
        let _ = run_simulation(&q_tab_d, &k_tab_d, &v_tab_d, &mut k_pool_d, &mut v_pool_d, &layer_scales, &fn_write, &fn_attn, &stream);
    }
    let mut last: Option<SimResult> = None;
    for _ in 0..runs {
        last = Some(run_simulation(&q_tab_d, &k_tab_d, &v_tab_d, &mut k_pool_d, &mut v_pool_d, &layer_scales, &fn_write, &fn_attn, &stream));
    }
    let r = last.unwrap();
    let vram_mb = (2 * pool_elems * 2 + (q_h.len() + k_h.len() + v_h.len()) * 2) as f64 / (1024.0 * 1024.0);
    let chk = format!("fp:{:.4}:{:.4}:{:.4}:{:.4}", r.chk_sum, r.chk_l2, r.chk_first, r.chk_last);
    println!(
        "RESULT|exercise=ex10_paged_attention|lang=rust_cuda_paged|kernel_ms={:.4}|e2e_ms={:.4}|vram_mb={:.2}|metric_name=tok_s|metric_val={:.2}|checksum={}",
        r.total_ms, r.total_ms, vram_mb, r.tok_s, chk
    );
    println!(
        "EXTRA|tok_s={:.2}|p50_ms={:.3}|p99_ms={:.3}|useful_vram_pct={:.2}|sched_us={:.2}|preemptions={}|oom_capped=0|max_batch={}|iters={}|paged_err={:.2e}",
        r.tok_s, r.p50_ms, r.p99_ms, r.useful_vram_pct, r.sched_us, r.preemptions, r.max_batch, r.iters, paged_err
    );
}
