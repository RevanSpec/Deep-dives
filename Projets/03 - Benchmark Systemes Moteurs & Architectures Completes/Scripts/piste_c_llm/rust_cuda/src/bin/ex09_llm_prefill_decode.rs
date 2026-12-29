// LAB-03 Piste C — EX09 : Transformer Multi-Couches 12L GQA (16Q/4KV) — Prefill vs Decode (KV-Cache)
// Modes : cuda | cuda_cugraph | cpu

use cudarc::cublas::CudaBlas;
use cudarc::driver::{sys, CudaContext, CudaSlice, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use half::f16;
use lab03_piste_c_llm::gemm_f16_acc32;
use rayon::prelude::*;
use std::env;
use std::time::Instant;

const LAYERS: usize = 12;
const D: usize = 1024;
const N_Q: usize = 16;
const N_KV: usize = 4;
const HEAD_DIM: usize = 64;
const KV_DIM: usize = N_KV * HEAD_DIM; // 256
const D_FF: usize = 2816;
const VOCAB: usize = 4096;
const PREFILL_LEN: usize = 1024;
const DECODE_STEPS: usize = 128;
const MAX_SEQ: usize = PREFILL_LEN + DECODE_STEPS; // 1152
const EPS: f32 = 1.0e-5;

const KERNEL_SRC: &str = r#"
#include <cuda_fp16.h>

extern "C" __global__ void embed_lookup_f16(
    const __half* __restrict__ embed,
    const int* __restrict__ tok_ids,
    __half* __restrict__ out,
    int t_len
) {
    int t = blockIdx.x;
    int tx = threadIdx.x;
    if (t >= t_len) return;
    int tid = tok_ids[t];
    size_t sbase = (size_t)tid * 1024;
    size_t dbase = (size_t)t * 1024;
    out[dbase + tx]       = embed[sbase + tx];
    out[dbase + tx + 256] = embed[sbase + tx + 256];
    out[dbase + tx + 512] = embed[sbase + tx + 512];
    out[dbase + tx + 768] = embed[sbase + tx + 768];
}

extern "C" __global__ void rmsnorm_f16(
    const __half* __restrict__ x,
    __half* __restrict__ y
) {
    __shared__ float ssum[256];
    int row = blockIdx.x;
    int tx = threadIdx.x;
    size_t base = (size_t)row * 1024;
    float v0 = __half2float(x[base + tx]);
    float v1 = __half2float(x[base + tx + 256]);
    float v2 = __half2float(x[base + tx + 512]);
    float v3 = __half2float(x[base + tx + 768]);
    ssum[tx] = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) ssum[tx] += ssum[tx + s];
        __syncthreads();
    }
    float ir = rsqrtf(ssum[0] * (1.0f / 1024.0f) + 1.0e-5f);
    y[base + tx]       = __float2half(v0 * ir);
    y[base + tx + 256] = __float2half(v1 * ir);
    y[base + tx + 512] = __float2half(v2 * ir);
    y[base + tx + 768] = __float2half(v3 * ir);
}

// RoPE + ecriture KV-Cache [N_KV, MAX_SEQ, 64] ; lit pos_start depuis un pointeur device (compatible CUDA Graph!)
extern "C" __global__ void rope_kv_write_f16(
    __half* __restrict__ q,
    const __half* __restrict__ k,
    const __half* __restrict__ v,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const __half* __restrict__ cos_tab,
    const __half* __restrict__ sin_tab,
    const int* __restrict__ pos_ptr
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int pair = threadIdx.x; // 0..31
    int pos = pos_ptr[0] + t;
    float cs = __half2float(cos_tab[pos * 32 + pair]);
    float sn = __half2float(sin_tab[pos * 32 + pair]);

    size_t qb = ((size_t)t * 16 + (size_t)h) * 64 + (size_t)(pair * 2);
    float q0 = __half2float(q[qb]);
    float q1 = __half2float(q[qb + 1]);
    q[qb]     = __float2half(q0 * cs - q1 * sn);
    q[qb + 1] = __float2half(q0 * sn + q1 * cs);

    if (h < 4) {
        size_t kvb = ((size_t)t * 4 + (size_t)h) * 64 + (size_t)(pair * 2);
        float k0 = __half2float(k[kvb]);
        float k1 = __half2float(k[kvb + 1]);
        size_t cb = ((size_t)h * 1152 + (size_t)pos) * 64 + (size_t)(pair * 2);
        k_cache[cb]     = __float2half(k0 * cs - k1 * sn);
        k_cache[cb + 1] = __float2half(k0 * sn + k1 * cs);
        v_cache[cb]     = v[kvb];
        v_cache[cb + 1] = v[kvb + 1];
    }
}

// Attention causale GQA Prefill (Flash-tuilee : 4 warps = 4 tokens Q partageant sK[32][64] & sV[32][64] en smem)
extern "C" __global__ void gqa_prefill_attn_f16(
    const __half* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    __half* __restrict__ out
) {
    __shared__ __half sK[32][64];
    __shared__ __half sV[32][64];
    int tid = threadIdx.x; // 0..127 (4 warps)
    int wid = tid >> 5;    // 0..3 -> 1 token Q par warp
    int lane = tid & 31;   // 0..31 -> 2 dimensions (lane, lane+32)
    int t0 = blockIdx.x * 4;
    int t = t0 + wid;
    int h = blockIdx.y;
    int kv_h = h >> 2;
    int max_t = t0 + 3;
    if (max_t >= 1024) max_t = 1023;

    float q0 = 0.0f, q1 = 0.0f;
    size_t qb = ((size_t)t * 16 + (size_t)h) * 64;
    if (t < 1024) {
        q0 = __half2float(q[qb + lane]) * 0.125f;
        q1 = __half2float(q[qb + lane + 32]) * 0.125f;
    }

    float m_i = -1.0e20f;
    float l_i = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    size_t kv_head_base = (size_t)kv_h * 1152 * 64;

    for (int s0 = 0; s0 <= max_t; s0 += 32) {
        int tile_n = (max_t + 1 - s0) < 32 ? (max_t + 1 - s0) : 32;
        // Chargement cooperatif coalescent de 32*64 = 2048 halfs (16 elements/thread = 2 uint4 ou boucle unroll)
        for (int idx = tid; idx < tile_n * 64; idx += 128) {
            int r = idx >> 6;
            int c = idx & 63;
            size_t kb = kv_head_base + (size_t)(s0 + r) * 64 + c;
            sK[r][c] = k_cache[kb];
            sV[r][c] = v_cache[kb];
        }
        __syncthreads();

        if (t < 1024) {
            int lim = (t - s0 + 1) < tile_n ? (t - s0 + 1) : tile_n;
            for (int j = 0; j < lim; j++) {
                float dot = q0 * __half2float(sK[j][lane]) + q1 * __half2float(sK[j][lane + 32]);
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xffffffff, dot, off);
                }
                float m_new = fmaxf(m_i, dot);
                float alpha = expf(m_i - m_new);
                float p = expf(dot - m_new);
                l_i = l_i * alpha + p;
                a0 = a0 * alpha + p * __half2float(sV[j][lane]);
                a1 = a1 * alpha + p * __half2float(sV[j][lane + 32]);
                m_i = m_new;
            }
        }
        __syncthreads();
    }
    if (t < 1024) {
        float inv_l = 1.0f / l_i;
        out[qb + lane]      = __float2half(a0 * inv_l);
        out[qb + lane + 32] = __float2half(a1 * inv_l);
    }
}

// Attention GQA Decode (1 bloc de 128 threads par tete Q -> 2 warps sur les positions, reduction parallele)
extern "C" __global__ void gqa_decode_attn_f16(
    const __half* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    __half* __restrict__ out,
    const int* __restrict__ pos_ptr
) {
    __shared__ float sq[64];
    __shared__ float scores[1152];
    __shared__ float sred[128];
    int h = blockIdx.x;
    int kv_h = h >> 2;
    int tx = threadIdx.x; // 0..127
    int seq_len = pos_ptr[0] + 1;

    if (tx < 64) {
        sq[tx] = __half2float(q[h * 64 + tx]);
    }
    __syncthreads();

    size_t kv_head_base = (size_t)kv_h * 1152 * 64;
    float local_max = -1.0e20f;
    for (int s = tx; s < seq_len; s += 128) {
        const __half* krow = k_cache + kv_head_base + (size_t)s * 64;
        float dot = 0.0f;
        #pragma unroll 8
        for (int d = 0; d < 64; ++d) {
            dot += sq[d] * __half2float(krow[d]);
        }
        float sc = dot * 0.125f;
        scores[s] = sc;
        local_max = fmaxf(local_max, sc);
    }
    sred[tx] = local_max;
    __syncthreads();
    for (int r = 64; r > 0; r >>= 1) {
        if (tx < r) sred[tx] = fmaxf(sred[tx], sred[tx + r]);
        __syncthreads();
    }
    float gmax = sred[0];
    __syncthreads();

    float local_sum = 0.0f;
    for (int s = tx; s < seq_len; s += 128) {
        float w = expf(scores[s] - gmax);
        scores[s] = w;
        local_sum += w;
    }
    sred[tx] = local_sum;
    __syncthreads();
    for (int r = 64; r > 0; r >>= 1) {
        if (tx < r) sred[tx] += sred[tx + r];
        __syncthreads();
    }
    float inv_sum = 1.0f / sred[0];
    __syncthreads();

    if (tx < 64) {
        float acc = 0.0f;
        for (int s = 0; s < seq_len; ++s) {
            acc += scores[s] * __half2float(v_cache[kv_head_base + (size_t)s * 64 + tx]);
        }
        out[h * 64 + tx] = __float2half(acc * inv_sum);
    }
}

extern "C" __global__ void swiglu_f16(
    const __half* __restrict__ g,
    const __half* __restrict__ u,
    __half* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gv = __half2float(g[i]);
        float uv = __half2float(u[i]);
        out[i] = __float2half((gv / (1.0f + expf(-gv))) * uv);
    }
}

extern "C" __global__ void add_residual_f16(
    __half* __restrict__ x,
    const __half* __restrict__ y,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = __float2half(__half2float(x[i]) + __half2float(y[i]));
    }
}

extern "C" __global__ void argmax_vocab_f16(
    const __half* __restrict__ logits,
    int* __restrict__ out_tok
) {
    __shared__ float sval[256];
    __shared__ int sidx[256];
    int tx = threadIdx.x;
    float best_v = -1.0e20f;
    int best_i = 0;
    for (int i = tx; i < 4096; i += 256) {
        float v = __half2float(logits[i]);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    sval[tx] = best_v;
    sidx[tx] = best_i;
    __syncthreads();
    for (int r = 128; r > 0; r >>= 1) {
        if (tx < r) {
            if (sval[tx + r] > sval[tx] || (sval[tx + r] == sval[tx] && sidx[tx + r] < sidx[tx])) {
                sval[tx] = sval[tx + r];
                sidx[tx] = sidx[tx + r];
            }
        }
        __syncthreads();
    }
    if (tx == 0) out_tok[0] = sidx[0];
}
"#;

fn gen_f16_vec(n: usize, mul: u32, seed_off: u32, scale: f32) -> Vec<f16> {
    let mut v = Vec::with_capacity(n);
    for i in 0..n {
        let idx = (i as u32).wrapping_add(seed_off);
        let val = (((idx.wrapping_mul(mul) >> 24) as i32 - 128) as f32) * scale;
        v.push(f16::from_f32(val));
    }
    v
}

struct HostModel {
    embed: Vec<f16>,
    lm_head: Vec<f16>,
    layers: Vec<HostLayer>,
    cos: Vec<f16>,
    sin: Vec<f16>,
    prompt: Vec<i32>,
}

struct HostLayer {
    wq: Vec<f16>,
    wk: Vec<f16>,
    wv: Vec<f16>,
    wo: Vec<f16>,
    wg: Vec<f16>,
    wu: Vec<f16>,
    wd: Vec<f16>,
}

fn build_host_model() -> HostModel {
    let mut embed_f32: Vec<f32> = gen_f16_vec(VOCAB * D, 2654435761, 17, 0.004)
        .into_iter()
        .map(|h| h.to_f32())
        .collect();
    for v in 0..VOCAB {
        embed_f32[v * D + (v % D)] += 0.35;
        embed_f32[v * D + ((v * 7 + 13) % D)] -= 0.20;
    }
    let embed: Vec<f16> = embed_f32.into_iter().map(f16::from_f32).collect();

    let mut lm_f32: Vec<f32> = gen_f16_vec(D * VOCAB, 2246822519, 31, 0.002)
        .into_iter()
        .map(|h| h.to_f32())
        .collect();
    for v in 0..VOCAB {
        lm_f32[((v * 3 + 5) % D) * VOCAB + v] += 0.45;
        lm_f32[(((v / D) * 197 + v * 11 + 29) % D) * VOCAB + v] += 0.35;
    }
    let lm_head: Vec<f16> = lm_f32.into_iter().map(f16::from_f32).collect();

    let mut layers = Vec::with_capacity(LAYERS);
    for l in 0..LAYERS {
        let off = (l * 9973) as u32;
        layers.push(HostLayer {
            wq: gen_f16_vec(D * D, 2654435761, off + 101, 0.00022),
            wk: gen_f16_vec(D * KV_DIM, 2246822519, off + 211, 0.00022),
            wv: gen_f16_vec(D * KV_DIM, 3266489917, off + 307, 0.00022),
            wo: gen_f16_vec(D * D, 668265263, off + 401, 0.00022),
            wg: gen_f16_vec(D * D_FF, 374761393, off + 503, 0.00018),
            wu: gen_f16_vec(D * D_FF, 1597334677, off + 601, 0.00018),
            wd: gen_f16_vec(D_FF * D, 2869860233, off + 701, 0.00018),
        });
    }

    let half_hd = HEAD_DIM / 2;
    let mut cos = vec![f16::ZERO; MAX_SEQ * half_hd];
    let mut sin = vec![f16::ZERO; MAX_SEQ * half_hd];
    let inv_freq: Vec<f64> = (0..half_hd)
        .map(|k| 10000.0f64.powf(-(2.0 * k as f64) / (HEAD_DIM as f64)))
        .collect();
    for pos in 0..MAX_SEQ {
        for k in 0..half_hd {
            let ang = (pos as f64) * inv_freq[k];
            cos[pos * half_hd + k] = f16::from_f32(ang.cos() as f32);
            sin[pos * half_hd + k] = f16::from_f32(ang.sin() as f32);
        }
    }
    let prompt: Vec<i32> = (0..PREFILL_LEN).map(|i| ((i * 131 + 17) % VOCAB) as i32).collect();
    HostModel { embed, lm_head, layers, cos, sin, prompt }
}

// Baseline CPU multi-thread (rayon)
fn run_cpu_baseline(hm: &HostModel) {
    let to_f32 = |v: &[f16]| -> Vec<f32> { v.iter().map(|&h| h.to_f32()).collect() };
    let embed = to_f32(&hm.embed);
    let lm_head = to_f32(&hm.lm_head);
    let cos = to_f32(&hm.cos);
    let sin = to_f32(&hm.sin);

    // Transpose poids [in, out] -> [out, in] pour GEMV/GEMM cache-friendly en CPU
    let transpose = |m: &[f16], r: usize, c: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; r * c];
        for i in 0..r {
            for j in 0..c {
                out[j * r + i] = m[i * c + j].to_f32();
            }
        }
        out
    };
    struct CpuLayer {
        wq_t: Vec<f32>, wk_t: Vec<f32>, wv_t: Vec<f32>, wo_t: Vec<f32>,
        wg_t: Vec<f32>, wu_t: Vec<f32>, wd_t: Vec<f32>,
    }
    let layers: Vec<CpuLayer> = hm.layers.iter().map(|l| CpuLayer {
        wq_t: transpose(&l.wq, D, D),
        wk_t: transpose(&l.wk, D, KV_DIM),
        wv_t: transpose(&l.wv, D, KV_DIM),
        wo_t: transpose(&l.wo, D, D),
        wg_t: transpose(&l.wg, D, D_FF),
        wu_t: transpose(&l.wu, D, D_FF),
        wd_t: transpose(&l.wd, D_FF, D),
    }).collect();
    let lm_head_t = transpose(&hm.lm_head, D, VOCAB);
    let _ = lm_head;

    let matmul_bt = |a: &[f32], b_t: &[f32], m: usize, n: usize, k: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; m * n];
        if m == 1 {
            out.par_iter_mut().enumerate().for_each(|(j, dst)| {
                let row = &b_t[j * k..(j + 1) * k];
                let mut acc = 0.0f32;
                for p in 0..k { acc += a[p] * row[p]; }
                *dst = acc;
            });
        } else {
            out.par_chunks_mut(n).enumerate().for_each(|(i, out_row)| {
                let a_row = &a[i * k..(i + 1) * k];
                for j in 0..n {
                    let b_row = &b_t[j * k..(j + 1) * k];
                    let mut acc = 0.0f32;
                    for p in 0..k { acc += a_row[p] * b_row[p]; }
                    out_row[j] = acc;
                }
            });
        }
        out
    };

    let rmsnorm = |x: &[f32], t_len: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; t_len * D];
        for t in 0..t_len {
            let s = &x[t * D..(t + 1) * D];
            let ss: f32 = s.iter().map(|&v| v * v).sum();
            let ir = 1.0f32 / (ss / (D as f32) + EPS).sqrt();
            let d = &mut out[t * D..(t + 1) * D];
            for i in 0..D { d[i] = s[i] * ir; }
        }
        out
    };

    let mut k_caches = vec![vec![0.0f32; N_KV * MAX_SEQ * HEAD_DIM]; LAYERS];
    let mut v_caches = vec![vec![0.0f32; N_KV * MAX_SEQ * HEAD_DIM]; LAYERS];

    let apply_rope = |vec: &mut [f32], t_len: usize, heads: usize, pos_start: usize| {
        for t in 0..t_len {
            let pos = pos_start + t;
            let c_row = &cos[pos * 32..(pos + 1) * 32];
            let s_row = &sin[pos * 32..(pos + 1) * 32];
            for h in 0..heads {
                let base = (t * heads + h) * HEAD_DIM;
                for p in 0..32 {
                    let x0 = vec[base + p * 2];
                    let x1 = vec[base + p * 2 + 1];
                    vec[base + p * 2] = x0 * c_row[p] - x1 * s_row[p];
                    vec[base + p * 2 + 1] = x0 * s_row[p] + x1 * c_row[p];
                }
            }
        }
    };

    let forward = |x_init: Vec<f32>, t_len: usize, pos_start: usize, k_caches: &mut [Vec<f32>], v_caches: &mut [Vec<f32>]| -> Vec<f32> {
        let mut x = x_init;
        for l in 0..LAYERS {
            let lp = &layers[l];
            let h = rmsnorm(&x, t_len);
            let mut q = matmul_bt(&h, &lp.wq_t, t_len, D, D);
            let mut k = matmul_bt(&h, &lp.wk_t, t_len, KV_DIM, D);
            let v = matmul_bt(&h, &lp.wv_t, t_len, KV_DIM, D);
            apply_rope(&mut q, t_len, N_Q, pos_start);
            apply_rope(&mut k, t_len, N_KV, pos_start);
            for t in 0..t_len {
                let pos = pos_start + t;
                for kh in 0..N_KV {
                    let dst = (kh * MAX_SEQ + pos) * HEAD_DIM;
                    let src = (t * N_KV + kh) * HEAD_DIM;
                    k_caches[l][dst..dst + HEAD_DIM].copy_from_slice(&k[src..src + HEAD_DIM]);
                    v_caches[l][dst..dst + HEAD_DIM].copy_from_slice(&v[src..src + HEAD_DIM]);
                }
            }
            let mut attn = vec![0.0f32; t_len * D];
            attn.par_chunks_mut(D).enumerate().for_each(|(t, arow)| {
                let cur_seq = pos_start + t + 1;
                let mut scores = vec![0.0f32; cur_seq];
                for qh in 0..N_Q {
                    let kh = qh / 4;
                    let qv = &q[(t * N_Q + qh) * HEAD_DIM..(t * N_Q + qh + 1) * HEAD_DIM];
                    let kb_base = kh * MAX_SEQ * HEAD_DIM;
                    let mut mmax = -1e20f32;
                    for s in 0..cur_seq {
                        let kv = &k_caches[l][kb_base + s * HEAD_DIM..kb_base + (s + 1) * HEAD_DIM];
                        let mut dot = 0.0f32;
                        for d in 0..HEAD_DIM { dot += qv[d] * kv[d]; }
                        let sc = dot * 0.125;
                        scores[s] = sc;
                        if sc > mmax { mmax = sc; }
                    }
                    let mut lsum = 0.0f32;
                    for s in 0..cur_seq { scores[s] = (scores[s] - mmax).exp(); lsum += scores[s]; }
                    let inv = 1.0f32 / lsum;
                    let out_h = &mut arow[qh * HEAD_DIM..(qh + 1) * HEAD_DIM];
                    for d in 0..HEAD_DIM { out_h[d] = 0.0; }
                    for s in 0..cur_seq {
                        let w = scores[s] * inv;
                        let vv = &v_caches[l][kb_base + s * HEAD_DIM..kb_base + (s + 1) * HEAD_DIM];
                        for d in 0..HEAD_DIM { out_h[d] += w * vv[d]; }
                    }
                }
            });
            let o = matmul_bt(&attn, &lp.wo_t, t_len, D, D);
            for i in 0..x.len() { x[i] += o[i]; }

            let h2 = rmsnorm(&x, t_len);
            let mut g = matmul_bt(&h2, &lp.wg_t, t_len, D_FF, D);
            let u = matmul_bt(&h2, &lp.wu_t, t_len, D_FF, D);
            for i in 0..g.len() { g[i] = (g[i] / (1.0 + (-g[i]).exp())) * u[i]; }
            let ff = matmul_bt(&g, &lp.wd_t, t_len, D, D_FF);
            for i in 0..x.len() { x[i] += ff[i]; }
        }
        let last = rmsnorm(&x[(t_len - 1) * D..], 1);
        matmul_bt(&last, &lm_head_t, 1, VOCAB, D)
    };

    let t_p = Instant::now();
    let mut x0 = Vec::with_capacity(PREFILL_LEN * D);
    for &tid in &hm.prompt {
        let base = (tid as usize) * D;
        x0.extend_from_slice(&embed[base..base + D]);
    }
    let first_logits = forward(x0, PREFILL_LEN, 0, &mut k_caches, &mut v_caches);
    let mut cur_tok = first_logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
    let ttft_ms = t_p.elapsed().as_secs_f64() * 1000.0;

    let mut generated = vec![cur_tok];
    let mut last_logits = first_logits;
    let t_d = Instant::now();
    for step in 0..DECODE_STEPS {
        let pos = PREFILL_LEN + step;
        let xtok = embed[cur_tok * D..(cur_tok + 1) * D].to_vec();
        last_logits = forward(xtok, 1, pos, &mut k_caches, &mut v_caches);
        cur_tok = last_logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        generated.push(cur_tok);
    }
    let decode_ms = t_d.elapsed().as_secs_f64() * 1000.0;
    let tpot_ms = decode_ms / (DECODE_STEPS as f64);
    let tok_s = 1000.0 / tpot_ms;

    let weight_bytes = (LAYERS * (D * D * 2 + D * KV_DIM * 2 + D * D_FF * 3) + D * VOCAB) * 4;
    let eff_gbs = (weight_bytes as f64) / (tpot_ms * 1e6);

    let mut tok_hash: u64 = 0xCBF29CE484222325;
    for &tid in &generated {
        tok_hash = (tok_hash ^ (tid as u64)).wrapping_mul(0x100000001B3);
    }
    let l2 = last_logits.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
    let top_v = last_logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;

    println!(
        "EXTRA|ttft_ms={:.3}|tpot_ms={:.4}|tok_s={:.2}|eff_gbs={:.2}|cold_compile_s=0.0000|tok_hash={}",
        ttft_ms, tpot_ms, tok_s, eff_gbs, tok_hash & 0xFFFF_FFFF
    );
    println!(
        "RESULT|exercise=ex09_llm_prefill_decode|lang=rust_cpu|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb=0.00|metric_name=tok/s|metric_val={:.2}|checksum=fp:{:.1}:{:.4}:{:.5}:{:.1}:{:.1}",
        tpot_ms, ttft_ms + decode_ms, tok_s, (tok_hash & 0xFFFF_FFFF) as f64, l2, top_v, generated[0] as f64, generated[generated.len() - 1] as f64
    );
}

struct GpuLayer {
    wq: CudaSlice<f16>,
    wk: CudaSlice<f16>,
    wv: CudaSlice<f16>,
    wo: CudaSlice<f16>,
    wg: CudaSlice<f16>,
    wu: CudaSlice<f16>,
    wd: CudaSlice<f16>,
    k_cache: CudaSlice<f16>,
    v_cache: CudaSlice<f16>,
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut mode = "cuda_cugraph".to_string(); // cuda | cuda_cugraph | cpu
    let mut ai = 1;
    while ai < args.len() {
        if args[ai] == "--mode" && ai + 1 < args.len() {
            mode = args[ai + 1].clone();
            ai += 2;
        } else {
            ai += 1;
        }
    }

    let hm = build_host_model();
    if mode == "cpu" {
        run_cpu_baseline(&hm);
        return;
    }
    let use_graph = mode == "cuda_cugraph";

    let ctx = CudaContext::new(0).expect("CUDA init");
    unsafe { ctx.disable_event_tracking() };
    let stream = ctx.new_stream().expect("stream");
    let blas = CudaBlas::new(stream.clone()).expect("cuBLAS");

    let t_cold = Instant::now();
    let mut inc_paths = vec![
        "/usr/include".to_string(),
        "/home/odin/.venvs/lab02_gpu/lib/python3.14/site-packages/nvidia/cu13/include".to_string(),
        "/home/odin/ComfyUI/venv/lib/python3.14/site-packages/nvidia/cu13/include".to_string(),
        "/usr/local/cuda/include".to_string(),
    ];
    if let Ok(extra) = std::env::var("CUDA_INCLUDE_DIR") {
        if !extra.is_empty() {
            inc_paths.insert(0, extra);
        }
    }
    let opts = CompileOptions {
        arch: Some("sm_86"),
        include_paths: inc_paths,
        ..Default::default()
    };
    let ptx = compile_ptx_with_opts(KERNEL_SRC, opts).expect("NVRTC");
    let module = ctx.load_module(ptx).expect("module");
    let f_embed = module.load_function("embed_lookup_f16").unwrap();
    let f_rms = module.load_function("rmsnorm_f16").unwrap();
    let f_rope_kv = module.load_function("rope_kv_write_f16").unwrap();
    let f_prefill_attn = module.load_function("gqa_prefill_attn_f16").unwrap();
    let f_decode_attn = module.load_function("gqa_decode_attn_f16").unwrap();
    let f_swiglu = module.load_function("swiglu_f16").unwrap();
    let f_res = module.load_function("add_residual_f16").unwrap();
    let f_argmax = module.load_function("argmax_vocab_f16").unwrap();
    let mut cold_compile_s = t_cold.elapsed().as_secs_f64();

    let d_embed = stream.clone_htod(&hm.embed).unwrap();
    let d_lm = stream.clone_htod(&hm.lm_head).unwrap();
    let d_cos = stream.clone_htod(&hm.cos).unwrap();
    let d_sin = stream.clone_htod(&hm.sin).unwrap();
    let d_prompt = stream.clone_htod(&hm.prompt).unwrap();

    let mut glayers: Vec<GpuLayer> = Vec::with_capacity(LAYERS);
    for l in &hm.layers {
        glayers.push(GpuLayer {
            wq: stream.clone_htod(&l.wq).unwrap(),
            wk: stream.clone_htod(&l.wk).unwrap(),
            wv: stream.clone_htod(&l.wv).unwrap(),
            wo: stream.clone_htod(&l.wo).unwrap(),
            wg: stream.clone_htod(&l.wg).unwrap(),
            wu: stream.clone_htod(&l.wu).unwrap(),
            wd: stream.clone_htod(&l.wd).unwrap(),
            k_cache: stream.alloc_zeros::<f16>(N_KV * MAX_SEQ * HEAD_DIM).unwrap(),
            v_cache: stream.alloc_zeros::<f16>(N_KV * MAX_SEQ * HEAD_DIM).unwrap(),
        });
    }

    // Tampons Prefill (T = 1024)
    let mut d_xp = stream.alloc_zeros::<f16>(PREFILL_LEN * D).unwrap();
    let mut d_hp = stream.alloc_zeros::<f16>(PREFILL_LEN * D).unwrap();
    let mut d_qp = stream.alloc_zeros::<f16>(PREFILL_LEN * D).unwrap();
    let mut d_kp = stream.alloc_zeros::<f16>(PREFILL_LEN * KV_DIM).unwrap();
    let mut d_vp = stream.alloc_zeros::<f16>(PREFILL_LEN * KV_DIM).unwrap();
    let mut d_ap = stream.alloc_zeros::<f16>(PREFILL_LEN * D).unwrap();
    let mut d_gp = stream.alloc_zeros::<f16>(PREFILL_LEN * D_FF).unwrap();
    let mut d_up = stream.alloc_zeros::<f16>(PREFILL_LEN * D_FF).unwrap();
    let mut d_mp = stream.alloc_zeros::<f16>(PREFILL_LEN * D_FF).unwrap();
    let d_pos0 = stream.clone_htod(&[0i32]).unwrap();

    // Tampons Decode (T = 1, fixes pour CUDA Graph !)
    let mut d_tok = stream.clone_htod(&[0i32]).unwrap();
    let mut d_pos = stream.clone_htod(&[PREFILL_LEN as i32]).unwrap();
    let mut d_xd = stream.alloc_zeros::<f16>(D).unwrap();
    let mut d_hd = stream.alloc_zeros::<f16>(D).unwrap();
    let mut d_qd = stream.alloc_zeros::<f16>(D).unwrap();
    let mut d_kd = stream.alloc_zeros::<f16>(KV_DIM).unwrap();
    let mut d_vd = stream.alloc_zeros::<f16>(KV_DIM).unwrap();
    let mut d_ad = stream.alloc_zeros::<f16>(D).unwrap();
    let mut d_od = stream.alloc_zeros::<f16>(D).unwrap();
    let mut d_gd = stream.alloc_zeros::<f16>(D_FF).unwrap();
    let mut d_ud = stream.alloc_zeros::<f16>(D_FF).unwrap();
    let mut d_md = stream.alloc_zeros::<f16>(D_FF).unwrap();
    let mut d_logits = stream.alloc_zeros::<f16>(VOCAB).unwrap();

    let run_prefill = |glayers: &mut [GpuLayer],
                       d_xp: &mut CudaSlice<f16>, d_hp: &mut CudaSlice<f16>, d_qp: &mut CudaSlice<f16>,
                       d_kp: &mut CudaSlice<f16>, d_vp: &mut CudaSlice<f16>, d_ap: &mut CudaSlice<f16>,
                       d_gp: &mut CudaSlice<f16>, d_up: &mut CudaSlice<f16>, d_mp: &mut CudaSlice<f16>,
                       d_hd: &mut CudaSlice<f16>, d_logits: &mut CudaSlice<f16>, d_tok: &mut CudaSlice<i32>,
                       d_pos0: &CudaSlice<i32>| {
        let t_i32 = PREFILL_LEN as i32;
        let cfg_t = LaunchConfig { grid_dim: (PREFILL_LEN as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let cfg_rope = LaunchConfig { grid_dim: (PREFILL_LEN as u32, N_Q as u32, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
        let cfg_attn = LaunchConfig { grid_dim: ((PREFILL_LEN / 4) as u32, N_Q as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let n_ff = (PREFILL_LEN * D_FF) as i32;
        let cfg_swi = LaunchConfig { grid_dim: ((n_ff as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let n_d = (PREFILL_LEN * D) as i32;
        let cfg_res = LaunchConfig { grid_dim: ((n_d as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };

        unsafe {
            stream.launch_builder(&f_embed).arg(&d_embed).arg(&d_prompt).arg(&mut *d_xp).arg(&t_i32).launch(cfg_t).unwrap();
            for gl in glayers.iter_mut() {
                stream.launch_builder(&f_rms).arg(&*d_xp).arg(&mut *d_hp).launch(cfg_t).unwrap();
                gemm_f16_acc32(&blas, &stream, d_hp, &gl.wq, d_qp, PREFILL_LEN, D, D, false, 0.0);
                gemm_f16_acc32(&blas, &stream, d_hp, &gl.wk, d_kp, PREFILL_LEN, KV_DIM, D, false, 0.0);
                gemm_f16_acc32(&blas, &stream, d_hp, &gl.wv, d_vp, PREFILL_LEN, KV_DIM, D, false, 0.0);
                stream.launch_builder(&f_rope_kv).arg(&mut *d_qp).arg(&*d_kp).arg(&*d_vp).arg(&mut gl.k_cache).arg(&mut gl.v_cache).arg(&d_cos).arg(&d_sin).arg(d_pos0).launch(cfg_rope).unwrap();
                stream.launch_builder(&f_prefill_attn).arg(&*d_qp).arg(&gl.k_cache).arg(&gl.v_cache).arg(&mut *d_ap).launch(cfg_attn).unwrap();
                gemm_f16_acc32(&blas, &stream, d_ap, &gl.wo, d_hp, PREFILL_LEN, D, D, false, 0.0);
                stream.launch_builder(&f_res).arg(&mut *d_xp).arg(&*d_hp).arg(&n_d).launch(cfg_res).unwrap();

                stream.launch_builder(&f_rms).arg(&*d_xp).arg(&mut *d_hp).launch(cfg_t).unwrap();
                gemm_f16_acc32(&blas, &stream, d_hp, &gl.wg, d_gp, PREFILL_LEN, D_FF, D, false, 0.0);
                gemm_f16_acc32(&blas, &stream, d_hp, &gl.wu, d_up, PREFILL_LEN, D_FF, D, false, 0.0);
                stream.launch_builder(&f_swiglu).arg(&*d_gp).arg(&*d_up).arg(&mut *d_mp).arg(&n_ff).launch(cfg_swi).unwrap();
                gemm_f16_acc32(&blas, &stream, d_mp, &gl.wd, d_hp, PREFILL_LEN, D, D_FF, false, 0.0);
                stream.launch_builder(&f_res).arg(&mut *d_xp).arg(&*d_hp).arg(&n_d).launch(cfg_res).unwrap();
            }
            // Dernier token -> RMSNorm + LM_Head + Argmax
            let last_slice = d_xp.slice((PREFILL_LEN - 1) * D..PREFILL_LEN * D);
            let cfg_1 = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            stream.launch_builder(&f_rms).arg(&last_slice).arg(&mut *d_hd).launch(cfg_1).unwrap();
            gemm_f16_acc32(&blas, &stream, d_hd, &d_lm, d_logits, 1, VOCAB, D, false, 0.0);
            stream.launch_builder(&f_argmax).arg(&*d_logits).arg(&mut *d_tok).launch(cfg_1).unwrap();
        }
    };

    let enqueue_decode_step = |glayers: &mut [GpuLayer],
                               d_tok: &mut CudaSlice<i32>, d_pos: &CudaSlice<i32>,
                               d_xd: &mut CudaSlice<f16>, d_hd: &mut CudaSlice<f16>,
                               d_qd: &mut CudaSlice<f16>, d_kd: &mut CudaSlice<f16>, d_vd: &mut CudaSlice<f16>,
                               d_ad: &mut CudaSlice<f16>, d_od: &mut CudaSlice<f16>,
                               d_gd: &mut CudaSlice<f16>, d_ud: &mut CudaSlice<f16>, d_md: &mut CudaSlice<f16>,
                               d_logits: &mut CudaSlice<f16>| {
        let one_i32 = 1i32;
        let d_i32 = D as i32;
        let ff_i32 = D_FF as i32;
        let cfg_1 = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let cfg_rope1 = LaunchConfig { grid_dim: (1, N_Q as u32, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
        let cfg_dattn = LaunchConfig { grid_dim: (N_Q as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let cfg_res1 = LaunchConfig { grid_dim: ((D as u32) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let cfg_swi1 = LaunchConfig { grid_dim: ((D_FF as u32) / 256, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };

        unsafe {
            stream.launch_builder(&f_embed).arg(&d_embed).arg(&*d_tok).arg(&mut *d_xd).arg(&one_i32).launch(cfg_1).unwrap();
            for gl in glayers.iter_mut() {
                stream.launch_builder(&f_rms).arg(&*d_xd).arg(&mut *d_hd).launch(cfg_1).unwrap();
                gemm_f16_acc32(&blas, &stream, d_hd, &gl.wq, d_qd, 1, D, D, false, 0.0);
                gemm_f16_acc32(&blas, &stream, d_hd, &gl.wk, d_kd, 1, KV_DIM, D, false, 0.0);
                gemm_f16_acc32(&blas, &stream, d_hd, &gl.wv, d_vd, 1, KV_DIM, D, false, 0.0);
                stream.launch_builder(&f_rope_kv).arg(&mut *d_qd).arg(&*d_kd).arg(&*d_vd).arg(&mut gl.k_cache).arg(&mut gl.v_cache).arg(&d_cos).arg(&d_sin).arg(d_pos).launch(cfg_rope1).unwrap();
                stream.launch_builder(&f_decode_attn).arg(&*d_qd).arg(&gl.k_cache).arg(&gl.v_cache).arg(&mut *d_ad).arg(d_pos).launch(cfg_dattn).unwrap();
                gemm_f16_acc32(&blas, &stream, d_ad, &gl.wo, d_od, 1, D, D, false, 0.0);
                stream.launch_builder(&f_res).arg(&mut *d_xd).arg(&*d_od).arg(&d_i32).launch(cfg_res1).unwrap();

                stream.launch_builder(&f_rms).arg(&*d_xd).arg(&mut *d_hd).launch(cfg_1).unwrap();
                gemm_f16_acc32(&blas, &stream, d_hd, &gl.wg, d_gd, 1, D_FF, D, false, 0.0);
                gemm_f16_acc32(&blas, &stream, d_hd, &gl.wu, d_ud, 1, D_FF, D, false, 0.0);
                stream.launch_builder(&f_swiglu).arg(&*d_gd).arg(&*d_ud).arg(&mut *d_md).arg(&ff_i32).launch(cfg_swi1).unwrap();
                gemm_f16_acc32(&blas, &stream, d_md, &gl.wd, d_od, 1, D, D_FF, false, 0.0);
                stream.launch_builder(&f_res).arg(&mut *d_xd).arg(&*d_od).arg(&d_i32).launch(cfg_res1).unwrap();
            }
            stream.launch_builder(&f_rms).arg(&*d_xd).arg(&mut *d_hd).launch(cfg_1).unwrap();
            gemm_f16_acc32(&blas, &stream, d_hd, &d_lm, d_logits, 1, VOCAB, D, false, 0.0);
            stream.launch_builder(&f_argmax).arg(&*d_logits).arg(&mut *d_tok).launch(cfg_1).unwrap();
        }
    };

    // Warmup Prefill + Decode
    run_prefill(&mut glayers, &mut d_xp, &mut d_hp, &mut d_qp, &mut d_kp, &mut d_vp, &mut d_ap, &mut d_gp, &mut d_up, &mut d_mp, &mut d_hd, &mut d_logits, &mut d_tok, &d_pos0);
    enqueue_decode_step(&mut glayers, &mut d_tok, &d_pos, &mut d_xd, &mut d_hd, &mut d_qd, &mut d_kd, &mut d_vd, &mut d_ad, &mut d_od, &mut d_gd, &mut d_ud, &mut d_md, &mut d_logits);
    stream.synchronize().unwrap();

    // Capture CUDA Graph des 12 couches Decode + LM_Head + Argmax en 1 seul graphe !
    let decode_graph = if use_graph {
        let t_cap = Instant::now();
        stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).unwrap();
        enqueue_decode_step(&mut glayers, &mut d_tok, &d_pos, &mut d_xd, &mut d_hd, &mut d_qd, &mut d_kd, &mut d_vd, &mut d_ad, &mut d_od, &mut d_gd, &mut d_ud, &mut d_md, &mut d_logits);
        let g = stream.end_capture(sys::CUgraphInstantiate_flags(0)).unwrap().expect("empty graph");
        g.upload().unwrap();
        stream.synchronize().unwrap();
        cold_compile_s += t_cap.elapsed().as_secs_f64();
        Some(g)
    } else {
        None
    };

    // Reset KV-Caches
    for gl in &mut glayers {
        stream.memset_zeros(&mut gl.k_cache).unwrap();
        stream.memset_zeros(&mut gl.v_cache).unwrap();
    }
    stream.synchronize().unwrap();

    // 1. PREFILL mesure (TTFT)
    let ev_ps = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    run_prefill(&mut glayers, &mut d_xp, &mut d_hp, &mut d_qp, &mut d_kp, &mut d_vp, &mut d_ap, &mut d_gp, &mut d_up, &mut d_mp, &mut d_hd, &mut d_logits, &mut d_tok, &d_pos0);
    let ev_pe = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    let mut tok_host = [0i32; 1];
    stream.memcpy_dtoh(&d_tok, &mut tok_host).unwrap();
    ev_pe.synchronize().unwrap();
    let ttft_ms = ev_ps.elapsed_ms(&ev_pe).unwrap() as f64;
    let mut generated: Vec<i32> = Vec::with_capacity(DECODE_STEPS + 1);
    generated.push(tok_host[0]);

    // 2. DECODE mesure (128 tokens)
    let ev_ds = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    for step in 0..DECODE_STEPS {
        let pos_i32 = (PREFILL_LEN + step) as i32;
        stream.memcpy_htod(&[pos_i32], &mut d_pos).unwrap();
        if let Some(ref g) = decode_graph {
            g.launch().unwrap();
        } else {
            enqueue_decode_step(&mut glayers, &mut d_tok, &d_pos, &mut d_xd, &mut d_hd, &mut d_qd, &mut d_kd, &mut d_vd, &mut d_ad, &mut d_od, &mut d_gd, &mut d_ud, &mut d_md, &mut d_logits);
        }
        stream.memcpy_dtoh(&d_tok, &mut tok_host).unwrap();
        generated.push(tok_host[0]);
    }
    let ev_de = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    ev_de.synchronize().unwrap();
    let decode_ms = ev_ds.elapsed_ms(&ev_de).unwrap() as f64;

    let logits_h = stream.clone_dtoh(&d_logits).unwrap();
    let l2 = logits_h.iter().map(|&h| (h.to_f32() as f64).powi(2)).sum::<f64>().sqrt();
    let top_v = logits_h.iter().map(|&h| h.to_f32() as f64).fold(f64::NEG_INFINITY, f64::max);

    let mut tok_hash: u64 = 0xCBF29CE484222325;
    for &tid in &generated {
        tok_hash = (tok_hash ^ (tid as u64)).wrapping_mul(0x100000001B3);
    }

    let tpot_ms = decode_ms / (DECODE_STEPS as f64);
    let tok_s = 1000.0 / tpot_ms;
    let weight_bytes = (LAYERS * (D * D * 2 + D * KV_DIM * 2 + D * D_FF * 3) + D * VOCAB) * 2;
    let kv_bytes = LAYERS * 2 * N_KV * (PREFILL_LEN + DECODE_STEPS / 2) * HEAD_DIM * 2;
    let eff_gbs = ((weight_bytes + kv_bytes) as f64) / (tpot_ms * 1.0e6);

    let vram_bytes = weight_bytes
        + VOCAB * D * 2
        + LAYERS * 2 * N_KV * MAX_SEQ * HEAD_DIM * 2
        + (PREFILL_LEN * (4 * D + 2 * KV_DIM + 3 * D_FF) + 6 * D + 2 * KV_DIM + 3 * D_FF + VOCAB) * 2;
    let vram_mb = (vram_bytes as f64) / (1024.0 * 1024.0);
    let _ = d_pos0;
    let lang = if use_graph { "rust_cuda_cugraph" } else { "rust_cuda" };

    println!(
        "EXTRA|ttft_ms={:.3}|tpot_ms={:.4}|tok_s={:.2}|eff_gbs={:.2}|cold_compile_s={:.4}|tok_hash={}",
        ttft_ms, tpot_ms, tok_s, eff_gbs, cold_compile_s, tok_hash & 0xFFFF_FFFF
    );
    println!(
        "RESULT|exercise=ex09_llm_prefill_decode|lang={}|kernel_ms={:.6}|e2e_ms={:.6}|vram_mb={:.2}|metric_name=tok/s|metric_val={:.2}|checksum=fp:{:.1}:{:.4}:{:.5}:{:.1}:{:.1}",
        lang, tpot_ms, ttft_ms + decode_ms, vram_mb, tok_s, (tok_hash & 0xFFFF_FFFF) as f64, l2, top_v, generated[0] as f64, generated[generated.len() - 1] as f64
    );
}
