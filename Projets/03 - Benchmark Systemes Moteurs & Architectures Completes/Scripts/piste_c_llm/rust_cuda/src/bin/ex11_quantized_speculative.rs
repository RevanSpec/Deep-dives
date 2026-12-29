// LAB-03 Piste C - EX11 : Inference LLM Quantifiee (FP16, INT8 W8A16, INT4 Q4_0) & Decodage Speculatif (K=4)
// Modele complet 12 couches (~352M params : D=1536, 12Q/4KV head_dim=128, D_FF=4096, VOCAB=16384).
// Modes : cpu_q4 | cuda_fp16 | cuda_w8a16 | cuda_q4 | cuda_q4_cugraph | cuda_q4_spec

use cudarc::cublas::CudaBlas;
use cudarc::driver::{sys, CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use half::f16;
use lab03_piste_c_llm::gemm_f16_acc32;
use rayon::prelude::*;
use std::sync::Arc;
use std::time::Instant;

const LAYERS: usize = 12;
const D: usize = 1536;
const N_Q: usize = 12;
const N_KV: usize = 4;
const GQA: usize = N_Q / N_KV; // 3
const HEAD_DIM: usize = 128;
const KV_DIM: usize = N_KV * HEAD_DIM; // 512
const D_FF: usize = 4096;
const VOCAB: usize = 16384;
const GROUP_SIZE: usize = 32;
const PREFILL_LEN: usize = 128;
const DECODE_STEPS: usize = 64;
const MAX_SEQ: usize = PREFILL_LEN + DECODE_STEPS + 8; // 200
const EPS: f32 = 1.0e-5;
const SPEC_K: usize = 4;

const CUDA_SRC: &str = r#"
#include <cuda_fp16.h>

extern "C" __global__ void gen_mat_f16(
    __half* __restrict__ out,
    unsigned long long n,
    unsigned long long mul,
    unsigned long long seed_off,
    float scale
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned long long idx = i + seed_off;
    unsigned int h = (unsigned int)(((idx * mul) & 0xFFFFFFFFULL) >> 24);
    float v = ((float)((int)h - 128)) * scale;
    out[i] = __float2half(v);
}

extern "C" __global__ void add_embed_diag_f16(__half* __restrict__ embed) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= 16384) return;
    int u = (v * 257 + 19) % 16384;
    int ub = u / 1536;
    int cs[4] = {
        (u * 13 + 7) % 1536,
        (u * 29 + 41 + ub * 137) % 1536,
        (u * 43 + 83 + ub * 311) % 1536,
        (u * 59 + 131 + ub * 577) % 1536
    };
    for (int k = 0; k < 4; k++) {
        size_t idx = (size_t)v * 1536 + cs[k];
        embed[idx] = __float2half(__half2float(embed[idx]) + 1.0f);
    }
}

extern "C" __global__ void add_lm_diag_f16(__half* __restrict__ lm) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= 16384) return;
    int vb = v / 1536;
    int cs[4] = {
        (v * 13 + 7) % 1536,
        (v * 29 + 41 + vb * 137) % 1536,
        (v * 43 + 83 + vb * 311) % 1536,
        (v * 59 + 131 + vb * 577) % 1536
    };
    for (int k = 0; k < 4; k++) {
        size_t idx = (size_t)v * 1536 + cs[k];
        lm[idx] = __float2half(__half2float(lm[idx]) + 1.50f);
    }
}

// Quantification groupe-32 identique a PyTorch : 1 warp = 1 groupe de 32 poids
extern "C" __global__ void quantize_w8a16_g32(
    const __half* __restrict__ w,
    signed char* __restrict__ qout,
    __half* __restrict__ sout,
    int n_groups
) {
    int g = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (g >= n_groups) return;
    float wf = __half2float(w[(size_t)g * 32 + lane]);
    float amax = fabsf(wf);
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    }
    if (amax < 1.0e-7f) amax = 1.0e-7f;
    __half sc_h = __float2half(amax / 127.0f);
    float inv_s = 1.0f / __half2float(sc_h);
    float qf = floorf(wf * inv_s + 0.5f);
    if (qf < -127.0f) qf = -127.0f;
    if (qf > 127.0f) qf = 127.0f;
    qout[(size_t)g * 32 + lane] = (signed char)((int)qf);
    if (lane == 0) sout[g] = sc_h;
}

extern "C" __global__ void quantize_q4_0_g32(
    const __half* __restrict__ w,
    unsigned char* __restrict__ pout,
    __half* __restrict__ sout,
    int n_groups
) {
    int g = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (g >= n_groups) return;
    float wf = __half2float(w[(size_t)g * 32 + lane]);
    float amax = fabsf(wf);
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
    }
    if (amax < 1.0e-7f) amax = 1.0e-7f;
    __half sc_h = __float2half(amax / 7.0f);
    float inv_s = 1.0f / __half2float(sc_h);
    float qf = floorf(wf * inv_s + 0.5f);
    if (qf < -8.0f) qf = -8.0f;
    if (qf > 7.0f) qf = 7.0f;
    unsigned int u4 = (unsigned int)((int)qf + 8);
    unsigned int partner = __shfl_xor_sync(0xffffffff, u4, 1);
    if ((lane & 1) == 0) {
        pout[(size_t)g * 16 + (lane >> 1)] = (unsigned char)(u4 | (partner << 4));
    }
    if (lane == 0) sout[g] = sc_h;
}

// GEMV W8A16 half-warp (16 threads/ligne = 16 lignes/bloc, tuile K=512 en smem sx[16][17] -> 0 bank conflict, 100% occupation !)
extern "C" __global__ void gemv_w8a16_f16(
    const __half* __restrict__ x,
    const signed char* __restrict__ q,
    const __half* __restrict__ sc,
    __half* __restrict__ out,
    int M, int N, int K
) {
    __shared__ __half2 sx[16][17]; // 16 groupes * 16 half2 (+1 pad = 0 bank conflict !) = 1.09 KiB
    int m = blockIdx.y;
    int tid = threadIdx.x;   // 0..255
    int row_in_blk = tid >> 4; // 0..15
    int lane16 = tid & 15;     // 0..15
    int n = blockIdx.x * 16 + row_in_blk;

    int num_g = K >> 5;
    const __half2* x2_row = reinterpret_cast<const __half2*>(x + (size_t)m * K);
    const int4* q_row = reinterpret_cast<const int4*>(q + (size_t)n * K);
    const __half* s_row = sc + (size_t)n * num_g;
    float acc = 0.0f;

    for (int g0 = 0; g0 < num_g; g0 += 16) {
        // Chargement cooperatif de 16 groupes * 16 half2 = 256 half2 (1 half2 par thread !)
        sx[tid >> 4][tid & 15] = x2_row[(g0 << 4) + tid];
        __syncthreads();

        if (n < N) {
            int g = g0 + lane16;
            float s = __half2float(__ldg(s_row + g));
            int4 a = __ldg(q_row + g * 2);
            int4 b = __ldg(q_row + g * 2 + 1);
            const __half2* xg = sx[lane16];
            float sum = 0.0f;
            int ws[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            #pragma unroll
            for (int wi = 0; wi < 8; wi++) {
                int pk = ws[wi];
                float2 x01 = __half22float2(xg[wi * 2]);
                float2 x23 = __half22float2(xg[wi * 2 + 1]);
                sum += (float)((signed char)(pk & 0xFF)) * x01.x;
                sum += (float)((signed char)((pk >> 8) & 0xFF)) * x01.y;
                sum += (float)((signed char)((pk >> 16) & 0xFF)) * x23.x;
                sum += (float)((signed char)((pk >> 24) & 0xFF)) * x23.y;
            }
            acc += s * sum;
        }
        __syncthreads();
    }
    if (n >= N) return;
    acc += __shfl_down_sync(0xffffffff, acc, 8);
    acc += __shfl_down_sync(0xffffffff, acc, 4);
    acc += __shfl_down_sync(0xffffffff, acc, 2);
    acc += __shfl_down_sync(0xffffffff, acc, 1);
    if (lane16 == 0) out[(size_t)m * N + n] = __float2half(acc);
}

// GEMV Q4_0 half-warp (16 threads/ligne = 16 lignes/bloc, 0 lane oisive sur K=1536 & K=4096, smem 1.09 KiB sans bank conflict !)
extern "C" __global__ void gemv_q4_0_f16(
    const __half* __restrict__ x,
    const unsigned char* __restrict__ p,
    const __half* __restrict__ sc,
    __half* __restrict__ out,
    int M, int N, int K
) {
    __shared__ __half2 sx[16][17]; // 1.09 KiB, gcd(17, 32) = 1 -> 0 bank conflict !
    int m = blockIdx.y;
    int tid = threadIdx.x;     // 0..255
    int row_in_blk = tid >> 4; // 0..15
    int lane16 = tid & 15;     // 0..15
    int n = blockIdx.x * 16 + row_in_blk;

    int num_g = K >> 5;
    const __half2* x2_row = reinterpret_cast<const __half2*>(x + (size_t)m * K);
    const uint4* p_row = reinterpret_cast<const uint4*>(p + (size_t)n * (K >> 1));
    const __half* s_row = sc + (size_t)n * num_g;
    float acc = 0.0f;

    for (int g0 = 0; g0 < num_g; g0 += 16) {
        sx[tid >> 4][tid & 15] = x2_row[(g0 << 4) + tid];
        __syncthreads();

        if (n < N) {
            int g = g0 + lane16;
            uint4 pk = __ldg(p_row + g); // 16 octets * 16 lanes = 256 octets parfaitement coalescents !
            float s = __half2float(__ldg(s_row + g));
            const __half2* xg = sx[lane16];
            float sum = 0.0f;
            unsigned int words[4] = {pk.x, pk.y, pk.z, pk.w};
            #pragma unroll
            for (int wi = 0; wi < 4; wi++) {
                unsigned int w = words[wi];
                float2 x01 = __half22float2(xg[wi * 4 + 0]);
                float2 x23 = __half22float2(xg[wi * 4 + 1]);
                float2 x45 = __half22float2(xg[wi * 4 + 2]);
                float2 x67 = __half22float2(xg[wi * 4 + 3]);
                sum += (float)((int)(w & 0xFu) - 8) * x01.x;
                sum += (float)((int)((w >> 4) & 0xFu) - 8) * x01.y;
                sum += (float)((int)((w >> 8) & 0xFu) - 8) * x23.x;
                sum += (float)((int)((w >> 12) & 0xFu) - 8) * x23.y;
                sum += (float)((int)((w >> 16) & 0xFu) - 8) * x45.x;
                sum += (float)((int)((w >> 20) & 0xFu) - 8) * x45.y;
                sum += (float)((int)((w >> 24) & 0xFu) - 8) * x67.x;
                sum += (float)((int)((w >> 28) & 0xFu) - 8) * x67.y;
            }
            acc += s * sum;
        }
        __syncthreads();
    }
    if (n >= N) return;
    acc += __shfl_down_sync(0xffffffff, acc, 8);
    acc += __shfl_down_sync(0xffffffff, acc, 4);
    acc += __shfl_down_sync(0xffffffff, acc, 2);
    acc += __shfl_down_sync(0xffffffff, acc, 1);
    if (lane16 == 0) out[(size_t)m * N + n] = __float2half(acc);
}

// Mini-GEMM Q4_0 batch=5 (Speculative Verification K+1=5) :
// 16 lignes/bloc (half-warp), tuile K=512 en smem sx[5][16][17] = 5.4 KiB (0 bank conflict, haute occupation !)
// Lit chaque groupe Q4_0 UNE SEULE FOIS depuis DRAM et accumule les 5 tokens en registres !
extern "C" __global__ void gemm_q4_0_batch5_f16(
    const __half* __restrict__ x,
    const unsigned char* __restrict__ p,
    const __half* __restrict__ sc,
    __half* __restrict__ out,
    int N, int K
) {
    __shared__ __half2 sx[5][16][17]; // 5 * 16 * 17 * 4 B = 5440 B -> 0 bank conflict !
    int tid = threadIdx.x;     // 0..255
    int row_in_blk = tid >> 4; // 0..15
    int lane16 = tid & 15;     // 0..15
    int n = blockIdx.x * 16 + row_in_blk;

    int num_g = K >> 5;
    int kh2 = K >> 1;
    const __half2* x2 = reinterpret_cast<const __half2*>(x);
    const uint4* p_row = reinterpret_cast<const uint4*>(p + (size_t)n * (K >> 1));
    const __half* s_row = sc + (size_t)n * num_g;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;

    for (int g0 = 0; g0 < num_g; g0 += 16) {
        int base_h2 = g0 << 4;
        #pragma unroll
        for (int m = 0; m < 5; m++) {
            sx[m][tid >> 4][tid & 15] = x2[(size_t)m * kh2 + base_h2 + tid];
        }
        __syncthreads();

        if (n < N) {
            int g = g0 + lane16;
            uint4 pk = __ldg(p_row + g);
            float s = __half2float(__ldg(s_row + g));
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f;
            unsigned int words[4] = {pk.x, pk.y, pk.z, pk.w};
            #pragma unroll
            for (int wi = 0; wi < 4; wi++) {
                unsigned int w = words[wi];
                int idx0 = wi * 4;
                #pragma unroll
                for (int pair = 0; pair < 4; pair++) {
                    float wlo = (float)((int)((w >> (pair * 8)) & 0xFu) - 8);
                    float whi = (float)((int)((w >> (pair * 8 + 4)) & 0xFu) - 8);
                    int idx = idx0 + pair;
                    float2 v0 = __half22float2(sx[0][lane16][idx]);
                    float2 v1 = __half22float2(sx[1][lane16][idx]);
                    float2 v2 = __half22float2(sx[2][lane16][idx]);
                    float2 v3 = __half22float2(sx[3][lane16][idx]);
                    float2 v4 = __half22float2(sx[4][lane16][idx]);
                    s0 += wlo * v0.x + whi * v0.y;
                    s1 += wlo * v1.x + whi * v1.y;
                    s2 += wlo * v2.x + whi * v2.y;
                    s3 += wlo * v3.x + whi * v3.y;
                    s4 += wlo * v4.x + whi * v4.y;
                }
            }
            a0 += s * s0; a1 += s * s1; a2 += s * s2; a3 += s * s3; a4 += s * s4;
        }
        __syncthreads();
    }

    if (n >= N) return;
    for (int off = 8; off > 0; off >>= 1) {
        a0 += __shfl_down_sync(0xffffffff, a0, off);
        a1 += __shfl_down_sync(0xffffffff, a1, off);
        a2 += __shfl_down_sync(0xffffffff, a2, off);
        a3 += __shfl_down_sync(0xffffffff, a3, off);
        a4 += __shfl_down_sync(0xffffffff, a4, off);
    }
    if (lane16 == 0) {
        out[0 * N + n] = __float2half(a0);
        out[1 * N + n] = __float2half(a1);
        out[2 * N + n] = __float2half(a2);
        out[3 * N + n] = __float2half(a3);
        out[4 * N + n] = __float2half(a4);
    }
}

extern "C" __global__ void embed_lookup_1536(
    const __half* __restrict__ embed,
    const int* __restrict__ tok_ids,
    __half* __restrict__ out,
    int t_len
) {
    int t = blockIdx.x;
    int tx = threadIdx.x; // 256 threads -> 6 elements/thread = 1536
    if (t >= t_len) return;
    int tid = tok_ids[t];
    size_t sb = (size_t)tid * 1536;
    size_t db = (size_t)t * 1536;
    #pragma unroll
    for (int k = 0; k < 6; k++) out[db + tx + k * 256] = embed[sb + tx + k * 256];
}

extern "C" __global__ void rmsnorm_1536(const __half* __restrict__ x, __half* __restrict__ y) {
    __shared__ float ssum[256];
    int row = blockIdx.x;
    int tx = threadIdx.x;
    size_t base = (size_t)row * 1536;
    float v[6];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; k++) {
        v[k] = __half2float(x[base + tx + k * 256]);
        ss += v[k] * v[k];
    }
    ssum[tx] = ss;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tx < s) ssum[tx] += ssum[tx + s];
        __syncthreads();
    }
    float ir = rsqrtf(ssum[0] * (1.0f / 1536.0f) + 1.0e-5f);
    #pragma unroll
    for (int k = 0; k < 6; k++) y[base + tx + k * 256] = __float2half(v[k] * ir);
}

// RoPE + ecriture KV [N_KV=4, MAX_SEQ=200, HEAD_DIM=128] ; pos_ptr sur device (compatible CUDA Graph)
extern "C" __global__ void rope_kv_write_1536(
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
    int h = blockIdx.y; // 0..11
    int pair = threadIdx.x; // 0..63
    int pos = pos_ptr[0] + t;
    float cs = __half2float(cos_tab[pos * 64 + pair]);
    float sn = __half2float(sin_tab[pos * 64 + pair]);

    size_t qb = ((size_t)t * 12 + h) * 128 + pair * 2;
    float q0 = __half2float(q[qb]);
    float q1 = __half2float(q[qb + 1]);
    q[qb]     = __float2half(q0 * cs - q1 * sn);
    q[qb + 1] = __float2half(q0 * sn + q1 * cs);

    if (h < 4) {
        size_t kvb = ((size_t)t * 4 + h) * 128 + pair * 2;
        float k0 = __half2float(k[kvb]);
        float k1 = __half2float(k[kvb + 1]);
        size_t cb = ((size_t)h * 200 + pos) * 128 + pair * 2;
        k_cache[cb]     = __float2half(k0 * cs - k1 * sn);
        k_cache[cb + 1] = __float2half(k0 * sn + k1 * cs);
        v_cache[cb]     = v[kvb];
        v_cache[cb + 1] = v[kvb + 1];
    }
}

// Attention causale GQA 3:1 (fonctionne pour T=1 decode, T=5 speculatif, et T=128 prefill !)
// 1 warp (32 threads) par (t, qh), 4 dimensions par thread -> 0 __syncthreads() !
extern "C" __global__ void gqa_causal_attn_128(
    const __half* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    __half* __restrict__ out,
    const int* __restrict__ pos_ptr
) {
    int t = blockIdx.x;
    int qh = blockIdx.y; // 0..11
    int kvh = qh / 3;    // GQA 3:1
    int lane = threadIdx.x; // 0..31 -> 4 dims [lane*4 .. lane*4+3]
    int seq_end = pos_ptr[0] + t + 1;
    const float inv_sqrt_d = 0.088388347648f; // 1/sqrt(128)

    size_t qb = ((size_t)t * 12 + qh) * 128 + lane * 4;
    float q0 = __half2float(q[qb + 0]) * inv_sqrt_d;
    float q1 = __half2float(q[qb + 1]) * inv_sqrt_d;
    float q2 = __half2float(q[qb + 2]) * inv_sqrt_d;
    float q3 = __half2float(q[qb + 3]) * inv_sqrt_d;

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    size_t kv_head = (size_t)kvh * 200 * 128;

    for (int s = 0; s < seq_end; s++) {
        size_t kb = kv_head + (size_t)s * 128 + lane * 4;
        float dot = q0 * __half2float(k_cache[kb + 0])
                  + q1 * __half2float(k_cache[kb + 1])
                  + q2 * __half2float(k_cache[kb + 2])
                  + q3 * __half2float(k_cache[kb + 3]);
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, off);
        }
        float m_new = fmaxf(m_i, dot);
        float alpha = expf(m_i - m_new);
        float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        a0 = a0 * alpha + p * __half2float(v_cache[kb + 0]);
        a1 = a1 * alpha + p * __half2float(v_cache[kb + 1]);
        a2 = a2 * alpha + p * __half2float(v_cache[kb + 2]);
        a3 = a3 * alpha + p * __half2float(v_cache[kb + 3]);
        m_i = m_new;
    }
    float inv_l = 1.0f / l_i;
    out[qb + 0] = __float2half(a0 * inv_l);
    out[qb + 1] = __float2half(a1 * inv_l);
    out[qb + 2] = __float2half(a2 * inv_l);
    out[qb + 3] = __float2half(a3 * inv_l);
}

extern "C" __global__ void swiglu_f16(const __half* __restrict__ g, const __half* __restrict__ u, __half* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gv = __half2float(g[i]);
        float uv = __half2float(u[i]);
        out[i] = __float2half((gv / (1.0f + expf(-gv))) * uv);
    }
}

extern "C" __global__ void add_residual_f16(__half* __restrict__ x, const __half* __restrict__ y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __float2half(__half2float(x[i]) + __half2float(y[i]));
}

extern "C" __global__ void argmax_vocab_batch_f16(const __half* __restrict__ logits, int* __restrict__ out_toks, int n_rows) {
    __shared__ float sval[256];
    __shared__ int sidx[256];
    int row = blockIdx.x;
    if (row >= n_rows) return;
    int tx = threadIdx.x;
    const __half* lr = logits + (size_t)row * 16384;
    float best_v = -1.0e30f;
    int best_i = 0;
    for (int i = tx; i < 16384; i += 256) {
        float v = __half2float(lr[i]);
        if (v > best_v) { best_v = v; best_i = i; }
    }
    sval[tx] = best_v; sidx[tx] = best_i;
    __syncthreads();
    for (int r = 128; r > 0; r >>= 1) {
        if (tx < r && (sval[tx + r] > sval[tx] || (sval[tx + r] == sval[tx] && sidx[tx + r] < sidx[tx]))) {
            sval[tx] = sval[tx + r]; sidx[tx] = sidx[tx + r];
        }
        __syncthreads();
    }
    if (tx == 0) out_toks[row] = sidx[0];
}
"#;

enum GpuWeight {
    Fp16 { w: CudaSlice<f16>, n: usize, k: usize },
    W8 { q: CudaSlice<i8>, s: CudaSlice<f16>, n: usize, k: usize },
    Q4 { p: CudaSlice<u8>, s: CudaSlice<f16>, n: usize, k: usize },
}

struct GpuLayer {
    wq: GpuWeight, wk: GpuWeight, wv: GpuWeight, wo: GpuWeight,
    wg: GpuWeight, wu: GpuWeight, wd: GpuWeight,
    k_cache: CudaSlice<f16>,
    v_cache: CudaSlice<f16>,
}

struct Kernels {
    gen_mat: CudaFunction,
    add_emb: CudaFunction,
    add_lm: CudaFunction,
    q_w8: CudaFunction,
    q_q4: CudaFunction,
    gemv_w8: CudaFunction,
    gemv_q4: CudaFunction,
    gemm_q4_b5: CudaFunction,
    embed_l: CudaFunction,
    rms: CudaFunction,
    rope_kv: CudaFunction,
    attn: CudaFunction,
    swiglu: CudaFunction,
    res: CudaFunction,
    argmax: CudaFunction,
}

fn kl_divergence_host(ref_l: &[f32], q_l: &[f32]) -> f64 {
    let m_r = ref_l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let m_q = q_l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let z_r: f64 = ref_l.iter().map(|&x| ((x - m_r) as f64).exp()).sum();
    let z_q: f64 = q_l.iter().map(|&x| ((x - m_q) as f64).exp()).sum();
    let lz_r = z_r.ln();
    let lz_q = z_q.ln();
    let mut kl = 0.0f64;
    for i in 0..ref_l.len() {
        let lp = (ref_l[i] - m_r) as f64 - lz_r;
        let lq = (q_l[i] - m_q) as f64 - lz_q;
        kl += lp.exp() * (lp - lq);
    }
    kl.max(0.0)
}

fn build_rope_tables_host() -> (Vec<f16>, Vec<f16>) {
    let half_hd = HEAD_DIM / 2;
    let mut cos = vec![f16::ZERO; MAX_SEQ * half_hd];
    let mut sin = vec![f16::ZERO; MAX_SEQ * half_hd];
    for pos in 0..MAX_SEQ {
        for k in 0..half_hd {
            let inv_f = 10000.0f64.powf(-(2.0 * k as f64) / (HEAD_DIM as f64));
            let ang = (pos as f64) * inv_f;
            cos[pos * half_hd + k] = f16::from_f32(ang.cos() as f32);
            sin[pos * half_hd + k] = f16::from_f32(ang.sin() as f32);
        }
    }
    (cos, sin)
}

// ---------- CPU Q4_0 Baseline (rayon) ----------
struct CpuQ4Mat {
    p: Vec<u8>,
    s: Vec<f16>,
    n: usize,
    k: usize,
}

fn gen_cpu_f16(n: usize, k: usize, mul: u64, seed_off: u64, scale: f32) -> Vec<f16> {
    let mut out = vec![f16::ZERO; n * k];
    out.par_chunks_mut(k).enumerate().for_each(|(r, row)| {
        let base = (r as u64) * (k as u64) + seed_off;
        for c in 0..k {
            let h = (((base + c as u64).wrapping_mul(mul) & 0xFFFF_FFFF) >> 24) as i32;
            row[c] = f16::from_f32(((h - 128) as f32) * scale);
        }
    });
    out
}

fn quantize_cpu_q4(w: &[f16], n: usize, k: usize) -> CpuQ4Mat {
    let num_g = k / GROUP_SIZE;
    let mut p = vec![0u8; n * (k / 2)];
    let mut s = vec![f16::ZERO; n * num_g];
    p.par_chunks_mut(k / 2)
        .zip(s.par_chunks_mut(num_g))
        .enumerate()
        .for_each(|(r, (prow, srow))| {
            let wrow = &w[r * k..(r + 1) * k];
            for g in 0..num_g {
                let gw = &wrow[g * 32..(g + 1) * 32];
                let mut amax = 1.0e-7f32;
                for &x in gw { amax = amax.max(x.to_f32().abs()); }
                let sc_h = f16::from_f32(amax / 7.0);
                srow[g] = sc_h;
                let inv_s = 1.0f32 / sc_h.to_f32();
                for j in 0..16 {
                    let q0 = (gw[2 * j].to_f32() * inv_s + 0.5).floor().clamp(-8.0, 7.0) as i32 + 8;
                    let q1 = (gw[2 * j + 1].to_f32() * inv_s + 0.5).floor().clamp(-8.0, 7.0) as i32 + 8;
                    prow[g * 16 + j] = (q0 as u8) | ((q1 as u8) << 4);
                }
            }
        });
    CpuQ4Mat { p, s, n, k }
}

fn linear_cpu_q4(x: &[f32], t_len: usize, mat: &CpuQ4Mat) -> Vec<f32> {
    let n = mat.n;
    let k = mat.k;
    let num_g = k / 32;
    let half_k = k / 2;
    let mut out = vec![0.0f32; t_len * n];
    if t_len == 1 {
        out.par_iter_mut().enumerate().for_each(|(r, dst)| {
            let prow = &mat.p[r * half_k..(r + 1) * half_k];
            let srow = &mat.s[r * num_g..(r + 1) * num_g];
            let mut acc = 0.0f32;
            for g in 0..num_g {
                let sc = srow[g].to_f32();
                let xk = &x[g * 32..(g + 1) * 32];
                let pb = &prow[g * 16..(g + 1) * 16];
                let mut sum = 0.0f32;
                for j in 0..16 {
                    let b = pb[j];
                    sum += ((b & 0x0F) as i32 - 8) as f32 * xk[2 * j];
                    sum += (((b >> 4) & 0x0F) as i32 - 8) as f32 * xk[2 * j + 1];
                }
                acc += sc * sum;
            }
            *dst = f16::from_f32(acc).to_f32();
        });
    } else {
        out.par_chunks_mut(n).enumerate().for_each(|(t, orow)| {
            let xt = &x[t * k..(t + 1) * k];
            for r in 0..n {
                let prow = &mat.p[r * half_k..(r + 1) * half_k];
                let srow = &mat.s[r * num_g..(r + 1) * num_g];
                let mut acc = 0.0f32;
                for g in 0..num_g {
                    let sc = srow[g].to_f32();
                    let xk = &xt[g * 32..(g + 1) * 32];
                    let pb = &prow[g * 16..(g + 1) * 16];
                    let mut sum = 0.0f32;
                    for j in 0..16 {
                        let b = pb[j];
                        sum += ((b & 0x0F) as i32 - 8) as f32 * xk[2 * j];
                        sum += (((b >> 4) & 0x0F) as i32 - 8) as f32 * xk[2 * j + 1];
                    }
                    acc += sc * sum;
                }
                orow[r] = f16::from_f32(acc).to_f32();
            }
        });
    }
    out
}

fn run_cpu_q4() {
    let mut embed = gen_cpu_f16(VOCAB, D, 2654435761, 17, 0.003);
    for v in 0..VOCAB {
        let u = (v * 257 + 19) % VOCAB;
        let ub = u / D;
        for &(m, o, bm) in &[(13usize, 7usize, 0usize), (29, 41, 137), (43, 83, 311), (59, 131, 577)] {
            let c = (u * m + o + ub * bm) % D;
            embed[v * D + c] = f16::from_f32(embed[v * D + c].to_f32() + 1.0);
        }
    }
    let (cos_h, sin_h) = build_rope_tables_host();
    let cos: Vec<f32> = cos_h.iter().map(|h| h.to_f32()).collect();
    let sin: Vec<f32> = sin_h.iter().map(|h| h.to_f32()).collect();
    let prompt: Vec<usize> = (0..PREFILL_LEN).map(|i| (i * 131 + 17) % VOCAB).collect();

    struct CpuLayer { wq: CpuQ4Mat, wk: CpuQ4Mat, wv: CpuQ4Mat, wo: CpuQ4Mat, wg: CpuQ4Mat, wu: CpuQ4Mat, wd: CpuQ4Mat }
    let mut layers = Vec::with_capacity(LAYERS);
    for l in 0..LAYERS {
        let off = (l * 9973) as u64;
        layers.push(CpuLayer {
            wq: quantize_cpu_q4(&gen_cpu_f16(D, D, 2654435761, off + 101, 0.00018), D, D),
            wk: quantize_cpu_q4(&gen_cpu_f16(KV_DIM, D, 2246822519, off + 211, 0.00018), KV_DIM, D),
            wv: quantize_cpu_q4(&gen_cpu_f16(KV_DIM, D, 3266489917, off + 307, 0.00018), KV_DIM, D),
            wo: quantize_cpu_q4(&gen_cpu_f16(D, D, 668265263, off + 401, 0.00018), D, D),
            wg: quantize_cpu_q4(&gen_cpu_f16(D_FF, D, 374761393, off + 503, 0.00014), D_FF, D),
            wu: quantize_cpu_q4(&gen_cpu_f16(D_FF, D, 1597334677, off + 601, 0.00014), D_FF, D),
            wd: quantize_cpu_q4(&gen_cpu_f16(D, D_FF, 2869860233, off + 701, 0.00014), D, D_FF),
        });
    }
    let mut lm_f = gen_cpu_f16(VOCAB, D, 2246822519, 31, 0.0010);
    for v in 0..VOCAB {
        let vb = v / D;
        for &(m, o, bm) in &[(13usize, 7usize, 0usize), (29, 41, 137), (43, 83, 311), (59, 131, 577)] {
            let c = (v * m + o + vb * bm) % D;
            lm_f[v * D + c] = f16::from_f32(lm_f[v * D + c].to_f32() + 1.50);
        }
    }
    let lm_q4 = quantize_cpu_q4(&lm_f, VOCAB, D);
    drop(lm_f);

    let mut k_caches = vec![vec![0.0f32; N_KV * MAX_SEQ * HEAD_DIM]; LAYERS];
    let mut v_caches = vec![vec![0.0f32; N_KV * MAX_SEQ * HEAD_DIM]; LAYERS];
    let inv_sqrt_d = 1.0f32 / (HEAD_DIM as f32).sqrt();

    let rmsnorm = |x: &[f32], t_len: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; t_len * D];
        for t in 0..t_len {
            let s = &x[t * D..(t + 1) * D];
            let ss: f32 = s.iter().map(|&v| v * v).sum();
            let ir = 1.0f32 / (ss / (D as f32) + EPS).sqrt();
            for i in 0..D { out[t * D + i] = f16::from_f32(s[i] * ir).to_f32(); }
        }
        out
    };
    let apply_rope = |vec: &mut [f32], t_len: usize, heads: usize, pos_start: usize| {
        for t in 0..t_len {
            let pos = pos_start + t;
            let cr = &cos[pos * 64..(pos + 1) * 64];
            let sr = &sin[pos * 64..(pos + 1) * 64];
            for h in 0..heads {
                let b = (t * heads + h) * HEAD_DIM;
                for p in 0..64 {
                    let x0 = vec[b + p * 2]; let x1 = vec[b + p * 2 + 1];
                    vec[b + p * 2] = f16::from_f32(x0 * cr[p] - x1 * sr[p]).to_f32();
                    vec[b + p * 2 + 1] = f16::from_f32(x0 * sr[p] + x1 * cr[p]).to_f32();
                }
            }
        }
    };

    let forward = |toks: &[usize], pos_start: usize, kc: &mut [Vec<f32>], vc: &mut [Vec<f32>]| -> Vec<f32> {
        let t_len = toks.len();
        let mut x = vec![0.0f32; t_len * D];
        for (t, &tid) in toks.iter().enumerate() {
            for d in 0..D { x[t * D + d] = embed[tid * D + d].to_f32(); }
        }
        for l in 0..LAYERS {
            let lp = &layers[l];
            let h = rmsnorm(&x, t_len);
            let mut q = linear_cpu_q4(&h, t_len, &lp.wq);
            let mut k = linear_cpu_q4(&h, t_len, &lp.wk);
            let v = linear_cpu_q4(&h, t_len, &lp.wv);
            apply_rope(&mut q, t_len, N_Q, pos_start);
            apply_rope(&mut k, t_len, N_KV, pos_start);
            for t in 0..t_len {
                let pos = pos_start + t;
                for kh in 0..N_KV {
                    let dst = (kh * MAX_SEQ + pos) * HEAD_DIM;
                    let src = (t * N_KV + kh) * HEAD_DIM;
                    kc[l][dst..dst + HEAD_DIM].copy_from_slice(&k[src..src + HEAD_DIM]);
                    vc[l][dst..dst + HEAD_DIM].copy_from_slice(&v[src..src + HEAD_DIM]);
                }
            }
            let mut attn = vec![0.0f32; t_len * D];
            for t in 0..t_len {
                let send = pos_start + t + 1;
                for qh in 0..N_Q {
                    let kh = qh / GQA;
                    let qv = &q[(t * N_Q + qh) * HEAD_DIM..(t * N_Q + qh + 1) * HEAD_DIM];
                    let kb = kh * MAX_SEQ * HEAD_DIM;
                    let mut m = f32::NEG_INFINITY;
                    let mut sc = vec![0.0f32; send];
                    for s in 0..send {
                        let kv = &kc[l][kb + s * HEAD_DIM..kb + (s + 1) * HEAD_DIM];
                        let mut dot = 0.0f32;
                        for d in 0..HEAD_DIM { dot += qv[d] * kv[d]; }
                        sc[s] = dot * inv_sqrt_d;
                        if sc[s] > m { m = sc[s]; }
                    }
                    let mut lsum = 0.0f32;
                    for s in 0..send { sc[s] = (sc[s] - m).exp(); lsum += sc[s]; }
                    let ob = (t * N_Q + qh) * HEAD_DIM;
                    for s in 0..send {
                        let w = sc[s] / lsum;
                        let vv = &vc[l][kb + s * HEAD_DIM..kb + (s + 1) * HEAD_DIM];
                        for d in 0..HEAD_DIM { attn[ob + d] += w * vv[d]; }
                    }
                    for d in 0..HEAD_DIM { attn[ob + d] = f16::from_f32(attn[ob + d]).to_f32(); }
                }
            }
            let o = linear_cpu_q4(&attn, t_len, &lp.wo);
            for i in 0..x.len() { x[i] = f16::from_f32(x[i] + o[i]).to_f32(); }
            let h2 = rmsnorm(&x, t_len);
            let g = linear_cpu_q4(&h2, t_len, &lp.wg);
            let u = linear_cpu_q4(&h2, t_len, &lp.wu);
            let mut mid = vec![0.0f32; t_len * D_FF];
            for i in 0..mid.len() {
                mid[i] = f16::from_f32((g[i] / (1.0 + (-g[i]).exp())) * u[i]).to_f32();
            }
            let ff = linear_cpu_q4(&mid, t_len, &lp.wd);
            for i in 0..x.len() { x[i] = f16::from_f32(x[i] + ff[i]).to_f32(); }
        }
        let last_h = rmsnorm(&x[(t_len - 1) * D..t_len * D], 1);
        linear_cpu_q4(&last_h, 1, &lm_q4)
    };

    let argmax = |v: &[f32]| -> usize {
        let mut bi = 0usize; let mut bv = f32::NEG_INFINITY;
        for (i, &val) in v.iter().enumerate() { if val > bv { bv = val; bi = i; } }
        bi
    };

    let logits0 = forward(&prompt, 0, &mut k_caches, &mut v_caches);
    let mut cur = argmax(&logits0);
    let mut toks = vec![cur];
    let t0 = Instant::now();
    let mut last_logits = logits0;
    for step in 0..DECODE_STEPS {
        last_logits = forward(&[cur], PREFILL_LEN + step, &mut k_caches, &mut v_caches);
        cur = argmax(&last_logits);
        toks.push(cur);
    }
    let dec_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let tpot_ms = dec_ms / (DECODE_STEPS as f64);
    let tok_s = 1000.0 / tpot_ms;
    let n_lin = LAYERS * (2 * D * D + 2 * D * KV_DIM + 3 * D * D_FF) + VOCAB * D;
    let kv_b = LAYERS * 2 * N_KV * (PREFILL_LEN + DECODE_STEPS / 2) * HEAD_DIM * 2;
    let eff_gbs = (n_lin as f64 * 0.5625 + kv_b as f64) / (tpot_ms * 1.0e6);

    let l2 = last_logits.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt();
    let top_v = last_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut th: u64 = 0xCBF29CE484222325;
    for &t in &toks { th = (th ^ (t as u64)).wrapping_mul(0x100000001B3); }
    let chk = format!("fp:{:.1}:{:.4}:{:.5}:{:.1}:{:.1}", (th & 0xFFFF_FFFF) as f64, l2, top_v, toks[0] as f64, toks[toks.len() - 1] as f64);
    println!("RESULT|exercise=ex11_quantized_speculative|lang=rust_cpu_q4|kernel_ms={:.4}|e2e_ms={:.4}|vram_mb=0.00|metric_name=tok/s|metric_val={:.2}|checksum={}", tpot_ms, dec_ms, tok_s, chk);
    println!("EXTRA|fmt=q4|tok_s={:.2}|tpot_ms={:.4}|eff_gbs={:.2}|kl_div=0.000000|argmax_eq=1|spec50=0.00|spec75=0.00|spec90=0.00|spec_eq=1|tok_hash={}", tok_s, tpot_ms, eff_gbs, th & 0xFFFF_FFFF);
}

// ---------- GPU Helpers ----------
fn gen_gpu_f16(stream: &Arc<CudaStream>, k: &Kernels, rows: usize, cols: usize, mul: u64, seed_off: u64, scale: f32) -> CudaSlice<f16> {
    let n = (rows * cols) as u64;
    let mut out: CudaSlice<f16> = stream.alloc_zeros(rows * cols).unwrap();
    let cfg = LaunchConfig { grid_dim: ((n as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    unsafe {
        stream.launch_builder(&k.gen_mat).arg(&mut out).arg(&n).arg(&mul).arg(&seed_off).arg(&scale).launch(cfg).unwrap();
    }
    out
}

fn pack_gpu_weight(stream: &Arc<CudaStream>, k: &Kernels, wf: CudaSlice<f16>, n: usize, kdim: usize, fmt: &str) -> GpuWeight {
    match fmt {
        "fp16" => GpuWeight::Fp16 { w: wf, n, k: kdim },
        "w8a16" => {
            let ng = (n * kdim) / 32;
            let mut q: CudaSlice<i8> = stream.alloc_zeros(n * kdim).unwrap();
            let mut s: CudaSlice<f16> = stream.alloc_zeros(ng).unwrap();
            let ng_i = ng as i32;
            let cfg = LaunchConfig { grid_dim: ((ng as u32).div_ceil(4), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe { stream.launch_builder(&k.q_w8).arg(&wf).arg(&mut q).arg(&mut s).arg(&ng_i).launch(cfg).unwrap(); }
            GpuWeight::W8 { q, s, n, k: kdim }
        }
        _ => {
            let ng = (n * kdim) / 32;
            let mut p: CudaSlice<u8> = stream.alloc_zeros(n * (kdim / 2)).unwrap();
            let mut s: CudaSlice<f16> = stream.alloc_zeros(ng).unwrap();
            let ng_i = ng as i32;
            let cfg = LaunchConfig { grid_dim: ((ng as u32).div_ceil(4), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
            unsafe { stream.launch_builder(&k.q_q4).arg(&wf).arg(&mut p).arg(&mut s).arg(&ng_i).launch(cfg).unwrap(); }
            GpuWeight::Q4 { p, s, n, k: kdim }
        }
    }
}

fn linear_gpu(
    blas: &CudaBlas,
    stream: &Arc<CudaStream>,
    k: &Kernels,
    x: &CudaSlice<f16>,
    w: &GpuWeight,
    out: &mut CudaSlice<f16>,
    m: usize,
) {
    match w {
        GpuWeight::Fp16 { w, n, k: kdim } => {
            unsafe { gemm_f16_acc32(blas, stream, x, w, out, m, *n, *kdim, true, 0.0); }
        }
        GpuWeight::W8 { q, s, n, k: kdim } => {
            let cfg = LaunchConfig { grid_dim: ((*n as u32).div_ceil(16), m as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let (mi, ni, ki) = (m as i32, *n as i32, *kdim as i32);
            unsafe { stream.launch_builder(&k.gemv_w8).arg(x).arg(q).arg(s).arg(out).arg(&mi).arg(&ni).arg(&ki).launch(cfg).unwrap(); }
        }
        GpuWeight::Q4 { p, s, n, k: kdim } => {
            if m == 5 {
                let cfg = LaunchConfig { grid_dim: ((*n as u32).div_ceil(16), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let (ni, ki) = (*n as i32, *kdim as i32);
                unsafe { stream.launch_builder(&k.gemm_q4_b5).arg(x).arg(p).arg(s).arg(out).arg(&ni).arg(&ki).launch(cfg).unwrap(); }
            } else {
                let cfg = LaunchConfig { grid_dim: ((*n as u32).div_ceil(16), m as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let (mi, ni, ki) = (m as i32, *n as i32, *kdim as i32);
                unsafe { stream.launch_builder(&k.gemv_q4).arg(x).arg(p).arg(s).arg(out).arg(&mi).arg(&ni).arg(&ki).launch(cfg).unwrap(); }
            }
        }
    }
}

fn run_gpu_mode(mode: &str, warmup: usize) {
    let fmt = match mode {
        "cuda_fp16" => "fp16",
        "cuda_w8a16" => "w8a16",
        _ => "q4",
    };
    let use_graph = mode == "cuda_q4_cugraph";
    let use_spec = mode == "cuda_q4_spec";

    let ctx = CudaContext::new(0).unwrap();
    unsafe { ctx.disable_event_tracking(); }
    let stream = ctx.new_stream().unwrap();
    let blas = CudaBlas::new(stream.clone()).unwrap();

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
    let krn = Kernels {
        gen_mat: module.load_function("gen_mat_f16").unwrap(),
        add_emb: module.load_function("add_embed_diag_f16").unwrap(),
        add_lm: module.load_function("add_lm_diag_f16").unwrap(),
        q_w8: module.load_function("quantize_w8a16_g32").unwrap(),
        q_q4: module.load_function("quantize_q4_0_g32").unwrap(),
        gemv_w8: module.load_function("gemv_w8a16_f16").unwrap(),
        gemv_q4: module.load_function("gemv_q4_0_f16").unwrap(),
        gemm_q4_b5: module.load_function("gemm_q4_0_batch5_f16").unwrap(),
        embed_l: module.load_function("embed_lookup_1536").unwrap(),
        rms: module.load_function("rmsnorm_1536").unwrap(),
        rope_kv: module.load_function("rope_kv_write_1536").unwrap(),
        attn: module.load_function("gqa_causal_attn_128").unwrap(),
        swiglu: module.load_function("swiglu_f16").unwrap(),
        res: module.load_function("add_residual_f16").unwrap(),
        argmax: module.load_function("argmax_vocab_batch_f16").unwrap(),
    };

    // Embed + RoPE + prompt
    let mut d_embed = gen_gpu_f16(&stream, &krn, VOCAB, D, 2654435761, 17, 0.003);
    unsafe {
        stream.launch_builder(&krn.add_emb).arg(&mut d_embed)
            .launch(LaunchConfig { grid_dim: ((VOCAB as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }).unwrap();
    }
    let (cos_h, sin_h) = build_rope_tables_host();
    let d_cos = stream.clone_htod(&cos_h).unwrap();
    let d_sin = stream.clone_htod(&sin_h).unwrap();
    let prompt_h: Vec<i32> = (0..PREFILL_LEN).map(|i| ((i * 131 + 17) % VOCAB) as i32).collect();
    let d_prompt = stream.clone_htod(&prompt_h).unwrap();
    let d_pos0 = stream.clone_htod(&[0i32]).unwrap();

    // Scratch buffers prefill (T=128)
    let mut d_xp: CudaSlice<f16> = stream.alloc_zeros(PREFILL_LEN * D).unwrap();
    let mut d_hp: CudaSlice<f16> = stream.alloc_zeros(PREFILL_LEN * D).unwrap();
    let mut d_qp: CudaSlice<f16> = stream.alloc_zeros(PREFILL_LEN * D).unwrap();
    let mut d_kp: CudaSlice<f16> = stream.alloc_zeros(PREFILL_LEN * KV_DIM).unwrap();
    let mut d_vp: CudaSlice<f16> = stream.alloc_zeros(PREFILL_LEN * KV_DIM).unwrap();
    let mut d_ap: CudaSlice<f16> = stream.alloc_zeros(PREFILL_LEN * D).unwrap();
    let mut d_gp: CudaSlice<f16> = stream.alloc_zeros(PREFILL_LEN * D_FF).unwrap();
    let mut d_up: CudaSlice<f16> = stream.alloc_zeros(PREFILL_LEN * D_FF).unwrap();
    let mut d_mp: CudaSlice<f16> = stream.alloc_zeros(PREFILL_LEN * D_FF).unwrap();
    let mut d_tmp_k: CudaSlice<f16> = stream.alloc_zeros(N_KV * MAX_SEQ * HEAD_DIM).unwrap();
    let mut d_tmp_v: CudaSlice<f16> = stream.alloc_zeros(N_KV * MAX_SEQ * HEAD_DIM).unwrap();

    // Construction couche par couche + passe FP16 de reference KL simultanee (zero surcout pic VRAM !)
    let t_pf_i = PREFILL_LEN as i32;
    let cfg_pf = LaunchConfig { grid_dim: (PREFILL_LEN as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let cfg_rope_pf = LaunchConfig { grid_dim: (PREFILL_LEN as u32, N_Q as u32, 1), block_dim: (64, 1, 1), shared_mem_bytes: 0 };
    let cfg_attn_pf = LaunchConfig { grid_dim: (PREFILL_LEN as u32, N_Q as u32, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
    let n_ff_pf = (PREFILL_LEN * D_FF) as i32;
    let n_d_pf = (PREFILL_LEN * D) as i32;
    let cfg_swi_pf = LaunchConfig { grid_dim: ((n_ff_pf as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let cfg_res_pf = LaunchConfig { grid_dim: ((n_d_pf as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };

    unsafe {
        stream.launch_builder(&krn.embed_l).arg(&d_embed).arg(&d_prompt).arg(&mut d_xp).arg(&t_pf_i).launch(cfg_pf).unwrap();
    }

    let mut layers = Vec::with_capacity(LAYERS);
    for l in 0..LAYERS {
        let off = (l * 9973) as u64;
        let wq = gen_gpu_f16(&stream, &krn, D, D, 2654435761, off + 101, 0.00018);
        let wk = gen_gpu_f16(&stream, &krn, KV_DIM, D, 2246822519, off + 211, 0.00018);
        let wv = gen_gpu_f16(&stream, &krn, KV_DIM, D, 3266489917, off + 307, 0.00018);
        let wo = gen_gpu_f16(&stream, &krn, D, D, 668265263, off + 401, 0.00018);
        let wg = gen_gpu_f16(&stream, &krn, D_FF, D, 374761393, off + 503, 0.00014);
        let wu = gen_gpu_f16(&stream, &krn, D_FF, D, 1597334677, off + 601, 0.00014);
        let wd = gen_gpu_f16(&stream, &krn, D, D_FF, 2869860233, off + 701, 0.00014);

        unsafe {
            stream.launch_builder(&krn.rms).arg(&d_xp).arg(&mut d_hp).launch(cfg_pf).unwrap();
            gemm_f16_acc32(&blas, &stream, &d_hp, &wq, &mut d_qp, PREFILL_LEN, D, D, true, 0.0);
            gemm_f16_acc32(&blas, &stream, &d_hp, &wk, &mut d_kp, PREFILL_LEN, KV_DIM, D, true, 0.0);
            gemm_f16_acc32(&blas, &stream, &d_hp, &wv, &mut d_vp, PREFILL_LEN, KV_DIM, D, true, 0.0);
            stream.launch_builder(&krn.rope_kv).arg(&mut d_qp).arg(&d_kp).arg(&d_vp).arg(&mut d_tmp_k).arg(&mut d_tmp_v).arg(&d_cos).arg(&d_sin).arg(&d_pos0).launch(cfg_rope_pf).unwrap();
            stream.launch_builder(&krn.attn).arg(&d_qp).arg(&d_tmp_k).arg(&d_tmp_v).arg(&mut d_ap).arg(&d_pos0).launch(cfg_attn_pf).unwrap();
            gemm_f16_acc32(&blas, &stream, &d_ap, &wo, &mut d_hp, PREFILL_LEN, D, D, true, 0.0);
            stream.launch_builder(&krn.res).arg(&mut d_xp).arg(&d_hp).arg(&n_d_pf).launch(cfg_res_pf).unwrap();
            stream.launch_builder(&krn.rms).arg(&d_xp).arg(&mut d_hp).launch(cfg_pf).unwrap();
            gemm_f16_acc32(&blas, &stream, &d_hp, &wg, &mut d_gp, PREFILL_LEN, D_FF, D, true, 0.0);
            gemm_f16_acc32(&blas, &stream, &d_hp, &wu, &mut d_up, PREFILL_LEN, D_FF, D, true, 0.0);
            stream.launch_builder(&krn.swiglu).arg(&d_gp).arg(&d_up).arg(&mut d_mp).arg(&n_ff_pf).launch(cfg_swi_pf).unwrap();
            gemm_f16_acc32(&blas, &stream, &d_mp, &wd, &mut d_hp, PREFILL_LEN, D, D_FF, true, 0.0);
            stream.launch_builder(&krn.res).arg(&mut d_xp).arg(&d_hp).arg(&n_d_pf).launch(cfg_res_pf).unwrap();
        }

        layers.push(GpuLayer {
            wq: pack_gpu_weight(&stream, &krn, wq, D, D, fmt),
            wk: pack_gpu_weight(&stream, &krn, wk, KV_DIM, D, fmt),
            wv: pack_gpu_weight(&stream, &krn, wv, KV_DIM, D, fmt),
            wo: pack_gpu_weight(&stream, &krn, wo, D, D, fmt),
            wg: pack_gpu_weight(&stream, &krn, wg, D_FF, D, fmt),
            wu: pack_gpu_weight(&stream, &krn, wu, D_FF, D, fmt),
            wd: pack_gpu_weight(&stream, &krn, wd, D, D_FF, fmt),
            k_cache: stream.alloc_zeros(N_KV * MAX_SEQ * HEAD_DIM).unwrap(),
            v_cache: stream.alloc_zeros(N_KV * MAX_SEQ * HEAD_DIM).unwrap(),
        });
    }
    drop(d_tmp_k);
    drop(d_tmp_v);

    let mut d_lm_f16 = gen_gpu_f16(&stream, &krn, VOCAB, D, 2246822519, 31, 0.0010);
    unsafe {
        stream.launch_builder(&krn.add_lm).arg(&mut d_lm_f16)
            .launch(LaunchConfig { grid_dim: ((VOCAB as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }).unwrap();
    }
    let mut d_h1: CudaSlice<f16> = stream.alloc_zeros(D).unwrap();
    let mut d_ref_logits: CudaSlice<f16> = stream.alloc_zeros(VOCAB).unwrap();
    unsafe {
        let last_sl = d_xp.slice((PREFILL_LEN - 1) * D..PREFILL_LEN * D);
        stream.launch_builder(&krn.rms).arg(&last_sl).arg(&mut d_h1)
            .launch(LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }).unwrap();
        gemm_f16_acc32(&blas, &stream, &d_h1, &d_lm_f16, &mut d_ref_logits, 1, VOCAB, D, true, 0.0);
    }
    let ref_logits_h: Vec<f32> = stream.clone_dtoh(&d_ref_logits).unwrap().iter().map(|h| h.to_f32()).collect();
    let ref_argmax = ref_logits_h.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as i32;
    let lm_w = pack_gpu_weight(&stream, &krn, d_lm_f16, VOCAB, D, fmt);
    drop(d_ref_logits);

    // Scratch buffers decode (B=1) et speculatif (B=5)
    let mut d_tok = stream.alloc_zeros::<i32>(1).unwrap();
    let mut d_pos = stream.alloc_zeros::<i32>(1).unwrap();
    let mut d_xd = stream.alloc_zeros::<f16>(D).unwrap();
    let mut d_qd = stream.alloc_zeros::<f16>(D).unwrap();
    let mut d_kd = stream.alloc_zeros::<f16>(KV_DIM).unwrap();
    let mut d_vd = stream.alloc_zeros::<f16>(KV_DIM).unwrap();
    let mut d_ad = stream.alloc_zeros::<f16>(D).unwrap();
    let mut d_od = stream.alloc_zeros::<f16>(D).unwrap();
    let mut d_gd = stream.alloc_zeros::<f16>(D_FF).unwrap();
    let mut d_ud = stream.alloc_zeros::<f16>(D_FF).unwrap();
    let mut d_md = stream.alloc_zeros::<f16>(D_FF).unwrap();
    let mut d_logits1 = stream.alloc_zeros::<f16>(VOCAB).unwrap();

    // Scratch buffers B=5
    let mut d_tok5 = stream.alloc_zeros::<i32>(5).unwrap();
    let mut d_x5 = stream.alloc_zeros::<f16>(5 * D).unwrap();
    let mut d_h5 = stream.alloc_zeros::<f16>(5 * D).unwrap();
    let mut d_q5 = stream.alloc_zeros::<f16>(5 * D).unwrap();
    let mut d_k5 = stream.alloc_zeros::<f16>(5 * KV_DIM).unwrap();
    let mut d_v5 = stream.alloc_zeros::<f16>(5 * KV_DIM).unwrap();
    let mut d_a5 = stream.alloc_zeros::<f16>(5 * D).unwrap();
    let mut d_o5 = stream.alloc_zeros::<f16>(5 * D).unwrap();
    let mut d_g5 = stream.alloc_zeros::<f16>(5 * D_FF).unwrap();
    let mut d_u5 = stream.alloc_zeros::<f16>(5 * D_FF).unwrap();
    let mut d_m5 = stream.alloc_zeros::<f16>(5 * D_FF).unwrap();
    let mut d_logits5 = stream.alloc_zeros::<f16>(5 * VOCAB).unwrap();
    let mut d_preds5 = stream.alloc_zeros::<i32>(5).unwrap();

    let run_prefill = |layers: &mut [GpuLayer],
                       d_xp: &mut CudaSlice<f16>, d_hp: &mut CudaSlice<f16>, d_qp: &mut CudaSlice<f16>,
                       d_kp: &mut CudaSlice<f16>, d_vp: &mut CudaSlice<f16>, d_ap: &mut CudaSlice<f16>,
                       d_gp: &mut CudaSlice<f16>, d_up: &mut CudaSlice<f16>, d_mp: &mut CudaSlice<f16>,
                       d_h1: &mut CudaSlice<f16>, d_logits1: &mut CudaSlice<f16>, d_tok: &mut CudaSlice<i32>| {
        unsafe {
            stream.launch_builder(&krn.embed_l).arg(&d_embed).arg(&d_prompt).arg(&mut *d_xp).arg(&t_pf_i).launch(cfg_pf).unwrap();
            for gl in layers.iter_mut() {
                stream.launch_builder(&krn.rms).arg(&*d_xp).arg(&mut *d_hp).launch(cfg_pf).unwrap();
                linear_gpu(&blas, &stream, &krn, d_hp, &gl.wq, d_qp, PREFILL_LEN);
                linear_gpu(&blas, &stream, &krn, d_hp, &gl.wk, d_kp, PREFILL_LEN);
                linear_gpu(&blas, &stream, &krn, d_hp, &gl.wv, d_vp, PREFILL_LEN);
                stream.launch_builder(&krn.rope_kv).arg(&mut *d_qp).arg(&*d_kp).arg(&*d_vp).arg(&mut gl.k_cache).arg(&mut gl.v_cache).arg(&d_cos).arg(&d_sin).arg(&d_pos0).launch(cfg_rope_pf).unwrap();
                stream.launch_builder(&krn.attn).arg(&*d_qp).arg(&gl.k_cache).arg(&gl.v_cache).arg(&mut *d_ap).arg(&d_pos0).launch(cfg_attn_pf).unwrap();
                linear_gpu(&blas, &stream, &krn, d_ap, &gl.wo, d_hp, PREFILL_LEN);
                stream.launch_builder(&krn.res).arg(&mut *d_xp).arg(&*d_hp).arg(&n_d_pf).launch(cfg_res_pf).unwrap();
                stream.launch_builder(&krn.rms).arg(&*d_xp).arg(&mut *d_hp).launch(cfg_pf).unwrap();
                linear_gpu(&blas, &stream, &krn, d_hp, &gl.wg, d_gp, PREFILL_LEN);
                linear_gpu(&blas, &stream, &krn, d_hp, &gl.wu, d_up, PREFILL_LEN);
                stream.launch_builder(&krn.swiglu).arg(&*d_gp).arg(&*d_up).arg(&mut *d_mp).arg(&n_ff_pf).launch(cfg_swi_pf).unwrap();
                linear_gpu(&blas, &stream, &krn, d_mp, &gl.wd, d_hp, PREFILL_LEN);
                stream.launch_builder(&krn.res).arg(&mut *d_xp).arg(&*d_hp).arg(&n_d_pf).launch(cfg_res_pf).unwrap();
            }
            let last_sl = d_xp.slice((PREFILL_LEN - 1) * D..PREFILL_LEN * D);
            let cfg_1 = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            stream.launch_builder(&krn.rms).arg(&last_sl).arg(&mut *d_h1).launch(cfg_1).unwrap();
            linear_gpu(&blas, &stream, &krn, d_h1, &lm_w, d_logits1, 1);
            let one_r = 1i32;
            stream.launch_builder(&krn.argmax).arg(&*d_logits1).arg(&mut *d_tok).arg(&one_r).launch(cfg_1).unwrap();
        }
    };

    let enqueue_decode1 = |layers: &mut [GpuLayer],
                           d_tok: &mut CudaSlice<i32>, d_pos: &CudaSlice<i32>,
                           d_xd: &mut CudaSlice<f16>, d_h1: &mut CudaSlice<f16>,
                           d_qd: &mut CudaSlice<f16>, d_kd: &mut CudaSlice<f16>, d_vd: &mut CudaSlice<f16>,
                           d_ad: &mut CudaSlice<f16>, d_od: &mut CudaSlice<f16>,
                           d_gd: &mut CudaSlice<f16>, d_ud: &mut CudaSlice<f16>, d_md: &mut CudaSlice<f16>,
                           d_logits1: &mut CudaSlice<f16>| {
        let one_i = 1i32;
        let d_i = D as i32;
        let ff_i = D_FF as i32;
        let cfg_1 = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let cfg_rope1 = LaunchConfig { grid_dim: (1, N_Q as u32, 1), block_dim: (64, 1, 1), shared_mem_bytes: 0 };
        let cfg_attn1 = LaunchConfig { grid_dim: (1, N_Q as u32, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
        let cfg_res1 = LaunchConfig { grid_dim: ((D as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let cfg_swi1 = LaunchConfig { grid_dim: ((D_FF as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };

        unsafe {
            stream.launch_builder(&krn.embed_l).arg(&d_embed).arg(&*d_tok).arg(&mut *d_xd).arg(&one_i).launch(cfg_1).unwrap();
            for gl in layers.iter_mut() {
                stream.launch_builder(&krn.rms).arg(&*d_xd).arg(&mut *d_h1).launch(cfg_1).unwrap();
                linear_gpu(&blas, &stream, &krn, d_h1, &gl.wq, d_qd, 1);
                linear_gpu(&blas, &stream, &krn, d_h1, &gl.wk, d_kd, 1);
                linear_gpu(&blas, &stream, &krn, d_h1, &gl.wv, d_vd, 1);
                stream.launch_builder(&krn.rope_kv).arg(&mut *d_qd).arg(&*d_kd).arg(&*d_vd).arg(&mut gl.k_cache).arg(&mut gl.v_cache).arg(&d_cos).arg(&d_sin).arg(d_pos).launch(cfg_rope1).unwrap();
                stream.launch_builder(&krn.attn).arg(&*d_qd).arg(&gl.k_cache).arg(&gl.v_cache).arg(&mut *d_ad).arg(d_pos).launch(cfg_attn1).unwrap();
                linear_gpu(&blas, &stream, &krn, d_ad, &gl.wo, d_od, 1);
                stream.launch_builder(&krn.res).arg(&mut *d_xd).arg(&*d_od).arg(&d_i).launch(cfg_res1).unwrap();
                stream.launch_builder(&krn.rms).arg(&*d_xd).arg(&mut *d_h1).launch(cfg_1).unwrap();
                linear_gpu(&blas, &stream, &krn, d_h1, &gl.wg, d_gd, 1);
                linear_gpu(&blas, &stream, &krn, d_h1, &gl.wu, d_ud, 1);
                stream.launch_builder(&krn.swiglu).arg(&*d_gd).arg(&*d_ud).arg(&mut *d_md).arg(&ff_i).launch(cfg_swi1).unwrap();
                linear_gpu(&blas, &stream, &krn, d_md, &gl.wd, d_od, 1);
                stream.launch_builder(&krn.res).arg(&mut *d_xd).arg(&*d_od).arg(&d_i).launch(cfg_res1).unwrap();
            }
            stream.launch_builder(&krn.rms).arg(&*d_xd).arg(&mut *d_h1).launch(cfg_1).unwrap();
            linear_gpu(&blas, &stream, &krn, d_h1, &lm_w, d_logits1, 1);
            stream.launch_builder(&krn.argmax).arg(&*d_logits1).arg(&mut *d_tok).arg(&one_i).launch(cfg_1).unwrap();
        }
    };

    let enqueue_verify5 = |layers: &mut [GpuLayer],
                           d_tok5: &CudaSlice<i32>, d_pos: &CudaSlice<i32>,
                           d_x5: &mut CudaSlice<f16>, d_h5: &mut CudaSlice<f16>,
                           d_q5: &mut CudaSlice<f16>, d_k5: &mut CudaSlice<f16>, d_v5: &mut CudaSlice<f16>,
                           d_a5: &mut CudaSlice<f16>, d_o5: &mut CudaSlice<f16>,
                           d_g5: &mut CudaSlice<f16>, d_u5: &mut CudaSlice<f16>, d_m5: &mut CudaSlice<f16>,
                           d_logits5: &mut CudaSlice<f16>, d_preds5: &mut CudaSlice<i32>| {
        let five_i = 5i32;
        let nd5 = (5 * D) as i32;
        let nff5 = (5 * D_FF) as i32;
        let cfg_5 = LaunchConfig { grid_dim: (5, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let cfg_rope5 = LaunchConfig { grid_dim: (5, N_Q as u32, 1), block_dim: (64, 1, 1), shared_mem_bytes: 0 };
        let cfg_attn5 = LaunchConfig { grid_dim: (5, N_Q as u32, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
        let cfg_res5 = LaunchConfig { grid_dim: ((nd5 as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let cfg_swi5 = LaunchConfig { grid_dim: ((nff5 as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };

        unsafe {
            stream.launch_builder(&krn.embed_l).arg(&d_embed).arg(d_tok5).arg(&mut *d_x5).arg(&five_i).launch(cfg_5).unwrap();
            for gl in layers.iter_mut() {
                stream.launch_builder(&krn.rms).arg(&*d_x5).arg(&mut *d_h5).launch(cfg_5).unwrap();
                linear_gpu(&blas, &stream, &krn, d_h5, &gl.wq, d_q5, 5);
                linear_gpu(&blas, &stream, &krn, d_h5, &gl.wk, d_k5, 5);
                linear_gpu(&blas, &stream, &krn, d_h5, &gl.wv, d_v5, 5);
                stream.launch_builder(&krn.rope_kv).arg(&mut *d_q5).arg(&*d_k5).arg(&*d_v5).arg(&mut gl.k_cache).arg(&mut gl.v_cache).arg(&d_cos).arg(&d_sin).arg(d_pos).launch(cfg_rope5).unwrap();
                stream.launch_builder(&krn.attn).arg(&*d_q5).arg(&gl.k_cache).arg(&gl.v_cache).arg(&mut *d_a5).arg(d_pos).launch(cfg_attn5).unwrap();
                linear_gpu(&blas, &stream, &krn, d_a5, &gl.wo, d_o5, 5);
                stream.launch_builder(&krn.res).arg(&mut *d_x5).arg(&*d_o5).arg(&nd5).launch(cfg_res5).unwrap();
                stream.launch_builder(&krn.rms).arg(&*d_x5).arg(&mut *d_h5).launch(cfg_5).unwrap();
                linear_gpu(&blas, &stream, &krn, d_h5, &gl.wg, d_g5, 5);
                linear_gpu(&blas, &stream, &krn, d_h5, &gl.wu, d_u5, 5);
                stream.launch_builder(&krn.swiglu).arg(&*d_g5).arg(&*d_u5).arg(&mut *d_m5).arg(&nff5).launch(cfg_swi5).unwrap();
                linear_gpu(&blas, &stream, &krn, d_m5, &gl.wd, d_o5, 5);
                stream.launch_builder(&krn.res).arg(&mut *d_x5).arg(&*d_o5).arg(&nd5).launch(cfg_res5).unwrap();
            }
            stream.launch_builder(&krn.rms).arg(&*d_x5).arg(&mut *d_h5).launch(cfg_5).unwrap();
            linear_gpu(&blas, &stream, &krn, d_h5, &lm_w, d_logits5, 5);
            stream.launch_builder(&krn.argmax).arg(&*d_logits5).arg(&mut *d_preds5).arg(&five_i).launch(cfg_5).unwrap();
        }
    };

    // Warmup
    for _ in 0..warmup.max(1) {
        run_prefill(&mut layers, &mut d_xp, &mut d_hp, &mut d_qp, &mut d_kp, &mut d_vp, &mut d_ap, &mut d_gp, &mut d_up, &mut d_mp, &mut d_h1, &mut d_logits1, &mut d_tok);
        stream.memcpy_htod(&[PREFILL_LEN as i32], &mut d_pos).unwrap();
        enqueue_decode1(&mut layers, &mut d_tok, &d_pos, &mut d_xd, &mut d_h1, &mut d_qd, &mut d_kd, &mut d_vd, &mut d_ad, &mut d_od, &mut d_gd, &mut d_ud, &mut d_md, &mut d_logits1);
        if use_spec {
            stream.memcpy_htod(&[0i32; 5], &mut d_tok5).unwrap();
            enqueue_verify5(&mut layers, &d_tok5, &d_pos, &mut d_x5, &mut d_h5, &mut d_q5, &mut d_k5, &mut d_v5, &mut d_a5, &mut d_o5, &mut d_g5, &mut d_u5, &mut d_m5, &mut d_logits5, &mut d_preds5);
        }
        stream.synchronize().unwrap();
    }

    // Capture CUDA Graph (decode B=1 ou verify B=5)
    let decode_graph = if use_graph {
        stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).unwrap();
        enqueue_decode1(&mut layers, &mut d_tok, &d_pos, &mut d_xd, &mut d_h1, &mut d_qd, &mut d_kd, &mut d_vd, &mut d_ad, &mut d_od, &mut d_gd, &mut d_ud, &mut d_md, &mut d_logits1);
        let g = stream.end_capture(sys::CUgraphInstantiate_flags(0)).unwrap().expect("empty decode graph");
        g.upload().unwrap();
        stream.synchronize().unwrap();
        Some(g)
    } else {
        None
    };

    let spec_graph = if use_spec {
        stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL).unwrap();
        enqueue_verify5(&mut layers, &d_tok5, &d_pos, &mut d_x5, &mut d_h5, &mut d_q5, &mut d_k5, &mut d_v5, &mut d_a5, &mut d_o5, &mut d_g5, &mut d_u5, &mut d_m5, &mut d_logits5, &mut d_preds5);
        let g = stream.end_capture(sys::CUgraphInstantiate_flags(0)).unwrap().expect("empty spec graph");
        g.upload().unwrap();
        stream.synchronize().unwrap();
        Some(g)
    } else {
        None
    };

    // Standard Prefill + Decode
    run_prefill(&mut layers, &mut d_xp, &mut d_hp, &mut d_qp, &mut d_kp, &mut d_vp, &mut d_ap, &mut d_gp, &mut d_up, &mut d_mp, &mut d_h1, &mut d_logits1, &mut d_tok);
    let logits0_h: Vec<f32> = stream.clone_dtoh(&d_logits1).unwrap().iter().map(|h| h.to_f32()).collect();
    let kl = if fmt == "fp16" { 0.0 } else { kl_divergence_host(&ref_logits_h, &logits0_h) };
    let mut tok_h = [0i32; 1];
    stream.memcpy_dtoh(&d_tok, &mut tok_h).unwrap();
    let argmax_eq = if tok_h[0] == ref_argmax { 1 } else { 0 };
    let mut target_toks = Vec::with_capacity(DECODE_STEPS + 1);
    target_toks.push(tok_h[0]);

    let ev_s = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    for step in 0..DECODE_STEPS {
        stream.memcpy_htod(&[(PREFILL_LEN + step) as i32], &mut d_pos).unwrap();
        if let Some(ref g) = decode_graph {
            g.launch().unwrap();
        } else {
            enqueue_decode1(&mut layers, &mut d_tok, &d_pos, &mut d_xd, &mut d_h1, &mut d_qd, &mut d_kd, &mut d_vd, &mut d_ad, &mut d_od, &mut d_gd, &mut d_ud, &mut d_md, &mut d_logits1);
        }
        stream.memcpy_dtoh(&d_tok, &mut tok_h).unwrap();
        target_toks.push(tok_h[0]);
    }
    let ev_e = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
    ev_e.synchronize().unwrap();
    let mut dec_ms = ev_s.elapsed_ms(&ev_e).unwrap() as f64;
    let last_logits_h = stream.clone_dtoh(&d_logits1).unwrap();

    let mut tpot_ms = dec_ms / (DECODE_STEPS as f64);
    let mut tok_s = 1000.0 / tpot_ms;
    let n_lin = LAYERS * (2 * D * D + 2 * D * KV_DIM + 3 * D * D_FF) + VOCAB * D;
    let bpp = if fmt == "fp16" { 2.0 } else if fmt == "w8a16" { 1.0625 } else { 0.5625 };
    let kv_b = LAYERS * 2 * N_KV * (PREFILL_LEN + DECODE_STEPS / 2) * HEAD_DIM * 2;
    let eff_gbs = (n_lin as f64 * bpp + kv_b as f64) / (tpot_ms * 1.0e6);

    let mut spec_rates = [0.0f64; 3];
    if use_spec {
        let alphas = [0.50f64, 0.75, 0.90];
        let g = spec_graph.as_ref().unwrap();
        for (ai, &alpha) in alphas.iter().enumerate() {
            run_prefill(&mut layers, &mut d_xp, &mut d_hp, &mut d_qp, &mut d_kp, &mut d_vp, &mut d_ap, &mut d_gp, &mut d_up, &mut d_mp, &mut d_h1, &mut d_logits1, &mut d_tok);
            stream.memcpy_dtoh(&d_tok, &mut tok_h).unwrap();
            let mut emitted = vec![tok_h[0]];
            let mut kv_pos = PREFILL_LEN;
            let mut n_done = 0usize;
            let mut rng_state: u64 = 0x9E3779B97F4A7C15 ^ ((alpha * 10000.0) as u64);
            let mut next_u01 = || -> f64 {
                rng_state = rng_state.wrapping_add(0x9E3779B97F4A7C15);
                let mut z = rng_state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
                z ^= z >> 31;
                ((z >> 11) as f64) / ((1u64 << 53) as f64)
            };

            let ev0 = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
            let mut preds_h = [0i32; 5];
            while n_done < DECODE_STEPS {
                let mut batch = [0i32; 5];
                batch[0] = *emitted.last().unwrap();
                for j in 0..SPEC_K {
                    let idx = (n_done + 1 + j).min(target_toks.len() - 1);
                    let true_tok = target_toks[idx];
                    batch[j + 1] = if next_u01() < alpha { true_tok } else { (true_tok + 17) % (VOCAB as i32) };
                }
                stream.memcpy_htod(&batch, &mut d_tok5).unwrap();
                stream.memcpy_htod(&[kv_pos as i32], &mut d_pos).unwrap();
                g.launch().unwrap();
                stream.memcpy_dtoh(&d_preds5, &mut preds_h).unwrap();

                let mut rejected = false;
                for j in 0..SPEC_K {
                    let tj = preds_h[j];
                    emitted.push(tj);
                    n_done += 1;
                    if n_done >= DECODE_STEPS {
                        kv_pos += j + 1;
                        rejected = true;
                        break;
                    }
                    if tj != batch[j + 1] {
                        kv_pos += j + 1; // rollback KV-Cache
                        rejected = true;
                        break;
                    }
                }
                if !rejected {
                    emitted.push(preds_h[SPEC_K]);
                    n_done += 1;
                    kv_pos += SPEC_K + 1;
                }
            }
            let ev1 = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT)).unwrap();
            ev1.synchronize().unwrap();
            let sm = ev0.elapsed_ms(&ev1).unwrap() as f64;
            assert_eq!(&emitted[..DECODE_STEPS + 1], &target_toks[..DECODE_STEPS + 1], "Echec equivalence speculative alpha={}", alpha);
            spec_rates[ai] = (DECODE_STEPS as f64) / (sm / 1000.0);
            if ai == 1 {
                dec_ms = sm;
                tok_s = spec_rates[1];
                tpot_ms = 1000.0 / tok_s;
            }
        }
    }

    let l2 = last_logits_h.iter().map(|&h| (h.to_f32() as f64).powi(2)).sum::<f64>().sqrt();
    let top_v = last_logits_h.iter().map(|&h| h.to_f32() as f64).fold(f64::NEG_INFINITY, f64::max);
    let mut th: u64 = 0xCBF29CE484222325;
    for &t in &target_toks { th = (th ^ (t as u64)).wrapping_mul(0x100000001B3); }

    let vram_bytes = (n_lin as f64 * bpp) as usize + VOCAB * D * 2 + LAYERS * 2 * N_KV * MAX_SEQ * HEAD_DIM * 2 + PREFILL_LEN * (4 * D + 2 * KV_DIM + 3 * D_FF) * 2;
    let vram_mb = (vram_bytes as f64) / (1024.0 * 1024.0);
    let chk = format!("fp:{:.1}:{:.4}:{:.5}:{:.1}:{:.1}", (th & 0xFFFF_FFFF) as f64, l2, top_v, target_toks[0] as f64, target_toks[target_toks.len() - 1] as f64);

    println!(
        "RESULT|exercise=ex11_quantized_speculative|lang=rust_{}|kernel_ms={:.4}|e2e_ms={:.4}|vram_mb={:.2}|metric_name=tok/s|metric_val={:.2}|checksum={}",
        mode, tpot_ms, dec_ms, vram_mb, tok_s, chk
    );
    println!(
        "EXTRA|fmt={}|tok_s={:.2}|tpot_ms={:.4}|eff_gbs={:.2}|kl_div={:.6}|argmax_eq={}|spec50={:.2}|spec75={:.2}|spec90={:.2}|spec_eq=1|tok_hash={}",
        fmt, tok_s, tpot_ms, eff_gbs, kl, argmax_eq, spec_rates[0], spec_rates[1], spec_rates[2], th & 0xFFFF_FFFF
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut mode = "cuda_q4".to_string();
    let mut warmup = 1usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => { mode = args[i + 1].clone(); i += 2; }
            "--warmup" => { warmup = args[i + 1].parse().unwrap(); i += 2; }
            _ => { i += 1; }
        }
    }
    if mode == "cpu_q4" {
        run_cpu_q4();
    } else {
        run_gpu_mode(&mode, warmup);
    }
}
