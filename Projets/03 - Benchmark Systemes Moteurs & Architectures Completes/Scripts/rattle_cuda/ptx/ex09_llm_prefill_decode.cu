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
