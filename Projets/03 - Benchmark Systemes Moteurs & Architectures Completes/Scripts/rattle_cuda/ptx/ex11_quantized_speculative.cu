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
