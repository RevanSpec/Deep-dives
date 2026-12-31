// lab06_llm_kernels.cu — Vrais kernels CUDA sm_86 pour LAB-06
// Partagés à l'identique entre Rust/CUDA (cudarc) et Rattle-CUDA (proved-o3 via rcuda_sys).
// Formats réels : GGUF Q4_0 (18B / 32 weights), GGUF Q8_0 (34B / 32 weights),
// GGUF BitNet I2_S (32B / 128 ternary weights + f32 tensor scale), FP32 RMSNorm / RoPE / GQA / SwiGLU.

typedef unsigned char uint8_t;
typedef signed char int8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

// ============================================================================
// 1. GGUF Q4_0 GEMV (exact GGML block_q4_0 layout: 2B f16 d + 16B qs)
//    GGML nibble ordering: low nibble -> j in 0..15, high nibble -> j+16 in 16..31
//    1 warp (32 threads) per output row. Grid = (rows, 1, 1), Block = (32, 1, 1)
//    Or multi-warp block (e.g. Block = (128, 1, 1) = 4 warps = 4 rows per block).
// ============================================================================
extern "C" __global__ void gemv_q4_0_f32(
    const uint8_t* __restrict__ w_q4,
    const float* __restrict__ x,
    const float* __restrict__ bias, // may be NULL
    float* __restrict__ y,
    int rows,
    int cols
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= rows) return;

    int n_blocks = cols >> 5; // cols / 32
    size_t row_bytes = (size_t)n_blocks * 18u;
    const uint8_t* row_ptr = w_q4 + (size_t)warp_id * row_bytes;

    // 4 threads per Q4_0 block (8 blocks per warp step): contiguous 4-byte reads per lane
    int blk_in_step = lane >> 2; // 0..7
    int sub = lane & 3;          // 0..3 (each handles 4 bytes = 8 weights)
    int j_off = sub << 2;        // 0, 4, 8, 12

    float sum = 0.0f;
    for (int b = blk_in_step; b < n_blocks; b += 8) {
        const uint8_t* blk = row_ptr + (size_t)b * 18u;
        uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float d = fp16_to_f32(d_bits);
        const uint8_t* qs = blk + 2 + j_off;
        const float* xb0 = x + (b << 5) + j_off;
        const float* xb1 = xb0 + 16;
        float bsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint8_t byte = qs[k];
            int q0 = (int)(byte & 0x0Fu) - 8;
            int q1 = (int)(byte >> 4) - 8;
            bsum = fmaf((float)q0, xb0[k], bsum);
            bsum = fmaf((float)q1, xb1[k], bsum);
        }
        sum = fmaf(d, bsum, sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        if (bias != nullptr) sum += bias[warp_id];
        y[warp_id] = sum;
    }
}

// ============================================================================
// 2. GGUF Q8_0 GEMV (exact GGML block_q8_0 layout: 2B f16 d + 32B int8 qs)
//    Used for Qwen2.5-0.5B LM head (`output.weight`: [151936, 896]).
// ============================================================================
extern "C" __global__ void gemv_q8_0_f32(
    const uint8_t* __restrict__ w_q8,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= rows) return;

    int n_blocks = cols >> 5;
    size_t row_bytes = (size_t)n_blocks * 34u;
    const uint8_t* row_ptr = w_q8 + (size_t)warp_id * row_bytes;

    // 4 threads per Q8_0 block (8 blocks per warp step): each sub-lane reads 8 contiguous int8s
    int blk_in_step = lane >> 2;
    int sub = lane & 3;
    int j_off = sub << 3; // 0, 8, 16, 24

    float sum = 0.0f;
    for (int b = blk_in_step; b < n_blocks; b += 8) {
        const uint8_t* blk = row_ptr + (size_t)b * 34u;
        uint16_t d_bits = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
        float d = fp16_to_f32(d_bits);
        const int8_t* qs = (const int8_t*)(blk + 2 + j_off);
        const float* xb = x + (b << 5) + j_off;
        float bsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            bsum = fmaf((float)qs[k], xb[k], bsum);
        }
        sum = fmaf(d, bsum, sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        y[warp_id] = sum;
    }
}

// ============================================================================
// 3. GGUF BitNet I2_S GEMV (128 ternary weights in 32 bytes, 4 interleaved groups)
//    Byte j in 0..31 encodes elements j, j+32, j+64, j+96 in 2-bit pairs (MSB->LSB)
//    code 0 -> -1, 1 -> 0, 2 -> +1, multiplied by per-tensor f32 scale.
// ============================================================================
extern "C" __global__ void gemv_i2_s_f32(
    const uint8_t* __restrict__ w_i2,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols,
    float scale
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= rows) return;

    int n_groups = cols >> 7; // cols / 128
    const uint8_t* row_ptr = w_i2 + (size_t)warp_id * (size_t)(cols >> 2);

    float sum = 0.0f;
    for (int g = 0; g < n_groups; ++g) {
        const uint8_t* gptr = row_ptr + (size_t)g * 32u;
        const float* xg = x + (g << 7);
        uint8_t byte = gptr[lane];
        int q0 = (int)((byte >> 6) & 3u) - 1;
        int q1 = (int)((byte >> 4) & 3u) - 1;
        int q2 = (int)((byte >> 2) & 3u) - 1;
        int q3 = (int)(byte & 3u) - 1;
        sum = fmaf((float)q0, xg[lane], sum);
        sum = fmaf((float)q1, xg[lane + 32], sum);
        sum = fmaf((float)q2, xg[lane + 64], sum);
        sum = fmaf((float)q3, xg[lane + 96], sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        y[warp_id] = sum * scale;
    }
}

// ============================================================================
// 4. RMSNorm (single block of 256 threads)
// ============================================================================
extern "C" __global__ void rms_norm_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int dim,
    float eps
) {
    __shared__ float sdata[32];
    int tid = threadIdx.x;
    float ss = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        float v = x[i];
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    if ((tid & 31) == 0) sdata[tid >> 5] = ss;
    __syncthreads();
    float total = 0.0f;
    if (tid < 32) {
        int nwarps = blockDim.x >> 5;
        total = (tid < nwarps) ? sdata[tid] : 0.0f;
        total = warp_reduce_sum(total);
    }
    if (tid == 0) sdata[0] = rsqrtf(total / (float)dim + eps);
    __syncthreads();
    float inv = sdata[0];
    for (int i = tid; i < dim; i += blockDim.x) {
        out[i] = x[i] * inv * weight[i];
    }
}

// ============================================================================
// 5. RoPE (NeoX half-split style used by Qwen2 & BitNet) + write KV into cache
// ============================================================================
extern "C" __global__ void rope_and_kv_store_f32(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ k_cache, // [max_seq, kv_dim]
    float* __restrict__ v_cache, // [max_seq, kv_dim]
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int pos,
    float rope_theta
) {
    int half = head_dim >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_q = n_heads * half;
    if (idx < total_q) {
        int h = idx / half;
        int i = idx % half;
        float freq = powf(rope_theta, -2.0f * (float)i / (float)head_dim);
        float ang = (float)pos * freq;
        float cs = cosf(ang);
        float sn = sinf(ang);
        int off = h * head_dim;
        float q0 = q[off + i];
        float q1 = q[off + half + i];
        q[off + i]        = q0 * cs - q1 * sn;
        q[off + half + i] = q0 * sn + q1 * cs;
    }
    int total_k = n_kv_heads * half;
    if (idx < total_k) {
        int h = idx / half;
        int i = idx % half;
        float freq = powf(rope_theta, -2.0f * (float)i / (float)head_dim);
        float ang = (float)pos * freq;
        float cs = cosf(ang);
        float sn = sinf(ang);
        int off = h * head_dim;
        float k0 = k[off + i];
        float k1 = k[off + half + i];
        float rk0 = k0 * cs - k1 * sn;
        float rk1 = k0 * sn + k1 * cs;
        k[off + i]        = rk0;
        k[off + half + i] = rk1;
        int kv_dim = n_kv_heads * head_dim;
        size_t base = (size_t)pos * (size_t)kv_dim + (size_t)off;
        k_cache[base + i]        = rk0;
        k_cache[base + half + i] = rk1;
        v_cache[base + i]        = v[off + i];
        v_cache[base + half + i] = v[off + half + i];
    }
}

// ============================================================================
// 6. GQA Decode Attention (1 block = 1 query head, online softmax over 0..=pos)
//    Block = (head_dim, 1, 1) (e.g. 64 for Qwen2.5, 128 for BitNet)
// ============================================================================
extern "C" __global__ void gqa_decode_attn_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int seq_len // pos + 1
) {
    int h = blockIdx.x;
    if (h >= n_heads) return;
    int d = threadIdx.x;
    if (d >= head_dim) return;

    int group = n_heads / n_kv_heads;
    int kvh = h / group;
    int kv_dim = n_kv_heads * head_dim;
    float q_val = q[h * head_dim + d];
    float inv_sqrt_d = rsqrtf((float)head_dim);

    __shared__ float s_warp[4];
    __shared__ float s_m;
    __shared__ float s_l;
    __shared__ float s_alpha;
    __shared__ float s_w;

    int lane = d & 31;
    int wid = d >> 5;
    int nwarps = head_dim >> 5;
    float acc = 0.0f;
    if (d == 0) {
        s_m = -1e30f;
        s_l = 0.0f;
    }
    __syncthreads();

    for (int t = 0; t < seq_len; ++t) {
        size_t koff = (size_t)t * (size_t)kv_dim + (size_t)kvh * (size_t)head_dim;
        float prod = warp_reduce_sum(q_val * k_cache[koff + d]);
        if (lane == 0) s_warp[wid] = prod;
        __syncthreads();
        if (d == 0) {
            float dot = 0.0f;
            for (int w = 0; w < nwarps; ++w) dot += s_warp[w];
            float score = dot * inv_sqrt_d;
            float m_new = fmaxf(s_m, score);
            float alpha = expf(s_m - m_new);
            float w = expf(score - m_new);
            s_l = s_l * alpha + w;
            s_m = m_new;
            s_alpha = alpha;
            s_w = w;
        }
        __syncthreads();
        acc = acc * s_alpha + s_w * v_cache[koff + d];
    }
    out[h * head_dim + d] = acc / s_l;
}

// ============================================================================
// 7. SwiGLU (silu(gate) * up), ReLU^2*up (BitNet), and Residual Add
// ============================================================================
extern "C" __global__ void swiglu_mul_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float silu = g / (1.0f + expf(-g));
    out[i] = silu * up[i];
}

extern "C" __global__ void relu2_mul_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = fmaxf(gate[i], 0.0f);
    out[i] = (g * g) * up[i];
}

extern "C" __global__ void vec_add_inplace_f32(
    float* __restrict__ a,
    const float* __restrict__ b,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    a[i] += b[i];
}

// ============================================================================
// 8. Argmax on GPU (returns top token ID in out_idx[0] & logit in out_val[0])
// ============================================================================
extern "C" __global__ void argmax_f32(
    const float* __restrict__ logits,
    int n,
    int* __restrict__ out_idx,
    float* __restrict__ out_val
) {
    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    int tid = threadIdx.x;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_val[tid + stride] > s_val[tid]) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_idx[0] = s_idx[0];
        out_val[0] = s_val[0];
    }
}

// ============================================================================
// 10. GGUF Q6_K GEMV (210B/block of 256 elems: ql[128]+qh[64]+scales[16]+fp16 d)
//     1 warp (32 lanes) per output row — used for Qwen2.5-Coder-1.5B output.weight
// ============================================================================
extern "C" __global__ void gemv_q6_k_f32(
    const uint8_t* __restrict__ w_q6k,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= rows) return;

    int nb = cols >> 8; // cols / 256
    const uint8_t* row_ptr = w_q6k + (size_t)warp_id * (size_t)nb * 210u;
    int is = lane >> 4; // 0 for 0..15, 1 for 16..31

    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bp = row_ptr + (size_t)b * 210u;
        const uint8_t* ql = bp;
        const uint8_t* qh = bp + 128;
        const int8_t* sc = (const int8_t*)(bp + 192);
        uint16_t d_bits = (uint16_t)bp[208] | ((uint16_t)bp[209] << 8);
        float d = fp16_to_f32(d_bits);
        const float* xb = x + (b << 8);

        // First half (0..128)
        uint8_t ql0 = ql[lane];
        uint8_t ql1 = ql[lane + 32];
        uint8_t qh0 = qh[lane];
        int q1 = (int)((ql0 & 0xFu) | (((qh0 >> 0) & 3u) << 4)) - 32;
        int q2 = (int)((ql1 & 0xFu) | (((qh0 >> 2) & 3u) << 4)) - 32;
        int q3 = (int)((ql0 >> 4)   | (((qh0 >> 4) & 3u) << 4)) - 32;
        int q4 = (int)((ql1 >> 4)   | (((qh0 >> 6) & 3u) << 4)) - 32;
        float acc0 = (float)sc[is + 0] * (float)q1 * xb[lane + 0]
                   + (float)sc[is + 2] * (float)q2 * xb[lane + 32]
                   + (float)sc[is + 4] * (float)q3 * xb[lane + 64]
                   + (float)sc[is + 6] * (float)q4 * xb[lane + 96];

        // Second half (128..256)
        uint8_t ql2 = ql[64 + lane];
        uint8_t ql3 = ql[96 + lane];
        uint8_t qh1 = qh[32 + lane];
        int q5 = (int)((ql2 & 0xFu) | (((qh1 >> 0) & 3u) << 4)) - 32;
        int q6 = (int)((ql3 & 0xFu) | (((qh1 >> 2) & 3u) << 4)) - 32;
        int q7 = (int)((ql2 >> 4)   | (((qh1 >> 4) & 3u) << 4)) - 32;
        int q8 = (int)((ql3 >> 4)   | (((qh1 >> 6) & 3u) << 4)) - 32;
        float acc1 = (float)sc[8 + is + 0] * (float)q5 * xb[128 + lane + 0]
                   + (float)sc[8 + is + 2] * (float)q6 * xb[128 + lane + 32]
                   + (float)sc[8 + is + 4] * (float)q7 * xb[128 + lane + 64]
                   + (float)sc[8 + is + 6] * (float)q8 * xb[128 + lane + 96];

        sum = fmaf(d, acc0 + acc1, sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) y[warp_id] = sum;
}

// ============================================================================
// 9. FP32 GEMV (used for Mamba-130M SafeTensors F32 projections on dGPU P1)
// ============================================================================
extern "C" __global__ void gemv_f32(
    const float* __restrict__ w,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ y,
    int rows,
    int cols
) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= rows) return;
    const float* row = w + (size_t)warp_id * (size_t)cols;
    float sum = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        sum = fmaf(row[c], x[c], sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        if (bias != nullptr) sum += bias[warp_id];
        y[warp_id] = sum;
    }
}
