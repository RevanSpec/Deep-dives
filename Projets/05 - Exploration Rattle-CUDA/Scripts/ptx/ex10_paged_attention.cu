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
