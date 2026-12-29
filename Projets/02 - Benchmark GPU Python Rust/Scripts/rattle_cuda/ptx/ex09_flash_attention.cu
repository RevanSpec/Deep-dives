// Online-Softmax FlashAttention causale en SRAM (8 warps x 4 lignes Q = 32 lignes Q par bloc -> 4x moins de lectures K/V)
extern "C" __global__ void flash_attn_causal_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int seq_len
) {
    __shared__ float sk[32][64];
    __shared__ float sv[32][64];

    int h = blockIdx.y;
    int warp_id = threadIdx.x >> 5;   // 0..7
    int lane = threadIdx.x & 31;      // 0..31 (2 dims/lane -> D = 64)
    int q_base_row = blockIdx.x * 32 + warp_id * 4;
    int head_off = h * seq_len * 64;

    float q0[4], q1[4], o0[4], o1[4], m_i[4], l_i[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int qr = q_base_row + r;
        int qb = head_off + qr * 64;
        q0[r] = (qr < seq_len) ? Q[qb + lane] : 0.0f;
        q1[r] = (qr < seq_len) ? Q[qb + lane + 32] : 0.0f;
        o0[r] = 0.0f;
        o1[r] = 0.0f;
        m_i[r] = -1.0e30f;
        l_i[r] = 0.0f;
    }

    int max_q_in_block = blockIdx.x * 32 + 31;
    if (max_q_in_block >= seq_len) max_q_in_block = seq_len - 1;
    int num_kv_tiles = (max_q_in_block + 32) / 32;

    for (int tile = 0; tile < num_kv_tiles; ++tile) {
        int j0 = tile * 32;
        for (int idx = threadIdx.x; idx < 2048; idx += 256) {
            int r = idx >> 6;
            int d = idx & 63;
            int gj = j0 + r;
            int off = head_off + gj * 64 + d;
            sk[r][d] = (gj < seq_len) ? K[off] : 0.0f;
            sv[r][d] = (gj < seq_len) ? V[off] : 0.0f;
        }
        __syncthreads();

        int max_w_row = q_base_row + 3;
        int j_lim = max_w_row - j0 + 1;
        if (j_lim > 32) j_lim = 32;

        for (int kc = 0; kc < j_lim; ++kc) {
            int gj = j0 + kc;
            float k0 = sk[kc][lane];
            float k1 = sk[kc][lane + 32];
            float v0 = sv[kc][lane];
            float v1 = sv[kc][lane + 32];

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int qr = q_base_row + r;
                if (gj <= qr && qr < seq_len) {
                    float dot = q0[r] * k0 + q1[r] * k1;
                    dot += __shfl_xor_sync(0xffffffffu, dot, 16);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 8);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                    float score = dot * 0.125f;
                    float m_new = fmaxf(m_i[r], score);
                    float alpha = expf(m_i[r] - m_new);
                    float p = expf(score - m_new);
                    l_i[r] = l_i[r] * alpha + p;
                    o0[r] = o0[r] * alpha + p * v0;
                    o1[r] = o1[r] * alpha + p * v1;
                    m_i[r] = m_new;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int qr = q_base_row + r;
        if (qr < seq_len) {
            float inv_l = 1.0f / l_i[r];
            int ob = head_off + qr * 64;
            O[ob + lane] = o0[r] * inv_l;
            O[ob + lane + 32] = o1[r] * inv_l;
        }
    }
}
