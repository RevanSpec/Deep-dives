// 1 passe fusionnee : RMSNorm + RoPE + SwiGLU (1 bloc de 256 threads par token de dim 4096 -> 8 paires/thread en registres)
extern "C" __global__ void llm_block_fused(
    const float* __restrict__ x,
    const float* __restrict__ u,
    const float* __restrict__ gamma,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    float* __restrict__ y,
    int seq_len
) {
    __shared__ float ssum[256];
    int t = blockIdx.x;
    int tx = threadIdx.x;
    int base = t * 4096;

    float x0_reg[8];
    float x1_reg[8];
    float local_ss = 0.0f;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int k = tx + j * 256; // 0..2047
        int d0 = k * 2;
        float v0 = x[base + d0];
        float v1 = x[base + d0 + 1];
        x0_reg[j] = v0;
        x1_reg[j] = v1;
        local_ss += v0 * v0 + v1 * v1;
    }

    ssum[tx] = local_ss;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tx < stride) {
            ssum[tx] += ssum[tx + stride];
        }
        __syncthreads();
    }
    float inv_rms = rsqrtf(ssum[0] * (1.0f / 4096.0f) + 1.0e-6f);

    int pos = t % seq_len;
    int rope_base = pos * 2048;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int k = tx + j * 256;
        int d0 = k * 2;
        float nx0 = x0_reg[j] * inv_rms * gamma[d0];
        float nx1 = x1_reg[j] * inv_rms * gamma[d0 + 1];
        float cs = cos_tab[rope_base + k];
        float sn = sin_tab[rope_base + k];
        float r0 = nx0 * cs - nx1 * sn;
        float r1 = nx0 * sn + nx1 * cs;
        float s0 = r0 / (1.0f + expf(-r0));
        float s1 = r1 / (1.0f + expf(-r1));
        y[base + d0] = s0 * u[base + d0];
        y[base + d0 + 1] = s1 * u[base + d0 + 1];
    }
}
