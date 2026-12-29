// GEMV Q4_0 : 8 warps = 8 lignes/bloc (256 threads), x[4096] en SRAM,
// 100% coalesced sur qs (32 threads lisent 32 uint32 consecutifs = 128 octets/transaction) !
extern "C" __global__ void gemv_q4_0(
    const unsigned int* __restrict__ qs,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int out_rows
) {
    __shared__ float sx[4096];
    for (int i = threadIdx.x; i < 4096; i += 256) {
        sx[i] = x[i];
    }
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp_id;
    if (row >= out_rows) return;

    int word_row_base = row * 512;
    int blk_row_base = row * 128;
    float acc = 0.0f;

    #pragma unroll
    for (int w_idx = lane; w_idx < 512; w_idx += 32) {
        unsigned int w = qs[word_row_base + w_idx];
        float sc = scales[blk_row_base + (w_idx >> 2)];
        int xw = w_idx * 8;
        float b_acc = 0.0f;
        b_acc += ((float)((w) & 0xFu) - 8.0f) * sx[xw + 0];
        b_acc += ((float)((w >> 4) & 0xFu) - 8.0f) * sx[xw + 1];
        b_acc += ((float)((w >> 8) & 0xFu) - 8.0f) * sx[xw + 2];
        b_acc += ((float)((w >> 12) & 0xFu) - 8.0f) * sx[xw + 3];
        b_acc += ((float)((w >> 16) & 0xFu) - 8.0f) * sx[xw + 4];
        b_acc += ((float)((w >> 20) & 0xFu) - 8.0f) * sx[xw + 5];
        b_acc += ((float)((w >> 24) & 0xFu) - 8.0f) * sx[xw + 6];
        b_acc += ((float)((w >> 28) & 0xFu) - 8.0f) * sx[xw + 7];
        acc += b_acc * sc;
    }

    acc += __shfl_down_sync(0xffffffffu, acc, 16);
    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);
    if (lane == 0) {
        y[row] = acc;
    }
}

extern "C" __global__ void update_x_step(
    const float* __restrict__ x0,
    const float* __restrict__ y,
    float* __restrict__ x,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] = x0[i] + 0.001f * y[i];
    }
}
