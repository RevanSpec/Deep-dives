extern "C" __global__ void spmv_light_rows(
    const unsigned int* __restrict__ light_rows,
    int n_light,
    const unsigned int* __restrict__ row_ptr,
    const unsigned int* __restrict__ col_idx,
    const float* __restrict__ vals,
    const float* __restrict__ x,
    const float* __restrict__ b,
    float* __restrict__ y
) {
    // CSR-Vector : 16 threads (demi-warp) par ligne legere -> acces 100% coalesces sur col_idx/vals
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int row_slot = gid >> 4;
    int lane = gid & 15;
    if (row_slot >= n_light) return;

    unsigned int r = light_rows[row_slot];
    unsigned int start = row_ptr[r];
    unsigned int end = row_ptr[r + 1];
    float acc = 0.0f;
    for (unsigned int p = start + lane; p < end; p += 16) {
        acc += vals[p] * __ldg(&x[col_idx[p]]);
    }
    acc += __shfl_down_sync(0xffffffffu, acc, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 2);
    acc += __shfl_down_sync(0xffffffffu, acc, 1);
    if (lane == 0) {
        y[r] = acc + b[r];
    }
}

extern "C" __global__ void spmv_heavy_rows(
    const unsigned int* __restrict__ heavy_rows,
    int n_heavy,
    const unsigned int* __restrict__ row_ptr,
    const unsigned int* __restrict__ col_idx,
    const float* __restrict__ vals,
    const float* __restrict__ x,
    const float* __restrict__ b,
    float* __restrict__ y
) {
    __shared__ float sdata[256];
    int bidx = blockIdx.x;
    if (bidx >= n_heavy) return;
    unsigned int r = heavy_rows[bidx];
    unsigned int start = row_ptr[r];
    unsigned int end = row_ptr[r + 1];
    int tx = threadIdx.x;

    float acc = 0.0f;
    for (unsigned int p = start + tx; p < end; p += 256) {
        acc += vals[p] * __ldg(&x[col_idx[p]]);
    }
    sdata[tx] = acc;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tx < stride) {
            sdata[tx] += sdata[tx + stride];
        }
        __syncthreads();
    }
    if (tx == 0) {
        y[r] = sdata[0] + b[r];
    }
}

extern "C" __global__ void spmv_naive_1t(
    int m,
    const unsigned int* __restrict__ row_ptr,
    const unsigned int* __restrict__ col_idx,
    const float* __restrict__ vals,
    const float* __restrict__ x,
    const float* __restrict__ b,
    float* __restrict__ y
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= m) return;
    unsigned int start = row_ptr[r];
    unsigned int end = row_ptr[r + 1];
    float acc = 0.0f;
    for (unsigned int p = start; p < end; ++p) {
        acc += vals[p] * __ldg(&x[col_idx[p]]);
    }
    y[r] = acc + b[r];
}
