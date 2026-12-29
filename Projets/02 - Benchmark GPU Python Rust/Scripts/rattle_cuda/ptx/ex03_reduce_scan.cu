extern "C" __global__ void scan_blocks(
    const unsigned int* __restrict__ inp,
    unsigned int* __restrict__ out,
    unsigned int* __restrict__ block_sums,
    unsigned int n
) {
    __shared__ unsigned int temp[512];
    unsigned int tid = threadIdx.x;
    unsigned int base = blockIdx.x * 512u;
    unsigned int i0 = base + tid;
    unsigned int i1 = base + tid + 256u;

    temp[tid] = (i0 < n) ? inp[i0] : 0u;
    temp[tid + 256u] = (i1 < n) ? inp[i1] : 0u;

    unsigned int offset = 1u;
    for (unsigned int d = 256u; d > 0u; d >>= 1u) {
        __syncthreads();
        if (tid < d) {
            unsigned int ai = offset * (2u * tid + 1u) - 1u;
            unsigned int bi = offset * (2u * tid + 2u) - 1u;
            temp[bi] += temp[ai];
        }
        offset <<= 1u;
    }

    if (tid == 0u) {
        block_sums[blockIdx.x] = temp[511u];
        temp[511u] = 0u;
    }

    for (unsigned int d = 1u; d < 512u; d <<= 1u) {
        offset >>= 1u;
        __syncthreads();
        if (tid < d) {
            unsigned int ai = offset * (2u * tid + 1u) - 1u;
            unsigned int bi = offset * (2u * tid + 2u) - 1u;
            unsigned int t = temp[ai];
            temp[ai] = temp[bi];
            temp[bi] += t;
        }
    }

    __syncthreads();
    if (i0 < n) out[i0] = temp[tid];
    if (i1 < n) out[i1] = temp[tid + 256u];
}

extern "C" __global__ void add_offsets(
    const unsigned int* __restrict__ offsets,
    unsigned int* __restrict__ data,
    unsigned int n
) {
    unsigned int tid = threadIdx.x;
    unsigned int base = blockIdx.x * 512u;
    unsigned int i0 = base + tid;
    unsigned int i1 = base + tid + 256u;
    unsigned int off = offsets[blockIdx.x];
    if (i0 < n) data[i0] += off;
    if (i1 < n) data[i1] += off;
}
