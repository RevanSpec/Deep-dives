extern "C" __global__ void hist256_privatized(
    const unsigned int* __restrict__ data,
    unsigned int* __restrict__ hist,
    unsigned int n_words
) {
    __shared__ unsigned int local_hist[256];
    unsigned int tid = threadIdx.x;
    local_hist[tid] = 0u;
    __syncthreads();

    unsigned int stride = blockDim.x * gridDim.x;
    for (unsigned int i = blockIdx.x * blockDim.x + tid; i < n_words; i += stride) {
        unsigned int w = data[i];
        atomicAdd(&local_hist[w & 0xFFu], 1u);
        atomicAdd(&local_hist[(w >> 8u) & 0xFFu], 1u);
        atomicAdd(&local_hist[(w >> 16u) & 0xFFu], 1u);
        atomicAdd(&local_hist[(w >> 24u) & 0xFFu], 1u);
    }

    __syncthreads();
    unsigned int cnt = local_hist[tid];
    if (cnt > 0u) {
        atomicAdd(&hist[tid], cnt);
    }
}
