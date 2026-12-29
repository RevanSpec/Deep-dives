extern "C" __global__ void fill_churn(
    float* __restrict__ buf,
    const float* __restrict__ resident,
    int n,
    unsigned int seed
) {
    float rv = resident[0];
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        unsigned int u = (unsigned int)i;
        buf[i] = (float)(((u * 2654435761u) ^ seed) >> 24) * 0.001f + rv;
    }
}
