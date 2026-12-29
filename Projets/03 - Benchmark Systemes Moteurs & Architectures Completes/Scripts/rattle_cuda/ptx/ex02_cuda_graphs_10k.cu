extern "C" __global__ void micro_step(
    const float* __restrict__ y_in,
    const float* __restrict__ x,
    float* __restrict__ y_out,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ gamma,
    const float* __restrict__ scale_ptr,
    int step_k,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float sc = scale_ptr[0];
        float a = alpha[step_k];
        float b = beta[step_k];
        float g = gamma[step_k];
        y_out[i] = sc * (a * y_in[i] + b * x[i] + g);
    }
}
