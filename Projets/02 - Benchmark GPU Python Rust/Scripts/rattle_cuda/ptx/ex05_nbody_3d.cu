extern "C" __global__ void nbody_tiled(
    const float* __restrict__ px,
    const float* __restrict__ py,
    const float* __restrict__ pz,
    const float* __restrict__ mass,
    float* __restrict__ ax,
    float* __restrict__ ay,
    float* __restrict__ az,
    int n,
    float eps2
) {
    __shared__ float sx[256];
    __shared__ float sy[256];
    __shared__ float sz[256];
    __shared__ float sm[256];

    int i = blockIdx.x * 256 + threadIdx.x;
    float xi = (i < n) ? px[i] : 0.0f;
    float yi = (i < n) ? py[i] : 0.0f;
    float zi = (i < n) ? pz[i] : 0.0f;

    float fx = 0.0f;
    float fy = 0.0f;
    float fz = 0.0f;

    int num_tiles = (n + 255) / 256;
    for (int t = 0; t < num_tiles; ++t) {
        int j = t * 256 + threadIdx.x;
        if (j < n) {
            sx[threadIdx.x] = px[j];
            sy[threadIdx.x] = py[j];
            sz[threadIdx.x] = pz[j];
            sm[threadIdx.x] = mass[j];
        } else {
            sx[threadIdx.x] = 0.0f;
            sy[threadIdx.x] = 0.0f;
            sz[threadIdx.x] = 0.0f;
            sm[threadIdx.x] = 0.0f;
        }
        __syncthreads();

        #pragma unroll 8
        for (int k = 0; k < 256; ++k) {
            float dx = sx[k] - xi;
            float dy = sy[k] - yi;
            float dz = sz[k] - zi;
            float d2 = dx * dx + dy * dy + dz * dz + eps2;
            float inv_d = rsqrtf(d2);
            float inv_d3 = inv_d * inv_d * inv_d;
            float s = sm[k] * inv_d3;
            fx += dx * s;
            fy += dy * s;
            fz += dz * s;
        }
        __syncthreads();
    }

    if (i < n) {
        ax[i] = fx;
        ay[i] = fy;
        az[i] = fz;
    }
}
