extern "C" __global__ void stencil_halo_2d(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int h,
    int w
) {
    // Tuile 16x16 + halo 1 cellule -> 18x19 (padding +1 anti bank-conflicts)
    __shared__ float tile[18][19];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int r0 = blockIdx.y * 16;
    int c0 = blockIdx.x * 16;

    // Chargement cooperatif de la tuile 18x18 (324 elements par 256 threads)
    int tid = ty * 16 + tx;
    for (int idx = tid; idx < 324; idx += 256) {
        int lr = idx / 18;
        int lc = idx - lr * 18;
        int gr = r0 + lr;
        int gc = c0 + lc;
        tile[lr][lc] = (gr < h && gc < w) ? src[gr * w + gc] : 0.0f;
    }
    __syncthreads();

    int gr = r0 + ty + 1;
    int gc = c0 + tx + 1;
    if (gr < h - 1 && gc < w - 1) {
        int sr = ty + 1;
        int sc = tx + 1;
        float val = 0.50f * tile[sr][sc]
            + 0.10f * (tile[sr - 1][sc] + tile[sr + 1][sc] + tile[sr][sc - 1] + tile[sr][sc + 1])
            + 0.025f * (tile[sr - 1][sc - 1] + tile[sr - 1][sc + 1] + tile[sr + 1][sc - 1] + tile[sr + 1][sc + 1]);
        dst[gr * w + gc] = val;
    }
}

extern "C" __global__ void stencil_strided_2d(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int h,
    int w
) {
    // Acces non-coalesces intentionnels (threadIdx.x varie la ligne -> stride = W = 2050 floats)
    int gr = blockIdx.x * 16 + threadIdx.x + 1;
    int gc = blockIdx.y * 16 + threadIdx.y + 1;
    if (gr < h - 1 && gc < w - 1) {
        int up = (gr - 1) * w;
        int mid = gr * w;
        int dn = (gr + 1) * w;
        dst[mid + gc] = 0.50f * src[mid + gc]
            + 0.10f * (src[up + gc] + src[dn + gc] + src[mid + gc - 1] + src[mid + gc + 1])
            + 0.025f * (src[up + gc - 1] + src[up + gc + 1] + src[dn + gc - 1] + src[dn + gc + 1]);
    }
}
