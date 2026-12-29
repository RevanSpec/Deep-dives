struct InstanceData {
    float4 pos_r;
    float4 phase_col;
};

extern "C" __global__ void cull_and_compact(
    const InstanceData* __restrict__ inst,
    const float* __restrict__ planes, // 6*4
    float cam_x, float cam_y, float cam_z, float time_s,
    unsigned int* __restrict__ vis0,
    unsigned int* __restrict__ vis1,
    unsigned int* __restrict__ vis2,
    unsigned int* __restrict__ cnts,
    int n_inst
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_inst) return;
    InstanceData d = inst[i];
    float y = d.pos_r.y + 0.35f * sinf(time_s * 2.0f + d.phase_col.x);
    float r = d.pos_r.w * 1.45f;
    #pragma unroll
    for (int p = 0; p < 6; p++) {
        float px = planes[p * 4 + 0], py = planes[p * 4 + 1], pz = planes[p * 4 + 2], pw = planes[p * 4 + 3];
        if (px * d.pos_r.x + py * y + pz * d.pos_r.z + pw < -r) return;
    }
    float dx = d.pos_r.x - cam_x, dy = y - cam_y, dz = d.pos_r.z - cam_z;
    float dist = sqrtf(dx * dx + dy * dy + dz * dz);
    if (dist < 42.0f)      vis0[atomicAdd(&cnts[0], 1u)] = (unsigned int)i;
    else if (dist < 95.0f) vis1[atomicAdd(&cnts[1], 1u)] = (unsigned int)i;
    else                   vis2[atomicAdd(&cnts[2], 1u)] = (unsigned int)i;
}

extern "C" __global__ void clear_gbuffer(unsigned int* __restrict__ depth_u, unsigned int* __restrict__ albedo_u, int n_px) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_px) {
        depth_u[i] = 0x3F800000u; // 1.0f
        albedo_u[i] = 0u;
    }
}

__device__ __forceinline__ float4 mul_vp(const float* vp, float3 w) {
    return make_float4(
        vp[0]*w.x + vp[4]*w.y + vp[8]*w.z + vp[12],
        vp[1]*w.x + vp[5]*w.y + vp[9]*w.z + vp[13],
        vp[2]*w.x + vp[6]*w.y + vp[10]*w.z + vp[14],
        vp[3]*w.x + vp[7]*w.y + vp[11]*w.z + vp[15]
    );
}

// Rasteriseur compute logiciel sur G-Buffer 1920x1080 (atomicMin Depth32 + Albedo RGBA8)
extern "C" __global__ void raster_lod_compute(
    const InstanceData* __restrict__ inst,
    const unsigned int* __restrict__ vis_ids,
    const unsigned int* __restrict__ cnt_ptr,
    const float4* __restrict__ mesh_v,
    const float* __restrict__ vp,
    float time_s,
    int tri_start,
    int tri_count,
    unsigned int* __restrict__ depth_u,
    unsigned int* __restrict__ albedo_u
) {
    unsigned int n_vis = cnt_ptr[0];
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total_tris = n_vis * (unsigned int)tri_count;
    if (tid >= total_tris) return;
    unsigned int slot = tid / (unsigned int)tri_count;
    int t_local = (int)(tid - slot * (unsigned int)tri_count);
    unsigned int idx = vis_ids[slot];

    InstanceData d = inst[idx];
    float cy = d.pos_r.y + 0.35f * sinf(time_s * 2.0f + d.phase_col.x);
    float sc = d.pos_r.w;
    int vb = (tri_start + t_local) * 3;
    float4 a0 = mesh_v[vb + 0], a1 = mesh_v[vb + 1], a2 = mesh_v[vb + 2];

    float4 c0 = mul_vp(vp, make_float3(d.pos_r.x + a0.x * sc, cy + a0.y * sc, d.pos_r.z + a0.z * sc));
    float4 c1 = mul_vp(vp, make_float3(d.pos_r.x + a1.x * sc, cy + a1.y * sc, d.pos_r.z + a1.z * sc));
    float4 c2 = mul_vp(vp, make_float3(d.pos_r.x + a2.x * sc, cy + a2.y * sc, d.pos_r.z + a2.z * sc));
    if (c0.w <= 0.1f || c1.w <= 0.1f || c2.w <= 0.1f) return;

    float iw0 = 1.0f / c0.w, iw1 = 1.0f / c1.w, iw2 = 1.0f / c2.w;
    float x0 = (c0.x * iw0 * 0.5f + 0.5f) * 1920.0f, y0 = (0.5f - c0.y * iw0 * 0.5f) * 1080.0f, z0 = c0.z * iw0;
    float x1 = (c1.x * iw1 * 0.5f + 0.5f) * 1920.0f, y1 = (0.5f - c1.y * iw1 * 0.5f) * 1080.0f, z1 = c1.z * iw1;
    float x2 = (c2.x * iw2 * 0.5f + 0.5f) * 1920.0f, y2 = (0.5f - c2.y * iw2 * 0.5f) * 1080.0f, z2 = c2.z * iw2;

    float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    if (area <= 0.0f) return; // Backface culling (Y inverse en ecran)
    float inv_area = 1.0f / area;

    int min_x = max(0, (int)floorf(fminf(x0, fminf(x1, x2))));
    int max_x = min(1919, (int)ceilf(fmaxf(x0, fmaxf(x1, x2))));
    int min_y = max(0, (int)floorf(fminf(y0, fminf(y1, y2))));
    int max_y = min(1079, (int)ceilf(fmaxf(y0, fmaxf(y1, y2))));
    if (min_x > max_x || min_y > max_y) return;

    // Borne pour eviter les triangles geants proches de la camera
    if ((max_x - min_x) > 128) max_x = min_x + 128;
    if ((max_y - min_y) > 128) max_y = min_y + 128;

    unsigned int rgba = ((unsigned int)(d.phase_col.y * 255.0f))
                      | (((unsigned int)(d.phase_col.z * 255.0f)) << 8)
                      | (((unsigned int)(d.phase_col.w * 255.0f)) << 16)
                      | (255u << 24);

    for (int py = min_y; py <= max_y; py++) {
        float fy = (float)py + 0.5f;
        for (int px = min_x; px <= max_x; px++) {
            float fx = (float)px + 0.5f;
            float w0 = ((x1 - fx) * (y2 - fy) - (y1 - fy) * (x2 - fx)) * inv_area;
            float w1 = ((x2 - fx) * (y0 - fy) - (y2 - fy) * (x0 - fx)) * inv_area;
            float w2 = 1.0f - w0 - w1;
            if (w0 >= 0.0f && w1 >= 0.0f && w2 >= 0.0f) {
                float z = w0 * z0 + w1 * z1 + w2 * z2;
                if (z >= 0.0f && z <= 1.0f) {
                    unsigned int zu = __float_as_uint(z);
                    int pi = py * 1920 + px;
                    if (atomicMin(&depth_u[pi], zu) > zu) {
                        albedo_u[pi] = rgba;
                    }
                }
            }
        }
    }
}
