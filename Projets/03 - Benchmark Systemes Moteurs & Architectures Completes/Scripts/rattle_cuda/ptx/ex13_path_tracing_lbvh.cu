struct Tri {
    float4 v0; // xyz, mat_bits
    float4 e1;
    float4 e2;
    float4 n;
};

struct BvhNode {
    float4 bmin; // xyz, left_bits
    float4 bmax; // xyz, right_bits
};

__device__ __forceinline__ unsigned int expand_bits_10(unsigned int v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

extern "C" __global__ void lbvh_morton_keys(
    const Tri* __restrict__ tris,
    unsigned long long* __restrict__ keys,
    unsigned int* __restrict__ indices,
    float smin_x, float smin_y, float smin_z,
    float inv_ex, float inv_ey, float inv_ez,
    int n_tris
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_tris) return;
    Tri tr = tris[i];
    float3 p0 = make_float3(tr.v0.x, tr.v0.y, tr.v0.z);
    float3 p1 = make_float3(p0.x + tr.e1.x, p0.y + tr.e1.y, p0.z + tr.e1.z);
    float3 p2 = make_float3(p0.x + tr.e2.x, p0.y + tr.e2.y, p0.z + tr.e2.z);
    float cx = 0.5f * (fminf(p0.x, fminf(p1.x, p2.x)) + fmaxf(p0.x, fmaxf(p1.x, p2.x)));
    float cy = 0.5f * (fminf(p0.y, fminf(p1.y, p2.y)) + fmaxf(p0.y, fmaxf(p1.y, p2.y)));
    float cz = 0.5f * (fminf(p0.z, fminf(p1.z, p2.z)) + fmaxf(p0.z, fmaxf(p1.z, p2.z)));
    unsigned int xi = (unsigned int)fminf(fmaxf((cx - smin_x) * inv_ex * 1024.0f, 0.0f), 1023.0f);
    unsigned int yi = (unsigned int)fminf(fmaxf((cy - smin_y) * inv_ey * 1024.0f, 0.0f), 1023.0f);
    unsigned int zi = (unsigned int)fminf(fmaxf((cz - smin_z) * inv_ez * 1024.0f, 0.0f), 1023.0f);
    unsigned int m = (expand_bits_10(xi) << 2) | (expand_bits_10(yi) << 1) | expand_bits_10(zi);
    keys[i] = (((unsigned long long)m) << 32) | (unsigned long long)i;
    indices[i] = (unsigned int)i;
}

// Karras 2012 construction parallele de l'arbre binaire + feuilles
__device__ __forceinline__ int karras_delta(const unsigned long long* keys, int i, int j, int n_tris) {
    if (j < 0 || j >= n_tris) return -1;
    return __clzll(keys[i] ^ keys[j]);
}

extern "C" __global__ void lbvh_init_leaves(
    const Tri* __restrict__ in_tris,
    const unsigned int* __restrict__ sorted_idx,
    Tri* __restrict__ out_tris,
    BvhNode* __restrict__ nodes,
    int n_tris
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_tris) return;
    Tri tr = in_tris[sorted_idx[i]];
    out_tris[i] = tr;
    float3 p0 = make_float3(tr.v0.x, tr.v0.y, tr.v0.z);
    float3 p1 = make_float3(p0.x + tr.e1.x, p0.y + tr.e1.y, p0.z + tr.e1.z);
    float3 p2 = make_float3(p0.x + tr.e2.x, p0.y + tr.e2.y, p0.z + tr.e2.z);
    int lf = (n_tris - 1) + i;
    nodes[lf].bmin = make_float4(fminf(p0.x, fminf(p1.x, p2.x)), fminf(p0.y, fminf(p1.y, p2.y)), fminf(p0.z, fminf(p1.z, p2.z)), __uint_as_float((unsigned int)i));
    nodes[lf].bmax = make_float4(fmaxf(p0.x, fmaxf(p1.x, p2.x)), fmaxf(p0.y, fmaxf(p1.y, p2.y)), fmaxf(p0.z, fmaxf(p1.z, p2.z)), __uint_as_float(0xFFFFFFFFu));
}

extern "C" __global__ void lbvh_build_internals(
    const unsigned long long* __restrict__ keys,
    BvhNode* __restrict__ nodes,
    int* __restrict__ parents,
    int n_tris
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n_int = n_tris - 1;
    if (i >= n_int) return;
    int d = (karras_delta(keys, i, i + 1, n_tris) > karras_delta(keys, i, i - 1, n_tris)) ? 1 : -1;
    int d_min = karras_delta(keys, i, i - d, n_tris);
    int l_max = 2;
    while (karras_delta(keys, i, i + l_max * d, n_tris) > d_min) l_max <<= 1;
    int l = 0;
    for (int t = l_max >> 1; t >= 1; t >>= 1) {
        if (karras_delta(keys, i, i + (l + t) * d, n_tris) > d_min) l += t;
    }
    int j = i + l * d;
    int d_node = karras_delta(keys, i, j, n_tris);
    int s = 0;
    int step = (l + 1) >> 1;
    while (true) {
        if (karras_delta(keys, i, i + (s + step) * d, n_tris) > d_node) s += step;
        if (step <= 1) break;
        step = (step + 1) >> 1;
    }
    int split = i + s * d + (d < 0 ? d : 0);
    int lo = i < j ? i : j;
    int hi = i > j ? i : j;
    int left = (lo == split) ? (n_int + split) : split;
    int right = (hi == split + 1) ? (n_int + split + 1) : (split + 1);
    nodes[i].bmin.w = __uint_as_float((unsigned int)left);
    nodes[i].bmax.w = __uint_as_float((unsigned int)right);
    parents[left] = i;
    parents[right] = i;
    if (i == 0) parents[0] = -1;
}

extern "C" __global__ void lbvh_refit_aabb(
    volatile float* nodes_f,
    const int* __restrict__ parents,
    int* counters,
    int n_tris
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_tris) return;
    int cur = parents[(n_tris - 1) + i];
    while (cur >= 0) {
        int prev = atomicAdd(&counters[cur], 1);
        if (prev == 0) return;
        __threadfence();
        int cb = cur * 8;
        int l = (int)__float_as_uint(nodes_f[cb + 3]);
        int r = (int)__float_as_uint(nodes_f[cb + 7]);
        int lb = l * 8;
        int rb = r * 8;
        float lx0 = nodes_f[lb + 0], ly0 = nodes_f[lb + 1], lz0 = nodes_f[lb + 2];
        float lx1 = nodes_f[lb + 4], ly1 = nodes_f[lb + 5], lz1 = nodes_f[lb + 6];
        float rx0 = nodes_f[rb + 0], ry0 = nodes_f[rb + 1], rz0 = nodes_f[rb + 2];
        float rx1 = nodes_f[rb + 4], ry1 = nodes_f[rb + 5], rz1 = nodes_f[rb + 6];
        nodes_f[cb + 0] = fminf(lx0, rx0);
        nodes_f[cb + 1] = fminf(ly0, ry0);
        nodes_f[cb + 2] = fminf(lz0, rz0);
        nodes_f[cb + 4] = fmaxf(lx1, rx1);
        nodes_f[cb + 5] = fmaxf(ly1, ry1);
        nodes_f[cb + 6] = fmaxf(lz1, rz1);
        __threadfence();
        cur = parents[cur];
    }
}

__device__ __forceinline__ unsigned int pcg_u32(unsigned int v) {
    v = v * 747796405u + 2891336453u;
    unsigned int w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (w >> 22u) ^ w;
}
__device__ __forceinline__ float rng_f32(unsigned int pix, unsigned int spp, unsigned int b, unsigned int dim) {
    unsigned int s = pix * 1973u + spp * 9277u + b * 26699u + dim * 374761393u;
    return (float)(pcg_u32(s) >> 8u) * (1.0f / 16777216.0f);
}
__device__ __forceinline__ float3 f3_cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ float f3_dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float3 f3_norm(float3 a) {
    float inv = rsqrtf(fmaxf(f3_dot(a, a), 1e-24f));
    return make_float3(a.x * inv, a.y * inv, a.z * inv);
}
__device__ __forceinline__ float3 onb_dir(float3 n, float lx, float ly, float lz) {
    float3 up = (fabsf(n.y) < 0.99f) ? make_float3(0.0f, 1.0f, 0.0f) : make_float3(1.0f, 0.0f, 0.0f);
    float3 t = f3_norm(f3_cross(up, n));
    float3 b = f3_cross(n, t);
    return f3_norm(make_float3(t.x * lx + b.x * ly + n.x * lz, t.y * lx + b.y * ly + n.y * lz, t.z * lx + b.z * ly + n.z * lz));
}

__device__ __forceinline__ float hit_aabb(float3 ro, float3 inv_d, float4 bmin, float4 bmax, float tmax) {
    float tx0 = (bmin.x - ro.x) * inv_d.x, tx1 = (bmax.x - ro.x) * inv_d.x;
    float ty0 = (bmin.y - ro.y) * inv_d.y, ty1 = (bmax.y - ro.y) * inv_d.y;
    float tz0 = (bmin.z - ro.z) * inv_d.z, tz1 = (bmax.z - ro.z) * inv_d.z;
    float tn = fmaxf(fmaxf(fminf(tx0, tx1), fminf(ty0, ty1)), fmaxf(fminf(tz0, tz1), 0.0f));
    float tf = fminf(fminf(fmaxf(tx0, tx1), fmaxf(ty0, ty1)), fminf(fmaxf(tz0, tz1), tmax));
    return (tf >= tn) ? tn : 1e30f;
}

__device__ int trace_bvh(const BvhNode* __restrict__ nodes, const Tri* __restrict__ tris, float3 ro, float3 rd, float tmax, float* out_t) {
    float3 inv_d = make_float3(
        fabsf(rd.x) > 1e-9f ? 1.0f / rd.x : 1e9f,
        fabsf(rd.y) > 1e-9f ? 1.0f / rd.y : 1e9f,
        fabsf(rd.z) > 1e-9f ? 1.0f / rd.z : 1e9f
    );
    int stack[48];
    int sp = 0;
    float best_t = tmax;
    int best_tri = -1;
    if (hit_aabb(ro, inv_d, nodes[0].bmin, nodes[0].bmax, best_t) < 1e29f) stack[sp++] = 0;
    const int N_INT = 99999;

    while (sp > 0) {
        int idx = stack[--sp];
        if (idx >= N_INT) {
            int ti = (int)__float_as_uint(nodes[idx].bmin.w);
            Tri tr = tris[ti];
            float3 e1 = make_float3(tr.e1.x, tr.e1.y, tr.e1.z);
            float3 e2 = make_float3(tr.e2.x, tr.e2.y, tr.e2.z);
            float3 pvec = f3_cross(rd, e2);
            float det = f3_dot(e1, pvec);
            if (fabsf(det) > 1e-8f) {
                float inv_det = 1.0f / det;
                float3 tvec = make_float3(ro.x - tr.v0.x, ro.y - tr.v0.y, ro.z - tr.v0.z);
                float u = f3_dot(tvec, pvec) * inv_det;
                if (u >= 0.0f && u <= 1.0f) {
                    float3 qvec = f3_cross(tvec, e1);
                    float v = f3_dot(rd, qvec) * inv_det;
                    if (v >= 0.0f && u + v <= 1.0f) {
                        float t = f3_dot(e2, qvec) * inv_det;
                        if (t > 1e-4f && t < best_t) { best_t = t; best_tri = ti; }
                    }
                }
            }
        } else {
            int l = (int)__float_as_uint(nodes[idx].bmin.w);
            int r = (int)__float_as_uint(nodes[idx].bmax.w);
            float dl = hit_aabb(ro, inv_d, nodes[l].bmin, nodes[l].bmax, best_t);
            float dr = hit_aabb(ro, inv_d, nodes[r].bmin, nodes[r].bmax, best_t);
            if (dl < 1e29f && dr < 1e29f) {
                if (dl < dr) { if (sp + 2 <= 48) { stack[sp++] = r; stack[sp++] = l; } }
                else         { if (sp + 2 <= 48) { stack[sp++] = l; stack[sp++] = r; } }
            } else if (dl < 1e29f) { if (sp < 48) stack[sp++] = l; }
            else if (dr < 1e29f)   { if (sp < 48) stack[sp++] = r; }
        }
    }
    *out_t = best_t;
    return best_tri;
}

extern "C" __global__ void pathtrace_megakernel(
    const BvhNode* __restrict__ nodes,
    const Tri* __restrict__ tris,
    float* __restrict__ hdr_out,
    unsigned long long* __restrict__ ray_count
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= 921600) return;
    int y = pix / 1280;
    int x = pix - y * 1280;
    const float PI = 3.14159265359f;
    const float fov_scale = 0.41421356237f; // tan(22.5 deg)
    const float aspect = 1280.0f / 720.0f;
    float3 acc = make_float3(0.0f, 0.0f, 0.0f);
    unsigned int lrays = 0;

    for (unsigned int s = 0; s < 16; s++) {
        float jx = rng_f32((unsigned int)pix, s, 0, 0);
        float jy = rng_f32((unsigned int)pix, s, 0, 1);
        float u = (((float)x + jx) / 1280.0f * 2.0f - 1.0f) * aspect * fov_scale;
        float v = (1.0f - ((float)y + jy) / 720.0f * 2.0f) * fov_scale;
        float3 ro = make_float3(0.0f, 2.35f, 4.95f);
        float3 rd = f3_norm(make_float3(u, v - 0.06f, -1.0f));
        float3 thr = make_float3(1.0f, 1.0f, 1.0f);

        for (unsigned int b = 0; b < 4; b++) {
            lrays++;
            float t = 1e20f;
            int tid = trace_bvh(nodes, tris, ro, rd, 1e20f, &t);
            if (tid < 0) break;
            Tri tr = tris[tid];
            unsigned int mat = __float_as_uint(tr.v0.w);
            float3 hp = make_float3(ro.x + rd.x * t, ro.y + rd.y * t, ro.z + rd.z * t);
            float3 n = make_float3(tr.n.x, tr.n.y, tr.n.z);
            bool front = f3_dot(rd, n) < 0.0f;
            if (!front) n = make_float3(-n.x, -n.y, -n.z);

            if (mat == 7u) {
                if (b == 0u) { acc.x += thr.x * 14.0f; acc.y += thr.y * 13.0f; acc.z += thr.z * 11.0f; }
                break;
            }
            float r1 = rng_f32((unsigned int)pix, s, b + 1u, 2u);
            float r2 = rng_f32((unsigned int)pix, s, b + 1u, 3u);
            float r3 = rng_f32((unsigned int)pix, s, b + 1u, 4u);

            if (mat == 6u) {
                float eta = front ? (1.0f / 1.5f) : 1.5f;
                float cos_i = fminf(fmaxf(-f3_dot(rd, n), 0.0f), 1.0f);
                float sin2_t = eta * eta * (1.0f - cos_i * cos_i);
                float omc = 1.0f - cos_i;
                float refl_p = 0.04f + 0.96f * omc * omc * omc * omc * omc;
                if (sin2_t > 1.0f || r1 < refl_p) {
                    float d = 2.0f * f3_dot(rd, n);
                    rd = f3_norm(make_float3(rd.x - d * n.x, rd.y - d * n.y, rd.z - d * n.z));
                    ro = make_float3(hp.x + n.x * 1e-3f, hp.y + n.y * 1e-3f, hp.z + n.z * 1e-3f);
                } else {
                    float cos_t = sqrtf(1.0f - sin2_t);
                    float k = eta * cos_i - cos_t;
                    rd = f3_norm(make_float3(eta * rd.x + k * n.x, eta * rd.y + k * n.y, eta * rd.z + k * n.z));
                    ro = make_float3(hp.x - n.x * 1e-3f, hp.y - n.y * 1e-3f, hp.z - n.z * 1e-3f);
                }
                thr.x *= 0.96f; thr.y *= 0.98f; thr.z *= 0.99f;
            } else if (mat == 4u || mat == 5u) {
                float3 alb = (mat == 4u) ? make_float3(0.95f, 0.76f, 0.35f) : make_float3(0.88f, 0.90f, 0.92f);
                float rough = (mat == 4u) ? 0.18f : 0.08f;
                float d = 2.0f * f3_dot(rd, n);
                float3 refl = make_float3(rd.x - d * n.x, rd.y - d * n.y, rd.z - d * n.z);
                float phi = 2.0f * PI * r1;
                float cos_t = sqrtf((1.0f - r2) / (1.0f + (rough * rough - 1.0f) * r2));
                float sin_t = sqrtf(fmaxf(1.0f - cos_t * cos_t, 0.0f));
                float3 jit = onb_dir(n, sin_t * cosf(phi), sin_t * sinf(phi), cos_t);
                rd = f3_norm(make_float3(refl.x + rough * jit.x, refl.y + rough * jit.y, refl.z + rough * jit.z));
                if (f3_dot(rd, n) <= 0.0f) rd = f3_norm(refl);
                ro = make_float3(hp.x + n.x * 1e-3f, hp.y + n.y * 1e-3f, hp.z + n.z * 1e-3f);
                thr.x *= alb.x; thr.y *= alb.y; thr.z *= alb.z;
            } else {
                float3 alb = (mat == 1u) ? make_float3(0.78f, 0.16f, 0.14f) :
                             (mat == 2u) ? make_float3(0.16f, 0.72f, 0.22f) :
                             (mat == 3u) ? make_float3(0.18f, 0.38f, 0.82f) : make_float3(0.74f, 0.73f, 0.71f);
                float lx = (r3 < 0.5f) ? (-1.4f + 1.2f * r1) : (0.2f + 1.2f * r1);
                float lz = -0.7f + 1.2f * r2;
                float3 to_l = make_float3(lx - hp.x, 4.94f - hp.y, lz - hp.z);
                float dist2 = fmaxf(f3_dot(to_l, to_l), 1e-4f);
                float dist = sqrtf(dist2);
                float3 ldir = make_float3(to_l.x / dist, to_l.y / dist, to_l.z / dist);
                float ndl = f3_dot(n, ldir);
                if (ndl > 0.0f && ldir.y > 0.0f) {
                    lrays++;
                    float st = 1e20f;
                    float3 so = make_float3(hp.x + n.x * 1e-3f, hp.y + n.y * 1e-3f, hp.z + n.z * 1e-3f);
                    if (trace_bvh(nodes, tris, so, ldir, dist - 2e-3f, &st) < 0) {
                        float f = (ndl * ldir.y / dist2) * (2.0f * 1.44f / PI);
                        acc.x += thr.x * alb.x * 14.0f * f;
                        acc.y += thr.y * alb.y * 13.0f * f;
                        acc.z += thr.z * alb.z * 11.0f * f;
                    }
                }
                float phi = 2.0f * PI * r1;
                float rad = sqrtf(r2);
                float lzc = sqrtf(fmaxf(1.0f - r2, 0.0f));
                rd = onb_dir(n, rad * cosf(phi), rad * sinf(phi), lzc);
                ro = make_float3(hp.x + n.x * 1e-3f, hp.y + n.y * 1e-3f, hp.z + n.z * 1e-3f);
                thr.x *= alb.x; thr.y *= alb.y; thr.z *= alb.z;
            }
            if (b >= 2u) {
                float ps = fminf(fmaxf(fmaxf(thr.x, fmaxf(thr.y, thr.z)), 0.1f), 0.95f);
                if (rng_f32((unsigned int)pix, s, b + 1u, 5u) > ps) break;
                thr.x /= ps; thr.y /= ps; thr.z /= ps;
            }
        }
    }
    hdr_out[pix * 3 + 0] = acc.x * (1.0f / 16.0f);
    hdr_out[pix * 3 + 1] = acc.y * (1.0f / 16.0f);
    hdr_out[pix * 3 + 2] = acc.z * (1.0f / 16.0f);
    atomicAdd(ray_count, (unsigned long long)lrays);
}

// ---------- Wavefront Path Tracing (files de rayons actives compactees par rebond) ----------
struct RayState {
    float4 ro_pix;   // ro.xyz, pix_bits
    float4 rd_alive; // rd.xyz, alive_bits
    float4 thr_pad;  // thr.xyz, pad
};

extern "C" __global__ void wf_raygen(RayState* __restrict__ rays, int spp_idx) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= 921600) return;
    int y = pix / 1280;
    int x = pix - y * 1280;
    float jx = rng_f32((unsigned int)pix, (unsigned int)spp_idx, 0u, 0u);
    float jy = rng_f32((unsigned int)pix, (unsigned int)spp_idx, 0u, 1u);
    float u = (((float)x + jx) / 1280.0f * 2.0f - 1.0f) * (1280.0f / 720.0f) * 0.41421356237f;
    float v = (1.0f - ((float)y + jy) / 720.0f * 2.0f) * 0.41421356237f;
    float3 rd = f3_norm(make_float3(u, v - 0.06f, -1.0f));
    rays[pix].ro_pix = make_float4(0.0f, 2.35f, 4.95f, __uint_as_float((unsigned int)pix));
    rays[pix].rd_alive = make_float4(rd.x, rd.y, rd.z, __uint_as_float(1u));
    rays[pix].thr_pad = make_float4(1.0f, 1.0f, 1.0f, 0.0f);
}

extern "C" __global__ void wf_intersect_and_shade(
    const BvhNode* __restrict__ nodes,
    const Tri* __restrict__ tris,
    const RayState* __restrict__ in_rays,
    RayState* __restrict__ out_rays,
    int* __restrict__ out_count,
    float* __restrict__ hdr_out,
    unsigned long long* __restrict__ ray_count,
    int n_active,
    int spp_idx,
    int bounce
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_active) return;
    RayState rs = in_rays[i];
    unsigned int pix = __float_as_uint(rs.ro_pix.w);
    float3 ro = make_float3(rs.ro_pix.x, rs.ro_pix.y, rs.ro_pix.z);
    float3 rd = make_float3(rs.rd_alive.x, rs.rd_alive.y, rs.rd_alive.z);
    float3 thr = make_float3(rs.thr_pad.x, rs.thr_pad.y, rs.thr_pad.z);
    const float PI = 3.14159265359f;

    unsigned int lrays = 1;
    float t = 1e20f;
    int tid = trace_bvh(nodes, tris, ro, rd, 1e20f, &t);
    if (tid < 0) { atomicAdd(ray_count, (unsigned long long)lrays); return; }

    Tri tr = tris[tid];
    unsigned int mat = __float_as_uint(tr.v0.w);
    float3 hp = make_float3(ro.x + rd.x * t, ro.y + rd.y * t, ro.z + rd.z * t);
    float3 n = make_float3(tr.n.x, tr.n.y, tr.n.z);
    bool front = f3_dot(rd, n) < 0.0f;
    if (!front) n = make_float3(-n.x, -n.y, -n.z);

    if (mat == 7u) {
        if (bounce == 0) {
            hdr_out[pix * 3 + 0] += thr.x * (14.0f / 16.0f);
            hdr_out[pix * 3 + 1] += thr.y * (13.0f / 16.0f);
            hdr_out[pix * 3 + 2] += thr.z * (11.0f / 16.0f);
        }
        atomicAdd(ray_count, (unsigned long long)lrays);
        return;
    }

    float r1 = rng_f32(pix, (unsigned int)spp_idx, (unsigned int)(bounce + 1), 2u);
    float r2 = rng_f32(pix, (unsigned int)spp_idx, (unsigned int)(bounce + 1), 3u);
    float r3 = rng_f32(pix, (unsigned int)spp_idx, (unsigned int)(bounce + 1), 4u);

    if (mat == 6u) {
        float eta = front ? (1.0f / 1.5f) : 1.5f;
        float cos_i = fminf(fmaxf(-f3_dot(rd, n), 0.0f), 1.0f);
        float sin2_t = eta * eta * (1.0f - cos_i * cos_i);
        float omc = 1.0f - cos_i;
        float refl_p = 0.04f + 0.96f * omc * omc * omc * omc * omc;
        if (sin2_t > 1.0f || r1 < refl_p) {
            float d = 2.0f * f3_dot(rd, n);
            rd = f3_norm(make_float3(rd.x - d * n.x, rd.y - d * n.y, rd.z - d * n.z));
            ro = make_float3(hp.x + n.x * 1e-3f, hp.y + n.y * 1e-3f, hp.z + n.z * 1e-3f);
        } else {
            float cos_t = sqrtf(1.0f - sin2_t);
            float k = eta * cos_i - cos_t;
            rd = f3_norm(make_float3(eta * rd.x + k * n.x, eta * rd.y + k * n.y, eta * rd.z + k * n.z));
            ro = make_float3(hp.x - n.x * 1e-3f, hp.y - n.y * 1e-3f, hp.z - n.z * 1e-3f);
        }
        thr.x *= 0.96f; thr.y *= 0.98f; thr.z *= 0.99f;
    } else if (mat == 4u || mat == 5u) {
        float3 alb = (mat == 4u) ? make_float3(0.95f, 0.76f, 0.35f) : make_float3(0.88f, 0.90f, 0.92f);
        float rough = (mat == 4u) ? 0.18f : 0.08f;
        float d = 2.0f * f3_dot(rd, n);
        float3 refl = make_float3(rd.x - d * n.x, rd.y - d * n.y, rd.z - d * n.z);
        float phi = 2.0f * PI * r1;
        float cos_t = sqrtf((1.0f - r2) / (1.0f + (rough * rough - 1.0f) * r2));
        float sin_t = sqrtf(fmaxf(1.0f - cos_t * cos_t, 0.0f));
        float3 jit = onb_dir(n, sin_t * cosf(phi), sin_t * sinf(phi), cos_t);
        rd = f3_norm(make_float3(refl.x + rough * jit.x, refl.y + rough * jit.y, refl.z + rough * jit.z));
        if (f3_dot(rd, n) <= 0.0f) rd = f3_norm(refl);
        ro = make_float3(hp.x + n.x * 1e-3f, hp.y + n.y * 1e-3f, hp.z + n.z * 1e-3f);
        thr.x *= alb.x; thr.y *= alb.y; thr.z *= alb.z;
    } else {
        float3 alb = (mat == 1u) ? make_float3(0.78f, 0.16f, 0.14f) :
                     (mat == 2u) ? make_float3(0.16f, 0.72f, 0.22f) :
                     (mat == 3u) ? make_float3(0.18f, 0.38f, 0.82f) : make_float3(0.74f, 0.73f, 0.71f);
        float lx = (r3 < 0.5f) ? (-1.4f + 1.2f * r1) : (0.2f + 1.2f * r1);
        float lz = -0.7f + 1.2f * r2;
        float3 to_l = make_float3(lx - hp.x, 4.94f - hp.y, lz - hp.z);
        float dist2 = fmaxf(f3_dot(to_l, to_l), 1e-4f);
        float dist = sqrtf(dist2);
        float3 ldir = make_float3(to_l.x / dist, to_l.y / dist, to_l.z / dist);
        float ndl = f3_dot(n, ldir);
        if (ndl > 0.0f && ldir.y > 0.0f) {
            lrays++;
            float st = 1e20f;
            float3 so = make_float3(hp.x + n.x * 1e-3f, hp.y + n.y * 1e-3f, hp.z + n.z * 1e-3f);
            if (trace_bvh(nodes, tris, so, ldir, dist - 2e-3f, &st) < 0) {
                float f = (ndl * ldir.y / dist2) * (2.0f * 1.44f / PI) * (1.0f / 16.0f);
                hdr_out[pix * 3 + 0] += thr.x * alb.x * 14.0f * f;
                hdr_out[pix * 3 + 1] += thr.y * alb.y * 13.0f * f;
                hdr_out[pix * 3 + 2] += thr.z * alb.z * 11.0f * f;
            }
        }
        float phi = 2.0f * PI * r1;
        float rad = sqrtf(r2);
        float lzc = sqrtf(fmaxf(1.0f - r2, 0.0f));
        rd = onb_dir(n, rad * cosf(phi), rad * sinf(phi), lzc);
        ro = make_float3(hp.x + n.x * 1e-3f, hp.y + n.y * 1e-3f, hp.z + n.z * 1e-3f);
        thr.x *= alb.x; thr.y *= alb.y; thr.z *= alb.z;
    }

    atomicAdd(ray_count, (unsigned long long)lrays);
    if (bounce + 1 >= 4) return;
    if (bounce >= 2) {
        float ps = fminf(fmaxf(fmaxf(thr.x, fmaxf(thr.y, thr.z)), 0.1f), 0.95f);
        if (rng_f32(pix, (unsigned int)spp_idx, (unsigned int)(bounce + 1), 5u) > ps) return;
        thr.x /= ps; thr.y /= ps; thr.z /= ps;
    }
    int slot = atomicAdd(out_count, 1);
    out_rays[slot].ro_pix = make_float4(ro.x, ro.y, ro.z, __uint_as_float(pix));
    out_rays[slot].rd_alive = make_float4(rd.x, rd.y, rd.z, __uint_as_float(1u));
    out_rays[slot].thr_pad = make_float4(thr.x, thr.y, thr.z, 0.0f);
}
