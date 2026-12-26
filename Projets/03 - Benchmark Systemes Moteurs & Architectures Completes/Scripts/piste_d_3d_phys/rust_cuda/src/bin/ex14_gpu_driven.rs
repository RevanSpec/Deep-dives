// LAB-03 Piste D - EX14 : Pipeline Graphique GPU-Driven (Culling, LOD & Rasterisation Compute Tuilee)
// Compare Rust CUDA (culling GPU + rasteriseur compute logiciel 1920x1080) et Rust CPU (rayon)
// face au vrai pipeline materiel Vulkan DrawIndexedIndirect de Rust / wgpu !
// Modes : cuda | cpu

use cudarc::driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use rayon::prelude::*;
use std::f32::consts::PI;
use std::time::Instant;

const WIDTH: usize = 1920;
const HEIGHT: usize = 1080;
const N_INST: usize = 100_000;
const N_FRAMES: usize = 120;
const LOD0_DIST: f32 = 42.0;
const LOD1_DIST: f32 = 95.0;

#[repr(C)]
#[derive(Clone, Copy)]
struct InstanceData {
    pos_r: [f32; 4],
    phase_col: [f32; 4],
}

fn mat4_mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut c = [[0.0f32; 4]; 4];
    for col in 0..4 {
        for row in 0..4 {
            c[col][row] = a[0][row] * b[col][0] + a[1][row] * b[col][1] + a[2][row] * b[col][2] + a[3][row] * b[col][3];
        }
    }
    c
}
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn norm3(a: [f32; 3]) -> [f32; 3] { let l = dot3(a, a).sqrt().max(1e-12); [a[0] / l, a[1] / l, a[2] / l] }

fn look_at_rh(eye: [f32; 3], target: [f32; 3], up: [f32; 3]) -> [[f32; 4]; 4] {
    let f = norm3(sub3(target, eye));
    let s = norm3(cross3(f, up));
    let u = cross3(s, f);
    [
        [s[0], u[0], -f[0], 0.0],
        [s[1], u[1], -f[1], 0.0],
        [s[2], u[2], -f[2], 0.0],
        [-dot3(s, eye), -dot3(u, eye), dot3(f, eye), 1.0],
    ]
}
fn perspective_rh_zo(fov_y: f32, aspect: f32, znear: f32, zfar: f32) -> [[f32; 4]; 4] {
    let f = 1.0 / (0.5 * fov_y).tan();
    let nf = 1.0 / (znear - zfar);
    [[f / aspect, 0.0, 0.0, 0.0], [0.0, f, 0.0, 0.0], [0.0, 0.0, zfar * nf, -1.0], [0.0, 0.0, znear * zfar * nf, 0.0]]
}
fn extract_frustum_planes(vp: [[f32; 4]; 4]) -> [[f32; 4]; 6] {
    let row = |r: usize| [vp[0][r], vp[1][r], vp[2][r], vp[3][r]];
    let r0 = row(0); let r1 = row(1); let r2 = row(2); let r3 = row(3);
    let raw = [
        [r3[0] + r0[0], r3[1] + r0[1], r3[2] + r0[2], r3[3] + r0[3]],
        [r3[0] - r0[0], r3[1] - r0[1], r3[2] - r0[2], r3[3] - r0[3]],
        [r3[0] + r1[0], r3[1] + r1[1], r3[2] + r1[2], r3[3] + r1[3]],
        [r3[0] - r1[0], r3[1] - r1[1], r3[2] - r1[2], r3[3] - r1[3]],
        [r2[0], r2[1], r2[2], r2[3]],
        [r3[0] - r2[0], r3[1] - r2[1], r3[2] - r2[2], r3[3] - r2[3]],
    ];
    let mut out = [[0.0f32; 4]; 6];
    for i in 0..6 {
        let len = (raw[i][0] * raw[i][0] + raw[i][1] * raw[i][1] + raw[i][2] * raw[i][2]).sqrt().max(1e-12);
        out[i] = [raw[i][0] / len, raw[i][1] / len, raw[i][2] / len, raw[i][3] / len];
    }
    out
}

fn build_instances() -> Vec<InstanceData> {
    let mut out = Vec::with_capacity(N_INST);
    let grid = 317usize;
    for i in 0..N_INST {
        let gx = i % grid;
        let gz = i / grid;
        let h = ((i as u32).wrapping_mul(2654435761)) >> 16;
        let jx = ((h & 255) as f32 / 255.0 - 0.5) * 0.45;
        let jz = (((h >> 8) & 255) as f32 / 255.0 - 0.5) * 0.45;
        let x = (gx as f32 - 158.0) * 1.05 + jx;
        let z = (gz as f32 - 158.0) * 1.05 + jz;
        let base_y = 0.6 + 2.8 * ((x * 0.045).sin() * (z * 0.045).cos()).abs();
        let rad = 0.34 + 0.14 * ((i % 7) as f32 / 6.0);
        let phase = (i as f32) * 0.037;
        let r = 0.25 + 0.70 * ((i * 37 % 101) as f32 / 100.0);
        let g = 0.25 + 0.70 * ((i * 73 % 101) as f32 / 100.0);
        let b = 0.25 + 0.70 * ((i * 19 % 101) as f32 / 100.0);
        out.push(InstanceData { pos_r: [x, base_y, z, rad], phase_col: [phase, r, g, b] });
    }
    out
}

fn build_lod_tris() -> (Vec<[f32; 4]>, [usize; 3], [usize; 3]) {
    // Stocke chaque triangle comme 3 sommets float4 (xyz, pad) -> simple et coalescent pour rasterisation compute
    let mut verts: Vec<[f32; 4]> = Vec::new();
    let mut starts = [0usize; 3];
    let mut counts = [0usize; 3];
    fn push_t(verts: &mut Vec<[f32; 4]>, a: [f32; 3], b: [f32; 3], c: [f32; 3]) {
        verts.push([a[0], a[1], a[2], 0.0]);
        verts.push([b[0], b[1], b[2], 0.0]);
        verts.push([c[0], c[1], c[2], 0.0]);
    }
    starts[0] = 0;
    let seg = 9usize;
    for i in 0..seg {
        let a0 = 2.0 * PI * (i as f32) / (seg as f32);
        let a1 = 2.0 * PI * ((i + 1) as f32) / (seg as f32);
        let p0 = [a0.cos(), -1.0, a0.sin()]; let p1 = [a1.cos(), -1.0, a1.sin()];
        let q0 = [a0.cos(),  1.0, a0.sin()]; let q1 = [a1.cos(),  1.0, a1.sin()];
        push_t(&mut verts, p0, p1, q1); push_t(&mut verts, p0, q1, q0);
        push_t(&mut verts, [0.0, 1.2, 0.0], q0, q1); push_t(&mut verts, [0.0, -1.2, 0.0], p1, p0);
    }
    counts[0] = verts.len() / 3 - starts[0]; // 36

    starts[1] = verts.len() / 3;
    let cv = [
        [-1.0,-1.0,-1.0],[1.0,-1.0,-1.0],[1.0,1.0,-1.0],[-1.0,1.0,-1.0],
        [-1.0,-1.0, 1.0],[1.0,-1.0, 1.0],[1.0,1.0, 1.0],[-1.0,1.0, 1.0],
    ];
    for &(a,b,c,d) in &[(4,5,6,7),(1,0,3,2),(5,1,2,6),(0,4,7,3),(7,6,2,3),(0,1,5,4)] {
        push_t(&mut verts, cv[a], cv[b], cv[c]); push_t(&mut verts, cv[a], cv[c], cv[d]);
    }
    counts[1] = verts.len() / 3 - starts[1]; // 12

    starts[2] = verts.len() / 3;
    let t0 = [0.0,1.0,0.0]; let t1 = [-1.0,-1.0,1.0]; let t2 = [1.0,-1.0,1.0]; let t3 = [0.0,-1.0,-1.0];
    push_t(&mut verts, t0, t1, t2); push_t(&mut verts, t0, t2, t3);
    push_t(&mut verts, t0, t3, t1); push_t(&mut verts, t1, t3, t2);
    counts[2] = verts.len() / 3 - starts[2]; // 4
    (verts, starts, counts)
}

fn frame_camera(f: usize) -> ([f32; 3], [[f32; 4]; 4], [[f32; 4]; 6], f32) {
    let t = (f as f32) / (N_FRAMES as f32);
    let ang = 2.0 * PI * t;
    let cam_y = 14.0 + 75.0 * (0.5 - 0.5 * (2.0 * PI * t).cos());
    let eye = [120.0 * ang.cos(), cam_y, 120.0 * ang.sin()];
    let view = look_at_rh(eye, [0.0, 1.5, 0.0], [0.0, 1.0, 0.0]);
    let proj = perspective_rh_zo(55.0 * PI / 180.0, (WIDTH as f32) / (HEIGHT as f32), 0.5, 420.0);
    let vp = mat4_mul(proj, view);
    let planes = extract_frustum_planes(vp);
    (eye, vp, planes, (f as f32) * (1.0 / 60.0))
}

const CUDA_SRC: &str = r#"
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
"#;

fn run_cpu(instances: &[InstanceData], mesh_v: &[[f32; 4]], starts: [usize; 3], counts: [usize; 3]) {
    let mut frame_ms = Vec::with_capacity(N_FRAMES);
    let mut tot_vis = [0u64; 3];
    let mut depth_buf = vec![1.0f32; WIDTH * HEIGHT];
    let mut albedo_buf = vec![0u32; WIDTH * HEIGHT];
    let mut last_cov = 0usize;

    let t0 = Instant::now();
    for f in 0..N_FRAMES {
        let tf = Instant::now();
        let (eye, vp, planes, ts) = frame_camera(f);
        // Culling parallele par tranches
        let vis: Vec<(u32, u8)> = (0..N_INST)
            .into_par_iter()
            .filter_map(|i| {
                let d = instances[i];
                let y = d.pos_r[1] + 0.35 * (ts * 2.0 + d.phase_col[0]).sin();
                let r = d.pos_r[3] * 1.45;
                for pl in &planes {
                    if pl[0] * d.pos_r[0] + pl[1] * y + pl[2] * d.pos_r[2] + pl[3] < -r { return None; }
                }
                let dx = d.pos_r[0] - eye[0]; let dy = y - eye[1]; let dz = d.pos_r[2] - eye[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                let lod = if dist < LOD0_DIST { 0u8 } else if dist < LOD1_DIST { 1u8 } else { 2u8 };
                Some((i as u32, lod))
            })
            .collect();

        for &(_, lod) in &vis { tot_vis[lod as usize] += 1; }
        depth_buf.fill(1.0);
        albedo_buf.fill(0);

        // Rasterisation logicielle CPU (sur bandes horizontales pour eviter contention)
        for &(idx, lod) in &vis {
            let d = instances[idx as usize];
            let cy = d.pos_r[1] + 0.35 * (ts * 2.0 + d.phase_col[0]).sin();
            let sc = d.pos_r[3];
            let st = starts[lod as usize];
            let cn = counts[lod as usize];
            let rgba = ((d.phase_col[1] * 255.0) as u32) | (((d.phase_col[2] * 255.0) as u32) << 8) | (((d.phase_col[3] * 255.0) as u32) << 16) | (255u32 << 24);
            let mul = |w: [f32; 3]| -> [f32; 4] {
                [
                    vp[0][0]*w[0] + vp[1][0]*w[1] + vp[2][0]*w[2] + vp[3][0],
                    vp[0][1]*w[0] + vp[1][1]*w[1] + vp[2][1]*w[2] + vp[3][1],
                    vp[0][2]*w[0] + vp[1][2]*w[1] + vp[2][2]*w[2] + vp[3][2],
                    vp[0][3]*w[0] + vp[1][3]*w[1] + vp[2][3]*w[2] + vp[3][3],
                ]
            };
            for tl in 0..cn {
                let vb = (st + tl) * 3;
                let a0 = mesh_v[vb]; let a1 = mesh_v[vb + 1]; let a2 = mesh_v[vb + 2];
                let c0 = mul([d.pos_r[0] + a0[0]*sc, cy + a0[1]*sc, d.pos_r[2] + a0[2]*sc]);
                let c1 = mul([d.pos_r[0] + a1[0]*sc, cy + a1[1]*sc, d.pos_r[2] + a1[2]*sc]);
                let c2 = mul([d.pos_r[0] + a2[0]*sc, cy + a2[1]*sc, d.pos_r[2] + a2[2]*sc]);
                if c0[3] <= 0.1 || c1[3] <= 0.1 || c2[3] <= 0.1 { continue; }
                let (iw0, iw1, iw2) = (1.0 / c0[3], 1.0 / c1[3], 1.0 / c2[3]);
                let (x0, y0, z0) = ((c0[0]*iw0*0.5+0.5)*1920.0, (0.5-c0[1]*iw0*0.5)*1080.0, c0[2]*iw0);
                let (x1, y1, z1) = ((c1[0]*iw1*0.5+0.5)*1920.0, (0.5-c1[1]*iw1*0.5)*1080.0, c1[2]*iw1);
                let (x2, y2, z2) = ((c2[0]*iw2*0.5+0.5)*1920.0, (0.5-c2[1]*iw2*0.5)*1080.0, c2[2]*iw2);
                let area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
                if area <= 0.0 { continue; }
                let inv_a = 1.0 / area;
                let min_x = (x0.min(x1).min(x2).floor() as i32).max(0);
                let max_x = (x0.max(x1).max(x2).ceil() as i32).min(1919).min(min_x + 128);
                let min_y = (y0.min(y1).min(y2).floor() as i32).max(0);
                let max_y = (y0.max(y1).max(y2).ceil() as i32).min(1079).min(min_y + 128);
                for py in min_y..=max_y {
                    let fy = py as f32 + 0.5;
                    for px in min_x..=max_x {
                        let fx = px as f32 + 0.5;
                        let w0 = ((x1 - fx)*(y2 - fy) - (y1 - fy)*(x2 - fx)) * inv_a;
                        let w1 = ((x2 - fx)*(y0 - fy) - (y2 - fy)*(x0 - fx)) * inv_a;
                        let w2 = 1.0 - w0 - w1;
                        if w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0 {
                            let z = w0 * z0 + w1 * z1 + w2 * z2;
                            let pi = (py as usize) * WIDTH + (px as usize);
                            if z >= 0.0 && z < depth_buf[pi] { depth_buf[pi] = z; albedo_buf[pi] = rgba; }
                        }
                    }
                }
            }
        }
        frame_ms.push(tf.elapsed().as_secs_f64() * 1000.0);
        if f + 1 == N_FRAMES { last_cov = albedo_buf.iter().filter(|&&v| v != 0).count(); }
    }
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    frame_ms.sort_by(|a, b| a.total_cmp(b));
    let avg_ms = total_ms / (N_FRAMES as f64);
    let fps = 1000.0 / avg_ms;
    let p50 = frame_ms[N_FRAMES / 2];
    let p99 = frame_ms[((N_FRAMES as f64) * 0.99).min((N_FRAMES - 1) as f64) as usize];
    let pmax = *frame_ms.last().unwrap();
    let avg_vis = (tot_vis[0] + tot_vis[1] + tot_vis[2]) as f64 / (N_FRAMES as f64);
    let chk = format!("fp:{:.1}:{:.1}:{:.1}", tot_vis[0] as f64, tot_vis[1] as f64, tot_vis[2] as f64);
    println!("RESULT|exercise=ex14_gpu_driven_3d|lang=rust_cpu|kernel_ms={:.4}|e2e_ms={:.4}|vram_mb=0.00|metric_name=FPS|metric_val={:.2}|checksum={}", avg_ms, total_ms, fps, chk);
    println!("EXTRA|fps={:.2}|avg_ms={:.3}|p50_ms={:.3}|p99_ms={:.3}|max_ms={:.3}|cpu_us={:.1}|avg_vis={:.0}|vis_l0={}|vis_l1={}|vis_l2={}|cov_px={}", fps, avg_ms, p50, p99, pmax, avg_ms * 1000.0, avg_vis, tot_vis[0], tot_vis[1], tot_vis[2], last_cov);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut mode = "cuda".to_string();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--mode" && i + 1 < args.len() { mode = args[i + 1].clone(); i += 2; }
        else { i += 1; }
    }

    let instances = build_instances();
    let (mesh_v, starts, counts) = build_lod_tris();
    if mode == "cpu" {
        run_cpu(&instances, &mesh_v, starts, counts);
        return;
    }

    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let mut opts = CompileOptions::default();
    opts.arch = Some("sm_86");
    let ptx = compile_ptx_with_opts(CUDA_SRC, opts).unwrap();
    let module = ctx.load_module(ptx).unwrap();
    let f_cull = module.load_function("cull_and_compact").unwrap();
    let f_clr = module.load_function("clear_gbuffer").unwrap();
    let f_rast = module.load_function("raster_lod_compute").unwrap();

    let inst_f32: &[f32] = unsafe { std::slice::from_raw_parts(instances.as_ptr() as *const f32, N_INST * 8) };
    let mesh_f32: &[f32] = unsafe { std::slice::from_raw_parts(mesh_v.as_ptr() as *const f32, mesh_v.len() * 4) };
    let d_inst = stream.clone_htod(inst_f32).unwrap();
    let d_mesh = stream.clone_htod(mesh_f32).unwrap();
    let mut d_planes: CudaSlice<f32> = stream.alloc_zeros(24).unwrap();
    let mut d_vp: CudaSlice<f32> = stream.alloc_zeros(16).unwrap();
    let mut d_vis0: CudaSlice<u32> = stream.alloc_zeros(N_INST).unwrap();
    let mut d_vis1: CudaSlice<u32> = stream.alloc_zeros(N_INST).unwrap();
    let mut d_vis2: CudaSlice<u32> = stream.alloc_zeros(N_INST).unwrap();
    let mut d_cnts: CudaSlice<u32> = stream.alloc_zeros(3).unwrap();
    let mut d_depth: CudaSlice<u32> = stream.alloc_zeros(WIDTH * HEIGHT).unwrap();
    let mut d_albedo: CudaSlice<u32> = stream.alloc_zeros(WIDTH * HEIGHT).unwrap();

    let n_inst_i = N_INST as i32;
    let n_px_i = (WIDTH * HEIGHT) as i32;
    let cfg_cull = LaunchConfig { grid_dim: ((N_INST as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    let cfg_clr = LaunchConfig { grid_dim: ((n_px_i as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };

    // Warmup
    let mut frame_ms = Vec::with_capacity(N_FRAMES);
    let mut cpu_us = Vec::with_capacity(N_FRAMES);
    let mut tot_vis = [0u64; 3];
    let mut cnt_h = [0u32; 3];

    let mut run_frame = |f: usize, record: bool| {
        let tf0 = Instant::now();
        let (eye, vp, planes, ts) = frame_camera(f);
        let pl_flat: [f32; 24] = unsafe { std::mem::transmute(planes) };
        let vp_flat: [f32; 16] = unsafe { std::mem::transmute(vp) };
        stream.memcpy_htod(&pl_flat, &mut d_planes).unwrap();
        stream.memcpy_htod(&vp_flat, &mut d_vp).unwrap();
        stream.memset_zeros(&mut d_cnts).unwrap();
        unsafe {
            stream.launch_builder(&f_cull)
                .arg(&d_inst).arg(&d_planes).arg(&eye[0]).arg(&eye[1]).arg(&eye[2]).arg(&ts)
                .arg(&mut d_vis0).arg(&mut d_vis1).arg(&mut d_vis2).arg(&mut d_cnts).arg(&n_inst_i)
                .launch(cfg_cull).unwrap();
            stream.launch_builder(&f_clr).arg(&mut d_depth).arg(&mut d_albedo).arg(&n_px_i).launch(cfg_clr).unwrap();
        }
        stream.memcpy_dtoh(&d_cnts, &mut cnt_h).unwrap();
        let c_slices = [(&d_vis0, 0usize), (&d_vis1, 1usize), (&d_vis2, 2usize)];
        for &(dv, lod) in &c_slices {
            let n_tri = cnt_h[lod] * (counts[lod] as u32);
            if n_tri > 0 {
                let cfg_r = LaunchConfig { grid_dim: (n_tri.div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
                let (st_i, cn_i) = (starts[lod] as i32, counts[lod] as i32);
                let cnt_sl = d_cnts.slice(lod..lod + 1);
                unsafe {
                    stream.launch_builder(&f_rast)
                        .arg(&d_inst).arg(dv).arg(&cnt_sl).arg(&d_mesh).arg(&d_vp)
                        .arg(&ts).arg(&st_i).arg(&cn_i).arg(&mut d_depth).arg(&mut d_albedo)
                        .launch(cfg_r).unwrap();
                }
            }
        }
        if record { cpu_us.push(tf0.elapsed().as_secs_f64() * 1e6); }
        stream.synchronize().unwrap();
        if record {
            frame_ms.push(tf0.elapsed().as_secs_f64() * 1000.0);
            tot_vis[0] += cnt_h[0] as u64;
            tot_vis[1] += cnt_h[1] as u64;
            tot_vis[2] += cnt_h[2] as u64;
        }
    };

    run_frame(0, false);
    run_frame(1, false);
    let t_all0 = Instant::now();
    for f in 0..N_FRAMES { run_frame(f, true); }
    let total_ms = t_all0.elapsed().as_secs_f64() * 1000.0;

    let alb_h = stream.clone_dtoh(&d_albedo).unwrap();
    let cov_px = alb_h.iter().filter(|&&v| v != 0).count();
    assert!(cov_px > 100_000, "G-Buffer CUDA vide: {}", cov_px);

    frame_ms.sort_by(|a, b| a.total_cmp(b));
    cpu_us.sort_by(|a, b| a.total_cmp(b));
    let avg_ms = total_ms / (N_FRAMES as f64);
    let fps = 1000.0 / avg_ms;
    let p50 = frame_ms[N_FRAMES / 2];
    let p99 = frame_ms[((N_FRAMES as f64) * 0.99).min((N_FRAMES - 1) as f64) as usize];
    let pmax = *frame_ms.last().unwrap();
    let cpu_med = cpu_us[N_FRAMES / 2];
    let avg_vis = (tot_vis[0] + tot_vis[1] + tot_vis[2]) as f64 / (N_FRAMES as f64);
    let vram_mb = ((N_INST * 32 + N_INST * 12 + WIDTH * HEIGHT * 8) as f64) / (1024.0 * 1024.0);
    let chk = format!("fp:{:.1}:{:.1}:{:.1}", tot_vis[0] as f64, tot_vis[1] as f64, tot_vis[2] as f64);

    println!(
        "RESULT|exercise=ex14_gpu_driven_3d|lang=rust_cuda_compute|kernel_ms={:.4}|e2e_ms={:.4}|vram_mb={:.2}|metric_name=FPS|metric_val={:.2}|checksum={}",
        avg_ms, total_ms, vram_mb, fps, chk
    );
    println!(
        "EXTRA|fps={:.2}|avg_ms={:.3}|p50_ms={:.3}|p99_ms={:.3}|max_ms={:.3}|cpu_us={:.1}|avg_vis={:.0}|vis_l0={}|vis_l1={}|vis_l2={}|cov_px={}",
        fps, avg_ms, p50, p99, pmax, cpu_med, avg_vis, tot_vis[0], tot_vis[1], tot_vis[2], cov_px
    );
}
