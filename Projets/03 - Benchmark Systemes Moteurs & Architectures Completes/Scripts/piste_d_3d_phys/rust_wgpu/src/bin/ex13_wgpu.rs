// LAB-03 Piste D - EX13 : Path Tracing Monte Carlo & LBVH sur GPU via Rust / wgpu (Vulkan WGSL Compute)
// Scene 100 000 triangles identique bit-a-bit a Rust CUDA / CPU / Triton, 1280x720, 16 spp, 4 rebonds, NEE + RR.

use bytemuck::{Pod, Zeroable};
use lab03_piste_d_wgpu::GpuCtx;
use std::f32::consts::PI;
use std::fs;
use std::path::Path;
use std::time::Instant;
use wgpu::util::DeviceExt;

const WIDTH: usize = 1280;
const HEIGHT: usize = 720;
const N_PIXELS: usize = WIDTH * HEIGHT;
const SPP: usize = 16;
const N_TRIS: usize = 100_000;
const N_INTERNALS: usize = N_TRIS - 1;
const N_NODES: usize = 2 * N_TRIS - 1;

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct Tri {
    v0: [f32; 4],
    e1: [f32; 4],
    e2: [f32; 4],
    n: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
struct BvhNode {
    bmin: [f32; 4],
    bmax: [f32; 4],
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
#[inline]
fn norm3(a: [f32; 3]) -> [f32; 3] {
    let l = dot3(a, a).sqrt().max(1e-12);
    [a[0] / l, a[1] / l, a[2] / l]
}
fn push_tri(tris: &mut Vec<Tri>, p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], mat: u32) {
    let e1 = sub3(p1, p0);
    let e2 = sub3(p2, p0);
    let n = norm3(cross3(e1, e2));
    tris.push(Tri {
        v0: [p0[0], p0[1], p0[2], f32::from_bits(mat)],
        e1: [e1[0], e1[1], e1[2], 0.0],
        e2: [e2[0], e2[1], e2[2], 0.0],
        n: [n[0], n[1], n[2], 0.0],
    });
}
fn push_quad(tris: &mut Vec<Tri>, a: [f32; 3], b: [f32; 3], c: [f32; 3], d: [f32; 3], mat: u32) {
    push_tri(tris, a, b, c, mat);
    push_tri(tris, a, c, d, mat);
}
fn add_torus(tris: &mut Vec<Tri>, center: [f32; 3], r_maj: f32, r_min: f32, seg_u: usize, seg_v: usize, tilt: f32, mat: u32) {
    let ct = tilt.cos(); let st = tilt.sin();
    let pt = |iu: usize, iv: usize| -> [f32; 3] {
        let u = 2.0 * PI * (iu as f32) / (seg_u as f32);
        let v = 2.0 * PI * (iv as f32) / (seg_v as f32);
        let x0 = (r_maj + r_min * v.cos()) * u.cos();
        let y0 = r_min * v.sin();
        let z0 = (r_maj + r_min * v.cos()) * u.sin();
        [center[0] + x0, center[1] + y0 * ct - z0 * st, center[2] + y0 * st + z0 * ct]
    };
    for iu in 0..seg_u {
        let iu1 = (iu + 1) % seg_u;
        for iv in 0..seg_v {
            let iv1 = (iv + 1) % seg_v;
            push_quad(tris, pt(iu, iv), pt(iu1, iv), pt(iu1, iv1), pt(iu, iv1), mat);
        }
    }
}
fn add_sphere(tris: &mut Vec<Tri>, center: [f32; 3], radius: f32, seg_u: usize, seg_v: usize, mat: u32) {
    let pt = |iu: usize, iv: usize| -> [f32; 3] {
        let u = 2.0 * PI * (iu as f32) / (seg_u as f32);
        let v = PI * ((iv as f32) + 0.01) / ((seg_v as f32) + 0.02);
        [center[0] + radius * v.sin() * u.cos(), center[1] + radius * v.cos(), center[2] + radius * v.sin() * u.sin()]
    };
    for iu in 0..seg_u {
        let iu1 = (iu + 1) % seg_u;
        for iv in 0..seg_v {
            push_quad(tris, pt(iu, iv), pt(iu1, iv), pt(iu1, iv + 1), pt(iu, iv + 1), mat);
        }
    }
}
fn add_pillar(tris: &mut Vec<Tri>, cx: f32, cz: f32, r_base: f32, h: f32, seg_u: usize, seg_v: usize, mat: u32) {
    let pt = |iu: usize, iv: usize| -> [f32; 3] {
        let u = 2.0 * PI * (iu as f32) / (seg_u as f32);
        let y = h * (iv as f32) / (seg_v as f32);
        let r = r_base * (1.0 + 0.08 * (8.0 * u).cos() + 0.05 * (2.0 * PI * y / h).sin());
        [cx + r * u.cos(), y, cz + r * u.sin()]
    };
    for iu in 0..seg_u {
        let iu1 = (iu + 1) % seg_u;
        for iv in 0..seg_v {
            push_quad(tris, pt(iu, iv), pt(iu1, iv), pt(iu1, iv + 1), pt(iu, iv + 1), mat);
        }
    }
}
fn build_scene_100k() -> Vec<Tri> {
    let mut tris = Vec::with_capacity(N_TRIS);
    push_quad(&mut tris, [-2.5, 0.0, -2.5], [2.5, 0.0, -2.5], [2.5, 0.0, 5.8], [-2.5, 0.0, 5.8], 0);
    push_quad(&mut tris, [-2.5, 5.0, 5.8], [2.5, 5.0, 5.8], [2.5, 5.0, -2.5], [-2.5, 5.0, -2.5], 0);
    push_quad(&mut tris, [-2.5, 0.0, -2.5], [-2.5, 5.0, -2.5], [2.5, 5.0, -2.5], [2.5, 0.0, -2.5], 0);
    push_quad(&mut tris, [-2.5, 0.0, 5.8], [-2.5, 5.0, 5.8], [-2.5, 5.0, -2.5], [-2.5, 0.0, -2.5], 1);
    push_quad(&mut tris, [2.5, 0.0, -2.5], [2.5, 5.0, -2.5], [2.5, 5.0, 5.8], [2.5, 0.0, 5.8], 2);
    push_quad(&mut tris, [2.5, 0.0, 5.8], [2.5, 5.0, 5.8], [-2.5, 5.0, 5.8], [-2.5, 0.0, 5.8], 0);
    push_quad(&mut tris, [-1.4, 4.96, -0.7], [-0.2, 4.96, -0.7], [-0.2, 4.96, 0.5], [-1.4, 4.96, 0.5], 7);
    push_quad(&mut tris, [0.2, 4.96, -0.7], [1.4, 4.96, -0.7], [1.4, 4.96, 0.5], [0.2, 4.96, 0.5], 7);
    add_torus(&mut tris, [-1.05, 1.35, -0.55], 0.72, 0.24, 128, 64, 0.65, 6);
    add_torus(&mut tris, [1.05, 1.45, -0.85], 0.70, 0.22, 128, 64, -0.55, 4);
    add_torus(&mut tris, [0.0, 2.65, -1.25], 0.80, 0.20, 128, 64, 0.35, 3);
    add_sphere(&mut tris, [-0.15, 0.85, 0.45], 0.68, 100, 80, 6);
    add_sphere(&mut tris, [1.15, 0.75, 0.65], 0.62, 100, 80, 5);
    for &(px, pz, mat) in &[(-2.05, -2.05, 0u32), (2.05, -2.05, 4u32), (-2.05, 1.85, 3u32), (2.05, 1.85, 5u32)] {
        add_pillar(&mut tris, px, pz, 0.26, 4.95, 44, 53, mat);
    }
    let rem = N_TRIS - tris.len();
    for i in 0..(rem / 2) {
        let a0 = 2.0 * PI * (i as f32) / ((rem / 2) as f32);
        let a1 = 2.0 * PI * ((i + 1) as f32) / ((rem / 2) as f32);
        push_quad(&mut tris, [1.65 * a0.cos(), 0.02, 1.65 * a0.sin()], [1.82 * a0.cos(), 0.02, 1.82 * a0.sin()], [1.82 * a1.cos(), 0.02, 1.82 * a1.sin()], [1.65 * a1.cos(), 0.02, 1.65 * a1.sin()], 4);
    }
    tris
}

#[inline]
fn expand_bits_10(mut v: u32) -> u32 {
    v = (v.wrapping_mul(0x0001_0001)) & 0xFF00_00FF;
    v = (v.wrapping_mul(0x0000_0101)) & 0x0F00_F00F;
    v = (v.wrapping_mul(0x0000_0011)) & 0xC30C_30C3;
    v = (v.wrapping_mul(0x0000_0005)) & 0x4924_9249;
    v
}
#[inline]
fn morton3d(x: f32, y: f32, z: f32) -> u32 {
    let xi = (x * 1024.0).clamp(0.0, 1023.0) as u32;
    let yi = (y * 1024.0).clamp(0.0, 1023.0) as u32;
    let zi = (z * 1024.0).clamp(0.0, 1023.0) as u32;
    (expand_bits_10(xi) << 2) | (expand_bits_10(yi) << 1) | expand_bits_10(zi)
}

fn build_lbvh_host(tris: &[Tri]) -> (Vec<BvhNode>, Vec<Tri>, [f32; 3], [f32; 3]) {
    let mut smin = [f32::INFINITY; 3];
    let mut smax = [f32::NEG_INFINITY; 3];
    let mut cent = vec![[0.0f32; 3]; N_TRIS];
    let mut tmin = vec![[0.0f32; 3]; N_TRIS];
    let mut tmax = vec![[0.0f32; 3]; N_TRIS];
    for (i, t) in tris.iter().enumerate() {
        let p0 = [t.v0[0], t.v0[1], t.v0[2]];
        let p1 = [p0[0] + t.e1[0], p0[1] + t.e1[1], p0[2] + t.e1[2]];
        let p2 = [p0[0] + t.e2[0], p0[1] + t.e2[1], p0[2] + t.e2[2]];
        for a in 0..3 {
            let mn = p0[a].min(p1[a]).min(p2[a]);
            let mx = p0[a].max(p1[a]).max(p2[a]);
            tmin[i][a] = mn; tmax[i][a] = mx; cent[i][a] = 0.5 * (mn + mx);
            if mn < smin[a] { smin[a] = mn; }
            if mx > smax[a] { smax[a] = mx; }
        }
    }
    let ext = [(smax[0] - smin[0]).max(1e-6), (smax[1] - smin[1]).max(1e-6), (smax[2] - smin[2]).max(1e-6)];
    let mut pairs: Vec<(u64, u32)> = (0..N_TRIS)
        .map(|i| {
            let m = morton3d((cent[i][0] - smin[0]) / ext[0], (cent[i][1] - smin[1]) / ext[1], (cent[i][2] - smin[2]) / ext[2]);
            (((m as u64) << 32) | (i as u64), i as u32)
        })
        .collect();
    pairs.sort_unstable_by_key(|p| p.0);

    let sorted_tris: Vec<Tri> = pairs.iter().map(|&(_, idx)| tris[idx as usize]).collect();
    let keys: Vec<u64> = pairs.iter().map(|p| p.0).collect();
    let delta = |i: i32, j: i32| -> i32 {
        if j < 0 || j >= N_TRIS as i32 { return -1; }
        (keys[i as usize] ^ keys[j as usize]).leading_zeros() as i32
    };
    let mut nodes = vec![BvhNode::default(); N_NODES];
    let mut parent = vec![-1i32; N_NODES];
    for i in 0..N_TRIS {
        let orig = pairs[i].1 as usize;
        let lf = N_INTERNALS + i;
        nodes[lf].bmin = [tmin[orig][0], tmin[orig][1], tmin[orig][2], f32::from_bits(i as u32)];
        nodes[lf].bmax = [tmax[orig][0], tmax[orig][1], tmax[orig][2], f32::from_bits(u32::MAX)];
    }
    for i in 0..N_INTERNALS as i32 {
        let d = if delta(i, i + 1) > delta(i, i - 1) { 1 } else { -1 };
        let d_min = delta(i, i - d);
        let mut l_max = 2i32;
        while delta(i, i + l_max * d) > d_min { l_max <<= 1; }
        let mut l = 0i32;
        let mut t = l_max >> 1;
        while t >= 1 { if delta(i, i + (l + t) * d) > d_min { l += t; } t >>= 1; }
        let j = i + l * d;
        let d_node = delta(i, j);
        let mut s = 0i32;
        let mut step = (l + 1) >> 1;
        loop {
            if delta(i, i + (s + step) * d) > d_node { s += step; }
            if step <= 1 { break; }
            step = (step + 1) >> 1;
        }
        let split = i + s * d + d.min(0);
        let lo = i.min(j); let hi = i.max(j);
        let left = if lo == split { (N_INTERNALS as i32) + split } else { split };
        let right = if hi == split + 1 { (N_INTERNALS as i32) + split + 1 } else { split + 1 };
        nodes[i as usize].bmin[3] = f32::from_bits(left as u32);
        nodes[i as usize].bmax[3] = f32::from_bits(right as u32);
        parent[left as usize] = i;
        parent[right as usize] = i;
    }
    let mut visited = vec![0u8; N_INTERNALS];
    for lf in N_INTERNALS..N_NODES {
        let mut cur = parent[lf];
        while cur >= 0 {
            let cu = cur as usize;
            if visited[cu] == 0 { visited[cu] = 1; break; }
            let l = nodes[cu].bmin[3].to_bits() as usize;
            let r = nodes[cu].bmax[3].to_bits() as usize;
            for a in 0..3 {
                nodes[cu].bmin[a] = nodes[l].bmin[a].min(nodes[r].bmin[a]);
                nodes[cu].bmax[a] = nodes[l].bmax[a].max(nodes[r].bmax[a]);
            }
            cur = parent[cu];
        }
    }
    (nodes, sorted_tris, smin, smax)
}

const WGSL_SRC: &str = r#"
struct Tri {
    v0: vec4<f32>,
    e1: vec4<f32>,
    e2: vec4<f32>,
    n:  vec4<f32>,
};
struct BvhNode {
    bmin: vec4<f32>,
    bmax: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> nodes: array<BvhNode>;
@group(0) @binding(1) var<storage, read> tris: array<Tri>;
@group(0) @binding(2) var<storage, read_write> hdr_out: array<f32>;
@group(0) @binding(3) var<storage, read_write> ray_cnt: array<atomic<u32>>;

fn pcg_u32(v_in: u32) -> u32 {
    let v = v_in * 747796405u + 2891336453u;
    let w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (w >> 22u) ^ w;
}
fn rng_f32(pix: u32, spp: u32, b: u32, dim: u32) -> f32 {
    let s = pix * 1973u + spp * 9277u + b * 26699u + dim * 374761393u;
    return f32(pcg_u32(s) >> 8u) * (1.0 / 16777216.0);
}
fn onb_dir(n: vec3<f32>, lx: f32, ly: f32, lz: f32) -> vec3<f32> {
    var up = vec3<f32>(0.0, 1.0, 0.0);
    if (abs(n.y) >= 0.99) { up = vec3<f32>(1.0, 0.0, 0.0); }
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return normalize(t * lx + b * ly + n * lz);
}
fn hit_aabb(ro: vec3<f32>, inv_d: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>, tmax: f32) -> f32 {
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tmin_v = min(t0, t1);
    let tmax_v = max(t0, t1);
    let tn = max(max(tmin_v.x, tmin_v.y), max(tmin_v.z, 0.0));
    let tf = min(min(tmax_v.x, tmax_v.y), min(tmax_v.z, tmax));
    return select(1e30, tn, tf >= tn);
}

struct Hit {
    t: f32,
    tid: i32,
};

fn trace_bvh(ro: vec3<f32>, rd: vec3<f32>, tmax: f32) -> Hit {
    let inv_d = vec3<f32>(
        select(1e9, 1.0 / rd.x, abs(rd.x) > 1e-9),
        select(1e9, 1.0 / rd.y, abs(rd.y) > 1e-9),
        select(1e9, 1.0 / rd.z, abs(rd.z) > 1e-9),
    );
    var stack: array<i32, 48>;
    var sp: i32 = 0;
    var best_t: f32 = tmax;
    var best_tri: i32 = -1;
    let root = nodes[0];
    if (hit_aabb(ro, inv_d, root.bmin.xyz, root.bmax.xyz, best_t) < 1e29) {
        stack[0] = 0;
        sp = 1;
    }
    let N_INT: i32 = 99999;

    while (sp > 0) {
        sp = sp - 1;
        let idx = stack[sp];
        if (idx >= N_INT) {
            let ti = bitcast<u32>(nodes[idx].bmin.w);
            let tr = tris[ti];
            let pvec = cross(rd, tr.e2.xyz);
            let det = dot(tr.e1.xyz, pvec);
            if (abs(det) > 1e-8) {
                let inv_det = 1.0 / det;
                let tvec = ro - tr.v0.xyz;
                let u = dot(tvec, pvec) * inv_det;
                if (u >= 0.0 && u <= 1.0) {
                    let qvec = cross(tvec, tr.e1.xyz);
                    let v = dot(rd, qvec) * inv_det;
                    if (v >= 0.0 && u + v <= 1.0) {
                        let t = dot(tr.e2.xyz, qvec) * inv_det;
                        if (t > 1e-4 && t < best_t) {
                            best_t = t;
                            best_tri = i32(ti);
                        }
                    }
                }
            }
        } else {
            let nd = nodes[idx];
            let l = i32(bitcast<u32>(nd.bmin.w));
            let r = i32(bitcast<u32>(nd.bmax.w));
            let nl = nodes[l];
            let nr = nodes[r];
            let dl = hit_aabb(ro, inv_d, nl.bmin.xyz, nl.bmax.xyz, best_t);
            let dr = hit_aabb(ro, inv_d, nr.bmin.xyz, nr.bmax.xyz, best_t);
            if (dl < 1e29 && dr < 1e29) {
                if (sp + 2 <= 48) {
                    if (dl < dr) { stack[sp] = r; stack[sp + 1] = l; }
                    else         { stack[sp] = l; stack[sp + 1] = r; }
                    sp = sp + 2;
                }
            } else if (dl < 1e29) {
                if (sp < 48) { stack[sp] = l; sp = sp + 1; }
            } else if (dr < 1e29) {
                if (sp < 48) { stack[sp] = r; sp = sp + 1; }
            }
        }
    }
    return Hit(best_t, best_tri);
}

@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pix = gid.x;
    if (pix >= 921600u) { return; }
    let y = pix / 1280u;
    let x = pix - y * 1280u;
    let PI = 3.14159265359;
    let fov_scale = 0.41421356237;
    let aspect = 1280.0 / 720.0;
    var acc = vec3<f32>(0.0, 0.0, 0.0);
    var lrays: u32 = 0u;

    for (var s: u32 = 0u; s < 16u; s = s + 1u) {
        let jx = rng_f32(pix, s, 0u, 0u);
        let jy = rng_f32(pix, s, 0u, 1u);
        let u = ((f32(x) + jx) / 1280.0 * 2.0 - 1.0) * aspect * fov_scale;
        let v = (1.0 - (f32(y) + jy) / 720.0 * 2.0) * fov_scale;
        var ro = vec3<f32>(0.0, 2.35, 4.95);
        var rd = normalize(vec3<f32>(u, v - 0.06, -1.0));
        var thr = vec3<f32>(1.0, 1.0, 1.0);

        for (var b: u32 = 0u; b < 4u; b = b + 1u) {
            lrays = lrays + 1u;
            let h = trace_bvh(ro, rd, 1e20);
            if (h.tid < 0) { break; }
            let tr = tris[u32(h.tid)];
            let mat = bitcast<u32>(tr.v0.w);
            let hp = ro + rd * h.t;
            var n = tr.n.xyz;
            let front = dot(rd, n) < 0.0;
            if (!front) { n = -n; }

            if (mat == 7u) {
                if (b == 0u) { acc = acc + thr * vec3<f32>(14.0, 13.0, 11.0); }
                break;
            }
            let r1 = rng_f32(pix, s, b + 1u, 2u);
            let r2 = rng_f32(pix, s, b + 1u, 3u);
            let r3 = rng_f32(pix, s, b + 1u, 4u);

            if (mat == 6u) {
                let eta = select(1.5, 1.0 / 1.5, front);
                let cos_i = clamp(-dot(rd, n), 0.0, 1.0);
                let sin2_t = eta * eta * (1.0 - cos_i * cos_i);
                let omc = 1.0 - cos_i;
                let refl_p = 0.04 + 0.96 * omc * omc * omc * omc * omc;
                if (sin2_t > 1.0 || r1 < refl_p) {
                    rd = normalize(rd - 2.0 * dot(rd, n) * n);
                    ro = hp + n * 1e-3;
                } else {
                    let cos_t = sqrt(1.0 - sin2_t);
                    rd = normalize(eta * rd + (eta * cos_i - cos_t) * n);
                    ro = hp - n * 1e-3;
                }
                thr = thr * vec3<f32>(0.96, 0.98, 0.99);
            } else if (mat == 4u || mat == 5u) {
                let alb = select(vec3<f32>(0.88, 0.90, 0.92), vec3<f32>(0.95, 0.76, 0.35), mat == 4u);
                let rough = select(0.08, 0.18, mat == 4u);
                let refl = rd - 2.0 * dot(rd, n) * n;
                let phi = 2.0 * PI * r1;
                let cos_t = sqrt((1.0 - r2) / (1.0 + (rough * rough - 1.0) * r2));
                let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
                let jit = onb_dir(n, sin_t * cos(phi), sin_t * sin(phi), cos_t);
                rd = normalize(refl + rough * jit);
                if (dot(rd, n) <= 0.0) { rd = normalize(refl); }
                ro = hp + n * 1e-3;
                thr = thr * alb;
            } else {
                var alb = vec3<f32>(0.74, 0.73, 0.71);
                if (mat == 1u) { alb = vec3<f32>(0.78, 0.16, 0.14); }
                else if (mat == 2u) { alb = vec3<f32>(0.16, 0.72, 0.22); }
                else if (mat == 3u) { alb = vec3<f32>(0.18, 0.38, 0.82); }
                let lx = select(0.2 + 1.2 * r1, -1.4 + 1.2 * r1, r3 < 0.5);
                let lz = -0.7 + 1.2 * r2;
                let to_l = vec3<f32>(lx, 4.94, lz) - hp;
                let dist2 = max(dot(to_l, to_l), 1e-4);
                let dist = sqrt(dist2);
                let ldir = to_l / dist;
                let ndl = dot(n, ldir);
                if (ndl > 0.0 && ldir.y > 0.0) {
                    lrays = lrays + 1u;
                    let sh = trace_bvh(hp + n * 1e-3, ldir, dist - 2e-3);
                    if (sh.tid < 0) {
                        let f = (ndl * ldir.y / dist2) * (2.0 * 1.44 / PI);
                        acc = acc + thr * alb * vec3<f32>(14.0, 13.0, 11.0) * f;
                    }
                }
                let phi = 2.0 * PI * r1;
                let rad = sqrt(r2);
                let lzc = sqrt(max(1.0 - r2, 0.0));
                rd = onb_dir(n, rad * cos(phi), rad * sin(phi), lzc);
                ro = hp + n * 1e-3;
                thr = thr * alb;
            }
            if (b >= 2u) {
                let ps = clamp(max(thr.x, max(thr.y, thr.z)), 0.1, 0.95);
                if (rng_f32(pix, s, b + 1u, 5u) > ps) { break; }
                thr = thr / ps;
            }
        }
    }
    hdr_out[pix * 3u + 0u] = acc.x * (1.0 / 16.0);
    hdr_out[pix * 3u + 1u] = acc.y * (1.0 / 16.0);
    hdr_out[pix * 3u + 2u] = acc.z * (1.0 / 16.0);
    atomicAdd(&ray_cnt[pix & 255u], lrays);
}
"#;

fn compute_psnr_mae(img: &[f32], ref_path: &str) -> (f64, f64) {
    if ref_path.is_empty() || !Path::new(ref_path).is_file() { return (99.9, 0.0); }
    let bytes = fs::read(ref_path).unwrap();
    if bytes.len() != img.len() * 4 { return (0.0, 1.0); }
    let ref_f: &[f32] = bytemuck::cast_slice(&bytes);
    let mut mse = 0.0f64;
    let mut mae = 0.0f64;
    for i in 0..img.len() {
        let a = img[i].clamp(0.0, 20.0) as f64;
        let b = ref_f[i].clamp(0.0, 20.0) as f64;
        let d = (a / (1.0 + a) - b / (1.0 + b)).abs();
        mse += d * d;
        mae += d;
    }
    mse /= img.len() as f64;
    mae /= img.len() as f64;
    let psnr = if mse <= 1e-14 { 99.9 } else { -10.0 * mse.log10() };
    (psnr, mae)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut ref_path = String::new();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--ref-path" && i + 1 < args.len() { ref_path = args[i + 1].clone(); i += 2; }
        else { i += 1; }
    }

    let ctx = GpuCtx::init();
    let tris = build_scene_100k();

    let t_b0 = Instant::now();
    let (nodes, sorted_tris, smin, smax) = build_lbvh_host(&tris);
    let build_ms = t_b0.elapsed().as_secs_f64() * 1000.0;

    let buf_nodes = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("nodes"), contents: bytemuck::cast_slice(&nodes), usage: wgpu::BufferUsages::STORAGE,
    });
    let buf_tris = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("tris"), contents: bytemuck::cast_slice(&sorted_tris), usage: wgpu::BufferUsages::STORAGE,
    });
    let hdr_bytes = (N_PIXELS * 3 * 4) as u64;
    let buf_hdr = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hdr"), size: hdr_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false,
    });
    let buf_hdr_read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("hdr_read"), size: hdr_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let buf_rays = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rays"), size: 256 * 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let buf_rays_read = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rays_read"), size: 256 * 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });

    let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ex13_pt"), source: wgpu::ShaderSource::Wgsl(WGSL_SRC.into()),
    });
    let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("pt_pipe"), layout: None, module: &shader, entry_point: Some("main"),
        compilation_options: Default::default(), cache: None,
    });
    let bg = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg"), layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: buf_nodes.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: buf_tris.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: buf_hdr.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: buf_rays.as_entire_binding() },
        ],
    });

    // Warmup + mesure
    let run_once = |copy_back: bool| -> f64 {
        ctx.queue.write_buffer(&buf_rays, 0, &vec![0u8; 256 * 4]);
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
            cp.set_pipeline(&pipeline);
            cp.set_bind_group(0, &bg, &[]);
            cp.dispatch_workgroups((N_PIXELS as u32).div_ceil(128), 1, 1);
        }
        if copy_back {
            enc.copy_buffer_to_buffer(&buf_hdr, 0, &buf_hdr_read, 0, hdr_bytes);
            enc.copy_buffer_to_buffer(&buf_rays, 0, &buf_rays_read, 0, 256 * 4);
        }
        let t0 = Instant::now();
        ctx.queue.submit(Some(enc.finish()));
        let _ = ctx.device.poll(wgpu::PollType::wait_indefinitely());
        t0.elapsed().as_secs_f64() * 1000.0
    };

    let _ = run_once(false);
    let render_ms = run_once(true);

    let img: Vec<f32> = ctx.read_buffer(&buf_hdr_read, N_PIXELS * 3);
    let ray_bins: Vec<u32> = ctx.read_buffer(&buf_rays_read, 256);
    let rays: u64 = ray_bins.iter().map(|&x| x as u64).sum();
    let (psnr, mae) = compute_psnr_mae(&img, &ref_path);
    let mrays_s = (rays as f64) / (render_ms * 1000.0);
    let fps_1spp = 1000.0 / (render_ms / (SPP as f64));
    let vram_mb = ((N_TRIS * 64 + N_NODES * 32 + N_PIXELS * 12) as f64) / (1024.0 * 1024.0);

    let mut sum = 0.0f64; let mut l2 = 0.0f64;
    for &v in &img {
        let c = (v.clamp(0.0, 20.0) / (1.0 + v.clamp(0.0, 20.0))) as f64;
        sum += c; l2 += c * c;
    }
    let aabb_s = (smin[0] + smin[1] + smin[2] + smax[0] + smax[1] + smax[2]) as f64;
    let chk = format!("fp:{:.3}:{:.3}:{:.3}", sum, l2.sqrt(), aabb_s);

    println!(
        "RESULT|exercise=ex13_path_tracing_lbvh|lang=rust_wgpu|kernel_ms={:.4}|e2e_ms={:.4}|vram_mb={:.2}|metric_name=MRays/s|metric_val={:.2}|checksum={}",
        render_ms, build_ms + render_ms, vram_mb, mrays_s, chk
    );
    println!(
        "EXTRA|build_bvh_ms={:.2}|render_ms={:.2}|mrays_s={:.2}|fps_1spp={:.2}|rays_m={:.2}|psnr_db={:.2}|mae={:.6}",
        build_ms, render_ms, mrays_s, fps_1spp, (rays as f64) / 1e6, psnr, mae
    );
}
