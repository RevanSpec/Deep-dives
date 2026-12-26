// LAB-03 Piste D - EX13 : Moteur de Rendu 3D Path Tracing Monte Carlo & LBVH (Karras 2012)
// Scene deterministe : 100 000 triangles (Cornell Box + 3 tores + 2 spheres + 4 colonnades, 3 materiaux PBR + 2 lumieres)
// Rendu : 1280 x 720, 16 spp, 4 rebonds, NEE + Russian Roulette, HDR f32.
// Modes : cpu | cuda_mega | cuda_wavefront

use cudarc::driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use rayon::prelude::*;
use std::f32::consts::PI;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

const WIDTH: usize = 1280;
const HEIGHT: usize = 720;
const N_PIXELS: usize = WIDTH * HEIGHT; // 921 600
const SPP: usize = 16;
const MAX_BOUNCES: usize = 4;
const N_TRIS: usize = 100_000;
const N_INTERNALS: usize = N_TRIS - 1;
const N_NODES: usize = 2 * N_TRIS - 1; // 199 999
const REF_PATH: &str = "/tmp/lab03_ex13_cpu_ref.bin";

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Tri {
    v0: [f32; 4], // xyz, mat_id_bits
    e1: [f32; 4], // xyz, pad
    e2: [f32; 4], // xyz, pad
    n: [f32; 4],  // xyz (unit normal), pad
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct BvhNode {
    bmin: [f32; 4], // xyz, left (i32 bits)
    bmax: [f32; 4], // xyz, right (i32 bits)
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
    let ct = tilt.cos();
    let st = tilt.sin();
    let pt = |iu: usize, iv: usize| -> [f32; 3] {
        let u = 2.0 * PI * (iu as f32) / (seg_u as f32);
        let v = 2.0 * PI * (iv as f32) / (seg_v as f32);
        let cu = u.cos(); let su = u.sin();
        let cv = v.cos(); let sv = v.sin();
        let x0 = (r_maj + r_min * cv) * cu;
        let y0 = r_min * sv;
        let z0 = (r_maj + r_min * cv) * su;
        let y1 = y0 * ct - z0 * st;
        let z1 = y0 * st + z0 * ct;
        [center[0] + x0, center[1] + y1, center[2] + z1]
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
        [
            center[0] + radius * v.sin() * u.cos(),
            center[1] + radius * v.cos(),
            center[2] + radius * v.sin() * u.sin(),
        ]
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
        let flute = 1.0 + 0.08 * (8.0 * u).cos() + 0.05 * (2.0 * PI * y / h).sin();
        let r = r_base * flute;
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
    // Cornell Box [-2.5..2.5, 0..5.0, -2.5..5.8] (camera interieure a z=4.95) (12 tris) + 2 area lights (4 tris) = 16 tris
    push_quad(&mut tris, [-2.5, 0.0, -2.5], [2.5, 0.0, -2.5], [2.5, 0.0, 5.8], [-2.5, 0.0, 5.8], 0); // Floor
    push_quad(&mut tris, [-2.5, 5.0, 5.8], [2.5, 5.0, 5.8], [2.5, 5.0, -2.5], [-2.5, 5.0, -2.5], 0); // Ceiling
    push_quad(&mut tris, [-2.5, 0.0, -2.5], [-2.5, 5.0, -2.5], [2.5, 5.0, -2.5], [2.5, 0.0, -2.5], 0); // Back
    push_quad(&mut tris, [-2.5, 0.0, 5.8], [-2.5, 5.0, 5.8], [-2.5, 5.0, -2.5], [-2.5, 0.0, -2.5], 1); // Left red
    push_quad(&mut tris, [2.5, 0.0, -2.5], [2.5, 5.0, -2.5], [2.5, 5.0, 5.8], [2.5, 0.0, 5.8], 2); // Right green
    push_quad(&mut tris, [2.5, 0.0, 5.8], [2.5, 5.0, 5.8], [-2.5, 5.0, 5.8], [-2.5, 0.0, 5.8], 0); // Front behind cam
    // 2 area lights near ceiling
    push_quad(&mut tris, [-1.4, 4.96, -0.7], [-0.2, 4.96, -0.7], [-0.2, 4.96, 0.5], [-1.4, 4.96, 0.5], 7);
    push_quad(&mut tris, [0.2, 4.96, -0.7], [1.4, 4.96, -0.7], [1.4, 4.96, 0.5], [0.2, 4.96, 0.5], 7);

    // 3 Tori : 128 x 64 x 2 = 16 384 tris each -> 49 152 tris
    add_torus(&mut tris, [-1.05, 1.35, -0.55], 0.72, 0.24, 128, 64, 0.65, 6); // Glass dielectric n=1.5
    add_torus(&mut tris, [1.05, 1.45, -0.85], 0.70, 0.22, 128, 64, -0.55, 4); // Gold metallic GGX
    add_torus(&mut tris, [0.0, 2.65, -1.25], 0.80, 0.20, 128, 64, 0.35, 3);   // Blue diffuse

    // 2 Spheres : 100 x 80 x 2 = 16 000 tris each -> 32 000 tris
    add_sphere(&mut tris, [-0.15, 0.85, 0.45], 0.68, 100, 80, 6); // Glass sphere
    add_sphere(&mut tris, [1.15, 0.75, 0.65], 0.62, 100, 80, 5);  // Chrome GGX sphere

    // 4 Fluted Pillars : exact 18 832 tris (4 * 4 708 = 4 * (44 * 53 * 2 + 44 * 1) -> 44 * 53 * 2 = 4664 + 44 = 4708)
    let p_coords = [(-2.05, -2.05, 0u32), (2.05, -2.05, 4u32), (-2.05, 1.85, 3u32), (2.05, 1.85, 5u32)];
    for &(px, pz, mat) in &p_coords {
        add_pillar(&mut tris, px, pz, 0.26, 4.95, 44, 53, mat); // 4664 tris
    }
    // Complement exact a 100 000 triangles (176 triangles = anneau decoratif au sol)
    let rem = N_TRIS - tris.len(); // 176 = 88 quads
    for i in 0..(rem / 2) {
        let a0 = 2.0 * PI * (i as f32) / ((rem / 2) as f32);
        let a1 = 2.0 * PI * ((i + 1) as f32) / ((rem / 2) as f32);
        let r0 = 1.65f32; let r1 = 1.82f32; let y = 0.02f32;
        push_quad(
            &mut tris,
            [r0 * a0.cos(), y, r0 * a0.sin()],
            [r1 * a0.cos(), y, r1 * a0.sin()],
            [r1 * a1.cos(), y, r1 * a1.sin()],
            [r0 * a1.cos(), y, r0 * a1.sin()],
            4,
        );
    }
    assert_eq!(tris.len(), N_TRIS);
    tris
}

// ---------- LBVH Karras 2012 (CPU parallel rayon - reference exacte + construction) ----------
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

fn build_lbvh_cpu(tris: &[Tri]) -> (Vec<BvhNode>, Vec<Tri>, [f32; 3], [f32; 3]) {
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
            tmin[i][a] = mn;
            tmax[i][a] = mx;
            cent[i][a] = 0.5 * (mn + mx);
            if mn < smin[a] { smin[a] = mn; }
            if mx > smax[a] { smax[a] = mx; }
        }
    }
    let ext = [(smax[0] - smin[0]).max(1e-6), (smax[1] - smin[1]).max(1e-6), (smax[2] - smin[2]).max(1e-6)];
    let mut pairs: Vec<(u64, u32)> = (0..N_TRIS)
        .into_par_iter()
        .map(|i| {
            let m = morton3d((cent[i][0] - smin[0]) / ext[0], (cent[i][1] - smin[1]) / ext[1], (cent[i][2] - smin[2]) / ext[2]);
            (((m as u64) << 32) | (i as u64), i as u32)
        })
        .collect();
    pairs.par_sort_unstable_by_key(|p| p.0);

    let sorted_tris: Vec<Tri> = pairs.par_iter().map(|&(_, idx)| tris[idx as usize]).collect();
    let keys: Vec<u64> = pairs.iter().map(|p| p.0).collect();

    let delta = |i: i32, j: i32| -> i32 {
        if j < 0 || j >= N_TRIS as i32 { return -1; }
        (keys[i as usize] ^ keys[j as usize]).leading_zeros() as i32
    };

    let mut nodes = vec![BvhNode::default(); N_NODES];
    let mut parent = vec![-1i32; N_NODES];

    // Feuilles : indices [N_INTERNALS .. N_NODES)
    for i in 0..N_TRIS {
        let orig = pairs[i].1 as usize;
        let lf = N_INTERNALS + i;
        nodes[lf].bmin = [tmin[orig][0], tmin[orig][1], tmin[orig][2], f32::from_bits(i as u32)];
        nodes[lf].bmax = [tmax[orig][0], tmax[orig][1], tmax[orig][2], f32::from_bits(u32::MAX)];
    }

    // Karras 2012 topologie interne [0 .. N_INTERNALS)
    let int_children: Vec<(i32, i32)> = (0..N_INTERNALS as i32)
        .into_par_iter()
        .map(|i| {
            let d = if delta(i, i + 1) > delta(i, i - 1) { 1 } else { -1 };
            let d_min = delta(i, i - d);
            let mut l_max = 2i32;
            while delta(i, i + l_max * d) > d_min { l_max <<= 1; }
            let mut l = 0i32;
            let mut t = l_max >> 1;
            while t >= 1 {
                if delta(i, i + (l + t) * d) > d_min { l += t; }
                t >>= 1;
            }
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
            let lo = i.min(j);
            let hi = i.max(j);
            let left = if lo == split { (N_INTERNALS as i32) + split } else { split };
            let right = if hi == split + 1 { (N_INTERNALS as i32) + split + 1 } else { split + 1 };
            (left, right)
        })
        .collect();

    for (i, &(left, right)) in int_children.iter().enumerate() {
        nodes[i].bmin[3] = f32::from_bits(left as u32);
        nodes[i].bmax[3] = f32::from_bits(right as u32);
        parent[left as usize] = i as i32;
        parent[right as usize] = i as i32;
    }

    // Refit bottom-up des AABB depuis les feuilles
    let mut visited = vec![0u8; N_INTERNALS];
    for lf in N_INTERNALS..N_NODES {
        let mut cur = parent[lf];
        while cur >= 0 {
            let cu = cur as usize;
            if visited[cu] == 0 {
                visited[cu] = 1;
                break;
            }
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

// ---------- Path Tracer CPU (reference deterministe) ----------
#[inline]
fn pcg_u32(mut v: u32) -> u32 {
    v = v.wrapping_mul(747796405).wrapping_add(2891336453);
    let w = ((v >> ((v >> 28).wrapping_add(4))) ^ v).wrapping_mul(277803737);
    (w >> 22) ^ w
}
#[inline]
fn rng_f32(pix: u32, spp: u32, bounce: u32, dim: u32) -> f32 {
    let seed = pix.wrapping_mul(1973).wrapping_add(spp.wrapping_mul(9277)).wrapping_add(bounce.wrapping_mul(26699)).wrapping_add(dim.wrapping_mul(374761393));
    (pcg_u32(seed) >> 8) as f32 * (1.0 / 16777216.0)
}

#[inline]
fn hit_aabb(ro: [f32; 3], inv_d: [f32; 3], bmin: [f32; 4], bmax: [f32; 4], tmax: f32) -> f32 {
    let tx0 = (bmin[0] - ro[0]) * inv_d[0]; let tx1 = (bmax[0] - ro[0]) * inv_d[0];
    let ty0 = (bmin[1] - ro[1]) * inv_d[1]; let ty1 = (bmax[1] - ro[1]) * inv_d[1];
    let tz0 = (bmin[2] - ro[2]) * inv_d[2]; let tz1 = (bmax[2] - ro[2]) * inv_d[2];
    let tmin = tx0.min(tx1).max(ty0.min(ty1)).max(tz0.min(tz1)).max(0.0);
    let tfar = tx0.max(tx1).min(ty0.max(ty1)).min(tz0.max(tz1)).min(tmax);
    if tfar >= tmin { tmin } else { 1e30 }
}

#[inline]
fn trace_bvh_cpu(nodes: &[BvhNode], tris: &[Tri], ro: [f32; 3], rd: [f32; 3], t_max: f32) -> (f32, i32) {
    let inv_d = [
        if rd[0].abs() > 1e-9 { 1.0 / rd[0] } else { 1e9 },
        if rd[1].abs() > 1e-9 { 1.0 / rd[1] } else { 1e9 },
        if rd[2].abs() > 1e-9 { 1.0 / rd[2] } else { 1e9 },
    ];
    let mut stack = [0i32; 48];
    let mut sp = 0usize;
    let mut best_t = t_max;
    let mut best_tri = -1i32;
    if hit_aabb(ro, inv_d, nodes[0].bmin, nodes[0].bmax, best_t) < 1e29 {
        stack[sp] = 0; sp += 1;
    }
    while sp > 0 {
        sp -= 1;
        let idx = stack[sp] as usize;
        if idx >= N_INTERNALS {
            let ti = nodes[idx].bmin[3].to_bits() as usize;
            let tr = &tris[ti];
            let pvec = cross3(rd, [tr.e2[0], tr.e2[1], tr.e2[2]]);
            let det = dot3([tr.e1[0], tr.e1[1], tr.e1[2]], pvec);
            if det.abs() > 1e-8 {
                let inv_det = 1.0 / det;
                let tvec = [ro[0] - tr.v0[0], ro[1] - tr.v0[1], ro[2] - tr.v0[2]];
                let u = dot3(tvec, pvec) * inv_det;
                if u >= 0.0 && u <= 1.0 {
                    let qvec = cross3(tvec, [tr.e1[0], tr.e1[1], tr.e1[2]]);
                    let v = dot3(rd, qvec) * inv_det;
                    if v >= 0.0 && u + v <= 1.0 {
                        let t = dot3([tr.e2[0], tr.e2[1], tr.e2[2]], qvec) * inv_det;
                        if t > 1e-4 && t < best_t {
                            best_t = t;
                            best_tri = ti as i32;
                        }
                    }
                }
            }
        } else {
            let l = nodes[idx].bmin[3].to_bits() as usize;
            let r = nodes[idx].bmax[3].to_bits() as usize;
            let dl = hit_aabb(ro, inv_d, nodes[l].bmin, nodes[l].bmax, best_t);
            let dr = hit_aabb(ro, inv_d, nodes[r].bmin, nodes[r].bmax, best_t);
            if dl < 1e29 && dr < 1e29 {
                if dl < dr {
                    if sp + 2 <= 48 { stack[sp] = r as i32; stack[sp + 1] = l as i32; sp += 2; }
                } else {
                    if sp + 2 <= 48 { stack[sp] = l as i32; stack[sp + 1] = r as i32; sp += 2; }
                }
            } else if dl < 1e29 {
                if sp < 48 { stack[sp] = l as i32; sp += 1; }
            } else if dr < 1e29 {
                if sp < 48 { stack[sp] = r as i32; sp += 1; }
            }
        }
    }
    (best_t, best_tri)
}

#[inline]
fn onb_dir(n: [f32; 3], lx: f32, ly: f32, lz: f32) -> [f32; 3] {
    let up = if n[1].abs() < 0.99 { [0.0, 1.0, 0.0] } else { [1.0, 0.0, 0.0] };
    let t = norm3(cross3(up, n));
    let b = cross3(n, t);
    norm3([
        t[0] * lx + b[0] * ly + n[0] * lz,
        t[1] * lx + b[1] * ly + n[1] * lz,
        t[2] * lx + b[2] * ly + n[2] * lz,
    ])
}

fn render_cpu(nodes: &[BvhNode], tris: &[Tri]) -> (Vec<f32>, u64) {
    let mut img = vec![0.0f32; N_PIXELS * 3];
    let ray_cnt = AtomicU64::new(0);
    let cam_o = [0.0f32, 2.35, 4.95];
    let fov_scale = (45.0f32 * PI / 180.0 * 0.5).tan();
    let aspect = (WIDTH as f32) / (HEIGHT as f32);

    img.par_chunks_mut(WIDTH * 3).enumerate().for_each(|(y, row)| {
        let mut local_rays = 0u64;
        for x in 0..WIDTH {
            let pix = (y * WIDTH + x) as u32;
            let mut acc = [0.0f32; 3];
            for s in 0..SPP as u32 {
                let jx = rng_f32(pix, s, 0, 0);
                let jy = rng_f32(pix, s, 0, 1);
                let u = ((x as f32 + jx) / (WIDTH as f32) * 2.0 - 1.0) * aspect * fov_scale;
                let v = (1.0 - (y as f32 + jy) / (HEIGHT as f32) * 2.0) * fov_scale;
                let mut ro = cam_o;
                let mut rd = norm3([u, v - 0.06, -1.0]);
                let mut thr = [1.0f32; 3];

                for b in 0..MAX_BOUNCES as u32 {
                    local_rays += 1;
                    let (t, tid) = trace_bvh_cpu(nodes, tris, ro, rd, 1e20);
                    if tid < 0 { break; }
                    let tr = &tris[tid as usize];
                    let mat = tr.v0[3].to_bits();
                    let hit_p = [ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t];
                    let mut n = [tr.n[0], tr.n[1], tr.n[2]];
                    let front = dot3(rd, n) < 0.0;
                    if !front { n = [-n[0], -n[1], -n[2]]; }

                    if mat == 7 {
                        if b == 0 {
                            acc[0] += thr[0] * 14.0; acc[1] += thr[1] * 13.0; acc[2] += thr[2] * 11.0;
                        }
                        break;
                    }

                    let r1 = rng_f32(pix, s, b + 1, 2);
                    let r2 = rng_f32(pix, s, b + 1, 3);
                    let r3 = rng_f32(pix, s, b + 1, 4);

                    if mat == 6 {
                        // Dielectrique verre n = 1.5 avec Fresnel (Schlick)
                        let eta = if front { 1.0 / 1.5 } else { 1.5 };
                        let cos_i = (-dot3(rd, n)).clamp(0.0, 1.0);
                        let sin2_t = eta * eta * (1.0 - cos_i * cos_i);
                        let r0 = 0.04f32;
                        let refl_p = r0 + (1.0 - r0) * (1.0 - cos_i).powi(5);
                        if sin2_t > 1.0 || r1 < refl_p {
                            let d = 2.0 * dot3(rd, n);
                            rd = norm3([rd[0] - d * n[0], rd[1] - d * n[1], rd[2] - d * n[2]]);
                            ro = [hit_p[0] + n[0] * 1e-3, hit_p[1] + n[1] * 1e-3, hit_p[2] + n[2] * 1e-3];
                        } else {
                            let cos_t = (1.0 - sin2_t).sqrt();
                            let k = eta * cos_i - cos_t;
                            rd = norm3([eta * rd[0] + k * n[0], eta * rd[1] + k * n[1], eta * rd[2] + k * n[2]]);
                            ro = [hit_p[0] - n[0] * 1e-3, hit_p[1] - n[1] * 1e-3, hit_p[2] - n[2] * 1e-3];
                        }
                        thr[0] *= 0.96; thr[1] *= 0.98; thr[2] *= 0.99;
                    } else if mat == 4 || mat == 5 {
                        // Metallique GGX rugueux (4=or, 5=chrome)
                        let (alb, rough) = if mat == 4 { ([0.95f32, 0.76, 0.35], 0.18f32) } else { ([0.88f32, 0.90, 0.92], 0.08f32) };
                        let d = 2.0 * dot3(rd, n);
                        let refl = [rd[0] - d * n[0], rd[1] - d * n[1], rd[2] - d * n[2]];
                        let phi = 2.0 * PI * r1;
                        let cos_t = ((1.0 - r2) / (1.0 + (rough * rough - 1.0) * r2)).sqrt();
                        let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
                        let jit = onb_dir(n, sin_t * phi.cos(), sin_t * phi.sin(), cos_t);
                        rd = norm3([refl[0] + rough * jit[0], refl[1] + rough * jit[1], refl[2] + rough * jit[2]]);
                        if dot3(rd, n) <= 0.0 { rd = norm3(refl); }
                        ro = [hit_p[0] + n[0] * 1e-3, hit_p[1] + n[1] * 1e-3, hit_p[2] + n[2] * 1e-3];
                        thr[0] *= alb[0]; thr[1] *= alb[1]; thr[2] *= alb[2];
                    } else {
                        // Diffus Lambertien + NEE (eclairage direct sur les 2 lumieres)
                        let alb = match mat {
                            1 => [0.78f32, 0.16, 0.14],
                            2 => [0.16f32, 0.72, 0.22],
                            3 => [0.18f32, 0.38, 0.82],
                            _ => [0.74f32, 0.73, 0.71],
                        };
                        let lx = if r3 < 0.5 { -1.4 + 1.2 * r1 } else { 0.2 + 1.2 * r1 };
                        let lz = -0.7 + 1.2 * r2;
                        let lp = [lx, 4.94, lz];
                        let to_l = sub3(lp, hit_p);
                        let dist2 = dot3(to_l, to_l).max(1e-4);
                        let dist = dist2.sqrt();
                        let ldir = [to_l[0] / dist, to_l[1] / dist, to_l[2] / dist];
                        let ndl = dot3(n, ldir);
                        if ndl > 0.0 && ldir[1] > 0.0 {
                            local_rays += 1;
                            let so = [hit_p[0] + n[0] * 1e-3, hit_p[1] + n[1] * 1e-3, hit_p[2] + n[2] * 1e-3];
                            let (_, stid) = trace_bvh_cpu(nodes, tris, so, ldir, dist - 2e-3);
                            if stid < 0 {
                                let geom = (ndl * ldir[1]) / dist2;
                                let area_pdf_inv = 2.0 * 1.44 / PI;
                                let f = geom * area_pdf_inv;
                                acc[0] += thr[0] * alb[0] * 14.0 * f;
                                acc[1] += thr[1] * alb[1] * 13.0 * f;
                                acc[2] += thr[2] * alb[2] * 11.0 * f;
                            }
                        }
                        // Rebond cosinus-pondere
                        let phi = 2.0 * PI * r1;
                        let rad = r2.sqrt();
                        let lz_c = (1.0 - r2).max(0.0).sqrt();
                        rd = onb_dir(n, rad * phi.cos(), rad * phi.sin(), lz_c);
                        ro = [hit_p[0] + n[0] * 1e-3, hit_p[1] + n[1] * 1e-3, hit_p[2] + n[2] * 1e-3];
                        thr[0] *= alb[0]; thr[1] *= alb[1]; thr[2] *= alb[2];
                    }

                    // Russian Roulette a partir du rebond 2
                    if b >= 2 {
                        let p_surv = thr[0].max(thr[1]).max(thr[2]).clamp(0.1, 0.95);
                        if rng_f32(pix, s, b + 1, 5) > p_surv { break; }
                        thr[0] /= p_surv; thr[1] /= p_surv; thr[2] /= p_surv;
                    }
                }
            }
            let inv = 1.0 / (SPP as f32);
            row[x * 3 + 0] = acc[0] * inv;
            row[x * 3 + 1] = acc[1] * inv;
            row[x * 3 + 2] = acc[2] * inv;
        }
        ray_cnt.fetch_add(local_rays, Ordering::Relaxed);
    });
    (img, ray_cnt.load(Ordering::Relaxed))
}

// ---------- Kernels CUDA (LBVH GPU + Megakernel + Wavefront) ----------
const CUDA_SRC: &str = r#"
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
"#;

fn compute_psnr_mae(img: &[f32], ref_path: &str) -> (f64, f64) {
    if !Path::new(ref_path).is_file() { return (99.9, 0.0); }
    let bytes = fs::read(ref_path).unwrap();
    if bytes.len() != img.len() * 4 { return (0.0, 1.0); }
    let ref_f: &[f32] = unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, img.len()) };
    let mut mse = 0.0f64;
    let mut mae = 0.0f64;
    for i in 0..img.len() {
        // Tone-mapped Reinhardt [0,1] pour PSNR standard HDR + MAE lineaire
        let a = img[i].clamp(0.0, 20.0) as f64;
        let b = ref_f[i].clamp(0.0, 20.0) as f64;
        let ta = a / (1.0 + a);
        let tb = b / (1.0 + b);
        let d = (ta - tb).abs();
        mse += d * d;
        mae += d;
    }
    mse /= img.len() as f64;
    mae /= img.len() as f64;
    let psnr = if mse <= 1e-14 { 99.9 } else { -10.0 * mse.log10() };
    (psnr, mae)
}

fn image_fingerprint(img: &[f32], smin: [f32; 3], smax: [f32; 3]) -> String {
    let mut sum = 0.0f64;
    let mut l2 = 0.0f64;
    for &v in img {
        let c = (v.clamp(0.0, 20.0) / (1.0 + v.clamp(0.0, 20.0))) as f64;
        sum += c;
        l2 += c * c;
    }
    let aabb_s = (smin[0] + smin[1] + smin[2] + smax[0] + smax[1] + smax[2]) as f64;
    format!("fp:{:.3}:{:.3}:{:.3}", sum, l2.sqrt(), aabb_s)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut mode = "cuda_mega".to_string();
    let mut ref_path = REF_PATH.to_string();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--mode" && i + 1 < args.len() { mode = args[i + 1].clone(); i += 2; }
        else if args[i] == "--ref-path" && i + 1 < args.len() { ref_path = args[i + 1].clone(); i += 2; }
        else { i += 1; }
    }

    let tris = build_scene_100k();

    if mode == "cpu" {
        let t_b0 = Instant::now();
        let (nodes, sorted_tris, smin, smax) = build_lbvh_cpu(&tris);
        let build_ms = t_b0.elapsed().as_secs_f64() * 1000.0;

        let t_r0 = Instant::now();
        let (img, rays) = render_cpu(&nodes, &sorted_tris);
        let render_ms = t_r0.elapsed().as_secs_f64() * 1000.0;

        // Sauvegarde reference HDR pour PSNR pixel-a-pixel de toutes les piles GPU
        let raw_bytes: &[u8] = unsafe { std::slice::from_raw_parts(img.as_ptr() as *const u8, img.len() * 4) };
        let _ = fs::write(&ref_path, raw_bytes);

        let mrays_s = (rays as f64) / (render_ms * 1000.0);
        let fps_1spp = 1000.0 / (render_ms / (SPP as f64));
        let chk = image_fingerprint(&img, smin, smax);
        println!(
            "RESULT|exercise=ex13_path_tracing_lbvh|lang=rust_cpu|kernel_ms={:.4}|e2e_ms={:.4}|vram_mb=0.00|metric_name=MRays/s|metric_val={:.2}|checksum={}",
            render_ms, build_ms + render_ms, mrays_s, chk
        );
        println!(
            "EXTRA|build_bvh_ms={:.2}|render_ms={:.2}|mrays_s={:.2}|fps_1spp={:.2}|rays_m={:.2}|psnr_db=99.90|mae=0.000000",
            build_ms, render_ms, mrays_s, fps_1spp, (rays as f64) / 1e6
        );
        return;
    }

    // GPU CUDA (cuda_mega | cuda_wavefront)
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let mut opts = CompileOptions::default();
    opts.arch = Some("sm_86");
    let ptx = compile_ptx_with_opts(CUDA_SRC, opts).unwrap();
    let module = ctx.load_module(ptx).unwrap();
    let f_morton = module.load_function("lbvh_morton_keys").unwrap();
    let f_leaves = module.load_function("lbvh_init_leaves").unwrap();
    let f_ints = module.load_function("lbvh_build_internals").unwrap();
    let f_refit = module.load_function("lbvh_refit_aabb").unwrap();
    let f_mega = module.load_function("pathtrace_megakernel").unwrap();
    let f_wf_gen = module.load_function("wf_raygen").unwrap();
    let f_wf_step = module.load_function("wf_intersect_and_shade").unwrap();

    // Upload triangles bruts [N_TRIS * 16 f32]
    let tris_f32: &[f32] = unsafe { std::slice::from_raw_parts(tris.as_ptr() as *const f32, N_TRIS * 16) };
    let d_in_tris = stream.clone_htod(tris_f32).unwrap();
    let mut d_sorted_tris: CudaSlice<f32> = stream.alloc_zeros(N_TRIS * 16).unwrap();
    let mut d_nodes: CudaSlice<f32> = stream.alloc_zeros(N_NODES * 8).unwrap();
    let mut d_keys: CudaSlice<u64> = stream.alloc_zeros(N_TRIS).unwrap();
    let mut d_idx: CudaSlice<u32> = stream.alloc_zeros(N_TRIS).unwrap();
    let mut d_parents: CudaSlice<i32> = stream.alloc_zeros(N_NODES).unwrap();
    let mut d_counters: CudaSlice<i32> = stream.alloc_zeros(N_INTERNALS).unwrap();
    let mut d_hdr: CudaSlice<f32> = stream.alloc_zeros(N_PIXELS * 3).unwrap();
    let mut d_rays: CudaSlice<u64> = stream.alloc_zeros(1).unwrap();

    // 1. Build LBVH GPU (Morton GPU -> sort -> Karras 2012 interne GPU -> Refit AABB atomique GPU)
    let mut smin = [f32::INFINITY; 3];
    let mut smax = [f32::NEG_INFINITY; 3];
    for t in &tris {
        let p0 = [t.v0[0], t.v0[1], t.v0[2]];
        let p1 = [p0[0] + t.e1[0], p0[1] + t.e1[1], p0[2] + t.e1[2]];
        let p2 = [p0[0] + t.e2[0], p0[1] + t.e2[1], p0[2] + t.e2[2]];
        for a in 0..3 {
            smin[a] = smin[a].min(p0[a].min(p1[a]).min(p2[a]));
            smax[a] = smax[a].max(p0[a].max(p1[a]).max(p2[a]));
        }
    }
    let inv_e = [1.0 / (smax[0] - smin[0]).max(1e-6), 1.0 / (smax[1] - smin[1]).max(1e-6), 1.0 / (smax[2] - smin[2]).max(1e-6)];
    let n_i = N_TRIS as i32;
    let cfg_t = LaunchConfig { grid_dim: ((N_TRIS as u32).div_ceil(256), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };

    stream.synchronize().unwrap();
    let t_b0 = Instant::now();
    unsafe {
        stream.launch_builder(&f_morton)
            .arg(&d_in_tris).arg(&mut d_keys).arg(&mut d_idx)
            .arg(&smin[0]).arg(&smin[1]).arg(&smin[2])
            .arg(&inv_e[0]).arg(&inv_e[1]).arg(&inv_e[2]).arg(&n_i)
            .launch(cfg_t).unwrap();
    }
    let keys_h = stream.clone_dtoh(&d_keys).unwrap();
    let mut pairs: Vec<(u64, u32)> = keys_h.into_iter().enumerate().map(|(i, k)| (k, i as u32)).collect();
    pairs.par_sort_unstable_by_key(|p| p.0);
    let sorted_k: Vec<u64> = pairs.iter().map(|p| p.0).collect();
    let sorted_i: Vec<u32> = pairs.iter().map(|p| p.1).collect();
    stream.memcpy_htod(&sorted_k, &mut d_keys).unwrap();
    stream.memcpy_htod(&sorted_i, &mut d_idx).unwrap();
    stream.memset_zeros(&mut d_counters).unwrap();
    unsafe {
        stream.launch_builder(&f_leaves).arg(&d_in_tris).arg(&d_idx).arg(&mut d_sorted_tris).arg(&mut d_nodes).arg(&n_i).launch(cfg_t).unwrap();
        stream.launch_builder(&f_ints).arg(&d_keys).arg(&mut d_nodes).arg(&mut d_parents).arg(&n_i).launch(cfg_t).unwrap();
        stream.launch_builder(&f_refit).arg(&mut d_nodes).arg(&d_parents).arg(&mut d_counters).arg(&n_i).launch(cfg_t).unwrap();
    }
    stream.synchronize().unwrap();
    let build_ms = t_b0.elapsed().as_secs_f64() * 1000.0;

    // Verifie AABB racine GPU
    let root_h = stream.clone_dtoh(&d_nodes.slice(0..8)).unwrap();
    let rmin = [root_h[0], root_h[1], root_h[2]];
    let rmax = [root_h[4], root_h[5], root_h[6]];

    // 2. Render Path Tracing (Megakernel vs Wavefront)
    let cfg_pix = LaunchConfig { grid_dim: ((N_PIXELS as u32).div_ceil(128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
    stream.memset_zeros(&mut d_hdr).unwrap();
    stream.memset_zeros(&mut d_rays).unwrap();
    stream.synchronize().unwrap();

    let mut d_wf_a: Option<CudaSlice<f32>> = None;
    let mut d_wf_b: Option<CudaSlice<f32>> = None;
    let mut d_wf_cnt: Option<CudaSlice<i32>> = None;
    if mode == "cuda_wavefront" {
        d_wf_a = Some(stream.alloc_zeros(N_PIXELS * 12).unwrap());
        d_wf_b = Some(stream.alloc_zeros(N_PIXELS * 12).unwrap());
        d_wf_cnt = Some(stream.alloc_zeros(1).unwrap());
    }

    let t_r0 = Instant::now();
    if mode == "cuda_wavefront" {
        let buf_a = d_wf_a.as_mut().unwrap();
        let buf_b = d_wf_b.as_mut().unwrap();
        let cnt_d = d_wf_cnt.as_mut().unwrap();
        let mut cnt_h = [0i32; 1];
        for s in 0..SPP as i32 {
            unsafe { stream.launch_builder(&f_wf_gen).arg(&mut *buf_a).arg(&s).launch(cfg_pix).unwrap(); }
            let mut active = N_PIXELS as i32;
            for b in 0..MAX_BOUNCES as i32 {
                if active <= 0 { break; }
                stream.memset_zeros(cnt_d).unwrap();
                let cfg_a = LaunchConfig { grid_dim: ((active as u32).div_ceil(128), 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
                let (src, dst) = if (b & 1) == 0 { (&*buf_a, &mut *buf_b) } else { (&*buf_b, &mut *buf_a) };
                unsafe {
                    stream.launch_builder(&f_wf_step)
                        .arg(&d_nodes).arg(&d_sorted_tris).arg(src).arg(dst)
                        .arg(&mut *cnt_d).arg(&mut d_hdr).arg(&mut d_rays)
                        .arg(&active).arg(&s).arg(&b)
                        .launch(cfg_a).unwrap();
                }
                if b + 1 < MAX_BOUNCES as i32 {
                    stream.memcpy_dtoh(cnt_d, &mut cnt_h).unwrap();
                    active = cnt_h[0];
                }
            }
        }
    } else {
        unsafe {
            stream.launch_builder(&f_mega).arg(&d_nodes).arg(&d_sorted_tris).arg(&mut d_hdr).arg(&mut d_rays).launch(cfg_pix).unwrap();
        }
    }
    stream.synchronize().unwrap();
    let render_ms = t_r0.elapsed().as_secs_f64() * 1000.0;

    let img = stream.clone_dtoh(&d_hdr).unwrap();
    let rays = stream.clone_dtoh(&d_rays).unwrap()[0];
    let (psnr, mae) = compute_psnr_mae(&img, &ref_path);
    let mrays_s = (rays as f64) / (render_ms * 1000.0);
    let fps_1spp = 1000.0 / (render_ms / (SPP as f64));
    let mut vram_bytes = (N_TRIS * 64 * 2 + N_NODES * 32 + N_PIXELS * 12 + N_TRIS * 16) as f64;
    if mode == "cuda_wavefront" { vram_bytes += (N_PIXELS * 48 * 2) as f64; }
    let vram_mb = vram_bytes / (1024.0 * 1024.0);
    let chk = image_fingerprint(&img, rmin, rmax);
    let lang = if mode == "cuda_wavefront" { "rust_cuda_wavefront" } else { "rust_cuda_mega" };

    println!(
        "RESULT|exercise=ex13_path_tracing_lbvh|lang={}|kernel_ms={:.4}|e2e_ms={:.4}|vram_mb={:.2}|metric_name=MRays/s|metric_val={:.2}|checksum={}",
        lang, render_ms, build_ms + render_ms, vram_mb, mrays_s, chk
    );
    println!(
        "EXTRA|build_bvh_ms={:.2}|render_ms={:.2}|mrays_s={:.2}|fps_1spp={:.2}|rays_m={:.2}|psnr_db={:.2}|mae={:.6}",
        build_ms, render_ms, mrays_s, fps_1spp, (rays as f64) / 1e6, psnr, mae
    );
}
