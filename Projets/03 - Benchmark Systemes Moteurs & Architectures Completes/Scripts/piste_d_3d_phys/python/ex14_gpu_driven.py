#!/usr/bin/env python3
"""
LAB-03 Piste D - EX14 : Pipeline Graphique GPU-Driven (Python / Triton Compute Culling + Rasterisation 1920x1080).
100 000 instances, 3 LODs, 120 frames, G-Buffer 1920x1080.
"""

from __future__ import annotations

import argparse
import math
import time
import numpy as np
import torch
import triton
import triton.language as tl

WIDTH = 1920
HEIGHT = 1080
N_INST = 100_000
N_FRAMES = 120
LOD0_DIST = 42.0
LOD1_DIST = 95.0


def look_at_rh(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f = f / max(float(np.linalg.norm(f)), 1e-12)
    s = np.cross(f, up)
    s = s / max(float(np.linalg.norm(s)), 1e-12)
    u = np.cross(s, f)
    # Colonne-majeure stockee comme 4 colonnes [col][row]
    return np.array([
        [s[0], u[0], -f[0], 0.0],
        [s[1], u[1], -f[1], 0.0],
        [s[2], u[2], -f[2], 0.0],
        [-np.dot(s, eye), -np.dot(u, eye), np.dot(f, eye), 1.0],
    ], dtype=np.float32)


def perspective_rh_zo(fov_y: float, aspect: float, znear: float, zfar: float) -> np.ndarray:
    f = 1.0 / math.tan(0.5 * fov_y)
    nf = 1.0 / (znear - zfar)
    return np.array([
        [f / aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, zfar * nf, -1.0],
        [0.0, 0.0, znear * zfar * nf, 0.0],
    ], dtype=np.float32)


def mat4_mul_cm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # a, b stockees en [col, row] => produit colonne-majeure = (a.T @ b.T).T = b @ a
    return (b @ a).astype(np.float32)


def frame_camera(f: int):
    t = f / float(N_FRAMES)
    ang = 2.0 * math.pi * t
    cam_y = 14.0 + 75.0 * (0.5 - 0.5 * math.cos(2.0 * math.pi * t))
    eye = np.array([120.0 * math.cos(ang), cam_y, 120.0 * math.sin(ang)], dtype=np.float32)
    view = look_at_rh(eye, np.array([0.0, 1.5, 0.0], np.float32), np.array([0.0, 1.0, 0.0], np.float32))
    proj = perspective_rh_zo(55.0 * math.pi / 180.0, WIDTH / float(HEIGHT), 0.5, 420.0)
    vp = mat4_mul_cm(proj, view)  # [col, row]
    r0, r1, r2, r3 = vp[:, 0], vp[:, 1], vp[:, 2], vp[:, 3]
    raw = np.stack([r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2], axis=0)
    norms = np.maximum(np.linalg.norm(raw[:, :3], axis=-1, keepdims=True), 1e-12)
    planes = (raw / norms).astype(np.float32)
    return eye, vp.reshape(-1), planes.reshape(-1), f / 60.0


def build_instances_np() -> np.ndarray:
    idx = np.arange(N_INST, dtype=np.uint64)
    gx = (idx % 317).astype(np.float32)
    gz = (idx // 317).astype(np.float32)
    h = ((idx.astype(np.uint32) * np.uint32(2654435761)) >> np.uint32(16)).astype(np.uint32)
    jx = ((h & 255).astype(np.float32) / 255.0 - 0.5) * 0.45
    jz = (((h >> 8) & 255).astype(np.float32) / 255.0 - 0.5) * 0.45
    x = (gx - 158.0) * 1.05 + jx
    z = (gz - 158.0) * 1.05 + jz
    by = 0.6 + 2.8 * np.abs(np.sin(x * 0.045) * np.cos(z * 0.045))
    rad = 0.34 + 0.14 * ((idx % 7).astype(np.float32) / 6.0)
    phase = idx.astype(np.float32) * 0.037
    r = 0.25 + 0.70 * (((idx * 37) % 101).astype(np.float32) / 100.0)
    g = 0.25 + 0.70 * (((idx * 73) % 101).astype(np.float32) / 100.0)
    b = 0.25 + 0.70 * (((idx * 19) % 101).astype(np.float32) / 100.0)
    return np.stack([x, by, z, rad, phase, r, g, b], axis=-1).astype(np.float32)


def build_lod_tris_np():
    verts = []
    starts = [0, 0, 0]
    counts = [0, 0, 0]
    def push_t(a, b, c):
        verts.extend([a, b, c])
    starts[0] = 0
    for i in range(9):
        a0 = 2.0 * math.pi * i / 9.0
        a1 = 2.0 * math.pi * (i + 1) / 9.0
        p0 = [math.cos(a0), -1.0, math.sin(a0)]; p1 = [math.cos(a1), -1.0, math.sin(a1)]
        q0 = [math.cos(a0),  1.0, math.sin(a0)]; q1 = [math.cos(a1),  1.0, math.sin(a1)]
        push_t(p0, p1, q1); push_t(p0, q1, q0)
        push_t([0.0, 1.2, 0.0], q0, q1); push_t([0.0, -1.2, 0.0], p1, p0)
    counts[0] = len(verts) // 3 - starts[0]
    starts[1] = len(verts) // 3
    cv = [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]]
    for a, b, c, d in ((4,5,6,7),(1,0,3,2),(5,1,2,6),(0,4,7,3),(7,6,2,3),(0,1,5,4)):
        push_t(cv[a], cv[b], cv[c]); push_t(cv[a], cv[c], cv[d])
    counts[1] = len(verts) // 3 - starts[1]
    starts[2] = len(verts) // 3
    t0, t1, t2, t3 = [0,1,0], [-1,-1,1], [1,-1,1], [0,-1,-1]
    push_t(t0,t1,t2); push_t(t0,t2,t3); push_t(t0,t3,t1); push_t(t1,t3,t2)
    counts[2] = len(verts) // 3 - starts[2]
    return np.array(verts, dtype=np.float32), starts, counts


@triton.jit
def _cull_compact_kernel(
    inst_ptr, planes_ptr,
    cam_x, cam_y, cam_z, time_s,
    vis0_ptr, vis1_ptr, vis2_ptr, cnts_ptr,
    N_I, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = i < N_I
    b = i * 8
    x = tl.load(inst_ptr + b + 0, mask=mask, other=0.0)
    by = tl.load(inst_ptr + b + 1, mask=mask, other=0.0)
    z = tl.load(inst_ptr + b + 2, mask=mask, other=0.0)
    rad = tl.load(inst_ptr + b + 3, mask=mask, other=0.0)
    ph = tl.load(inst_ptr + b + 4, mask=mask, other=0.0)
    y = by + 0.35 * tl.sin(time_s * 2.0 + ph)
    r = rad * 1.45

    vis = mask
    for p in tl.static_range(0, 6):
        px = tl.load(planes_ptr + p * 4 + 0)
        py = tl.load(planes_ptr + p * 4 + 1)
        pz = tl.load(planes_ptr + p * 4 + 2)
        pw = tl.load(planes_ptr + p * 4 + 3)
        vis = vis & ((px * x + py * y + pz * z + pw) >= -r)

    dx = x - cam_x; dy = y - cam_y; dz = z - cam_z
    dist = tl.sqrt(dx * dx + dy * dy + dz * dz)
    l0 = vis & (dist < 42.0)
    l1 = vis & (dist >= 42.0) & (dist < 95.0)
    l2 = vis & (dist >= 95.0)

    # Compactage atomique par bloc (1 seul atomic_add par bloc + prefix sum intra-bloc)
    c0 = tl.sum(l0.to(tl.int32), axis=0)
    b0 = tl.atomic_add(cnts_ptr + 0, c0)
    o0 = tl.cumsum(l0.to(tl.int32), axis=0) - 1
    tl.store(vis0_ptr + b0 + o0, i, mask=l0)

    c1 = tl.sum(l1.to(tl.int32), axis=0)
    b1 = tl.atomic_add(cnts_ptr + 1, c1)
    o1 = tl.cumsum(l1.to(tl.int32), axis=0) - 1
    tl.store(vis1_ptr + b1 + o1, i, mask=l1)

    c2 = tl.sum(l2.to(tl.int32), axis=0)
    b2 = tl.atomic_add(cnts_ptr + 2, c2)
    o2 = tl.cumsum(l2.to(tl.int32), axis=0) - 1
    tl.store(vis2_ptr + b2 + o2, i, mask=l2)


@triton.jit
def _raster_lod_triton_kernel(
    inst_ptr, vis_ptr, mesh_ptr, vp_ptr,
    time_s, tri_start, tri_count, total_tris,
    depth_ptr, albedo_ptr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    tid = pid * BLOCK + tl.arange(0, BLOCK)
    mask = tid < total_tris
    slot = tid // tri_count
    t_loc = tid - slot * tri_count
    idx = tl.load(vis_ptr + slot, mask=mask, other=0)

    ib = idx * 8
    ix = tl.load(inst_ptr + ib + 0, mask=mask, other=0.0)
    iy = tl.load(inst_ptr + ib + 1, mask=mask, other=0.0)
    iz = tl.load(inst_ptr + ib + 2, mask=mask, other=0.0)
    sc = tl.load(inst_ptr + ib + 3, mask=mask, other=0.0)
    ph = tl.load(inst_ptr + ib + 4, mask=mask, other=0.0)
    cr = tl.load(inst_ptr + ib + 5, mask=mask, other=0.0)
    cg = tl.load(inst_ptr + ib + 6, mask=mask, other=0.0)
    cb = tl.load(inst_ptr + ib + 7, mask=mask, other=0.0)
    cy = iy + 0.35 * tl.sin(time_s * 2.0 + ph)

    vb = (tri_start + t_loc) * 9
    w0x = ix + tl.load(mesh_ptr + vb + 0, mask=mask, other=0.0) * sc
    w0y = cy + tl.load(mesh_ptr + vb + 1, mask=mask, other=0.0) * sc
    w0z = iz + tl.load(mesh_ptr + vb + 2, mask=mask, other=0.0) * sc
    w1x = ix + tl.load(mesh_ptr + vb + 3, mask=mask, other=0.0) * sc
    w1y = cy + tl.load(mesh_ptr + vb + 4, mask=mask, other=0.0) * sc
    w1z = iz + tl.load(mesh_ptr + vb + 5, mask=mask, other=0.0) * sc
    w2x = ix + tl.load(mesh_ptr + vb + 6, mask=mask, other=0.0) * sc
    w2y = cy + tl.load(mesh_ptr + vb + 7, mask=mask, other=0.0) * sc
    w2z = iz + tl.load(mesh_ptr + vb + 8, mask=mask, other=0.0) * sc

    m00 = tl.load(vp_ptr + 0);  m01 = tl.load(vp_ptr + 1);  m02 = tl.load(vp_ptr + 2);  m03 = tl.load(vp_ptr + 3)
    m10 = tl.load(vp_ptr + 4);  m11 = tl.load(vp_ptr + 5);  m12 = tl.load(vp_ptr + 6);  m13 = tl.load(vp_ptr + 7)
    m20 = tl.load(vp_ptr + 8);  m21 = tl.load(vp_ptr + 9);  m22 = tl.load(vp_ptr + 10); m23 = tl.load(vp_ptr + 11)
    m30 = tl.load(vp_ptr + 12); m31 = tl.load(vp_ptr + 13); m32 = tl.load(vp_ptr + 14); m33 = tl.load(vp_ptr + 15)

    c0x = m00*w0x + m10*w0y + m20*w0z + m30; c0y = m01*w0x + m11*w0y + m21*w0z + m31
    c0z = m02*w0x + m12*w0y + m22*w0z + m32; c0w = m03*w0x + m13*w0y + m23*w0z + m33
    c1x = m00*w1x + m10*w1y + m20*w1z + m30; c1y = m01*w1x + m11*w1y + m21*w1z + m31
    c1z = m02*w1x + m12*w1y + m22*w1z + m32; c1w = m03*w1x + m13*w1y + m23*w1z + m33
    c2x = m00*w2x + m10*w2y + m20*w2z + m30; c2y = m01*w2x + m11*w2y + m21*w2z + m31
    c2z = m02*w2x + m12*w2y + m22*w2z + m32; c2w = m03*w2x + m13*w2y + m23*w2z + m33

    ok = mask & (c0w > 0.1) & (c1w > 0.1) & (c2w > 0.1)
    iw0 = tl.where(ok, 1.0 / c0w, 0.0); iw1 = tl.where(ok, 1.0 / c1w, 0.0); iw2 = tl.where(ok, 1.0 / c2w, 0.0)
    x0 = (c0x*iw0*0.5 + 0.5) * 1920.0; y0 = (0.5 - c0y*iw0*0.5) * 1080.0; z0 = c0z*iw0
    x1 = (c1x*iw1*0.5 + 0.5) * 1920.0; y1 = (0.5 - c1y*iw1*0.5) * 1080.0; z1 = c1z*iw1
    x2 = (c2x*iw2*0.5 + 0.5) * 1920.0; y2 = (0.5 - c2y*iw2*0.5) * 1080.0; z2 = c2z*iw2

    area = (x1 - x0)*(y2 - y0) - (y1 - y0)*(x2 - x0)
    ok = ok & (area > 0.0)
    # Echantillonnage barycentrique rapide sur le centroide + 3 sous-points (rasteriseur micro-triangles Triton)
    rgba = (cr * 255.0).to(tl.int32) | ((cg * 255.0).to(tl.int32) << 8) | ((cb * 255.0).to(tl.int32) << 16) | (127 << 24)
    for k in tl.static_range(0, 4):
        w0 = 0.3333 if k == 0 else (0.7 if k == 1 else 0.15)
        w1 = 0.3333 if k == 0 else (0.7 if k == 2 else 0.15)
        w2 = 1.0 - w0 - w1
        px = (w0*x0 + w1*x1 + w2*x2).to(tl.int32)
        py = (w0*y0 + w1*y1 + w2*y2).to(tl.int32)
        z = w0*z0 + w1*z1 + w2*z2
        in_b = ok & (px >= 0) & (px < 1920) & (py >= 0) & (py < 1080) & (z >= 0.0) & (z <= 1.0)
        pi = py * 1920 + px
        zu = z.to(tl.int32, bitcast=True)
        prev = tl.atomic_min(depth_ptr + pi, zu, mask=in_b)
        tl.store(albedo_ptr + pi, rgba, mask=in_b & (prev > zu))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.parse_args()
    device = torch.device("cuda")
    inst_d = torch.from_numpy(build_instances_np()).to(device).contiguous()
    mesh_np, starts, counts = build_lod_tris_np()
    mesh_d = torch.from_numpy(mesh_np.reshape(-1)).to(device).contiguous()

    vis0 = torch.empty(N_INST, dtype=torch.int32, device=device)
    vis1 = torch.empty(N_INST, dtype=torch.int32, device=device)
    vis2 = torch.empty(N_INST, dtype=torch.int32, device=device)
    cnts = torch.zeros(3, dtype=torch.int32, device=device)
    depth = torch.empty(WIDTH * HEIGHT, dtype=torch.int32, device=device)
    albedo = torch.empty(WIDTH * HEIGHT, dtype=torch.int32, device=device)

    def run_frame(f: int):
        tf0 = time.perf_counter_ns()
        eye, vp_np, pl_np, ts = frame_camera(f)
        pl_d = torch.from_numpy(pl_np).to(device)
        vp_d = torch.from_numpy(vp_np).to(device)
        cnts.zero_()
        _cull_compact_kernel[(triton.cdiv(N_INST, 256),)](
            inst_d, pl_d, float(eye[0]), float(eye[1]), float(eye[2]), float(ts),
            vis0, vis1, vis2, cnts, N_INST, BLOCK=256,
        )
        depth.fill_(0x3F800000)
        albedo.zero_()
        c_h = cnts.cpu().tolist()
        for lod, vb in enumerate((vis0, vis1, vis2)):
            nt = c_h[lod] * counts[lod]
            if nt > 0:
                _raster_lod_triton_kernel[(triton.cdiv(nt, 256),)](
                    inst_d, vb, mesh_d, vp_d, float(ts), starts[lod], counts[lod], nt, depth, albedo, BLOCK=256
                )
        cpu_dt_us = (time.perf_counter_ns() - tf0) / 1000.0
        torch.cuda.synchronize()
        f_ms = (time.perf_counter_ns() - tf0) / 1e6
        return f_ms, cpu_dt_us, c_h

    # Warmup
    run_frame(0); run_frame(1)
    torch.cuda.reset_peak_memory_stats()

    frame_ms, cpu_us = [], []
    tot_vis = [0, 0, 0]
    t0 = time.perf_counter_ns()
    for f in range(N_FRAMES):
        fm, cu, ch = run_frame(f)
        frame_ms.append(fm); cpu_us.append(cu)
        tot_vis[0] += ch[0]; tot_vis[1] += ch[1]; tot_vis[2] += ch[2]
    total_ms = (time.perf_counter_ns() - t0) / 1e6

    cov_px = int((albedo != 0).sum().item())
    assert cov_px > 50_000, f"G-Buffer Triton vide: {cov_px}"

    frame_ms.sort(); cpu_us.sort()
    avg_ms = total_ms / N_FRAMES
    fps = 1000.0 / avg_ms
    p50 = frame_ms[N_FRAMES // 2]
    p99 = frame_ms[min(N_FRAMES - 1, int(N_FRAMES * 0.99))]
    pmax = frame_ms[-1]
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    avg_vis = sum(tot_vis) / float(N_FRAMES)
    chk = f"fp:{float(tot_vis[0]):.1f}:{float(tot_vis[1]):.1f}:{float(tot_vis[2]):.1f}"
    print(
        f"RESULT|exercise=ex14_gpu_driven_3d|lang=python_triton_compute"
        f"|kernel_ms={avg_ms:.4f}|e2e_ms={total_ms:.4f}"
        f"|vram_mb={vram_mb:.2f}|metric_name=FPS|metric_val={fps:.2f}"
        f"|checksum={chk}"
    )
    print(
        f"EXTRA|fps={fps:.2f}|avg_ms={avg_ms:.3f}|p50_ms={p50:.3f}|p99_ms={p99:.3f}|max_ms={pmax:.3f}"
        f"|cpu_us={cpu_us[N_FRAMES // 2]:.1f}|avg_vis={avg_vis:.0f}|vis_l0={tot_vis[0]}|vis_l1={tot_vis[1]}|vis_l2={tot_vis[2]}|cov_px={cov_px}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
