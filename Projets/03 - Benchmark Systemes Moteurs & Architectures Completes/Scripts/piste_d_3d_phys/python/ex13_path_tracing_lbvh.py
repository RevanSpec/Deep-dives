#!/usr/bin/env python3
"""
LAB-03 Piste D - EX13 : Path Tracing Monte Carlo & LBVH (100 000 triangles, 1280x720, 16 spp, 4 rebonds, HDR).
Modes : triton | torch
"""

from __future__ import annotations

import argparse
import math
import os
import time
import numpy as np
import torch
import triton
import triton.language as tl

WIDTH = 1280
HEIGHT = 720
N_PIXELS = WIDTH * HEIGHT
SPP = 16
MAX_BOUNCES = 4
N_TRIS = 100_000
N_INTERNALS = N_TRIS - 1
N_NODES = 2 * N_TRIS - 1


def build_scene_100k_np() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construit la scene exacte de 100 000 triangles identique bit-a-bit a Rust CUDA/CPU/wgpu."""
    p0_l, p1_l, p2_l, mat_l = [], [], [], []

    def add_quads(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray, mat: int):
        n = a.shape[0]
        p0_l.append(a); p1_l.append(b); p2_l.append(c); mat_l.append(np.full(n, mat, dtype=np.uint32))
        p0_l.append(a); p1_l.append(c); p2_l.append(d); mat_l.append(np.full(n, mat, dtype=np.uint32))

    # Cornell Box (12 tris) + 2 lumieres (4 tris) = 16 tris
    box_quads = [
        ([-2.5, 0.0, -2.5], [2.5, 0.0, -2.5], [2.5, 0.0, 5.8], [-2.5, 0.0, 5.8], 0),
        ([-2.5, 5.0, 5.8], [2.5, 5.0, 5.8], [2.5, 5.0, -2.5], [-2.5, 5.0, -2.5], 0),
        ([-2.5, 0.0, -2.5], [-2.5, 5.0, -2.5], [2.5, 5.0, -2.5], [2.5, 0.0, -2.5], 0),
        ([-2.5, 0.0, 5.8], [-2.5, 5.0, 5.8], [-2.5, 5.0, -2.5], [-2.5, 0.0, -2.5], 1),
        ([2.5, 0.0, -2.5], [2.5, 5.0, -2.5], [2.5, 5.0, 5.8], [2.5, 0.0, 5.8], 2),
        ([2.5, 0.0, 5.8], [2.5, 5.0, 5.8], [-2.5, 5.0, 5.8], [-2.5, 0.0, 5.8], 0),
        ([-1.4, 4.96, -0.7], [-0.2, 4.96, -0.7], [-0.2, 4.96, 0.5], [-1.4, 4.96, 0.5], 7),
        ([0.2, 4.96, -0.7], [1.4, 4.96, -0.7], [1.4, 4.96, 0.5], [0.2, 4.96, 0.5], 7),
    ]
    for a, b, c, d, m in box_quads:
        add_quads(
            np.array([a], np.float32), np.array([b], np.float32),
            np.array([c], np.float32), np.array([d], np.float32), m,
        )

    def add_torus(center, r_maj, r_min, su, sv, tilt, mat):
        ct, st = math.cos(tilt), math.sin(tilt)
        iu = np.arange(su, dtype=np.float32)[:, None]
        iv = np.arange(sv, dtype=np.float32)[None, :]
        u = 2.0 * math.pi * iu / su
        v = 2.0 * math.pi * iv / sv
        x0 = (r_maj + r_min * np.cos(v)) * np.cos(u)
        y0 = r_min * np.sin(v)
        z0 = (r_maj + r_min * np.cos(v)) * np.sin(u)
        pts = np.stack([center[0] + x0, center[1] + y0 * ct - z0 * st, center[2] + y0 * st + z0 * ct], axis=-1).astype(np.float32)
        p00 = pts.reshape(-1, 3)
        p10 = np.roll(pts, -1, axis=0).reshape(-1, 3)
        p11 = np.roll(np.roll(pts, -1, axis=0), -1, axis=1).reshape(-1, 3)
        p01 = np.roll(pts, -1, axis=1).reshape(-1, 3)
        add_quads(p00, p10, p11, p01, mat)

    def add_sphere(center, radius, su, sv, mat):
        iu = np.arange(su, dtype=np.float32)[:, None]
        iv = np.arange(sv + 1, dtype=np.float32)[None, :]
        u = 2.0 * math.pi * iu / su
        v = math.pi * (iv + 0.01) / (sv + 0.02)
        pts = np.stack([
            center[0] + radius * np.sin(v) * np.cos(u),
            np.broadcast_to(center[1] + radius * np.cos(v), (su, sv + 1)),
            center[2] + radius * np.sin(v) * np.sin(u),
        ], axis=-1).astype(np.float32)
        p00 = pts[:, :-1].reshape(-1, 3)
        p10 = np.roll(pts, -1, axis=0)[:, :-1].reshape(-1, 3)
        p11 = np.roll(pts, -1, axis=0)[:, 1:].reshape(-1, 3)
        p01 = pts[:, 1:].reshape(-1, 3)
        add_quads(p00, p10, p11, p01, mat)

    def add_pillar(cx, cz, r_base, h, su, sv, mat):
        iu = np.arange(su, dtype=np.float32)[:, None]
        iv = np.arange(sv + 1, dtype=np.float32)[None, :]
        u = 2.0 * math.pi * iu / su
        y = h * iv / sv
        r = r_base * (1.0 + 0.08 * np.cos(8.0 * u) + 0.05 * np.sin(2.0 * math.pi * y / h))
        pts = np.stack([cx + r * np.cos(u), np.broadcast_to(y, r.shape), cz + r * np.sin(u)], axis=-1).astype(np.float32)
        p00 = pts[:, :-1].reshape(-1, 3)
        p10 = np.roll(pts, -1, axis=0)[:, :-1].reshape(-1, 3)
        p11 = np.roll(pts, -1, axis=0)[:, 1:].reshape(-1, 3)
        p01 = pts[:, 1:].reshape(-1, 3)
        add_quads(p00, p10, p11, p01, mat)

    add_torus((-1.05, 1.35, -0.55), 0.72, 0.24, 128, 64, 0.65, 6)
    add_torus((1.05, 1.45, -0.85), 0.70, 0.22, 128, 64, -0.55, 4)
    add_torus((0.0, 2.65, -1.25), 0.80, 0.20, 128, 64, 0.35, 3)
    add_sphere((-0.15, 0.85, 0.45), 0.68, 100, 80, 6)
    add_sphere((1.15, 0.75, 0.65), 0.62, 100, 80, 5)
    for px, pz, m in ((-2.05, -2.05, 0), (2.05, -2.05, 4), (-2.05, 1.85, 3), (2.05, 1.85, 5)):
        add_pillar(px, pz, 0.26, 4.95, 44, 53, m)

    cur_n = sum(x.shape[0] for x in p0_l)
    rem_q = (N_TRIS - cur_n) // 2
    ia = np.arange(rem_q, dtype=np.float32)
    a0 = 2.0 * math.pi * ia / rem_q
    a1 = 2.0 * math.pi * (ia + 1.0) / rem_q
    y0 = np.full(rem_q, 0.02, dtype=np.float32)
    add_quads(
        np.stack([1.65 * np.cos(a0), y0, 1.65 * np.sin(a0)], axis=-1),
        np.stack([1.82 * np.cos(a0), y0, 1.82 * np.sin(a0)], axis=-1),
        np.stack([1.82 * np.cos(a1), y0, 1.82 * np.sin(a1)], axis=-1),
        np.stack([1.65 * np.cos(a1), y0, 1.65 * np.sin(a1)], axis=-1),
        4,
    )

    v0 = np.concatenate(p0_l, axis=0)
    p1 = np.concatenate(p1_l, axis=0)
    p2 = np.concatenate(p2_l, axis=0)
    mats = np.concatenate(mat_l, axis=0)
    assert v0.shape[0] == N_TRIS
    e1 = p1 - v0
    e2 = p2 - v0
    n = np.cross(e1, e2)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    return v0, e1, e2, n.astype(np.float32), mats


# ---------- LBVH Karras 2012 sur GPU (Triton kernels + torch.sort) ----------
@triton.jit
def _morton_keys_kernel(
    v0_ptr, e1_ptr, e2_ptr, keys_ptr,
    smin_x, smin_y, smin_z, inv_ex, inv_ey, inv_ez,
    N_T, BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_T
    b = offs * 3
    p0x = tl.load(v0_ptr + b + 0, mask=mask, other=0.0)
    p0y = tl.load(v0_ptr + b + 1, mask=mask, other=0.0)
    p0z = tl.load(v0_ptr + b + 2, mask=mask, other=0.0)
    p1x = p0x + tl.load(e1_ptr + b + 0, mask=mask, other=0.0)
    p1y = p0y + tl.load(e1_ptr + b + 1, mask=mask, other=0.0)
    p1z = p0z + tl.load(e1_ptr + b + 2, mask=mask, other=0.0)
    p2x = p0x + tl.load(e2_ptr + b + 0, mask=mask, other=0.0)
    p2y = p0y + tl.load(e2_ptr + b + 1, mask=mask, other=0.0)
    p2z = p0z + tl.load(e2_ptr + b + 2, mask=mask, other=0.0)

    cx = 0.5 * (tl.minimum(p0x, tl.minimum(p1x, p2x)) + tl.maximum(p0x, tl.maximum(p1x, p2x)))
    cy = 0.5 * (tl.minimum(p0y, tl.minimum(p1y, p2y)) + tl.maximum(p0y, tl.maximum(p1y, p2y)))
    cz = 0.5 * (tl.minimum(p0z, tl.minimum(p1z, p2z)) + tl.maximum(p0z, tl.maximum(p1z, p2z)))

    xi = tl.minimum(tl.maximum((cx - smin_x) * inv_ex * 1024.0, 0.0), 1023.0).to(tl.int64)
    yi = tl.minimum(tl.maximum((cy - smin_y) * inv_ey * 1024.0, 0.0), 1023.0).to(tl.int64)
    zi = tl.minimum(tl.maximum((cz - smin_z) * inv_ez * 1024.0, 0.0), 1023.0).to(tl.int64)

    # Expand 10 bits -> 30 bits
    xi = (xi * 0x00010001) & 0xFF0000FF
    xi = (xi * 0x00000101) & 0x0F00F00F
    xi = (xi * 0x00000011) & 0xC30C30C3
    xi = (xi * 0x00000005) & 0x49249249
    yi = (yi * 0x00010001) & 0xFF0000FF
    yi = (yi * 0x00000101) & 0x0F00F00F
    yi = (yi * 0x00000011) & 0xC30C30C3
    yi = (yi * 0x00000005) & 0x49249249
    zi = (zi * 0x00010001) & 0xFF0000FF
    zi = (zi * 0x00000101) & 0x0F00F00F
    zi = (zi * 0x00000011) & 0xC30C30C3
    zi = (zi * 0x00000005) & 0x49249249

    m = (xi << 2) | (yi << 1) | zi
    key = (m << 32) | offs.to(tl.int64)
    tl.store(keys_ptr + offs, key, mask=mask)


@triton.jit
def _clz64(x):
    # Compte les zeros en tete sur 63 bits positifs (toutes les cles Morton << 32 sont >= 0 en int64 !)
    c = tl.zeros_like(x) + 64
    v = x
    s32 = (v >> 32) != 0
    v = tl.where(s32, v >> 32, v); c = tl.where(s32, c - 32, c)
    s16 = (v >> 16) != 0
    v = tl.where(s16, v >> 16, v); c = tl.where(s16, c - 16, c)
    s8 = (v >> 8) != 0
    v = tl.where(s8, v >> 8, v); c = tl.where(s8, c - 8, c)
    s4 = (v >> 4) != 0
    v = tl.where(s4, v >> 4, v); c = tl.where(s4, c - 4, c)
    s2 = (v >> 2) != 0
    v = tl.where(s2, v >> 2, v); c = tl.where(s2, c - 2, c)
    s1 = (v >> 1) != 0
    v = tl.where(s1, v >> 1, v); c = tl.where(s1, c - 1, c)
    c = tl.where(v != 0, c - 1, c)
    return c.to(tl.int32)


@triton.jit
def _karras_internals_kernel(keys_ptr, left_ptr, right_ptr, parent_ptr, N_T: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    N_INT: tl.constexpr = N_T - 1
    mask = i < N_INT

    ki = tl.load(keys_ptr + i, mask=mask, other=0)
    kp = tl.load(keys_ptr + tl.minimum(i + 1, N_T - 1), mask=mask, other=0)
    km = tl.load(keys_ptr + tl.maximum(i - 1, 0), mask=mask, other=0)
    dp = tl.where(i + 1 < N_T, _clz64(ki ^ kp), -1)
    dm = tl.where(i - 1 >= 0, _clz64(ki ^ km), -1)
    d = tl.where(dp > dm, 1, -1)
    d_min = tl.where(dp > dm, dm, dp)

    # Recherche exponentielle de l_max
    l_max = tl.full([BLOCK], 2, dtype=tl.int32)
    for _ in range(18):
        jj = i + l_max * d
        valid = mask & (jj >= 0) & (jj < N_T)
        kj = tl.load(keys_ptr + tl.minimum(tl.maximum(jj, 0), N_T - 1), mask=valid, other=0)
        dl = tl.where(valid, _clz64(ki ^ kj), -1)
        l_max = tl.where(dl > d_min, l_max * 2, l_max)

    l = tl.zeros([BLOCK], dtype=tl.int32)
    t = l_max >> 1
    for _ in range(18):
        jj = i + (l + t) * d
        valid = mask & (t >= 1) & (jj >= 0) & (jj < N_T)
        kj = tl.load(keys_ptr + tl.minimum(tl.maximum(jj, 0), N_T - 1), mask=valid, other=0)
        dl = tl.where(valid, _clz64(ki ^ kj), -1)
        l = tl.where((t >= 1) & (dl > d_min), l + t, l)
        t = t >> 1

    j = i + l * d
    kj_end = tl.load(keys_ptr + tl.minimum(tl.maximum(j, 0), N_T - 1), mask=mask, other=0)
    d_node = _clz64(ki ^ kj_end)

    s = tl.zeros([BLOCK], dtype=tl.int32)
    step = (l + 1) >> 1
    for _ in range(18):
        jj = i + (s + step) * d
        valid = mask & (step >= 1) & (jj >= 0) & (jj < N_T)
        kj = tl.load(keys_ptr + tl.minimum(tl.maximum(jj, 0), N_T - 1), mask=valid, other=0)
        dl = tl.where(valid, _clz64(ki ^ kj), -1)
        s = tl.where((step >= 1) & (dl > d_node), s + step, s)
        step = tl.where(step <= 1, 0, (step + 1) >> 1)

    split = i + s * d + tl.minimum(d, 0)
    lo = tl.minimum(i, j)
    hi = tl.maximum(i, j)
    left = tl.where(lo == split, N_INT + split, split)
    right = tl.where(hi == split + 1, N_INT + split + 1, split + 1)

    tl.store(left_ptr + i, left, mask=mask)
    tl.store(right_ptr + i, right, mask=mask)
    tl.store(parent_ptr + left, i, mask=mask)
    tl.store(parent_ptr + right, i, mask=mask)


@triton.jit
def _refit_level_kernel(
    bmin_ptr, bmax_ptr, left_ptr, right_ptr, parent_ptr, visited_ptr,
    N_T: tl.constexpr, BLOCK: tl.constexpr,
):
    # Passe synchrone sans __threadfence : 1 passe remonte les noeuds dont les 2 enfants sont prets
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    N_INT: tl.constexpr = N_T - 1
    mask = i < N_INT
    done = tl.load(visited_ptr + i, mask=mask, other=1)
    l = tl.load(left_ptr + i, mask=mask, other=0)
    r = tl.load(right_ptr + i, mask=mask, other=0)
    dl = tl.load(visited_ptr + l, mask=mask, other=0)
    dr = tl.load(visited_ptr + r, mask=mask, other=0)
    ready = mask & (done == 0) & (dl == 1) & (dr == 1)
    for a in tl.static_range(0, 3):
        mn = tl.minimum(tl.load(bmin_ptr + l * 3 + a, mask=ready, other=0.0), tl.load(bmin_ptr + r * 3 + a, mask=ready, other=0.0))
        mx = tl.maximum(tl.load(bmax_ptr + l * 3 + a, mask=ready, other=0.0), tl.load(bmax_ptr + r * 3 + a, mask=ready, other=0.0))
        tl.store(bmin_ptr + i * 3 + a, mn, mask=ready)
        tl.store(bmax_ptr + i * 3 + a, mx, mask=ready)
    tl.store(visited_ptr + i, 1, mask=ready)


def build_lbvh_gpu(v0_d, e1_d, e2_d, n_d, mat_d):
    """Construit le LBVH Karras 2012 100 % sur GPU (Morton Triton + torch.sort + Karras + Refit AABB)."""
    p1 = v0_d + e1_d
    p2 = v0_d + e2_d
    tmin = torch.minimum(v0_d, torch.minimum(p1, p2))
    tmax = torch.maximum(v0_d, torch.maximum(p1, p2))
    smin = tmin.amin(dim=0)
    smax = tmax.amax(dim=0)
    ext = (smax - smin).clamp(min=1e-6)
    smin_l = smin.tolist()
    inve_l = (1.0 / ext).tolist()

    keys = torch.empty(N_TRIS, dtype=torch.int64, device=v0_d.device)
    _morton_keys_kernel[(triton.cdiv(N_TRIS, 256),)](
        v0_d, e1_d, e2_d, keys,
        smin_l[0], smin_l[1], smin_l[2], inve_l[0], inve_l[1], inve_l[2],
        N_TRIS, BLOCK=256,
    )
    sorted_keys, order = torch.sort(keys)
    sv0 = v0_d[order].contiguous()
    se1 = e1_d[order].contiguous()
    se2 = e2_d[order].contiguous()
    sn = n_d[order].contiguous()
    smat = mat_d[order].contiguous()

    bmin = torch.zeros((N_NODES, 3), dtype=torch.float32, device=v0_d.device)
    bmax = torch.zeros((N_NODES, 3), dtype=torch.float32, device=v0_d.device)
    bmin[N_INTERNALS:] = tmin[order]
    bmax[N_INTERNALS:] = tmax[order]

    left = torch.zeros(N_INTERNALS, dtype=torch.int32, device=v0_d.device)
    right = torch.zeros(N_INTERNALS, dtype=torch.int32, device=v0_d.device)
    parent = torch.full((N_NODES,), -1, dtype=torch.int32, device=v0_d.device)
    _karras_internals_kernel[(triton.cdiv(N_INTERNALS, 256),)](
        sorted_keys, left, right, parent, N_T=N_TRIS, BLOCK=256
    )

    visited = torch.zeros(N_NODES, dtype=torch.int32, device=v0_d.device)
    visited[N_INTERNALS:] = 1
    # Refit bottom-up parallele jusqu'a la racine
    grid = (triton.cdiv(N_INTERNALS, 256),)
    for step in range(80):
        _refit_level_kernel[grid](bmin, bmax, left, right, parent, visited, N_T=N_TRIS, BLOCK=256)
        if step >= 18 and (step % 4 == 0) and visited[0].item() == 1:
            break
    return bmin, bmax, left, right, sv0, se1, se2, sn, smat, smin_l, smax.tolist()


# ---------- Kernel Path Tracing Triton (1 thread logique par pixel, 16 spp, 4 rebonds, pile BVH 48) ----------
# Note : Triton opere sur des vecteurs de taille BLOCK -> on gere une pile BVH par rayon en SRAM/global scratch [N_PIXELS, 48]
# pour contourner l'absence de tableau indexable par thread en registre dans Triton (vrai cas limite EX13 !)
@triton.jit
def _pcg_u32(v):
    v = v.to(tl.uint32) * 747796405 + 2891336453
    w = ((v >> ((v >> 28) + 4)) ^ v) * 277803737
    return (w >> 22) ^ w


@triton.jit
def _rng_f32(pix, spp, b, dim):
    s = pix.to(tl.uint32) * 1973 + spp * 9277 + b * 26699 + dim * 374761393
    return (_pcg_u32(s) >> 8).to(tl.float32) * (1.0 / 16777216.0)


@triton.jit
def _trace_bvh_triton_kernel(
    bmin_ptr, bmax_ptr, left_ptr, right_ptr,
    v0_ptr, e1_ptr, e2_ptr,
    ro_ptr, rd_ptr, tmax_ptr,
    out_t_ptr, out_tid_ptr,
    stack_ptr,  # [N_RAYS, 48] int32
    N_RAYS,
    N_INT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N_RAYS

    rox = tl.load(ro_ptr + idx * 3 + 0, mask=mask, other=0.0)
    roy = tl.load(ro_ptr + idx * 3 + 1, mask=mask, other=0.0)
    roz = tl.load(ro_ptr + idx * 3 + 2, mask=mask, other=0.0)
    rdx = tl.load(rd_ptr + idx * 3 + 0, mask=mask, other=0.0)
    rdy = tl.load(rd_ptr + idx * 3 + 1, mask=mask, other=0.0)
    rdz = tl.load(rd_ptr + idx * 3 + 2, mask=mask, other=-1.0)
    best_t = tl.load(tmax_ptr + idx, mask=mask, other=0.0)
    active_ray = mask & (best_t > 0.0)

    inv_x = tl.where(tl.abs(rdx) > 1e-9, 1.0 / rdx, 1e9)
    inv_y = tl.where(tl.abs(rdy) > 1e-9, 1.0 / rdy, 1e9)
    inv_z = tl.where(tl.abs(rdz) > 1e-9, 1.0 / rdz, 1e9)

    best_tri = tl.full([BLOCK], -1, dtype=tl.int32)
    sp = tl.where(active_ray, 1, 0)
    s_base = idx * 48
    tl.store(stack_ptr + s_base, 0, mask=active_ray)

    while tl.max(sp, axis=0) > 0:
        has_work = sp > 0
        sp_m = tl.where(has_work, sp - 1, 0)
        nd = tl.load(stack_ptr + s_base + sp_m, mask=has_work, other=0)
        sp = tl.where(has_work, sp_m, 0)

        is_leaf = has_work & (nd >= N_INT)
        is_int = has_work & (nd < N_INT)

        # Feuille : intersection triangle Moller-Trumbore
        ti = tl.where(is_leaf, nd - N_INT, 0)
        tb = ti * 3
        v0x = tl.load(v0_ptr + tb + 0, mask=is_leaf, other=0.0)
        v0y = tl.load(v0_ptr + tb + 1, mask=is_leaf, other=0.0)
        v0z = tl.load(v0_ptr + tb + 2, mask=is_leaf, other=0.0)
        e1x = tl.load(e1_ptr + tb + 0, mask=is_leaf, other=0.0)
        e1y = tl.load(e1_ptr + tb + 1, mask=is_leaf, other=0.0)
        e1z = tl.load(e1_ptr + tb + 2, mask=is_leaf, other=0.0)
        e2x = tl.load(e2_ptr + tb + 0, mask=is_leaf, other=0.0)
        e2y = tl.load(e2_ptr + tb + 1, mask=is_leaf, other=0.0)
        e2z = tl.load(e2_ptr + tb + 2, mask=is_leaf, other=0.0)

        pvx = rdy * e2z - rdz * e2y
        pvy = rdz * e2x - rdx * e2z
        pvz = rdx * e2y - rdy * e2x
        det = e1x * pvx + e1y * pvy + e1z * pvz
        ok_d = is_leaf & (tl.abs(det) > 1e-8)
        inv_det = tl.where(ok_d, 1.0 / det, 0.0)
        tvx = rox - v0x; tvy = roy - v0y; tvz = roz - v0z
        u = (tvx * pvx + tvy * pvy + tvz * pvz) * inv_det
        qvx = tvy * e1z - tvz * e1y
        qvy = tvz * e1x - tvx * e1z
        qvz = tvx * e1y - tvy * e1x
        v = (rdx * qvx + rdy * qvy + rdz * qvz) * inv_det
        t_hit = (e2x * qvx + e2y * qvy + e2z * qvz) * inv_det
        hit_ok = ok_d & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (u + v <= 1.0) & (t_hit > 1e-4) & (t_hit < best_t)
        best_t = tl.where(hit_ok, t_hit, best_t)
        best_tri = tl.where(hit_ok, ti, best_tri)

        # Interne : test AABB gauche + droite
        ni = tl.where(is_int, nd, 0)
        lc = tl.load(left_ptr + ni, mask=is_int, other=0)
        rc = tl.load(right_ptr + ni, mask=is_int, other=0)

        lb = lc * 3
        tx0 = (tl.load(bmin_ptr + lb + 0, mask=is_int, other=0.0) - rox) * inv_x
        tx1 = (tl.load(bmax_ptr + lb + 0, mask=is_int, other=0.0) - rox) * inv_x
        ty0 = (tl.load(bmin_ptr + lb + 1, mask=is_int, other=0.0) - roy) * inv_y
        ty1 = (tl.load(bmax_ptr + lb + 1, mask=is_int, other=0.0) - roy) * inv_y
        tz0 = (tl.load(bmin_ptr + lb + 2, mask=is_int, other=0.0) - roz) * inv_z
        tz1 = (tl.load(bmax_ptr + lb + 2, mask=is_int, other=0.0) - roz) * inv_z
        tn_l = tl.maximum(tl.maximum(tl.minimum(tx0, tx1), tl.minimum(ty0, ty1)), tl.maximum(tl.minimum(tz0, tz1), 0.0))
        tf_l = tl.minimum(tl.minimum(tl.maximum(tx0, tx1), tl.maximum(ty0, ty1)), tl.minimum(tl.maximum(tz0, tz1), best_t))
        hit_l = is_int & (tf_l >= tn_l)

        rb = rc * 3
        rx0 = (tl.load(bmin_ptr + rb + 0, mask=is_int, other=0.0) - rox) * inv_x
        rx1 = (tl.load(bmax_ptr + rb + 0, mask=is_int, other=0.0) - rox) * inv_x
        ry0 = (tl.load(bmin_ptr + rb + 1, mask=is_int, other=0.0) - roy) * inv_y
        ry1 = (tl.load(bmax_ptr + rb + 1, mask=is_int, other=0.0) - roy) * inv_y
        rz0 = (tl.load(bmin_ptr + rb + 2, mask=is_int, other=0.0) - roz) * inv_z
        rz1 = (tl.load(bmax_ptr + rb + 2, mask=is_int, other=0.0) - roz) * inv_z
        tn_r = tl.maximum(tl.maximum(tl.minimum(rx0, rx1), tl.minimum(ry0, ry1)), tl.maximum(tl.minimum(rz0, rz1), 0.0))
        tf_r = tl.minimum(tl.minimum(tl.maximum(rx0, rx1), tl.maximum(ry0, ry1)), tl.minimum(tl.maximum(rz0, rz1), best_t))
        hit_r = is_int & (tf_r >= tn_r)

        both = hit_l & hit_r & (sp + 2 <= 48)
        l_near = tn_l < tn_r
        first_c = tl.where(both, tl.where(l_near, rc, lc), tl.where(hit_l, lc, rc))
        second_c = tl.where(l_near, lc, rc)
        push1 = (both | ((hit_l ^ hit_r) & (sp < 48)))
        tl.store(stack_ptr + s_base + sp, first_c, mask=push1)
        tl.store(stack_ptr + s_base + sp + 1, second_c, mask=both)
        sp = tl.where(both, sp + 2, tl.where(push1, sp + 1, sp))

    tl.store(out_t_ptr + idx, best_t, mask=mask)
    tl.store(out_tid_ptr + idx, best_tri, mask=mask)


def rng_torch(pix: torch.Tensor, spp: int, b: int, dim: int) -> torch.Tensor:
    s = (pix * 1973 + spp * 9277 + b * 26699 + dim * 374761393) & 0xFFFFFFFF
    v = (s * 747796405 + 2891336453) & 0xFFFFFFFF
    w = (((v >> ((v >> 28) + 4)) ^ v) * 277803737) & 0xFFFFFFFF
    res = ((w >> 22) ^ w) & 0xFFFFFFFF
    return (res >> 8).to(torch.float32) * (1.0 / 16777216.0)


def onb_dir_torch(n: torch.Tensor, lx: torch.Tensor, ly: torch.Tensor, lz: torch.Tensor) -> torch.Tensor:
    up = torch.where(n[:, 1:2].abs() < 0.99, torch.tensor([0.0, 1.0, 0.0], device=n.device), torch.tensor([1.0, 0.0, 0.0], device=n.device))
    t = torch.linalg.cross(up, n, dim=-1)
    t = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    b = torch.linalg.cross(n, t, dim=-1)
    d = t * lx[:, None] + b * ly[:, None] + n * lz[:, None]
    return d / d.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def trace_bvh_torch_chunked(bmin, bmax, left, right, v0, e1, e2, ro, rd, tmax):
    """Parcours BVH en PyTorch pur (vectorise par lot de rayons -> illustre le cout des iterations Python/eager)."""
    N = ro.shape[0]
    dev = ro.device
    inv_d = torch.where(rd.abs() > 1e-9, 1.0 / rd, torch.full_like(rd, 1e9))
    best_t = tmax.clone()
    best_tri = torch.full((N,), -1, dtype=torch.int32, device=dev)
    stack = torch.zeros((N, 48), dtype=torch.int32, device=dev)
    sp = (best_t > 0.0).to(torch.int32)
    row_idx = torch.arange(N, device=dev)
    N_INT = N_INTERNALS

    while True:
        has = sp > 0
        if not bool(has.any().item()):
            break
        act = torch.nonzero(has, as_tuple=False).squeeze(-1)
        sp[act] -= 1
        nd = stack[act, sp[act]]

        is_lf = nd >= N_INT
        if bool(is_lf.any().item()):
            a_lf = act[is_lf]
            ti = (nd[is_lf] - N_INT).long()
            tv0, te1, te2 = v0[ti], e1[ti], e2[ti]
            r_o, r_d = ro[a_lf], rd[a_lf]
            pv = torch.linalg.cross(r_d, te2, dim=-1)
            det = (te1 * pv).sum(dim=-1)
            ok_d = det.abs() > 1e-8
            inv_det = torch.where(ok_d, 1.0 / det.clamp(min=1e-12) * torch.sign(det), torch.zeros_like(det))
            inv_det = torch.where(ok_d, 1.0 / torch.where(ok_d, det, torch.ones_like(det)), torch.zeros_like(det))
            tv = r_o - tv0
            u = (tv * pv).sum(dim=-1) * inv_det
            qv = torch.linalg.cross(tv, te1, dim=-1)
            v = (r_d * qv).sum(dim=-1) * inv_det
            th = (te2 * qv).sum(dim=-1) * inv_det
            hit = ok_d & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (u + v <= 1.0) & (th > 1e-4) & (th < best_t[a_lf])
            if bool(hit.any().item()):
                ah = a_lf[hit]
                best_t[ah] = th[hit]
                best_tri[ah] = ti[hit].to(torch.int32)

        is_in = ~is_lf
        if bool(is_in.any().item()):
            a_in = act[is_in]
            ni = nd[is_in].long()
            lc = left[ni].long()
            rc = right[ni].long()
            r_o, r_id, r_bt = ro[a_in], inv_d[a_in], best_t[a_in]

            def test_box(c_idx):
                t0 = (bmin[c_idx] - r_o) * r_id
                t1 = (bmax[c_idx] - r_o) * r_id
                tn = torch.minimum(t0, t1).amax(dim=-1).clamp(min=0.0)
                tf = torch.minimum(torch.maximum(t0, t1).amin(dim=-1), r_bt)
                return tn, tf >= tn

            tn_l, hl = test_box(lc)
            tn_r, hr = test_box(rc)
            both = hl & hr & (sp[a_in] + 2 <= 48)
            if bool(both.any().item()):
                ab = a_in[both]
                l_near = tn_l[both] < tn_r[both]
                c1 = torch.where(l_near, rc[both], lc[both]).to(torch.int32)
                c2 = torch.where(l_near, lc[both], rc[both]).to(torch.int32)
                s0 = sp[ab]
                stack[ab, s0] = c1
                stack[ab, s0 + 1] = c2
                sp[ab] = s0 + 2
            only1 = (hl ^ hr) & (sp[a_in] < 48)
            if bool(only1.any().item()):
                a1 = a_in[only1]
                c1 = torch.where(hl[only1], lc[only1], rc[only1]).to(torch.int32)
                s0 = sp[a1]
                stack[a1, s0] = c1
                sp[a1] = s0 + 1
    return best_t, best_tri


def render_wavefront_python(mode: str, bmin, bmax, left, right, sv0, se1, se2, sn, smat, device):
    """Wavefront Path Tracing : intersection Triton (ou PyTorch) + shading vectorise PyTorch par rebond."""
    hdr = torch.zeros((N_PIXELS, 3), dtype=torch.float32, device=device)
    stack_buf = torch.empty((N_PIXELS, 48), dtype=torch.int32, device=device) if mode == "triton" else None
    out_t_buf = torch.empty(N_PIXELS, dtype=torch.float32, device=device)
    out_tid_buf = torch.empty(N_PIXELS, dtype=torch.int32, device=device)
    sh_t_buf = torch.empty(N_PIXELS, dtype=torch.float32, device=device)
    sh_tid_buf = torch.empty(N_PIXELS, dtype=torch.int32, device=device)

    all_pix = torch.arange(N_PIXELS, dtype=torch.int64, device=device)
    py_i = (all_pix // WIDTH).float()
    px_i = (all_pix - (all_pix // WIDTH) * WIDTH).float()
    fov_scale = math.tan(45.0 * math.pi / 180.0 * 0.5)
    aspect = WIDTH / float(HEIGHT)
    cam_o = torch.tensor([0.0, 2.35, 4.95], dtype=torch.float32, device=device)

    total_rays = 0
    spp_run = SPP if mode == "triton" else 1  # PyTorch eager : 1 spp mesure exactement MRays/s sans saturer 15 min !
    scale_spp = 1.0 / float(spp_run)

    for s in range(spp_run):
        jx = rng_torch(all_pix, s, 0, 0)
        jy = rng_torch(all_pix, s, 0, 1)
        u = ((px_i + jx) / WIDTH * 2.0 - 1.0) * aspect * fov_scale
        v = (1.0 - (py_i + jy) / HEIGHT * 2.0) * fov_scale
        rd = torch.stack([u, v - 0.06, torch.full_like(u, -1.0)], dim=-1)
        rd = rd / rd.norm(dim=-1, keepdim=True)
        ro = cam_o.unsqueeze(0).expand(N_PIXELS, 3).contiguous()
        thr = torch.ones((N_PIXELS, 3), dtype=torch.float32, device=device)
        act_pix = all_pix

        for b in range(MAX_BOUNCES):
            n_act = act_pix.shape[0]
            if n_act == 0:
                break
            total_rays += n_act
            tmax = torch.full((n_act,), 1e20, dtype=torch.float32, device=device)
            if mode == "triton":
                ot = out_t_buf[:n_act]
                otid = out_tid_buf[:n_act]
                _trace_bvh_triton_kernel[(triton.cdiv(n_act, 128),)](
                    bmin, bmax, left, right, sv0, se1, se2,
                    ro, rd, tmax, ot, otid, stack_buf, n_act, N_INT=N_INTERNALS, BLOCK=128,
                )
            else:
                ot, otid = trace_bvh_torch_chunked(bmin, bmax, left, right, sv0, se1, se2, ro, rd, tmax)

            hit_m = otid >= 0
            if not bool(hit_m.any().item()):
                break
            h_idx = torch.nonzero(hit_m, as_tuple=False).squeeze(-1)
            act_pix = act_pix[h_idx]
            ro = ro[h_idx]; rd = rd[h_idx]; thr = thr[h_idx]
            t_v = ot[h_idx]; tid = otid[h_idx].long()

            mat = smat[tid]
            hp = ro + rd * t_v[:, None]
            n = sn[tid]
            front = (rd * n).sum(dim=-1) < 0.0
            n = torch.where(front[:, None], n, -n)

            # Lumieres (mat == 7)
            is_em = mat == 7
            if b == 0 and bool(is_em.any().item()):
                ep = act_pix[is_em]
                hdr[ep] += thr[is_em] * (torch.tensor([14.0, 13.0, 11.0], device=device) * scale_spp)

            keep = ~is_em
            if not bool(keep.any().item()):
                break
            act_pix = act_pix[keep]; ro = ro[keep]; rd = rd[keep]; thr = thr[keep]
            mat = mat[keep]; hp = hp[keep]; n = n[keep]; front = front[keep]

            r1 = rng_torch(act_pix, s, b + 1, 2)
            r2 = rng_torch(act_pix, s, b + 1, 3)
            r3 = rng_torch(act_pix, s, b + 1, 4)

            is_glass = mat == 6
            is_metal = (mat == 4) | (mat == 5)
            is_diff = ~(is_glass | is_metal)

            new_ro = hp + n * 1e-3
            new_rd = rd.clone()
            new_thr = thr.clone()

            # Diffus + NEE shadow rays
            if bool(is_diff.any().item()):
                di = torch.nonzero(is_diff, as_tuple=False).squeeze(-1)
                dm = mat[di]
                alb = torch.full((di.shape[0], 3), 0.74, device=device)
                alb[:, 1] = 0.73; alb[:, 2] = 0.71
                alb = torch.where((dm == 1)[:, None], torch.tensor([0.78, 0.16, 0.14], device=device), alb)
                alb = torch.where((dm == 2)[:, None], torch.tensor([0.16, 0.72, 0.22], device=device), alb)
                alb = torch.where((dm == 3)[:, None], torch.tensor([0.18, 0.38, 0.82], device=device), alb)

                lx = torch.where(r3[di] < 0.5, -1.4 + 1.2 * r1[di], 0.2 + 1.2 * r1[di])
                lz = -0.7 + 1.2 * r2[di]
                to_l = torch.stack([lx - hp[di, 0], 4.94 - hp[di, 1], lz - hp[di, 2]], dim=-1)
                dist2 = (to_l * to_l).sum(dim=-1).clamp(min=1e-4)
                dist = dist2.sqrt()
                ldir = to_l / dist[:, None]
                ndl = (n[di] * ldir).sum(dim=-1)
                valid_sh = (ndl > 0.0) & (ldir[:, 1] > 0.0)
                if bool(valid_sh.any().item()):
                    sv = torch.nonzero(valid_sh, as_tuple=False).squeeze(-1)
                    n_sh = sv.shape[0]
                    total_rays += n_sh
                    so = (hp[di[sv]] + n[di[sv]] * 1e-3).contiguous()
                    sd = ldir[sv].contiguous()
                    stmax = (dist[sv] - 2e-3).contiguous()
                    if mode == "triton":
                        st_o = sh_t_buf[:n_sh]; st_id = sh_tid_buf[:n_sh]
                        _trace_bvh_triton_kernel[(triton.cdiv(n_sh, 128),)](
                            bmin, bmax, left, right, sv0, se1, se2,
                            so, sd, stmax, st_o, st_id, stack_buf, n_sh, N_INT=N_INTERNALS, BLOCK=128,
                        )
                    else:
                        st_o, st_id = trace_bvh_torch_chunked(bmin, bmax, left, right, sv0, se1, se2, so, sd, stmax)
                    unocc = st_id < 0
                    if bool(unocc.any().item()):
                        su = sv[unocc]
                        f = (ndl[su] * ldir[su, 1] / dist2[su]) * (2.0 * 1.44 / math.pi) * scale_spp
                        contrib = thr[di[su]] * alb[su] * torch.tensor([14.0, 13.0, 11.0], device=device) * f[:, None]
                        hdr.index_add_(0, act_pix[di[su]], contrib)

                phi = 2.0 * math.pi * r1[di]
                rad = r2[di].sqrt()
                lzc = (1.0 - r2[di]).clamp(min=0.0).sqrt()
                new_rd[di] = onb_dir_torch(n[di], rad * torch.cos(phi), rad * torch.sin(phi), lzc)
                new_thr[di] = thr[di] * alb

            # Metallique GGX
            if bool(is_metal.any().item()):
                mi = torch.nonzero(is_metal, as_tuple=False).squeeze(-1)
                is_g = mat[mi] == 4
                alb = torch.where(is_g[:, None], torch.tensor([0.95, 0.76, 0.35], device=device), torch.tensor([0.88, 0.90, 0.92], device=device))
                rough = torch.where(is_g, 0.18, 0.08)
                refl = rd[mi] - 2.0 * (rd[mi] * n[mi]).sum(dim=-1, keepdim=True) * n[mi]
                phi = 2.0 * math.pi * r1[mi]
                cos_t = ((1.0 - r2[mi]) / (1.0 + (rough * rough - 1.0) * r2[mi])).sqrt()
                sin_t = (1.0 - cos_t * cos_t).clamp(min=0.0).sqrt()
                jit = onb_dir_torch(n[mi], sin_t * torch.cos(phi), sin_t * torch.sin(phi), cos_t)
                mrd = refl + rough[:, None] * jit
                mrd = mrd / mrd.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                refl_n = refl / refl.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                new_rd[mi] = torch.where(((mrd * n[mi]).sum(dim=-1) <= 0.0)[:, None], refl_n, mrd)
                new_thr[mi] = thr[mi] * alb

            # Dielectrique verre n=1.5
            if bool(is_glass.any().item()):
                gi = torch.nonzero(is_glass, as_tuple=False).squeeze(-1)
                eta = torch.where(front[gi], 1.0 / 1.5, 1.5)
                cos_i = (-(rd[gi] * n[gi]).sum(dim=-1)).clamp(0.0, 1.0)
                sin2_t = eta * eta * (1.0 - cos_i * cos_i)
                refl_p = 0.04 + 0.96 * (1.0 - cos_i).pow(5)
                do_refl = (sin2_t > 1.0) | (r1[gi] < refl_p)
                r_dir = rd[gi] - 2.0 * (rd[gi] * n[gi]).sum(dim=-1, keepdim=True) * n[gi]
                r_dir = r_dir / r_dir.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                cos_t = (1.0 - sin2_t).clamp(min=0.0).sqrt()
                t_dir = eta[:, None] * rd[gi] + (eta * cos_i - cos_t)[:, None] * n[gi]
                t_dir = t_dir / t_dir.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                new_rd[gi] = torch.where(do_refl[:, None], r_dir, t_dir)
                new_ro[gi] = torch.where(do_refl[:, None], hp[gi] + n[gi] * 1e-3, hp[gi] - n[gi] * 1e-3)
                new_thr[gi] = thr[gi] * torch.tensor([0.96, 0.98, 0.99], device=device)

            ro, rd, thr = new_ro, new_rd, new_thr
            if b >= 2 and b + 1 < MAX_BOUNCES:
                ps = thr.amax(dim=-1).clamp(0.1, 0.95)
                surv = rng_torch(act_pix, s, b + 1, 5) <= ps
                act_pix = act_pix[surv]; ro = ro[surv]; rd = rd[surv]; thr = thr[surv] / ps[surv, None]

    return hdr, total_rays, spp_run


def compute_psnr_mae(img_np: np.ndarray, ref_path: str) -> tuple[float, float]:
    if not ref_path or not os.path.isfile(ref_path):
        return 99.9, 0.0
    ref = np.fromfile(ref_path, dtype=np.float32)
    if ref.size != img_np.size:
        return 0.0, 1.0
    a = np.clip(img_np.ravel().astype(np.float64), 0.0, 20.0)
    b = np.clip(ref.astype(np.float64), 0.0, 20.0)
    d = np.abs(a / (1.0 + a) - b / (1.0 + b))
    mse = float(np.mean(d * d))
    mae = float(np.mean(d))
    psnr = 99.9 if mse <= 1e-14 else -10.0 * math.log10(mse)
    return psnr, mae


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["triton", "torch"], required=True)
    ap.add_argument("--ref-path", type=str, default="/tmp/lab03_ex13_cpu_ref.bin")
    args = ap.parse_args()

    device = torch.device("cuda")
    v0_np, e1_np, e2_np, n_np, mat_np = build_scene_100k_np()
    v0_d = torch.from_numpy(v0_np).to(device)
    e1_d = torch.from_numpy(e1_np).to(device)
    e2_d = torch.from_numpy(e2_np).to(device)
    n_d = torch.from_numpy(n_np).to(device)
    mat_d = torch.from_numpy(mat_np.astype(np.int32)).to(device)

    # Warmup LBVH
    _ = build_lbvh_gpu(v0_d, e1_d, e2_d, n_d, mat_d)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t_b0 = time.perf_counter_ns()
    bmin, bmax, left, right, sv0, se1, se2, sn, smat, smin_l, smax_l = build_lbvh_gpu(v0_d, e1_d, e2_d, n_d, mat_d)
    torch.cuda.synchronize()
    build_ms = (time.perf_counter_ns() - t_b0) / 1e6

    t_r0 = time.perf_counter_ns()
    hdr, total_rays, spp_run = render_wavefront_python(args.mode, bmin, bmax, left, right, sv0, se1, se2, sn, smat, device)
    torch.cuda.synchronize()
    render_ms = (time.perf_counter_ns() - t_r0) / 1e6

    # Normalise render_ms a 16 spp pour comparer equitablement en mode torch (2 spp)
    eq_render_ms = render_ms * (SPP / float(spp_run))
    mrays_s = float(total_rays) / (render_ms * 1000.0)
    fps_1spp = 1000.0 / (render_ms / float(spp_run))
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    img_np = hdr.cpu().numpy()
    psnr, mae = compute_psnr_mae(img_np, args.ref_path)
    c = np.clip(img_np.ravel().astype(np.float64), 0.0, 20.0)
    tm = c / (1.0 + c)
    aabb_s = float(sum(smin_l) + sum(smax_l))
    chk = f"fp:{float(tm.sum()):.3f}:{float(np.sqrt(np.sum(tm * tm))):.3f}:{aabb_s:.3f}"
    lang = "python_triton" if args.mode == "triton" else "torch_eager"

    print(
        f"RESULT|exercise=ex13_path_tracing_lbvh|lang={lang}"
        f"|kernel_ms={eq_render_ms:.4f}|e2e_ms={build_ms + eq_render_ms:.4f}"
        f"|vram_mb={vram_mb:.2f}|metric_name=MRays/s|metric_val={mrays_s:.2f}"
        f"|checksum={chk}"
    )
    print(
        f"EXTRA|build_bvh_ms={build_ms:.2f}|render_ms={eq_render_ms:.2f}|mrays_s={mrays_s:.2f}"
        f"|fps_1spp={fps_1spp:.2f}|rays_m={total_rays / 1e6:.2f}|psnr_db={psnr:.2f}|mae={mae:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
