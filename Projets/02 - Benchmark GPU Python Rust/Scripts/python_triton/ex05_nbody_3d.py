#!/usr/bin/env python3
"""LAB-02 EX05 - Simulation N-Corps 3D (N = 16 387) - Python / Triton (tuilage SRAM 64x64)."""

import time

import numpy as np
import torch
import triton
import triton.language as tl

N = 16_387  # 2^14 + 3
EPS2 = 1.0e-5


@triton.jit
def nbody_triton_kernel(
    px_ptr,
    py_ptr,
    pz_ptr,
    m_ptr,
    ax_ptr,
    ay_ptr,
    az_ptr,
    n_elements,
    eps2,
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offs_i = pid * BLOCK_I + tl.arange(0, BLOCK_I)
    mask_i = offs_i < n_elements

    xi = tl.load(px_ptr + offs_i, mask=mask_i, other=0.0)
    yi = tl.load(py_ptr + offs_i, mask=mask_i, other=0.0)
    zi = tl.load(pz_ptr + offs_i, mask=mask_i, other=0.0)

    fx = tl.zeros((BLOCK_I,), dtype=tl.float32)
    fy = tl.zeros((BLOCK_I,), dtype=tl.float32)
    fz = tl.zeros((BLOCK_I,), dtype=tl.float32)

    for j0 in range(0, n_elements, BLOCK_J):
        offs_j = j0 + tl.arange(0, BLOCK_J)
        mask_j = offs_j < n_elements
        xj = tl.load(px_ptr + offs_j, mask=mask_j, other=0.0)
        yj = tl.load(py_ptr + offs_j, mask=mask_j, other=0.0)
        zj = tl.load(pz_ptr + offs_j, mask=mask_j, other=0.0)
        mj = tl.load(m_ptr + offs_j, mask=mask_j, other=0.0)

        dx = xj[None, :] - xi[:, None]
        dy = yj[None, :] - yi[:, None]
        dz = zj[None, :] - zi[:, None]
        d2 = dx * dx + dy * dy + dz * dz + eps2
        inv_d = tl.rsqrt(d2)
        s = mj[None, :] * (inv_d * inv_d * inv_d)
        fx += tl.sum(dx * s, axis=1)
        fy += tl.sum(dy * s, axis=1)
        fz += tl.sum(dz * s, axis=1)

    tl.store(ax_ptr + offs_i, fx, mask=mask_i)
    tl.store(ay_ptr + offs_i, fy, mask=mask_i)
    tl.store(az_ptr + offs_i, fz, mask=mask_i)


def build_bodies() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    i = np.arange(N, dtype=np.uint32)
    inv = np.float32(1.0 / 16_777_216.0)
    h1 = ((i * np.uint32(2654435761)) >> np.uint32(8)).astype(np.float32) * inv
    h2 = ((i * np.uint32(2246822519)) >> np.uint32(8)).astype(np.float32) * inv
    h3 = ((i * np.uint32(3266489917)) >> np.uint32(8)).astype(np.float32) * inv
    h4 = ((i * np.uint32(668265263)) >> np.uint32(8)).astype(np.float32) * inv

    px = h1 * np.float32(20.0) - np.float32(10.0)
    py = h2 * np.float32(20.0) - np.float32(10.0)
    pz = h3 * np.float32(20.0) - np.float32(10.0)
    mass = np.float32(0.1) + np.float32(0.9) * h4

    for k in range(4):
        px[k] = -5.0 if (k & 1) == 0 else 5.0
        py[k] = -5.0 if (k & 2) == 0 else 5.0
        pz[k] = 0.0
        mass[k] = 10_000.0
    for k in range(4, 20):
        px[k] = 0.5 + (k - 4) * 0.0002
        py[k] = -0.5 + ((k * 7) % 11) * 0.0002
        pz[k] = 0.25 + ((k * 3) % 5) * 0.0002
        mass[k] = 1.0

    return px.astype(np.float32), py.astype(np.float32), pz.astype(np.float32), mass.astype(np.float32)


def main() -> None:
    px_np, py_np, pz_np, m_np = build_bodies()
    px_h = torch.from_numpy(px_np)
    py_h = torch.from_numpy(py_np)
    pz_h = torch.from_numpy(pz_np)
    m_h = torch.from_numpy(m_np)

    bi, bj = 128, 16
    grid = (triton.cdiv(N, bi),)

    # Chauffe JIT Triton
    d_px, d_py, d_pz, d_m = px_h.cuda(), py_h.cuda(), pz_h.cuda(), m_h.cuda()
    d_ax = torch.empty_like(d_px)
    d_ay = torch.empty_like(d_py)
    d_az = torch.empty_like(d_pz)
    nbody_triton_kernel[grid](d_px, d_py, d_pz, d_m, d_ax, d_ay, d_az, N, EPS2, BLOCK_I=bi, BLOCK_J=bj, num_warps=4)
    torch.cuda.synchronize()
    del d_px, d_py, d_pz, d_m, d_ax, d_ay, d_az
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    t_e2e = time.perf_counter_ns()
    d_px, d_py, d_pz, d_m = px_h.cuda(), py_h.cuda(), pz_h.cuda(), m_h.cuda()
    d_ax = torch.empty_like(d_px)
    d_ay = torch.empty_like(d_py)
    d_az = torch.empty_like(d_pz)
    ev_s.record()
    nbody_triton_kernel[grid](d_px, d_py, d_pz, d_m, d_ax, d_ay, d_az, N, EPS2, BLOCK_I=bi, BLOCK_J=bj, num_warps=4)
    ev_e.record()
    ax = d_ax.cpu().numpy()
    ay = d_ay.cpu().numpy()
    az = d_az.cpu().numpy()
    e2e_ms = (time.perf_counter_ns() - t_e2e) / 1_000_000.0
    torch.cuda.synchronize()

    kernel_ms = float(ev_s.elapsed_time(ev_e))
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    l2_ax = float(np.sqrt(np.dot(ax.astype(np.float64), ax.astype(np.float64))))
    l2_ay = float(np.sqrt(np.dot(ay.astype(np.float64), ay.astype(np.float64))))
    l2_az = float(np.sqrt(np.dot(az.astype(np.float64), az.astype(np.float64))))
    flops = 20.0 * N * N
    tflops = flops / (kernel_ms * 1.0e9)

    print(
        f"RESULT|exercise=ex05_nbody_3d|lang=python_triton|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=TFLOP/s|metric_val={tflops:.4f}|"
        f"checksum=fp:{l2_ax:.4f}:{l2_ay:.4f}:{l2_az:.4f}:{float(ax[0]):.4f}:{float(ay[4]):.4f}:{float(az[N - 1]):.4f}"
    )


if __name__ == "__main__":
    main()
