#!/usr/bin/env python3
"""LAB-02 EX05 - Simulation N-Corps 3D (N = 16 387) - Python / PyTorch (decoupage par blocs VRAM)."""

import time

import numpy as np
import torch

N = 16_387  # 2^14 + 3
EPS2 = 1.0e-5
CHUNK = 512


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


def run_nbody_torch(d_px, d_py, d_pz, d_m):
    ax = torch.empty_like(d_px)
    ay = torch.empty_like(d_py)
    az = torch.empty_like(d_pz)
    px_row = d_px.unsqueeze(0)
    py_row = d_py.unsqueeze(0)
    pz_row = d_pz.unsqueeze(0)
    m_row = d_m.unsqueeze(0)
    for i0 in range(0, N, CHUNK):
        i1 = min(i0 + CHUNK, N)
        dx = px_row - d_px[i0:i1].unsqueeze(1)
        dy = py_row - d_py[i0:i1].unsqueeze(1)
        dz = pz_row - d_pz[i0:i1].unsqueeze(1)
        d2 = dx * dx + dy * dy + dz * dz + EPS2
        inv_d = torch.rsqrt(d2)
        s = m_row * (inv_d * inv_d * inv_d)
        ax[i0:i1] = (dx * s).sum(dim=1)
        ay[i0:i1] = (dy * s).sum(dim=1)
        az[i0:i1] = (dz * s).sum(dim=1)
    return ax, ay, az


def main() -> None:
    px_np, py_np, pz_np, m_np = build_bodies()
    px_h = torch.from_numpy(px_np)
    py_h = torch.from_numpy(py_np)
    pz_h = torch.from_numpy(pz_np)
    m_h = torch.from_numpy(m_np)

    # Chauffe
    d_px, d_py, d_pz, d_m = px_h.cuda(), py_h.cuda(), pz_h.cuda(), m_h.cuda()
    _ = run_nbody_torch(d_px, d_py, d_pz, d_m)
    torch.cuda.synchronize()
    del d_px, d_py, d_pz, d_m
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    t_e2e = time.perf_counter_ns()
    d_px, d_py, d_pz, d_m = px_h.cuda(), py_h.cuda(), pz_h.cuda(), m_h.cuda()
    ev_s.record()
    d_ax, d_ay, d_az = run_nbody_torch(d_px, d_py, d_pz, d_m)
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
        f"RESULT|exercise=ex05_nbody_3d|lang=python_torch|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=TFLOP/s|metric_val={tflops:.4f}|"
        f"checksum=fp:{l2_ax:.4f}:{l2_ay:.4f}:{l2_az:.4f}:{float(ax[0]):.4f}:{float(ay[4]):.4f}:{float(az[N - 1]):.4f}"
    )


if __name__ == "__main__":
    main()
