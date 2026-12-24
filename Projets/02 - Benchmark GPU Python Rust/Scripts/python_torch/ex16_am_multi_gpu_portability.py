#!/usr/bin/env python3
"""LAB-02 EX16 - Angle Mort #4 : Portabilite Multi-GPU (Pipeline HDR 3 passes) - Python / PyTorch (CUDA NVIDIA-only)."""

import time

import numpy as np
import torch
import torch.nn.functional as F

W = 4096
H = 2048
N = W * H


def build_hdr() -> np.ndarray:
    i = np.arange(N, dtype=np.uint32)
    return (((i * np.uint32(2654435761)) >> np.uint32(20)).astype(np.float32) * np.float32(4.0 / 4096.0)).reshape(1, 1, H, W)


def run_hdr_torch(img, kh, kv):
    t1 = F.conv2d(F.pad(img, (2, 2, 0, 0), mode="replicate"), kh)
    t2 = F.conv2d(F.pad(t1, (0, 0, 2, 2), mode="replicate"), kv)
    m = ((t2 * (2.51 * t2 + 0.03)) / (t2 * (2.43 * t2 + 0.59) + 0.14)).clamp_(0.0, 1.0)
    return m.pow_(0.45454545)


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    img_np = build_hdr()
    img_h = torch.from_numpy(img_np)
    w5 = torch.tensor([0.0625, 0.25, 0.375, 0.25, 0.0625], dtype=torch.float32, device="cuda")
    kh = w5.view(1, 1, 1, 5)
    kv = w5.view(1, 1, 5, 1)

    # Chauffe
    di = img_h.cuda()
    _ = run_hdr_torch(di, kh, kv)
    torch.cuda.synchronize()
    del di
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    t_e2e = time.perf_counter_ns()
    di = img_h.cuda()
    ev_s.record()
    do = run_hdr_torch(di, kh, kv)
    ev_e.record()
    out = do.view(H, W).cpu().numpy()
    e2e_ms = (time.perf_counter_ns() - t_e2e) / 1_000_000.0
    torch.cuda.synchronize()

    kernel_ms = float(ev_s.elapsed_time(ev_e))
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    flat = out.ravel().astype(np.float64)
    total = float(flat.sum())
    l2 = float(np.sqrt(np.dot(flat, flat)))
    bytes_tot = 3.0 * 2.0 * N * 4.0
    gbs = bytes_tot / (kernel_ms * 1.0e6)

    print(
        f"RESULT|exercise=ex16_am_multi_gpu_portability|lang=python_torch|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=GB/s|metric_val={gbs:.3f}|"
        f"checksum=fp:{l2:.4f}:{total:.4f}:{float(out[0, 0]):.5f}:{float(out[H // 2, W // 2]):.5f}:{float(out[H - 1, W - 1]):.5f}"
    )


if __name__ == "__main__":
    main()
