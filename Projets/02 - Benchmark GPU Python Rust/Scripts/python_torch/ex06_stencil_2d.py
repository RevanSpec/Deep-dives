#!/usr/bin/env python3
"""LAB-02 EX06 - Pochoir 2D 9-Points (2050 x 2050, 40 pas) - Python / PyTorch (cuDNN conv2d FP32 strict)."""

import time

import numpy as np
import torch
import torch.nn.functional as F

H = 2050
W = 2050
STEPS = 40


def build_grid() -> np.ndarray:
    idx = np.arange(H * W, dtype=np.uint32).reshape(H, W)
    g = ((idx * np.uint32(2654435761)) >> np.uint32(16)).astype(np.float32) * np.float32(1.0 / 65536.0)
    g[960:1090, 960:1090] += np.float32(100.0)
    g[:, 0] = np.float32(25.0)
    g[0, :] = np.float32(50.0)
    g[H - 1, :] = np.float32(0.0)
    g[:, W - 1] = np.float32(0.0)
    # Respect exact ordre des conditions Rust: r==0 -> 50, else c==0 -> 25, else r==H-1||c==W-1 -> 0
    g[0, :] = np.float32(50.0)
    g[1:, 0] = np.float32(25.0)
    g[H - 1, 1:] = np.float32(0.0)
    g[1 : H - 1, W - 1] = np.float32(0.0)
    return np.ascontiguousarray(g, dtype=np.float32)


def step_slices(src: torch.Tensor, dst: torch.Tensor) -> None:
    dst[1:-1, 1:-1] = (
        0.50 * src[1:-1, 1:-1]
        + 0.10 * (src[:-2, 1:-1] + src[2:, 1:-1] + src[1:-1, :-2] + src[1:-1, 2:])
        + 0.025 * (src[:-2, :-2] + src[:-2, 2:] + src[2:, :-2] + src[2:, 2:])
    )


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    init_np = build_grid()
    init_h = torch.from_numpy(init_np).view(1, 1, H, W)
    kernel = torch.tensor(
        [[[[0.025, 0.10, 0.025], [0.10, 0.50, 0.10], [0.025, 0.10, 0.025]]]],
        dtype=torch.float32,
        device="cuda",
    )

    # Chauffe cuDNN
    da = init_h.cuda()
    db = da.clone()
    db[:, :, 1:-1, 1:-1] = F.conv2d(da, kernel)
    torch.cuda.synchronize()
    del da, db
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    t_e2e = time.perf_counter_ns()
    da = init_h.cuda()
    db = da.clone()
    ev_s.record()
    for step in range(STEPS):
        if step % 2 == 0:
            db[:, :, 1:-1, 1:-1] = F.conv2d(da, kernel)
        else:
            da[:, :, 1:-1, 1:-1] = F.conv2d(db, kernel)
    ev_e.record()
    res = da[0, 0].cpu().numpy()
    e2e_ms = (time.perf_counter_ns() - t_e2e) / 1_000_000.0
    torch.cuda.synchronize()

    kernel_ms = float(ev_s.elapsed_time(ev_e))
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    # Sonde EXTRA : 10 pas coalesces (conv2d contigu) vs 10 pas non-contigus (tenseur transpose .t() par slices)
    ev_c0 = torch.cuda.Event(enable_timing=True)
    ev_c1 = torch.cuda.Event(enable_timing=True)
    ev_s0 = torch.cuda.Event(enable_timing=True)
    ev_s1 = torch.cuda.Event(enable_timing=True)

    ev_c0.record()
    for step in range(10):
        if step % 2 == 0:
            db[:, :, 1:-1, 1:-1] = F.conv2d(da, kernel)
        else:
            da[:, :, 1:-1, 1:-1] = F.conv2d(db, kernel)
    ev_c1.record()

    ta = da[0, 0].t()
    tb = db[0, 0].t()
    ev_s0.record()
    for step in range(10):
        if step % 2 == 0:
            step_slices(ta, tb)
        else:
            step_slices(tb, ta)
    ev_s1.record()
    torch.cuda.synchronize()
    coal_ms = float(ev_c0.elapsed_time(ev_c1))
    strided_ms = float(ev_s0.elapsed_time(ev_s1))

    flat = res.ravel().astype(np.float64)
    total = float(flat.sum())
    l2 = float(np.sqrt(np.dot(flat, flat)))
    bytes_tot = STEPS * 2.0 * (H - 2) * (W - 2) * 4.0
    gbs = bytes_tot / (kernel_ms * 1.0e6)

    print(f"EXTRA|coalesced_10_ms={coal_ms:.3f}|strided_10_ms={strided_ms:.3f}|penalty_x={strided_ms / coal_ms:.2f}")
    print(
        f"RESULT|exercise=ex06_stencil_2d|lang=python_torch|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=GB/s|metric_val={gbs:.3f}|"
        f"checksum=fp:{total:.4f}:{l2:.4f}:{float(res[1, 1]):.5f}:{float(res[1024, 1024]):.5f}:{float(res[2048, 2048]):.5f}"
    )


if __name__ == "__main__":
    main()
