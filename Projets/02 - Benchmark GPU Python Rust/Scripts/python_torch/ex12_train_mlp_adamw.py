#!/usr/bin/env python3
"""LAB-02 EX12 - Entrainement Complet MLP + AdamW (8 pas) - Python / PyTorch (Autograd + cuBLAS + fused AdamW)."""

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BATCH = 512
IN = 1024
HID = 2048
OUT = 512
STEPS = 8

LR = 1.0e-3
BETA1 = 0.9
BETA2 = 0.999
EPS = 1.0e-8
WD = 0.01


def build_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ix = np.arange(BATCH * IN, dtype=np.uint32)
    x = (((ix * np.uint32(2654435761)) >> np.uint32(24)).astype(np.int32) - 128).astype(np.float32) * np.float32(0.01)
    r = np.arange(BATCH, dtype=np.uint32)
    targets = ((r * np.uint32(17) + np.uint32(5)) % np.uint32(OUT)).astype(np.int64)
    iw1 = np.arange(IN * HID, dtype=np.uint32)
    w1 = (((iw1 * np.uint32(2246822519)) >> np.uint32(24)).astype(np.int32) - 128).astype(np.float32) * np.float32(0.0005)
    iw2 = np.arange(HID * OUT, dtype=np.uint32)
    w2 = (((iw2 * np.uint32(3266489917)) >> np.uint32(24)).astype(np.int32) - 128).astype(np.float32) * np.float32(0.0005)
    return x.reshape(BATCH, IN), targets, w1.reshape(IN, HID), w2.reshape(HID, OUT)


def make_model(w1_t: torch.Tensor, w2_t: torch.Tensor) -> tuple[nn.Module, torch.optim.Optimizer]:
    l1 = nn.Linear(IN, HID, device="cuda")
    l2 = nn.Linear(HID, OUT, device="cuda")
    with torch.no_grad():
        l1.weight.copy_(w1_t)
        l1.bias.zero_()
        l2.weight.copy_(w2_t)
        l2.bias.zero_()
    model = nn.Sequential(l1, nn.ReLU(), l2)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(BETA1, BETA2), eps=EPS, weight_decay=WD, fused=True)
    return model, opt


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    x_np, tgt_np, w1_np, w2_np = build_data()
    xh = torch.from_numpy(x_np)
    th = torch.from_numpy(tgt_np)
    w1_th = torch.from_numpy(np.ascontiguousarray(w1_np.T))
    w2_th = torch.from_numpy(np.ascontiguousarray(w2_np.T))

    # Chauffe Autograd + cuBLAS + fused AdamW
    dx, dt = xh.cuda(), th.cuda()
    m_w, o_w = make_model(w1_th.cuda(), w2_th.cuda())
    o_w.zero_grad(set_to_none=True)
    loss_w = F.cross_entropy(m_w(dx), dt)
    loss_w.backward()
    o_w.step()
    torch.cuda.synchronize()
    del dx, dt, m_w, o_w, loss_w
    torch.cuda.reset_peak_memory_stats()

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)

    t_e2e = time.perf_counter_ns()
    dx, dt = xh.cuda(), th.cuda()
    model, opt = make_model(w1_th.cuda(), w2_th.cuda())

    ev_s.record()
    loss_start_t = None
    loss_end_t = None
    for step in range(STEPS):
        opt.zero_grad(set_to_none=True)
        logits = model(dx)
        loss = F.cross_entropy(logits, dt)
        if step == 0:
            loss_start_t = loss.detach()
        if step == STEPS - 1:
            loss_end_t = loss.detach()
        loss.backward()
        opt.step()
    ev_e.record()

    loss_start = float(loss_start_t.cpu().item())
    loss_end = float(loss_end_t.cpu().item())
    w1_out = model[0].weight.detach().cpu().numpy()
    w2_out = model[2].weight.detach().cpu().numpy()
    b2_out = model[2].bias.detach().cpu().numpy()
    e2e_ms = (time.perf_counter_ns() - t_e2e) / 1_000_000.0
    torch.cuda.synchronize()

    kernel_ms = float(ev_s.elapsed_time(ev_e))
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    l2_w1 = float(np.sqrt(np.dot(w1_out.ravel().astype(np.float64), w1_out.ravel().astype(np.float64))))
    l2_w2 = float(np.sqrt(np.dot(w2_out.ravel().astype(np.float64), w2_out.ravel().astype(np.float64))))
    flops = STEPS * 6.0 * BATCH * (IN * HID + HID * OUT)
    tflops = flops / (kernel_ms * 1.0e9)

    print(f"EXTRA|loss_start={loss_start:.5f}|loss_end={loss_end:.5f}")
    print(
        f"RESULT|exercise=ex12_train_mlp_adamw|lang=python_torch|kernel_ms={kernel_ms:.6f}|e2e_ms={e2e_ms:.6f}|"
        f"vram_mb={vram_mb:.2f}|metric_name=TFLOP/s|metric_val={tflops:.4f}|"
        f"checksum=fp:{loss_start:.5f}:{loss_end:.5f}:{l2_w1:.4f}:{l2_w2:.4f}:{float(b2_out[0]):.6f}"
    )


if __name__ == "__main__":
    main()
