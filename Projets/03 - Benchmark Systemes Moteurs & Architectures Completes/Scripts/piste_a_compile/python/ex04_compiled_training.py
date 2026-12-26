#!/usr/bin/env python3
"""
LAB-03 Piste A — EX04 : Entrainement Compile Complet & Activation Checkpointing sous 6 GiB VRAM.
Modes : eager | compile | eager_ckpt | compile_ckpt

Architecture : 8 blocs residuels (RMSNorm -> Linear up -> SiLU -> Linear down + 0.25*Res)
Dimensions : M = 6144 (B=256 x S=24), D = 1024, D_ff = 2048, L = 8 couches, 50 steps AdamW (FP32 exact).
"""

from __future__ import annotations

import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

M = 6144
D = 1024
D_FF = 2048
LAYERS = 8
STEPS = 50
EPS = 1e-6
RES_SCALE = 0.25

LR = 1e-3
BETA1 = 0.9
BETA2 = 0.999
ADAM_EPS = 1e-8
WD = 0.01


def gen_vec_np(n: int, mul: int, seed_off: int, scale: float) -> np.ndarray:
    idx = np.arange(n, dtype=np.uint32) + np.uint32(seed_off)
    return (((idx * np.uint32(mul)) >> np.uint32(24)).astype(np.int32) - 128).astype(np.float32) * np.float32(scale)


class ResMLPBlock(nn.Module):
    def __init__(self, layer_idx: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(D, dtype=torch.float32))
        w_up = gen_vec_np(D * D_FF, 2246822519, layer_idx * 4099 + 11, 0.0004).reshape(D, D_FF)
        w_down = gen_vec_np(D_FF * D, 3266489917, layer_idx * 4099 + 29, 0.0004).reshape(D_FF, D)
        self.w_up = nn.Parameter(torch.from_numpy(w_up))
        self.w_down = nn.Parameter(torch.from_numpy(w_down))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS)
        x_norm = x * inv_rms * self.gamma
        u = x_norm @ self.w_up
        a = F.silu(u)
        y = a @ self.w_down
        return x + RES_SCALE * y


class DeepResMLP(nn.Module):
    def __init__(self, use_ckpt: bool):
        super().__init__()
        self.use_ckpt = use_ckpt
        self.blocks = nn.ModuleList([ResMLPBlock(i) for i in range(LAYERS)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            if self.use_ckpt:
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return x


def make_train_step(model: nn.Module, opt: torch.optim.Optimizer):
    def step_fn(x: torch.Tensor, y_tgt: torch.Tensor) -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        out = model(x)
        loss = 0.5 * (out - y_tgt).pow(2).mean()
        loss.backward()
        opt.step()
        return loss.detach()

    return step_fn


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=["eager", "compile", "eager_ckpt", "compile_ckpt"],
        default="eager",
    )
    ap.add_argument("--steps", type=int, default=STEPS)
    args = ap.parse_args()

    # Desactive TF32 pour parite IEEE-754 FP32 stricte avec cuBLAS SGEMM
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = torch.device("cuda")
    use_ckpt = args.mode.endswith("_ckpt")
    use_compile = args.mode.startswith("compile")

    x_np = gen_vec_np(M * D, 2654435761, 3, 0.01).reshape(M, D)
    y_np = gen_vec_np(M * D, 668265263, 7, 0.01).reshape(M, D)
    x_d = torch.from_numpy(x_np).to(device)
    y_d = torch.from_numpy(y_np).to(device)

    model = DeepResMLP(use_ckpt=use_ckpt).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(BETA1, BETA2), eps=ADAM_EPS, weight_decay=WD)
    step_fn = make_train_step(model, opt)
    if use_compile:
        torch._dynamo.reset()
        step_fn = torch.compile(step_fn, mode="default")

    # 1. Mesure Time-to-First-Step (TTFS = compilation + 1er pas) sur copie fraiche
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()
    t_ttfs = time.perf_counter()
    loss_1 = float(step_fn(x_d, y_d).item())
    torch.cuda.synchronize()
    ttfs_s = time.perf_counter() - t_ttfs

    # 2. Pas 2..STEPS mesures proprement par CUDA Events
    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    loss_mid = loss_1
    loss_end = loss_1
    ev_s.record()
    for s in range(2, args.steps + 1):
        loss_t = step_fn(x_d, y_d)
        if s == args.steps // 2:
            loss_mid = float(loss_t.item())
        if s == args.steps:
            loss_end = float(loss_t.item())
    ev_e.record()
    torch.cuda.synchronize()

    warm_steps = max(1, args.steps - 1)
    warm_total_ms = ev_s.elapsed_time(ev_e)
    step_ms = warm_total_ms / float(warm_steps)
    vram_peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    # Norme L2 des poids finaux (validation convergence)
    w_sq = 0.0
    for p in model.parameters():
        pf = p.detach().float().cpu().numpy().astype(np.float64)
        w_sq += float(np.sum(pf * pf))
    w_l2 = float(np.sqrt(w_sq))

    # FLOPs par pas (forward + backward = 6 * L * 2 * M * D * D_FF ; +2*L*M*D*D_FF si checkpointing)
    flops_per_step = 6.0 * LAYERS * 2.0 * M * D * D_FF
    tflops = flops_per_step / (step_ms * 1e9)

    lang_map = {
        "eager": "torch_eager",
        "compile": "torch_compile",
        "eager_ckpt": "torch_eager_ckpt",
        "compile_ckpt": "torch_compile_ckpt",
    }
    print(
        f"EXTRA|ttfs_s={ttfs_s:.4f}|step_ms={step_ms:.4f}|loss_1={loss_1:.6f}"
        f"|loss_mid={loss_mid:.6f}|loss_end={loss_end:.6f}|w_l2={w_l2:.4f}"
    )
    print(
        f"RESULT|exercise=ex04_compiled_training|lang={lang_map[args.mode]}"
        f"|kernel_ms={step_ms:.6f}|e2e_ms={ttfs_s * 1000.0 + warm_total_ms:.6f}|vram_mb={vram_peak_mb:.2f}"
        f"|metric_name=TFLOP/s|metric_val={tflops:.3f}"
        f"|checksum=fp:{loss_1:.6f}:{loss_mid:.6f}:{loss_end:.6f}:{w_l2:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
