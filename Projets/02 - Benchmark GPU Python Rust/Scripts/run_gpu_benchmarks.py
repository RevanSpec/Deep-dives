#!/usr/bin/env python3
"""
Orchestrateur de benchmarks GPU LAB-02 :
  Rust CPU (baseline) vs Python/PyTorch vs Python/Triton vs Rust/CUDA (cudarc) vs Rust/wgpu (Vulkan/WGSL).

Fonctionnalites :
- Compile rust_cpu, rust_cuda et rust_wgpu (--release)
- Decouvre automatiquement le venv ~/.venvs/lab02_gpu et les bibliotheques CUDA/NVRTC/cuBLAS pour rust_cuda
- Mesure kernel_ms (CUDA Events / Vulkan Timestamps), e2e_ms (PCIe inclus), wall_ms, Max RSS, VRAM, debit Roofline (GB/s ou TFLOP/s)
- Collecte la telemetrie GPU (temperature, horloge SM, puissance W via nvidia-smi)
- Valide les resultats : bit-a-bit exact (exact:...) ou erreur relative stricte (fp:...) contre la reference Rust CPU
- Exporte Resultats/latest_results.json + historique horodate et met a jour les fiches & Dashboard Obsidian
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

EXERCISES: list[dict[str, Any]] = [
    {
        "id": "EX01",
        "serie": "Série 1 — Fondamentaux & Roofline",
        "key": "ex01_bandwidth_fusion",
        "title": "Streaming, Bande Passante VRAM & Fusion de Kernels",
        "short": "EX01",
        "regime": "Memory-Bound (GB/s)",
        "params": "N = 16 777 217 (2²⁴+1) f32 · 5 ops",
        "fp_tol": 1e-4,
        "md_file": "EX01 - Bande Passante VRAM & Fusion.md",
        "wiki_link": r"[[Exercices/EX01 - Bande Passante VRAM & Fusion\|EX01 - Bande Passante & Fusion]]",
    },
    {
        "id": "EX02",
        "serie": "Série 1 — Fondamentaux & Roofline",
        "key": "ex02_gemm_dense",
        "title": "GEMM Dense FP32 & Tensor Cores FP16",
        "short": "EX02",
        "regime": "Compute-Bound (TFLOP/s)",
        "params": "2049 × 2049 f32 (+ FP16 Tensor Cores)",
        "fp_tol": 5e-4,
        "md_file": "EX02 - GEMM Dense & Tensor Cores.md",
        "wiki_link": r"[[Exercices/EX02 - GEMM Dense & Tensor Cores\|EX02 - GEMM & Tensor Cores]]",
    },
    {
        "id": "EX03",
        "serie": "Série 1 — Fondamentaux & Roofline",
        "key": "ex03_reduce_scan",
        "title": "Réduction Parallèle & Prefix-Sum Blelloch",
        "short": "EX03",
        "regime": "Sync & Shared-Mem (GB/s)",
        "params": "N = 16 777 213 (2²⁴-3) u32 · bit-exact",
        "fp_tol": 0.0,
        "md_file": "EX03 - Reduction & Scan Blelloch.md",
        "wiki_link": r"[[Exercices/EX03 - Reduction & Scan Blelloch\|EX03 - Réduction & Scan]]",
    },
    {
        "id": "EX04",
        "serie": "Série 1 — Fondamentaux & Roofline",
        "key": "ex04_histogram_atomics",
        "title": "Histogramme 256 Bins & Contention Atomique Hotspot",
        "short": "EX04",
        "regime": "Atomic-Contention (GB/s)",
        "params": "2 × 32 MiB u8 (Uniforme + 90% Hotspot)",
        "fp_tol": 0.0,
        "md_file": "EX04 - Histogramme & Contention Atomique.md",
        "wiki_link": r"[[Exercices/EX04 - Histogramme & Contention Atomique\|EX04 - Histogramme & Atomiques]]",
    },
    {
        "id": "EX05",
        "serie": "Série 2 — Calcul Scientifique & Irrégulier",
        "key": "ex05_nbody_3d",
        "title": "Simulation N-Corps 3D Gravitationnelle (Tuilage SRAM)",
        "short": "EX05",
        "regime": "SRAM-Tiling (TFLOP/s)",
        "params": "N = 16 387 (2¹⁴+3) corps · 268.5M paires",
        "fp_tol": 5e-4,
        "md_file": "EX05 - Simulation N-Corps 3D SRAM.md",
        "wiki_link": r"[[Exercices/EX05 - Simulation N-Corps 3D SRAM\|EX05 - N-Corps 3D SRAM]]",
    },
    {
        "id": "EX06",
        "serie": "Série 2 — Calcul Scientifique & Irrégulier",
        "key": "ex06_stencil_2d",
        "title": "Pochoir 2D 9-Points (Halo SRAM & Coalescence)",
        "short": "EX06",
        "regime": "Stencil & Halo (GB/s)",
        "params": "2050 × 2050 f32 · 40 pas + Coalescé/Strided",
        "fp_tol": 1e-4,
        "md_file": "EX06 - Stencil 2D Halo & Coalescence.md",
        "wiki_link": r"[[Exercices/EX06 - Stencil 2D Halo & Coalescence\|EX06 - Stencil 2D Halo]]",
    },
    {
        "id": "EX07",
        "serie": "Série 2 — Calcul Scientifique & Irrégulier",
        "key": "ex07_spmv_csr_powerlaw",
        "title": "Algèbre Creuse SpMV CSR Power-Law (Déséquilibre)",
        "short": "EX07",
        "regime": "Irregular Sparse (GB/s)",
        "params": "262K lignes · 5.72M NNZ · Hubs 1024× · 20 iters",
        "fp_tol": 1e-4,
        "md_file": "EX07 - Algebre Creuse SpMV CSR Power-Law.md",
        "wiki_link": r"[[Exercices/EX07 - Algebre Creuse SpMV CSR Power-Law\|EX07 - SpMV CSR Power-Law]]",
    },
    {
        "id": "EX08",
        "serie": "Série 2 — Calcul Scientifique & Irrégulier",
        "key": "ex08_mandelbrot_fp64",
        "title": "Mandelbrot 2048² (Divergence Warps) & Torture FP64",
        "short": "EX08",
        "regime": "Warp-Div & FP64 (GIters/s)",
        "params": "2048² · 1024 iters + sonde FP64 512² (1:64)",
        "fp_tol": 1e-3,
        "md_file": "EX08 - Mandelbrot Divergence Warps & FP64.md",
        "wiki_link": r"[[Exercices/EX08 - Mandelbrot Divergence Warps & FP64\|EX08 - Mandelbrot & FP64]]",
    },
    {
        "id": "EX09",
        "serie": "Série 3 — Deep Learning & LLM",
        "key": "ex09_flash_attention",
        "title": "Attention Causale Fusionnée (FlashAttention SRAM)",
        "short": "EX09",
        "regime": "SRAM-Attention (TFLOP/s)",
        "params": "16×2048×64 causal · Online Softmax (+ FP16)",
        "fp_tol": 5e-4,
        "md_file": "EX09 - FlashAttention Causale SRAM.md",
        "wiki_link": r"[[Exercices/EX09 - FlashAttention Causale SRAM\|EX09 - FlashAttention]]",
    },
    {
        "id": "EX10",
        "serie": "Série 3 — Deep Learning & LLM",
        "key": "ex10_llm_block_fused",
        "title": "Bloc LLM Fusionné (RMSNorm + RoPE + SwiGLU)",
        "short": "EX10",
        "regime": "Fused LLM Block (GB/s)",
        "params": "8192×4096 (Llama-3 8B) · 1 passe vs eager",
        "fp_tol": 5e-4,
        "md_file": "EX10 - Bloc LLM Fusionne RMSNorm RoPE SwiGLU.md",
        "wiki_link": r"[[Exercices/EX10 - Bloc LLM Fusionne RMSNorm RoPE SwiGLU\|EX10 - Bloc LLM Fusionné]]",
    },
    {
        "id": "EX11",
        "serie": "Série 3 — Deep Learning & LLM",
        "key": "ex11_gemv_int4_q4",
        "title": "Inférence LLM Locale — GEMV INT4 (Q4_0, batch=1)",
        "short": "EX11",
        "regime": "INT4 Decode (GB/s)",
        "params": "11008×4096 Q4_0 (28.2 Mo) × 10 couches",
        "fp_tol": 5e-4,
        "md_file": "EX11 - GEMV Quantifie INT4 Q4_0.md",
        "wiki_link": r"[[Exercices/EX11 - GEMV Quantifie INT4 Q4_0\|EX11 - GEMV INT4 Q4_0]]",
    },
    {
        "id": "EX12",
        "serie": "Série 3 — Deep Learning & LLM",
        "key": "ex12_train_mlp_adamw",
        "title": "Entraînement Complet GPU (MLP Backprop + AdamW)",
        "short": "EX12",
        "regime": "Full Training (TFLOP/s)",
        "params": "MLP 1024→2048→512 · Batch 512 · 8 pas AdamW",
        "fp_tol": 1e-3,
        "md_file": "EX12 - Entrainement Complet MLP AdamW.md",
        "wiki_link": r"[[Exercices/EX12 - Entrainement Complet MLP AdamW\|EX12 - Training MLP AdamW]]",
    },
    {
        "id": "EX13",
        "serie": "Série 4 — Angles Morts GPU",
        "key": "ex13_am_launch_overhead",
        "title": "AM #1 — Kernel Launch Overhead (10 000 Micro-Kernels)",
        "short": "EX13",
        "regime": "Host Launch (kLaunches/s)",
        "params": "10 000 lancements × 4 096 f32 (16 KiB)",
        "fp_tol": 5e-4,
        "md_file": "EX13 - AM Kernel Launch Overhead.md",
        "wiki_link": r"[[Exercices/EX13 - AM Kernel Launch Overhead\|EX13 - Launch Overhead]]",
    },
    {
        "id": "EX14",
        "serie": "Série 4 — Angles Morts GPU",
        "key": "ex14_am_pcie_streams",
        "title": "AM #2 — PCIe Gen4, Pinned Memory & Streams Asynchrones",
        "short": "EX14",
        "regime": "PCIe Overlap (GB/s)",
        "params": "64 MiB H2D + 16×sin + 64 MiB D2H · 4 streams",
        "fp_tol": 5e-4,
        "md_file": "EX14 - AM PCIe Pinned Memory & Streams.md",
        "wiki_link": r"[[Exercices/EX14 - AM PCIe Pinned Memory & Streams\|EX14 - PCIe & Streams]]",
    },
    {
        "id": "EX15",
        "serie": "Série 4 — Angles Morts GPU",
        "key": "ex15_am_vram_pressure_p99",
        "title": "AM #3 — Pression VRAM (6 GiB), Fragmentation & P99",
        "short": "EX15",
        "regime": "VRAM Alloc & P99 (ops/s)",
        "params": "2.0 GiB résident + 120 cycles 8–128 MiB · P50/P99",
        "fp_tol": 5e-4,
        "md_file": "EX15 - AM Pression VRAM & Latence P99.md",
        "wiki_link": r"[[Exercices/EX15 - AM Pression VRAM & Latence P99\|EX15 - VRAM & P99]]",
    },
    {
        "id": "EX16",
        "serie": "Série 4 — Angles Morts GPU",
        "key": "ex16_am_multi_gpu_portability",
        "title": "AM #4 — Portabilité Multi-GPU (RTX A1000 vs Intel UHD)",
        "short": "EX16",
        "regime": "Multi-GPU HDR (GB/s)",
        "params": "4096×2048 3 passes (Blur H/V + ACES) · Dual-GPU",
        "fp_tol": 5e-4,
        "md_file": "EX16 - AM Portabilite Multi-GPU.md",
        "wiki_link": r"[[Exercices/EX16 - AM Portabilite Multi-GPU\|EX16 - Multi-GPU wgpu]]",
    },
]

ALL_LANGS = ("rust_cpu", "python_torch", "python_triton", "rust_cuda", "rust_wgpu")
LANG_LABELS = {
    "rust_cpu": "Rust CPU (baseline)",
    "python_torch": "Python / PyTorch",
    "python_triton": "Python / Triton",
    "rust_cuda": "Rust / CUDA",
    "rust_wgpu": "Rust / wgpu",
}
LANG_SHORT = {
    "rust_cpu": "Rust CPU",
    "python_torch": "PyTorch",
    "python_triton": "Triton",
    "rust_cuda": "Rust CUDA",
    "rust_wgpu": "Rust wgpu",
}

RESULT_RE = re.compile(
    r"RESULT\|exercise=(?P<exercise>[^|]+)\|lang=(?P<lang>[^|]+)"
    r"\|kernel_ms=(?P<kernel>[0-9.]+)\|e2e_ms=(?P<e2e>[0-9.]+)"
    r"\|vram_mb=(?P<vram>[0-9.]+)\|metric_name=(?P<mname>[^|]+)"
    r"\|metric_val=(?P<mval>[0-9.]+)\|checksum=(?P<checksum>\S+)"
)
EXTRA_RE = re.compile(r"^EXTRA\|(.*)$", re.MULTILINE)


def get_cpu_name() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "CPU inconnu"


def query_gpu_static() -> dict[str, str]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,memory.total,driver_version,clocks.max.sm,clocks.max.mem",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "name": parts[0],
            "compute_cap": parts[1],
            "vram_total": parts[2],
            "driver": parts[3],
            "max_sm_clock": parts[4],
            "max_mem_clock": parts[5],
        }
    except Exception:
        return {"name": "GPU inconnu"}


def query_gpu_telemetry() -> dict[str, float] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,clocks.sm,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "temp_c": float(parts[0]),
            "sm_mhz": float(parts[1]),
            "power_w": float(parts[2]),
        }
    except Exception:
        return None


def detect_gpu_python(user_arg: str | None) -> Path | None:
    cands = []
    if user_arg:
        cands.append(Path(user_arg).expanduser())
    env_gpu = os.environ.get("LAB02_GPU_PYTHON")
    if env_gpu:
        cands.append(Path(env_gpu).expanduser())
    cands.append(Path.home() / ".venvs" / "lab02_gpu" / "bin" / "python")
    cands.append(Path.home() / "ComfyUI" / "venv" / "bin" / "python")
    cands.append(Path(sys.executable))
    for c in cands:
        if c.is_file():
            try:
                subprocess.check_output([str(c), "-c", "import torch, triton; assert torch.cuda.is_available()"], stderr=subprocess.DEVNULL)
                return c
            except Exception:
                pass
    return None


def discover_cuda_lib_dirs(gpu_python: Path | None) -> list[str]:
    dirs: list[str] = []
    roots: list[Path] = []
    if gpu_python is not None:
        venv_root = gpu_python.parent.parent
        for lib_glob in ("lib/python*/site-packages/nvidia/*/lib", "lib64/python*/site-packages/nvidia/*/lib"):
            roots.extend(venv_root.glob(lib_glob))
    for d in sorted(set(roots)):
        if d.is_dir():
            dirs.append(str(d))
    return dirs


def discover_python_include_dir(gpu_python: Path | None) -> str | None:
    if gpu_python is None:
        return None
    venv_root = gpu_python.parent.parent
    for pat in ("py*_headers/usr/include/python*", "include/python*"):
        for cand in sorted(venv_root.glob(pat)):
            if (cand / "Python.h").is_file():
                return str(cand)
    return None


def build_rust_crate(
    crate_dir: Path,
    target_dir: Path | None = None,
    bin_names: list[str] | None = None,
) -> tuple[bool, float, str]:
    if not shutil.which("cargo"):
        return False, 0.0, "cargo introuvable"
    env = dict(os.environ)
    if target_dir is not None:
        env["CARGO_TARGET_DIR"] = str(target_dir)
    cmd = ["cargo", "build", "--release"]
    if bin_names and len(bin_names) < len(EXERCISES):
        for bn in bin_names:
            cmd.extend(["--bin", bn])
    else:
        cmd.append("--bins")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=crate_dir, capture_output=True, text=True, env=env)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        return False, elapsed, (proc.stderr or proc.stdout).strip()[-1500:]
    return True, elapsed, "OK"


def run_single(cmd: list[str], env: dict[str, str] | None = None) -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    max_rss_mb: float | None = None
    if Path("/usr/bin/time").is_file():
        proc = subprocess.run(["/usr/bin/time", "-f", "MAXRSS=%M", *cmd], capture_output=True, text=True, check=True, env=env)
        wall_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        rm = re.search(r"MAXRSS=(\d+)", proc.stderr)
        if rm:
            max_rss_mb = int(rm.group(1)) / 1024.0
    else:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
        wall_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

    m = RESULT_RE.search(proc.stdout)
    if not m:
        raise RuntimeError(f"Sortie RESULT invalide pour {' '.join(cmd)}:\n{proc.stdout}\n{proc.stderr}")

    extra: dict[str, float] = {}
    em = EXTRA_RE.search(proc.stdout)
    if em:
        for part in em.group(1).strip().split("|"):
            if "=" in part:
                ek, ev = part.split("=", 1)
                try:
                    extra[ek.strip()] = float(ev.strip())
                except ValueError:
                    pass

    return {
        "kernel_ms": float(m.group("kernel")),
        "e2e_ms": float(m.group("e2e")),
        "wall_ms": wall_ms,
        "vram_mb": float(m.group("vram")),
        "metric_name": m.group("mname"),
        "metric_val": float(m.group("mval")),
        "checksum": m.group("checksum"),
        "max_rss_mb": max_rss_mb,
        "extra": extra,
    }


def benchmark_cmd(cmd: list[str], warmup: int, runs: int, env: dict[str, str] | None = None, is_gpu: bool = True) -> dict[str, Any]:
    for _ in range(warmup):
        run_single(cmd, env=env)

    if is_gpu:
        telem = query_gpu_telemetry()
        if telem and telem["temp_c"] >= 78.0:
            time.sleep(2.0)

    k_s, e_s, w_s, v_s, mv_s, rss_s = [], [], [], [], [], []
    extra_s: dict[str, list[float]] = {}
    chks: set[str] = set()
    mname = ""

    temps, clocks, powers = [], [], []
    for _ in range(runs):
        r = run_single(cmd, env=env)
        k_s.append(r["kernel_ms"])
        e_s.append(r["e2e_ms"])
        w_s.append(r["wall_ms"])
        v_s.append(r["vram_mb"])
        mv_s.append(r["metric_val"])
        mname = r["metric_name"]
        if r["max_rss_mb"] is not None:
            rss_s.append(r["max_rss_mb"])
        for ek, ev in r["extra"].items():
            extra_s.setdefault(ek, []).append(ev)
        chks.add(r["checksum"])
        if is_gpu:
            t = query_gpu_telemetry()
            if t:
                temps.append(t["temp_c"])
                clocks.append(t["sm_mhz"])
                powers.append(t["power_w"])

    out: dict[str, Any] = {
        "status": "ok",
        "runs": runs,
        "warmup": warmup,
        "checksum": sorted(chks)[0],
        "deterministic": len(chks) == 1,
        "kernel_ms": {
            "median": round(statistics.median(k_s), 4),
            "min": round(min(k_s), 4),
            "max": round(max(k_s), 4),
            "stdev": round(statistics.stdev(k_s), 4) if len(k_s) > 1 else 0.0,
            "samples": [round(x, 4) for x in k_s],
        },
        "e2e_ms": {
            "median": round(statistics.median(e_s), 3),
            "min": round(min(e_s), 3),
            "max": round(max(e_s), 3),
        },
        "wall_ms": {
            "median": round(statistics.median(w_s), 2),
        },
        "vram_mb": round(statistics.median(v_s), 2),
        "metric_name": mname,
        "metric_val": round(statistics.median(mv_s), 3),
    }
    if rss_s:
        out["max_rss_mb"] = round(statistics.median(rss_s), 2)
    if extra_s:
        out["extra_median"] = {k: round(statistics.median(v), 3) for k, v in extra_s.items()}
    if temps:
        out["telemetry"] = {
            "temp_c": round(statistics.median(temps), 1),
            "sm_mhz": round(statistics.median(clocks), 0),
            "power_w": round(statistics.median(powers), 1),
        }
    return out


def validate_checksums(lang_results: dict[str, Any], fp_tol: float) -> tuple[bool, float, str]:
    ok_chks = {l: info["checksum"] for l, info in lang_results.items() if info.get("status") == "ok"}
    if not ok_chks:
        return False, 0.0, "aucune mesure"
    ref_lang = "rust_cpu" if "rust_cpu" in ok_chks else next(iter(ok_chks))
    ref_chk = ok_chks[ref_lang]

    if ref_chk.startswith("exact:"):
        valid = all(v == ref_chk for v in ok_chks.values())
        return valid, 0.0, ref_chk

    if ref_chk.startswith("fp:"):
        ref_vals = [float(x) for x in ref_chk.split(":")[1:]]
        max_rel = 0.0
        for lang, chk in ok_chks.items():
            if not chk.startswith("fp:"):
                return False, float("inf"), f"format invalide ({lang})"
            vals = [float(x) for x in chk.split(":")[1:]]
            if len(vals) != len(ref_vals):
                return False, float("inf"), f"taille empreinte invalide ({lang})"
            for rv, v in zip(ref_vals, vals):
                if not math.isfinite(v):
                    return False, float("inf"), f"NaN/Inf ({lang})"
                denom = max(abs(rv), 1.0)
                rel = abs(v - rv) / denom
                if rel > max_rel:
                    max_rel = rel
        return max_rel <= fp_tol, max_rel, ref_chk

    valid = len(set(ok_chks.values())) == 1
    return valid, 0.0, ref_chk


def fmt_ms(val: float | None) -> str:
    if val is None:
        return "—"
    if val >= 100:
        return f"{val:,.1f}".replace(",", " ")
    if val >= 10:
        return f"{val:.2f}"
    return f"{val:.3f}"


def fmt_ratio(num: float | None, den: float | None) -> str:
    if num is None or den is None or den <= 0:
        return "—"
    r = num / den
    return f"**{r:.1f}×**" if r >= 10 else f"**{r:.2f}×**"


def update_frontmatter(text: str, updates: dict[str, Any]) -> str:
    if not text.startswith("---\n"):
        return text
    end_idx = text.find("\n---\n", 4)
    if end_idx == -1:
        return text
    fm_lines = text[4:end_idx].splitlines()
    rest = text[end_idx + 5 :]
    seen: set[str] = set()
    new_fm: list[str] = []

    def format_val(v: Any) -> str:
        if v is None:
            return ""
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, float)):
            return str(v)
        s = str(v)
        if s == "" or any(ch in s for ch in [":", "#", "[", "]", "{", "}", ","]):
            return '"' + s.replace('"', '\\"') + '"'
        return s

    for line in fm_lines:
        m = re.match(r"^([A-Za-z0-9_]+):(.*)$", line)
        if m and m.group(1) in updates:
            key = m.group(1)
            seen.add(key)
            fv = format_val(updates[key])
            new_fm.append(f"{key}: {fv}" if fv != "" else f"{key}:")
        else:
            new_fm.append(line)
    for key, val in updates.items():
        if key not in seen:
            fv = format_val(val)
            new_fm.append(f"{key}: {fv}" if fv != "" else f"{key}:")
    return "---\n" + "\n".join(new_fm) + "\n---\n" + rest


def replace_block(text: str, start_marker: str, end_marker: str, new_body: str) -> str:
    pattern = re.compile(re.escape(start_marker) + r".*?" + re.escape(end_marker), re.DOTALL)
    replacement = f"{start_marker}\n{new_body.strip()}\n{end_marker}"
    return pattern.sub(lambda _: replacement, text, count=1) if pattern.search(text) else text


def build_exercise_table(ex_res: dict[str, Any], meta: dict[str, Any]) -> str:
    langs = ex_res["languages"]
    cpu_ms = langs.get("rust_cpu", {}).get("kernel_ms", {}).get("median")
    mname = next((langs[l]["metric_name"] for l in ALL_LANGS if langs.get(l, {}).get("status") == "ok"), "Débit")

    rows = [
        f"| Pile | Statut | Kernel GPU (ms) | End-to-End (ms) | Wall total (ms) | {mname} | VRAM (Mo) | RAM hôte (Mo) | Gain Kernel vs CPU |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for l in ALL_LANGS:
        info = langs.get(l, {})
        if info.get("status") == "ok":
            km = info["kernel_ms"]["median"]
            em = info["e2e_ms"]["median"]
            wm = info["wall_ms"]["median"]
            mv = info["metric_val"]
            vr = f"{info['vram_mb']:.1f}" if info["vram_mb"] > 0 else "—"
            rss = f"{info['max_rss_mb']:.1f}" if "max_rss_mb" in info else "—"
            gain = "1.0× (réf.)" if l == "rust_cpu" else fmt_ratio(cpu_ms, km)
            rows.append(
                f"| **{LANG_LABELS[l]}** | ✅ Mesuré | **{fmt_ms(km)}** | {fmt_ms(em)} | {fmt_ms(wm)} | **{mv:.2f}** | {vr} | {rss} | {gain} |"
            )
        else:
            rows.append(f"| {LANG_LABELS[l]} | ⏳ Ignoré | — | — | — | — | — | — | *{info.get('reason', 'N/A')}* |")

    # Extra metrics table if present (FP16 Tensor Cores on EX02, uniform/hotspot on EX04)
    extra_lines: list[str] = []
    if any("extra_median" in langs.get(l, {}) for l in ALL_LANGS):
        first_keys = next(list(langs[l]["extra_median"].keys()) for l in ALL_LANGS if "extra_median" in langs.get(l, {}))
        extra_lines.append("")
        extra_lines.append("| Pile | " + " | ".join(first_keys) + " |")
        extra_lines.append("|---|" + "|".join(["---:"] * len(first_keys)) + "|")
        for l in ALL_LANGS:
            em = langs.get(l, {}).get("extra_median")
            if em:
                vals = [f"{em.get(k, 0.0):.3f}" for k in first_keys]
                extra_lines.append(f"| **{LANG_SHORT[l]}** | " + " | ".join(vals) + " |")

    val_ok = ex_res["validation_ok"]
    rel_err = ex_res.get("max_rel_err", 0.0)
    val_txt = (
        f"✅ Validation bit-à-bit exacte (`{ex_res['checksum']}`)"
        if ex_res["checksum"].startswith("exact:")
        else f"✅ Validation flottante stricte (`max_rel_err = {rel_err:.2e}`)"
    ) if val_ok else f"❌ Échec validation (`max_rel_err = {rel_err:.2e}`)"

    footer = (
        f"\n> [!check] Validation & Environnement GPU\n"
        f"> {val_txt}  \n"
        f"> GPU : `{meta['gpu'].get('name', 'N/A')}` (`sm_{meta['gpu'].get('compute_cap', '').replace('.', '')}`, driver `{meta['gpu'].get('driver', 'N/A')}`) · "
        f"CPU : `{meta['cpu']}` ({meta['runs']} runs + {meta['warmup']} warmup, le {meta['date']})"
    )
    extra_blk = ("\n" + "\n".join(extra_lines) + "\n") if extra_lines else "\n"
    return "\n".join(rows) + extra_blk + footer


def build_exercise_analysis(ex_cfg: dict[str, Any], ex_res: dict[str, Any]) -> str:
    langs = ex_res["languages"]
    cpu = langs.get("rust_cpu", {}).get("kernel_ms", {}).get("median")
    pt = langs.get("python_torch", {}).get("kernel_ms", {}).get("median")
    tr = langs.get("python_triton", {}).get("kernel_ms", {}).get("median")
    cu = langs.get("rust_cuda", {}).get("kernel_ms", {}).get("median")
    wg = langs.get("rust_wgpu", {}).get("kernel_ms", {}).get("median")
    lines: list[str] = []
    winner_k = ex_res.get("winner_kernel", "—")
    winner_e = ex_res.get("winner_e2e", "—")
    lines.append(f"- **Vainqueur Kernel GPU pur** : **{winner_k}** (`{ex_res.get('best_metric', '—')}`) · **Vainqueur End-to-End (PCIe inclus)** : **{winner_e}**.")
    if cpu and cu:
        lines.append(f"- **Rust CPU vs Rust CUDA** : accélération kernel pur de **{cpu / cu:.1f}×** ({fmt_ms(cu)} ms vs {fmt_ms(cpu)} ms CPU multi-thread).")
    if pt and tr:
        if tr <= pt:
            lines.append(f"- **PyTorch vs Triton** : Triton tourne en **{fmt_ms(tr)} ms** contre **{fmt_ms(pt)} ms** pour PyTorch (**{pt / tr:.2f}×** plus rapide).")
        else:
            lines.append(f"- **PyTorch vs Triton** : PyTorch tourne en **{fmt_ms(pt)} ms** contre **{fmt_ms(tr)} ms** pour Triton (**{tr / pt:.2f}×** plus rapide).")
    if cu and wg:
        lines.append(f"- **Rust CUDA vs Rust wgpu (Vulkan/WGSL)** : Rust CUDA en **{fmt_ms(cu)} ms** contre **{fmt_ms(wg)} ms** en Vulkan portable (ratio `{wg / cu:.2f}×`).")
    cu_e2e = langs.get("rust_cuda", {}).get("e2e_ms", {}).get("median")
    if cu and cu_e2e and cu_e2e > 0:
        pcie_share = max(0.0, (cu_e2e - cu) / cu_e2e * 100.0)
        lines.append(f"- **Poids des transferts PCIe (Rust CUDA)** : `kernel = {fmt_ms(cu)} ms` vs `e2e = {fmt_ms(cu_e2e)} ms` (**{pcie_share:.1f} %** du temps E2E passé hors calcul GPU).")
    pt_wall = langs.get("python_torch", {}).get("wall_ms", {}).get("median")
    cu_wall = langs.get("rust_cuda", {}).get("wall_ms", {}).get("median")
    pt_rss = langs.get("python_torch", {}).get("max_rss_mb")
    cu_rss = langs.get("rust_cuda", {}).get("max_rss_mb")
    if pt_wall and cu_wall and pt_rss and cu_rss:
        lines.append(
            f"- **Coût processus & RAM hôte** : Rust CUDA démarre et termine en **{fmt_ms(cu_wall)} ms** (`{cu_rss:.0f} Mo` RAM) "
            f"contre **{fmt_ms(pt_wall)} ms** (`{pt_rss:.0f} Mo` RAM) pour PyTorch."
        )
    return "\n".join(lines)


def build_dashboard_block(results: dict[str, Any]) -> str:
    meta = results["metadata"]
    ex_map = results["exercises"]

    rows_k = [
        "### ⚡ Temps Kernel GPU pur (`kernel_ms`) & Débit Roofline",
        "",
        "| ID | Exercice | Régime | Rust CPU (ms) | PyTorch (ms) | Triton (ms) | Rust CUDA (ms) | Rust wgpu (ms) | Débit max | Plus rapide | Validé |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    rows_e = [
        "### 🔌 Temps End-to-End (`e2e_ms`, transferts PCIe inclus) & Empreinte RAM/Démarrage",
        "",
        "| ID | Exercice | Rust CPU (ms) | PyTorch E2E (ms) | Triton E2E (ms) | Rust CUDA E2E (ms) | Rust wgpu E2E (ms) | Wall PyTorch / Rust CUDA | Plus rapide E2E |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    chart_labels: list[str] = []
    sp_torch, sp_triton, sp_cuda, sp_wgpu = [], [], [], []
    all_ok = True

    for ex in EXERCISES:
        k = ex["key"]
        if k not in ex_map:
            continue
        r = ex_map[k]
        langs = r["languages"]
        if not r["validation_ok"]:
            all_ok = False
        cpu = langs.get("rust_cpu", {}).get("kernel_ms", {}).get("median")
        pt_k = langs.get("python_torch", {}).get("kernel_ms", {}).get("median")
        tr_k = langs.get("python_triton", {}).get("kernel_ms", {}).get("median")
        cu_k = langs.get("rust_cuda", {}).get("kernel_ms", {}).get("median")
        wg_k = langs.get("rust_wgpu", {}).get("kernel_ms", {}).get("median")

        pt_e = langs.get("python_torch", {}).get("e2e_ms", {}).get("median")
        tr_e = langs.get("python_triton", {}).get("e2e_ms", {}).get("median")
        cu_e = langs.get("rust_cuda", {}).get("e2e_ms", {}).get("median")
        wg_e = langs.get("rust_wgpu", {}).get("e2e_ms", {}).get("median")

        pt_w = langs.get("python_torch", {}).get("wall_ms", {}).get("median")
        cu_w = langs.get("rust_cuda", {}).get("wall_ms", {}).get("median")

        rows_k.append(
            f"| **{ex['id']}** | {ex['wiki_link']} | {ex['regime']} | {fmt_ms(cpu)} | {fmt_ms(pt_k)} | {fmt_ms(tr_k)} | "
            f"{fmt_ms(cu_k)} | {fmt_ms(wg_k)} | **{r.get('best_metric', '—')}** | **{r.get('winner_kernel', '—')}** | {'✅' if r['validation_ok'] else '❌'} |"
        )
        rows_e.append(
            f"| **{ex['id']}** | {ex['wiki_link']} | {fmt_ms(cpu)} | {fmt_ms(pt_e)} | {fmt_ms(tr_e)} | {fmt_ms(cu_e)} | "
            f"{fmt_ms(wg_e)} | `{fmt_ms(pt_w)}` / `{fmt_ms(cu_w)}` ms | **{r.get('winner_e2e', '—')}** |"
        )

        chart_labels.append(f'"{ex["short"]}"')
        sp_torch.append(round(cpu / pt_k, 1) if (cpu and pt_k) else 0.0)
        sp_triton.append(round(cpu / tr_k, 1) if (cpu and tr_k) else 0.0)
        sp_cuda.append(round(cpu / cu_k, 1) if (cpu and cu_k) else 0.0)
        sp_wgpu.append(round(cpu / wg_k, 1) if (cpu and wg_k) else 0.0)

    max_y = max([10.0, *sp_torch, *sp_triton, *sp_cuda, *sp_wgpu])
    y_ceil = int(((max_y * 1.15) // 10 + 1) * 10)

    kpi = [
        f"> [!summary] Synthèse GPU — Run du `{meta['timestamp']}`",
        f"> - **GPU** : `{meta['gpu'].get('name', 'N/A')}` (`sm_{meta['gpu'].get('compute_cap', '').replace('.', '')}`, `{meta['gpu'].get('vram_total', '')}`, driver `{meta['gpu'].get('driver', '')}`)",
        f"> - **CPU (Baseline multi-thread)** : `{meta['cpu']}`",
        f"> - **Piles** : `{meta['versions'].get('pytorch', 'N/A')}` · `{meta['versions'].get('triton', 'N/A')}` · `Rust {meta['versions'].get('rust', 'N/A')}` (`cudarc 0.19` + `wgpu 31`)",
        f"> - **Protocole** : `{meta['runs']}` runs mesurés + `{meta['warmup']}` warmups · Validation : {'✅ 100 % conforme' if all_ok else '❌ Divergence détectée'}",
    ]

    mermaid = [
        "### 📈 Accélération Kernel GPU pur vs Baseline Rust CPU multi-thread (×)",
        "",
        "```mermaid",
        "xychart-beta",
        '    title "Gain Kernel GPU vs Rust CPU 20 threads (×)"',
        f"    x-axis [{', '.join(chart_labels)}]",
        f'    y-axis "Facteur (× plus rapide que Rust CPU)" 0 --> {y_ceil}',
        f"    bar [{', '.join(str(x) for x in sp_cuda)}]",
        f"    line [{', '.join(str(x) for x in sp_triton)}]",
        f"    line [{', '.join(str(x) for x in sp_wgpu)}]",
        "```",
        "*Barres = Rust CUDA (`cudarc`/`cuBLAS`) · 1ʳᵉ courbe = Python Triton · 2ᵉ courbe = Rust `wgpu` (Vulkan/WGSL).*",
    ]

    return "\n".join(kpi) + "\n\n" + "\n".join(rows_k) + "\n\n" + "\n".join(rows_e) + "\n\n" + "\n".join(mermaid)


def update_markdown_files(project_dir: Path, results: dict[str, Any]) -> None:
    meta = results["metadata"]
    ex_map = results["exercises"]

    for ex in EXERCISES:
        k = ex["key"]
        if k not in ex_map:
            continue
        r = ex_map[k]
        langs = r["languages"]
        fm = {
            "statut": "complet" if r["validation_ok"] else "erreur",
            "cpu_ms": langs.get("rust_cpu", {}).get("kernel_ms", {}).get("median"),
            "torch_kernel_ms": langs.get("python_torch", {}).get("kernel_ms", {}).get("median"),
            "triton_kernel_ms": langs.get("python_triton", {}).get("kernel_ms", {}).get("median"),
            "rust_cuda_kernel_ms": langs.get("rust_cuda", {}).get("kernel_ms", {}).get("median"),
            "rust_wgpu_kernel_ms": langs.get("rust_wgpu", {}).get("kernel_ms", {}).get("median"),
            "torch_e2e_ms": langs.get("python_torch", {}).get("e2e_ms", {}).get("median"),
            "triton_e2e_ms": langs.get("python_triton", {}).get("e2e_ms", {}).get("median"),
            "rust_cuda_e2e_ms": langs.get("rust_cuda", {}).get("e2e_ms", {}).get("median"),
            "rust_wgpu_e2e_ms": langs.get("rust_wgpu", {}).get("e2e_ms", {}).get("median"),
            "best_metric": r.get("best_metric", ""),
            "gagnant_kernel": r.get("winner_kernel", ""),
            "gagnant_e2e": r.get("winner_e2e", ""),
            "validation_ok": bool(r.get("validation_ok", False)),
            "environnement": f"{meta['gpu'].get('name', 'GPU')} / {meta['environment']}",
            "date_mesure": meta["date"],
        }
        ex_md = project_dir / "Exercices" / ex["md_file"]
        if ex_md.is_file():
            content = ex_md.read_text(encoding="utf-8")
            content = update_frontmatter(content, fm)
            content = replace_block(content, "<!-- BENCH_TABLE_START -->", "<!-- BENCH_TABLE_END -->", build_exercise_table(r, meta))
            content = replace_block(content, "<!-- BENCH_ANALYSIS_START -->", "<!-- BENCH_ANALYSIS_END -->", build_exercise_analysis(ex, r))
            ex_md.write_text(content, encoding="utf-8")

    dash_md = project_dir / "00 - Dashboard Projet.md"
    if dash_md.is_file():
        content = dash_md.read_text(encoding="utf-8")
        avancement = min(100, round(len(ex_map) / 16 * 100))
        content = update_frontmatter(content, {"date_maj": meta["date"], "avancement": avancement})
        content = replace_block(content, "<!-- DASHBOARD_SCORES_START -->", "<!-- DASHBOARD_SCORES_END -->", build_dashboard_block(results))
        dash_md.write_text(content, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Runner de benchmarks GPU LAB-02")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--exercises", nargs="*")
    parser.add_argument("--langs", nargs="*", choices=list(ALL_LANGS), default=list(ALL_LANGS))
    parser.add_argument("--gpu-python", type=str, default=None)
    parser.add_argument("--wgpu-bin-dir", type=str, default=None, help="Repertoire externe de binaires wgpu (ex: .exe Windows natif Vulkan)")
    parser.add_argument("--out-json", type=str, default="latest_results.json", help="Nom du fichier JSON de sortie dans Resultats/")
    parser.add_argument("--output-json", type=str, default=None, help="Chemin JSON alternatif isolé (préserve Resultats/ et history/)")
    parser.add_argument("--no-update-md", action="store_true")
    args = parser.parse_args()

    scripts_dir = Path(__file__).resolve().parent
    project_dir = scripts_dir.parent
    results_dir = project_dir / "Resultats"
    history_dir = results_dir / "history"
    history_dir.mkdir(parents=True, exist_ok=True)

    selected = [ex for ex in EXERCISES if (not args.exercises or ex["key"] in args.exercises or ex["id"] in args.exercises)]
    if not selected:
        print("Aucun exercice correspondant.", file=sys.stderr)
        return 1

    now = dt.datetime.now()
    cpu_name = get_cpu_name()
    gpu_static = query_gpu_static()
    env_label = f"{platform.system()} {platform.release()} ({platform.machine()})"
    gpu_py = detect_gpu_python(args.gpu_python)
    cuda_lib_dirs = discover_cuda_lib_dirs(gpu_py)

    # Versions
    try:
        rs_ver = subprocess.check_output(["rustc", "--version"], text=True).strip().replace("rustc ", "")
    except Exception:
        rs_ver = "non installé"
    pt_ver, tr_ver = "non installé", "non installé"
    if gpu_py is not None:
        v_out = subprocess.check_output(
            [str(gpu_py), "-c", "import torch, triton; print(f'PyTorch {torch.__version__}|Triton {triton.__version__}')"],
            text=True,
        ).strip()
        pt_ver, tr_ver = v_out.split("|", 1)

    print("=" * 78)
    print(f"LAB-02 GPU Benchmark Runner | {gpu_static.get('name')} | {cpu_name}")
    print(f"{pt_ver} | {tr_ver} | Rust {rs_ver} (cudarc + wgpu)")
    print(f"Runs: {args.runs} (+ {args.warmup} warmup) | Exercices: {len(selected)}")
    print("=" * 78)

    builds: dict[str, tuple[bool, float, str]] = {}
    crate_targets: dict[str, Path] = {
        "rust_cpu": Path.home() / ".cache" / "lab02_rust_cpu_target",
        "rust_cuda": Path.home() / ".cache" / "lab02_rust_cuda_target",
        "rust_wgpu": Path.home() / ".cache" / "lab02_rust_wgpu_target",
    }
    ext_wgpu_dir = Path(args.wgpu_bin_dir).expanduser() if args.wgpu_bin_dir else None
    for crate in ("rust_cpu", "rust_cuda", "rust_wgpu"):
        if crate in args.langs:
            if crate == "rust_wgpu" and ext_wgpu_dir is not None:
                builds[crate] = (ext_wgpu_dir.is_dir(), 0.0, f"OK (externe: {ext_wgpu_dir})")
                print(f"[Build] rust_wgpu: binaires externes ({ext_wgpu_dir})")
                continue
            print(f"[Build] {crate} (--release)...")
            ok, secs, msg = build_rust_crate(
                scripts_dir / crate,
                crate_targets[crate],
                [e["key"] for e in selected] if args.exercises else None,
            )
            builds[crate] = (ok, secs, msg)
            print(f"  -> {crate}: {'OK' if ok else 'ECHEC'} ({secs:.2f}s) {'' if ok else msg[:300]}")

    cuda_env = dict(os.environ)
    if cuda_lib_dirs:
        prev = cuda_env.get("LD_LIBRARY_PATH", "")
        cuda_env["LD_LIBRARY_PATH"] = ":".join(cuda_lib_dirs + ([prev] if prev else []))

    py_env = dict(os.environ)
    py_inc = discover_python_include_dir(gpu_py)
    if py_inc:
        prev_inc = py_env.get("C_INCLUDE_PATH", "")
        py_env["C_INCLUDE_PATH"] = f"{py_inc}:{prev_inc}" if prev_inc else py_inc
    py_env.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

    results: dict[str, Any] = {
        "metadata": {
            "date": now.strftime("%Y-%m-%d"),
            "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
            "environment": env_label,
            "cpu": cpu_name,
            "gpu": gpu_static,
            "runs": args.runs,
            "warmup": args.warmup,
            "versions": {"pytorch": pt_ver, "triton": tr_ver, "rust": rs_ver},
            "build_times_s": {k: round(v[1], 3) for k, v in builds.items()},
        },
        "exercises": {},
    }

    any_err = False
    for ex in selected:
        k = ex["key"]
        print(f"\n--- {ex['id']} : {ex['title']} ({ex['params']}) ---")
        lang_results: dict[str, Any] = {}

        for lang in args.langs:
            if lang in ("rust_cpu", "rust_cuda", "rust_wgpu"):
                if builds.get(lang, (False, 0.0, ""))[0]:
                    if lang == "rust_wgpu" and ext_wgpu_dir is not None:
                        cand_exe = ext_wgpu_dir / f"{k}.exe"
                        bin_path = cand_exe if cand_exe.is_file() else (ext_wgpu_dir / k)
                    else:
                        bin_path = crate_targets[lang] / "release" / k
                    env = cuda_env if lang == "rust_cuda" else None
                    res = benchmark_cmd([str(bin_path)], args.warmup, args.runs, env=env, is_gpu=(lang != "rust_cpu"))
                    lang_results[lang] = res
                else:
                    lang_results[lang] = {"status": "skipped", "reason": builds.get(lang, (False, 0.0, "build fail"))[2][:80]}
            else:
                script = scripts_dir / lang / f"{k}.py"
                if gpu_py is not None and script.is_file():
                    res = benchmark_cmd([str(gpu_py), str(script)], max(1, args.warmup), args.runs, env=py_env, is_gpu=True)
                    lang_results[lang] = res
                else:
                    lang_results[lang] = {"status": "skipped", "reason": "venv lab02_gpu ou script manquant"}

            info = lang_results[lang]
            if info.get("status") == "ok":
                telem = info.get("telemetry")
                t_str = f" | {telem['temp_c']:.0f}°C {telem['power_w']:.0f}W" if telem else ""
                print(
                    f"  {LANG_SHORT[lang]:10s}: kernel={info['kernel_ms']['median']:8.3f} ms | "
                    f"e2e={info['e2e_ms']['median']:7.2f} ms | {info['metric_val']:7.2f} {info['metric_name']} | "
                    f"wall={info['wall_ms']['median']:6.1f} ms{t_str}"
                )
            else:
                print(f"  {LANG_SHORT[lang]:10s}: SKIP ({info.get('reason')})")

        val_ok, max_rel, ref_chk = validate_checksums(lang_results, ex["fp_tol"])
        if not val_ok:
            any_err = True
            print(f"  [!] ECHEC VALIDATION (max_rel={max_rel:.2e})")
            for l, info in lang_results.items():
                if info.get("status") == "ok":
                    print(f"      {l}: {info['checksum']}")
        else:
            print(f"  [OK] Validation conforme (max_rel={max_rel:.2e} | ref={ref_chk})")

        ok_langs = {l: info for l, info in lang_results.items() if info.get("status") == "ok"}
        w_kernel = LANG_SHORT[min(ok_langs, key=lambda l: ok_langs[l]["kernel_ms"]["median"])] if ok_langs else "—"
        w_e2e = LANG_SHORT[min(ok_langs, key=lambda l: ok_langs[l]["e2e_ms"]["median"])] if ok_langs else "—"
        best_l = max(ok_langs, key=lambda l: ok_langs[l]["metric_val"]) if ok_langs else None
        best_metric = f"{ok_langs[best_l]['metric_val']:.2f} {ok_langs[best_l]['metric_name']}" if best_l else "—"

        results["exercises"][k] = {
            "id": ex["id"],
            "title": ex["title"],
            "params": ex["params"],
            "checksum": ref_chk,
            "validation_ok": val_ok,
            "max_rel_err": max_rel,
            "winner_kernel": w_kernel,
            "winner_e2e": w_e2e,
            "best_metric": best_metric,
            "languages": lang_results,
        }

    json_str = json.dumps(results, indent=2, ensure_ascii=False)
    if args.output_json:
        out_path = Path(args.output_json).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json_str, encoding="utf-8")
        print(f"\n[JSON] Sauvegardé (mode isolé, Resultats/ préservé) : {out_path}")
    else:
        out_path = results_dir / args.out_json
        out_path.write_text(json_str, encoding="utf-8")
        (history_dir / f"bench_{now.strftime('%Y%m%d_%H%M%S')}.json").write_text(json_str, encoding="utf-8")
        print(f"\n[JSON] Sauvegardé : {out_path}")

    if not args.no_update_md:
        update_markdown_files(project_dir, results)
        print("[Obsidian] Fiches exercices et Dashboard Projet LAB-02 mis à jour.")

    return 1 if any_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
