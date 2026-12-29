#!/usr/bin/env python3
"""
Orchestrateur de benchmarks LAB-04 : Architectures de Réseaux de Neurones & Constellation sLLM.
Compare Python+ (NumPy/SciPy/Numba), Rust natif (-C target-cpu=native + Rayon)
et Rattle (proved-o3, Simd<f32, 8>, std::thread) en mode MT (8T) et 1T (référence).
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
    # F1 — Denses & Représentations
    {
        "id": "EX01",
        "famille_code": "F1",
        "famille": "F1 — Denses & Représentations",
        "tag": "exo/lab04-f1-dense",
        "key": "ex01_resmlp",
        "title": "ResMLP / SwiGLU + RMSNorm",
        "role": "Routeur / Classifieur rapide",
        "train": True,
        "params": "4 blocs d=256 h=512 · 64×B1 + B64 + 8 steps AdamW",
        "md_file": "EX01 - ResMLP SwiGLU & RMSNorm.md",
    },
    {
        "id": "EX02",
        "famille_code": "F1",
        "famille": "F1 — Denses & Représentations",
        "tag": "exo/lab04-f1-dense",
        "key": "ex02_vae",
        "title": "Autoencodeur Variationnel (VAE)",
        "role": "Compression d'embeddings & OOD",
        "train": True,
        "params": "256→128→32→128→256 · ELBO+KL · 64×B1 + B64 + 8 steps",
        "md_file": "EX02 - Autoencodeur Variationnel VAE.md",
    },
    {
        "id": "EX03",
        "famille_code": "F1",
        "famille": "F1 — Denses & Représentations",
        "tag": "exo/lab04-f1-dense",
        "key": "ex03_kan",
        "title": "KAN (Kolmogorov-Arnold B-Splines)",
        "role": "Régression scientifique / symbolique",
        "train": True,
        "params": "32→32→16→8 · B-splines deg 3 G=8 · 64×B1 + B64 + 6 steps",
        "md_file": "EX03 - KAN Kolmogorov-Arnold Network.md",
    },
    {
        "id": "EX04",
        "famille_code": "F1",
        "famille": "F1 — Denses & Représentations",
        "tag": "exo/lab04-f1-dense",
        "key": "ex04_hopfield_rbf",
        "title": "Modern Continuous Hopfield & RBF",
        "role": "Mémoire associative & routage sémantique",
        "train": False,
        "params": "M=512 motifs d=128 · 4 iters β-softmax + RBF · 64×B1 + B64",
        "md_file": "EX04 - Modern Hopfield & RBF Network.md",
    },
    # F2 — Convolutions & Spatial
    {
        "id": "EX05",
        "famille_code": "F2",
        "famille": "F2 — Convolutions & Spatial",
        "tag": "exo/lab04-f2-conv",
        "key": "ex05_tcn_conv1d",
        "title": "TCN (Causal Dilated Conv1D)",
        "role": "Encodeur audio / signaux / byte-level",
        "train": True,
        "params": "4 blocs dilations 1,2,4,8 C=64 L=256 · 32×B1 + B16 + 4 steps",
        "md_file": "EX05 - TCN Causal Dilated Conv1D.md",
    },
    {
        "id": "EX06",
        "famille_code": "F2",
        "famille": "F2 — Convolutions & Spatial",
        "tag": "exo/lab04-f2-conv",
        "key": "ex06_cnn2d_convnext",
        "title": "CNN 2D Moderne (Depthwise-Separable / ConvNeXt)",
        "role": "Encodeur vision edge / OCR",
        "train": True,
        "params": "32×32×3 → 3 stages DW3×3+PW1×1 · 32×B1 + B16 + 4 steps",
        "md_file": "EX06 - CNN 2D Moderne Depthwise-Separable.md",
    },
    {
        "id": "EX07",
        "famille_code": "F2",
        "famille": "F2 — Convolutions & Spatial",
        "tag": "exo/lab04-f2-conv",
        "key": "ex07_unet2d",
        "title": "U-Net 2D (Encodeur-Décodeur Skip Connections)",
        "role": "Segmentation & débruitage spatial",
        "train": False,
        "params": "32×32 · 3 niveaux 16→32→64 + Bilinear Up · 16×B1 + B8",
        "md_file": "EX07 - U-Net 2D Skip Connections.md",
    },
    # F3 — Récurrents & État O(1)
    {
        "id": "EX08",
        "famille_code": "F3",
        "famille": "F3 — Récurrents & État O(1)",
        "tag": "exo/lab04-f3-recurrent",
        "key": "ex08_gru",
        "title": "GRU (2 couches + BPTT)",
        "role": "Agent streaming état O(1)",
        "train": True,
        "params": "2 couches d=192 L=64 · 32×B1 + B16 + BPTT 4 steps L=32",
        "md_file": "EX08 - GRU 2 Couches & BPTT.md",
    },
    {
        "id": "EX09",
        "famille_code": "F3",
        "famille": "F3 — Récurrents & État O(1)",
        "tag": "exo/lab04-f3-recurrent",
        "key": "ex09_lstm",
        "title": "LSTM (2 couches, 4 portes + BPTT)",
        "role": "Mémoire séquentielle longue classique",
        "train": True,
        "params": "2 couches d=192 L=64 · 32×B1 + B16 + BPTT 4 steps L=32",
        "md_file": "EX09 - LSTM 2 Couches & BPTT.md",
    },
    {
        "id": "EX10",
        "famille_code": "F3",
        "famille": "F3 — Récurrents & État O(1)",
        "tag": "exo/lab04-f3-recurrent",
        "key": "ex10_rwkv",
        "title": "RWKV (Linear Attention Time-Mix + Channel-Mix)",
        "role": "Micro-sLLM génératif mémoire constante",
        "train": False,
        "params": "4 couches d=256 · 64 tok B1 + B16×L32",
        "md_file": "EX10 - RWKV Time-Mix & Channel-Mix.md",
    },
    # F4 — State Space & Long Contexte
    {
        "id": "EX11",
        "famille_code": "F4",
        "famille": "F4 — State Space & Long Contexte",
        "tag": "exo/lab04-f4-ssm",
        "key": "ex11_mamba_ssm",
        "title": "Mamba (Selective SSM S6)",
        "role": "Flux & documents longs sub-quadratiques",
        "train": False,
        "params": "4 couches d=256 d_inner=512 N=16 · 64 pas B1 + B8×L128",
        "md_file": "EX11 - Mamba Selective SSM S6.md",
    },
    {
        "id": "EX12",
        "famille_code": "F4",
        "famille": "F4 — State Space & Long Contexte",
        "tag": "exo/lab04-f4-ssm",
        "key": "ex12_hyena_fft",
        "title": "Hyena / Long-Conv FFT",
        "role": "Filtrage spectral contexte long O(L log L)",
        "train": False,
        "params": "4 couches d=128 L=1024 Radix-2 FFT · 16×B1 + B8×L1024",
        "md_file": "EX12 - Hyena Long-Conv FFT.md",
    },
    # F5 — Transformers & Routage
    {
        "id": "EX13",
        "famille_code": "F5",
        "famille": "F5 — Transformers & Routage",
        "tag": "exo/lab04-f5-transformer",
        "key": "ex13_transformer_encoder",
        "title": "Transformer Encodeur (BERT / MiniLM + LoRA)",
        "role": "Embeddings RAG & classifieur d'intention",
        "train": True,
        "params": "4 couches d=256 4H L=128 · 32×B1 + B16 + LoRA r=8 (6 steps)",
        "md_file": "EX13 - Transformer Encodeur BERT & LoRA.md",
    },
    {
        "id": "EX14",
        "famille_code": "F5",
        "famille": "F5 — Transformers & Routage",
        "tag": "exo/lab04-f5-transformer",
        "key": "ex14_transformer_decoder",
        "title": "Transformer Décodeur sLLM (GQA + RoPE + KV-Cache + LoRA)",
        "role": "Micro-sLLM génératif spécialiste",
        "train": True,
        "params": "4 couches d=256 8Q/2KV · Prefill 64 + 64 tok + B8 + LoRA r=8",
        "md_file": "EX14 - Transformer Decodeur GQA RoPE KV-Cache.md",
    },
    {
        "id": "EX15",
        "famille_code": "F5",
        "famille": "F5 — Transformers & Routage",
        "tag": "exo/lab04-f5-transformer",
        "key": "ex15_sparse_moe",
        "title": "Sparse MoE (Mixture-of-Experts Top-2)",
        "role": "Routage conditionnel dynamique d'experts",
        "train": True,
        "params": "4 couches d=256 8 experts Top-2 · 64×B1 + B32×16 + Train 4 steps",
        "md_file": "EX15 - Sparse MoE Top-2 Routing.md",
    },
    {
        "id": "EX16",
        "famille_code": "F5",
        "famille": "F5 — Transformers & Routage",
        "tag": "exo/lab04-f5-transformer",
        "key": "ex16_perceiver_cross_attn",
        "title": "Cross-Attention / Perceiver IO",
        "role": "Compression de contexte & fusion multimodale",
        "train": False,
        "params": "L_in=512 → M=32 latents d=192 4H · 32×B1 + B16",
        "md_file": "EX16 - Cross-Attention & Perceiver IO.md",
    },
    # F6 — Graphes & Relationnel
    {
        "id": "EX17",
        "famille_code": "F6",
        "famille": "F6 — Graphes & Relationnel",
        "tag": "exo/lab04-f6-graph",
        "key": "ex17_gnn_gcn_sage",
        "title": "GNN (GCN + GraphSAGE CSR)",
        "role": "Knowledge-Graph RAG & analyse AST/code",
        "train": True,
        "params": "3 couches V=4096 E=49k d=64 · 64 ego B1 + Full + 8 epochs AdamW",
        "md_file": "EX17 - GNN GCN & GraphSAGE CSR.md",
    },
    {
        "id": "EX18",
        "famille_code": "F6",
        "famille": "F6 — Graphes & Relationnel",
        "tag": "exo/lab04-f6-graph",
        "key": "ex18_gat",
        "title": "GAT (Graph Attention Network)",
        "role": "Raisonnement relationnel pondéré sur graphes",
        "train": False,
        "params": "2 couches 4H V=2048 E=24.5k d=64 · 64 req B1 + Full CSR",
        "md_file": "EX18 - GAT Graph Attention Network.md",
    },
    # F7 — Edge, Basse Précision & Spécialisés
    {
        "id": "EX19",
        "famille_code": "F7",
        "famille": "F7 — Edge, Basse Précision & Spécialisés",
        "tag": "exo/lab04-f7-edge",
        "key": "ex19_bitnet_q4",
        "title": "BitNet 1.58-bit ({-1,0,+1}) & INT4 Q4_0",
        "role": "Micro-sLLM CPU ultra-sobre",
        "train": False,
        "params": "4 couches d=512 h=1024 bit-packé · 64 tok B1 + B32",
        "md_file": "EX19 - BitNet 1.58-bit & INT4 Q4_0.md",
    },
    {
        "id": "EX20",
        "famille_code": "F7",
        "famille": "F7 — Edge, Basse Précision & Spécialisés",
        "tag": "exo/lab04-f7-edge",
        "key": "ex20_snn_lif",
        "title": "SNN (Spiking Neural Network LIF événementiel)",
        "role": "Détecteur événementiel & garde-fou creux",
        "train": False,
        "params": "256→512→256→16 T=64 ~10% spikes · 64×B1 + B32",
        "md_file": "EX20 - SNN Spiking Neural Network LIF.md",
    },
    {
        "id": "EX21",
        "famille_code": "F7",
        "famille": "F7 — Edge, Basse Précision & Spécialisés",
        "tag": "exo/lab04-f7-edge",
        "key": "ex21_flow_matching",
        "title": "Diffusion / Flow Matching Latent (Rectified Flow)",
        "role": "Raffinement latent & génération itérative",
        "train": True,
        "params": "d=256 t-cond · 20 pas Heun ODE · 32×B1 + B32 + 6 steps Train",
        "md_file": "EX21 - Diffusion & Flow Matching Latent.md",
    },
    {
        "id": "EX22",
        "famille_code": "F7",
        "famille": "F7 — Edge, Basse Précision & Spécialisés",
        "tag": "exo/lab04-f7-edge",
        "key": "ex22_neural_ode_ltc",
        "title": "Neural ODE / Liquid NN (LTC / RK4)",
        "role": "Séries irrégulières & contrôle agents",
        "train": False,
        "params": "d=128 intégration RK4 32 pas Δt irréguliers · 64×B1 + B32",
        "md_file": "EX22 - Neural ODE & Liquid Neural Network.md",
    },
    {
        "id": "EX23",
        "famille_code": "F7",
        "famille": "F7 — Edge, Basse Précision & Spécialisés",
        "tag": "exo/lab04-f7-edge",
        "key": "ex23_ntm_memory",
        "title": "Neural Turing Machine / Mémoire Épisodique",
        "role": "Scratchpad & mémoire épisodique sLLM",
        "train": False,
        "params": "256 slots×128 cosinus+erase/add · 64 pas B1 + B16×32",
        "md_file": "EX23 - NTM Memoire Episodique Differentielle.md",
    },
    # F8 — Intégrateur Constellation sLLM
    {
        "id": "EX24",
        "famille_code": "F8",
        "famille": "F8 — Intégrateur Constellation sLLM",
        "tag": "exo/lab04-f8-constellation",
        "key": "ex24_constellation_sllm",
        "title": "Constellation sLLM Bout-en-Bout (6 Micro-Modèles)",
        "role": "Pipeline complet multi-modèles + Hybride",
        "train": False,
        "params": "32 req → Routeur→Encodeur→4 Experts(BitNet/Mamba/GNN/GQA)→Vérif",
        "md_file": "EX24 - Constellation sLLM Bout-en-Bout.md",
    },
]

RESULT_RE = re.compile(
    r"RESULT\|exercise=(?P<exercise>[^|]+)\|lang=(?P<lang>[^|]+)\|mode=(?P<mode>[^|]+)\|elapsed_ms=(?P<elapsed>[0-9.]+)\|checksum=(?P<checksum>\S+)"
)
EXTRA_RE = re.compile(r"^EXTRA\|(.*)$", re.MULTILINE)


def ensure_paths() -> None:
    extra = [str(Path.home() / ".cargo" / "bin"), str(Path.home() / ".local" / "bin")]
    cur = os.environ.get("PATH", "").split(os.pathsep)
    for p in reversed(extra):
        if os.path.isdir(p) and p not in cur:
            cur.insert(0, p)
    os.environ["PATH"] = os.pathsep.join(cur)


def detect_pyplus(user_arg: str | None = None) -> tuple[Path, str]:
    cands: list[Path] = []
    if user_arg:
        cands.append(Path(user_arg).expanduser())
    for env_k in ("LAB04_PYPLUS_PYTHON", "LAB01_PYPLUS_PYTHON"):
        v = os.environ.get(env_k)
        if v:
            cands.append(Path(v).expanduser())
    repo_root = Path(__file__).resolve().parents[3]
    venv_rel = Path("Scripts") / "python.exe" if platform.system() == "Windows" else Path("bin") / "python"
    cands.extend([
        repo_root / ".venv" / venv_rel,
        Path.home() / ".venvs" / "lab01_pyplus" / venv_rel,
        Path(sys.executable),
    ])
    for cand in cands:
        if cand.is_file():
            try:
                ver = subprocess.check_output(
                    [
                        str(cand),
                        "-c",
                        "import numpy, scipy, numba; print(f'NumPy {numpy.__version__} · SciPy {scipy.__version__} · Numba {numba.__version__}')",
                    ],
                    text=True,
                    stderr=subprocess.DEVNULL,
                ).strip()
                if ver:
                    return cand, ver
            except Exception:
                continue
    raise RuntimeError("Venv Python+ (numpy, scipy, numba) introuvable. Utiliser --pyplus-python ou `uv sync --extra cpu`.")


def get_env_for_run(lang: str, n_threads: int) -> dict[str, str]:
    env = dict(os.environ)
    env["LAB04_THREADS"] = str(n_threads)
    if lang == "python_plus":
        cache_dir = Path.home() / ".cache" / "lab04_numba"
        cache_dir.mkdir(parents=True, exist_ok=True)
        env["NUMBA_CACHE_DIR"] = str(cache_dir)
        env["OPENBLAS_NUM_THREADS"] = str(n_threads)
        env["OMP_NUM_THREADS"] = str(n_threads)
        env["MKL_NUM_THREADS"] = str(n_threads)
        env["NUMBA_NUM_THREADS"] = str(n_threads)
    return env


def parse_validation(chk: str) -> tuple[str, list[float]]:
    parts = dict(item.split("=", 1) for item in chk.split(",") if "=" in item)
    exact = parts.get("exact", chk)
    vals = []
    for k in ("v0", "v1", "v2"):
        if k in parts:
            vals.append(float(parts[k]))
    return exact, vals


def validate_checksums(entries: dict[str, str]) -> tuple[bool, str]:
    if not entries:
        return False, "aucune mesure"
    parsed = {k: parse_validation(v) for k, v in entries.items()}
    ref_key = next(iter(parsed))
    ref_exact, ref_vals = parsed[ref_key]
    for k, (ex, vals) in parsed.items():
        if ex != ref_exact:
            return False, f"exact mismatch ({ref_key}={ref_exact} vs {k}={ex})"
        if len(vals) != len(ref_vals):
            return False, f"vector len mismatch ({ref_key} vs {k})"
        for idx, (a, b) in enumerate(zip(ref_vals, vals)):
            if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
                return False, f"NaN/Inf in {k} v{idx}"
            tol = max(2e-3, 1e-2 * max(abs(a), abs(b)))
            if abs(a - b) > tol:
                return False, f"v{idx} mismatch ({ref_key}={a:.5f} vs {k}={b:.5f}, diff={abs(a-b):.5f} > tol={tol:.5f})"
    return True, f"exact={ref_exact}"


def sync_rattle_workspace(rattle_src: Path, keys: list[str]) -> Path:
    ws = Path.home() / ".cache" / "lab04_rattle_ws"
    ws.mkdir(parents=True, exist_ok=True)
    for fn in ("MODULE.bazel", ".bazelrc", ".bazelversion"):
        src_f = rattle_src / fn
        if src_f.is_file():
            shutil.copy2(src_f, ws / fn)
    needed_dirs = ["nn_common"] + keys
    for dname in needed_dirs:
        src_d = rattle_src / dname
        if not src_d.is_dir():
            continue
        dst_d = ws / dname
        if dst_d.exists():
            shutil.rmtree(dst_d)
        shutil.copytree(src_d, dst_d)
    return ws


def build_rust_bins(rust_dir: Path, keys: list[str]) -> tuple[bool, float, Path, str]:
    target_dir = Path.home() / ".cache" / "lab04_rust_target"
    target_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = str(target_dir)
    env["RUSTFLAGS"] = "-C target-cpu=native"
    cmd = ["cargo", "build", "--release"]
    for k in keys:
        cmd.extend(["--bin", k])
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=rust_dir, env=env, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        return False, elapsed, target_dir, (proc.stderr or proc.stdout).strip()
    return True, elapsed, target_dir, "OK"


def build_rattle_bins(
    rattle_src: Path,
    rattle_repo: Path,
    keys: list[str],
    rattle_mode: str,
) -> tuple[bool, float, dict[str, Path], str]:
    ws = sync_rattle_workspace(rattle_src, keys)
    suffix = "_unproved" if rattle_mode == "unproved-o3" else ""
    targets = [f"//{k}:{k}{suffix}" for k in keys]
    cmd = ["bazel", "build", f"--override_module=rattle={rattle_repo}", *targets]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ws, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        return False, elapsed, {}, (proc.stderr or proc.stdout).strip()
    bins: dict[str, Path] = {}
    for k in keys:
        tname = f"{k}{suffix}"
        cand = ws / "bazel-bin" / k / tname
        if not cand.is_file():
            matches = [m for m in (ws / "bazel-bin" / k).glob(f"{tname}*") if m.is_file() and os.access(m, os.X_OK)]
            if matches:
                cand = matches[0]
        if cand.is_file():
            bins[k] = cand
    if len(bins) != len(keys):
        return False, elapsed, bins, f"Binaires manquants: {set(keys) - set(bins)}"
    return True, elapsed, bins, "OK"


def run_once(cmd: list[str], env: dict[str, str]) -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    if platform.system() == "Linux" and Path("/usr/bin/time").is_file():
        proc = subprocess.run(
            ["/usr/bin/time", "-f", "MAXRSS=%M", *cmd],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        rm = re.search(r"MAXRSS=(\d+)", proc.stderr)
        rss_mb = int(rm.group(1)) / 1024.0 if rm else 0.0
    else:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        rss_mb = 0.0
    wall_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    m = RESULT_RE.search(proc.stdout)
    if not m:
        raise RuntimeError(f"Sortie RESULT introuvable pour {cmd}:\n{proc.stdout}\n{proc.stderr}")
    extra: dict[str, Any] = {}
    em = EXTRA_RE.search(proc.stdout)
    if em:
        for part in em.group(1).strip().split("|"):
            if "=" in part:
                ek, ev = part.split("=", 1)
                try:
                    extra[ek.strip()] = float(ev.strip())
                except ValueError:
                    extra[ek.strip()] = ev.strip()
    return {
        "compute_ms": float(m.group("elapsed")),
        "wall_ms": wall_ms,
        "rss_mb": rss_mb,
        "checksum": m.group("checksum"),
        "extra": extra,
    }


def benchmark_target(cmd: list[str], env: dict[str, str], warmup: int, runs: int) -> dict[str, Any]:
    for _ in range(warmup):
        run_once(cmd, env)
    comp, wall, rss = [], [], []
    extras: dict[str, list[Any]] = {}
    chk_last = ""
    for _ in range(runs):
        r = run_once(cmd, env)
        comp.append(r["compute_ms"])
        wall.append(r["wall_ms"])
        rss.append(r["rss_mb"])
        chk_last = r["checksum"]
        for ek, ev in r["extra"].items():
            extras.setdefault(ek, []).append(ev)
    med_c = statistics.median(comp)
    med_w = statistics.median(wall)
    med_rss = statistics.median(rss)
    extra_med: dict[str, Any] = {}
    for ek, vals in extras.items():
        if all(isinstance(v, (int, float)) for v in vals):
            extra_med[ek] = round(statistics.median(vals), 3)
        else:
            extra_med[ek] = vals[-1]
    return {
        "status": "ok",
        "median_ms": round(med_c, 3),
        "min_ms": round(min(comp), 3),
        "max_ms": round(max(comp), 3),
        "stdev_ms": round(statistics.stdev(comp), 3) if len(comp) > 1 else 0.0,
        "wall_ms": round(med_w, 3),
        "startup_ms": round(max(0.0, med_w - med_c), 3),
        "max_rss_mb": round(med_rss, 2),
        "checksum": chk_last,
        "extra": extra_med,
    }


def fmt_lang(code: str) -> str:
    return {"python_plus": "Python+", "rust": "Rust", "rattle": "Rattle"}.get(code, code)


def recommend_sllm(ex_res: dict[str, Any]) -> str:
    mt = ex_res.get("mt", {})
    avail = {l: mt[l]["median_ms"] for l in ("python_plus", "rust", "rattle") if l in mt and mt[l].get("status") == "ok"}
    if not avail:
        return "—"
    fastest = min(avail, key=avail.get)
    # Si Rattle est dans les 15 % du plus rapide, sa sobriété RAM + preuve AnTT lui donnent un gros atout edge
    if "rattle" in avail and avail["rattle"] <= avail[fastest] * 1.15 and mt["rattle"].get("proved", False):
        return "Rattle" if fastest == "rattle" else f"{fmt_lang(fastest)} / Rattle"
    return fmt_lang(fastest)


def update_exercise_md(project_dir: Path, ex_meta: dict[str, Any], ex_res: dict[str, Any], env_info: dict[str, Any]) -> None:
    md_path = project_dir / "Exercices" / ex_meta["md_file"]
    mt = ex_res.get("mt", {})
    t1 = ex_res.get("1t", {})

    def g(mode_dict: dict, lang: str, field: str) -> Any:
        return mode_dict.get(lang, {}).get(field)

    def gex(mode_dict: dict, lang: str, field: str) -> Any:
        return mode_dict.get(lang, {}).get("extra", {}).get(field)

    avail_mt = {l: mt[l]["median_ms"] for l in ("python_plus", "rust", "rattle") if l in mt and mt[l].get("status") == "ok"}
    avail_1t = {l: t1[l]["median_ms"] for l in ("python_plus", "rust", "rattle") if l in t1 and t1[l].get("status") == "ok"}
    win_mt = fmt_lang(min(avail_mt, key=avail_mt.get)) if avail_mt else ""
    win_1t = fmt_lang(min(avail_1t, key=avail_1t.get)) if avail_1t else ""
    reco = recommend_sllm(ex_res)
    proved = bool(mt.get("rattle", {}).get("proved", False) or t1.get("rattle", {}).get("proved", False))
    valid_ok = bool(ex_res.get("validation_ok", False))
    today = dt.date.today().isoformat()

    def yaml_num(v: Any) -> str:
        return f"{v}" if v is not None else ""

    rows_mt = []
    for lang, label in (
        ("python_plus", f"**Python+** (`{env_info.get('pyplus_ver', 'NumPy/SciPy/Numba')}`)"),
        ("rust", f"**Rust** (`{env_info.get('rust_ver', 'rustc')}`, `target-cpu=native` + Rayon)"),
        ("rattle", f"**Rattle** (`{'proved-o3 AnTT' if proved else 'unproved-o3'}`, `Simd<f32,8>`)"),
    ):
        d_mt = mt.get(lang)
        d_1t = t1.get(lang)
        if not d_mt and not d_1t:
            continue
        m_mt = f"**{d_mt['median_ms']:.2f}**" if d_mt else "—"
        m_1t = f"{d_1t['median_ms']:.2f}" if d_1t else "—"
        sc = f"{d_1t['median_ms'] / d_mt['median_ms']:.2f}×" if (d_mt and d_1t and d_mt["median_ms"] > 0) else "—"
        p50 = f"{d_mt['extra'].get('b1_p50_us', 0):.1f}" if d_mt else "—"
        p99 = f"{d_mt['extra'].get('b1_p99_us', 0):.1f}" if d_mt else "—"
        bat = f"{d_mt['extra'].get('batch_ms', 0):.2f}" if d_mt else "—"
        trn = f"{d_mt['extra'].get('train_ms', 0):.2f}" if (d_mt and ex_meta["train"]) else "—"
        boot = f"{d_mt['startup_ms']:.1f}" if d_mt else "—"
        rss = f"{d_mt['max_rss_mb']:.2f}" if d_mt else "—"
        rows_mt.append(f"| {label} | {m_mt} | {m_1t} | {sc} | {p50} / {p99} | {bat} | {trn} | {boot} | {rss} |")

    table_md = "\n".join(
        [
            "| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *rows_mt,
            "",
            f"> [!{'check' if valid_ok else 'warning'}] Validation numérique & discrète ({'✅ CONFORME' if valid_ok else '⚠️ ÉCART'})",
            f"> {ex_res.get('validation_msg', '')} · Machine : `{env_info.get('cpu', '')}` (`{env_info.get('os', '')}`, `8T` vs `1T`, mesuré le `{today}`).",
        ]
    )

    if not md_path.is_file():
        fm = f"""---
type: exercice-lab04
projet: LAB-04
famille: {ex_meta['famille']}
famille_code: {ex_meta['famille_code']}
exercice_id: {ex_meta['id']}
titre: {ex_meta['title']}
role_constellation: {ex_meta['role']}
inclut_training: {'true' if ex_meta['train'] else 'false'}
statut: complet
parametres: "{ex_meta['params']}"
pyplus_mt_ms: {yaml_num(g(mt, 'python_plus', 'median_ms'))}
rust_mt_ms: {yaml_num(g(mt, 'rust', 'median_ms'))}
rattle_mt_ms: {yaml_num(g(mt, 'rattle', 'median_ms'))}
pyplus_1t_ms: {yaml_num(g(t1, 'python_plus', 'median_ms'))}
rust_1t_ms: {yaml_num(g(t1, 'rust', 'median_ms'))}
rattle_1t_ms: {yaml_num(g(t1, 'rattle', 'median_ms'))}
pyplus_b1_p99_us: {yaml_num(gex(mt, 'python_plus', 'b1_p99_us'))}
rust_b1_p99_us: {yaml_num(gex(mt, 'rust', 'b1_p99_us'))}
rattle_b1_p99_us: {yaml_num(gex(mt, 'rattle', 'b1_p99_us'))}
pyplus_rss_mb: {yaml_num(g(mt, 'python_plus', 'max_rss_mb'))}
rust_rss_mb: {yaml_num(g(mt, 'rust', 'max_rss_mb'))}
rattle_rss_mb: {yaml_num(g(mt, 'rattle', 'max_rss_mb'))}
pyplus_startup_ms: {yaml_num(g(mt, 'python_plus', 'startup_ms'))}
rust_startup_ms: {yaml_num(g(mt, 'rust', 'startup_ms'))}
rattle_startup_ms: {yaml_num(g(mt, 'rattle', 'startup_ms'))}
gagnant_mt: "{win_mt}"
gagnant_1t: "{win_1t}"
langage_recommande_sllm: "{reco}"
rattle_proved: {'true' if proved else 'false'}
validation_ok: {'true' if valid_ok else 'false'}
date_mesure: {today}
tags:
  - {ex_meta['tag']}
  - lab
  - lab04
  - benchmark
  - exercice
  - architectures-nn
  - constellation-sllm
---

# 🧠 {ex_meta['id']} — {ex_meta['title']}

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `{ex_meta['famille']}`
- **Rôle cible Constellation sLLM** : **{ex_meta['role']}**
- **Paramètres & charge mesurée** : `{ex_meta['params']}`
- **Entraînement / Fine-tuning inclus** : `{'Oui' if ex_meta['train'] else 'Non (inférence dédiée)'}`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

{table_md}

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->

- **Gagnant Conditions Réelles (`MT`)** : **{win_mt}** · **Référence `1T`** : **{win_1t}**
- **Recommandation Constellation sLLM** : **{reco}** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).

<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/{ex_meta['key']}.py`
- **Rust** : `Scripts/rust/src/bin/{ex_meta['key']}.rs`
- **Rattle** : `Scripts/rattle/{ex_meta['key']}/src/main.rt` (`BUILD.bazel`)
"""
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(fm, encoding="utf-8")
    else:
        txt = md_path.read_text(encoding="utf-8")
        updates = {
            "statut": "complet",
            "pyplus_mt_ms": yaml_num(g(mt, "python_plus", "median_ms")),
            "rust_mt_ms": yaml_num(g(mt, "rust", "median_ms")),
            "rattle_mt_ms": yaml_num(g(mt, "rattle", "median_ms")),
            "pyplus_1t_ms": yaml_num(g(t1, "python_plus", "median_ms")),
            "rust_1t_ms": yaml_num(g(t1, "rust", "median_ms")),
            "rattle_1t_ms": yaml_num(g(t1, "rattle", "median_ms")),
            "pyplus_b1_p99_us": yaml_num(gex(mt, "python_plus", "b1_p99_us")),
            "rust_b1_p99_us": yaml_num(gex(mt, "rust", "b1_p99_us")),
            "rattle_b1_p99_us": yaml_num(gex(mt, "rattle", "b1_p99_us")),
            "pyplus_rss_mb": yaml_num(g(mt, "python_plus", "max_rss_mb")),
            "rust_rss_mb": yaml_num(g(mt, "rust", "max_rss_mb")),
            "rattle_rss_mb": yaml_num(g(mt, "rattle", "max_rss_mb")),
            "pyplus_startup_ms": yaml_num(g(mt, "python_plus", "startup_ms")),
            "rust_startup_ms": yaml_num(g(mt, "rust", "startup_ms")),
            "rattle_startup_ms": yaml_num(g(mt, "rattle", "startup_ms")),
            "gagnant_mt": f'"{win_mt}"',
            "gagnant_1t": f'"{win_1t}"',
            "langage_recommande_sllm": f'"{reco}"',
            "rattle_proved": "true" if proved else "false",
            "validation_ok": "true" if valid_ok else "false",
            "date_mesure": today,
        }
        for k, v in updates.items():
            txt = re.sub(rf"(?m)^{k}:.*$", f"{k}: {v}", txt)
        txt = re.sub(
            r"<!-- BENCH_TABLE_START -->.*?<!-- BENCH_TABLE_END -->",
            f"<!-- BENCH_TABLE_START -->\n\n{table_md}\n\n<!-- BENCH_TABLE_END -->",
            txt,
            flags=re.DOTALL,
        )
        md_path.write_text(txt, encoding="utf-8")


def update_dashboard(project_dir: Path, all_data: dict[str, Any]) -> None:
    dash = project_dir / "00 - Dashboard Projet.md"
    if not dash.is_file():
        return
    txt = dash.read_text(encoding="utf-8")
    ex_map = all_data.get("exercises", {})
    done_count = sum(1 for ex in EXERCISES if ex["key"] in ex_map and ex_map[ex["key"]].get("validation_ok"))
    pct = int(round(100.0 * done_count / len(EXERCISES)))
    today = dt.date.today().isoformat()

    txt = re.sub(r"(?m)^avancement:.*$", f"avancement: {pct}", txt)
    txt = re.sub(r"(?m)^date_maj:.*$", f"date_maj: {today}", txt)
    if done_count == len(EXERCISES):
        txt = re.sub(r"(?m)^statut:.*$", "statut: termine", txt)

    # Family summary table
    fam_colors = {
        "F1": "#0EA5E9", "F2": "#FB923C", "F3": "#10B981", "F4": "#2DD4BF",
        "F5": "#8B5CF6", "F6": "#F43F5E", "F7": "#FACC15", "F8": "#E879F9",
    }
    fam_order = ["F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8"]
    fam_rows = [
        "| Famille | Exercices | Validés | Victoires `MT` (`Py+` / `Rust` / `Rattle`) | Victoires `1T` (`Py+` / `Rust` / `Rattle`) | Statut |",
        "|---|---|:---:|:---:|:---:|---|",
    ]
    for fc in fam_order:
        fexs = [e for e in EXERCISES if e["famille_code"] == fc]
        fname = fexs[0]["famille"]
        ids = f"`{fexs[0]['id']}`–`{fexs[-1]['id']}`" if len(fexs) > 1 else f"`{fexs[0]['id']}`"
        val_c = 0
        w_mt = {"python_plus": 0, "rust": 0, "rattle": 0}
        w_1t = {"python_plus": 0, "rust": 0, "rattle": 0}
        for e in fexs:
            r = ex_map.get(e["key"])
            if not r:
                continue
            if r.get("validation_ok"):
                val_c += 1
            for mode, bucket in (("mt", w_mt), ("1t", w_1t)):
                md = r.get(mode, {})
                av = {l: md[l]["median_ms"] for l in ("python_plus", "rust", "rattle") if l in md and md[l].get("status") == "ok"}
                if av:
                    bucket[min(av, key=av.get)] += 1
        st = f"🟢 Terminé (`{val_c}/{len(fexs)}`)" if val_c == len(fexs) else (f"🔵 En cours (`{val_c}/{len(fexs)}`)" if val_c > 0 else f"🟡 À faire (`0/{len(fexs)}`)")
        fam_rows.append(
            f"| <span style=\"color:{fam_colors[fc]};\">●</span> **{fname}** | {ids} | {val_c}/{len(fexs)} | `{w_mt['python_plus']}` / `{w_mt['rust']}` / `{w_mt['rattle']}` | `{w_1t['python_plus']}` / `{w_1t['rust']}` / `{w_1t['rattle']}` | {st} |"
        )
    txt = re.sub(
        r"<!-- LAB04_SUMMARY_START -->.*?<!-- LAB04_SUMMARY_END -->",
        "<!-- LAB04_SUMMARY_START -->\n\n" + "\n".join(fam_rows) + "\n\n<!-- LAB04_SUMMARY_END -->",
        txt,
        flags=re.DOTALL,
    )

    # Detailed master table (compact & lisible dans Obsidian)
    short_aliases = {
        "ex01_resmlp": "ResMLP SwiGLU",
        "ex02_vae": "VAE (ELBO)",
        "ex03_kan": "KAN B-Splines",
        "ex04_hopfield_rbf": "Hopfield & RBF",
        "ex05_tcn_conv1d": "TCN Conv1D",
        "ex06_cnn2d_convnext": "CNN 2D ConvNeXt",
        "ex07_unet2d": "U-Net 2D",
        "ex08_gru": "GRU + BPTT",
        "ex09_lstm": "LSTM + BPTT",
        "ex10_rwkv": "RWKV O(1)",
        "ex11_mamba_ssm": "Mamba S6 SSM",
        "ex12_hyena_fft": "Hyena FFT",
        "ex13_transformer_encoder": "Transf. Enc + LoRA",
        "ex14_transformer_decoder": "Transf. Dec GQA",
        "ex15_sparse_moe": "Sparse MoE Top-2",
        "ex16_perceiver_cross_attn": "Perceiver IO",
        "ex17_gnn_gcn_sage": "GNN CSR + Train",
        "ex18_gat": "GAT 4-Head CSR",
        "ex19_bitnet_q4": "BitNet 1.58b / Q4",
        "ex20_snn_lif": "SNN LIF Creux",
        "ex21_flow_matching": "Flow Matching",
        "ex22_neural_ode_ltc": "Neural ODE LTC",
        "ex23_ntm_memory": "NTM Mémoire",
        "ex24_constellation_sllm": "Constellation sLLM",
    }
    res_rows = [
        "| ID | Architecture | `Py+` MT (ms) | `Rust` MT (ms) | `Rattle` MT (ms) | Gagnant `MT` | `1T` `Py+`/`Rs`/`Rt` (ms) | `B=1` P99 `Py+`/`Rs`/`Rt` (µs) | RAM `Py+`/`Rs`/`Rt` (Mo) | Proved | OK |",
        "|---|---|---:|---:|---:|---|---:|---:|---:|:---:|:---:|",
    ]
    for e in EXERCISES:
        r = ex_map.get(e["key"])
        alias = short_aliases.get(e["key"], e["title"])
        link = f"[[Exercices/{e['md_file'][:-3]}\\|{alias}]]"
        if not r:
            res_rows.append(f"| **{e['id']}** | {link} | — | — | — | — | — | — | — | — | ⏳ |")
            continue
        mt = r.get("mt", {})
        t1 = r.get("1t", {})
        av = {l: mt[l]["median_ms"] for l in ("python_plus", "rust", "rattle") if l in mt and mt[l].get("status") == "ok"}
        win_code = min(av, key=av.get) if av else ""
        def fm(d, l, bold_win=False):
            if l not in d or d[l].get("status") != "ok":
                return "—"
            s = f"{d[l]['median_ms']:.2f}"
            return f"**{s}**" if (bold_win and l == win_code) else s
        def fm1(d, l): return f"{d[l]['median_ms']:.1f}" if l in d and d[l].get("status") == "ok" else "—"
        def fp(d, l): return f"{d[l]['extra'].get('b1_p99_us', 0):.0f}" if l in d and d[l].get("status") == "ok" else "—"
        def fr(d, l): return f"{d[l]['max_rss_mb']:.1f}" if l in d and d[l].get("status") == "ok" else "—"
        win = f"**{fmt_lang(win_code)}**" if win_code else "—"
        pr = "✅" if (mt.get("rattle", {}).get("proved") or t1.get("rattle", {}).get("proved")) else "—"
        ok = "✅" if r.get("validation_ok") else "❌"
        res_rows.append(
            f"| **{e['id']}** | {link} | {fm(mt,'python_plus',True)} | {fm(mt,'rust',True)} | {fm(mt,'rattle',True)} | {win} | {fm1(t1,'python_plus')} / {fm1(t1,'rust')} / {fm1(t1,'rattle')} | {fp(mt,'python_plus')} / {fp(mt,'rust')} / {fp(mt,'rattle')} | {fr(mt,'python_plus')} / {fr(mt,'rust')} / {fr(mt,'rattle')} | {pr} | {ok} |"
        )
    txt = re.sub(
        r"<!-- LAB04_RESULTS_START -->.*?<!-- LAB04_RESULTS_END -->",
        "<!-- LAB04_RESULTS_START -->\n\n" + "\n".join(res_rows) + "\n\n<!-- LAB04_RESULTS_END -->",
        txt,
        flags=re.DOTALL,
    )
    dash.write_text(txt, encoding="utf-8")


def main() -> int:
    ensure_paths()
    parser = argparse.ArgumentParser(description="Orchestrateur LAB-04 (Python+ · Rust · Rattle)")
    parser.add_argument("--only", nargs="*", help="Clés ou IDs d'exercices (ex: ex01_resmlp EX02)")
    parser.add_argument("--family", nargs="*", help="Codes famille (ex: F1 F2)")
    parser.add_argument("--langs", nargs="*", default=["python_plus", "rust", "rattle"], choices=["python_plus", "rust", "rattle"])
    parser.add_argument("--modes", nargs="*", default=["mt", "1t"], choices=["mt", "1t"])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--rattle-repo", default=str(Path.home() / "rattle" / "rattle"))
    parser.add_argument("--rattle-mode", default="proved-o3", choices=["unproved-o3", "proved-o3"])
    parser.add_argument("--pyplus-python", type=str, default=None, help="Chemin vers l'interpréteur Python+ (NumPy/SciPy/Numba)")
    parser.add_argument("--output-json", type=str, default=None, help="Chemin JSON isolé (préserve latest_results.json et results_*.json)")
    parser.add_argument("--no-update-md", action="store_true", help="Ne pas modifier les fiches Obsidian ni le dashboard")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    project_dir = script_dir.parent
    results_dir = project_dir / "Resultats"
    results_dir.mkdir(parents=True, exist_ok=True)
    latest_path = results_dir / "latest_results.json"

    selected = EXERCISES
    if args.family:
        fset = {f.upper() for f in args.family}
        selected = [e for e in selected if e["famille_code"] in fset]
    if args.only:
        oset = {x.lower() for x in args.only}
        selected = [e for e in selected if e["key"].lower() in oset or e["id"].lower() in oset]
    if not selected:
        print("Aucun exercice sélectionné.", file=sys.stderr)
        return 1

    keys = [e["key"] for e in selected]
    py_exe: Path | None = None
    py_ver = "non demandé"
    if "python_plus" in args.langs:
        py_exe, py_ver = detect_pyplus(args.pyplus_python)
    try:
        rust_ver = subprocess.check_output(["rustc", "--version"], text=True).strip()
    except Exception:
        rust_ver = "non installé"
    cpu_name = platform.processor() or "CPU"
    if platform.system() == "Windows":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                cpu_name = out.splitlines()[0].strip()
        except Exception:
            pass
    else:
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    cpu_name = line.split(":", 1)[1].strip()
                    break
        except Exception:
            pass
    env_info = {
        "cpu": cpu_name,
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "pyplus_ver": py_ver,
        "rust_ver": rust_ver,
        "rattle_mode": args.rattle_mode,
        "mt_threads": args.threads,
        "updated_at": dt.datetime.now().isoformat(timespec="seconds"),
    }

    # Load existing results for incremental merging (only in canonical mode)
    all_data: dict[str, Any] = {"environment": env_info, "builds": {}, "exercises": {}}
    if not args.output_json and latest_path.is_file():
        try:
            all_data = json.loads(latest_path.read_text(encoding="utf-8"))
            all_data["environment"] = env_info
        except Exception:
            pass

    rust_target_dir: Path | None = None
    if "rust" in args.langs:
        print(f"[BUILD] Rust (-C target-cpu=native) pour {len(keys)} cible(s)...", flush=True)
        ok, elapsed, tdir, msg = build_rust_bins(script_dir / "rust", keys)
        if not ok:
            print(f"[ERREUR RUST BUILD]\n{msg}", file=sys.stderr)
            return 2
        rust_target_dir = tdir
        all_data.setdefault("builds", {})["rust_last_s"] = round(elapsed, 2)
        print(f"  -> OK en {elapsed:.2f} s", flush=True)

    rattle_bins: dict[str, Path] = {}
    if "rattle" in args.langs:
        print(f"[BUILD] Rattle ({args.rattle_mode}) pour {len(keys)} cible(s)...", flush=True)
        ok, elapsed, rbins, msg = build_rattle_bins(
            script_dir / "rattle", Path(args.rattle_repo), keys, args.rattle_mode
        )
        if not ok:
            print(f"[ERREUR RATTLE BUILD]\n{msg}", file=sys.stderr)
            return 3
        rattle_bins = rbins
        all_data.setdefault("builds", {})[f"rattle_{args.rattle_mode}_last_s"] = round(elapsed, 2)
        print(f"  -> OK en {elapsed:.2f} s ({args.rattle_mode})", flush=True)

    any_fail = False
    for ex in selected:
        key = ex["key"]
        print(f"\n=== {ex['id']} — {ex['title']} ({key}) ===", flush=True)
        ex_res = all_data.setdefault("exercises", {}).setdefault(key, {"id": ex["id"], "title": ex["title"], "mt": {}, "1t": {}})
        ex_res["id"] = ex["id"]
        ex_res["title"] = ex["title"]
        ex_res["famille"] = ex["famille"]

        exe_ext = ".exe" if platform.system() == "Windows" else ""
        for mode in args.modes:
            nt = args.threads if mode == "mt" else 1
            for lang in args.langs:
                if lang == "python_plus":
                    assert py_exe is not None
                    cmd = [str(py_exe), str(script_dir / "python_plus" / f"{key}.py")]
                elif lang == "rust":
                    assert rust_target_dir is not None
                    cmd = [str(rust_target_dir / "release" / f"{key}{exe_ext}")]
                else:
                    cmd = [str(rattle_bins[key])]
                env = get_env_for_run(lang, nt)
                print(f"  [{mode.upper()}] {lang:11s} ...", end=" ", flush=True)
                res = benchmark_target(cmd, env, args.warmup, args.runs)
                if lang == "rattle":
                    res["proved"] = args.rattle_mode == "proved-o3"
                ex_res.setdefault(mode, {})[lang] = res
                p99 = res["extra"].get("b1_p99_us", 0.0)
                print(
                    f"{res['median_ms']:8.2f} ms (boot {res['startup_ms']:5.1f} ms | RSS {res['max_rss_mb']:6.2f} Mo | B1 P99 {p99:6.1f} µs) | {res['checksum']}",
                    flush=True,
                )

        # Cross-validate all available runs for this exercise
        chks: dict[str, str] = {}
        for m in ("mt", "1t"):
            for l in ("python_plus", "rust", "rattle"):
                if l in ex_res.get(m, {}) and ex_res[m][l].get("status") == "ok":
                    chks[f"{l}_{m}"] = ex_res[m][l]["checksum"]
        v_ok, v_msg = validate_checksums(chks)
        ex_res["validation_ok"] = v_ok
        ex_res["validation_msg"] = v_msg
        print(f"  -> Validation: {'OK' if v_ok else 'ECHEC'} ({v_msg})", flush=True)
        if not v_ok:
            any_fail = True

        if not args.no_update_md:
            update_exercise_md(project_dir, ex, ex_res, env_info)

    if args.output_json:
        out_path = Path(args.output_json).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(all_data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[JSON] Sauvegardé (mode isolé, Resultats/ préservé) : {out_path}", flush=True)
    else:
        latest_path.write_text(json.dumps(all_data, indent=2, ensure_ascii=False), encoding="utf-8")
        (results_dir / "results_i5_10600kf_rtx_3070.json").write_text(
            json.dumps(all_data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if not args.no_update_md:
            update_dashboard(project_dir, all_data)
        print(f"\nSauvegardé dans {latest_path}" + ("." if args.no_update_md else " et dashboard mis à jour."), flush=True)
    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
