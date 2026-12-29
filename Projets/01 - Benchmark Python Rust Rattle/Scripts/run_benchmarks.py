#!/usr/bin/env python3
"""
Orchestrateur de benchmarks LAB-01 : Python vs Rust vs Rattle.

Fonctionnalites :
- Compile Rust (--release) et Rattle (Bazel o3, si disponible sous Linux/WSL2)
- Execute chaque exercice (warmup + N iterations), mesure compute_ms et wall_ms
- Verifie que les checksums sont strictement identiques entre langages
- Exporte Resultats/latest_results.json + historique horodate
- Met a jour automatiquement :
  * Les proprietes YAML et tableaux des 5 fiches dans Exercices/
  * Le Dashboard Projet (00 - Dashboard Projet.md) avec scores et graphique Mermaid
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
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

EXERCISES: list[dict[str, str]] = [
    {
        "id": "EX01",
        "serie": "Série 1 — Fondamentaux",
        "key": "ex01_sieve",
        "title": "Crible d'Ératosthène",
        "short": "EX01",
        "category": "Boucles & Mémoire",
        "params": "N = 5 000 000",
        "md_file": "EX01 - Crible d'Eratosthene.md",
        "wiki_link": r"[[Exercices/EX01 - Crible d'Eratosthene\|EX01 - Crible d'Ératosthène]]",
    },
    {
        "id": "EX02",
        "serie": "Série 1 — Fondamentaux",
        "key": "ex02_matmul",
        "title": "Multiplication de Matrices (f64)",
        "short": "EX02",
        "category": "Calcul Flottant",
        "params": "256 × 256 f64",
        "md_file": "EX02 - Multiplication de Matrices.md",
        "wiki_link": r"[[Exercices/EX02 - Multiplication de Matrices\|EX02 - Multiplication de Matrices]]",
    },
    {
        "id": "EX03",
        "serie": "Série 1 — Fondamentaux",
        "key": "ex03_sort",
        "title": "Tri Quicksort itératif",
        "short": "EX03",
        "category": "Tri & Algorithmes",
        "params": "N = 300 000 u64",
        "md_file": "EX03 - Tri Quicksort.md",
        "wiki_link": r"[[Exercices/EX03 - Tri Quicksort\|EX03 - Tri Quicksort]]",
    },
    {
        "id": "EX04",
        "serie": "Série 1 — Fondamentaux",
        "key": "ex04_montecarlo",
        "title": "Simulation Monte Carlo Pi",
        "short": "EX04",
        "category": "Calcul CPU & PRNG",
        "params": "N = 5 000 000",
        "md_file": "EX04 - Simulation Monte Carlo Pi.md",
        "wiki_link": r"[[Exercices/EX04 - Simulation Monte Carlo Pi\|EX04 - Simulation Monte Carlo Pi]]",
    },
    {
        "id": "EX05",
        "serie": "Série 1 — Fondamentaux",
        "key": "ex05_wordfreq",
        "title": "Fréquence de Mots & HashMap",
        "short": "EX05",
        "category": "Texte & Structures",
        "params": "300 000 mots",
        "md_file": "EX05 - Frequence de Mots.md",
        "wiki_link": r"[[Exercices/EX05 - Frequence de Mots\|EX05 - Fréquence de Mots]]",
    },
    {
        "id": "EX06",
        "serie": "Série 2 — Complexes & Cas limites",
        "key": "ex06_nbody",
        "title": "Simulation N-Corps 3D & Singularités",
        "short": "EX06",
        "category": "Physique & Singularités",
        "params": "32 corps × 2 000 pas",
        "md_file": "EX06 - Simulation N-Corps 3D.md",
        "wiki_link": r"[[Exercices/EX06 - Simulation N-Corps 3D\|EX06 - Simulation N-Corps 3D]]",
    },
    {
        "id": "EX07",
        "serie": "Série 2 — Complexes & Cas limites",
        "key": "ex07_bigint_crypto",
        "title": "Arithmétique 128 bits, Carmichael & Pollard-Rho",
        "short": "EX07",
        "category": "Crypto & Bornes u64::MAX",
        "params": "4 000 MR + 250 Rho",
        "md_file": "EX07 - Arithmetique 128 bits & Pollard-Rho.md",
        "wiki_link": r"[[Exercices/EX07 - Arithmetique 128 bits & Pollard-Rho\|EX07 - Arithmétique 128b & Pollard-Rho]]",
    },
    {
        "id": "EX08",
        "serie": "Série 2 — Complexes & Cas limites",
        "key": "ex08_ieee754_mandelbrot",
        "title": "Mandelbrot Profond & Torture IEEE-754",
        "short": "EX08",
        "category": "Flottants & Cas limites IEEE-754",
        "params": "200²×1k + 1,6M IEEE",
        "md_file": "EX08 - Mandelbrot & Torture IEEE-754.md",
        "wiki_link": r"[[Exercices/EX08 - Mandelbrot & Torture IEEE-754\|EX08 - Mandelbrot & Torture IEEE-754]]",
    },
    {
        "id": "EX09",
        "serie": "Série 2 — Complexes & Cas limites",
        "key": "ex09_dijkstra_pathological",
        "title": "Dijkstra sur Graphe Pathologique",
        "short": "EX09",
        "category": "Graphes & Tas Binaire",
        "params": "20k sommets × 14 src",
        "md_file": "EX09 - Dijkstra Graphe Pathologique.md",
        "wiki_link": r"[[Exercices/EX09 - Dijkstra Graphe Pathologique\|EX09 - Dijkstra Graphe Pathologique]]",
    },
    {
        "id": "EX10",
        "serie": "Série 2 — Complexes & Cas limites",
        "key": "ex10_backtrack_dp",
        "title": "Backtracking N-Reines & Levenshtein",
        "short": "EX10",
        "category": "Récursion & Prog. Dynamique",
        "params": "N=14 + DP 1200²",
        "md_file": "EX10 - Backtracking N-Reines & Levenshtein.md",
        "wiki_link": r"[[Exercices/EX10 - Backtracking N-Reines & Levenshtein\|EX10 - Backtracking N-Reines & Levenshtein]]",
    },
    {
        "id": "EX11",
        "serie": "Série 3 — Machine Learning",
        "key": "ex11_ml_logreg",
        "title": "ML — Régression Logistique (SGD L2)",
        "short": "EX11",
        "category": "ML — Modèles Linéaires",
        "params": "4k×32 × 120 ép.",
        "md_file": "EX11 - ML Regression Logistique.md",
        "wiki_link": r"[[Exercices/EX11 - ML Regression Logistique\|EX11 - ML Régression Logistique]]",
    },
    {
        "id": "EX12",
        "serie": "Série 3 — Machine Learning",
        "key": "ex12_ml_kmeans",
        "title": "ML — Clustering K-Means++",
        "short": "EX12",
        "category": "ML — Non-Supervisé",
        "params": "3200×32, K=16",
        "md_file": "EX12 - ML K-Means++.md",
        "wiki_link": r"[[Exercices/EX12 - ML K-Means++\|EX12 - ML K-Means++]]",
    },
    {
        "id": "EX13",
        "serie": "Série 3 — Machine Learning",
        "key": "ex13_ml_gbdt",
        "title": "ML — Gradient Boosted Trees (GBDT)",
        "short": "EX13",
        "category": "ML — Arbres & Tabulaire",
        "params": "2500×12, 40 arbres",
        "md_file": "EX13 - ML Gradient Boosted Trees.md",
        "wiki_link": r"[[Exercices/EX13 - ML Gradient Boosted Trees\|EX13 - ML Gradient Boosted Trees]]",
    },
    {
        "id": "EX14",
        "serie": "Série 3 — Machine Learning",
        "key": "ex14_ml_mlp_adam",
        "title": "ML — Réseau MLP + Backprop + Adam",
        "short": "EX14",
        "category": "ML — Deep Learning",
        "params": "16→48→4 × 120 ép.",
        "md_file": "EX14 - ML Reseau de Neurones MLP Adam.md",
        "wiki_link": r"[[Exercices/EX14 - ML Reseau de Neurones MLP Adam\|EX14 - ML Réseau MLP + Adam]]",
    },
    {
        "id": "EX15",
        "serie": "Série 3 — Machine Learning",
        "key": "ex15_ml_attention",
        "title": "ML — Transformer Causal Self-Attention",
        "short": "EX15",
        "category": "ML — Transformers & LLM",
        "params": "16×(T=96, d=64, 4H)",
        "md_file": "EX15 - ML Transformer Self-Attention.md",
        "wiki_link": r"[[Exercices/EX15 - ML Transformer Self-Attention\|EX15 - ML Transformer Self-Attention]]",
    },
    {
        "id": "EX16",
        "serie": "Série 4 — ML Avancé",
        "key": "ex16_ml_svm_rbf",
        "title": "ML — SVM à Noyau RBF (SMO de Platt)",
        "short": "EX16",
        "category": "ML — Méthodes à Noyaux",
        "params": "N=320, D=8, RBF SMO",
        "md_file": "EX16 - ML SVM Noyau RBF (SMO).md",
        "wiki_link": r"[[Exercices/EX16 - ML SVM Noyau RBF (SMO)\|EX16 - ML SVM Noyau RBF (SMO)]]",
    },
    {
        "id": "EX17",
        "serie": "Série 4 — ML Avancé",
        "key": "ex17_ml_pca_svd",
        "title": "ML — PCA / SVD Spectrale (Power + Déflation)",
        "short": "EX17",
        "category": "ML — Réduction Dimensionnelle",
        "params": "2400×40 → K=8 comp.",
        "md_file": "EX17 - ML PCA & Decomposition Spectrale.md",
        "wiki_link": r"[[Exercices/EX17 - ML PCA & Decomposition Spectrale\|EX17 - ML PCA / SVD Spectrale]]",
    },
    {
        "id": "EX18",
        "serie": "Série 4 — ML Avancé",
        "key": "ex18_ml_kdtree_knn",
        "title": "ML — KD-Tree Spatial + 5-NN Exact",
        "short": "EX18",
        "category": "ML — Spatial & Non-Paramétrique",
        "params": "8192 réf. × 2000 req.",
        "md_file": "EX18 - ML KD-Tree & KNN Spatial.md",
        "wiki_link": r"[[Exercices/EX18 - ML KD-Tree & KNN Spatial\|EX18 - ML KD-Tree & 5-NN]]",
    },
    {
        "id": "EX19",
        "serie": "Série 4 — ML Avancé",
        "key": "ex19_ml_hmm_viterbi",
        "title": "ML — Hidden Markov Model (Forward + Viterbi)",
        "short": "EX19",
        "category": "ML — Modèles Graphiques",
        "params": "180×T=100, S=20 états",
        "md_file": "EX19 - ML Hidden Markov Model (Viterbi).md",
        "wiki_link": r"[[Exercices/EX19 - ML Hidden Markov Model (Viterbi)\|EX19 - ML HMM Forward & Viterbi]]",
    },
    {
        "id": "EX20",
        "serie": "Série 4 — ML Avancé",
        "key": "ex20_ml_cnn_int8",
        "title": "ML — Vision CNN 2D + Dense Quantifié INT8",
        "short": "EX20",
        "category": "ML — Vision & TinyML INT8",
        "params": "96×28×28 + INT8→INT32",
        "md_file": "EX20 - ML CNN 2D & Quantification INT8.md",
        "wiki_link": r"[[Exercices/EX20 - ML CNN 2D & Quantification INT8\|EX20 - ML CNN 2D & INT8]]",
    },
    {
        "id": "EX21",
        "serie": "Série 5 — Angles Morts",
        "key": "ex21_am_multithread",
        "title": "AM #1 — Multi-Thread, Atomiques & Contention Mutex",
        "short": "EX21",
        "category": "Concurrence & Multi-Thread",
        "params": "8 threads · 4M CPU + 200k locks",
        "md_file": "EX21 - AM Multi-Thread Atomiques & Mutex.md",
        "wiki_link": r"[[Exercices/EX21 - AM Multi-Thread Atomiques & Mutex\|EX21 - Multi-Thread & Mutex]]",
    },
    {
        "id": "EX22",
        "serie": "Série 5 — Angles Morts",
        "key": "ex22_am_async_pin",
        "title": "AM #2 — Async, Coroutines & Pinning",
        "short": "EX22",
        "category": "Asynchronisme & Coroutines",
        "params": "20 000 coroutines · 17 tours + cancel",
        "md_file": "EX22 - AM Async Coroutines & Pinning.md",
        "wiki_link": r"[[Exercices/EX22 - AM Async Coroutines & Pinning\|EX22 - Async & Pinning]]",
    },
    {
        "id": "EX23",
        "serie": "Série 5 — Angles Morts",
        "key": "ex23_am_simd_contracts",
        "title": "AM #3 — Rattle Pur : Contrats AnTT & SIMD Explicite",
        "short": "EX23",
        "category": "SIMD Explicite & Contrats Formels",
        "params": "2048×32×16 · Simd<f64,4> + exp_faithful",
        "md_file": "EX23 - AM Contrats AnTT & SIMD Explicite.md",
        "wiki_link": r"[[Exercices/EX23 - AM Contrats AnTT & SIMD Explicite\|EX23 - Contrats & SIMD]]",
    },
    {
        "id": "EX24",
        "serie": "Série 5 — Angles Morts",
        "key": "ex24_am_io_compression",
        "title": "AM #4 — OS I/O Disque sans glibc & Compression LZ77",
        "short": "EX24",
        "category": "Système I/O & Compression",
        "params": "150k CSV + 1 MiB LZ77 disque",
        "md_file": "EX24 - AM OS IO Disque & Compression LZ77.md",
        "wiki_link": r"[[Exercices/EX24 - AM OS IO Disque & Compression LZ77\|EX24 - OS I/O & LZ77]]",
    },
    {
        "id": "EX25",
        "serie": "Série 5 — Angles Morts",
        "key": "ex25_am_memory_p99",
        "title": "AM #5 — Empreinte RAM (Max RSS), Fragmentation & P99",
        "short": "EX25",
        "category": "Mémoire, Allocateur & Latence P99",
        "params": "12k objets · 1 500 ticks + purges",
        "md_file": "EX25 - AM Memoire Max RSS & Latence P99.md",
        "wiki_link": r"[[Exercices/EX25 - AM Memoire Max RSS & Latence P99\|EX25 - RAM & Latence P99]]",
    },
    {
        "id": "EX26",
        "serie": "Série 5 — Angles Morts",
        "key": "ex26_am_polymorphism_dyn",
        "title": "AM #6 — Polymorphisme dyn Trait & Génériques Swift-Style",
        "short": "EX26",
        "category": "Abstractions, dyn & Génériques",
        "params": "1,23M Box<dyn> + 600k génériques",
        "md_file": "EX26 - AM Polymorphisme dyn & Generiques.md",
        "wiki_link": r"[[Exercices/EX26 - AM Polymorphisme dyn & Generiques\|EX26 - dyn & Génériques]]",
    },
    {
        "id": "EX27",
        "serie": "Série 5 — Angles Morts",
        "key": "ex27_am_error_parser",
        "title": "AM #7 — Gestion d'Erreurs Result/? & Parseur Adversarial",
        "short": "EX27",
        "category": "Erreurs, Sécurité & Parsing",
        "params": "150k paquets TLV/UTF-8 (50% fuzz)",
        "md_file": "EX27 - AM Gestion Erreurs & Parseur Adversarial.md",
        "wiki_link": r"[[Exercices/EX27 - AM Gestion Erreurs & Parseur Adversarial\|EX27 - Erreurs & Parseur]]",
    },
    {
        "id": "EX28",
        "serie": "Série 5 — Angles Morts",
        "key": "ex28_am_ml_sparse_mcmc_int4",
        "title": "AM #8 — ML Niches : GNN Creux CSR, MCMC & INT4 Q4_0",
        "short": "EX28",
        "category": "ML — GNN, Bayésien & INT4",
        "params": "GNN 2k + MCMC 48k + INT4 2M MAC",
        "md_file": "EX28 - AM ML GNN Creux MCMC & INT4.md",
        "wiki_link": r"[[Exercices/EX28 - AM ML GNN Creux MCMC & INT4\|EX28 - GNN, MCMC & INT4]]",
    },
]

RESULT_RE = re.compile(
    r"RESULT\|exercise=(?P<exercise>[^|]+)\|lang=(?P<lang>[^|]+)\|elapsed_ms=(?P<elapsed>[0-9.]+)\|checksum=(?P<checksum>\S+)"
)
EXTRA_RE = re.compile(r"^EXTRA\|(.*)$", re.MULTILINE)


def get_cpu_name() -> str:
    sys_name = platform.system()
    if sys_name == "Windows":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                return out.splitlines()[0].strip()
        except Exception:
            pass
    elif sys_name == "Linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or "CPU inconnu"


def get_cmd_version(cmd: list[str]) -> str | None:
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
        return out.splitlines()[0].strip() if out else None
    except Exception:
        return None


def detect_rattle_repo(user_arg: str | None) -> Path | None:
    candidates: list[Path] = []
    if user_arg:
        candidates.append(Path(user_arg).expanduser())
    env_repo = os.environ.get("RATTLE_REPO")
    if env_repo:
        candidates.append(Path(env_repo).expanduser())
    candidates.extend([Path.home() / "rattle", Path("/opt/rattle")])

    for cand in candidates:
        # Accept either the repo root (contains rattle/build/rattle) or the inner rattle/ folder
        if (cand / "rattle" / "build" / "rattle").is_file():
            return cand / "rattle"
        if (cand / "build" / "rattle").is_file():
            return cand
    return None


def pyplus_env() -> dict[str, str]:
    cache_dir = Path.home() / ".cache" / "lab01_numba"
    cache_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(
        {
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMBA_NUM_THREADS": "8",
            "NUMBA_CACHE_DIR": str(cache_dir),
        }
    )
    return env


def get_pyplus_version(py_exe: Path) -> str | None:
    try:
        out = subprocess.check_output(
            [
                str(py_exe),
                "-c",
                "import numpy, scipy, numba; print(f'NumPy {numpy.__version__} · SciPy {scipy.__version__} · Numba {numba.__version__}')",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            env=pyplus_env(),
        ).strip()
        return out.splitlines()[0].strip() if out else None
    except Exception:
        return None


def detect_pyplus_python(user_arg: str | None) -> tuple[Path | None, str | None]:
    candidates: list[Path] = []
    if user_arg:
        candidates.append(Path(user_arg).expanduser())
    env_py = os.environ.get("LAB01_PYPLUS_PYTHON")
    if env_py:
        candidates.append(Path(env_py).expanduser())
    candidates.extend(
        [
            Path.home() / ".venvs" / "lab01_pyplus" / "bin" / "python",
            Path.home() / ".venvs" / "lab01_pyplus" / "Scripts" / "python.exe",
            Path(sys.executable),
        ]
    )
    for cand in candidates:
        if cand.is_file():
            ver = get_pyplus_version(cand)
            if ver:
                return cand, ver
    return None, None


def ensure_linux_user_paths() -> None:
    if platform.system() != "Linux":
        return
    extra = [str(Path.home() / ".cargo" / "bin"), str(Path.home() / ".local" / "bin")]
    current = os.environ.get("PATH", "")
    parts = current.split(os.pathsep) if current else []
    for p in reversed(extra):
        if os.path.isdir(p) and p not in parts:
            parts.insert(0, p)
    os.environ["PATH"] = os.pathsep.join(parts)


def get_rust_target_dir(rust_dir: Path) -> Path:
    if platform.system() == "Linux" and str(rust_dir).startswith("/mnt/"):
        target_dir = Path.home() / ".cache" / "lab01_rust_target"
        target_dir.mkdir(parents=True, exist_ok=True)
        return target_dir
    return rust_dir / "target"


def prepare_rattle_workspace(rattle_src_dir: Path) -> Path:
    """Synchronise le module Bazel vers ~/.cache/lab01_rattle_ws si sous /mnt/ (WSL2) ou chemin avec espaces."""
    if platform.system() == "Linux" and (str(rattle_src_dir).startswith("/mnt/") or " " in str(rattle_src_dir)):
        ws_dir = Path.home() / ".cache" / "lab01_rattle_ws"
        ws_dir.mkdir(parents=True, exist_ok=True)
        for item in rattle_src_dir.iterdir():
            if item.name.startswith("bazel-"):
                continue
            dest = ws_dir / item.name
            if item.is_dir():
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(item, dest)
            elif item.is_file():
                shutil.copy2(item, dest)
        return ws_dir
    return rattle_src_dir


def build_rust(rust_dir: Path, exercise_keys: list[str] | None = None) -> tuple[bool, float, Path, str]:
    target_dir = get_rust_target_dir(rust_dir)
    if not shutil.which("cargo"):
        return False, 0.0, target_dir, "cargo introuvable dans PATH"
    env = {**os.environ, "CARGO_TARGET_DIR": str(target_dir)}
    cmd = ["cargo", "build", "--release"]
    if exercise_keys and len(exercise_keys) < len(EXERCISES):
        for key in exercise_keys:
            cmd.extend(["--bin", key])
    else:
        cmd.append("--bins")
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=rust_dir,
        env=env,
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        return False, elapsed, target_dir, (proc.stderr or proc.stdout).strip()
    return True, elapsed, target_dir, "OK"


def build_rattle(
    rattle_workspace: Path,
    rattle_repo_inner: Path,
    exercise_keys: list[str],
    rattle_mode: str,
) -> tuple[bool, float, dict[str, Path], str]:
    if platform.system() != "Linux":
        return False, 0.0, {}, "Rattle cible uniquement Linux x86-64 (utiliser WSL2 Ubuntu-26.04)"
    if not shutil.which("bazel"):
        return False, 0.0, {}, "bazel (Bazelisk) introuvable dans PATH"

    rattle_workspace = prepare_rattle_workspace(rattle_workspace)
    suffix = "_unproved" if rattle_mode == "unproved-o3" else ""
    targets = [f"//{k}:{k}{suffix}" for k in exercise_keys]
    cmd = [
        "bazel",
        "build",
        f"--override_module=rattle={rattle_repo_inner}",
        *targets,
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=rattle_workspace, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        return False, elapsed, {}, (proc.stderr or proc.stdout).strip()

    bin_paths: dict[str, Path] = {}
    for k in exercise_keys:
        target_name = f"{k}{suffix}"
        cand = rattle_workspace / "bazel-bin" / k / target_name
        if not cand.is_file():
            # Fallback search if bazel names output differently
            matches = list((rattle_workspace / "bazel-bin" / k).glob(f"{target_name}*"))
            matches = [m for m in matches if m.is_file() and os.access(m, os.X_OK)]
            if matches:
                cand = matches[0]
        if cand.is_file():
            bin_paths[k] = cand
    if len(bin_paths) != len(exercise_keys):
        return False, elapsed, bin_paths, "Certains binaires Rattle sont introuvables dans bazel-bin/"
    return True, elapsed, bin_paths, "OK"


def run_single(cmd: list[str], env: dict[str, str] | None = None) -> tuple[float, float, str, float | None, dict[str, float]]:
    t0 = time.perf_counter_ns()
    max_rss_mb: float | None = None
    if platform.system() == "Linux" and Path("/usr/bin/time").is_file():
        proc_res = subprocess.run(
            ["/usr/bin/time", "-f", "MAXRSS=%M", *cmd],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
        wall_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        stdout = proc_res.stdout
        stderr = proc_res.stderr
        rm = re.search(r"MAXRSS=(\d+)", stderr)
        if rm:
            max_rss_mb = int(rm.group(1)) / 1024.0
    else:
        proc_res = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
        wall_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        stdout = proc_res.stdout
        stderr = proc_res.stderr

    m = RESULT_RE.search(stdout)
    if not m:
        raise RuntimeError(f"Sortie invalide pour {' '.join(cmd)}:\n{stdout}\n{stderr}")
    compute_ms = float(m.group("elapsed"))
    checksum = m.group("checksum")

    extra: dict[str, float] = {}
    em = EXTRA_RE.search(stdout)
    if em:
        for part in em.group(1).strip().split("|"):
            if "=" in part:
                ek, ev = part.split("=", 1)
                try:
                    extra[ek.strip()] = float(ev.strip())
                except ValueError:
                    pass
    return compute_ms, wall_ms, checksum, max_rss_mb, extra


def benchmark_cmd(cmd: list[str], warmup: int, runs: int, env: dict[str, str] | None = None) -> dict[str, Any]:
    for _ in range(warmup):
        run_single(cmd, env=env)

    compute_samples: list[float] = []
    wall_samples: list[float] = []
    rss_samples: list[float] = []
    extra_samples: dict[str, list[float]] = {}
    checksums: set[str] = set()

    for _ in range(runs):
        c_ms, w_ms, chk, rss_mb, extra = run_single(cmd, env=env)
        compute_samples.append(c_ms)
        wall_samples.append(w_ms)
        if rss_mb is not None:
            rss_samples.append(rss_mb)
        for ek, ev in extra.items():
            extra_samples.setdefault(ek, []).append(ev)
        checksums.add(chk)

    if len(checksums) != 1:
        raise RuntimeError(f"Checksum non deterministe sur {cmd}: {checksums}")

    out: dict[str, Any] = {
        "status": "ok",
        "runs": runs,
        "warmup": warmup,
        "checksum": next(iter(checksums)),
        "compute_ms": {
            "median": round(statistics.median(compute_samples), 3),
            "min": round(min(compute_samples), 3),
            "max": round(max(compute_samples), 3),
            "mean": round(statistics.mean(compute_samples), 3),
            "stdev": round(statistics.stdev(compute_samples), 3) if len(compute_samples) > 1 else 0.0,
            "samples": [round(x, 3) for x in compute_samples],
        },
        "wall_ms": {
            "median": round(statistics.median(wall_samples), 3),
            "min": round(min(wall_samples), 3),
            "max": round(max(wall_samples), 3),
        },
    }
    if rss_samples:
        out["max_rss_mb"] = round(statistics.median(rss_samples), 2)
    if extra_samples:
        out["extra_median"] = {k: round(statistics.median(v), 2) for k, v in extra_samples.items()}
    return out


def fmt_ms(val: float | None) -> str:
    if val is None:
        return "—"
    if val >= 100:
        return f"{val:,.1f}".replace(",", " ")
    if val >= 10:
        return f"{val:.2f}"
    return f"{val:.3f}"


def fmt_speedup(num: float | None, den: float | None) -> str:
    if num is None or den is None or den <= 0:
        return "—"
    ratio = num / den
    if ratio >= 10:
        return f"**{ratio:.1f}×**"
    return f"**{ratio:.2f}×**"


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
            escaped = s.replace('"', '\\"')
            return f'"{escaped}"'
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
    pattern = re.compile(
        re.escape(start_marker) + r".*?" + re.escape(end_marker),
        re.DOTALL,
    )
    replacement = f"{start_marker}\n{new_body.strip()}\n{end_marker}"
    if pattern.search(text):
        return pattern.sub(lambda _: replacement, text, count=1)
    return text


def build_exercise_table(ex_res: dict[str, Any], meta: dict[str, Any]) -> str:
    langs = ex_res["languages"]
    py_med = langs.get("python", {}).get("compute_ms", {}).get("median")
    lang_order = (
        ("python", "python_plus", "rust", "rattle")
        if "python_plus" in langs
        else ("python", "rust", "rattle")
    )
    has_rss = any("max_rss_mb" in langs.get(l, {}) for l in lang_order)
    if has_rss:
        rows = [
            "| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    else:
        rows = [
            "| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Temps mur médian (ms) | Gain vs Python |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    labels = {
        "python": f"Python (`{meta['versions'].get('python', 'N/A')}`)",
        "python_plus": f"Python+ (`{meta['versions'].get('python_plus', 'N/A')}`)",
        "rust": f"Rust (`{meta['versions'].get('rust', 'N/A')}`, `-O3 LTO`)",
        "rattle": f"Rattle (`{meta['versions'].get('rattle', 'non installé')}`)",
    }
    display_names = {"python": "Python", "python_plus": "Python+", "rust": "Rust", "rattle": "Rattle"}
    for lang in lang_order:
        info = langs.get(lang, {})
        if info.get("status") == "ok":
            c = info["compute_ms"]
            w = info["wall_ms"]
            gain = "1.0× (réf.)" if lang == "python" else fmt_speedup(py_med, c["median"])
            col7 = f"{info['max_rss_mb']:.2f}" if (has_rss and "max_rss_mb" in info) else fmt_ms(w["median"])
            rows.append(
                f"| **{labels[lang]}** | ✅ Mesuré | **{fmt_ms(c['median'])}** | {fmt_ms(c['min'])} | {fmt_ms(c['max'])} | {fmt_ms(c['stdev'])} | {col7} | {gain} |"
            )
        else:
            reason = info.get("reason", "Non exécuté")
            rows.append(f"| {labels[lang]} | ⏳ En attente | — | — | — | — | — | *{reason}* |")

    extra_lines: list[str] = []
    if any("extra_median" in langs.get(l, {}) for l in lang_order):
        extra_lines.append("")
        extra_lines.append("| Langage | P50 (µs) | P95 (µs) | P99 (µs) | Max (µs) | Max RSS (Mo) |")
        extra_lines.append("|---|---:|---:|---:|---:|---:|")
        for lang in lang_order:
            info = langs.get(lang, {})
            em = info.get("extra_median")
            if em:
                rss = f"{info.get('max_rss_mb', 0.0):.2f}" if "max_rss_mb" in info else "—"
                extra_lines.append(
                    f"| **{display_names[lang]}** | {em.get('p50_us', 0.0):.2f} | {em.get('p95_us', 0.0):.2f} | **{em.get('p99_us', 0.0):.2f}** | {em.get('max_us', 0.0):.2f} | {rss} |"
                )

    chk_badge = "✅ Checksums strictement identiques" if ex_res["checksum_valid"] else "❌ Divergence de checksum détectée !"
    footer = (
        f"\n> [!check] Validation déterministe\n"
        f"> **{chk_badge}** — Empreinte : `{ex_res['checksum']}`  \n"
        f"> Environnement : `{meta['environment']}` ({meta['runs']} runs mesurés + {meta['warmup']} warmup, le {meta['date']})"
    )
    extra_block = ("\n" + "\n".join(extra_lines) + "\n") if extra_lines else "\n"
    return "\n".join(rows) + extra_block + footer


def build_exercise_analysis(ex_cfg: dict[str, str], ex_res: dict[str, Any]) -> str:
    langs = ex_res["languages"]
    py = langs.get("python", {}).get("compute_ms", {}).get("median")
    pp = langs.get("python_plus", {}).get("compute_ms", {}).get("median")
    rs = langs.get("rust", {}).get("compute_ms", {}).get("median")
    rt = langs.get("rattle", {}).get("compute_ms", {}).get("median")

    lines: list[str] = []
    if py is not None and pp is not None and pp > 0:
        ratio = py / pp
        lines.append(
            f"- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **{ex_cfg['title']}** en **{fmt_ms(pp)} ms** contre **{fmt_ms(py)} ms** pour Python pur — soit un gain de **{ratio:.1f}×**."
        )
    if py is not None and rs is not None and rs > 0:
        ratio = py / rs
        lines.append(
            f"- **Python vs Rust (`-O3`)** : Rust exécute **{ex_cfg['title']}** en **{fmt_ms(rs)} ms** contre **{fmt_ms(py)} ms** pour Python — soit un facteur d'accélération de **{ratio:.1f}×** en temps de calcul pur."
        )
    if pp is not None and rs is not None and pp > 0 and rs > 0:
        if pp < rs:
            lines.append(
                f"- **Python+ vs Rust (`-O3`)** : Python+ devance Rust de **{rs / pp:.2f}×** ({fmt_ms(pp)} ms vs {fmt_ms(rs)} ms)."
            )
        else:
            lines.append(
                f"- **Python+ vs Rust (`-O3`)** : Rust devance Python+ de **{pp / rs:.2f}×** ({fmt_ms(rs)} ms vs {fmt_ms(pp)} ms)."
            )
    if py is not None and rt is not None and rt > 0:
        ratio = py / rt
        lines.append(
            f"- **Python vs Rattle (`-O3`)** : Rattle termine en **{fmt_ms(rt)} ms**, soit **{ratio:.1f}×** plus rapide que Python."
        )
    if rs is not None and rt is not None and rs > 0 and rt > 0:
        if rt < rs:
            lines.append(
                f"- **Rust vs Rattle** : Rattle devance Rust de **{rs / rt:.2f}×** ({fmt_ms(rt)} ms vs {fmt_ms(rs)} ms)."
            )
        else:
            lines.append(
                f"- **Rust vs Rattle** : Rust devance Rattle de **{rt / rs:.2f}×** ({fmt_ms(rs)} ms vs {fmt_ms(rt)} ms)."
            )
    else:
        lines.append(
            "- **Rust vs Rattle** : ⏳ En attente du bootstrap Rattle sous WSL2 Ubuntu-26.04 ([[02 - Installation Rattle (WSL2)|voir guide]]). Une fois compilé, relancer `run_benchmarks.py` sous WSL2 pour obtenir la comparaison native Linux x86-64 des 4 colonnes."
        )

    specific_notes = {
        "ex01_sieve": "Le crible sollicite massivement les boucles simples et les écritures sur un `bytearray`/`Vec<u8>` de 5 Mo : le coût d'interprétation bytecode par itération de CPython explique l'écart majeur face au code natif x86-64.",
        "ex02_matmul": "Sur la triple boucle `i-k-j` en `f64`, LLVM (`rustc -O3`) vectorise la boucle interne en instructions AVX2/SSE2 sur tableaux contigus, tandis que Python manipule des objets `float` alloués sur le tas à chaque addition/multiplication.",
        "ex03_sort": "L'algorithme Quicksort itératif étant implémenté à l'identique (sans `list.sort()` en C), on observe le vrai coût des comparaisons, swaps et indexations en Python pur face aux registres natifs et à l'inlining de Rust.",
        "ex04_montecarlo": "Zéro allocation dans la boucle chaude : Xorshift64* + `x*x + y*y <= 1.0` s'exécutent entièrement dans les registres CPU en code compilé, alors que Python alloue des entiers arbitraires (`int`) à chaque décalage/multiplication 64 bits.",
        "ex05_wordfreq": "L'écart est typiquement plus modéré que sur le calcul numérique pur, car `dict` et `str` en CPython sont déjà optimisés en C — mais la boucle caractère par caractère et les allocations de tokens gardent un avantage très net au code natif compilé.",
        "ex06_nbody": "La simulation N-corps 3D combine forte pression sur les registres flottants (18 variables `f64` actives), instruction matérielle `sqrtsd`/`vsqrtpd` et divisions en chaîne, tout en absorbant sans `NaN` la quasi-collision à $10^{-7}$ et le ratio de masse $10^{12}:1$.",
        "ex07_bigint_crypto": "Chaque multiplication modulaire 64 bits passe par un produit et un reste **128 bits (`u128 % u128`)** : on mesure directement la qualité de génération de code pour la division 128 bits (`__udivti3` / réduction 128→64) face aux `int` multiprécision de Python.",
        "ex08_ieee754_mandelbrot": "Double stress : divergence de branchement extrême dans la Vallée des Hippocampes, puis traversée de `NaN`, `±Inf`, `-0.0`, dénormalisés `5e-324` (coûteux sur FPU x86) et sommation compensée de Neumaier qui prouve le respect strict de l'associativité IEEE-754 en `-O3`.",
        "ex09_dijkstra_pathological": "Les multi-arcs décroissants, cycles de poids 0 et sauts aléatoires sur 20 000 sommets provoquent des défauts de cache L2/L3 et un brassage intense du tas binaire min-heap, tout en validant la saturation à `u64::MAX`.",
        "ex10_backtrack_dp": "N-Reines (`N=14`, >2,5 millions d'appels récursifs) teste directement le surcoût d'appel de fonction et de gestion de pile (ABI vérifiée Rattle vs LLVM vs frames Python), complété par une matrice DP Levenshtein 1200×1200 à fortes dépendances.",
        "ex11_ml_logreg": "Teste directement `f64::exp()` et `f64::ln()` de Rattle (implémentation polynomiale vérifiée en Rattle pur sans `glibc`/`libm`) combinés à des produits scalaires de dimension 32 sur 480 000 évaluations sigmoïdes stabilisées.",
        "ex12_ml_kmeans": "Les boucles internes de distance euclidienne L2 en dimension 32 (`K=16` centroïdes) sont hautement vectorisables en AVX2 : un terrain idéal pour comparer les backends SIMD de Rattle et LLVM sur du clustering géométrique.",
        "ex13_ml_gbdt": "Le boosting d'arbres par histogrammes (style LightGBM/XGBoost) mêle écritures indexées indirectes (`hist[bin] += grad`), partitionnement d'indices et branchements imprévisibles lors de la descente dans les 40 arbres.",
        "ex14_ml_mlp_adam": "Entraînement complet *from scratch* (Forward + Backpropagation analytique + Adam avec `sqrt` et correction de biais) : teste l'enchaînement de petits noyaux matriciels denses et met en évidence l'absence d'autograd natif dans Rattle.",
        "ex15_ml_attention": "Reproduction fidèle d'un bloc Transformer GPT (projections Q/K/V/O, attention causale multi-têtes, Softmax stable `exp()`, résiduel et LayerNorm) : mesure la performance pure d'un moteur d'inférence LLM CPU sans appel FFI vers C/BLAS/GPU.",
        "ex16_ml_svm_rbf": "Le solveur SMO combine le précalcul de 51 000 exponentielles du noyau RBF Gaussien avec des mises à jour éparses sous contraintes KKT et une mise à jour linéaire du vecteur d'erreurs `E_k`.",
        "ex17_ml_pca_svd": "L'extraction spectrale combine un produit `X^T X` symétrique, des itérations `GEMV` répétées avec ré-orthogonalisation de Gram-Schmidt et déflation rang-1, testant la précision et le débit en algèbre linéaire dense.",
        "ex18_ml_kdtree_knn": "La construction récursive du KD-Tree et l'élagage géométrique *Branch-and-Bound* mêlent partitionnements médians, sauts mémoire dans l'arbre et gestion d'une file bornée des 5 meilleurs voisins.",
        "ex19_ml_hmm_viterbi": "Le treillis HMM sollicite simultanément le semi-anneau `log-sum-exp` (intensif en `exp()`/`ln()` pour éviter l'underflow $10^{-110}$) et le semi-anneau `max-plus` de Viterbi avec remontée de *backpointers*.",
        "ex20_ml_cnn_int8": "Cas phare du TinyML embarqué : fenêtres glissantes 4D `Conv2D 3×3` avec `padding` + `MaxPool 2×2`, suivies d'une quantification symétrique `FP64 → INT8` et d'un produit matriciel entier `i8 × i8 → i32` formellement sûr.",
        "ex21_am_multithread": "Expose frontalement le GIL de CPython face au vrai parallélisme 8 threads natif de Rust et Rattle, puis mesure le coût réel des `Mutex` futex sous forte contention hiérarchique et des atomiques `Relaxed` (modèle formel x86-TSO en Rattle).",
        "ex22_am_async_pin": "Mesure l'ordonnancement de 20 000 coroutines auto-empruntées (`Pin<Box<dyn Future>>` / `&pin mut` natif en Rattle vs `asyncio` Python) avec ~330 000 transitions `Poll` et annulation (`Drop`) de 7 000 tâches en plein vol.",
        "ex23_am_simd_contracts": "Vitrine du Rattle « pur » (`#![dialect(Rattle)]`) : élimination statique de 100 % des *bounds checks* par contrat AnTT `requires` (zéro `unsafe`) + vectorisation AVX2 explicite `Simd<f64, 4>` et `.exp_faithful()` face au code Rust stable auto-vectorisé.",
        "ex24_am_io_compression": "Teste les appels système Linux natifs de Rattle (`os::linux` sans `glibc` ni `mmap`) face à `libc` Rust et Python sur du streaming disque CSV (150k lignes) suivi d'un aller-retour compressé LZ77 1 MiB vérifié sans perte.",
        "ex25_am_memory_p99": "Stresse la fragmentation du tas (64 classes de tailles 32–2048 B, 12 000 objets vivants, 10 purges massives) afin de comparer l'empreinte `Max RSS` et la latence de queue `P99`/`Max` entre GC Python, `glibc malloc` (Rust) et **Mimalloc** (Rattle).",
        "ex26_am_polymorphism_dyn": "Compare le coût à l'exécution des pointeurs épais `Box<dyn Trait>` à 2 mots et des génériques à la Swift (*witness tables* + spécialisation `-O3` de Rattle) face à la monomorphisation systématique de Rust et au dispatch dynamique Python.",
        "ex27_am_error_parser": "Nourrit un décodeur binaire TLV/Varint/UTF-8/CRC32 avec 50 % de paquets adversariaux corrompus (6 modes d'échec) : mesure la propagation `Result`/`?` en `panic = abort` face au coût massif des exceptions `try`/`except` en Python.",
        "ex28_am_ml_sparse_mcmc_int4": "Couvre les 3 dernières niches ML absentes de EX11–EX20 : accès mémoire indirects d'un GNN creux (`SpMM` CSR), chaînes stochastiques Bayésiennes MCMC (`ln`/`sqrt`/`cos`/`sin`) et décompression bit-à-bit `INT4` (`Q4_0`) typique de l'inférence LLM locale.",
    }
    if ex_cfg["key"] in specific_notes:
        lines.append(f"- **Explication technique** : {specific_notes[ex_cfg['key']]}")
    return "\n".join(lines)


def build_dashboard_block(results: dict[str, Any]) -> str:
    meta = results["metadata"]
    ex_map = results["exercises"]

    has_pyplus = any(
        ex_map[k]["languages"].get("python_plus", {}).get("status") == "ok"
        for k in ex_map
    )

    py_pyplus_ratios: list[float] = []
    py_rust_ratios: list[float] = []
    py_rattle_ratios: list[float] = []
    rust_rattle_ratios: list[float] = []
    rust_pyplus_ratios: list[float] = []
    rattle_pyplus_ratios: list[float] = []
    s1_rt_rs: list[float] = []
    s2_rt_rs: list[float] = []
    s3_rt_rs: list[float] = []
    s4_rt_rs: list[float] = []
    s5_rt_rs: list[float] = []
    all_chk_ok = True
    rattle_measured = 0

    if has_pyplus:
        rows = [
            "| ID | Série | Exercice | Paramètres | Python (ms) | Python+ (ms) | Rust (ms) | Rattle (ms) | Py+ vs Py | Rust vs Py+ | Rattle vs Rust | Plus rapide | Checksum |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
    else:
        rows = [
            "| ID | Série | Exercice | Paramètres | Python (ms) | Rust (ms) | Rattle (ms) | Rust vs Py | Rattle vs Py | Rattle vs Rust | Plus rapide | Checksum |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|",
        ]

    chart_labels: list[str] = []
    chart_pyplus_speedups: list[float] = []
    chart_rust_speedups: list[float] = []
    chart_rattle_speedups: list[float] = []

    for ex in EXERCISES:
        k = ex["key"]
        if k not in ex_map:
            continue
        r = ex_map[k]
        langs = r["languages"]
        py = langs.get("python", {}).get("compute_ms", {}).get("median")
        pp = langs.get("python_plus", {}).get("compute_ms", {}).get("median")
        rs = langs.get("rust", {}).get("compute_ms", {}).get("median")
        rt = langs.get("rattle", {}).get("compute_ms", {}).get("median")

        if not r["checksum_valid"]:
            all_chk_ok = False
        if py and pp and pp > 0:
            py_pyplus_ratios.append(py / pp)
        if py and rs and rs > 0:
            py_rust_ratios.append(py / rs)
        if py and rt and rt > 0:
            py_rattle_ratios.append(py / rt)
            rattle_measured += 1
        if pp and rs and rs > 0:
            rust_pyplus_ratios.append(pp / rs)
        if pp and rt and rt > 0:
            rattle_pyplus_ratios.append(pp / rt)
        if rs and rt and rt > 0:
            rust_rattle_ratios.append(rs / rt)
            if ex["serie"].startswith("Série 1"):
                s1_rt_rs.append(rs / rt)
            elif ex["serie"].startswith("Série 2"):
                s2_rt_rs.append(rs / rt)
            elif ex["serie"].startswith("Série 3"):
                s3_rt_rs.append(rs / rt)
            elif ex["serie"].startswith("Série 4"):
                s4_rt_rs.append(rs / rt)
            else:
                s5_rt_rs.append(rs / rt)

        winner = r.get("winner", "—")
        chk_icon = "✅" if r["checksum_valid"] else "❌"
        if ex["serie"].startswith("Série 1"):
            serie_short = "S1 Fondamentaux"
        elif ex["serie"].startswith("Série 2"):
            serie_short = "S2 Complexes"
        elif ex["serie"].startswith("Série 3"):
            serie_short = "S3 ML"
        elif ex["serie"].startswith("Série 4"):
            serie_short = "S4 ML+"
        else:
            serie_short = "S5 Angles Morts"
        if has_pyplus:
            rows.append(
                f"| **{ex['id']}** | {serie_short} | {ex['wiki_link']} | `{ex['params']}` | {fmt_ms(py)} | {fmt_ms(pp)} | {fmt_ms(rs)} | {fmt_ms(rt)} | "
                f"{fmt_speedup(py, pp)} | {fmt_speedup(pp, rs)} | {fmt_speedup(rs, rt)} | **{winner}** | {chk_icon} |"
            )
        else:
            rows.append(
                f"| **{ex['id']}** | {serie_short} | {ex['wiki_link']} | `{ex['params']}` | {fmt_ms(py)} | {fmt_ms(rs)} | {fmt_ms(rt)} | "
                f"{fmt_speedup(py, rs)} | {fmt_speedup(py, rt)} | {fmt_speedup(rs, rt)} | **{winner}** | {chk_icon} |"
            )

        chart_labels.append(f'"{ex["short"]}"')
        chart_pyplus_speedups.append(round(py / pp, 1) if (py and pp and pp > 0) else 0.0)
        chart_rust_speedups.append(round(py / rs, 1) if (py and rs and rs > 0) else 0.0)
        chart_rattle_speedups.append(round(py / rt, 1) if (py and rt and rt > 0) else 0.0)

    def geom_mean(vals: list[float]) -> float | None:
        if not vals:
            return None
        prod = 1.0
        for v in vals:
            prod *= v
        return prod ** (1.0 / len(vals))

    gm_pp_py = geom_mean(py_pyplus_ratios)
    gm_rs_py = geom_mean(py_rust_ratios)
    gm_rt_py = geom_mean(py_rattle_ratios)
    gm_rt_rs = geom_mean(rust_rattle_ratios)
    gm_rs_pp = geom_mean(rust_pyplus_ratios)
    gm_rt_pp = geom_mean(rattle_pyplus_ratios)

    pp_ver_txt = f" · Python+ `{meta['versions'].get('python_plus')}`" if has_pyplus else ""
    kpi_lines = [
        f"> [!summary] Synthèse globale — Run du `{meta['timestamp']}`",
        f"> - **Environnement** : `{meta['environment']}` (`{meta['cpu']}`)",
        f"> - **Versions** : Python `{meta['versions'].get('python', 'N/A')}`{pp_ver_txt} · Rust `{meta['versions'].get('rust', 'N/A')}` · Rattle `{meta['versions'].get('rattle', 'en attente WSL2')}`",
        f"> - **Protocole** : `{meta['runs']}` runs mesurés + `{meta['warmup']}` warmup (score = médiane temps de calcul pur)",
        f"> - **Validation checksums** : {'✅ 100 % identiques sur tous les exercices' if all_chk_ok else '❌ Divergence détectée'}",
    ]
    if gm_pp_py is not None:
        kpi_lines.append(f"> - **Accélération moyenne (moyenne géométrique) Python+ vs Python pur** : **{gm_pp_py:.1f}×**")
    if gm_rs_py is not None:
        kpi_lines.append(f"> - **Accélération moyenne (moyenne géométrique) Rust vs Python** : **{gm_rs_py:.1f}×**")
    if gm_rt_py is not None:
        kpi_lines.append(f"> - **Accélération moyenne (moyenne géométrique) Rattle vs Python** : **{gm_rt_py:.1f}×**")
    if gm_rs_pp is not None:
        kpi_lines.append(f"> - **Ratio moyen Rust vs Python+** : **{gm_rs_pp:.2f}×**")
    if gm_rt_pp is not None:
        kpi_lines.append(f"> - **Ratio moyen Rattle vs Python+** : **{gm_rt_pp:.2f}×**")
    if gm_rt_rs is not None:
        s1_txt = f" · S1 = **{geom_mean(s1_rt_rs):.2f}×**" if s1_rt_rs else ""
        s2_txt = f" · S2 = **{geom_mean(s2_rt_rs):.2f}×**" if s2_rt_rs else ""
        s3_txt = f" · S3 ML = **{geom_mean(s3_rt_rs):.2f}×**" if s3_rt_rs else ""
        s4_txt = f" · S4 ML+ = **{geom_mean(s4_rt_rs):.2f}×**" if s4_rt_rs else ""
        s5_txt = f" · S5 AM = **{geom_mean(s5_rt_rs):.2f}×**" if s5_rt_rs else ""
        kpi_lines.append(f"> - **Ratio moyen Rattle vs Rust ({len(rust_rattle_ratios)} exercices)** : **{gm_rt_rs:.2f}×**{s1_txt}{s2_txt}{s3_txt}{s4_txt}{s5_txt}")
    if rattle_measured == 0:
        kpi_lines.append("> - **Rattle** : ⏳ *Colonne prête — exécuter le runner dans WSL2 après bootstrap ([[02 - Installation Rattle (WSL2)|Guide WSL2]]).*")

    # Mermaid xychart-beta for speedup vs Python
    all_chart_vals = [10.0, *chart_rust_speedups, *chart_rattle_speedups]
    if has_pyplus:
        all_chart_vals.extend(chart_pyplus_speedups)
    max_y = max(all_chart_vals)
    y_ceil = int(((max_y * 1.15) // 10 + 1) * 10)
    mermaid_lines = [
        "### 📈 Facteur d'accélération vs Python (plus haut = plus rapide)",
        "",
        "```mermaid",
        "xychart-beta",
        '    title "Accélération par rapport à Python (×)"',
        f"    x-axis [{', '.join(chart_labels)}]",
        f'    y-axis "Facteur (× plus rapide que Python)" 0 --> {y_ceil}',
        f"    bar [{', '.join(str(x) for x in chart_rust_speedups)}]",
    ]
    if has_pyplus and rattle_measured > 0:
        mermaid_lines.append(f"    line [{', '.join(str(x) for x in chart_rattle_speedups)}]")
        mermaid_lines.append(f"    line [{', '.join(str(x) for x in chart_pyplus_speedups)}]")
        mermaid_lines.append("```")
        mermaid_lines.append("*Barres = Rust (`-O3`) vs Python · 1ʳᵉ courbe = Rattle (`-O3`) vs Python · 2ᵉ courbe = Python+ vs Python.*")
    elif has_pyplus:
        mermaid_lines.append(f"    line [{', '.join(str(x) for x in chart_pyplus_speedups)}]")
        mermaid_lines.append("```")
        mermaid_lines.append("*Barres = Rust (`-O3`) vs Python · Courbe = Python+ (NumPy/SciPy/Numba) vs Python.*")
    elif rattle_measured > 0:
        mermaid_lines.append(f"    line [{', '.join(str(x) for x in chart_rattle_speedups)}]")
        mermaid_lines.append("```")
        mermaid_lines.append("*Barres = Rust (`-O3`) vs Python · Courbe = Rattle (`-O3`) vs Python.*")
    else:
        mermaid_lines.append("```")
        mermaid_lines.append("*Barres = Rust (`-O3`) vs Python. La courbe Rattle s'ajoutera automatiquement dès la première mesure sous WSL2.*")

    return "\n".join(kpi_lines) + "\n\n" + "\n".join(rows) + "\n\n" + "\n".join(mermaid_lines)


def update_markdown_files(project_dir: Path, results: dict[str, Any]) -> None:
    meta = results["metadata"]
    ex_map = results["exercises"]

    all_complete = True

    for ex in EXERCISES:
        k = ex["key"]
        if k not in ex_map:
            continue
        r = ex_map[k]
        langs = r["languages"]
        py_info = langs.get("python", {})
        pp_info = langs.get("python_plus", {})
        rs_info = langs.get("rust", {})
        rt_info = langs.get("rattle", {})

        py_med = py_info.get("compute_ms", {}).get("median")
        pp_med = pp_info.get("compute_ms", {}).get("median")
        rs_med = rs_info.get("compute_ms", {}).get("median")
        rt_med = rt_info.get("compute_ms", {}).get("median")

        py_min = py_info.get("compute_ms", {}).get("min")
        pp_min = pp_info.get("compute_ms", {}).get("min")
        rs_min = rs_info.get("compute_ms", {}).get("min")
        rt_min = rt_info.get("compute_ms", {}).get("min")

        statut = "complet" if (py_med is not None and rs_med is not None and rt_med is not None) else "partiel-py-rust"
        if statut != "complet":
            all_complete = False

        fm_updates: dict[str, Any] = {
            "serie": ex["serie"],
            "statut": statut,
            "python_ms": py_med,
            "rust_ms": rs_med,
            "rattle_ms": rt_med,
            "python_min_ms": py_min,
            "rust_min_ms": rs_min,
            "rattle_min_ms": rt_min,
            "python_rss_mb": py_info.get("max_rss_mb"),
            "rust_rss_mb": rs_info.get("max_rss_mb"),
            "rattle_rss_mb": rt_info.get("max_rss_mb"),
            "speedup_rust_vs_python": round(py_med / rs_med, 2) if (py_med and rs_med) else None,
            "speedup_rattle_vs_python": round(py_med / rt_med, 2) if (py_med and rt_med) else None,
            "speedup_rattle_vs_rust": round(rs_med / rt_med, 2) if (rs_med and rt_med) else None,
            "gagnant": r.get("winner", ""),
            "checksum": r.get("checksum", ""),
            "checksum_valide": bool(r.get("checksum_valid", False)),
            "environnement": meta["environment"],
            "date_mesure": meta["date"],
        }
        if pp_med is not None:
            fm_updates.update(
                {
                    "python_plus_ms": pp_med,
                    "python_plus_min_ms": pp_min,
                    "python_plus_rss_mb": pp_info.get("max_rss_mb"),
                    "speedup_pyplus_vs_python": round(py_med / pp_med, 2) if py_med else None,
                    "speedup_rust_vs_pyplus": round(pp_med / rs_med, 2) if rs_med else None,
                    "speedup_rattle_vs_pyplus": round(pp_med / rt_med, 2) if rt_med else None,
                }
            )

        ex_md = project_dir / "Exercices" / ex["md_file"]
        if ex_md.is_file():
            content = ex_md.read_text(encoding="utf-8")
            content = update_frontmatter(content, fm_updates)
            content = replace_block(
                content,
                "<!-- BENCH_TABLE_START -->",
                "<!-- BENCH_TABLE_END -->",
                build_exercise_table(r, meta),
            )
            content = replace_block(
                content,
                "<!-- BENCH_ANALYSIS_START -->",
                "<!-- BENCH_ANALYSIS_END -->",
                build_exercise_analysis(ex, r),
            )
            ex_md.write_text(content, encoding="utf-8")

    # Update Project Dashboard
    dash_md = project_dir / "00 - Dashboard Projet.md"
    if dash_md.is_file():
        content = dash_md.read_text(encoding="utf-8")
        content = update_frontmatter(
            content,
            {
                "date_maj": meta["date"],
                "avancement": 100 if all_complete else 75,
                "statut": "termine" if all_complete else "en-cours",
            },
        )
        content = replace_block(
            content,
            "<!-- DASHBOARD_SCORES_START -->",
            "<!-- DASHBOARD_SCORES_END -->",
            build_dashboard_block(results),
        )
        dash_md.write_text(content, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Runner de benchmarks LAB-01 (Python / Python+ / Rust / Rattle)")
    parser.add_argument("--runs", type=int, default=5, help="Nombre d'iterations mesurees par exercice (defaut: 5)")
    parser.add_argument("--warmup", type=int, default=1, help="Nombre d'iterations de chauffe (defaut: 1)")
    parser.add_argument("--exercises", nargs="*", help="Filtrer sur certains exercices (ex: ex01_sieve ex02_matmul)")
    parser.add_argument(
        "--langs",
        nargs="*",
        choices=["python", "python_plus", "rust", "rattle"],
        default=["python", "python_plus", "rust", "rattle"],
    )
    parser.add_argument("--pyplus-python", type=str, default=None, help="Chemin vers l'interpreteur Python+ (NumPy/SciPy/Numba)")
    parser.add_argument("--rattle-repo", type=str, default=None, help="Chemin vers le depot anthropics/rattle")
    parser.add_argument(
        "--rattle-mode",
        choices=["unproved-o3", "proved-o3"],
        default="unproved-o3",
        help="Mode Bazel pour Rattle (defaut: unproved-o3)",
    )
    parser.add_argument("--output-json", type=str, default=None, help="Chemin JSON alternatif (n'ecrase pas latest_results.json)")
    parser.add_argument("--no-update-md", action="store_true", help="Ne pas mettre a jour les notes Obsidian")
    args = parser.parse_args()

    scripts_dir = Path(__file__).resolve().parent
    project_dir = scripts_dir.parent
    results_dir = project_dir / "Resultats"
    history_dir = results_dir / "history"
    history_dir.mkdir(parents=True, exist_ok=True)

    selected_exercises = [
        ex for ex in EXERCISES if (not args.exercises or ex["key"] in args.exercises or ex["id"] in args.exercises)
    ]
    if not selected_exercises:
        print("Aucun exercice correspondant.", file=sys.stderr)
        return 1

    ensure_linux_user_paths()
    now = dt.datetime.now()
    cpu_name = get_cpu_name()
    env_label = f"{platform.system()} {platform.release()} ({platform.machine()})"
    py_ver = platform.python_version()
    pyplus_exe, pyplus_ver = detect_pyplus_python(args.pyplus_python) if "python_plus" in args.langs else (None, None)
    rs_ver = get_cmd_version(["rustc", "--version"]) or "non installé"

    rattle_inner = detect_rattle_repo(args.rattle_repo)
    if rattle_inner:
        rattle_ver = f"bootstrapped ({args.rattle_mode})"
    elif platform.system() == "Linux" and (Path.home() / "rattle").is_dir():
        rattle_ver = "dépôt prêt (bootstrap ~4-6h à lancer)"
    else:
        rattle_ver = "non installé (WSL2 requis)"

    print("=" * 72)
    print(f"LAB-01 Benchmark Runner | {env_label} | {cpu_name}")
    print(f"Python: {py_ver} | Python+: {pyplus_ver or 'non installé'} | Rust: {rs_ver} | Rattle: {rattle_ver}")
    print(f"Runs: {args.runs} (+ {args.warmup} warmup) | Exercices: {len(selected_exercises)}")
    print("=" * 72)

    rust_ok = False
    rust_msg = "non demandé"
    rust_build_s = 0.0
    rust_target_dir = scripts_dir / "rust" / "target"
    if "rust" in args.langs:
        print("\n[Build] Compilation Rust (--release)...")
        rust_ok, rust_build_s, rust_target_dir, rust_msg = build_rust(
            scripts_dir / "rust",
            [e["key"] for e in selected_exercises] if args.exercises else None,
        )
        print(f"  -> Rust build: {'OK' if rust_ok else 'ECHEC'} ({rust_build_s:.2f}s) [target: {rust_target_dir}] {'' if rust_ok else rust_msg}")

    rattle_ok = False
    rattle_msg = "non demandé"
    rattle_build_s = 0.0
    rattle_bins: dict[str, Path] = {}
    if "rattle" in args.langs:
        if rattle_inner is None:
            rattle_msg = "Rattle non installé (bootstrap WSL2 requis)"
            print(f"\n[Build] Rattle ignoré : {rattle_msg}")
        else:
            print(f"\n[Build] Compilation Rattle ({args.rattle_mode}) via Bazel...")
            rattle_ok, rattle_build_s, rattle_bins, rattle_msg = build_rattle(
                scripts_dir / "rattle",
                rattle_inner,
                [e["key"] for e in selected_exercises],
                args.rattle_mode,
            )
            print(f"  -> Rattle build: {'OK' if rattle_ok else 'ECHEC'} ({rattle_build_s:.2f}s)")
            if not rattle_ok:
                print(f"     Détail: {rattle_msg[:400]}")

    versions_meta: dict[str, str] = {
        "python": py_ver,
        "rust": rs_ver.replace("rustc ", "") if rs_ver else "N/A",
        "rattle": rattle_ver,
    }
    if "python_plus" in args.langs:
        versions_meta["python_plus"] = pyplus_ver or "non installé"

    results: dict[str, Any] = {
        "metadata": {
            "date": now.strftime("%Y-%m-%d"),
            "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
            "environment": env_label,
            "cpu": cpu_name,
            "runs": args.runs,
            "warmup": args.warmup,
            "rattle_mode": args.rattle_mode,
            "versions": versions_meta,
            "build_times_s": {
                "rust": round(rust_build_s, 3),
                "rattle": round(rattle_build_s, 3),
            },
        },
        "exercises": {},
    }

    exe_ext = ".exe" if platform.system() == "Windows" else ""
    any_checksum_error = False
    pp_env = pyplus_env() if pyplus_exe is not None else None

    for ex in selected_exercises:
        k = ex["key"]
        print(f"\n--- {ex['id']} : {ex['title']} ({ex['params']}) ---")
        lang_results: dict[str, Any] = {}

        # Python
        if "python" in args.langs:
            py_script = scripts_dir / "python" / f"{k}.py"
            res = benchmark_cmd([sys.executable, str(py_script)], args.warmup, args.runs)
            lang_results["python"] = res
            print(
                f"  Python  : median={res['compute_ms']['median']:8.3f} ms "
                f"(min={res['compute_ms']['min']:.3f}, wall={res['wall_ms']['median']:.1f} ms) | chk={res['checksum']}"
            )

        # Python+ (NumPy / SciPy / Numba)
        if "python_plus" in args.langs:
            pp_script = scripts_dir / "python_plus" / f"{k}.py"
            if pyplus_exe is not None and pp_script.is_file():
                res = benchmark_cmd([str(pyplus_exe), str(pp_script)], max(1, args.warmup), args.runs, env=pp_env)
                lang_results["python_plus"] = res
                print(
                    f"  Python+ : median={res['compute_ms']['median']:8.3f} ms "
                    f"(min={res['compute_ms']['min']:.3f}, wall={res['wall_ms']['median']:.1f} ms) | chk={res['checksum']}"
                )
            else:
                reason = "venv lab01_pyplus introuvable" if pyplus_exe is None else "script python_plus manquant"
                lang_results["python_plus"] = {"status": "skipped", "reason": reason}

        # Rust
        if "rust" in args.langs:
            if rust_ok:
                rs_bin = rust_target_dir / "release" / f"{k}{exe_ext}"
                res = benchmark_cmd([str(rs_bin)], args.warmup, args.runs)
                lang_results["rust"] = res
                print(
                    f"  Rust    : median={res['compute_ms']['median']:8.3f} ms "
                    f"(min={res['compute_ms']['min']:.3f}, wall={res['wall_ms']['median']:.1f} ms) | chk={res['checksum']}"
                )
            else:
                lang_results["rust"] = {"status": "skipped", "reason": rust_msg}

        # Rattle
        if "rattle" in args.langs:
            if rattle_ok and k in rattle_bins:
                res = benchmark_cmd([str(rattle_bins[k])], args.warmup, args.runs)
                lang_results["rattle"] = res
                print(
                    f"  Rattle  : median={res['compute_ms']['median']:8.3f} ms "
                    f"(min={res['compute_ms']['min']:.3f}, wall={res['wall_ms']['median']:.1f} ms) | chk={res['checksum']}"
                )
            else:
                lang_results["rattle"] = {"status": "skipped", "reason": rattle_msg}

        # Cross-validate checksums across executed languages
        measured_chks = {
            lang: info["checksum"] for lang, info in lang_results.items() if info.get("status") == "ok"
        }
        unique_chks = set(measured_chks.values())
        checksum_valid = len(unique_chks) == 1
        if not checksum_valid:
            any_checksum_error = True
            print(f"  [!] ERREUR CHECKSUM : {measured_chks}")
        else:
            print(f"  [OK] Checksums identiques ({next(iter(unique_chks))})")

        # Determine fastest measured language
        measured_times = {
            lang: info["compute_ms"]["median"]
            for lang, info in lang_results.items()
            if info.get("status") == "ok"
        }
        winner_map = {"python": "Python", "python_plus": "Python+", "rust": "Rust", "rattle": "Rattle"}
        winner = winner_map[min(measured_times, key=measured_times.get)] if measured_times else "—"

        results["exercises"][k] = {
            "id": ex["id"],
            "title": ex["title"],
            "params": ex["params"],
            "checksum": next(iter(unique_chks)) if checksum_valid else json.dumps(measured_chks),
            "checksum_valid": checksum_valid,
            "winner": winner,
            "languages": lang_results,
        }

    # Save JSON outputs
    json_str = json.dumps(results, indent=2, ensure_ascii=False)
    if args.output_json:
        out_path = Path(args.output_json).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json_str, encoding="utf-8")
        print(f"\n[JSON] Sauvegardé (mode isolé, latest_results.json préservé) : {out_path}")
    else:
        latest_path = results_dir / "latest_results.json"
        hist_path = history_dir / f"bench_{now.strftime('%Y%m%d_%H%M%S')}.json"
        latest_path.write_text(json_str, encoding="utf-8")
        hist_path.write_text(json_str, encoding="utf-8")
        print(f"\n[JSON] Sauvegardé : {latest_path}")

    if not args.no_update_md:
        update_markdown_files(project_dir, results)
        print("[Obsidian] Fiches exercices et Dashboard Projet mis à jour automatiquement.")

    return 1 if any_checksum_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
