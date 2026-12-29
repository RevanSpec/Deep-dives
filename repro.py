#!/usr/bin/env python3
"""
Point d'entrée unique et voie de reproduction rapide du dépôt Deep-dives (LAB-01 → LAB-05).

Zéro dépendance externe requise (bibliothèque standard Python uniquement) pour :
  - `python repro.py doctor`      : diagnostique les toolchains, profils Python et labs prêts
  - `python repro.py list`        : affiche le catalogue des 5 labs et presets rapides
  - `python repro.py verify-refs` : audite l'intégrité des JSON de référence publiés
  - `python repro.py quick`       : rejoue un échantillon représentatif (warmup + 5 runs + checksums)
  - `python repro.py run <lab>`   : lance un lab précis de façon non destructive dans `repro_runs/`

Par défaut, toutes les exécutions écrivent dans `repro_runs/` (ignoré par git) et passent
`--no-update-md` afin de ne jamais écraser les résultats de référence ni les notes Obsidian.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
PROJETS_DIR = REPO_ROOT / "Projets"
REPRO_OUT_ROOT = REPO_ROOT / "repro_runs"

LABS: dict[str, dict[str, Any]] = {
    "lab01": {
        "label": "LAB-01",
        "title": "Benchmark CPU Python vs Rust vs Rattle (28 exercices)",
        "project_dir": PROJETS_DIR / "01 - Benchmark Python Rust Rattle",
        "runner": PROJETS_DIR / "01 - Benchmark Python Rust Rattle" / "Scripts" / "run_benchmarks.py",
        "ref_json": PROJETS_DIR / "01 - Benchmark Python Rust Rattle" / "Resultats" / "latest_results.json",
        "exercises_count": 28,
        "python_profile": "stdlib",
        "os_support": "Linux / WSL2 / Windows / macOS (Rattle : Linux x86-64)",
        "default_langs": ["python", "rust"],
        "example": "python repro.py run lab01 --exercises EX01 EX02 EX11",
    },
    "lab01+": {
        "label": "LAB-01+",
        "title": "Extension 4 colonnes avec Python+ (NumPy / SciPy / Numba)",
        "project_dir": PROJETS_DIR / "01 - Benchmark Python Rust Rattle",
        "runner": PROJETS_DIR / "01 - Benchmark Python Rust Rattle" / "Scripts" / "run_benchmarks.py",
        "ref_json": PROJETS_DIR / "01 - Benchmark Python Rust Rattle" / "Resultats" / "latest_results.json",
        "exercises_count": 28,
        "python_profile": "cpu",
        "os_support": "Linux / WSL2 / Windows / macOS (Rattle : Linux x86-64)",
        "default_langs": ["python", "python_plus", "rust"],
        "example": "python repro.py run lab01+ --exercises EX01 EX02 EX11",
    },
    "lab02": {
        "label": "LAB-02",
        "title": "Benchmark GPU (Rust CPU · PyTorch · Triton · Rust/CUDA · wgpu)",
        "project_dir": PROJETS_DIR / "02 - Benchmark GPU Python Rust",
        "runner": PROJETS_DIR / "02 - Benchmark GPU Python Rust" / "Scripts" / "run_gpu_benchmarks.py",
        "ref_json": PROJETS_DIR / "02 - Benchmark GPU Python Rust" / "Resultats" / "latest_results.json",
        "exercises_count": 16,
        "python_profile": "gpu",
        "os_support": "Linux / WSL2 + GPU NVIDIA CUDA (wgpu : Vulkan multi-OS)",
        "default_langs": ["rust_cpu", "python_torch", "python_triton", "rust_cuda", "rust_wgpu"],
        "example": "python repro.py run lab02 --exercises EX01 EX02",
    },
    "lab03": {
        "label": "LAB-03",
        "title": "Systèmes, Moteurs & Architectures Complètes (Pistes A/B/C/D, 16 exos)",
        "project_dir": PROJETS_DIR / "03 - Benchmark Systemes Moteurs & Architectures Completes",
        "runner": PROJETS_DIR
        / "03 - Benchmark Systemes Moteurs & Architectures Completes"
        / "Scripts"
        / "run_lab03_benchmarks.py",
        "ref_json": PROJETS_DIR
        / "03 - Benchmark Systemes Moteurs & Architectures Completes"
        / "Resultats"
        / "latest_results.json",
        "exercises_count": 16,
        "python_profile": "sys / gpu",
        "os_support": "Linux / WSL2 (Piste B : CPU/OS · Pistes A/C/D : GPU CUDA)",
        "default_langs": None,
        "example": "python repro.py run lab03 --piste B --exercises EX06",
    },
    "lab04": {
        "label": "LAB-04",
        "title": "24 Architectures Réseaux de Neurones & Constellation sLLM (Python+ · Rust · Rattle)",
        "project_dir": PROJETS_DIR / "04 - Benchmark Architectures Reseaux de Neurones & Constellation sLLM",
        "runner": PROJETS_DIR
        / "04 - Benchmark Architectures Reseaux de Neurones & Constellation sLLM"
        / "Scripts"
        / "run_benchmarks.py",
        "ref_json": PROJETS_DIR
        / "04 - Benchmark Architectures Reseaux de Neurones & Constellation sLLM"
        / "Resultats"
        / "latest_results.json",
        "exercises_count": 24,
        "python_profile": "cpu",
        "os_support": "Linux / WSL2 / Windows / macOS (Rattle : Linux x86-64)",
        "default_langs": ["python_plus", "rust"],
        "example": "python repro.py run lab04 --exercises EX01 EX24 --modes mt",
    },
    "lab05": {
        "label": "LAB-05",
        "title": "Exploration Rattle-CUDA (FFI Driver API, J1–J2 mêmes .ptx, J3 contrats AnTT)",
        "project_dir": PROJETS_DIR / "05 - Exploration Rattle-CUDA",
        "runner": PROJETS_DIR / "05 - Exploration Rattle-CUDA" / "Scripts" / "run_lab05_benchmarks.py",
        "ref_json": PROJETS_DIR / "05 - Exploration Rattle-CUDA" / "Resultats" / "latest_results.json",
        "exercises_count": 3,
        "python_profile": "stdlib",
        "os_support": "Linux / WSL2 + GPU NVIDIA + Rattle (Bazel) + binaires J1–J3 précompilés",
        "default_langs": None,
        "example": "python repro.py run lab05",
    },
}

LAB_ALIASES: dict[str, str] = {
    "1": "lab01",
    "01": "lab01",
    "lab1": "lab01",
    "lab01": "lab01",
    "lab-01": "lab01",
    "1+": "lab01+",
    "01+": "lab01+",
    "lab1+": "lab01+",
    "lab01+": "lab01+",
    "lab-01+": "lab01+",
    "lab01plus": "lab01+",
    "2": "lab02",
    "02": "lab02",
    "lab2": "lab02",
    "lab02": "lab02",
    "lab-02": "lab02",
    "3": "lab03",
    "03": "lab03",
    "lab3": "lab03",
    "lab03": "lab03",
    "lab-03": "lab03",
    "4": "lab04",
    "04": "lab04",
    "lab4": "lab04",
    "lab04": "lab04",
    "lab-04": "lab04",
    "5": "lab05",
    "05": "lab05",
    "lab5": "lab05",
    "lab05": "lab05",
    "lab-05": "lab05",
}

QUICK_PRESETS: dict[str, dict[str, Any]] = {
    "cpu": {
        "title": "CPU rapide (LAB-01 / LAB-01+)",
        "lab": "lab01+",
        "exercises": ["ex01_sieve", "ex02_matmul", "ex11_ml_logreg"],
        "description": "3 exercices représentatifs (Crible mémoire, Matmul f64, Régression Logistique ML)",
    },
    "nn": {
        "title": "Architectures NN & Constellation sLLM (LAB-04)",
        "lab": "lab04",
        "exercises": ["ex01_resmlp", "ex24_constellation_sllm"],
        "modes": ["mt"],
        "description": "ResMLP SwiGLU + Constellation sLLM bout-en-bout (6 micro-modèles)",
    },
    "gpu": {
        "title": "GPU Roofline Kernel vs E2E (LAB-02)",
        "lab": "lab02",
        "exercises": ["ex01_bandwidth_fusion", "ex02_gemm_dense"],
        "description": "Streaming VRAM (memory-bound) + GEMM Dense FP32/FP16 (compute-bound)",
    },
    "sys": {
        "title": "Systèmes & Sérialisation (LAB-03 Piste B)",
        "lab": "lab03",
        "piste": "B",
        "exercises": ["EX06"],
        "description": "Sérialisation haute fréquence (JSON/MsgPack/Protobuf vs Rust rkyv/serde)",
    },
}


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def ensure_user_paths() -> None:
    home = Path.home()
    extra = [home / ".cargo" / "bin", home / ".local" / "bin"]
    current = os.environ.get("PATH", "")
    parts = current.split(os.pathsep) if current else []
    for p in reversed(extra):
        ps = str(p)
        if p.is_dir() and ps not in parts:
            parts.insert(0, ps)
    os.environ["PATH"] = os.pathsep.join(parts)


def is_wsl() -> bool:
    if platform.system() != "Linux":
        return False
    rel = platform.release().lower()
    return "microsoft" in rel or "wsl" in rel


def get_cpu_name() -> str:
    sys_name = platform.system()
    if sys_name == "Windows":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5,
            ).strip()
            if out:
                return out.splitlines()[0].strip()
        except Exception:
            pass
    elif sys_name == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass
    elif sys_name == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=5).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or "CPU inconnu"


def get_ram_gib() -> float | None:
    sys_name = platform.system()
    if sys_name == "Linux":
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kib = int(line.split()[1])
                    return round(kib / (1024 * 1024), 1)
        except Exception:
            return None
    elif sys_name == "Windows":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 1)
        except Exception:
            return None
    elif sys_name == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=5).strip()
            return round(int(out) / (1024**3), 1)
        except Exception:
            return None
    return None


def get_cmd_version(cmd: list[str], timeout: float = 5.0) -> str | None:
    if not shutil.which(cmd[0]):
        return None
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=timeout).strip()
        return out.splitlines()[0].strip() if out else None
    except Exception:
        return None


def query_nvidia_gpu() -> dict[str, str] | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
        if not out:
            return None
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) < 4:
            return None
        return {
            "name": parts[0],
            "compute_cap": parts[1],
            "vram_total": parts[2],
            "driver": parts[3],
        }
    except Exception:
        return None


def detect_rattle_repo(user_arg: str | None = None) -> Path | None:
    cands: list[Path] = []
    if user_arg:
        cands.append(Path(user_arg).expanduser())
    if os.environ.get("RATTLE_REPO"):
        cands.append(Path(os.environ["RATTLE_REPO"]).expanduser())
    cands.extend([Path.home() / "rattle", Path("/opt/rattle")])
    for c in cands:
        if (c / "rattle" / "build" / "rattle").is_file():
            return c / "rattle"
        if (c / "build" / "rattle").is_file():
            return c
    return None


def candidate_pythons(
    explicit: str | None = None,
    env_vars: tuple[str, ...] = (),
    legacy_venvs: tuple[str, ...] = (),
    extra_paths: tuple[Path, ...] = (),
) -> list[Path]:
    raw: list[Path] = []
    if explicit:
        raw.append(Path(explicit).expanduser())
    for ev in env_vars:
        val = os.environ.get(ev)
        if val:
            raw.append(Path(val).expanduser())
    # Priorité au .venv épinglé à la racine du dépôt (OS-spécifique pour éviter
    # qu'un .venv Windows soit exécuté depuis WSL2 via binfmt_misc), puis interpréteur actif.
    venv_rel = Path("Scripts") / "python.exe" if platform.system() == "Windows" else Path("bin") / "python"
    raw.extend([
        REPO_ROOT / ".venv" / venv_rel,
        Path(sys.executable),
    ])
    for name in legacy_venvs:
        raw.append(Path.home() / ".venvs" / name / venv_rel)
    if platform.system() != "Windows":
        raw.extend(extra_paths)

    seen: set[str] = set()
    out: list[Path] = []
    for p in raw:
        if not p.is_file():
            continue
        # Ne PAS utiliser p.resolve() : sur Linux/macOS, le binaire d'un venv est un symlink
        # vers l'interpréteur système et Python s'appuie sur le chemin non résolu (argv[0]).
        key = os.path.normcase(os.path.abspath(str(p)))
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def probe_python_profile(profile: str, explicit: str | None = None) -> dict[str, Any]:
    if profile == "cpu":
        cands = candidate_pythons(explicit, ("LAB01_PYPLUS_PYTHON", "LAB04_PYPLUS_PYTHON"), ("lab01_pyplus",))
        code = (
            "import json, sys, numpy, scipy, numba; "
            "print(json.dumps({'py': sys.version.split()[0], "
            "'packages': {'numpy': numpy.__version__, 'scipy': scipy.__version__, 'numba': numba.__version__}}))"
        )
        hint = "uv sync --extra cpu  (ou pip install -r requirements/cpu.txt)"
    elif profile == "sys":
        cands = candidate_pythons(explicit, ("LAB03_SYS_PYTHON",), ("lab03_sys",))
        if platform.system() == "Windows":
            code = (
                "import json, sys, orjson, msgspec, granian, crc32c, google.protobuf; "
                "print(json.dumps({'py': sys.version.split()[0], "
                "'packages': {'orjson': orjson.__version__, 'msgspec': msgspec.__version__, "
                "'granian': granian.__version__, 'protobuf': google.protobuf.__version__}}))"
            )
        else:
            code = (
                "import json, sys, uvloop, orjson, msgspec, granian, crc32c, google.protobuf; "
                "print(json.dumps({'py': sys.version.split()[0], "
                "'packages': {'uvloop': uvloop.__version__, 'orjson': orjson.__version__, "
                "'msgspec': msgspec.__version__, 'granian': granian.__version__, "
                "'protobuf': google.protobuf.__version__}}))"
            )
        hint = "uv sync --extra sys  (ou pip install -r requirements/sys.txt)"
    elif profile == "gpu":
        cands = candidate_pythons(
            explicit,
            ("LAB02_GPU_PYTHON", "LAB03_GPU_PYTHON"),
            ("lab02_gpu",),
            extra_paths=(Path.home() / "ComfyUI" / "venv" / "bin" / "python",),
        )
        code = (
            "import json, sys, torch, numpy; "
            "pkgs = {'torch': torch.__version__, 'numpy': numpy.__version__}; "
            "\ntry:\n import triton; pkgs['triton'] = triton.__version__\nexcept Exception:\n pass\n"
            "try:\n import tokenizers; pkgs['tokenizers'] = tokenizers.__version__\nexcept Exception:\n pass\n"
            "cuda = bool(torch.cuda.is_available()); "
            "gpu = torch.cuda.get_device_name(0) if cuda else None; "
            "print(json.dumps({'py': sys.version.split()[0], 'packages': pkgs, 'cuda_available': cuda, 'gpu_name': gpu}))"
        )
        hint = "uv sync --extra gpu  (ou pip install -r requirements/gpu-cu130.txt)"
    elif profile == "charts":
        cands = candidate_pythons(explicit, (), ("lab01_pyplus",))
        code = (
            "import json, sys, matplotlib, numpy; "
            "print(json.dumps({'py': sys.version.split()[0], "
            "'packages': {'matplotlib': matplotlib.__version__, 'numpy': numpy.__version__}}))"
        )
        hint = "uv sync --extra charts  (ou pip install -r requirements/charts.txt)"
    else:
        raise ValueError(f"Profil inconnu : {profile}")

    fallback_info: dict[str, Any] | None = None
    probe_timeout = 30 if profile == "gpu" else 15
    for cand in cands:
        try:
            out = subprocess.check_output(
                [str(cand), "-c", code],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=probe_timeout,
            ).strip()
            if not out:
                continue
            data = json.loads(out.splitlines()[-1])
            info = {
                "ok": True,
                "python": str(cand),
                "python_version": data.get("py"),
                "packages": data.get("packages", {}),
                "cuda_available": data.get("cuda_available"),
                "gpu_name": data.get("gpu_name"),
                "install_hint": hint,
            }
            # Pour GPU, privilégier un venv où CUDA est réellement disponible
            if profile == "gpu" and not info["cuda_available"]:
                if fallback_info is None:
                    fallback_info = info
                continue
            return info
        except Exception:
            continue

    if fallback_info is not None:
        fallback_info["ok"] = False
        fallback_info["reason"] = "PyTorch importable mais torch.cuda.is_available() == False"
        return fallback_info

    return {
        "ok": False,
        "python": None,
        "python_version": None,
        "packages": {},
        "cuda_available": False if profile == "gpu" else None,
        "gpu_name": None,
        "install_hint": hint,
    }


def detect_environment(
    pyplus_python: str | None = None,
    gpu_python: str | None = None,
    sys_python: str | None = None,
    rattle_repo: str | None = None,
) -> dict[str, Any]:
    ensure_user_paths()
    sys_name = platform.system()
    wsl_flag = is_wsl()
    rustc_v = get_cmd_version(["rustc", "--version"])
    cargo_v = get_cmd_version(["cargo", "--version"])
    uv_v = get_cmd_version(["uv", "--version"])
    bazel_v = get_cmd_version(["bazel", "--version"])
    gpu_hw = query_nvidia_gpu()
    rattle_path = detect_rattle_repo(rattle_repo)

    profiles = {
        "cpu": probe_python_profile("cpu", explicit=pyplus_python),
        "sys": probe_python_profile("sys", explicit=sys_python),
        "gpu": probe_python_profile("gpu", explicit=gpu_python),
        "charts": probe_python_profile("charts"),
    }

    has_rust = bool(rustc_v and cargo_v)
    has_rattle = bool(sys_name == "Linux" and rattle_path is not None and bazel_v)
    has_gpu_hw = gpu_hw is not None
    has_gpu_py = bool(profiles["gpu"]["ok"] and profiles["gpu"]["cuda_available"])
    has_cpu_py = bool(profiles["cpu"]["ok"])
    has_sys_py = bool(profiles["sys"]["ok"])

    # Calcul de la matrice de disponibilité par Lab
    lab01_stacks = ["python"]
    if has_rust:
        lab01_stacks.append("rust")
    if has_rattle:
        lab01_stacks.append("rattle")

    lab01p_stacks = ["python"]
    if has_cpu_py:
        lab01p_stacks.append("python_plus")
    if has_rust:
        lab01p_stacks.append("rust")
    if has_rattle:
        lab01p_stacks.append("rattle")

    lab02_stacks: list[str] = []
    if has_rust:
        lab02_stacks.append("rust_cpu")
        if has_gpu_hw and sys_name == "Linux":
            lab02_stacks.append("rust_cuda")
        lab02_stacks.append("rust_wgpu")
    if has_gpu_py:
        lab02_stacks.append("python_torch")
        if "triton" in profiles["gpu"]["packages"]:
            lab02_stacks.append("python_triton")

    lab04_stacks: list[str] = []
    if has_cpu_py:
        lab04_stacks.append("python_plus")
    if has_rust:
        lab04_stacks.append("rust")
    if has_rattle:
        lab04_stacks.append("rattle")

    lab05_ready = (
        sys_name == "Linux"
        and has_gpu_hw
        and has_rattle
        and (Path.home() / ".cache" / "lab05_rust_cuda_target" / "release" / "j1_vector_add").is_file()
        and (Path.home() / ".cache" / "lab05_phase0_ws" / "bazel-bin" / "probe" / "probe_proved").is_file()
    )

    readiness = {
        "lab01": {
            "status": "PRET" if len(lab01_stacks) >= 2 else "PARTIEL",
            "stacks": lab01_stacks,
            "note": "Python pur + Rust prêts" if has_rust else "Python pur prêt (installer Rust pour le duel natif)",
        },
        "lab01+": {
            "status": "PRET" if (has_cpu_py and has_rust) else ("PARTIEL" if (has_cpu_py or has_rust) else "PARTIEL"),
            "stacks": lab01p_stacks,
            "note": "4e colonne Python+ prête" if has_cpu_py else f"Profil cpu manquant → {profiles['cpu']['install_hint']}",
        },
        "lab02": {
            "status": "PRET"
            if (sys_name == "Linux" and has_gpu_hw and has_gpu_py and has_rust)
            else ("PARTIEL" if lab02_stacks else "INDISPONIBLE"),
            "stacks": lab02_stacks,
            "note": (
                "Piles GPU prêtes"
                if (sys_name == "Linux" and has_gpu_hw and has_gpu_py)
                else (
                    "Linux/WSL2 + GPU NVIDIA requis pour PyTorch/Triton/CUDA"
                    if sys_name != "Linux"
                    else f"Profil gpu manquant → {profiles['gpu']['install_hint']}"
                )
            ),
        },
        "lab03": {
            "status": "PRET"
            if (sys_name == "Linux" and has_rust and (has_sys_py or (has_gpu_hw and has_gpu_py)))
            else ("PARTIEL" if (sys_name == "Linux" and has_rust) else "INDISPONIBLE"),
            "stacks": (["Piste B"] if (sys_name == "Linux" and has_sys_py and has_rust) else [])
            + (["Pistes A/C/D"] if (sys_name == "Linux" and has_gpu_hw and has_gpu_py and has_rust) else []),
            "note": (
                "Linux/WSL2 requis (io_uring, uvloop, CUDA Graphs)"
                if sys_name != "Linux"
                else (
                    "Pistes disponibles prêtes"
                    if (has_sys_py or has_gpu_py)
                    else "Installer extra `sys` (Piste B) et/ou `gpu` (Pistes A/C/D)"
                )
            ),
        },
        "lab04": {
            "status": "PRET" if (has_cpu_py and has_rust) else ("PARTIEL" if lab04_stacks else "INDISPONIBLE"),
            "stacks": lab04_stacks,
            "note": (
                "Python+ et Rust prêts"
                if (has_cpu_py and has_rust)
                else (
                    "Rust seul prêt (installer extra `cpu` pour Python+)"
                    if has_rust
                    else f"Installer extra `cpu` → {profiles['cpu']['install_hint']}"
                )
            ),
        },
        "lab05": {
            "status": "PRET" if lab05_ready else "INDISPONIBLE",
            "stacks": ["rust_cuda", "rattle_cuda"] if lab05_ready else [],
            "note": (
                "Binaires PTX/Rust/Rattle-CUDA détectés"
                if lab05_ready
                else "Nécessite Linux/WSL2 + GPU NVIDIA + bootstrap Rattle/Bazel (voir Projets/05.../Scripts/README.md)"
            ),
        },
    }

    return {
        "host": {
            "os": f"{sys_name} {platform.release()} ({platform.machine()})",
            "is_wsl": wsl_flag,
            "cpu": get_cpu_name(),
            "logical_cores": os.cpu_count() or 1,
            "ram_gib": get_ram_gib(),
            "active_python": sys.executable,
            "active_python_version": platform.python_version(),
            "local_venv_present": (REPO_ROOT / ".venv").is_dir(),
        },
        "toolchains": {
            "uv": uv_v,
            "rustc": rustc_v,
            "cargo": cargo_v,
            "bazel": bazel_v,
            "rattle_repo": str(rattle_path) if rattle_path else None,
            "gpu_nvidia": gpu_hw,
            "gnu_time": Path("/usr/bin/time").is_file() if sys_name == "Linux" else False,
        },
        "profiles": profiles,
        "readiness": readiness,
    }


def cmd_doctor(args: argparse.Namespace) -> int:
    info = detect_environment(
        pyplus_python=args.pyplus_python,
        gpu_python=args.gpu_python,
        sys_python=args.sys_python,
        rattle_repo=args.rattle_repo,
    )
    if args.json:
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0

    h = info["host"]
    tc = info["toolchains"]
    ram_s = f"{h['ram_gib']} GiB" if h["ram_gib"] is not None else "?"
    wsl_s = " [WSL2]" if h["is_wsl"] else ""
    print("=" * 80)
    print(f"Deep-dives Doctor | {h['os']}{wsl_s}")
    print(f"CPU : {h['cpu']} ({h['logical_cores']} threads logiques) | RAM : {ram_s}")
    print(f"Python actif : {h['active_python_version']} ({h['active_python']})")
    print(f"Venv local (.venv) : {'présent' if h['local_venv_present'] else 'absent'}")
    print("=" * 80)

    print("\n[Toolchains natives]")
    print(f"  uv         : {tc['uv'] or 'absent (recommandé : https://docs.astral.sh/uv/)'}")
    print(f"  rustc      : {tc['rustc'] or 'absent (https://rustup.rs)'}")
    print(f"  cargo      : {tc['cargo'] or 'absent'}")
    if tc["gpu_nvidia"]:
        g = tc["gpu_nvidia"]
        print(f"  GPU NVIDIA : {g['name']} (sm_{g['compute_cap'].replace('.', '')}, {g['vram_total']}, driver {g['driver']})")
    else:
        print("  GPU NVIDIA : non détecté (nvidia-smi absent)")
    print(f"  bazel      : {tc['bazel'] or 'absent (optionnel — requis uniquement pour Rattle)'}")
    print(f"  Rattle     : {tc['rattle_repo'] or 'absent (optionnel — bootstrap Linux x86-64)'}")

    print("\n[Profils Python épinglés]")
    for pname in ("cpu", "sys", "gpu", "charts"):
        p = info["profiles"][pname]
        if p["ok"]:
            pkgs = ", ".join(f"{k}=={v}" for k, v in p["packages"].items())
            extra = f" | CUDA OK ({p['gpu_name']})" if pname == "gpu" and p.get("cuda_available") else ""
            print(f"  [OK] {pname:6s} : Python {p['python_version']} ({p['python']})")
            print(f"               {pkgs}{extra}")
        else:
            reason = f" ({p['reason']})" if p.get("reason") else ""
            print(f"  [--] {pname:6s} : non installé{reason}")
            print(f"               -> {p['install_hint']}")

    print("\n[Disponibilité par Lab]")
    print(f"  {'Lab':8s} {'État':13s} {'Piles détectées':44s} Remarque")
    print("  " + "-" * 84)
    for lid in ("lab01", "lab01+", "lab02", "lab03", "lab04", "lab05"):
        r = info["readiness"][lid]
        st = r["status"]
        stacks_s = ", ".join(r["stacks"]) if r["stacks"] else "—"
        if len(stacks_s) > 43:
            stacks_s = stacks_s[:40] + "..."
        print(f"  {LABS[lid]['label']:8s} {st:13s} {stacks_s:44s} {r['note']}")

    print("\n[Commandes recommandées]")
    step = 1
    if not info["profiles"]["cpu"]["ok"]:
        print(f"  {step}. Installer l'environnement CPU épinglé :")
        print("     uv sync --extra cpu   # ou: python -m venv .venv && pip install -r requirements/cpu.txt")
        step += 1
    print(f"  {step}. Auditer les résultats publiés (instantané) :")
    print("     python repro.py verify-refs")
    step += 1
    print(f"  {step}. Lancer la voie de reproduction rapide (~30–60 s, non destructive) :")
    print("     python repro.py quick --profile cpu")
    if info["readiness"]["lab04"]["status"] in ("PRET", "PARTIEL"):
        print("     python repro.py quick --profile nn")
    if info["readiness"]["lab02"]["status"] == "PRET":
        print("     python repro.py quick --profile gpu")
    return 0


def cmd_list(_args: argparse.Namespace) -> int:
    print("=" * 80)
    print("Catalogue des Labs & Presets rapides — Deep-dives")
    print("=" * 80)
    print("\n[Labs disponibles (`python repro.py run <lab>`)]")
    for lid, meta in LABS.items():
        print(f"  {lid:7s} | {meta['title']}")
        print(f"          Profil Python : {meta['python_profile']} | OS : {meta['os_support']}")
        print(f"          Exemple       : {meta['example']}")
    print("\n[Presets rapides (`python repro.py quick --profile <nom>`)]")
    for pid, pmeta in QUICK_PRESETS.items():
        print(f"  {pid:7s} | {pmeta['title']} — {pmeta['description']}")
    print("  all     | Enchaîne automatiquement les presets compatibles avec cette machine")
    return 0


def cmd_verify_refs(_args: argparse.Namespace) -> int:
    print("=" * 80)
    print("Audit d'intégrité des datasets de référence publiés (LAB-01 → LAB-05)")
    print("=" * 80)
    overall_ok = True

    def report_row(lab: str, ok: bool, detail: str) -> None:
        nonlocal overall_ok
        if not ok:
            overall_ok = False
        badge = "[OK]" if ok else "[ERREUR]"
        print(f"  {badge:8s} {lab:8s} | {detail}")

    # LAB-01 / LAB-01+
    p1 = LABS["lab01"]["ref_json"]
    if p1.is_file():
        d = json.loads(p1.read_text(encoding="utf-8"))
        meta = d.get("metadata", {})
        exs = d.get("exercises", {})
        valid_c = sum(1 for e in exs.values() if e.get("checksum_valid"))
        raw_ok = 0
        raw_tot = 0
        for e in exs.values():
            for info in e.get("languages", {}).values():
                if info.get("status") == "ok":
                    raw_tot += 1
                    samples = info.get("compute_ms", {}).get("samples") or info.get("compute_ms", {}).get("runs")
                    if isinstance(samples, list) and len(samples) >= 1:
                        raw_ok += 1
        ok = len(exs) == 28 and valid_c == 28 and raw_ok == raw_tot and raw_tot > 0
        report_row(
            "LAB-01+",
            ok,
            f"{len(exs)}/28 exos · checksums {valid_c}/{len(exs)} · échantillons bruts {raw_ok}/{raw_tot} "
            f"(warmup={meta.get('warmup')}, runs={meta.get('runs')})",
        )
    else:
        report_row("LAB-01+", False, f"Fichier manquant : {p1}")

    # LAB-02
    p2 = LABS["lab02"]["ref_json"]
    if p2.is_file():
        d = json.loads(p2.read_text(encoding="utf-8"))
        meta = d.get("metadata", {})
        exs = d.get("exercises", {})
        valid_c = sum(1 for e in exs.values() if e.get("validation_ok"))
        raw_ok = 0
        raw_tot = 0
        for e in exs.values():
            for info in e.get("languages", {}).values():
                if info.get("status") == "ok":
                    raw_tot += 1
                    ksamples = info.get("kernel_ms", {}).get("samples") or info.get("kernel_ms", {}).get("runs")
                    has_e2e = isinstance(info.get("e2e_ms", {}).get("median"), (int, float))
                    if isinstance(ksamples, list) and len(ksamples) >= 1 and has_e2e:
                        raw_ok += 1
        ok = len(exs) == 16 and valid_c == 16 and raw_ok == raw_tot and raw_tot > 0
        report_row(
            "LAB-02",
            ok,
            f"{len(exs)}/16 exos · validations {valid_c}/{len(exs)} · kernel bruts + e2e {raw_ok}/{raw_tot} "
            f"(warmup={meta.get('warmup')}, runs={meta.get('runs')})",
        )
    else:
        report_row("LAB-02", False, f"Fichier manquant : {p2}")

    # LAB-03
    p3 = LABS["lab03"]["ref_json"]
    if p3.is_file():
        d = json.loads(p3.read_text(encoding="utf-8"))
        meta = d.get("metadata", {})
        exs = d.get("exercises", {})
        valid_c = sum(1 for e in exs.values() if e.get("validation_ok"))
        stacks_tot = 0
        stacks_ok = 0
        for e in exs.values():
            for st in e.get("stacks", {}).values():
                stacks_tot += 1
                has_stats = (
                    isinstance(st.get("kernel_ms", {}).get("median"), (int, float))
                    and isinstance(st.get("e2e_ms", {}).get("median"), (int, float))
                    and bool(st.get("checksum"))
                    and bool(st.get("valid", True))
                )
                if has_stats:
                    stacks_ok += 1
        ok = len(exs) == 16 and valid_c == 16 and stacks_ok == stacks_tot and stacks_tot > 0
        report_row(
            "LAB-03",
            ok,
            f"{len(exs)}/16 exos · validations {valid_c}/{len(exs)} · {stacks_ok}/{stacks_tot} configs kernel+e2e+checksum "
            f"(warmup={meta.get('warmup')}, runs={meta.get('runs')})",
        )
    else:
        report_row("LAB-03", False, f"Fichier manquant : {p3}")

    # LAB-04
    p4 = LABS["lab04"]["ref_json"]
    if p4.is_file():
        d = json.loads(p4.read_text(encoding="utf-8"))
        exs = d.get("exercises", {})
        valid_c = sum(1 for e in exs.values() if e.get("validation_ok"))
        meas_c = 0
        for e in exs.values():
            for m in ("mt", "1t"):
                for st in e.get(m, {}).values():
                    if st.get("status") == "ok" and "median_ms" in st and "checksum" in st:
                        meas_c += 1
        ok = len(exs) == 24 and valid_c == 24 and meas_c >= 144
        report_row(
            "LAB-04",
            ok,
            f"{len(exs)}/24 architectures · validations {valid_c}/{len(exs)} · {meas_c} mesures (MT + 1T)",
        )
    else:
        report_row("LAB-04", False, f"Fichier manquant : {p4}")

    # LAB-05
    p5 = LABS["lab05"]["ref_json"]
    if p5.is_file():
        d = json.loads(p5.read_text(encoding="utf-8"))
        meta = d.get("meta", {})
        j1_ok = bool(d.get("j1_hello_gpu", {}).get("bit_exact"))
        j2 = d.get("j2_duel_hote_pur", {})
        j2_ok_c = sum(1 for v in j2.values() if isinstance(v, dict) and v.get("valid"))
        j3 = d.get("j3_contrats_formels", {})
        j3_pos = bool(j3.get("positive_test", {}).get("bit_exact_vs_j1"))
        j3_negs = j3.get("negative_tests", {})
        j3_neg_ok = sum(1 for v in j3_negs.values() if isinstance(v, dict) and v.get("rejected_at_compile_time"))
        ok = j1_ok and j2_ok_c == len(j2) and len(j2) == 5 and j3_pos and j3_neg_ok == 3
        report_row(
            "LAB-05",
            ok,
            f"J1 bit-exact={j1_ok} · J2 {j2_ok_c}/{len(j2)} · J3 positif={j3_pos} + {j3_neg_ok}/3 rejets compile "
            f"(warmup={meta.get('warmup')}, runs={meta.get('runs')})",
        )
    else:
        report_row("LAB-05", False, f"Fichier manquant : {p5}")

    print("-" * 80)
    print("Verdict global :", "100 % CONFORME" if overall_ok else "ANOMALIE DÉTECTÉE")
    return 0 if overall_ok else 1


def normalize_lab_id(raw: str) -> str:
    key = raw.strip().lower()
    if key in LAB_ALIASES:
        return LAB_ALIASES[key]
    raise SystemExit(f"Lab inconnu '{raw}'. Valeurs acceptées : lab01, lab01+, lab02, lab03, lab04, lab05.")


def make_run_dir(tag: str, custom_dir: str | None = None) -> Path:
    if custom_dir:
        d = Path(custom_dir).expanduser().resolve()
    else:
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        d = REPRO_OUT_ROOT / f"{ts}_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def build_lab_command(
    lab_id: str,
    env_info: dict[str, Any],
    *,
    exercises: list[str] | None = None,
    langs: list[str] | None = None,
    runs: int = 5,
    warmup: int = 1,
    piste: str = "B",
    family: list[str] | None = None,
    modes: list[str] | None = None,
    threads: int | None = None,
    rattle_mode: str | None = None,
    rattle_repo: str | None = None,
    pyplus_python: str | None = None,
    gpu_python: str | None = None,
    sys_python: str | None = None,
    output_json: Path | None = None,
    write_canonical: bool = False,
    include_rattle: bool = False,
    extra_args: list[str] | None = None,
) -> tuple[list[str], str | None]:
    meta = LABS[lab_id]
    runner = str(meta["runner"])
    py_exe = sys.executable
    cmd: list[str] = [py_exe, runner]
    warning: str | None = None

    has_rust = bool(env_info["toolchains"]["cargo"] and env_info["toolchains"]["rustc"])
    has_rattle = bool(
        platform.system() == "Linux"
        and env_info["toolchains"]["rattle_repo"]
        and env_info["toolchains"]["bazel"]
    )
    cpu_py = pyplus_python or env_info["profiles"]["cpu"].get("python")
    gpu_py = gpu_python or env_info["profiles"]["gpu"].get("python")
    sys_py = sys_python or env_info["profiles"]["sys"].get("python")
    rattle_dir = rattle_repo or env_info["toolchains"].get("rattle_repo")

    if lab_id in ("lab01", "lab01+"):
        cmd.extend(["--runs", str(runs), "--warmup", str(warmup)])
        if exercises:
            cmd.extend(["--exercises", *exercises])
        chosen_langs = list(langs) if langs else []
        if not chosen_langs:
            chosen_langs = ["python"]
            if lab_id == "lab01+" and cpu_py:
                chosen_langs.append("python_plus")
            if has_rust:
                chosen_langs.append("rust")
            if include_rattle and has_rattle:
                chosen_langs.append("rattle")
        cmd.extend(["--langs", *chosen_langs])
        if "python_plus" in chosen_langs and cpu_py:
            cmd.extend(["--pyplus-python", str(cpu_py)])
        if "rattle" in chosen_langs:
            if rattle_dir:
                cmd.extend(["--rattle-repo", str(rattle_dir)])
            if rattle_mode:
                cmd.extend(["--rattle-mode", rattle_mode])
        if not write_canonical:
            cmd.append("--no-update-md")
            if output_json is not None:
                cmd.extend(["--output-json", str(output_json)])

    elif lab_id == "lab02":
        cmd.extend(["--runs", str(runs), "--warmup", str(warmup)])
        if exercises:
            cmd.extend(["--exercises", *exercises])
        chosen_langs = list(langs) if langs else list(env_info["readiness"]["lab02"]["stacks"])
        if not chosen_langs:
            return [], "Aucune pile LAB-02 disponible sur cette machine (installer Rust et/ou profil `gpu` sous Linux/WSL2)."
        cmd.extend(["--langs", *chosen_langs])
        if gpu_py:
            cmd.extend(["--gpu-python", str(gpu_py)])
        if not write_canonical:
            cmd.append("--no-update-md")
            if output_json is not None:
                cmd.extend(["--output-json", str(output_json)])

    elif lab_id == "lab03":
        if platform.system() != "Linux":
            return [], "LAB-03 nécessite Linux ou WSL2 (io_uring, uvloop, CUDA Graphs)."
        cmd.extend(["--piste", piste, "--runs", str(runs), "--warmup", str(warmup)])
        if exercises:
            cmd.extend(["--exercises", *exercises])
        if gpu_py:
            cmd.extend(["--gpu-python", str(gpu_py)])
        if sys_py:
            cmd.extend(["--sys-python", str(sys_py)])
        if not write_canonical:
            cmd.append("--no-update-md")
            if output_json is not None:
                cmd.extend(["--output-json", str(output_json)])

    elif lab_id == "lab04":
        cmd.extend(["--runs", str(runs), "--warmup", str(warmup)])
        if exercises:
            cmd.extend(["--only", *exercises])
        if family:
            cmd.extend(["--family", *family])
        chosen_langs = list(langs) if langs else []
        if not chosen_langs:
            if cpu_py:
                chosen_langs.append("python_plus")
            if has_rust:
                chosen_langs.append("rust")
            if include_rattle and has_rattle:
                chosen_langs.append("rattle")
        if not chosen_langs:
            return [], "Aucune pile LAB-04 disponible (installer extra `cpu` et/ou Rust)."
        cmd.extend(["--langs", *chosen_langs])
        if modes:
            cmd.extend(["--modes", *modes])
        if threads is not None:
            cmd.extend(["--threads", str(threads)])
        if "python_plus" in chosen_langs and cpu_py:
            cmd.extend(["--pyplus-python", str(cpu_py)])
        if "rattle" in chosen_langs:
            if rattle_dir:
                cmd.extend(["--rattle-repo", str(rattle_dir)])
            if rattle_mode:
                cmd.extend(["--rattle-mode", rattle_mode])
        if not write_canonical:
            cmd.append("--no-update-md")
            if output_json is not None:
                cmd.extend(["--output-json", str(output_json)])

    elif lab_id == "lab05":
        if platform.system() != "Linux":
            return [], "LAB-05 nécessite Linux / WSL2 + GPU NVIDIA + Rattle/Bazel."
        cmd.extend(["--runs", str(runs), "--warmup", str(warmup)])
        if not write_canonical and output_json is not None:
            cmd.extend(["--output-json", str(output_json)])

    if extra_args:
        cmd.extend(extra_args)

    return cmd, warning


def _parse_lab04_chk(chk: str) -> tuple[str, list[float]]:
    parts = dict(item.split("=", 1) for item in chk.split(",") if "=" in item)
    exact = parts.get("exact", chk)
    vals = [float(parts[k]) for k in ("v0", "v1", "v2") if k in parts]
    return exact, vals


def _compare_lab04_chk(a: str, b: str) -> bool:
    ea, va = _parse_lab04_chk(a)
    eb, vb = _parse_lab04_chk(b)
    if ea != eb or len(va) != len(vb):
        return False
    for x, y in zip(va, vb):
        tol = max(2e-3, 1e-2 * max(abs(x), abs(y)))
        if abs(x - y) > tol:
            return False
    return True


def _compare_fp_chk(a: str, b: str, rel_tol: float = 1e-3) -> bool:
    if a == b:
        return True
    if a.startswith("fp:") and b.startswith("fp:"):
        va = [float(x) for x in a[3:].split(":")]
        vb = [float(x) for x in b[3:].split(":")]
        if len(va) != len(vb):
            return False
        for x, y in zip(va, vb):
            if math.isnan(x) or math.isnan(y):
                return False
            denom = max(abs(x), abs(y), 1e-6)
            if abs(x - y) / denom > rel_tol:
                return False
        return True
    return False


def compare_with_reference(lab_id: str, run_json_path: Path) -> dict[str, Any]:
    ref_path = LABS[lab_id]["ref_json"]
    report: dict[str, Any] = {
        "lab": lab_id,
        "output_json": str(run_json_path),
        "reference_json": str(ref_path),
        "all_checksums_match_ref": True,
        "exercises": [],
    }
    if not run_json_path.is_file() or not ref_path.is_file():
        return report

    run_data = json.loads(run_json_path.read_text(encoding="utf-8"))
    ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
    run_exs = run_data.get("exercises", {})
    ref_exs = ref_data.get("exercises", {})

    print("\n" + "-" * 80)
    print(f"Comparaison avec la référence publiée ({LABS[lab_id]['label']})")
    print("-" * 80)

    if lab_id in ("lab01", "lab01+"):
        for k, ex in run_exs.items():
            ref_ex = ref_exs.get(k, {})
            ref_chk = ref_ex.get("checksum")
            run_chk = ex.get("checksum")
            local_ok = bool(ex.get("checksum_valid"))
            ref_match = bool(local_ok and ref_chk is not None and run_chk == ref_chk)
            if not ref_match:
                report["all_checksums_match_ref"] = False
            langs = ex.get("languages", {})
            scores = {
                l: round(info["compute_ms"]["median"], 3)
                for l, info in langs.items()
                if info.get("status") == "ok"
            }
            speedups: dict[str, float] = {}
            if "python" in scores and scores["python"] > 0:
                for l, ms in scores.items():
                    if l != "python" and ms > 0:
                        speedups[f"{l}_vs_python"] = round(scores["python"] / ms, 2)
            score_str = " | ".join(f"{l}={ms:.3f} ms" for l, ms in scores.items())
            sp_str = " · ".join(f"{k2}={v:.1f}×" for k2, v in speedups.items())
            badge = "[OK]" if ref_match else "[DIFF]"
            print(f"  {badge:6s} {ex.get('id', k):5s} | {score_str}" + (f" ({sp_str})" if sp_str else ""))
            report["exercises"].append({
                "id": ex.get("id", k),
                "key": k,
                "medians_ms": scores,
                "speedups": speedups,
                "checksum": run_chk,
                "ref_checksum": ref_chk,
                "matches_ref": ref_match,
            })

    elif lab_id == "lab04":
        for k, ex in run_exs.items():
            ref_ex = ref_exs.get(k, {})
            ref_chk = None
            for m in ("mt", "1t"):
                for st in ref_ex.get(m, {}).values():
                    if st.get("status") == "ok" and st.get("checksum"):
                        ref_chk = st["checksum"]
                        break
                if ref_chk:
                    break
            scores: dict[str, float] = {}
            chks: list[str] = []
            for m in ("mt", "1t"):
                for l, st in ex.get(m, {}).items():
                    if st.get("status") == "ok":
                        scores[f"{l}:{m}"] = round(st["median_ms"], 3)
                        chks.append(st["checksum"])
            local_ok = bool(ex.get("validation_ok"))
            ref_match = bool(local_ok and ref_chk and chks and all(_compare_lab04_chk(c, ref_chk) for c in chks))
            if not ref_match:
                report["all_checksums_match_ref"] = False
            score_str = " | ".join(f"{l}={ms:.2f} ms" for l, ms in scores.items())
            badge = "[OK]" if ref_match else "[DIFF]"
            print(f"  {badge:6s} {ex.get('id', k):5s} | {score_str}")
            report["exercises"].append({
                "id": ex.get("id", k),
                "key": k,
                "medians_ms": scores,
                "ref_checksum": ref_chk,
                "matches_ref": ref_match,
            })

    elif lab_id == "lab02":
        for k, ex in run_exs.items():
            ref_ex = ref_exs.get(k, {})
            ref_chk = ref_ex.get("checksum")
            run_chk = ex.get("checksum")
            local_ok = bool(ex.get("validation_ok"))
            ref_match = bool(local_ok and ref_chk and run_chk and _compare_fp_chk(run_chk, ref_chk, rel_tol=1e-3))
            if not ref_match:
                report["all_checksums_match_ref"] = False
            scores = {
                l: {
                    "kernel_ms": round(info["kernel_ms"]["median"], 3),
                    "e2e_ms": round(info["e2e_ms"]["median"], 3),
                }
                for l, info in ex.get("languages", {}).items()
                if info.get("status") == "ok"
            }
            score_str = " | ".join(f"{l}=K:{v['kernel_ms']}ms/E2E:{v['e2e_ms']}ms" for l, v in scores.items())
            badge = "[OK]" if ref_match else "[DIFF]"
            print(f"  {badge:6s} {ex.get('id', k):5s} | {score_str}")
            report["exercises"].append({
                "id": ex.get("id", k),
                "key": k,
                "medians_ms": scores,
                "checksum": run_chk,
                "ref_checksum": ref_chk,
                "matches_ref": ref_match,
            })

    elif lab_id == "lab03":
        for k, ex in run_exs.items():
            ref_ex = ref_exs.get(k, {})
            ref_chk = ref_ex.get("ref_checksum")
            run_chk = ex.get("ref_checksum")
            local_ok = bool(ex.get("validation_ok"))
            ref_match = bool(local_ok and ref_chk and run_chk and _compare_fp_chk(run_chk, ref_chk, rel_tol=5e-3))
            if not ref_match:
                report["all_checksums_match_ref"] = False
            scores = {
                s_k: round(st["metric_val"], 2)
                for s_k, st in ex.get("stacks", {}).items()
                if isinstance(st, dict) and "metric_val" in st
            }
            badge = "[OK]" if ref_match else "[DIFF]"
            print(f"  {badge:6s} {ex.get('id', k):5s} | gagnant={ex.get('winner_label')} ({ex.get('best_score')})")
            report["exercises"].append({
                "id": ex.get("id", k),
                "key": k,
                "metrics": scores,
                "matches_ref": ref_match,
            })

    return report


def execute_command(cmd: list[str], dry_run: bool) -> int:
    printable = " ".join(f'"{c}"' if " " in c else c for c in cmd)
    print(f"\n$ {printable}", flush=True)
    if dry_run:
        return 0
    sys.stdout.flush()
    sys.stderr.flush()
    proc = subprocess.run(cmd)
    return proc.returncode


def cmd_quick(args: argparse.Namespace) -> int:
    env_info = detect_environment(
        pyplus_python=args.pyplus_python,
        gpu_python=args.gpu_python,
        sys_python=args.sys_python,
        rattle_repo=args.rattle_repo,
    )

    if args.profile == "all":
        profiles_to_run = ["cpu"]
        if env_info["readiness"]["lab04"]["stacks"]:
            profiles_to_run.append("nn")
        if env_info["readiness"]["lab02"]["status"] == "PRET":
            profiles_to_run.append("gpu")
        if platform.system() == "Linux" and env_info["profiles"]["sys"]["ok"] and env_info["toolchains"]["cargo"]:
            profiles_to_run.append("sys")
    else:
        profiles_to_run = [args.profile]

    run_dir = make_run_dir(f"quick_{args.profile}", args.output_dir) if not args.dry_run else REPRO_OUT_ROOT / "dry_run"
    print("=" * 80)
    print(f"Deep-dives — Voie de reproduction rapide (profil: {args.profile})")
    print(f"Protocole : {args.warmup} warmup + {args.runs} runs (médiane + échantillons bruts + checksums)")
    print(f"Sorties isolées : {run_dir} (Resultats/ et notes Obsidian préservés)")
    print("=" * 80)

    summary: dict[str, Any] = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "profile": args.profile,
        "warmup": args.warmup,
        "runs": args.runs,
        "host": env_info["host"],
        "steps": [],
    }
    overall_rc = 0

    for prof in profiles_to_run:
        preset = QUICK_PRESETS[prof]
        lab_id = preset["lab"]
        out_json = run_dir / f"{prof}_{lab_id.replace('+', 'plus')}.json"
        print(f"\n>>> Preset `{prof}` : {preset['title']} ({preset['description']})")

        cmd, err = build_lab_command(
            lab_id,
            env_info,
            exercises=preset.get("exercises"),
            runs=args.runs,
            warmup=args.warmup,
            piste=preset.get("piste", "B"),
            modes=preset.get("modes"),
            threads=args.threads,
            rattle_mode=args.rattle_mode,
            rattle_repo=args.rattle_repo,
            pyplus_python=args.pyplus_python,
            gpu_python=args.gpu_python,
            sys_python=args.sys_python,
            output_json=out_json,
            write_canonical=False,
            include_rattle=args.include_rattle,
        )
        if err:
            print(f"  [ERREUR] {err}", file=sys.stderr)
            overall_rc = 2
            continue

        rc = execute_command(cmd, dry_run=args.dry_run)
        if rc != 0:
            overall_rc = rc
        if not args.dry_run and out_json.is_file():
            cmp_rep = compare_with_reference(lab_id, out_json)
            if not cmp_rep["all_checksums_match_ref"]:
                overall_rc = 1
            summary["steps"].append({"preset": prof, "exit_code": rc, "comparison": cmp_rep})

    if not args.dry_run:
        summary_path = run_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n" + "=" * 80)
        print(f"Synthèse sauvegardée : {summary_path}")
        print("Statut final :", "SUCCÈS (100 % conforme aux checksums de référence)" if overall_rc == 0 else f"TERMINÉ AVEC CODE {overall_rc}")
        print("=" * 80)

    return overall_rc


def cmd_run(args: argparse.Namespace) -> int:
    lab_id = normalize_lab_id(args.lab)
    env_info = detect_environment(
        pyplus_python=args.pyplus_python,
        gpu_python=args.gpu_python,
        sys_python=args.sys_python,
        rattle_repo=args.rattle_repo,
    )

    extra_args = list(args.extra_args or [])
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]

    out_json: Path | None = None
    if not args.write_canonical:
        if args.output:
            out_json = Path(args.output).expanduser().resolve()
            out_json.parent.mkdir(parents=True, exist_ok=True)
        elif not args.dry_run:
            run_dir = make_run_dir(lab_id.replace("+", "plus"))
            out_json = run_dir / f"{lab_id.replace('+', 'plus')}.json"
        else:
            out_json = REPRO_OUT_ROOT / "dry_run" / f"{lab_id.replace('+', 'plus')}.json"

    cmd, err = build_lab_command(
        lab_id,
        env_info,
        exercises=args.exercises,
        langs=args.langs,
        runs=args.runs,
        warmup=args.warmup,
        piste=args.piste,
        family=args.family,
        modes=args.modes,
        threads=args.threads,
        rattle_mode=args.rattle_mode,
        rattle_repo=args.rattle_repo,
        pyplus_python=args.pyplus_python,
        gpu_python=args.gpu_python,
        sys_python=args.sys_python,
        output_json=out_json,
        write_canonical=args.write_canonical,
        include_rattle=args.include_rattle,
        extra_args=extra_args,
    )
    if err:
        print(f"[ERREUR] {err}", file=sys.stderr)
        return 2

    rc = execute_command(cmd, dry_run=args.dry_run)
    if not args.dry_run and not args.write_canonical and out_json is not None and out_json.is_file():
        compare_with_reference(lab_id, out_json)
    return rc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="repro.py",
        description="Point d'entrée unique de reproduction du dépôt Deep-dives (LAB-01 → LAB-05).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Exemples rapides :\n"
            "  python repro.py doctor\n"
            "  python repro.py verify-refs\n"
            "  python repro.py quick --profile cpu\n"
            "  python repro.py quick --profile nn\n"
            "  python repro.py run lab01+ --exercises EX01 EX02 EX11\n"
            "  python repro.py run lab04 --exercises EX01 EX24 --modes mt\n"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # doctor / check
    p_doc = sub.add_parser("doctor", aliases=["check"], help="Diagnostique la machine, les toolchains et les labs prêts")
    p_doc.add_argument("--json", action="store_true", help="Sortie structurée JSON")
    p_doc.add_argument("--pyplus-python", type=str, default=None)
    p_doc.add_argument("--gpu-python", type=str, default=None)
    p_doc.add_argument("--sys-python", type=str, default=None)
    p_doc.add_argument("--rattle-repo", type=str, default=None)
    p_doc.set_defaults(func=cmd_doctor)

    # list
    p_list = sub.add_parser("list", help="Affiche les labs disponibles et les presets rapides")
    p_list.set_defaults(func=cmd_list)

    # verify-refs
    p_ver = sub.add_parser("verify-refs", help="Audite l'intégrité des JSON de référence publiés (LAB-01 → LAB-05)")
    p_ver.set_defaults(func=cmd_verify_refs)

    # quick
    p_q = sub.add_parser("quick", help="Voie de reproduction rapide (warmup + 5 runs + vérification checksums)")
    p_q.add_argument(
        "--profile",
        choices=["cpu", "nn", "gpu", "sys", "all"],
        default="cpu",
        help="Preset rapide à rejouer (défaut: cpu)",
    )
    p_q.add_argument("--runs", type=int, default=5, help="Nombre de runs mesurés (défaut: 5)")
    p_q.add_argument("--warmup", type=int, default=1, help="Nombre de runs de chauffe (défaut: 1)")
    p_q.add_argument("--threads", type=int, default=None, help="Nombre de threads MT pour LAB-04")
    p_q.add_argument("--include-rattle", action="store_true", help="Inclure Rattle (build Bazel) s'il est installé")
    p_q.add_argument("--rattle-mode", choices=["unproved-o3", "proved-o3"], default="proved-o3")
    p_q.add_argument("--rattle-repo", type=str, default=None)
    p_q.add_argument("--pyplus-python", type=str, default=None)
    p_q.add_argument("--gpu-python", type=str, default=None)
    p_q.add_argument("--sys-python", type=str, default=None)
    p_q.add_argument("--output-dir", type=str, default=None, help="Dossier de sortie personnalisé (défaut: repro_runs/<ts>)")
    p_q.add_argument("--dry-run", action="store_true", help="Affiche les commandes sans les exécuter")
    p_q.set_defaults(func=cmd_quick)

    # run
    p_run = sub.add_parser("run", help="Lance un lab spécifique (lab01, lab01+, lab02, lab03, lab04, lab05)")
    p_run.add_argument("lab", help="Identifiant du lab : lab01, lab01+, lab02, lab03, lab04, lab05")
    p_run.add_argument("--exercises", nargs="*", help="Filtrer sur certains exercices (ex: EX01 EX02 ou ex01_sieve)")
    p_run.add_argument("--langs", nargs="*", help="Filtrer sur certaines piles/langages")
    p_run.add_argument("--runs", type=int, default=5, help="Nombre de runs mesurés (défaut: 5)")
    p_run.add_argument("--warmup", type=int, default=1, help="Nombre de runs de chauffe (défaut: 1)")
    p_run.add_argument("--piste", choices=["A", "B", "C", "D", "all"], default="B", help="Piste LAB-03 (défaut: B)")
    p_run.add_argument("--family", nargs="*", help="Familles LAB-04 (ex: F1 F8)")
    p_run.add_argument("--modes", nargs="*", choices=["mt", "1t"], help="Modes LAB-04 (mt / 1t)")
    p_run.add_argument("--threads", type=int, default=None, help="Nombre de threads MT pour LAB-04")
    p_run.add_argument("--include-rattle", action="store_true", help="Inclure Rattle dans la sélection auto")
    p_run.add_argument("--rattle-mode", choices=["unproved-o3", "proved-o3"], default=None)
    p_run.add_argument("--rattle-repo", type=str, default=None)
    p_run.add_argument("--pyplus-python", type=str, default=None)
    p_run.add_argument("--gpu-python", type=str, default=None)
    p_run.add_argument("--sys-python", type=str, default=None)
    p_run.add_argument("--output", type=str, default=None, help="Chemin JSON de sortie isolé")
    p_run.add_argument(
        "--write-canonical",
        action="store_true",
        help="Autoriser la mise à jour des Resultats/ officiels et notes Obsidian (désactivé par défaut)",
    )
    p_run.add_argument("--dry-run", action="store_true", help="Affiche la commande sans l'exécuter")
    p_run.set_defaults(func=cmd_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    passthrough: list[str] = []
    if "--" in raw_argv:
        idx = raw_argv.index("--")
        passthrough = raw_argv[idx + 1 :]
        raw_argv = raw_argv[:idx]
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    args.extra_args = passthrough
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
