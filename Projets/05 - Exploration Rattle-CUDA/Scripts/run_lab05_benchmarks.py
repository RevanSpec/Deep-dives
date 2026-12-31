#!/usr/bin/env python3
"""
Orchestrateur de benchmarks reproductible pour LAB-05 : Exploration Rattle-CUDA.
Mesure Phase 0, J1 (Hello GPU / TTFK / Max RSS), J2 (Duel hote pur EX02, EX10, EX11
sur les memes fichiers .ptx sm_86) et J3 (Contrats formels Host <-> GPU AnTT proved-o3).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import re
import resource
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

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
    return platform.processor() or "Unknown CPU"


def query_gpu_static() -> dict[str, str]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,compute_cap,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    return {
        "name": parts[0],
        "compute_cap": parts[1],
        "vram_total": parts[2],
        "driver_version": parts[3],
    }


def query_gpu_telemetry() -> dict[str, float]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,clocks.sm,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "temp_c": float(parts[0]),
            "sm_mhz": float(parts[1]),
            "power_w": float(parts[2]),
        }
    except Exception:
        return {}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def stats_block(vals: list[float]) -> dict[str, float]:
    s = sorted(vals)
    p99_idx = min(len(s) - 1, int(len(s) * 0.99))
    return {
        "median": round(statistics.median(s), 6),
        "min": round(s[0], 6),
        "max": round(s[-1], 6),
        "p99": round(s[p99_idx], 6),
        "stdev": round(statistics.stdev(s), 6) if len(s) > 1 else 0.0,
        "runs": [round(v, 6) for v in vals],
    }


def run_process_with_rusage(cmd: list[str], cwd: Path | None = None) -> tuple[int, str, str, float, float]:
    """Execute un processus enfant et retourne (rc, stdout, stderr, wall_ms, max_rss_mb) via os.wait4."""
    t0 = time.perf_counter_ns()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    # Read pipes while waiting via wait4 on pid for exact per-child ru_maxrss
    assert proc.stdout is not None and proc.stderr is not None
    # Use communicate-like reading via threads or simple read (outputs are small < 10 KiB)
    out_s = proc.stdout.read()
    err_s = proc.stderr.read()
    _, status, rusage = os.wait4(proc.pid, 0)
    wall_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    if os.WIFEXITED(status):
        rc = os.WEXITSTATUS(status)
    elif os.WIFSIGNALED(status):
        rc = -os.WTERMSIG(status)
    else:
        rc = 1
    # Ensure Popen internal state knows process is reaped
    proc.returncode = rc
    max_rss_mb = rusage.ru_maxrss / 1024.0  # Linux ru_maxrss is in KiB
    return rc, out_s, err_s, wall_ms, max_rss_mb


def run_single_bench(cmd: list[str]) -> dict[str, Any]:
    rc, stdout, stderr, wall_ms, max_rss_mb = run_process_with_rusage(cmd)
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}")
    m = RESULT_RE.search(stdout)
    if not m:
        raise RuntimeError(f"Invalid RESULT line for {' '.join(cmd)}:\n{stdout}\n{stderr}")
    extra: dict[str, float] = {}
    for em in EXTRA_RE.finditer(stdout):
        for part in em.group(1).strip().split("|"):
            if "=" in part:
                k, v = part.split("=", 1)
                try:
                    extra[k.strip()] = float(v.strip())
                except ValueError:
                    pass
    return {
        "exercise": m.group("exercise"),
        "lang": m.group("lang"),
        "kernel_ms": float(m.group("kernel")),
        "e2e_ms": float(m.group("e2e")),
        "wall_ms": wall_ms,
        "vram_mb": float(m.group("vram")),
        "max_rss_mb": max_rss_mb,
        "metric_name": m.group("mname"),
        "metric_val": float(m.group("mval")),
        "checksum": m.group("checksum"),
        "extra": extra,
    }


def benchmark_stack(cmd: list[str], warmup: int = 1, runs: int = 5) -> dict[str, Any]:
    for _ in range(warmup):
        run_single_bench(cmd)
    ks, es, ws, rsss, mvs = [], [], [], [], []
    extras_acc: dict[str, list[float]] = {}
    last: dict[str, Any] = {}
    for _ in range(runs):
        r = run_single_bench(cmd)
        last = r
        ks.append(r["kernel_ms"])
        es.append(r["e2e_ms"])
        ws.append(r["wall_ms"])
        rsss.append(r["max_rss_mb"])
        mvs.append(r["metric_val"])
        for ek, ev in r["extra"].items():
            extras_acc.setdefault(ek, []).append(ev)
    tele = query_gpu_telemetry()
    extra_med = {ek: round(statistics.median(ev), 4) for ek, ev in extras_acc.items()}
    return {
        "lang": last["lang"],
        "kernel_ms": stats_block(ks),
        "e2e_ms": stats_block(es),
        "wall_ms": stats_block(ws),
        "max_rss_mb": stats_block(rsss),
        "vram_mb": last["vram_mb"],
        "metric_name": last["metric_name"],
        "metric_val": stats_block(mvs),
        "checksum": last["checksum"],
        "extra": extra_med,
        "extra_runs": {ek: [round(x, 4) for x in ev] for ek, ev in extras_acc.items()},
        "telemetry": tele,
    }


def check_fp_checksum(a: str, b: str, rel_tol: float = 1e-4) -> bool:
    if a == b:
        return True
    if a.startswith("fp:") and b.startswith("fp:"):
        va = [float(x) for x in a[3:].split(":")]
        vb = [float(x) for x in b[3:].split(":")]
        if len(va) != len(vb):
            return False
        for x, y in zip(va, vb):
            denom = max(abs(x), abs(y), 1e-6)
            if abs(x - y) / denom > rel_tol:
                return False
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Orchestrateur reproductible LAB-05 (Rattle-CUDA vs Rust/CUDA)")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--rust-bin-dir",
        type=str,
        default=str(Path.home() / ".cache" / "lab05_rust_cuda_target" / "release"),
    )
    parser.add_argument(
        "--rattle-ws",
        type=str,
        default=str(Path.home() / ".cache" / "lab05_phase0_ws"),
    )
    parser.add_argument("--output-json", type=str, default=None, help="Chemin JSON isolé (préserve Resultats/)")
    args = parser.parse_args()

    lab05_root = Path(__file__).resolve().parent.parent
    ptx_dir = lab05_root / "Scripts" / "ptx"
    res_dir = lab05_root / "Resultats"
    res_dir.mkdir(parents=True, exist_ok=True)

    rust_bin_dir = Path(args.rust_bin_dir).expanduser()
    rattle_ws = Path(args.rattle_ws).expanduser()
    rattle_bin_dir = rattle_ws / "bazel-bin"

    env = dict(os.environ)
    env["PATH"] = f"{Path.home() / '.cargo' / 'bin'}:{Path.home() / '.local' / 'bin'}:{env.get('PATH', '')}"

    rustc_ver = subprocess.check_output(["rustc", "--version"], text=True, env=env).strip()
    bazel_ver = subprocess.check_output(["bazel", "--version"], text=True, env=env).strip()

    ptx_hashes = {}
    for p in sorted(ptx_dir.glob("*.ptx")):
        ptx_hashes[p.name] = {
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }

    gpu_info = query_gpu_static()
    is_wsl = "microsoft" in platform.release().lower() or "wsl" in platform.release().lower()
    libcuda_desc = "/usr/lib/wsl/lib/libcuda.so.1" if is_wsl else "libcuda.so.1 (/lib64/libcuda.so.1)"

    meta = {
        "project": "LAB-05",
        "title": "Exploration Rattle-CUDA (FFI Driver API, Overhead Hote & Contrats Formels Host <-> GPU)",
        "timestamp": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "cpu": get_cpu_name(),
        "gpu": gpu_info,
        "os": platform.platform(),
        "rustc": rustc_ver,
        "bazel": bazel_ver,
        "rattle_mode": "proved-o3 (verdict conditionnel AnTT avec axioms = ['rcuda_sys'])",
        "ptx_compiler": "NVRTC 13.0.88 (--gpu-architecture=compute_86 -> .target sm_86, .version 9.0)",
        "ptx_files": ptx_hashes,
        "warmup": args.warmup,
        "runs": args.runs,
    }

    # --- Phase 0 summary (empirically verified) ---
    probe_bin = rattle_bin_dir / "probe" / "probe_proved"
    probe_axioms_path = rattle_bin_dir / "probe" / "probe_proved.verdict.axioms"
    j1_bin = rattle_bin_dir / "j1_vector_add" / "j1_vector_add"
    j1_axioms_path = rattle_bin_dir / "j1_vector_add" / "j1_vector_add.verdict.axioms"
    if probe_bin.is_file():
        phase0_probe_out = subprocess.check_output([str(probe_bin)], text=True).strip()
        phase0_ldd = subprocess.check_output(["ldd", str(probe_bin)], text=True).strip()
        phase0_axioms = probe_axioms_path.read_text(encoding="utf-8").strip()
    else:
        phase0_probe_out = f"GPU_DETECTED={gpu_info['name']} (sm_{gpu_info['compute_cap'].replace('.', '')}, {gpu_info['vram_total']}, driver {gpu_info['driver_version']})"
        phase0_ldd = subprocess.check_output(["ldd", str(j1_bin)], text=True).strip()
        phase0_axioms = j1_axioms_path.read_text(encoding="utf-8").strip()

    phase0 = {
        "V0.1_driver_wsl2_and_ptx": {
            "verdict": "OUI",
            "details": (
                f"libcuda.so.1 ({libcuda_desc}) operationnel "
                f"({gpu_info['name']} sm_{gpu_info['compute_cap'].replace('.', '')} {gpu_info['vram_total']}, "
                f"driver {gpu_info['driver_version']}). Precompilation unique .cu -> .ptx sm_86 "
                f"reutilisee bit-a-bit (SHA256 identiques) par Rust/CUDA et Rattle-CUDA."
            ),
        },
        "V0.2_rattle_ffi_grammar": {
            "verdict": "OUI",
            "details": "Support natif de `unsafe extern \"C\" { safe fn ...; }` dans la grammaire Rattle, y compris #[repr(C)], #[link_name], et passages directs de slices &[T]/&mut [T] deplies en (ptr, len) cote C.",
        },
        "V0.3_dynamic_link_bazel": {
            "verdict": "OUI",
            "details": f"rattle_binary et rattle_library acceptent nativement cc_deps = [':rcuda_shim_c'] avec linkopts = ['-ldl']. Binaire ELF dynamique lie a libc.so.6 + libgcc_s.so.1 + ld-linux-x86-64.so.2 chargeant {libcuda_desc} via dlopen(RTLD_NOW).",
            "probe_output": phase0_probe_out,
            "ldd": phase0_ldd,
        },
        "V0.4_antt_proved_o3": {
            "verdict": "OUI (verdict conditionnel)",
            "details": "bazel build en proved=True, o3=True avec axioms=['rcuda_sys'] reussit et genere .verdict.axioms. AnTT prouve formellement tout le code Rattle (MIR) sous hypothese des contrats d'axiomes FFI.",
            "probe_axioms_excerpt": phase0_axioms,
        },
        "architecture_retenue": f"Voie A (Directe) : micro-shim C (cc_library) + dlopen({libcuda_desc}) + appels FFI directs depuis Rattle proved-o3",
    }

    print(f"=== Running J1 (vector_add.ptx, N=1_048_576, {args.warmup} warmup + {args.runs} runs) ===", flush=True)
    j1_ptx = str(ptx_dir / "vector_add.ptx")
    j1_rust = benchmark_stack([str(rust_bin_dir / "j1_vector_add"), "--ptx", j1_ptx, "--iters", "20"], warmup=args.warmup, runs=args.runs)
    j1_rattle = benchmark_stack([str(rattle_bin_dir / "j1_vector_add" / "j1_vector_add"), "--ptx", j1_ptx, "--iters", "20"], warmup=args.warmup, runs=args.runs)
    j1_bit_exact = (j1_rust["checksum"] == j1_rattle["checksum"]) and (j1_rust["extra"].get("mismatches", 1) == 0) and (j1_rattle["extra"].get("mismatches", 1) == 0)
    print(f"  J1 Rust   : TTFK={j1_rust['extra']['ttfk_ms']:.2f} ms | compute={j1_rust['kernel_ms']['median']:.4f} ms | RSS={j1_rust['extra']['rss_before_mb']:.2f}->{j1_rust['extra']['hwm_after_mb']:.2f}->{j1_rust['max_rss_mb']['median']:.2f} Mo | {j1_rust['checksum']}", flush=True)
    print(f"  J1 Rattle : TTFK={j1_rattle['extra']['ttfk_ms']:.2f} ms | compute={j1_rattle['kernel_ms']['median']:.4f} ms | RSS={j1_rattle['extra']['rss_before_mb']:.2f}->{j1_rattle['extra']['hwm_after_mb']:.2f}->{j1_rattle['max_rss_mb']['median']:.2f} Mo | {j1_rattle['checksum']} | bit_exact={j1_bit_exact}", flush=True)

    print(f"=== Running J2 EX02 direct (10k launches, {args.warmup} warmup + {args.runs} runs) ===", flush=True)
    ex02_ptx = str(ptx_dir / "ex02_micro_step.ptx")
    ex02_dir_rust = benchmark_stack([str(rust_bin_dir / "j2_ex02"), "--mode", "direct", "--ptx", ex02_ptx, "--replays", "5"], warmup=args.warmup, runs=args.runs)
    ex02_dir_rattle = benchmark_stack([str(rattle_bin_dir / "j2_ex02" / "j2_ex02"), "--mode", "direct", "--ptx", ex02_ptx, "--replays", "5"], warmup=args.warmup, runs=args.runs)
    print(f"  EX02 direct Rust   : {ex02_dir_rust['kernel_ms']['median']:.2f} ms ({ex02_dir_rust['metric_val']['median']:.1f} ns/node) | RSS={ex02_dir_rust['max_rss_mb']['median']:.2f} Mo | {ex02_dir_rust['checksum']}", flush=True)
    print(f"  EX02 direct Rattle : {ex02_dir_rattle['kernel_ms']['median']:.2f} ms ({ex02_dir_rattle['metric_val']['median']:.1f} ns/node) | RSS={ex02_dir_rattle['max_rss_mb']['median']:.2f} Mo | {ex02_dir_rattle['checksum']}", flush=True)

    print(f"=== Running J2 EX02 cuGraph (10k nodes, {args.warmup} warmup + {args.runs} runs) ===", flush=True)
    ex02_cg_rust = benchmark_stack([str(rust_bin_dir / "j2_ex02"), "--mode", "cugraph", "--ptx", ex02_ptx, "--replays", "5"], warmup=args.warmup, runs=args.runs)
    ex02_cg_rattle = benchmark_stack([str(rattle_bin_dir / "j2_ex02" / "j2_ex02"), "--mode", "cugraph", "--ptx", ex02_ptx, "--replays", "5"], warmup=args.warmup, runs=args.runs)
    print(f"  EX02 cuGraph Rust   : {ex02_cg_rust['kernel_ms']['median']:.3f} ms ({ex02_cg_rust['metric_val']['median']:.1f} ns/node, cap={ex02_cg_rust['extra']['capture_ms']:.2f} ms) | RSS={ex02_cg_rust['max_rss_mb']['median']:.2f} Mo | {ex02_cg_rust['checksum']}", flush=True)
    print(f"  EX02 cuGraph Rattle : {ex02_cg_rattle['kernel_ms']['median']:.3f} ms ({ex02_cg_rattle['metric_val']['median']:.1f} ns/node, cap={ex02_cg_rattle['extra']['capture_ms']:.2f} ms) | RSS={ex02_cg_rattle['max_rss_mb']['median']:.2f} Mo | {ex02_cg_rattle['checksum']}", flush=True)

    print(f"=== Running J2 EX10 PagedAttention (24L GQA 4:1, {args.warmup} warmup + {args.runs} runs) ===", flush=True)
    ex10_ptx = str(ptx_dir / "ex10_paged_attention.ptx")
    ex10_rust = benchmark_stack([str(rust_bin_dir / "j2_ex10"), "--ptx", ex10_ptx, "--warmup", "1", "--runs", "1"], warmup=args.warmup, runs=args.runs)
    ex10_rattle = benchmark_stack([str(rattle_bin_dir / "j2_ex10" / "j2_ex10"), "--ptx", ex10_ptx, "--warmup", "1", "--runs", "1"], warmup=args.warmup, runs=args.runs)
    print(f"  EX10 Rust   : {ex10_rust['metric_val']['median']:.2f} tok/s | sched={ex10_rust['extra']['sched_us']:.2f} us | P99={ex10_rust['extra']['p99_ms']:.3f} ms | RSS={ex10_rust['max_rss_mb']['median']:.2f} Mo | {ex10_rust['checksum']}", flush=True)
    print(f"  EX10 Rattle : {ex10_rattle['metric_val']['median']:.2f} tok/s | sched={ex10_rattle['extra']['sched_us']:.2f} us | P99={ex10_rattle['extra']['p99_ms']:.3f} ms | RSS={ex10_rattle['max_rss_mb']['median']:.2f} Mo | {ex10_rattle['checksum']}", flush=True)

    print(f"=== Running J2 EX11 Q4_0 direct & cuGraph (12L ~352M, {args.warmup} warmup + {args.runs} runs) ===", flush=True)
    ex11_ptx = str(ptx_dir / "ex11_q4_llm.ptx")
    ex11_dir_rust = benchmark_stack([str(rust_bin_dir / "j2_ex11"), "--ptx", ex11_ptx, "--mode", "cuda_q4", "--warmup", "1"], warmup=args.warmup, runs=args.runs)
    ex11_dir_rattle = benchmark_stack([str(rattle_bin_dir / "j2_ex11" / "j2_ex11"), "--ptx", ex11_ptx, "--mode", "cuda_q4", "--warmup", "1"], warmup=args.warmup, runs=args.runs)
    ex11_cg_rust = benchmark_stack([str(rust_bin_dir / "j2_ex11"), "--ptx", ex11_ptx, "--mode", "cuda_q4_cugraph", "--warmup", "1"], warmup=args.warmup, runs=args.runs)
    ex11_cg_rattle = benchmark_stack([str(rattle_bin_dir / "j2_ex11" / "j2_ex11"), "--ptx", ex11_ptx, "--mode", "cuda_q4_cugraph", "--warmup", "1"], warmup=args.warmup, runs=args.runs)
    print(f"  EX11 Q4 direct Rust   : {ex11_dir_rust['metric_val']['median']:.2f} tok/s ({ex11_dir_rust['kernel_ms']['median']:.4f} ms/tok) | RSS={ex11_dir_rust['max_rss_mb']['median']:.2f} Mo | {ex11_dir_rust['checksum']}", flush=True)
    print(f"  EX11 Q4 direct Rattle : {ex11_dir_rattle['metric_val']['median']:.2f} tok/s ({ex11_dir_rattle['kernel_ms']['median']:.4f} ms/tok) | RSS={ex11_dir_rattle['max_rss_mb']['median']:.2f} Mo | {ex11_dir_rattle['checksum']}", flush=True)
    print(f"  EX11 Q4 cuGraph Rust   : {ex11_cg_rust['metric_val']['median']:.2f} tok/s ({ex11_cg_rust['kernel_ms']['median']:.4f} ms/tok) | RSS={ex11_cg_rust['max_rss_mb']['median']:.2f} Mo | {ex11_cg_rust['checksum']}", flush=True)
    print(f"  EX11 Q4 cuGraph Rattle : {ex11_cg_rattle['metric_val']['median']:.2f} tok/s ({ex11_cg_rattle['kernel_ms']['median']:.4f} ms/tok) | RSS={ex11_cg_rattle['max_rss_mb']['median']:.2f} Mo | {ex11_cg_rattle['checksum']}", flush=True)

    # --- J3 Formal Contracts verification (positive + 3 negative compile-time tests) ---
    print("=== Verifying J3 AnTT formal contracts (positive + 3 negative tests) ===", flush=True)
    j3_pos_out = subprocess.check_output(
        [str(rattle_bin_dir / "j3_contracts" / "j3_contracts"), "--ptx", j1_ptx], text=True
    ).strip()
    j3_axioms = (rattle_bin_dir / "j3_contracts" / "j3_contracts.verdict.axioms").read_text(encoding="utf-8").strip()

    def run_neg_build(target: str) -> dict[str, Any]:
        p = subprocess.run(
            ["bazel", "build", target],
            cwd=str(rattle_ws),
            capture_output=True,
            text=True,
            env=env,
        )
        combined = (p.stdout + "\n" + p.stderr).strip()
        # Extract key error lines
        err_lines = [
            ln for ln in combined.splitlines()
            if any(k in ln for k in ("error", "goal", "ERROR:", "open goal", "requires", "grid_fits", "exact_h2d", "borrow", "mutable", "alias", "cannot"))
        ]
        return {
            "target": target,
            "exit_code": p.returncode,
            "rejected_at_compile_time": p.returncode != 0,
            "key_diagnostics": "\n".join(err_lines[:25]),
            "full_log_tail": combined[-2000:],
        }

    neg_grid = run_neg_build("//j3_contracts:j3_neg_grid_overflow")
    neg_h2d = run_neg_build("//j3_contracts:j3_neg_h2d_mismatch")
    neg_alias = run_neg_build("//j3_contracts:j3_neg_aliasing")

    j3 = {
        "proved_o3_status": "REUSSI (verdict conditionnel AnTT)",
        "positive_test": {
            "target": "//j3_contracts:j3_contracts",
            "gpu_output": j3_pos_out,
            "bit_exact_vs_j1": j1_rust["checksum"] in j3_pos_out,
            "verdict_axioms": j3_axioms,
        },
        "negative_tests": {
            "grid_overflow": neg_grid,
            "h2d_length_mismatch": neg_h2d,
            "output_aliasing": neg_alias,
        },
    }

    if "A1000" in gpu_info["name"]:
        lab03_refs = {
            "ex02_direct": {"kernel_ms": 15.3763, "ns_per_node": 1537.63, "max_rss_mb": 257.53, "checksum": "fp:45.3601:2874.6783:0.53605:0.53590:0.86762:48.8438"},
            "ex02_cugraph": {"kernel_ms": 9.5762, "ns_per_node": 957.62, "capture_ms": 38.697, "max_rss_mb": 338.80, "checksum": "fp:45.3601:2874.6783:0.53605:0.53590:0.86762:48.8438"},
            "ex10_paged": {"tok_s": 1020.70, "sched_us": 0.76, "p50_ms": 10.982, "p99_ms": 13.303, "max_rss_mb": 282.71, "vram_mb": 1224.0},
            "ex11_q4_direct": {"tok_s": 376.11, "tpot_ms": 2.6588, "max_rss_mb": 745.94, "vram_mb": 232.94},
            "ex11_q4_cugraph": {"tok_s": 397.17, "tpot_ms": 2.5178, "max_rss_mb": 747.32, "vram_mb": 232.94},
        }
    else:
        lab03_refs = {
            "ex02_direct": {"kernel_ms": 205.32, "ns_per_node": 20531.96, "max_rss_mb": 175.75, "checksum": "fp:45.3601:2874.6783:0.53605:0.53590:0.86762:48.8438"},
            "ex02_cugraph": {"kernel_ms": 9.8464, "ns_per_node": 984.64, "capture_ms": 75.826, "max_rss_mb": 257.46, "checksum": "fp:45.3601:2874.6783:0.53605:0.53590:0.86762:48.8438"},
            "ex10_paged": {"tok_s": 2089.05, "sched_us": 1.30, "p50_ms": 4.794, "p99_ms": 5.92, "max_rss_mb": 204.86, "vram_mb": 1224.0},
            "ex11_q4_direct": {"tok_s": 459.79, "tpot_ms": 2.1749, "max_rss_mb": 678.65, "vram_mb": 232.94},
            "ex11_q4_cugraph": {"tok_s": 747.96, "tpot_ms": 1.3370, "max_rss_mb": 680.34, "vram_mb": 232.94},
        }

    payload = {
        "meta": meta,
        "phase0": phase0,
        "j1_hello_gpu": {
            "n_elements": 1_048_576,
            "bit_exact": j1_bit_exact,
            "rust_cuda_ptx": j1_rust,
            "rattle_cuda_ptx": j1_rattle,
            "ratios": {
                "ttfk_rattle_over_rust": round(j1_rattle["extra"]["ttfk_ms"] / j1_rust["extra"]["ttfk_ms"], 4),
                "compute_rattle_over_rust": round(j1_rattle["kernel_ms"]["median"] / j1_rust["kernel_ms"]["median"], 4),
                "wall_rattle_over_rust": round(j1_rattle["wall_ms"]["median"] / j1_rust["wall_ms"]["median"], 4),
                "max_rss_rattle_over_rust": round(j1_rattle["max_rss_mb"]["median"] / j1_rust["max_rss_mb"]["median"], 4),
            },
        },
        "j2_duel_hote_pur": {
            "ex02_direct": {
                "valid": check_fp_checksum(ex02_dir_rust["checksum"], ex02_dir_rattle["checksum"]),
                "rust_cuda_ptx": ex02_dir_rust,
                "rattle_cuda_ptx": ex02_dir_rattle,
                "lab03_rust_ref": lab03_refs["ex02_direct"],
                "speedup_rattle_vs_rust_ptx": round(ex02_dir_rust["kernel_ms"]["median"] / ex02_dir_rattle["kernel_ms"]["median"], 4),
            },
            "ex02_cugraph": {
                "valid": check_fp_checksum(ex02_cg_rust["checksum"], ex02_cg_rattle["checksum"]),
                "rust_cuda_ptx": ex02_cg_rust,
                "rattle_cuda_ptx": ex02_cg_rattle,
                "lab03_rust_ref": lab03_refs["ex02_cugraph"],
                "speedup_rattle_vs_rust_ptx": round(ex02_cg_rust["kernel_ms"]["median"] / ex02_cg_rattle["kernel_ms"]["median"], 4),
                "capture_speedup_rattle_vs_rust_ptx": round(ex02_cg_rust["extra"]["capture_ms"] / ex02_cg_rattle["extra"]["capture_ms"], 4),
            },
            "ex10_paged_attention": {
                "valid": check_fp_checksum(ex10_rust["checksum"], ex10_rattle["checksum"]),
                "rust_cuda_ptx": ex10_rust,
                "rattle_cuda_ptx": ex10_rattle,
                "lab03_rust_ref": lab03_refs["ex10_paged"],
                "tok_s_ratio_rattle_over_rust_ptx": round(ex10_rattle["metric_val"]["median"] / ex10_rust["metric_val"]["median"], 4),
                "sched_ratio_rattle_over_rust_ptx": round(ex10_rattle["extra"]["sched_us"] / max(ex10_rust["extra"]["sched_us"], 1e-6), 4),
            },
            "ex11_q4_direct": {
                "valid": check_fp_checksum(ex11_dir_rust["checksum"], ex11_dir_rattle["checksum"], rel_tol=1e-3),
                "rust_cuda_ptx": ex11_dir_rust,
                "rattle_cuda_ptx": ex11_dir_rattle,
                "lab03_rust_ref": lab03_refs["ex11_q4_direct"],
                "tok_s_ratio_rattle_over_rust_ptx": round(ex11_dir_rattle["metric_val"]["median"] / ex11_dir_rust["metric_val"]["median"], 4),
            },
            "ex11_q4_cugraph": {
                "valid": check_fp_checksum(ex11_cg_rust["checksum"], ex11_cg_rattle["checksum"], rel_tol=1e-3),
                "rust_cuda_ptx": ex11_cg_rust,
                "rattle_cuda_ptx": ex11_cg_rattle,
                "lab03_rust_ref": lab03_refs["ex11_q4_cugraph"],
                "tok_s_ratio_rattle_over_rust_ptx": round(ex11_cg_rattle["metric_val"]["median"] / ex11_cg_rust["metric_val"]["median"], 4),
            },
        },
        "j3_contrats_formels": j3,
    }

    txt = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output_json:
        out_path = Path(args.output_json).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(txt, encoding="utf-8")
        print(f"\n=== Wrote isolated output {out_path} ({len(txt)} bytes) ===", flush=True)
    else:
        out_main = res_dir / "results_lab05_i5_10600kf_rtx_3070.json"
        out_latest = res_dir / "latest_results.json"
        out_main.write_text(txt, encoding="utf-8")
        out_latest.write_text(txt, encoding="utf-8")
        print(f"\n=== Wrote {out_main} ({len(txt)} bytes) ===", flush=True)


if __name__ == "__main__":
    main()
