#!/usr/bin/env python3
"""
Benchmark & Validation Runner for LAB-02 Rattle-CUDA (16/16 GPU exercises, proved-o3).
Executes each proved-o3 binary from /home/odin/.cache/lab05_phase0_ws/bazel-bin/lab02_exXX/lab02_exXX
with 1 warmup + 5 runs, validates checksums strictly against the existing Rust CPU / Rust CUDA
references in Resultats/results_i5_10600kf_rtx_3070.json, and merges the 6th stack `rattle_cuda`
cleanly without modifying any existing stack measurements.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

EXERCISES: list[tuple[str, str, float]] = [
    ("lab02_ex01", "ex01_bandwidth_fusion", 1e-4),
    ("lab02_ex02", "ex02_gemm_dense", 5e-4),
    ("lab02_ex03", "ex03_reduce_scan", 0.0),
    ("lab02_ex04", "ex04_histogram_atomics", 0.0),
    ("lab02_ex05", "ex05_nbody_3d", 5e-4),
    ("lab02_ex06", "ex06_stencil_2d", 1e-4),
    ("lab02_ex07", "ex07_spmv_csr_powerlaw", 1e-4),
    ("lab02_ex08", "ex08_mandelbrot_fp64", 1e-3),
    ("lab02_ex09", "ex09_flash_attention", 5e-4),
    ("lab02_ex10", "ex10_llm_block_fused", 5e-4),
    ("lab02_ex11", "ex11_gemv_int4_q4", 5e-4),
    ("lab02_ex12", "ex12_train_mlp_adamw", 1e-3),
    ("lab02_ex13", "ex13_am_launch_overhead", 5e-4),
    ("lab02_ex14", "ex14_am_pcie_streams", 5e-4),
    ("lab02_ex15", "ex15_am_vram_pressure_p99", 5e-4),
    ("lab02_ex16", "ex16_am_multi_gpu_portability", 5e-4),
]

RESULT_RE = re.compile(
    r"RESULT\|exercise=(?P<exercise>[^|]+)\|lang=(?P<lang>[^|]+)"
    r"\|kernel_ms=(?P<kernel>[0-9.]+)\|e2e_ms=(?P<e2e>[0-9.]+)"
    r"\|vram_mb=(?P<vram>[0-9.]+)\|metric_name=(?P<mname>[^|]+)"
    r"\|metric_val=(?P<mval>[0-9.]+)\|checksum=(?P<checksum>\S+)"
)
EXTRA_RE = re.compile(r"^EXTRA\|(.*)$", re.MULTILINE)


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


def run_single(cmd: list[str], env: dict[str, str]) -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    stdout_parts: list[str] = []
    stderr_parts: list[str] = []
    assert proc.stdout is not None and proc.stderr is not None
    # Read stdout/stderr before wait4
    out_s = proc.stdout.read()
    err_s = proc.stderr.read()
    _, status, rusage = os.wait4(proc.pid, 0)
    wall_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    rc = os.waitstatus_to_exitcode(status)
    if rc != 0:
        raise RuntimeError(f"Command failed ({rc}): {' '.join(cmd)}\nSTDOUT:\n{out_s}\nSTDERR:\n{err_s}")

    m = RESULT_RE.search(out_s)
    if not m:
        raise RuntimeError(f"Invalid RESULT line for {' '.join(cmd)}:\n{out_s}\n{err_s}")

    extra: dict[str, float] = {}
    em = EXTRA_RE.search(out_s)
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
        "max_rss_mb": rusage.ru_maxrss / 1024.0,
        "extra": extra,
    }


def benchmark_bin(bin_path: Path, warmup: int, runs: int, env: dict[str, str], extra_args: list[str] | None = None) -> dict[str, Any]:
    cmd = [str(bin_path), *(extra_args or [])]
    for _ in range(warmup):
        run_single(cmd, env)

    telem = query_gpu_telemetry()
    if telem and telem["temp_c"] >= 78.0:
        time.sleep(2.0)

    k_s, e_s, w_s, v_s, mv_s, rss_s = [], [], [], [], [], []
    extra_s: dict[str, list[float]] = {}
    chks: set[str] = set()
    mname = ""
    temps, clocks, powers = [], [], []

    for _ in range(runs):
        r = run_single(cmd, env)
        k_s.append(r["kernel_ms"])
        e_s.append(r["e2e_ms"])
        w_s.append(r["wall_ms"])
        v_s.append(r["vram_mb"])
        mv_s.append(r["metric_val"])
        mname = r["metric_name"]
        rss_s.append(r["max_rss_mb"])
        for ek, ev in r["extra"].items():
            extra_s.setdefault(ek, []).append(ev)
        chks.add(r["checksum"])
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
        "max_rss_mb": round(statistics.median(rss_s), 2),
        "verification": "proved-o3 (axioms=[rcuda_sys])",
    }
    if extra_s:
        out["extra_median"] = {k: round(statistics.median(v), 3) for k, v in extra_s.items()}
    if temps:
        out["telemetry"] = {
            "temp_c": round(statistics.median(temps), 1),
            "sm_mhz": round(statistics.median(clocks), 0),
            "power_w": round(statistics.median(powers), 1),
        }
    return out


def validate_pair(ref_chk: str, cand_chk: str, fp_tol: float) -> tuple[bool, float]:
    if ref_chk.startswith("exact:"):
        return (cand_chk == ref_chk), (0.0 if cand_chk == ref_chk else float("inf"))
    if ref_chk.startswith("fp:") and cand_chk.startswith("fp:"):
        rv = [float(x) for x in ref_chk.split(":")[1:]]
        cv = [float(x) for x in cand_chk.split(":")[1:]]
        if len(rv) != len(cv):
            return False, float("inf")
        max_rel = 0.0
        for a, b in zip(rv, cv):
            if not math.isfinite(b):
                return False, float("inf")
            rel = abs(b - a) / max(abs(a), 1.0)
            if rel > max_rel:
                max_rel = rel
        return max_rel <= fp_tol, max_rel
    return (cand_chk == ref_chk), (0.0 if cand_chk == ref_chk else float("inf"))


def detect_cu13_lib_dirs() -> list[str]:
    dirs: list[str] = []
    home = Path.home()
    for pat in (
        home / ".venvs" / "lab02_gpu" / "lib",
        home / "ComfyUI" / "venv" / "lib",
    ):
        if pat.is_dir():
            for cand in sorted(pat.glob("python*/site-packages/nvidia/cu13/lib")):
                if cand.is_dir():
                    dirs.append(str(cand))
    return dirs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default=str(Path.home() / ".cache" / "lab05_phase0_ws"))
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--target-json", type=str, default=None, help="JSON cible à fusionner (défaut: results_i5_10600kf_rtx_3070.json)")
    ap.add_argument("--update-latest", action="store_true", help="Mettre aussi à jour latest_results.json")
    ap.add_argument("--no-merge", action="store_true")
    args = ap.parse_args()

    ws = Path(args.ws).expanduser()
    proj = Path(__file__).resolve().parent.parent
    ptx_dir = proj / "Scripts" / "rattle_cuda" / "ptx"
    default_i5 = proj / "Resultats" / "results_i5_10600kf_rtx_3070.json"
    res_json = Path(args.target_json).expanduser().resolve() if args.target_json else default_i5
    latest_json = proj / "Resultats" / "latest_results.json"

    data = json.loads(res_json.read_text(encoding="utf-8"))
    env = dict(os.environ)
    cu_dirs = detect_cu13_lib_dirs()
    if cu_dirs:
        env["LD_LIBRARY_PATH"] = ":".join(cu_dirs) + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")

    print("=" * 90, flush=True)
    print(f"LAB-02 Rattle-CUDA (proved-o3) Benchmark Runner | runs={args.runs} warmup={args.warmup} | target={res_json.name}", flush=True)
    print("=" * 90, flush=True)

    all_ok = True
    rattle_results: dict[str, Any] = {}

    for pkg, ex_key, fp_tol in EXERCISES:
        bin_path = ws / "bazel-bin" / pkg / pkg
        if not bin_path.is_file():
            print(f"[MISSING] {ex_key}: {bin_path}", flush=True)
            all_ok = False
            continue
        ptx_path = ptx_dir / f"{ex_key}.ptx"
        extra_args = ["--ptx", str(ptx_path)] if ptx_path.is_file() else []
        res = benchmark_bin(bin_path, args.warmup, args.runs, env, extra_args=extra_args)
        ex_entry = data["exercises"][ex_key]
        ref_chk = ex_entry["languages"]["rust_cpu"]["checksum"]
        rc_ms = ex_entry["languages"]["rust_cuda"]["kernel_ms"]["median"]
        rc_mv = ex_entry["languages"]["rust_cuda"]["metric_val"]
        rc_rss = ex_entry["languages"]["rust_cuda"].get("max_rss_mb", 0.0)
        ok, rel_err = validate_pair(ref_chk, res["checksum"], fp_tol)
        if not ok:
            all_ok = False
        ratio = res["kernel_ms"]["median"] / rc_ms if rc_ms > 0 else 0.0
        flag = "OK" if ok else "FAIL"
        print(
            f"[{flag}] {ex_key:30s} | Rattle={res['kernel_ms']['median']:8.4f} ms ({res['metric_val']:7.2f} {res['metric_name']}) "
            f"| RustCUDA={rc_ms:8.4f} ms ({rc_mv:7.2f}) | ratio={ratio:.3f}x | RSS={res['max_rss_mb']:5.1f} vs {rc_rss:5.1f} MB | err={rel_err:.2e}",
            flush=True,
        )
        rattle_results[ex_key] = (res, ok, rel_err)

    if not all_ok:
        print("\nERROR: At least one exercise failed validation! Skipping JSON merge.", flush=True)
        return 1

    if not args.no_merge:
        # Backup before merge
        hist_dir = proj / "Resultats" / "history"
        hist_dir.mkdir(parents=True, exist_ok=True)
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = "i7" if "i7" in res_json.name else "i5"
        (hist_dir / f"results_{tag}_pre_rattle_cuda_{ts}.json").write_text(
            res_json.read_text(encoding="utf-8"), encoding="utf-8"
        )

        # Merge into metadata & exercises
        data["metadata"].setdefault("versions", {})["rattle_cuda"] = "bootstrapped (proved-o3 + rcuda_sys Driver/cuBLAS)"
        data["metadata"]["rattle_cuda_updated"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        for _, ex_key, _ in EXERCISES:
            res, ok, rel_err = rattle_results[ex_key]
            ex_entry = data["exercises"][ex_key]
            ex_entry["languages"]["rattle_cuda"] = res

            # Recompute winners across all GPU stacks (excluding rust_cpu)
            gpu_stacks = [
                (k, v)
                for k, v in ex_entry["languages"].items()
                if k != "rust_cpu" and v.get("status") == "ok"
            ]
            if gpu_stacks:
                wk, wv = min(gpu_stacks, key=lambda kv: kv[1]["kernel_ms"]["median"])
                we, _ = min(gpu_stacks, key=lambda kv: kv[1]["e2e_ms"]["median"])
                ex_entry["winner_kernel"] = wk
                ex_entry["winner_e2e"] = we
                ex_entry["best_metric"] = f"{wv['metric_val']:.2f} {wv['metric_name']}"
            if rel_err > ex_entry.get("max_rel_error", 0.0):
                ex_entry["max_rel_error"] = round(rel_err, 8)
            ex_entry["validation_ok"] = bool(ex_entry.get("validation_ok", True) and ok)

        out_text = json.dumps(data, indent=2, ensure_ascii=False)
        res_json.write_text(out_text, encoding="utf-8")
        if args.update_latest or (args.target_json is None):
            latest_json.write_text(out_text, encoding="utf-8")
        (hist_dir / f"results_{tag}_with_rattle_cuda_{ts}.json").write_text(out_text, encoding="utf-8")
        print(f"\nMERGED 16/16 Rattle-CUDA results into {res_json}!", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
