#!/usr/bin/env python3
"""
Benchmark & Validation Runner for LAB-03 Rattle-CUDA (12 GPU exercises across Pistes A, C, D — 24 stack modes, proved-o3).
Executes each proved-o3 binary from /home/odin/.cache/lab05_phase0_ws/bazel-bin/lab03_exXX/lab03_exXX
with 1 warmup + 5 runs, validates checksums strictly against the existing Rust CUDA references in
Resultats/results_i5_10600kf_rtx_3070.json, and merges cleanly into results_i5_10600kf_rtx_3070.json & latest_results.json.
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

RESULT_RE = re.compile(
    r"RESULT\|exercise=(?P<exercise>[^|]+)\|lang=(?P<lang>[^|]+)"
    r"\|kernel_ms=(?P<kernel>[0-9.]+)\|e2e_ms=(?P<e2e>[0-9.]+)"
    r"\|vram_mb=(?P<vram>[0-9.]+)\|metric_name=(?P<mname>[^|]+)"
    r"\|metric_val=(?P<mval>[0-9.]+)\|checksum=(?P<checksum>\S+)"
)
EXTRA_RE = re.compile(r"^EXTRA\|(.*)$", re.MULTILINE)


# (ex_key, ref_stack_default, tol, higher_is_better, [(stack_key, label, pkg, cli_args, ref_override_or_None)])
SPECS: list[tuple[str, str, float, bool, list[tuple[str, str, str, list[str], str | None]]]] = [
    (
        "ex01_fusion_inductor", "rust_cuda", 1e-4, True,
        [("rattle_cuda", "Rattle-CUDA (proved-o3)", "lab03_ex01", [], None)],
    ),
    (
        "ex02_cuda_graphs_10k", "rust_cuda_cugraph", 1e-4, False,
        [
            ("rattle_cuda_direct", "Rattle-CUDA (direct, proved-o3)", "lab03_ex02", ["--mode", "direct", "--replays", "3"], None),
            ("rattle_cuda_cugraph", "Rattle-CUDA (cuGraph, proved-o3)", "lab03_ex02", ["--mode", "cugraph", "--replays", "5"], None),
        ],
    ),
    (
        "ex03_dynamic_shapes", "rust_cuda", 1e-4, False,
        [("rattle_cuda", "Rattle-CUDA (paramétrique, proved-o3)", "lab03_ex03", [], None)],
    ),
    (
        "ex04_compiled_training", "rust_cuda_standard", 5e-3, True,
        [
            ("rattle_cuda_standard", "Rattle-CUDA (std, proved-o3)", "lab03_ex04", ["--mode", "standard"], None),
            ("rattle_cuda_standard_cugraph", "Rattle-CUDA (std + cuGraph, proved-o3)", "lab03_ex04", ["--mode", "standard_cugraph"], None),
            ("rattle_cuda_checkpointed", "Rattle-CUDA (ckpt, proved-o3)", "lab03_ex04", ["--mode", "checkpointed"], None),
            ("rattle_cuda_checkpointed_cugraph", "Rattle-CUDA (ckpt + cuGraph, proved-o3)", "lab03_ex04", ["--mode", "checkpointed_cugraph"], None),
        ],
    ),
    (
        "ex09_llm_prefill_decode", "rust_cuda_cugraph", 5e-3, True,
        [
            ("rattle_cuda", "Rattle-CUDA (direct, proved-o3)", "lab03_ex09", ["--mode", "cuda"], None),
            ("rattle_cuda_cugraph", "Rattle-CUDA (cuGraph, proved-o3)", "lab03_ex09", ["--mode", "cuda_cugraph"], None),
        ],
    ),
    (
        "ex10_paged_attention", "rust_cuda_paged", 1e-3, True,
        [("rattle_cuda_paged", "Rattle-CUDA PagedAttention (proved-o3)", "lab03_ex10", ["--warmup", "1", "--runs", "1"], None)],
    ),
    (
        "ex11_quantized_speculative", "rust_cuda_q4", 5e-3, True,
        [
            ("rattle_cuda_fp16", "Rattle-CUDA FP16 (proved-o3)", "lab03_ex11", ["--mode", "cuda_fp16", "--warmup", "1"], "rust_cuda_fp16"),
            ("rattle_cuda_w8a16", "Rattle-CUDA INT8 W8A16 (proved-o3)", "lab03_ex11", ["--mode", "cuda_w8a16", "--warmup", "1"], "rust_cuda_w8a16"),
            ("rattle_cuda_q4", "Rattle-CUDA INT4 Q4_0 (proved-o3)", "lab03_ex11", ["--mode", "cuda_q4", "--warmup", "1"], "rust_cuda_q4"),
            ("rattle_cuda_q4_cugraph", "Rattle-CUDA Q4_0 + cuGraph (proved-o3)", "lab03_ex11", ["--mode", "cuda_q4_cugraph", "--warmup", "1"], "rust_cuda_q4"),
            ("rattle_cuda_q4_spec", "Rattle-CUDA Q4_0 + Spec K=4 (proved-o3)", "lab03_ex11", ["--mode", "cuda_q4_spec", "--warmup", "1"], "rust_cuda_q4"),
        ],
    ),
    (
        "ex12_pipeline_bpe_sampling", "rust_gpu_sample", 0.0, True,
        [
            ("rattle_cpu_sample", "Rattle-CUDA + BPE Rattle + Sampling CPU", "lab03_ex12", ["--mode", "rattle_cpu_sample"], None),
            ("rattle_gpu_sample", "Rattle-CUDA + BPE Rattle + Sampling GPU", "lab03_ex12", ["--mode", "rattle_gpu_sample"], None),
        ],
    ),
    (
        "ex13_path_tracing_lbvh", "rust_cpu", 5e-3, True,
        [
            ("rattle_cuda_mega", "Rattle-CUDA (Megakernel, proved-o3)", "lab03_ex13", ["--mode", "cuda_mega"], None),
            ("rattle_cuda_wavefront", "Rattle-CUDA (Wavefront, proved-o3)", "lab03_ex13", ["--mode", "cuda_wavefront"], None),
        ],
    ),
    (
        "ex14_gpu_driven_3d", "rust_cuda_compute", 0.0, True,
        [("rattle_cuda_compute", "Rattle-CUDA (Compute Raster, proved-o3)", "lab03_ex14", [], None)],
    ),
    (
        "ex15_rigid_bodies_xpbd", "rust_cuda", 0.05, False,
        [
            ("rattle_cuda_cugraph", "Rattle-CUDA (cuGraph 1 step, proved-o3)", "lab03_ex15", ["--mode", "cuda_cugraph"], None),
            ("rattle_cuda", "Rattle-CUDA (direct, proved-o3)", "lab03_ex15", ["--mode", "cuda"], None),
        ],
    ),
    (
        "ex16_sph_fluid_cloth", "rust_cuda", 0.10, True,
        [
            ("rattle_cuda", "Rattle-CUDA (Morton SoA, proved-o3)", "lab03_ex16", ["--mode", "cuda"], None),
            ("rattle_cuda_no_reorder", "Rattle-CUDA (sans reorder Z-order)", "lab03_ex16", ["--mode", "cuda_no_reorder"], None),
        ],
    ),
]


def query_gpu_telemetry() -> dict[str, float] | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,power.draw", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {"temp_c": float(parts[0]), "sm_mhz": float(parts[1]), "power_w": float(parts[2])}
    except Exception:
        return None


def stats_block(vals: list[float]) -> dict[str, Any]:
    return {
        "median": round(statistics.median(vals), 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
        "stdev": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
        "samples": [round(x, 4) for x in vals],
    }


def run_single(cmd: list[str], env: dict[str, str]) -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    assert proc.stdout is not None and proc.stderr is not None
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


def benchmark_stack(cmd: list[str], warmup: int, runs: int, env: dict[str, str]) -> dict[str, Any]:
    for _ in range(warmup):
        run_single(cmd, env)
    t = query_gpu_telemetry()
    if t and t["temp_c"] >= 78.0:
        time.sleep(2.0)

    ks, es, ws, vs, mvs, rsss = [], [], [], [], [], []
    extra_s: dict[str, list[float]] = {}
    chks: list[str] = []
    mname = ""
    temps, clocks, powers = [], [], []

    for _ in range(runs):
        r = run_single(cmd, env)
        ks.append(r["kernel_ms"])
        es.append(r["e2e_ms"])
        ws.append(r["wall_ms"])
        vs.append(r["vram_mb"])
        mvs.append(r["metric_val"])
        rsss.append(r["max_rss_mb"])
        mname = r["metric_name"]
        chks.append(r["checksum"])
        for ek, ev in r["extra"].items():
            extra_s.setdefault(ek, []).append(ev)
        tm = query_gpu_telemetry()
        if tm:
            temps.append(tm["temp_c"])
            clocks.append(tm["sm_mhz"])
            powers.append(tm["power_w"])

    out: dict[str, Any] = {
        "kernel_ms": stats_block(ks),
        "e2e_ms": stats_block(es),
        "wall_ms": stats_block(ws),
        "vram_mb": round(statistics.median(vs), 2),
        "max_rss_mb": round(statistics.median(rsss), 2),
        "metric_name": mname,
        "metric_val": round(statistics.median(mvs), 3),
        "checksum": chks[-1],
        "extra": {k: round(statistics.median(v), 4) for k, v in extra_s.items()},
        "telemetry": {
            "temp_c": round(statistics.median(temps), 1),
            "sm_mhz": round(statistics.median(clocks), 0),
            "power_w": round(statistics.median(powers), 1),
        } if temps else {},
        "verification": "proved-o3 (axioms=[rcuda_sys])",
    }
    return out


def validate_pair(ref_chk: str, cand_chk: str, tol: float) -> tuple[bool, float]:
    if ref_chk.startswith("sha256:") or ref_chk.startswith("exact:"):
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
        return max_rel <= tol, max_rel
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


PTX_NAME_OVERRIDES: dict[str, str] = {
    "ex14_gpu_driven_3d": "ex14_gpu_driven.ptx",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default=str(Path.home() / ".cache" / "lab05_phase0_ws"))
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--only", nargs="*", help="Filter ex keys")
    ap.add_argument("--target-json", type=str, default=None, help="JSON cible à fusionner (défaut: results_i5_10600kf_rtx_3070.json)")
    ap.add_argument("--ref-path-ex13", type=str, default="/tmp/lab03_ex13_cpu_ref.bin")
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

    print("=" * 96, flush=True)
    print(f"LAB-03 Rattle-CUDA (proved-o3) Benchmark Runner | runs={args.runs} warmup={args.warmup} | target={res_json.name}", flush=True)
    print("=" * 96, flush=True)

    all_ok = True
    staged: dict[str, list[tuple[str, str, dict[str, Any]]]] = {}

    for ex_key, ref_default, tol, higher_is_better, stack_defs in SPECS:
        if args.only and ex_key not in args.only:
            continue
        ex_entry = data["exercises"][ex_key]
        staged[ex_key] = []
        ptx_file = ptx_dir / PTX_NAME_OVERRIDES.get(ex_key, f"{ex_key}.ptx")
        for s_key, s_label, pkg, cli_args, ref_ovr in stack_defs:
            bin_path = ws / "bazel-bin" / pkg / pkg
            if not bin_path.is_file():
                print(f"[MISSING] {ex_key}/{s_key}: {bin_path}", flush=True)
                all_ok = False
                continue
            cmd = [str(bin_path), *cli_args]
            if ptx_file.is_file():
                cmd.extend(["--ptx", str(ptx_file)])
            if ex_key == "ex13_path_tracing_lbvh" and Path(args.ref_path_ex13).is_file():
                cmd.extend(["--ref-path", args.ref_path_ex13])
            st = benchmark_stack(cmd, args.warmup, args.runs, env)
            ref_key = ref_ovr or ref_default
            ref_chk = ex_entry["stacks"][ref_key]["checksum"]
            ok, rel_err = validate_pair(ref_chk, st["checksum"], tol)
            st["valid"] = ok
            st["rel_err"] = round(rel_err, 8) if math.isfinite(rel_err) else None
            if not ok:
                all_ok = False
            # Compare against matching rust_cuda stack if present
            rs_key = s_key.replace("rattle_", "rust_")
            rs_mv = ex_entry["stacks"].get(rs_key, {}).get("metric_val", 0.0)
            rs_rss = ex_entry["stacks"].get(rs_key, {}).get("max_rss_mb", 0.0)
            flag = "OK" if ok else "FAIL"
            print(
                f"[{flag}] {ex_key:26s} | {s_key:32s} | {st['metric_val']:9.2f} {st['metric_name']:12s} "
                f"(vs Rust {rs_mv:9.2f}) | RSS={st['max_rss_mb']:5.1f} vs {rs_rss or 0:5.1f} MB | err={rel_err:.2e}",
                flush=True,
            )
            staged[ex_key].append((s_key, s_label, st))

    if not all_ok:
        print("\nERROR: At least one stack failed validation! Skipping JSON merge.", flush=True)
        return 1

    if not args.no_merge:
        hist_dir = proj / "Resultats" / "history"
        hist_dir.mkdir(parents=True, exist_ok=True)
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = "i7" if "i7" in res_json.name else "i5"
        (hist_dir / f"results_{tag}_pre_rattle_cuda_{ts}.json").write_text(
            res_json.read_text(encoding="utf-8"), encoding="utf-8"
        )
        data["metadata"].setdefault("versions", {})["rattle_cuda"] = "bootstrapped (proved-o3 + rcuda_sys Driver/cuBLAS)"
        data["metadata"]["rattle_cuda_updated"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        for ex_key, _, _, higher_is_better, _ in SPECS:
            if ex_key not in staged:
                continue
            ex_entry = data["exercises"][ex_key]
            order_map = {k: lbl for k, lbl in ex_entry.get("stack_order", [])}
            new_order = list(ex_entry.get("stack_order", []))
            for s_key, s_label, st in staged[ex_key]:
                ex_entry["stacks"][s_key] = st
                if s_key not in order_map:
                    new_order.append([s_key, s_label])
            ex_entry["stack_order"] = new_order

            # Recompute winner across all valid stacks
            excl = set(ex_entry.get("winner_exclude", []))
            cands = [(k, v) for k, v in ex_entry["stacks"].items() if k not in excl and v.get("valid", True)]
            if cands:
                if ex_key == "ex03_dynamic_shapes":
                    wk, wv = min(cands, key=lambda kv: kv[1]["kernel_ms"]["median"])
                elif higher_is_better:
                    wk, wv = max(cands, key=lambda kv: kv[1]["metric_val"])
                else:
                    wk, wv = min(cands, key=lambda kv: kv[1]["metric_val"])
                lbl_lookup = {k: lbl for k, lbl in new_order}
                prev_winner = ex_entry.get("winner")
                ex_entry["winner"] = wk
                ex_entry["winner_label"] = lbl_lookup.get(wk, wk)
                if ex_key == "ex03_dynamic_shapes":
                    ex_entry["best_score"] = f"tot {wv['kernel_ms']['median']:.1f} ms (P50 {wv['extra'].get('p50_ms', 0):.2f} / P99 {wv['metric_val']:.2f} ms)"
                elif wk != prev_winner:
                    ex_entry["best_score"] = f"{wv['metric_val']:.2f} {wv['metric_name']} ({wv['kernel_ms']['median']:.2f} ms)"

        out_text = json.dumps(data, indent=2, ensure_ascii=False)
        res_json.write_text(out_text, encoding="utf-8")
        if args.update_latest or (args.target_json is None):
            latest_json.write_text(out_text, encoding="utf-8")
        (hist_dir / f"results_{tag}_with_rattle_cuda_{ts}.json").write_text(out_text, encoding="utf-8")
        print(f"\nMERGED all 12 LAB-03 GPU exercises (25 Rattle-CUDA modes) into {res_json}!", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
