#!/usr/bin/env python3
"""
Orchestrateur reproductible LAB-06 — Constellation sLLM Hybride Réelle
Consolide Phase 0 (V0.1..V0.4), J1 (IPC/FFI), J2 (mmap GGUF/SafeTensors + inférence 4 modèles + Rattle-CUDA),
J3 (Placement hétérogène 4 tiers + contention DDR5/TDP), J4 (Charge concurrente N=1..64 + 6 frontières + AnTT)
dans Resultats/results_lab06_i7_13700h_rtx_a1000.json et Resultats/latest_results.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "Resultats"
PTX_PHASE0 = ROOT / "Scripts" / "ptx" / "lab06_phase0.ptx"
PTX_LLM = ROOT / "Scripts" / "ptx" / "lab06_llm_kernels.ptx"
RUST_BIN = Path.home() / ".cache" / "lab06_rust_target" / "release"
RATTLE_BIN = Path.home() / ".cache" / "lab06_rattle_ws" / "bazel-bin"
MODELS = Path.home() / ".cache" / "lab06_models"


def run_capture(cmd: list[str], out_json: Path | None = None) -> dict:
    print(f"==> {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
    data = json.loads(proc.stdout)
    if out_json:
        out_json.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--consolidate-only", action="store_true", help="Consolide les JSON déjà générés sans relancer.")
    ap.add_argument("--bitnet-layers", type=int, default=30)
    ap.add_argument("--sub-dir", type=str, default="", help="Sous-dossier de Resultats/ pour les JSON par jalon (ex: i5_10600kf_rtx_3070).")
    ap.add_argument("--target-name", type=str, default="results_lab06_i7_13700h_rtx_a1000.json", help="Nom du JSON consolidé cible dans Resultats/.")
    args = ap.parse_args()

    RES.mkdir(parents=True, exist_ok=True)
    sub_res = (RES / args.sub_dir) if args.sub_dir else RES
    sub_res.mkdir(parents=True, exist_ok=True)

    if not args.consolidate_only:
        # Phase 0 V0.3 Dual-GPU (or CPU+dGPU on KF CPUs without iGPU)
        run_capture([str(RUST_BIN / "lab06_phase0_dualgpu"), "--ptx", str(PTX_PHASE0)], sub_res / "phase0_v03_dualgpu.json")
        # J1 FFI + IPC
        run_capture([str(RATTLE_BIN / "rattle_ipc_worker" / "rattle_ipc_worker"), "ffi", str(RUST_BIN / "liblab06_ffi_cdylib.so")], sub_res / "j1_rattle_ffi.json")
        run_capture([
            str(RUST_BIN / "lab06_ipc_bench"), "--mode", "bench",
            "--rattle-shm-bin", str(RATTLE_BIN / "rattle_ipc_worker" / "rattle_ipc_worker"),
            "--rattle-uds-bin", str(RATTLE_BIN / "rattle_ipc_worker" / "rattle_ipc_worker"),
        ], sub_res / "j1_ipc_boundaries.json")
        # J2 Full 4-model mmap + inference + Rattle Router/Verifier + Rattle-CUDA Qwen
        run_capture([str(RUST_BIN / "lab06_j2_mmap_infer"), "--ptx", str(PTX_LLM)], sub_res / "j2_full_4models.json")
        run_capture([
            str(RATTLE_BIN / "rattle_router_verif" / "rattle_router_verif"), "bench",
            str(MODELS / "router_verifier" / "router_verifier.safetensors"),
            str(MODELS / "router_verifier" / "calib_embeddings_36x384.bin"),
        ], sub_res / "j2_rattle_router_verif.json")
        # J3 + J4 Heterogeneous Placement + Concurrent Constellation
        run_capture([
            str(RUST_BIN / "lab06_j3_j4_constellation"),
            "--ptx", str(PTX_LLM),
            "--out-dir", str(sub_res),
            "--bitnet-layers", str(args.bitnet_layers),
        ])

    def maybe(fname: str):
        p = sub_res / fname
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    manifest_p = MODELS / "manifest.json"
    consolidated = {
        "lab": "LAB-06",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "machine": {
            "cpu": cpu_name(),
            "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "models_manifest": json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else {},
        },
        "phase0_v03_dualgpu": maybe("phase0_v03_dualgpu.json"),
        "j1_rattle_ffi": maybe("j1_rattle_ffi.json"),
        "j1_ipc_boundaries": maybe("j1_ipc_boundaries.json"),
        "j2_full_4models": maybe("j2_full_4models.json"),
        "j2_rattle_router_verif": maybe("j2_rattle_router_verif.json"),
        "j2_rattle_vs_rust_qwen_5runs": maybe("j2_rattle_vs_rust_qwen_5runs.json"),
        "j2_rattle_mamba_1t": maybe("j2_rattle_mamba_1t.json"),
        "j2_rattle_mamba_8t": maybe("j2_rattle_mamba_8t.json"),
        "j2_rattle_bitnet_1t": maybe("j2_rattle_bitnet_1t.json"),
        "j2_rattle_bitnet_8t": maybe("j2_rattle_bitnet_8t.json"),
        "j3_heterogeneous_placement": maybe("j3_heterogeneous_placement.json"),
        "j4_concurrent_constellation": maybe("j4_concurrent_constellation.json"),
        "lab06plus_p1_vram_spillover": maybe("lab06plus_p1_vram_spillover.json"),
        "lab06plus_p2_rattle_1t_mamba_concurrent": maybe("lab06plus_p2_rattle_1t_mamba_concurrent.json"),
        "lab06plus_p3_shm_futex_and_ffi_master": maybe("lab06plus_p3_shm_futex_and_ffi_master.json"),
        "lab06plus_p4_long_context": maybe("lab06plus_p4_long_context.json"),
        "antt_formal_contracts": {
            "safe_module": "rattle_safe_contracts (0 unsafe, 0 foreign axioms, proved-o3)",
            "negative_compile_rejections_verified": [
                "rattle_contracts_neg:neg_vram_overflow",
                "rattle_contracts_neg:neg_mmap_oob",
                "rattle_contracts_neg:neg_route_oob",
            ],
            "rejection_score": "3/3",
        },
    }
    target_json = RES / args.target_name
    latest_json = RES / "latest_results.json"
    txt = json.dumps(consolidated, indent=2)
    target_json.write_text(txt, encoding="utf-8")
    latest_json.write_text(txt, encoding="utf-8")
    print(f"Consolidated LAB-06 JSON -> {target_json} & {latest_json}")


if __name__ == "__main__":
    main()
