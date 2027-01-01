#!/usr/bin/env python3
"""
Génère les graphiques haute résolution LAB-06 & LAB-06+ dans Assets/ à partir de Resultats/ :
  Station 1 (i7-13700H + Intel UHD + RTX A1000 6GB, Fedora 44) :
    1) Assets/lab06_ipc_boundaries_breakeven.png
    2) Assets/lab06_mmap_h2d_real_weights.png
    3) Assets/lab06_heterogeneous_placement_contention.png
    4) Assets/lab06_concurrent_ttft_tpot_p99.png
    5) Assets/lab06plus_rattle_1t_and_master_p4plus.png
    6) Assets/lab06plus_long_context_and_vram_spillover.png
  Station 2 (i5-10600KF + RTX 3070 8GB, WSL2 Ubuntu-26.04) & Comparatif 2 Machines :
    7) Assets/lab06_i5_rtx3070_ipc_and_mmap.png
    8) Assets/lab06_i5_rtx3070_placements_and_p4plus.png
    9) Assets/lab06_i5_rtx3070_long_context_and_spillover.png
   10) Assets/lab06_cross_machine_i5_vs_i7.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "Resultats"
ASSETS = ROOT / "Assets"
ASSETS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0F172A",
    "axes.facecolor": "#1E293B",
    "axes.edgecolor": "#475569",
    "axes.labelcolor": "#F8FAFC",
    "text.color": "#F8FAFC",
    "xtick.color": "#CBD5E1",
    "ytick.color": "#CBD5E1",
    "grid.color": "#334155",
    "grid.alpha": 0.6,
    "font.size": 10,
})


def load_json(name: str) -> dict:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def chart_j1_ipc():
    ipc = load_json("j1_ipc_boundaries.json")
    ffi = load_json("j1_rattle_ffi.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.4), dpi=160)
    fig.suptitle(
        "LAB-06 (J1) — Coût Réel des Frontières Multi-Langages & IPC (Rust ↔ Rattle proved-o3 · i7-13700H Linux natif)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Pure transport latency P50 (log scale, us) across 4 real Constellation tensor sizes
    t_cases = ipc["cases"][:4]
    f_cases = ffi["cases"][:4]
    x_labels = ["1,5 KiB\n(MiniLM emb)", "3,5 KiB\n(Qwen hidden)", "384 KiB\n(Seq 128×768)", "2 MiB\n(KV-slice)"]
    x = np.arange(len(x_labels))
    series = [
        ("FFI Rattle↔Rust (0-copy)", [c["ffi_rattle_to_rust"]["p50_us"] for c in f_cases], "#10B981", "o-", (0, -14), (0, -14)),
        ("POSIX SHM (Rattle proved-o3)", [c["shm_rattle_proved_o3"]["p50_us"] for c in t_cases], "#06B6D4", "s-", (0, -14), (-16, -14)),
        ("UDS Binaire (Rattle proved-o3)", [c["uds_bin_rattle_proved_o3"]["p50_us"] for c in t_cases], "#F59E0B", "^-", (0, -14), (10, 8)),
        ("gRPC HTTP/2 + Protobuf", [c["grpc_h2_proto_rust"]["p50_us"] for c in t_cases], "#A855F7", "D-", (24, -1), (0, 8)),
        ("UDS JSON", [c["uds_json_rust"]["p50_us"] for c in t_cases], "#FB7185", "v--", (10, -14), (-12, -14)),
        ("HTTP/1.1 JSON", [c["http1_json_rust"]["p50_us"] for c in t_cases], "#EF4444", "x--", (0, 10), (0, 10)),
    ]
    for label, vals, col, style, off0, off3 in series:
        ax1.plot(x, vals, style, color=col, linewidth=2.3, markersize=7, label=label)
        for xi, v in zip(x, vals):
            if xi in (0, 3):
                txt = f"{v:.2f}µs" if v < 10 else (f"{v:.0f}µs" if v < 1000 else f"{v/1000:.1f}ms")
                off = off0 if xi == 0 else off3
                ax1.annotate(txt, (xi, v), textcoords="offset points", xytext=off, ha="center", fontsize=8, fontweight="bold", color=col)

    ax1.set_yscale("log")
    ax1.set_ylim(0.012, 160000)
    ax1.set_xlim(-0.35, 3.35)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylabel("Latence Aller-Retour P50 (µs — échelle log)")
    ax1.set_title(f"Transport Pur (FFI noop = {ffi['ffi_noop_ns_per_call']:.2f} ns/call · 100% bit-exact)")
    ax1.grid(True, which="both", linestyle=":")
    ax1.legend(loc="upper left", fontsize=8.5, facecolor="#0F172A", edgecolor="#475569")

    # Panel 2: Realistic Stage Overhead vs LAB-04 Hybrid Gain (-10.4% threshold!)
    s_cases = ipc["cases"][4:]
    fs_cases = ffi["cases"][4:]
    s_labels = ["Routeur\n(1,5 KiB · ~25µs)", "Micro-Expert BitNet\n(3,5 KiB · ~256µs)", "Étage Mamba\n(3,5 KiB · ~2,6ms)"]
    sx = np.arange(len(s_labels))
    width = 0.13
    transports = [
        ("Mono Rust", [c["mono_rust"]["p50_us"] for c in s_cases], "#64748B"),
        ("FFI Rattle↔Rust", [c["ffi_rattle_to_rust"]["p50_us"] for c in fs_cases], "#10B981"),
        ("SHM (Rust)", [c["shm_rust"]["p50_us"] for c in s_cases], "#06B6D4"),
        ("UDS Bin (Rust)", [c["uds_bin_rust"]["p50_us"] for c in s_cases], "#F59E0B"),
        ("gRPC H2 Proto", [c["grpc_h2_proto_rust"]["p50_us"] for c in s_cases], "#A855F7"),
        ("HTTP/1.1 JSON", [c["http1_json_rust"]["p50_us"] for c in s_cases], "#EF4444"),
    ]
    # Show % overhead relative to Mono Rust so breakeven against -10.4% LAB-04 gain is crystal clear!
    mono_vals = [c["mono_rust"]["p50_us"] for c in s_cases]
    for idx, (label, vals, col) in enumerate(transports[1:]):
        ov_pct = [((v - m) / m) * 100.0 for v, m in zip(vals, mono_vals)]
        bars = ax2.bar(sx + (idx - 2) * width, ov_pct, width=width, color=col, label=label)
        for b, v in zip(bars, ov_pct):
            if v > 2.0:
                ax2.text(
                    b.get_x() + b.get_width() / 2,
                    v + 4.5,
                    f"+{v:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                    color=col,
                    bbox=dict(boxstyle="round,pad=0.12", fc="#1E293B", ec="none", alpha=0.85),
                )

    ax2.axhline(10.4, color="#38BDF8", linestyle="--", linewidth=1.8, label="Seuil gain hybride LAB-04 i7 (+10,4%)")
    ax2.axhline(3.0, color="#FACC15", linestyle=":", linewidth=1.5, label="Seuil gain hybride LAB-04 i5 (+3,0%)")
    ax2.set_xticks(sx)
    ax2.set_xticklabels(s_labels)
    ax2.set_ylabel("Surcoût IPC relatif vs Monolithique (%)")
    ax2.set_title("Survie du Gain Hybride LAB-04 selon la Granularité de l'Étage")
    ax2.set_ylim(-5, max(360, max(((s_cases[0]["grpc_h2_proto_rust"]["p50_us"] - mono_vals[0]) / mono_vals[0]) * 100 + 30, 120)))
    ax2.grid(True, axis="y", linestyle=":")
    ax2.legend(loc="upper right", fontsize=8, facecolor="#0F172A", edgecolor="#475569")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = ASSETS / "lab06_ipc_boundaries_breakeven.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Saved {out}")


def chart_j2_mmap_and_qwen():
    j2 = load_json("j2_full_4models.json")
    rt_q = load_json("j2_rattle_vs_rust_qwen_5runs.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.4), dpi=160)
    fig.suptitle(
        "LAB-06 (J2) — Chargement mmap Réel (~2,2 Go : GGUF + SafeTensors) & Inférence Qwen2.5-0.5B Q4_0",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    models = [
        ("MiniLM-L6\n(91 Mo ST)", j2["mmap_minilm_safetensors"]),
        ("Qwen2.5-0.5B\n(429 Mo GGUF)", j2["mmap_qwen25_05b_gguf"]),
        ("Mamba-130M\n(517 Mo ST)", j2["mmap_mamba_130m_safetensors"]),
        ("BitNet-2B I2_S\n(1,19 Go GGUF)", j2["mmap_bitnet_2b_gguf"]),
    ]
    x = np.arange(len(models))
    w = 0.25
    cold = [m[1]["mmap_cold"]["total_ms"] for m in models]
    warm = [m[1]["mmap_warm"]["total_ms"] for m in models]
    rcpy = [m[1]["read_copy"]["total_ms"] for m in models]

    b1 = ax1.bar(x - w, cold, width=w, color="#3B82F6", label="mmap Cold (POSIX_FADV_DONTNEED)")
    b2 = ax1.bar(x, warm, width=w, color="#10B981", label="mmap Warm (Page Cache zéro-copie)")
    b3 = ax1.bar(x + w, rcpy, width=w, color="#F97316", label="read() + copie heap Vec<u8>")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h * 1.06, f"{h:.1f}ms", ha="center", va="bottom", fontsize=7.8)
    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in models])
    ax1.set_ylabel("Temps total open + touch pages (ms — log)")
    ax1.set_title("Cold mmap vs Warm mmap vs read()+copy (4 vrais modèles)")
    ax1.grid(True, axis="y", which="both", linestyle=":")
    ax1.legend(loc="upper left", fontsize=8.5, facecolor="#0F172A", edgecolor="#475569")

    # Panel 2: Qwen2.5-0.5B-Instruct Q4_0 real generation comparison (CPU vs Rust/CUDA vs Rattle-CUDA proved-o3)
    q = j2["infer_qwen25_cpu_vs_cuda"]
    rt = rt_q["rattle_cuda_proved_o3"]
    cats = ["Rust CPU\n(i7-13700H DDR5)", "Rust / CUDA\n(RTX A1000 PTX)", "Rattle-CUDA\n(proved-o3 AnTT)"]
    toks = [q["cpu_qwen25_05b"]["tok_per_s"], q["cuda_qwen25_05b"]["tok_per_s"], rt["tok_per_s"]["median"]]
    ttfts = [q["cpu_qwen25_05b"]["ttft_ms"], q["cuda_qwen25_05b"]["ttft_ms"], rt["ttft_ms"]["median"]]
    cols = ["#64748B", "#F97316", "#10B981"]

    cx = np.arange(len(cats))
    bars = ax2.bar(cx - 0.18, toks, width=0.34, color=cols, label="Débit Decode (tok/s ↑)")
    for b, v in zip(bars, toks):
        ax2.text(b.get_x() + b.get_width() / 2, v + 3, f"{v:.1f} tok/s", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_ylabel("Débit Decode (tok/s ↑)", color="#10B981")
    ax2.set_xticks(cx)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0, max(toks) * 1.28)
    ax2.grid(True, axis="y", linestyle=":")

    ax2b = ax2.twinx()
    bars2 = ax2b.bar(cx + 0.18, ttfts, width=0.34, color="#38BDF8", alpha=0.82, label="TTFT 15 tok (ms ↓)")
    for b, v in zip(bars2, ttfts):
        ax2b.text(b.get_x() + b.get_width() / 2, v + 5, f"{v:.1f} ms", ha="center", va="bottom", fontsize=8.5, color="#38BDF8")
    ax2b.set_ylabel("TTFT Prefill 15 tokens (ms ↓)", color="#38BDF8")
    ax2b.set_ylim(0, max(ttfts) * 1.28)
    ax2.set_title("Qwen2.5-0.5B-Instruct Q4_0 Réel (16/16 tokens bit-exact · 478 MiB VRAM)")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5, facecolor="#0F172A", edgecolor="#475569")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = ASSETS / "lab06_mmap_h2d_real_weights.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Saved {out}")


def chart_j3_placement():
    j3 = load_json("j3_heterogeneous_placement.json")
    pl = j3["placements_36_real_queries"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.4), dpi=160)
    fig.suptitle(
        "LAB-06 (J3) — Placement Hétérogène Simultané (36 Requêtes Réelles : MiniLM + BitNet 2B + Mamba 130M + Qwen2.5 0.5B)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    order = [
        ("P0_all_cpu", "P0 — Tout-CPU\n(i7 DDR5)", "#64748B"),
        ("P1_all_dgpu_rtx", "P1 — Tout-dGPU\n(RTX seul\n1,19 Go)", "#F97316"),
        ("P2_hybrid_cpu_dgpu", "P2 — Hybride Naïf\n(CPU BN+Mb\nRTX Qw)", "#3B82F6"),
        ("P3_hybrid_cpu_igpu_dgpu", "P3 — Hybride 3-Tiers\n(CPU Mb · UHD BN\nRTX Qw)", "#A855F7"),
        ("P4_smart_hybrid_cpu_dgpu", "P4 — Hybride Intelligent\n(CPU Mb ||\nRTX Qw+BN)", "#10B981"),
    ]
    x = np.arange(len(order))
    walls = [pl[k]["wall_ms"] / 1000.0 for k, _, _ in order]
    toks = [pl[k]["tok_per_s"] for k, _, _ in order]
    cols = [c for _, _, c in order]

    bars = ax1.bar(x, walls, width=0.56, color=cols)
    for b, w_s, tps in zip(bars, walls, toks):
        ax1.text(b.get_x() + b.get_width() / 2, w_s + max(walls) * 0.02, f"{w_s:.2f} s\n({tps:.1f} tok/s)", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in order], fontsize=8.4)
    ax1.set_ylabel("Temps total Wall (secondes ↓)")
    ax1.set_ylim(0, max(walls) * 1.28)
    ax1.set_title("Temps total & Débit agrégé sur 36 requêtes réelles (12/expert)")
    ax1.grid(True, axis="y", linestyle=":")

    # Panel 2: Isolated vs Simultaneous DDR5 contention + VRAM footprint
    iso = j3["isolated_per_token_ms"]
    cont = j3["real_ddr5_contention"]
    cats = ["BitNet-2B I2_S\nCPU DDR5", "BitNet-2B I2_S\niGPU Intel UHD", "BitNet-2B I2_S\ndGPU RTX A1000", "Mamba-130M\nCPU Seul", "Mamba-130M CPU\n+ iGPU Actif"]
    vals = [
        iso["bitnet_2b_i2s_cpu_ddr5"],
        iso["bitnet_2b_i2s_igpu_uhd_wgpu"],
        iso["bitnet_2b_i2s_dgpu_rtx_cuda"],
        cont["mamba_cpu_alone_ms"],
        cont["mamba_cpu_with_igpu_bitnet_ms"],
    ]
    c2 = ["#3B82F6", "#A855F7", "#F97316", "#10B981", "#EF4444"]
    cx = np.arange(len(cats))
    b2 = ax2.bar(cx, vals, width=0.55, color=c2)
    for bar, v in zip(b2, vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + max(vals) * 0.02, f"{v:.1f} ms", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.set_xticks(cx)
    ax2.set_xticklabels(cats, fontsize=8.6)
    ax2.set_ylabel("Latence par token (ms/tok ↓)")
    ax2.set_ylim(0, max(vals) * 1.22)
    ax2.set_title(f"Latence par Tier & Contention DDR5 Réelle (CPU ×{cont['cpu_slowdown_factor']:.2f} · iGPU ×{cont['igpu_slowdown_factor']:.2f})")
    ax2.grid(True, axis="y", linestyle=":")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = ASSETS / "lab06_heterogeneous_placement_contention.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Saved {out}")


def chart_j4_concurrent():
    j4 = load_json("j4_concurrent_constellation.json")
    sw = j4["concurrent_sweep"]
    bnd = j4["boundaries_e2e_36_real_queries_p4"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.6, 6.5), dpi=160)
    fig.suptitle(
        "LAB-06 (J4) — Charge Concurrente (N = 1 → 64 req.) · TTFT/TPOT P99 · Budget 6 GiB VRAM · Frontières Live Bout-en-Bout",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Concurrent throughput (req/s) across N=1..64 for P1, P4, P2, P3
    for key, label, col, sty, yoff in [
        ("P4_smart_hybrid_cpu_dgpu", "P4 Hybride Intelligent (CPU Mb || RTX Qw+BN)", "#10B981", "o-", 8),
        ("P1_all_dgpu_rtx", "P1 Tout-dGPU (RTX A1000 seul)", "#F97316", "s--", -15),
        ("P2_hybrid_cpu_dgpu", "P2 Hybride Naïf (CPU BN+Mb + RTX Qw)", "#3B82F6", "D-", 7),
        ("P3_hybrid_cpu_igpu_dgpu", "P3 Hybride 3-Tiers (CPU Mb + UHD BN + RTX)", "#A855F7", "^-", -15),
    ]:
        arr = sw[key]
        ns = [r["n_reqs"] for r in arr]
        rps = [r["req_per_s"] for r in arr]
        ax1.plot(ns, rps, sty, color=col, linewidth=2.4, markersize=7, label=label)
        for n, v in zip(ns, rps):
            ax1.annotate(f"{v:.1f}", (n, v), textcoords="offset points", xytext=(0, yoff), ha="center", fontsize=8, fontweight="bold", color=col)

    ax1.set_xscale("log", base=2)
    ax1.set_xticks([1, 4, 16, 32, 64])
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("Nombre de requêtes concurrentes (N)")
    ax1.set_ylabel("Débit agrégé (req/s ↑)")
    ax1.set_ylim(0, 23.2)
    ax1.set_title("Montée en charge concurrente (VRAM pic <= 1 342 / 6 144 MiB)")
    ax1.grid(True, linestyle=":")
    ax1.legend(loc="center left", fontsize=8.4, facecolor="#0F172A", edgecolor="#475569")

    # Panel 2: End-to-End 36 real queries across ALL 6 Control-Plane + 2 Tensor-Plane (384 KiB) Boundaries on P4
    b_order = [
        ("mono_rust", "Mono\nRust", "#64748B"),
        ("hybrid_ffi_rattle_proved_o3", "FFI\nRattle", "#10B981"),
        ("hybrid_shm_rattle_proved_o3", "SHM\nRattle", "#06B6D4"),
        ("hybrid_uds_rattle_proved_o3", "UDS\nRattle", "#F59E0B"),
        ("hybrid_grpc_h2_proto", "gRPC H2\n(1,5K)", "#A855F7"),
        ("hybrid_http1_json", "HTTP/1\n(1,5K)", "#FB7185"),
        ("hybrid_grpc_h2_384kib_tensor", "gRPC H2\n(384K)", "#7C3AED"),
        ("hybrid_http1_json_384kib_tensor", "HTTP/1\n(384K)", "#EF4444"),
    ]
    bx = np.arange(len(b_order))
    p50 = [bnd[k]["ttft_ms"]["p50"] for k, _, _ in b_order]
    p99 = [bnd[k]["ttft_ms"]["p99"] for k, _, _ in b_order]
    w = 0.37
    bars1 = ax2.bar(bx - w / 2, p50, width=w, color=[c for _, _, c in b_order], label="TTFT P50 (ms ↓)")
    bars2 = ax2.bar(bx + w / 2, p99, width=w, color=[c for _, _, c in b_order], alpha=0.45, hatch="//", edgecolor="#F8FAFC", label="TTFT P99 (ms ↓)")
    for b, v in zip(bars1, p50):
        ax2.text(b.get_x() + b.get_width() / 2, v + max(p99) * 0.015, f"{v:.0f}", ha="center", va="bottom", fontsize=7.6)
    for b, v in zip(bars2, p99):
        ax2.text(b.get_x() + b.get_width() / 2, v + max(p99) * 0.015, f"{v:.0f}", ha="center", va="bottom", fontsize=7.6)

    ax2.set_xticks(bx)
    ax2.set_xticklabels([lbl for _, lbl, _ in b_order], fontsize=8.0)
    ax2.set_ylabel("Latence TTFT bout-en-bout (ms ↓)")
    ax2.set_ylim(0, max(p99) * 1.22)
    ax2.set_title("Impact réel des frontières IPC (Plan Contrôle 1,5K vs Plan Tenseur 384K · P4, N=36)")
    ax2.grid(True, axis="y", linestyle=":")
    ax2.legend(loc="upper left", fontsize=8.5, facecolor="#0F172A", edgecolor="#475569")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = ASSETS / "lab06_concurrent_ttft_tpot_p99.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Saved {out}")


def chart_lab06plus_p2_p3():
    p2_path = RES / "lab06plus_p2_rattle_1t_mamba_concurrent.json"
    p3_path = RES / "lab06plus_p3_shm_futex_and_ffi_master.json"
    j4_path = RES / "j4_concurrent_constellation.json"
    if not (p2_path.exists() and p3_path.exists()):
        return
    p2 = load_json("lab06plus_p2_rattle_1t_mamba_concurrent.json")
    p3 = load_json("lab06plus_p3_shm_futex_and_ffi_master.json")
    j4 = load_json("j4_concurrent_constellation.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.6, 6.4), dpi=160)
    fig.suptitle(
        "LAB-06+ (Points 2 & 3) — Mamba-130M Rattle 1T Concurrent (198 tok/s CPU) & Maître Rattle proved-o3 P4+ (23,6 req/s)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Mamba-130M concurrent scaling K = 1, 2, 4, 6, 8 (Rattle 1T vs Rust 1T vs Rust Rayon vs RTX A1000)
    ks = [r["workers"] for r in p2["rattle_proved_o3_1t_simd8_concurrent_sweep"]]
    rt_tps = [r["agg_tok_per_s"] for r in p2["rattle_proved_o3_1t_simd8_concurrent_sweep"]]
    rs_tps = [r["agg_tok_per_s"] for r in p2["rust_1t_concurrent_sweep"]]
    rayon_tps = p2["rust_rayon_serialized_baseline"]["agg_tok_per_s"]

    ax1.plot(ks, rt_tps, "o-", color="#10B981", linewidth=2.6, markersize=8, label="Rattle proved-o3 1T Simd<f32,8> × K (0 MiB VRAM)")
    ax1.plot(ks, rs_tps, "s-", color="#3B82F6", linewidth=2.3, markersize=7, label="Rust 1T × K concurrent (0 MiB VRAM)")
    ax1.axhline(rayon_tps, color="#94A3B8", linestyle="--", linewidth=1.6, label=f"Rust Rayon sérialisé ({rayon_tps:.1f} tok/s)")
    ax1.axhline(128.6, color="#F97316", linestyle=":", linewidth=1.9, label="Mamba-130M sur dGPU RTX A1000 (128,6 tok/s · 342 MiB)")
    for k, v in zip(ks, rt_tps):
        ax1.annotate(f"{v:.0f}", (k, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color="#10B981")
    for k, v in zip(ks, rs_tps):
        ax1.annotate(f"{v:.0f}", (k, v), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.2, color="#93C5FD")

    ax1.set_xticks(ks)
    ax1.set_xlabel("Sessions concurrentes simultanées (K = 1 thread / requête)")
    ax1.set_ylabel("Débit agrégé Mamba-130M (tok/s ↑)")
    ax1.set_ylim(0, max(rt_tps) * 1.20)
    ax1.set_title("Mamba-130M (517 Mo réel) : Rattle 1T × 8 bat le dGPU RTX A1000 de 1,54× !")
    ax1.grid(True, linestyle=":")
    ax1.legend(loc="upper left", fontsize=8.3, facecolor="#0F172A", edgecolor="#475569")

    # Panel 2: Throughput N = 16, 36, 64 — P1 Tout-dGPU vs P4 Rust Rayon vs P4+ Rattle Master FFI
    sw = j4["concurrent_sweep"]
    j3 = load_json("j3_heterogeneous_placement.json")
    ns_lbl = ["N = 16\n(conc=8)", "N = 36\n(conc=6)", "N = 64\n(conc=8)"]
    p1_rps = [sw["P1_all_dgpu_rtx"][2]["req_per_s"], j3["placements_36_real_queries"]["P1_all_dgpu_rtx"]["req_per_s"], sw["P1_all_dgpu_rtx"][4]["req_per_s"]]
    p4_rps = [sw["P4_smart_hybrid_cpu_dgpu"][2]["req_per_s"], j3["placements_36_real_queries"]["P4_smart_hybrid_cpu_dgpu"]["req_per_s"], sw["P4_smart_hybrid_cpu_dgpu"][4]["req_per_s"]]
    p4p_rps = [r["req_per_s"] for r in p3["rattle_master_orchestrator_p4_plus_ffi"]]

    bx = np.arange(3)
    w = 0.25
    b1 = ax2.bar(bx - w, p1_rps, width=w, color="#F97316", label="P1 Tout-dGPU (RTX seul · 1 193 MiB)")
    b2 = ax2.bar(bx, p4_rps, width=w, color="#3B82F6", label="P4 Hybride Rust Rayon (851 MiB)")
    b3 = ax2.bar(bx + w, p4p_rps, width=w, color="#10B981", label="P4+ Maître Rattle proved-o3 + Mamba 1T → FFI CUDA")
    for bars, col in [(b1, "#FDBA74"), (b2, "#93C5FD"), (b3, "#6EE7B7")]:
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=col)

    ax2.set_xticks(bx)
    ax2.set_xticklabels(ns_lbl)
    ax2.set_ylabel("Débit constellation complète (req/s ↑)")
    ax2.set_ylim(0, max(p4p_rps) * 1.28)
    ax2.set_title("Percée du plafond thermique laptop : P4+ Rattle Master gagne +26 % à +28 % vs P1")
    ax2.grid(True, axis="y", linestyle=":")
    ax2.legend(loc="upper left", fontsize=8.2, facecolor="#0F172A", edgecolor="#475569")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = ASSETS / "lab06plus_rattle_1t_and_master_p4plus.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Saved {out}")


def chart_lab06plus_p1_p4():
    p1_path = RES / "lab06plus_p1_vram_spillover.json"
    p4_path = RES / "lab06plus_p4_long_context.json"
    if not (p1_path.exists() and p4_path.exists()):
        return
    p1 = load_json("lab06plus_p1_vram_spillover.json")
    p4 = load_json("lab06plus_p4_long_context.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.6, 6.4), dpi=160)
    fig.suptitle(
        "LAB-06+ (Points 4 & 1) — Séquences Longues (L = 128 → 2 048) & Saturation Réelle 6 GiB VRAM (PCIe Swap vs P4+)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Real Long-Context TPOT & KV/State VRAM (32 sessions) across L = 128..2048
    ls = p4["lengths_tested"]
    q05_tpot = [r["tpot_ms"] for r in p4["qwen25_05b_dgpu"]]
    mb_gpu_tpot = [r["tpot_ms"] for r in p4["mamba_130m_dgpu"]]
    mb_cpu_tpot = [r["tpot_ms"] for r in p4["mamba_130m_cpu_rayon"]]

    ax1.plot(ls, q05_tpot, "o-", color="#F97316", linewidth=2.4, markersize=7, label="Qwen2.5-0.5B dGPU TPOT (croît O(L))")
    if p4.get("qwen25_coder_15b_dgpu"):
        q15_tpot = [r["tpot_ms"] for r in p4["qwen25_coder_15b_dgpu"]]
        ax1.plot(ls, q15_tpot, "D-", color="#EF4444", linewidth=2.4, markersize=7, label="Qwen2.5-Coder-1.5B dGPU TPOT (croît O(L))")
        for l, v in zip(ls, q15_tpot):
            ax1.annotate(f"{v:.1f}ms", (l, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, fontweight="bold", color="#FCA5A5")
    ax1.plot(ls, mb_gpu_tpot, "s--", color="#10B981", linewidth=2.3, markersize=7, label="Mamba-130M dGPU TPOT (constant O(1))")
    ax1.plot(ls, mb_cpu_tpot, "^--", color="#06B6D4", linewidth=2.2, markersize=7, label="Mamba-130M CPU TPOT (constant O(1))")
    for l, v in zip(ls, mb_gpu_tpot):
        ax1.annotate(f"{v:.1f}", (l, v), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color="#6EE7B7")
    for l, v in zip(ls, q05_tpot):
        ax1.annotate(f"{v:.1f}", (l, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#FDBA74")

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ls)
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("Longueur de préfill réelle L (tokens · + 32 tokens générés)")
    ax1.set_ylabel("Latence de décodage TPOT (ms/token ↓)")
    ax1.set_title("Loi O(L) GQA vs O(1) Mamba S6 (état 32 sess. : 90 MiB Mamba vs 3 640 MiB Qwen1.5B)")
    ax1.grid(True, linestyle=":")
    ax1.legend(loc="upper left", fontsize=8.1, facecolor="#0F172A", edgecolor="#475569")

    # Panel 2: Real 6 GiB VRAM Spillover Strategies (24 queries under real 5+ GiB VRAM pressure)
    st = p1["strategies_24_real_queries_under_6gib_pressure"]
    s_swap = st["P1_spillover_pcie_swap"]
    s_rej = st["P1_antt_strict_reject"]
    s_p4 = st["P4_plus_smart_hybrid_no_swap"]

    cats = [
        f"P1 Tout-dGPU\nPCIe Swap\n({s_swap['pcie_swaps']} swaps · {s_swap['swap_overhead_pct']:.0f}% temps)",
        f"P1 Tout-dGPU\nAnTT Rejet Strict\n({s_rej['accepted_reqs']}/24 · {s_rej['rejection_rate_pct']:.0f}% rejet)",
        "P4+ Hybride\nSans Swap\n(24/24 · 0 swap · 0 rejet)",
    ]
    rps = [s_swap["req_per_s"], s_rej["effective_req_per_s"], s_p4["req_per_s"]]
    walls = [s_swap["wall_ms"] / 1000.0, s_rej["wall_ms"] / 1000.0, s_p4["wall_ms"] / 1000.0]
    cols = ["#EF4444", "#F59E0B", "#10B981"]

    cx = np.arange(3)
    w = 0.34
    b1 = ax2.bar(cx - w / 2, rps, width=w, color=cols, label="Débit effectif servi (req/s ↑)")
    for b, v in zip(b1, rps):
        ax2.text(b.get_x() + b.get_width() / 2, v + max(rps) * 0.03, f"{v:.1f} req/s", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("Débit effectif servi (req/s ↑)", color="#10B981")
    ax2.set_xticks(cx)
    ax2.set_xticklabels(cats, fontsize=8.4)
    ax2.set_ylim(0, max(rps) * 1.32)
    ax2.grid(True, axis="y", linestyle=":")

    ax2b = ax2.twinx()
    b2 = ax2b.bar(cx + w / 2, walls, width=w, color="#38BDF8", alpha=0.80, label="Temps Wall lot 24 req. (s ↓)")
    for b, v in zip(b2, walls):
        ax2b.text(b.get_x() + b.get_width() / 2, v + max(walls) * 0.03, f"{v:.2f} s", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#38BDF8")
    ax2b.set_ylabel("Temps Wall total (secondes ↓)", color="#38BDF8")
    ax2b.set_ylim(0, max(walls) * 1.32)
    ax2.set_title("Saturation réelle RTX A1000 6 GiB (5 246 / 6 144 MiB) : PCIe Swap vs AnTT vs P4+")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.2, facecolor="#0F172A", edgecolor="#475569")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = ASSETS / "lab06plus_long_context_and_vram_spillover.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Saved {out}")


def load_consolidated(fname: str) -> dict:
    return json.loads((RES / fname).read_text(encoding="utf-8"))


def chart_i5_ipc_and_qwen():
    d5 = load_consolidated("results_lab06_i5_10600kf_rtx_3070.json")
    ipc = d5["j1_ipc_boundaries"]
    ffi = d5["j1_rattle_ffi"]
    j2 = d5["j2_full_4models"]
    rt_q = d5["j2_rattle_vs_rust_qwen_5runs"]["rattle_cuda_proved_o3"]
    q15 = d5["lab06plus_p4_long_context"]["qwen25_coder_15b_info"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.6, 6.4), dpi=160)
    fig.suptitle(
        "LAB-06 Station 2 (i5-10600KF + RTX 3070 8GB · WSL2) — Frontières IPC (J1) & Décodage Qwen2.5 Réel (J2 / LAB-06+)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: J1 IPC P50 under WSL2
    t_cases = ipc["cases"][:4]
    f_cases = ffi["cases"][:4]
    x_labels = ["1,5 KiB\n(MiniLM emb)", "3,5 KiB\n(Qwen hidden)", "384 KiB\n(Seq 128×768)", "2 MiB\n(KV-slice)"]
    x = np.arange(len(x_labels))
    series = [
        ("FFI Rattle↔Rust (0-copy)", [c["ffi_rattle_to_rust"]["p50_us"] for c in f_cases], "#10B981", "o-", (0, -14), (0, -14)),
        ("POSIX SHM (Rattle proved-o3)", [c["shm_rattle_proved_o3"]["p50_us"] for c in t_cases], "#06B6D4", "s-", (0, 9), (-10, -14)),
        ("UDS Binaire (Rattle proved-o3)", [c["uds_bin_rattle_proved_o3"]["p50_us"] for c in t_cases], "#F59E0B", "^-", (0, -14), (10, 8)),
        ("UDS JSON", [c["uds_json_rust"]["p50_us"] for c in t_cases], "#FB7185", "v--", (0, -14), (-16, -15)),
        ("HTTP/1.1 JSON", [c["http1_json_rust"]["p50_us"] for c in t_cases], "#EF4444", "x--", (-14, 9), (0, 10)),
        ("gRPC HTTP/2 + Protobuf", [c["grpc_h2_proto_rust"]["p50_us"] for c in t_cases], "#A855F7", "D-", (16, 10), (0, 8)),
    ]
    for label, vals, col, style, off0, off3 in series:
        ax1.plot(x, vals, style, color=col, linewidth=2.3, markersize=7, label=label)
        for xi, v in zip(x, vals):
            if xi in (0, 3):
                txt = f"{v:.2f}µs" if v < 10 else (f"{v:.0f}µs" if v < 1000 else f"{v/1000:.1f}ms")
                off = off0 if xi == 0 else off3
                ax1.annotate(txt, (xi, v), textcoords="offset points", xytext=off, ha="center", fontsize=8, fontweight="bold", color=col)

    ax1.set_yscale("log")
    ax1.set_ylim(0.03, 300000)
    ax1.set_xlim(-0.35, 3.35)
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels)
    ax1.set_ylabel("Latence Aller-Retour P50 (µs — échelle log)")
    ax1.set_title(f"Transport Pur WSL2 (FFI noop = {ffi['ffi_noop_ns_per_call']:.2f} ns · SHM 0,50 µs vs UDS 44 µs · 100% bit-exact)")
    ax1.grid(True, which="both", linestyle=":")
    ax1.legend(loc="upper left", fontsize=8.2, facecolor="#0F172A", edgecolor="#475569")

    # Panel 2: Qwen2.5-0.5B & Qwen2.5-Coder-1.5B decode & TTFT on RTX 3070
    q = j2["infer_qwen25_cpu_vs_cuda"]
    cats = [
        "Qwen-0.5B\nRust CPU\n(i5 DDR4)",
        "Qwen-0.5B\nRust / CUDA\n(RTX 3070)",
        "Qwen-0.5B\nRattle-CUDA\n(proved-o3)",
        "Qwen-Coder-1.5B\nRust / CUDA\n(RTX 3070)",
    ]
    toks = [
        q["cpu_qwen25_05b"]["tok_per_s"],
        q["cuda_qwen25_05b"]["tok_per_s"],
        rt_q["tok_per_s"]["median"],
        1000.0 / q15["sanity_tpot_ms"],
    ]
    ttfts = [
        q["cpu_qwen25_05b"]["ttft_ms"],
        q["cuda_qwen25_05b"]["ttft_ms"],
        rt_q["ttft_ms"]["median"],
        q15["sanity_ttft_ms"],
    ]
    cols = ["#64748B", "#F97316", "#10B981", "#A855F7"]

    cx = np.arange(len(cats))
    b1 = ax2.bar(cx - 0.19, toks, width=0.35, color=cols, label="Débit Decode (tok/s ↑)")
    for b, v in zip(b1, toks):
        ax2.text(b.get_x() + b.get_width() / 2, v + 3.5, f"{v:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_ylabel("Débit Decode (tok/s ↑)", color="#10B981")
    ax2.set_xticks(cx)
    ax2.set_xticklabels(cats, fontsize=8.5)
    ax2.set_ylim(0, max(toks) * 1.28)
    ax2.grid(True, axis="y", linestyle=":")

    ax2b = ax2.twinx()
    b2 = ax2b.bar(cx + 0.19, ttfts, width=0.35, color="#38BDF8", alpha=0.82, label="TTFT 15 tok (ms ↓ — log)")
    for b, v in zip(b2, ttfts):
        ax2b.text(b.get_x() + b.get_width() / 2, v * 1.12, f"{v:.0f}ms", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#38BDF8")
    ax2b.set_yscale("log")
    ax2b.set_ylim(20, max(ttfts) * 2.8)
    ax2b.set_ylabel("TTFT Prefill 15 tokens (ms ↓ — log)", color="#38BDF8")
    ax2.set_title("Inférence Réelle Qwen2.5 sur RTX 3070 (16/16 tokens bit-exact · Rattle RSS 477 Mo)")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.2, facecolor="#0F172A", edgecolor="#475569")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = ASSETS / "lab06_i5_rtx3070_ipc_and_mmap.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Saved {out}")


def chart_i5_mamba_and_p4plus():
    d5 = load_consolidated("results_lab06_i5_10600kf_rtx_3070.json")
    p2 = d5["lab06plus_p2_rattle_1t_mamba_concurrent"]
    p3 = d5["lab06plus_p3_shm_futex_and_ffi_master"]
    j3 = d5["j3_heterogeneous_placement"]
    j4 = d5["j4_concurrent_constellation"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.6, 6.4), dpi=160)
    fig.suptitle(
        "LAB-06+ Station 2 (i5-10600KF DDR4 + RTX 3070 WSL2) — Mamba Rattle 1T × K (74,9 tok/s) & Renversement P4+ (2,00× vs P1 !)",
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Mamba-130M concurrent scaling K = 1..8 on i5 DDR4
    ks = [r["workers"] for r in p2["rattle_proved_o3_1t_simd8_concurrent_sweep"]]
    rt_tps = [r["agg_tok_per_s"] for r in p2["rattle_proved_o3_1t_simd8_concurrent_sweep"]]
    rs_tps = [r["agg_tok_per_s"] for r in p2["rust_1t_concurrent_sweep"]]
    rayon_tps = p2["rust_rayon_serialized_baseline"]["agg_tok_per_s"]
    dgpu_tps = 1000.0 / j3["isolated_per_token_ms"]["mamba_130m_dgpu_rtx_cuda"]

    ax1.plot(ks, rt_tps, "o-", color="#10B981", linewidth=2.6, markersize=8, label="Rattle proved-o3 1T Simd<f32,8> × K (0 MiB VRAM)")
    ax1.plot(ks, rs_tps, "s-", color="#3B82F6", linewidth=2.3, markersize=7, label="Rust 1T × K concurrent (0 MiB VRAM)")
    ax1.axhline(dgpu_tps, color="#F97316", linestyle=":", linewidth=2.0, label=f"Mamba-130M dGPU RTX 3070 WSL2 ({dgpu_tps:.1f} tok/s · 342 MiB)")
    ax1.axhline(rayon_tps, color="#EF4444", linestyle="--", linewidth=1.8, label=f"Rust Rayon 12T sérialisé DDR4 ({rayon_tps:.1f} tok/s — effondré !)")
    for k, v in zip(ks, rt_tps):
        xy = (-4, 10) if k == 1 else ((0, -15) if k == 6 else (0, 9))
        ax1.annotate(f"{v:.1f}", (k, v), textcoords="offset points", xytext=xy, ha="center", fontsize=8.4, fontweight="bold", color="#10B981")
    for k, v in zip(ks, rs_tps):
        yoff = -15 if k != 6 else 9
        ax1.annotate(f"{v:.1f}", (k, v), textcoords="offset points", xytext=(0, yoff), ha="center", fontsize=8.1, color="#93C5FD")

    ax1.set_xticks(ks)
    ax1.set_xlabel("Sessions concurrentes simultanées (K = 1 thread / requête)")
    ax1.set_ylabel("Débit agrégé Mamba-130M (tok/s ↑)")
    ax1.set_ylim(0, max(rt_tps) * 1.28)
    ax1.set_title("Mamba-130M (517 Mo) : Rattle 1T × 8 = 7,75× > Rayon & 1,25× > RTX 3070 WSL2 !")
    ax1.grid(True, linestyle=":")
    ax1.legend(loc="upper left", fontsize=8.1, facecolor="#0F172A", edgecolor="#475569")

    # Panel 2: Throughput N = 16, 36, 64 — P1 vs P4 Rust Rayon vs P4+ Rattle Master FFI
    sw = j4["concurrent_sweep"]
    ns_lbl = ["N = 16\n(conc=8)", "N = 36\n(conc=6)", "N = 64\n(conc=8)"]
    p1_rps = [sw["P1_all_dgpu_rtx"][2]["req_per_s"], j3["placements_36_real_queries"]["P1_all_dgpu_rtx"]["req_per_s"], sw["P1_all_dgpu_rtx"][4]["req_per_s"]]
    p4_rps = [sw["P4_smart_hybrid_cpu_dgpu"][2]["req_per_s"], j3["placements_36_real_queries"]["P4_smart_hybrid_cpu_dgpu"]["req_per_s"], sw["P4_smart_hybrid_cpu_dgpu"][4]["req_per_s"]]
    p4p_rps = [r["req_per_s"] for r in p3["rattle_master_orchestrator_p4_plus_ffi"]]

    bx = np.arange(3)
    w = 0.25
    b1 = ax2.bar(bx - w, p1_rps, width=w, color="#F97316", label="P1 Tout-dGPU (RTX 3070 seul · 1 193 MiB)")
    b2 = ax2.bar(bx, p4_rps, width=w, color="#EF4444", label="P4 Hybride Rust Rayon (ralenti par Rayon DDR4)")
    b3 = ax2.bar(bx + w, p4p_rps, width=w, color="#10B981", label="P4+ Maître Rattle proved-o3 + Mamba 1T → FFI CUDA")
    for bars, col in [(b1, "#FDBA74"), (b2, "#FCA5A5"), (b3, "#6EE7B7")]:
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.2f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=col)

    ax2.set_xticks(bx)
    ax2.set_xticklabels(ns_lbl)
    ax2.set_ylabel("Débit constellation complète (req/s ↑)")
    ax2.set_ylim(0, max(p4p_rps) * 1.32)
    ax2.set_title("Desktop sans mur thermique : P4+ atteint 16,04 req/s (2,00× vs P1 à N=64)", fontsize=10.3)
    ax2.grid(True, axis="y", linestyle=":")
    ax2.legend(loc="upper left", fontsize=8.1, facecolor="#0F172A", edgecolor="#475569")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = ASSETS / "lab06_i5_rtx3070_placements_and_p4plus.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Saved {out}")


def chart_i5_long_context_and_spillover():
    d5 = load_consolidated("results_lab06_i5_10600kf_rtx_3070.json")
    p1 = d5["lab06plus_p1_vram_spillover"]
    p4 = d5["lab06plus_p4_long_context"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.6, 6.4), dpi=160)
    fig.suptitle(
        "LAB-06+ Station 2 (i5-10600KF + RTX 3070 8GB · PCIe Gen3) — Long Contexte (L = 128 → 2 048) & Saturation VRAM",
        fontsize=12.3,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Long-context TPOT on RTX 3070 + Mamba Rattle 1T CPU reference
    ls = p4["lengths_tested"]
    q05_tpot = [r["tpot_ms"] for r in p4["qwen25_05b_dgpu"]]
    q15_tpot = [r["tpot_ms"] for r in p4["qwen25_coder_15b_dgpu"]]
    mb_gpu_tpot = [r["tpot_ms"] for r in p4["mamba_130m_dgpu"]]
    mb_cpu_tpot = [r["tpot_ms"] for r in p4["mamba_130m_cpu_rayon"]]
    mb_rattle_1t = p4["mamba_130m_rattle_1t_160tok"]["avg_per_tok_ms"]

    ax1.plot(ls, q15_tpot, "D-", color="#EF4444", linewidth=2.4, markersize=7, label="Qwen2.5-Coder-1.5B RTX 3070 (croît O(L))")
    ax1.plot(ls, q05_tpot, "o-", color="#F97316", linewidth=2.4, markersize=7, label="Qwen2.5-0.5B RTX 3070 (croît O(L))")
    ax1.plot(ls, mb_gpu_tpot, "s--", color="#10B981", linewidth=2.3, markersize=7, label="Mamba-130M RTX 3070 (O(1) constant ~18 ms)")
    ax1.axhline(mb_rattle_1t, color="#06B6D4", linestyle="-.", linewidth=2.2, label=f"Mamba-130M CPU Rattle 1T Simd8 ({mb_rattle_1t:.1f} ms O(1) · 0 MiB VRAM)")
    ax1.plot(ls, mb_cpu_tpot, "^:", color="#94A3B8", linewidth=1.9, markersize=6, label="Mamba-130M CPU Rust Rayon DDR4 (~90 ms)")

    for l, v in zip(ls, q15_tpot):
        yoff = 8 if l != 128 else -14
        ax1.annotate(f"{v:.1f}", (l, v), textcoords="offset points", xytext=(0, yoff), ha="center", fontsize=8, fontweight="bold", color="#FCA5A5")
    for l, v in zip(ls, q05_tpot):
        yoff = -15 if l in (128, 512) else -14
        if l == 128:
            ax1.annotate(f"{v:.1f}", (l, v), textcoords="offset points", xytext=(16, -12), ha="center", fontsize=8, color="#FDBA74")
        elif l == 512:
            ax1.annotate(f"{v:.1f}", (l, v), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8, color="#FDBA74")
        else:
            ax1.annotate(f"{v:.1f}", (l, v), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8, color="#FDBA74")
    for l, v in zip(ls, mb_gpu_tpot):
        yoff = 8 if l == 128 else (7 if l == 512 else -14)
        ax1.annotate(f"{v:.1f}", (l, v), textcoords="offset points", xytext=(0, yoff), ha="center", fontsize=8, color="#6EE7B7")

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ls)
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("Longueur de préfill réelle L (tokens · + 32 tokens générés)")
    ax1.set_ylabel("Latence de décodage TPOT (ms/token ↓)")
    ax1.set_ylim(0, max(mb_cpu_tpot) * 1.18)
    ax1.set_title("Crossover L=512 (Mamba dGPU) & L=1024 (Mamba CPU Rattle 1T vs Qwen-1.5B)")
    ax1.grid(True, linestyle=":")
    ax1.legend(loc="center left", fontsize=7.9, facecolor="#0F172A", edgecolor="#475569")

    # Panel 2: Real VRAM spillover on RTX 3070 (PCIe Gen3 swaps!)
    st = p1["strategies_24_real_queries_under_6gib_pressure"]
    s_swap = st["P1_spillover_pcie_swap"]
    s_rej = st["P1_antt_strict_reject"]
    s_p4 = st["P4_plus_smart_hybrid_no_swap"]

    cats = [
        f"P1 Tout-dGPU\nPCIe Gen3 Swap\n({s_swap['pcie_swaps']} swaps · {s_swap['swap_overhead_pct']:.1f}% temps)",
        f"P1 Tout-dGPU\nAnTT Rejet Strict\n({s_rej['accepted_reqs']}/24 · {s_rej['rejection_rate_pct']:.0f}% rejet)",
        "P4+ Hybride\nSans Swap\n(24/24 · 0 swap · 0 rejet)",
    ]
    rps = [s_swap["req_per_s"], s_rej["effective_req_per_s"], s_p4["req_per_s"]]
    walls = [s_swap["wall_ms"] / 1000.0, s_rej["wall_ms"] / 1000.0, s_p4["wall_ms"] / 1000.0]
    cols = ["#EF4444", "#F59E0B", "#10B981"]

    cx = np.arange(3)
    w = 0.34
    b1 = ax2.bar(cx - w / 2, rps, width=w, color=cols, label="Débit effectif servi (req/s ↑)")
    for b, v in zip(b1, rps):
        ax2.text(b.get_x() + b.get_width() / 2, v + max(rps) * 0.03, f"{v:.2f} req/s", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("Débit effectif servi (req/s ↑)", color="#10B981")
    ax2.set_xticks(cx)
    ax2.set_xticklabels(cats, fontsize=8.3)
    ax2.set_ylim(0, max(rps) * 1.32)
    ax2.grid(True, axis="y", linestyle=":")

    ax2b = ax2.twinx()
    b2 = ax2b.bar(cx + w / 2, walls, width=w, color="#38BDF8", alpha=0.80, label="Temps Wall lot 24 req. (s ↓)")
    for b, v in zip(b2, walls):
        ax2b.text(b.get_x() + b.get_width() / 2, v + max(walls) * 0.03, f"{v:.2f} s", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#38BDF8")
    ax2b.set_ylabel("Temps Wall total (secondes ↓)", color="#38BDF8")
    ax2b.set_ylim(0, max(walls) * 1.32)
    ax2.set_title("Saturation RTX 3070 (7 027 / 8 192 MiB) : P4+ = 2,79× > PCIe Gen3 Swap", fontsize=10.3)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.1, facecolor="#0F172A", edgecolor="#475569")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = ASSETS / "lab06_i5_rtx3070_long_context_and_spillover.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Saved {out}")


def chart_cross_machine_i5_vs_i7():
    d5 = load_consolidated("results_lab06_i5_10600kf_rtx_3070.json")
    d7 = load_consolidated("results_lab06_i7_13700h_rtx_a1000.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 6.5), dpi=160)
    fig.suptitle(
        "LAB-06 & LAB-06+ — Duel Inter-Machines : Station Fixe (i5-10600KF DDR4 + RTX 3070 WSL2) vs Nomade (i7-13700H DDR5 + RTX A1000 Fedora 44)",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Decode speeds across all real models (GPU-bound vs WDDM-bound vs DDR4/DDR5-bound)
    labels = [
        "Qwen-Coder-1.5B\ndGPU Q4_0\n(GDDR6-bound)",
        "Qwen-0.5B\ndGPU Q4_0\n(Rust/CUDA)",
        "Qwen-0.5B\nRattle-CUDA\n(proved-o3)",
        "BitNet-2B\ndGPU I2_S\n(WDDM-bound)",
        "Mamba-130M\ndGPU F32\n(WDDM-bound)",
        "Mamba-130M\nCPU Rattle 1T×8\n(DDR4 vs DDR5)",
    ]
    v_i5 = [
        1000.0 / d5["lab06plus_p4_long_context"]["qwen25_coder_15b_info"]["sanity_tpot_ms"],
        d5["j2_full_4models"]["infer_qwen25_cpu_vs_cuda"]["cuda_qwen25_05b"]["tok_per_s"],
        d5["j2_rattle_vs_rust_qwen_5runs"]["rattle_cuda_proved_o3"]["tok_per_s"]["median"],
        1000.0 / d5["j3_heterogeneous_placement"]["isolated_per_token_ms"]["bitnet_2b_i2s_dgpu_rtx_cuda"],
        1000.0 / d5["j3_heterogeneous_placement"]["isolated_per_token_ms"]["mamba_130m_dgpu_rtx_cuda"],
        d5["lab06plus_p2_rattle_1t_mamba_concurrent"]["rattle_proved_o3_1t_simd8_concurrent_sweep"][-1]["agg_tok_per_s"],
    ]
    v_i7 = [
        1000.0 / d7["lab06plus_p4_long_context"]["qwen25_coder_15b_info"]["sanity_tpot_ms"],
        d7["j2_full_4models"]["infer_qwen25_cpu_vs_cuda"]["cuda_qwen25_05b"]["tok_per_s"],
        d7["j2_rattle_vs_rust_qwen_5runs"]["rattle_cuda_proved_o3"]["tok_per_s"]["median"],
        1000.0 / d7["j3_heterogeneous_placement"]["isolated_per_token_ms"]["bitnet_2b_i2s_dgpu_rtx_cuda"],
        1000.0 / d7["j3_heterogeneous_placement"]["isolated_per_token_ms"]["mamba_130m_dgpu_rtx_cuda"],
        d7["lab06plus_p2_rattle_1t_mamba_concurrent"]["rattle_proved_o3_1t_simd8_concurrent_sweep"][-1]["agg_tok_per_s"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, v_i5, width=w, color="#38BDF8", label="i5-10600KF (DDR4) + RTX 3070 8GB (WSL2)")
    b2 = ax1.bar(x + w / 2, v_i7, width=w, color="#10B981", label="i7-13700H (DDR5) + RTX A1000 6GB (Fedora 44)")
    for b, v in zip(b1, v_i5):
        ax1.text(b.get_x() + b.get_width() / 2, v + 3, f"{v:.0f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#7DD3FC")
    for b, v in zip(b2, v_i7):
        ax1.text(b.get_x() + b.get_width() / 2, v + 3, f"{v:.0f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#6EE7B7")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("Débit réel mesuré (tok/s ↑)")
    ax1.set_ylim(0, max(v_i5 + v_i7) * 1.22)
    ax1.set_title("Silicium vs OS : RTX 3070 domine Qwen (2,20× sur 1,5B), Linux+DDR5 domine WDDM/Mamba", fontsize=10.0)
    ax1.grid(True, axis="y", linestyle=":")
    ax1.legend(loc="upper left", fontsize=8.2, facecolor="#0F172A", edgecolor="#475569")

    # Panel 2: P1 vs P4+ Rattle Master across N=16, 36, 64 on BOTH machines + P1 Spillover vs P4+
    cats2 = [
        "N = 16\n(conc=8)",
        "N = 36\n(conc=6)",
        "N = 64\n(conc=8)",
        "Spillover\n24 req.\n(Swap→P4+)",
    ]
    i5_p1 = [
        d5["j4_concurrent_constellation"]["concurrent_sweep"]["P1_all_dgpu_rtx"][2]["req_per_s"],
        d5["j3_heterogeneous_placement"]["placements_36_real_queries"]["P1_all_dgpu_rtx"]["req_per_s"],
        d5["j4_concurrent_constellation"]["concurrent_sweep"]["P1_all_dgpu_rtx"][4]["req_per_s"],
        d5["lab06plus_p1_vram_spillover"]["strategies_24_real_queries_under_6gib_pressure"]["P1_spillover_pcie_swap"]["req_per_s"],
    ]
    i5_p4p = [
        d5["lab06plus_p3_shm_futex_and_ffi_master"]["rattle_master_orchestrator_p4_plus_ffi"][0]["req_per_s"],
        d5["lab06plus_p3_shm_futex_and_ffi_master"]["rattle_master_orchestrator_p4_plus_ffi"][1]["req_per_s"],
        d5["lab06plus_p3_shm_futex_and_ffi_master"]["rattle_master_orchestrator_p4_plus_ffi"][2]["req_per_s"],
        d5["lab06plus_p1_vram_spillover"]["strategies_24_real_queries_under_6gib_pressure"]["P4_plus_smart_hybrid_no_swap"]["req_per_s"],
    ]
    i7_p1 = [
        d7["j4_concurrent_constellation"]["concurrent_sweep"]["P1_all_dgpu_rtx"][2]["req_per_s"],
        d7["j3_heterogeneous_placement"]["placements_36_real_queries"]["P1_all_dgpu_rtx"]["req_per_s"],
        d7["j4_concurrent_constellation"]["concurrent_sweep"]["P1_all_dgpu_rtx"][4]["req_per_s"],
        d7["lab06plus_p1_vram_spillover"]["strategies_24_real_queries_under_6gib_pressure"]["P1_spillover_pcie_swap"]["req_per_s"],
    ]
    i7_p4p = [
        d7["lab06plus_p3_shm_futex_and_ffi_master"]["rattle_master_orchestrator_p4_plus_ffi"][0]["req_per_s"],
        d7["lab06plus_p3_shm_futex_and_ffi_master"]["rattle_master_orchestrator_p4_plus_ffi"][1]["req_per_s"],
        d7["lab06plus_p3_shm_futex_and_ffi_master"]["rattle_master_orchestrator_p4_plus_ffi"][2]["req_per_s"],
        d7["lab06plus_p1_vram_spillover"]["strategies_24_real_queries_under_6gib_pressure"]["P4_plus_smart_hybrid_no_swap"]["req_per_s"],
    ]

    cx = np.arange(4)
    bw = 0.19
    g1 = ax2.bar(cx - 1.5 * bw, i5_p1, width=bw, color="#FB923C", alpha=0.85, label="i5+RTX 3070 : P1 Tout-dGPU (ou Swap)")
    g2 = ax2.bar(cx - 0.5 * bw, i5_p4p, width=bw, color="#38BDF8", label="i5+RTX 3070 : P4+ Maître Rattle (+71 % à +179 % !)")
    g3 = ax2.bar(cx + 0.5 * bw, i7_p1, width=bw, color="#F97316", label="i7+RTX A1000 : P1 Tout-dGPU (ou Swap)")
    g4 = ax2.bar(cx + 1.5 * bw, i7_p4p, width=bw, color="#10B981", label="i7+RTX A1000 : P4+ Maître Rattle (+26 % à +102 % !)")
    for bars, col in [(g1, "#FDBA74"), (g2, "#7DD3FC"), (g3, "#FDBA74"), (g4, "#6EE7B7")]:
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)

    ax2.set_xticks(cx)
    ax2.set_xticklabels(cats2, fontsize=8.4)
    ax2.set_ylabel("Débit constellation complète (req/s ↑)")
    ax2.set_ylim(0, max(i7_p4p + i5_p4p) * 1.32)
    ax2.set_title("Victoire Universelle de P4+ Maître Rattle sur les 2 Machines (Spillover 2,02× / 2,79×)", fontsize=10.0)
    ax2.grid(True, axis="y", linestyle=":")
    ax2.legend(loc="upper right", fontsize=7.9, facecolor="#0F172A", edgecolor="#475569")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = ASSETS / "lab06_cross_machine_i5_vs_i7.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["all", "i7", "i5"], default="all")
    args = ap.parse_args()

    if args.target in ("all", "i7"):
        chart_j1_ipc()
        chart_j2_mmap_and_qwen()
        chart_j3_placement()
        chart_j4_concurrent()
        chart_lab06plus_p2_p3()
        chart_lab06plus_p1_p4()
    if args.target in ("all", "i5"):
        if (RES / "results_lab06_i5_10600kf_rtx_3070.json").exists():
            chart_i5_ipc_and_qwen()
            chart_i5_mamba_and_p4plus()
            chart_i5_long_context_and_spillover()
            if (RES / "results_lab06_i7_13700h_rtx_a1000.json").exists():
                chart_cross_machine_i5_vs_i7()


if __name__ == "__main__":
    main()
