#!/usr/bin/env python3
"""
Génère les visuels haute résolution LAB-04 à partir de Resultats/latest_results.json :
  1) Assets/lab04_architectures_24_overview.png
  2) Assets/lab04_constellation_sllm_hybrid.png
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "Resultats" / "latest_results.json"
ASSETS = ROOT / "Assets"
ASSETS.mkdir(parents=True, exist_ok=True)

COLORS = {
    "python_plus": "#3B82F6",  # Bleu
    "rust": "#F97316",         # Orange
    "rattle": "#10B981",       # Vert émeraude
    "hybrid": "#A855F7",       # Violet
}
LABELS = {
    "python_plus": "Python+ (NumPy/SciPy/Numba)",
    "rust": "Rust natif (AVX2 + Rayon)",
    "rattle": "Rattle (proved-o3, 0 unsafe)",
}

SHORT_NAMES = {
    "ex01_resmlp": "EX01 ResMLP SwiGLU",
    "ex02_vae": "EX02 VAE (ELBO)",
    "ex03_kan": "EX03 KAN B-Splines",
    "ex04_hopfield_rbf": "EX04 Hopfield + RBF",
    "ex05_tcn_conv1d": "EX05 TCN Conv1D",
    "ex06_cnn2d_convnext": "EX06 CNN2D ConvNeXt",
    "ex07_unet2d": "EX07 U-Net 2D",
    "ex08_gru": "EX08 GRU + BPTT",
    "ex09_lstm": "EX09 LSTM + BPTT",
    "ex10_rwkv": "EX10 RWKV O(1)",
    "ex11_mamba_ssm": "EX11 Mamba S6 SSM",
    "ex12_hyena_fft": "EX12 Hyena FFT",
    "ex13_transformer_encoder": "EX13 Transf. Enc + LoRA",
    "ex14_transformer_decoder": "EX14 Transf. Dec GQA",
    "ex15_sparse_moe": "EX15 Sparse MoE Top-2",
    "ex16_perceiver_cross_attn": "EX16 Perceiver IO",
    "ex17_gnn_gcn_sage": "EX17 GNN CSR + Train",
    "ex18_gat": "EX18 GAT 4-Head CSR",
    "ex19_bitnet_q4": "EX19 BitNet 1.58b / Q4",
    "ex20_snn_lif": "EX20 SNN LIF Creux",
    "ex21_flow_matching": "EX21 Flow Matching",
    "ex22_neural_ode_ltc": "EX22 Neural ODE LTC",
    "ex23_ntm_memory": "EX23 NTM Mémoire",
    "ex24_constellation_sllm": "EX24 Constellation sLLM",
}

FAMILY_CODES = [
    ("F1", "F1 Dense", ["ex01_resmlp", "ex02_vae", "ex03_kan", "ex04_hopfield_rbf"]),
    ("F2", "F2 Conv", ["ex05_tcn_conv1d", "ex06_cnn2d_convnext", "ex07_unet2d"]),
    ("F3", "F3 Récurrent", ["ex08_gru", "ex09_lstm", "ex10_rwkv"]),
    ("F4", "F4 SSM/FFT", ["ex11_mamba_ssm", "ex12_hyena_fft"]),
    ("F5", "F5 Transf./MoE", ["ex13_transformer_encoder", "ex14_transformer_decoder", "ex15_sparse_moe", "ex16_perceiver_cross_attn"]),
    ("F6", "F6 Graphes", ["ex17_gnn_gcn_sage", "ex18_gat"]),
    ("F7", "F7 Edge/Spéc.", ["ex19_bitnet_q4", "ex20_snn_lif", "ex21_flow_matching", "ex22_neural_ode_ltc", "ex23_ntm_memory"]),
    ("F8", "F8 Constellation", ["ex24_constellation_sllm"]),
]


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#0F172A",
        "axes.facecolor": "#1E293B",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#E2E8F0",
        "text.color": "#F8FAFC",
        "xtick.color": "#CBD5E1",
        "ytick.color": "#CBD5E1",
        "grid.color": "#334155",
        "grid.alpha": 0.45,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    })


def plot_overview(data: dict) -> None:
    exs = data["exercises"]
    keys = [k for _, _, ks in FAMILY_CODES for k in ks if k in exs]
    n = len(keys)
    y = np.arange(n)

    py_rel, rs_rel, rt_rel = [], [], []
    py_rss, rs_rss, rt_rss = [], [], []
    py_p99, rs_p99, rt_p99 = [], [], []
    labels = []

    for k in keys:
        mt = exs[k]["mt"]
        t_py = mt["python_plus"]["median_ms"]
        t_rs = mt["rust"]["median_ms"]
        t_rt = mt["rattle"]["median_ms"]
        best = min(t_py, t_rs, t_rt)
        # Vitesse relative par rapport au meilleur (100 % = gagnant, <100 % = plus lent)
        py_rel.append(100.0 * best / t_py)
        rs_rel.append(100.0 * best / t_rs)
        rt_rel.append(100.0 * best / t_rt)

        py_rss.append(mt["python_plus"]["max_rss_mb"])
        rs_rss.append(mt["rust"]["max_rss_mb"])
        rt_rss.append(mt["rattle"]["max_rss_mb"])

        py_p99.append(max(1.0, mt["python_plus"]["extra"].get("b1_p99_us", 1.0)))
        rs_p99.append(max(1.0, mt["rust"]["extra"].get("b1_p99_us", 1.0)))
        rt_p99.append(max(1.0, mt["rattle"]["extra"].get("b1_p99_us", 1.0)))
        labels.append(SHORT_NAMES.get(k, k))

    fig, axes = plt.subplots(1, 3, figsize=(21, 13), sharey=True, gridspec_kw={"width_ratios": [1.45, 1.0, 1.0]})
    fig.suptitle(
        "LAB-04 — 24 Architectures de Réseaux de Neurones : Python+ vs Rust vs Rattle (proved-o3)\n"
        "Machine : Intel Core i5-10600KF (8T MT · WSL2 Ubuntu-26.04) · 24/24 prouvés AnTT & validés",
        fontsize=15, fontweight="bold", y=0.985, color="#F8FAFC",
    )

    h = 0.26
    # Panel 1: Vitesse relative MT (100% = le plus rapide de l'exercice)
    ax = axes[0]
    ax.barh(y - h, py_rel, height=h, color=COLORS["python_plus"], label=LABELS["python_plus"])
    ax.barh(y, rs_rel, height=h, color=COLORS["rust"], label=LABELS["rust"])
    ax.barh(y + h, rt_rel, height=h, color=COLORS["rattle"], label=LABELS["rattle"])
    ax.set_title("Performance Calcul MT (% du plus rapide · ↑ = meilleur)")
    ax.set_xlabel("Efficacité relative vs meilleur langage (%)")
    ax.set_xlim(0, 112)
    ax.axvline(100, color="#FACC15", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.grid(axis="x")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()

    # Séparateurs de familles
    pos = 0
    for fcode, fname, ks in FAMILY_CODES:
        cnt = sum(1 for k in ks if k in exs)
        if pos > 0:
            for a in axes:
                a.axhline(pos - 0.5, color="#475569", linestyle=":", linewidth=1.0)
        pos += cnt

    # Panel 2: Streaming B=1 Latence P99 (µs, log)
    ax2 = axes[1]
    ax2.barh(y - h, py_p99, height=h, color=COLORS["python_plus"])
    ax2.barh(y, rs_p99, height=h, color=COLORS["rust"])
    ax2.barh(y + h, rt_p99, height=h, color=COLORS["rattle"])
    ax2.set_xscale("log")
    ax2.set_title("Streaming B=1 Latence P99 (µs · ↓ = meilleur)")
    ax2.set_xlabel("Latence P99 par requête (µs, échelle log)")
    ax2.grid(axis="x", which="both")

    # Panel 3: Mémoire Max RSS (Mo, log)
    ax3 = axes[2]
    ax3.barh(y - h, py_rss, height=h, color=COLORS["python_plus"])
    ax3.barh(y, rs_rss, height=h, color=COLORS["rust"])
    ax3.barh(y + h, rt_rss, height=h, color=COLORS["rattle"])
    ax3.set_xscale("log")
    ax3.set_title("Empreinte Mémoire Pic Max RSS (Mo · ↓ = meilleur)")
    ax3.set_xlabel("Max RSS (Mo, échelle log)")
    ax3.grid(axis="x", which="both")

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.935), ncol=3, frameon=True,
               facecolor="#1E293B", edgecolor="#475569", fontsize=10.5)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])
    out = ASSETS / "lab04_architectures_24_overview.png"
    plt.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def plot_constellation_and_families(data: dict) -> None:
    exs = data["exercises"]
    fig, axes = plt.subplots(1, 2, figsize=(18, 7.5))
    fig.suptitle(
        "LAB-04 — Architecture Constellation sLLM (EX24) & Profil par Famille (F1 → F8)",
        fontsize=14, fontweight="bold", y=0.98, color="#F8FAFC",
    )

    # Panel A: EX24 per-stage streaming breakdown + Hybrid Constellation
    ax = axes[0]
    ex24 = exs.get("ex24_constellation_sllm", {}).get("mt", {})
    stages = [
        ("enc_ms", "Encodeur\nTransf."),
        ("rtr_ms", "Routeur\nResMLP"),
        ("s0_bitnet_ms", "Spéc. 0\nBitNet 1.58b"),
        ("s1_mamba_ms", "Spéc. 1\nMamba S6"),
        ("s2_gnn_ms", "Spéc. 2\nGNN CSR"),
        ("s3_dec_ms", "Spéc. 3\nDécodeur GQA"),
        ("ver_ms", "Vérifieur\nMLP"),
    ]
    if all(l in ex24 for l in ("python_plus", "rust", "rattle")):
        x = np.arange(len(stages))
        w = 0.26
        vals_py = [ex24["python_plus"]["extra"].get(k, 0.0) for k, _ in stages]
        vals_rs = [ex24["rust"]["extra"].get(k, 0.0) for k, _ in stages]
        vals_rt = [ex24["rattle"]["extra"].get(k, 0.0) for k, _ in stages]
        ax.bar(x - w, vals_py, width=w, color=COLORS["python_plus"], label=f"Python+ ({sum(vals_py):.1f} ms)")
        ax.bar(x, vals_rs, width=w, color=COLORS["rust"], label=f"Rust ({sum(vals_rs):.1f} ms)")
        ax.bar(x + w, vals_rt, width=w, color=COLORS["rattle"], label=f"Rattle ({sum(vals_rt):.1f} ms)")
        hyb = sum(min(a, b, c) for a, b, c in zip(vals_py, vals_rs, vals_rt))
        ax.set_title(f"EX24 — Latence par Étage (32 requêtes B=1) · Hybride idéal = {hyb:.1f} ms")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in stages], fontsize=9)
        ax.set_ylabel("Temps cumulé sur 32 requêtes (ms · ↓ = meilleur)")
        ax.grid(axis="y")
        ax.legend(facecolor="#1E293B", edgecolor="#475569")

    # Panel B: Ratio géométrique MT par famille (Python+ / Rust vs Python+ / Rattle)
    ax2 = axes[1]
    f_names = []
    gm_rs_vs_py = []
    gm_rt_vs_py = []
    for _, fname, ks in FAMILY_CODES:
        rs_r, rt_r = [], []
        for k in ks:
            if k not in exs:
                continue
            mt = exs[k]["mt"]
            t_py = mt["python_plus"]["median_ms"]
            t_rs = mt["rust"]["median_ms"]
            t_rt = mt["rattle"]["median_ms"]
            rs_r.append(t_py / t_rs)
            rt_r.append(t_py / t_rt)
        if rs_r:
            f_names.append(fname)
            gm_rs_vs_py.append(math.exp(sum(math.log(v) for v in rs_r) / len(rs_r)))
            gm_rt_vs_py.append(math.exp(sum(math.log(v) for v in rt_r) / len(rt_r)))

    xf = np.arange(len(f_names))
    wf = 0.34
    ax2.bar(xf - wf / 2, gm_rs_vs_py, width=wf, color=COLORS["rust"], label="Rust MT vs Python+ MT (×)")
    ax2.bar(xf + wf / 2, gm_rt_vs_py, width=wf, color=COLORS["rattle"], label="Rattle proved-o3 MT vs Python+ MT (×)")
    ax2.axhline(1.0, color="#3B82F6", linestyle="--", linewidth=1.4, label="Baseline Python+ MT = 1,0×")
    for idx, (vr, vt) in enumerate(zip(gm_rs_vs_py, gm_rt_vs_py)):
        ax2.text(idx - wf / 2, vr * 1.04, f"{vr:.2f}×", ha="center", va="bottom", fontsize=8.5, color="#FDBA74")
        ax2.text(idx + wf / 2, vt * 1.04, f"{vt:.2f}×", ha="center", va="bottom", fontsize=8.5, color="#6EE7B7")
    ax2.set_title("Accélération Géométrique MT par Famille vs Python+ (> 1× = Natif gagne)")
    ax2.set_xticks(xf)
    ax2.set_xticklabels(f_names, rotation=20, ha="right", fontsize=9.5)
    ax2.set_ylabel("Ratio Python+ / Natif (× · > 1× = Rust/Rattle plus rapide)")
    ax2.set_yscale("log")
    ax2.grid(axis="y", which="both")
    ax2.legend(facecolor="#1E293B", edgecolor="#475569")

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    out = ASSETS / "lab04_constellation_sllm_hybrid.png"
    plt.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    setup_style()
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    plot_overview(data)
    plot_constellation_and_families(data)


if __name__ == "__main__":
    main()
