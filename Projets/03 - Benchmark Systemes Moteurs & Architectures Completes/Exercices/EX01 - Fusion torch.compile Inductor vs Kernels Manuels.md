---
type: exercice-lab03
projet: LAB-03
piste: Piste A
serie: Série 1 — Piste A : Compilation DL & CUDA Graphs
exercice_id: EX01
titre: Fusion Automatique torch.compile (Inductor) vs Kernels Manuels
sollicite_gpu: GPU (100 %)
regime: Graph Fusion & Compile Overhead
metrique_cle: GB/s & cold_compile_s
statut: termine
parametres: "Chaîne LLM 8 ops (8192×4096) · FP32 & FP16 · tail impair"
meilleur_score: "2.39 ms (239.1 GB/s)"
gagnant: "Python / Triton (manuel)"
validation_ok: true
tags:
  - exo/lab03-piste-a
  - lab
  - lab03
  - piste-a
  - gpu
  - torch-compile
  - inductor
  - triton
  - cuda
  - exercice
---

# 🔥 EX01 — Fusion Automatique `torch.compile` (Inductor) vs Kernels Manuels

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-03]] | [[02 - Cartographie & Protocole LAB-03|Cartographie & Protocole]]

---

## 🎯 Objectif & Problème mesuré

En `LAB-02`, `PyTorch eager` a été laminé par la matérialisation de tenseurs intermédiaires en GDDR6 (`EX01` : `576` vs `256 Mo` VRAM ; `EX10` : `1 056` vs `416 Mo` VRAM, `6,76×` plus lent que `Rust CUDA`). Cet exercice mesure jusqu'où **TorchInductor (`torch.compile`)** parvient à générer automatiquement des kernels Triton fusionnés équivalents à du code écrit à la main, **et combien coûte la compilation à froid**.

## 📐 Spécification technique

- **Pipeline fusionné (8 opérateurs chaînés en une passe cible)** :
  1. `RMSNorm` sur la dernière dimension ($D = 4096$, $M = 8192$, $\epsilon = 10^{-6}$),
  2. Application de **RoPE** (fréquences trigonométriques par paire $(2k, 2k+1)$),
  3. Projections / combinaisons élémentaires `SwiGLU` ($\text{SiLU}(u) \odot v$),
  4. Ajout résiduel + clamping de stabilité + normalisation quadratique de sortie.
- **Sonde secondaire** : même pipeline sur dimensions non alignées ($M = 8193, D = 4097$) et comparaison `FP32` vs `FP16`.

## 🧪 Cas limites éprouvés

1. **Coût de compilation à froid (`cold_compile_s`)** vs temps en régime chaud (`warm_kernel_ms`) : calcul du **seuil d'amortissement** (nombre d'appels nécessaires pour rentabiliser `torch.compile`).
2. **Empreinte VRAM pic (`vram_peak_mb`)** : vérifier si Inductor élimine effectivement les `~640 Mo` de tenseurs intermédiaires d'`eager`.
3. **Modes Inductor** : `default` vs `reduce-overhead` vs `max-autotune`.
4. **Excursion numérique large** (`[-25, +25]`) pour vérifier l'absence de dérive `SiLU`/`exp` générée par Inductor.

## ⚙️ Piles comparées & Métriques

- **Piles** : `PyTorch eager` · `PyTorch torch.compile (default / max-autotune)` · `Python / Triton` (kernel manuel) · `Rust / CUDA` (NVRTC manuel).
- **Métriques** : `warm_kernel_ms`, `cold_compile_s`, `GB/s`, `vram_peak_mb`, `max_rss_mb`, seuil d'amortissement (`N_calls`).
- **Validation** : erreur relative maximale `< 1e-4` (`FP32`) / `< 5e-3` (`FP16`) contre la référence déterministe sur somme, norme L2 et points de bord.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
> [!summary] Campagne mesurée le `2026-12-25 23:26:19` — `NVIDIA GeForce RTX 3070` (`sm_86`, `8192 MiB`) · `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz`
> - **Versions** : Python `3.14.4` · PyTorch `2.14.1+cu130` · Triton `3.8.0` · Rust `1.100.1 (20ddd0171 2026-11-25)`
> - **Validation** : ✅ 100 % conforme (`max_rel_err <= 1e-4` FP32) · **Gagnant (`FP32` / `FP16`)** : **Python / Triton (manuel)**

| Pile | `warm_ms` (FP32) | Débit (GB/s) | Gain vs Eager | `cold_compile_s` | Seuil amort. (`N`) | `FP16` (ms / GB/s) | Tail impair `8193×4097` (ms) | VRAM pic (Mo) | `Max RSS` (Mo) | Err. rel. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PyTorch eager** | **12.888** | 44.3 | 1.00× | 0.17 s | — | 14.988 / 19.0 | 13.585 | 1440.1 | 2842.0 | `2.6e-09` |
| **torch.compile (default)** | **3.357** | 169.9 | 3.84× | 5.41 s | 568 | 1.764 / 161.7 | 3.039 | 672.1 | 2862.2 | `8.6e-10` |
| **torch.compile (reduce-overhead)** | **5.417** | 105.3 | 2.38× | 4.29 s | 574 | 2.891 / 98.7 | 4.889 | 416.1 | 2863.4 | `8.6e-10` |
| **torch.compile (max-autotune)** | **3.836** | 148.7 | 3.36× | 19.79 s | 2 187 | 2.339 / 122.0 | 4.918 | 416.1 | 2898.5 | `2.6e-09` |
| **Python / Triton (manuel)** | **2.386** | 239.1 | 5.40× | 2.32 s | 221 | 0.889 / 320.7 | 3.037 | 672.1 | 2704.2 | `4.3e-10` |
| **Rust / CUDA (NVRTC manuel)** | **2.905** | 196.4 | 4.44× | 0.04 s | 5 | 0.799 / 357.2 | 2.970 | 544.0 | 1537.8 | `0.0e+00` |
<!-- BENCH_TABLE_END -->
