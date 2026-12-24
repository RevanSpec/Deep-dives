---
type: exercice-gpu
projet: LAB-02
serie: Série 1 — Fondamentaux & Roofline
exercice_id: EX02
titre: GEMM Dense FP32 & Tensor Cores FP16
regime: Compute-Bound (TFLOP/s)
statut: complet
parametres: "2049 × 2049 f32 (+ sonde FP16 Tensor Cores)"
cpu_ms: 119.91
torch_kernel_ms: 4.9349
triton_kernel_ms: 6.2264
rust_cuda_kernel_ms: 4.7348
rust_wgpu_kernel_ms: 13.4092
torch_e2e_ms: 14.212
triton_e2e_ms: 15.58
rust_cuda_e2e_ms: 14.021
rust_wgpu_e2e_ms: 26.458
best_metric: 3.63 TFLOP/s
gagnant_kernel: Rust CUDA
gagnant_e2e: Rust CUDA
validation_ok: true
environnement: NVIDIA RTX A1000 6GB Laptop GPU / Linux 7.3.10-200.fc44.x86_64 (x86_64)
date_mesure: 2026-12-24
tags:
  - exo/s1-fondamentaux
  - lab
  - lab02
  - benchmark
  - gpu
  - exercice
  - gemm
  - tensor-cores
---

# 🧮 EX02 — GEMM Dense `FP32` & Tensor Cores `FP16`

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-02]] | [[02 - Cartographie & Protocole LAB-02|Cartographie & Protocole]]

---

## 🎯 Description & Cas limites testés

- **Objectif** : Mesurer le débit brut *Compute-Bound* (**`TFLOP/s`**) sur une multiplication matricielle dense $C = A \times B$ (`2 × 2049³ = 17,21 GFLOPs`), en confrontant les bibliothèques constructeurs (`cuBLAS` via `PyTorch` et `Rust/CUDA`), un kernel tuilé *shared memory* sur mesure (`Triton` et `Rust/wgpu` WGSL), et la baseline `Rust CPU` multi-thread.
- **Deux mesures complémentaires** :
  1. **Score principal (`FP32` strict, `TF32` désactivé)** : comparaison à précision flottante strictement identique entre toutes les 5 piles.
  2. **Sonde `EXTRA` Tensor Cores (`FP16` → acc `FP32`)** : mesure le saut de performance des Tensor Cores Ampere `sm_86` (`PyTorch`, `Triton`, `Rust/CUDA cuBLAS`) face aux shaders portables `WGSL`.
- **Cas limite intégré** : dimension **`2049 × 2049` (`2048 + 1`)** — non-multiple de 16/32/64/128, forçant la gestion des tuiles partielles de bord (*tail effect* & désalignement Tensor Cores).
- **Validation** : norme $L_2$ ($\sqrt{\sum c_i^2}$) + 4 coins `(0,0)`, `(0,N-1)`, `(N-1,0)`, `(N-1,N-1)` validés contre `Rust CPU` (`rel_err < 5e-4`).

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Pile | Statut | Kernel GPU (ms) | End-to-End (ms) | Wall total (ms) | TFLOP/s | VRAM (Mo) | RAM hôte (Mo) | Gain Kernel vs CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Rust CPU (baseline)** | ✅ Mesuré | **119.9** | 119.9 | 139.5 | **0.14** | — | 49.6 | 1.0× (réf.) |
| **Python / PyTorch** | ✅ Mesuré | **4.935** | 14.21 | 1 521.6 | **3.49** | 72.2 | 1295.9 | **24.3×** |
| **Python / Triton** | ✅ Mesuré | **6.226** | 15.58 | 1 780.2 | **2.76** | 48.0 | 1017.0 | **19.3×** |
| **Rust / CUDA** | ✅ Mesuré | **4.735** | 14.02 | 515.5 | **3.63** | 48.0 | 792.7 | **25.3×** |
| **Rust / wgpu** | ✅ Mesuré | **13.41** | 26.46 | 242.0 | **1.28** | 48.0 | 307.7 | **8.94×** |

| Pile | fp16_kernel_ms | fp16_tflops |
|---|---:|---:|
| **PyTorch** | 1.358 | 12.671 |
| **Triton** | 2.264 | 7.599 |
| **Rust CUDA** | 1.330 | 12.936 |

> [!check] Validation & Environnement GPU
> ✅ Validation flottante stricte (`max_rel_err = 4.10e-07`)  
> GPU : `NVIDIA RTX A1000 6GB Laptop GPU` (`sm_86`, driver `620.85.02`) · CPU : `13th Gen Intel(R) Core(TM) i7-13700H` (5 runs + 2 warmup, le 2026-12-24)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Vainqueur Kernel GPU pur** : **Rust CUDA** (`3.63 TFLOP/s`) · **Vainqueur End-to-End (PCIe inclus)** : **Rust CUDA**.
- **Rust CPU vs Rust CUDA** : accélération kernel pur de **25.3×** (4.735 ms vs 119.9 ms CPU multi-thread).
- **PyTorch vs Triton** : PyTorch tourne en **4.935 ms** contre **6.226 ms** pour Triton (**1.26×** plus rapide).
- **Rust CUDA vs Rust wgpu (Vulkan/WGSL)** : Rust CUDA en **4.735 ms** contre **13.41 ms** en Vulkan portable (ratio `2.83×`).
- **Poids des transferts PCIe (Rust CUDA)** : `kernel = 4.735 ms` vs `e2e = 14.02 ms` (**66.2 %** du temps E2E passé hors calcul GPU).
- **Coût processus & RAM hôte** : Rust CUDA démarre et termine en **515.5 ms** (`793 Mo` RAM) contre **1 521.6 ms** (`1296 Mo` RAM) pour PyTorch.
<!-- BENCH_ANALYSIS_END -->
