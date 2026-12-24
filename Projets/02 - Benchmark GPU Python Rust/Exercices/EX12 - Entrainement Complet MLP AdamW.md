---
type: exercice-gpu
projet: LAB-02
serie: Série 3 — Deep Learning & LLM
exercice_id: EX12
titre: Entraînement Complet GPU (MLP Forward + Backward + AdamW)
regime: Full Training Loop (TFLOP/s)
statut: complet
parametres: "MLP 1024→2048→512 · Batch 512 · 8 pas (77.3 GFLOPs) · Forward + Backprop + AdamW"
cpu_ms: 614.7335
torch_kernel_ms: 24.4337
triton_kernel_ms: 26.9363
rust_cuda_kernel_ms: 23.6646
rust_wgpu_kernel_ms: 65.962
torch_e2e_ms: 31.22
triton_e2e_ms: 33.512
rust_cuda_e2e_ms: 32.273
rust_wgpu_e2e_ms: 78.916
best_metric: 3.27 TFLOP/s
gagnant_kernel: Rust CUDA
gagnant_e2e: PyTorch
validation_ok: true
environnement: NVIDIA RTX A1000 6GB Laptop GPU / Linux 7.3.10-200.fc44.x86_64 (x86_64)
date_mesure: 2026-12-24
tags:
  - exo/s3-ml
  - lab
  - lab02
  - benchmark
  - gpu
  - exercice
  - training
  - adamw
  - autograd
---

# 🏋️ EX12 — Entraînement Complet GPU (`Forward + Backward + AdamW`)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-02]] | [[02 - Cartographie & Protocole LAB-02|Cartographie & Protocole]]

---

## 🎯 Description & Cas limites testés

- **Objectif** : Confronter **PyTorch sur son terrain favori (Autograd + `cuBLAS` + `AdamW`)** face à un moteur d'entraînement manuel sans graphe dynamique en **`Rust / CUDA` (`cuBLAS` + kernels `NVRTC` fusionnés)**, **`Python / Triton`** (kernels `matmul` + `ReLU`/`SoftmaxCE`/`AdamW` Triton) et **`Rust / wgpu`** (entraînement 100 % portable en Vulkan/WGSL sans CUDA ni PyTorch !) sur **8 pas d'entraînement complets** d'un MLP (`1024 → 2048 (ReLU) → 512`, `batch = 512`, **`77,31 GFLOPs`**) :
  1. **Forward** : $H = \text{ReLU}(X W_1 + b_1)$, $Z = H W_2 + b_2$, perte *Cross-Entropy*
  2. **Backward** : gradients exacts $dZ, dW_2, db_2, dH, dW_1, db_1$
  3. **Optimiseur `AdamW`** avec correction de biais ($\beta_1 = 0.9, \beta_2 = 0.999, \text{lr} = 10^{-3}, \text{wd} = 0.01$)
- **Cas limite intégré** : enchaînement synchrone de GEMMs transposés ($A^T B$, $A B^T$), réductions de biais, Softmax stable et mises à jour d'état optimiseur `m, v` sur 8 itérations séquentielles vérifiant la convergence identique de la perte (`EXTRA|loss_start|loss_end`).
- **Validation** : `loss_start`, `loss_end`, normes $L_2$ de $W_1, W_2$ et `b2[0]` après 8 pas validés à erreur relative `< 1e-3` contre `Rust CPU` (`FP32` strict, `TF32` désactivé).

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Pile | Statut | Kernel GPU (ms) | End-to-End (ms) | Wall total (ms) | TFLOP/s | VRAM (Mo) | RAM hôte (Mo) | Gain Kernel vs CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Rust CPU (baseline)** | ✅ Mesuré | **614.7** | 614.7 | 625.8 | **0.13** | — | 61.5 | 1.0× (réf.) |
| **Python / PyTorch** | ✅ Mesuré | **24.43** | 31.22 | 2 104.4 | **3.16** | 63.2 | 1299.2 | **25.2×** |
| **Python / Triton** | ✅ Mesuré | **26.94** | 33.51 | 1 686.9 | **2.87** | 60.0 | 1007.8 | **22.8×** |
| **Rust / CUDA** | ✅ Mesuré | **23.66** | 32.27 | 404.2 | **3.27** | 60.0 | 559.8 | **26.0×** |
| **Rust / wgpu** | ✅ Mesuré | **65.96** | 78.92 | 269.7 | **1.17** | 60.0 | 289.1 | **9.32×** |

| Pile | loss_start | loss_end |
|---|---:|---:|
| **Rust CPU** | 6.262 | 4.338 |
| **PyTorch** | 6.262 | 4.341 |
| **Triton** | 6.262 | 4.338 |
| **Rust CUDA** | 6.262 | 4.338 |
| **Rust wgpu** | 6.262 | 4.338 |

> [!check] Validation & Environnement GPU
> ✅ Validation flottante stricte (`max_rel_err = 8.39e-04`)  
> GPU : `NVIDIA RTX A1000 6GB Laptop GPU` (`sm_86`, driver `620.85.02`) · CPU : `13th Gen Intel(R) Core(TM) i7-13700H` (5 runs + 2 warmup, le 2026-12-24)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Vainqueur Kernel GPU pur** : **Rust CUDA** (`3.27 TFLOP/s`) · **Vainqueur End-to-End (PCIe inclus)** : **PyTorch**.
- **Rust CPU vs Rust CUDA** : accélération kernel pur de **26.0×** (23.66 ms vs 614.7 ms CPU multi-thread).
- **PyTorch vs Triton** : PyTorch tourne en **24.43 ms** contre **26.94 ms** pour Triton (**1.10×** plus rapide).
- **Rust CUDA vs Rust wgpu (Vulkan/WGSL)** : Rust CUDA en **23.66 ms** contre **65.96 ms** en Vulkan portable (ratio `2.79×`).
- **Poids des transferts PCIe (Rust CUDA)** : `kernel = 23.66 ms` vs `e2e = 32.27 ms` (**26.7 %** du temps E2E passé hors calcul GPU).
- **Coût processus & RAM hôte** : Rust CUDA démarre et termine en **404.2 ms** (`560 Mo` RAM) contre **2 104.4 ms** (`1299 Mo` RAM) pour PyTorch.
<!-- BENCH_ANALYSIS_END -->
