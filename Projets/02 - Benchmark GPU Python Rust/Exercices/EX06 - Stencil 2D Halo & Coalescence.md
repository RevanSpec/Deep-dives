---
type: exercice-gpu
projet: LAB-02
serie: Série 2 — Calcul Scientifique & Irrégulier
exercice_id: EX06
titre: Pochoir 2D 9-Points (Diffusion Chaleur, Halo SRAM & Coalescence)
regime: Stencil & Coalescing (GB/s)
statut: complet
parametres: "Grille 2050 × 2050 f32 · 40 pas · Halo SRAM + sonde Coalescé vs Strided"
cpu_ms: 38.1509
torch_kernel_ms: 26.7223
triton_kernel_ms: 11.692
rust_cuda_kernel_ms: 13.0726
rust_wgpu_kernel_ms: 14.3913
torch_e2e_ms: 34.153
triton_e2e_ms: 18.815
rust_cuda_e2e_ms: 21.623
rust_wgpu_e2e_ms: 27.612
best_metric: 114.79 GB/s
gagnant_kernel: Triton
gagnant_e2e: Triton
validation_ok: true
environnement: NVIDIA RTX A1000 6GB Laptop GPU / Linux 7.3.10-200.fc44.x86_64 (x86_64)
date_mesure: 2026-12-24
tags:
  - exo/s2-complexes
  - lab
  - lab02
  - benchmark
  - gpu
  - exercice
  - stencil
  - coalescing
---

# 🔥 EX06 — Pochoir 2D 9-Points (*Halo* SRAM & Coalescence Mémoire)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-02]] | [[02 - Cartographie & Protocole LAB-02|Cartographie & Protocole]]

---

## 🎯 Description & Cas limites testés

- **Objectif** : Mesurer le débit effectif (**`GB/s`**) sur un **pochoir isotrope 9 points** (diffusion thermique 2D explicite, **40 pas de temps ping-pong** en VRAM sans retour hôte) sur une grille **`2050 × 2050` `f32`** (`2048 × 2048` cellules intérieures + bordure Dirichlet fixe de 1 cellule, soit `1,342 Go` de trafic minimal utile) :
  $$u^{t+1}_{r,c} = 0.50\,u^t_{r,c} + 0.10\,(u^t_{r-1,c}+u^t_{r+1,c}+u^t_{r,c-1}+u^t_{r,c+1}) + 0.025\,(u^t_{r-1,c-1}+u^t_{r-1,c+1}+u^t_{r+1,c-1}+u^t_{r+1,c+1})$$
- **Cas limites intégrés** :
  - **Stride non-aligné (`2050 = 2048 + 2`)** et chargement de **cellules *halo* (`18 × 18`) en mémoire partagée** avec *padding* anti-*bank-conflicts* (`[18][19]` en CUDA/WGSL) face à `cuDNN` (`F.conv2d` FP32 strict) en `PyTorch`.
  - **Sonde `EXTRA` Coalescé vs *Strided*** : mesure directe sur 10 pas de la pénalité matérielle lorsque les threads d'un même warp lisent en colonne (stride `2050`, accès non coalescés) plutôt qu'en ligne contiguë.
- **Validation** : somme, norme $L_2$ et 3 points clés (`(1,1)`, `(1024,1024)`, `(2048,2048)`) validés à erreur relative `< 1e-4` contre `Rust CPU`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Pile | Statut | Kernel GPU (ms) | End-to-End (ms) | Wall total (ms) | GB/s | VRAM (Mo) | RAM hôte (Mo) | Gain Kernel vs CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Rust CPU (baseline)** | ✅ Mesuré | **38.15** | 38.15 | 126.6 | **35.18** | — | 98.1 | 1.0× (réf.) |
| **Python / PyTorch** | ✅ Mesuré | **26.72** | 34.15 | 1 431.5 | **50.23** | 48.1 | 1156.0 | **1.43×** |
| **Python / Triton** | ✅ Mesuré | **11.69** | 18.82 | 1 647.1 | **114.79** | 32.1 | 994.2 | **3.26×** |
| **Rust / CUDA** | ✅ Mesuré | **13.07** | 21.62 | 318.3 | **102.67** | 32.1 | 290.1 | **2.92×** |
| **Rust / wgpu** | ✅ Mesuré | **14.39** | 27.61 | 229.5 | **93.26** | 32.1 | 303.2 | **2.65×** |

| Pile | coalesced_10_ms | strided_10_ms | penalty_x |
|---|---:|---:|---:|
| **Rust CPU** | 9.428 | 38.073 | 4.040 |
| **PyTorch** | 6.686 | 47.383 | 7.090 |
| **Triton** | 2.928 | 10.661 | 3.640 |
| **Rust CUDA** | 3.278 | 4.357 | 1.330 |
| **Rust wgpu** | 3.594 | 4.375 | 1.220 |

> [!check] Validation & Environnement GPU
> ✅ Validation flottante stricte (`max_rel_err = 1.99e-07`)  
> GPU : `NVIDIA RTX A1000 6GB Laptop GPU` (`sm_86`, driver `620.85.02`) · CPU : `13th Gen Intel(R) Core(TM) i7-13700H` (5 runs + 2 warmup, le 2026-12-24)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Vainqueur Kernel GPU pur** : **Triton** (`114.79 GB/s`) · **Vainqueur End-to-End (PCIe inclus)** : **Triton**.
- **Rust CPU vs Rust CUDA** : accélération kernel pur de **2.9×** (13.07 ms vs 38.15 ms CPU multi-thread).
- **PyTorch vs Triton** : Triton tourne en **11.69 ms** contre **26.72 ms** pour PyTorch (**2.29×** plus rapide).
- **Rust CUDA vs Rust wgpu (Vulkan/WGSL)** : Rust CUDA en **13.07 ms** contre **14.39 ms** en Vulkan portable (ratio `1.10×`).
- **Poids des transferts PCIe (Rust CUDA)** : `kernel = 13.07 ms` vs `e2e = 21.62 ms` (**39.5 %** du temps E2E passé hors calcul GPU).
- **Coût processus & RAM hôte** : Rust CUDA démarre et termine en **318.3 ms** (`290 Mo` RAM) contre **1 431.5 ms** (`1156 Mo` RAM) pour PyTorch.
<!-- BENCH_ANALYSIS_END -->
