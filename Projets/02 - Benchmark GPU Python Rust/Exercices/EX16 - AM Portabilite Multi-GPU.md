---
type: exercice-gpu
projet: LAB-02
serie: Série 4 — Angles Morts GPU
exercice_id: EX16
titre: Angle Mort #4 — Portabilité Multi-GPU (RTX A1000 vs Intel UHD)
regime: Multi-Vendor Portability (GB/s)
statut: complet
parametres: "Pipeline HDR 3 passes 4096×2048 (Blur H/V + ACES) · NVIDIA CUDA vs wgpu Dual-GPU (RTX + Intel iGPU)"
cpu_ms: 13.4466
torch_kernel_ms: 9.3019
triton_kernel_ms: 1.6988
rust_cuda_kernel_ms: 1.6278
rust_wgpu_kernel_ms: 1.6256
torch_e2e_ms: 22.966
triton_e2e_ms: 16.093
rust_cuda_e2e_ms: 15.882
rust_wgpu_e2e_ms: 18.038
best_metric: 123.85 GB/s
gagnant_kernel: Rust wgpu
gagnant_e2e: Rust CPU
validation_ok: true
environnement: NVIDIA RTX A1000 6GB Laptop GPU / Linux 7.3.10-200.fc44.x86_64 (x86_64)
date_mesure: 2026-12-24
tags:
  - exo/s5-angles-morts
  - lab
  - lab02
  - benchmark
  - gpu
  - exercice
  - angle-mort
  - portability
  - multi-gpu
---

# 🌐 EX16 — Angle Mort #4 : Portabilité Multi-GPU (`RTX A1000` vs `Intel UHD`)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-02]] | [[02 - Cartographie & Protocole LAB-02|Cartographie & Protocole]]

---

## 🎯 Description & Angle mort testé

- **Pourquoi c'est un angle mort majeur** : `PyTorch CUDA`, `Triton` et `Rust/CUDA` sont **verrouillés sur le matériel NVIDIA**. Sur un parc hétérogène (laptops Intel/AMD, stations sans NVIDIA, Apple Silicon, WebGPU), la portabilité matérielle zéro-recompilation devient décisive.
- **Protocole exact** : pipeline de traitement d'image/signal HDR **3 passes** sur une trame **`4096 × 2048` `f32` (`32 MiB`, `201,3 Mo` de trafic VRAM utile)** :
  1. **Passe 1** : Flou gaussien séparable horizontal 5-taps (`[0.0625, 0.25, 0.375, 0.25, 0.0625]`)
  2. **Passe 2** : Flou gaussien séparable vertical 5-taps
  3. **Passe 3** : *Tone Mapping* filmique **ACES** non linéaire + encodage Gamma $y = \left(\frac{x(2.51x + 0.03)}{x(2.43x + 0.59) + 0.14}\right)^{1/2.2}$
- **Sonde `EXTRA` Multi-GPU dans `Rust / wgpu`** : le **même binaire compilé une seule fois** exécute le pipeline d'abord sur la **NVIDIA RTX A1000 6GB** (GPU discret PCIe), puis bascule sur l'iGPU **Intel Graphics (RPL-P)** (mémoire unifiée DDR5) avec les **mêmes shaders `WGSL`**, vérifie la conformité numérique entre les deux constructeurs et rapporte `igpu_kernel_ms`, `igpu_e2e_ms` et le ratio `dgpu_vs_igpu_x` !
- **Validation** : norme $L_2$, somme et 3 pixels clés validés à erreur relative `< 5e-4` contre `Rust CPU` (et entre NVIDIA et Intel).

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Pile | Statut | Kernel GPU (ms) | End-to-End (ms) | Wall total (ms) | GB/s | VRAM (Mo) | RAM hôte (Mo) | Gain Kernel vs CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Rust CPU (baseline)** | ✅ Mesuré | **13.45** | 13.45 | 33.01 | **14.97** | — | 129.2 | 1.0× (réf.) |
| **Python / PyTorch** | ✅ Mesuré | **9.302** | 22.97 | 1 397.7 | **21.64** | 224.0 | 1166.5 | **1.45×** |
| **Python / Triton** | ✅ Mesuré | **1.699** | 16.09 | 1 650.0 | **118.51** | 96.0 | 966.1 | **7.92×** |
| **Rust / CUDA** | ✅ Mesuré | **1.628** | 15.88 | 312.6 | **123.68** | 96.0 | 322.2 | **8.26×** |
| **Rust / wgpu** | ✅ Mesuré | **1.626** | 18.04 | 323.7 | **123.85** | 96.0 | 358.6 | **8.27×** |

| Pile | igpu_kernel_ms | igpu_e2e_ms | dgpu_vs_igpu_x |
|---|---:|---:|---:|
| **Rust wgpu** | 10.554 | 27.794 | 6.490 |

> [!check] Validation & Environnement GPU
> ✅ Validation flottante stricte (`max_rel_err = 3.60e-08`)  
> GPU : `NVIDIA RTX A1000 6GB Laptop GPU` (`sm_86`, driver `620.85.02`) · CPU : `13th Gen Intel(R) Core(TM) i7-13700H` (5 runs + 2 warmup, le 2026-12-24)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Vainqueur Kernel GPU pur** : **Rust wgpu** (`123.85 GB/s`) · **Vainqueur End-to-End (PCIe inclus)** : **Rust CPU**.
- **Rust CPU vs Rust CUDA** : accélération kernel pur de **8.3×** (1.628 ms vs 13.45 ms CPU multi-thread).
- **PyTorch vs Triton** : Triton tourne en **1.699 ms** contre **9.302 ms** pour PyTorch (**5.48×** plus rapide).
- **Rust CUDA vs Rust wgpu (Vulkan/WGSL)** : Rust CUDA en **1.628 ms** contre **1.626 ms** en Vulkan portable (ratio `1.00×`).
- **Poids des transferts PCIe (Rust CUDA)** : `kernel = 1.628 ms` vs `e2e = 15.88 ms` (**89.8 %** du temps E2E passé hors calcul GPU).
- **Coût processus & RAM hôte** : Rust CUDA démarre et termine en **312.6 ms** (`322 Mo` RAM) contre **1 397.7 ms** (`1167 Mo` RAM) pour PyTorch.
<!-- BENCH_ANALYSIS_END -->
