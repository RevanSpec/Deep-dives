---
type: exercice-gpu
projet: LAB-02
serie: Série 4 — Angles Morts GPU
exercice_id: EX14
titre: Angle Mort #2 — PCIe Gen4, Pinned Memory & Streams Asynchrones
regime: PCIe Overlap Streaming (GB/s)
statut: complet
parametres: "64 MiB H2D + 16×sinf + 64 MiB D2H · 16 chunks × 4 streams + Pinned vs Sync Pageable"
cpu_ms: 119.3533
torch_kernel_ms: 116.4577
triton_kernel_ms: 6.572
rust_cuda_kernel_ms: 6.7115
rust_wgpu_kernel_ms: 30.8674
torch_e2e_ms: 116.458
triton_e2e_ms: 6.572
rust_cuda_e2e_ms: 6.711
rust_wgpu_e2e_ms: 30.867
best_metric: 20.42 GB/s
gagnant_kernel: Triton
gagnant_e2e: Triton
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
  - pcie
  - streams
---

# 🔌 EX14 — Angle Mort #2 : PCIe Gen4, *Pinned Memory* & *Streams* Asynchrones

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-02]] | [[02 - Cartographie & Protocole LAB-02|Cartographie & Protocole]]

---

## 🎯 Description & Angle mort testé

- **Pourquoi c'est un angle mort majeur** : la Série 1 a montré qu'en mode synchrone naïf (mémoire paginée + 1 seul stream), le bus PCIe annule l'avantage GPU sur les tâches à intensité arithmétique modérée. En production, on casse le mur PCIe en combinant **mémoire hôte épinglée (*Pinned Memory* DMA)** et **recouvrement asynchrone calcul/transferts sur plusieurs *streams***.
- **Protocole exact** : traitement bout-en-bout d'un flux de **`16 777 216` `f32` (`64 MiB` entrée + `64 MiB` sortie = `128 MiB` de trafic PCIe bidirectionnel)** avec un noyau non linéaire de `16` itérations (`v = 0.92*v + 0.08*sin(1.5*v + 0.3)`), découpé en **`16` chunks de `4 MiB`** pipelinés sur **`4` streams asynchrones** (H2D chunk $k+1$ // Compute chunk $k$ // D2H chunk $k-1$).
- **Sonde `EXTRA`** : comparaison directe sur chaque pile GPU entre le **mode synchrone paginé** (`sync_pageable_ms`) et le **pipeline asynchrone épinglé** (`pipelined_ms`, gain `overlap_x`).
- **Métrique principale** : débit streaming bout-en-bout **`GB/s`** (`134,22 Mo / e2e_ms`, incluant H2D + Compute + D2H).
- **Validation** : norme $L_2$, somme et 3 points clés validés à erreur relative `< 5e-4` contre `Rust CPU`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Pile | Statut | Kernel GPU (ms) | End-to-End (ms) | Wall total (ms) | GB/s | VRAM (Mo) | RAM hôte (Mo) | Gain Kernel vs CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Rust CPU (baseline)** | ✅ Mesuré | **119.4** | 119.4 | 154.9 | **1.12** | — | 129.3 | 1.0× (réf.) |
| **Python / PyTorch** | ✅ Mesuré | **116.5** | 116.5 | 1 679.8 | **1.15** | 24.0 | 1245.6 | **1.02×** |
| **Python / Triton** | ✅ Mesuré | **6.572** | 6.572 | 1 778.3 | **20.42** | 32.0 | 1288.6 | **18.2×** |
| **Rust / CUDA** | ✅ Mesuré | **6.712** | 6.711 | 383.4 | **20.00** | 32.0 | 514.2 | **17.8×** |
| **Rust / wgpu** | ✅ Mesuré | **30.87** | 30.87 | 288.2 | **4.35** | 32.0 | 650.2 | **3.87×** |

| Pile | sync_pageable_ms | pipelined_ms | overlap_gain_x |
|---|---:|---:|---:|
| **PyTorch** | 141.294 | 116.458 | 1.210 |
| **Triton** | 31.009 | 6.572 | 4.720 |
| **Rust CUDA** | 30.670 | 6.711 | 4.570 |
| **Rust wgpu** | 24.348 | 30.867 | 0.790 |

> [!check] Validation & Environnement GPU
> ✅ Validation flottante stricte (`max_rel_err = 2.73e-07`)  
> GPU : `NVIDIA RTX A1000 6GB Laptop GPU` (`sm_86`, driver `620.85.02`) · CPU : `13th Gen Intel(R) Core(TM) i7-13700H` (5 runs + 2 warmup, le 2026-12-24)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Vainqueur Kernel GPU pur** : **Triton** (`20.42 GB/s`) · **Vainqueur End-to-End (PCIe inclus)** : **Triton**.
- **Rust CPU vs Rust CUDA** : accélération kernel pur de **17.8×** (6.712 ms vs 119.4 ms CPU multi-thread).
- **PyTorch vs Triton** : Triton tourne en **6.572 ms** contre **116.5 ms** pour PyTorch (**17.72×** plus rapide).
- **Rust CUDA vs Rust wgpu (Vulkan/WGSL)** : Rust CUDA en **6.712 ms** contre **30.87 ms** en Vulkan portable (ratio `4.60×`).
- **Poids des transferts PCIe (Rust CUDA)** : `kernel = 6.712 ms` vs `e2e = 6.711 ms` (**0.0 %** du temps E2E passé hors calcul GPU).
- **Coût processus & RAM hôte** : Rust CUDA démarre et termine en **383.4 ms** (`514 Mo` RAM) contre **1 679.8 ms** (`1246 Mo` RAM) pour PyTorch.
<!-- BENCH_ANALYSIS_END -->
