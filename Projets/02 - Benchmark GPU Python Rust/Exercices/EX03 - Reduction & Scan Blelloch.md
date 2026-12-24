---
type: exercice-gpu
projet: LAB-02
serie: Série 1 — Fondamentaux & Roofline
exercice_id: EX03
titre: Réduction Parallèle & Prefix-Sum Exclusif (Scan de Blelloch)
regime: Sync & Shared-Mem Bound (GB/s)
statut: complet
parametres: "N = 16 777 213 (2^24 - 3) u32 · bit-exact"
cpu_ms: 7.4225
torch_kernel_ms: 2.7559
triton_kernel_ms: 2.2209
rust_cuda_kernel_ms: 2.8218
rust_wgpu_kernel_ms: 2.5561
torch_e2e_ms: 41.905
triton_e2e_ms: 42.11
rust_cuda_e2e_ms: 31.44
rust_wgpu_e2e_ms: 44.87
best_metric: 60.43 GB/s
gagnant_kernel: Triton
gagnant_e2e: Rust CPU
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
  - scan
  - shared-memory
---

# 🔗 EX03 — Réduction Parallèle & Prefix-Sum Exclusif (`Scan` de Blelloch)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-02]] | [[02 - Cartographie & Protocole LAB-02|Cartographie & Protocole]]

---

## 🎯 Description & Cas limites testés

- **Objectif** : Éprouver les primitives fondamentales de synchronisation GPU (**mémoire partagée SRAM, barrières de workgroup, arbre de réduction/distribution multi-blocs en 3 passes**) sur un **Prefix-Sum exclusif** d'entiers `u32` :
  $$\text{out}[i] = \sum_{k=0}^{i-1} \text{in}[k], \qquad \text{total} = \sum_{k=0}^{N-1} \text{in}[k]$$
- **Cas limite intégré** :
  - **Taille non-puissance de 2 (`N = 16 777 213 = 2²⁴ - 3`)** : dernier bloc incomplet exigeant un *padding* neutre à 0 sans corrompre les sommes de blocs.
  - **Hiérarchie multi-niveaux** (`32 768` blocs de `512` éléments → scan récursif des sommes de blocs → propagation des préfixes).
- **Validation BIT-À-BIT EXACTE** : somme totale + hash **FNV-1a 64 bits** sur 4 096 positions échantillonnées (incluant `0`, `1`, frontières de blocs et `N-1`) — **doit être strictement identique** sur toutes les 5 piles !

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Pile | Statut | Kernel GPU (ms) | End-to-End (ms) | Wall total (ms) | GB/s | VRAM (Mo) | RAM hôte (Mo) | Gain Kernel vs CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Rust CPU (baseline)** | ✅ Mesuré | **7.423** | 7.423 | 40.86 | **18.08** | — | 129.0 | 1.0× (réf.) |
| **Python / PyTorch** | ✅ Mesuré | **2.756** | 41.91 | 1 359.2 | **48.70** | 256.0 | 1042.5 | **2.69×** |
| **Python / Triton** | ✅ Mesuré | **2.221** | 42.11 | 1 703.6 | **60.43** | 128.1 | 1093.8 | **3.34×** |
| **Rust / CUDA** | ✅ Mesuré | **2.822** | 31.44 | 343.2 | **47.56** | 128.2 | 385.6 | **2.63×** |
| **Rust / wgpu** | ✅ Mesuré | **2.556** | 44.87 | 273.4 | **52.51** | 128.2 | 643.8 | **2.90×** |

> [!check] Validation & Environnement GPU
> ✅ Validation bit-à-bit exacte (`exact:125829107:eb7f42d6be81ef8d`)  
> GPU : `NVIDIA RTX A1000 6GB Laptop GPU` (`sm_86`, driver `620.85.02`) · CPU : `13th Gen Intel(R) Core(TM) i7-13700H` (5 runs + 2 warmup, le 2026-12-24)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Vainqueur Kernel GPU pur** : **Triton** (`60.43 GB/s`) · **Vainqueur End-to-End (PCIe inclus)** : **Rust CPU**.
- **Rust CPU vs Rust CUDA** : accélération kernel pur de **2.6×** (2.822 ms vs 7.423 ms CPU multi-thread).
- **PyTorch vs Triton** : Triton tourne en **2.221 ms** contre **2.756 ms** pour PyTorch (**1.24×** plus rapide).
- **Rust CUDA vs Rust wgpu (Vulkan/WGSL)** : Rust CUDA en **2.822 ms** contre **2.556 ms** en Vulkan portable (ratio `0.91×`).
- **Poids des transferts PCIe (Rust CUDA)** : `kernel = 2.822 ms` vs `e2e = 31.44 ms` (**91.0 %** du temps E2E passé hors calcul GPU).
- **Coût processus & RAM hôte** : Rust CUDA démarre et termine en **343.2 ms** (`386 Mo` RAM) contre **1 359.2 ms** (`1042 Mo` RAM) pour PyTorch.
<!-- BENCH_ANALYSIS_END -->
