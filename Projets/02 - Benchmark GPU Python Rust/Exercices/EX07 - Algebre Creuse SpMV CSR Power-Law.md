---
type: exercice-gpu
projet: LAB-02
serie: Série 2 — Calcul Scientifique & Irrégulier
exercice_id: EX07
titre: Algèbre Creuse SpMV CSR sur Graphe Power-Law (Déséquilibre de Charge)
regime: Irregular Sparse (GB/s)
statut: complet
parametres: "262 144 lignes · 5.75M NNZ · Hubs 16 384 vs 16 NNZ (1024×) · 20 iters"
cpu_ms: 31.5391
torch_kernel_ms: 11.762
triton_kernel_ms: 11.1955
rust_cuda_kernel_ms: 13.0451
rust_wgpu_kernel_ms: 15.4614
torch_e2e_ms: 18.05
triton_e2e_ms: 17.394
rust_cuda_e2e_ms: 19.014
rust_wgpu_e2e_ms: 25.478
best_metric: 89.21 GB/s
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
  - spmv
  - csr
  - load-imbalance
---

# 🕸️ EX07 — Algèbre Creuse `SpMV` CSR sur Graphe *Power-Law*

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-02]] | [[02 - Cartographie & Protocole LAB-02|Cartographie & Protocole]]

---

## 🎯 Description & Cas limites testés

- **Objectif** : Éprouver le calcul irrégulier GPU via **20 itérations de produit Matrice Creuse × Vecteur (`SpMV` CSR)** de type PageRank amorti ($x^{(t+1)} = A x^{(t)} + b$) sur un graphe synthétique en **loi de puissance (*Power-Law*)** de **`262 144` sommets** et **`5 749 760` entrées non nulles** (`~983 Mo` de trafic CSR sur 20 itérations) :
  - **64 nœuds *Hubs*** : `16 384` voisins chacun (`1,05 M` NNZ)
  - **1 024 nœuds moyens** : `512` voisins chacun (`524 K` NNZ)
  - **261 056 nœuds creux** : `16` voisins chacun (`4,18 M` NNZ)
- **Cas limite intégré (Facteur de déséquilibre `1024×`)** :
  - Un kernel naïf *1-thread-par-ligne* paralyse 31 lanes d'un warp pendant 16 384 accès mémoire dès qu'un thread tombe sur un *hub*.
  - Confrontation directe entre **`cuSPARSE` (`PyTorch CSR`)**, **CSR-Adaptatif à 2 niveaux** (`Rust/CUDA`, `Rust/wgpu`, `Triton` — 1 bloc complet par ligne lourde, 1 thread par ligne légère) et **sonde `EXTRA` naïf vs adaptatif** mesurant le facteur d'effondrement réel sans équilibrage !
- **Validation** : somme, norme $L_2$ et 4 sommets représentatifs (`0` hub, `4096` hub, `12345` creux, `M-1` bord) validés à erreur relative `< 1e-4` contre `Rust CPU`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Pile | Statut | Kernel GPU (ms) | End-to-End (ms) | Wall total (ms) | GB/s | VRAM (Mo) | RAM hôte (Mo) | Gain Kernel vs CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Rust CPU (baseline)** | ✅ Mesuré | **31.54** | 31.54 | 50.95 | **31.67** | — | 48.8 | 1.0× (réf.) |
| **Python / PyTorch** | ✅ Mesuré | **11.76** | 18.05 | 1 326.2 | **84.92** | 49.0 | 1006.9 | **2.68×** |
| **Python / Triton** | ✅ Mesuré | **11.20** | 17.39 | 1 662.7 | **89.21** | 49.0 | 1076.2 | **2.82×** |
| **Rust / CUDA** | ✅ Mesuré | **13.05** | 19.01 | 361.9 | **76.56** | 48.6 | 304.6 | **2.42×** |
| **Rust / wgpu** | ✅ Mesuré | **15.46** | 25.48 | 341.8 | **64.60** | 48.6 | 320.4 | **2.04×** |

| Pile | naive_20_ms | adaptive_20_ms | speedup_x |
|---|---:|---:|---:|
| **Rust CUDA** | 45.303 | 13.045 | 3.480 |
| **Rust wgpu** | 140.592 | 15.461 | 9.140 |

> [!check] Validation & Environnement GPU
> ✅ Validation flottante stricte (`max_rel_err = 0.00e+00`)  
> GPU : `NVIDIA RTX A1000 6GB Laptop GPU` (`sm_86`, driver `620.85.02`) · CPU : `13th Gen Intel(R) Core(TM) i7-13700H` (5 runs + 2 warmup, le 2026-12-24)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Vainqueur Kernel GPU pur** : **Triton** (`89.21 GB/s`) · **Vainqueur End-to-End (PCIe inclus)** : **Triton**.
- **Rust CPU vs Rust CUDA** : accélération kernel pur de **2.4×** (13.05 ms vs 31.54 ms CPU multi-thread).
- **PyTorch vs Triton** : Triton tourne en **11.20 ms** contre **11.76 ms** pour PyTorch (**1.05×** plus rapide).
- **Rust CUDA vs Rust wgpu (Vulkan/WGSL)** : Rust CUDA en **13.05 ms** contre **15.46 ms** en Vulkan portable (ratio `1.19×`).
- **Poids des transferts PCIe (Rust CUDA)** : `kernel = 13.05 ms` vs `e2e = 19.01 ms` (**31.4 %** du temps E2E passé hors calcul GPU).
- **Coût processus & RAM hôte** : Rust CUDA démarre et termine en **361.9 ms** (`305 Mo` RAM) contre **1 326.2 ms** (`1007 Mo` RAM) pour PyTorch.
<!-- BENCH_ANALYSIS_END -->
