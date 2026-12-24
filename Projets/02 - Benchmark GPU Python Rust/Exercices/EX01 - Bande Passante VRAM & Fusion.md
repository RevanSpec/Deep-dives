---
type: exercice-gpu
projet: LAB-02
serie: Série 1 — Fondamentaux & Roofline
exercice_id: EX01
titre: Streaming, Bande Passante VRAM & Fusion de Kernels
regime: Memory-Bound (GB/s)
statut: complet
parametres: "N = 16 777 217 (2^24 + 1) f32 · 5 ops fusionnées"
cpu_ms: 10.4614
torch_kernel_ms: 14.0759
triton_kernel_ms: 2.231
rust_cuda_kernel_ms: 2.1156
rust_wgpu_kernel_ms: 2.1122
torch_e2e_ms: 58.824
triton_e2e_ms: 44.615
rust_cuda_e2e_ms: 43.817
rust_wgpu_e2e_ms: 74.515
best_metric: 127.09 GB/s
gagnant_kernel: Rust wgpu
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
  - bandwidth
  - fusion
---

# 🌊 EX01 — Streaming, Bande Passante VRAM & Fusion de Kernels

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-02]] | [[02 - Cartographie & Protocole LAB-02|Cartographie & Protocole]]

---

## 🎯 Description & Cas limites testés

- **Objectif** : Mesurer la **bande passante VRAM effective (`GB/s`)** de la `NVIDIA RTX A1000 6GB` et quantifier le gain réel de la **fusion de kernels en 1 passe mémoire** (`Triton`, `Rust/CUDA`, `Rust/wgpu`, `PyTorch compiled`) face aux appels multi-passes (`PyTorch eager`) et à la bande passante DDR5 CPU (`Rust CPU` multi-thread).
- **Formule exacte (5 opérations par élément `f32`)** :
  $$z_i = 1.75\,a_i - 0.65\,b_i + c_i, \qquad s_i = \frac{z_i}{1 + e^{-z_i}}, \qquad y_i = s_i^2 + 0.125\,z_i$$
- **Trafic VRAM minimal (1 passe fusionnée)** : `3` lectures + `1` écriture = `16 octets/élément` × `16 777 217` = **`268,44 Mo`**.
- **Cas limites intégrés** :
  - **Taille impaire hors puissance de 2 (`2²⁴ + 1`)** : vérifie l'absence de débordement GPU sur le dernier bloc/warp (*tail effect*).
  - **Excursion dynamique large (`[-18, +18]`, `0.0`, `-0.0`)** : éprouve `expf(-z)` sur les unités SFU sans overflow ni `NaN`.
- **Validation** : somme + norme L2 + valeurs exactes aux indices `[0, 1, N//2, N-2, N-1]` validées à erreur relative `< 1e-4` contre `Rust CPU`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Pile | Statut | Kernel GPU (ms) | End-to-End (ms) | Wall total (ms) | GB/s | VRAM (Mo) | RAM hôte (Mo) | Gain Kernel vs CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Rust CPU (baseline)** | ✅ Mesuré | **10.46** | 10.46 | 96.22 | **25.66** | — | 257.1 | 1.0× (réf.) |
| **Python / PyTorch** | ✅ Mesuré | **14.08** | 58.82 | 1 731.7 | **19.07** | 576.0 | 1233.7 | **0.74×** |
| **Python / Triton** | ✅ Mesuré | **2.231** | 44.62 | 2 092.2 | **120.32** | 256.0 | 1221.3 | **4.69×** |
| **Rust / CUDA** | ✅ Mesuré | **2.116** | 43.82 | 433.3 | **126.89** | 256.0 | 513.6 | **4.94×** |
| **Rust / wgpu** | ✅ Mesuré | **2.112** | 74.52 | 379.2 | **127.09** | 256.0 | 644.4 | **4.95×** |

> [!check] Validation & Environnement GPU
> ✅ Validation flottante stricte (`max_rel_err = 1.03e-08`)  
> GPU : `NVIDIA RTX A1000 6GB Laptop GPU` (`sm_86`, driver `620.85.02`) · CPU : `13th Gen Intel(R) Core(TM) i7-13700H` (5 runs + 2 warmup, le 2026-12-24)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Vainqueur Kernel GPU pur** : **Rust wgpu** (`127.09 GB/s`) · **Vainqueur End-to-End (PCIe inclus)** : **Rust CPU**.
- **Rust CPU vs Rust CUDA** : accélération kernel pur de **4.9×** (2.116 ms vs 10.46 ms CPU multi-thread).
- **PyTorch vs Triton** : Triton tourne en **2.231 ms** contre **14.08 ms** pour PyTorch (**6.31×** plus rapide).
- **Rust CUDA vs Rust wgpu (Vulkan/WGSL)** : Rust CUDA en **2.116 ms** contre **2.112 ms** en Vulkan portable (ratio `1.00×`).
- **Poids des transferts PCIe (Rust CUDA)** : `kernel = 2.116 ms` vs `e2e = 43.82 ms` (**95.2 %** du temps E2E passé hors calcul GPU).
- **Coût processus & RAM hôte** : Rust CUDA démarre et termine en **433.3 ms** (`514 Mo` RAM) contre **1 731.7 ms** (`1234 Mo` RAM) pour PyTorch.
<!-- BENCH_ANALYSIS_END -->
