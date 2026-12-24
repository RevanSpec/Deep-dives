---
type: exercice-gpu
projet: LAB-02
serie: Série 2 — Calcul Scientifique & Irrégulier
exercice_id: EX05
titre: Simulation N-Corps 3D Gravitationnelle (Tuilage SRAM)
regime: Compute & SRAM-Tiling (TFLOP/s)
statut: complet
parametres: "N = 16 387 (2^14 + 3) corps · 268.5M paires · ε² = 1e-5 · ratio masses 10^5:1"
cpu_ms: 70.9027
torch_kernel_ms: 328.4247
triton_kernel_ms: 10.3914
rust_cuda_kernel_ms: 2.3153
rust_wgpu_kernel_ms: 3.1264
torch_e2e_ms: 328.895
triton_e2e_ms: 10.74
rust_cuda_e2e_ms: 2.408
rust_wgpu_e2e_ms: 3.632
best_metric: 2.32 TFLOP/s
gagnant_kernel: Rust CUDA
gagnant_e2e: Rust CUDA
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
  - nbody
  - sram-tiling
---

# 🌌 EX05 — Simulation N-Corps 3D Gravitationnelle (Tuilage SRAM)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-02]] | [[02 - Cartographie & Protocole LAB-02|Cartographie & Protocole]]

---

## 🎯 Description & Cas limites testés

- **Objectif** : Évaluer l'efficacité du **tuilage en mémoire partagée (*shared memory* / SRAM)** et des unités spéciales (`rsqrtf` / `inverseSqrt`) sur le calcul de toutes les paires gravitationnelles $O(N^2)$ pour **`N = 16 387` corps** (`268,53 M` d'interactions = **`5,371 GFLOPs`** à 20 FLOPs/paire) :
  $$\vec{a}_i = \sum_{j=0}^{N-1} \frac{m_j (\vec{p}_j - \vec{p}_i)}{\left(\|\vec{p}_j - \vec{p}_i\|^2 + \varepsilon^2\right)^{3/2}}, \qquad \varepsilon^2 = 10^{-5}$$
- **Cas limites intégrés** :
  - **Taille impaire non-alignée (`N = 16 387 = 2¹⁴ + 3`)** : dernière tuile SRAM partielle avec *padding* de masse nulle sans branchement divergent.
  - **Pression VRAM 6 GiB sur `PyTorch`** : une matrice $N \times N$ matérialisée dépasserait les 6 GiB (`16 387² × 4 × 4 ≈ 4,3 GiB`), forçant `PyTorch` à découper en blocs VRAM (`chunk = 512`) là où `Triton`, `Rust/CUDA` et `Rust/wgpu` chargent les tuiles directement en **SRAM sur puce**.
  - **Singularités & ratio de masses** : 4 attracteurs supermassifs (`m = 10 000`) face à des corps légers (`m ∈ [0.1, 1.0]`, ratio $10^5:1$) et un amas serré à distance $10^{-3}$ autour du corps `4` éprouvant le *softening* $\varepsilon^2 = 10^{-5}$.
- **Validation** : normes $L_2$ de $(a_x, a_y, a_z)$ + corps clés (`0` supermassif, `4` quasi-collision, `N-1` *tail*) validés à erreur relative `< 5e-4` contre `Rust CPU`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Pile | Statut | Kernel GPU (ms) | End-to-End (ms) | Wall total (ms) | TFLOP/s | VRAM (Mo) | RAM hôte (Mo) | Gain Kernel vs CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Rust CPU (baseline)** | ✅ Mesuré | **70.90** | 70.90 | 73.02 | **0.08** | — | 2.5 | 1.0× (réf.) |
| **Python / PyTorch** | ✅ Mesuré | **328.4** | 328.9 | 1 917.6 | **0.02** | 288.7 | 958.8 | **0.22×** |
| **Python / Triton** | ✅ Mesuré | **10.39** | 10.74 | 1 640.8 | **0.52** | 0.4 | 957.1 | **6.82×** |
| **Rust / CUDA** | ✅ Mesuré | **2.315** | 2.408 | 280.4 | **2.32** | 0.4 | 257.8 | **30.6×** |
| **Rust / wgpu** | ✅ Mesuré | **3.126** | 3.632 | 172.8 | **1.72** | 0.5 | 260.7 | **22.7×** |

> [!check] Validation & Environnement GPU
> ✅ Validation flottante stricte (`max_rel_err = 7.42e-06`)  
> GPU : `NVIDIA RTX A1000 6GB Laptop GPU` (`sm_86`, driver `620.85.02`) · CPU : `13th Gen Intel(R) Core(TM) i7-13700H` (5 runs + 2 warmup, le 2026-12-24)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Vainqueur Kernel GPU pur** : **Rust CUDA** (`2.32 TFLOP/s`) · **Vainqueur End-to-End (PCIe inclus)** : **Rust CUDA**.
- **Rust CPU vs Rust CUDA** : accélération kernel pur de **30.6×** (2.315 ms vs 70.90 ms CPU multi-thread).
- **PyTorch vs Triton** : Triton tourne en **10.39 ms** contre **328.4 ms** pour PyTorch (**31.61×** plus rapide).
- **Rust CUDA vs Rust wgpu (Vulkan/WGSL)** : Rust CUDA en **2.315 ms** contre **3.126 ms** en Vulkan portable (ratio `1.35×`).
- **Poids des transferts PCIe (Rust CUDA)** : `kernel = 2.315 ms` vs `e2e = 2.408 ms` (**3.8 %** du temps E2E passé hors calcul GPU).
- **Coût processus & RAM hôte** : Rust CUDA démarre et termine en **280.4 ms** (`258 Mo` RAM) contre **1 917.6 ms** (`959 Mo` RAM) pour PyTorch.
<!-- BENCH_ANALYSIS_END -->
