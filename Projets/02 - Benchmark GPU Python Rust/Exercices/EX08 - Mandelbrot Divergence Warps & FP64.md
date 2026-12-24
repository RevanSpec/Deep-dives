---
type: exercice-gpu
projet: LAB-02
serie: Série 2 — Calcul Scientifique & Irrégulier
exercice_id: EX08
titre: Mandelbrot Profond 2048² (Divergence Warps) & Torture FP64 (Ampere 1:64)
regime: Warp-Divergence & FP64 (GIters/s)
statut: complet
parametres: "2048 × 2048 · 1024 iters (Seahorse Valley) + sonde FP64 512² (Ampere 1:64)"
cpu_ms: 375.2919
torch_kernel_ms: 4390.5679
triton_kernel_ms: 10.4118
rust_cuda_kernel_ms: 8.2964
rust_wgpu_kernel_ms: 14.5859
torch_e2e_ms: 4401.096
triton_e2e_ms: 18.421
rust_cuda_e2e_ms: 13.79
rust_wgpu_e2e_ms: 21.209
best_metric: 219.82 GIters/s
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
  - mandelbrot
  - divergence
  - fp64
---

# 🌀 EX08 — Mandelbrot Profond `2048²` (Divergence de Warps) & Torture `FP64`

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-02]] | [[02 - Cartographie & Protocole LAB-02|Cartographie & Protocole]]

---

## 🎯 Description & Cas limites testés

- **Objectif** : Combiner deux limites matérielles majeures des architectures GPU modernes :
  1. **Score principal (`FP32`, `2048 × 2048`, `MAX_ITER = 1024`)** : zoom profond sur la frontière chaotique de *Seahorse Valley* (`[-0.748, -0.742] × [0.098, 0.104]`). Des pixels adjacents au sein du même warp s'échappent en `10` itérations tandis que leurs voisins bloquent jusqu'à `1024`, exposant la **divergence de warps SIMT** et l'impossibilité pour `PyTorch eager` d'effectuer un *early-exit* par pixel sans surcoût massif.
  2. **Sonde `EXTRA` Torture `FP64` (`512 × 512`, `MAX_ITER = 1024`)** : sur NVIDIA Ampere grand public/workstation (`GA107` / `RTX A1000`), le débit matériel `FP64` est bridé à **`1:64` du débit `FP32`** (contre `1:2` sur CPU `i7-13700H`), et `WGSL` (`Rust/wgpu`) ne dispose pas de `f64` natif dans la spécification WebGPU standard !
- **Métrique principale** : **`GIters/s`** (milliards d'itérations Mandelbrot utiles par seconde).
- **Validation** : somme totale des itérations, nombre de pixels dans l'ensemble (`iter == 1024`) et compteurs sur 3 quadrants validés à erreur relative `< 1e-3` contre `Rust CPU` (tolérant les rarissimes flips chaotiques ±1 itération dus à la contraction FMA sur la frontière fractale ; `TRITON_DEFAULT_FP_FUSION=0` et `PyTorch` reproduisent `Rust CPU` bit-à-bit).

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Pile | Statut | Kernel GPU (ms) | End-to-End (ms) | Wall total (ms) | GIters/s | VRAM (Mo) | RAM hôte (Mo) | Gain Kernel vs CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Rust CPU (baseline)** | ✅ Mesuré | **375.3** | 375.3 | 408.1 | **4.86** | — | 17.8 | 1.0× (réf.) |
| **Python / PyTorch** | ✅ Mesuré | **4 390.6** | 4 401.1 | 6 394.9 | **0.41** | 180.1 | 993.3 | **0.09×** |
| **Python / Triton** | ✅ Mesuré | **10.41** | 18.42 | 1 671.7 | **175.15** | 17.0 | 959.2 | **36.0×** |
| **Rust / CUDA** | ✅ Mesuré | **8.296** | 13.79 | 320.8 | **219.82** | 16.0 | 274.0 | **45.2×** |
| **Rust / wgpu** | ✅ Mesuré | **14.59** | 21.21 | 194.0 | **125.04** | 16.0 | 275.7 | **25.7×** |

| Pile | fp64_512_ms | fp64_vs_fp32_slowdown |
|---|---:|---:|
| **Rust CPU** | 24.800 | 1.150 |
| **PyTorch** | 524.265 | 1.910 |
| **Triton** | 33.623 | 51.650 |
| **Rust CUDA** | 28.424 | 54.840 |

> [!check] Validation & Environnement GPU
> ✅ Validation flottante stricte (`max_rel_err = 7.05e-04`)  
> GPU : `NVIDIA RTX A1000 6GB Laptop GPU` (`sm_86`, driver `620.85.02`) · CPU : `13th Gen Intel(R) Core(TM) i7-13700H` (5 runs + 2 warmup, le 2026-12-24)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Vainqueur Kernel GPU pur** : **Rust CUDA** (`219.82 GIters/s`) · **Vainqueur End-to-End (PCIe inclus)** : **Rust CUDA**.
- **Rust CPU vs Rust CUDA** : accélération kernel pur de **45.2×** (8.296 ms vs 375.3 ms CPU multi-thread).
- **PyTorch vs Triton** : Triton tourne en **10.41 ms** contre **4 390.6 ms** pour PyTorch (**421.69×** plus rapide).
- **Rust CUDA vs Rust wgpu (Vulkan/WGSL)** : Rust CUDA en **8.296 ms** contre **14.59 ms** en Vulkan portable (ratio `1.76×`).
- **Poids des transferts PCIe (Rust CUDA)** : `kernel = 8.296 ms` vs `e2e = 13.79 ms` (**39.8 %** du temps E2E passé hors calcul GPU).
- **Coût processus & RAM hôte** : Rust CUDA démarre et termine en **320.8 ms** (`274 Mo` RAM) contre **6 394.9 ms** (`993 Mo` RAM) pour PyTorch.
<!-- BENCH_ANALYSIS_END -->
