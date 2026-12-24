---
type: exercice-gpu
projet: LAB-02
serie: Série 4 — Angles Morts GPU
exercice_id: EX13
titre: Angle Mort #1 — Kernel Launch Overhead (10 000 Micro-Kernels)
regime: Host Dispatch Latency (kLaunches/s)
statut: complet
parametres: "10 000 micro-kernels × 4 096 f32 (16 KiB) · Latence hôte Python vs Rust / Vulkan"
cpu_ms: 20.8372
torch_kernel_ms: 26.0219
triton_kernel_ms: 73.6899
rust_cuda_kernel_ms: 20.8011
rust_wgpu_kernel_ms: 25.0761
torch_e2e_ms: 26.192
triton_e2e_ms: 73.959
rust_cuda_e2e_ms: 20.828
rust_wgpu_e2e_ms: 25.344
best_metric: 480.74 kLaunches/s
gagnant_kernel: Rust CUDA
gagnant_e2e: Rust CUDA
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
  - launch-overhead
---

# 🚀 EX13 — Angle Mort #1 : *Kernel Launch Overhead* (`10 000` Micro-Kernels)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-02]] | [[02 - Cartographie & Protocole LAB-02|Cartographie & Protocole]]

---

## 🎯 Description & Angle mort testé

- **Pourquoi c'est un angle mort majeur** : sur des gros kernels de plusieurs millisecondes (`EX01`–`EX12`), le surcoût de soumission hôte (Python + dispatcher ATen/Triton) est masqué. Dès qu'un pipeline enchaîne des milliers de petits kernels (simulation fine, contrôle temps réel, graphes dynamiques, décodage LLM couche par couche), **la latence de lancement CPU devient le vrai goulot d'étranglement**.
- **Protocole exact** : **`10 000` lancements séquentiels** d'une seule opération affine non-associative $x_{k+1} = a \cdot x_k + b$ sur un minuscule vecteur de **`4 096` `f32` (`16 KiB`)** résidant en VRAM/L1 :
  - **`PyTorch`** : 10 000 appels `torch.addcmul(b, x, a, out=y)` (1 seul kernel CUDA par itération, zéro allocation) + sonde `EXTRA` **CUDA Graph**.
  - **`Triton`** : 10 000 appels du kernel JIT `micro_step[grid](...)` (mesurant le coût réel du wrapper Python Triton).
  - **`Rust / CUDA`** : 10 000 appels directs `cuLaunchKernel` via `cudarc` dans une boucle native sans surcoût d'interpréteur.
  - **`Rust / wgpu`** : enregistrement des 10 000 dispatches dans un *Command Buffer* Vulkan natif soumis d'un bloc.
  - **`Rust CPU`** : référence L1 cache sans aucune taxe de dispatch GPU.
- **Métrique principale** : **`kLaunches/s`** (milliers de lancements effectifs par seconde) + **`EXTRA|us_per_launch`** (latence moyenne en microsecondes par kernel).
- **Validation** : norme $L_2$, somme et 3 points clés validés à erreur relative `< 5e-4` contre `Rust CPU`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Pile | Statut | Kernel GPU (ms) | End-to-End (ms) | Wall total (ms) | kLaunches/s | VRAM (Mo) | RAM hôte (Mo) | Gain Kernel vs CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Rust CPU (baseline)** | ✅ Mesuré | **20.84** | 20.84 | 22.61 | **479.91** | — | 2.0 | 1.0× (réf.) |
| **Python / PyTorch** | ✅ Mesuré | **26.02** | 26.19 | 1 266.9 | **384.29** | 0.1 | 907.8 | **0.80×** |
| **Python / Triton** | ✅ Mesuré | **73.69** | 73.96 | 1 644.8 | **135.70** | 0.1 | 957.3 | **0.28×** |
| **Rust / CUDA** | ✅ Mesuré | **20.80** | 20.83 | 291.6 | **480.74** | 0.1 | 257.8 | **1.00×** |
| **Rust / wgpu** | ✅ Mesuré | **25.08** | 25.34 | 193.6 | **398.79** | 0.1 | 281.0 | **0.83×** |

| Pile | us_per_launch |
|---|---:|
| **Rust CPU** | 2.084 |
| **PyTorch** | 2.602 |
| **Triton** | 7.369 |
| **Rust CUDA** | 2.080 |
| **Rust wgpu** | 2.508 |

> [!check] Validation & Environnement GPU
> ✅ Validation flottante stricte (`max_rel_err = 4.52e-05`)  
> GPU : `NVIDIA RTX A1000 6GB Laptop GPU` (`sm_86`, driver `620.85.02`) · CPU : `13th Gen Intel(R) Core(TM) i7-13700H` (5 runs + 2 warmup, le 2026-12-24)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Vainqueur Kernel GPU pur** : **Rust CUDA** (`480.74 kLaunches/s`) · **Vainqueur End-to-End (PCIe inclus)** : **Rust CUDA**.
- **Rust CPU vs Rust CUDA** : accélération kernel pur de **1.0×** (20.80 ms vs 20.84 ms CPU multi-thread).
- **PyTorch vs Triton** : PyTorch tourne en **26.02 ms** contre **73.69 ms** pour Triton (**2.83×** plus rapide).
- **Rust CUDA vs Rust wgpu (Vulkan/WGSL)** : Rust CUDA en **20.80 ms** contre **25.08 ms** en Vulkan portable (ratio `1.21×`).
- **Poids des transferts PCIe (Rust CUDA)** : `kernel = 20.80 ms` vs `e2e = 20.83 ms` (**0.1 %** du temps E2E passé hors calcul GPU).
- **Coût processus & RAM hôte** : Rust CUDA démarre et termine en **291.6 ms** (`258 Mo` RAM) contre **1 266.9 ms** (`908 Mo` RAM) pour PyTorch.
<!-- BENCH_ANALYSIS_END -->
