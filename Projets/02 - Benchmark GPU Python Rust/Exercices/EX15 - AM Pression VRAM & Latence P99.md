---
type: exercice-gpu
projet: LAB-02
serie: Série 4 — Angles Morts GPU
exercice_id: EX15
titre: Angle Mort #3 — Pression VRAM (6 GiB), Fragmentation & Latence P99
regime: VRAM Allocator & P99 (ops/s)
statut: complet
parametres: "2.0 GiB résident + 120 cycles alloc/compute/free variables (4→64 MiB, pic ~3.1 GiB) · P50/P99/Max"
cpu_ms: 618.6971
torch_kernel_ms: 765.8934
triton_kernel_ms: 58.9973
rust_cuda_kernel_ms: 109.3968
rust_wgpu_kernel_ms: 168.2876
torch_e2e_ms: 766.255
triton_e2e_ms: 59.226
rust_cuda_e2e_ms: 109.458
rust_wgpu_e2e_ms: 168.482
best_metric: 2033.99 ops/s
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
  - vram
  - p99
---

# 💾 EX15 — Angle Mort #3 : Pression VRAM (`6 GiB`), Fragmentation & Latence `P99`

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-02]] | [[02 - Cartographie & Protocole LAB-02|Cartographie & Protocole]]

---

## 🎯 Description & Angle mort testé

- **Pourquoi c'est un angle mort majeur** : sur un GPU limité à **`6 GiB` de VRAM** (`RTX A1000`), la médiane seule masque les pics de latence **`P99` / `Max`** provoqués par la fragmentation de l'allocateur GPU lors d'allocations/libérations dynamiques de tailles hétérogènes (KV-cache LLM variable, batchs dynamiques) au-dessus d'un modèle résident.
- **Protocole exact** :
  1. Allocation d'un bloc résident de **`2 048 MiB` (`2,0 GiB`)** en VRAM (modèle chargé en mémoire).
  2. Maintien d'un anneau glissant de **`12` tampons actifs** de tailles hétérogènes cycliques (`4, 16, 48, 8, 64, 12, 32, 24 MiB` → **`~2,9–3,3 GiB` de VRAM pic**).
  3. **`120` cycles** de `libération du plus ancien → allocation nouvelle taille → kernel de remplissage/calcul touchant toute la mémoire → synchronisation` avec mesure individuelle de chaque cycle pour extraire **`P50`**, **`P99`** et **`Max` (ms)**.
- **Allocateurs confrontés** : `CUDACachingAllocator` (`PyTorch` / `Triton`), pool asynchrone `cuMemAllocAsync` (`Rust/CUDA`), allocateur Vulkan (`Rust/wgpu`) et allocateur système DDR5 (`Rust CPU`).
- **Validation** : empreinte flottante du dernier tampon calculé validée contre `Rust CPU` (`rel_err < 5e-4`).

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Pile | Statut | Kernel GPU (ms) | End-to-End (ms) | Wall total (ms) | ops/s | VRAM (Mo) | RAM hôte (Mo) | Gain Kernel vs CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Rust CPU (baseline)** | ✅ Mesuré | **618.7** | 618.7 | 654.6 | **193.96** | — | 793.2 | 1.0× (réf.) |
| **Python / PyTorch** | ✅ Mesuré | **765.9** | 766.3 | 2 043.2 | **156.68** | 3192.0 | 1026.7 | **0.81×** |
| **Python / Triton** | ✅ Mesuré | **59.00** | 59.23 | 1 652.5 | **2033.99** | 2768.0 | 969.2 | **10.5×** |
| **Rust / CUDA** | ✅ Mesuré | **109.4** | 109.5 | 420.3 | **1096.92** | 2768.0 | 257.7 | **5.66×** |
| **Rust / wgpu** | ✅ Mesuré | **168.3** | 168.5 | 380.1 | **713.06** | 2768.0 | 261.2 | **3.68×** |

| Pile | p50_ms | p99_ms | max_ms |
|---|---:|---:|---:|
| **Rust CPU** | 4.352 | 9.609 | 9.953 |
| **PyTorch** | 5.743 | 15.357 | 22.147 |
| **Triton** | 0.405 | 1.197 | 1.227 |
| **Rust CUDA** | 0.622 | 2.717 | 3.458 |
| **Rust wgpu** | 0.899 | 5.267 | 5.537 |

> [!check] Validation & Environnement GPU
> ✅ Validation flottante stricte (`max_rel_err = 0.00e+00`)  
> GPU : `NVIDIA RTX A1000 6GB Laptop GPU` (`sm_86`, driver `620.85.02`) · CPU : `13th Gen Intel(R) Core(TM) i7-13700H` (5 runs + 2 warmup, le 2026-12-24)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Vainqueur Kernel GPU pur** : **Triton** (`2033.99 ops/s`) · **Vainqueur End-to-End (PCIe inclus)** : **Triton**.
- **Rust CPU vs Rust CUDA** : accélération kernel pur de **5.7×** (109.4 ms vs 618.7 ms CPU multi-thread).
- **PyTorch vs Triton** : Triton tourne en **59.00 ms** contre **765.9 ms** pour PyTorch (**12.98×** plus rapide).
- **Rust CUDA vs Rust wgpu (Vulkan/WGSL)** : Rust CUDA en **109.4 ms** contre **168.3 ms** en Vulkan portable (ratio `1.54×`).
- **Poids des transferts PCIe (Rust CUDA)** : `kernel = 109.4 ms` vs `e2e = 109.5 ms` (**0.1 %** du temps E2E passé hors calcul GPU).
- **Coût processus & RAM hôte** : Rust CUDA démarre et termine en **420.3 ms** (`258 Mo` RAM) contre **2 043.2 ms** (`1027 Mo` RAM) pour PyTorch.
<!-- BENCH_ANALYSIS_END -->
