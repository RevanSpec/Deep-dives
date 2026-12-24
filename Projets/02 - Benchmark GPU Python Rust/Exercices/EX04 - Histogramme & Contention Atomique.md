---
type: exercice-gpu
projet: LAB-02
serie: Série 1 — Fondamentaux & Roofline
exercice_id: EX04
titre: Histogramme 256 Bins & Contention Atomique Hotspot
regime: Atomic-Contention Bound (GB/s)
statut: complet
parametres: "2 × 32 MiB u8 (Uniforme + Hotspot 90% sur 4 bins) · bit-exact"
cpu_ms: 6.5195
torch_kernel_ms: 13.6717
triton_kernel_ms: 0.6636
rust_cuda_kernel_ms: 0.5366
rust_wgpu_kernel_ms: 0.5427
torch_e2e_ms: 21.694
triton_e2e_ms: 9.045
rust_cuda_e2e_ms: 7.344
rust_wgpu_e2e_ms: 15.181
best_metric: 125.07 GB/s
gagnant_kernel: Rust CUDA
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
  - atomics
  - contention
---

# 🎯 EX04 — Histogramme 256 Bins & Contention Atomique *Hotspot*

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-02]] | [[02 - Cartographie & Protocole LAB-02|Cartographie & Protocole]]

---

## 🎯 Description & Cas limites testés

- **Objectif** : Stress-tester les **opérations atomiques GPU (`atomicAdd`)** et la technique de **privatisation en *shared memory*** (histogramme local 256 bins par bloc suivi d'une fusion globale) sous deux régimes extrêmes exécutés consécutivement :
  1. **Phase A — Distribution uniforme** (`33 554 432` octets = `32 MiB`, valeurs `0..255` pseudo-aléatoires).
  2. **Phase B — Torture *Hotspot* pathologique** (`33 554 432` octets = `32 MiB`, dont **90 % tombent sur seulement 4 bins `{0, 1, 2, 3}`** !).
- **Pourquoi c'est un cas limite redoutable** : un `atomicAdd` naïf en VRAM s'effondre sous la sérialisation matérielle des 4 adresses chaudes ; la privatisation SRAM (en `Rust/CUDA` et `Rust/wgpu`) et `torch.bincount` / `Triton` sont testés directement face à cette asymétrie.
- **Validation BIT-À-BIT EXACTE** : les `512` compteurs exacts (`256` Phase A + `256` Phase B) hachés en **FNV-1a 64 bits** — **doit être strictement identique** sur toutes les 5 piles !

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Pile | Statut | Kernel GPU (ms) | End-to-End (ms) | Wall total (ms) | GB/s | VRAM (Mo) | RAM hôte (Mo) | Gain Kernel vs CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Rust CPU (baseline)** | ✅ Mesuré | **6.519** | 6.520 | 45.74 | **10.29** | — | 65.7 | 1.0× (réf.) |
| **Python / PyTorch** | ✅ Mesuré | **13.67** | 21.69 | 1 584.9 | **4.91** | 64.0 | 1247.0 | **0.48×** |
| **Python / Triton** | ✅ Mesuré | **0.664** | 9.045 | 1 941.8 | **101.14** | 64.0 | 1319.3 | **9.82×** |
| **Rust / CUDA** | ✅ Mesuré | **0.537** | 7.344 | 337.3 | **125.07** | 64.0 | 321.8 | **12.1×** |
| **Rust / wgpu** | ✅ Mesuré | **0.543** | 15.18 | 222.9 | **123.67** | 64.0 | 324.1 | **12.0×** |

| Pile | uniform_ms | hotspot_ms |
|---|---:|---:|
| **Rust CPU** | 4.119 | 2.463 |
| **PyTorch** | 2.128 | 11.543 |
| **Triton** | 0.360 | 0.287 |
| **Rust CUDA** | 0.269 | 0.267 |
| **Rust wgpu** | 0.274 | 0.268 |

> [!check] Validation & Environnement GPU
> ✅ Validation bit-à-bit exacte (`exact:33554432:33554432:6717442:56897dbc1d736b45`)  
> GPU : `NVIDIA RTX A1000 6GB Laptop GPU` (`sm_86`, driver `620.85.02`) · CPU : `13th Gen Intel(R) Core(TM) i7-13700H` (5 runs + 2 warmup, le 2026-12-24)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Vainqueur Kernel GPU pur** : **Rust CUDA** (`125.07 GB/s`) · **Vainqueur End-to-End (PCIe inclus)** : **Rust CPU**.
- **Rust CPU vs Rust CUDA** : accélération kernel pur de **12.1×** (0.537 ms vs 6.519 ms CPU multi-thread).
- **PyTorch vs Triton** : Triton tourne en **0.664 ms** contre **13.67 ms** pour PyTorch (**20.60×** plus rapide).
- **Rust CUDA vs Rust wgpu (Vulkan/WGSL)** : Rust CUDA en **0.537 ms** contre **0.543 ms** en Vulkan portable (ratio `1.01×`).
- **Poids des transferts PCIe (Rust CUDA)** : `kernel = 0.537 ms` vs `e2e = 7.344 ms` (**92.7 %** du temps E2E passé hors calcul GPU).
- **Coût processus & RAM hôte** : Rust CUDA démarre et termine en **337.3 ms** (`322 Mo` RAM) contre **1 584.9 ms** (`1247 Mo` RAM) pour PyTorch.
<!-- BENCH_ANALYSIS_END -->
