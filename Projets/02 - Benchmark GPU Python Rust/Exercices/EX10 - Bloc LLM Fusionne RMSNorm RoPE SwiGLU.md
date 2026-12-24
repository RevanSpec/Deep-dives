---
type: exercice-gpu
projet: LAB-02
serie: Série 3 — Deep Learning & LLM
exercice_id: EX10
titre: Bloc LLM Fusionné (RMSNorm + RoPE + SwiGLU)
regime: Memory-Bound Fused (GB/s)
statut: complet
parametres: "8192 tokens (4×2048) × hidden 4096 (Llama-3 8B) · 1 passe SRAM vs eager"
cpu_ms: 18.9908
torch_kernel_ms: 28.642
triton_kernel_ms: 4.6422
rust_cuda_kernel_ms: 4.2342
rust_wgpu_kernel_ms: 4.3185
torch_e2e_ms: 102.145
triton_e2e_ms: 78.171
rust_cuda_e2e_ms: 77.847
rust_wgpu_e2e_ms: 113.432
best_metric: 103.02 GB/s
gagnant_kernel: Rust CUDA
gagnant_e2e: Rust CPU
validation_ok: true
environnement: NVIDIA RTX A1000 6GB Laptop GPU / Linux 7.3.10-200.fc44.x86_64 (x86_64)
date_mesure: 2026-12-24
tags:
  - exo/s3-ml
  - lab
  - lab02
  - benchmark
  - gpu
  - exercice
  - llm
  - rmsnorm
  - rope
  - swiglu
---

# 🧠 EX10 — Bloc LLM Fusionné (`RMSNorm + RoPE + SwiGLU`)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-02]] | [[02 - Cartographie & Protocole LAB-02|Cartographie & Protocole]]

---

## 🎯 Description & Cas limites testés

- **Objectif** : Mesurer l'impact de la **fusion de kernels LLM** sur les couches *memory-bound* d'un Transformer moderne de taille **Llama-3 8B** (`M = 8 192` tokens = batch `4 × 2048`, `D = 4 096`, `436,2 Mo` de trafic VRAM minimal utile) en enchaînant :
  1. **RMSNorm** : $\hat{x}_{t,d} = \frac{x_{t,d}}{\sqrt{\frac{1}{D}\sum_k x_{t,k}^2 + 10^{-6}}} \cdot \gamma_d$
  2. **RoPE** (rotation complexe par paires $(2k, 2k+1)$ avec tables $\cos/\sin$ de séquence `2048`)
  3. **SwiGLU** : $y_{t,d} = \text{SiLU}(r_{t,d}) \cdot u_{t,d}$
- **Cas limites intégrés** :
  - **1 passe fusionnée vs ~10 passes `PyTorch eager`** : `Triton`, `Rust/CUDA` et `Rust/wgpu` gardent la ligne entière de `4 096` éléments en registres/SRAM (1 lecture de `x, u`, 1 écriture de `y`), alors que `PyTorch eager` alloue plusieurs tenseurs intermédiaires de `128 Mo` en VRAM.
  - **Stabilité numérique** : lignes quasi-nulles (`×1e-4` sur `t % 64 == 0`, testant $\epsilon = 10^{-6}$) et pics dynamiques (`±25` sur `t % 97 == 0`, testant `exp(-r)` sans `NaN`).
- **Validation** : norme $L_2$, somme et 4 points clés (incluant ligne quasi-nulle `64` et ligne pic `97`) validés à erreur relative `< 5e-4` contre `Rust CPU`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Pile | Statut | Kernel GPU (ms) | End-to-End (ms) | Wall total (ms) | GB/s | VRAM (Mo) | RAM hôte (Mo) | Gain Kernel vs CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Rust CPU (baseline)** | ✅ Mesuré | **18.99** | 18.99 | 175.3 | **22.97** | — | 417.9 | 1.0× (réf.) |
| **Python / PyTorch** | ✅ Mesuré | **28.64** | 102.1 | 1 835.6 | **15.23** | 1056.0 | 1560.0 | **0.66×** |
| **Python / Triton** | ✅ Mesuré | **4.642** | 78.17 | 2 103.6 | **93.97** | 416.0 | 1510.3 | **4.09×** |
| **Rust / CUDA** | ✅ Mesuré | **4.234** | 77.85 | 559.0 | **103.02** | 416.0 | 674.1 | **4.49×** |
| **Rust / wgpu** | ✅ Mesuré | **4.319** | 113.4 | 531.2 | **101.01** | 416.0 | 932.0 | **4.40×** |

> [!check] Validation & Environnement GPU
> ✅ Validation flottante stricte (`max_rel_err = 3.83e-08`)  
> GPU : `NVIDIA RTX A1000 6GB Laptop GPU` (`sm_86`, driver `620.85.02`) · CPU : `13th Gen Intel(R) Core(TM) i7-13700H` (5 runs + 2 warmup, le 2026-12-24)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Vainqueur Kernel GPU pur** : **Rust CUDA** (`103.02 GB/s`) · **Vainqueur End-to-End (PCIe inclus)** : **Rust CPU**.
- **Rust CPU vs Rust CUDA** : accélération kernel pur de **4.5×** (4.234 ms vs 18.99 ms CPU multi-thread).
- **PyTorch vs Triton** : Triton tourne en **4.642 ms** contre **28.64 ms** pour PyTorch (**6.17×** plus rapide).
- **Rust CUDA vs Rust wgpu (Vulkan/WGSL)** : Rust CUDA en **4.234 ms** contre **4.319 ms** en Vulkan portable (ratio `1.02×`).
- **Poids des transferts PCIe (Rust CUDA)** : `kernel = 4.234 ms` vs `e2e = 77.85 ms` (**94.6 %** du temps E2E passé hors calcul GPU).
- **Coût processus & RAM hôte** : Rust CUDA démarre et termine en **559.0 ms** (`674 Mo` RAM) contre **1 835.6 ms** (`1560 Mo` RAM) pour PyTorch.
<!-- BENCH_ANALYSIS_END -->
