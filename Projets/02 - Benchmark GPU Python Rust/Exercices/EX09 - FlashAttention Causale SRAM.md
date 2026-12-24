---
type: exercice-gpu
projet: LAB-02
serie: Série 3 — Deep Learning & LLM
exercice_id: EX09
titre: Attention Causale Fusionnée (FlashAttention SRAM)
regime: SRAM-Attention (TFLOP/s)
statut: complet
parametres: "16 têtes × 2048 tokens × dim 64 · Causal · Online Softmax SRAM (+ sonde FP16)"
cpu_ms: 160.1864
torch_kernel_ms: 5.4782
triton_kernel_ms: 22.2426
rust_cuda_kernel_ms: 21.0634
rust_wgpu_kernel_ms: 48.2199
torch_e2e_ms: 11.082
triton_e2e_ms: 27.924
rust_cuda_e2e_ms: 26.541
rust_wgpu_e2e_ms: 55.629
best_metric: 1.57 TFLOP/s
gagnant_kernel: PyTorch
gagnant_e2e: PyTorch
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
  - flash-attention
  - llm
---

# ⚡ EX09 — Attention Causale Fusionnée (*FlashAttention* SRAM)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-02]] | [[02 - Cartographie & Protocole LAB-02|Cartographie & Protocole]]

---

## 🎯 Description & Cas limites testés

- **Objectif** : Calculer une **Multi-Head Causal Self-Attention** (`16` têtes, `T = 2048` tokens, dimension par tête `D = 64`, **`8,590 GFLOPs`** causaux) sans jamais matérialiser la matrice $S = QK^T$ (`256 Mo` en `FP32`) en VRAM grâce au **Softmax en ligne (*Online Softmax*) tuilé en SRAM** :
  $$O = \text{softmax}\!\left(\frac{QK^T}{\sqrt{D}} + M_{\text{causal}}\right) V$$
- **Cas limites intégrés** :
  - **Évitement de l'explosion VRAM $O(T^2)$** sur GPU `6 GiB` : `PyTorch SDPA` (`scaled_dot_product_attention`), `Triton` FlashAttention, `Rust/CUDA` et `Rust/wgpu` gardent la consommation VRAM à `~32 Mo` (seuls $Q, K, V, O$).
  - **Logits extrêmes (*outliers*)** : pics contrôlés sur les tokens `t % 127 == 0` éprouvant la stabilité numérique du Softmax en ligne (`exp(s - m_new)`) sans overflow ni `NaN`.
  - **Sonde `EXTRA` Tensor Cores `FP16`** sur `PyTorch SDPA` et `Triton` FlashAttention (précision principale fixée à `FP32` strict, `TF32` désactivé).
- **Validation** : norme $L_2$, somme et 3 coordonnées clés validées à erreur relative `< 5e-4` contre `Rust CPU`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Pile | Statut | Kernel GPU (ms) | End-to-End (ms) | Wall total (ms) | TFLOP/s | VRAM (Mo) | RAM hôte (Mo) | Gain Kernel vs CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Rust CPU (baseline)** | ✅ Mesuré | **160.2** | 160.2 | 173.5 | **0.05** | — | 33.1 | 1.0× (réf.) |
| **Python / PyTorch** | ✅ Mesuré | **5.478** | 11.08 | 1 320.4 | **1.57** | 40.0 | 1010.3 | **29.2×** |
| **Python / Triton** | ✅ Mesuré | **22.24** | 27.92 | 1 703.0 | **0.39** | 32.0 | 1018.0 | **7.20×** |
| **Rust / CUDA** | ✅ Mesuré | **21.06** | 26.54 | 333.7 | **0.41** | 32.0 | 290.2 | **7.60×** |
| **Rust / wgpu** | ✅ Mesuré | **48.22** | 55.63 | 264.8 | **0.18** | 32.0 | 292.2 | **3.32×** |

| Pile | fp16_ms | fp16_tflops |
|---|---:|---:|
| **PyTorch** | 0.543 | 15.824 |
| **Triton** | 0.566 | 15.176 |

> [!check] Validation & Environnement GPU
> ✅ Validation flottante stricte (`max_rel_err = 8.50e-07`)  
> GPU : `NVIDIA RTX A1000 6GB Laptop GPU` (`sm_86`, driver `620.85.02`) · CPU : `13th Gen Intel(R) Core(TM) i7-13700H` (5 runs + 2 warmup, le 2026-12-24)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Vainqueur Kernel GPU pur** : **PyTorch** (`1.57 TFLOP/s`) · **Vainqueur End-to-End (PCIe inclus)** : **PyTorch**.
- **Rust CPU vs Rust CUDA** : accélération kernel pur de **7.6×** (21.06 ms vs 160.2 ms CPU multi-thread).
- **PyTorch vs Triton** : PyTorch tourne en **5.478 ms** contre **22.24 ms** pour Triton (**4.06×** plus rapide).
- **Rust CUDA vs Rust wgpu (Vulkan/WGSL)** : Rust CUDA en **21.06 ms** contre **48.22 ms** en Vulkan portable (ratio `2.29×`).
- **Poids des transferts PCIe (Rust CUDA)** : `kernel = 21.06 ms` vs `e2e = 26.54 ms` (**20.6 %** du temps E2E passé hors calcul GPU).
- **Coût processus & RAM hôte** : Rust CUDA démarre et termine en **333.7 ms** (`290 Mo` RAM) contre **1 320.4 ms** (`1010 Mo` RAM) pour PyTorch.
<!-- BENCH_ANALYSIS_END -->
