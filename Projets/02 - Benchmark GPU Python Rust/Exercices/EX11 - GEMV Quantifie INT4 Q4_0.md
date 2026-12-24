---
type: exercice-gpu
projet: LAB-02
serie: Série 3 — Deep Learning & LLM
exercice_id: EX11
titre: Inférence LLM Locale — GEMV Quantifié INT4 (Q4_0, batch = 1)
regime: Quantized Decode (GB/s)
statut: complet
parametres: "11 008 × 4 096 Q4_0 (Llama-7B FFN · 28.2 Mo) × 10 couches · décompression registres"
cpu_ms: 27.7256
torch_kernel_ms: 147.2276
triton_kernel_ms: 9.5242
rust_cuda_kernel_ms: 2.2712
rust_wgpu_kernel_ms: 3.2993
torch_e2e_ms: 150.626
triton_e2e_ms: 13.157
rust_cuda_e2e_ms: 5.392
rust_wgpu_e2e_ms: 7.492
best_metric: 124.08 GB/s
gagnant_kernel: Rust CUDA
gagnant_e2e: Rust CUDA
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
  - int4
  - quantization
  - llm
---

# 🗜️ EX11 — Inférence LLM Locale : GEMV Quantifié `INT4` (`Q4_0`, batch = 1)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-02]] | [[02 - Cartographie & Protocole LAB-02|Cartographie & Protocole]]

---

## 🎯 Description & Cas limites testés

- **Objectif** : Reproduire le goulot d'étranglement exact de la **génération de tokens LLM locale (`llama.cpp` / `vLLM` à `batch = 1`)** : un produit matrice-vecteur $y = W_{\text{Q4\_0}} \cdot x$ sur une projection FFN de taille **Llama-7B (`11 008 × 4 096` = `45,09 M` poids)** compressée en blocs **`Q4_0` de 32 poids** (`28,18 Mo` en VRAM vs `180,36 Mo` en `FP32` — **compression `6,4×`**, bien au-delà du cache L2 de `1 Mo`), enchaîné sur **10 couches dépendantes** (`281,8 Mo` de trafic poids compressés).
- **Cas limite intégré (Décompression en registres vs matérialisation VRAM)** :
  - **`Rust/CUDA`**, **`Rust/wgpu`** et **`Triton`** décompressent les quartets 4 bits (`(word >> shift) & 0xF - 8`) **à la volée dans les registres GPU** pendant le produit scalaire (aucun poids `FP32` écrit en VRAM).
  - **`PyTorch eager`** sans kernel `Q4_0` natif doit déquantifier toute la matrice en `FP32` dans la VRAM globale avant le `mv` — explosant le trafic mémoire et la consommation VRAM (`> 200 Mo`).
- **Validation** : norme $L_2$, somme et 3 lignes clés (`0`, `5504`, `11007`) validées à erreur relative `< 5e-4` contre `Rust CPU`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Pile | Statut | Kernel GPU (ms) | End-to-End (ms) | Wall total (ms) | GB/s | VRAM (Mo) | RAM hôte (Mo) | Gain Kernel vs CPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Rust CPU (baseline)** | ✅ Mesuré | **27.73** | 27.73 | 38.16 | **10.16** | — | 29.0 | 1.0× (réf.) |
| **Python / PyTorch** | ✅ Mesuré | **147.2** | 150.6 | 1 463.9 | **1.91** | 379.6 | 1075.9 | **0.19×** |
| **Python / Triton** | ✅ Mesuré | **9.524** | 13.16 | 1 637.6 | **29.59** | 27.4 | 969.5 | **2.91×** |
| **Rust / CUDA** | ✅ Mesuré | **2.271** | 5.392 | 269.0 | **124.08** | 26.9 | 285.0 | **12.2×** |
| **Rust / wgpu** | ✅ Mesuré | **3.299** | 7.492 | 189.8 | **85.41** | 26.9 | 288.1 | **8.40×** |

| Pile | effective_fp32_gbs |
|---|---:|
| **Rust CPU** | 65.050 |
| **PyTorch** | 12.250 |
| **Triton** | 189.360 |
| **Rust CUDA** | 794.080 |
| **Rust wgpu** | 546.640 |

> [!check] Validation & Environnement GPU
> ✅ Validation flottante stricte (`max_rel_err = 1.18e-06`)  
> GPU : `NVIDIA RTX A1000 6GB Laptop GPU` (`sm_86`, driver `620.85.02`) · CPU : `13th Gen Intel(R) Core(TM) i7-13700H` (5 runs + 2 warmup, le 2026-12-24)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Vainqueur Kernel GPU pur** : **Rust CUDA** (`124.08 GB/s`) · **Vainqueur End-to-End (PCIe inclus)** : **Rust CUDA**.
- **Rust CPU vs Rust CUDA** : accélération kernel pur de **12.2×** (2.271 ms vs 27.73 ms CPU multi-thread).
- **PyTorch vs Triton** : Triton tourne en **9.524 ms** contre **147.2 ms** pour PyTorch (**15.46×** plus rapide).
- **Rust CUDA vs Rust wgpu (Vulkan/WGSL)** : Rust CUDA en **2.271 ms** contre **3.299 ms** en Vulkan portable (ratio `1.45×`).
- **Poids des transferts PCIe (Rust CUDA)** : `kernel = 2.271 ms` vs `e2e = 5.392 ms` (**57.9 %** du temps E2E passé hors calcul GPU).
- **Coût processus & RAM hôte** : Rust CUDA démarre et termine en **269.0 ms** (`285 Mo` RAM) contre **1 463.9 ms** (`1076 Mo` RAM) pour PyTorch.
<!-- BENCH_ANALYSIS_END -->
