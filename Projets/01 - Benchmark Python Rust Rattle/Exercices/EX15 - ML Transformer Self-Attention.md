---
type: exercice-benchmark
projet: LAB-01
serie: Série 3 — Machine Learning
exercice_id: EX15
titre: Transformer Causal Multi-Head Self-Attention
categorie: ML — Transformers & LLM
statut: complet
parametres: "16 batchs × T=96, d=64, H=4 têtes"
python_ms: 2137.255
rust_ms: 11.821
rattle_ms: 9.483
python_min_ms: 2098.635
rust_min_ms: 11.514
rattle_min_ms: 9.377
speedup_rust_vs_python: 180.8
speedup_rattle_vs_python: 225.38
speedup_rattle_vs_rust: 1.25
gagnant: Python+
checksum: "1:983011:11235"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-25
tags:
  - exo/s3-ml
  - lab
  - benchmark
  - exercice
  - serie3
  - machine-learning
  - transformer
  - attention
python_rss_mb: 16.52
rust_rss_mb: 3.93
rattle_rss_mb: 1.27
python_plus_ms: 7.987
python_plus_min_ms: 7.918
python_plus_rss_mb: 156.78
speedup_pyplus_vs_python: 267.59
speedup_rust_vs_pyplus: 0.68
speedup_rattle_vs_pyplus: 0.84
---

# 🤖 EX15 — Machine Learning : Transformer Causal Multi-Head Self-Attention + LayerNorm

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[03 - Analyse Rattle pour le Machine Learning|Analyse Rattle & ML]]

---

## 🎯 Algorithme ML & Ce qu'il teste sur Rattle

- **Algorithme (1 exo = 1 algo)** : Bloc complet d'attention auto-régressive **Multi-Head Scaled Dot-Product Self-Attention** (architecture GPT / LLM) sur `16` séquences de `T = 96` tokens en dimension `d_model = 64` (`H = 4` têtes de dimension `d_k = 16`) :
  1. Projections linéaires denses $Q = X W_Q$, $K = X W_K$, $V = X W_V$.
  2. Scores d'attention par tête $\frac{Q_h K_h^\top}{\sqrt{d_k}}$ avec **masque causal triangulaire** ($j \le i$, y compris le cas limite $i = 0$ où un seul token s'auto-attend avec poids `1.0`).
  3. **Softmax numériquement stable** ligne par ligne + agrégation pondérée des valeurs $\text{Attn}_h \cdot V_h$.
  4. Projection de sortie $W_O$, **connexion résiduelle** ($X + \text{Proj}$) et **LayerNorm** ($\mu = 0, \sigma^2 = 1$ vérifiés par assertion dans le checksum).
- **Ce que cela vérifie sur Rattle** :
  - Mesure directe de la vitesse d'un **moteur d'inférence LLM pur CPU** compilé par Rattle `-O3` face à Rust `-O3 LTO`, tout en mettant en lumière la différence avec l'écosystème ML industriel (où les grosses matrices sont déportées sur GPU CUDA ou C/BLAS via FFI — une frontière non couverte par les preuves formelles de Rattle).
- **Checksum déterministe** : `<layernorm_ok>:<energie_totale_x10>:<empreinte_ponderee_x100>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **2 137.3** | 2 098.6 | 2 333.2 | 96.13 | 16.52 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **7.987** | 7.918 | 8.228 | 0.146 | 156.78 | **267.6×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **11.82** | 11.51 | 13.55 | 0.819 | 3.93 | **180.8×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **9.483** | 9.377 | 10.27 | 0.386 | 1.27 | **225.4×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `1:983011:11235`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **ML — Transformer Causal Self-Attention** en **7.987 ms** contre **2 137.3 ms** pour Python pur — soit un gain de **267.6×**.
- **Python vs Rust (`-O3`)** : Rust exécute **ML — Transformer Causal Self-Attention** en **11.82 ms** contre **2 137.3 ms** pour Python — soit un facteur d'accélération de **180.8×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Python+ devance Rust de **1.48×** (7.987 ms vs 11.82 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **9.483 ms**, soit **225.4×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.25×** (9.483 ms vs 11.82 ms).
- **Explication technique** : Reproduction fidèle d'un bloc Transformer GPT (projections Q/K/V/O, attention causale multi-têtes, Softmax stable `exp()`, résiduel et LayerNorm) : mesure la performance pure d'un moteur d'inférence LLM CPU sans appel FFI vers C/BLAS/GPU.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex15_ml_attention.py`
- **Rust** : `Scripts/rust/src/bin/ex15_ml_attention.rs`
- **Rattle** : `Scripts/rattle/ex15_ml_attention/src/main.rt` (`BUILD.bazel`)
