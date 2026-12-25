---
type: exercice-benchmark
projet: LAB-01
serie: Série 3 — Machine Learning
exercice_id: EX13
titre: Gradient Boosted Decision Trees (Histogram-GBDT)
categorie: ML — Arbres & Tabulaire
statut: complet
parametres: "N=2500 × F=12, 40 arbres prof. 4"
python_ms: 456.346
rust_ms: 11.535
rattle_ms: 12.98
python_min_ms: 449.348
rust_min_ms: 11.31
rattle_min_ms: 12.301
speedup_rust_vs_python: 39.56
speedup_rattle_vs_python: 35.16
speedup_rattle_vs_rust: 0.89
gagnant: Rust
checksum: "557:272047:52939"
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
  - gbdt
python_rss_mb: 11.35
rust_rss_mb: 2.41
rattle_rss_mb: 2.85
python_plus_ms: 15.802
python_plus_min_ms: 15.378
python_plus_rss_mb: 155.02
speedup_pyplus_vs_python: 28.88
speedup_rust_vs_pyplus: 1.37
speedup_rattle_vs_pyplus: 1.22
---

# 🌲 EX13 — Machine Learning : Gradient Boosted Decision Trees (`Histogram-GBDT`)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[03 - Analyse Rattle pour le Machine Learning|Analyse Rattle & ML]]

---

## 🎯 Algorithme ML & Ce qu'il teste sur Rattle

- **Algorithme (1 exo = 1 algo)** : **Boosting de Gradient d'Arbres de Décision par Histogrammes** (architecture **LightGBM / XGBoost `hist`**) :
  - `40` arbres de régression additifs de profondeur `4` (`lr = 0.15`, régularisation feuille $\lambda = 1.0$, contrainte `min_samples_leaf = 8`) sur une fonction cible non-linéaire à interactions d'ordre 2 (`N = 2 500`, `F = 12` variables quantifiées sur `32` bins).
  - À chaque nœud, construction des histogrammes de gradients `hist_g[32]` / `hist_c[32]` et recherche de la coupure maximisant le gain de Newton régularisé $\frac{G_L^2}{N_L + \lambda} + \frac{G_R^2}{N_R + \lambda} - \frac{G^2}{N + \lambda}$.
- **Ce que cela vérifie sur Rattle** :
  - Contrairement aux réseaux de neurones denses, le ML tabulaire par arbres repose sur des **accumulations indexées indirectes (`hist[bin] += g`)**, du partitionnement d'indices et des **branchements conditionnels imprévisibles** à l'inférence — un test impitoyable pour l'optimiseur hors boucles SIMD régulières.
- **Checksum déterministe** : `<total_splits>:<mse_initiale_x1e4>:<mse_finale_x1e4>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **456.3** | 449.3 | 459.9 | 4.136 | 11.35 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **15.80** | 15.38 | 16.36 | 0.408 | 155.02 | **28.9×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **11.54** | 11.31 | 11.93 | 0.283 | 2.41 | **39.6×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **12.98** | 12.30 | 14.23 | 0.703 | 2.85 | **35.2×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `557:272047:52939`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **ML — Gradient Boosted Trees (GBDT)** en **15.80 ms** contre **456.3 ms** pour Python pur — soit un gain de **28.9×**.
- **Python vs Rust (`-O3`)** : Rust exécute **ML — Gradient Boosted Trees (GBDT)** en **11.54 ms** contre **456.3 ms** pour Python — soit un facteur d'accélération de **39.6×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Rust devance Python+ de **1.37×** (11.54 ms vs 15.80 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **12.98 ms**, soit **35.2×** plus rapide que Python.
- **Rust vs Rattle** : Rust devance Rattle de **1.13×** (11.54 ms vs 12.98 ms).
- **Explication technique** : Le boosting d'arbres par histogrammes (style LightGBM/XGBoost) mêle écritures indexées indirectes (`hist[bin] += grad`), partitionnement d'indices et branchements imprévisibles lors de la descente dans les 40 arbres.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex13_ml_gbdt.py`
- **Rust** : `Scripts/rust/src/bin/ex13_ml_gbdt.rs`
- **Rattle** : `Scripts/rattle/ex13_ml_gbdt/src/main.rt` (`BUILD.bazel`)
