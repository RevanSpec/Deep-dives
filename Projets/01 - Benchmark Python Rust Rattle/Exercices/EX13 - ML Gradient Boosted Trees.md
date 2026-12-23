---
type: exercice-benchmark
projet: LAB-01
serie: Série 3 — Machine Learning
exercice_id: EX13
titre: Gradient Boosted Decision Trees (Histogram-GBDT)
categorie: ML — Arbres & Tabulaire
statut: complet
parametres: "N=2500 × F=12, 40 arbres prof. 4"
python_ms: 451.651
rust_ms: 11.777
rattle_ms: 12.548
python_min_ms: 447.553
rust_min_ms: 11.545
rattle_min_ms: 11.961
speedup_rust_vs_python: 38.35
speedup_rattle_vs_python: 35.99
speedup_rattle_vs_rust: 0.94
gagnant: Rust
checksum: "557:272047:52939"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-23
tags:
  - exo/s3-ml
  - lab
  - benchmark
  - exercice
  - serie3
  - machine-learning
  - gbdt
python_rss_mb: 11.16
rust_rss_mb: 2.43
rattle_rss_mb: 2.87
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
| **Python (`3.14.4`)** | ✅ Mesuré | **451.7** | 447.6 | 455.3 | 2.831 | 11.16 | 1.0× (réf.) |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **11.78** | 11.54 | 12.15 | 0.237 | 2.43 | **38.4×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **12.55** | 11.96 | 13.31 | 0.562 | 2.87 | **36.0×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `557:272047:52939`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-23)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python vs Rust (`-O3`)** : Rust exécute **ML — Gradient Boosted Trees (GBDT)** en **11.78 ms** contre **451.7 ms** pour Python — soit un facteur d'accélération de **38.4×** en temps de calcul pur.
- **Python vs Rattle (`-O3`)** : Rattle termine en **12.55 ms**, soit **36.0×** plus rapide que Python.
- **Rust vs Rattle** : Rust devance Rattle de **1.07×** (11.78 ms vs 12.55 ms).
- **Explication technique** : Le boosting d'arbres par histogrammes (style LightGBM/XGBoost) mêle écritures indexées indirectes (`hist[bin] += grad`), partitionnement d'indices et branchements imprévisibles lors de la descente dans les 40 arbres.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex13_ml_gbdt.py`
- **Rust** : `Scripts/rust/src/bin/ex13_ml_gbdt.rs`
- **Rattle** : `Scripts/rattle/ex13_ml_gbdt/src/main.rt` (`BUILD.bazel`)
