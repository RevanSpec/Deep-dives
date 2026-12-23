---
type: exercice-benchmark
projet: LAB-01
serie: Série 3 — Machine Learning
exercice_id: EX11
titre: Régression Logistique (L2 Mini-Batch SGD)
categorie: ML — Modèles Linéaires
statut: complet
parametres: "N=4000 × D=32, 120 époques"
python_ms: 1503.746
rust_ms: 28.367
rattle_ms: 24.829
python_min_ms: 1492.891
rust_min_ms: 28.078
rattle_min_ms: 24.79
speedup_rust_vs_python: 53.01
speedup_rattle_vs_python: 60.56
speedup_rattle_vs_rust: 1.14
gagnant: Rattle
checksum: "3937:103156:749926"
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
  - logreg
python_rss_mb: 15.53
rust_rss_mb: 3.71
rattle_rss_mb: 1.15
---

# 📈 EX11 — Machine Learning : Régression Logistique (`L2 Mini-Batch SGD`)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[03 - Analyse Rattle pour le Machine Learning|Analyse Rattle & ML]]

---

## 🎯 Algorithme ML & Ce qu'il teste sur Rattle

- **Algorithme (1 exo = 1 algo)** : **Régression Logistique binaire** régularisée $L_2$ (*Ridge*, $\lambda = 10^{-3}$), entraînée par descente de gradient stochastique par mini-batchs déterministes (`batch = 64`, `120` époques, `N = 4 000` exemples en dimension `D = 32`).
- **Cas limites ML intégrés** :
  - **Outliers à logits extrêmes ($|z| > 750$)** : oblige l'implémentation à utiliser une sigmoïde branchée stable (`1 / (1 + exp(-z))` si $z \ge 0$, `exp(z) / (1 + exp(z))` sinon) et une perte `softplus` stable $\max(z,0) + \ln(1 + e^{-|z|})$ pour éviter tout débordement `exp(+750) = +Inf` ou `NaN`.
- **Ce que cela vérifie sur Rattle** :
  - Rattle n'utilise **aucune bibliothèque C (`glibc` / `libm`)** : `z.exp()` et `.ln()` exécutent sa propre bibliothèque mathématique en Rattle pur formellement vérifiée (dérivée de *Arm Optimized Routines* et *Inria CORE-MATH*). Cet exercice mesure directement si l'absence de `libm` pénalise ou non les fonctions d'activation/pertes probabilistes.
- **Checksum déterministe** : `<nb_correct_sur_4000>:<logloss_x1e6>:<norme_w_x1e5>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **1 503.7** | 1 492.9 | 1 537.9 | 17.83 | 15.53 | 1.0× (réf.) |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **28.37** | 28.08 | 29.15 | 0.419 | 3.71 | **53.0×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **24.83** | 24.79 | 24.95 | 0.065 | 1.15 | **60.6×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `3937:103156:749926`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-23)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python vs Rust (`-O3`)** : Rust exécute **ML — Régression Logistique (SGD L2)** en **28.37 ms** contre **1 503.7 ms** pour Python — soit un facteur d'accélération de **53.0×** en temps de calcul pur.
- **Python vs Rattle (`-O3`)** : Rattle termine en **24.83 ms**, soit **60.6×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.14×** (24.83 ms vs 28.37 ms).
- **Explication technique** : Teste directement `f64::exp()` et `f64::ln()` de Rattle (implémentation polynomiale vérifiée en Rattle pur sans `glibc`/`libm`) combinés à des produits scalaires de dimension 32 sur 480 000 évaluations sigmoïdes stabilisées.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex11_ml_logreg.py`
- **Rust** : `Scripts/rust/src/bin/ex11_ml_logreg.rs`
- **Rattle** : `Scripts/rattle/ex11_ml_logreg/src/main.rt` (`BUILD.bazel`)
