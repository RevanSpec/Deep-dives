---
type: exercice-benchmark
projet: LAB-01
serie: Série 3 — Machine Learning
exercice_id: EX11
titre: Régression Logistique (L2 Mini-Batch SGD)
categorie: ML — Modèles Linéaires
statut: complet
parametres: "N=4000 × D=32, 120 époques"
python_ms: 1543.797
rust_ms: 28.568
rattle_ms: 24.701
python_min_ms: 1484.149
rust_min_ms: 28.078
rattle_min_ms: 24.472
speedup_rust_vs_python: 54.04
speedup_rattle_vs_python: 62.5
speedup_rattle_vs_rust: 1.16
gagnant: Python+
checksum: "3937:103156:749926"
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
  - logreg
python_rss_mb: 15.57
rust_rss_mb: 3.77
rattle_rss_mb: 1.14
python_plus_ms: 23.753
python_plus_min_ms: 23.495
python_plus_rss_mb: 155.52
speedup_pyplus_vs_python: 64.99
speedup_rust_vs_pyplus: 0.83
speedup_rattle_vs_pyplus: 0.96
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
| **Python (`3.14.4`)** | ✅ Mesuré | **1 543.8** | 1 484.1 | 1 654.5 | 66.79 | 15.57 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **23.75** | 23.50 | 25.34 | 0.756 | 155.52 | **65.0×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **28.57** | 28.08 | 29.25 | 0.494 | 3.77 | **54.0×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **24.70** | 24.47 | 25.03 | 0.211 | 1.14 | **62.5×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `3937:103156:749926`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **ML — Régression Logistique (SGD L2)** en **23.75 ms** contre **1 543.8 ms** pour Python pur — soit un gain de **65.0×**.
- **Python vs Rust (`-O3`)** : Rust exécute **ML — Régression Logistique (SGD L2)** en **28.57 ms** contre **1 543.8 ms** pour Python — soit un facteur d'accélération de **54.0×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Python+ devance Rust de **1.20×** (23.75 ms vs 28.57 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **24.70 ms**, soit **62.5×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.16×** (24.70 ms vs 28.57 ms).
- **Explication technique** : Teste directement `f64::exp()` et `f64::ln()` de Rattle (implémentation polynomiale vérifiée en Rattle pur sans `glibc`/`libm`) combinés à des produits scalaires de dimension 32 sur 480 000 évaluations sigmoïdes stabilisées.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex11_ml_logreg.py`
- **Rust** : `Scripts/rust/src/bin/ex11_ml_logreg.rs`
- **Rattle** : `Scripts/rattle/ex11_ml_logreg/src/main.rt` (`BUILD.bazel`)
