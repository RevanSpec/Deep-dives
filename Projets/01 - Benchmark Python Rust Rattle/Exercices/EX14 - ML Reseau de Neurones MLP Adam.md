---
type: exercice-benchmark
projet: LAB-01
serie: Série 3 — Machine Learning
exercice_id: EX14
titre: Réseau de Neurones MLP + Backprop + Adam
categorie: ML — Deep Learning
statut: complet
parametres: "MLP 16→48→4, 512 ex. × 120 époques"
python_ms: 8003.658
rust_ms: 34.456
rattle_ms: 28.2
python_min_ms: 7989.997
rust_min_ms: 34.276
rattle_min_ms: 27.955
speedup_rust_vs_python: 232.29
speedup_rattle_vs_python: 283.82
speedup_rattle_vs_rust: 1.22
gagnant: Python+
checksum: "510:14999:667:140692"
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
  - deep-learning
  - mlp
python_rss_mb: 12.91
rust_rss_mb: 3.12
rattle_rss_mb: 0.66
python_plus_ms: 20.136
python_plus_min_ms: 19.452
python_plus_rss_mb: 157.2
speedup_pyplus_vs_python: 397.48
speedup_rust_vs_pyplus: 0.58
speedup_rattle_vs_pyplus: 0.71
---

# 🧠 EX14 — Machine Learning : Réseau de Neurones MLP (`Backprop + Adam`)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[03 - Analyse Rattle pour le Machine Learning|Analyse Rattle & ML]]

---

## 🎯 Algorithme ML & Ce qu'il teste sur Rattle

- **Algorithme (1 exo = 1 algo)** : Entraînement complet *from scratch* d'un **Perceptron Multi-Couches (`16 → 48 → 4`)** avec initialisation Xavier, activation **LeakyReLU**, sortie **Softmax stable + Cross-Entropy**, **rétropropagation analytique des gradients** sur les deux couches et optimiseur adaptatif **Adam** ($\beta_1 = 0.9, \beta_2 = 0.999, \epsilon = 10^{-8}$ avec correction de biais) pendant `120` époques sur un problème non-linéaire `Anneau × XOR` à 4 classes (`N = 512`).
- **Ce que cela vérifie sur Rattle** :
  1. **Performance brute d'entraînement CPU** : enchaînement de propagations avant/arrière matricielles, dérivées conditionnelles LeakyReLU, `exp`/`ln` du Softmax et racines carrées d'Adam.
  2. **Limitation ergonomique ML** : Rattle ne disposant ni de macros procédurales ni de framework d'autodifférentiation (*autograd*), la rétropropagation des gradients doit être écrite explicitement (ou générée par un agent IA).
- **Checksum déterministe** : `<nb_correct_sur_512>:<loss_init_x1e4>:<loss_finale_x1e4>:<norme_poids_x1e4>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **8 003.7** | 7 990.0 | 8 070.3 | 31.82 | 12.91 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **20.14** | 19.45 | 21.52 | 0.758 | 157.20 | **397.5×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **34.46** | 34.28 | 34.99 | 0.320 | 3.12 | **232.3×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **28.20** | 27.95 | 28.78 | 0.325 | 0.66 | **283.8×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `510:14999:667:140692`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **ML — Réseau MLP + Backprop + Adam** en **20.14 ms** contre **8 003.7 ms** pour Python pur — soit un gain de **397.5×**.
- **Python vs Rust (`-O3`)** : Rust exécute **ML — Réseau MLP + Backprop + Adam** en **34.46 ms** contre **8 003.7 ms** pour Python — soit un facteur d'accélération de **232.3×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Python+ devance Rust de **1.71×** (20.14 ms vs 34.46 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **28.20 ms**, soit **283.8×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.22×** (28.20 ms vs 34.46 ms).
- **Explication technique** : Entraînement complet *from scratch* (Forward + Backpropagation analytique + Adam avec `sqrt` et correction de biais) : teste l'enchaînement de petits noyaux matriciels denses et met en évidence l'absence d'autograd natif dans Rattle.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex14_ml_mlp_adam.py`
- **Rust** : `Scripts/rust/src/bin/ex14_ml_mlp_adam.rs`
- **Rattle** : `Scripts/rattle/ex14_ml_mlp_adam/src/main.rt` (`BUILD.bazel`)
