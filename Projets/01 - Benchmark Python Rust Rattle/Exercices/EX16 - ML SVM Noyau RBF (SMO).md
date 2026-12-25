---
type: exercice-benchmark
projet: LAB-01
serie: Série 4 — ML Avancé
exercice_id: EX16
titre: SVM à Noyau RBF (Optimisation SMO de Platt)
categorie: ML — Méthodes à Noyaux
statut: complet
parametres: "N=320 × D=8, γ=0.35, C=2.0"
python_ms: 207.215
rust_ms: 3.671
rattle_ms: 2.909
python_min_ms: 201.37
rust_min_ms: 3.564
rattle_min_ms: 2.812
speedup_rust_vs_python: 56.45
speedup_rattle_vs_python: 71.23
speedup_rattle_vs_rust: 1.26
gagnant: Rattle
checksum: "304:306:28658"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-25
tags:
  - exo/s4-ml-avance
  - lab
  - benchmark
  - exercice
  - serie4
  - machine-learning
  - svm
  - smo
python_rss_mb: 13.18
rust_rss_mb: 3.55
rattle_rss_mb: 1.0
python_plus_ms: 3.54
python_plus_min_ms: 3.26
python_plus_rss_mb: 155.88
speedup_pyplus_vs_python: 58.54
speedup_rust_vs_pyplus: 0.96
speedup_rattle_vs_pyplus: 1.22
---

# 🧬 EX16 — Machine Learning : SVM à Noyau RBF (`SMO de Platt`)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[03 - Analyse Rattle pour le Machine Learning|Analyse Rattle & ML]]

---

## 🎯 Algorithme ML & Ce qu'il teste sur Rattle

- **Algorithme (1 exo = 1 algo)** : **Support Vector Machine non-linéaire à noyau Gaussien RBF** $K(x_i, x_j) = \exp(-\gamma \|x_i - x_j\|_2^2)$, résolu dans le dual par l'algorithme **Sequential Minimal Optimization (SMO)** de John Platt (`N = 320` exemples d'entraînement en dimension `D = 8`, évaluation sur `400` exemples de test).
- **Mécanismes & cas limites testés** :
  1. Construction de la matrice de Gram symétrique $K \in \mathbb{R}^{320 \times 320}$.
  2. Vérification des violations des conditions d'optimalité **KKT**, heuristique déterministe de choix du second multiplicateur $\arg\max_j |E_i - E_j|$, découpage analytique sur boîte $[L, H] \subseteq [0, C]$ avec garde contre une courbure dégénérée ($\eta = 2 K_{ij} - K_{ii} - K_{jj} \ge 0$).
  3. Mise à jour incrémentale du cache d'erreurs $E_k$ et inférence finale restreinte aux seuls **vecteurs de support** ($\alpha_i > 10^{-5}$).
- **Checksum déterministe** : `<nb_vecteurs_support>:<test_correct_sur_400>:<somme_alpha_x100>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **207.2** | 201.4 | 214.2 | 4.754 | 13.18 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **3.540** | 3.260 | 3.612 | 0.136 | 155.88 | **58.5×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **3.671** | 3.564 | 3.862 | 0.119 | 3.55 | **56.4×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **2.909** | 2.812 | 3.602 | 0.325 | 1.00 | **71.2×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `304:306:28658`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **ML — SVM à Noyau RBF (SMO de Platt)** en **3.540 ms** contre **207.2 ms** pour Python pur — soit un gain de **58.5×**.
- **Python vs Rust (`-O3`)** : Rust exécute **ML — SVM à Noyau RBF (SMO de Platt)** en **3.671 ms** contre **207.2 ms** pour Python — soit un facteur d'accélération de **56.4×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Python+ devance Rust de **1.04×** (3.540 ms vs 3.671 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **2.909 ms**, soit **71.2×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.26×** (2.909 ms vs 3.671 ms).
- **Explication technique** : Le solveur SMO combine le précalcul de 51 000 exponentielles du noyau RBF Gaussien avec des mises à jour éparses sous contraintes KKT et une mise à jour linéaire du vecteur d'erreurs `E_k`.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex16_ml_svm_rbf.py`
- **Rust** : `Scripts/rust/src/bin/ex16_ml_svm_rbf.rs`
- **Rattle** : `Scripts/rattle/ex16_ml_svm_rbf/src/main.rt` (`BUILD.bazel`)
