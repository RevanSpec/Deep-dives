---
type: exercice-benchmark
projet: LAB-01
serie: Série 4 — ML Avancé
exercice_id: EX16
titre: SVM à Noyau RBF (Optimisation SMO de Platt)
categorie: ML — Méthodes à Noyaux
statut: complet
parametres: "N=320 × D=8, γ=0.35, C=2.0"
python_ms: 203.403
rust_ms: 3.627
rattle_ms: 2.937
python_min_ms: 200.407
rust_min_ms: 3.497
rattle_min_ms: 2.897
speedup_rust_vs_python: 56.08
speedup_rattle_vs_python: 69.26
speedup_rattle_vs_rust: 1.23
gagnant: Rattle
checksum: "304:306:28658"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-23
tags:
  - exo/s4-ml-avance
  - lab
  - benchmark
  - exercice
  - serie4
  - machine-learning
  - svm
  - smo
python_rss_mb: 13.19
rust_rss_mb: 3.47
rattle_rss_mb: 1.02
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
| **Python (`3.14.4`)** | ✅ Mesuré | **203.4** | 200.4 | 207.2 | 2.533 | 13.19 | 1.0× (réf.) |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **3.627** | 3.497 | 3.742 | 0.093 | 3.47 | **56.1×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **2.937** | 2.897 | 2.992 | 0.035 | 1.02 | **69.3×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `304:306:28658`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-23)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python vs Rust (`-O3`)** : Rust exécute **ML — SVM à Noyau RBF (SMO de Platt)** en **3.627 ms** contre **203.4 ms** pour Python — soit un facteur d'accélération de **56.1×** en temps de calcul pur.
- **Python vs Rattle (`-O3`)** : Rattle termine en **2.937 ms**, soit **69.3×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.23×** (2.937 ms vs 3.627 ms).
- **Explication technique** : Le solveur SMO combine le précalcul de 51 000 exponentielles du noyau RBF Gaussien avec des mises à jour éparses sous contraintes KKT et une mise à jour linéaire du vecteur d'erreurs `E_k`.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex16_ml_svm_rbf.py`
- **Rust** : `Scripts/rust/src/bin/ex16_ml_svm_rbf.rs`
- **Rattle** : `Scripts/rattle/ex16_ml_svm_rbf/src/main.rt` (`BUILD.bazel`)
