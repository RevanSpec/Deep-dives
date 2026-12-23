---
type: exercice-benchmark
projet: LAB-01
serie: Série 4 — ML Avancé
exercice_id: EX17
titre: PCA / SVD Spectrale (Power Iteration & Déflation)
categorie: ML — Réduction Dimensionnelle
statut: complet
parametres: "N=2400 × D=40 → K=8 comp."
python_ms: 255.363
rust_ms: 1.742
rattle_ms: 2.099
python_min_ms: 253.449
rust_min_ms: 1.735
rattle_min_ms: 2.047
speedup_rust_vs_python: 146.59
speedup_rattle_vs_python: 121.66
speedup_rattle_vs_rust: 0.83
gagnant: Rust
checksum: "1:9998:596"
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
  - pca
  - svd
python_rss_mb: 18.34
rust_rss_mb: 3.56
rattle_rss_mb: 1.62
---

# 📐 EX17 — Machine Learning : PCA / SVD Spectrale (`Power Iteration + Gram-Schmidt`)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[03 - Analyse Rattle pour le Machine Learning|Analyse Rattle & ML]]

---

## 🎯 Algorithme ML & Ce qu'il teste sur Rattle

- **Algorithme (1 exo = 1 algo)** : **Analyse en Composantes Principales (PCA)** complète sur `N = 2 400` observations en dimension `D = 40` générées par un sous-espace latent de rang `8` à spectre décroissant (`12.0 → 0.7`) :
  1. Centrage empirique et calcul de la matrice de covariance $\Sigma = \frac{1}{N-1} X_c^\top X_c$.
  2. Extraction des `K = 8` vecteurs propres et valeurs propres dominants par **itération de puissance (`60` pas)** couplée à une **ré-orthogonalisation de Gram-Schmidt**, orientation canonique du signe ($\arg\max |v_j| > 0$) et **déflation matricielle de Hotelling** ($\Sigma \leftarrow \Sigma - \lambda_k v_k v_k^\top$).
  3. Vérification stricte de l'orthonormalité $\|V_K V_K^\top - I_8\|_\infty < 10^{-7}$, projection $Z = X_c V_K^\top$, reconstruction $\hat{X}_c$ et calcul du taux de variance expliquée.
- **Checksum déterministe** : `<orthonormalite_ok>:<variance_expliquee_x1e4>:<mse_reconstruction_x1e5>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **255.4** | 253.4 | 260.3 | 2.565 | 18.34 | 1.0× (réf.) |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **1.742** | 1.735 | 1.875 | 0.060 | 3.56 | **146.6×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **2.099** | 2.047 | 2.186 | 0.058 | 1.62 | **121.7×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `1:9998:596`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-23)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python vs Rust (`-O3`)** : Rust exécute **ML — PCA / SVD Spectrale (Power + Déflation)** en **1.742 ms** contre **255.4 ms** pour Python — soit un facteur d'accélération de **146.6×** en temps de calcul pur.
- **Python vs Rattle (`-O3`)** : Rattle termine en **2.099 ms**, soit **121.7×** plus rapide que Python.
- **Rust vs Rattle** : Rust devance Rattle de **1.20×** (1.742 ms vs 2.099 ms).
- **Explication technique** : L'extraction spectrale combine un produit `X^T X` symétrique, des itérations `GEMV` répétées avec ré-orthogonalisation de Gram-Schmidt et déflation rang-1, testant la précision et le débit en algèbre linéaire dense.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex17_ml_pca_svd.py`
- **Rust** : `Scripts/rust/src/bin/ex17_ml_pca_svd.rs`
- **Rattle** : `Scripts/rattle/ex17_ml_pca_svd/src/main.rt` (`BUILD.bazel`)
