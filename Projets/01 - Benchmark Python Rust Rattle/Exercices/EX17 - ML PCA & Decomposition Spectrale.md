---
type: exercice-benchmark
projet: LAB-01
serie: Série 4 — ML Avancé
exercice_id: EX17
titre: PCA / SVD Spectrale (Power Iteration & Déflation)
categorie: ML — Réduction Dimensionnelle
statut: complet
parametres: "N=2400 × D=40 → K=8 comp."
python_ms: 256.402
rust_ms: 1.818
rattle_ms: 2.105
python_min_ms: 253.534
rust_min_ms: 1.744
rattle_min_ms: 2.065
speedup_rust_vs_python: 141.04
speedup_rattle_vs_python: 121.81
speedup_rattle_vs_rust: 0.86
gagnant: Python+
checksum: "1:9998:596"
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
  - pca
  - svd
python_rss_mb: 18.05
rust_rss_mb: 3.5
rattle_rss_mb: 1.63
python_plus_ms: 1.78
python_plus_min_ms: 1.713
python_plus_rss_mb: 158.58
speedup_pyplus_vs_python: 144.05
speedup_rust_vs_pyplus: 0.98
speedup_rattle_vs_pyplus: 0.85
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
| **Python (`3.14.4`)** | ✅ Mesuré | **256.4** | 253.5 | 266.3 | 4.905 | 18.05 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **1.780** | 1.713 | 2.022 | 0.122 | 158.58 | **144.0×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **1.818** | 1.744 | 1.964 | 0.086 | 3.50 | **141.0×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **2.105** | 2.065 | 2.184 | 0.046 | 1.63 | **121.8×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `1:9998:596`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **ML — PCA / SVD Spectrale (Power + Déflation)** en **1.780 ms** contre **256.4 ms** pour Python pur — soit un gain de **144.0×**.
- **Python vs Rust (`-O3`)** : Rust exécute **ML — PCA / SVD Spectrale (Power + Déflation)** en **1.818 ms** contre **256.4 ms** pour Python — soit un facteur d'accélération de **141.0×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Python+ devance Rust de **1.02×** (1.780 ms vs 1.818 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **2.105 ms**, soit **121.8×** plus rapide que Python.
- **Rust vs Rattle** : Rust devance Rattle de **1.16×** (1.818 ms vs 2.105 ms).
- **Explication technique** : L'extraction spectrale combine un produit `X^T X` symétrique, des itérations `GEMV` répétées avec ré-orthogonalisation de Gram-Schmidt et déflation rang-1, testant la précision et le débit en algèbre linéaire dense.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex17_ml_pca_svd.py`
- **Rust** : `Scripts/rust/src/bin/ex17_ml_pca_svd.rs`
- **Rattle** : `Scripts/rattle/ex17_ml_pca_svd/src/main.rt` (`BUILD.bazel`)
