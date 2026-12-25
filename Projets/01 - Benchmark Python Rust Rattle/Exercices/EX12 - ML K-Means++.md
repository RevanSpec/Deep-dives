---
type: exercice-benchmark
projet: LAB-01
serie: Série 3 — Machine Learning
exercice_id: EX12
titre: Clustering K-Means++ Haute Dimension
categorie: ML — Non-Supervisé
statut: complet
parametres: "N=3200 × D=32, K=16 clusters"
python_ms: 760.381
rust_ms: 5.52
rattle_ms: 7.811
python_min_ms: 755.661
rust_min_ms: 5.439
rattle_min_ms: 7.745
speedup_rust_vs_python: 137.75
speedup_rattle_vs_python: 97.35
speedup_rattle_vs_rust: 0.71
gagnant: Rust
checksum: "5:6867249:4f9fa78ee6a1af65"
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
  - kmeans
python_rss_mb: 14.72
rust_rss_mb: 2.89
rattle_rss_mb: 1.02
python_plus_ms: 7.03
python_plus_min_ms: 6.998
python_plus_rss_mb: 155.83
speedup_pyplus_vs_python: 108.16
speedup_rust_vs_pyplus: 1.27
speedup_rattle_vs_pyplus: 0.9
---

# 🎯 EX12 — Machine Learning : Clustering K-Means++ (`D = 32`, `K = 16`)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[03 - Analyse Rattle pour le Machine Learning|Analyse Rattle & ML]]

---

## 🎯 Algorithme ML & Ce qu'il teste sur Rattle

- **Algorithme (1 exo = 1 algo)** : **K-Means avec initialisation probabiliste K-Means++** ($D^2$-weighting) suivie des itérations d'Expectation-Maximization de **Lloyd** jusqu'à convergence exacte (`0` réaffectation, plafond `50` itérations) sur `N = 3 200` vecteurs en dimension `D = 32` répartis en `K = 16` clusters.
- **Cas limites ML intégrés** :
  - **Réensemencement automatique de cluster vide** : si un centroïde perd tous ses points, il récupère automatiquement le point ayant la plus forte erreur résiduelle $D^2$ (évite la division par zéro `1 / count[c]`).
- **Ce que cela vérifie sur Rattle** :
  - La capacité du backend `-O3` de Rattle à **auto-vectoriser en AVX2** les réductions de distances euclidiennes carrées $\sum_{d=0}^{31} (x_{i,d} - \mu_{k,d})^2$ (le noyau fondamental du *clustering*, de la recherche vectorielle RAG/HNSW et des méthodes à noyaux).
- **Checksum déterministe** : `<iterations_convergence>:<inertie_wcss_x10>:<fnv1a_tailles_clusters_hex>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **760.4** | 755.7 | 778.2 | 10.34 | 14.72 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **7.030** | 6.998 | 7.366 | 0.156 | 155.83 | **108.2×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **5.520** | 5.439 | 5.807 | 0.149 | 2.89 | **137.8×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **7.811** | 7.745 | 8.373 | 0.263 | 1.02 | **97.3×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `5:6867249:4f9fa78ee6a1af65`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **ML — Clustering K-Means++** en **7.030 ms** contre **760.4 ms** pour Python pur — soit un gain de **108.2×**.
- **Python vs Rust (`-O3`)** : Rust exécute **ML — Clustering K-Means++** en **5.520 ms** contre **760.4 ms** pour Python — soit un facteur d'accélération de **137.8×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Rust devance Python+ de **1.27×** (5.520 ms vs 7.030 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **7.811 ms**, soit **97.3×** plus rapide que Python.
- **Rust vs Rattle** : Rust devance Rattle de **1.42×** (5.520 ms vs 7.811 ms).
- **Explication technique** : Les boucles internes de distance euclidienne L2 en dimension 32 (`K=16` centroïdes) sont hautement vectorisables en AVX2 : un terrain idéal pour comparer les backends SIMD de Rattle et LLVM sur du clustering géométrique.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex12_ml_kmeans.py`
- **Rust** : `Scripts/rust/src/bin/ex12_ml_kmeans.rs`
- **Rattle** : `Scripts/rattle/ex12_ml_kmeans/src/main.rt` (`BUILD.bazel`)
