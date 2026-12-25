---
type: exercice-benchmark
projet: LAB-01
serie: Série 4 — ML Avancé
exercice_id: EX18
titre: KD-Tree Spatial Exact + 5-NN Branch-and-Bound
categorie: ML — Spatial & Non-Paramétrique
statut: complet
parametres: "8 192 réf. × 2 000 req. (D=8, 5-NN)"
python_ms: 1376.132
rust_ms: 30.412
rattle_ms: 28.537
python_min_ms: 1333.566
rust_min_ms: 29.924
rattle_min_ms: 28.295
speedup_rust_vs_python: 45.25
speedup_rattle_vs_python: 48.22
speedup_rattle_vs_rust: 1.07
gagnant: Rattle
checksum: "2000:1351092:3247041"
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
  - kdtree
  - knn
python_rss_mb: 14.77
rust_rss_mb: 3.14
rattle_rss_mb: 1.13
python_plus_ms: 28.576
python_plus_min_ms: 28.075
python_plus_rss_mb: 155.95
speedup_pyplus_vs_python: 48.16
speedup_rust_vs_pyplus: 0.94
speedup_rattle_vs_pyplus: 1.0
---

# 🧭 EX18 — Machine Learning : KD-Tree Spatial + Classification `5-NN` (`Branch-and-Bound`)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[03 - Analyse Rattle pour le Machine Learning|Analyse Rattle & ML]]

---

## 🎯 Algorithme ML & Ce qu'il teste sur Rattle

- **Algorithme (1 exo = 1 algo)** : Construction récursive d'un **KD-Tree équilibré** en dimension `D = 8` sur `8 192` points étiquetés (`5` classes), suivie de `2 000` requêtes exactes des **`K = 5` plus proches voisins** par parcours *Branch-and-Bound* (élagage géométrique d'un demi-espace dès que $(q_a - p_a)^2 \ge d_{K}^2$).
- **Ce que cela vérifie sur Rattle** :
  - Combinaison de **partitionnements médians récursifs**, d'accès mémoire non-contigus guidés par un arbre spatial, d'une pile de parcours dynamique et du maintien d'une fenêtre triée fixe `[(f64, usize); 5]` en pile. Le compteur `total_visited_nodes` prouve que les 3 langages élaguent **exactement les mêmes sous-arbres** au nœud près !
- **Checksum déterministe** : `<requetes_bien_classees>:<noeuds_visites_totaux>:<somme_distances_top5_x100>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **1 376.1** | 1 333.6 | 1 469.5 | 59.44 | 14.77 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **28.58** | 28.07 | 30.24 | 1.079 | 155.95 | **48.2×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **30.41** | 29.92 | 32.30 | 0.940 | 3.14 | **45.2×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **28.54** | 28.30 | 28.81 | 0.201 | 1.13 | **48.2×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `2000:1351092:3247041`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **ML — KD-Tree Spatial + 5-NN Exact** en **28.58 ms** contre **1 376.1 ms** pour Python pur — soit un gain de **48.2×**.
- **Python vs Rust (`-O3`)** : Rust exécute **ML — KD-Tree Spatial + 5-NN Exact** en **30.41 ms** contre **1 376.1 ms** pour Python — soit un facteur d'accélération de **45.2×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Python+ devance Rust de **1.06×** (28.58 ms vs 30.41 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **28.54 ms**, soit **48.2×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.07×** (28.54 ms vs 30.41 ms).
- **Explication technique** : La construction récursive du KD-Tree et l'élagage géométrique *Branch-and-Bound* mêlent partitionnements médians, sauts mémoire dans l'arbre et gestion d'une file bornée des 5 meilleurs voisins.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex18_ml_kdtree_knn.py`
- **Rust** : `Scripts/rust/src/bin/ex18_ml_kdtree_knn.rs`
- **Rattle** : `Scripts/rattle/ex18_ml_kdtree_knn/src/main.rt` (`BUILD.bazel`)
