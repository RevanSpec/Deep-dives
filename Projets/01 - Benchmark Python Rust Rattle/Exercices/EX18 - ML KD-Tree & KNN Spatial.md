---
type: exercice-benchmark
projet: LAB-01
serie: Série 4 — ML Avancé
exercice_id: EX18
titre: KD-Tree Spatial Exact + 5-NN Branch-and-Bound
categorie: ML — Spatial & Non-Paramétrique
statut: complet
parametres: "8 192 réf. × 2 000 req. (D=8, 5-NN)"
python_ms: 1309.204
rust_ms: 30.299
rattle_ms: 29.059
python_min_ms: 1286.437
rust_min_ms: 29.843
rattle_min_ms: 28.314
speedup_rust_vs_python: 43.21
speedup_rattle_vs_python: 45.05
speedup_rattle_vs_rust: 1.04
gagnant: Rattle
checksum: "2000:1351092:3247041"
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
  - kdtree
  - knn
python_rss_mb: 14.9
rust_rss_mb: 3.17
rattle_rss_mb: 1.15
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
| **Python (`3.14.4`)** | ✅ Mesuré | **1 309.2** | 1 286.4 | 1 318.2 | 12.06 | 14.90 | 1.0× (réf.) |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **30.30** | 29.84 | 30.97 | 0.406 | 3.17 | **43.2×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **29.06** | 28.31 | 30.07 | 0.697 | 1.15 | **45.1×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `2000:1351092:3247041`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-23)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python vs Rust (`-O3`)** : Rust exécute **ML — KD-Tree Spatial + 5-NN Exact** en **30.30 ms** contre **1 309.2 ms** pour Python — soit un facteur d'accélération de **43.2×** en temps de calcul pur.
- **Python vs Rattle (`-O3`)** : Rattle termine en **29.06 ms**, soit **45.1×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.04×** (29.06 ms vs 30.30 ms).
- **Explication technique** : La construction récursive du KD-Tree et l'élagage géométrique *Branch-and-Bound* mêlent partitionnements médians, sauts mémoire dans l'arbre et gestion d'une file bornée des 5 meilleurs voisins.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex18_ml_kdtree_knn.py`
- **Rust** : `Scripts/rust/src/bin/ex18_ml_kdtree_knn.rs`
- **Rattle** : `Scripts/rattle/ex18_ml_kdtree_knn/src/main.rt` (`BUILD.bazel`)
