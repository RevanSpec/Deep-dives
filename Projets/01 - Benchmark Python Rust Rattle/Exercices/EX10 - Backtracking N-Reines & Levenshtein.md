---
type: exercice-benchmark
projet: LAB-01
serie: Série 2 — Complexes & Cas limites
exercice_id: EX10
titre: Backtracking N-Reines & Levenshtein Adversarial
categorie: Récursion & Prog. Dynamique
statut: complet
parametres: "Reines N=0..14 + DP 1200×1200"
python_ms: 7233.639
rust_ms: 230.684
rattle_ms: 232.152
python_min_ms: 7189.219
rust_min_ms: 226.577
rattle_min_ms: 225.257
speedup_rust_vs_python: 31.36
speedup_rattle_vs_python: 31.16
speedup_rattle_vs_rust: 0.99
gagnant: Rust
checksum: "11092:73712:365596:216:152"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-25
tags:
  - exo/s2-complexes
  - lab
  - benchmark
  - exercice
  - serie2
  - recursion
  - dp
  - cas-limites
python_rss_mb: 10.41
rust_rss_mb: 2.18
rattle_rss_mb: 0.38
python_plus_ms: 238.619
python_plus_min_ms: 237.576
python_plus_rss_mb: 155.56
speedup_pyplus_vs_python: 30.31
speedup_rust_vs_pyplus: 1.03
speedup_rattle_vs_pyplus: 1.03
---

# 🧩 EX10 — Backtracking Bitboard N-Reines & Levenshtein Adversarial

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[00 - Dashboard Lab|Dashboard Lab]]

---

## 🎯 Description & Cas limites testés

- **Partie 1 — Backtracking récursif profond par bitmasks (N-Reines exact)** :
  - Dénombrement exhaustif pour `N = 13` (`73 712` solutions) et **`N = 14` (`365 596` solutions, > 2,5 millions d'appels récursifs)** via isolation du bit de poids faible `avail & (-avail)`.
  - **Cas limites dégénérés** : `N = 0` (`1` solution vide), `N = 1` (`1`), `N = 2` (`0` — impossible), `N = 3` (`0` — impossible), `N = 8` (`92`).
  - Stresse la convention d'appel de fonctions récursives (sauvegarde de registres / frames de pile sur l'ABI vérifiée de Rattle vs LLVM vs pile d'appels Python).
- **Partie 2 — Programmation dynamique Wagner-Fischer (Levenshtein 2 lignes)** :
  - Séquence quasi-périodique mutée `1 200 × 1 200` octets ($1{,}44 \times 10^6$ cellules DP avec égalités diagonales adverses).
  - **Cas limites dégénérés** : chaîne vide vs chaîne vide (`0`), vide vs non-vide (`8`), séquences identiques (`0`), alphabets totalement disjoints (`200`).
- **Checksum déterministe** : `<q_edges>:<q13>:<q14>:<edge_dp_sum>:<main_edit_dist>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **7 233.6** | 7 189.2 | 7 491.5 | 120.3 | 10.41 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **238.6** | 237.6 | 244.2 | 2.904 | 155.56 | **30.3×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **230.7** | 226.6 | 232.9 | 2.508 | 2.18 | **31.4×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **232.2** | 225.3 | 244.0 | 7.055 | 0.38 | **31.2×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `11092:73712:365596:216:152`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **Backtracking N-Reines & Levenshtein** en **238.6 ms** contre **7 233.6 ms** pour Python pur — soit un gain de **30.3×**.
- **Python vs Rust (`-O3`)** : Rust exécute **Backtracking N-Reines & Levenshtein** en **230.7 ms** contre **7 233.6 ms** pour Python — soit un facteur d'accélération de **31.4×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Rust devance Python+ de **1.03×** (230.7 ms vs 238.6 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **232.2 ms**, soit **31.2×** plus rapide que Python.
- **Rust vs Rattle** : Rust devance Rattle de **1.01×** (230.7 ms vs 232.2 ms).
- **Explication technique** : N-Reines (`N=14`, >2,5 millions d'appels récursifs) teste directement le surcoût d'appel de fonction et de gestion de pile (ABI vérifiée Rattle vs LLVM vs frames Python), complété par une matrice DP Levenshtein 1200×1200 à fortes dépendances.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex10_backtrack_dp.py`
- **Rust** : `Scripts/rust/src/bin/ex10_backtrack_dp.rs`
- **Rattle** : `Scripts/rattle/ex10_backtrack_dp/src/main.rt` (`BUILD.bazel`)
