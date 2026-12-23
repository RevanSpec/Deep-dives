---
type: exercice-benchmark
projet: LAB-01
serie: Série 2 — Complexes & Cas limites
exercice_id: EX10
titre: Backtracking N-Reines & Levenshtein Adversarial
categorie: Récursion & Prog. Dynamique
statut: complet
parametres: "Reines N=0..14 + DP 1200×1200"
python_ms: 7227.509
rust_ms: 227.754
rattle_ms: 226.167
python_min_ms: 7135.281
rust_min_ms: 225.85
rattle_min_ms: 223.867
speedup_rust_vs_python: 31.73
speedup_rattle_vs_python: 31.96
speedup_rattle_vs_rust: 1.01
gagnant: Rattle
checksum: "11092:73712:365596:216:152"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-23
tags:
  - exo/s2-complexes
  - lab
  - benchmark
  - exercice
  - serie2
  - recursion
  - dp
  - cas-limites
python_rss_mb: 10.36
rust_rss_mb: 2.18
rattle_rss_mb: 0.38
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
| **Python (`3.14.4`)** | ✅ Mesuré | **7 227.5** | 7 135.3 | 7 363.8 | 106.2 | 10.36 | 1.0× (réf.) |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **227.8** | 225.8 | 228.2 | 0.917 | 2.18 | **31.7×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **226.2** | 223.9 | 228.2 | 1.776 | 0.38 | **32.0×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `11092:73712:365596:216:152`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-23)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python vs Rust (`-O3`)** : Rust exécute **Backtracking N-Reines & Levenshtein** en **227.8 ms** contre **7 227.5 ms** pour Python — soit un facteur d'accélération de **31.7×** en temps de calcul pur.
- **Python vs Rattle (`-O3`)** : Rattle termine en **226.2 ms**, soit **32.0×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.01×** (226.2 ms vs 227.8 ms).
- **Explication technique** : N-Reines (`N=14`, >2,5 millions d'appels récursifs) teste directement le surcoût d'appel de fonction et de gestion de pile (ABI vérifiée Rattle vs LLVM vs frames Python), complété par une matrice DP Levenshtein 1200×1200 à fortes dépendances.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex10_backtrack_dp.py`
- **Rust** : `Scripts/rust/src/bin/ex10_backtrack_dp.rs`
- **Rattle** : `Scripts/rattle/ex10_backtrack_dp/src/main.rt` (`BUILD.bazel`)
