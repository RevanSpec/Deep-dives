---
type: exercice-benchmark
projet: LAB-01
exercice_id: EX03
titre: Tri Quicksort itératif
categorie: Tri & Algorithmes
statut: complet
parametres: "N = 300 000 entiers u64"
python_ms: 412.791
rust_ms: 17.137
rattle_ms: 17.426
python_min_ms: 395.826
rust_min_ms: 16.973
rattle_min_ms: 17.395
speedup_rust_vs_python: 24.09
speedup_rattle_vs_python: 23.69
speedup_rattle_vs_rust: 0.98
gagnant: Rust
checksum: "1:6d1fb7a6b7f550e3"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-25
tags:
  - exo/s1-fondamentaux
  - lab
  - benchmark
  - exercice
  - tri
serie: Série 1 — Fondamentaux
python_rss_mb: 25.86
rust_rss_mb: 4.39
rattle_rss_mb: 2.4
python_plus_ms: 19.354
python_plus_min_ms: 19.137
python_plus_rss_mb: 156.42
speedup_pyplus_vs_python: 21.33
speedup_rust_vs_pyplus: 1.13
speedup_rattle_vs_pyplus: 1.11
---

# 🔀 EX03 — Tri Quicksort itératif (`u64`)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[00 - Dashboard Lab|Dashboard Lab]]

---

## 🎯 Description & Protocole

- **Objectif** : Trier en place un tableau de `N = 300 000` entiers non signés 64 bits générés de manière déterministe via le même générateur **SplitMix64** (graine `0x9E3779B97F4A7C15`).
- **Algorithme identique** :
  - Quicksort **itératif** (pile explicite `(lo, hi)` pour éviter toute dépendance à la profondeur de pile), pivot médiane-de-trois (*Hoare partition*), bascule sur tri par insertion pour les sous-tableaux de taille ≤ 16.
  - Implémentation explicite dans les 3 langages (et non `list.sort()` qui appellerait Timsort en C sous Python) afin de mesurer réellement le langage lui-même.
- **Ce qui est stressé** : Branchements imprévisibles (*branch mispredictions*), échanges mémoire aléatoires, comparaisons d'entiers 64 bits et gestion d'une pile dynamique.
- **Checksum déterministe** : Vérification stricte de l'ordre croissant (`sorted=1`) + empreinte polynomiale 64 bits de l'ensemble du tableau trié (`1:<hash_hex>`).

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **412.8** | 395.8 | 454.3 | 22.52 | 25.86 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **19.35** | 19.14 | 19.42 | 0.114 | 156.42 | **21.3×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **17.14** | 16.97 | 18.09 | 0.452 | 4.39 | **24.1×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **17.43** | 17.39 | 17.61 | 0.091 | 2.40 | **23.7×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `1:6d1fb7a6b7f550e3`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **Tri Quicksort itératif** en **19.35 ms** contre **412.8 ms** pour Python pur — soit un gain de **21.3×**.
- **Python vs Rust (`-O3`)** : Rust exécute **Tri Quicksort itératif** en **17.14 ms** contre **412.8 ms** pour Python — soit un facteur d'accélération de **24.1×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Rust devance Python+ de **1.13×** (17.14 ms vs 19.35 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **17.43 ms**, soit **23.7×** plus rapide que Python.
- **Rust vs Rattle** : Rust devance Rattle de **1.02×** (17.14 ms vs 17.43 ms).
- **Explication technique** : L'algorithme Quicksort itératif étant implémenté à l'identique (sans `list.sort()` en C), on observe le vrai coût des comparaisons, swaps et indexations en Python pur face aux registres natifs et à l'inlining de Rust.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex03_sort.py`
- **Rust** : `Scripts/rust/src/bin/ex03_sort.rs`
- **Rattle** : `Scripts/rattle/ex03_sort/src/main.rt` (`BUILD.bazel`)
