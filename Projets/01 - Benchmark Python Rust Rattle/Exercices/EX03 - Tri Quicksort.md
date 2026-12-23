---
type: exercice-benchmark
projet: LAB-01
exercice_id: EX03
titre: Tri Quicksort itératif
categorie: Tri & Algorithmes
statut: complet
parametres: "N = 300 000 entiers u64"
python_ms: 403.074
rust_ms: 17.053
rattle_ms: 17.416
python_min_ms: 395.164
rust_min_ms: 16.84
rattle_min_ms: 17.316
speedup_rust_vs_python: 23.64
speedup_rattle_vs_python: 23.14
speedup_rattle_vs_rust: 0.98
gagnant: Rust
checksum: "1:6d1fb7a6b7f550e3"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-23
tags:
  - exo/s1-fondamentaux
  - lab
  - benchmark
  - exercice
  - tri
serie: Série 1 — Fondamentaux
python_rss_mb: 26.02
rust_rss_mb: 4.35
rattle_rss_mb: 2.4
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
| **Python (`3.14.4`)** | ✅ Mesuré | **403.1** | 395.2 | 410.5 | 6.464 | 26.02 | 1.0× (réf.) |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **17.05** | 16.84 | 17.27 | 0.207 | 4.35 | **23.6×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **17.42** | 17.32 | 17.59 | 0.099 | 2.40 | **23.1×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `1:6d1fb7a6b7f550e3`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-23)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python vs Rust (`-O3`)** : Rust exécute **Tri Quicksort itératif** en **17.05 ms** contre **403.1 ms** pour Python — soit un facteur d'accélération de **23.6×** en temps de calcul pur.
- **Python vs Rattle (`-O3`)** : Rattle termine en **17.42 ms**, soit **23.1×** plus rapide que Python.
- **Rust vs Rattle** : Rust devance Rattle de **1.02×** (17.05 ms vs 17.42 ms).
- **Explication technique** : L'algorithme Quicksort itératif étant implémenté à l'identique (sans `list.sort()` en C), on observe le vrai coût des comparaisons, swaps et indexations en Python pur face aux registres natifs et à l'inlining de Rust.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex03_sort.py`
- **Rust** : `Scripts/rust/src/bin/ex03_sort.rs`
- **Rattle** : `Scripts/rattle/ex03_sort/src/main.rt` (`BUILD.bazel`)
