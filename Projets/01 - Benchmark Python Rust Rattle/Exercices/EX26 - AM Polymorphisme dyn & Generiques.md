---
type: exercice-benchmark
projet: LAB-01
serie: Série 5 — Angles Morts
exercice_id: EX26
titre: AM #6 — Polymorphisme dyn Trait & Génériques Swift-Style
categorie: Abstractions, dyn & Génériques
statut: complet
parametres: "1,23M Box<dyn> + 600k génériques"
python_ms: 679.373
rust_ms: 10.346
rattle_ms: 13.441
python_min_ms: 663.151
rust_min_ms: 10.171
rattle_min_ms: 13.215
python_rss_mb: 10.98
rust_rss_mb: 2.17
rattle_rss_mb: 0.38
speedup_rust_vs_python: 65.67
speedup_rattle_vs_python: 50.54
speedup_rattle_vs_rust: 0.77
gagnant: Python+
checksum: "82965bfb0e216e82:6640cbf02579ad66"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-25
tags:
  - exo/s5-angles-morts
  - lab
  - benchmark
  - exercice
  - serie5
  - polymorphisme
  - dyn-trait
  - generiques
python_plus_ms: 8.795
python_plus_min_ms: 8.659
python_plus_rss_mb: 177.54
speedup_pyplus_vs_python: 77.25
speedup_rust_vs_pyplus: 0.85
speedup_rattle_vs_pyplus: 0.65
---

# 🧩 EX26 — Angle Mort #6 : Polymorphisme `Box<dyn Trait>` & Génériques *Swift-Style*

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[04 - Cartographie des Secteurs & Angles Morts (20 Exercices)|Cartographie & Angles Morts]]

---

## 🎯 Angle mort couvert & Ce qu'il teste

- **Angle mort #6** : Rattle représente `Box<dyn Trait>` comme une structure de bibliothèque à deux mots et compile les génériques à la manière de **Swift** (*witness tables* + spécialisation opportuniste en `-O3`), contrairement à la monomorphisation systématique de Rust.
- **Protocole en 2 phases** :
  1. **Dispatch dynamique (`1 228 800` appels virtuels)** : `2 048` instances mélangées de `8` implémentations concrètes de `Box<dyn Filter>` traversées par `600` flux (mauvaise prédiction de branchement indirect).
  2. **Pipelines génériques à 3 paramètres (`run_pipeline<A, B, C>`, `12` triplets × `50 000` itérations)** : mesure l'efficacité de la spécialisation des génériques `-O3` de Rattle face à la monomorphisation `rustc`.
- **Checksum déterministe** : `<dyn_hash_hex>:<gen_hash_hex>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **679.4** | 663.2 | 772.7 | 44.87 | 10.98 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **8.795** | 8.659 | 9.262 | 0.251 | 177.54 | **77.2×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **10.35** | 10.17 | 11.74 | 0.661 | 2.17 | **65.7×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **13.44** | 13.21 | 14.04 | 0.354 | 0.38 | **50.5×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `82965bfb0e216e82:6640cbf02579ad66`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **AM #6 — Polymorphisme dyn Trait & Génériques Swift-Style** en **8.795 ms** contre **679.4 ms** pour Python pur — soit un gain de **77.2×**.
- **Python vs Rust (`-O3`)** : Rust exécute **AM #6 — Polymorphisme dyn Trait & Génériques Swift-Style** en **10.35 ms** contre **679.4 ms** pour Python — soit un facteur d'accélération de **65.7×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Python+ devance Rust de **1.18×** (8.795 ms vs 10.35 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **13.44 ms**, soit **50.5×** plus rapide que Python.
- **Rust vs Rattle** : Rust devance Rattle de **1.30×** (10.35 ms vs 13.44 ms).
- **Explication technique** : Compare le coût à l'exécution des pointeurs épais `Box<dyn Trait>` à 2 mots et des génériques à la Swift (*witness tables* + spécialisation `-O3` de Rattle) face à la monomorphisation systématique de Rust et au dispatch dynamique Python.
<!-- BENCH_ANALYSIS_END -->

---

## ⏱️ Complément Angle Mort #6 — Temps de Compilation Incrémentale (`EX26`)

Mesuré après modification triviale dans `ex26_am_polymorphism_dyn` (~245 lignes avec `Box<dyn Filter>` + génériques) sous WSL2 Ubuntu-26.04 (caches chauds) :

| Toolchain / Mode | Temps de rebuild incrémental | Lecture |
|---|---:|---|
| **Rust `debug`** (`cargo build`) | **0,32 s** | Itération rapide sans optimisations |
| **Rattle `unproved-o3`** (`bazel build`, `-O3` sans preuve) | **0,41 s** | **7,6× plus rapide que Rust `-O3 LTO`** grâce à la compilation séparée des génériques ! |
| **Rust `release`** (`cargo build --release`, `-O3 fat-LTO`) | **3,11 s** | Coût élevé de la monomorphisation + LTO complet |
| **Rattle `proved-o3`** (`bazel build`, `-O3` + preuve AnTT) | **9,85 s** | Coût de la vérification formelle de bout en bout jusqu'aux octets x86-64 |

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex26_am_polymorphism_dyn.py`
- **Rust** : `Scripts/rust/src/bin/ex26_am_polymorphism_dyn.rs`
- **Rattle** : `Scripts/rattle/ex26_am_polymorphism_dyn/src/main.rt` (`BUILD.bazel`)
