---
type: exercice-benchmark
projet: LAB-01
serie: Série 5 — Angles Morts
exercice_id: EX25
titre: AM #5 — Empreinte RAM (Max RSS), Fragmentation & P99
categorie: Mémoire, Allocateur & Latence P99
statut: complet
parametres: "12k objets · 1 500 ticks + purges"
python_ms: 212.646
rust_ms: 30.428
rattle_ms: 23.178
python_min_ms: 179.084
rust_min_ms: 25.584
rattle_min_ms: 21.136
python_rss_mb: 23.7
rust_rss_mb: 15.02
rattle_rss_mb: 18.17
speedup_rust_vs_python: 6.99
speedup_rattle_vs_python: 9.17
speedup_rattle_vs_rust: 1.31
gagnant: Rattle
checksum: "12403456:497cb715e7c32b0c"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-25
tags:
  - exo/s5-angles-morts
  - lab
  - benchmark
  - exercice
  - serie5
  - memoire
  - max-rss
  - latence-p99
python_plus_ms: 55.824
python_plus_min_ms: 35.366
python_plus_rss_mb: 168.99
speedup_pyplus_vs_python: 3.81
speedup_rust_vs_pyplus: 1.83
speedup_rattle_vs_pyplus: 2.41
---

# 🧠 EX25 — Angle Mort #5 : Empreinte Mémoire (`Max RSS`), Fragmentation & Latence Tail (`P99`)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[04 - Cartographie des Secteurs & Angles Morts (20 Exercices)|Cartographie & Angles Morts]]

---

## 🎯 Angle mort couvert & Ce qu'il teste

- **Angle mort #5** : Mesurer non seulement la médiane CPU, mais aussi **l'empreinte RAM réelle (`Max RSS` noyau Linux via `os.wait4`)** et la **distribution des latences par tick (`P50`, `P95`, `P99`, `Max` en µs)**.
- **Protocole** : Pool dynamique fragmenté de **`12 000` blocs de tailles hétérogènes** (`64` classes de `32 B` à `2 048 B`, ~`12 Mo` de charge utile vivante) soumis à **`1 500` ticks** (`40` remplacements aléatoires par tick + `10` purges/réallocations massives de `2 000` blocs). Compare directement le **Garbage Collector générationnel de Python**, **`glibc malloc` (Rust)** et **Mimalloc vérifié (Rattle)**.
- **Checksum déterministe** : `<total_live_bytes>:<fnv1a_live_slots_hex>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **212.6** | 179.1 | 244.1 | 25.02 | 23.70 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **55.82** | 35.37 | 65.54 | 11.40 | 168.99 | **3.81×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **30.43** | 25.58 | 40.15 | 5.455 | 15.02 | **6.99×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **23.18** | 21.14 | 26.93 | 2.713 | 18.17 | **9.17×** |

| Langage | P50 (µs) | P95 (µs) | P99 (µs) | Max (µs) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|
| **Python** | 82.80 | 159.90 | **291.60** | 4517.10 | 23.70 |
| **Python+** | 20.60 | 39.00 | **90.80** | 1703.90 | 168.99 |
| **Rust** | 11.40 | 18.30 | **58.20** | 944.90 | 15.02 |
| **Rattle** | 7.40 | 11.60 | **45.00** | 1179.40 | 18.17 |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `12403456:497cb715e7c32b0c`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **AM #5 — Empreinte RAM (Max RSS), Fragmentation & P99** en **55.82 ms** contre **212.6 ms** pour Python pur — soit un gain de **3.8×**.
- **Python vs Rust (`-O3`)** : Rust exécute **AM #5 — Empreinte RAM (Max RSS), Fragmentation & P99** en **30.43 ms** contre **212.6 ms** pour Python — soit un facteur d'accélération de **7.0×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Rust devance Python+ de **1.83×** (30.43 ms vs 55.82 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **23.18 ms**, soit **9.2×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.31×** (23.18 ms vs 30.43 ms).
- **Explication technique** : Stresse la fragmentation du tas (64 classes de tailles 32–2048 B, 12 000 objets vivants, 10 purges massives) afin de comparer l'empreinte `Max RSS` et la latence de queue `P99`/`Max` entre GC Python, `glibc malloc` (Rust) et **Mimalloc** (Rattle).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex25_am_memory_p99.py`
- **Rust** : `Scripts/rust/src/bin/ex25_am_memory_p99.rs`
- **Rattle** : `Scripts/rattle/ex25_am_memory_p99/src/main.rt` (`BUILD.bazel`)
