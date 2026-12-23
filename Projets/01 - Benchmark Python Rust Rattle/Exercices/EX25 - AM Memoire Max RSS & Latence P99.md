---
type: exercice-benchmark
projet: LAB-01
serie: Série 5 — Angles Morts
exercice_id: EX25
titre: AM #5 — Empreinte RAM (Max RSS), Fragmentation & P99
categorie: Mémoire, Allocateur & Latence P99
statut: complet
parametres: "12k objets · 1 500 ticks + purges"
python_ms: 177.466
rust_ms: 17.548
rattle_ms: 11.657
python_min_ms: 166.173
rust_min_ms: 17.2
rattle_min_ms: 10.76
python_rss_mb: 23.64
rust_rss_mb: 14.84
rattle_rss_mb: 18.19
speedup_rust_vs_python: 10.11
speedup_rattle_vs_python: 15.22
speedup_rattle_vs_rust: 1.51
gagnant: Rattle
checksum: "12403456:497cb715e7c32b0c"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-23
tags:
  - exo/s5-angles-morts
  - lab
  - benchmark
  - exercice
  - serie5
  - memoire
  - max-rss
  - latence-p99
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
| **Python (`3.14.4`)** | ✅ Mesuré | **177.5** | 166.2 | 184.2 | 7.034 | 23.64 | 1.0× (réf.) |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **17.55** | 17.20 | 18.84 | 0.637 | 14.84 | **10.1×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **11.66** | 10.76 | 13.68 | 1.297 | 18.19 | **15.2×** |

| Langage | P50 (µs) | P95 (µs) | P99 (µs) | Max (µs) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|
| **Python** | 74.50 | 121.40 | **202.50** | 3645.10 | 23.64 |
| **Rust** | 5.90 | 9.50 | **28.00** | 453.70 | 14.84 |
| **Rattle** | 3.70 | 6.00 | **24.70** | 325.30 | 18.19 |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `12403456:497cb715e7c32b0c`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-23)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python vs Rust (`-O3`)** : Rust exécute **AM #5 — Empreinte RAM (Max RSS), Fragmentation & P99** en **17.55 ms** contre **177.5 ms** pour Python — soit un facteur d'accélération de **10.1×** en temps de calcul pur.
- **Python vs Rattle (`-O3`)** : Rattle termine en **11.66 ms**, soit **15.2×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.51×** (11.66 ms vs 17.55 ms).
- **Explication technique** : Stresse la fragmentation du tas (64 classes de tailles 32–2048 B, 12 000 objets vivants, 10 purges massives) afin de comparer l'empreinte `Max RSS` et la latence de queue `P99`/`Max` entre GC Python, `glibc malloc` (Rust) et **Mimalloc** (Rattle).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex25_am_memory_p99.py`
- **Rust** : `Scripts/rust/src/bin/ex25_am_memory_p99.rs`
- **Rattle** : `Scripts/rattle/ex25_am_memory_p99/src/main.rt` (`BUILD.bazel`)
