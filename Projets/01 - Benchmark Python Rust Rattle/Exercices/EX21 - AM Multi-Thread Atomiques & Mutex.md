---
type: exercice-benchmark
projet: LAB-01
serie: Série 5 — Angles Morts
exercice_id: EX21
titre: AM #1 — Multi-Thread, Atomiques & Contention Mutex
categorie: Concurrence & Multi-Thread
statut: complet
parametres: "8 threads · 4M CPU + 200k locks"
python_ms: 4935.399
rust_ms: 22.868
rattle_ms: 11.817
python_min_ms: 4906.719
rust_min_ms: 20.031
rattle_min_ms: 11.0
python_rss_mb: 14.57
rust_rss_mb: 2.28
rattle_rss_mb: 0.38
speedup_rust_vs_python: 215.82
speedup_rattle_vs_python: 417.65
speedup_rattle_vs_rust: 1.94
gagnant: Rattle
checksum: "3140744:200000:1000000:1000000:1000000:1000000:1cbd0611fe951537"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-23
tags:
  - exo/s5-angles-morts
  - lab
  - benchmark
  - exercice
  - serie5
  - multithread
  - mutex
  - atomics
---

# 🧵 EX21 — Angle Mort #1 : Parallélisme Multi-Thread, Atomiques & Contention `Mutex`

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[04 - Cartographie des Secteurs & Angles Morts (20 Exercices)|Cartographie & Angles Morts]]

---

## 🎯 Angle mort couvert & Ce qu'il teste

- **Angle mort #1** : Tous les exercices `EX01` → `EX20` tournaient sur **1 seul thread**. `EX21` mobilise **8 threads concurrents** en 2 phases :
  1. **Phase A (CPU parallèle pur — 8 threads)** : `8 × 500 000 = 4 000 000` itérations SplitMix64 + Monte Carlo + mixage 64 bits. Expose frontalement le **GIL de CPython** face au vrai parallélisme multi-cœurs de Rust et Rattle (`std::thread::scope`).
  2. **Phase B (Contention réelle & Atomiques — 8 threads)** : `200 000` transferts concurrents entre `4` comptes protégés par `Mutex` (verrouillage hiérarchique strict `lo < hi` sans deadlock) + compteur atomique partagé `AtomicU64::fetch_add(1, Ordering::Relaxed)` (traité sous le modèle mémoire formel x86-TSO en Rattle).
- **Checksum déterministe** : `<total_hits>:<ops_count>:<b0>:<b1>:<b2>:<b3>:<total_mix_hex>` — somme invariante et soldes finaux commutatifs 100 % indépendants de l'entrelacement des threads.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **4 935.4** | 4 906.7 | 4 982.8 | 27.46 | 14.57 | 1.0× (réf.) |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **22.87** | 20.03 | 24.42 | 1.662 | 2.28 | **215.8×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **11.82** | 11.00 | 13.83 | 1.070 | 0.38 | **417.7×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `3140744:200000:1000000:1000000:1000000:1000000:1cbd0611fe951537`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-23)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python vs Rust (`-O3`)** : Rust exécute **AM #1 — Multi-Thread, Atomiques & Contention Mutex** en **22.87 ms** contre **4 935.4 ms** pour Python — soit un facteur d'accélération de **215.8×** en temps de calcul pur.
- **Python vs Rattle (`-O3`)** : Rattle termine en **11.82 ms**, soit **417.7×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.94×** (11.82 ms vs 22.87 ms).
- **Explication technique** : Expose frontalement le GIL de CPython face au vrai parallélisme 8 threads natif de Rust et Rattle, puis mesure le coût réel des `Mutex` futex sous forte contention hiérarchique et des atomiques `Relaxed` (modèle formel x86-TSO en Rattle).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex21_am_multithread.py`
- **Rust** : `Scripts/rust/src/bin/ex21_am_multithread.rs`
- **Rattle** : `Scripts/rattle/ex21_am_multithread/src/main.rt` (`BUILD.bazel`)
