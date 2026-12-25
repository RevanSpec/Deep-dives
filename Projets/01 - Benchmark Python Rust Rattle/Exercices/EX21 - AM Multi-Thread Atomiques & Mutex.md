---
type: exercice-benchmark
projet: LAB-01
serie: Série 5 — Angles Morts
exercice_id: EX21
titre: AM #1 — Multi-Thread, Atomiques & Contention Mutex
categorie: Concurrence & Multi-Thread
statut: complet
parametres: "8 threads · 4M CPU + 200k locks"
python_ms: 4889.26
rust_ms: 22.503
rattle_ms: 10.938
python_min_ms: 4850.796
rust_min_ms: 17.99
rattle_min_ms: 10.907
python_rss_mb: 14.59
rust_rss_mb: 2.38
rattle_rss_mb: 0.38
speedup_rust_vs_python: 217.27
speedup_rattle_vs_python: 447.0
speedup_rattle_vs_rust: 2.06
gagnant: Rattle
checksum: "3140744:200000:1000000:1000000:1000000:1000000:1cbd0611fe951537"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-25
tags:
  - exo/s5-angles-morts
  - lab
  - benchmark
  - exercice
  - serie5
  - multithread
  - mutex
  - atomics
python_plus_ms: 101.85
python_plus_min_ms: 100.399
python_plus_rss_mb: 154.14
speedup_pyplus_vs_python: 48.0
speedup_rust_vs_pyplus: 4.53
speedup_rattle_vs_pyplus: 9.31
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
| **Python (`3.14.4`)** | ✅ Mesuré | **4 889.3** | 4 850.8 | 5 100.7 | 98.64 | 14.59 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **101.8** | 100.4 | 104.2 | 1.505 | 154.14 | **48.0×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **22.50** | 17.99 | 23.59 | 2.182 | 2.38 | **217.3×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **10.94** | 10.91 | 11.37 | 0.212 | 0.38 | **447.0×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `3140744:200000:1000000:1000000:1000000:1000000:1cbd0611fe951537`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **AM #1 — Multi-Thread, Atomiques & Contention Mutex** en **101.8 ms** contre **4 889.3 ms** pour Python pur — soit un gain de **48.0×**.
- **Python vs Rust (`-O3`)** : Rust exécute **AM #1 — Multi-Thread, Atomiques & Contention Mutex** en **22.50 ms** contre **4 889.3 ms** pour Python — soit un facteur d'accélération de **217.3×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Rust devance Python+ de **4.53×** (22.50 ms vs 101.8 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **10.94 ms**, soit **447.0×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **2.06×** (10.94 ms vs 22.50 ms).
- **Explication technique** : Expose frontalement le GIL de CPython face au vrai parallélisme 8 threads natif de Rust et Rattle, puis mesure le coût réel des `Mutex` futex sous forte contention hiérarchique et des atomiques `Relaxed` (modèle formel x86-TSO en Rattle).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex21_am_multithread.py`
- **Rust** : `Scripts/rust/src/bin/ex21_am_multithread.rs`
- **Rattle** : `Scripts/rattle/ex21_am_multithread/src/main.rt` (`BUILD.bazel`)
