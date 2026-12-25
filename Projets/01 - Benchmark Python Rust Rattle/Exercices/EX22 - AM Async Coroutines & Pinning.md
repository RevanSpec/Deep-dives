---
type: exercice-benchmark
projet: LAB-01
serie: Série 5 — Angles Morts
exercice_id: EX22
titre: AM #2 — Async, Coroutines & Pinning
categorie: Asynchronisme & Coroutines
statut: complet
parametres: "20 000 coroutines · 17 tours + cancel"
python_ms: 411.974
rust_ms: 2.455
rattle_ms: 2.583
python_min_ms: 390.623
rust_min_ms: 2.333
rattle_min_ms: 2.559
python_rss_mb: 45.81
rust_rss_mb: 3.96
rattle_rss_mb: 3.28
speedup_rust_vs_python: 167.81
speedup_rattle_vs_python: 159.49
speedup_rattle_vs_rust: 0.95
gagnant: Rust
checksum: "13000:7000:3cc05158757f1b78:943711bb21ca90a0"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-25
tags:
  - exo/s5-angles-morts
  - lab
  - benchmark
  - exercice
  - serie5
  - async
  - pinning
  - coroutines
python_plus_ms: 93.049
python_plus_min_ms: 92.046
python_plus_rss_mb: 20.97
speedup_pyplus_vs_python: 4.43
speedup_rust_vs_pyplus: 37.9
speedup_rattle_vs_pyplus: 36.02
---

# ⚡ EX22 — Angle Mort #2 : Asynchronisme, Coroutines & Pinning (`&pin mut`)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[04 - Cartographie des Secteurs & Angles Morts (20 Exercices)|Cartographie & Angles Morts]]

---

## 🎯 Angle mort couvert & Ce qu'il teste

- **Angle mort #2** : Rattle intègre le *pinning* au cœur du langage (`&pin mut T` et `PinBox<T>`, aliasés par `Pin<&mut T>` et `Pin<Box<T>>`) avec des machines à états `async`/`await` formellement vérifiées.
- **Protocole** : Ordonnancement coopératif de **`20 000` coroutines concurrentes** (`async fn` / `async def`), chacune conservant un **emprunt mutable sur son propre état local à travers `4` à `23` points `.await`** (`~330 000` commutations `Poll::Pending / Poll::Ready`), suivi de **l'annulation (`drop` / `cancel`) en plein vol des `7 000` tâches** dépassant `16` tours (`13 000` complétées + `7 000` annulées).
  - **Python** : véritable boucle événementielle `asyncio` (`create_task`, `await asyncio.sleep(0)`, `task.cancel()`).
  - **Rust & Rattle** : `Vec<Pin<Box<dyn Future<Output = u64>>>>` + `Waker::noop()` + `drop(tasks)`.
- **Checksum déterministe** : `<completed>:<cancelled>:<total_sum_hex>:<total_xor_hex>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **412.0** | 390.6 | 435.6 | 16.48 | 45.81 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **93.05** | 92.05 | 99.89 | 3.197 | 20.97 | **4.43×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **2.455** | 2.333 | 2.486 | 0.067 | 3.96 | **167.8×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **2.583** | 2.559 | 2.675 | 0.050 | 3.28 | **159.5×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `13000:7000:3cc05158757f1b78:943711bb21ca90a0`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **AM #2 — Async, Coroutines & Pinning** en **93.05 ms** contre **412.0 ms** pour Python pur — soit un gain de **4.4×**.
- **Python vs Rust (`-O3`)** : Rust exécute **AM #2 — Async, Coroutines & Pinning** en **2.455 ms** contre **412.0 ms** pour Python — soit un facteur d'accélération de **167.8×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Rust devance Python+ de **37.90×** (2.455 ms vs 93.05 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **2.583 ms**, soit **159.5×** plus rapide que Python.
- **Rust vs Rattle** : Rust devance Rattle de **1.05×** (2.455 ms vs 2.583 ms).
- **Explication technique** : Mesure l'ordonnancement de 20 000 coroutines auto-empruntées (`Pin<Box<dyn Future>>` / `&pin mut` natif en Rattle vs `asyncio` Python) avec ~330 000 transitions `Poll` et annulation (`Drop`) de 7 000 tâches en plein vol.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex22_am_async_pin.py`
- **Rust** : `Scripts/rust/src/bin/ex22_am_async_pin.rs`
- **Rattle** : `Scripts/rattle/ex22_am_async_pin/src/main.rt` (`BUILD.bazel`)
