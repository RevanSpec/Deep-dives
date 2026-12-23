---
type: exercice-benchmark
projet: LAB-01
serie: Série 5 — Angles Morts
exercice_id: EX22
titre: AM #2 — Async, Coroutines & Pinning
categorie: Asynchronisme & Coroutines
statut: complet
parametres: "20 000 coroutines · 17 tours + cancel"
python_ms: 410.922
rust_ms: 2.386
rattle_ms: 3.005
python_min_ms: 395.948
rust_min_ms: 2.37
rattle_min_ms: 2.741
python_rss_mb: 46.07
rust_rss_mb: 3.88
rattle_rss_mb: 3.27
speedup_rust_vs_python: 172.22
speedup_rattle_vs_python: 136.75
speedup_rattle_vs_rust: 0.79
gagnant: Rust
checksum: "13000:7000:3cc05158757f1b78:943711bb21ca90a0"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-23
tags:
  - exo/s5-angles-morts
  - lab
  - benchmark
  - exercice
  - serie5
  - async
  - pinning
  - coroutines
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
| **Python (`3.14.4`)** | ✅ Mesuré | **410.9** | 395.9 | 430.4 | 12.70 | 46.07 | 1.0× (réf.) |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **2.386** | 2.370 | 2.551 | 0.076 | 3.88 | **172.2×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **3.005** | 2.741 | 3.245 | 0.210 | 3.27 | **136.7×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `13000:7000:3cc05158757f1b78:943711bb21ca90a0`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-23)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python vs Rust (`-O3`)** : Rust exécute **AM #2 — Async, Coroutines & Pinning** en **2.386 ms** contre **410.9 ms** pour Python — soit un facteur d'accélération de **172.2×** en temps de calcul pur.
- **Python vs Rattle (`-O3`)** : Rattle termine en **3.005 ms**, soit **136.7×** plus rapide que Python.
- **Rust vs Rattle** : Rust devance Rattle de **1.26×** (2.386 ms vs 3.005 ms).
- **Explication technique** : Mesure l'ordonnancement de 20 000 coroutines auto-empruntées (`Pin<Box<dyn Future>>` / `&pin mut` natif en Rattle vs `asyncio` Python) avec ~330 000 transitions `Poll` et annulation (`Drop`) de 7 000 tâches en plein vol.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex22_am_async_pin.py`
- **Rust** : `Scripts/rust/src/bin/ex22_am_async_pin.rs`
- **Rattle** : `Scripts/rattle/ex22_am_async_pin/src/main.rt` (`BUILD.bazel`)
