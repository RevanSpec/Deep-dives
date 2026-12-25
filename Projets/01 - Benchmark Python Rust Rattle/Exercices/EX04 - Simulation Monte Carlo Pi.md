---
type: exercice-benchmark
projet: LAB-01
exercice_id: EX04
titre: Simulation Monte Carlo Pi
categorie: Calcul CPU & PRNG
statut: complet
parametres: "N = 5 000 000 tirages"
python_ms: 4084.493
rust_ms: 19.902
rattle_ms: 31.625
python_min_ms: 4047.298
rust_min_ms: 19.791
rattle_min_ms: 31.264
speedup_rust_vs_python: 205.23
speedup_rattle_vs_python: 129.15
speedup_rattle_vs_rust: 0.63
gagnant: Python+
checksum: "3926861:3.141489"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-25
tags:
  - exo/s1-fondamentaux
  - lab
  - benchmark
  - exercice
  - cpu
  - prng
serie: Série 1 — Fondamentaux
python_rss_mb: 10.13
rust_rss_mb: 2.0
rattle_rss_mb: 0.38
python_plus_ms: 18.348
python_plus_min_ms: 18.244
python_plus_rss_mb: 153.83
speedup_pyplus_vs_python: 222.61
speedup_rust_vs_pyplus: 0.92
speedup_rattle_vs_pyplus: 0.58
---

# 🎯 EX04 — Simulation Monte Carlo ($\pi$)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[00 - Dashboard Lab|Dashboard Lab]]

---

## 🎯 Description & Protocole

- **Objectif** : Estimer la valeur de $\pi$ par méthode de Monte Carlo sur `N = 5 000 000` points tirés dans le carré unité $[0, 1)^2$.
- **Algorithme identique** :
  1. Générateur pseudo-aléatoire **Xorshift64*** (graine `0x2545F4914F6CDD1D`, multiplicateur `2685821657736338717`), strictement masqué sur 64 bits.
  2. Conversion exacte sur 53 bits de mantisse IEEE-754 : `(r >> 11) * (1.0 / 9007199254740992.0)`.
  3. Comptage des points satisfaisant `x * x + y * y <= 1.0`.
- **Ce qui est stressé** : Débit pur de l'ALU (décalages binaires, XOR, multiplications 64 bits), conversions `u64 → f64`, zéro allocation mémoire dans la boucle chaude.
- **Checksum déterministe** : `<inside_count>:<pi_6_decimales>` (bit-à-bit identique entre Python, Rust et Rattle).

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **4 084.5** | 4 047.3 | 4 214.7 | 67.25 | 10.13 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **18.35** | 18.24 | 19.55 | 0.551 | 153.83 | **222.6×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **19.90** | 19.79 | 25.04 | 2.310 | 2.00 | **205.2×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **31.62** | 31.26 | 33.37 | 0.855 | 0.38 | **129.2×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `3926861:3.141489`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **Simulation Monte Carlo Pi** en **18.35 ms** contre **4 084.5 ms** pour Python pur — soit un gain de **222.6×**.
- **Python vs Rust (`-O3`)** : Rust exécute **Simulation Monte Carlo Pi** en **19.90 ms** contre **4 084.5 ms** pour Python — soit un facteur d'accélération de **205.2×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Python+ devance Rust de **1.08×** (18.35 ms vs 19.90 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **31.62 ms**, soit **129.2×** plus rapide que Python.
- **Rust vs Rattle** : Rust devance Rattle de **1.59×** (19.90 ms vs 31.62 ms).
- **Explication technique** : Zéro allocation dans la boucle chaude : Xorshift64* + `x*x + y*y <= 1.0` s'exécutent entièrement dans les registres CPU en code compilé, alors que Python alloue des entiers arbitraires (`int`) à chaque décalage/multiplication 64 bits.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex04_montecarlo.py`
- **Rust** : `Scripts/rust/src/bin/ex04_montecarlo.rs`
- **Rattle** : `Scripts/rattle/ex04_montecarlo/src/main.rt` (`BUILD.bazel`)
