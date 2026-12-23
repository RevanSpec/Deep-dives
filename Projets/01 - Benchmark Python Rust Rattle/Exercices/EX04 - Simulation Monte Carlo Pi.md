---
type: exercice-benchmark
projet: LAB-01
exercice_id: EX04
titre: Simulation Monte Carlo Pi
categorie: Calcul CPU & PRNG
statut: complet
parametres: "N = 5 000 000 tirages"
python_ms: 4113.003
rust_ms: 19.852
rattle_ms: 31.417
python_min_ms: 4110.322
rust_min_ms: 19.698
rattle_min_ms: 31.204
speedup_rust_vs_python: 207.18
speedup_rattle_vs_python: 130.92
speedup_rattle_vs_rust: 0.63
gagnant: Rust
checksum: "3926861:3.141489"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-23
tags:
  - exo/s1-fondamentaux
  - lab
  - benchmark
  - exercice
  - cpu
  - prng
serie: Série 1 — Fondamentaux
python_rss_mb: 10.27
rust_rss_mb: 2.04
rattle_rss_mb: 0.38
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
| **Python (`3.14.4`)** | ✅ Mesuré | **4 113.0** | 4 110.3 | 4 389.9 | 124.2 | 10.27 | 1.0× (réf.) |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **19.85** | 19.70 | 20.32 | 0.245 | 2.04 | **207.2×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **31.42** | 31.20 | 31.79 | 0.257 | 0.38 | **130.9×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `3926861:3.141489`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-23)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python vs Rust (`-O3`)** : Rust exécute **Simulation Monte Carlo Pi** en **19.85 ms** contre **4 113.0 ms** pour Python — soit un facteur d'accélération de **207.2×** en temps de calcul pur.
- **Python vs Rattle (`-O3`)** : Rattle termine en **31.42 ms**, soit **130.9×** plus rapide que Python.
- **Rust vs Rattle** : Rust devance Rattle de **1.58×** (19.85 ms vs 31.42 ms).
- **Explication technique** : Zéro allocation dans la boucle chaude : Xorshift64* + `x*x + y*y <= 1.0` s'exécutent entièrement dans les registres CPU en code compilé, alors que Python alloue des entiers arbitraires (`int`) à chaque décalage/multiplication 64 bits.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex04_montecarlo.py`
- **Rust** : `Scripts/rust/src/bin/ex04_montecarlo.rs`
- **Rattle** : `Scripts/rattle/ex04_montecarlo/src/main.rt` (`BUILD.bazel`)
