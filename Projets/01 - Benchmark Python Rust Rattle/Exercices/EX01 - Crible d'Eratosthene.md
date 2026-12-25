---
type: exercice-benchmark
projet: LAB-01
exercice_id: EX01
titre: Crible d'Ératosthène
categorie: Boucles & Mémoire
statut: complet
parametres: "N = 5 000 000"
python_ms: 502.041
rust_ms: 16.029
rattle_ms: 18.865
python_min_ms: 499.46
rust_min_ms: 15.176
rattle_min_ms: 17.891
speedup_rust_vs_python: 31.32
speedup_rattle_vs_python: 26.61
speedup_rattle_vs_rust: 0.85
gagnant: Python+
checksum: "348513:838596693108"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-25
tags:
  - exo/s1-fondamentaux
  - lab
  - benchmark
  - exercice
  - cpu
  - memoire
serie: Série 1 — Fondamentaux
python_rss_mb: 14.48
rust_rss_mb: 6.9
rattle_rss_mb: 4.88
python_plus_ms: 14.262
python_plus_min_ms: 13.473
python_plus_rss_mb: 158.47
speedup_pyplus_vs_python: 35.2
speedup_rust_vs_pyplus: 0.89
speedup_rattle_vs_pyplus: 0.76
---

# 🔢 EX01 — Crible d'Ératosthène

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[00 - Dashboard Lab|Dashboard Lab]]

---

## 🎯 Description & Protocole

- **Objectif** : Identifier tous les nombres premiers inférieurs ou égaux à `N = 5 000 000` via un crible d'Ératosthène impératif classique sur un tableau d'octets (`bytearray` en Python, `Vec<u8>` en Rust et Rattle).
- **Algorithme identique** :
  1. Allocation d'un tableau de `N + 1` octets initialisé à `1` (avec indices `0` et `1` mis à `0`).
  2. Pour `p` de `2` jusqu'à `p * p <= N`, si `is_prime[p] == 1`, marquer les multiples `j = p * p, p * p + p, ... <= N` à `0` dans une boucle `while`.
  3. Compter le nombre total de nombres premiers (`count`) et calculer leur somme (`sum_primes`).
- **Ce qui est stressé** : Débit des boucles serrées, prédiction de branchement, accès mémoire non-contigus (cache L2/L3) et coût des vérifications de bornes (*bounds checks* : vérifiées à l'exécution en Rust / dialecte Rust, éliminables statiquement par contrat en Rattle pur).
- **Checksum déterministe** : `<count>:<sum_primes>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **502.0** | 499.5 | 518.2 | 7.763 | 14.48 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **14.26** | 13.47 | 16.71 | 1.313 | 158.47 | **35.2×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **16.03** | 15.18 | 17.71 | 0.951 | 6.90 | **31.3×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **18.86** | 17.89 | 21.07 | 1.208 | 4.88 | **26.6×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `348513:838596693108`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **Crible d'Ératosthène** en **14.26 ms** contre **502.0 ms** pour Python pur — soit un gain de **35.2×**.
- **Python vs Rust (`-O3`)** : Rust exécute **Crible d'Ératosthène** en **16.03 ms** contre **502.0 ms** pour Python — soit un facteur d'accélération de **31.3×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Python+ devance Rust de **1.12×** (14.26 ms vs 16.03 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **18.86 ms**, soit **26.6×** plus rapide que Python.
- **Rust vs Rattle** : Rust devance Rattle de **1.18×** (16.03 ms vs 18.86 ms).
- **Explication technique** : Le crible sollicite massivement les boucles simples et les écritures sur un `bytearray`/`Vec<u8>` de 5 Mo : le coût d'interprétation bytecode par itération de CPython explique l'écart majeur face au code natif x86-64.
<!-- BENCH_ANALYSIS_END -->

### Note spécifique à Rattle

En dialecte `#![dialect(Rust)]`, Rattle prouve automatiquement la sûreté mémoire avec des vérifications de bornes à l'exécution (comportement analogue à Rust). En **Rattle natif avec contrats `requires`/`ensures`**, la borne `j <= n` peut être prouvée statiquement dans AnTT pour supprimer totalement le *bounds check* dans la boucle interne sans compromettre la sûreté.

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex01_sieve.py`
- **Rust** : `Scripts/rust/src/bin/ex01_sieve.rs`
- **Rattle** : `Scripts/rattle/ex01_sieve/src/main.rt` (`BUILD.bazel`)
