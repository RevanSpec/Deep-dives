---
type: exercice-benchmark
projet: LAB-01
serie: Série 5 — Angles Morts
exercice_id: EX23
titre: AM #3 — Rattle Pur : Contrats AnTT & SIMD Explicite
categorie: SIMD Explicite & Contrats Formels
statut: complet
parametres: "2048×32×16 · Simd<f64,4> + exp_faithful"
python_ms: 1085.083
rust_ms: 8.389
rattle_ms: 3.496
python_min_ms: 1075.549
rust_min_ms: 8.218
rattle_min_ms: 3.407
python_rss_mb: 12.77
rust_rss_mb: 3.31
rattle_rss_mb: 0.65
speedup_rust_vs_python: 129.35
speedup_rattle_vs_python: 310.38
speedup_rattle_vs_rust: 2.4
gagnant: Rattle
checksum: "222870:1154161"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-25
tags:
  - exo/s5-angles-morts
  - lab
  - benchmark
  - exercice
  - serie5
  - simd
  - contrats-formels
  - rattle-pur
python_plus_ms: 7.385
python_plus_min_ms: 6.791
python_plus_rss_mb: 156.44
speedup_pyplus_vs_python: 146.93
speedup_rust_vs_pyplus: 0.88
speedup_rattle_vs_pyplus: 2.11
---

# 🎛️ EX23 — Angle Mort #3 : Rattle « Pur » (`requires` AnTT) & SIMD Explicite (`Simd<f64, 4>`)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[04 - Cartographie des Secteurs & Angles Morts (20 Exercices)|Cartographie & Angles Morts]]

---

## 🎯 Angle mort couvert & Ce qu'il teste

- **Angle mort #3** : Tous les exercices `EX01`–`EX20` utilisaient `#![dialect(Rust)]` (qui conserve des *bounds checks* dynamiques et dépend de l'auto-vectorisation).
- **Ce que `EX23` teste** : On reprend précisément le profil numérique où Rust/LLVM battait Rattle (`EX12 K-Means++` / réductions courtes `D = 32` sur `2 048` vecteurs × `16` centroïdes × `15` passes + `491 520` évaluations RBF `exp(-γ·d²)`), mais en activant les **deux armes natives exclusives de Rattle** dans un sous-module `#![dialect(Rattle)]` :
  1. **Contrat formel `requires { bx + 32 ≤ length x.now × bc + 32 ≤ length c.now }`** : AnTT prouve statiquement l'absence de débordement sur les 64 lectures de tranches -> **zéro *bounds check* à l'exécution et zéro `unsafe` !**
  2. **SIMD explicite stabilisé `std::simd::Simd<f64, 4>` + `.exp_faithful()`** (non encore stabilisé en Rust `1.100.1` stable, qui utilise donc une boucle scalaire déroulée par 4 + `f64::exp()`).
- **Checksum déterministe** : `<argmin_sum>:<quant_rbf_score_x100>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **1 085.1** | 1 075.5 | 1 090.3 | 6.116 | 12.77 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **7.385** | 6.791 | 7.789 | 0.387 | 156.44 | **146.9×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **8.389** | 8.218 | 8.616 | 0.159 | 3.31 | **129.3×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **3.496** | 3.407 | 3.777 | 0.140 | 0.65 | **310.4×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `222870:1154161`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **AM #3 — Rattle Pur : Contrats AnTT & SIMD Explicite** en **7.385 ms** contre **1 085.1 ms** pour Python pur — soit un gain de **146.9×**.
- **Python vs Rust (`-O3`)** : Rust exécute **AM #3 — Rattle Pur : Contrats AnTT & SIMD Explicite** en **8.389 ms** contre **1 085.1 ms** pour Python — soit un facteur d'accélération de **129.3×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Python+ devance Rust de **1.14×** (7.385 ms vs 8.389 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **3.496 ms**, soit **310.4×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **2.40×** (3.496 ms vs 8.389 ms).
- **Explication technique** : Vitrine du Rattle « pur » (`#![dialect(Rattle)]`) : élimination statique de 100 % des *bounds checks* par contrat AnTT `requires` (zéro `unsafe`) + vectorisation AVX2 explicite `Simd<f64, 4>` et `.exp_faithful()` face au code Rust stable auto-vectorisé.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex23_am_simd_contracts.py`
- **Rust** : `Scripts/rust/src/bin/ex23_am_simd_contracts.rs`
- **Rattle** : `Scripts/rattle/ex23_am_simd_contracts/src/main.rt` (`BUILD.bazel`)
