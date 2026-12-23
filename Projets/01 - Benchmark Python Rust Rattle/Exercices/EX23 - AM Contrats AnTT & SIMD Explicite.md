---
type: exercice-benchmark
projet: LAB-01
serie: Série 5 — Angles Morts
exercice_id: EX23
titre: AM #3 — Rattle Pur : Contrats AnTT & SIMD Explicite
categorie: SIMD Explicite & Contrats Formels
statut: complet
parametres: "2048×32×16 · Simd<f64,4> + exp_faithful"
python_ms: 1083.773
rust_ms: 8.429
rattle_ms: 3.425
python_min_ms: 1074.415
rust_min_ms: 8.365
rattle_min_ms: 3.403
python_rss_mb: 12.69
rust_rss_mb: 3.34
rattle_rss_mb: 0.65
speedup_rust_vs_python: 128.58
speedup_rattle_vs_python: 316.43
speedup_rattle_vs_rust: 2.46
gagnant: Rattle
checksum: "222870:1154161"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-23
tags:
  - exo/s5-angles-morts
  - lab
  - benchmark
  - exercice
  - serie5
  - simd
  - contrats-formels
  - rattle-pur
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
| **Python (`3.14.4`)** | ✅ Mesuré | **1 083.8** | 1 074.4 | 1 110.2 | 14.84 | 12.69 | 1.0× (réf.) |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **8.429** | 8.365 | 8.817 | 0.180 | 3.34 | **128.6×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **3.425** | 3.403 | 3.793 | 0.169 | 0.65 | **316.4×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `222870:1154161`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-23)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python vs Rust (`-O3`)** : Rust exécute **AM #3 — Rattle Pur : Contrats AnTT & SIMD Explicite** en **8.429 ms** contre **1 083.8 ms** pour Python — soit un facteur d'accélération de **128.6×** en temps de calcul pur.
- **Python vs Rattle (`-O3`)** : Rattle termine en **3.425 ms**, soit **316.4×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **2.46×** (3.425 ms vs 8.429 ms).
- **Explication technique** : Vitrine du Rattle « pur » (`#![dialect(Rattle)]`) : élimination statique de 100 % des *bounds checks* par contrat AnTT `requires` (zéro `unsafe`) + vectorisation AVX2 explicite `Simd<f64, 4>` et `.exp_faithful()` face au code Rust stable auto-vectorisé.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex23_am_simd_contracts.py`
- **Rust** : `Scripts/rust/src/bin/ex23_am_simd_contracts.rs`
- **Rattle** : `Scripts/rattle/ex23_am_simd_contracts/src/main.rt` (`BUILD.bazel`)
