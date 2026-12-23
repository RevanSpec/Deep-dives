---
type: exercice-benchmark
projet: LAB-01
exercice_id: EX02
titre: Multiplication de Matrices (f64)
categorie: Calcul Flottant
statut: complet
parametres: "N = 256 (256 × 256 f64)"
python_ms: 1100.941
rust_ms: 5.279
rattle_ms: 4.437
python_min_ms: 1026.369
rust_min_ms: 4.852
rattle_min_ms: 3.905
speedup_rust_vs_python: 208.55
speedup_rattle_vs_python: 248.13
speedup_rattle_vs_rust: 1.19
gagnant: Rattle
checksum: 14173191297
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-23
tags:
  - exo/s1-fondamentaux
  - lab
  - benchmark
  - exercice
  - flottants
  - simd
serie: Série 1 — Fondamentaux
python_rss_mb: 17.39
rust_rss_mb: 3.64
rattle_rss_mb: 1.63
---

# 🧮 EX02 — Multiplication de Matrices denses (`f64`)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[00 - Dashboard Lab|Dashboard Lab]]

---

## 🎯 Description & Protocole

- **Objectif** : Multiplier deux matrices denses carrées `A` et `B` de taille `256 × 256` en virgule flottante double précision (`f64` / `float` IEEE-754) stockées en tableau plat 1D (`N * N`).
- **Algorithme identique** :
  1. Initialisation déterministe : `A[i*N + j] = ((i * 31 + j * 17) % 97) * 0.01` et `B[i*N + j] = ((i * 13 + j * 29) % 89) * 0.01`.
  2. Triple boucle dans l'ordre **cache-friendly `i → k → j`** (parcours contigu de la ligne `k` de `B` et de la ligne `i` de `C`, soit $256^3 = 16\,777\,216$ opérations *multiply-add*).
  3. Calcul d'une somme pondérée `sum(C[idx] * ((idx % 7) + 1))` arrondie au millième entier (`round(weighted * 1000.0)`).
- **Ce qui est stressé** : Arithmétique flottante `f64`, auto-vectorisation SIMD (AVX2 dans LLVM O3 vs backend O3 de Rattle) et surcoût du *boxing* des `float` en Python pur.
- **Checksum déterministe** : `<weighted_sum_milli>` (identique entre les 3 langages).

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **1 100.9** | 1 026.4 | 1 253.2 | 92.33 | 17.39 | 1.0× (réf.) |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **5.279** | 4.852 | 6.697 | 0.731 | 3.64 | **208.6×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **4.437** | 3.905 | 4.806 | 0.328 | 1.63 | **248.1×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `14173191297`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-23)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python vs Rust (`-O3`)** : Rust exécute **Multiplication de Matrices (f64)** en **5.279 ms** contre **1 100.9 ms** pour Python — soit un facteur d'accélération de **208.6×** en temps de calcul pur.
- **Python vs Rattle (`-O3`)** : Rattle termine en **4.437 ms**, soit **248.1×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.19×** (4.437 ms vs 5.279 ms).
- **Explication technique** : Sur la triple boucle `i-k-j` en `f64`, LLVM (`rustc -O3`) vectorise la boucle interne en instructions AVX2/SSE2 sur tableaux contigus, tandis que Python manipule des objets `float` alloués sur le tas à chaque addition/multiplication.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex02_matmul.py`
- **Rust** : `Scripts/rust/src/bin/ex02_matmul.rs`
- **Rattle** : `Scripts/rattle/ex02_matmul/src/main.rt` (`BUILD.bazel`)
