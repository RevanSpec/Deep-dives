---
type: exercice-benchmark
projet: LAB-01
serie: Série 5 — Angles Morts
exercice_id: EX28
titre: AM #8 — ML Niches : GNN Creux CSR, MCMC & INT4 Q4_0
categorie: ML — GNN, Bayésien & INT4
statut: complet
parametres: "GNN 2k + MCMC 48k + INT4 2M MAC"
python_ms: 557.697
rust_ms: 6.984
rattle_ms: 5.24
python_min_ms: 552.118
rust_min_ms: 6.751
rattle_min_ms: 5.181
python_rss_mb: 16.96
rust_rss_mb: 4.33
rattle_rss_mb: 1.66
speedup_rust_vs_python: 79.85
speedup_rattle_vs_python: 106.43
speedup_rattle_vs_rust: 1.33
gagnant: Rattle
checksum: "27522:28968:633:1158"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-25
tags:
  - exo/s5-angles-morts
  - lab
  - benchmark
  - exercice
  - serie5
  - machine-learning
  - gnn
  - mcmc
  - int4
python_plus_ms: 5.984
python_plus_min_ms: 5.901
python_plus_rss_mb: 157.18
speedup_pyplus_vs_python: 93.2
speedup_rust_vs_pyplus: 0.86
speedup_rattle_vs_pyplus: 1.14
---

# 🤖 EX28 — Angle Mort #8 : Niches ML Restantes (GNN Creux `CSR` + MCMC Bayésien + `INT4 Q4_0`)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[04 - Cartographie des Secteurs & Angles Morts (20 Exercices)|Cartographie & Angles Morts]]

---

## 🎯 Angle mort couvert & Ce qu'il teste

- **Angle mort #8** : Complète les 10 algorithmes ML (`EX11`–`EX20`) en couvrant les **3 dernières niches majeures du Machine Learning moderne** :
  1. **Graph Neural Network creux (`2` couches GCN `SpMM` CSR)** : `2 048` sommets, `24 576` arêtes, accès mémoire indirects (`H[col_idx[e]]`) + projections linéaires + `ReLU`.
  2. **Inférence Bayésienne MCMC (Metropolis-Hastings 4D)** : `8` chaînes × `6 000` pas (`48 000` propositions) sur une postérieure non-linéaire en banane via tirage Box-Muller (`ln`, `sqrt`, `cos`, `sin`).
  3. **Inférence LLM quantifiée `INT4` bit-packée (`Q4_0`)** : décompression à la volée de `2` poids signés 4 bits par octet (`-8..+7`) avec facteurs d'échelle par groupes de `32` (`2 097 152` opérations MAC).
- **Checksum déterministe** : `<gnn_q>:<mcmc_accept>:<mcmc_q>:<int4_q>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **557.7** | 552.1 | 573.1 | 8.929 | 16.96 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **5.984** | 5.901 | 6.118 | 0.087 | 157.18 | **93.2×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **6.984** | 6.751 | 7.570 | 0.334 | 4.33 | **79.9×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **5.240** | 5.181 | 5.549 | 0.147 | 1.66 | **106.4×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `27522:28968:633:1158`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **AM #8 — ML Niches : GNN Creux CSR, MCMC & INT4 Q4_0** en **5.984 ms** contre **557.7 ms** pour Python pur — soit un gain de **93.2×**.
- **Python vs Rust (`-O3`)** : Rust exécute **AM #8 — ML Niches : GNN Creux CSR, MCMC & INT4 Q4_0** en **6.984 ms** contre **557.7 ms** pour Python — soit un facteur d'accélération de **79.9×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Python+ devance Rust de **1.17×** (5.984 ms vs 6.984 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **5.240 ms**, soit **106.4×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.33×** (5.240 ms vs 6.984 ms).
- **Explication technique** : Couvre les 3 dernières niches ML absentes de EX11–EX20 : accès mémoire indirects d'un GNN creux (`SpMM` CSR), chaînes stochastiques Bayésiennes MCMC (`ln`/`sqrt`/`cos`/`sin`) et décompression bit-à-bit `INT4` (`Q4_0`) typique de l'inférence LLM locale.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex28_am_ml_sparse_mcmc_int4.py`
- **Rust** : `Scripts/rust/src/bin/ex28_am_ml_sparse_mcmc_int4.rs`
- **Rattle** : `Scripts/rattle/ex28_am_ml_sparse_mcmc_int4/src/main.rt` (`BUILD.bazel`)
