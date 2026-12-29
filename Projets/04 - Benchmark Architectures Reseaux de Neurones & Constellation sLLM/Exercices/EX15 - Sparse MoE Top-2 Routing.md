---
type: exercice-lab04
projet: LAB-04
famille: F5 — Transformers & Routage
famille_code: F5
exercice_id: EX15
titre: Sparse MoE (Mixture-of-Experts Top-2)
role_constellation: Routage conditionnel dynamique d'experts
inclut_training: true
statut: complet
parametres: "4 couches d=256 8 experts Top-2 · 64×B1 + B32×16 + Train 4 steps"
pyplus_mt_ms: 347.579
rust_mt_ms: 292.192
rattle_mt_ms: 316.801
pyplus_1t_ms: 336.704
rust_1t_ms: 414.771
rattle_1t_ms: 437.468
pyplus_b1_p99_us: 881.2
rust_b1_p99_us: 741.0
rattle_b1_p99_us: 758.2
pyplus_rss_mb: 237.66
rust_rss_mb: 86.05
rattle_rss_mb: 85.92
pyplus_startup_ms: 1026.634
rust_startup_ms: 27.053
rattle_startup_ms: 26.82
gagnant_mt: "Rust"
gagnant_1t: "Python+"
langage_recommande_sllm: "Rust / Rattle"
rattle_proved: true
validation_ok: true
date_mesure: 2026-12-29
tags:
  - exo/lab04-f5-transformer
  - lab
  - lab04
  - benchmark
  - exercice
  - architectures-nn
  - constellation-sllm
---

# 🧠 EX15 — Sparse MoE (Mixture-of-Experts Top-2)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F5 — Transformers & Routage`
- **Rôle cible Constellation sLLM** : **Routage conditionnel dynamique d'experts**
- **Paramètres & charge mesurée** : `4 couches d=256 8 experts Top-2 · 64×B1 + B32×16 + Train 4 steps`
- **Entraînement / Fine-tuning inclus** : `Oui`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **347.58** | 336.70 | 0.97× | 542.1 / 881.2 | 117.18 | 184.63 | 1026.6 | 237.66 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **292.19** | 414.77 | 1.42× | 475.3 / 741.0 | 61.22 | 192.40 | 27.1 | 86.05 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **316.80** | 437.47 | 1.38× | 488.5 / 758.2 | 70.44 | 211.01 | 26.8 | 85.92 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=3bc9491f07489e54 · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Rust** · **Référence `1T`** : **Python+**
- **Recommandation Constellation sLLM** : **Rust / Rattle** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex15_sparse_moe.py`
- **Rust** : `Scripts/rust/src/bin/ex15_sparse_moe.rs`
- **Rattle** : `Scripts/rattle/ex15_sparse_moe/src/main.rt` (`BUILD.bazel`)
