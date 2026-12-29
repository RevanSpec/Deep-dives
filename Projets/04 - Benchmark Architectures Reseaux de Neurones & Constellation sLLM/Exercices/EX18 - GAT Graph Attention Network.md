---
type: exercice-lab04
projet: LAB-04
famille: F6 — Graphes & Relationnel
famille_code: F6
exercice_id: EX18
titre: GAT (Graph Attention Network)
role_constellation: Raisonnement relationnel pondéré sur graphes
inclut_training: false
statut: complet
parametres: "2 couches 4H V=2048 E=24.5k d=64 · 64 req B1 + Full CSR"
pyplus_mt_ms: 271.047
rust_mt_ms: 45.178
rattle_mt_ms: 40.576
pyplus_1t_ms: 108.17
rust_1t_ms: 39.171
rattle_1t_ms: 51.678
pyplus_b1_p99_us: 1193.1
rust_b1_p99_us: 132.5
rattle_b1_p99_us: 284.6
pyplus_rss_mb: 163.86
rust_rss_mb: 5.71
rattle_rss_mb: 3.21
pyplus_startup_ms: 1395.159
rust_startup_ms: 7.168
rattle_startup_ms: 4.221
gagnant_mt: "Rattle"
gagnant_1t: "Rust"
langage_recommande_sllm: "Rattle"
rattle_proved: true
validation_ok: true
date_mesure: 2026-12-29
tags:
  - exo/lab04-f6-graph
  - lab
  - lab04
  - benchmark
  - exercice
  - architectures-nn
  - constellation-sllm
---

# 🧠 EX18 — GAT (Graph Attention Network)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F6 — Graphes & Relationnel`
- **Rôle cible Constellation sLLM** : **Raisonnement relationnel pondéré sur graphes**
- **Paramètres & charge mesurée** : `2 couches 4H V=2048 E=24.5k d=64 · 64 req B1 + Full CSR`
- **Entraînement / Fine-tuning inclus** : `Non (inférence dédiée)`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **271.05** | 108.17 | 0.40× | 660.2 / 1193.1 | 212.08 | — | 1395.2 | 163.86 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **45.18** | 39.17 | 0.87× | 66.7 / 132.5 | 40.17 | — | 7.2 | 5.71 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **40.58** | 51.68 | 1.27× | 122.1 / 284.6 | 32.18 | — | 4.2 | 3.21 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=ece18e454424a943 · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Rattle** · **Référence `1T`** : **Rust**
- **Recommandation Constellation sLLM** : **Rattle** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex18_gat.py`
- **Rust** : `Scripts/rust/src/bin/ex18_gat.rs`
- **Rattle** : `Scripts/rattle/ex18_gat/src/main.rt` (`BUILD.bazel`)
