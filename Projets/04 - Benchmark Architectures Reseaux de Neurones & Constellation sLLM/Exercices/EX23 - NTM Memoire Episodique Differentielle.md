---
type: exercice-lab04
projet: LAB-04
famille: F7 — Edge, Basse Précision & Spécialisés
famille_code: F7
exercice_id: EX23
titre: Neural Turing Machine / Mémoire Épisodique
role_constellation: Scratchpad & mémoire épisodique sLLM
inclut_training: false
statut: complet
parametres: "256 slots×128 cosinus+erase/add · 64 pas B1 + B16×32"
pyplus_mt_ms: 34.026
rust_mt_ms: 6.444
rattle_mt_ms: 7.349
pyplus_1t_ms: 102.82
rust_1t_ms: 16.251
rattle_1t_ms: 24.034
pyplus_b1_p99_us: 255.1
rust_b1_p99_us: 66.8
rattle_b1_p99_us: 93.7
pyplus_rss_mb: 161.71
rust_rss_mb: 4.91
rattle_rss_mb: 2.19
pyplus_startup_ms: 1070.532
rust_startup_ms: 4.149
rattle_startup_ms: 3.362
gagnant_mt: "Rust"
gagnant_1t: "Rust"
langage_recommande_sllm: "Rust / Rattle"
rattle_proved: true
validation_ok: true
date_mesure: 2026-12-29
tags:
  - exo/lab04-f7-edge
  - lab
  - lab04
  - benchmark
  - exercice
  - architectures-nn
  - constellation-sllm
---

# 🧠 EX23 — Neural Turing Machine / Mémoire Épisodique

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F7 — Edge, Basse Précision & Spécialisés`
- **Rôle cible Constellation sLLM** : **Scratchpad & mémoire épisodique sLLM**
- **Paramètres & charge mesurée** : `256 slots×128 cosinus+erase/add · 64 pas B1 + B16×32`
- **Entraînement / Fine-tuning inclus** : `Non (inférence dédiée)`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **34.03** | 102.82 | 3.02× | 173.7 / 255.1 | 14.94 | — | 1070.5 | 161.71 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **6.44** | 16.25 | 2.52× | 24.6 / 66.8 | 4.35 | — | 4.1 | 4.91 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **7.35** | 24.03 | 3.27× | 30.2 / 93.7 | 4.57 | — | 3.4 | 2.19 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=100bc269728906f8 · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Rust** · **Référence `1T`** : **Rust**
- **Recommandation Constellation sLLM** : **Rust / Rattle** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex23_ntm_memory.py`
- **Rust** : `Scripts/rust/src/bin/ex23_ntm_memory.rs`
- **Rattle** : `Scripts/rattle/ex23_ntm_memory/src/main.rt` (`BUILD.bazel`)
