---
type: exercice-lab04
projet: LAB-04
famille: F7 — Edge, Basse Précision & Spécialisés
famille_code: F7
exercice_id: EX21
titre: Diffusion / Flow Matching Latent (Rectified Flow)
role_constellation: Raffinement latent & génération itérative
inclut_training: true
statut: complet
parametres: "d=256 t-cond · 20 pas Heun ODE · 32×B1 + B32 + 6 steps Train"
pyplus_mt_ms: 847.961
rust_mt_ms: 362.442
rattle_mt_ms: 273.167
pyplus_1t_ms: 813.646
rust_1t_ms: 178.47
rattle_1t_ms: 200.136
pyplus_b1_p99_us: 26162.1
rust_b1_p99_us: 3564.9
rattle_b1_p99_us: 2485.5
pyplus_rss_mb: 168.81
rust_rss_mb: 12.02
rattle_rss_mb: 9.43
pyplus_startup_ms: 1276.594
rust_startup_ms: 6.069
rattle_startup_ms: 3.674
gagnant_mt: "Rattle"
gagnant_1t: "Rust"
langage_recommande_sllm: "Rattle"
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

# 🧠 EX21 — Diffusion / Flow Matching Latent (Rectified Flow)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F7 — Edge, Basse Précision & Spécialisés`
- **Rôle cible Constellation sLLM** : **Raffinement latent & génération itérative**
- **Paramètres & charge mesurée** : `d=256 t-cond · 20 pas Heun ODE · 32×B1 + B32 + 6 steps Train`
- **Entraînement / Fine-tuning inclus** : `Oui`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **847.96** | 813.65 | 0.96× | 23551.8 / 26162.1 | 49.90 | 33.60 | 1276.6 | 168.81 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **362.44** | 178.47 | 0.49× | 2236.2 / 3564.9 | 225.11 | 61.74 | 6.1 | 12.02 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **273.17** | 200.14 | 0.73× | 1947.5 / 2485.5 | 159.83 | 45.70 | 3.7 | 9.43 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=4bd1b0b94809f04f · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Rattle** · **Référence `1T`** : **Rust**
- **Recommandation Constellation sLLM** : **Rattle** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex21_flow_matching.py`
- **Rust** : `Scripts/rust/src/bin/ex21_flow_matching.rs`
- **Rattle** : `Scripts/rattle/ex21_flow_matching/src/main.rt` (`BUILD.bazel`)
