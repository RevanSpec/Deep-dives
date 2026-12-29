---
type: exercice-lab04
projet: LAB-04
famille: F7 — Edge, Basse Précision & Spécialisés
famille_code: F7
exercice_id: EX22
titre: Neural ODE / Liquid NN (LTC / RK4)
role_constellation: Séries irrégulières & contrôle agents
inclut_training: false
statut: complet
parametres: "d=128 intégration RK4 32 pas Δt irréguliers · 64×B1 + B32"
pyplus_mt_ms: 191.518
rust_mt_ms: 23.366
rattle_mt_ms: 24.323
pyplus_1t_ms: 427.599
rust_1t_ms: 42.719
rattle_1t_ms: 44.892
pyplus_b1_p99_us: 2487.2
rust_b1_p99_us: 331.8
rattle_b1_p99_us: 365.3
pyplus_rss_mb: 160.73
rust_rss_mb: 3.79
rattle_rss_mb: 1.14
pyplus_startup_ms: 1074.501
rust_startup_ms: 4.99
rattle_startup_ms: 3.635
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

# 🧠 EX22 — Neural ODE / Liquid NN (LTC / RK4)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F7 — Edge, Basse Précision & Spécialisés`
- **Rôle cible Constellation sLLM** : **Séries irrégulières & contrôle agents**
- **Paramètres & charge mesurée** : `d=128 intégration RK4 32 pas Δt irréguliers · 64×B1 + B32`
- **Entraînement / Fine-tuning inclus** : `Non (inférence dédiée)`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **191.52** | 427.60 | 2.23× | 2169.7 / 2487.2 | 41.91 | — | 1074.5 | 160.73 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **23.37** | 42.72 | 1.83× | 212.6 / 331.8 | 8.00 | — | 5.0 | 3.79 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **24.32** | 44.89 | 1.85× | 219.8 / 365.3 | 9.09 | — | 3.6 | 1.14 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=afd0b1bdeac0bf05 · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Rust** · **Référence `1T`** : **Rust**
- **Recommandation Constellation sLLM** : **Rust / Rattle** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex22_neural_ode_ltc.py`
- **Rust** : `Scripts/rust/src/bin/ex22_neural_ode_ltc.rs`
- **Rattle** : `Scripts/rattle/ex22_neural_ode_ltc/src/main.rt` (`BUILD.bazel`)
