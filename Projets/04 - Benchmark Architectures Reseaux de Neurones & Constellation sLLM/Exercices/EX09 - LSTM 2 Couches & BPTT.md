---
type: exercice-lab04
projet: LAB-04
famille: F3 — Récurrents & État O(1)
famille_code: F3
exercice_id: EX09
titre: LSTM (2 couches, 4 portes + BPTT)
role_constellation: Mémoire séquentielle longue classique
inclut_training: true
statut: complet
parametres: "2 couches d=192 L=64 · 32×B1 + B16 + BPTT 4 steps L=32"
pyplus_mt_ms: 447.837
rust_mt_ms: 680.025
rattle_mt_ms: 678.577
pyplus_1t_ms: 376.506
rust_1t_ms: 427.476
rattle_1t_ms: 446.235
pyplus_b1_p99_us: 6798.8
rust_b1_p99_us: 5186.1
rattle_b1_p99_us: 6892.2
pyplus_rss_mb: 173.29
rust_rss_mb: 15.99
rattle_rss_mb: 17.29
pyplus_startup_ms: 992.385
rust_startup_ms: 5.378
rattle_startup_ms: 6.343
gagnant_mt: "Python+"
gagnant_1t: "Python+"
langage_recommande_sllm: "Python+"
rattle_proved: true
validation_ok: true
date_mesure: 2026-12-29
tags:
  - exo/lab04-f3-recurrent
  - lab
  - lab04
  - benchmark
  - exercice
  - architectures-nn
  - constellation-sllm
---

# 🧠 EX09 — LSTM (2 couches, 4 portes + BPTT)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F3 — Récurrents & État O(1)`
- **Rôle cible Constellation sLLM** : **Mémoire séquentielle longue classique**
- **Paramètres & charge mesurée** : `2 couches d=192 L=64 · 32×B1 + B16 + BPTT 4 steps L=32`
- **Entraînement / Fine-tuning inclus** : `Oui`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **447.84** | 376.51 | 0.84× | 5370.1 / 6798.8 | 150.57 | 133.78 | 992.4 | 173.29 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **680.02** | 427.48 | 0.63× | 3871.5 / 5186.1 | 304.29 | 238.35 | 5.4 | 15.99 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **678.58** | 446.24 | 0.66× | 4606.4 / 6892.2 | 262.04 | 250.84 | 6.3 | 17.29 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=4948d652e6908c02 · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Python+** · **Référence `1T`** : **Python+**
- **Recommandation Constellation sLLM** : **Python+** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex09_lstm.py`
- **Rust** : `Scripts/rust/src/bin/ex09_lstm.rs`
- **Rattle** : `Scripts/rattle/ex09_lstm/src/main.rt` (`BUILD.bazel`)
