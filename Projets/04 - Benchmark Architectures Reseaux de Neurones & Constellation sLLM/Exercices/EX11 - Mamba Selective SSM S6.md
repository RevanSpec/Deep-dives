---
type: exercice-lab04
projet: LAB-04
famille: F4 — State Space & Long Contexte
famille_code: F4
exercice_id: EX11
titre: Mamba (Selective SSM S6)
role_constellation: Flux & documents longs sub-quadratiques
inclut_training: false
statut: complet
parametres: "4 couches d=256 d_inner=512 N=16 · 64 pas B1 + B8×L128"
pyplus_mt_ms: 3797.369
rust_mt_ms: 509.669
rattle_mt_ms: 458.978
pyplus_1t_ms: 452.477
rust_1t_ms: 469.888
rattle_1t_ms: 327.577
pyplus_b1_p99_us: 1007.6
rust_b1_p99_us: 802.2
rattle_b1_p99_us: 814.5
pyplus_rss_mb: 168.31
rust_rss_mb: 11.17
rattle_rss_mb: 8.91
pyplus_startup_ms: 1201.592
rust_startup_ms: 7.79
rattle_startup_ms: 7.293
gagnant_mt: "Rattle"
gagnant_1t: "Rattle"
langage_recommande_sllm: "Rattle"
rattle_proved: true
validation_ok: true
date_mesure: 2026-12-29
tags:
  - exo/lab04-f4-ssm
  - lab
  - lab04
  - benchmark
  - exercice
  - architectures-nn
  - constellation-sllm
---

# 🧠 EX11 — Mamba (Selective SSM S6)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F4 — State Space & Long Contexte`
- **Rôle cible Constellation sLLM** : **Flux & documents longs sub-quadratiques**
- **Paramètres & charge mesurée** : `4 couches d=256 d_inner=512 N=16 · 64 pas B1 + B8×L128`
- **Entraînement / Fine-tuning inclus** : `Non (inférence dédiée)`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **3797.37** | 452.48 | 0.12× | 626.1 / 1007.6 | 3741.70 | — | 1201.6 | 168.31 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **509.67** | 469.89 | 0.92× | 451.3 / 802.2 | 477.04 | — | 7.8 | 11.17 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **458.98** | 327.58 | 0.71× | 426.4 / 814.5 | 427.44 | — | 7.3 | 8.91 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=f15206e45e70917c · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Rattle** · **Référence `1T`** : **Rattle**
- **Recommandation Constellation sLLM** : **Rattle** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex11_mamba_ssm.py`
- **Rust** : `Scripts/rust/src/bin/ex11_mamba_ssm.rs`
- **Rattle** : `Scripts/rattle/ex11_mamba_ssm/src/main.rt` (`BUILD.bazel`)
