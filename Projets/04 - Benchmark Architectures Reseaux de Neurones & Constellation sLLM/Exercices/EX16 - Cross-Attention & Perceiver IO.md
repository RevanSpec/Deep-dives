---
type: exercice-lab04
projet: LAB-04
famille: F5 — Transformers & Routage
famille_code: F5
exercice_id: EX16
titre: Cross-Attention / Perceiver IO
role_constellation: Compression de contexte & fusion multimodale
inclut_training: false
statut: complet
parametres: "L_in=512 → M=32 latents d=192 4H · 32×B1 + B16"
pyplus_mt_ms: 534.852
rust_mt_ms: 343.576
rattle_mt_ms: 334.422
pyplus_1t_ms: 524.286
rust_1t_ms: 359.977
rattle_1t_ms: 411.074
pyplus_b1_p99_us: 6780.5
rust_b1_p99_us: 7249.7
rattle_b1_p99_us: 7551.6
pyplus_rss_mb: 185.66
rust_rss_mb: 25.19
rattle_rss_mb: 23.45
pyplus_startup_ms: 980.384
rust_startup_ms: 10.854
rattle_startup_ms: 12.578
gagnant_mt: "Rattle"
gagnant_1t: "Rust"
langage_recommande_sllm: "Rattle"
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

# 🧠 EX16 — Cross-Attention / Perceiver IO

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F5 — Transformers & Routage`
- **Rôle cible Constellation sLLM** : **Compression de contexte & fusion multimodale**
- **Paramètres & charge mesurée** : `L_in=512 → M=32 latents d=192 4H · 32×B1 + B16`
- **Entraînement / Fine-tuning inclus** : `Non (inférence dédiée)`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **534.85** | 524.29 | 0.98× | 5934.6 / 6780.5 | 343.93 | — | 980.4 | 185.66 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **343.58** | 359.98 | 1.05× | 6694.6 / 7249.7 | 127.52 | — | 10.9 | 25.19 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **334.42** | 411.07 | 1.23× | 6305.3 / 7551.6 | 129.57 | — | 12.6 | 23.45 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=5d3cf0e896d88da5 · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Rattle** · **Référence `1T`** : **Rust**
- **Recommandation Constellation sLLM** : **Rattle** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex16_perceiver_cross_attn.py`
- **Rust** : `Scripts/rust/src/bin/ex16_perceiver_cross_attn.rs`
- **Rattle** : `Scripts/rattle/ex16_perceiver_cross_attn/src/main.rt` (`BUILD.bazel`)
