---
type: exercice-lab04
projet: LAB-04
famille: F5 — Transformers & Routage
famille_code: F5
exercice_id: EX13
titre: Transformer Encodeur (BERT / MiniLM + LoRA)
role_constellation: Embeddings RAG & classifieur d'intention
inclut_training: true
statut: complet
parametres: "4 couches d=256 4H L=128 · 32×B1 + B16 + LoRA r=8 (6 steps)"
pyplus_mt_ms: 1255.627
rust_mt_ms: 954.334
rattle_mt_ms: 875.659
pyplus_1t_ms: 1015.979
rust_1t_ms: 917.57
rattle_1t_ms: 1036.931
pyplus_b1_p99_us: 23476.11
rust_b1_p99_us: 19574.59
rattle_b1_p99_us: 18141.6
pyplus_rss_mb: 191.76
rust_rss_mb: 27.45
rattle_rss_mb: 30.87
pyplus_startup_ms: 1091.811
rust_startup_ms: 11.402
rattle_startup_ms: 18.206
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

# 🧠 EX13 — Transformer Encodeur (BERT / MiniLM + LoRA)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F5 — Transformers & Routage`
- **Rôle cible Constellation sLLM** : **Embeddings RAG & classifieur d'intention**
- **Paramètres & charge mesurée** : `4 couches d=256 4H L=128 · 32×B1 + B16 + LoRA r=8 (6 steps)`
- **Entraînement / Fine-tuning inclus** : `Oui`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **1255.63** | 1015.98 | 0.81× | 14145.7 / 23476.1 | 420.20 | 263.60 | 1091.8 | 191.76 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **954.33** | 917.57 | 0.96× | 17627.0 / 19574.6 | 160.82 | 223.61 | 11.4 | 27.45 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **875.66** | 1036.93 | 1.18× | 15159.2 / 18141.6 | 161.44 | 241.19 | 18.2 | 30.87 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=ddf68014a23bcf5c · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Rattle** · **Référence `1T`** : **Rust**
- **Recommandation Constellation sLLM** : **Rattle** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex13_transformer_encoder.py`
- **Rust** : `Scripts/rust/src/bin/ex13_transformer_encoder.rs`
- **Rattle** : `Scripts/rattle/ex13_transformer_encoder/src/main.rt` (`BUILD.bazel`)
