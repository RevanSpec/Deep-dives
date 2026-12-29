---
type: exercice-lab04
projet: LAB-04
famille: F8 — Intégrateur Constellation sLLM
famille_code: F8
exercice_id: EX24
titre: Constellation sLLM Bout-en-Bout (6 Micro-Modèles)
role_constellation: Pipeline complet multi-modèles + Hybride
inclut_training: false
statut: complet
parametres: "32 req → Routeur→Encodeur→4 Experts(BitNet/Mamba/GNN/GQA)→Vérif"
pyplus_mt_ms: 460.845
rust_mt_ms: 62.148
rattle_mt_ms: 74.51
pyplus_1t_ms: 1375.245
rust_1t_ms: 171.804
rattle_1t_ms: 204.809
pyplus_b1_p99_us: 18695.3
rust_b1_p99_us: 2385.4
rattle_b1_p99_us: 2427.7
pyplus_rss_mb: 178.66
rust_rss_mb: 8.13
rattle_rss_mb: 5.7
pyplus_startup_ms: 1063.825
rust_startup_ms: 7.841
rattle_startup_ms: 7.053
gagnant_mt: "Rust"
gagnant_1t: "Rust"
langage_recommande_sllm: "Rust"
rattle_proved: true
validation_ok: true
date_mesure: 2026-12-29
tags:
  - exo/lab04-f8-constellation
  - lab
  - lab04
  - benchmark
  - exercice
  - architectures-nn
  - constellation-sllm
---

# 🧠 EX24 — Constellation sLLM Bout-en-Bout (6 Micro-Modèles)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F8 — Intégrateur Constellation sLLM`
- **Rôle cible Constellation sLLM** : **Pipeline complet multi-modèles + Hybride**
- **Paramètres & charge mesurée** : `32 req → Routeur→Encodeur→4 Experts(BitNet/Mamba/GNN/GQA)→Vérif`
- **Entraînement / Fine-tuning inclus** : `Non (inférence dédiée)`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **460.85** | 1375.24 | 2.98× | 10052.3 / 18695.3 | 156.72 | — | 1063.8 | 178.66 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **62.15** | 171.80 | 2.76× | 608.8 / 2385.4 | 27.44 | — | 7.8 | 8.13 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **74.51** | 204.81 | 2.75× | 787.3 / 2427.7 | 34.15 | — | 7.1 | 5.70 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=1a59b03b8e7b0025 · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Rust** · **Référence `1T`** : **Rust**
- **Recommandation Constellation sLLM** : **Rust** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex24_constellation_sllm.py`
- **Rust** : `Scripts/rust/src/bin/ex24_constellation_sllm.rs`
- **Rattle** : `Scripts/rattle/ex24_constellation_sllm/src/main.rt` (`BUILD.bazel`)
