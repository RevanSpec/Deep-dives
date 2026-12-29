---
type: exercice-lab04
projet: LAB-04
famille: F2 — Convolutions & Spatial
famille_code: F2
exercice_id: EX05
titre: TCN (Causal Dilated Conv1D)
role_constellation: Encodeur audio / signaux / byte-level
inclut_training: true
statut: complet
parametres: "4 blocs dilations 1,2,4,8 C=64 L=256 · 32×B1 + B16 + 4 steps"
pyplus_mt_ms: 1013.596
rust_mt_ms: 253.656
rattle_mt_ms: 254.03
pyplus_1t_ms: 882.07
rust_1t_ms: 304.235
rattle_1t_ms: 340.966
pyplus_b1_p99_us: 7453.7
rust_b1_p99_us: 3232.7
rattle_b1_p99_us: 3388.7
pyplus_rss_mb: 169.15
rust_rss_mb: 10.41
rattle_rss_mb: 10.93
pyplus_startup_ms: 1224.302
rust_startup_ms: 4.036
rattle_startup_ms: 2.686
gagnant_mt: "Rust"
gagnant_1t: "Rust"
langage_recommande_sllm: "Rust / Rattle"
rattle_proved: true
validation_ok: true
date_mesure: 2026-12-29
tags:
  - exo/lab04-f2-conv
  - lab
  - lab04
  - benchmark
  - exercice
  - architectures-nn
  - constellation-sllm
---

# 🧠 EX05 — TCN (Causal Dilated Conv1D)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F2 — Convolutions & Spatial`
- **Rôle cible Constellation sLLM** : **Encodeur audio / signaux / byte-level**
- **Paramètres & charge mesurée** : `4 blocs dilations 1,2,4,8 C=64 L=256 · 32×B1 + B16 + 4 steps`
- **Entraînement / Fine-tuning inclus** : `Oui`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **1013.60** | 882.07 | 0.87× | 5705.8 / 7453.7 | 344.21 | 476.84 | 1224.3 | 169.15 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **253.66** | 304.24 | 1.20× | 2138.3 / 3232.7 | 61.79 | 126.31 | 4.0 | 10.41 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **254.03** | 340.97 | 1.34× | 2046.4 / 3388.7 | 59.82 | 123.98 | 2.7 | 10.93 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=48534d712287651b · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Rattle** · **Référence `1T`** : **Rattle**
- **Recommandation Constellation sLLM** : **Rattle** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex05_tcn_conv1d.py`
- **Rust** : `Scripts/rust/src/bin/ex05_tcn_conv1d.rs`
- **Rattle** : `Scripts/rattle/ex05_tcn_conv1d/src/main.rt` (`BUILD.bazel`)
