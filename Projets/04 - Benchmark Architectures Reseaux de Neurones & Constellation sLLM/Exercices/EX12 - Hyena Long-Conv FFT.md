---
type: exercice-lab04
projet: LAB-04
famille: F4 — State Space & Long Contexte
famille_code: F4
exercice_id: EX12
titre: Hyena / Long-Conv FFT
role_constellation: Filtrage spectral contexte long O(L log L)
inclut_training: false
statut: complet
parametres: "4 couches d=128 L=1024 Radix-2 FFT · 16×B1 + B8×L1024"
pyplus_mt_ms: 974.675
rust_mt_ms: 1886.227
rattle_mt_ms: 1436.805
pyplus_1t_ms: 899.459
rust_1t_ms: 2351.235
rattle_1t_ms: 2037.398
pyplus_b1_p99_us: 48443.1
rust_b1_p99_us: 110355.1
rattle_b1_p99_us: 79116.79
pyplus_rss_mb: 270.82
rust_rss_mb: 63.7
rattle_rss_mb: 61.45
pyplus_startup_ms: 1146.942
rust_startup_ms: 50.957
rattle_startup_ms: 47.236
gagnant_mt: "Python+"
gagnant_1t: "Python+"
langage_recommande_sllm: "Python+"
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

# 🧠 EX12 — Hyena / Long-Conv FFT

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F4 — State Space & Long Contexte`
- **Rôle cible Constellation sLLM** : **Filtrage spectral contexte long O(L log L)**
- **Paramètres & charge mesurée** : `4 couches d=128 L=1024 Radix-2 FFT · 16×B1 + B8×L1024`
- **Entraînement / Fine-tuning inclus** : `Non (inférence dédiée)`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **974.67** | 899.46 | 0.92× | 26928.6 / 48443.1 | 518.89 | — | 1146.9 | 270.82 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **1886.23** | 2351.24 | 1.25× | 98083.9 / 110355.1 | 282.06 | — | 51.0 | 63.70 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **1436.81** | 2037.40 | 1.42× | 68784.1 / 79116.8 | 330.80 | — | 47.2 | 61.45 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=bc6928ba2a9286f2 · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Python+** · **Référence `1T`** : **Python+**
- **Recommandation Constellation sLLM** : **Python+** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex12_hyena_fft.py`
- **Rust** : `Scripts/rust/src/bin/ex12_hyena_fft.rs`
- **Rattle** : `Scripts/rattle/ex12_hyena_fft/src/main.rt` (`BUILD.bazel`)
