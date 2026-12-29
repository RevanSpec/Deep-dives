---
type: exercice-lab04
projet: LAB-04
famille: F7 — Edge, Basse Précision & Spécialisés
famille_code: F7
exercice_id: EX19
titre: BitNet 1.58-bit ({-1,0,+1}) & INT4 Q4_0
role_constellation: Micro-sLLM CPU ultra-sobre
inclut_training: false
statut: complet
parametres: "4 couches d=512 h=1024 bit-packé · 64 tok B1 + B32"
pyplus_mt_ms: 952.814
rust_mt_ms: 287.529
rattle_mt_ms: 249.833
pyplus_1t_ms: 2161.075
rust_1t_ms: 587.077
rattle_1t_ms: 467.323
pyplus_b1_p99_us: 12825.4
rust_b1_p99_us: 4761.6
rattle_b1_p99_us: 3923.3
pyplus_rss_mb: 164.66
rust_rss_mb: 5.04
rattle_rss_mb: 2.32
pyplus_startup_ms: 1241.657
rust_startup_ms: 9.195
rattle_startup_ms: 10.312
gagnant_mt: "Rattle"
gagnant_1t: "Rattle"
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

# 🧠 EX19 — BitNet 1.58-bit ({-1,0,+1}) & INT4 Q4_0

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F7 — Edge, Basse Précision & Spécialisés`
- **Rôle cible Constellation sLLM** : **Micro-sLLM CPU ultra-sobre**
- **Paramètres & charge mesurée** : `4 couches d=512 h=1024 bit-packé · 64 tok B1 + B32`
- **Entraînement / Fine-tuning inclus** : `Non (inférence dédiée)`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **952.81** | 2161.07 | 2.27× | 10601.2 / 12825.4 | 253.03 | — | 1241.7 | 164.66 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **287.53** | 587.08 | 2.04× | 2852.5 / 4761.6 | 97.17 | — | 9.2 | 5.04 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **249.83** | 467.32 | 1.87× | 2449.5 / 3923.3 | 75.59 | — | 10.3 | 2.32 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=32ce7c3df8e66793 · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Rattle** · **Référence `1T`** : **Rattle**
- **Recommandation Constellation sLLM** : **Rattle** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex19_bitnet_q4.py`
- **Rust** : `Scripts/rust/src/bin/ex19_bitnet_q4.rs`
- **Rattle** : `Scripts/rattle/ex19_bitnet_q4/src/main.rt` (`BUILD.bazel`)
