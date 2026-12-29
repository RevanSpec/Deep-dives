---
type: exercice-lab04
projet: LAB-04
famille: F3 — Récurrents & État O(1)
famille_code: F3
exercice_id: EX10
titre: RWKV (Linear Attention Time-Mix + Channel-Mix)
role_constellation: Micro-sLLM génératif mémoire constante
inclut_training: false
statut: complet
parametres: "4 couches d=256 · 64 tok B1 + B16×L32"
pyplus_mt_ms: 324.609
rust_mt_ms: 712.097
rattle_mt_ms: 643.81
pyplus_1t_ms: 393.682
rust_1t_ms: 405.354
rattle_1t_ms: 453.242
pyplus_b1_p99_us: 1099.8
rust_b1_p99_us: 1211.0
rattle_b1_p99_us: 1203.6
pyplus_rss_mb: 167.72
rust_rss_mb: 12.66
rattle_rss_mb: 10.32
pyplus_startup_ms: 979.975
rust_startup_ms: 10.219
rattle_startup_ms: 10.333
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

# 🧠 EX10 — RWKV (Linear Attention Time-Mix + Channel-Mix)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F3 — Récurrents & État O(1)`
- **Rôle cible Constellation sLLM** : **Micro-sLLM génératif mémoire constante**
- **Paramètres & charge mesurée** : `4 couches d=256 · 64 tok B1 + B16×L32`
- **Entraînement / Fine-tuning inclus** : `Non (inférence dédiée)`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **324.61** | 393.68 | 1.21× | 682.6 / 1099.8 | 280.86 | — | 980.0 | 167.72 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **712.10** | 405.35 | 0.57× | 750.3 / 1211.0 | 654.96 | — | 10.2 | 12.66 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **643.81** | 453.24 | 0.70× | 625.9 / 1203.6 | 574.57 | — | 10.3 | 10.32 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=dbb55d5c55e8c700 · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Python+** · **Référence `1T`** : **Python+**
- **Recommandation Constellation sLLM** : **Python+** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex10_rwkv.py`
- **Rust** : `Scripts/rust/src/bin/ex10_rwkv.rs`
- **Rattle** : `Scripts/rattle/ex10_rwkv/src/main.rt` (`BUILD.bazel`)
