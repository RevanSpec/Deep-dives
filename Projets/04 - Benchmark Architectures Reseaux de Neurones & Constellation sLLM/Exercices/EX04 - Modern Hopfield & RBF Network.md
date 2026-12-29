---
type: exercice-lab04
projet: LAB-04
famille: F1 — Denses & Représentations
famille_code: F1
exercice_id: EX04
titre: Modern Continuous Hopfield & RBF
role_constellation: Mémoire associative & routage sémantique
inclut_training: false
statut: complet
parametres: "M=512 motifs d=128 · 4 iters β-softmax + RBF · 64×B1 + B64"
pyplus_mt_ms: 43.473
rust_mt_ms: 96.087
rattle_mt_ms: 76.605
pyplus_1t_ms: 45.657
rust_1t_ms: 72.248
rattle_1t_ms: 49.787
pyplus_b1_p99_us: 142.7
rust_b1_p99_us: 124.4
rattle_b1_p99_us: 75.4
pyplus_rss_mb: 158.22
rust_rss_mb: 3.55
rattle_rss_mb: 0.83
pyplus_startup_ms: 886.835
rust_startup_ms: 2.761
rattle_startup_ms: 1.604
gagnant_mt: "Python+"
gagnant_1t: "Python+"
langage_recommande_sllm: "Python+"
rattle_proved: true
validation_ok: true
date_mesure: 2026-12-29
tags:
  - exo/lab04-f1-dense
  - lab
  - lab04
  - benchmark
  - exercice
  - architectures-nn
  - constellation-sllm
---

# 🧠 EX04 — Modern Continuous Hopfield & RBF

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F1 — Denses & Représentations`
- **Rôle cible Constellation sLLM** : **Mémoire associative & routage sémantique**
- **Paramètres & charge mesurée** : `M=512 motifs d=128 · 4 iters β-softmax + RBF · 64×B1 + B64`
- **Entraînement / Fine-tuning inclus** : `Non (inférence dédiée)`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **43.47** | 45.66 | 1.05× | 89.4 / 142.7 | 36.01 | — | 886.8 | 158.22 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **96.09** | 72.25 | 0.75× | 64.5 / 124.4 | 91.79 | — | 2.8 | 3.55 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **76.61** | 49.79 | 0.65× | 50.6 / 75.4 | 73.21 | — | 1.6 | 0.83 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=b891aa3e5abfc325 · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Python+** · **Référence `1T`** : **Python+**
- **Recommandation Constellation sLLM** : **Python+** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex04_hopfield_rbf.py`
- **Rust** : `Scripts/rust/src/bin/ex04_hopfield_rbf.rs`
- **Rattle** : `Scripts/rattle/ex04_hopfield_rbf/src/main.rt` (`BUILD.bazel`)
