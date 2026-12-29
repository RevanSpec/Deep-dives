---
type: exercice-lab04
projet: LAB-04
famille: F7 — Edge, Basse Précision & Spécialisés
famille_code: F7
exercice_id: EX20
titre: SNN (Spiking Neural Network LIF événementiel)
role_constellation: Détecteur événementiel & garde-fou creux
inclut_training: false
statut: complet
parametres: "256→512→256→16 T=64 ~10% spikes · 64×B1 + B32"
pyplus_mt_ms: 37.918
rust_mt_ms: 38.445
rattle_mt_ms: 39.611
pyplus_1t_ms: 77.31
rust_1t_ms: 76.866
rattle_1t_ms: 68.48
pyplus_b1_p99_us: 563.2
rust_b1_p99_us: 524.8
rattle_b1_p99_us: 541.6
pyplus_rss_mb: 159.15
rust_rss_mb: 3.45
rattle_rss_mb: 1.34
pyplus_startup_ms: 1005.377
rust_startup_ms: 3.062
rattle_startup_ms: 2.426
gagnant_mt: "Python+"
gagnant_1t: "Rattle"
langage_recommande_sllm: "Python+ / Rattle"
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

# 🧠 EX20 — SNN (Spiking Neural Network LIF événementiel)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F7 — Edge, Basse Précision & Spécialisés`
- **Rôle cible Constellation sLLM** : **Détecteur événementiel & garde-fou creux**
- **Paramètres & charge mesurée** : `256→512→256→16 T=64 ~10% spikes · 64×B1 + B32`
- **Entraînement / Fine-tuning inclus** : `Non (inférence dédiée)`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **37.92** | 77.31 | 2.04× | 349.4 / 563.2 | 9.54 | — | 1005.4 | 159.15 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **38.45** | 76.87 | 2.00× | 407.4 / 524.8 | 12.30 | — | 3.1 | 3.45 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **39.61** | 68.48 | 1.73× | 374.0 / 541.6 | 12.70 | — | 2.4 | 1.34 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=234a230f4ce8d7c7 · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Python+** · **Référence `1T`** : **Rattle**
- **Recommandation Constellation sLLM** : **Python+ / Rattle** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex20_snn_lif.py`
- **Rust** : `Scripts/rust/src/bin/ex20_snn_lif.rs`
- **Rattle** : `Scripts/rattle/ex20_snn_lif/src/main.rt` (`BUILD.bazel`)
