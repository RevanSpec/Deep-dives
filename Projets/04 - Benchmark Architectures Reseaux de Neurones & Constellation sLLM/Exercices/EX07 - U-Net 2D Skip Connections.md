---
type: exercice-lab04
projet: LAB-04
famille: F2 — Convolutions & Spatial
famille_code: F2
exercice_id: EX07
titre: U-Net 2D (Encodeur-Décodeur Skip Connections)
role_constellation: Segmentation & débruitage spatial
inclut_training: false
statut: complet
parametres: "32×32 · 3 niveaux 16→32→64 + Bilinear Up · 16×B1 + B8"
pyplus_mt_ms: 558.853
rust_mt_ms: 430.651
rattle_mt_ms: 1081.661
pyplus_1t_ms: 1268.702
rust_1t_ms: 1313.723
rattle_1t_ms: 2241.605
pyplus_b1_p99_us: 25993.3
rust_b1_p99_us: 14749.2
rattle_b1_p99_us: 45293.9
pyplus_rss_mb: 165.75
rust_rss_mb: 8.69
rattle_rss_mb: 7.63
pyplus_startup_ms: 927.392
rust_startup_ms: 3.252
rattle_startup_ms: 2.404
gagnant_mt: "Rust"
gagnant_1t: "Python+"
langage_recommande_sllm: "Rust"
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

# 🧠 EX07 — U-Net 2D (Encodeur-Décodeur Skip Connections)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F2 — Convolutions & Spatial`
- **Rôle cible Constellation sLLM** : **Segmentation & débruitage spatial**
- **Paramètres & charge mesurée** : `32×32 · 3 niveaux 16→32→64 + Bilinear Up · 16×B1 + B8`
- **Entraînement / Fine-tuning inclus** : `Non (inférence dédiée)`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **558.85** | 1268.70 | 2.27× | 25534.5 / 25993.3 | 145.37 | — | 927.4 | 165.75 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **430.65** | 1313.72 | 3.05× | 13754.2 / 14749.2 | 204.85 | — | 3.3 | 8.69 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **1081.66** | 2241.61 | 2.07× | 44293.5 / 45293.9 | 367.76 | — | 2.4 | 7.63 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=49e5ba510dab0c37 · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Rust** · **Référence `1T`** : **Python+**
- **Recommandation Constellation sLLM** : **Rust** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex07_unet2d.py`
- **Rust** : `Scripts/rust/src/bin/ex07_unet2d.rs`
- **Rattle** : `Scripts/rattle/ex07_unet2d/src/main.rt` (`BUILD.bazel`)
