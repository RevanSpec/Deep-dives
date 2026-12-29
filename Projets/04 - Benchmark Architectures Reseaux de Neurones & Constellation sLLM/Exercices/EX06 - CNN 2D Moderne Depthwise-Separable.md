---
type: exercice-lab04
projet: LAB-04
famille: F2 — Convolutions & Spatial
famille_code: F2
exercice_id: EX06
titre: CNN 2D Moderne (Depthwise-Separable / ConvNeXt)
role_constellation: Encodeur vision edge / OCR
inclut_training: true
statut: complet
parametres: "32×32×3 → 3 stages DW3×3+PW1×1 · 32×B1 + B16 + 4 steps"
pyplus_mt_ms: 586.006
rust_mt_ms: 384.722
rattle_mt_ms: 394.804
pyplus_1t_ms: 377.562
rust_1t_ms: 454.055
rattle_1t_ms: 530.518
pyplus_b1_p99_us: 2581.0
rust_b1_p99_us: 2853.9
rattle_b1_p99_us: 3231.1
pyplus_rss_mb: 175.16
rust_rss_mb: 12.03
rattle_rss_mb: 12.58
pyplus_startup_ms: 966.59
rust_startup_ms: 3.654
rattle_startup_ms: 2.893
gagnant_mt: "Rust"
gagnant_1t: "Python+"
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

# 🧠 EX06 — CNN 2D Moderne (Depthwise-Separable / ConvNeXt)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F2 — Convolutions & Spatial`
- **Rôle cible Constellation sLLM** : **Encodeur vision edge / OCR**
- **Paramètres & charge mesurée** : `32×32×3 → 3 stages DW3×3+PW1×1 · 32×B1 + B16 + 4 steps`
- **Entraînement / Fine-tuning inclus** : `Oui`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **586.01** | 377.56 | 0.64× | 2042.7 / 2581.0 | 206.00 | 299.37 | 966.6 | 175.16 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **384.72** | 454.06 | 1.18× | 2440.9 / 2853.9 | 106.25 | 197.54 | 3.7 | 12.03 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **394.80** | 530.52 | 1.34× | 2969.1 / 3231.1 | 97.67 | 200.02 | 2.9 | 12.58 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=9a6f3d462996d08f · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Rust** · **Référence `1T`** : **Python+**
- **Recommandation Constellation sLLM** : **Rust / Rattle** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex06_cnn2d_convnext.py`
- **Rust** : `Scripts/rust/src/bin/ex06_cnn2d_convnext.rs`
- **Rattle** : `Scripts/rattle/ex06_cnn2d_convnext/src/main.rt` (`BUILD.bazel`)
