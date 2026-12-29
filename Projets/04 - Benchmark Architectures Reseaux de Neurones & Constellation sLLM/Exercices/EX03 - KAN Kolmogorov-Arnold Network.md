---
type: exercice-lab04
projet: LAB-04
famille: F1 — Denses & Représentations
famille_code: F1
exercice_id: EX03
titre: KAN (Kolmogorov-Arnold B-Splines)
role_constellation: Régression scientifique / symbolique
inclut_training: true
statut: complet
parametres: "32→32→16→8 · B-splines deg 3 G=8 · 64×B1 + B64 + 6 steps"
pyplus_mt_ms: 12.702
rust_mt_ms: 4.177
rattle_mt_ms: 6.437
pyplus_1t_ms: 10.56
rust_1t_ms: 5.935
rattle_1t_ms: 6.506
pyplus_b1_p99_us: 78.8
rust_b1_p99_us: 5.8
rattle_b1_p99_us: 7.3
pyplus_rss_mb: 158.25
rust_rss_mb: 3.61
rattle_rss_mb: 1.21
pyplus_startup_ms: 1127.431
rust_startup_ms: 3.523
rattle_startup_ms: 1.463
gagnant_mt: "Rust"
gagnant_1t: "Rust"
langage_recommande_sllm: "Rust"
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

# 🧠 EX03 — KAN (Kolmogorov-Arnold B-Splines)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F1 — Denses & Représentations`
- **Rôle cible Constellation sLLM** : **Régression scientifique / symbolique**
- **Paramètres & charge mesurée** : `32→32→16→8 · B-splines deg 3 G=8 · 64×B1 + B64 + 6 steps`
- **Entraînement / Fine-tuning inclus** : `Oui`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **12.70** | 10.56 | 0.83× | 27.8 / 78.8 | 3.50 | 6.03 | 1127.4 | 158.25 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **4.18** | 5.93 | 1.42× | 3.4 / 5.8 | 2.00 | 2.02 | 3.5 | 3.61 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **6.44** | 6.51 | 1.01× | 7.0 / 7.3 | 3.40 | 2.41 | 1.5 | 1.21 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=5b6283e3532721a5 · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Python+** · **Référence `1T`** : **Rust**
- **Recommandation Constellation sLLM** : **Python+** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex03_kan.py`
- **Rust** : `Scripts/rust/src/bin/ex03_kan.rs`
- **Rattle** : `Scripts/rattle/ex03_kan/src/main.rt` (`BUILD.bazel`)
