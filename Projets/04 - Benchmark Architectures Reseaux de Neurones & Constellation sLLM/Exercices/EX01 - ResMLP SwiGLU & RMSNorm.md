---
type: exercice-lab04
projet: LAB-04
famille: F1 — Denses & Représentations
famille_code: F1
exercice_id: EX01
titre: ResMLP / SwiGLU + RMSNorm
role_constellation: Routeur / Classifieur rapide
inclut_training: true
statut: complet
parametres: "4 blocs d=256 h=512 · 64×B1 + B64 + 8 steps AdamW"
pyplus_mt_ms: 130.886
rust_mt_ms: 314.194
rattle_mt_ms: 294.234
pyplus_1t_ms: 171.738
rust_1t_ms: 215.59
rattle_1t_ms: 217.237
pyplus_b1_p99_us: 555.2
rust_b1_p99_us: 687.0
rattle_b1_p99_us: 827.5
pyplus_rss_mb: 185.36
rust_rss_mb: 24.59
rattle_rss_mb: 23.44
pyplus_startup_ms: 921.454
rust_startup_ms: 8.572
rattle_startup_ms: 11.065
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

# 🧠 EX01 — ResMLP / SwiGLU + RMSNorm

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F1 — Denses & Représentations`
- **Rôle cible Constellation sLLM** : **Routeur / Classifieur rapide**
- **Paramètres & charge mesurée** : `4 blocs d=256 h=512 · 64×B1 + B64 + 8 steps AdamW`
- **Entraînement / Fine-tuning inclus** : `Oui`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **130.89** | 171.74 | 1.31× | 218.4 / 555.2 | 19.73 | 94.31 | 921.5 | 185.36 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **314.19** | 215.59 | 0.69× | 279.7 / 687.0 | 67.02 | 217.36 | 8.6 | 24.59 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **294.23** | 217.24 | 0.74× | 387.0 / 827.5 | 59.40 | 208.50 | 11.1 | 23.44 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=cc7e6651aa91e6ef · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Python+** · **Référence `1T`** : **Python+**
- **Recommandation Constellation sLLM** : **Python+** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex01_resmlp.py`
- **Rust** : `Scripts/rust/src/bin/ex01_resmlp.rs`
- **Rattle** : `Scripts/rattle/ex01_resmlp/src/main.rt` (`BUILD.bazel`)
