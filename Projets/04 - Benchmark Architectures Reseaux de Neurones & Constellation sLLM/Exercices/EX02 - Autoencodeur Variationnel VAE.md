---
type: exercice-lab04
projet: LAB-04
famille: F1 — Denses & Représentations
famille_code: F1
exercice_id: EX02
titre: Autoencodeur Variationnel (VAE)
role_constellation: Compression d'embeddings & OOD
inclut_training: true
statut: complet
parametres: "256→128→32→128→256 · ELBO+KL · 64×B1 + B64 + 8 steps"
pyplus_mt_ms: 32.369
rust_mt_ms: 63.884
rattle_mt_ms: 47.861
pyplus_1t_ms: 25.373
rust_1t_ms: 29.15
rattle_1t_ms: 40.101
pyplus_b1_p99_us: 70.6
rust_b1_p99_us: 16.3
rattle_b1_p99_us: 37.3
pyplus_rss_mb: 160.65
rust_rss_mb: 4.92
rattle_rss_mb: 2.29
pyplus_startup_ms: 990.302
rust_startup_ms: 4.09
rattle_startup_ms: 2.59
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

# 🧠 EX02 — Autoencodeur Variationnel (VAE)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F1 — Denses & Représentations`
- **Rôle cible Constellation sLLM** : **Compression d'embeddings & OOD**
- **Paramètres & charge mesurée** : `256→128→32→128→256 · ELBO+KL · 64×B1 + B64 + 8 steps`
- **Entraînement / Fine-tuning inclus** : `Oui`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **32.37** | 25.37 | 0.78× | 33.7 / 70.6 | 7.13 | 22.39 | 990.3 | 160.65 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **63.88** | 29.15 | 0.46× | 10.7 / 16.3 | 28.66 | 36.44 | 4.1 | 4.92 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **47.86** | 40.10 | 0.84× | 16.2 / 37.3 | 21.25 | 25.43 | 2.6 | 2.29 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=dd445bce6537a176 · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Python+** · **Référence `1T`** : **Rattle**
- **Recommandation Constellation sLLM** : **Python+** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex02_vae.py`
- **Rust** : `Scripts/rust/src/bin/ex02_vae.rs`
- **Rattle** : `Scripts/rattle/ex02_vae/src/main.rt` (`BUILD.bazel`)
