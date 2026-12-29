---
type: exercice-lab04
projet: LAB-04
famille: F3 — Récurrents & État O(1)
famille_code: F3
exercice_id: EX08
titre: GRU (2 couches + BPTT)
role_constellation: Agent streaming état O(1)
inclut_training: true
statut: complet
parametres: "2 couches d=192 L=64 · 32×B1 + B16 + BPTT 4 steps L=32"
pyplus_mt_ms: 341.347
rust_mt_ms: 324.063
rattle_mt_ms: 355.074
pyplus_1t_ms: 301.943
rust_1t_ms: 320.302
rattle_1t_ms: 348.646
pyplus_b1_p99_us: 6523.0
rust_b1_p99_us: 3460.2
rattle_b1_p99_us: 3068.8
pyplus_rss_mb: 170.91
rust_rss_mb: 12.76
rattle_rss_mb: 14.8
pyplus_startup_ms: 951.911
rust_startup_ms: 4.761
rattle_startup_ms: 3.862
gagnant_mt: "Rust"
gagnant_1t: "Python+"
langage_recommande_sllm: "Rust / Rattle"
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

# 🧠 EX08 — GRU (2 couches + BPTT)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F3 — Récurrents & État O(1)`
- **Rôle cible Constellation sLLM** : **Agent streaming état O(1)**
- **Paramètres & charge mesurée** : `2 couches d=192 L=64 · 32×B1 + B16 + BPTT 4 steps L=32`
- **Entraînement / Fine-tuning inclus** : `Oui`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **341.35** | 301.94 | 0.88× | 4453.5 / 6523.0 | 89.82 | 93.49 | 951.9 | 170.91 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **324.06** | 320.30 | 0.99× | 2891.2 / 3460.2 | 88.60 | 141.49 | 4.8 | 12.76 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **355.07** | 348.65 | 0.98× | 2670.1 / 3068.8 | 112.00 | 150.81 | 3.9 | 14.80 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=280282ea676e56ed · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Rust** · **Référence `1T`** : **Python+**
- **Recommandation Constellation sLLM** : **Rust / Rattle** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex08_gru.py`
- **Rust** : `Scripts/rust/src/bin/ex08_gru.rs`
- **Rattle** : `Scripts/rattle/ex08_gru/src/main.rt` (`BUILD.bazel`)
