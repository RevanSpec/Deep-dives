---
type: exercice-lab04
projet: LAB-04
famille: F5 — Transformers & Routage
famille_code: F5
exercice_id: EX14
titre: Transformer Décodeur sLLM (GQA + RoPE + KV-Cache + LoRA)
role_constellation: Micro-sLLM génératif spécialiste
inclut_training: true
statut: complet
parametres: "4 couches d=256 8Q/2KV · Prefill 64 + 64 tok + B8 + LoRA r=8"
pyplus_mt_ms: 237.128
rust_mt_ms: 294.639
rattle_mt_ms: 253.816
pyplus_1t_ms: 242.843
rust_1t_ms: 255.683
rattle_1t_ms: 268.606
pyplus_b1_p99_us: 1631.6
rust_b1_p99_us: 1294.0
rattle_b1_p99_us: 1070.7
pyplus_rss_mb: 176.07
rust_rss_mb: 15.62
rattle_rss_mb: 15.96
pyplus_startup_ms: 1048.547
rust_startup_ms: 11.803
rattle_startup_ms: 8.835
gagnant_mt: "Python+"
gagnant_1t: "Python+"
langage_recommande_sllm: "Python+ / Rattle"
rattle_proved: true
validation_ok: true
date_mesure: 2026-12-29
tags:
  - exo/lab04-f5-transformer
  - lab
  - lab04
  - benchmark
  - exercice
  - architectures-nn
  - constellation-sllm
---

# 🧠 EX14 — Transformer Décodeur sLLM (GQA + RoPE + KV-Cache + LoRA)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F5 — Transformers & Routage`
- **Rôle cible Constellation sLLM** : **Micro-sLLM génératif spécialiste**
- **Paramètres & charge mesurée** : `4 couches d=256 8Q/2KV · Prefill 64 + 64 tok + B8 + LoRA r=8`
- **Entraînement / Fine-tuning inclus** : `Oui`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **237.13** | 242.84 | 1.02× | 988.8 / 1631.6 | 112.45 | 54.56 | 1048.5 | 176.07 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **294.64** | 255.68 | 0.87× | 646.5 / 1294.0 | 125.98 | 102.16 | 11.8 | 15.62 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **253.82** | 268.61 | 1.06× | 657.9 / 1070.7 | 108.33 | 90.34 | 8.8 | 15.96 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=b264e1b4381ad43f · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Python+** · **Référence `1T`** : **Python+**
- **Recommandation Constellation sLLM** : **Python+ / Rattle** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex14_transformer_decoder.py`
- **Rust** : `Scripts/rust/src/bin/ex14_transformer_decoder.rs`
- **Rattle** : `Scripts/rattle/ex14_transformer_decoder/src/main.rt` (`BUILD.bazel`)
