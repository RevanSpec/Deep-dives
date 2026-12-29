---
type: exercice-lab04
projet: LAB-04
famille: F6 — Graphes & Relationnel
famille_code: F6
exercice_id: EX17
titre: GNN (GCN + GraphSAGE CSR)
role_constellation: Knowledge-Graph RAG & analyse AST/code
inclut_training: true
statut: complet
parametres: "3 couches V=4096 E=49k d=64 · 64 ego B1 + Full + 8 epochs AdamW"
pyplus_mt_ms: 850.856
rust_mt_ms: 165.144
rattle_mt_ms: 195.796
pyplus_1t_ms: 121.391
rust_1t_ms: 176.683
rattle_1t_ms: 248.604
pyplus_b1_p99_us: 168.1
rust_b1_p99_us: 12.9
rattle_b1_p99_us: 27.6
pyplus_rss_mb: 186.23
rust_rss_mb: 20.3
rattle_rss_mb: 17.3
pyplus_startup_ms: 1532.408
rust_startup_ms: 5.864
rattle_startup_ms: 3.884
gagnant_mt: "Rust"
gagnant_1t: "Python+"
langage_recommande_sllm: "Rust"
rattle_proved: true
validation_ok: true
date_mesure: 2026-12-29
tags:
  - exo/lab04-f6-graph
  - lab
  - lab04
  - benchmark
  - exercice
  - architectures-nn
  - constellation-sllm
---

# 🧠 EX17 — GNN (GCN + GraphSAGE CSR)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]]

---

## 🎯 Architecture & Rôle dans la Constellation sLLM

- **Famille** : `F6 — Graphes & Relationnel`
- **Rôle cible Constellation sLLM** : **Knowledge-Graph RAG & analyse AST/code**
- **Paramètres & charge mesurée** : `3 couches V=4096 E=49k d=64 · 64 ego B1 + Full + 8 epochs AdamW`
- **Entraînement / Fine-tuning inclus** : `Oui`

---

## 📊 Résultats mesurés (`MT` 8T réel · `1T` référence)

<!-- BENCH_TABLE_START -->

| Langage / Pile | Total MT (ms) | Total 1T (ms) | Scale MT/1T | Streaming `B=1` P50 / P99 (µs) | Batch (ms) | Train (ms) | Boot (ms) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python+** (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) | **850.86** | 121.39 | 0.14× | 68.3 / 168.1 | 231.34 | 537.14 | 1532.4 | 186.23 |
| **Rust** (`rustc 1.100.1 (20ddd0171 2026-11-25)`, `target-cpu=native` + Rayon) | **165.14** | 176.68 | 1.07× | 7.5 / 12.9 | 27.82 | 132.59 | 5.9 | 20.30 |
| **Rattle** (`proved-o3 AnTT`, `Simd<f32,8>`) | **195.80** | 248.60 | 1.27× | 13.1 / 27.6 | 24.03 | 171.09 | 3.9 | 17.30 |

> [!check] Validation numérique & discrète (✅ CONFORME)
> exact=64c77357c7fd91ec · Machine : `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)`, `8T` vs `1T`, mesuré le `2026-12-29`).

<!-- BENCH_TABLE_END -->

---

## 🔍 Analyse architecturale & Choix de langage sLLM

<!-- BENCH_ANALYSIS_START -->
- **Gagnant Conditions Réelles (`MT`)** : **Rust** · **Référence `1T`** : **Python+**
- **Recommandation Constellation sLLM** : **Rust** (arbitrage latence `B=1` P99, débit batch, RAM `Max RSS`, temps de démarrage et preuve formelle `AnTT`).
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python+** : `Scripts/python_plus/ex17_gnn_gcn_sage.py`
- **Rust** : `Scripts/rust/src/bin/ex17_gnn_gcn_sage.rs`
- **Rattle** : `Scripts/rattle/ex17_gnn_gcn_sage/src/main.rt` (`BUILD.bazel`)
