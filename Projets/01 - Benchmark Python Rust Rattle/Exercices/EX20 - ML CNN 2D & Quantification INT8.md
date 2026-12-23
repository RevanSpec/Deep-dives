---
type: exercice-benchmark
projet: LAB-01
serie: Série 4 — ML Avancé
exercice_id: EX20
titre: Vision CNN 2D + Inférence Quantifiée INT8
categorie: ML — Vision & TinyML Quantifié
statut: complet
parametres: "96 img 28×28, 2×Conv3×3 + Dense INT8"
python_ms: 3985.917
rust_ms: 23.053
rattle_ms: 41.709
python_min_ms: 3954.124
rust_min_ms: 22.823
rattle_min_ms: 40.967
speedup_rust_vs_python: 172.9
speedup_rattle_vs_python: 95.56
speedup_rattle_vs_rust: 0.55
gagnant: Rust
checksum: "1:94831d0ec16d0417:71753"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-23
tags:
  - exo/s4-ml-avance
  - lab
  - benchmark
  - exercice
  - serie4
  - machine-learning
  - cnn
  - quantization
  - int8
python_rss_mb: 13.86
rust_rss_mb: 2.78
rattle_rss_mb: 0.88
---

# 👁️ EX20 — Machine Learning : Vision CNN 2D + Inférence Quantifiée `INT8 → INT32`

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[03 - Analyse Rattle pour le Machine Learning|Analyse Rattle & ML]]

---

## 🎯 Algorithme ML & Ce qu'il teste sur Rattle

- **Algorithme (1 exo = 1 algo)** : Pipeline d'inférence **Réseau de Neurones Convolutif 2D + Quantification `INT8` (TinyML / Edge AI)** sur un lot de `96` images `28 × 28` à 10 classes géométriques :
  1. `Conv2D 3×3` (`1 → 8` filtres, `padding = 1`) + `ReLU` + `MaxPool2D 2×2` (`28×28 → 14×14`).
  2. `Conv2D 3×3` (`8 → 16` filtres, `padding = 1`) + `ReLU` + `MaxPool2D 2×2` (`14×14 → 7×7`, soit `784` activations).
  3. **Calibration symétrique dynamique `FP64 → INT8` (`[-127, +127]`)** suivie d'une couche dense entièrement calculée en **arithmétique entière `i8 × i8 → accumulateur i32`** avant dé-quantification vers les 10 logits finaux.
- **Ce que cela vérifie sur Rattle** :
  - C'est **le cas d'usage cible par excellence de Rattle en IA embarquée** : indexation spatiale 4D à fenêtres glissantes avec effets de bord (`padding = 1`) + noyau entier quantifié `i8 → i32` garanti formellement sans débordement mémoire ni *Undefined Behavior*.
- **Checksum déterministe** : `<bornes_int8_ok>:<fnv1a_histogramme_classes_hex>:<somme_l1_logits_x100>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **3 985.9** | 3 954.1 | 4 117.6 | 67.92 | 13.86 | 1.0× (réf.) |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **23.05** | 22.82 | 24.15 | 0.542 | 2.78 | **172.9×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **41.71** | 40.97 | 43.90 | 1.188 | 0.88 | **95.6×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `1:94831d0ec16d0417:71753`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-23)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python vs Rust (`-O3`)** : Rust exécute **ML — Vision CNN 2D + Dense Quantifié INT8** en **23.05 ms** contre **3 985.9 ms** pour Python — soit un facteur d'accélération de **172.9×** en temps de calcul pur.
- **Python vs Rattle (`-O3`)** : Rattle termine en **41.71 ms**, soit **95.6×** plus rapide que Python.
- **Rust vs Rattle** : Rust devance Rattle de **1.81×** (23.05 ms vs 41.71 ms).
- **Explication technique** : Cas phare du TinyML embarqué : fenêtres glissantes 4D `Conv2D 3×3` avec `padding` + `MaxPool 2×2`, suivies d'une quantification symétrique `FP64 → INT8` et d'un produit matriciel entier `i8 × i8 → i32` formellement sûr.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex20_ml_cnn_int8.py`
- **Rust** : `Scripts/rust/src/bin/ex20_ml_cnn_int8.rs`
- **Rattle** : `Scripts/rattle/ex20_ml_cnn_int8/src/main.rt` (`BUILD.bazel`)
