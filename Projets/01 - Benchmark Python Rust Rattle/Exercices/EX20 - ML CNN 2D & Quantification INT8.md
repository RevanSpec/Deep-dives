---
type: exercice-benchmark
projet: LAB-01
serie: Série 4 — ML Avancé
exercice_id: EX20
titre: Vision CNN 2D + Inférence Quantifiée INT8
categorie: ML — Vision & TinyML Quantifié
statut: complet
parametres: "96 img 28×28, 2×Conv3×3 + Dense INT8"
python_ms: 3945.533
rust_ms: 22.968
rattle_ms: 40.965
python_min_ms: 3917.344
rust_min_ms: 22.837
rattle_min_ms: 40.786
speedup_rust_vs_python: 171.78
speedup_rattle_vs_python: 96.31
speedup_rattle_vs_rust: 0.56
gagnant: Python+
checksum: "1:94831d0ec16d0417:71753"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-25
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
python_rss_mb: 14.16
rust_rss_mb: 2.77
rattle_rss_mb: 0.88
python_plus_ms: 10.106
python_plus_min_ms: 9.973
python_plus_rss_mb: 156.56
speedup_pyplus_vs_python: 390.41
speedup_rust_vs_pyplus: 0.44
speedup_rattle_vs_pyplus: 0.25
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
| **Python (`3.14.4`)** | ✅ Mesuré | **3 945.5** | 3 917.3 | 3 963.7 | 21.27 | 14.16 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **10.11** | 9.973 | 10.74 | 0.300 | 156.56 | **390.4×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **22.97** | 22.84 | 23.57 | 0.354 | 2.77 | **171.8×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **40.97** | 40.79 | 41.88 | 0.447 | 0.88 | **96.3×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `1:94831d0ec16d0417:71753`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **ML — Vision CNN 2D + Dense Quantifié INT8** en **10.11 ms** contre **3 945.5 ms** pour Python pur — soit un gain de **390.4×**.
- **Python vs Rust (`-O3`)** : Rust exécute **ML — Vision CNN 2D + Dense Quantifié INT8** en **22.97 ms** contre **3 945.5 ms** pour Python — soit un facteur d'accélération de **171.8×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Python+ devance Rust de **2.27×** (10.11 ms vs 22.97 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **40.97 ms**, soit **96.3×** plus rapide que Python.
- **Rust vs Rattle** : Rust devance Rattle de **1.78×** (22.97 ms vs 40.97 ms).
- **Explication technique** : Cas phare du TinyML embarqué : fenêtres glissantes 4D `Conv2D 3×3` avec `padding` + `MaxPool 2×2`, suivies d'une quantification symétrique `FP64 → INT8` et d'un produit matriciel entier `i8 × i8 → i32` formellement sûr.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex20_ml_cnn_int8.py`
- **Rust** : `Scripts/rust/src/bin/ex20_ml_cnn_int8.rs`
- **Rattle** : `Scripts/rattle/ex20_ml_cnn_int8/src/main.rt` (`BUILD.bazel`)
