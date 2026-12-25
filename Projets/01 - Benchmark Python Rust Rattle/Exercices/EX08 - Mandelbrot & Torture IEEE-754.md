---
type: exercice-benchmark
projet: LAB-01
serie: Série 2 — Complexes & Cas limites
exercice_id: EX08
titre: Mandelbrot Profond & Torture IEEE-754
categorie: Flottants & Cas limites IEEE-754
statut: complet
parametres: "200×200×1000 + 1,6M cas IEEE-754"
python_ms: 4072.217
rust_ms: 138.835
rattle_ms: 139.778
python_min_ms: 4015.144
rust_min_ms: 138.647
rattle_min_ms: 139.47
speedup_rust_vs_python: 29.33
speedup_rattle_vs_python: 29.13
speedup_rattle_vs_rust: 0.99
gagnant: Rust
checksum: "39240704:30214:200000:100000:100000:100000:29200000"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-25
tags:
  - exo/s2-complexes
  - lab
  - benchmark
  - exercice
  - serie2
  - ieee754
  - cas-limites
python_rss_mb: 10.77
rust_rss_mb: 2.02
rattle_rss_mb: 0.38
python_plus_ms: 143.119
python_plus_min_ms: 142.179
python_plus_rss_mb: 154.19
speedup_pyplus_vs_python: 28.45
speedup_rust_vs_pyplus: 1.03
speedup_rattle_vs_pyplus: 1.02
---

# 🌀 EX08 — Mandelbrot Profond & Torture IEEE-754

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[00 - Dashboard Lab|Dashboard Lab]]

---

## 🎯 Description & Cas limites testés

- **Partie 1 — Zoom profond dans la Vallée des Hippocampes (Mandelbrot)** :
  - Grille `200 × 200` à l'échelle $10^{-7}$ autour de `(-0.743643887037151, 0.131825904205330)` avec plafond `1 000` itérations : forte divergence de branchement entre pixels intérieurs non échappés et filaments chaotiques.
- **Partie 2 — Torture des cas pathologiques IEEE-754 (`1 600 000` valeurs)** :
  1. **`NaN` silencieux** : propagation de `NaN + i` et génération de `NaN` par forme indéterminée `(+Inf) + (-Inf)`.
  2. **Infinis (`±Inf`)** et **zéros signés (`-0.0` vs `+0.0`)** : test que `-0.0 == 0.0` tout en préservant le bit de signe négatif (`is_sign_negative` / `copysign`).
  3. **Dénormalisés / subnormaux matériels** : `from_bits(1)` ($\approx 5 \times 10^{-324}$), underflow contrôlé `min_sub * 0.5 -> +0.0` et survie en zone subnormale `(max_sub * 0.5) * 2.0 < DBL_MIN` (qui pénalise souvent le microcode FPU x86).
  4. **Annulation catastrophique (*catastrophic cancellation*)** : injection de `100 000` paires de pics géants $\pm 2^{50}$ noyant `800 000` petits incréments de $2^{-9}$ (écart d'exposant de **59 bits > 53 bits de mantisse IEEE-754** : une addition naïve perd 100 % des petits termes, tandis que la **sommation compensée de Neumaier** restitue la somme analytique exacte au bit près ! Prouve aussi que l'optimiseur `-O3` ne casse pas la sémantique IEEE-754).
- **Checksum déterministe** : `<iters>:<interior>:<nans>:<infs>:<neg_zeros>:<subnormals>:<neumaier_exact>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **4 072.2** | 4 015.1 | 4 254.4 | 95.31 | 10.77 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **143.1** | 142.2 | 144.0 | 0.642 | 154.19 | **28.5×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **138.8** | 138.6 | 141.6 | 1.452 | 2.02 | **29.3×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **139.8** | 139.5 | 143.7 | 2.161 | 0.38 | **29.1×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `39240704:30214:200000:100000:100000:100000:29200000`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **Mandelbrot Profond & Torture IEEE-754** en **143.1 ms** contre **4 072.2 ms** pour Python pur — soit un gain de **28.5×**.
- **Python vs Rust (`-O3`)** : Rust exécute **Mandelbrot Profond & Torture IEEE-754** en **138.8 ms** contre **4 072.2 ms** pour Python — soit un facteur d'accélération de **29.3×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Rust devance Python+ de **1.03×** (138.8 ms vs 143.1 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **139.8 ms**, soit **29.1×** plus rapide que Python.
- **Rust vs Rattle** : Rust devance Rattle de **1.01×** (138.8 ms vs 139.8 ms).
- **Explication technique** : Double stress : divergence de branchement extrême dans la Vallée des Hippocampes, puis traversée de `NaN`, `±Inf`, `-0.0`, dénormalisés `5e-324` (coûteux sur FPU x86) et sommation compensée de Neumaier qui prouve le respect strict de l'associativité IEEE-754 en `-O3`.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex08_ieee754_mandelbrot.py`
- **Rust** : `Scripts/rust/src/bin/ex08_ieee754_mandelbrot.rs`
- **Rattle** : `Scripts/rattle/ex08_ieee754_mandelbrot/src/main.rt` (`BUILD.bazel`)
