---
type: exercice-benchmark
projet: LAB-01
serie: Série 2 — Complexes & Cas limites
exercice_id: EX08
titre: Mandelbrot Profond & Torture IEEE-754
categorie: Flottants & Cas limites IEEE-754
statut: complet
parametres: "200×200×1000 + 1,6M cas IEEE-754"
python_ms: 4716.143
rust_ms: 139.459
rattle_ms: 140.959
python_min_ms: 4012.383
rust_min_ms: 138.786
rattle_min_ms: 140.134
speedup_rust_vs_python: 33.82
speedup_rattle_vs_python: 33.46
speedup_rattle_vs_rust: 0.99
gagnant: Rust
checksum: "39240704:30214:200000:100000:100000:100000:29200000"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-23
tags:
  - exo/s2-complexes
  - lab
  - benchmark
  - exercice
  - serie2
  - ieee754
  - cas-limites
python_rss_mb: 10.65
rust_rss_mb: 2.06
rattle_rss_mb: 0.38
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
| **Python (`3.14.4`)** | ✅ Mesuré | **4 716.1** | 4 012.4 | 4 909.2 | 389.9 | 10.65 | 1.0× (réf.) |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **139.5** | 138.8 | 142.4 | 1.476 | 2.06 | **33.8×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **141.0** | 140.1 | 148.0 | 3.263 | 0.38 | **33.5×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `39240704:30214:200000:100000:100000:100000:29200000`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-23)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python vs Rust (`-O3`)** : Rust exécute **Mandelbrot Profond & Torture IEEE-754** en **139.5 ms** contre **4 716.1 ms** pour Python — soit un facteur d'accélération de **33.8×** en temps de calcul pur.
- **Python vs Rattle (`-O3`)** : Rattle termine en **141.0 ms**, soit **33.5×** plus rapide que Python.
- **Rust vs Rattle** : Rust devance Rattle de **1.01×** (139.5 ms vs 141.0 ms).
- **Explication technique** : Double stress : divergence de branchement extrême dans la Vallée des Hippocampes, puis traversée de `NaN`, `±Inf`, `-0.0`, dénormalisés `5e-324` (coûteux sur FPU x86) et sommation compensée de Neumaier qui prouve le respect strict de l'associativité IEEE-754 en `-O3`.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex08_ieee754_mandelbrot.py`
- **Rust** : `Scripts/rust/src/bin/ex08_ieee754_mandelbrot.rs`
- **Rattle** : `Scripts/rattle/ex08_ieee754_mandelbrot/src/main.rt` (`BUILD.bazel`)
