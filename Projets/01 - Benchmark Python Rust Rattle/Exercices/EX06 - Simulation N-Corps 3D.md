---
type: exercice-benchmark
projet: LAB-01
serie: Série 2 — Complexes & Cas limites
exercice_id: EX06
titre: Simulation N-Corps 3D & Singularités rasantes
categorie: Physique & Singularités
statut: complet
parametres: "32 corps 3D × 2 000 pas"
python_ms: 402.948
rust_ms: 7.524
rattle_ms: 7.492
python_min_ms: 398.643
rust_min_ms: 7.452
rattle_min_ms: 7.417
speedup_rust_vs_python: 53.56
speedup_rattle_vs_python: 53.78
speedup_rattle_vs_rust: 1.0
gagnant: Rattle
checksum: "110:3372883254:64326936196"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-25
tags:
  - exo/s2-complexes
  - lab
  - benchmark
  - exercice
  - serie2
  - physique
  - cas-limites
python_rss_mb: 10.7
rust_rss_mb: 1.97
rattle_rss_mb: 0.38
python_plus_ms: 8.351
python_plus_min_ms: 8.19
python_plus_rss_mb: 154.8
speedup_pyplus_vs_python: 48.25
speedup_rust_vs_pyplus: 1.11
speedup_rattle_vs_pyplus: 1.11
---

# 🪐 EX06 — Simulation N-Corps 3D & Singularités rasantes

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[00 - Dashboard Lab|Dashboard Lab]]

---

## 🎯 Description & Cas limites testés

- **Calcul complexe** : Intégrateur symplectique **Velocity-Verlet** en 3D sur `32` corps gravitationnels en interaction mutuelle complète ($O(N^2)$) pendant `2 000` pas de temps ($\approx 10^6$ évaluations `1 / sqrt(r² + ε²)` et `1 / r³` avec 18 variables flottantes actives par paire).
- **Cas limites intégrés** :
  1. **Quasi-singularité / collision rasante** : les corps 1 et 2 démarrent à seulement $\Delta x = 10^{-7}$ avec des vitesses opposées ($\pm 50$), testant la régularisation de Plummer ($\epsilon^2 = 10^{-9}$) pour éviter toute explosion en `1.0 / 0.0 = Inf` ou `NaN`.
  2. **Disparité extrême d'échelles ($10^{12} : 1$)** : masse centrale $10^6$ face à une micro-poussière test de masse $10^{-6}$ (sensibilité à la perte de précision lors de la compensation d'impulsion totale $\sum m_i \mathbf{v}_i = \mathbf{0}$).
  3. **Paramétrisation rationnelle du cercle** $\left(\frac{1-t^2}{1+t^2}, \frac{2t}{1+t^2}\right)$ : élimine tout écart ULP lié aux implémentations `sin`/`cos` de `libm`.
- **Checksum déterministe** : `<finite_ok><momentum_ok><energy_ok>:<E0_x10>:<Ef_x10>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **402.9** | 398.6 | 415.8 | 6.758 | 10.70 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **8.351** | 8.190 | 8.761 | 0.219 | 154.80 | **48.3×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **7.524** | 7.452 | 7.637 | 0.069 | 1.97 | **53.6×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **7.492** | 7.417 | 7.620 | 0.077 | 0.38 | **53.8×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `110:3372883254:64326936196`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **Simulation N-Corps 3D & Singularités** en **8.351 ms** contre **402.9 ms** pour Python pur — soit un gain de **48.3×**.
- **Python vs Rust (`-O3`)** : Rust exécute **Simulation N-Corps 3D & Singularités** en **7.524 ms** contre **402.9 ms** pour Python — soit un facteur d'accélération de **53.6×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Rust devance Python+ de **1.11×** (7.524 ms vs 8.351 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **7.492 ms**, soit **53.8×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.00×** (7.492 ms vs 7.524 ms).
- **Explication technique** : La simulation N-corps 3D combine forte pression sur les registres flottants (18 variables `f64` actives), instruction matérielle `sqrtsd`/`vsqrtpd` et divisions en chaîne, tout en absorbant sans `NaN` la quasi-collision à $10^{-7}$ et le ratio de masse $10^{12}:1$.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex06_nbody.py`
- **Rust** : `Scripts/rust/src/bin/ex06_nbody.rs`
- **Rattle** : `Scripts/rattle/ex06_nbody/src/main.rt` (`BUILD.bazel`)
