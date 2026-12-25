---
type: exercice-benchmark
projet: LAB-01
serie: Série 4 — ML Avancé
exercice_id: EX19
titre: Hidden Markov Model (Forward Log-Space & Viterbi)
categorie: ML — Modèles Graphiques & Séquences
statut: complet
parametres: "180 séq. × T=100, S=20 états, O=24"
python_ms: 1047.018
rust_ms: 48.531
rattle_ms: 38.559
python_min_ms: 1030.206
rust_min_ms: 48.261
rattle_min_ms: 37.325
speedup_rust_vs_python: 21.57
speedup_rattle_vs_python: 27.15
speedup_rattle_vs_rust: 1.26
gagnant: Rattle
checksum: "13686:421680:9a2e0810d91deae6"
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
  - hmm
  - viterbi
python_rss_mb: 11.29
rust_rss_mb: 3.04
rattle_rss_mb: 0.53
python_plus_ms: 49.462
python_plus_min_ms: 48.676
python_plus_rss_mb: 155.52
speedup_pyplus_vs_python: 21.17
speedup_rust_vs_pyplus: 1.02
speedup_rattle_vs_pyplus: 1.28
---

# ⛓️ EX19 — Machine Learning : Hidden Markov Model (`Forward Log-Sum-Exp + Viterbi`)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[03 - Analyse Rattle pour le Machine Learning|Analyse Rattle & ML]]

---

## 🎯 Algorithme ML & Ce qu'il teste sur Rattle

- **Algorithme (1 exo = 1 algo)** : Inférence probabiliste exacte sur **Modèle de Markov Caché (HMM)** à `S = 20` états latents et `O = 24` symboles observables sur `180` séquences temporelles de longueur `T = 100` ($7{,}2 \times 10^6$ transitions de treillis évaluées) :
  1. **Algorithme Forward en log-probabilités (`log-sum-exp`)** : calcule $\ln P(x_{1:T})$ sans jamais subir l'*underflow* exponentiel ($P \approx 10^{-110} \to 0$ en probabilités naïves sur séquences longues).
  2. **Décodage dynamique de Viterbi (`max-sum` + `backpointers`)** : reconstruit par remontée arrière la séquence d'états cachés MAP $\arg\max_{z_{1:T}} P(z_{1:T} \mid x_{1:T})$ et la compare aux vrais états générateurs.
- **Checksum déterministe** : `<etats_retrouves_sur_18000>:<somme_log_vraisemblance_x10>:<fnv1a_chemins_viterbi_hex>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **1 047.0** | 1 030.2 | 1 073.6 | 18.52 | 11.29 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **49.46** | 48.68 | 55.24 | 2.697 | 155.52 | **21.2×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **48.53** | 48.26 | 49.57 | 0.533 | 3.04 | **21.6×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **38.56** | 37.33 | 45.50 | 3.770 | 0.53 | **27.2×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `13686:421680:9a2e0810d91deae6`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **ML — Hidden Markov Model (Forward + Viterbi)** en **49.46 ms** contre **1 047.0 ms** pour Python pur — soit un gain de **21.2×**.
- **Python vs Rust (`-O3`)** : Rust exécute **ML — Hidden Markov Model (Forward + Viterbi)** en **48.53 ms** contre **1 047.0 ms** pour Python — soit un facteur d'accélération de **21.6×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Rust devance Python+ de **1.02×** (48.53 ms vs 49.46 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **38.56 ms**, soit **27.2×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.26×** (38.56 ms vs 48.53 ms).
- **Explication technique** : Le treillis HMM sollicite simultanément le semi-anneau `log-sum-exp` (intensif en `exp()`/`ln()` pour éviter l'underflow $10^{-110}$) et le semi-anneau `max-plus` de Viterbi avec remontée de *backpointers*.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex19_ml_hmm_viterbi.py`
- **Rust** : `Scripts/rust/src/bin/ex19_ml_hmm_viterbi.rs`
- **Rattle** : `Scripts/rattle/ex19_ml_hmm_viterbi/src/main.rt` (`BUILD.bazel`)
