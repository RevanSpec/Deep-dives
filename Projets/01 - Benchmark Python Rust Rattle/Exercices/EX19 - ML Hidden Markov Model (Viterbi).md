---
type: exercice-benchmark
projet: LAB-01
serie: Série 4 — ML Avancé
exercice_id: EX19
titre: Hidden Markov Model (Forward Log-Space & Viterbi)
categorie: ML — Modèles Graphiques & Séquences
statut: complet
parametres: "180 séq. × T=100, S=20 états, O=24"
python_ms: 1077.966
rust_ms: 50.663
rattle_ms: 40.346
python_min_ms: 1032.546
rust_min_ms: 50.185
rattle_min_ms: 39.781
speedup_rust_vs_python: 21.28
speedup_rattle_vs_python: 26.72
speedup_rattle_vs_rust: 1.26
gagnant: Rattle
checksum: "13686:421680:9a2e0810d91deae6"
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
  - hmm
  - viterbi
python_rss_mb: 11.02
rust_rss_mb: 3.08
rattle_rss_mb: 0.53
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
| **Python (`3.14.4`)** | ✅ Mesuré | **1 078.0** | 1 032.5 | 1 170.0 | 58.28 | 11.02 | 1.0× (réf.) |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **50.66** | 50.19 | 61.16 | 4.811 | 3.08 | **21.3×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **40.35** | 39.78 | 42.63 | 1.425 | 0.53 | **26.7×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `13686:421680:9a2e0810d91deae6`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-23)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python vs Rust (`-O3`)** : Rust exécute **ML — Hidden Markov Model (Forward + Viterbi)** en **50.66 ms** contre **1 078.0 ms** pour Python — soit un facteur d'accélération de **21.3×** en temps de calcul pur.
- **Python vs Rattle (`-O3`)** : Rattle termine en **40.35 ms**, soit **26.7×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.26×** (40.35 ms vs 50.66 ms).
- **Explication technique** : Le treillis HMM sollicite simultanément le semi-anneau `log-sum-exp` (intensif en `exp()`/`ln()` pour éviter l'underflow $10^{-110}$) et le semi-anneau `max-plus` de Viterbi avec remontée de *backpointers*.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex19_ml_hmm_viterbi.py`
- **Rust** : `Scripts/rust/src/bin/ex19_ml_hmm_viterbi.rs`
- **Rattle** : `Scripts/rattle/ex19_ml_hmm_viterbi/src/main.rt` (`BUILD.bazel`)
