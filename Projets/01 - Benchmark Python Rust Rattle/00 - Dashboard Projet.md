---
type: projet-lab
id: LAB-01
titre: Benchmark Python vs Rust vs Rattle
statut: termine
priorite: haute
categorie: benchmark
avancement: 100
date_creation: 2026-12-22
date_maj: 2026-12-27
resume: Comparaison exhaustive sur 28 exercices (Fondamentaux + Cas limites + 10 algos ML + 8 Angles Morts : Multi-thread, Async, Rattle Pur SIMD/AnTT, OS I/O, RAM/P99, dyn/Génériques, Erreurs/Fuzzing, GNN/MCMC/INT4) sous Linux x86-64 entre Python 3.14, Rust 1.100 (-O3 LTO) et Rattle (proved-o3).
tags:
  - cat/dashboard
  - lab
  - projet
  - benchmark
  - python
  - rust
  - rattle
---

# ⚡ LAB-01 — Benchmark Python vs Rust vs Rattle

← Retour au [[00 - Dashboard Lab|Dashboard Général du Lab]]

> [!abstract] Objectif du projet
> Mesurer rigoureusement les écarts de performance, d'empreinte mémoire (`Max RSS`) et de latence (`P99`) entre **Python**, **Rust** et **Rattle** (le langage système open-source formellement vérifié d'Anthropic — `anthropics/rattle`) sur **28 exercices strictement identiques répartis en 5 séries (Fondamentaux, Cas limites, ML Classique, ML Avancé, et 8 Angles Morts système/compilateur/ML)**, avec validation déterministe à 100 % des checksums.

---

## 🎨 Légende des couleurs du Graphe Obsidian (`.obsidian/graph.json`)

| Couleur | Catégorie | Requête / Tag Graphe | Notes concernées |
|---|---|---|---|
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#EAB308;vertical-align:middle;"></span> **Or** `#EAB308` | **Dashboards & Pilotage** | `tag:#cat/dashboard` | `00 - Dashboard Lab`, `00 - Dashboard Projet` |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#EC4899;vertical-align:middle;"></span> **Rose Magenta** `#EC4899` | **Analyses & Cartographies** | `tag:#cat/analyse` | `03 - Analyse Rattle ML`, `04 - Cartographie`, `05 - Synthèse Globale` |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#06B6D4;vertical-align:middle;"></span> **Cyan** `#06B6D4` | **Guides & Documentation** | `tag:#cat/documentation` | `Guide - Organisation`, `02 - Installation Rattle`, `README` |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#94A3B8;vertical-align:middle;"></span> **Gris Ardoise** `#94A3B8` | **Templates & Modèles** | `tag:#cat/template` | `Template - Projet Lab`, `Template - Exercice Benchmark` |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#3B82F6;vertical-align:middle;"></span> **Bleu Roi** `#3B82F6` | **Série 1 — Fondamentaux** | `tag:#exo/s1-fondamentaux` | `EX01` → `EX05` (CPU, boucles, matrices, tri, HashMap) |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#F97316;vertical-align:middle;"></span> **Orange Vif** `#F97316` | **Série 2 — Complexes & Cas limites** | `tag:#exo/s2-complexes` | `EX06` → `EX10` (N-Corps, u128, IEEE-754, Dijkstra, N-Reines) |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#22C55E;vertical-align:middle;"></span> **Vert Émeraude** `#22C55E` | **Série 3 — Machine Learning** | `tag:#exo/s3-ml` | `EX11` → `EX15` (LogReg, K-Means++, GBDT, MLP, Transformer) |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#A855F7;vertical-align:middle;"></span> **Violet Améthyste** `#A855F7` | **Série 4 — ML Avancé** | `tag:#exo/s4-ml-avance` | `EX16` → `EX20` (SVM RBF, PCA, KD-Tree, HMM, CNN INT8) |
| <span style="display:inline-block;width:12px;height:12px;border-radius:50%;background:#EF4444;vertical-align:middle;"></span> **Rouge Carmin** `#EF4444` | **Série 5 — Angles Morts (8/8)** | `tag:#exo/s5-angles-morts` | `EX21` → `EX28` (Threads, Async, SIMD/AnTT, I/O, RAM/P99, dyn, Fuzz, GNN/MCMC/INT4) |

---

## 🏆 Vue rapide des scores (Obsidian Base dynamique)

![[01 - Exercices.base]]

---

## 📊 Tableau comparatif & Graphique (auto-généré par le runner)

<!-- DASHBOARD_SCORES_START -->
> [!summary] Synthèse globale — Run du `2026-12-25 23:02:44`
> - **Environnement** : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (`Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz`)
> - **Versions** : Python `3.14.4` · Python+ `NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1` · Rust `1.100.1 (20ddd0171 2026-11-25)` · Rattle `bootstrapped (proved-o3)`
> - **Protocole** : `5` runs mesurés + `1` warmup (score = médiane temps de calcul pur)
> - **Validation checksums** : ✅ 100 % identiques sur tous les exercices
> - **Accélération moyenne (moyenne géométrique) Python+ vs Python pur** : **56.0×**
> - **Accélération moyenne (moyenne géométrique) Rust vs Python** : **58.5×**
> - **Accélération moyenne (moyenne géométrique) Rattle vs Python** : **62.9×**
> - **Ratio moyen Rust vs Python+** : **1.04×**
> - **Ratio moyen Rattle vs Python+** : **1.12×**
> - **Ratio moyen Rattle vs Rust (28 exercices)** : **1.08×** · S1 = **1.01×** · S2 = **1.02×** · S3 ML = **1.02×** · S4 ML+ = **0.96×** · S5 AM = **1.28×**

| ID | Série | Exercice | Paramètres | Python (ms) | Python+ (ms) | Rust (ms) | Rattle (ms) | Py+ vs Py | Rust vs Py+ | Rattle vs Rust | Plus rapide | Checksum |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **EX01** | S1 Fondamentaux | [[Exercices/EX01 - Crible d'Eratosthene\|EX01 - Crible d'Ératosthène]] | `N = 5 000 000` | 502.0 | 14.26 | 16.03 | 18.86 | **35.2×** | **0.89×** | **0.85×** | **Python+** | ✅ |
| **EX02** | S1 Fondamentaux | [[Exercices/EX02 - Multiplication de Matrices\|EX02 - Multiplication de Matrices]] | `256 × 256 f64` | 971.9 | 0.832 | 5.010 | 3.795 | **1168.1×** | **0.17×** | **1.32×** | **Python+** | ✅ |
| **EX03** | S1 Fondamentaux | [[Exercices/EX03 - Tri Quicksort\|EX03 - Tri Quicksort]] | `N = 300 000 u64` | 412.8 | 19.35 | 17.14 | 17.43 | **21.3×** | **1.13×** | **0.98×** | **Rust** | ✅ |
| **EX04** | S1 Fondamentaux | [[Exercices/EX04 - Simulation Monte Carlo Pi\|EX04 - Simulation Monte Carlo Pi]] | `N = 5 000 000` | 4 084.5 | 18.35 | 19.90 | 31.62 | **222.6×** | **0.92×** | **0.63×** | **Python+** | ✅ |
| **EX05** | S1 Fondamentaux | [[Exercices/EX05 - Frequence de Mots\|EX05 - Fréquence de Mots]] | `300 000 mots` | 211.1 | 12.52 | 16.52 | 10.95 | **16.9×** | **0.76×** | **1.51×** | **Rattle** | ✅ |
| **EX06** | S2 Complexes | [[Exercices/EX06 - Simulation N-Corps 3D\|EX06 - Simulation N-Corps 3D]] | `32 corps × 2 000 pas` | 402.9 | 8.351 | 7.524 | 7.492 | **48.3×** | **1.11×** | **1.00×** | **Rattle** | ✅ |
| **EX07** | S2 Complexes | [[Exercices/EX07 - Arithmetique 128 bits & Pollard-Rho\|EX07 - Arithmétique 128b & Pollard-Rho]] | `4 000 MR + 250 Rho` | 142.1 | 5.399 | 17.46 | 17.74 | **26.3×** | **0.31×** | **0.98×** | **Python+** | ✅ |
| **EX08** | S2 Complexes | [[Exercices/EX08 - Mandelbrot & Torture IEEE-754\|EX08 - Mandelbrot & Torture IEEE-754]] | `200²×1k + 1,6M IEEE` | 4 072.2 | 143.1 | 138.8 | 139.8 | **28.5×** | **1.03×** | **0.99×** | **Rust** | ✅ |
| **EX09** | S2 Complexes | [[Exercices/EX09 - Dijkstra Graphe Pathologique\|EX09 - Dijkstra Graphe Pathologique]] | `20k sommets × 14 src` | 1 341.9 | 81.49 | 66.39 | 59.30 | **16.5×** | **1.23×** | **1.12×** | **Rattle** | ✅ |
| **EX10** | S2 Complexes | [[Exercices/EX10 - Backtracking N-Reines & Levenshtein\|EX10 - Backtracking N-Reines & Levenshtein]] | `N=14 + DP 1200²` | 7 233.6 | 238.6 | 230.7 | 232.2 | **30.3×** | **1.03×** | **0.99×** | **Rust** | ✅ |
| **EX11** | S3 ML | [[Exercices/EX11 - ML Regression Logistique\|EX11 - ML Régression Logistique]] | `4k×32 × 120 ép.` | 1 543.8 | 23.75 | 28.57 | 24.70 | **65.0×** | **0.83×** | **1.16×** | **Python+** | ✅ |
| **EX12** | S3 ML | [[Exercices/EX12 - ML K-Means++\|EX12 - ML K-Means++]] | `3200×32, K=16` | 760.4 | 7.030 | 5.520 | 7.811 | **108.2×** | **1.27×** | **0.71×** | **Rust** | ✅ |
| **EX13** | S3 ML | [[Exercices/EX13 - ML Gradient Boosted Trees\|EX13 - ML Gradient Boosted Trees]] | `2500×12, 40 arbres` | 456.3 | 15.80 | 11.54 | 12.98 | **28.9×** | **1.37×** | **0.89×** | **Rust** | ✅ |
| **EX14** | S3 ML | [[Exercices/EX14 - ML Reseau de Neurones MLP Adam\|EX14 - ML Réseau MLP + Adam]] | `16→48→4 × 120 ép.` | 8 003.7 | 20.14 | 34.46 | 28.20 | **397.5×** | **0.58×** | **1.22×** | **Python+** | ✅ |
| **EX15** | S3 ML | [[Exercices/EX15 - ML Transformer Self-Attention\|EX15 - ML Transformer Self-Attention]] | `16×(T=96, d=64, 4H)` | 2 137.3 | 7.987 | 11.82 | 9.483 | **267.6×** | **0.68×** | **1.25×** | **Python+** | ✅ |
| **EX16** | S4 ML+ | [[Exercices/EX16 - ML SVM Noyau RBF (SMO)\|EX16 - ML SVM Noyau RBF (SMO)]] | `N=320, D=8, RBF SMO` | 207.2 | 3.540 | 3.671 | 2.909 | **58.5×** | **0.96×** | **1.26×** | **Rattle** | ✅ |
| **EX17** | S4 ML+ | [[Exercices/EX17 - ML PCA & Decomposition Spectrale\|EX17 - ML PCA / SVD Spectrale]] | `2400×40 → K=8 comp.` | 256.4 | 1.780 | 1.818 | 2.105 | **144.0×** | **0.98×** | **0.86×** | **Python+** | ✅ |
| **EX18** | S4 ML+ | [[Exercices/EX18 - ML KD-Tree & KNN Spatial\|EX18 - ML KD-Tree & 5-NN]] | `8192 réf. × 2000 req.` | 1 376.1 | 28.58 | 30.41 | 28.54 | **48.2×** | **0.94×** | **1.07×** | **Rattle** | ✅ |
| **EX19** | S4 ML+ | [[Exercices/EX19 - ML Hidden Markov Model (Viterbi)\|EX19 - ML HMM Forward & Viterbi]] | `180×T=100, S=20 états` | 1 047.0 | 49.46 | 48.53 | 38.56 | **21.2×** | **1.02×** | **1.26×** | **Rattle** | ✅ |
| **EX20** | S4 ML+ | [[Exercices/EX20 - ML CNN 2D & Quantification INT8\|EX20 - ML CNN 2D & INT8]] | `96×28×28 + INT8→INT32` | 3 945.5 | 10.11 | 22.97 | 40.97 | **390.4×** | **0.44×** | **0.56×** | **Python+** | ✅ |
| **EX21** | S5 Angles Morts | [[Exercices/EX21 - AM Multi-Thread Atomiques & Mutex\|EX21 - Multi-Thread & Mutex]] | `8 threads · 4M CPU + 200k locks` | 4 889.3 | 101.8 | 22.50 | 10.94 | **48.0×** | **4.53×** | **2.06×** | **Rattle** | ✅ |
| **EX22** | S5 Angles Morts | [[Exercices/EX22 - AM Async Coroutines & Pinning\|EX22 - Async & Pinning]] | `20 000 coroutines · 17 tours + cancel` | 412.0 | 93.05 | 2.455 | 2.583 | **4.43×** | **37.9×** | **0.95×** | **Rust** | ✅ |
| **EX23** | S5 Angles Morts | [[Exercices/EX23 - AM Contrats AnTT & SIMD Explicite\|EX23 - Contrats & SIMD]] | `2048×32×16 · Simd<f64,4> + exp_faithful` | 1 085.1 | 7.385 | 8.389 | 3.496 | **146.9×** | **0.88×** | **2.40×** | **Rattle** | ✅ |
| **EX24** | S5 Angles Morts | [[Exercices/EX24 - AM OS IO Disque & Compression LZ77\|EX24 - OS I/O & LZ77]] | `150k CSV + 1 MiB LZ77 disque` | 689.0 | 28.90 | 20.39 | 20.19 | **23.8×** | **1.42×** | **1.01×** | **Rattle** | ✅ |
| **EX25** | S5 Angles Morts | [[Exercices/EX25 - AM Memoire Max RSS & Latence P99\|EX25 - RAM & Latence P99]] | `12k objets · 1 500 ticks + purges` | 212.6 | 55.82 | 30.43 | 23.18 | **3.81×** | **1.83×** | **1.31×** | **Rattle** | ✅ |
| **EX26** | S5 Angles Morts | [[Exercices/EX26 - AM Polymorphisme dyn & Generiques\|EX26 - dyn & Génériques]] | `1,23M Box<dyn> + 600k génériques` | 679.4 | 8.795 | 10.35 | 13.44 | **77.2×** | **0.85×** | **0.77×** | **Python+** | ✅ |
| **EX27** | S5 Angles Morts | [[Exercices/EX27 - AM Gestion Erreurs & Parseur Adversarial\|EX27 - Erreurs & Parseur]] | `150k paquets TLV/UTF-8 (50% fuzz)` | 714.2 | 6.887 | 6.923 | 6.035 | **103.7×** | **0.99×** | **1.15×** | **Rattle** | ✅ |
| **EX28** | S5 Angles Morts | [[Exercices/EX28 - AM ML GNN Creux MCMC & INT4\|EX28 - GNN, MCMC & INT4]] | `GNN 2k + MCMC 48k + INT4 2M MAC` | 557.7 | 5.984 | 6.984 | 5.240 | **93.2×** | **0.86×** | **1.33×** | **Rattle** | ✅ |

### 📈 Facteur d'accélération vs Python (plus haut = plus rapide)

```mermaid
xychart-beta
    title "Accélération par rapport à Python (×)"
    x-axis ["EX01", "EX02", "EX03", "EX04", "EX05", "EX06", "EX07", "EX08", "EX09", "EX10", "EX11", "EX12", "EX13", "EX14", "EX15", "EX16", "EX17", "EX18", "EX19", "EX20", "EX21", "EX22", "EX23", "EX24", "EX25", "EX26", "EX27", "EX28"]
    y-axis "Facteur (× plus rapide que Python)" 0 --> 1350
    bar [31.3, 194.0, 24.1, 205.2, 12.8, 53.6, 8.1, 29.3, 20.2, 31.4, 54.0, 137.8, 39.6, 232.3, 180.8, 56.4, 141.0, 45.2, 21.6, 171.8, 217.3, 167.8, 129.3, 33.8, 7.0, 65.7, 103.2, 79.9]
    line [26.6, 256.1, 23.7, 129.2, 19.3, 53.8, 8.0, 29.1, 22.6, 31.2, 62.5, 97.3, 35.2, 283.8, 225.4, 71.2, 121.8, 48.2, 27.2, 96.3, 447.0, 159.5, 310.4, 34.1, 9.2, 50.5, 118.3, 106.4]
    line [35.2, 1168.1, 21.3, 222.6, 16.9, 48.3, 26.3, 28.5, 16.5, 30.3, 65.0, 108.2, 28.9, 397.5, 267.6, 58.5, 144.0, 48.2, 21.2, 390.4, 48.0, 4.4, 146.9, 23.8, 3.8, 77.2, 103.7, 93.2]
```
*Barres = Rust (`-O3`) vs Python · 1ʳᵉ courbe = Rattle (`-O3`) vs Python · 2ᵉ courbe = Python+ vs Python.*
<!-- DASHBOARD_SCORES_END -->

---

## 📑 Fiches synthèses par exercice (28 exercices — 5 séries) & Analyses

> [!important] Fiches de Synthèse par Machine (`LAB-01` & `LAB-01+`) & Rapports transversaux
> - 🖥️ **Machine 1 (`i5-10600KF + RTX 3070 + 32 Go DDR4`, WSL2)** : [[Synthese - LAB-01 - i5-10600KF + RTX 3070 + 32 Go DDR4|Synthèse LAB-01 (i5 + RTX 3070)]] · [[Synthese - LAB-01+ - i5-10600KF + RTX 3070 + 32 Go DDR4|Synthèse LAB-01+ 4 col. (i5 + RTX 3070)]]
> - 💻 **Machine 2 (`i7-13700H + RTX A1000 + 32 Go DDR5`, Fedora 44)** : [[Synthese - LAB-01 - i7-13700H + RTX A1000 + 32 Go DDR5|Synthèse LAB-01 (i7 + RTX A1000)]] · [[Synthese - LAB-01+ - i7-13700H + RTX A1000 + 32 Go DDR5|Synthèse LAB-01+ (i7 + RTX A1000)]]
> - 🏁 **[[05 - Synthese Globale LAB-01|05 - Synthèse Globale LAB-01 (Bilan complet : 28 exercices, 504 runs, RAM/P99 & Recommandations)]]**
> - 🚀 **[[06 - Analyse Python+ (NumPy SciPy Numba) - Campagne i7-13700H|06 - Analyse Python+ (NumPy / SciPy / Numba) — Campagne i7-13700H (28/28 scripts, 504 runs : Python+ 18–10 Rust en calcul pur, coût démarrage & RAM)]]**
> - 🧠 **[[03 - Analyse Rattle pour le Machine Learning|03 - Analyse Rattle pour le Machine Learning (Forces mesurées & Vraies limitations)]]**
> - 🗺️ **[[04 - Cartographie des Secteurs & Angles Morts (20 Exercices)|04 - Cartographie Complète des 20 Secteurs & Résolution des 8 Angles Morts (28 Exercices)]]**

| ID | Série | Exercice | Profil & Cas limites testés | Fiche synthèse |
|---|---|---|---|---|
| **EX01** | <span style="color:#3B82F6;">●</span> S1 Fondamentaux | Crible d'Ératosthène (`5M`) | Boucles serrées, indexation mémoire, *bounds checks* | [[Exercices/EX01 - Crible d'Eratosthene\|EX01 - Crible d'Ératosthène]] |
| **EX02** | <span style="color:#3B82F6;">●</span> S1 Fondamentaux | Multiplication de Matrices (`256×256`) | Flottants `f64`, localité cache `i-k-j`, auto-vectorisation AVX2 | [[Exercices/EX02 - Multiplication de Matrices\|EX02 - Multiplication de Matrices]] |
| **EX03** | <span style="color:#3B82F6;">●</span> S1 Fondamentaux | Tri Quicksort itératif (`300k`) | Branchements, échanges mémoire, pile explicite | [[Exercices/EX03 - Tri Quicksort\|EX03 - Tri Quicksort]] |
| **EX04** | <span style="color:#3B82F6;">●</span> S1 Fondamentaux | Simulation Monte Carlo $\pi$ (`5M`) | Opérations bit-à-bit PRNG, ALU & conversions `u64 → f64` | [[Exercices/EX04 - Simulation Monte Carlo Pi\|EX04 - Simulation Monte Carlo Pi]] |
| **EX05** | <span style="color:#3B82F6;">●</span> S1 Fondamentaux | Fréquence de Mots & HashMap (`300k`) | Allocations `String`, Mimalloc vs glibc, `hashbrown`, tri | [[Exercices/EX05 - Frequence de Mots\|EX05 - Fréquence de Mots]] |
| **EX06** | <span style="color:#F97316;">●</span> S2 Complexes | Simulation N-Corps 3D (`32×2000`) | Gravité 3D `1/sqrt(r²+ε²)`, collision rasante $10^{-7}$, ratio masse $10^{12}:1$ | [[Exercices/EX06 - Simulation N-Corps 3D\|EX06 - Simulation N-Corps 3D]] |
| **EX07** | <span style="color:#F97316;">●</span> S2 Complexes | Arithmétique 128b & Pollard-Rho | Modulo `u128`, bornes `0/1/u64::MAX`, nombres de Carmichael, factorisation Brent | [[Exercices/EX07 - Arithmetique 128 bits & Pollard-Rho\|EX07 - Arithmétique 128b & Pollard-Rho]] |
| **EX08** | <span style="color:#F97316;">●</span> S2 Complexes | Mandelbrot & Torture IEEE-754 | Zoom profond $10^{-7}$, `NaN`, `±Inf`, `-0.0`, subnormaux `5e-324`, somme de Neumaier | [[Exercices/EX08 - Mandelbrot & Torture IEEE-754\|EX08 - Mandelbrot & Torture IEEE-754]] |
| **EX09** | <span style="color:#F97316;">●</span> S2 Complexes | Dijkstra Graphe Pathologique | `20 000` sommets, cycles `w=0`, multi-arcs, îlots isolés, saturation `u64::MAX` | [[Exercices/EX09 - Dijkstra Graphe Pathologique\|EX09 - Dijkstra Graphe Pathologique]] |
| **EX10** | <span style="color:#F97316;">●</span> S2 Complexes | Backtracking N-Reines & Levenshtein | `N=0..3` dégénérés + `N=14` (>2,5M appels récursifs) + DP `1200×1200` adversariale | [[Exercices/EX10 - Backtracking N-Reines & Levenshtein\|EX10 - Backtracking N-Reines & Levenshtein]] |
| **EX11** | <span style="color:#22C55E;">●</span> S3 ML | Régression Logistique (`SGD L2`) | `exp`/`ln` Rattle sans `libm`, sigmoïde/softplus stables sur outliers $|z|>750$ | [[Exercices/EX11 - ML Regression Logistique\|EX11 - ML Régression Logistique]] |
| **EX12** | <span style="color:#22C55E;">●</span> S3 ML | Clustering K-Means++ (`D=32, K=16`) | Réductions distances L2 haute dimension (auto-vectorisation SIMD), clusters vides | [[Exercices/EX12 - ML K-Means++\|EX12 - ML K-Means++]] |
| **EX13** | <span style="color:#22C55E;">●</span> S3 ML | Gradient Boosted Trees (`GBDT`) | 40 arbres prof. 4 par histogrammes 32 bins (style LightGBM), branchements irréguliers | [[Exercices/EX13 - ML Gradient Boosted Trees\|EX13 - ML Gradient Boosted Trees]] |
| **EX14** | <span style="color:#22C55E;">●</span> S3 ML | Réseau MLP + Backprop + Adam | `16→48→4`, LeakyReLU + Softmax, rétropropagation analytique + Adam | [[Exercices/EX14 - ML Reseau de Neurones MLP Adam\|EX14 - ML Réseau MLP + Adam]] |
| **EX15** | <span style="color:#22C55E;">●</span> S3 ML | Transformer Causal Self-Attention | `4` têtes, masque causal GPT, Softmax stable, résiduel + LayerNorm | [[Exercices/EX15 - ML Transformer Self-Attention\|EX15 - ML Transformer Self-Attention]] |
| **EX16** | <span style="color:#A855F7;">●</span> S4 ML+ | SVM à Noyau RBF (`SMO de Platt`) | Matrice de Gram RBF, optimisation duale sous contraintes KKT, vecteurs de support | [[Exercices/EX16 - ML SVM Noyau RBF (SMO)\|EX16 - ML SVM Noyau RBF (SMO)]] |
| **EX17** | <span style="color:#A855F7;">●</span> S4 ML+ | PCA / SVD Spectrale (`Power + Déflation`) | Covariance `40×40`, Power Iteration + Gram-Schmidt + déflation Hotelling, orthonormalité | [[Exercices/EX17 - ML PCA & Decomposition Spectrale\|EX17 - ML PCA / SVD Spectrale]] |
| **EX18** | <span style="color:#A855F7;">●</span> S4 ML+ | KD-Tree Spatial + `5-NN` Exact | Construction médiane récursive, élagage *Branch-and-Bound* (91,8 % nœuds élagués) | [[Exercices/EX18 - ML KD-Tree & KNN Spatial\|EX18 - ML KD-Tree & 5-NN]] |
| **EX19** | <span style="color:#A855F7;">●</span> S4 ML+ | Hidden Markov Model (`Forward + Viterbi`) | Treillis `log-sum-exp` anti-underflow ($10^{-110}$) + décodage Viterbi *backpointers* | [[Exercices/EX19 - ML Hidden Markov Model (Viterbi)\|EX19 - ML HMM Forward & Viterbi]] |
| **EX20** | <span style="color:#A855F7;">●</span> S4 ML+ | Vision CNN 2D + Quantification `INT8` | `2×(Conv3×3 + ReLU + MaxPool2×2)` + calibration `FP64→INT8` + GEMM entier `i8→i32` | [[Exercices/EX20 - ML CNN 2D & Quantification INT8\|EX20 - ML CNN 2D & INT8]] |
| **EX21** | <span style="color:#EF4444;">●</span> S5 Angles Morts | Multi-Thread, Atomiques & `Mutex` | 8 threads (`std::thread::scope` vs GIL), 200k verrous hiérarchiques & atomiques x86-TSO | [[Exercices/EX21 - AM Multi-Thread Atomiques & Mutex\|EX21 - Multi-Thread & Mutex]] |
| **EX22** | <span style="color:#EF4444;">●</span> S5 Angles Morts | Async, Coroutines & Pinning (`&pin mut`) | `20 000` coroutines auto-empruntées, `~330k` `Poll`, annulation de `7 000` tâches | [[Exercices/EX22 - AM Async Coroutines & Pinning\|EX22 - Async & Pinning]] |
| **EX23** | <span style="color:#EF4444;">●</span> S5 Angles Morts | Rattle Pur : Contrats AnTT & `Simd<f64, 4>` | `#![dialect(Rattle)]`, 64 *bounds checks* éliminés par preuve (0 `unsafe`) + `.exp_faithful()` | [[Exercices/EX23 - AM Contrats AnTT & SIMD Explicite\|EX23 - Contrats & SIMD]] |
| **EX24** | <span style="color:#EF4444;">●</span> S5 Angles Morts | OS I/O Disque sans `glibc` & LZ77 | Syscalls Linux natifs `os::linux`, streaming CSV `150k` lignes + compression LZ77 `1 MiB` | [[Exercices/EX24 - AM OS IO Disque & Compression LZ77\|EX24 - OS I/O & LZ77]] |
| **EX25** | <span style="color:#EF4444;">●</span> S5 Angles Morts | Mémoire (`Max RSS`), Fragmentation & `P99` | 12k blocs hétérogènes, 1 500 ticks + purges : GC Python vs `glibc` Rust vs Mimalloc Rattle | [[Exercices/EX25 - AM Memoire Max RSS & Latence P99\|EX25 - RAM & Latence P99]] |
| **EX26** | <span style="color:#EF4444;">●</span> S5 Angles Morts | Polymorphisme `Box<dyn>` & Génériques | `1,23M` appels virtuels + 12 pipelines génériques Swift-style + temps de rebuild incrémental | [[Exercices/EX26 - AM Polymorphisme dyn & Generiques\|EX26 - dyn & Génériques]] |
| **EX27** | <span style="color:#EF4444;">●</span> S5 Angles Morts | Erreurs `Result`/`?` & Parseur Adversarial | `150k` trames TLV/Varint/UTF-8/CRC32 (50 % fuzzées, 6 attaques) vs `try`/`except` Python | [[Exercices/EX27 - AM Gestion Erreurs & Parseur Adversarial\|EX27 - Erreurs & Parseur]] |
| **EX28** | <span style="color:#EF4444;">●</span> S5 Angles Morts | ML Niches : GNN Creux, MCMC & `INT4` | GCN `SpMM` CSR (`2k` nœuds), Metropolis-Hastings 4D (`48k` pas), GEMV `INT4` `Q4_0` | [[Exercices/EX28 - AM ML GNN Creux MCMC & INT4\|EX28 - GNN, MCMC & INT4]] |

---

## ⚙️ Statut des 3 langages & Protocole

| Langage | Toolchain / Compilateur | Mode de compilation | Statut actuel |
|---|---|---|---|
| **Python** | CPython 3.14.4 (Linux x86-64) | Interprété (bytecode CPython) | ✅ Opérationnel & mesuré |
| **Rust** | `rustc` / `cargo` 1.100.1 | `--release` (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`) | ✅ Opérationnel & mesuré |
| **Rattle** | `anthropics/rattle` (`f33002fb...`, AnTT + backend O3 x86-64 Linux) | `rattle_binary(..., o3 = True)` via Bazel 9.3.1 | ✅ Bootstrappé & mesuré |

> [!tip] Enseignements majeurs sur l'ensemble des 28 exercices (Séries 1 à 5 — Mode `proved-o3`, 504 runs)
> 1. **Rattle (`proved-o3`) prend la tête `16 victoires à 12` face à Rust (`-O3 fat-LTO`) — avec `28/28` binaires formellement prouvés et `84/84` checksums identiques !**
>    - Moyenne géométrique globale vs Python : **Rattle `63,4×`** vs **Rust `59,6×`** (ratio global **`1,06×`** ; Série 5 Angles Morts : **`1,25×`**, `5 – 3` pour Rattle).
>    - **Empreinte mémoire (`Max RSS` isolée sur les 28 exos)** : **Rattle `2,45 Mo`** en moyenne (descendant à **`0,38 Mo`** sans `glibc`!) vs **Rust `4,15 Mo`** vs **Python `16,39 Mo`** (pic `46,07 Mo` sur les `20 000` coroutines `asyncio` d'`EX22`).
> 2. **Résultats chocs de la Série 5 (les 8 Angles Morts résolus)** :
>    - **`EX23` (Rattle Pur Contrats `requires` + `Simd<f64, 4>` + `.exp_faithful()`)** : **`3,43 ms`** contre **`8,43 ms`** en Rust stable (**`2,46×` plus rapide**, zéro `unsafe`, 64 *bounds checks* prouvés absents par AnTT) — renverse totalement le retard d'`EX12` !
>    - **`EX21` (Multi-Thread 8 cœurs + `Mutex`)** : **`11,82 ms`** Rattle vs **`22,87 ms`** Rust (**`1,94×`**) vs **`4 935 ms`** Python (GIL, **`417,7×`**!).
>    - **`EX25` (Fragmentation & Latence Tail)** : Mimalloc Rattle divise par **`1,51×`** le temps total et abaisse `P50/P99/Max` (`3,7 / 24,7 / 325 µs` vs `5,9 / 28,0 / 454 µs` Rust vs `74,5 / 202,5 / 3 645 µs` Python) pour `+3,3 Mo` de RAM de slabs (`18,19` vs `14,84 Mo`).
>    - **`EX26` (Génériques *Swift-Style* & `Box<dyn>`)** : confirme un surcoût runtime de **-25 %** face à la monomorphisation Rust (`13,61` vs `10,22 ms`), mais un rebuild incrémental `unproved-o3` en **`0,41 s`** (vs **`3,11 s`** Rust `-O3 LTO`, et **`9,85 s`** en `proved-o3`).
>    - **`EX28` (GNN Creux CSR + MCMC + `INT4 Q4_0`)** : Rattle l'emporte **`1,31×`** (`5,19` vs `6,82 ms`), portant le bilan ML total à **`7 – 4`** pour Rattle !

### Règles du protocole de mesure

1. **Algorithmes strictement identiques** : même algorithme, mêmes constantes, même générateur pseudo-aléatoire (`SplitMix64` / `Xorshift64*` masqué sur 64 bits).
2. **Double métrique de temps** :
   - **Temps de calcul pur (`compute_ms`)** : chronométré *en interne* autour de la fonction de calcul (`time.perf_counter_ns()` en Python, `std::time::Instant::now()` en Rust et Rattle) — exclut le démarrage du processus.
   - **Temps mur total (`wall_ms`)** : chronométré en externe par l'orchestrateur (inclut le coût de démarrage de l'interpréteur / binaire).
3. **Statistiques robustes** : 1 run de chauffe (*warmup*) + 5 runs mesurés ; la **médiane** est retenue comme score principal (accompagnée du min, max et écart-type).
4. **Validation déterministe** : chaque exécution émet un `checksum` vérifié automatiquement entre les langages.

---

## 🚀 Relancer les benchmarks

### Sous Windows (Python + Rust)

```powershell
python "C:\Deep-dives\Projets\01 - Benchmark Python Rust Rattle\Scripts\run_benchmarks.py"
```

### Sous WSL2 Ubuntu-26.04 (Comparatif complet 4 colonnes : Python + Python+ + Rust + Rattle)

1. Installer & bootstrapper Rattle une première fois : [[02 - Installation Rattle (WSL2)|Guide d'installation Rattle (WSL2)]]
2. Lancer l'orchestrateur depuis WSL2 (28/28 scripts `Python+` déjà prêts dans `Scripts/python_plus/`) :

```bash
python3 "/mnt/c/Deep-dives/Projets/01 - Benchmark Python Rust Rattle/Scripts/run_benchmarks.py" \
  --langs python python_plus rust rattle \
  --rattle-repo ~/rattle --rattle-mode proved-o3
```

Le script met automatiquement à jour :
- `Resultats/latest_results.json`
- Les propriétés YAML et tableaux des 28 fiches dans `Exercices/` (y compris la `Max RSS` noyau Linux)
- Ce Dashboard Projet (tableau des scores + graphique Mermaid) et la base `01 - Exercices.base`
