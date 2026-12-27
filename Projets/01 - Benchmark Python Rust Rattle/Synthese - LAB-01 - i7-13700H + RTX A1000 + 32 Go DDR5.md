---
type: analyse-machine
projet: LAB-01
machine: i7-13700H + RTX A1000 + 32 Go DDR5
cpu: 13th Gen Intel Core i7-13700H (14C/20T, AVX2/FMA)
gpu: NVIDIA RTX A1000 6 Go + Intel UHD (non sollicités en LAB-01)
ram: 32 Go DDR5
os: Fedora 44 Linux natif (x86_64)
statut: partiel
date_mesure: 2026-12-24
date_maj: 2026-12-27
donnees_json: Resultats/results_lab01plus_i7_13700h_rtx_a1000.json
tags:
  - cat/analyse
  - lab
  - lab01
  - synthese-machine
  - machine/i7-13700h-rtxa1000
---

# 💻 Synthèse LAB-01 — `i7-13700H + RTX A1000 + 32 Go DDR5`

← [[00 - Dashboard Projet|Dashboard LAB-01]] | [[Synthese - LAB-01 - i5-10600KF + RTX 3070 + 32 Go DDR4|Comparer avec i5-10600KF + RTX 3070]] | [[05 - Synthese Globale LAB-01|Synthèse Globale LAB-01]] | [[00 - Dashboard Lab|Dashboard Lab]]

> [!summary] Fiche Machine & Verdict — `LAB-01` (`Python pur` vs `Rust` · *Rattle en attente sur Fedora 44*)
> - **Configuration matérielle** : `13th Gen Intel Core i7-13700H` (`14C/20T`, Raptor Lake, AVX2/FMA) · `NVIDIA RTX A1000 6 Go Laptop` + `Intel UHD` *(inactifs — banc 100 % CPU)* · `32 Go DDR5` · **Fedora 44 Linux natif**.
> - **Piles mesurées (`28` exercices, `56/56` checksums identiques)** : `Python 3.14` · `Rust 1.99 (-O3 fat-LTO)`.
> - **Source JSON** : `Resultats/results_lab01plus_i7_13700h_rtx_a1000.json` (`2026-12-24`).
> - **Statut Rattle** : ⏳ *Rattle (`proved-o3`) n'est pas encore bootstrappé sur Fedora 44 (`~5h45` de build Stages 0→5).* La fiche conserve la baseline exacte `Python pur` vs `Rust` et sera complétée de la colonne Rattle dès compilation sur cette machine.
> - **Verdict** : **Rust `-O3 fat-LTO` domine `28 – 0`** avec une accélération géométrique de **`54,63×`** (`561,9 ms` cumulés contre `30,94 s` Python), un démarrage natif Linux de **`1,93 ms`** et une RAM moyenne de **`3,88 Mo`**. Par rapport au `i5-10600KF DDR4` (WSL2), l'`i7-13700H DDR5` (Linux natif) est **`1,50×` plus rapide en Rust** (`561,9` vs `843,2 ms`) et **`1,56×` plus rapide en Python** (`30,9` vs `48,3 s`).

---

## 1. KPIs consolidés (`28` exercices)

| Pile | Victoires (`28` exos) | Cumul calcul (`28` méd.) | Cumul *wall* | GM vs Python | Démarrage méd. | `Max RSS` moy. | Gain vs `i5-10600KF DDR4` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Python pur (`3.14`)** | 0 | `30 937,9 ms` | `32 141,4 ms` | `1,00×` | `21,58 ms` | `15,65 Mo` | **`1,56×`** *(et boot `3,0×` plus vite en Linux natif)* |
| **Rust (`-O3 fat-LTO`)** | **28** | **`561,9 ms`** | **`632,3 ms`** | **`54,63×`** | **`1,93 ms`** | **`3,88 Mo`** | **`1,50×`** *(DDR5 + IPC Raptor Lake)* |
| **Rattle (`proved-o3`)** | — | *(en attente bootstrap Fedora 44)* | — | — | — | — | — |

---

## 2. Tableau complet des `28` exercices (`i7-13700H DDR5`, Fedora 44 natif)

| ID | Exercice | Python pur (ms) | Rust (ms) | Gain Rust vs Py | `Max RSS` Py / Rs (Mo) | Gain Rust vs `i5 DDR4` |
|---|---|---:|---:|---:|---|---:|
| **EX01** | Crible d'Ératosthène | 322,54 | **13,05** | `24,7×` | 13,9 / **6,5** | `1,23×` |
| **EX02** | Multiplication de Matrices (`f64`) | 618,48 | **3,40** | `181,7×` | 16,8 / **3,3** | `1,47×` |
| **EX03** | Tri Quicksort itératif | 235,37 | **14,22** | `16,5×` | 25,2 / **4,0** | `1,21×` |
| **EX04** | Simulation Monte Carlo Pi | 2 349,82 | **15,00** | `156,7×` | 9,3 / **1,9** | `1,33×` |
| **EX05** | Fréquence de Mots & HashMap | 119,17 | **11,12** | `10,7×` | 18,9 / **4,5** | `1,49×` |
| **EX06** | Simulation N-Corps 3D & Singularités | 265,16 | **7,08** | `37,4×` | 10,1 / **1,9** | `1,06×` |
| **EX07** | Arithmétique 128 bits & Pollard-Rho | 82,66 | **4,13** | `20,0×` | 9,9 / **2,0** | `4,23×` |
| **EX08** | Mandelbrot Profond IEEE-754 | 2 929,58 | **85,18** | `34,4×` | 9,8 / **1,8** | `1,63×` |
| **EX09** | Dijkstra sur Graphe Pathologique | 848,53 | **45,56** | `18,6×` | 23,9 / **5,6** | `1,46×` |
| **EX10** | Backtracking N-Reines & Levenshtein | 4 848,67 | **167,78** | `28,9×` | 9,6 / **2,0** | `1,37×` |
| **EX11** | ML — Régression Logistique (SGD L2) | 1 038,04 | **12,48** | `83,2×` | 14,7 / **3,5** | `2,29×` |
| **EX12** | ML — Clustering K-Means++ | 462,79 | **2,90** | `159,5×` | 13,8 / **2,7** | `1,90×` |
| **EX13** | ML — Gradient Boosted Trees (GBDT) | 310,03 | **7,91** | `39,2×` | 10,7 / **2,2** | `1,46×` |
| **EX14** | ML — Réseau MLP + Backprop + Adam | 5 176,27 | **19,37** | `267,2×` | 12,3 / **2,9** | `1,78×` |
| **EX15** | ML — Transformer Causal Self-Attention | 1 371,75 | **7,25** | `189,3×` | 15,9 / **3,6** | `1,63×` |
| **EX16** | ML — SVM à Noyau RBF (SMO) | 143,63 | **2,92** | `49,2×` | 12,7 / **3,3** | `1,26×` |
| **EX17** | ML — PCA / SVD Spectrale | 178,90 | **1,51** | `118,6×` | 17,4 / **3,4** | `1,20×` |
| **EX18** | ML — KD-Tree Spatial + 5-NN Exact | 862,14 | **21,58** | `39,9×` | 13,9 / **2,9** | `1,41×` |
| **EX19** | ML — Hidden Markov Model (Viterbi) | 715,74 | **28,09** | `25,5×` | 10,3 / **2,7** | `1,73×` |
| **EX20** | ML — Vision CNN 2D + Dense `INT8` | 2 433,31 | **13,16** | `185,0×` | 13,2 / **2,4** | `1,75×` |
| **EX21** | AM #1 — Multi-Thread, Atomiques & Mutex | 3 076,56 | **27,45** | `112,1×` | 13,8 / **2,1** | `0,82×` *(P/E-cores contention)* |
| **EX22** | AM #2 — Async, Coroutines & Pinning | 234,93 | **2,12** | `110,6×` | 45,2 / **3,7** | `1,16×` |
| **EX23** | AM #3 — Contrats AnTT & SIMD Explicite | 764,40 | **5,80** | `131,9×` | 12,0 / **3,1** | `1,45×` |
| **EX24** | AM #4 — OS I/O Disque & LZ77 | 347,00 | **13,30** | `26,1×` | 15,9 / **4,6** | `1,53×` |
| **EX25** | AM #5 — Mémoire `Max RSS` & Latence `P99` | 90,79 | **11,32** | `8,0×` | 23,0 / **14,8** | `2,69×` *(DDR5 + Linux natif)* |
| **EX26** | AM #6 — Polymorphisme `dyn` & Génériques | 371,33 | **8,68** | `42,8×` | 10,3 / **2,0** | `1,19×` |
| **EX27** | AM #7 — Erreurs `Result`/`?` & Parseur | 401,85 | **4,10** | `98,1×` | 19,7 / **11,9** | `1,69×` |
| **EX28** | AM #8 — ML Niches : GNN, MCMC & `INT4` | 338,52 | **5,47** | `61,9×` | 16,2 / **3,8** | `1,28×` |

---

## 3. Spécificités observées sur `i7-13700H + 32 Go DDR5` (Fedora 44)

- **Gain générationnel Raptor Lake + DDR5 + Linux natif** : `+50 %` à `+169 %` sur presque tous les exercices (jusqu'à `2,69×` sur `EX25` allocateur/DDR5 et `4,23×` sur `EX07` division 128 bits Raptor Lake), et démarrage Python **`3,0×` plus rapide** qu'en WSL2 (`21,6` vs `65,7 ms`).
- **Exception notable (`EX21` Mutex)** : seule régression de l'`i7-13700H` face à l'`i5-10600KF` (`27,45` vs `22,50 ms`), due à la contention inter-clusters P-cores / E-cores sous verrou intensif.
