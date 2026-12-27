---
type: analyse-machine
projet: LAB-01
machine: i5-10600KF + RTX 3070 + 32 Go DDR4
cpu: Intel Core i5-10600KF (6C/12T @ 4.10 GHz)
gpu: NVIDIA GeForce RTX 3070 8 Go (non sollicité en LAB-01)
ram: 32 Go DDR4-2400
os: WSL2 Ubuntu-26.04 (Linux x86_64)
statut: termine
date_mesure: 2026-12-25
date_maj: 2026-12-27
donnees_json: Resultats/results_lab01plus_i5_10600kf_rtx_3070.json
tags:
  - cat/analyse
  - lab
  - lab01
  - synthese-machine
  - machine/i5-10600kf-rtx3070
---

# 🖥️ Synthèse LAB-01 — `i5-10600KF + RTX 3070 + 32 Go DDR4`

← [[00 - Dashboard Projet|Dashboard LAB-01]] | [[Synthese - LAB-01 - i7-13700H + RTX A1000 + 32 Go DDR5|Comparer avec i7-13700H + RTX A1000]] | [[05 - Synthese Globale LAB-01|Synthèse Globale LAB-01]] | [[00 - Dashboard Lab|Dashboard Lab]]

> [!summary] Fiche Machine & Verdict — `LAB-01` (`Python pur` vs `Rust` vs `Rattle proved-o3`)
> - **Configuration matérielle** : `Intel Core i5-10600KF` (`6C/12T @ 4,10 GHz`, AVX2) · `NVIDIA GeForce RTX 3070 8 Go` *(inactif — banc 100 % CPU)* · `32 Go DDR4-2400` (`4 × 8 Go`) · WSL2 `Ubuntu-26.04`.
> - **Piles comparées (`28` exercices, `84/84` checksums identiques)** : `Python 3.14.4` · `Rust 1.100.1 (-O3 fat-LTO)` · **`Rattle proved-o3`** (formellement prouvé AnTT jusqu'aux octets x86-64).
> - **Source JSON** : `Resultats/results_lab01_i5_10600kf_rtx_3070.json` (campagne 3 col. `2026-12-23`, `504` runs) & valeurs RSS isolées confirmées dans `Resultats/results_lab01plus_i5_10600kf_rtx_3070.json` (`2026-12-25`).
> - **Verdict** : **Rattle `proved-o3` bat Rust `16 – 12`** (`7 – 4` en ML) avec une accélération géométrique de **`62,95×`** (vs `58,55×` Rust, `63,39×` vs `59,58×` sur le run 3 col. isolé), un démarrage de **`0,84–1,74 ms`** et une RAM moyenne record de **`2,45 Mo`** (plancher **`0,38 Mo`** sans `glibc` sur `7` exercices).

---

## 1. KPIs consolidés (`28` exercices)

| Pile | Victoires (`28` exos) | Victoires ML (`11` exos) | Cumul calcul (`28` méd.) | Cumul *wall* | GM vs Python | Démarrage méd. | `Max RSS` moy. |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Python pur (`3.14.4`)** | 0 | 0 | `48 348,1 ms` | `50 948,2 ms` | `1,00×` | `65,70 ms` | `16,39 Mo` |
| **Rust (`-O3 fat-LTO`)** | 12 | 4 | `843,2 ms` | `924,7 ms` | `58,55×` | `2,00 ms` | `4,15 Mo` |
| **Rattle (`proved-o3`)** | **16** | **7** | **`820,5 ms`** | **`879,9 ms`** | **`62,95×`** | **`1,74 ms`** | **`2,45 Mo`** |

*(Campagne historique 3 colonnes isolées du `2026-12-23` : Python `49 071,8 ms`, Rust `823,0 ms` `GM 59,58×`, Rattle `805,7 ms` `GM 63,39×` — résultats stables à `< 2 %` sur les deux dates.)*

---

## 2. Tableau complet des `28` exercices (`i5-10600KF`, WSL2)

| ID | Exercice | Python pur (ms) | Rust (ms) | Rattle `proved-o3` (ms) | Ratio Rattle / Rust | `Max RSS` Py / Rs / Rt (Mo) | Gagnant `LAB-01` |
|---|---|---:|---:|---:|---:|---|---|
| **EX01** | Crible d'Ératosthène | 502,04 | **16,03** | 18,87 | 0,85× | 14,5 / 6,9 / **4,9** | **Rust** |
| **EX02** | Multiplication de Matrices (`f64`) | 971,89 | 5,01 | **3,80** | **1,32×** | 17,5 / 3,7 / **1,6** | **Rattle** |
| **EX03** | Tri Quicksort itératif | 412,79 | **17,14** | 17,43 | 0,98× | 25,9 / 4,4 / **2,4** | **Rust** |
| **EX04** | Simulation Monte Carlo Pi | 4 084,49 | **19,90** | 31,63 | 0,63× | 10,1 / 2,0 / **0,38** | **Rust** |
| **EX05** | Fréquence de Mots & HashMap | 211,07 | 16,52 | **10,95** | **1,51×** | 19,6 / 4,8 / **2,8** | **Rattle** |
| **EX06** | Simulation N-Corps 3D & Singularités | 402,95 | 7,52 | **7,49** | **1,00×** | 10,7 / 2,0 / **0,38** | **Rattle** |
| **EX07** | Arithmétique 128 bits & Pollard-Rho | 142,13 | **17,46** | 17,74 | 0,98× | 10,5 / 2,0 / **0,38** | **Rust** |
| **EX08** | Mandelbrot Profond IEEE-754 | 4 072,22 | **138,84** | 139,78 | 0,99× | 10,8 / 2,0 / **0,38** | **Rust** |
| **EX09** | Dijkstra sur Graphe Pathologique | 1 341,94 | 66,39 | **59,30** | **1,12×** | 24,8 / 5,9 / **3,9** | **Rattle** |
| **EX10** | Backtracking N-Reines & Levenshtein | 7 233,64 | **230,68** | 232,15 | 0,99× | 10,4 / 2,2 / **0,38** | **Rust** |
| **EX11** | ML — Régression Logistique (SGD L2) | 1 543,80 | 28,57 | **24,70** | **1,16×** | 15,6 / 3,8 / **1,1** | **Rattle** |
| **EX12** | ML — Clustering K-Means++ | 760,38 | **5,52** | 7,81 | 0,71× | 14,7 / 2,9 / **1,0** | **Rust** |
| **EX13** | ML — Gradient Boosted Trees (GBDT) | 456,35 | **11,54** | 12,98 | 0,89× | 11,4 / 2,4 / 2,9 | **Rust** |
| **EX14** | ML — Réseau MLP + Backprop + Adam | 8 003,66 | 34,46 | **28,20** | **1,22×** | 12,9 / 3,1 / **0,66** | **Rattle** |
| **EX15** | ML — Transformer Causal Self-Attention | 2 137,26 | 11,82 | **9,48** | **1,25×** | 16,5 / 3,9 / **1,3** | **Rattle** |
| **EX16** | ML — SVM à Noyau RBF (SMO) | 207,22 | 3,67 | **2,91** | **1,26×** | 13,2 / 3,6 / **1,0** | **Rattle** |
| **EX17** | ML — PCA / SVD Spectrale | 256,40 | **1,82** | 2,11 | 0,86× | 18,1 / 3,5 / **1,6** | **Rust** |
| **EX18** | ML — KD-Tree Spatial + 5-NN Exact | 1 376,13 | 30,41 | **28,54** | **1,07×** | 14,8 / 3,1 / **1,1** | **Rattle** |
| **EX19** | ML — Hidden Markov Model (Viterbi) | 1 047,02 | 48,53 | **38,56** | **1,26×** | 11,3 / 3,0 / **0,53** | **Rattle** |
| **EX20** | ML — Vision CNN 2D + Dense `INT8` | 3 945,53 | **22,97** | 40,97 | 0,56× | 14,2 / 2,8 / **0,88** | **Rust** |
| **EX21** | AM #1 — Multi-Thread, Atomiques & Mutex | 4 889,26 | 22,50 | **10,94** | **2,06×** | 14,6 / 2,4 / **0,38** | **Rattle** |
| **EX22** | AM #2 — Async, Coroutines & Pinning | 411,97 | **2,46** | 2,58 | 0,95× | 45,8 / 4,0 / **3,3** | **Rust** |
| **EX23** | AM #3 — Contrats AnTT & SIMD Explicite | 1 085,08 | 8,39 | **3,50** | **2,40×** | 12,8 / 3,3 / **0,65** | **Rattle** |
| **EX24** | AM #4 — OS I/O Disque & LZ77 | 688,97 | 20,39 | **20,19** | **1,01×** | 16,2 / 4,8 / **2,9** | **Rattle** |
| **EX25** | AM #5 — Mémoire `Max RSS` & Latence `P99` | 212,65 | 30,43 | **23,18** | **1,31×** | 23,7 / **15,0** / 18,2 | **Rattle** |
| **EX26** | AM #6 — Polymorphisme `dyn` & Génériques | 679,37 | **10,35** | 13,44 | 0,77× | 11,0 / 2,2 / **0,38** | **Rust** |
| **EX27** | AM #7 — Erreurs `Result`/`?` & Parseur | 714,18 | 6,92 | **6,04** | **1,15×** | 20,6 / 12,4 / **11,6** | **Rattle** |
| **EX28** | AM #8 — ML Niches : GNN, MCMC & `INT4` | 557,70 | 6,98 | **5,24** | **1,33×** | 17,0 / 4,3 / **1,7** | **Rattle** |

---

## 3. Spécificités observées sur `i5-10600KF + 32 Go DDR4`

- **Atout Rattle `proved-o3` complet** : seul environnement disposant du bootstrap complet Stages 0→5 de Rattle (AnTT), prouvant `28/28` binaires x86-64.
- **Facteurs décisifs mesurés** : `EX23` (`2,40×` via `requires` + `Simd<f64, 4>` sans `unsafe`), `EX21` (`2,06×` sur Mutex/Atomiques), `EX05` (`1,51×` Mimalloc) et `EX25` (`1,31×` Mimalloc).
- **Point faible de Rattle sur cette machine** : `EX20` CNN `INT8` (`0,56×` vs Rust) et `EX26` génériques *Swift-style* (`0,77×` vs monomorphisation Rust).
