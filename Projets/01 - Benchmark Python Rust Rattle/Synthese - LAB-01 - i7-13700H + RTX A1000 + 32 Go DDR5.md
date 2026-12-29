---
type: analyse-machine
projet: LAB-01
machine: i7-13700H + RTX A1000 + 32 Go DDR5
cpu: 13th Gen Intel Core i7-13700H (14C/20T, AVX2/FMA)
gpu: NVIDIA RTX A1000 6 Go + Intel UHD (non sollicités en LAB-01)
ram: 32 Go DDR5
os: Fedora 44 Linux natif (x86_64)
statut: termine
date_mesure: 2026-12-28
date_maj: 2026-12-28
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

> [!summary] Fiche Machine & Verdict — `LAB-01` (`Python pur` vs `Rust` vs `Rattle proved-o3`, Fedora 44 natif)
> - **Configuration matérielle** : `13th Gen Intel Core i7-13700H` (`14C/20T`, Raptor Lake, AVX2/FMA) · `NVIDIA RTX A1000 6 Go Laptop` + `Intel UHD` *(inactifs — banc 100 % CPU)* · `32 Go DDR5` · **Fedora 44 Linux natif**.
> - **Piles comparées (`28` exercices, `84/84` checksums identiques)** : `Python 3.14.11` · `Rust 1.99.1 (-O3 fat-LTO)` · **`Rattle proved-o3`** (bootstrap Stages 0→5 en **`2h17`** sur Fedora 44 — SHA256 `f33002fb...` **identique octet par octet** à Ubuntu 26.04 WSL2 ; `28/28` binaires prouvés AnTT en `343,6 s`).
> - **Source JSON** : `Resultats/results_lab01plus_i7_13700h_rtx_a1000.json` (`2026-12-28`, campagne 4 col. complète).
> - **Verdict** : **Égalité parfaite `14 – 14` entre Rattle `proved-o3` et Rust `-O3 fat-LTO`** (`GM 54,05×` vs `54,31×`, ratio géométrique exact **`1,00×`** !). **Rust** devance légèrement en S1–S4 (`6 – 5` en ML, cumul `554,9` vs `576,3 ms`), mais **Rattle domine la Série 5 Angles Morts (`7 – 1`, `GM 1,26×`)** avec un démarrage record (**`1,79 ms`**) et une RAM moyenne **`Max RSS` de `2,43 Mo`** (plancher **`0,4 Mo`** sans `glibc`, **`1,60×`** moins que Rust). Par rapport au `i5-10600KF DDR4` (WSL2), l'`i7-13700H DDR5` accélère Python de **`1,65×`**, Rust de **`1,53×`** et Rattle de **`1,42×`** (GM).

---

## 1. KPIs consolidés (`28` exercices)

| Pile | Victoires (`28` exos) | Victoires ML (`11` exos) | Cumul calcul (`28` méd.) | Cumul *wall* | GM vs Python | Démarrage méd. | `Max RSS` moy. | Gain GM vs `i5 DDR4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python pur (`3.14.11`)** | 0 | 0 | `30 472,5 ms` | `31 690,2 ms` | `1,00×` | `21,27 ms` | `15,66 Mo` | **`1,65×`** *(boot `3,1×` plus vite)* |
| **Rust (`-O3 fat-LTO`)** | **14** | **6** | **`554,9 ms`** | **`628,6 ms`** | **`54,31×`** | `1,99 ms` | `3,89 Mo` | **`1,53×`** *(DDR5 + Raptor Lake)* |
| **Rattle (`proved-o3`)** | **14** | 5 | `576,3 ms` | `635,3 ms` | `54,05×` | **`1,79 ms`** | **`2,43 Mo`** | **`1,42×`** *(S5 `1,26×` vs Rust)* |

---

## 2. Tableau complet des `28` exercices (`i7-13700H DDR5`, Fedora 44 natif)

| ID | Exercice | Python pur (ms) | Rust (ms) | Rattle `proved-o3` (ms) | Ratio Rattle / Rust | `Max RSS` Py / Rs / Rt (Mo) | Gagnant `LAB-01` |
|---|---|---:|---:|---:|---:|---|---|
| **EX01** | Crible d'Ératosthène | 323,56 | **13,70** | 17,23 | 0,80× | 14,0 / 6,7 / **4,7** | **Rust** |
| **EX02** | Multiplication de Matrices (`f64`) | 603,37 | 3,42 | **3,40** | **1,00×** | 16,8 / 3,2 / **1,7** | **Rattle** |
| **EX03** | Tri Quicksort itératif | 226,61 | **13,95** | 15,01 | 0,93× | 25,1 / 4,1 / **2,5** | **Rust** |
| **EX04** | Simulation Monte Carlo Pi | 2 313,40 | **15,26** | 24,90 | 0,61× | 9,4 / 1,8 / **0,4** | **Rust** |
| **EX05** | Fréquence de Mots & HashMap | 116,30 | 11,10 | **8,27** | **1,34×** | 19,0 / 4,3 / **2,8** | **Rattle** |
| **EX06** | Simulation N-Corps 3D & Singularités | 259,50 | **3,82** | 3,84 | 0,99× | 10,2 / 1,8 / **0,4** | **Rust** |
| **EX07** | Arithmétique 128 bits & Pollard-Rho | 81,50 | **5,10** | 5,24 | 0,97× | 9,9 / 1,9 / **0,4** | **Rust** |
| **EX08** | Mandelbrot Profond IEEE-754 | 2 879,25 | **84,00** | 95,34 | 0,88× | 9,8 / 1,8 / **0,4** | **Rust** |
| **EX09** | Dijkstra sur Graphe Pathologique | 816,36 | 46,30 | **45,21** | **1,02×** | 23,9 / 5,7 / **3,8** | **Rattle** |
| **EX10** | Backtracking N-Reines & Levenshtein | 4 779,28 | **164,79** | 170,48 | 0,97× | 9,6 / 1,8 / **0,4** | **Rust** |
| **EX11** | ML — Régression Logistique (SGD L2) | 1 019,56 | **11,70** | 13,06 | 0,90× | 14,7 / 3,5 / **1,1** | **Rust** |
| **EX12** | ML — Clustering K-Means++ | 460,80 | **3,38** | 5,94 | 0,57× | 13,6 / 2,8 / **1,1** | **Rust** |
| **EX13** | ML — Gradient Boosted Trees (GBDT) | 305,54 | **9,41** | 10,01 | 0,94× | 10,7 / **2,1** / 2,8 | **Rust** |
| **EX14** | ML — Réseau MLP + Backprop + Adam | 5 081,15 | 17,96 | **16,66** | **1,08×** | 12,3 / 2,8 / **0,6** | **Rattle** |
| **EX15** | ML — Transformer Causal Self-Attention | 1 356,00 | 6,47 | **6,03** | **1,07×** | 16,1 / 3,6 / **1,3** | **Rattle** |
| **EX16** | ML — SVM à Noyau RBF (SMO) | 136,81 | **2,93** | 3,29 | 0,89× | 12,5 / 3,5 / **1,1** | **Rust** |
| **EX17** | ML — PCA / SVD Spectrale | 168,94 | **1,33** | 1,42 | 0,93× | 17,4 / 3,4 / **1,6** | **Rust** |
| **EX18** | ML — KD-Tree Spatial + 5-NN Exact | 841,07 | 20,04 | **18,35** | **1,09×** | 13,8 / 2,7 / **1,1** | **Rattle** |
| **EX19** | ML — Hidden Markov Model (Viterbi) | 707,77 | 29,35 | **23,72** | **1,24×** | 10,4 / 2,6 / **0,5** | **Rattle** |
| **EX20** | ML — Vision CNN 2D + Dense `INT8` | 2 383,58 | **12,24** | 29,37 | 0,42× | 13,1 / 2,6 / **0,8** | **Rust** |
| **EX21** | AM #1 — Multi-Thread, Atomiques & Mutex | 3 086,04 | 26,14 | **13,18** | **1,98×** | 14,0 / 2,1 / **0,4** | **Rattle** |
| **EX22** | AM #2 — Async, Coroutines & Pinning | 240,19 | 2,44 | **1,95** | **1,25×** | 45,2 / 3,7 / **3,3** | **Rattle** |
| **EX23** | AM #3 — Contrats AnTT & SIMD Explicite | 746,33 | 6,77 | **4,24** | **1,60×** | 12,0 / 3,2 / **0,7** | **Rattle** |
| **EX24** | AM #4 — OS I/O Disque sans `glibc` & LZ77 | 350,44 | 15,11 | **13,38** | **1,13×** | 15,7 / 4,5 / **2,9** | **Rattle** |
| **EX25** | AM #5 — Mémoire `Max RSS` & Latence `P99` | 90,32 | 10,52 | **7,48** | **1,41×** | 22,9 / **14,8** / 18,2 | **Rattle** |
| **EX26** | AM #6 — Polymorphisme `dyn` & Génériques | 365,37 | **8,34** | 11,35 | 0,73× | 10,3 / 2,0 / **0,4** | **Rust** |
| **EX27** | AM #7 — Erreurs `Result`/`?` & Parseur | 399,43 | 4,14 | **3,40** | **1,22×** | 20,1 / 12,0 / **11,5** | **Rattle** |
| **EX28** | AM #8 — ML Niches : GNN, MCMC & `INT4` | 333,98 | 5,24 | **4,51** | **1,16×** | 16,1 / 3,9 / **1,6** | **Rattle** |

---

## 3. Spécificités observées sur `i7-13700H + 32 Go DDR5` (Fedora 44)

- **Bootstrap Rattle bit-à-bit reproductible entre distributions** : compilé de zéro (`Stages 0 → 5`) en **`2h17`** sur Fedora 44 (`2,5×` plus vite que les `5h45` sur `i5-10600KF` WSL2), le binaire `/home/odin/rattle/rattle/build/rattle` produit exactement le même SHA256 (`f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0`) que sous Ubuntu 26.04.
- **Équilibre parfait `14 – 14` (vs `16 – 12` sur `i5`)** : le cœur Raptor Lake (décodeur large + réordonnancement profond) profite légèrement plus au codegen LLVM `-O3` de Rust (`+53 %` vs `i5`) qu'au backend Rattle (`+42 %`), notamment sur `EX20` CNN `INT8` (`0,42×`) et `EX12` K-Means++ (`0,57×`). En revanche, **Rattle écrase les 8 Angles Morts système (`7 – 1`, `GM 1,26×`)** : `EX21` Mutex (`1,98×`), `EX23` SIMD+AnTT (`1,60×`), `EX25` Mimalloc (`1,41×`, `3,10×` plus rapide que sur `i5 DDR4` !), `EX22` Coroutines (`1,25×`, `1,95 ms`), `EX27` Parseur (`1,22×`), `EX24` OS I/O (`1,13×`).
- **Exception P/E-cores confirmée sur `EX21` Mutex** : seule régression générationnelle face à l'`i5-10600KF` homogène (`13,18` vs `10,94 ms` en Rattle ; `26,14` vs `22,50 ms` en Rust), liée à la contention inter-clusters P-cores / E-cores sous verrou intensif — Rattle conserve néanmoins une avance de **`1,98×`** sur Rust.
