---
type: analyse-machine
projet: LAB-01+
machine: i7-13700H + RTX A1000 + 32 Go DDR5
cpu: 13th Gen Intel Core i7-13700H (14C/20T, AVX2/FMA)
gpu: NVIDIA RTX A1000 6 Go + Intel UHD (non sollicités en LAB-01+)
ram: 32 Go DDR5
os: Fedora 44 Linux natif (x86_64)
statut: termine
date_mesure: 2026-12-24
date_maj: 2026-12-27
donnees_json: Resultats/results_lab01plus_i7_13700h_rtx_a1000.json
tags:
  - cat/analyse
  - lab
  - lab01-plus
  - synthese-machine
  - machine/i7-13700h-rtxa1000
---

# 💻 Synthèse LAB-01+ — `i7-13700H + RTX A1000 + 32 Go DDR5`

← [[00 - Dashboard Projet|Dashboard LAB-01 / 01+]] | [[Synthese - LAB-01+ - i5-10600KF + RTX 3070 + 32 Go DDR4|Comparer avec i5-10600KF + RTX 3070]] | [[06 - Analyse Python+ (NumPy SciPy Numba) - Campagne i7-13700H|Analyse détaillée Python+ (i7)]] | [[00 - Dashboard Lab|Dashboard Lab]]

> [!summary] Fiche Machine & Verdict — `LAB-01+` (`Python pur` vs `Python+` vs `Rust`, Fedora 44 natif)
> - **Configuration matérielle** : `13th Gen Intel Core i7-13700H` (`14C/20T`, AVX2/FMA) · `NVIDIA RTX A1000 6 Go` + `Intel UHD` *(inactifs — CPU)* · `32 Go DDR5` · **Fedora 44 Linux natif**.
> - **Protocole** : **`504` runs** (`5` + `1` warmup × `28` exercices × `3` piles) · **`84 / 84` checksums identiques (`100 %`)**. *(Colonne Rattle en attente de bootstrap Fedora 44.)*
> - **Source JSON** : `Resultats/results_lab01plus_i7_13700h_rtx_a1000.json` (`2026-12-24`).
> - **Verdict** : Sur ce processeur moderne AVX2/FMA + DDR5, **`Python+` (`NumPy / SciPy / Numba -mcpu=native`) bat Rust (`-O3` SSE2 portable) `18 – 10` en calcul pur** (et **`9 – 2` en ML** ! `GM 56,60×` vs `54,63×`). Mais en **temps total *wall* (`9,64 s` vs `0,63 s`)**, **démarrage (`318,9` vs `1,93 ms`, `165×`)**, **RAM (`147,2` vs `3,88 Mo`, `38×`)** et **angles morts système (`EX21`, `EX22`, `EX24`, `EX25`, `EX27`)**, **Rust conserve une avance structurelle décisive**.

---

## 1. KPIs consolidés (`3` colonnes sur `i7-13700H DDR5`)

| Pile | Victoires (`28` exos) | Victoires ML (`11`) | Cumul calcul (`28` méd.) | Cumul *wall* | GM vs Py pur | Boot méd. | `Max RSS` moy. | Gain calcul vs `i5 DDR4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Python pur (`3.14`)** | 0 | 0 | `30 937,9 ms` | `32 141,4 ms` | `1,00×` | `21,58 ms` | `15,65 Mo` | `1,56×` |
| **`Python+` (`NumPy/SciPy/Numba`)** | **18** | **9** | `639,7 ms` | `9 637,0 ms` | **`56,60×`** | `318,93 ms` | `147,23 Mo` | **`1,59×`** *(et boot `2,45×` plus vite)* |
| **Rust (`-O3 fat-LTO`)** | 10 | 2 | **`561,9 ms`** | **`632,3 ms`** | `54,63×` | **`1,93 ms`** | **`3,88 Mo`** | `1,50×` |

---

## 2. Tableau complet des `28` exercices (`i7-13700H DDR5`, Fedora 44)

| ID | Exercice | Python pur (ms) | `Python+` (ms) | Rust (ms) | Ratio `Py+` / Rust | `Max RSS` Py+ / Rs (Mo) | Gagnant |
|---|---|---:|---:|---:|---:|---|---|
| **EX01** | Crible d'Ératosthène | 322,54 | **11,66** | 13,05 | **1,12×** | 157,0 / **6,5** | **`Python+`** |
| **EX02** | MatMul `f64` | 618,48 | **0,73** | 3,40 | **4,64×** | 30,9 / **3,3** | **`Python+`** *(OpenBLAS)* |
| **EX03** | Tri Quicksort itératif | 235,37 | 17,63 | **14,22** | 0,81× | 154,6 / **4,0** | **Rust** |
| **EX04** | Monte Carlo Pi | 2 349,82 | **14,41** | 15,00 | **1,04×** | 152,1 / **1,9** | **`Python+`** |
| **EX05** | Fréquence de Mots & HashMap | 119,17 | **8,32** | 11,12 | **1,34×** | 165,3 / **4,5** | **`Python+`** |
| **EX06** | N-Corps 3D & Singularités | 265,16 | **3,99** | 7,08 | **1,77×** | 153,3 / **1,9** | **`Python+`** |
| **EX07** | Arithmétique 128b & Pollard-Rho | 82,66 | **3,90** | 4,13 | **1,06×** | 153,3 / **2,0** | **`Python+`** |
| **EX08** | Mandelbrot IEEE-754 | 2 929,58 | 85,37 | **85,18** | 1,00× | 152,6 / **1,8** | **Rust** |
| **EX09** | Dijkstra Pathologique | 848,53 | 58,34 | **45,56** | 0,78× | 156,4 / **5,6** | **Rust** |
| **EX10** | N-Reines & Levenshtein | 4 848,67 | **164,68** | 167,78 | **1,02×** | 154,3 / **2,0** | **`Python+`** |
| **EX11** | ML — Régression Logistique | 1 038,04 | **11,73** | 12,48 | **1,06×** | 153,7 / **3,5** | **`Python+`** |
| **EX12** | ML — K-Means++ | 462,79 | **2,75** | 2,90 | **1,05×** | 154,4 / **2,7** | **`Python+`** |
| **EX13** | ML — GBDT | 310,03 | 10,37 | **7,91** | 0,76× | 153,6 / **2,2** | **Rust** |
| **EX14** | ML — MLP + Backprop + Adam | 5 176,27 | **12,29** | 19,37 | **1,58×** | 155,3 / **2,9** | **`Python+`** |
| **EX15** | ML — Transformer Attention | 1 371,75 | **4,40** | 7,25 | **1,65×** | 155,7 / **3,6** | **`Python+`** |
| **EX16** | ML — SVM RBF (SMO) | 143,63 | **1,93** | 2,92 | **1,51×** | 154,3 / **3,3** | **`Python+`** |
| **EX17** | ML — PCA / SVD Spectrale | 178,90 | **0,98** | 1,51 | **1,54×** | 157,2 / **3,4** | **`Python+`** |
| **EX18** | ML — KD-Tree + 5-NN | 862,14 | **17,93** | 21,58 | **1,20×** | 154,3 / **2,9** | **`Python+`** |
| **EX19** | ML — HMM (Forward + Viterbi) | 715,74 | 31,75 | **28,09** | 0,88× | 153,9 / **2,7** | **Rust** |
| **EX20** | ML — Vision CNN 2D + `INT8` | 2 433,31 | **5,60** | 13,16 | **2,35×** | 154,9 / **2,4** | **`Python+`** |
| **EX21** | AM #1 — Multi-Thread & Mutex | 3 076,56 | 64,66 | **27,45** | 0,42× | 152,5 / **2,1** | **Rust** |
| **EX22** | AM #2 — Async `20k` Coroutines | 234,93 | 53,97 | **2,12** | 0,04× | 20,7 / **3,7** | **Rust** |
| **EX23** | AM #3 — AnTT & SIMD Explicite | 764,40 | **4,15** | 5,80 | **1,40×** | 155,2 / **3,1** | **`Python+`** |
| **EX24** | AM #4 — OS I/O Disque & LZ77 | 347,00 | 15,97 | **13,30** | 0,83× | 162,4 / **4,6** | **Rust** |
| **EX25** | AM #5 — `Max RSS` & `P99` | 90,79 | 18,23 | **11,32** | 0,62× | 167,3 / **14,8** | **Rust** |
| **EX26** | AM #6 — `dyn` & Génériques | 371,33 | **5,21** | 8,68 | **1,67×** | 173,3 / **2,0** | **`Python+`** |
| **EX27** | AM #7 — `Result`/`?` & Parseur | 401,85 | 4,91 | **4,10** | 0,83× | 158,6 / **11,9** | **Rust** |
| **EX28** | AM #8 — GNN, MCMC & `INT4` | 338,52 | **3,82** | 5,47 | **1,43×** | 155,5 / **3,8** | **`Python+`** |

---

## 3. Spécificités observées sur `i7-13700H + 32 Go DDR5`

- **Pourquoi `Python+` creuse l'écart sur `i7-13700H` (`18–10` vs `16–12` sur `i5`)** : Numba compile automatiquement en `-mcpu=native` (AVX2/FMA Raptor Lake), alors que `cargo --release` cible par défaut `x86-64` SSE2 portable. L'expérience de contrôle `-C target-cpu=native` (détaillée dans [[06 - Analyse Python+ (NumPy SciPy Numba) - Campagne i7-13700H|06 - Analyse Python+]]) fait regagner `+15 %` à `+31 %` à Rust.
- **Taxe système réduite mais toujours massive** : Fedora 44 natif divise le démarrage de `Python+` par `2,45×` par rapport à WSL2 (`318,9` vs `781,3 ms`), mais il reste **`165×` plus lent que Rust (`1,93 ms`)** avec **`38×` plus de RAM (`147,2` vs `3,88 Mo`)**.
