---
type: analyse-machine
projet: LAB-01+
machine: i7-13700H + RTX A1000 + 32 Go DDR5
cpu: 13th Gen Intel Core i7-13700H (14C/20T, AVX2/FMA)
gpu: NVIDIA RTX A1000 6 Go + Intel UHD (non sollicités en LAB-01+)
ram: 32 Go DDR5
os: Fedora 44 Linux natif (x86_64)
statut: termine
date_mesure: 2026-12-28
date_maj: 2026-12-28
donnees_json: Resultats/results_lab01plus_i7_13700h_rtx_a1000.json
tags:
  - cat/analyse
  - lab
  - lab01-plus
  - synthese-machine
  - machine/i7-13700h-rtxa1000
---

# 💻 Synthèse LAB-01+ (4 Colonnes) — `i7-13700H + RTX A1000 + 32 Go DDR5`

← [[00 - Dashboard Projet|Dashboard LAB-01 / 01+]] | [[Synthese - LAB-01+ - i5-10600KF + RTX 3070 + 32 Go DDR4|Comparer avec i5-10600KF + RTX 3070]] | [[06 - Analyse Python+ (NumPy SciPy Numba) - Campagne i7-13700H|Analyse détaillée Python+ (i7)]] | [[00 - Dashboard Lab|Dashboard Lab]]

> [!summary] Fiche Machine & Verdict — `LAB-01+` **Campagne complète 4 colonnes (`Python` · `Python+` · `Rust` · `Rattle proved-o3`, Fedora 44 natif)**
> - **Configuration matérielle** : `13th Gen Intel Core i7-13700H` (`14C/20T`, AVX2/FMA) · `NVIDIA RTX A1000 6 Go` + `Intel UHD` *(inactifs — CPU)* · `32 Go DDR5` · **Fedora 44 Linux natif**.
> - **Protocole** : **`672` runs** (`5` + `1` warmup × `28` exercices × `4` piles) · **`112 / 112` checksums identiques (`100 %`)** · `28/28` binaires Rattle formellement prouvés (`proved-o3`).
> - **Source JSON** : `Resultats/results_lab01plus_i7_13700h_rtx_a1000.json` (`2026-12-28`).
> - **Verdict** : Sur ce CPU Raptor Lake AVX2/FMA + DDR5, **`Python+` (`NumPy / SciPy / Numba -mcpu=native`) remporte `16` victoires en calcul pur (`8/11` en ML, `GM 56,14×`)** devant **Rattle `proved-o3` (`7` victoires, `GM 54,05×`, `2,43 Mo` RAM)** et **Rust (`5` victoires, `GM 54,31×`, `3,89 Mo` RAM)**. En revanche, en **temps *wall* cumulé**, **Rust (`0,63 s`)** et **Rattle (`0,64 s`)** sont **`15×` plus rapides que `Python+` (`9,43 s`)**, démarrent **`156×` à `174×` plus vite** (`1,99` / `1,79 ms` vs `311,3 ms`), consomment **`38×` à `61×` moins de RAM** (`3,89` / `2,43 Mo` vs `147,2 Mo`) et dominent les **8 Angles Morts système (`6/8` victoires pour Rattle)** !

---

## 1. KPIs consolidés (`4` colonnes sur `i7-13700H DDR5`)

| Pile | Victoires (`28` exos) | Victoires ML (`11`) | Duels gagnés | Cumul calcul (`28` méd.) | Cumul *wall* | GM vs Py pur | Boot méd. | `Max RSS` moy. | Gain GM vs `i5 DDR4` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **Python pur (`3.14.11`)** | 0 | 0 | `0` | `30 472,5 ms` | `31 690,2 ms` | `1,00×` | `21,27 ms` | `15,66 Mo` | `1,65×` |
| **`Python+` (`NumPy/SciPy/Numba`)** | **16** | **8** | **`16–12` vs Rust · `18–10` vs Rattle** | `635,2 ms` | `9 431,7 ms` | **`56,14×`** | `311,25 ms` | `147,21 Mo` | **`1,65×`** *(boot `2,51×`)* |
| **Rust (`-O3 fat-LTO`)** | 5 | 2 | `12–16` vs `Py+` · `14–14` vs Rattle | **`554,9 ms`** | **`628,6 ms`** | `54,31×` | `1,99 ms` | `3,89 Mo` | `1,53×` |
| **Rattle (`proved-o3`)** | 7 | 1 | `10–18` vs `Py+` · `14–14` vs Rust | `576,3 ms` | `635,3 ms` | `54,05×` | **`1,79 ms`** | **`2,43 Mo`** | `1,42×` |

---

## 2. Tableau complet des `28` exercices (`4` colonnes, `i7-13700H DDR5`, Fedora 44)

| ID | Exercice | Python pur (ms) | `Python+` (ms) | Rust (ms) | Rattle (ms) | `Max RSS` Py+ / Rs / Rt (Mo) | Gagnant 4 col. |
|---|---|---:|---:|---:|---:|---|---|
| **EX01** | Crible d'Ératosthène | 323,56 | **11,35** | 13,70 | 17,23 | 156,6 / 6,7 / **4,7** | **`Python+`** |
| **EX02** | MatMul `f64` | 603,37 | **0,71** | 3,42 | 3,40 | 30,7 / 3,2 / **1,7** | **`Python+`** *(OpenBLAS)* |
| **EX03** | Tri Quicksort itératif | 226,61 | 17,31 | **13,95** | 15,01 | 154,9 / 4,1 / **2,5** | **Rust** |
| **EX04** | Monte Carlo Pi | 2 313,40 | **14,25** | 15,26 | 24,90 | 152,2 / 1,8 / **0,4** | **`Python+`** |
| **EX05** | Fréquence de Mots & HashMap | 116,30 | **8,09** | 11,10 | 8,27 | 165,1 / 4,3 / **2,8** | **`Python+`** |
| **EX06** | N-Corps 3D & Singularités | 259,50 | 3,94 | **3,82** | 3,84 | 153,4 / 1,8 / **0,4** | **Rust** |
| **EX07** | Arithmétique 128b & Pollard-Rho | 81,50 | **3,83** | 5,10 | 5,24 | 153,3 / 1,9 / **0,4** | **`Python+`** |
| **EX08** | Mandelbrot IEEE-754 | 2 879,25 | 84,06 | **84,00** | 95,34 | 152,7 / 1,8 / **0,4** | **Rust** |
| **EX09** | Dijkstra Pathologique | 816,36 | 57,22 | 46,30 | **45,21** | 156,2 / 5,7 / **3,8** | **Rattle** |
| **EX10** | N-Reines & Levenshtein | 4 779,28 | **161,44** | 164,79 | 170,48 | 154,0 / 1,8 / **0,4** | **`Python+`** |
| **EX11** | ML — Régression Logistique | 1 019,56 | 11,79 | **11,70** | 13,06 | 154,3 / 3,5 / **1,1** | **Rust** |
| **EX12** | ML — K-Means++ | 460,80 | **2,68** | 3,38 | 5,94 | 154,3 / 2,8 / **1,1** | **`Python+`** |
| **EX13** | ML — GBDT | 305,54 | 10,11 | **9,41** | 10,01 | 153,4 / **2,1** / 2,8 | **Rust** |
| **EX14** | ML — MLP + Backprop + Adam | 5 081,15 | **14,01** | 17,96 | 16,66 | 155,4 / 2,8 / **0,6** | **`Python+`** |
| **EX15** | ML — Transformer Attention | 1 356,00 | **4,21** | 6,47 | 6,03 | 155,9 / 3,6 / **1,3** | **`Python+`** |
| **EX16** | ML — SVM RBF (SMO) | 136,81 | **1,87** | 2,93 | 3,29 | 154,5 / 3,5 / **1,1** | **`Python+`** |
| **EX17** | ML — PCA / SVD Spectrale | 168,94 | **0,99** | 1,33 | 1,42 | 157,0 / 3,4 / **1,6** | **`Python+`** |
| **EX18** | ML — KD-Tree + 5-NN | 841,07 | **17,53** | 20,04 | 18,35 | 154,3 / 2,7 / **1,1** | **`Python+`** |
| **EX19** | ML — HMM (Forward + Viterbi) | 707,77 | 31,27 | 29,35 | **23,72** | 154,1 / 2,6 / **0,5** | **Rattle** |
| **EX20** | ML — Vision CNN 2D + `INT8` | 2 383,58 | **5,47** | 12,24 | 29,37 | 155,2 / 2,6 / **0,8** | **`Python+`** |
| **EX21** | AM #1 — Multi-Thread & Mutex | 3 086,04 | 67,69 | 26,14 | **13,18** | 152,2 / 2,1 / **0,4** | **Rattle** |
| **EX22** | AM #2 — Async `20k` Coroutines | 240,19 | 53,67 | 2,44 | **1,95** | 20,5 / 3,7 / **3,3** | **Rattle** |
| **EX23** | AM #3 — AnTT & SIMD Explicite | 746,33 | **4,15** | 6,77 | 4,24 | 155,1 / 3,2 / **0,7** | **`Python+`** *(ex æquo Rt `4,24`)* |
| **EX24** | AM #4 — OS I/O Disque & LZ77 | 350,44 | 16,08 | 15,11 | **13,38** | 161,9 / 4,5 / **2,9** | **Rattle** |
| **EX25** | AM #5 — `Max RSS` & `P99` | 90,32 | 17,48 | 10,52 | **7,48** | 167,2 / **14,8** / 18,2 | **Rattle** |
| **EX26** | AM #6 — `dyn` & Génériques | 365,37 | **5,35** | 8,34 | 11,35 | 173,3 / 2,0 / **0,4** | **`Python+`** |
| **EX27** | AM #7 — `Result`/`?` & Parseur | 399,43 | 4,86 | 4,14 | **3,40** | 158,4 / 12,0 / **11,5** | **Rattle** |
| **EX28** | AM #8 — GNN, MCMC & `INT4` | 333,98 | **3,78** | 5,24 | 4,51 | 155,7 / 3,9 / **1,6** | **`Python+`** |

---

## 3. Spécificités observées sur `i7-13700H + 32 Go DDR5` (`4` colonnes)

- **Changement de leader en calcul pur (`Python+ 16` vs `Rattle 12` sur `i5`)** : sur Raptor Lake AVX2/FMA + DDR5, Numba (`-mcpu=native`) exploite directement les FMA/AVX2 modernes et bascule en tête sur le ML (`8/11`) et plusieurs noyaux arithmétiques (`EX05`, `EX16`, `EX18`, `EX23`, `EX28`), là où Rattle et Rust compilent par défaut pour une cible portable.
- **Domination absolue de Rattle sur les Angles Morts système (`5/8` victoires absolues, `7/8` face à Rust)** : `EX21` (`5,1×` vs `Python+`), `EX22` (`27,6×` vs `Python+`), `EX24`, `EX25` (`2,3×` vs `Python+` & `9,2×` moins de RAM) et `EX27` (`1,43×` vs `Python+`), avec en bonus `EX23` au coude-à-coude (`4,24` vs `4,15 ms`, min `2,46 ms` en Rattle !).
- **Taxe système toujours rédhibitoire pour les tâches courtes en `Python+`** : même sous Fedora 44 natif (`2,51×` plus rapide qu'en WSL2 au démarrage), `Python+` paie **`311,3 ms`** de boot et **`147,2 Mo`** de RAM contre **`1,79 ms`** / **`2,43 Mo`** pour **Rattle `proved-o3`** et **`1,99 ms`** / **`3,89 Mo`** pour **Rust**.
