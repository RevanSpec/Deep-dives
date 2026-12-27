---
type: analyse-machine
projet: LAB-01+
machine: i5-10600KF + RTX 3070 + 32 Go DDR4
cpu: Intel Core i5-10600KF (6C/12T @ 4.10 GHz)
gpu: NVIDIA GeForce RTX 3070 8 Go (non sollicité en LAB-01+)
ram: 32 Go DDR4-2400
os: WSL2 Ubuntu-26.04 (Linux x86_64)
statut: termine
date_mesure: 2026-12-25
date_maj: 2026-12-27
donnees_json: Resultats/results_lab01plus_i5_10600kf_rtx_3070.json
tags:
  - cat/analyse
  - lab
  - lab01-plus
  - synthese-machine
  - machine/i5-10600kf-rtx3070
---

# 🖥️ Synthèse LAB-01+ (4 Colonnes) — `i5-10600KF + RTX 3070 + 32 Go DDR4`

← [[00 - Dashboard Projet|Dashboard LAB-01 / 01+]] | [[Synthese - LAB-01+ - i7-13700H + RTX A1000 + 32 Go DDR5|Comparer avec i7-13700H + RTX A1000]] | [[06 - Analyse Python+ (NumPy SciPy Numba) - Campagne i7-13700H|Analyse Python+]] | [[00 - Dashboard Lab|Dashboard Lab]]

> [!summary] Fiche Machine & Verdict — `LAB-01+` **Campagne complète 4 colonnes (`Python` · `Python+` · `Rust` · `Rattle proved-o3`)**
> - **Configuration matérielle** : `Intel Core i5-10600KF` (`6C/12T @ 4,10 GHz`) · `NVIDIA GeForce RTX 3070 8 Go` *(inactif — CPU)* · `32 Go DDR4-2400` · WSL2 `Ubuntu-26.04`.
> - **Protocole** : **`672` runs** (`5` + `1` warmup × `28` exercices × `4` piles) · **`112 / 112` checksums identiques (`100 %`)**.
> - **Source JSON** : `Resultats/results_lab01plus_i5_10600kf_rtx_3070.json` (`2026-12-25`).
> - **Verdict** : **Rattle `proved-o3` remporte la campagne 4 colonnes (`12` victoires, `GM 62,95×`, `2,45 Mo` RAM)** devant **`Python+` (`10` victoires, `5/11` en ML, `GM 56,05×`, mais `148,8 Mo` RAM et `781 ms` boot WSL2)** et **Rust (`6` victoires, `GM 58,55×`, `4,15 Mo` RAM)**. En temps *wall* cumulé sur les `28` exercices, **Rattle (`0,88 s`)** et **Rust (`0,92 s`)** sont **`26×` à `27×` plus rapides que `Python+` (`23,74 s`)**.

---

## 1. KPIs consolidés (`4` colonnes sur `i5-10600KF DDR4`)

| Pile | Victoires (`28` exos) | Victoires ML (`11`) | Duels gagnés | Cumul calcul (`28` méd.) | Cumul *wall* | GM vs Py pur | Boot méd. | `Max RSS` moy. |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| **Python pur (`3.14`)** | 0 | 0 | `0` | `48 348,1 ms` | `50 948,2 ms` | `1,00×` | `65,70 ms` | `16,39 Mo` |
| **`Python+` (`NumPy/SciPy/Numba`)** | 10 | **5** | `16–12` vs Rust · `11–17` vs Rattle | `1 019,1 ms` | `23 737,4 ms` | `56,05×` | `781,31 ms` | `148,75 Mo` |
| **Rust (`-O3 fat-LTO`)** | 6 | 2 | `12–16` vs `Py+` · `12–16` vs Rattle | `843,2 ms` | `924,7 ms` | `58,55×` | `2,00 ms` | `4,15 Mo` |
| **Rattle (`proved-o3`)** | **12** | 4 | **`17–11` vs `Py+`** · **`16–12` vs Rust** | **`820,5 ms`** | **`879,9 ms`** | **`62,95×`** | **`1,74 ms`** | **`2,45 Mo`** |

---

## 2. Tableau complet des `28` exercices (`4` colonnes, `i5-10600KF`)

| ID | Exercice | Python pur (ms) | `Python+` (ms) | Rust (ms) | Rattle (ms) | `Max RSS` Py+ / Rs / Rt (Mo) | Gagnant 4 col. |
|---|---|---:|---:|---:|---:|---|---|
| **EX01** | Crible d'Ératosthène | 502,04 | **14,26** | 16,03 | 18,87 | 158,5 / 6,9 / **4,9** | **`Python+`** |
| **EX02** | MatMul `f64` | 971,89 | **0,83** | 5,01 | 3,80 | 30,5 / 3,7 / **1,6** | **`Python+`** *(OpenBLAS)* |
| **EX03** | Tri Quicksort itératif | 412,79 | 19,35 | **17,14** | 17,43 | 156,4 / 4,4 / **2,4** | **Rust** |
| **EX04** | Monte Carlo Pi | 4 084,49 | **18,35** | 19,90 | 31,63 | 153,8 / 2,0 / **0,38** | **`Python+`** |
| **EX05** | Fréquence de Mots & HashMap | 211,07 | 12,52 | 16,52 | **10,95** | 166,7 / 4,8 / **2,8** | **Rattle** |
| **EX06** | N-Corps 3D & Singularités | 402,95 | 8,35 | 7,52 | **7,49** | 154,8 / 2,0 / **0,38** | **Rattle** |
| **EX07** | Arithmétique 128b & Pollard-Rho | 142,13 | **5,40** | 17,46 | 17,74 | 154,8 / 2,0 / **0,38** | **`Python+`** |
| **EX08** | Mandelbrot IEEE-754 | 4 072,22 | 143,12 | **138,84** | 139,78 | 154,2 / 2,0 / **0,38** | **Rust** |
| **EX09** | Dijkstra Pathologique | 1 341,94 | 81,49 | 66,39 | **59,30** | 157,8 / 5,9 / **3,9** | **Rattle** |
| **EX10** | N-Reines & Levenshtein | 7 233,64 | 238,62 | **230,68** | 232,15 | 155,6 / 2,2 / **0,38** | **Rust** |
| **EX11** | ML — Régression Logistique | 1 543,80 | **23,75** | 28,57 | 24,70 | 155,5 / 3,8 / **1,1** | **`Python+`** |
| **EX12** | ML — K-Means++ | 760,38 | 7,03 | **5,52** | 7,81 | 155,8 / 2,9 / **1,0** | **Rust** |
| **EX13** | ML — GBDT | 456,35 | 15,80 | **11,54** | 12,98 | 155,0 / 2,4 / 2,9 | **Rust** |
| **EX14** | ML — MLP + Backprop + Adam | 8 003,66 | **20,14** | 34,46 | 28,20 | 157,2 / 3,1 / **0,66** | **`Python+`** |
| **EX15** | ML — Transformer Attention | 2 137,26 | **7,99** | 11,82 | 9,48 | 156,8 / 3,9 / **1,3** | **`Python+`** |
| **EX16** | ML — SVM RBF (SMO) | 207,22 | 3,54 | 3,67 | **2,91** | 155,9 / 3,6 / **1,0** | **Rattle** |
| **EX17** | ML — PCA / SVD Spectrale | 256,40 | **1,78** | 1,82 | 2,11 | 158,6 / 3,5 / **1,6** | **`Python+`** |
| **EX18** | ML — KD-Tree + 5-NN | 1 376,13 | 28,58 | 30,41 | **28,54** | 156,0 / 3,1 / **1,1** | **Rattle** |
| **EX19** | ML — HMM (Forward + Viterbi) | 1 047,02 | 49,46 | 48,53 | **38,56** | 155,5 / 3,0 / **0,53** | **Rattle** |
| **EX20** | ML — Vision CNN 2D + `INT8` | 3 945,53 | **10,11** | 22,97 | 40,97 | 156,6 / 2,8 / **0,88** | **`Python+`** |
| **EX21** | AM #1 — Multi-Thread & Mutex | 4 889,26 | 101,85 | 22,50 | **10,94** | 154,1 / 2,4 / **0,38** | **Rattle** |
| **EX22** | AM #2 — Async `20k` Coroutines | 411,97 | 93,05 | **2,46** | 2,58 | 21,0 / 4,0 / **3,3** | **Rust** |
| **EX23** | AM #3 — AnTT & SIMD Explicite | 1 085,08 | 7,39 | 8,39 | **3,50** | 156,4 / 3,3 / **0,65** | **Rattle** |
| **EX24** | AM #4 — OS I/O Disque & LZ77 | 688,97 | 28,90 | 20,39 | **20,19** | 163,8 / 4,8 / **2,9** | **Rattle** |
| **EX25** | AM #5 — `Max RSS` & `P99` | 212,65 | 55,82 | 30,43 | **23,18** | 169,0 / **15,0** / 18,2 | **Rattle** |
| **EX26** | AM #6 — `dyn` & Génériques | 679,37 | **8,80** | 10,35 | 13,44 | 177,5 / 2,2 / **0,38** | **`Python+`** |
| **EX27** | AM #7 — `Result`/`?` & Parseur | 714,18 | 6,89 | 6,92 | **6,04** | 159,9 / 12,4 / **11,6** | **Rattle** |
| **EX28** | AM #8 — GNN, MCMC & `INT4` | 557,70 | 5,98 | 6,98 | **5,24** | 157,2 / 4,3 / **1,7** | **Rattle** |

---

## 3. Enseignements clés sur `i5-10600KF + 32 Go DDR4`

- **Rattle reprend la couronne sur les 8 Angles Morts (`6/8` victoires)** : là où `Python+` brille sur le BLAS dense (`EX02`, `EX14`, `EX15`, `EX20`), `Rattle` et `Rust` dominent les charges système (`EX21` `9,3×`, `EX22` `38×`, `EX23` `2,1×`, `EX25` `2,4×` et `9×` moins de RAM).
- **Pénalité WSL2 sur le démarrage `Python+`** : importer `NumPy + SciPy + Numba` sur WSL2 coûte **`781 ms`** par exécution (contre `319 ms` sur Fedora 44 natif et `1,74 ms` pour Rattle — soit **`449×`** le démarrage natif !).
