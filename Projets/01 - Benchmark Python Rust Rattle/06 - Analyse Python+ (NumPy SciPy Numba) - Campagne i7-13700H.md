---
type: analyse-projet
projet: LAB-01
titre: Analyse Python+ (NumPy / SciPy / Numba) — Campagne i7-13700H
date_creation: 2026-12-24
date_maj: 2026-12-24
tags:
  - cat/analyse
  - lab
  - synthese
  - benchmark
  - python
  - python-plus
  - numpy
  - scipy
  - numba
  - rust
---

# 🚀 Analyse `Python+` (NumPy · SciPy · Numba) — Campagne `i7-13700H`

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[05 - Synthese Globale LAB-01|05 - Synthèse Globale LAB-01]] | [[00 - Dashboard Lab|Dashboard Général du Lab]]

> [!abstract] Verdict exécutif en une phrase
> Sur les **28 exercices strictement identiques de LAB-01 (`504` exécutions sur `Intel Core i7-13700H`, `84/84` checksums identiques entre `Python pur`, `Python+` et `Rust`, et `28/28` identiques au run WSL2 de référence)**, autoriser **NumPy, SciPy et Numba** conformément à `Scripts/python_plus/PROTOCOLE.md` efface totalement le retard de Python en **temps de calcul pur** — **`Python+` mène `18` victoires à `10` face à `Rust (-O3 fat-LTO)`** (moyenne géométrique **`56,6×`** vs **`54,6×`** face à Python pur, et **`9 – 2`** sur les 11 algorithmes ML avec **`+30 %`** d'avance) — mais au prix d'un **coût caché massif hors calcul** : un démarrage médian de **`318,7 ms`** (**`171×`** plus lent que Rust), une empreinte RAM moyenne de **`147,2 Mo`** (**`37,9×`** Rust), et une nette infériorité sur les **angles morts système** (`EX21` contention `Mutex`, `EX22` `20 000` coroutines, `EX25` fragmentation/latence `P99`).

---

## 1. Protocole, Environnement & Rigueur de comparaison

> [!warning] Séparation stricte des deux plateformes matérielles
> Les résultats complets à 3 colonnes (`Python`, `Rust`, `Rattle proved-o3`) présents dans [[00 - Dashboard Projet|00 - Dashboard Projet]] et `Resultats/latest_results.json` ont été mesurés sous **WSL2 Ubuntu-26.04** sur un **`Intel Core i5-10600KF @ 4.10GHz`**.  
> Cette campagne `Python+` a été exécutée sur une seconde machine (**Fedora 44 Linux natif**, **`Intel Core i7-13700H`**, où Rattle n'est pas bootstrappé) en rejouant **simultanément `Python pur`, `Python+` et `Rust (-O3 fat-LTO)` sur le même CPU** afin que toute comparaison `Python pur` ↔ `Python+` ↔ `Rust` soit 100 % équitable. Les résultats WSL2 (`latest_results.json` et les 28 fiches `Exercices/`) ont été **intégralement préservés** ; les données brutes de cette campagne sont stockées dans `Resultats/results_i7_13700h_pyplus.json`.

- **Machine & OS** : `Linux 7.3.10-200.fc44.x86_64 (x86_64)` — `13th Gen Intel(R) Core(TM) i7-13700H` (14 cœurs / 20 threads, AVX2/FMA)
- **Chaînes d'outils** :
  - **Python pur** : CPython `3.14.11` (interprété, bibliothèque standard uniquement)
  - **Python+** : CPython `3.14.11` + **`NumPy 2.5.5`** + **`SciPy 1.18.1`** + **`Numba 0.68.1`** (`llvmlite 0.50.0`), dans le venv dédié `~/.venvs/lab01_pyplus`
  - **Rust** : `rustc 1.99.1 (58cf8f9c3 2026-10-13)` — `--release` (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`)
- **Règles d'équité strictes (`Scripts/python_plus/PROTOCOLE.md`)** :
  - **Bibliothèques** : NumPy, SciPy, Numba (+ stdlib) uniquement (aucun `scikit-learn`, `PyTorch`, `Cython`, `gmpy2`, `uvloop`).
  - **Mono-thread imposé** partout sauf `EX21` : `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMBA_NUM_THREADS=8` (utilisé uniquement sur `EX21`).
  - **Respect strict IEEE-754** : aucun `fastmath=True`.
  - **Même algorithme, mêmes constantes, même PRNG, même zone chronométrée**, compilation JIT Numba exclue du chrono `compute_ms` (appel de chauffe avant `t0`, cache disque `NUMBA_CACHE_DIR=~/.cache/lab01_numba`, mais coût d'import + chargement cache visible dans `wall_ms` et `Max RSS`).
- **Mesures** : `5` runs mesurés + `1` warmup (`504` exécutions) · **`84/84` checksums identiques** (`28/28` identiques au run WSL2 de référence).

---

## 2. Tableau de bord consolidé par série (`i7-13700H`)

| Série | Exos | Victoires calcul (`Py+` / `Rust`) | GM `Py+` vs `Py` | GM `Rust` vs `Py` | Ratio GM `Py+` vs `Rust` | Temps cumulé calcul (`Py` / `Py+` / `Rs`) | Max RSS moy. (`Py` / `Py+` / `Rs`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| <span style="color:#3B82F6;">●</span> **S1 — Fondamentaux** (`EX01`–`EX05`) | 5 | **4** / 1 | **59,2×** | 41,6× | **1,42×** | `3,65 s` / **`52,8 ms`** / `56,8 ms` | 16,8 / 132,0 / **4,0 Mo** |
| <span style="color:#F97316;">●</span> **S2 — Complexes & Cas limites** (`EX06`–`EX10`) | 5 | **3** / 2 | **29,0×** | 26,8× | **1,08×** | `8,97 s` / `316,3 ms` / **`309,7 ms`** | 12,7 / 154,0 / **2,6 Mo** |
| <span style="color:#22C55E;">●</span> **S3 — ML Classique & DL** (`EX11`–`EX15`) | 5 | **4** / 1 | **142,4×** | 121,4× | **1,17×** | `8,36 s` / **`41,5 ms`** / `49,9 ms` | 13,5 / 154,5 / **3,0 Mo** |
| <span style="color:#A855F7;">●</span> **S4 — ML Avancé & INT8** (`EX16`–`EX20`) | 5 | **4** / 1 | **91,5×** | 64,3× | **1,42×** | `4,33 s` / **`58,2 ms`** / `67,3 ms` | 13,5 / 154,9 / **2,9 Mo** |
| <span style="color:#EF4444;">●</span> **S5 — 8 Angles Morts** (`EX21`–`EX28`) | 8 | 3 / **5** | 34,8× | **55,4×** | 0,63× | `5,62 s` / `170,9 ms` / **`78,2 ms`** | 19,5 / 143,2 / **5,8 Mo** |
| *Sous-total ML (`EX11`–`EX20`, `EX28`)* | *11* | ***9** / 2* | ***111,5×*** | *85,5×* | ***1,30×*** | *`13,03 s` / **`103,5 ms`** / `122,6 ms`* | *13,7 / 154,8 / **3,0 Mo*** |
| **TOTAL GLOBAL (`EX01`–`EX28`)** | **28** | **18 / 10** | **56,6×** | **54,6×** | **1,04×** | **`30,94 s` / `639,7 ms` / `561,9 ms`** | **15,7 / 147,2 / 3,9 Mo** |

> [!tip] Temps cumulé calcul pur vs Temps mur total (28 processus lancés séparément)
> - **Temps de calcul pur cumulé (`compute_ms`)** : Python pur **`30,94 s`** · Python+ **`639,7 ms`** (`48,4×`) · Rust **`561,9 ms`** (`55,1×`, `1,14×` devant Python+ en somme brute à cause d'`EX21` et `EX22`).
> - **Temps mur cumulé (`wall_ms`, incluant démarrage + import Numba/NumPy + chargement cache)** : Python pur **`32,14 s`** · **Python+ `9,64 s`** · **Rust `0,63 s`** (**`15,2×` plus rapide que Python+ en temps mur** !).
> - **Démarrage médian hors calcul (`wall_ms - compute_ms`)** : Rust **`1,86 ms`** · Python pur **`21,06 ms`** · **Python+ `318,72 ms`** (**`171×`** plus long que Rust).

---

## 3. Tableau détaillé des 28 exercices (`i7-13700H`)

*(La dernière colonne rappelle à titre indicatif le ratio `Rattle / Rust` mesuré sur WSL2 `i5-10600KF`, afin d'anticiper le duel à 4 colonnes lors du re-run final sur WSL2.)*

| ID | Exercice | Python (ms) | Python+ (ms) | Rust (ms) | `Py+` vs `Py` | `Rust` vs `Py+` | Plus rapide (calcul) | Wall `Py+` (ms) | Max RSS `Py` / `Py+` / `Rs` (Mo) | Ref. WSL2 `Rt/Rs` |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **EX01** | [[Exercices/EX01 - Crible d'Eratosthene\|Crible d'Ératosthène]] | 322,5 | **11,66** | 13,05 | **27,7×** | 1,12× | **Python+** | 321,3 | 13,9 / 157,0 / **6,5** | 0,98× |
| **EX02** | [[Exercices/EX02 - Multiplication de Matrices\|Matrices `256×256 f64`]] | 618,5 | **0,733** | 3,404 | **843,8×** | **4,64×** | **Python+** | 52,6 | 16,8 / 30,9 / **3,2** | 1,19× |
| **EX03** | [[Exercices/EX03 - Tri Quicksort\|Quicksort itératif `300k`]] | 235,4 | 17,63 | **14,22** | **13,3×** | 0,81× | **Rust** | 334,6 | 25,2 / 154,6 / **4,0** | 0,98× |
| **EX04** | [[Exercices/EX04 - Simulation Monte Carlo Pi\|Monte Carlo $\pi$ `5M`]] | 2 349,8 | **14,41** | 15,00 | **163,1×** | 1,04× | **Python+** | 331,2 | 9,2 / 152,1 / **1,9** | 0,63× |
| **EX05** | [[Exercices/EX05 - Frequence de Mots\|Fréquence de Mots `300k`]] | 119,2 | **8,319** | 11,12 | **14,3×** | 1,34× | **Python+** | 428,7 | 18,9 / 165,3 / **4,5** | 1,52× |
| **EX06** | [[Exercices/EX06 - Simulation N-Corps 3D\|N-Corps 3D `32×2000`]] | 265,2 | **3,994** | 7,081 | **66,4×** | **1,77×** | **Python+** | 319,7 | 10,1 / 153,3 / **1,9** | 1,00× |
| **EX07** | [[Exercices/EX07 - Arithmetique 128 bits & Pollard-Rho\|Arithmétique 128b & Rho]] | 82,66 | **3,904** | 4,131 | **21,2×** | 1,06× | **Python+** | 320,4 | 9,9 / 153,3 / **1,9** | 0,99× |
| **EX08** | [[Exercices/EX08 - Mandelbrot & Torture IEEE-754\|Mandelbrot & IEEE-754]] | 2 929,6 | 85,37 | **85,18** | **34,3×** | 1,00× | **Rust** | 387,0 | 9,8 / 152,6 / **1,8** | 0,99× |
| **EX09** | [[Exercices/EX09 - Dijkstra Graphe Pathologique\|Dijkstra Pathologique]] | 848,5 | 58,34 | **45,56** | **14,5×** | 0,78× | **Rust** | 372,6 | 23,9 / 156,4 / **5,6** | 1,02× |
| **EX10** | [[Exercices/EX10 - Backtracking N-Reines & Levenshtein\|N-Reines & Levenshtein]] | 4 848,7 | **164,7** | 167,8 | **29,4×** | 1,02× | **Python+** | 483,2 | 9,6 / 154,3 / **2,0** | 1,01× |
| **EX11** | [[Exercices/EX11 - ML Regression Logistique\|ML Régression Logistique]] | 1 038,0 | **11,73** | 12,48 | **88,5×** | 1,06× | **Python+** | 333,9 | 14,7 / 153,7 / **3,5** | 1,14× |
| **EX12** | [[Exercices/EX12 - ML K-Means++\|ML K-Means++ `D=32`]] | 462,8 | **2,752** | 2,901 | **168,2×** | 1,05× | **Python+** | 317,7 | 13,8 / 154,4 / **2,7** | 0,71× |
| **EX13** | [[Exercices/EX13 - ML Gradient Boosted Trees\|ML GBDT `40 arbres`]] | 310,0 | 10,37 | **7,906** | **29,9×** | 0,76× | **Rust** | 329,3 | 10,7 / 153,6 / **2,1** | 0,94× |
| **EX14** | [[Exercices/EX14 - ML Reseau de Neurones MLP Adam\|ML MLP + Backprop + Adam]] | 5 176,3 | **12,29** | 19,37 | **421,3×** | **1,58×** | **Python+** | 343,3 | 12,3 / 155,3 / **2,9** | 1,21× |
| **EX15** | [[Exercices/EX15 - ML Transformer Self-Attention\|ML Transformer Attention]] | 1 371,8 | **4,395** | 7,245 | **312,1×** | **1,65×** | **Python+** | 335,3 | 15,8 / 155,7 / **3,6** | 1,27× |
| **EX16** | [[Exercices/EX16 - ML SVM Noyau RBF (SMO)\|ML SVM RBF (SMO)]] | 143,6 | **1,930** | 2,918 | **74,4×** | **1,51×** | **Python+** | 320,3 | 12,7 / 154,3 / **3,3** | 1,23× |
| **EX17** | [[Exercices/EX17 - ML PCA & Decomposition Spectrale\|ML PCA / SVD Spectrale]] | 178,9 | **0,979** | 1,509 | **182,7×** | **1,54×** | **Python+** | 323,8 | 17,4 / 157,2 / **3,4** | 0,83× |
| **EX18** | [[Exercices/EX18 - ML KD-Tree & KNN Spatial\|ML KD-Tree & `5-NN`]] | 862,1 | **17,93** | 21,58 | **48,1×** | 1,20× | **Python+** | 338,0 | 13,8 / 154,3 / **2,9** | 1,04× |
| **EX19** | [[Exercices/EX19 - ML Hidden Markov Model (Viterbi)\|ML HMM Forward & Viterbi]] | 715,7 | 31,75 | **28,09** | **22,5×** | 0,88× | **Rust** | 362,4 | 10,3 / 153,9 / **2,7** | 1,26× |
| **EX20** | [[Exercices/EX20 - ML CNN 2D & Quantification INT8\|ML CNN 2D + `INT8`]] | 2 433,3 | **5,602** | 13,16 | **434,4×** | **2,35×** | **Python+** | 330,6 | 13,2 / 154,9 / **2,4** | 0,55× |
| **EX21** | [[Exercices/EX21 - AM Multi-Thread Atomiques & Mutex\|AM #1 Multi-Thread & Mutex]] | 3 076,6 | 64,66 | **27,45** | **47,6×** | 0,42× | **Rust** | 382,6 | 13,8 / 152,5 / **2,1** | **1,94×** |
| **EX22** | [[Exercices/EX22 - AM Async Coroutines & Pinning\|AM #2 Async & `20k` Coroutines]] | 234,9 | 53,97 | **2,124** | **4,4×** | **0,04×** | **Rust** | 63,8 | 45,2 / 20,7 / **3,7** | 0,79× |
| **EX23** | [[Exercices/EX23 - AM Contrats AnTT & SIMD Explicite\|AM #3 Contrats & SIMD RBF]] | 764,4 | **4,150** | 5,797 | **184,2×** | 1,40× | **Python+** | 316,6 | 12,0 / 155,2 / **3,1** | **2,46×** |
| **EX24** | [[Exercices/EX24 - AM OS IO Disque & Compression LZ77\|AM #4 OS I/O & LZ77]] | 347,0 | 15,97 | **13,30** | **21,7×** | 0,83× | **Rust** | 336,6 | 15,9 / 162,3 / **4,6** | 0,98× |
| **EX25** | [[Exercices/EX25 - AM Memoire Max RSS & Latence P99\|AM #5 RAM, Frag & `P99`]] | 90,79 | 18,23 | **11,32** | **5,0×** | 0,62× | **Rust** | 348,5 | 23,0 / 167,3 / **14,8** | **1,51×** |
| **EX26** | [[Exercices/EX26 - AM Polymorphisme dyn & Generiques\|AM #6 `dyn` & Génériques]] | 371,3 | **5,208** | 8,679 | **71,3×** | **1,67×** | **Python+** | 845,1 | 10,3 / 173,3 / **1,9** | 0,75× |
| **EX27** | [[Exercices/EX27 - AM Gestion Erreurs & Parseur Adversarial\|AM #7 Erreurs & Parseur]] | 401,9 | 4,913 | **4,095** | **81,8×** | 0,83× | **Rust** | 330,5 | 19,7 / 158,6 / **11,9** | 1,07× |
| **EX28** | [[Exercices/EX28 - AM ML GNN Creux MCMC & INT4\|AM #8 GNN, MCMC & `INT4`]] | 338,5 | **3,824** | 5,472 | **88,5×** | 1,43× | **Python+** | 327,2 | 16,2 / 155,5 / **3,8** | 1,31× |

### 📈 Facteur d'accélération vs Python pur sur `i7-13700H` (calcul pur, plus haut = plus rapide)

```mermaid
xychart-beta
    title "Accélération calcul pur vs Python pur — i7-13700H (×)"
    x-axis ["EX01", "EX02", "EX03", "EX04", "EX05", "EX06", "EX07", "EX08", "EX09", "EX10", "EX11", "EX12", "EX13", "EX14", "EX15", "EX16", "EX17", "EX18", "EX19", "EX20", "EX21", "EX22", "EX23", "EX24", "EX25", "EX26", "EX27", "EX28"]
    y-axis "Facteur (× plus rapide que Python pur)" 0 --> 900
    bar [24.7, 181.7, 16.5, 156.7, 10.7, 37.4, 20.0, 34.4, 18.6, 28.9, 83.2, 159.5, 39.2, 267.2, 189.3, 49.2, 118.6, 39.9, 25.5, 185.0, 112.1, 110.6, 131.9, 26.1, 8.0, 42.8, 98.1, 61.9]
    line [27.7, 843.8, 13.3, 163.1, 14.3, 66.4, 21.2, 34.3, 14.5, 29.4, 88.5, 168.2, 29.9, 421.3, 312.1, 74.4, 182.7, 48.1, 22.5, 434.4, 47.6, 4.4, 184.2, 21.7, 5.0, 71.3, 81.8, 88.5]
```
*Barres = Rust (`-O3 LTO`) vs Python pur · Courbe = Python+ (`NumPy / SciPy / Numba`) vs Python pur.*

---

## 4. Analyse technique approfondie

### 4.1 Pourquoi `Python+` rivalise (et bat souvent Rust) sur le calcul numérique & ML

Quatre mécanismes techniques expliquent la remontée spectaculaire de `Python+` (`56,6×` en GM, `9 – 2` en ML) :

1. **Micro-noyaux BLAS assembleur `AVX2/FMA` (`OpenBLAS` mono-thread)** : sur `EX02` (`0,733 ms` vs `3,404 ms` Rust, **`4,64×`**), `EX14` (`12,29` vs `19,37 ms`), `EX15` (`4,40` vs `7,25 ms`), `EX17` (`0,979` vs `1,509 ms`) et `EX23` (`4,15` vs `5,80 ms`, couplé à `np.exp` vectorisé **Google Highway AVX2**), NumPy délègue le GEMM à OpenBLAS, dont le blocage cache L1/L2/L3 et les instructions FMA surpassent une triple boucle naïve compilée par `rustc`.
2. **Ciblage CPU natif automatique du JIT Numba (`llvmlite -mcpu=native`)** : par défaut, `cargo build --release` produit un binaire portable **`x86-64` baseline (SSE2 uniquement)**, alors que Numba compile au vol pour le CPU exact de la machine hôte (**AVX2, FMA, BMI2** sur `i7-13700H`, tout comme **Rattle** cible AVX2 nativement).  
   - *Vérification empirique complémentaire* : en recompilant ponctuellement 6 binaires Rust avec `RUSTFLAGS="-C target-cpu=native"` :
     - `EX02` passe de `3,40` à `2,59 ms` (Python+ OpenBLAS reste **`3,5×`** devant) ;
     - `EX06` passe de `7,08` à `5,51 ms` (Python+ reste `1,38×` devant) ;
     - `EX12` passe de `2,90` à **`2,66 ms`** (Rust `native` repasse juste devant Python+ `2,75 ms`) ;
     - `EX14` passe de `19,37` à `13,34 ms` (quasi-égalité avec Python+ `12,29 ms`) ;
     - `EX20` reste à `13,02 ms` vs **`5,60 ms`** Python+ (le gain vient ici du tampon *zero-padded* supprimant les branchements `0 <= rr < h_in` dans la convolution 3×3) ;
     - `EX23` passe de `5,80` à `5,03 ms` (Python+ BLAS + `np.exp` SIMD reste devant à `4,15 ms`, et Rattle `Simd<f64, 4>::exp_faithful()` reste la référence absolue sur WSL2 à `2,46×` devant Rust).
3. **Arithmétique de Montgomery 64 bits (`EX07`)** : faute d'entier `u128` natif en Numba, l'implémentation `Python+` utilise une réduction de Montgomery 64 bits (`mul128` par moitiés 32 bits sans division 128 bits `__udivti3`) qui termine en **`3,904 ms`** contre **`4,131 ms`** pour Rust (`1,06×`).
4. **Structures plates sans allocations (`EX05`, `EX18`, `EX26`)** : table de hachage *open-addressing* sur tableau plat (`EX05` `8,32` vs `11,12 ms` Rust), KD-Tree itératif sur tableaux contigus (`EX18` `17,93` vs `21,58 ms`), et *dispatch taggé* + spécialisation JIT des 12 pipelines sur `EX26` (`5,21` vs `8,68 ms` Rust — *note méthodologique : Numba ne dispose pas de `Box<dyn Trait>` à vtable et utilise un dispatch taggé à 8 branches imprévisibles en Phase A, mais souffre d'un temps mur de `845 ms` pour charger les 12 spécialisations du cache*).

### 4.2 Là où Rust (et Rattle) conservent une domination structurelle

Les **5 défaites de `Python+` dans la Série 5** (les Angles Morts système) mettent en lumière les **limites infranchissables** de l'approche « Python + paquets compilés » :

1. **`EX22` — `20 000` coroutines (`Rust 2,12 ms` vs `Python+ 53,97 ms` → `25,4×` plus lent)** : ni NumPy, ni SciPy, ni Numba ne compilent `async`/`await`. Piloter les 20 000 coroutines natives `async def` par une boucle de poll manuelle (`yield_once` + `.send(None)` + `.close()`, équivalent exact du `Waker::noop()` de Rust/Rattle) divise le temps par **`4,4×`** face à `asyncio.sleep(0)` et la RAM par **`2,2×`** (`20,7` vs `45,2 Mo`), mais reste **25× derrière** les machines à états compilées de Rust/Rattle.
2. **`EX21` — Multi-thread & Contention `Mutex` (`Rust 27,45 ms` vs `Python+ 64,66 ms` → `2,36×` plus lent)** :
   - Mesure isolée de la **Phase A seule** (`4M` tirages SplitMix64 sur 8 threads via `@njit(nogil=True)`) : **`3,92 ms`** ! Numba **élimine à 100 % le GIL** pour le calcul CPU parallèle pur.
   - Mais la **Phase B** (`200 000` transferts sous verrous hiérarchiques) consomme les **`~60,7 ms` restants (`94 %` du temps total)** car Numba n'offre pas de `Mutex`/atomiques natifs hors GIL et doit retomber sur `threading.Lock` Python. (Sur WSL2, Rattle devançait déjà Rust `1,94×` sur cet exercice.)
3. **`EX25` — Fragmentation tas, `Max RSS` & Latence Tail `P99`** :

| Langage (`i7-13700H`) | Médiane calcul (ms) | P50 (µs) | P95 (µs) | P99 (µs) | Max (µs) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|---:|
| **Python pur (`3.14.11`)** | 90,79 | 40,15 | 47,22 | **58,84** | 1 523,06 | 23,00 |
| **Python+ (`Numba NRT malloc`)** | 18,23 | 5,87 | 9,61 | **16,43** | 379,39 | 167,29 |
| **Rust (`1.99.1`, `glibc malloc`)** | **11,32** | **3,01** | **6,26** | **13,10** | **181,43** | **14,77** |

   - Utiliser `numba.typed.List` de tableaux `uint8` (vrais `calloc`/`free` via l'allocateur NRT de Numba) améliore nettement Python pur (`5,0×` en débit, `P99` divisée par `3,6×`), mais paie l'en-tête NumPy/NRT par bloc (`18,2` vs `11,3 ms`, `Max 379` vs `181 µs`) et **`167,3 Mo` de RAM** (`11,3×` plus que Rust).
4. **`EX09` (Dijkstra, `58,3` vs `45,6 ms`), `EX13` (GBDT, `10,4` vs `7,9 ms`), `EX24` (I/O Disque + LZ77, `16,0` vs `13,3 ms`) et `EX27` (Parseur adversarial, `4,91` vs `4,10 ms`)** : dès que la charge est dominée par les accès mémoire irréguliers, les structures dynamiques, les syscalls disque ou la logique de contrôle fine, Rust (et Rattle) gardent une avance constante de `15 %` à `30 %` en calcul pur, avec une sûreté mémoire statique (et prouvée en Rattle).

### 4.3 Le coût caché déterminant : Démarrage (`wall_ms`) et Mémoire (`Max RSS`)

| Métrique (28 exercices, `i7-13700H`) | Python pur | Python+ (`NumPy/SciPy/Numba`) | Rust (`-O3 LTO`) | *Rattle (`proved-o3`, réf. WSL2)* |
|---|---:|---:|---:|---:|
| **Démarrage médian hors calcul** | 21,06 ms | **318,72 ms** *(171× Rust)* | **1,86 ms** | *0,84 ms* |
| **Temps mur cumulé (28 exos)** | 32,14 s | **9,64 s** *(15,2× Rust)* | **0,63 s** | *~0,83 s* |
| **Empreinte `Max RSS` moyenne** | 15,65 Mo | **147,23 Mo** *(37,9× Rust)* | **3,88 Mo** | *2,45 Mo (plancher 0,38 Mo)* |
| **Temps de 1ʳᵉ compilation (à froid)** | 0 s | ~0,5–2 s / script *(cache disque)* | 7,86 s *(28 cibles)* | *25,66 s (proved-o3)* |

> [!important] Lecture architecturale
> - **Dans un service long-running / pipeline data / notebook** (où l'import de Numba/NumPy n'est payé qu'une fois au démarrage et où 150 Mo de RAM sont négligeables), **`Python+` tient parfaitement la comparaison avec Rust et Rattle sur le calcul numérique & ML CPU**, voire les devance sur les charges dominées par BLAS.
> - **Pour des CLI rapides, microservices, fonctions serverless, embarqué / TinyML, parseurs sécurité, moteurs async ou multi-thread à forte contention**, **Rust et Rattle conservent une avance écrasante** (démarrage `170–380×` plus rapide, `38–60×` moins de RAM, zéro surcoût JIT, parallélisme et coroutines natifs, et preuve formelle AnTT pour Rattle).

---

## 5. Relancer la campagne complète à 4 colonnes sur WSL2 (avec Rattle)

L'orchestrateur `Scripts/run_benchmarks.py` et les 28 scripts `Scripts/python_plus/ex01..ex28*.py` sont prêts à 100 %. Sur la machine WSL2 `Ubuntu-26.04` où Rattle est déjà bootstrappé (`~/rattle`), une seule commande exécutera la campagne finale à **4 colonnes (`Python pur`, `Python+`, `Rust`, `Rattle proved-o3`)**, vérifiera les **`112/112` checksums** et mettra à jour `latest_results.json`, les 28 fiches `Exercices/` et le `00 - Dashboard Projet.md` :

```bash
python3 "/mnt/c/Deep-dives/Projets/01 - Benchmark Python Rust Rattle/Scripts/run_benchmarks.py" \
  --langs python python_plus rust rattle \
  --rattle-repo ~/rattle --rattle-mode proved-o3
```

---

## 6. Références

- Données brutes de cette campagne (`i7-13700H`) : `Resultats/results_i7_13700h_pyplus.json`
- Données brutes de référence WSL2 (`i5-10600KF`, avec Rattle `proved-o3`) : `Resultats/latest_results.json`
- Protocole & scripts `Python+` (`28/28`) : `Scripts/python_plus/PROTOCOLE.md` · `Scripts/python_plus/check_pyplus.py` · `Scripts/python_plus/ex01_sieve.py` → `ex28_am_ml_sparse_mcmc_int4.py`
- Orchestrateur 4 colonnes : `Scripts/run_benchmarks.py`
