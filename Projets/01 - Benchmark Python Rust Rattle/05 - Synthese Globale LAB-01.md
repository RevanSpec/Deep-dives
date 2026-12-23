---
type: analyse-projet
projet: LAB-01
titre: Synthèse Globale — LAB-01 (Python vs Rust vs Rattle)
date_creation: 2026-12-23
date_maj: 2026-12-23
tags:
  - cat/analyse
  - lab
  - synthese
  - benchmark
  - python
  - rust
  - rattle
---

# 🏁 Synthèse Globale — LAB-01 : Python vs Rust vs Rattle

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[00 - Dashboard Lab|Dashboard Général du Lab]] | [[03 - Analyse Rattle pour le Machine Learning|Analyse ML]] | [[04 - Cartographie des Secteurs & Angles Morts (20 Exercices)|Cartographie & Angles Morts]]

> [!abstract] Verdict exécutif en une phrase
> Sur **28 exercices déterministes (`504` exécutions, `84/84` checksums identiques)** couvrant les fondamentaux, les cas limites IEEE-754/`u128`, **11 algorithmes de Machine Learning** et **8 angles morts système/compilateur**, **Rattle (`proved-o3`, formellement prouvé jusqu'aux octets x86-64)** devance légèrement **Rust (`-O3 fat-LTO`)** avec **`16` victoires à `12`**, un temps cumulé inférieur (**`805,7 ms`** vs **`823,0 ms`**, contre **`49,07 s`** pour Python), une empreinte RAM moyenne divisée par **`1,7×`** face à Rust et **`6,7×`** face à Python (**`2,45 Mo`** vs `4,15 Mo` vs `16,39 Mo`), et un démarrage médian à **`0,84 ms`**.

---

## 1. Protocole & Environnement de référence

- **Machine & OS** : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` — `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz`
- **Chaînes d'outils** :
  - **Python** : CPython `3.14.4` (interprété, bytecode standard)
  - **Rust** : `rustc 1.100.1 (20ddd0171 2026-11-25)` — `--release` (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`)
  - **Rattle** : `anthropics/rattle` bootstrappé depuis les sources (Stages 0→5) — mode **`proved-o3`** (vérification formelle **AnTT** complète jusqu'aux octets machine x86-64)
- **Mesures** : `5` runs mesurés + `1` warmup par exercice et par langage (**`420` mesures + `84` warmups = `504` exécutions**), score = **médiane du temps de calcul pur**, `Max RSS` isolée via `/usr/bin/time`, validation automatique des checksums (`84/84` = 100 % conformes).

---

## 2. Tableau de bord consolidé par série

| Série | Exos | Checksums | Victoires (Rt / Rs / Py) | GM Rust vs Py | GM Rattle vs Py | Ratio GM Rt/Rs | Max RSS moy. (Py / Rs / Rt) | Overhead démarrage médian (Py / Rs / Rt) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| <span style="color:#3B82F6;">●</span> **S1 — Fondamentaux** (`EX01`–`EX05`) | 5 | 5/5 | 2 / 3 / 0 | 52,0× | **52,9×** | **1,02×** | 17,57 / 4,33 / **2,42 Mo** | 48,7 / 1,70 / **1,42 ms** |
| <span style="color:#F97316;">●</span> **S2 — Complexes & Cas limites** (`EX06`–`EX10`) | 5 | 5/5 | **3** / 2 / 0 | 25,9× | 25,9× | **1,00×** | 13,40 / 2,86 / **1,08 Mo** | 30,1 / 1,03 / **0,58 ms** |
| <span style="color:#22C55E;">●</span> **S3 — ML Classique & DL** (`EX11`–`EX15`) | 5 | 5/5 | **3** / 2 / 0 | 102,6× | **105,9×** | **1,03×** | 14,18 / 3,19 / **1,39 Mo** | 81,3 / 1,35 / **1,00 ms** |
| <span style="color:#A855F7;">●</span> **S4 — ML Avancé & INT8** (`EX16`–`EX20`) | 5 | 5/5 | **3** / 2 / 0 | **66,6×** | 62,7× | 0,94× | 14,26 / 3,21 / **1,04 Mo** | 75,2 / 1,66 / **1,07 ms** |
| <span style="color:#EF4444;">●</span> **S5 — 8 Angles Morts** (`EX21`–`EX28`) | 8 | 8/8 | **5** / 3 / 0 | 72,6× | **90,7×** | **1,25×** | 20,24 / 6,01 / **4,87 Mo** | 93,6 / 1,03 / **0,67 ms** |
| *Sous-total ML (`EX11`–`EX20`, `EX28`)* | *11* | *11/11* | ***7** / 4 / 0* | *82,2×* | ***83,2×*** | ***1,01×*** | *14,46 / 3,31 / **1,25 Mo*** | *75,2 / 1,46 / **1,03 ms*** |
| **TOTAL GLOBAL (`EX01`–`EX28`)** | **28** | **28/28** | **16 / 12 / 0** | **59,6×** | **63,4×** | **1,06×** | **16,39 / 4,15 / 2,45 Mo** | **65,6 / 1,09 / 0,84 ms** |

> [!tip] Temps cumulé de calcul pur (somme des 28 médianes)
> - **Python `3.14.4`** : **`49,07 s`**
> - **Rust `1.100.1 (-O3 fat-LTO)`** : **`823,03 ms`** (`59,6×` plus rapide que Python)
> - **Rattle (`proved-o3`)** : **`805,69 ms`** (`60,9×` plus rapide que Python, `1,02×` devant Rust)
>
> *Fait notable : sur **9 exercices sur 28** (`EX01`, `EX03`, `EX06`, `EX07`, `EX08`, `EX09`, `EX10`, `EX18`, `EX24`), Rattle et Rust sont dans un mouchoir de **±5 %**.*

---

## 3. Où chaque langage excelle (et où il cède du terrain)

### 🏆 Top 5 des victoires de Rattle face à Rust

| Rang | Exercice | Rattle (`proved-o3`) | Rust (`-O3 LTO`) | Gain Rattle | Facteur technique déterminant |
|---|---|---:|---:|---:|---|
| **1** | [[Exercices/EX23 - AM Contrats AnTT & SIMD Explicite\|EX23 — Contrats AnTT & SIMD]] | **3,425 ms** | 8,429 ms | **2,46×** | `#![dialect(Rattle)]` : 64 *bounds checks* éliminés par preuve (0 `unsafe`) + `Simd<f64, 4>::exp_faithful()` |
| **2** | [[Exercices/EX21 - AM Multi-Thread Atomiques & Mutex\|EX21 — Multi-Thread & Mutex]] | **11,817 ms** | 22,868 ms | **1,94×** | Exécution native 8 cœurs + futex / atomiques x86-TSO (`417,7×` devant le GIL Python) |
| **3** | [[Exercices/EX05 - Frequence de Mots\|EX05 — Fréquence de Mots]] | **10,771 ms** | 16,335 ms | **1,52×** | Allocateur **Mimalloc** intégré face à `glibc malloc` sur de nombreuses petites allocations |
| **4** | [[Exercices/EX25 - AM Memoire Max RSS & Latence P99\|EX25 — Fragmentation & P99]] | **11,657 ms** | 17,548 ms | **1,51×** | Mimalloc gagne en débit **et** en latence tail (`P50 3,7 / P99 24,7 / Max 325 µs`) |
| **5** | [[Exercices/EX28 - AM ML GNN Creux MCMC & INT4\|EX28 — GNN, MCMC & INT4]] | **5,187 ms** | 6,818 ms | **1,31×** | Maths élémentaires vérifiées inlinées (`ln`/`sqrt`/`cos`/`sin`) + GNN creux & `Q4_0` |

### 🦀 Top 5 des victoires de Rust / LLVM face à Rattle

| Rang | Exercice | Rust (`-O3 LTO`) | Rattle (`proved-o3`) | Gain Rust | Facteur technique déterminant |
|---|---|---:|---:|---:|---|
| **1** | [[Exercices/EX20 - ML CNN 2D & Quantification INT8\|EX20 — CNN 2D + INT8]] | **23,053 ms** | 41,709 ms | **1,81×** | *Loop unswitching / peeling* des bords `padding` sur 7 boucles + SIMD entier `i8 × i8 → i32` |
| **2** | [[Exercices/EX04 - Simulation Monte Carlo Pi\|EX04 — Monte Carlo Pi]] | **19,852 ms** | 31,417 ms | **1,58×** | Ordonnancement ILP LLVM sur chaînes scalaires dépendantes Xorshift64* + `u64 → f64` |
| **3** | [[Exercices/EX12 - ML K-Means++\|EX12 — K-Means++ (D=32)]] | **5,551 ms** | 7,821 ms | **1,41×** | Déroulage multi-accumulateurs LLVM sur réductions flottantes horizontales courtes |
| **4** | [[Exercices/EX26 - AM Polymorphisme dyn & Generiques\|EX26 — dyn & Génériques]] | **10,222 ms** | 13,606 ms | **1,33×** | Monomorphisation systématique Rust vs génériques *Swift-style* & `Box<dyn>` 2 mots |
| **5** | [[Exercices/EX22 - AM Async Coroutines & Pinning\|EX22 — Async & Pinning]] | **2,386 ms** | 3,005 ms | **1,26×** | Micro-optimisation LLVM des 330k commutations `Poll` (mais Rattle reste à `3,27 Mo` vs `3,88 Mo`) |

### 🐍 Profil de Python `3.14.4`
- **Pires écarts (où CPython est dépassé de > 200×)** : `EX21` multi-thread sous GIL (**`417,7×`**), `EX23` SIMD/RBF (**`316,4×`**), `EX14` MLP+Adam (**`281,7×`**), `EX02` MatMul `f64` (**`248,1×`**), `EX15` Transformer Self-Attention (**`223,6×`**).
- **Écarts les plus contenus (< 25×)** : `EX07` arithmétique `u128` (**`8,1×`**, car les `int` Python sont déjà en C multiprécision), `EX25` allocation/fragmentation (**`15,2×`**), `EX05` HashMap/chaînes (**`19,7×`**, `dict`/`str` en C), `EX03` Quicksort (**`23,1×`**).
- **Coût d'exécution hors calcul** : démarrage médian de **`65,6 ms`** (contre `1,09 ms` Rust et `0,84 ms` Rattle).

---

## 4. Empreinte Mémoire (`Max RSS`), Latence Tail (`P99`) & Temps de Compilation

### 🧠 Empreinte mémoire (`Max RSS` isolée via `/usr/bin/time`)
- **Moyenne sur les 28 exercices** : **Rattle `2,45 Mo`** · **Rust `4,15 Mo`** · **Python `16,39 Mo`**.
- **Plancher minimal sans `glibc`** : Rattle atteint **`0,38 Mo`** sur **7 exercices** (`EX04`, `EX06`, `EX07`, `EX08`, `EX10`, `EX21`, `EX26`) — jusqu'à **`38,3×` moins de RAM que Python** (`EX21`) et **`6×` moins que Rust**.
- **Cas extrême coroutines (`EX22`, 20 000 tâches)** : Python **`46,07 Mo`** vs Rust **`3,88 Mo`** vs Rattle **`3,27 Mo`** (**`14,1×` moins que Python**).
- **Seuls 2 exercices où Rust consomme moins de RAM que Rattle** : `EX13` (`2,43` vs `2,87 Mo`, `+0,44 Mo`) et `EX25` (`14,84` vs `18,19 Mo`, `+3,35 Mo`) — coût assumé des *slabs* pré-alloués par **Mimalloc** pour gagner en latence.

### 📈 Latence Tail sous fragmentation lourde (`EX25`, 1 500 ticks + 10 purges)

| Langage | P50 (µs) | P95 (µs) | P99 (µs) | Max (µs) | Max RSS (Mo) |
|---|---:|---:|---:|---:|---:|
| **Python `3.14.4`** | 74,5 | 121,4 | 202,5 | 3 645,1 | 23,64 |
| **Rust (`glibc malloc`)** | 5,9 | 9,5 | 28,0 | 453,7 | **14,84** |
| **Rattle (`Mimalloc`)** | **3,7** | **6,0** | **24,7** | **325,3** | 18,19 |

### ⏱️ Temps de compilation (cache chaud WSL2)

| Scénario | Rust `debug` | Rattle `unproved-o3` | Rust `release` (`-O3 LTO`) | Rattle `proved-o3` (AnTT) |
|---|---:|---:|---:|---:|
| **Rebuild incrémental `EX26`** (~245 lignes) | **0,325 s** | **0,406 s** *(7,6× vs LTO)* | 3,109 s | 9,846 s |
| **Build complet des 28 cibles** | — | — | **4,33 s** | 25,66 s |

*(Le workflow optimal en Rattle consiste à itérer en `unproved-o3` — quasi aussi rapide que `cargo build` debug — puis à lancer `proved-o3` pour certifier le binaire final.)*

---

## 5. Enseignements majeurs & Recommandations pratiques

1. **La preuve formelle `proved-o3` ne dégrade PAS les performances — elle peut même les améliorer** : `28/28` binaires sont prouvés sans preuve manuelle en `#![dialect(Rust)]`, et la compilation *whole-program* associée au mode prouvé permet d'inliner toute la bibliothèque standard (notamment les maths `CORE-MATH`/`Arm` sans `libm`).
2. **Le vrai différenciateur de Rattle s'active en dialecte natif (`#![dialect(Rattle)]`)** : dès que l'on ajoute un contrat `requires` et `Simd<f64, 4>` explicite (`EX23`), on obtient à la fois **zéro *bounds check*, zéro `unsafe` et `2,46×` d'avance sur Rust stable**.
3. **Les faiblesses actuelles de Rattle sont bien localisées** :
   - Optimiseur `-O3` encore en retrait de LLVM sur les *loop peeling/unswitching* 2D à effets de bord (`EX20`), les chaînes scalaires ILP (`EX04`), et les réductions horizontales courtes non vectorisées manuellement (`EX12`, `EX17`).
   - Surcoût de **-25 %** sur du polymorphisme dynamique intensif / génériques *Swift-style* (`EX26`).
   - Limites structurelles pour le ML massif : pas de GPU/CUDA/Metal, pas de `bf16`/`fp8`, pas d'autograd ni de gestionnaire de paquets, et FFI C/BLAS hors du théorème de preuve.

### Matrice de décision issue de LAB-01

| Besoin cible | Choix recommandé | Justification empirique |
|---|---|---|
| **Prototypage rapide, Data Science, orchestration ML GPU** | **Python** *(+ libs C/CUDA)* | Écosystème inégalé ; ne jamais y laisser de boucles chaudes CPU pur (`60×` à `418×` plus lent). |
| **Applications système généralistes, web async, écosystème crates, vision CNN CPU** | **Rust** | Outillage mature (`cargo`), monomorphisation rapide (`EX26`), LLVM excellent en auto-vectorisation (`EX04`, `EX12`, `EX20`). |
| **Inférence ML CPU critique, parseurs adversariaux, composants sécurité sans `glibc`** | **Rattle (`proved-o3`)** | Sûreté mémoire prouvée jusqu'aux octets x86-64, **`2,45 Mo` RAM moyenne**, **`+6 %` global vs Rust**, **`7 – 4` en ML**, `EX23` à `2,46×` et `EX21` à `1,94×`. |

---

## 6. Périmètre couvert & Suites possibles (`LAB-02+`)

- **Couverture LAB-01** : **100 % des 12 secteurs initiaux et des 8 angles morts identifiés sont couverts et mesurés** (voir [[04 - Cartographie des Secteurs & Angles Morts (20 Exercices)|Cartographie complète]]).
- **Seuls terrains hors périmètre CPU mono-machine** (candidats pour de futurs projets) :
  - **Accélération GPU** (`CUDA` / `Triton` / `wgpu` — Python vs Rust, hors portée actuelle de Rattle).
  - **Réseau TCP/HTTP distribué multi-processus** (latence RPC, débit sockets).
  - **Benchmark `zlib` vérifié Rattle (`examples/zlib`) vs `libdeflate` / Rust `flate2` / Python `zlib`**.

---

## 7. Références du projet dans le vault

- [[00 - Dashboard Projet|Dashboard Projet LAB-01]] · [[01 - Exercices.base|Base dynamique (28 exercices + Max RSS)]]
- [[02 - Installation Rattle (WSL2)|Guide d'installation & Bootstrap Rattle (WSL2)]]
- [[03 - Analyse Rattle pour le Machine Learning|Analyse Rattle pour le Machine Learning]]
- [[04 - Cartographie des Secteurs & Angles Morts (20 Exercices)|Cartographie des Secteurs & Résolution des 8 Angles Morts]]
- Données brutes : `Resultats/latest_results.json` · Orchestrateur : `Scripts/run_benchmarks.py`
