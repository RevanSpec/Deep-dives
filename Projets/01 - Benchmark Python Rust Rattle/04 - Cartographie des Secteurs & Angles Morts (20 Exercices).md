---
type: analyse-projet
projet: LAB-01
titre: Cartographie des 20 Secteurs Explorés & Résolution des 8 Angles Morts (28 Exercices)
date_creation: 2026-12-23
date_maj: 2026-12-23
tags:
  - cat/analyse
  - lab
  - cartographie
  - angles-morts
  - methodologie
  - benchmark
---

# 🗺️ Cartographie — 20 Secteurs Explorés & Résolution des 8 Angles Morts (28 Exercices)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[03 - Analyse Rattle pour le Machine Learning|Analyse Rattle & ML]] | [[00 - Dashboard Lab|Dashboard Lab]]

> [!success] Mise à jour — Les 8 angles morts sont désormais couverts (`EX21` → `EX28`) !
> Le banc d'essai **LAB-01** atteint désormais **28 exercices complets (`504` exécutions, `84/84` checksums identiques, `28/28` binaires Rattle prouvés formellement `proved-o3`)** avec mesure isolée de la **RAM pic (`Max RSS`)**, des **latences tail (`P50/P95/P99/Max`)** et des **temps de rebuild incrémental**.
> **Bilan global : Rattle `16` – Rust `12` – Python `0`** (moyenne géométrique **`63,4×`** vs **`59,6×`** face à Python ; `Max RSS` moyen **`2,45 Mo`** Rattle vs **`4,15 Mo`** Rust vs **`16,39 Mo`** Python).

---

## ✅ Partie 1 — Secteurs déjà explorés par les 20 exercices

```mermaid
flowchart TD
    LAB["LAB-01 : 28 Exercices (proved-o3, 504 runs, Max RSS & P99)"]
    LAB --> S1["S1 Fondamentaux (EX01–EX05)"]
    LAB --> S2["S2 Complexes & Cas limites (EX06–EX10)"]
    LAB --> S3["S3 ML Classique & DL (EX11–EX15)"]
    LAB --> S4["S4 ML Avancé & Vision INT8 (EX16–EX20)"]
    LAB --> S5["S5 Les 8 Angles Morts Résolus (EX21–EX28)"]
```

### Matrice de couverture des 20 exercices existants

| Secteur / Ressource stressée | Exercices associés | Ce qui est validé | Vainqueur observé |
|---|---|---|---|
| **1. Boucles serrées & indexation linéaire** | `EX01` (Crible 5M) | Coût d'interprétation bytecode vs accès tableau `u8` avec *bounds checks* | Quasi-égalité Rust / Rattle (`14,8` vs `15,4 ms`) |
| **2. Produits matriciels denses `f64` (`i-k-j`)** | `EX02` (MatMul), `EX14` (MLP), `EX15` (Attention) | Localité cache L1/L2, FMA flottant, ciblage AVX2 natif de Rattle | 🔔 **Rattle** (+20 % à +32 % devant Rust) |
| **3. Tri, partitionnement & arbres spatiaux** | `EX03` (Quicksort), `EX13` (GBDT), `EX18` (KD-Tree 5-NN) | Branchements imprévisibles, *Quickselect* médian, élagage *Branch-and-Bound* | Égalité serrée (±5 %) ; Rattle +6 % sur KD-Tree |
| **4. Chaînes scalaires ALU 64 bits & PRNG** | `EX04` (Monte Carlo Xorshift64*) | Ordonnancement d'instructions scalaires dépendantes + `u64 → f64` | 🦀 **Rust / LLVM** (+56 % devant Rattle) |
| **5. Allocations dynamiques & tables de hachage** | `EX05` (WordFreq), `EX09` (Dijkstra 20k sommets) | Allocateur **Mimalloc** intégré (Rattle) vs `glibc malloc` (Rust) + `hashbrown` | 🔔 **Rattle** (+23 % sur Dijkstra, +67 % sur HashMap) |
| **6. Physique numérique & singularités** | `EX06` (N-Corps 3D) | Pression sur 18 registres `f64`, `sqrt` matériel, quasi-collisions $10^{-7}$ | Égalité parfaite (`7,536` vs `7,540 ms` !) |
| **7. Cryptographie / Entiers 128 bits & bornes `u64::MAX`** | `EX07` (Miller-Rabin + Pollard-Rho) | Multiplication/modulo `u128 % u128`, nombres de Carmichael, plafond $2^{64}-1$ | Égalité parfaite (`17,78` vs `17,86 ms`) |
| **8. Conformité stricte IEEE-754 sous `-O3`** | `EX08` (Mandelbrot + Torture IEEE-754) | `NaN`, `±Inf`, `-0.0`, dénormalisés `5e-324`, somme compensée de Neumaier | Égalité à 1 % (`138,6` vs `140,3 ms`) |
| **9. Récursion massive (pile / ABI) & DP 2D** | `EX10` (14-Reines + Levenshtein 1200²) | >2,5M appels récursifs bitboard + programmation dynamique à 2 lignes | 🔔 **Rattle** légèrement devant (`225,4` vs `227,9 ms`) |
| **10. Transcendantales ML (`exp`, `ln`, `log-sum-exp`)** | `EX11` (LogReg), `EX16` (SVM RBF), `EX19` (HMM Viterbi) | Maths pures vérifiées Rattle (*CORE-MATH/Arm*) sans `libm` C, treillis stochastiques | 🔔 **Rattle** (+15 % à +34 % devant Rust !) |
| **11. Réductions vectorielles courtes (`D = 32..40`)** | `EX12` (K-Means++), `EX17` (PCA / SVD spectrale) | Déroulage multi-accumulateurs des produits scalaires courts | 🦀 **Rust / LLVM** (+21 % sur PCA, +41 % sur K-Means++) |
| **12. Convolutions 2D à pochoir & Quantification `INT8`** | `EX20` (CNN 2D `3×3` + Dense `i8→i32`) | *Loop unswitching* des bords (`padding`) sur 7 boucles imbriquées + SIMD entier `i8` | 🦀 **Rust / LLVM** (+75 % devant Rattle) |

---

## 🕳️ Partie 2 — Les 8 Secteurs Inexplorés (« Angles Morts » actuels)

Malgré leur diversité algorithmique, **les 20 exercices actuels partagent un même cadre d'exécution** :
> **Mono-thread · En mémoire pure (zéro I/O disque/réseau) · Synchrone · Écrit en `#![dialect(Rust)]` · Sans SIMD explicite · Chronométré uniquement en temps médian CPU.**

Voici les **8 angles morts majeurs** à couvrir pour obtenir un banc d'essai exhaustif sans zone d'ombre :

### 1. 🧵 Parallélisme Multi-Thread, Atomiques & Contention (`std::thread`, `Arc`, `Mutex`)
- **Pourquoi c'est un angle mort critique** : Tous nos tests utilisent **1 seul cœur** sur les 12 threads disponibles. Or :
  - Rattle introduit des **verrous à niveaux prouvés sans interblocage (`Mutex<T, Leveled>`)** et traite les atomiques `Relaxed` comme `Acquire/Release` (modèle mémoire formel x86-TSO).
  - Python 3.13/3.14 dispose d'un mode expérimental *free-threaded* (sans GIL) face au GIL classique, et Rust brille avec `std::thread::scope` / `rayon`.
- **Tests recommandés** : *Work-stealing* / Map-Reduce parallèle (ex. Ray Tracer multi-thread ou Random Forest parallèle), file *lock-free* / `Mutex` sous haute contention sur 10 threads.

### 2. ⚡ Asynchronisme, Coroutines & Ordonnanceurs (`async` / `await` & Pinning)
- **Pourquoi c'est un angle mort critique** : Rattle modifie profondément le modèle de Rust en intégrant le *pinning* dans le langage (`&pin mut T` au lieu du wrapper `Pin<&mut T>`) avec un exécuteur de `Future` formellement prouvé.
- **Tests recommandés** : Fan-out / fan-in de `100 000` tâches `async` avec annulation et *yields* en chaîne (`asyncio` Python vs exécuteur `Future` Rust vs exécuteur `async` Rattle).

### 3. 🎛️ Rattle « Pur » avec Contrats `requires` / `ensures` & SIMD Explicite (`Simd<T, N>`)
- **Pourquoi c'est un angle mort critique** : Nos 20 scripts Rattle utilisent `#![dialect(Rust)]` (qui conserve les *bounds checks* dynamiques et compte sur l'auto-vectorisation). On n'a donc pas encore mesuré **l'atout différenciant n°1 de Rattle** :
  1. Éliminer 100 % des vérifications de bornes à la compilation grâce aux contrats AnTT (`requires { idx < length self.now }`) **sans bloc `unsafe` non vérifié** !
  2. Utiliser `core::simd::Simd<f64, 4>` et `.exp_faithful()` explicitement sur `EX12 (K-Means++)` et `EX20 (CNN INT8)` pour vérifier si l'écart de -29 % / -43 % face à LLVM disparaît !

### 4. 💾 Entrées/Sorties Système, Fichiers, Syscalls Linux & Sérialisation (Disque / Réseau)
- **Pourquoi c'est un angle mort critique** : Rattle tourne **sans `glibc`**, avec des wrappers directs autour des appels système Linux (`os::linux`), et **ne supporte ni `mmap` ni `io_uring`** (voir `GUIDE.md#what-is-missing`).
- **Tests recommandés** :
  - Lecture/écriture streaming & parsing CSV/JSONL d'un fichier de `500 Mo`.
  - Compression / décompression **`DEFLATE / zlib`** en mémoire et sur flux (Anthropic affirme que son `zlib` vérifié en Rattle bat `libdeflate` de `1,5×` — le tester dans notre Lab face aux crates Rust `flate2`/`zune-inflate` et au `zlib` C de Python serait passionnant !).
  - Échange client/serveur TCP loopback (`std::net`).

### 5. 🧠 Empreinte Mémoire (`Max RSS`), Fragmentation du Tas & Latence Tail (`P99` / `P99.9`)
- **Pourquoi c'est un angle mort critique** : Nous mesurons la **médiane** en millisecondes, mais pas :
  - La **consommation RAM pic (`Max RSS`)** (souvent 5× à 20× supérieure en Python),
  - Les **pics de latence `P99` / `P99.9`** dus au Garbage Collector générationnel de Python vs désallocations massives `Drop` en Rust vs **Mimalloc** en Rattle,
  - La résistance à la fragmentation mémoire (graphes dynamiques à millions d'allocations/libérations de tailles hétérogènes, compteurs de références `Rc` / `Arc`).

### 6. 🧩 Génériques à la Swift, Polymorphisme Dynamique (`Box<dyn Trait>`) & Vitesse de Compilation
- **Pourquoi c'est un angle mort critique** :
  - Contrairement à Rust qui monomorphise systématiquement chaque type générique, **Rattle compile les génériques à la manière de Swift** (dictionnaires de témoins passés à l'exécution + spécialisation opportuniste en `-O3`) et représente `&dyn Trait` comme une structure de bibliothèque à deux mots. Si la spécialisation échoue sur une hiérarchie complexe de traits, quel est le coût runtime face à Rust ?
  - Mesurer formellement la **vitesse de compilation incrémentale** (`< 100 ms` visés par Anthropic en `--unproved --incremental` vs `cargo check`/`build` vs temps de preuve AnTT en fonction de la taille du code).

### 7. 🛡️ Robustesse Sécurité, Gestion d'Erreurs (`Result` / Panics) & Coût de la Frontière FFI
- **Pourquoi c'est un angle mort critique** :
  - Chemins d'erreurs denses (`Result<T, E>` avec opérateur `?` intensif — Rattle compile `panic = abort` sans tables d'unwinding DWARF, contrairement au `unwind` par défaut de Rust).
  - Parsers binaires adversariaux sur entrées corrompues / fuzzées (UTF-8 invalide, varints tronqués, paquets malformés).

### 8. 🤖 Angles morts spécifiques restants en Machine Learning (au-delà des 10 algos `EX11`–`EX20`)
Avec `EX11`→`EX20`, **10 grandes familles ML** sont couvertes, mais il reste 4 créneaux ML distincts si l'on veut une couverture ML à 360° :
1. **Forêts parallèles & Bagging multi-thread** (*Random Forest* / *ExtraTrees* sur 10 threads — croise ML + angle mort multi-thread).
2. **Graph Neural Networks / Message Passing creux (SpMM CSR)** : multiplication matrice creuse × matrice dense (PageRank / GCN), très différente des matrices denses `EX14`/`EX15` et de Dijkstra `EX09`.
3. **Inférence Bayésienne / Échantillonnage MCMC (Hamiltonian Monte Carlo ou Gibbs Sampling)** : chaînes stochastiques longues avec rejet Metropolis-Hastings.
4. **Rétropropagation sur Convolutions ou Séquences (BPTT / Conv2D Backward) & Quantification extrême (`INT4` bit-packing)** : manipulation bit-à-bit de poids packés 4 bits pour LLM local CPU.

---

## 🎯 Bilan empirique de la Série 5 — Les 8 Angles Morts Désormais Comblés (`EX21` → `EX28`)

| # | Angle mort initial | Exercice dédié | Python | Rust (`-O3 LTO`) | Rattle (`proved-o3`) | Ratio Rt/Rs | Verdict empirique |
|---|---|---|---:|---:|---:|---:|---|
| **1** | Multi-thread, atomiques & verrous | [[Exercices/EX21 - AM Multi-Thread Atomiques & Mutex\|EX21]] | 4 935.4 ms *(14,6 Mo)* | 22.87 ms *(2,28 Mo)* | **11.82 ms** *(0,38 Mo)* | **1.94×** | 🔔 **Rattle écrase le GIL (`417,7×`) et devance Rust de +94 %** sous contention `Mutex` futex + atomiques x86-TSO |
| **2** | Async, coroutines & `&pin mut` | [[Exercices/EX22 - AM Async Coroutines & Pinning\|EX22]] | 410.9 ms *(46,1 Mo)* | **2.39 ms** *(3,88 Mo)* | 3.01 ms *(3,27 Mo)* | **0.79×** | 🦀 **Rust** légèrement plus rapide sur 330k `Poll` ; Rattle consomme **14× moins de RAM que Python `asyncio`** |
| **3** | Rattle Pur (`requires`) & `Simd<f64, 4>` | [[Exercices/EX23 - AM Contrats AnTT & SIMD Explicite\|EX23]] | 1 083.8 ms *(12,7 Mo)* | 8.43 ms *(3,34 Mo)* | **3.43 ms** *(0,65 Mo)* | **2.46×** | 🔔 **Victoire décisive Rattle (+146 %)** : 64 *bounds checks* éliminés par preuve AnTT (0 `unsafe`) + `.exp_faithful()` |
| **4** | OS I/O Linux sans `glibc` & LZ77 | [[Exercices/EX24 - AM OS IO Disque & Compression LZ77\|EX24]] | 601.5 ms *(16,3 Mo)* | **17.60 ms** *(4,82 Mo)* | 17.87 ms *(2,88 Mo)* | **0.98×** | ⚖️ **Quasi-égalité parfaite** : les syscalls `os::linux` sans `glibc` font jeu égal avec `libc` avec **-40 % de RAM** |
| **5** | Mémoire `Max RSS`, fragmentation & `P99` | [[Exercices/EX25 - AM Memoire Max RSS & Latence P99\|EX25]] | 177.5 ms *(P99 202 µs)* | 17.55 ms *(P99 28,0 µs)* | **11.66 ms** *(P99 24,7 µs)* | **1.51×** | 🔔 **Mimalloc Rattle gagne sur toute la courbe** (`Max 325 µs` vs `454 µs` Rust vs `3 645 µs` Python) pour `+3,3 Mo` de slabs |
| **6** | `Box<dyn>`, génériques Swift & build | [[Exercices/EX26 - AM Polymorphisme dyn & Generiques\|EX26]] | 643.4 ms *(11,0 Mo)* | **10.22 ms** *(2,18 Mo)* | 13.61 ms *(0,38 Mo)* | **0.75×** | 🦀 **Hypothèse confirmée** : -25 % runtime face à la monomorphisation Rust, mais rebuild `unproved-o3` en **`0,41 s`** (vs `3,11 s` Rust LTO) |
| **7** | `Result`/`?`, `panic=abort` & fuzzing | [[Exercices/EX27 - AM Gestion Erreurs & Parseur Adversarial\|EX27]] | 636.7 ms *(20,8 Mo)* | 6.70 ms *(12,40 Mo)* | **6.27 ms** *(11,55 Mo)* | **1.07×** | 🔔 **Rattle devant Rust (+7 %) et `101,6×` devant `try`/`except` Python** sur 50 % de trames corrompues |
| **8** | Dernières niches ML (GNN, MCMC, `INT4`) | [[Exercices/EX28 - AM ML GNN Creux MCMC & INT4\|EX28]] | 532.9 ms *(16,9 Mo)* | 6.82 ms *(4,36 Mo)* | **5.19 ms** *(1,65 Mo)* | **1.31×** | 🔔 **Rattle domine (+31 %)** sur l'ensemble GNN creux CSR + MCMC Bayésien + GEMV `INT4` bit-packé |

> [!note] Ce qu'il reste au-delà du cadre CPU mono-machine (horizons futurs `LAB-02+`)
> Avec 28 exercices, la couverture **CPU / système / compilateur / mémoire / ML sur machine Linux x86-64** est désormais sans angle mort majeur. Les seuls terrains extérieurs au périmètre de `LAB-01` relèvent de projets distincts : **accélération GPU (`CUDA`/`Triton`/`wgpu`, hors portée actuelle de Rattle)**, **réseau TCP/HTTP distribué multi-processus**, et **comparatif `zlib` vérifié Rattle (`examples/zlib` avec assembleur AVX-512 vérifié) face à `libdeflate` / Rust `flate2`**.
