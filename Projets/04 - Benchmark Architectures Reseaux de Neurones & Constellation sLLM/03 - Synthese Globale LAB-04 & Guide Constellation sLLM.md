---
type: analyse-globale
projet: LAB-04
titre: Synthèse Globale LAB-04 & Guide d'Architecture Constellation sLLM
date_creation: 2026-12-29
date_maj: 2026-12-31
statut: termine
tags:
  - cat/analyse
  - lab
  - lab04
  - constellation-sllm
  - reseaux-neurones
---

# 🧠 Synthèse Globale LAB-04 — Architectures de Réseaux de Neurones & Guide Constellation sLLM

← [[00 - Dashboard Projet|Dashboard LAB-04]] | [[02 - Cartographie & Protocole LAB-04|Cartographie & Protocole]] | [[Synthese - LAB-04 - i5-10600KF + RTX 3070 + 32 Go DDR4|Fiche i5-10600KF]] | [[Synthese - LAB-04 - i7-13700H + RTX A1000 + 32 Go DDR5|Fiche i7-13700H]] | [[00 - Dashboard Lab|Dashboard Lab]]

> [!summary] Verdict Exécutif — `24` Architectures × `3` Langages × **`2` Machines** (`1 728` exécutions · `48/48` validées & **`24/24` prouvées `proved-o3` sur les 2 plateformes**)
> Exécuté en conditions réelles (`8T` MT + `1T` référence, zéro framework DL externe) sur **`Intel Core i5-10600KF` DDR4 (WSL2 `Ubuntu-26.04`)** **et** **`Intel Core i7-13700H` DDR5 (Fedora 44 Linux natif)** :
>
> - **Victoires calcul pur `MT` (`8T`, `24` archis)** : `i5` → **Rust `10` · Python+ `8` · Rattle `6`** | `i7` → **Rust `12` · Python+ `8` · Rattle `4`** — *sur les deux machines, le natif remporte **`16 / 24`** et aucun langage ne domine uniformément toutes les familles.*
> - **Temps cumulé calcul `MT` (24 exos)** : `i5` → **Rattle `8 415 ms`** · **Rust `8 535 ms`** vs `Python+` `14 286 ms` | `i7` → **Rust `3 086 ms`** · **Rattle `3 605 ms`** vs `Python+` `4 173 ms` (`2,3×` à `3,4×` plus rapide sur `i7` DDR5 Fedora 44).
> - **Temps cumulé réel `Wall` (boot inclus)** : `i5` → **Rattle `8 620 ms`** (`8,5 ms` boot) / `Rust 8 753 ms` vs `Python+` **`40 410 ms`** (`1 089 ms` boot) | `i7` → **Rust `3 254 ms`** / **Rattle `3 737 ms`** (**`5,5 ms` boot**) vs `Python+` **`12 278 ms`** (`338 ms` boot).
> - **Latence Streaming `B=1` `P99` & Sobriété `Max RSS`** : le natif remporte **`19/24` (`i5`) et `18/24` (`i7`)** des `P99` (`Rust 13/10`, `Rattle 6/8`) ; **Rattle** remporte **`18/24` RAM sur les deux machines** (`15,44 / 15,32 Mo` moy., plancher `0,83 / 0,79 Mo`) contre `16,74 / 16,14 Mo` Rust et **`177,4 / 176,8 Mo`** `Python+` (`11,5×` plus gourmand).
> - **Constellation sLLM bout-en-bout (`EX24`, 6 micro-modèles)** : **Rust `62,2 ms` (`i5`) / `34,7 ms` (`i7`)** et **Rattle `74,5 ms` (`i5`) / `41,9 ms` (`i7`, meilleur `P99 1 103 µs`)** écrasent `Python+` (`460,9 / 211,1 ms`) d'un facteur **`5,0×` à `7,4×`**. Le **même découpage hybride `Rust + Rattle`** (`Rattle` sur `BitNet`, `Mamba S6` & `Vérif`) atteint **`33,15 ms` (`i5`, `8,98×`)** et **`16,77 ms` (`i7`, `7,32×`)** en streaming !

![[Assets/lab04_architectures_24_overview.png]]

---

## 1. Bilan Quantitatif Global (`MT` vs `1T` vs `B=1 P99` vs `Max RSS`)

| Métrique globale (`24` architectures validées `100 %`) | `Python+` (`NumPy/SciPy/Numba`) | `Rust` (`AVX2/FMA + Rayon`) | `Rattle` (`proved-o3`, `0 unsafe`) | Lecture clé |
|---|---:|---:|---:|---|
| **Victoires Calcul `MT` (`8T`)** | 8 / 24 | **10 / 24** | 6 / 24 | Spécialisation forte par famille d'architecture |
| **Victoires Calcul `1T` (référence)** | **12 / 24** | 9 / 24 | 3 / 24 | OpenBLAS `1T` évite la contention sur GEMM denses |
| **Moyenne géométrique `MT` vs `Py+`** | 1,000× | **1,714×** | 1,696× | Quand `Py+` perd (graphes, SSM, BitNet, ODE), il perd de `3×` à `10×` |
| **Moyenne géométrique `1T` vs `Py+`** | 1,000× | **1,473×** | 1,358× | Même en `1T`, le natif reste `+36 %` à `+47 %` plus rapide en GM |
| **Temps cumulé calcul `MT` (`24` exos)** | 14 285,9 ms | 8 534,9 ms | **8 414,7 ms** | Rattle réalise le meilleur temps cumulé global `MT` |
| **Temps cumulé `Wall` `MT` (boot inclus)** | 40 410,4 ms | 8 753,3 ms | **8 619,5 ms** | Taxe d'import `Python+` : `26,1 s` perdues sur 24 processus |
| **Victoires Streaming `B=1` `P99` (`MT`)** | 5 / 24 | **13 / 24** | 6 / 24 | Natif (`Rust` + `Rattle`) gagne **`19 / 24`** en `MT` et **`21 / 24`** en `1T` |
| **Accélération GM `B=1` `P99` (`MT`)** | 1,000× | **2,232×** | 1,959× | Zéro overhead d'interpréteur sur les micro-requêtes |
| **Démarrage moyen (`Cold Boot`)** | 1 088,5 ms | 9,1 ms | **8,5 ms** | **`128×`** plus rapide au démarrage en Rattle/Rust |
| **Victoires Mémoire `Max RSS` (`MT`)** | 0 / 24 | 6 / 24 | **18 / 24** | Mimalloc + absence `glibc` = sobriété imbattable |
| **Empreinte RAM moyenne `Max RSS`** | 177,44 Mo | 16,74 Mo | **15,44 Mo** | **`11,5×`** moins de RAM en Rattle (`0,83 Mo` min vs `158,2 Mo` min `Py+`) |

---

## 2. Profil par Famille (`F1` → `F8`) : Quelle Architecture pour Quel Langage et *POURQUOI* ?

![[Assets/lab04_constellation_sllm_hybrid.png]]

| Famille | Exos | Victoires `MT` (`Py+` / `Rs` / `Rt`) | GM `Rust` vs `Py+` | GM `Rattle` vs `Py+` | Meilleur langage & **cause micro-architecturale** |
|---|---:|---|---:|---:|---|
| **F1 — Denses & Représentations** | 4 | **3** / 1 / 0 | 0,73× | 0,76× | **`Python+`** en batch/train (OpenBLAS SGEMM), **sauf `EX03 KAN`** (B-splines non-BLAS : **Rust `3,0×`**, `P99 5,8 µs`) et **`B=1 P99`** (Rust `EX02 16,3 µs`, Rattle `EX04 75,4 µs`, `0,83 Mo` RAM). |
| **F2 — Convolutions & Spatial** | 3 | 0 / **3** / 0 | **1,99×** | 1,45× | **`Rust`** `3/3` (`EX05 TCN` `4,0×`, `EX06 ConvNeXt` `1,52×`, `EX07 U-Net` `1,30×`). Les stencils dilatés/depthwise et skip-connections sont mal vectorisés par NumPy et profitent de LLVM + Rayon. Rattle colle à Rust sur `EX05` (`254,0 ms`) et `EX06` (`394,8 ms`), mais peine sur le double stencil 3×3 dense d'`EX07` (`1 081 ms`). |
| **F3 — Récurrents & État `O(1)`** | 3 | **2** / 1 / 0 | 0,68× | 0,68× | **`Python+`** en batch/BPTT sur `EX09 LSTM` et `EX10 RWKV` (grosses projections de portes `4H×H` qui rentrent en SGEMM BLAS sur `B=16`), mais **`Rust` gagne `EX08 GRU`** (`324 ms`) et le natif gagne la **latence `B=1 P99`** sur `EX08` (`Rattle 3,07 ms` vs `Py+ 6,52 ms`), `EX09` (`Rust 5,19 ms` vs `6,80 ms`) et `EX10 1T` (`Rattle 869 µs`). |
| **F4 — State Space & Long Contexte** | 2 | **1** / 0 / **1** | 1,96× | **2,37×** | **Clivage spectaculaire** : **`Rattle proved-o3` écrase `EX11 Mamba S6`** (`459 ms MT` / **`327,6 ms 1T`**, **`8,8 Mo` RAM**) grâce au scan sélectif `Simd<f32, 8>` + `StdFloat::exp` là où `Python+ MT` s'effondre à **`3 797 ms`** (`8,3×` plus lent par contention OpenBLAS/Numba). À l'inverse, **`Python+` gagne `EX12 Hyena FFT`** (`975 ms`) grâce à `PocketFFT` C optimisé (mais `Rattle` bat `Rust` en Radix-2 maison : `1 437` vs `1 886 ms`). |
| **F5 — Transformers & Routage** | 4 | 1 / 1 / **2** | 1,18× | **1,24×** | **`Rattle proved-o3` remporte `EX13 Encodeur + LoRA`** (`875,7 ms` vs `954 ms` Rust et `1 256 ms` `Py+`) et **`EX16 Perceiver IO`** (`334,4 ms` vs `343,6 ms` Rust et `534,9 ms` `Py+`), plus le **`B=1 P99` du Décodeur GQA `EX14`** (`1 071 µs` vs `1 632 µs` `Py+`). **`Rust` gagne `EX15 Sparse MoE`** (`292,2 ms`, dispatch dynamique par buckets). `Python+` garde une courte tête sur `EX14` global (`237 ms` vs `254 ms` Rattle) via le fine-tuning LoRA batched. |
| **F6 — Graphes & Relationnel** | 2 | 0 / **1** / **1** | **5,56×** | **5,39×** | **Domination absolue du natif** : **`Rust` gagne `EX17 GNN CSR + Backprop`** (`165,1 ms`, `5,15×` vs `Py+`, **`B=1 P99 12,9 µs`**) et **`Rattle` gagne `EX18 GAT 4-Head`** (`40,6 ms`, **`6,68×`** vs `Py+`, **`3,21 Mo` RAM**). Les accès mémoire irréguliers `CSR` + softmax par voisinage brisent OpenBLAS et causent une contention sévère `Numba + OpenBLAS` en `MT`. |
| **F7 — Edge, Quantifié & Spécialisés** | 5 | 1 / **2** / **2** | 3,19× | **3,34×** | **Terrain de prédilection du natif** : **`Rattle` gagne `EX19 BitNet 1.58b / Q4_0`** (`249,8 ms`, **`3,81×`** vs `Py+`, **`2,32 Mo` RAM** — dépaquetage `Simd<f32, 8>` sans `unsafe`) et **`EX21 Flow Matching`** (`273,2 ms MT`, `3,1×` vs `Py+`, `P99 2,49 ms` vs `26,2 ms` !). **`Rust` écrase `EX22 Neural ODE LTC`** (`23,4 ms`, **`8,2×`** vs `Py+`) et **`EX23 NTM Mémoire`** (`6,44 ms`, **`5,3×`** vs `Py+`). Égalité `MT` sur **`EX20 SNN LIF`** (`37,9 / 38,5 / 39,6 ms`, mais **`Rattle` gagne `1T` à `68,5 ms`** et consomme `119×` moins de RAM). |
| **F8 — Constellation sLLM (`EX24`)** | 1 | 0 / **1** / 0 | **7,42×** | **6,19×** | **Preuve finale bout-en-bout** : en orchestrant 6 micro-modèles hétérogènes, **`Rust` (`62,15 ms`, `2 575 req/s`, `8,1 Mo` RAM)** et **`Rattle` (`74,51 ms`, `2 147 req/s`, `5,7 Mo` RAM)** pulvérisent `Python+` (`460,85 ms`, `347 req/s`, `178,7 Mo` RAM). |

---

## 3. Les 6 Lois Micro-Architecturales Découvertes par LAB-04

> [!important] Loi #1 — Frontière BLAS / Non-BLAS : OpenBLAS ne protège `Python+` que sur les GEMM denses larges
> Dès que l'intensité arithmétique sort d'un gros `SGEMM` dense (`EX03 KAN`, `EX05 TCN`, `EX11 Mamba`, `EX15 MoE`, `EX17/18 GNN/GAT`, `EX19 BitNet/Q4_0`, `EX22 Neural ODE`, `EX23 NTM`), `Python+` bascule en boucles Numba ou en appels Python/NumPy répétés et perd **`2×` à `10×`**. En revanche, sur les matrices denses pures en batch/training (`EX01 ResMLP`, `EX02 VAE`, `EX04 Hopfield`, `EX09 LSTM`, `EX10 RWKV`, `EX14 LoRA`) ou les bibliothèques C ultra-spécialisées (`EX12 PocketFFT`), `Python+` reste très compétitif en débit brut — **au prix de `177 Mo` de RAM et `1,1 s` de démarrage**.

> [!warning] Loi #2 — Piège de la Contention Multi-Thread (`OpenBLAS` × `Numba`) en `Python+`
> Sur plusieurs architectures hybrides mêlant boucles Numba parallèles et projections NumPy/OpenBLAS (`EX11 Mamba`: `3 797 ms MT` vs `452 ms 1T` ! `EX17 GNN`: `851 ms MT` vs `121 ms 1T` ! `EX18 GAT`: `271 ms MT` vs `108 ms 1T` ! `EX06 ConvNeXt`: `586 ms MT` vs `378 ms 1T`), activer 8 threads dans `Python+` **ralentit l'exécution de `1,5×` à `8,4×`** à cause de l'oversubscription entre les pools de threads OpenBLAS et Numba/TBB. À l'inverse, `Rust` (pool global `Rayon` unique) et `Rattle` (`std::thread::scope` explicite) gardent un comportement maîtrisé.

> [!tip] Loi #3 — `Rattle proved-o3` brille sur le SIMD explicite sûr (`Simd<f32, 8>` + `StdFloat`), le Bit-Packing et la Sobriété RAM
> Sans une seule ligne `unsafe` et avec preuve formelle complète jusqu'aux octets x86-64, **Rattle devance à la fois `Python+` et `Rust`** sur :
> - **`EX19` BitNet 1.58-bit & `Q4_0`** (`249,8 ms` vs `287,5 ms` Rust, **`2,32 Mo` RAM**),
> - **`EX11` Mamba S6** (`327,6 ms 1T` / `459 ms MT` vs `470 / 510 ms` Rust, grâce à `StdFloat::exp` vectorisé sur `Simd<f32, 8>`),
> - **`EX13` Transformer Encodeur** (`875,7 ms`), **`EX16` Perceiver IO** (`334,4 ms`), **`EX18` GAT** (`40,6 ms`, **`3,21 Mo` RAM**), **`EX21` Flow Matching** (`273,2 ms`).
>
> **Limite mesurée de Rattle** : l'absence de *thread pool* persistant (`Rayon`) oblige à utiliser `std::thread::scope` (création/destruction de threads OS à chaque barrière) — visible lorsque les grains parallèles sont très fins (`EX11` MT `459 ms` > `1T 328 ms`) — et son optimiseur boucle moins agressivement les doubles stencils 2D (`EX07 U-Net` `1 082 ms` vs `431 ms` Rust).

> [!note] Loi #4 — `Rust` est le Roi du Streaming `B=1` (`P99`), des Graphes, du Convolutif, du Routage Dynamique et de l'Orchestration
> Grâce à `-C target-cpu=native` (AVX2 + FMA matériel), à `Rayon` (*work-stealing* à très faible latence) et au zéro-allocation sur pile, **Rust** domine la latence critique **`B=1 P99` (`13/24` MT et `13/24` 1T, GM `2,23×`)**, les **convolutions (`3/3`)**, le **Sparse MoE (`EX15`)**, le **GNN avec backprop (`EX17`, `12,9 µs` par ego-graphe)**, les **Neural ODE (`EX22`, `8,2×`)**, la **NTM (`EX23`, `5,3×`)** et l'orchestration concurrente multi-modèles (**`EX24`, `62,15 ms`**, `2 575 req/s`).

> [!caution] Loi #5 — Entraînement (`Backprop` / `BPTT` / `LoRA`) vs Inférence : deux métiers distincts
> Sur les **12 exercices comportant de l'entraînement** (`EX01–03, 05–06, 08–09, 13–15, 17, 21`) :
> - `Python+` remporte le temps `train_ms` sur les 6 modèles purement GEMM-denses (`EX01`, `EX02`, `EX08`, `EX09`, `EX14 LoRA`, `EX21` batch train),
> - `Rust` / `Rattle` remportent le temps `train_ms` sur les 5 modèles structurés/creux (`EX03 KAN`, `EX05 TCN`, `EX06 ConvNeXt`, `EX13 Encodeur LoRA`, `EX17 GNN CSR^T`) et font quasi-jeu égal sur `EX15 MoE` (`192` vs `185 ms`).
> **Conséquence** : on entraîne hors-ligne en `Python+` (ou PyTorch GPU pour les gros modèles) et on **déploie l'inférence de la Constellation en `Rust` / `Rattle`**.

> [!abstract] Loi #6 — L'Économie de RAM & de Cold-Boot tranche définitivement pour les Constellations Multi-Modèles
> Une constellation réaliste déploie **6 à 15 micro-modèles spécialisés** :
> - En **`Python+`** (processus isolés) : `10 × 177 Mo ≈ 1,77 Go` RAM de pur runtime (hors poids !) + `~11 s` de démarrage cumulé.
> - En **`Rust`** : `10 × 16,7 Mo ≈ 167 Mo` RAM + `< 0,1 s` de démarrage.
> - En **`Rattle proved-o3`** : `10 × 15,4 Mo ≈ 154 Mo` RAM (et `< 25 Mo` pour 10 petits routeurs/BitNet/GAT !) + **`85 ms` de démarrage** + **garantie mathématique zéro débordement / zéro `use-after-free`**.

---

## 4. Analyse Empirique de la Constellation sLLM (`EX24`) : Monolithique vs Hybride Polyglotte

Dans `EX24`, 32 requêtes hétérogènes traversent réellement **7 étages / 6 architectures** (Encodeur Transformer → Routeur ResMLP → Dispatch dynamique vers BitNet 1.58b / Mamba S6 / GNN CSR / Décodeur GQA+RoPE+KV → Vérifieur MLP) en mode streaming `B=1`, suivis de `4 × 32 = 128` requêtes concurrentes :

| Étage de la Constellation (`32` requêtes `B=1`) | Architecture | `Python+` (ms) | `Rust` (ms) | `Rattle` (ms) | Gagnant étage | Gain vs `Py+` |
|---|---|---:|---:|---:|---|---:|
| **1. Encodeur Sémantique** | Transformer Encodeur 2L (`D=128`) | 121,39 | **10,79** | 14,67 | **Rust** | **11,2×** |
| **2. Routeur d'Intention** | ResMLP 2 blocs → 4 experts | 8,54 | **0,65** | 1,08 | **Rust** | **13,2×** |
| **3. Spécialiste 0 (Q&A Structuré)** | **BitNet 1.58-bit** bit-packé | 13,09 | 1,14 | **0,94** | **Rattle `proved-o3`** | **13,9×** |
| **4. Spécialiste 1 (Long Contexte)** | **Mamba Selective SSM S6** | 83,45 | 15,67 | **14,83** | **Rattle `proved-o3`** | **5,6×** |
| **5. Spécialiste 2 (KG-RAG / AST)** | **GNN GraphSAGE CSR** 2-hop | 9,79 | **0,37** | 0,47 | **Rust** | **26,6×** |
| **6. Spécialiste 3 (Génératif)** | **Décodeur GQA + RoPE + KV-Cache** | 57,71 | **5,48** | 8,23 | **Rust** | **10,5×** |
| **7. Vérifieur / Garde-fou** | MLP de cohérence + confiance | 3,83 | **0,09** | 0,14 | **Rust** | **43,0×** |
| **TOTAL STREAMING (`32` req. `B=1`)** | **100 % Monolithique** | `297,79 ms` | **`34,18 ms`** | `40,35 ms` | **Rust** (`8,71×`) | — |
| **TOTAL STREAMING HYBRIDE IDÉAL** | **Rust (5 étages) + Rattle (BitNet & Mamba)** | — | — | — | **`33,15 ms`** | **`8,98×` (`-3,0 %` vs Rust)** |
| **Batch Concurrent `MT` (`128` req.)** | `8` threads parallèles | `156,72 ms` | **`27,44 ms`** | `34,15 ms` | **Rust** | **5,71×** |
| **Total `EX24` `MT` (Stream + Batch)** | **Débit global (`req/s`)** | `460,85 ms` (`347/s`) | **`62,15 ms` (`2 575/s`)** | `74,51 ms` (`2 147/s`) | **Rust** (`7,42×`) | — |
| **Mémoire `Max RSS` / `Cold Boot`** | Ressources système | `178,7 Mo` / `1 064 ms` | `8,1 Mo` / `7,8 ms` | **`5,7 Mo` / `7,1 ms`** | **Rattle** | **`31×` RAM / `150×` boot** |

> [!check] Confirmation Cross-Machine (`i7-13700H DDR5` Fedora 44 natif — [[Synthese - LAB-04 - i7-13700H + RTX A1000 + 32 Go DDR5|Fiche complète]])
> Sur Linux natif (`14C/20T` DDR5), le *thrashing* WSL2 `OpenBLAS × Numba` disparaît (`EX11 Mamba` `32,4×` plus vite en `Py+`, `EX17 GNN` `17,5×`, `EX18 GAT` `14,1×`), mais **le verdict structurel reste rigoureusement identique** :
> - **Natifs `16 / 24` en `MT`** (`Rust 12 · Rattle 4` vs `Py+ 8`, `5/5` sur F7 et `4/4` sur F5 Transformers !), **cumul `Wall`** `3,25 s` Rust / `3,74 s` Rattle (`boot 5,5 ms`) vs `12,28 s` `Py+`, **RAM** `15,3 Mo` Rattle (`18/24`) vs `176,8 Mo` `Py+`.
> - **`EX24` Constellation sLLM** : `Rust 34,70 ms` (`4 611 req/s`, `7,8 Mo`) · `Rattle 41,88 ms` (**meilleur `P99 1 103 µs`**, `5,5 Mo`) vs `Python+ 211,07 ms` (`180,9 Mo`) — et **exactement le même découpage hybride `Rust + Rattle` (`BitNet 0,48 ms` + `Mamba 6,78 ms` + `Vérif 0,046 ms` en Rattle)** obtient le meilleur temps streaming absolu : **`16,77 ms`** (**`7,32×`** vs `Py+`, `-10,4 %` sous le tout-Rust !).

---

## 5. Guide d'Architecture Actionnable — Affectation des Langages pour votre Constellation sLLM

```mermaid
flowchart TD
    IN["Requête Utilisateur (Texte / Code / Flux)"] --> ENC["1. Encodeur Sémantique (BERT/MiniLM)\nRust / Rattle proved-o3 · ~300 µs"]
    ENC --> RTR["2. Routeur d'Intention (ResMLP / Hopfield)\nRust ou Rattle (0,8-3 Mo RAM · <80 µs P99)"]
    RTR -->|"Q&A rapide / JSON / Edge"| S0["Spéc. BitNet 1.58-bit / INT4 Q4_0\nRECOMMANDÉ : Rattle proved-o3 (2,3 Mo RAM, 0 unsafe)"]
    RTR -->|"Logs / Documents longs"| S1["Spéc. Mamba S6 SSM / RWKV\nRECOMMANDÉ : Rattle proved-o3 (Simd exp, 8,8 Mo)"]
    RTR -->|"KG-RAG / AST Code / Liens"| S2["Spéc. GNN GraphSAGE / GAT CSR\nRECOMMANDÉ : Rust (GNN 12,9 µs) ou Rattle (GAT 3,2 Mo)"]
    RTR -->|"Raisonnement & Génération"| S3["Spéc. Décodeur GQA + RoPE + KV-Cache / MoE\nRECOMMANDÉ : Rust (orchestration Rayon) + CUDA si GPU"]
    RTR -->|"Audio / Vision / Capteurs"| S4["Spéc. TCN / ConvNeXt / Neural ODE / SNN\nRECOMMANDÉ : Rust (TCN/CNN/ODE) ou Rattle (SNN garde-fou)"]
    S0 & S1 & S2 & S3 & S4 --> MEM["Mémoire Épisodique (NTM / Hopfield)\nRECOMMANDÉ : Rust (6,4 ms) / Rattle (0,8-2,2 Mo)"]
    MEM --> VER["Vérifieur / Garde-fou Critique (SNN / MLP)\nRECOMMANDÉ : Rattle proved-o3 (preuve formelle sécurité)"]
    OFF["Entraînement / Fine-tuning LoRA / Distillation & FFT Hyena\nRECOMMANDÉ : Python+ (NumPy/SciPy/OpenBLAS/PocketFFT) + GPU"] -. "Export poids quantifiés / LoRA" .-> S0 & S1 & S2 & S3
```

### Matrice de Décision Complète — Constellation sLLM

| Rôle dans la Constellation sLLM | Architecture recommandée | Langage **#1 (Production)** | Alternative / Complément | Justification empirique LAB-04 |
|---|---|---|---|---|
| **Orchestrateur, Scheduler & Pool Multi-Requêtes** | Pipeline asynchrone + batching continu | **Rust** (`Rayon` / `tokio`) | — | `EX24` (`2 575 req/s`, `-19 %` vs `Rattle` en batch concurrent grâce au *work-stealing* `Rayon`), écosystème réseau/RPC mature (confirmé par `LAB-03 EX07/EX10`). |
| **Routeur d'Intention / Garde-fou Sécurité** | `ResMLP` (`EX01`) · `Hopfield` (`EX04`) · `SNN LIF` (`EX20`) | **Rattle `proved-o3`** | `Rust` | `0,83–2,3 Mo` RAM, démarrage `1,6–2,6 ms`, `P99 75 µs` (`EX04`) / `418 µs` (`EX20 1T`), **preuve formelle AnTT zéro faille mémoire** sur la couche critique exposée aux entrées utilisateur ! |
| **Micro-sLLM CPU Ultra-Sobre (Q&A / Extraction)** | **BitNet 1.58-bit** & **INT4 `Q4_0`** (`EX19`) | **Rattle `proved-o3`** | `Rust` | **Rattle #1 absolu** (`249,8 ms MT` / `467 ms 1T`, `2,32 Mo` RAM, **`3,8×`–`4,6×`** vs `Python+`, `+15 %` devant `Rust`). |
| **Micro-Modèle Long Contexte (Logs / Streams)** | **Mamba S6 SSM** (`EX11`) | **Rattle `proved-o3`** | `Rust` | **Rattle #1 absolu** (`327,6 ms 1T` / `459 ms MT`, `8,8 Mo` RAM, **`8,3×`** vs `Python+ MT`, `+11 %` à `+43 %` devant `Rust`). |
| **Encodeur RAG / Compression Multimodale** | **BERT/MiniLM** (`EX13`) · **Perceiver IO** (`EX16`) | **Rattle `proved-o3`** | `Rust` | **Rattle #1 MT** sur `EX13` (`875,7 ms`) et `EX16` (`334,4 ms`) avec `23–31 Mo` RAM (vs `186–192 Mo` `Python+`). |
| **Micro-sLLM Génératif & Experts Dynamiques** | **Décodeur GQA+RoPE+KV** (`EX14`) · **Sparse MoE** (`EX15`) | **Rust** (CPU) / **Rust CUDA** (GPU) | `Rattle` (CPU `B=1`) | `Rust` gagne `EX15 MoE` (`292 ms`) et l'orchestration KV-Cache (`EX24`); `Rattle` gagne le `B=1 P99` CPU d'`EX14` (`1 071 µs`). Sur GPU, `LAB-03` confirme `Rust CUDA + cuGraph`. |
| **KG-RAG / Analyse de Graphes de Code (AST)** | **GNN CSR** (`EX17`) · **GAT 4-Head** (`EX18`) | **Rust** (`GNN`) / **Rattle** (`GAT`) | — | **`5,4×`–`6,7×`** plus rapide que `Python+` (`12,9 µs` par ego-graphe en Rust, `3,21 Mo` RAM en Rattle GAT). |
| **Spécialistes Vision / Audio / Contrôle / Mémoire** | `TCN` (`EX05`), `ConvNeXt` (`EX06`), `U-Net` (`EX07`), `Neural ODE` (`EX22`), `NTM` (`EX23`), `KAN` (`EX03`) | **Rust** | `Rattle` (`Flow EX21`, `TCN EX05`) | `Rust` domine `EX03, 05, 06, 07, 22, 23` jusqu'à **`8,2×`** devant `Python+` ; `Rattle` domine `EX21 Flow Matching` (`273 ms`, `9,4 Mo`). |
| **Spécialiste Spectral / FFT Longue** | **Hyena Long-Conv FFT** (`EX12`) | **Python+ (`PocketFFT`)** ou **Rust (`rustfft`)** | — | Prouve qu'une FFT optimisée (`PocketFFT`) bat un Radix-2 maison (`975` vs `1 437 ms`) : en prod native, lier `rustfft` plutôt que réécrire Radix-2 à la main. |
| **Atelier Hors-Ligne : Entraînement, LoRA & Prototypage** | `Backprop`, `BPTT`, `LoRA`, `VAE`, `Distillation` | **`Python+`** (`NumPy/SciPy` + PyTorch GPU) | `Rust` (fine-tuning on-device léger) | `Python+` excelle en itération rapide et GEMM denses batched (`EX01, 02, 09, 10, 14 train`), puis exporte les poids binaires (`FP32`/`Q4_0`/`1.58-bit`) vers la constellation native `Rust + Rattle`. |

> [!tip] Architecture Recommandée en Pratique : **Duopole Natif `Rust` (Hôte) + `Rattle proved-o3` (Modules Critiques & Sobres)** + **`Python+` (Usine d'Entraînement)**
> Plutôt que de faire cohabiter `Python+` dans le chemin critique d'inférence (coût IPC + `178 Mo` RAM/processus + `1 s` boot + contention threads), l'architecture optimale pour la **Constellation sLLM** consiste à :
> 1. **Entraîner / Distiller / Fine-tuner (LoRA)** hors-ligne en **`Python+` / PyTorch**,
> 2. **Servir l'orchestrateur, le batching concurrent, les GNN, CNN, MoE et Décodeurs GQA** en **`Rust`**,
> 3. **Isoler les micro-modèles exposés / ultra-sobres (`Routeur`, `Garde-fou SNN`, `BitNet 1.58-bit`, `Mamba S6`, `GAT`, `Encodeur`)** en **`Rattle proved-o3`** (binaire autonome ou bibliothèque C-ABI zéro-copie), combinant **vitesse maximale, empreinte mémoire minimale (`1–30 Mo`) et sécurité mémoire mathématiquement prouvée (`0 unsafe`)**.

---

## 6. Volume de Code — Lignes de Code par Exercice et par Langage (`EX01` → `EX24`)

> [!note] Enseignement sur la concision (*from scratch*, lignes totales par fichier source)
> Contrairement à l'idée reçue, **sur les 24 architectures complètes, `Rust` n'est que `+2,1 %` plus verbeux que `Python+`** (`7 580` vs `7 423` lignes hors bibliothèque commune) et **`Rattle proved-o3` seulement `+9,0 %`** (`8 090` lignes, écart dû à l'absence de `Rayon` imposant des découpages `thread::scope` manuels et aux boucles `Simd<f32, 8>`).
> Mieux : **sur les 8 architectures structurées, creuses ou composées (`EX17` → `EX24`), `Rust` est systématiquement PLUS CONCIS que `Python+` (`-18 %` en moyenne, `-25 %` sur la Constellation `EX24` : `521` vs `696` lignes)**, car `Numba @njit` impose de dupliquer les kernels `seq`/`par`, d'ajouter des `warmup()` et de passer tous les tenseurs en arguments plats faute de `struct` zéro-coût.

| ID | Architecture | `Python+` (lignes) | `Rust` (lignes) | `Rattle` (lignes) | Ratio `Rust / Py+` | Ratio `Rattle / Py+` | Plus concis |
|---|---|---:|---:|---:|---:|---:|---|
| *Core* | *Bibliothèque commune (`nn_common` / `lib.rs` / `lib.rt`)* | *149* | *612* | *556* | *4,11×* | *3,73×* | *Python+ (OpenBLAS)* |
| **EX01** | [[Exercices/EX01 - ResMLP SwiGLU & RMSNorm\|ResMLP SwiGLU]] | **321** | 442 | 441 | 1,38× | 1,37× | **Python+** |
| **EX02** | [[Exercices/EX02 - Autoencodeur Variationnel VAE\|VAE (ELBO)]] | **313** | 380 | 386 | 1,21× | 1,23× | **Python+** |
| **EX03** | [[Exercices/EX03 - KAN Kolmogorov-Arnold Network\|KAN B-Splines]] | **264** | 312 | 339 | 1,18× | 1,28× | **Python+** |
| **EX04** | [[Exercices/EX04 - Modern Hopfield & RBF Network\|Hopfield & RBF]] | **158** | 186 | 208 | 1,18× | 1,32× | **Python+** |
| **EX05** | [[Exercices/EX05 - TCN Causal Dilated Conv1D\|TCN Conv1D]] | **361** | 364 | 397 | 1,01× | 1,10× | **Python+** |
| **EX06** | [[Exercices/EX06 - CNN 2D Moderne Depthwise-Separable\|CNN 2D ConvNeXt]] | **468** | 531 | 580 | 1,13× | 1,24× | **Python+** |
| **EX07** | [[Exercices/EX07 - U-Net 2D Skip Connections\|U-Net 2D]] | **243** | 275 | 267 | 1,13× | 1,10× | **Python+** |
| **EX08** | [[Exercices/EX08 - GRU 2 Couches & BPTT\|GRU + BPTT]] | 286 | **281** | 293 | 0,98× | 1,02× | **Rust** |
| **EX09** | [[Exercices/EX09 - LSTM 2 Couches & BPTT\|LSTM + BPTT]] | 265 | **256** | 267 | 0,97× | 1,01× | **Rust** |
| **EX10** | [[Exercices/EX10 - RWKV Time-Mix & Channel-Mix\|RWKV O(1)]] | 233 | **227** | 237 | 0,97× | 1,02× | **Rust** |
| **EX11** | [[Exercices/EX11 - Mamba Selective SSM S6\|Mamba S6 SSM]] | 256 | **249** | 295 | 0,97× | 1,15× | **Rust** |
| **EX12** | [[Exercices/EX12 - Hyena Long-Conv FFT\|Hyena FFT]] | **165** | 296 | 318 | 1,79× | 1,93× | **Python+** *(np.fft)* |
| **EX13** | [[Exercices/EX13 - Transformer Encodeur BERT & LoRA\|Transf. Enc + LoRA]] | **378** | 399 | 436 | 1,06× | 1,15× | **Python+** |
| **EX14** | [[Exercices/EX14 - Transformer Decodeur GQA RoPE KV-Cache\|Transf. Dec GQA]] | **473** | 515 | 559 | 1,09× | 1,18× | **Python+** |
| **EX15** | [[Exercices/EX15 - Sparse MoE Top-2 Routing\|Sparse MoE Top-2]] | **402** | 452 | 471 | 1,12× | 1,17× | **Python+** |
| **EX16** | [[Exercices/EX16 - Cross-Attention & Perceiver IO\|Perceiver IO]] | **219** | 232 | 255 | 1,06× | 1,16× | **Python+** |
| **EX17** | [[Exercices/EX17 - GNN GCN & GraphSAGE CSR\|GNN CSR + Train]] | 339 | 323 | **296** | 0,95× | 0,87× | **Rattle** |
| **EX18** | [[Exercices/EX18 - GAT Graph Attention Network\|GAT 4-Head CSR]] | 330 | **289** | 299 | 0,88× | 0,91× | **Rust** |
| **EX19** | [[Exercices/EX19 - BitNet 1.58-bit & INT4 Q4_0\|BitNet 1.58b / Q4]] | 330 | **266** | 299 | 0,81× | 0,91× | **Rust** |
| **EX20** | [[Exercices/EX20 - SNN Spiking Neural Network LIF\|SNN LIF Creux]] | 183 | **168** | 220 | 0,92× | 1,20× | **Rust** |
| **EX21** | [[Exercices/EX21 - Diffusion & Flow Matching Latent\|Flow Matching]] | 312 | 266 | **264** | 0,85× | 0,85× | **Rattle** |
| **EX22** | [[Exercices/EX22 - Neural ODE & Liquid Neural Network\|Neural ODE LTC]] | 177 | **150** | 178 | 0,85× | 1,01× | **Rust** |
| **EX23** | [[Exercices/EX23 - NTM Memoire Episodique Differentielle\|NTM Mémoire]] | 251 | **200** | 226 | 0,80× | 0,90× | **Rust** |
| **EX24** | [[Exercices/EX24 - Constellation sLLM Bout-en-Bout\|Constellation sLLM]] | 696 | **521** | 559 | 0,75× | 0,80× | **Rust** |
| **TOTAL** | **`24` exercices (hors `nn_common`)** | **7 423** | **7 580** | **8 090** | **1,02×** | **1,09×** | **Python+ (`12`) · Rust (`10`) · Rattle (`2`)** |
| **TOTAL+** | **Avec bibliothèque commune (`nn_common`)** | **7 572** | **8 192** | **8 646** | **1,08×** | **1,14×** | *Moy. `309` / `316` / `337` l./exo* |
