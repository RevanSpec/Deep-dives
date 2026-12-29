---
type: analyse-machine
projet: LAB-04
machine: i5-10600KF + RTX 3070 + 32 Go DDR4
cpu: Intel Core i5-10600KF (6C/12T @ 4.10 GHz, 10 vCPU WSL2, AVX2/FMA)
gpu: NVIDIA GeForce RTX 3070 8 Go (non utilisée — banc CPU pur from scratch)
ram: 32 Go DDR4-2400
os: WSL2 Ubuntu-26.04 (Linux 6.6.87.2-microsoft-standard-WSL2 x86_64)
statut: termine
date_mesure: 2026-12-29
date_maj: 2026-12-29
donnees_json: Resultats/results_i5_10600kf_rtx_3070.json
tags:
  - cat/analyse
  - lab
  - lab04
  - synthese-machine
  - machine/i5-10600kf-rtx3070
---

# 🖥️ Synthèse LAB-04 — `i5-10600KF + RTX 3070 + 32 Go DDR4`

← [[00 - Dashboard Projet|Dashboard LAB-04]] | [[03 - Synthese Globale LAB-04 & Guide Constellation sLLM|Synthèse Globale & Guide Constellation sLLM]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]] | [[00 - Dashboard Lab|Dashboard Lab]]

> [!summary] Fiche Machine & Verdict — `LAB-04` (`24 / 24` architectures validées · `24 / 24` Rattle `proved-o3` · `864` exécutions mesurées)
> - **Configuration matérielle** : `Intel Core i5-10600KF @ 4,10 GHz` (`AVX2 / FMA`, `8` threads `MT` + `1T` référence sous WSL2 `Ubuntu-26.04`) · `32 Go DDR4`.
> - **Piles mesurées (*from scratch*, zéro framework DL)** : `Python+` (`CPython 3.14.4` · `NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) · `Rust 1.100.1` (`-C target-cpu=native -O3 fat-LTO + Rayon 1.12`) · **`Rattle proved-o3`** (`Bazel 9.3.1`, `Simd<f32, 8>`, `0 unsafe`, preuve formelle AnTT `24/24`).
> - **Source JSON** : `Resultats/results_i5_10600kf_rtx_3070.json` (`2026-12-29`).
> - **Verdict sur cette machine (`24` architectures, mode réel `MT 8T`)** :
>   - **Victoires calcul `MT`** : **Rust `10 / 24`** · **Python+ `8 / 24`** · **Rattle `proved-o3` `6 / 24`**
>   - **Temps cumulé calcul `MT`** : **Rattle `8 414,7 ms`** · **Rust `8 534,9 ms`** (`GM 1,714×`) · `Python+` `14 285,9 ms`
>   - **Temps cumulé `Wall` (boot inclus)** : **Rattle `8 619,5 ms`** (`boot` moy. `8,5 ms`) · **Rust `8 753,3 ms`** (`9,1 ms`) vs `Python+` `40 410,4 ms` (`1 088,5 ms`)
>   - **Latence Streaming `B=1 P99`** : **Rust `13 / 24`** (`GM 2,23×`) · **Rattle `6 / 24`** (`GM 1,96×`) · `Python+` `5 / 24`
>   - **Empreinte mémoire pic (`Max RSS`)** : **Rattle `18 / 24`** (`15,44 Mo` moy.) · **Rust `6 / 24`** (`16,74 Mo`) · `Python+` `0 / 24` (`177,44 Mo`).

---

## 1. Bilan par Famille (`i5-10600KF`, `8T MT` vs `1T`)

| Famille | Exos | Victoires `MT` (`Py+`/`Rs`/`Rt`) | GM `Rust` vs `Py+` | GM `Rattle` vs `Py+` | Faits marquants mesurés sur `i5-10600KF` |
|---|---:|---|---:|---:|---|
| **F1 — Denses & Représentations** | 4 | **3** / 1 / 0 | 0,73× | 0,76× | OpenBLAS gagne `EX01`, `EX02`, `EX04` en batch/train ; **Rust** gagne `EX03 KAN` (`4,18 ms`, `P99 5,8 µs`) ; **Rattle** `0,83 Mo` RAM sur `EX04`. |
| **F2 — Convolutions & Spatial** | 3 | 0 / **3** / 0 | **1,99×** | 1,45× | **Rust `3/3`** (`EX05` `4,0×`, `EX06` `1,52×`, `EX07` `1,30×`) ; **Rattle** à égalité sur `EX05` (`254,0 ms`) et `EX06` (`394,8 ms`). |
| **F3 — Récurrents & État `O(1)`** | 3 | **2** / 1 / 0 | 0,68× | 0,68× | **Rust** gagne `EX08 GRU` (`324 ms`) ; `Python+` gagne `EX09 LSTM` & `EX10 RWKV` en batch ; **Rattle** bat `Py+` en `B=1 P99` sur `EX08` (`3,07 ms`) et `EX10 1T` (`869 µs`). |
| **F4 — State Space & Long Contexte** | 2 | 1 / 0 / **1** | 1,96× | **2,37×** | **Rattle** gagne **`EX11 Mamba S6`** (`459 ms MT` / **`327,6 ms 1T`**, `8,3×` vs `Py+ MT`) ; **`Python+`** (`PocketFFT`) gagne **`EX12 Hyena`** (`975 ms`). |
| **F5 — Transformers & Routage** | 4 | 1 / 1 / **2** | 1,18× | **1,24×** | **Rattle** gagne `EX13 Encodeur` (`876 ms`) & `EX16 Perceiver` (`334 ms`) + `P99` `EX14` (`1 071 µs`) ; **Rust** gagne `EX15 MoE` (`292 ms`) ; `Py+` garde `EX14` (`237 ms`). |
| **F6 — Graphes & Relationnel** | 2 | 0 / **1** / **1** | **5,56×** | **5,39×** | **Rust** gagne `EX17 GNN CSR` (`165 ms`, `P99 12,9 µs`) ; **Rattle** gagne `EX18 GAT` (`40,6 ms`, `6,68×` vs `Py+`, `3,21 Mo` RAM). |
| **F7 — Edge, Quantifié & Spécialisés** | 5 | 1 / **2** / **2** | 3,19× | **3,34×** | **Rattle** gagne `EX19 BitNet/Q4` (`249,8 ms`, `2,32 Mo`) & `EX21 Flow` (`273,2 ms`) ; **Rust** gagne `EX22 ODE` (`23,4 ms`, `8,2×`) & `EX23 NTM` (`6,44 ms`, `5,3×`) ; égalité `MT` `EX20 SNN` (`Rattle` gagne `1T`). |
| **F8 — Constellation sLLM (`EX24`)** | 1 | 0 / **1** / 0 | **7,42×** | **6,19×** | **Rust** **`62,15 ms`** (`2 575 req/s`, `8,1 Mo`) · **Rattle** **`74,51 ms`** (`2 147 req/s`, `5,7 Mo`) vs `Python+` `460,85 ms` (`347 req/s`, `178,7 Mo`). |

---

## 2. Tableau Complet des `24` Architectures (`i5-10600KF`, WSL2 `Ubuntu-26.04`)

| ID | Architecture | `Py+` MT (ms) | `Rust` MT (ms) | `Rattle` MT (ms) | Gagnant `MT` | `Py+`/`Rs`/`Rt` `1T` (ms) | `B=1` P99 `Py+`/`Rs`/`Rt` (µs) | RAM `Py+`/`Rs`/`Rt` (Mo) | Train `Py+`/`Rs`/`Rt` (ms) |
|---|---|---:|---:|---:|---|---|---|---|---|
| **EX01** | [[Exercices/EX01 - ResMLP SwiGLU & RMSNorm\|ResMLP SwiGLU]] | **130,89** | 314,19 | 294,23 | **Python+** | **171,7** / 215,6 / 217,2 | **555** / 687 / 828 | 185,4 / 24,6 / **23,4** | **94,3** / 217,4 / 208,5 |
| **EX02** | [[Exercices/EX02 - Autoencodeur Variationnel VAE\|VAE (ELBO)]] | **32,37** | 63,88 | 47,86 | **Python+** | **25,4** / 29,2 / 40,1 | 71 / **16** / 37 | 160,7 / 4,9 / **2,3** | **22,4** / 36,4 / 25,4 |
| **EX03** | [[Exercices/EX03 - KAN Kolmogorov-Arnold Network\|KAN B-Splines]] | 12,70 | **4,18** | 6,44 | **Rust** | 10,6 / **5,9** / 6,5 | 79 / **6** / 7 | 158,3 / 3,6 / **1,2** | 6,0 / **2,0** / 2,4 |
| **EX04** | [[Exercices/EX04 - Modern Hopfield & RBF Network\|Hopfield + RBF]] | **43,47** | 96,09 | 76,61 | **Python+** | **45,7** / 72,3 / 49,8 | 143 / 124 / **75** | 158,2 / 3,6 / **0,8** | — |
| **EX05** | [[Exercices/EX05 - TCN Causal Dilated Conv1D\|TCN Conv1D]] | 1013,60 | **253,66** | 254,03 | **Rust** | 882,1 / **304,2** / 341,0 | 7454 / **3233** / 3389 | 169,2 / **10,4** / 10,9 | 476,8 / 126,3 / **124,0** |
| **EX06** | [[Exercices/EX06 - CNN 2D Moderne Depthwise-Separable\|CNN 2D ConvNeXt]] | 586,01 | **384,72** | 394,80 | **Rust** | **377,6** / 454,1 / 530,5 | **2581** / 2854 / 3231 | 175,2 / **12,0** / 12,6 | 299,4 / **197,5** / 200,0 |
| **EX07** | [[Exercices/EX07 - U-Net 2D Skip Connections\|U-Net 2D]] | 558,85 | **430,65** | 1081,66 | **Rust** | **1268,7** / 1313,7 / 2241,6 | 25993 / **14749** / 45294 | 165,8 / 8,7 / **7,6** | — |
| **EX08** | [[Exercices/EX08 - GRU 2 Couches & BPTT\|GRU + BPTT]] | 341,35 | **324,06** | 355,07 | **Rust** | **301,9** / 320,3 / 348,7 | 6523 / 3460 / **3069** | 170,9 / **12,8** / 14,8 | **93,5** / 141,5 / 150,8 |
| **EX09** | [[Exercices/EX09 - LSTM 2 Couches & BPTT\|LSTM + BPTT]] | **447,84** | 680,02 | 678,58 | **Python+** | **376,5** / 427,5 / 446,2 | 6799 / **5186** / 6892 | 173,3 / **16,0** / 17,3 | **133,8** / 238,3 / 250,8 |
| **EX10** | [[Exercices/EX10 - RWKV Time-Mix & Channel-Mix\|RWKV O(1)]] | **324,61** | 712,10 | 643,81 | **Python+** | **393,7** / 405,4 / 453,2 | **1100** / 1211 / 1204 | 167,7 / 12,7 / **10,3** | — |
| **EX11** | [[Exercices/EX11 - Mamba Selective SSM S6\|Mamba S6 SSM]] | 3797,37 | 509,67 | **458,98** | **Rattle** | 452,5 / 469,9 / **327,6** | 1008 / **802** / 815 | 168,3 / 11,2 / **8,9** | — |
| **EX12** | [[Exercices/EX12 - Hyena Long-Conv FFT\|Hyena FFT]] | **974,67** | 1886,23 | 1436,81 | **Python+** | **899,5** / 2351,2 / 2037,4 | **48443** / 110355 / 79117 | 270,8 / 63,7 / **61,5** | — |
| **EX13** | [[Exercices/EX13 - Transformer Encodeur BERT & LoRA\|Transf. Enc + LoRA]] | 1255,63 | 954,33 | **875,66** | **Rattle** | 1016,0 / **917,6** / 1036,9 | 23476 / 19575 / **18142** | 191,8 / **27,5** / 30,9 | 263,6 / **223,6** / 241,2 |
| **EX14** | [[Exercices/EX14 - Transformer Decodeur GQA RoPE KV-Cache\|Transf. Dec GQA]] | **237,13** | 294,64 | 253,82 | **Python+** | **242,8** / 255,7 / 268,6 | 1632 / 1294 / **1071** | 176,1 / **15,6** / 16,0 | **54,6** / 102,2 / 90,3 |
| **EX15** | [[Exercices/EX15 - Sparse MoE Top-2 Routing\|Sparse MoE Top-2]] | 347,58 | **292,19** | 316,80 | **Rust** | **336,7** / 414,8 / 437,5 | 881 / **741** / 758 | 237,7 / 86,1 / **85,9** | **184,6** / 192,4 / 211,0 |
| **EX16** | [[Exercices/EX16 - Cross-Attention & Perceiver IO\|Perceiver IO]] | 534,85 | 343,58 | **334,42** | **Rattle** | 524,3 / **360,0** / 411,1 | **6781** / 7250 / 7552 | 185,7 / 25,2 / **23,5** | — |
| **EX17** | [[Exercices/EX17 - GNN GCN & GraphSAGE CSR\|GNN CSR + Train]] | 850,86 | **165,14** | 195,80 | **Rust** | **121,4** / 176,7 / 248,6 | 168 / **13** / 28 | 186,2 / 20,3 / **17,3** | 537,1 / **132,6** / 171,1 |
| **EX18** | [[Exercices/EX18 - GAT Graph Attention Network\|GAT 4-Head CSR]] | 271,05 | 45,18 | **40,58** | **Rattle** | 108,2 / **39,2** / 51,7 | 1193 / **133** / 285 | 163,9 / 5,7 / **3,2** | — |
| **EX19** | [[Exercices/EX19 - BitNet 1.58-bit & INT4 Q4_0\|BitNet 1.58b / Q4]] | 952,81 | 287,53 | **249,83** | **Rattle** | 2161,1 / 587,1 / **467,3** | 12825 / 4762 / **3923** | 164,7 / 5,0 / **2,3** | — |
| **EX20** | [[Exercices/EX20 - SNN Spiking Neural Network LIF\|SNN LIF Creux]] | **37,92** | 38,45 | 39,61 | **Python+** | 77,3 / 76,9 / **68,5** | 563 / **525** / 542 | 159,2 / 3,5 / **1,3** | — |
| **EX21** | [[Exercices/EX21 - Diffusion & Flow Matching Latent\|Flow Matching]] | 847,96 | 362,44 | **273,17** | **Rattle** | 813,7 / **178,5** / 200,1 | 26162 / 3565 / **2486** | 168,8 / 12,0 / **9,4** | **33,6** / 61,7 / 45,7 |
| **EX22** | [[Exercices/EX22 - Neural ODE & Liquid Neural Network\|Neural ODE LTC]] | 191,52 | **23,37** | 24,32 | **Rust** | 427,6 / **42,7** / 44,9 | 2487 / **332** / 365 | 160,7 / 3,8 / **1,1** | — |
| **EX23** | [[Exercices/EX23 - NTM Memoire Episodique Differentielle\|NTM Mémoire]] | 34,03 | **6,44** | 7,35 | **Rust** | 102,8 / **16,3** / 24,0 | 255 / **67** / 94 | 161,7 / 4,9 / **2,2** | — |
| **EX24** | [[Exercices/EX24 - Constellation sLLM Bout-en-Bout\|Constellation sLLM]] | 460,85 | **62,15** | 74,51 | **Rust** | 1375,2 / **171,8** / 204,8 | 18695 / **2385** / 2428 | 178,7 / 8,1 / **5,7** | — |

---

## 3. Particularités de la Station `i5-10600KF + 32 Go DDR4` (WSL2 `Ubuntu-26.04`)

- **Cache L3 `12 Mo` + DDR4-2400** : sur les architectures *memory-bandwidth bound* (`EX19` BitNet 1.58-bit/Q4, `EX11` Mamba S6, `EX17/EX18` GNN/GAT, `EX24` Constellation), la réduction d'empreinte mémoire et la localité de cache de `Rust` et `Rattle` (poids packés 2/4 bits + zéro copies intermédiaires) provoquent un avantage massif (`3,8×` à `8,3×`).
- **Preuve formelle `proved-o3` complète (`24/24`)** : après mise en cache de `@rattle//library/std` sous Bazel `9.3.1`, les builds incrémentaux `proved-o3` prennent `45–59 s` par lot de 6 à 12 architectures complètes.
- **Contention threads sous WSL2** : les pools multiples (`OpenBLAS` + `Numba`) pénalisent sévèrement `Python+ MT` sur `EX11`, `EX17`, `EX18` et `EX06`, tandis que le pool unique `Rayon` de `Rust` et les sections `std::thread::scope` bornées de `Rattle` préservent un scaling propre.
