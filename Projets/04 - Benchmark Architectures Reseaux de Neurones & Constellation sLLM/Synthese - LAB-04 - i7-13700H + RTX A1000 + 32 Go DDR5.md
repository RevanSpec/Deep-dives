---
type: analyse-machine
projet: LAB-04
machine: i7-13700H + RTX A1000 + 32 Go DDR5
cpu: 13th Gen Intel Core i7-13700H (14C/20T, Raptor Lake, AVX2/FMA)
gpu: NVIDIA RTX A1000 6GB Laptop GPU (non utilisée — banc CPU pur from scratch)
ram: 32 Go DDR5
os: Fedora 44 Linux natif (Linux 7.3.11-200.fc44.x86_64 x86_64)
statut: termine
date_mesure: 2026-12-31
date_maj: 2026-12-31
donnees_json: Resultats/results_i7_13700h_rtx_a1000.json
tags:
  - cat/analyse
  - lab
  - lab04
  - synthese-machine
  - machine/i7-13700h-rtxa1000
---

# 💻 Synthèse LAB-04 — `i7-13700H + RTX A1000 + 32 Go DDR5`

← [[00 - Dashboard Projet|Dashboard LAB-04]] | [[Synthese - LAB-04 - i5-10600KF + RTX 3070 + 32 Go DDR4|Comparer avec i5-10600KF + RTX 3070]] | [[03 - Synthese Globale LAB-04 & Guide Constellation sLLM|Synthèse Globale & Guide Constellation sLLM]] | [[02 - Cartographie & Protocole LAB-04|Protocole LAB-04]] | [[00 - Dashboard Lab|Dashboard Lab]]

> [!summary] Fiche Machine & Verdict — `LAB-04` (`24 / 24` architectures validées · `24 / 24` Rattle `proved-o3` · `864` exécutions mesurées sur Fedora 44 natif)
> - **Configuration matérielle** : `13th Gen Intel Core i7-13700H` (`14C/20T` : `6P + 8E`, `AVX2 / FMA`, `8` threads `MT` + `1T` référence sous **Fedora 44 Linux natif**) · `32 Go DDR5`.
> - **Piles mesurées (*from scratch*, zéro framework DL)** : `Python+` (`CPython 3.14.11` · `NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`) · `Rust 1.99.1` (`-C target-cpu=native -O3 fat-LTO + Rayon 1.12`, build `9,98 s`) · **`Rattle proved-o3`** (`Bazel 9.3.1`, `Simd<f32, 8>`, `0 unsafe`, preuve formelle AnTT `24/24`, build complet `208,84 s`).
> - **Source JSON** : `Resultats/results_i7_13700h_rtx_a1000.json` (`2026-12-31`).
> - **Verdict sur cette machine (`24` architectures, mode réel `MT 8T`)** :
>   - **Victoires calcul `MT`** : **Rust `12 / 24`** · **Python+ `8 / 24`** · **Rattle `proved-o3` `4 / 24`** (`1T` : **Rust `10` · Python+ `10` · Rattle `4`**)
>   - **Temps cumulé calcul `MT`** : **Rust `3 085,7 ms`** (`GM 1,471×`) · **Rattle `3 605,3 ms`** (`GM 1,283×`) · `Python+` `4 172,6 ms` (**`2,33×` à `3,42×` plus rapide que l'`i5-10600KF` WSL2 !**)
>   - **Temps cumulé `Wall` (boot inclus)** : **Rust `3 254,3 ms`** (`boot` moy. `7,0 ms`) · **Rattle `3 737,5 ms`** (**`boot` moy. `5,5 ms`**) vs **`Python+` `12 278,3 ms`** (`boot` moy. `337,7 ms`)
>   - **Latence Streaming `B=1 P99`** : **Rust `10 / 24`** (`GM 1,581×`) · **Rattle `8 / 24`** (`GM 1,467×`, dont **`EX24` Constellation `1 103 µs`**) · `Python+` `6 / 24`
>   - **Empreinte mémoire pic (`Max RSS`)** : **Rattle `18 / 24`** (`15,32 Mo` moy., `0,96 Mo` min `MT` / `0,79 Mo` `1T`) · **Rust `6 / 24`** (`16,14 Mo`) · `Python+` `0 / 24` (`176,75 Mo`, **`11,5×` plus de RAM**).

---

## 1. Bilan par Famille (`i7-13700H DDR5`, `8T MT` vs `1T`)

| Famille | Exos | Victoires `MT` (`Py+`/`Rs`/`Rt`) | GM `Rust` vs `Py+` | GM `Rattle` vs `Py+` | Faits marquants mesurés sur `i7-13700H` (Fedora 44 natif) |
|---|---:|---|---:|---:|---|
| **F1 — Denses & Représentations** | 4 | 1 / **3** / 0 | **1,06×** | 0,87× | **Renversement vs `i5`** : `Rust` prend **`3/4`** (`EX02 VAE`, `EX03 KAN`, `EX04 Hopfield`) grâce au cache L2/L3 Raptor Lake + DDR5 ; `Py+` garde `EX01 ResMLP` (`61,3 ms`) ; **Rattle** `0,96 Mo` (`EX03`) et **`P99 6,6 µs`** (`EX02`). |
| **F2 — Convolutions & Spatial** | 3 | 1 / **2** / 0 | **1,65×** | 1,04× | **Rust** domine `EX05 TCN` (`121,1 ms`, `3,73×` vs `Py+`) & `EX07 U-Net` (`197,0 ms`) ; `Py+` reprend `EX06 ConvNeXt` (`186,4 ms`) sans la contention WSL2, tandis que **Rattle** gagne le **Train `EX06` (`99,9 ms`)** et le **`P99` `EX05` (`1 498 µs`)**. |
| **F3 — Récurrents & État `O(1)`** | 3 | **3** / 0 / 0 | 0,77× | 0,72× | `OpenBLAS` sur DDR5 rafle les `3/3` en calcul `MT` (`EX08`–`EX10`), mais **Rattle `proved-o3` gagne `3/3` en latence streaming `B=1 P99`** (`1 442 µs` GRU, `1 677 µs` LSTM, **`246 µs` RWKV**). |
| **F4 — State Space & Long Contexte** | 2 | **2** / 0 / 0 | 0,72× | 0,70× | Fin du *thrashing* WSL2 sur `EX11 Mamba` (`Py+` passe de `3 797` → **`117,1 ms`**, `32,4×` plus vite !), mais **Rattle** reste **#1 absolu en `1T` (`128,2 ms`)** et **#1 en `B=1 P99` (`266 µs`)** sur Mamba S6. |
| **F5 — Transformers & Routage** | 4 | 0 / **2** / **2** | **1,18×** | **1,16×** | **100 % natif (`4/4` Rust + Rattle)** : **Rust** gagne `EX13` (`317,8 ms`) & `EX14 Décodeur GQA` (`85,5 ms`, `P99 160 µs`) ; **Rattle** gagne **`EX15 Sparse MoE` (`158,2 ms`, `P99 295 µs`)** & **`EX16 Perceiver IO` (`133,4 ms`)**. |
| **F6 — Graphes & Relationnel** | 2 | 1 / **1** / 0 | **1,28×** | 0,91× | Sans contention WSL2, `Py+` (`Numba`) reprend `EX17 GNN` en batch/train (`48,6 ms`), mais **Rust** écrase le streaming (`P99 10 µs`) et **`EX18 GAT` (`8,46 ms`, `2,26×` vs `Py+`, `P99 43 µs`)** ; **Rattle** `3,0 Mo` RAM. |
| **F7 — Edge, Quantifié & Spécialisés** | 5 | 0 / **3** / **2** | 3,32× | **3,39×** | **Domination native totale (`5/5` MT et `5/5` 1T !)** : **Rattle** remporte **`EX19 BitNet/Q4` (`110,5 ms`, `6,41×` vs `Py+`, `2,2 Mo`)** et **`EX20 SNN` (`21,1 ms`, `1,3 Mo`)** ; **Rust** gagne `EX21 Flow` (`84,0 ms`, `3,4×`), `EX22 ODE` (`12,6 ms`, **`6,74×`**) & `EX23 NTM` (`3,93 ms`, `4,1×`). |
| **F8 — Constellation sLLM (`EX24`)** | 1 | 0 / **1** / 0 | **6,08×** | **5,04×** | **Rust** **`34,70 ms`** (**`4 611 req/s`**, `7,8 Mo`) · **Rattle** **`41,88 ms`** (`3 821 req/s`, **meilleur `P99 1 103 µs`**, **`5,5 Mo`**) vs `Python+` `211,07 ms` (`758 req/s`, `180,9 Mo`). **Hybride `Rust + Rattle`** : **`16,77 ms`** streaming (**`7,32×`** vs `Py+`). |

---

## 2. Tableau Complet des `24` Architectures (`i7-13700H`, Fedora 44 natif)

| ID | Architecture | `Py+` MT (ms) | `Rust` MT (ms) | `Rattle` MT (ms) | Gagnant `MT` | `Py+`/`Rs`/`Rt` `1T` (ms) | `B=1` P99 `Py+`/`Rs`/`Rt` (µs) | RAM `Py+`/`Rs`/`Rt` (Mo) | Train `Py+`/`Rs`/`Rt` (ms) |
|---|---|---:|---:|---:|---|---|---|---|---|
| **EX01** | [[Exercices/EX01 - ResMLP SwiGLU & RMSNorm\|ResMLP SwiGLU]] | **61,27** | 84,85 | 91,67 | **Python+** | **76,0** / 99,7 / 99,1 | 264 / **154** / 199 | 184,6 / 23,8 / **23,6** | **42,5** / 63,4 / 65,7 |
| **EX02** | [[Exercices/EX02 - Autoencodeur Variationnel VAE\|VAE (ELBO)]] | 12,83 | **11,78** | 15,05 | **Rust** | **12,1** / 14,0 / 13,8 | 27 / 14 / **7** | 159,8 / 4,5 / **2,1** | 8,4 / **6,7** / 8,7 |
| **EX03** | [[Exercices/EX03 - KAN Kolmogorov-Arnold Network\|KAN B-Splines]] | 5,67 | **3,75** | 5,17 | **Rust** | 5,5 / **3,4** / 5,7 | 25 / **6** / 15 | 157,7 / 3,3 / **1,0** | 2,7 / **1,0** / 1,3 |
| **EX04** | [[Exercices/EX04 - Modern Hopfield & RBF Network\|Hopfield + RBF]] | 21,72 | **20,30** | 24,02 | **Rust** | **24,7** / 33,0 / 28,2 | **46** / 72 / 90 | 157,5 / 3,3 / **1,3** | — |
| **EX05** | [[Exercices/EX05 - TCN Causal Dilated Conv1D\|TCN Conv1D]] | 452,02 | **121,13** | 148,41 | **Rust** | 551,5 / **178,4** / 202,4 | 3337 / 2000 / **1498** | 168,6 / **9,4** / 10,6 | 221,7 / **50,5** / 62,5 |
| **EX06** | [[Exercices/EX06 - CNN 2D Moderne Depthwise-Separable\|CNN 2D ConvNeXt]] | **186,40** | 205,18 | 204,89 | **Python+** | **178,1** / 235,3 / 295,8 | **944** / 1377 / 1867 | 173,8 / **11,3** / 12,5 | 111,3 / 106,6 / **99,9** |
| **EX07** | [[Exercices/EX07 - U-Net 2D Skip Connections\|U-Net 2D]] | 262,82 | **196,96** | 641,36 | **Rust** | **471,9** / 569,8 / 1319,9 | 9939 / **5701** / 27705 | 164,5 / 8,2 / **7,4** | — |
| **EX08** | [[Exercices/EX08 - GRU 2 Couches & BPTT\|GRU + BPTT]] | **136,55** | 169,16 | 167,85 | **Python+** | **155,8** / 165,1 / 178,7 | 1447 / 1975 / **1442** | 169,8 / **12,1** / 14,6 | **48,7** / 71,6 / 67,0 |
| **EX09** | [[Exercices/EX09 - LSTM 2 Couches & BPTT\|LSTM + BPTT]] | **168,68** | 231,30 | 223,90 | **Python+** | **204,1** / 216,1 / 240,0 | 1897 / 2591 / **1677** | 172,5 / **15,2** / 16,9 | **55,8** / 101,2 / 89,9 |
| **EX10** | [[Exercices/EX10 - RWKV Time-Mix & Channel-Mix\|RWKV O(1)]] | **144,34** | 186,37 | 239,12 | **Python+** | 197,7 / **165,5** / 207,5 | 406 / 247 / **246** | 166,8 / 12,5 / **10,0** | — |
| **EX11** | [[Exercices/EX11 - Mamba Selective SSM S6\|Mamba S6 SSM]] | **117,08** | 122,22 | 143,84 | **Python+** | 205,7 / 172,1 / **128,2** | 338 / 353 / **266** | 166,7 / 10,2 / **9,2** | — |
| **EX12** | [[Exercices/EX12 - Hyena Long-Conv FFT\|Hyena FFT]] | **361,19** | 662,01 | 601,61 | **Python+** | **417,6** / 1033,4 / 948,3 | **10550** / 33815 / 29673 | 269,3 / 63,2 / **61,1** | — |
| **EX13** | [[Exercices/EX13 - Transformer Encodeur BERT & LoRA\|Transf. Enc + LoRA]] | 389,19 | **317,84** | 324,24 | **Rust** | 484,2 / **467,1** / 511,0 | **5024** / 5774 / 6174 | 190,1 / **26,9** / 30,3 | **90,1** / 94,6 / 96,4 |
| **EX14** | [[Exercices/EX14 - Transformer Decodeur GQA RoPE KV-Cache\|Transf. Dec GQA]] | 89,69 | **85,46** | 90,88 | **Rust** | 114,2 / **110,2** / 131,6 | 310 / **160** / 188 | 175,2 / **14,9** / 16,1 | **23,4** / 29,9 / 33,4 |
| **EX15** | [[Exercices/EX15 - Sparse MoE Top-2 Routing\|Sparse MoE Top-2]] | 161,70 | 160,05 | **158,16** | **Rattle** | **183,4** / 201,8 / 226,6 | 329 / 322 / **295** | 236,9 / 85,6 / **85,5** | **93,8** / 96,7 / 93,9 |
| **EX16** | [[Exercices/EX16 - Cross-Attention & Perceiver IO\|Perceiver IO]] | 202,52 | 137,58 | **133,41** | **Rattle** | 231,2 / **162,6** / 200,9 | **2366** / 3146 / 2696 | 184,6 / 24,4 / **23,4** | — |
| **EX17** | [[Exercices/EX17 - GNN GCN & GraphSAGE CSR\|GNN CSR + Train]] | **48,60** | 66,71 | 84,39 | **Python+** | **66,8** / 98,0 / 138,7 | 27 / **10** / 14 | 185,3 / 19,8 / **17,4** | **37,4** / 57,7 / 73,4 |
| **EX18** | [[Exercices/EX18 - GAT Graph Attention Network\|GAT 4-Head CSR]] | 19,16 | **8,46** | 13,39 | **Rust** | 46,3 / **22,2** / 32,4 | 177 / **43** / 69 | 163,2 / 4,9 / **3,0** | — |
| **EX19** | [[Exercices/EX19 - BitNet 1.58-bit & INT4 Q4_0\|BitNet 1.58b / Q4]] | 708,39 | 129,46 | **110,49** | **Rattle** | 1598,3 / 290,8 / **231,3** | 8847 / **1544** / 1613 | 164,8 / 4,7 / **2,2** | — |
| **EX20** | [[Exercices/EX20 - SNN Spiking Neural Network LIF\|SNN LIF Creux]] | 23,04 | 29,88 | **21,10** | **Rattle** | 39,6 / 61,2 / **39,1** | **231** / 505 / 406 | 158,5 / 3,2 / **1,3** | — |
| **EX21** | [[Exercices/EX21 - Diffusion & Flow Matching Latent\|Flow Matching]] | 287,40 | **83,99** | 102,46 | **Rust** | 311,8 / **102,8** / 110,1 | 7941 / **1565** / 1742 | 168,2 / 10,9 / **9,5** | **12,9** / 15,9 / 15,7 |
| **EX22** | [[Exercices/EX22 - Neural ODE & Liquid Neural Network\|Neural ODE LTC]] | 84,97 | **12,61** | 13,58 | **Rust** | 159,7 / 25,1 / **24,3** | 867 / **148** / 165 | 161,0 / 3,4 / **1,0** | — |
| **EX23** | [[Exercices/EX23 - NTM Memoire Episodique Differentielle\|NTM Mémoire]] | 16,24 | **3,93** | 4,43 | **Rust** | 38,9 / **8,5** / 8,6 | 76 / **41** / 44 | 161,7 / 3,9 / **2,2** | — |
| **EX24** | [[Exercices/EX24 - Constellation sLLM Bout-en-Bout\|Constellation sLLM]] | 211,07 | **34,70** | 41,88 | **Rust** | 521,7 / **91,3** / 93,6 | 8135 / 1274 / **1103** | 180,9 / 7,8 / **5,5** | — |

---

## 3. Constellation sLLM (`EX24`) — Décomposition par Étage & Blueprint Hybride (`i7-13700H`)

| Étage du Pipeline (`32` requêtes streaming `MT 8T`) | `Python+` (ms) | `Rust` (ms) | `Rattle proved-o3` (ms) | Meilleur étage (`i7-13700H`) |
|---|---:|---:|---:|---|
| **1. Encodeur sémantique** (`enc`) | 44,06 | **6,05** | 7,19 | **Rust** (`7,28×` vs `Py+`) |
| **2. Routeur d'intention** (`rtr`) | 3,77 | **0,34** | 0,35 | **Rust / Rattle** (`11,1×` vs `Py+`) |
| **3. Expert S0 — BitNet 1.58-bit** (`s0_bitnet`) | 9,77 | 0,65 | **0,48** | **Rattle `proved-o3`** (`20,6×` vs `Py+`, `1,36×` vs Rust) |
| **4. Expert S1 — Mamba S6 SSM** (`s1_mamba`) | 34,97 | 8,57 | **6,78** | **Rattle `proved-o3`** (`5,16×` vs `Py+`, `1,26×` vs Rust) |
| **5. Expert S2 — GNN CSR** (`s2_gnn`) | 5,12 | **0,17** | 0,19 | **Rust** (`30,8×` vs `Py+`) |
| **6. Expert S3 — Décodeur GQA** (`s3_dec`) | 23,12 | **2,92** | 3,90 | **Rust** (`7,93×` vs `Py+`) |
| **7. Vérificateur / Garde-fou** (`ver`) | 2,00 | **0,046** | **0,046** | **Rattle `proved-o3`** (`43,4×` vs `Py+`, preuve formelle `AnTT`) |
| **Cumul Streaming `32` requêtes** | `122,80 ms` | `18,73 ms` | `18,93 ms` | **Hybride `Rust + Rattle` = `16,77 ms`** (**`7,32×` vs `Py+`**, **`-10,4 %` vs tout-Rust**) |

---

## 4. Comparaison Cross-Machine (`i7-13700H DDR5 Fedora 44` vs `i5-10600KF DDR4 WSL2`)

1. **Disparition complète du *thrashing* WSL2 (`OpenBLAS` + `Numba`)** : sur Linux natif (`14C/20T`), les effondrements `Python+ MT` constatés sous WSL2 disparaissent (`EX11 Mamba` `3 797 → 117,1 ms` soit `32,4×`, `EX17 GNN` `850,9 → 48,6 ms` soit `17,5×`, `EX18 GAT` `271,1 → 19,2 ms` soit `14,1×`), et le `boot` moyen `Python+` tombe de `1 088,5 ms` à `337,7 ms` (`3,2×` plus rapide).
2. **Avantage natif structurel confirmé sur Linux natif (`16 / 24` MT, `18 / 24` P99, `24 / 24` RAM)** : même sans aucune pénalité WSL2, **Rust** (`12/24`, cumul `3,09 s`) et **Rattle `proved-o3`** (`4/24`, cumul `3,61 s`, `boot 5,5 ms`, RAM `15,3 Mo`) restent largement devant `Python+` (`4,17 s` calcul / **`12,28 s` wall**, `176,8 Mo` RAM) et dominent `100 %` des familles **F5 Transformers (`4/4`)**, **F7 Edge/Quantifié/ODE/NTM (`5/5`, `3,3–6,7×`)** et **F8 Constellation sLLM (`6,08×` / `5,04×`)**.
3. **Architecture Hybride Constellation sLLM invariante d'une machine à l'autre** : sur l'`i7-13700H DDR5` comme sur l'`i5-10600KF DDR4`, exactement le même découpage **Rust** (`Enc` + `Rtr` + `GNN` + `GQA Dec`) + **Rattle `proved-o3`** (`BitNet 1.58-bit` + `Mamba S6` + `Vérificateur AnTT`) produit le temps streaming minimal (`16,77 ms` sur `i7`, `33,15 ms` sur `i5`) avec `5,5–7,8 Mo` de RAM.
