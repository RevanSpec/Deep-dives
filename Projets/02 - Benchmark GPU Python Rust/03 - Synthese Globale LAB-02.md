---
type: analyse
projet: LAB-02
titre: Synthèse Globale LAB-02 — Calcul GPU Python vs Rust vs Rattle-CUDA (16 Exercices, 6 Piles × 2 Machines, 1 232 Runs)
date_creation: 2026-12-24
date_maj: 2026-12-31
tags:
  - cat/analyse
  - lab
  - lab02
  - synthese
  - gpu
  - python
  - rust
  - rattle
  - rattle-cuda
  - pytorch
  - triton
  - cuda
  - wgpu
---

# 🏆 Synthèse Globale LAB-02 — Calcul GPU : Python vs Rust vs `Rattle-CUDA` (`EX01` → `EX16`)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-02]] | [[02 - Cartographie & Protocole LAB-02|Cartographie & Protocole]] | [[Synthese - LAB-02 - i5-10600KF + RTX 3070 + 32 Go DDR4|Fiche RTX 3070 (6 piles)]] | [[Synthese - LAB-02 - i7-13700H + RTX A1000 + 32 Go DDR5|Fiche RTX A1000 (6 piles)]] | [[00 - Dashboard Lab|Dashboard Général du Lab]]

> [!abstract] Verdict exécutif — Campagne complète (`1 232` exécutions sur `2` machines, `6` piles sur les `2` GPU, `192/192` validations + `16` Dual-GPU `Intel UHD`)
> Sur **16 exercices GPU couvrant 4 séries** (Roofline, Physique & Irrégulier, Deep Learning/LLM/`INT4`, 4 Angles Morts GPU), mesurés sur **`NVIDIA RTX A1000 6GB Laptop GPU` (`sm_86`, 35 W TGP, Fedora 44 natif)** + portabilité **`Intel Graphics (RPL-P)`**, et sur **`NVIDIA GeForce RTX 3070 8GB` (`sm_86`, WSL2 + Windows Vulkan)** — avec l'intégration complète de la **6ᵉ pile `Rattle-CUDA proved-o3`** (issue du portage Driver/cuBLAS de `LAB-05`) sur **les deux machines** :
> 1. **En temps Kernel GPU pur (`6` piles sur les 2 GPU)** : **`Rattle-CUDA proved-o3`** s'impose **#1 en accélération géométrique sur les DEUX machines** ! Sur **`RTX A1000` (Fedora 44 natif)**, `Rattle-CUDA` rafle **`7` victoires Kernel (`GM 8,37×` vs CPU 20T)** devant `Python / Triton` (`4`, `6,26×`), `Rust / CUDA` (`3`, `8,11×`), `Rust / wgpu` (`1`, `5,41×`) et `PyTorch` (`1`, `1,36×`) — battant ou égalant `Rust / CUDA` sur **`13 / 16` exercices**. Sur **`RTX 3070` (WSL2 + Win Vulkan)**, `Rattle-CUDA` signe **`3` victoires Kernel** (`EX02`, `EX08`, `EX14`) et prend la **1ʳᵉ place en `GM` (`37,80×` vs `35,74×` `Rust/CUDA` et `30,36×` `Rust/wgpu`, `5` victoires)** grâce à un avantage de **`2,84×`** sur `EX13` (`86,1 ms` vs `244,7 ms` `cudarc` sous WDDM).
> 2. **En temps End-to-End (transferts PCIe inclus)** : **`Rattle-CUDA proved-o3` termine #1 sur les DEUX machines** : sur **`RTX A1000`**, **`6` victoires E2E (`GM 2,94×`, cumul `425,7 ms`, `16 / 16` devant `Rust / CUDA` !)** devant `Rust CPU 20T` (`5`), `Triton` (`3`, `2,19×`) et `PyTorch` (`2`) ; sur **`RTX 3070`**, **#1 en `GM E2E` (`5,78×`), #1 en cumul E2E (`621,3 ms` vs `687,1` `wgpu` / `791,3` `Rust/CUDA`), #1 en wall GPU (`294,4 ms`) et #1 en RAM hôte GPU Linux (`159,1 Mo`)**.
> 3. **Le vrai clivage n'est pas « Python vs Rust/Rattle », mais « Opérateurs pré-fusionnés vs Kernels programmables »** : **`Python / Triton`** talonne `Rattle-CUDA` / `Rust / CUDA` sur la somme des 16 kernels (`259,3 ms` vs `230,0 / 236,7 ms` sur A1000) et gagne `4` exercices (`Scan`, `Stencil`, `SpMV`, `VRAM P99`), alors que **`PyTorch eager`** s'effondre de **`6,8×` à `532×`** dès qu'on sort de ses opérateurs natifs C++/CUDA (`SDPA`, `cuBLAS`, `cuSPARSE`, `Autograd`).
> 4. **Coût système, RAM, Preuve Formelle & Portabilité** : **`Rattle-CUDA`** (`294–298 ms` wall, **`159,1 Mo` `3070` / `236,7 Mo` `A1000`** RSS médian, **`-41` à `-211 Mo`** vs `Rust/CUDA`, `16/16 × 2` prouvés `AnTT` avec `axioms = ["rcuda_sys"]`) et **`Rust / CUDA` / `wgpu`** démarrent **`4,6×` à `11×` plus vite** et consomment **`3×` à `6×` moins de RAM hôte** que `PyTorch` (`953–1 116 Mo`) et `Triton` (`859–1 012 Mo`). De plus, **`Rust / wgpu`** reste la **seule pile** multi-constructeur validée sur **`Intel UHD`** (`16/16` shaders portables).
>
> *(Disqualifié initialement sur `LAB-02`, **Rattle** est désormais intégralement validé sur **`16 / 16` exercices GPU sur les 2 machines** — voir [[Synthese - LAB-02 - i5-10600KF + RTX 3070 + 32 Go DDR4|Synthese RTX 3070]] & [[Synthese - LAB-02 - i7-13700H + RTX A1000 + 32 Go DDR5|Synthese RTX A1000]].)*

---

## 1. Bilan consolidé par série (`EX01` → `EX16`, `RTX A1000 6GB`, `6` piles)

| Série | Exos | Victoires Kernel (`Rattle / CUDA / Triton / wgpu / PyTorch`) | Victoires E2E (`Rattle / CPU / Triton / PyTorch / CUDA`) | GM Kernel vs CPU (`PyTorch / Triton / CUDA / Rattle / wgpu`) | GM E2E vs CPU (`PyTorch / Triton / CUDA / Rattle / wgpu`) |
|---|---:|---|---|---|---|
| 🔵 **S1 — Fondamentaux & Roofline** (`EX01`–`EX04`) | 4 | 1 / 1 / 1 / 1 / 0 | 1 / **3** / 0 / 0 / 0 | `2,19×` / `7,38×` / **`7,95×`** / **`7,95×`** / `6,27×` | `0,53×` / `0,69×` / `0,81×` / **`0,86×`** / `0,46×` |
| 🟠 **S2 — Physique & Irrégulier** (`EX05`–`EX08`) | 4 | 1 / 1 / **2** / 0 / 0 | **2** / 0 / **2** / 0 / 0 | `0,52×` / `6,90×` / `9,94×` / **`10,47×`** / `7,49×` | `0,44×` / `4,72×` / `6,96×` / **`7,34×`** / `4,93×` |
| 🟢 **S3 — Deep Learning & LLM** (`EX09`–`EX12`) | 4 | **2** / 1 / 0 / 0 / 1 | 1 / 1 / 0 / **2** / 0 | `3,10×` / `6,65×` / `10,20×` / **`10,60×`** / `5,82×` | `1,77×` / `2,71×` / `3,47×` / **`3,74×`** / `1,93×` |
| 🔴 **S4 — 4 Angles Morts GPU** (`EX13`–`EX16`) | 4 | **3** / 0 / 1 / 0 / 0 | **2** / 1 / 1 / 0 / 0 | `0,99×` / `4,54×` / `5,37×` / **`5,57×`** / `3,14×` | `0,79×` / `2,59×` / `3,04×` / **`3,19×`** / `1,72×` |
| **TOTAL GLOBAL (`EX01` → `EX16`)** | **16** | **7 / 3 / 4 / 1 / 1** | **6 / 5 / 3 / 2 / 0** | **`1,36×` / `6,26×` / `8,11×` / `8,37×` / `5,41×`** | **`0,75×` / `2,19×` / `2,77×` / `2,94×` / `1,66×`** |

---

## 2. Empreinte globale : Temps cumulés, Démarrage & RAM hôte (`RTX A1000`, `6` piles)

| Pile | Cumul Kernel (16 exos) | Cumul E2E (16 exos) | Wall médian (processus) | RAM hôte moyenne (`Max RSS`) | RAM hôte médiane | Portabilité GPU |
|---|---:|---:|---:|---:|---:|---|
| **Rust CPU (20 threads)** | `2 254,2 ms` | `2 254,2 ms` | **`111,4 ms`** | **`141,5 Mo`** | **`63,6 Mo`** | CPU universel |
| **`Rattle-CUDA` (`proved-o3`)** | **`230,0 ms`** | **`425,7 ms`** | `297,8 ms` | **`308,9 Mo`** | **`236,7 Mo`** | NVIDIA CUDA (`axioms = ["rcuda_sys"]`) |
| **Rust / CUDA (`cudarc`)** | `236,7 ms` | `448,4 ms` | `340,3 ms` | `393,8 Mo` | `313,2 Mo` | NVIDIA CUDA uniquement |
| **Python / Triton (`3.9`)** | `259,3 ms` | `485,3 ms` | `1 679,3 ms` | `1 082,8 Mo` | `1 012,4 Mo` | NVIDIA (+ ROCm) |
| **Rust / `wgpu` (Vulkan)** | `413,8 ms` | `737,2 ms` | **`267,2 ms`** | `402,0 Mo` | `305,4 Mo` | **Multi-GPU (NVIDIA, Intel, AMD, Apple, Web)** |
| **Python / PyTorch (`2.16`)** | `5 916,4 ms` | `6 145,8 ms` | `1 553,3 ms` | `1 139,1 Mo` | `1 115,9 Mo` | NVIDIA (+ ROCm/MPS) |

> [!tip] Stabilité thermique & enveloppe `35 W` TGP
> Sur l'ensemble des **560 exécutions**, la `RTX A1000 6GB` est restée entre **`42 °C` et `51 °C`** (puissance instantanée `12–30 W`, jamais bridée au plafond `35 W`). L'horloge SM est restée parfaitement stable, garantissant une reproductibilité exemplaire (`stdev < 0,1 %` sur la quasi-totalité des kernels).

---

## 3. Les 8 Cas Limites & 4 Angles Morts — Ce que les chiffres prouvent vraiment

### A. Le Mur PCIe et comment le briser (`EX01`, `EX03`, `EX04`, `EX10`, `EX16` vs `EX14`)
- Sur les 5 exercices *memory-bound* exécutés en **une seule passe synchrone paginée**, **89 % à 95 % du temps E2E** est absorbé par les copies PCIe H2D/D2H → **`Rust CPU` gagne 5 fois sur 5 en End-to-End** (`EX01`, `EX03`, `EX04`, `EX10`, `EX16`).
- Dès qu'on active **mémoire hôte épinglée (*Pinned DMA*) + 4 *streams* asynchrones** (`EX14`), le temps total chute de **`31,0 ms` → `6,57 ms` (`Triton`, gain `4,72×`)** et **`30,7 ms` → `6,71 ms` (`Rust CUDA`, gain `4,57×`)**, atteignant **`20,4 GB/s` bidirectionnels calcul inclus** (**`18,2×` plus rapide que le CPU**).
- En revanche, **`Rust / wgpu`** paie l'absence de DMA *pinned* direct dans WebGPU (`30,9 ms` vs `6,7 ms` CUDA sur `EX14` — **facteur `4,6×`**).

### B. Fusion de Kernels & Explosion VRAM (`EX01`, `EX05`, `EX10`, `EX11`)
- Dès qu'une chaîne d'opérations n'est pas couverte par un opérateur C++/CUDA unique dans PyTorch, le mode *eager* matérialise tous les tenseurs intermédiaires en GDDR6 :
  - `EX01` (5 ops) : PyTorch `576 Mo` VRAM (`14,08 ms`, plus lent que CPU) vs `256 Mo` (`2,11 ms` `Rust wgpu`/`CUDA`, **`6,66×`**).
  - `EX05` (N-Corps SRAM) : PyTorch `289 Mo` VRAM (`328,4 ms`) vs `0,4 Mo` SRAM (`2,32 ms` `Rust CUDA`, **`141,9×`**).
  - `EX10` (`RMSNorm+RoPE+SwiGLU`) : PyTorch **`1 056 Mo` VRAM (`28,6 ms`)** vs `416 Mo` (`4,23 ms` `Rust CUDA`, **`6,76×`**).
  - `EX11` (`INT4 Q4_0` LLM decode) : PyTorch déquantifie en VRAM **`380 Mo` (`147,2 ms`)** vs décompression en registres **`26,9 Mo` (`2,27 ms` `Rust CUDA` = `124,1 GB/s` / `794 GB/s` équiv. FP32 = `64,8×` plus rapide !)**.

### C. Contention Atomique, Coalescence & Déséquilibre *Power-Law* (`EX04`, `EX06`, `EX07`)
- **Hotspot 90 % sur 4 bins (`EX04`)** : `torch.bincount` s'effondre de `2,13 ms` à **`11,55 ms`** (`13,67 ms` total, **`25,5×` plus lent** que la privatisation SRAM de `Rust CUDA` `0,537 ms` et `Rust wgpu` `0,543 ms`, insensibles au hotspot).
- **Coalescence (`EX06`)** : l'accès par colonnes coûte `6,98×` à PyTorch, `3,85×` au CPU, `3,65×` à Triton et `1,20–1,33×` à CUDA/wgpu.
- **Graphe *Power-Law* `1024×` (`EX07`)** : un kernel naïf *1 thread/ligne* plafonne à `45,4 ms` (CUDA) et `139,5 ms` (wgpu) ; le passage en **CSR-Adaptatif + CSR-Vector 16 threads** accélère CUDA de `3,49×` (`13,0 ms`) et wgpu de `9,12×` (`15,3 ms`), tandis que **`Triton` (`11,21 ms`) devance même NVIDIA `cuSPARSE` (`11,74 ms`)**.

### D. Divergence de Warps & Mur matériel `FP64` 1:64 (`EX08`)
- Sans *early-exit* par pixel, `PyTorch eager` explose à **`4 390 ms`** (**`532×` plus lent** que `Rust CUDA` `8,25 ms`).
- Sur la sonde `FP64` (`512²`), le bridage matériel `1:64` d'Ampere `GA107` est mesuré à **`54,3×`** (`Rust CUDA` `28,8 ms`) et **`51,5×`** (`Triton` `37,4 ms`) : **le CPU `i7-13700H` (`26,1 ms`, ratio `1,10×`) bat la RTX A1000 en `FP64`**, et `WGSL` (`wgpu`) ne dispose pas de `f64` natif.

### E. Tensor Cores `FP16` (`EX02`, `EX09`) — Le territoire roi du Deep Learning
- **`EX02` GEMM `FP16`** : `Rust CUDA cuBLAS` **`12,92 TFLOP/s` (`1,33 ms`)** ≈ `PyTorch cuBLAS` **`12,56 TFLOP/s` (`1,37 ms`)** > `Triton` `7,59 TFLOP/s` (`2,27 ms`).
- **`EX09` FlashAttention `FP16`** : `PyTorch SDPA` **`15,71 TFLOP/s` (`0,547 ms`)** ≈ `Triton` **`15,31 TFLOP/s` (`0,561 ms`)** — **`280×` le débit `FP32` du CPU 20 threads** avec seulement `32–40 Mo` de VRAM !

### F. Les 4 Angles Morts GPU résolus (`EX13` → `EX16`)
- **AM #1 — *Kernel Launch Overhead* (`EX13`, `10 000` lancements)** : sur Linux natif, **`Rattle-CUDA` (`1,95 µs/launch`, `19,52 ms`, `512,4 kL/s`)** devance **`Rust CUDA` (`2,08 µs`, `20,80 ms`)**, le CPU L1 (`20,84 ms`), `Rust wgpu` (`2,51 µs`), `PyTorch` (`2,60 µs`) et **`Triton` (`7,37 µs`, `73,69 ms`)** ; sous WSL2 (`RTX 3070`), `Rattle-CUDA` (`8,61 µs`) creuse un facteur `2,84×` face à `Rust CUDA` (`24,47 µs`).
- **AM #2 — PCIe & Streams (`EX14`)** : **`Rattle-CUDA` (`6,29 ms`, `21,33 GB/s`)** établit le record PCIe Gen4 devant `Triton` (`6,57 ms`, `20,42 GB/s`) et `Rust CUDA` (`6,71 ms`, `20,00 GB/s`), loin devant `Rust wgpu` (`30,87 ms`) et `PyTorch eager` (`116,5 ms`).
- **AM #3 — Pression VRAM `2,8–3,2 GiB` & `P99` (`EX15`)** : grosse surprise ! **`Triton` + `CUDACachingAllocator`** domine largement en latence tail (**`P50 = 0,405 ms` · `P99 = 1,197 ms` · `Max = 1,227 ms`**, `2 034 ops/s`) devant **`Rust CUDA` (`cuMemAllocAsync` : `P99 = 2,717 ms`, `Max = 3,458 ms`)** et **`Rust wgpu` (`P99 = 5,267 ms`)**, alors que **`PyTorch eager`** s'effondre (`P99 = 15,36 ms`, `Max = 22,15 ms`) à cause des tenseurs temporaires de `128 Mo` alloués à chaque opérateur non fusionné !
- **AM #4 — Portabilité Multi-GPU (`EX16`)** : **`Rust / wgpu`** égale `Rust CUDA` sur la `RTX A1000` (**`1,626 ms` = `123,85 GB/s`** vs `1,628 ms`), **et exécute le même binaire + mêmes shaders `WGSL` sur l'iGPU `Intel UHD`** (`10,55 ms` kernel, ratio `6,49×`, validé à `< 1e-3`).

---

## 4. Matrice de décision GPU — Quelle pile choisir ?

| Cas d'usage | Pile recommandée | Pourquoi (preuves LAB-02) |
|---|---|---|
| **Inférence LLM locale / quantification (`INT4`/`Q4_0`), moteur de production léger, faible latence & RAM** | **`Rattle-CUDA` (`proved-o3`)** ou **Rust / CUDA (`cudarc`)** | **`Rattle-CUDA`** : **#1 GM Kernel & E2E sur les 2 GPU** (`37,80×`/`5,78×` `RTX 3070`, `8,37×`/`2,94×` `RTX A1000` avec `7` K / `6` E2E), `-41` à `-211 Mo` RAM vs Rust (`159`/`237 Mo`), `EX13` `1,07–2,84×` et contrats hôte prouvés `AnTT`. **`Rust/CUDA`** : écosystème mature, `NVRTC` JIT intégré, `cuBLAS`/Pinned DMA complets. |
| **Prototypage rapide de kernels GPU personnalisés en Python (ML, Stencil, Sparse, FlashAttention `FP16`)** | **Python / Triton** | **2ᵉ en victoires sur A1000 (`4/16`, GM `6,26×`)**, bat `cuSPARSE` (`EX07`), brille en `FP16` (`15,3 TFLOP/s`), `P99 = 1,20 ms` avec `CUDACachingAllocator`. Attention aux micro-kernels (`7,4 µs/launch`) et au wall `1,68 s`. |
| **Recherche & Entraînement Deep Learning standard (`SDPA`, `Autograd`, `cuBLAS`)** | **Python / PyTorch** | Productivité imbattable sur `EX09` (`15,7 TFLOP/s` `FP16` en 1 ligne) et `EX12` (`30,6 ms` E2E en 15 lignes). **Ne jamais l'utiliser en *eager*** sur des chaînes custom, de la quantification bit-à-bit ou du contrôle divergent (`EX05/08/10/11`). |
| **Applications graphiques/compute multi-constructeurs (NVIDIA + Intel + AMD + Apple + Web)** | **Rust / `wgpu` (Vulkan/WGSL)** | **Seule pile portable validée sur RTX A1000 ET Intel UHD**, démarrage GPU le plus rapide (`267 ms`), sature la VRAM à `127 GB/s` (`EX01/04/10/16`). Limites mesurées : pas de Tensor Cores natifs, pas de `f64` WGSL, staging PCIe `4,6×` plus lent que CUDA Pinned. |
| **Calculs `FP64` sur GPU grand public / tâches *memory-bound* en une passe `< 100 Mo`** | **Rust CPU (multi-thread)** | Bat la RTX A1000 en `FP64` (`26,1 ms` vs `28,8 ms`) et gagne **5/16 exercices en End-to-End** grâce à l'absence de transfert PCIe et une RAM médiane de `63,6 Mo`. |
