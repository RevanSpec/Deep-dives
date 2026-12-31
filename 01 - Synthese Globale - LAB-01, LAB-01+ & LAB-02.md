---
type: analyse
titre: Synthèse Globale Transversale — LAB-01 → LAB-05 (CPU · OS · GPU · Moteurs · Architectures NN & Rattle-CUDA)
date_creation: 2026-12-24
date_maj: 2026-12-31
tags:
  - cat/analyse
  - lab
  - synthese
  - benchmark
  - cpu
  - gpu
  - systeme
  - llm
  - rendu-3d
  - physique
  - architectures-nn
  - constellation-sllm
  - python
  - python-plus
  - rust
  - rattle
  - pytorch
  - triton
  - cuda
  - wgpu
---

# 🌐 Synthèse Globale du Lab — `LAB-01` → `LAB-05` (CPU · OS · GPU · Moteurs · Architectures NN & `Rattle-CUDA`)

← Retour au [[00 - Dashboard Lab|Dashboard Général du Lab]] | [[Projets/01 - Benchmark Python Rust Rattle/05 - Synthese Globale LAB-01|Synthèse LAB-01]] | [[Projets/01 - Benchmark Python Rust Rattle/06 - Analyse Python+ (NumPy SciPy Numba) - Campagne i7-13700H|Analyse LAB-01+]] | [[Projets/02 - Benchmark GPU Python Rust/03 - Synthese Globale LAB-02|Synthèse LAB-02]] | [[Projets/03 - Benchmark Systemes Moteurs & Architectures Completes/03 - Synthese Globale LAB-03|Synthèse LAB-03]] | [[Projets/04 - Benchmark Architectures Reseaux de Neurones & Constellation sLLM/03 - Synthese Globale LAB-04 & Guide Constellation sLLM|Synthèse LAB-04 & Constellation sLLM]] | [[Projets/05 - Exploration Rattle-CUDA/00 - Dashboard Projet|Dashboard LAB-05]]

> [!abstract] Verdict exécutif transversal (`6 220+` exécutions sur `2` machines, `84` exercices uniques + `3` jalons `Rattle-CUDA`, `9` familles de piles, **`12 / 12` campagnes machine `100 %` validées**, **`Rattle / Rattle-CUDA proved-o3` validé `84 / 84` sur les 2 machines**)
> Au terme des **six campagnes complètes du Lab** couvrant le spectre du calcul scientifique, des systèmes et de l'IA moderne — calcul **CPU & preuve formelle (`LAB-01` & `LAB-01+`, 28 exercices)**, **kernels GPU hétérogènes (`LAB-02`, 16 exercices, `6` piles)**, **systèmes, moteurs & architectures complètes (`LAB-03`, 16 exercices)**, **architectures de réseaux de neurones *from scratch* & Constellation sLLM (`LAB-04`, 24 architectures en 8 familles)** et **portage GPU `Rattle-CUDA` & preuve formelle Host$\leftrightarrow$GPU (`LAB-05`)** — six vérités empiriques redessinent la carte des langages :
> 1. **En micro-calcul numérique dense isolé, Python compilé (`Python+` / `Triton` / `PyTorch`) rivalise avec les langages natifs** : sur CPU, `Python+` remporte `10` (`i5`) à `16` (`i7`, `8/11` ML) exercices sur `28` en 4 colonnes et **`8 / 24` sur les 2 machines** (`12/24` `i5` & `10/24` `i7` en `1T`) en `LAB-04` sur les architectures BLAS-denses (`ResMLP`, `LSTM`, `RWKV`) et `FFT` (`Hyena` via `PocketFFT`). Sur GPU, `Triton` talonne `Rattle-CUDA` / `Rust/CUDA` et **`torch.compile` gagne l'entraînement statique `EX04`**.
> 2. **Dès qu'on sort des GEMM denses ou qu'on assemble un système/moteur complet (`LAB-03` & `LAB-04`), le natif (`Rust` + `Rattle`) prend une avance écrasante** : **`14 / 16` (`RTX 3070`) et `13 / 16` (`RTX A1000`)** en `LAB-03`, et **`16 / 24` en `MT` sur les 2 machines** (`19/24` `i5` & `18/24` `i7` en latence streaming `B=1 P99`) sur les 24 architectures de **`LAB-04`** (convolutions, graphes `GNN/GAT`, `BitNet 1.58-bit / Q4_0` `3,8×–6,4×`, `Neural ODE` `6,7×–8,2×`, `NTM` `4,1×–5,3×`, et **Constellation sLLM `EX24` `5,0×–7,4×`**).
> 3. **La « taxe système » (démarrage, RAM hôte, micro-latence `P99`) reste une frontière infranchissable** : **`Rattle proved-o3`** (`0,8–8,5 ms` boot, `2,4 Mo` `LAB-01` / **`15,3–15,4 Mo` `LAB-04`**, plancher `0,38 Mo` sans `glibc`, `0,19 KiB/conn` C10K) et **`Rust`** (`1–9 ms` CPU, `16,1–16,7 Mo` `LAB-04`) consomment **`11×` à `61×` moins de RAM en CPU** et **`3×` à `6×` moins de RAM hôte en GPU** que `Python+`/`Triton`/`PyTorch` (`147–177 Mo` CPU, `0,95–1,33 Go` GPU).
> 4. **`Rattle` & `Rattle-CUDA` (`proved-o3` `AnTT`) franchissent les deux murs — Réseaux de Neurones (`LAB-04`) ET GPU NVIDIA (`LAB-05` → `LAB-02` & `LAB-03`)** : validé sur **`84 / 84` exercices sur les DEUX machines** ! En **`LAB-02`**, `Rattle-CUDA` finit **#1 `GM` Kernel & E2E sur les 2 GPU** (`37,80×`/`5,78×` `RTX 3070` et **`8,37×`/`2,94×` + `7` K / `6` E2E sur `RTX A1000`**, `16/16` devant `Rust/CUDA` en E2E). En **`LAB-03`**, il passe à **`5/16` victoires sur `RTX A1000`** (`EX06`, `EX11 556 tok/s / 17,06 tok/J`, `EX12`, `EX13`, `EX15`) + `2/16` sur `RTX 3070`, avec **`-41` à `-326 Mo` de RAM hôte** et une taxe FFI mesurée à **`+0,7 ns/call`** sur Linux natif (`LAB-05`) + **`3/3` bugs Host$\leftrightarrow$GPU rejetés à la compilation**.
> 5. **`Rust / wgpu` (Vulkan/WGSL) s'impose comme la référence portable multi-constructeurs** : validé sur `RTX A1000`, `Intel UHD` (`16/16` `LAB-02` + `4/4` `LAB-03` Piste D) et `RTX 3070`, il bat `CUDA` nu sur le pipeline *GPU-Driven* (`2 820` / `1 892 FPS`) et le fluide `SPH` `262k` (`250,3` / `98,3 MPart·steps/s`) — et l'iGPU `Intel UHD` en `wgpu` bat même `Triton` sur `RTX A1000` sur `3/4` exercices de la Piste D.
> 6. **Architecture optimale de Constellation sLLM invariante d'une machine à l'autre (`LAB-04`)** : atelier d'entraînement/LoRA hors-ligne en **`Python+` / `PyTorch`**, puis inférence **100 % native hybride `Rust` (orchestrateur, GNN, CNN, Décodeur GQA, NTM) + `Rattle proved-o3` (BitNet 1.58b, Mamba S6, Garde-fou & Routeur critique)** → **`33,15 ms` (`i5`, `8,98×`)** et **`16,77 ms` (`i7`, `7,32×`)** en streaming, RAM divisée par `22–31×`, boot divisé par `60–150×`.

---

## 1. Panorama consolidé des six campagnes (`LAB-01` → `LAB-05`)

> [!warning] Rigueur méthodologique — Séparation stricte des deux machines (1 fiche dédiée par lab et par machine)
> Les chiffres absolus ne sont jamais mélangés d'une machine à l'autre ; chaque projet dispose de fiches de synthèse machine et de fichiers JSON séparés :
> - **Machine 1 — `i5-10600KF + RTX 3070 + 32 Go DDR4`** (`6C/12T @ 4,10 GHz`, PCIe Gen3, `RTX 3070 8 Go`, WSL2 `Ubuntu-26.04` + Windows 11 Vulkan `wgpu`) : **6 / 6 labs exécutés et validés (`LAB-01`, `LAB-01+`, `LAB-02`, `LAB-03`, `LAB-04`, `LAB-05`)**.
> - **Machine 2 — `i7-13700H + RTX A1000 + 32 Go DDR5`** (`14C/20T`, PCIe Gen4, `RTX A1000 6 Go 35 W` + `Intel UHD`, Fedora 44 Linux natif + NVMe direct + Vulkan Linux natif) : **6 / 6 labs exécutés et validés (`LAB-01`, `LAB-01+`, `LAB-02`, `LAB-03`, `LAB-04`, `LAB-05`)**.

| Lab | 🖥️ Fiche `i5-10600KF + RTX 3070 + 32 Go DDR4` | 💻 Fiche `i7-13700H + RTX A1000 + 32 Go DDR5` |
|---|---|---|
| **LAB-01** | 🟢 [[Projets/01 - Benchmark Python Rust Rattle/Synthese - LAB-01 - i5-10600KF + RTX 3070 + 32 Go DDR4\|Synthese - LAB-01 (i5 + RTX 3070)]] (`Rattle 16–12 Rust`, `2,45 Mo`) | 🟢 [[Projets/01 - Benchmark Python Rust Rattle/Synthese - LAB-01 - i7-13700H + RTX A1000 + 32 Go DDR5\|Synthese - LAB-01 (i7 + RTX A1000)]] (`Rattle 14–14 Rust`, `2,43 Mo`, `28/28 proved-o3`) |
| **LAB-01+** | 🟢 [[Projets/01 - Benchmark Python Rust Rattle/Synthese - LAB-01+ - i5-10600KF + RTX 3070 + 32 Go DDR4\|Synthese - LAB-01+ (i5 + RTX 3070)]] (`4` col. : `Rt 12 / Py+ 10 / Rs 6`) | 🟢 [[Projets/01 - Benchmark Python Rust Rattle/Synthese - LAB-01+ - i7-13700H + RTX A1000 + 32 Go DDR5\|Synthese - LAB-01+ (i7 + RTX A1000)]] (`4` col. : `Py+ 16 / Rt 7 / Rs 5`, `112/112` ✅) |
| **LAB-02** | 🟢 [[Projets/02 - Benchmark GPU Python Rust/Synthese - LAB-02 - i5-10600KF + RTX 3070 + 32 Go DDR4\|Synthese - LAB-02 (i5 + RTX 3070)]] (`6` piles : **`Rattle-CUDA` #1 GM `37,80×`** · `wgpu 5 / CUDA 4 / Rt 3 / Tr 2 / PT 2`) | 🟢 [[Projets/02 - Benchmark GPU Python Rust/Synthese - LAB-02 - i7-13700H + RTX A1000 + 32 Go DDR5\|Synthese - LAB-02 (i7 + RTX A1000)]] (`6` piles + UHD : **`Rattle-CUDA` #1 `7` K / `6` E2E · `GM 8,37×`** · `Rt 7 / Tr 4 / CUDA 3 / wgpu 1 / PT 1`) |
| **LAB-03** | 🟢 [[Projets/03 - Benchmark Systemes Moteurs & Architectures Completes/Synthese - LAB-03 - i5-10600KF + RTX 3070 + 32 Go DDR4\|Synthese - LAB-03 (i5 + RTX 3070)]] (`129` configs · **`Rattle 16/16`** · `Rust 12 / Rt 2 / Tr 1 / PT 1`) | 🟢 [[Projets/03 - Benchmark Systemes Moteurs & Architectures Completes/Synthese - LAB-03 - i7-13700H + RTX A1000 + 32 Go DDR5\|Synthese - LAB-03 (i7 + RTX A1000)]] (`133` configs · **`Rattle 16/16`** · `Rust 8 / Rt 5 / Tr 2 / PT 1` + `Intel UHD 4/4`) |
| **LAB-04** | 🟢 [[Projets/04 - Benchmark Architectures Reseaux de Neurones & Constellation sLLM/Synthese - LAB-04 - i5-10600KF + RTX 3070 + 32 Go DDR4\|Synthese - LAB-04 (i5-10600KF)]] (`24/24` ✅ & `proved-o3` · `Rust 10 · Py+ 8 · Rattle 6` · `EX24 7,4×`) | 🟢 [[Projets/04 - Benchmark Architectures Reseaux de Neurones & Constellation sLLM/Synthese - LAB-04 - i7-13700H + RTX A1000 + 32 Go DDR5\|Synthese - LAB-04 (i7-13700H)]] (`24/24` ✅ & `proved-o3` · `Rust 12 · Py+ 8 · Rattle 4` · `EX24 34,7 ms` / hybride `16,8 ms`) |
| **LAB-05** | 🟢 [[Projets/05 - Exploration Rattle-CUDA/Synthese - LAB-05 - i5-10600KF + RTX 3070 + 32 Go DDR4\|Synthese - LAB-05 (i5 + RTX 3070)]] (`Rattle-CUDA` Voie A `100 % proved-o3` · `3/3` rejets `AnTT` → relancé sur `28/28` GPU de `LAB-02` & `LAB-03`) | 🟢 [[Projets/05 - Exploration Rattle-CUDA/Synthese - LAB-05 - i7-13700H + RTX A1000 + 32 Go DDR5\|Synthese - LAB-05 (i7 + RTX A1000)]] (`100 % proved-o3` · `TTFK 105,6 ms` `-15,4 %` · `EX02 +0,7 ns/call` · `-34,0 Mo` RAM · `3/3` rejets `AnTT`) |

| Critère | **LAB-01** *(CPU)* | **LAB-01+** *(4 col.)* | **LAB-02** *(GPU `6` piles)* | **LAB-03** *(Systèmes & Moteurs)* | **LAB-04** *(24 Archis NN)* | **LAB-05** *(`Rattle-CUDA`)* | **TOTAL LAB** |
|---|---|---|---|---|---|---|---|
| **Périmètre** | 28 exos (`EX01`–`28`) | Mêmes 28 exos | 16 exos (`EX01`–`16`) | 16 exos (`4` pistes) | **24 archis** (`8` familles) | Phase 0 + `J1`–`J3` (`AnTT`) | **84 exos + 3 jalons** |
| **Plateformes** | `i5` WSL2 + `i7` Fed44 | `i5` WSL2 + `i7` Fed44 | `3070` + `A1000` + `UHD` | `3070` + `A1000` + `UHD` | `i5` WSL2 + `i7` Fed44 | `3070` WSL2 + `A1000` Fed44 | **2 CPU · 3 GPU · 2 OS** |
| **Piles comparées** | `Py` · `Rs` · **`Rt`** | `Py` · **`Py+`** · `Rs` · **`Rt`** | `CPU`·`PT`·`Tr`·`CUDA`·**`Rt`**·`wgpu` | `Rs`·**`Rt/CUDA`**·`PT`·`Tr`·`Py` | **`Py+`** · **`Rust`** · **`Rattle`** | `Rust/CUDA` vs **`Rattle-CUDA`** | **9 familles de piles** |
| **Exécutions** | `504` runs | `1 344` runs (`2` m.) | `1 232` runs (`2` m.) | `~1 310` runs (`262` cfg) | **`1 728` runs** (`2` m.) | `120+` runs + `6` rejets `J3` | **`6 220+` runs** |
| **Validations** | **`168/168`** (`100 %`) | **`224/224`** (`100 %`) | **`192/192`** (+ `16` UHD) | **`32/32`** (`262/262` cfg) | **`48/48`** (`proved-o3` `2/2`) | **`100 %`** + `3/3 × 2` rejets | **`100 %` validés** |
| **Vainqueur calcul** | `i5`: **Rt `16–12`** · `i7`: `14–14` | `i5`: **Rt `12`** · `i7`: **Py+ `16`** | **Rt-CUDA #1 GM `2/2`** (`37,8×` / `8,37×`) | `3070`: **Rs `12`/Rt `2`** · `A1000`: **Rs `8`/Rt `5`** | `i5`: **Rs `10`/Py+ `8`/Rt `6`** · `i7`: **Rs `12`/Py+ `8`/Rt `4`** | FFI **`+0,7 ns`** Linux (`-34 Mo`) | — |
| **Boot / Démarrage** | Rt `0,8–1,8 ms` | `Py+` `311–781 ms` | `wgpu 267` · **`Rt 294–298`** · `Py 1,6 s` | `Rs/Rt 0,5–1,5 s` vs Inductor `5–22 s` | **Rt `5,5–8,5 ms`** vs **`Py+ 338–1 089 ms`** | `TTFK 105,6 ms` (`-15,4 %`) | — |
| **RAM (`Max RSS`)** | Rt **`2,4 Mo`** | `Py+` `147–149 Mo` | **`Rt 159–237`** · `CUDA 231–313` · `Py 1,1 Go` | Rt `1,7–58 Mo` · `Rt-CUDA -45 à -326 Mo` | **Rt `15,3–15,4 Mo`** vs **`Py+ 177 Mo`** | **`-32` à `-34 Mo`** vs Rust | — |
| **Statut** | 🟢 **Terminé (`2/2`)** | 🟢 **Terminé (`2/2`)** | 🟢 **Terminé (`2/2`)** | 🟢 **Terminé (`2/2`)** | 🟢 **Terminé (`2/2`)** | 🟢 **Terminé (`2/2`)** | 🟢 **12 / 12 Terminés** |

---

## 2. Graphe de répartition des Points Forts & Points Faibles par Langage / Pile (`9` Axes)

> [!tip] Méthodologie de notation empirique (`0 → 100` sur `9` axes orthogonaux)
> Chaque pile est notée de `0` (non applicable / disqualifié) à `100` (référence absolue mesurée dans le Lab) sur **`9` axes couvrant l'intégralité des `84` exercices** : **Calcul CPU** (`LAB-01/01+`), **Systèmes/OS/IO** (`LAB-01 S5` + `LAB-03 B`), **GPU Compute & DL** (`LAB-02` + `LAB-03 A`), **Inférence LLM** (`LAB-02 S3` + `LAB-03 C`), **3D & Physique** (`LAB-03 D`), **Sobriété RAM/Boot**, **Latence `P99` & Stabilité**, **Portabilité & Productivité**, et désormais **Architectures NN & Constellation sLLM** (`LAB-04`).

### 2.1 Cartographie visuelle complète — 8 Radars individuels + Matrice `8 Piles × 9 Axes`

![Répartition empirique des forces et faiblesses par langage](Assets/profil_forces_faiblesses_langages.png)

### 2.2 Comparaison directe (Mermaid natif) — Indice de Polyvalence sur `9` axes & Empreinte RAM

```mermaid
xychart-beta
    title "Score moyen transversal sur 9 axes (0-100, LAB-01 a LAB-04)"
    x-axis ["Rust CUDA", "Rust wgpu", "Rust CPU", "Rattle", "Triton", "PyTorch", "Python+", "Python pur"]
    y-axis "Score moyen (/100)" 0 --> 100
    bar [87.1, 82.3, 70.3, 59.4, 53.7, 49.9, 49.8, 27.2]
```

```mermaid
xychart-beta
    title "Empreinte RAM hote typique Max RSS (Mo - plus bas = plus sobre)"
    x-axis ["Rattle (L1)", "Rust (L1)", "Rattle (L4)", "Rust (L4)", "Py+ (L4)", "Rust CUDA", "Triton", "PyTorch"]
    y-axis "Max RSS (Mo)" 0 --> 1400
    bar [2.45, 4.15, 15.44, 16.74, 177.44, 313, 1193, 1280]
```

### 2.3 Fiche analytique Forces / Faiblesses de chaque langage & pile (preuves chiffrées `LAB-01` → `LAB-04`)

| Langage / Pile | Moy. `/100` | Répartition (`Forts ≥65` / `Moy.` / `Faibles <35`) | 🟢 Points forts majeurs (preuves mesurées) | 🔴 Points faibles majeurs (preuves mesurées) |
|---|---:|---|---|---|
| **Rust / CUDA** (`cudarc · NVRTC · cuGraph`) | **`87,1`** | **`8` forts** · `1` moy. · `0` faible | **#1 GPU & LLM** (`8/16` `LAB-02`, `8/16` `LAB-03`, **`4/4` Piste C** : `496`/`2 089`/`1 174`/`290 tok/s`) · `EX13` `524 MRays/s` · `EX15` `P99 0,428 ms` · idéal pour les nœuds lourds GPU d'une constellation sLLM. | **Verrouillage 100 % NVIDIA** · code NVRTC/PTX verbeux · pas d'Autograd natif (`EX04` battu par `torch.compile`). |
| **Rust / `wgpu`** (`Vulkan / WGSL`) | **`82,3`** | **`8` forts** · `1` moy. · `0` faible | **Pile la plus équilibrée** · **#1 3D & Fluide** (`EX14` **`2 820 FPS`**, `EX16` **`250 MPart·steps/s`**) · **seule pile validée Multi-GPU** (`RTX A1000` + `Intel UHD` + `RTX 3070`) · démarrage GPU record (`267 ms`). | **Pas de Tensor Cores `FP16`** ni `f64` WGSL · staging PCIe **`4,6×` plus lent** (`EX14` `LAB-02`) · écosystème LLM encore jeune. |
| **Rust CPU / OS** (`-O3 LTO · AVX2 · Rayon · io_uring`) | **`70,3`** | **`6` forts** · `1` moy. · `2` faibles | **#1 Systèmes/OS (`3/4` `LAB-03 B`) & #1 Victoires `LAB-04` (`10/24 MT`, `13/24 B=1 P99`, GM `1,71×`)** : convolutions `3/3`, `KAN`, `MoE`, `GNN` (`12,9 µs`), `ODE` (`8,2×`), `NTM` (`5,3×`), **Constellation `EX24` `62,2 ms` (`7,4×`)** · `4–17 Mo` RAM. | **Sans GPU** (`1×` baseline `LAB-02`, `7 MRays/s` `EX13`, `16 FPS` `EX14`) · `-C target-cpu=native` indispensable en AVX2/FMA. |
| **Rattle** (`proved-o3` AnTT + **`Rattle-CUDA`**) | **`59,4`** *(CPU pur — hors bonus `LAB-05`)* | **`5` forts** *(CPU)* · **GPU validé `2/2` (`LAB-05`)** | **#1 Sobriété RAM (`18/24` `LAB-04` `2/2`, `0,38–15,4 Mo`)** · **Désormais `84/84` exercices validés sur les `2` machines (`LAB-02` #1 GM `37,80×` `3070` & `8,37×` / `7` K / `6` E2E `A1000` · `LAB-03` `16/16` dont `5/16` victoires `A1000` & `2/16` `3070`, `-41` à `-326 Mo` RAM · `LAB-05` FFI `+0,7 ns` Linux natif + `3/3` rejets `AnTT`)**. | **Verrouillé Linux x86-64 (+ NVIDIA pour `Rattle-CUDA` avec `axioms = ["rcuda_sys"]`)** · pas de *threadpool* persistant (`thread::scope` sur grain fin) · `AnTT` bloque `O_DIRECT`/`io_uring` · double stencil 2D (`EX07 U-Net`). |
| **Python / Triton** (`3.8–3.9`) | **`53,7`** | **`3` forts** · `3` moy. · `3` faibles | **Meilleur DSL GPU productif** (`5/16` `LAB-02`, **#1 `EX01` Fusion `FP32`** & `EX09` `RTX A1000`) · `1 372 tok/s` `PagedAttention` · idéal pour prototypage de kernels custom GPU. | **Taxe hôte Python massive** (`1,08–1,32 Go` RSS, `1,68 s` wall, ordonnanceur `41×` lent `EX10`) · inadapté au routage CPU de micro-modèles · pas de pile BVH en registres (`EX13`). |
| **PyTorch + `torch.compile`** | **`49,9`** | **`3` forts** · `3` moy. · `3` faibles | **#1 Entraînement, Fine-Tuning LoRA & Recherche DL** (`EX04` `LAB-03` `108,5 ms/step`, `-56 %` VRAM ckpt, `SDPA` `15,7 TFLOP/s`) · `Autograd` & écosystème incontournable pour l'atelier hors-ligne sLLM. | **Catastrophique hors DL statique** : tempête recompilations `EX03` (`P99 2,9 s`), piège `Q4_0` (`22 tok/s`), `41 %` hors-GPU `EX12`, effondrement 3D/Physique (`231–1 375×`) · `1,14–1,33 Go` RAM. |
| **`Python+`** (`NumPy · SciPy · Numba`) | **`49,8`** | **`3` forts** · `3` moy. · `3` faibles | **Fort sur BLAS dense & bibliothèques C** (`16/28` `i7`, **`8/24 MT` & `12/24 1T` `LAB-04`** : `ResMLP`, `VAE`, `Hopfield`, `LSTM`, `RWKV`, `Hyena PocketFFT`, `LoRA` batch) · productivité maximale. | **Démarrage `319–1 089 ms` (`128–400×` natif)** · **RAM `148–177 Mo` (`11–61×`)** · **contention `OpenBLAS × Numba` en `MT`** (`EX11` `8,3×` lent, `EX17` `5,2×`) · perd `3×–10×` hors BLAS (`EX19/22/23/24`). |
| **Python pur** (`CPython 3.14 stdlib`) | **`27,2`** | **`2` forts** · `0` moy. · `7` faibles | **Zéro dépendance**, prototypage instantané, `int` multiprécision C (`EX07` `LAB-01`), RAM modérée (`16 Mo`) vs `Python+`/`PyTorch`. | **`55–63×` plus lent** en calcul CPU (`844×` MatMul), GIL (`418×`), `try/except` (`102×`), inadapté aux réseaux de neurones, moteurs temps réel & GPU. |

---

## 3. Les 8 lois transversales démontrées empiriquement (`LAB-01` → `LAB-04`)

1. **Loi 1 — Calcul isolé vs Délégation au silicium (`LAB-01+`, `LAB-02` & `LAB-04`)** : en boucle numérique dense déléguée à OpenBLAS/PocketFFT/Triton/SDPA, Python fait jeu égal ou bat Rust (`Python+` `16/28` sur `i7`, `8/24` sur `LAB-04`, `Triton` à `+9,5 %` de CUDA). Mais la moindre fuite vers l'interpréteur ou une topologie non-BLAS (`KAN`, `TCN`, `Mamba`, `GNN/GAT`, `BitNet`, `Neural ODE`, `NTM`, `BVH`) coûte **`3×` à `1 375×`**.
2. **Loi 2 — La « taxe système » est une constante structurelle** : sur CPU comme sur GPU, les binaires natifs (`Rattle` / `Rust`) démarrent **`5×` à `400×` plus vite** (`8,5 ms` vs `1 089 ms` en `LAB-04`) et consomment **`3×` à `61×` moins de RAM hôte** (`15,4 Mo` vs `177,4 Mo` en `LAB-04`, `2,4 Mo` vs `149 Mo` en `LAB-01+`).
3. **Loi 3 — La mémoire, la fusion et le réordonnancement dominent l'ALU** :
   - CPU : Mimalloc (`+51 %` `EX25`), zéro-copie (`EX06` `7,7–11,8 GB/s`), bit-packing `1.58-bit / Q4_0` (`EX19` `3,8–4,6×` en `Rattle`).
   - GPU : fusion SRAM (`6,7×`), décompression `Q4_0` en registres (`748 tok/s` `-66 %` VRAM), **tri Morton Z-order SoA (`4,11×` sur `EX16`)**, *Pinned DMA + streams* (`4,7×`).
4. **Loi 4 — La preuve formelle sans taxe de vitesse est réelle (`Rattle AnTT`)… prouvée jusqu'aux réseaux de neurones (`LAB-04`) et au pilotage GPU (`LAB-05` → `LAB-02` & `LAB-03`) sur les `2` machines** : `28/28` (`LAB-01`) + `4/4` (`LAB-03 B`) + `24/24` (`LAB-04`) en preuve inconditionnelle `0 unsafe`, **plus `28/28` binaires GPU `Rattle-CUDA proved-o3` (`axioms = ["rcuda_sys"]`, `84/84` exercices couverts sur `i5+3070` ET `i7+A1000` !)** atteignant la **#1 accélération géométrique `LAB-02` sur les 2 GPU (`37,80×` / `8,37×`)**, **`5/16` victoires `LAB-03` sur `RTX A1000`** (`17,06 tok/J` sur `EX11`), une taxe FFI quasi nulle sur Linux natif (**`+0,7 ns/call`** en `LAB-05`) et **`-41` à `-326 Mo`** de RAM hôte en moins face à `Rust/CUDA`.
5. **Loi 5 — Les cas limites & angles morts retournent systématiquement les benchmarks naïfs** : *Hotspots* atomiques (`25,5×`), graphes *Power-Law*, `FP64` `1:64`, tempêtes de recompilation `torch.compile` (`P99 2,9 s`), **contention `OpenBLAS × Numba` sous WSL2 (`EX11 Mamba 8,4×`, `EX17 GNN 7,0×` — effacée sur Fedora 44 natif)**, OOM contigu vs *PagedAttention*, *sampling* CPU (`41–77 %` perdus), *draw calls* CPU (`30,4×`).
6. **Loi 6 — Portabilité vs spécialisation matérielle** : `cargo --release` SSE2 vs `-C target-cpu=native` AVX2 en CPU ; `Rust / wgpu` (portable multi-GPU + rasteriseur matériel `2 820`/`1 892 FPS` + CommandBuffer unique `250`/`98 MPart/s`) vs `Rust / CUDA` & `Rattle-CUDA` (Tensor Cores + `cuGraph` `958–985 ns/node`, mais verrouillés NVIDIA).
7. **Loi 7 (`LAB-03`) — Dans un moteur complet, l'architecture bout-en-bout pèse plus lourd que le meilleur micro-kernel** : un ordonnanceur lent (`53–79 µs` Python vs `0,25–1,3 µs` Rust/Rattle) ou des barrières CPU↔GPU détruisent le gain d'un bon kernel ; les éliminer (`CUDA Graphs`, `DrawIndirect`, `Sampling GPU 4 B`) libère **`3×` à `77×`**.
8. **Loi 8 (`LAB-04`) — Dans une Constellation sLLM, la spécialisation par architecture impose un duo natif `Rust + Rattle` (confirmé sur les 2 machines)** :
   - Sur `EX24` (6 micro-modèles hétérogènes), `Python+` tombe à `297,8 ms` (`i5`) / `122,8 ms` (`i7`) streaming (`179–181 Mo` RAM) contre **`34,2 / 18,7 ms` Rust** (`7,8–8,1 Mo`) et **`40,4 / 18,9 ms` Rattle** (`5,5–5,7 Mo`, **meilleur `P99` sur `i7`: `1 103 µs`**).
   - En associant **Rust** (Encodeur, Routeur, GNN, Décodeur GQA & Orchestrateur `Rayon`) et **Rattle `proved-o3`** (BitNet 1.58b, Mamba S6, Garde-fou exposé), l'hybride atteint **`33,15 ms` (`i5`, `8,98×`)** et **`16,77 ms` (`i7`, `7,32×`)**, économise **> 1,5 Go de RAM** sur une constellation de 10 micro-modèles et prouve formellement la sécurité mémoire des modules critiques.

---

## 4. Matrice de décision unifiée — Quel langage / quelle pile choisir ?

| Domaine & Contrainte prioritaire | Choix n° 1 | Choix n° 2 | À proscrire |
|---|---|---|---|
| **Système critique CPU Linux x86-64** (preuve formelle, `0 unsafe`, RAM `< 3 Mo`, sérialisation) | **Rattle (`proved-o3`)** | **Rust (`-O3 LTO` + Mimalloc)** | Python / `Python+` |
| **Serveur C10K, stockage `io_uring`, broker `sendfile`, CLI, microservice `async`** | **Rust CPU/OS** (`tokio`/`monoio`/`io_uring`/`rkyv`) | **Rattle `proved-o3`** *(si Linux x86-64 & syscalls AnTT)* | `Python+` (`319–1 089 ms` boot, `149–177 Mo` RAM, `7–10×` lent I/O) |
| **Constellation sLLM — Micro-modèles Edge, Quantifiés, SSM & Garde-fous (`BitNet`, `Mamba`, `GAT`, `SNN`, `Routeur`)** | **Rattle (`proved-o3`)** *(vitesse #1, `1–16 Mo`, `0 unsafe`)* | **Rust CPU (`AVX2 + Rayon`)** | `Python+` (`177 Mo`/modèle, `1 s` boot, contention `MT`) |
| **Constellation sLLM — Orchestrateur, `GNN CSR`, `Sparse MoE`, `CNN/TCN`, `Neural ODE`, `NTM`, Décodeur CPU** | **Rust CPU (`AVX2 + Rayon`)** *(P99 #1, `EX24 7,4×`)* | **Rattle (`proved-o3`)** *(sur `Encodeur`/`Perceiver`/`Flow`)* | `Python+` (`5–10×` lent hors BLAS) |
| **Data Science, ML classique & Atelier Entraînement/LoRA sLLM hors-ligne** | **`Python+`** (`NumPy / SciPy / Numba`) + **`PyTorch`** | **Rust CPU** (`target-cpu=native` si on-device) | Python pur stdlib (`55–844×` lent) |
| **Recherche & Entraînement Deep Learning GPU (`Transformer`, `SDPA`, `Autograd`, *checkpointing*)** | **`PyTorch` + `torch.compile`** | **`Python / Triton`** *(opérateurs custom)* | `torch.compile` sur formes très dynamiques (`EX03`) |
| **Moteur d'inférence LLM GPU production** (`PagedAttention`, `INT4 Q4_0`, spéculatif, `BPE`, `Sampling GPU`) | **`Rust / CUDA`** ou **`Rattle-CUDA` (`proved-o3`)** (`cuGraph`, `-120` à `-320 Mo` RAM) | **`Triton` + `HF tokenizers` (Rust)** | `PyTorch eager` / `Q4_0` naïf / sampling CPU (`EX11/12`) |
| **Moteur 3D *GPU-Driven*, Path Tracing portable & Physique temps réel Multi-GPU** | **`Rust / wgpu`** *(Vulkan Indirect/Compute)* | **`Rust / CUDA` (`cuGraph`)** *(NVIDIA max perf)* | `PyTorch` (`231–1 375×` lent) · Draw calls CPU (`30×` lent) |
| **Calcul `FP64` sur GPU grand public ou traitement *one-shot* `< 100 Mo`** | **Rust CPU (multi-thread)** | **`Python+` (`Numba nogil`)** | GPU grand public (`FP64 1:64`, mur PCIe synchrone) |

---

## 5. Volume & Concision du Code — Lignes de Code par Exercice et par Langage (`84` Exercices)

> [!note] Synthèse du volume de code (`84` exercices × toutes les piles, comptage exact des lignes source)
> L'analyse des **`~89 000` lignes de code de benchmark** écrites sur `LAB-01` → `LAB-04` révèle un paradoxe fort :
> - **En CPU pur & Architectures NN (`LAB-01` & `LAB-04`)**, **`Rust` et `Rattle` sont aussi concis voire plus concis que `Python+` (`Numba`)** : sur `LAB-01`, `Rust` (`4 728` l.) et `Rattle` (`4 831` l.) comptent **moins de lignes que `Python+` (`5 203` l.)** ; sur `LAB-04`, `Rust` (`7 580` l.) n'est qu'à **`+2,1 %`** de `Python+` (`7 423` l.) et devient **`20–25 %` plus court** sur les architectures complexes (`EX17`–`EX24`, dont `EX24` Constellation : `521` l. Rust vs `696` l. `Python+`).
> - **En GPU & Systèmes (`LAB-02` & `LAB-03`)**, l'écart de verbosité réapparaît nettement : `PyTorch` (`1 396` l.) reste **`2,0×` plus court que `Rust / CUDA`** (`2 777` l.) et **`3,16×` plus court que `Rust / wgpu`** (`4 418` l., coût du boilerplate Vulkan/WGSL) ; sur `LAB-03`, `Python` (`6 873` l.) reste **`1,45–1,59×`** plus court que `Rattle/Rattle-CUDA` (`9 966` l.) et `Rust` (`10 909` l.).

### 5.1 Récapitulatif global par Lab (hors bibliothèques communes)

| Lab | Exos | `Python` / `PyTorch` | `Python+` / `Triton` | `Rust` (`CPU/OS/CUDA`) | `Rust / wgpu` | `Rattle` (`CPU / CUDA`) | Bibliothèques communes |
|---|---:|---:|---:|---:|---:|---:|---|
| **LAB-01 & 01+** *(CPU & Preuve)* | 28 | **4 125** (`147`/exo) | 5 203 (`186`/exo) | 4 728 (`169`/exo) | — | 4 831 (`173`/exo) | — |
| **LAB-02** *(GPU Kernels)* | 16 | **1 396** (`87`/exo) | 2 113 (`132`/exo) | 1 679 CPU · 2 777 CUDA | 4 418 (`276`/exo) | 3 522 (`220`/exo) | `wgpu lib.rs` (`103`) |
| **LAB-03** *(Systèmes & Moteurs)* | 16 | **6 873** (`430`/exo) | *(inclus col. Py)* | 10 909 (`682`/exo) | 2 625 *(4 exos)* | 9 966 (`623`/exo) | `loadgen` (`447`), `lib.rs` (`119`+`107`) |
| **LAB-04** *(24 Archis NN & sLLM)* | 24 | — | **7 423** (`309`/exo) | 7 580 (`316`/exo) | — | 8 090 (`337`/exo) | `nn_common` (`149` Py+ / `612` Rs / `556` Rt) |

### 5.2 Détail `LAB-01` & `LAB-01+` (`28` exercices CPU)

| ID | Exercice | `Python` | `Python+` | `Rust` | `Rattle` | ID | Exercice | `Python` | `Python+` | `Rust` | `Rattle` |
|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|
| **EX01** | Crible d'Ératosthène | 40 | 47 | 43 | 45 | **EX15** | Transformer Self-Attn | 146 | 165 | 163 | 165 |
| **EX02** | MatMul `256×256` | 46 | 35 | 50 | 52 | **EX16** | SVM RBF (SMO) | 195 | 209 | 222 | 224 |
| **EX03** | Tri Quicksort | 94 | 123 | 113 | 115 | **EX17** | PCA / SVD | 196 | 187 | 226 | 231 |
| **EX04** | Monte Carlo Pi | 46 | 53 | 42 | 44 | **EX18** | KD-Tree & 5-NN | 219 | 271 | 253 | 255 |
| **EX05** | Fréquence de Mots | 101 | 228 | 128 | 130 | **EX19** | HMM Forward & Viterbi | 193 | 234 | 221 | 223 |
| **EX06** | Simulation N-Corps 3D | 176 | 202 | 213 | 215 | **EX20** | CNN 2D & INT8 | 208 | 262 | 239 | 241 |
| **EX07** | Arithmétique `u128` | 199 | 323 | 237 | 239 | **EX21** | AM Multi-Thread & Mutex | 100 | 116 | 104 | 106 |
| **EX08** | Mandelbrot & IEEE-754 | 126 | 135 | 132 | 134 | **EX22** | AM Async & Pinning | 57 | 67 | 79 | 81 |
| **EX09** | Dijkstra Pathologique | 143 | 263 | 157 | 159 | **EX23** | AM Contrats AnTT & SIMD | 67 | 80 | 89 | 129 |
| **EX10** | N-Reines & Levenshtein | 101 | 140 | 105 | 107 | **EX24** | AM OS I/O & LZ77 | 164 | 287 | 255 | 257 |
| **EX11** | Régression Logistique | 123 | 134 | 134 | 136 | **EX25** | AM RAM & Latence P99 | 87 | 134 | 93 | 95 |
| **EX12** | K-Means++ | 160 | 168 | 183 | 185 | **EX26** | AM `dyn` & Génériques | 256 | 191 | 259 | 261 |
| **EX13** | Gradient Boosted Trees | 187 | 241 | 226 | 228 | **EX27** | AM Erreurs & Parseur | 211 | 379 | 249 | 251 |
| **EX14** | MLP + Adam | 254 | 298 | 273 | 281 | **EX28** | AM GNN, MCMC & INT4 | 230 | 231 | 240 | 242 |
| **TOT.** | **Total `LAB-01` (28 exos)** | **4 125** | **5 203** | **4 728** | **4 831** | *Moy.* | *Moyenne / exercice* | *147* | *186* | *169* | *173* |

### 5.3 Détail `LAB-02` (`16` exercices GPU)

| ID | Exercice GPU | `Rust CPU` | `PyTorch` | `Triton` | `Rust CUDA` | `Rust wgpu` | `Rattle-CUDA` (`.rt`+`.cu`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **EX01** | Bandwidth & Fusion | 80 | 74 | 88 | 128 | 221 | 138 |
| **EX02** | GEMM Dense | 72 | 81 | 156 | 112 | 272 | 118 |
| **EX03** | Reduce & Scan | 94 | 63 | 103 | 164 | 345 | 228 |
| **EX04** | Histogramme Atomiques | 79 | 81 | 104 | 129 | 266 | 179 |
| **EX05** | Stencil 2D / 3D | 100 | 108 | 145 | 198 | 243 | 224 |
| **EX06** | N-Corps GPU | 151 | 121 | 157 | 202 | 338 | 249 |
| **EX07** | SpMV Creux CSR | 122 | 87 | 170 | 285 | 437 | 367 |
| **EX08** | Monte Carlo / Divergence | 134 | 97 | 143 | 177 | 218 | 210 |
| **EX09** | Attention / SDPA | 104 | 88 | 151 | 201 | 271 | 240 |
| **EX10** | LayerNorm / Softmax | 127 | 99 | 128 | 190 | 252 | 236 |
| **EX11** | Quantifié `INT4 Q4_0` | 100 | 86 | 131 | 173 | 267 | 215 |
| **EX12** | Conv2D / Im2Col | 245 | 117 | 257 | 346 | 570 | 444 |
| **EX13** | AM Micro-Kernels | 43 | 62 | 76 | 106 | 131 | 147 |
| **EX14** | AM PCIe & Streams | 52 | 82 | 92 | 133 | 210 | 206 |
| **EX15** | AM Pression VRAM & P99 | 68 | 77 | 84 | 111 | 167 | 153 |
| **EX16** | AM `FP64` 1:64 | 108 | 73 | 128 | 122 | 210 | 168 |
| **TOTAL** | **16 exercices (`+103` `wgpu lib.rs`)** | **1 679** | **1 396** | **2 113** | **2 777** | **4 418** | **3 522** |

### 5.4 Détail `LAB-03` (`16` exercices Systèmes, Moteurs & Architectures Complètes)

| ID | Piste & Exercice | `Python` (`PyTorch`/`Triton`/`OS`) | `Rust` (`OS` / `CUDA`) | `Rust / wgpu` | `Rattle` / `Rattle-CUDA` (`.rt` + `.cu`) |
|---|---|---:|---:|---:|---:|
| **EX01** | A — Fusion `torch.compile` vs Manuels | 333 | 584 | — | 592 *(342 + 250)* |
| **EX02** | A — CUDA Graphs `10k` Micro-Kernels | 331 | 212 | — | 252 *(232 + 20)* |
| **EX03** | A — Formes Dynamiques & Graph Breaks | 286 | 344 | — | 409 *(319 + 90)* |
| **EX04** | A — Training Compilé + Checkpointing | 174 | 557 | — | 603 *(432 + 171)* |
| **EX05** | B — Stockage Async `io_uring` `O_DIRECT` | 196 | 502 | — | 171 *(CPU)* |
| **EX06** | B — Sérialisation Zéro-Copie (`200k`) | 417 | 336 | — | 296 *(CPU)* |
| **EX07** | B — Serveur HTTP/1.1 C10K (`10k` conn.) | 195 | 242 *(+447 loadgen)* | — | 300 *(CPU)* |
| **EX08** | B — Broker Streaming `mmap` + `sendfile` | 261 | 318 | — | 324 *(CPU)* |
| **EX09** | C — Transformer `12`L Prefill vs Decode | 551 | 859 | — | 756 *(485 + 271)* |
| **EX10** | C — PagedAttention & Continuous Batch. | 738 | 733 | — | 806 *(629 + 177)* |
| **EX11** | C — LLM Quantifié `INT4` & Spéculatif | 554 | 1 352 | — | 1 082 *(617 + 465)* |
| **EX12** | C — Pipeline BPE `32k` + Sampling GPU | 623 | 989 | — | 1 290 *(909 + 381)* |
| **EX13** | D — Path Tracing Monte Carlo & `LBVH` | 804 | 1 234 | 582 | 944 *(461 + 483)* |
| **EX14** | D — Pipeline Graphique *GPU-Driven* | 316 | 496 | 658 | 455 *(330 + 125)* |
| **EX15** | D — Corps Rigides `16 384` `XPBD` | 549 | 994 | 654 | 771 *(433 + 338)* |
| **EX16** | D — Fluide `SPH` `262k` + Tissu `XPBD` | 545 | 1 157 | 731 | 915 *(351 + 564)* |
| **TOTAL** | **16 exercices (`+119` CUDA / `+107` wgpu lib)** | **6 873** | **10 909** | **2 625** | **9 966** |

### 5.5 Détail `LAB-04` (`24` Architectures de Réseaux de Neurones & Constellation sLLM)

| ID | Architecture (`F1`–`F4`) | `Py+` | `Rust` | `Rattle` | ID | Architecture (`F5`–`F8`) | `Py+` | `Rust` | `Rattle` |
|---|---|---:|---:|---:|---|---|---:|---:|---:|
| **EX01** | ResMLP SwiGLU | **321** | 442 | 441 | **EX13** | Transf. Enc + LoRA | **378** | 399 | 436 |
| **EX02** | VAE (ELBO) | **313** | 380 | 386 | **EX14** | Transf. Dec GQA | **473** | 515 | 559 |
| **EX03** | KAN B-Splines | **264** | 312 | 339 | **EX15** | Sparse MoE Top-2 | **402** | 452 | 471 |
| **EX04** | Hopfield & RBF | **158** | 186 | 208 | **EX16** | Perceiver IO | **219** | 232 | 255 |
| **EX05** | TCN Conv1D | **361** | 364 | 397 | **EX17** | GNN CSR + Train | 339 | 323 | **296** |
| **EX06** | CNN 2D ConvNeXt | **468** | 531 | 580 | **EX18** | GAT 4-Head CSR | 330 | **289** | 299 |
| **EX07** | U-Net 2D | **243** | 275 | 267 | **EX19** | BitNet 1.58b / Q4 | 330 | **266** | 299 |
| **EX08** | GRU + BPTT | 286 | **281** | 293 | **EX20** | SNN LIF Creux | 183 | **168** | 220 |
| **EX09** | LSTM + BPTT | 265 | **256** | 267 | **EX21** | Flow Matching | 312 | 266 | **264** |
| **EX10** | RWKV O(1) | 233 | **227** | 237 | **EX22** | Neural ODE LTC | 177 | **150** | 178 |
| **EX11** | Mamba S6 SSM | 256 | **249** | 295 | **EX23** | NTM Mémoire | 251 | **200** | 226 |
| **EX12** | Hyena FFT | **165** | 296 | 318 | **EX24** | Constellation sLLM | 696 | **521** | 559 |
| **TOT.** | **24 exos (`+149` / `+612` / `+556` core)** | **7 423** | **7 580** | **8 090** | *Moy.* | *Moyenne / architecture* | *309* | *316* | *337* |

---

## 6. Index complet des rapports & jeux de données du Lab

| Projet | Statut | Rapports de synthèse | Données brutes & Visuels |
|---|---|---|---|
| **LAB-01** *(28 exos CPU)* | 🟢 `100 %` (`2/2`) | [[Projets/01 - Benchmark Python Rust Rattle/00 - Dashboard Projet\|Dashboard]] · [[Projets/01 - Benchmark Python Rust Rattle/05 - Synthese Globale LAB-01\|Synthèse LAB-01]] · [[Projets/01 - Benchmark Python Rust Rattle/Synthese - LAB-01 - i5-10600KF + RTX 3070 + 32 Go DDR4\|i5]] · [[Projets/01 - Benchmark Python Rust Rattle/Synthese - LAB-01 - i7-13700H + RTX A1000 + 32 Go DDR5\|i7]] | `results_lab01plus_i5_10600kf_rtx_3070.json` & `...i7_13700h_rtx_a1000.json` |
| **LAB-01+** *(28 exos 4 col. `Python+`)* | 🟢 `100 %` (`2/2`) | [[Projets/01 - Benchmark Python Rust Rattle/06 - Analyse Python+ (NumPy SciPy Numba) - Campagne i7-13700H\|Analyse Python+]] · [[Projets/01 - Benchmark Python Rust Rattle/Synthese - LAB-01+ - i5-10600KF + RTX 3070 + 32 Go DDR4\|i5]] · [[Projets/01 - Benchmark Python Rust Rattle/Synthese - LAB-01+ - i7-13700H + RTX A1000 + 32 Go DDR5\|i7]] | `results_lab01plus_i5_10600kf_rtx_3070.json` & `...i7_13700h_rtx_a1000.json` |
| **LAB-02** *(16 exos GPU)* | 🟢 `100 %` (`2/2`) | [[Projets/02 - Benchmark GPU Python Rust/00 - Dashboard Projet\|Dashboard]] · [[Projets/02 - Benchmark GPU Python Rust/03 - Synthese Globale LAB-02\|Synthèse LAB-02]] · [[Projets/02 - Benchmark GPU Python Rust/Synthese - LAB-02 - i5-10600KF + RTX 3070 + 32 Go DDR4\|i5]] · [[Projets/02 - Benchmark GPU Python Rust/Synthese - LAB-02 - i7-13700H + RTX A1000 + 32 Go DDR5\|i7]] | `results_i5_10600kf_rtx_3070.json` & `...i7_13700h_rtx_a1000.json` |
| **LAB-03** *(16 exos Systèmes & Moteurs)* | 🟢 `100 %` (`2/2`) | [[Projets/03 - Benchmark Systemes Moteurs & Architectures Completes/00 - Dashboard Projet\|Dashboard]] · [[Projets/03 - Benchmark Systemes Moteurs & Architectures Completes/03 - Synthese Globale LAB-03\|Synthèse LAB-03]] · [[Projets/03 - Benchmark Systemes Moteurs & Architectures Completes/Synthese - LAB-03 - i5-10600KF + RTX 3070 + 32 Go DDR4\|i5]] · [[Projets/03 - Benchmark Systemes Moteurs & Architectures Completes/Synthese - LAB-03 - i7-13700H + RTX A1000 + 32 Go DDR5\|i7]] | `results_i5_10600kf_rtx_3070.json` & `...i7_13700h_rtx_a1000.json` |
| **LAB-04** *(24 Archis NN & Constellation sLLM)* | 🟢 `100 %` (`2/2`) | [[Projets/04 - Benchmark Architectures Reseaux de Neurones & Constellation sLLM/00 - Dashboard Projet\|Dashboard]] · [[Projets/04 - Benchmark Architectures Reseaux de Neurones & Constellation sLLM/03 - Synthese Globale LAB-04 & Guide Constellation sLLM\|Synthèse & Guide sLLM]] · [[Projets/04 - Benchmark Architectures Reseaux de Neurones & Constellation sLLM/Synthese - LAB-04 - i5-10600KF + RTX 3070 + 32 Go DDR4\|i5]] · [[Projets/04 - Benchmark Architectures Reseaux de Neurones & Constellation sLLM/Synthese - LAB-04 - i7-13700H + RTX A1000 + 32 Go DDR5\|i7]] | `results_i5_10600kf_rtx_3070.json` & `...i7_13700h_rtx_a1000.json` · `Assets/*.png` |
| **LAB-05** *(`Rattle-CUDA` · FFI & Preuve Host-GPU)* | 🟢 `100 %` (`2/2`) | [[Projets/05 - Exploration Rattle-CUDA/00 - Dashboard Projet\|Dashboard]] · [[Projets/05 - Exploration Rattle-CUDA/02 - Protocole & Verification Phase 0 - LAB-05\|Protocole Phase 0]] · [[Projets/05 - Exploration Rattle-CUDA/Synthese - LAB-05 - i5-10600KF + RTX 3070 + 32 Go DDR4\|i5]] · [[Projets/05 - Exploration Rattle-CUDA/Synthese - LAB-05 - i7-13700H + RTX A1000 + 32 Go DDR5\|i7]] | `results_lab05_i5_10600kf_rtx_3070.json` & `...i7_13700h_rtx_a1000.json` |
| **Visualisation Forces / Faiblesses** | 🟢 | `Assets/profil_forces_faiblesses_langages.png` *(8 radars + matrice `8 × 9` + répartition)* | Généré depuis les jeux JSON consolidés (`LAB-01` → `LAB-04` CPU/GPU) |
