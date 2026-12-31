---
type: analyse-machine
projet: LAB-03
machine: i7-13700H + RTX A1000 + 32 Go DDR5
cpu: 13th Gen Intel Core i7-13700H (14C/20T, AVX2/FMA)
gpu: NVIDIA RTX A1000 6GB Laptop GPU (sm_86, 35 W TGP, driver 620.85.02) + Intel UHD (RPL-P)
ram: 32 Go DDR5
os: Fedora 44 Linux natif (x86_64, btrfs NVMe, Vulkan Linux natif)
statut: termine
date_mesure: 2026-12-28
date_maj: 2026-12-31
donnees_json: Resultats/results_i7_13700h_rtx_a1000.json
tags:
  - cat/analyse
  - lab
  - lab03
  - synthese-machine
  - machine/i7-13700h-rtxa1000
  - rattle-cuda
---

# 💻 Synthèse LAB-03 — `i7-13700H + RTX A1000 + 32 Go DDR5`

← [[00 - Dashboard Projet|Dashboard LAB-03]] | [[Synthese - LAB-03 - i5-10600KF + RTX 3070 + 32 Go DDR4|Comparer avec i5-10600KF + RTX 3070]] | [[03 - Synthese Globale LAB-03|Synthèse Globale LAB-03]] | [[00 - Dashboard Lab|Dashboard Lab]]

> [!summary] Fiche Machine & Verdict — `LAB-03` (`16 / 16` exercices validés · `129` configurations principales + `4` sondes Dual-GPU `Intel UHD` = `133` configs · **`29` `Rattle / Rattle-CUDA proved-o3` couvrant `16/16` exercices** · `4` pistes A/B/C/D)
> - **Configuration matérielle** : `13th Gen Intel Core i7-13700H` (`14C/20T`, Raptor Lake) · **`NVIDIA RTX A1000 6GB Laptop GPU`** (`sm_86`, `6 144 MiB GDDR6`, `35 W` TGP, driver `620.85.02`) + **`Intel UHD (RPL-P)`** (Dual-GPU Vulkan Mesa ANV) · `32 Go DDR5` · **Fedora 44 Linux natif** (`Rust 1.99.1`, `PyTorch 2.16.0+cu132`, `Triton 3.9.0`, **`Rattle` CPU + `Rattle-CUDA proved-o3`** via `rcuda_sys` Driver/cuBLAS + `.ptx` AOT `sm_86`, `wgpu 31.0.1` Linux Vulkan natif, NVMe `btrfs` direct sans VHDX WSL2).
> - **Source JSON** : `Resultats/results_i7_13700h_rtx_a1000.json` (`2026-12-28`, complété **`Rattle-CUDA` `12/12` GPU / `25` modes** le `2026-12-31`).
> - **Verdict global sur cette machine (`16` exercices)** :
>   - **Rust (`8 / 16`)** : **`Rust / CUDA` (`3` : `EX02`, `EX03`, `EX10`)** · **`Rust CPU / OS` (`3` : `EX05`, `EX07`, `EX08`)** · **`Rust / wgpu` Vulkan Linux natif (`2` : `EX14`, `EX16`)**
>   - **`Rattle / Rattle-CUDA proved-o3` (`5 / 16`, présent et validé sur `16/16` exercices !)** : **`EX06` Sérialisation zéro-alloc (`11 850 Mo/s`, `83,7M msgs/s`)**, **`EX11` LLM `Q4_0 + Spec K=4` (`556,1 tok/s`, `17,06 tok/J`)**, **`EX12` Pipeline BPE + Sampling (`174,2 tok/s E2E`, BPE `0,74 ms`)**, **`EX13` Path Tracing `LBVH` (`150,5 MRays/s` Wavefront)** et **`EX15` Corps Rigides `XPBD cuGraph` (`P50 0,948 / P99 1,038 ms`)** — + économie constante de **`-44,6` à `-320,0 Mo` de RAM hôte sur `25/25` modes GPU** (`EX09` `-285` à `-320 Mo` !), record `EX07` C10K **`0,19 KiB/conn`** et `EX08` `P99 47,0 µs`.
>   - **`Python / Triton` (`2 / 16`)** : `EX01` Fusion `FP32` (`7,37 ms`) & `EX09` Transformer `12`L Decode (`303,6 tok/s`, devant `Rattle-CUDA cuGraph` `276,2` et `Rust CUDA cuGraph` `276,1 tok/s`)
>   - **`PyTorch torch.compile` (`1 / 16`)** : `EX04` Training `8` couches (`427,1 ms/step`, `2,90 TFLOP/s`, `832 Mo` VRAM en `ckpt`)

---

## 1. Bilan par Piste (`i7-13700H + RTX A1000 6GB + Intel UHD`)

| Piste | Exos | Configs mesurées | Gagnants sur cette machine | Faits saillants matériels (`i7-13700H` / `RTX A1000 35 W` / `Rattle-CUDA` Fedora 44) |
|---|---:|---:|---|---|
| **Piste A** — Compilation DL & CUDA Graphs | 4 | 34 *(+8 Rattle)* | `Rust CUDA` (`2`) · `Triton` (`1`) · `torch.compile` (`1`) | **`cuGraph` `958 ns/node`** (`EX02`, bat la `RTX 3070` WSL2 `985 ns/node`) ; **`Rattle-CUDA` à parité `99 %`** (`EX01 60,6` vs `60,7 GB/s`, `EX02 direct 1 573 ns`, `EX03 P99 6,15 ms`, `EX04 2,82 TF/s`, `-45` à `-105 Mo` RAM). |
| **Piste B** — Systèmes, Réseau & `io_uring` | 4 | 27 *(4 Rattle)* | `Rust OS` (`3`) · **`Rattle proved-o3` (`1`)** | **Explose tous les records CPU/OS vs WSL2 `i5`** : `io_uring` **`150,8k IOPS` (`297,2k` à `QD=256`, `3,4×` WSL2 !)**, **Rattle `11 850 Mo/s` (`83,7M/s`)**, `tokio` **`607k RPS`**, `sendfile` **`20,49 GB/s`**. |
| **Piste C** — Inférence LLM Bout-en-Bout | 4 | 38 *(+10 Rattle)* | **`Rattle-CUDA` (`2`)** · `Rust CUDA` (`1`) · `Triton` (`1`) | **`Rattle-CUDA` rafle `EX11` (`556,1 tok/s`, `17,06 tok/J` !)** & **`EX12` (`174,2 tok/s E2E`, BPE Rattle `0,74 ms` vs `2,51 ms` Rust !)**, bat `Rust/CUDA` sur **`EX09` (`276,15` vs `276,06 tok/s`, `-285 Mo` RAM)** et tourne à `1 011 tok/s` en `EX10` (`-75 Mo` RAM). |
| **Piste D** — Rendu 3D & Simulation Physique | 4 | 30 *(+7 Rattle)* + `4` iGPU | **`Rattle-CUDA` (`2`)** · **`Rust wgpu` (`2`)** | **`Rattle-CUDA` gagne `EX13` (`150,5 MRays/s` WF, `build LBVH 2,34 ms`)** & **`EX15` (`P50 0,948 ms`)**, et bat `Rust/CUDA` sur `EX14` (`775,9` vs `773,8 FPS`, `-78 Mo` RAM) ; **`wgpu` Linux** gagne `EX14` (`1 892 FPS`) & `EX16` (`98,3 MPart/s`) + **Dual-GPU `Intel UHD` `4/4`**. |

---

## 2. Tableau complet des `16` exercices (`i7-13700H + RTX A1000 6GB + 32 Go DDR5`)

| ID | Exercice | Gagnant (`i7 + A1000`) | Meilleur score (`i7 + A1000`) | 2ᵉ / Challenger | Score **`Rattle` / `Rattle-CUDA` (`proved-o3`)** & RSS vs Rust |
|---|---|---|---|---|---|
| **EX01** | Fusion `torch.compile` vs Manuels | **Python / Triton** | `7,37 ms` (`77,4 GB/s` FP32) | `Rust CUDA` `9,39 ms` (`60,7 GB/s`) / **`2,64 ms` FP16** | `9,41 ms` (`60,61 GB/s`, `err 0,00e+00`, **`1 540` vs `1 620 Mo`**) |
| **EX02** | CUDA Graphs `10k` Micro-Kernels | **Rust / CUDA (`cuGraph`)** | **`958 ns/node`** (`9,58 ms`) | **`Rattle-CUDA cuGraph` `1 063 ns`** · `Triton` `1 245 ns` | `direct 1 573 ns` (`180` vs `258 Mo`) · `cuGraph 1 063 ns` (**`264` vs `339 Mo`**) |
| **EX03** | Formes Dynamiques & *Graph Breaks* | **Rust / CUDA** | `P99 6,04 ms` (`136,5 ms` tot.) | **`Rattle-CUDA` `P99 6,15 ms` (`138,2 ms`)** · `Triton` `152,3 ms` | `138,2 ms` tot., `P99 6,15 ms` (`0` recompil., **`568` vs `612 Mo`**) |
| **EX04** | Training Compilé + *Checkpointing* | **`torch.compile` (std)** | `427,1 ms/step` (`2,90 TF/s`) | `Rust CUDA cuGraph` `434,9 ms` · **`Rattle` `438,3 ms`** | `4/4` modes à `99 %` Rust (`2,82` std+CG / `2,40 TF/s` ckpt, **`469` vs `574 Mo`**) |
| **EX05** | Stockage Async `io_uring` `O_DIRECT` | **Rust `io_uring` (std)** | **`150 793 IOPS`** (`589 Mo/s`) | `io_uring fixed` `149,6k` (**`297,2k` @ `QD=256`**) | `pread64` *buffered* `1,93M IOPS` (`1,7 Mo`, `AnTT` interdit `O_DIRECT`) |
| **EX06** | Sérialisation Zéro-Copie (`200k`) | **Rattle `proved-o3`** | **`11 850 Mo/s`** (`83,7M msgs/s`) | `Rust rkyv` `7 450 Mo/s` (`43,1M/s`) · `msgspec` `1,92M/s` | **#1 absolu** (`+53 %` vs `i5`, `58,1 Mo` RSS, `20k` attaques rejetées) |
| **EX07** | Serveur HTTP/1.1 C10K (`10k` conn.) | **Rust `tokio` (4W)** | **`607 006 RPS`** (`P99 648 µs`) | `monoio` `570,5k RPS` (`POST 1 848 Mo/s`) | `epoll 1T` `196 740 RPS` (**record `0,19 KiB/conn`**, `16,8 Mo` RAM) |
| **EX08** | Broker Streaming `mmap` + `sendfile` | **Rust `sendfile + mmap`** | **`20,49 GB/s`** (`24,4 ms`) | `Rust copy` `14,25 GB/s` · `Py sendfile` `6,70` | `sendfile` `5,40 GB/s` (**meilleure `P99 = 47,0 µs`** du banc, `67,6 Mo`) |
| **EX09** | Transformer `12`L `Prefill` vs `Decode` | **Python / Triton** | **`303,6 tok/s`** (`TPOT 3,29 ms`) | **`Rattle-CUDA cuGraph` `276,2 tok/s`** · `Rust` `276,1` | **Bat `Rust/CUDA` en direct (`264,4` vs `263,8`) & `cuGraph` (`276,15` vs `276,06`)**, **`-285` à `-320 Mo` RAM** ! |
| **EX10** | *PagedAttention* & *Continuous Batch.* | **Rust / CUDA Paged** | **`1 020,7 tok/s`** (`99,2 %` VRAM) | **`Rattle-CUDA Paged` `1 010,9 tok/s`** · `Triton` `540,5` | `1 010,9 tok/s` (`99,24 %` VRAM, `err 4,3e-7`, **`208` vs `283 Mo`**) |
| **EX11** | LLM `INT4 Q4_0` & Spéculatif `K=4` | **`Rattle-CUDA` `Q4_0+Spec`** | **`556,1 tok/s`** (`880,5` à `0,9` · **`17,06 tok/J`**) | `Rust Q4_0+Spec` `550,0 tok/s` · **`Rattle Q4+CG` `397,6`** | **#1 absolu** (`5/5` bit-exact, bat Rust sur `Q4`, `Q4+CG` & `Spec`, **`624` vs `747 Mo`**) |
| **EX12** | Pipeline BPE `32k` + Sampling GPU | **`Rattle-CUDA` + BPE Rattle** | **`174,20 tok/s E2E`** (`BPE 0,74 ms`, `0,8 %` CPU) | `Rust natif` `174,16 tok/s` (`BPE 2,51 ms`) · `Rattle GPU` `173,95` | **#1 absolu** (`BPE 3,4×` plus vite que Rust, SHA-256 bit-exact, **`453` vs `572 Mo`**) |
| **EX13** | Path Tracing & `LBVH` `100k` tris | **`Rattle-CUDA` (Wavefront)** | **`150,48 MRays/s`** (`532,3 ms`) | `Rust WF` `149,8` · **`Rattle Mega` `146,8`** · `wgpu` `102,3` · `UHD` `27,1` | **#1 absolu** (`WF` & `Mega` devant Rust, `build LBVH 2,34 ms`, `PSNR 82,4 dB`, **`211` vs `288 Mo`**) |
| **EX14** | Pipeline *GPU-Driven* `100k` inst. | **Rust / `wgpu` Indirect** | **`1 891,7 FPS`** (`CPU 20,6 µs`) | `Triton` `1 383` · **`Intel UHD` `1 026`** · **`Rattle` `775,9`** | **Bat `Rust/CUDA` (`775,9` vs `773,8 FPS`)**, LOD bit-exact, **`191` vs `270 Mo`** |
| **EX15** | Corps Rigides `16 384` `XPBD` | **`Rattle-CUDA` (`cuGraph`)** | **`P50 0,948 / P99 1,038 ms`** | `Rust CUDA cuGraph` `P50 0,952 / P99 1,038 ms` · `wgpu` `1,025` | **#1 absolu** (`direct 0,98 ms`, `0 NaN / 0 OOB`, **`184` vs `260 Mo`**) |
| **EX16** | Fluide `SPH` `262k` + Tissu `XPBD` | **Rust / `wgpu` (Vulkan)** | **`98,3 MPart·steps/s`** (`2,67 ms`) | `Rust CUDA` `77,6` · **`Rattle SoA` `77,3`** · `Intel UHD` `40,2` | `77,25 MPart/s` (`4,16` sans reorder → preuve Z-order `18,6×`, **`195` vs `282 Mo`**) |

---

## 3. Sondes Dual-GPU `Intel UHD (RPL-P)` (`Rust / wgpu` Vulkan Mesa ANV — Piste D)

Le **même binaire compilé `Rust / wgpu`** (`LAB03_WGPU_ADAPTER=intel`) s'exécute et valide **`4 / 4`** sans aucune modification sur l'iGPU intégré `Intel UHD`, révélant un résultat spectaculaire face aux piles Python sur GPU dédié :

| Exercice | `Rust / wgpu` (`RTX A1000 6GB`) | **`Rust / wgpu` (`Intel UHD` iGPU)** | Ratio `A1000 / UHD` | Comparaison `Intel UHD` vs piles sur `RTX A1000` / CPU | Validation |
|---|---:|---:|---:|---|---|
| **EX13** — Path Tracing `LBVH` (`100k` tris) | `102,30 MRays/s` (`783 ms`) | **`27,13 MRays/s`** (`2 952 ms`, `PSNR 77,3 dB`) | `3,77×` | **Bat `Triton` sur `RTX A1000` (`17,51 MRays/s`)** & `Rust CPU` (`16,22`) ! | ✅ |
| **EX14** — *GPU-Driven* `100k` instances | `1 891,7 FPS` (`0,529 ms`, `20,6 µs` CPU) | **`1 026,1 FPS`** (`0,975 ms`, `40,0 µs` CPU) | `1,84×` | **Bat `Rust CUDA` & `Rattle-CUDA` Compute Raster sur `RTX A1000` (`774–776 FPS`)** ! | ✅ bit-exact |
| **EX15** — Corps Rigides `16 384` `XPBD` | `P50 1,025 / P99 1,248 ms` | **`P50 2,355 / P99 3,035 ms`** (`< 16,67 ms` 60 FPS ✅) | `2,30×` | **Bat `Triton` sur `RTX A1000` (`P50 2,52 / P99 3,54 ms`)** & `Rust CPU` (`6,36`) ! | ✅ |
| **EX16** — Fluide `SPH 262k` + Tissu `XPBD` | `98,32 MPart·steps/s` (`2,67 ms`) | **`40,15 MPart·steps/s`** (`6,53 ms`, `ρ=982,8`) | `2,45×` | **Bat `Triton` sur `RTX A1000` (`34,29 MPart·steps/s`)** & `Rust CPU` (`7,90`) ! | ✅ |

---

## 4. Particularités & Enseignements majeurs sur `i7-13700H + RTX A1000 6GB + 32 Go DDR5`

1. **Percée spectaculaire de `Rattle-CUDA proved-o3` sur Linux natif (`5/16` victoires globales, `16/16` couverts)** : sans la surcouche WDDM WSL2, `Rattle-CUDA` passe de `2/16` (`i5 + 3070`) à **`5/16` victoires globales** sur `i7 + A1000` (`EX06`, `EX11`, `EX12`, `EX13`, `EX15`) tout en économisant **`-45` à `-320 Mo` de RAM hôte** sur les `25/25` modes GPU (`EX09` `-320 Mo`, `EX11` `-123 Mo`, `EX12` `-119 Mo`).
2. **Triomphe de l'efficacité énergétique mobile (`35 W` TGP)** : sur `EX11` (`~352M` params `Q4_0 + Spec K=4`), **`Rattle-CUDA` sur `RTX A1000`** porte le record à **`556,1 tok/s` pour `32,6 W` = `17,06 tok/J`** (devant Rust `16,98 tok/J` et **`1,83×` au-dessus de la `RTX 3070 220 W`** `9,30 tok/J` !).
3. **Preuve spectaculaire du coût WSL2/VHDX sur le système (Piste B)** : à OS Linux natif + NVMe direct + DDR5 + `i7-13700H`, tous les scores Piste B bondissent de **`+45 %` à `+238 %`** (`io_uring` `297,2k IOPS` à `QD=256`, Rattle zéro-copie **`11 850 Mo/s`**, `tokio` **`607k RPS`**, `sendfile` **`20,49 GB/s`**).
4. **Effet cache L2 réduit sur la localité mémoire (`EX16`)** : désactiver le tri spatial Morton Z-order fait chuter `CUDA` / `Rattle-CUDA` de `77,3–77,6` à `4,16–4,18 MPart·steps/s` (**`18,6×` plus lent** sur `RTX A1000`, contre `4,03–4,11×` sur `RTX 3070` !).
5. **La portabilité `Rust / wgpu` sur iGPU bat des piles CUDA/Triton mal adaptées sur dGPU** : sur `3/4` exercices de la Piste D (`EX13`, `EX15`, `EX16`), l'iGPU **`Intel UHD` sous `wgpu` Vulkan Mesa** surclasse `Python / Triton` tournant sur la `RTX A1000` dédiée.
