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
date_maj: 2026-12-28
donnees_json: Resultats/results_i7_13700h_rtx_a1000.json
tags:
  - cat/analyse
  - lab
  - lab03
  - synthese-machine
  - machine/i7-13700h-rtxa1000
---

# 💻 Synthèse LAB-03 — `i7-13700H + RTX A1000 + 32 Go DDR5`

← [[00 - Dashboard Projet|Dashboard LAB-03]] | [[Synthese - LAB-03 - i5-10600KF + RTX 3070 + 32 Go DDR4|Comparer avec i5-10600KF + RTX 3070]] | [[03 - Synthese Globale LAB-03|Synthèse Globale LAB-03]] | [[00 - Dashboard Lab|Dashboard Lab]]

> [!summary] Fiche Machine & Verdict — `LAB-03` (`16 / 16` exercices validés · `104` configurations de piles + `4` sondes Dual-GPU `Intel UHD` · `4` pistes A/B/C/D)
> - **Configuration matérielle** : `13th Gen Intel Core i7-13700H` (`14C/20T`, Raptor Lake) · **`NVIDIA RTX A1000 6GB Laptop GPU`** (`sm_86`, `6 144 MiB GDDR6`, `35 W` TGP, driver `620.85.02`) + **`Intel UHD (RPL-P)`** (Dual-GPU Vulkan Mesa ANV) · `32 Go DDR5` · **Fedora 44 Linux natif** (`Rust 1.99.1`, `PyTorch 2.16.0+cu132`, `Triton 3.9.0`, **`Rattle proved-o3`**, `wgpu 31.0.1` Linux Vulkan natif, NVMe `btrfs` direct sans VHDX WSL2).
> - **Source JSON** : `Resultats/results_i7_13700h_rtx_a1000.json` (`2026-12-28`).
> - **Verdict global sur cette machine (`16` exercices)** :
>   - **Rust (`12 / 16`)** : **`Rust / CUDA` (`6`)** · **`Rust CPU / OS` (`4`)** · **`Rust / wgpu` Vulkan Linux natif (`2`)**
>   - **`Python / Triton` (`2 / 16`)** : `EX01` Fusion `FP32` (`7,37 ms`) & `EX09` Transformer `12`L Decode (`303,6 tok/s`, devance `Rust CUDA cuGraph` `276,1 tok/s` sur la `RTX A1000`)
>   - **`PyTorch torch.compile` (`1 / 16`)** : `EX04` Training `8` couches (`427,1 ms/step`, `2,90 TFLOP/s`, `832 Mo` VRAM en `ckpt`)
>   - **`Rattle proved-o3` (`1 / 16`)** : `EX06` Sérialisation zéro-alloc (**`11 850 Mo/s`**, **`83,7 M msgs/s`**, `+53 %` vs `i5` !) + record absolu `EX07` C10K **`0,19 KiB/conn`** (`196,7k RPS`, `16,8 Mo` RAM) et `EX08` `P99 47,0 µs`.

---

## 1. Bilan par Piste (`i7-13700H + RTX A1000 6GB + Intel UHD`)

| Piste | Exos | Configs mesurées | Gagnants sur cette machine | Faits saillants matériels (`i7-13700H` / `RTX A1000 35 W` / Fedora 44 natif) |
|---|---:|---:|---|---|
| **Piste A** — Compilation DL & CUDA Graphs | 4 | 26 | `Rust CUDA` (`2`) · `Triton` (`1`) · `torch.compile` (`1`) | **`cuGraph` `958 ns/node`** (`EX02`, **bat la `RTX 3070` WSL2** `985 ns/node` grâce au pilote Linux natif sans WDDM !), `EX04` tient dans `6 GiB` (`1 624` → `832 Mo` ckpt). |
| **Piste B** — Systèmes, Réseau & `io_uring` | 4 | 27 | `Rust OS` (`3`) · **`Rattle proved-o3` (`1`)** | **Explose tous les records CPU/OS vs WSL2 `i5`** : `io_uring` **`150,8k IOPS` (`297,2k` à `QD=256`, `3,4×` WSL2 !)**, **Rattle `11 850 Mo/s` (`83,7M/s`)**, `tokio` **`607k RPS`**, `sendfile` **`20,49 GB/s`**. |
| **Piste C** — Inférence LLM Bout-en-Bout | 4 | 28 | **`Rust / CUDA` (`2`)** · `Rust E2E` (`1`) · `Triton` (`1`) | `Triton` `303,6 tok/s` (`EX09`), `PagedAttention` **`1 021 tok/s`** (`sched 0,76 µs`, `EX10`), **`Q4_0+Spec` `550 tok/s` à `32,4 W` = `16,98 tok/J`** (**`1,83×` plus sobre que `RTX 3070`** !), `EX12` `174,2 tok/s E2E`. |
| **Piste D** — Rendu 3D & Simulation Physique | 4 | 23 + `4` iGPU | `Rust CUDA` (`2`) · **`Rust wgpu` (`2`)** | **`wgpu` Vulkan Linux natif** atteint **`1 892 FPS` (`CPU 20,6 µs`, `2,4×` moins de CPU que Win)** et **bat CUDA sur `EX16` (`98,3` vs `77,6 MPart/s`, gain Z-order `18,6×` !)** + **Dual-GPU `Intel UHD` validé `4/4`**. |

---

## 2. Tableau complet des `16` exercices (`i7-13700H + RTX A1000 6GB + 32 Go DDR5`)

| ID | Exercice | Gagnant (`i7 + A1000`) | Meilleur score (`i7 + A1000`) | 2ᵉ / Challenger | Comparaison vs `i5 + RTX 3070` |
|---|---|---|---|---|---|
| **EX01** | Fusion `torch.compile` vs Manuels | **Python / Triton** | `7,37 ms` (`77,4 GB/s` FP32) | `Rust CUDA` `9,39 ms` FP32 / **`2,64 ms` FP16 (`108,1 GB/s`)** | `RTX 3070` `3,1×` plus rapide (GDDR6 `448` vs `~127 GB/s`). |
| **EX02** | CUDA Graphs `10k` Micro-Kernels | **Rust / CUDA (`cuGraph`)** | **`958 ns/node`** (`9,58 ms`) | `Triton + CUDAGraph` `12,45 ms` · `CUDA direct` `15,38 ms` | **Bat `i5 + RTX 3070` WSL2 (`985 ns/node`)** : zéro taxe WDDM ! |
| **EX03** | Formes Dynamiques & *Graph Breaks* | **Rust / CUDA** | `P99 6,04 ms` (`136,5 ms` tot.) | `Triton` `152,3 ms` (`P99 6,72 ms`) · `eager` `210,2 ms` | `torch.compile(static)` `14 002 ms` (`48` recompil.) ; `P99` quasi égal (`6,04` vs `5,68 ms`). |
| **EX04** | Training Compilé + *Checkpointing* | **`torch.compile` (std)** | `427,1 ms/step` (`2,90 TF/s`) | `Rust CUDA cuGraph` `434,9 ms` (`TTFS 0,71 s`) | `ckpt` réduit la VRAM de `1 888` → **`832 Mo`** (`-56 %`, large marge sous `6 GiB`). |
| **EX05** | Stockage Async `io_uring` `O_DIRECT` | **Rust `io_uring` (std)** | **`150 793 IOPS`** (`589 Mo/s`) | `io_uring fixed` `149,6k` (**`297,2k` @ `QD=256`**) · `tokio::fs` `120,7k` | **`1,72×`** (`QD=64`) à **`3,4×`** (`QD=256`) vs WSL2 VHDX (`87,8k IOPS`) ! |
| **EX06** | Sérialisation Zéro-Copie (`200k`) | **Rattle `proved-o3`** | **`11 850 Mo/s`** (`83,7M msgs/s`) | `Rust rkyv` `7 450 Mo/s` (`43,1M/s`) · `msgspec` `1,92M/s` | **`+53 %`** vs `i5 DDR4` (`7 735 Mo/s`) · `58,1 Mo` RSS, `20k` attaques rejetées. |
| **EX07** | Serveur HTTP/1.1 C10K (`10k` conn.) | **Rust `tokio` (4W)** | **`607 006 RPS`** (`P99 648 µs`) | `monoio` `570,5k RPS` (`POST 1 848 Mo/s`) · **Rattle `196,7k` (`0,19 KiB/c`)** | **`+45 %`** vs `i5` (`418k RPS`) · `Granian` à `144,5k RPS` (`226 Mo` RAM). |
| **EX08** | Broker Streaming `mmap` + `sendfile` | **Rust `sendfile + mmap`** | **`20,49 GB/s`** (`24,4 ms`) | `Rust copy` `14,25 GB/s` · `Py sendfile` `6,70` · **Rattle `5,40` (`P99 47 µs`)** | **`+65,5 %`** vs WSL2 `i5` (`12,38 GB/s`) grâce à la DDR5 + Linux natif. |
| **EX09** | Transformer `12`L `Prefill` vs `Decode` | **Python / Triton** | **`303,6 tok/s`** (`TPOT 3,29 ms`) | `Rust CUDA cuGraph` `276,1 tok/s` · `torch.compile` `250,9 tok/s` | Changement de vainqueur vs `RTX 3070` (`495,5 tok/s` cuGraph) : `Triton 3.9` sature mieux `88,8 GB/s` sur `A1000`. |
| **EX10** | *PagedAttention* & *Continuous Batch.* | **Rust / CUDA Paged** | **`1 020,7 tok/s`** (`99,2 %` VRAM) | `Triton Paged` `540,5 tok/s` (`P99 28,6 ms`) · `PyTorch` `91,8 tok/s` | Ordonnanceur Rust **`0,76 µs`** vs `79,0 µs` Python (**`104×`**) · `1 224 Mo` VRAM. |
| **EX11** | LLM `INT4 Q4_0` & Spéculatif `K=4` | **Rust / CUDA `Q4_0+Spec`** | **`550,0 tok/s`** (`869` à `0,9`) | `Rust Q4_0+cuGraph` `397,2 tok/s` (`233 Mo`) · `Triton Spec` `270,9` | **`16,98 tok/J` à `32,4 W`** (**`1,83×` plus efficace** que `RTX 3070` `9,30 tok/J` !). |
| **EX12** | Pipeline BPE `32k` + Sampling GPU | **Rust natif + BPE Rust** | **`174,2 tok/s E2E`** (`0,8 %` CPU) | `Rust + Samp. GPU` `173,6 tok/s` (`0,6 %` CPU) · `Triton GPU` `152,4` | `PyTorch CPU sampling` perd **`77,0 %`** hors-GPU (`106,8 tok/s`). |
| **EX13** | Path Tracing & `LBVH` `100k` tris | **Rust / CUDA (Wavefront)** | `149,8 MRays/s` (`534,8 ms`) | `CUDA Mega` `145,8` · **`wgpu` `102,3`** · **`Intel UHD` `27,1`** · `Triton` `17,5` | `wgpu` Linux = `68 %` CUDA (`PSNR 77,8 dB`) ; **l'iGPU `Intel UHD` bat `Triton` sur `RTX A1000`** ! |
| **EX14** | Pipeline *GPU-Driven* `100k` inst. | **Rust / `wgpu` Indirect** | **`1 891,7 FPS`** (`CPU 20,6 µs`) | `Triton` `1 383 FPS` · **`Intel UHD` `1 026 FPS`** · `CUDA Raster` `774 FPS` | Latence CPU divisée par **`2,4×`** vs Win Vulkan (`20,6` vs `49,2 µs`) ; **l'iGPU bat CUDA Raster** ! |
| **EX15** | Corps Rigides `16 384` `XPBD` | **Rust / CUDA (`cuGraph`)** | `P50 0,952 / P99 1,038 ms` | **`wgpu` `P50 1,025 / P99 1,248 ms`** · **`Intel UHD` `2,35 ms`** · `Triton` `2,52` | Quasi-parité CUDA vs Vulkan Linux natif ; **l'iGPU `Intel UHD` bat `Triton` sur `RTX A1000`** ! |
| **EX16** | Fluide `SPH` `262k` + Tissu `XPBD` | **Rust / `wgpu` (Vulkan)** | **`98,3 MPart·steps/s`** (`2,67 ms`) | `CUDA SoA` `77,6` · **`Intel UHD` `40,2`** · `Triton` `34,3` · `sans reorder` `4,18` | **Preuve Z-order de `18,6×`** (`77,6` vs `4,18`) sur petit L2 `A1000` ; **l'iGPU bat `Triton` sur `A1000`** ! |

---

## 3. Sondes Dual-GPU `Intel UHD (RPL-P)` (`Rust / wgpu` Vulkan Mesa ANV — Piste D)

Le **même binaire compilé `Rust / wgpu`** (`LAB03_WGPU_ADAPTER=intel`) s'exécute et valide **`4 / 4`** sans aucune modification sur l'iGPU intégré `Intel UHD`, révélant un résultat spectaculaire face aux piles Python sur GPU dédié :

| Exercice | `Rust / wgpu` (`RTX A1000 6GB`) | **`Rust / wgpu` (`Intel UHD` iGPU)** | Ratio `A1000 / UHD` | Comparaison `Intel UHD` vs piles sur `RTX A1000` / CPU | Validation |
|---|---:|---:|---:|---|---|
| **EX13** — Path Tracing `LBVH` (`100k` tris) | `102,30 MRays/s` (`783 ms`) | **`27,13 MRays/s`** (`2 952 ms`, `PSNR 77,3 dB`) | `3,77×` | **Bat `Triton` sur `RTX A1000` (`17,51 MRays/s`)** & `Rust CPU` (`16,22`) ! | ✅ |
| **EX14** — *GPU-Driven* `100k` instances | `1 891,7 FPS` (`0,529 ms`, `20,6 µs` CPU) | **`1 026,1 FPS`** (`0,975 ms`, `40,0 µs` CPU) | `1,84×` | **Bat `Rust CUDA Compute Raster` sur `RTX A1000` (`773,8 FPS`)** ! | ✅ bit-exact |
| **EX15** — Corps Rigides `16 384` `XPBD` | `P50 1,025 / P99 1,248 ms` | **`P50 2,355 / P99 3,035 ms`** (`< 16,67 ms` 60 FPS ✅) | `2,30×` | **Bat `Triton` sur `RTX A1000` (`P50 2,52 / P99 3,54 ms`)** & `Rust CPU` (`6,36`) ! | ✅ |
| **EX16** — Fluide `SPH 262k` + Tissu `XPBD` | `98,32 MPart·steps/s` (`2,67 ms`) | **`40,15 MPart·steps/s`** (`6,53 ms`, `ρ=982,8`) | `2,45×` | **Bat `Triton` sur `RTX A1000` (`34,29 MPart·steps/s`)** & `Rust CPU` (`7,90`) ! | ✅ |

---

## 4. Particularités & Enseignements majeurs sur `i7-13700H + RTX A1000 6GB + 32 Go DDR5`

1. **Triomphe de l'efficacité énergétique mobile (`35 W` TGP)** : sur `EX11` (`~352M` params `Q4_0 + Spec K=4`), la `RTX A1000` délivre **`550,0 tok/s` pour `32,4 W` = `16,98 tok/J`** (contre `9,30 tok/J` sur `RTX 3070 220 W`, soit **`1,83×` plus de tokens par Joule** !).
2. **Preuve spectaculaire du coût WSL2/VHDX sur le système (Piste B)** : à OS Linux natif + NVMe direct + DDR5 + `i7-13700H`, tous les scores Piste B bondissent de **`+45 %` à `+238 %`** (`io_uring` `297,2k IOPS` à `QD=256`, Rattle zéro-copie **`11 850 Mo/s`**, `tokio` **`607k RPS`**, `sendfile` **`20,49 GB/s`**).
3. **Effet cache L2 réduit sur la localité mémoire (`EX16`)** : désactiver le tri spatial Morton Z-order fait chuter `Rust / CUDA` de `77,60` à `4,18 MPart·steps/s` (**`18,6×` plus lent** sur `RTX A1000`, contre `4,11×` sur `RTX 3070` !).
4. **La portabilité `Rust / wgpu` sur iGPU bat des piles CUDA/Triton mal adaptées sur dGPU** : sur `3/4` exercices de la Piste D (`EX13`, `EX15`, `EX16`), l'iGPU **`Intel UHD` sous `wgpu` Vulkan Mesa** surclasse `Python / Triton` tournant sur la `RTX A1000` dédiée — démontrant que l'architecture logicielle (zéro overhead de dispatch, pipeline graphique matériel, mémoire unifiée) pèse parfois plus lourd que le silicium dédié.
