---
type: analyse-machine
projet: LAB-03
machine: i5-10600KF + RTX 3070 + 32 Go DDR4
cpu: Intel Core i5-10600KF (6C/12T @ 4.10 GHz, sans iGPU)
gpu: NVIDIA GeForce RTX 3070 8 Go (sm_86, driver 621.47, CUDA 13.5)
ram: 32 Go DDR4-2400
os: WSL2 Ubuntu-26.04 + Windows 11 Vulkan natif (wgpu 31.0.1)
statut: termine
date_mesure: 2026-12-26
date_maj: 2026-12-29
donnees_json: Resultats/results_i5_10600kf_rtx_3070.json
tags:
  - cat/analyse
  - lab
  - lab03
  - synthese-machine
  - machine/i5-10600kf-rtx3070
  - rattle-cuda
---

# 🖥️ Synthèse LAB-03 — `i5-10600KF + RTX 3070 + 32 Go DDR4`

← [[00 - Dashboard Projet|Dashboard LAB-03]] | [[Synthese - LAB-03 - i7-13700H + RTX A1000 + 32 Go DDR5|Comparer avec i7-13700H + RTX A1000]] | [[03 - Synthese Globale LAB-03|Synthèse Globale LAB-03]] | [[00 - Dashboard Lab|Dashboard Lab]]

> [!summary] Fiche Machine & Verdict — `LAB-03` (`16 / 16` exercices validés · `129` configurations de piles dont **`29` `Rattle proved-o3` couvrant `16/16` exercices** · `4` pistes A/B/C/D)
> - **Configuration matérielle** : `Intel Core i5-10600KF` (`6C/12T @ 4,10 GHz`, suffixe `F` sans iGPU Intel UHD) · **`NVIDIA GeForce RTX 3070 8 Go`** (`sm_86`, `8 192 MiB GDDR6`, driver `621.47`, CUDA `13.5`) · `32 Go DDR4-2400` (`4 × 8 Go`) · **WSL2 `Ubuntu-26.04`** (`Rust 1.100`, `PyTorch 2.14.1+cu130`, `Triton 3.8.0`, **`Rattle proved-o3`** CPU + **`Rattle-CUDA proved-o3`** via `rcuda_sys` Driver/cuBLAS + `.ptx` AOT `sm_86`) + **Windows 11 Vulkan natif** (`Rust 1.94.1`, `wgpu 31.0.1` sur la même `RTX 3070`).
> - **Source JSON** : `Resultats/results_i5_10600kf_rtx_3070.json` (`2026-12-25` → `2026-12-26`, complété **`Rattle-CUDA` `12/12` GPU / `25` modes** le `2026-12-29`).
> - **Verdict global sur cette machine (`16` exercices)** :
>   - **Rust (`12 / 16`)** : **`Rust / CUDA` (`7`)** · **`Rust CPU / OS` (`3`)** · **`Rust / wgpu` Vulkan natif (`2`)**
>   - **`Rattle proved-o3` (`2 / 16`, désormais présent sur `16/16` exercices !)** : **`EX03` Dynamic Shapes (`Rattle-CUDA` `73,6 ms` tot., `0` recompil.)** et **`EX06` Sérialisation zéro-alloc (`7 735 Mo/s`)** — + bat `Rust/CUDA` sur `EX02` direct (`1,80×`), `EX04` (`3/4` modes), `EX14` Compute (`1 464` vs `1 407 FPS`), `EX15` `P99` (`0,420` vs `0,428 ms`) et économise **`-48` à `-326 Mo` de RAM hôte sur `25/25` modes GPU** (`EX07` `0,19 KiB/conn`, `EX08` `P99 61,2 µs`).
>   - **`Python / Triton` (`1 / 16`)** : `EX01` Fusion `FP32` (`2,39 ms`)
>   - **`PyTorch torch.compile` (`1 / 16`)** : `EX04` Training `8` couches (`108,5 ms/step`, `11,40 TFLOP/s`)

---

## 1. Bilan par Piste (`i5-10600KF + RTX 3070`)

| Piste | Exos | Configs mesurées | Gagnants sur cette machine | Faits saillants matériels (`i5-10600KF` / `RTX 3070` / `Rattle-CUDA` + Win Vulkan) |
|---|---:|---:|---|---|
| **Piste A** — Compilation DL & CUDA Graphs | 4 | 34 *(+8 Rattle)* | `Triton` (`1`) · `Rust CUDA` (`1`) · **`Rattle-CUDA` (`1`)** · `torch.compile` (`1`) | **`Rattle-CUDA` gagne `EX03` (`73,6 ms`)**, bat `Rust/CUDA` de **`1,80×`** en `EX02` direct (`11,4` vs `20,5 µs/node`) et sur `3/4` modes `EX04` (`11,06` vs `10,73 TF/s`, `-110 Mo` RAM). |
| **Piste B** — Systèmes, Réseau & `io_uring` | 4 | 27 *(4 Rattle)* | `Rust OS` (`3`) · **`Rattle proved-o3` (`1`)** | `io_uring fixed` `87,8k IOPS` (WSL2 `ext4` virtuel), **`Rattle` `7 735 Mo/s`** (`EX06`), `tokio` `418k RPS` & **`Rattle 0,19 KiB/conn`** (`EX07`), `sendfile` `12,38 GB/s` (`EX08`). |
| **Piste C** — Inférence LLM Bout-en-Bout | 4 | 38 *(+10 Rattle)* | **`Rust / CUDA` (`4 / 4`)** | **`Rattle-CUDA` `10/10` bit-exact** à `91–97 %` de `Rust/CUDA` : `474,5 tok/s` `cuGraph` (`EX09`, **`-292 Mo` RAM**), `2 024 tok/s` `Paged` (`EX10`, `129,9 Mo`), `1 064 tok/s` `Q4_0+Spec` (`EX11`, `-128 Mo`), `278,2 tok/s E2E` BPE Rattle (`EX12`, SHA-256 bit-exact). |
| **Piste D** — Rendu 3D & Simulation Physique | 4 | 30 *(+7 Rattle)* | `Rust CUDA` (`2`) · **`Rust wgpu` (`2`)** | **`Rattle-CUDA` `7/7` validés** : `479,7 MRays/s` (`build LBVH 4,00 ms` < Rust `4,48 ms`, `EX13`), **`1 464 FPS` bat `Rust/CUDA` `1 407 FPS` (`+4,1 %`, `EX14`)**, **`EX15` `P50 0,398 / P99 0,420 ms`** (meilleur `P99` absolu !), `EX16` `145,2 MPart/s` (preuve Z-order `4,03×`). |

---

## 2. Tableau complet des `16` exercices (`i5-10600KF + RTX 3070 + 32 Go DDR4`)

| ID | Exercice | Gagnant | Meilleur score | 2ᵉ / Challenger | Score **`Rattle` / `Rattle-CUDA` (`proved-o3`)** & RSS vs Rust |
|---|---|---|---|---|---|
| **EX01** | Fusion `torch.compile` vs Manuels | **Python / Triton** | `2,39 ms` (`239,1 GB/s` FP32) | `Rust CUDA` `2,91 ms` FP32 / **`0,80 ms` FP16** | `3,01 ms` (`189,3 GB/s`, FP16 `0,83 ms`, `cold 6,2 ms`, `1 463` vs `1 538 Mo`) |
| **EX02** | CUDA Graphs `10k` Micro-Kernels | **Rust / CUDA (`cuGraph`)** | `985 ns/node` (`9,85 ms`) | **`Rattle-CUDA cuGraph` `1 016 ns/node`** | **`11 421 ns/node` direct (`1,80×` > Rust `20 532` !)** · `cuGraph 1 016 ns` (`186` vs `258 Mo`) |
| **EX03** | Formes Dynamiques & *Graph Breaks* | **`Rattle-CUDA` (`proved-o3`)** | **`73,6 ms` tot. (`P50 0,79 / P99 6,17 ms`)** | `Rust CUDA` `76,1 ms` (`P50 0,89`) · `Triton` `117,4 ms` | **#1 absolu** (`0` recompil., `cold 4,5 ms`, `482` vs `531 Mo`) |
| **EX04** | Training Compilé + *Checkpointing* | **`torch.compile` (std)** | `108,5 ms/step` (`11,40 TF/s`) | **`Rattle-CUDA std` `111,8 ms` (`11,06 TF/s`)** | **Bat `Rust/CUDA` sur `3/4` modes** (`11,06`/`10,85`/`9,15 TF/s`, `TTFS 0,51 s`, `383` vs `494 Mo`) |
| **EX05** | Stockage Async `io_uring` `O_DIRECT` | **Rust `io_uring` (fixed)** | `87 822 IOPS` (`343 Mo/s`) | `pread 16T` `76,1k` · `tokio::fs` `61,0k` | `pread64` *buffered* `4,15M IOPS` (`2,6 Mo`, `AnTT` interdit `O_DIRECT`) |
| **EX06** | Sérialisation Zéro-Copie (`200k`) | **Rattle `proved-o3`** | **`7 735 Mo/s`** (`54,6M msgs/s`) | `Rust rkyv` `4 825 Mo/s` · `msgspec` `1,28M` | **#1 absolu** (`3,66 ms`, `58,2 Mo` RSS, `20k` attaques rejetées) |
| **EX07** | Serveur HTTP/1.1 C10K (`10k` conn.) | **Rust `tokio` (4W)** | `418 145 RPS` (`P99 885 µs`) | `monoio` `1 020 Mo/s` POST · `Granian` `50,3k` | `epoll 1T` `153 146 RPS` (**record absolu `0,19 KiB/conn`**, `15,5 Mo` RAM) |
| **EX08** | Broker Streaming `mmap` + `sendfile` | **Rust `sendfile + mmap`** | `12,38 GB/s` (`40,4 ms`) | `Rust copy` `9,85 GB/s` · `Py sendfile` `1,65` | `sendfile` `4,17 GB/s` (**meilleure `P99 = 61,2 µs`** du banc) |
| **EX09** | Transformer `12`L `Prefill` vs `Decode` | **Rust / CUDA (`cuGraph`)** | `495,5 tok/s` (`TPOT 2,02 ms`) | **`Rattle-CUDA cuGraph` `474,5 tok/s`** | `474,5 tok/s` `cuGraph` (`314,4` direct, bit-exact, **`683` vs `975 Mo` = `-292 Mo`**) |
| **EX10** | *PagedAttention* & *Continuous Batch.* | **Rust / CUDA Paged** | `2 089,1 tok/s` (`99,2 %` VRAM) | **`Rattle-CUDA Paged` `2 023,9 tok/s`** | `2 023,9 tok/s` (`P99 6,01 ms`, `99,24 %` VRAM, sched `1,40 µs`, **`130` vs `205 Mo`**) |
| **EX11** | LLM `INT4 Q4_0` & Spéculatif `K=4` | **Rust / CUDA `Q4_0+Spec`** | `1 173,5 tok/s` (`1 940` à `0,9`) | **`Rattle-CUDA Q4_0+Spec` `1 064,4 tok/s`** | `5/5` bit-exact (`270`/`394`/`440`/`661`/`1 064` tok/s, `1 834` à `0,9`, **`-128 Mo` RAM**) |
| **EX12** | Pipeline BPE `32k` + Sampling GPU | **Rust natif + Samp. GPU** | `290,3 tok/s E2E` (`3,4 %` CPU) | **`Rattle-CUDA + BPE Rattle` `278,2 tok/s`** | `278,2 tok/s E2E` (`3,2 %` hors-GPU, BPE `1,10 ms`, SHA-256 bit-exact, **`368` vs `491 Mo`**) |
| **EX13** | Path Tracing & `LBVH` `100k` tris | **Rust / CUDA (Mega)** | `523,7 MRays/s` (`152,9 ms`) | `CUDA WF` `520,5` · **`Rattle Mega` `479,7`** · `wgpu` `345,6` | `479,7` Mega / `470,4` WF (`PSNR 82,4 dB`, **`build LBVH 4,00 ms`**, `133` vs `206 Mo`) |
| **EX14** | Pipeline *GPU-Driven* `100k` inst. | **Rust / `wgpu` Indirect** | **`2 819,8 FPS`** (`CPU 49,2 µs`) | **`Rattle-CUDA Raster` `1 464,0 FPS`** · `Rust CUDA` `1 407` | **`1 464,0 FPS` (`+4,1 %` > `Rust/CUDA` !)**, `CPU 141,5 µs`, LOD bit-exact, `113` vs `188 Mo` |
| **EX15** | Corps Rigides `16 384` `XPBD` | **Rust / CUDA (`cuGraph`)** | `P50 0,398 / P99 0,428 ms` | **`Rattle-CUDA cuGraph` `P50 0,398 / P99 0,420 ms`** | **Égalise `P50 0,398 ms` & bat `Rust/CUDA` en `P99 0,420 ms`** (`direct P99 1,18` vs `2,10 ms`, `106` vs `178 Mo`) |
| **EX16** | Fluide `SPH` `262k` + Tissu `XPBD` | **Rust / `wgpu` (Vulkan)** | **`250,3 MPart·steps/s`** (`1,05 ms`) | `CUDA SoA` `158,2` · **`Rattle SoA` `145,2`** | `145,2 MPart/s` (`36,0` sans reorder → preuve Z-order `4,03×`, **`117` vs `200 Mo`**) |

---

## 3. Particularités de la station `i5-10600KF + RTX 3070 + 32 Go DDR4`

- **Couverture complète `16/16` de `Rattle proved-o3`** : cette machine combine désormais `Rattle proved-o3` sur la Piste B (`4/4` CPU/OS) **et** `Rattle-CUDA proved-o3` (`axioms = ["rcuda_sys"]`, `.ptx` AOT `sm_86`) sur l'intégralité des `12/12` exercices GPU (`25/25` modes validés), avec une économie constante de **`-48` à `-326 Mo` de RAM hôte** face à `Rust / CUDA (NVRTC)` et une parité ou avance sur plusieurs moteurs clés (`EX02` direct `1,80×`, `EX03` #1 absolu, `EX04` `3/4` modes, `EX14` `+4,1 %`, `EX15` `P99` record `0,420 ms`).
- **Puissance brute `RTX 3070` (`8 Go`, `220 W`, `~448 GB/s`)** : fait tourner tous les moteurs LLM (`EX09`–`EX12`) et 3D/Physique (`EX13`–`EX16`) très largement au-dessus du temps réel.
- **Limites matérielles de cette machine** : absence d'iGPU Intel UHD (`i5-10600KF` suffixe `F` — sondes Dual-GPU couvertes sur l'`i7-13700H`) et latence de soumission `/dev/dxg` WDDM sous WSL2 sur les micro-kernels répétés (démontrée en `EX16` où `wgpu` Windows natif devance CUDA WSL2).
