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
date_maj: 2026-12-27
donnees_json: Resultats/results_i5_10600kf_rtx_3070.json
tags:
  - cat/analyse
  - lab
  - lab03
  - synthese-machine
  - machine/i5-10600kf-rtx3070
---

# 🖥️ Synthèse LAB-03 — `i5-10600KF + RTX 3070 + 32 Go DDR4`

← [[00 - Dashboard Projet|Dashboard LAB-03]] | [[Synthese - LAB-03 - i7-13700H + RTX A1000 + 32 Go DDR5|Comparer avec i7-13700H + RTX A1000]] | [[03 - Synthese Globale LAB-03|Synthèse Globale LAB-03]] | [[00 - Dashboard Lab|Dashboard Lab]]

> [!summary] Fiche Machine & Verdict — `LAB-03` (`16 / 16` exercices validés · `104` configurations de piles · `4` pistes A/B/C/D)
> - **Configuration matérielle** : `Intel Core i5-10600KF` (`6C/12T @ 4,10 GHz`, suffixe `F` sans iGPU Intel UHD) · **`NVIDIA GeForce RTX 3070 8 Go`** (`sm_86`, `8 192 MiB GDDR6`, driver `621.47`, CUDA `13.5`) · `32 Go DDR4-2400` (`4 × 8 Go`) · **WSL2 `Ubuntu-26.04`** (`Rust 1.100`, `PyTorch 2.14.1+cu130`, `Triton 3.8.0`, **`Rattle proved-o3`**) + **Windows 11 Vulkan natif** (`Rust 1.94.1`, `wgpu 31.0.1` sur la même `RTX 3070`).
> - **Source JSON** : `Resultats/results_i5_10600kf_rtx_3070.json` (`2026-12-25` → `2026-12-26`).
> - **Verdict global sur cette machine (`16` exercices)** :
>   - **Rust (`13 / 16`)** : **`Rust / CUDA` (`8`)** · **`Rust CPU / OS` (`3`)** · **`Rust / wgpu` Vulkan natif (`2`)**
>   - **`Python / Triton` (`1 / 16`)** : `EX01` Fusion `FP32` (`2,39 ms`)
>   - **`PyTorch torch.compile` (`1 / 16`)** : `EX04` Training `8` couches (`108,5 ms/step`, `11,40 TFLOP/s`)
>   - **`Rattle proved-o3` (`1 / 16`)** : `EX06` Sérialisation zéro-alloc (`7 735 Mo/s`, `54,6M msgs/s`) + record absolu `EX07` C10K **`0,19 KiB/conn`** (`15,5 Mo` RAM) et `P99 61,2 µs` sur `EX08`.

---

## 1. Bilan par Piste (`i5-10600KF + RTX 3070`)

| Piste | Exos | Configs mesurées | Gagnants sur cette machine | Faits saillants matériels (`i5-10600KF` / `RTX 3070` / WSL2 + Win Vulkan) |
|---|---:|---:|---|---|
| **Piste A** — Compilation DL & CUDA Graphs | 4 | 26 | `Rust CUDA` (`2`) · `Triton` (`1`) · `torch.compile` (`1`) | `RTX 3070` à `357 GB/s` FP16 (`EX01`), `985 ns/node` `cuGraph` (`EX02`), `11,4 TFLOP/s` (`EX04`), tempête `torch.compile` `P99 2,94 s` (`EX03`). |
| **Piste B** — Systèmes, Réseau & `io_uring` | 4 | 27 | `Rust OS` (`3`) · **`Rattle proved-o3` (`1`)** | `io_uring fixed` `87,8k IOPS` (WSL2 `ext4` virtuel), **`Rattle` `7 735 Mo/s`** (`EX06`), `tokio` `418k RPS` & **`Rattle 0,19 KiB/conn`** (`EX07`), `sendfile` `12,38 GB/s` (`EX08`). |
| **Piste C** — Inférence LLM Bout-en-Bout | 4 | 28 | **`Rust / CUDA` (`4 / 4`)** | `495,5 tok/s` `cuGraph` (`EX09`), `2 089 tok/s` `PagedAttention` (`EX10`), **`1 174 tok/s` `Q4_0+Spec`** (`1 940` à `α=0,9`, `9,3 tok/J`, `EX11`), `290,3 tok/s E2E` (`EX12`). |
| **Piste D** — Rendu 3D & Simulation Physique | 4 | 23 | `Rust CUDA` (`2`) · **`Rust wgpu` (`2`)** | `CUDA Mega` `523,7 MRays/s` (`PSNR 82,7 dB`, `EX13`), **`wgpu` Indirect `2 820 FPS`** (`EX14`), `cuGraph` **`P99 0,428 ms/step`** (`EX15`), **`wgpu` SPH `250,3 MPart/s`** (bat CUDA WSL2 WDDM, preuve Z-order `4,11×`, `EX16`). |

---

## 2. Tableau complet des `16` exercices (`i5-10600KF + RTX 3070 + 32 Go DDR4`)

| ID | Exercice | Gagnant | Meilleur score | 2ᵉ / Challenger | Remarque spécifique à cette machine |
|---|---|---|---|---|---|
| **EX01** | Fusion `torch.compile` vs Manuels | **Python / Triton** | `2,39 ms` (`239,1 GB/s` FP32) | `Rust CUDA` `2,46 ms` FP32 / **`0,80 ms` FP16** | `torch.compile` à `3,36 ms` (`cold 5,41 s`, `-53 %` VRAM). |
| **EX02** | CUDA Graphs `10k` Micro-Kernels | **Rust / CUDA (`cuGraph`)** | `985 ns/node` (`9,85 ms`) | `Triton + CUDAGraph` `10,77 ms` | `77,1×` vs eager ; `torch.compile(reduce-overhead)` piégé (`2 724 ms`). |
| **EX03** | Formes Dynamiques & *Graph Breaks* | **Rust / CUDA** | `P99 5,68 ms` (`76,1 ms` tot.) | `Triton` `117,4 ms` · `eager` `134,2 ms` | `torch.compile(dynamic=False)` `25 895 ms` (`48` recompil.). |
| **EX04** | Training Compilé + *Checkpointing* | **`torch.compile` (std)** | `108,5 ms/step` (`11,40 TF/s`) | `Rust CUDA cuGraph` `114,4 ms` (`TTFS 0,58 s`) | `torch.compile (ckpt)` : `842 Mo` VRAM (`-56 %` vs eager). |
| **EX05** | Stockage Async `io_uring` `O_DIRECT` | **Rust `io_uring` (fixed)** | `87 822 IOPS` (`343 Mo/s`) | `pread 16T` `76,1k` · `tokio::fs` `61,0k` | Mesuré sur `ext4` WSL2 VHDX ; `AnTT` interdit `O_DIRECT` en Rattle. |
| **EX06** | Sérialisation Zéro-Copie (`200k`) | **Rattle `proved-o3`** | **`7 735 Mo/s`** (`54,6M msgs/s`) | `Rust rkyv` `4 825 Mo/s` · `msgspec` `1,28M` | Preuve formelle x86-64 + `58,2 Mo` RSS, `20k` attaques rejetées. |
| **EX07** | Serveur HTTP/1.1 C10K (`10k` conn.) | **Rust `tokio` (4W)** | `418 145 RPS` (`P99 885 µs`) | `monoio` `1 020 Mo/s` POST · **Rattle `153k RPS` (`0,19 KiB/c`)** | `Granian` à `50,3k RPS` (`212 Mo` RAM) ; `i5` 6C/12T saturé proprement. |
| **EX08** | Broker Streaming `mmap` + `sendfile` | **Rust `sendfile + mmap`** | `12,38 GB/s` (`40,4 ms`) | `Rust copy` `9,85 GB/s` · **Rattle `4,17 GB/s` (`P99 61,2 µs`)** | `Python sendfile` `1,65 GB/s` (`67k` page faults, `P99 685 µs`). |
| **EX09** | Transformer `12`L `Prefill` vs `Decode` | **Rust / CUDA (`cuGraph`)** | `495,5 tok/s` (`TPOT 2,02 ms`) | `PyTorch CUDAGraph` `337,9 tok/s` | `torch.compile` meilleur `TTFT` (`15,87 ms`) mais bloqué à `165 tok/s` Decode. |
| **EX10** | *PagedAttention* & *Continuous Batch.* | **Rust / CUDA Paged** | `2 089,1 tok/s` (`99,2 %` VRAM) | `Triton Paged` `1 372,3 tok/s` (`P99 17,4 ms`) | Ordonnanceur Rust `1,30 µs` vs Python `53,4 µs` (`41×`) ; contigu OOM à `6` slots. |
| **EX11** | LLM `INT4 Q4_0` & Spéculatif `K=4` | **Rust / CUDA `Q4_0+Spec`** | `1 173,5 tok/s` (`1 940` à `0,9`) | `Rust Q4_0+cuGraph` `748 tok/s` (`233 Mo`) | `9,30 tok/J` sur `RTX 3070` ; `PyTorch Q4_0` naïf s'effondre à `22,2 tok/s`. |
| **EX12** | Pipeline BPE `32k` + Sampling GPU | **Rust natif + Samp. GPU** | `290,3 tok/s E2E` (`3,4 %` CPU) | `PyTorch + HF BPE + GPU` `197,3 tok/s` | `PyTorch CPU sampling` perd `41,3 %` hors-GPU (`73,9 tok/s`). |
| **EX13** | Path Tracing & `LBVH` `100k` tris | **Rust / CUDA (Mega)** | `523,7 MRays/s` (`152,9 ms`) | `CUDA WF` `520,5` · **`wgpu` `345,6`** · `Triton` `39,4` | `wgpu` natif Windows Vulkan = `66 %` CUDA (`PSNR 77,4 dB`) ; `PyTorch` `0,38`. |
| **EX14** | Pipeline *GPU-Driven* `100k` inst. | **Rust / `wgpu` Indirect** | **`2 819,8 FPS`** (`CPU 49,2 µs`) | `CUDA Raster` `1 407 FPS` · `CPU draws` `92,8 FPS` | Vulkan matériel Windows bat CUDA logiciel `2,0×` et CPU draws `30,4×`. |
| **EX15** | Corps Rigides `16 384` `XPBD` | **Rust / CUDA (`cuGraph`)** | `P50 0,398 / P99 0,428 ms` | **`wgpu` `P99 0,782 ms`** · `Rust CPU` `P99 35,3 ms` | `Rust CPU` bat `Triton` en `P99` (`35,3` vs `35,7 ms`) ; `PyTorch` `91,9 ms/step`. |
| **EX16** | Fluide `SPH` `262k` + Tissu `XPBD` | **Rust / `wgpu` (Vulkan)** | **`250,3 MPart·steps/s`** (`1,05 ms`) | `CUDA SoA` `158,2` · **`sans reorder` `38,5`** (`4,11×` lent) | `wgpu` natif Windows (1 CommandBuffer) évite la taxe WDDM WSL2 des 40 passes tissu. |

---

## 3. Particularités de la station `i5-10600KF + RTX 3070 + 32 Go DDR4`

- **Avantages uniques** : présence de **Rattle `proved-o3`** (permettant les `4/4` binaires Piste B) et puissance brute de la **`RTX 3070` (`8 Go`, `220 W`, `~448 GB/s` GDDR6)** qui fait tourner l'intégralité des moteurs LLM (`EX09`–`EX12`) et 3D/Physique (`EX13`–`EX16`) très largement au-dessus du temps réel.
- **Limites matérielles de cette machine** : absence d'iGPU Intel UHD (`i5-10600KF` suffixe `F` — sondes Dual-GPU à compléter sur l'`i7-13700H`) et latence de soumission `/dev/dxg` WDDM sous WSL2 sur les micro-kernels répétés (démontrée en `EX16` où `wgpu` Windows natif devance CUDA WSL2).
