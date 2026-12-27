---
type: analyse-machine
projet: LAB-02
machine: i5-10600KF + RTX 3070 + 32 Go DDR4
cpu: Intel Core i5-10600KF (6C/12T @ 4.10 GHz, PCIe Gen3, sans iGPU)
gpu: NVIDIA GeForce RTX 3070 8 Go (sm_86, GDDR6 448 GB/s, driver 621.47, CUDA 13.5)
ram: 32 Go DDR4-2400
os: WSL2 Ubuntu-26.04 + Windows 11 Vulkan natif (wgpu 31.0.1)
statut: termine
date_mesure: 2026-12-27
date_maj: 2026-12-27
donnees_json: Resultats/results_i5_10600kf_rtx_3070.json
tags:
  - cat/analyse
  - lab
  - lab02
  - synthese-machine
  - machine/i5-10600kf-rtx3070
---

# 🖥️ Synthèse LAB-02 — `i5-10600KF + RTX 3070 + 32 Go DDR4`

← [[00 - Dashboard Projet|Dashboard LAB-02]] | [[Synthese - LAB-02 - i7-13700H + RTX A1000 + 32 Go DDR5|Comparer avec i7-13700H + RTX A1000]] | [[03 - Synthese Globale LAB-02|Synthèse Globale LAB-02]] | [[00 - Dashboard Lab|Dashboard Lab]]

> [!summary] Fiche Machine & Verdict — `LAB-02` (`16 / 16` exercices GPU · `480` runs · `80/80` validés · `RTX 3070 8 Go`)
> - **Configuration matérielle** : `Intel Core i5-10600KF` (`6C/12T @ 4,10 GHz`, plateforme PCIe **Gen3**, suffixe `F` sans iGPU Intel UHD) · **`NVIDIA GeForce RTX 3070 8 Go`** (`sm_86`, `8 192 MiB GDDR6` `448 GB/s` théoriques, driver `621.47`, CUDA `13.5`) · `32 Go DDR4-2400` (`4 × 8 Go`) · **WSL2 `Ubuntu-26.04`** (`PyTorch 2.14.1+cu130`, `Triton 3.8.0`, `Rust 1.100`) + **Windows 11 Vulkan natif** (`Rust 1.94.1`, `wgpu 31.0.1` sur la même `RTX 3070`).
> - **Source JSON** : `Resultats/results_i5_10600kf_rtx_3070.json` (`2026-12-27`).
> - **Verdict Kernel GPU pur (`16` exos)** : **`Rust / CUDA` `7` victoires (`GM 35,74×` vs CPU 12T)** · **`Rust / wgpu` Vulkan Windows `5` victoires (`GM 30,36×` et plus bas cumul kernel `292,7 ms` !)** · **`Python / Triton` `2` (`29,93×`)** · **`PyTorch` `2` (`6,18×`)**.
> - **Verdict End-to-End (PCIe inclus)** : **`Rust / CUDA` (`5`, `GM 5,61×`)** devant **`Rust / wgpu` (`3`, `4,74×`)**, **`Triton` (`3`, `4,91×`)**, **`Rust CPU 12T` (`3`)** et **`PyTorch` (`2`, `2,05×`)**.

---

## 1. KPIs consolidés (`16` exercices sur `RTX 3070 8 Go` + `i5-10600KF`)

| Pile | Victoires Kernel (`16`) | Victoires E2E (`16`) | Cumul Kernel (`16` exos) | GM Kernel vs CPU 12T | GM E2E vs CPU 12T | Wall méd. | `Max RSS` méd. |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Rust CPU (`12` threads)** | 0 | 3 | `5 068,8 ms` | `1,00×` *(baseline)* | `1,00×` | **`233,6 ms`** | **`64,6 Mo`** |
| **Python / PyTorch (`2.14.1`)** | 2 | 2 | `2 226,5 ms` | `6,18×` | `2,05×` | `2 307,8 ms` | `952,9 Mo` |
| **Python / Triton (`3.8.0`)** | 2 | 3 | `399,3 ms` | `29,93×` | `4,91×` | `3 242,0 ms` | `859,0 Mo` |
| **Rust / CUDA (`cudarc`)** | **7** | **5** | `468,8 ms` *(224 ms hors EX13 WDDM)* | **`35,74×`** | **`5,61×`** | **`347,0 ms`** | **`231,4 Mo`** |
| **Rust / `wgpu` (Win Vulkan)** | 5 | 3 | **`292,7 ms`** | `30,36×` | `4,74×` | `458,4 ms` | — *(Win)* |

---

## 2. Tableau complet des `16` exercices (`RTX 3070 8 Go`, WSL2 + Windows Vulkan)

| ID | Exercice | Rust CPU (ms) | PyTorch K / E2E (ms) | Triton K / E2E (ms) | Rust CUDA K / E2E (ms) | Rust wgpu K / E2E (ms) | Débit pic | Gagnant Kernel | Gagnant E2E |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **EX01** | Bande passante & Fusion | 17,25 | 4,80 / 87,54 | 0,86 / 78,74 | 0,75 / 60,83 | **0,64** / 84,33 | **`418,18 GB/s`** | **Rust wgpu** | **Rust CPU** |
| **EX02** | GEMM Dense & Tensor Cores | 475,98 | 2,63 / 14,17 | 2,33 / 14,29 | **1,54** / **12,72** | 4,69 / 15,46 | **`11,20 TFLOP/s`** | **Rust CUDA** | **Rust CUDA** |
| **EX03** | Réduction & Scan Blelloch | 11,28 | 3,35 / 89,62 | 0,85 / 52,56 | 1,01 / 38,55 | **0,80** / 42,93 | **`167,39 GB/s`** | **Rust wgpu** | **Rust CPU** |
| **EX04** | Histogramme & Hotspot | 16,05 | 4,84 / 16,03 | 0,31 / 11,25 | **0,175** / **8,39** | 0,178 / 36,04 | **`383,25 GB/s`** | **Rust CUDA** | **Rust CUDA** |
| **EX05** | N-Corps 3D SRAM | 198,46 | 106,34 / 107,62 | 3,38 / 4,07 | **0,85** / **1,11** | 1,35 / 1,84 | **`6,30 TFLOP/s`** | **Rust CUDA** | **Rust CUDA** |
| **EX06** | Stencil 2D Halo SRAM | 82,98 | 8,90 / 18,31 | **3,51** / **12,86** | 3,84 / 15,45 | 4,25 / 15,96 | **`382,69 GB/s`** | **Triton** | **Triton** |
| **EX07** | SpMV CSR Power-Law | 59,35 | **3,86** / **11,63** | 3,89 / 12,08 | 4,58 / 12,09 | 4,91 / 15,15 | **`258,68 GB/s`** | **PyTorch** | **PyTorch** |
| **EX08** | Mandelbrot & Torture `FP64` | 1 009,99 | 1 400,9 / 1 418,2 | 3,81 / 21,59 | **3,33** / 10,44 | 5,65 / **10,39** | **`548,51 GIters/s`** | **Rust CUDA** | **Rust wgpu** |
| **EX09** | FlashAttention Causale | 363,88 | **3,20** / **11,90** | 5,59 / 13,46 | 7,49 / 14,55 | 18,30 / 25,00 | **`2,68 TFLOP/s`** | **PyTorch** | **PyTorch** |
| **EX10** | Bloc LLM Fusionné | 45,76 | 10,92 / 116,01 | 1,54 / 108,58 | 1,40 / 132,35 | **1,31** / 141,42 | **`332,92 GB/s`** | **Rust wgpu** | **Rust CPU** |
| **EX11** | GEMV Quantifié `INT4 Q4_0` | 106,79 | 46,95 / 51,65 | 3,08 / 7,19 | **0,73** / **4,78** | 1,08 / 6,38 | **`384,89 GB/s`** | **Rust CUDA** | **Rust CUDA** |
| **EX12** | Training MLP + AdamW | 1 530,59 | 13,84 / 30,29 | 9,41 / **19,82** | **8,26** / 24,19 | 23,68 / 51,44 | **`9,36 TFLOP/s`** | **Rust CUDA** | **Triton** |
| **EX13** | AM #1 — Launch Overhead `10k` | 42,73 | 233,38 / 233,92 | 283,00 / 283,50 | 244,70 / 244,84 | **29,13** / **29,50** | **`343,3 kL/s`** | **Rust wgpu** | **Rust wgpu** |
| **EX14** | AM #2 — PCIe Pinned & Streams | 290,27 | 49,15 / 49,15 | 12,84 / 12,84 | **12,67** / **12,67** | 25,95 / 25,95 | **`10,59 GB/s`** | **Rust CUDA** | **Rust CUDA** |
| **EX15** | AM #3 — Pression VRAM & `P99` | 782,13 | 330,07 / 330,38 | **64,26** / **64,57** | 176,97 / 177,09 | 170,35 / 170,67 | **`1 868 ops/s`** | **Triton** | **Triton** |
| **EX16** | AM #4 — Multi-GPU HDR | 35,28 | 3,33 / 28,70 | 0,61 / 26,64 | 0,55 / 21,21 | **0,48** / **14,66** | **`415,83 GB/s`** | **Rust wgpu** | **Rust wgpu** |

---

## 3. Comparaison directe `RTX 3070 (i5 DDR4 WSL2)` vs `RTX A1000 (i7 DDR5 Fedora)`

| Effet matériel mis en évidence | `i5-10600KF + RTX 3070 + DDR4` (WSL2 + Win) | `i7-13700H + RTX A1000 + DDR5` (Fedora natif) | Explication physique |
|---|---|---|---|
| **Bande passante GDDR6 (`EX01` / `EX11` / `EX16`)** | **`418,2` / `384,9` / `415,8 GB/s`** (`93 %` du pic `448 GB/s`) | `127,1` / `124,1` / `123,9 GB/s` | Bus `256 bits` GDDR6 `RTX 3070` = **`3,1×` à `3,4×`** la `RTX A1000` `128 bits` `35 W`. |
| **Calcul FP32 (`EX02` / `EX05` / `EX12`)** | **`11,20` / `6,30` / `9,36 TFLOP/s`** | `3,63` / `2,32` / `3,27 TFLOP/s` | `5 888` cœurs CUDA `220 W` vs `2 048` cœurs `35 W` = **`2,7×` à `3,1×`**. |
| **PCIe Pinned Streams (`EX14`)** | `10,59 GB/s` *(PCIe **Gen3**)* | **`20,42 GB/s`** *(PCIe **Gen4**)* | Le chipset Comet Lake (`i5-10600KF`) est limité au **PCIe 3.0** (`1,93×` plus lent que le PCIe 4.0 de l'`i7-13700H`). |
| **Taxe WDDM WSL2 (`EX13`, `10k` micro-kernels)** | CUDA WSL2 `244,7 ms` (`24,5 µs/l`) vs **`wgpu` Win `29,1 ms` (`2,9 µs/l`)** | **CUDA Linux natif `20,8 ms` (`2,08 µs/l`)** ≈ `wgpu` `25,1 ms` | La paravirtualisation `/dev/dxg` WDDM de WSL2 ajoute **`~22 µs`** par soumission CUDA unitaire (que `wgpu` natif Windows et les `CUDA Graphs` contournent intégralement). |
| **Baseline CPU (`16` exos cumulés)** | `5 068,8 ms` (`i5` `12T` DDR4) | **`2 295,8 ms`** (`i7` `20T` DDR5 — **`2,21×` plus rapide**) | Explique pourquoi l'accélération relative GPU/CPU passe de `8,1×` (`A1000/i7`) à **`35,7×`** (`3070/i5`). |
