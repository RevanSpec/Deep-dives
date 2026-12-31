---
type: analyse-machine
projet: LAB-02
machine: i7-13700H + RTX A1000 + 32 Go DDR5
cpu: 13th Gen Intel Core i7-13700H (14C/20T, AVX2/FMA)
gpu: NVIDIA RTX A1000 6GB Laptop GPU (sm_86, 35 W TGP, driver 620.85.02) + Intel UHD (RPL-P)
ram: 32 Go DDR5
os: Fedora 44 Linux natif (x86_64)
statut: termine
date_mesure: 2026-12-24
date_maj: 2026-12-31
donnees_json: Resultats/results_i7_13700h_rtx_a1000.json
tags:
  - cat/analyse
  - lab
  - lab02
  - synthese-machine
  - machine/i7-13700h-rtxa1000
  - rattle-cuda
---

# 💻 Synthèse LAB-02 — `i7-13700H + RTX A1000 + 32 Go DDR5`

← [[00 - Dashboard Projet|Dashboard LAB-02]] | [[Synthese - LAB-02 - i5-10600KF + RTX 3070 + 32 Go DDR4|Comparer avec i5-10600KF + RTX 3070]] | [[03 - Synthese Globale LAB-02|Synthèse Globale LAB-02]] | [[00 - Dashboard Lab|Dashboard Lab]]

> [!summary] Fiche Machine & Verdict — `LAB-02` (`16 / 16` exercices GPU · `6` piles dont **`Rattle-CUDA proved-o3`** · `656` runs · `96/96` validés + `16` Dual-GPU `Intel UHD`)
> - **Configuration matérielle** : `13th Gen Intel Core i7-13700H` (`14C/20T`) · **`NVIDIA RTX A1000 6GB Laptop GPU`** (`sm_86`, `6 144 MiB GDDR6`, `35 W` TGP, ~`127 GB/s` effectifs, driver `620.85.02`) + **`Intel UHD (RPL-P)`** (Dual-GPU vérifié `16/16` en `wgpu`) · `32 Go DDR5` · **Fedora 44 Linux natif** (`Rust 1.99.1`, `PyTorch 2.16.0+cu132`, `Triton 3.9.0`, **`Rattle-CUDA proved-o3`** via `rcuda_sys` Driver/cuBLAS + `.ptx` AOT `sm_86`, `wgpu 31.0.1`).
> - **Source JSON** : `Resultats/results_i7_13700h_rtx_a1000.json` (`2026-12-24`, complété **`Rattle-CUDA` `16/16`** le `2026-12-31`).
> - **Verdict Kernel GPU pur (`16` exos, 6 piles)** : **`Rattle-CUDA proved-o3` s'impose #1 avec `7` victoires (`EX02`, `EX05`, `EX10`, `EX11`, `EX13`, `EX14`, `EX16`) et `GM 8,37×` vs CPU 20T** devant **`Python / Triton` `4` (`6,26×`)**, **`Rust / CUDA` `3` (`8,11×`)**, **`Rust / wgpu` `1` (`5,41×`)** et **`PyTorch` `1` (`1,36×`, `FlashAttention 15,71 TFLOP/s` FP16)**.
> - **Verdict End-to-End (PCIe inclus)** : **`Rattle-CUDA proved-o3` prend aussi la 1ʳᵉ place en E2E (`6` victoires, `GM 2,94×`, cumul `425,7 ms`, `Max RSS 236,7 Mo`)** devant **`Rust CPU 20T` (`5`)**, **`Triton` (`3`, `2,19×`)**, **`PyTorch` (`2`, `0,75×`)**, **`Rust / CUDA` (`0`, `2,77×`)** et **`Rust / wgpu` (`0`, `1,66×`)** — **`Rattle-CUDA` bat ou égale `Rust / CUDA` sur `13/16` en Kernel et `16/16` (`100 %`) en E2E** !

---

## 1. KPIs consolidés (`16` exercices sur `RTX A1000 6GB` + `i7-13700H`, `6` piles)

| Pile | Victoires Kernel (`16`) | Victoires E2E (`16`) | Cumul Kernel (`16` exos) | Cumul E2E (`16` exos) | GM Kernel vs CPU 20T | GM E2E vs CPU 20T | Wall méd. | `Max RSS` méd. | Portabilité `Intel UHD` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Rust CPU (`20` threads)** | 0 | 5 | `2 254,2 ms` | `2 254,2 ms` | `1,00×` *(baseline)* | `1,00×` | **`111,4 ms`** | **`63,6 Mo`** | CPU universel |
| **Python / PyTorch (`2.16`)** | 1 | 2 | `5 916,4 ms` | `6 145,8 ms` | `1,36×` | `0,75×` | `1 553,3 ms` | `1 115,9 Mo` | ❌ NVIDIA CUDA |
| **Python / Triton (`3.9`)** | 4 | 3 | `259,3 ms` | `485,3 ms` | `6,26×` | `2,19×` | `1 679,3 ms` | `1 012,4 Mo` | ❌ NVIDIA CUDA |
| **Rust / CUDA (`cudarc`)** | 3 | 0 | `236,7 ms` | `448,4 ms` | `8,11×` | `2,77×` | `340,3 ms` | `313,2 Mo` | ❌ NVIDIA CUDA |
| **`Rattle-CUDA` (`proved-o3`)** | **7** | **6** | **`230,0 ms`** | **`425,7 ms`** | **`8,37×`** | **`2,94×`** | `297,8 ms` | **`236,7 Mo`** | ❌ NVIDIA CUDA |
| **Rust / `wgpu` (`Vulkan 31`)** | 1 | 0 | `413,8 ms` | `737,2 ms` | `5,41×` | `1,66×` | **`267,2 ms`** | `305,4 Mo` | ✅ **`16/16` validé** |

---

## 2. Tableau complet des `16` exercices (`RTX A1000 6GB`, Fedora 44, `6` piles)

| ID | Exercice | Rust CPU (ms) | PyTorch K / E2E | Triton K / E2E | Rust CUDA K / E2E | **Rattle-CUDA K / E2E** | Rust wgpu K / E2E | Débit pic | Gagnant Kernel | Gagnant E2E |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **EX01** | Bande passante & Fusion | **10,46** | 14,08 / 58,82 | 2,23 / 44,62 | 2,12 / 43,82 | 2,12 / 41,27 | **2,11** / 74,52 | `127,09 GB/s` | **Rust wgpu** | **Rust CPU** |
| **EX02** | GEMM Dense & Tensor Cores | 119,91 | 4,93 / 14,21 | 6,23 / 15,58 | 4,73 / 14,02 | **4,73** / **13,10** | 13,41 / 26,46 | `3,64 TFLOP/s` | **Rattle-CUDA** | **Rattle-CUDA** |
| **EX03** | Réduction & Scan Blelloch | **7,42** | 2,76 / 41,91 | **2,22** / 42,11 | 2,82 / 31,44 | 2,83 / 28,55 | 2,56 / 44,87 | `60,43 GB/s` | **Triton** | **Rust CPU** |
| **EX04** | Histogramme & Hotspot | **6,52** | 13,67 / 21,69 | 0,66 / 9,04 | **0,54** / 7,34 | 0,54 / 7,26 | 0,54 / 15,18 | `125,07 GB/s` | **Rust CUDA** | **Rust CPU** |
| **EX05** | N-Corps 3D SRAM | 70,90 | 328,42 / 328,89 | 10,39 / 10,74 | 2,32 / 2,41 | **1,99** / **2,12** | 3,13 / 3,63 | `2,70 TFLOP/s` | **Rattle-CUDA** | **Rattle-CUDA** |
| **EX06** | Stencil 2D Halo SRAM | 38,15 | 26,72 / 34,15 | **11,69** / **18,82** | 13,07 / 21,62 | 12,41 / 20,53 | 14,39 / 27,61 | `114,79 GB/s` | **Triton** | **Triton** |
| **EX07** | SpMV CSR Power-Law | 31,54 | 11,76 / 18,05 | **11,20** / **17,39** | 13,05 / 19,01 | 12,95 / 18,77 | 15,46 / 25,48 | `89,21 GB/s` | **Triton** | **Triton** |
| **EX08** | Mandelbrot & Torture `FP64` | 375,29 | 4 390,6 / 4 401,1 | 10,41 / 18,42 | **8,30** / 13,79 | 8,34 / **13,51** | 14,59 / 21,21 | `219,82 GIters/s` | **Rust CUDA** | **Rattle-CUDA** |
| **EX09** | FlashAttention Causale | 160,19 | **5,48** / **11,08** | 22,24 / 27,92 | 21,06 / 26,54 | 18,12 / 23,28 | 48,22 / 55,63 | `1,57 TFLOP/s` | **PyTorch** | **PyTorch** |
| **EX10** | Bloc LLM Fusionné | **18,99** | 28,64 / 102,14 | 4,64 / 78,17 | 4,23 / 77,85 | **4,23** / 71,80 | 4,32 / 113,43 | `103,09 GB/s` | **Rattle-CUDA** | **Rust CPU** |
| **EX11** | GEMV Quantifié `INT4 Q4_0` | 27,73 | 147,23 / 150,63 | 9,52 / 13,16 | 2,27 / 5,39 | **2,26** / **5,08** | 3,30 / 7,49 | `124,58 GB/s` | **Rattle-CUDA** | **Rattle-CUDA** |
| **EX12** | Training MLP + AdamW | 614,73 | 24,43 / **31,22** | 26,94 / 33,51 | **23,66** / 32,27 | 23,67 / 31,27 | 65,96 / 78,92 | `3,27 TFLOP/s` | **Rust CUDA** | **PyTorch** |
| **EX13** | AM #1 — Launch Overhead `10k` | 20,84 | 26,02 / 26,19 | 73,69 / 73,96 | 20,80 / 20,83 | **19,52** / **19,55** | 25,08 / 25,34 | `512,40 kLaunches/s` | **Rattle-CUDA** | **Rattle-CUDA** |
| **EX14** | AM #2 — PCIe Pinned & Streams | 119,35 | 116,46 / 116,46 | 6,57 / 6,57 | 6,71 / 6,71 | **6,29** / **6,29** | 30,87 / 30,87 | `21,33 GB/s` | **Rattle-CUDA** | **Rattle-CUDA** |
| **EX15** | AM #3 — Pression VRAM & `P99` | 618,70 | 765,89 / 766,25 | **59,00** / **59,23** | 109,40 / 109,46 | 108,33 / 108,46 | 168,29 / 168,48 | `2 033,99 ops/s` | **Triton** | **Triton** |
| **EX16** | AM #4 — Multi-GPU HDR | **13,45** | 9,30 / 22,97 | 1,70 / 16,09 | 1,63 / 15,88 | **1,62** / 14,88 | 1,63 / 18,04 | `124,22 GB/s` | **Rattle-CUDA** | **Rust CPU** |

> [!tip] Duel direct `Rattle-CUDA (proved-o3)` vs `Rust / CUDA (cudarc)` sur `RTX A1000` (Fedora 44 natif)
> - **Domination sur Linux natif** : `Rattle-CUDA proved-o3` devance ou égale `Rust / CUDA` sur **`13 / 16` exercices en Kernel** (notamment `EX05` `1,99` vs `2,32 ms`, `EX09` `18,12` vs `21,06 ms`, **`EX13` `19,52 ms` / `512,4 kL/s`** vs `20,80 ms`, **`EX14` `6,29 ms` / `21,33 GB/s`** battant aussi `Triton 6,57 ms` !) et sur **`16 / 16` (`100 %`) en End-to-End** (`cumul E2E 425,7` vs `448,4 ms`).
> - **Sobriété mémoire systématique (`16 / 16`)** : `Rattle-CUDA` économise **`-43,4` à `-211,0 Mo`** de RAM hôte (`Max RSS` médian **`236,7 Mo`** vs `313,2 Mo` `Rust/CUDA`, médiane **`-77,9 Mo`**) grâce aux `.ptx` AOT sans `libnvrtc.so.13` résident et à l'allocateur Mimalloc, tout en validant **`16 / 16` checksums** (`0,00e+00` bit-exact sur `EX03`, `EX04`, `EX07`, `EX09`, `EX15`).

---

## 3. Spécificités observées sur `i7-13700H + RTX A1000 6GB + 32 Go DDR5`

- **Dual-GPU natif vérifié (`EX16`)** : le même binaire `Rust / wgpu` tourne sans modification sur `RTX A1000` (`1,63 ms`) **et** sur l'iGPU **`Intel UHD`** (`10,55 ms`, ratio `6,5×`).
- **PCIe Gen4 natif (`EX14`)** : `Rattle-CUDA` établit un record à **`21,33 GB/s` (`6,29 ms`)** sur PCIe 4.0 x8 (contre `10,62 GB/s` sur PCIe 3.0 `i5-10600KF`).
- **Effet bridage `FP64` `1:64` + CPU `20` threads (`EX08`)** : sur la sonde `FP64 512²`, le CPU `i7-13700H` (`26,1 ms`) bat la `RTX A1000 35 W` (`28,8 ms`) !
- **Enveloppe thermique `35 W` & `6 GiB` VRAM** : la `RTX A1000` sature autour de `~127 GB/s` GDDR6 et `~3,64 TFLOP/s FP32` (`~15,7 TFLOP/s FP16`), rendant le coût de transfert PCIe (`41–113 ms`) particulièrement visible en E2E face aux `20` threads Raptor Lake DDR5.
