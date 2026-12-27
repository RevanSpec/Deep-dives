---
type: analyse-machine
projet: LAB-02
machine: i7-13700H + RTX A1000 + 32 Go DDR5
cpu: 13th Gen Intel Core i7-13700H (14C/20T, AVX2/FMA)
gpu: NVIDIA RTX A1000 6GB Laptop GPU (sm_86, 35 W TGP) + Intel UHD (RPL-P)
ram: 32 Go DDR5
os: Fedora 44 Linux natif (x86_64)
statut: termine
date_mesure: 2026-12-24
date_maj: 2026-12-27
donnees_json: Resultats/results_i7_13700h_rtx_a1000.json
tags:
  - cat/analyse
  - lab
  - lab02
  - synthese-machine
  - machine/i7-13700h-rtxa1000
---

# 💻 Synthèse LAB-02 — `i7-13700H + RTX A1000 + 32 Go DDR5`

← [[00 - Dashboard Projet|Dashboard LAB-02]] | [[Synthese - LAB-02 - i5-10600KF + RTX 3070 + 32 Go DDR4|Comparer avec i5-10600KF + RTX 3070]] | [[03 - Synthese Globale LAB-02|Synthèse Globale LAB-02]] | [[00 - Dashboard Lab|Dashboard Lab]]

> [!summary] Fiche Machine & Verdict — `LAB-02` (`16` exercices GPU · `560` runs · `80/80` validés · Dual-GPU `RTX A1000` + `Intel UHD`)
> - **Configuration matérielle** : `13th Gen Intel Core i7-13700H` (`14C/20T`) · **`NVIDIA RTX A1000 6GB Laptop GPU`** (`sm_86`, `6 144 MiB GDDR6`, `35 W` TGP, ~`127 GB/s` effectifs) + **`Intel UHD (RPL-P)`** (Dual-GPU vérifié `16/16` en `wgpu`) · `32 Go DDR5` · **Fedora 44 Linux natif**.
> - **Source JSON** : `Resultats/results_i7_13700h_rtx_a1000.json` (`2026-12-24`).
> - **Verdict Kernel GPU pur** : **`Rust / CUDA` `8` victoires (`GM 8,11×` vs CPU 20T)** · **`Python / Triton` `5` (`6,26×`)** · **`Rust / wgpu` `2` (`5,41×`)** · **`PyTorch` `1` (`1,36×`, `FlashAttention 15,71 TFLOP/s` FP16)**.
> - **Verdict End-to-End (PCIe inclus)** : **`Rust / CUDA` (`5`, `GM 2,77×`)** et **`Rust CPU 20T` (`5`)** à égalité devant **`Triton` (`4`)** et **`PyTorch` (`2`)** — preuve que sur un CPU moderne `20` threads + DDR5 face à un GPU mobile `35 W`, le transfert PCIe paginé *one-shot* annule le gain GPU sur `5` exercices sur `16`.

---

## 1. KPIs consolidés (`16` exercices sur `RTX A1000 6GB` + `i7-13700H`)

| Pile | Victoires Kernel (`16`) | Victoires E2E (`16`) | Cumul Kernel (`16` exos) | GM Kernel vs CPU 20T | Wall méd. | `Max RSS` méd. | Portabilité `Intel UHD` |
|---|---:|---:|---:|---:|---:|---:|---|
| **Rust CPU (`20` threads)** | 0 | **5** | `2 295,8 ms` | `1,00×` *(baseline)* | **`111 ms`** | **`141 Mo`** | CPU universel |
| **Python / PyTorch (`2.16`)** | 1 | 2 | `5 938,1 ms` | `1,36×` | `1 553 ms` | `1 116 Mo` | ❌ NVIDIA CUDA |
| **Python / Triton (`3.9`)** | 5 | 4 | `259,3 ms` | `6,26×` | `1 679 ms` | `1 012 Mo` | ❌ NVIDIA CUDA |
| **Rust / CUDA (`cudarc`)** | **8** | **5** | **`236,7 ms`** | **`8,11×`** | `340 ms` | `313 Mo` | ❌ NVIDIA CUDA |
| **Rust / `wgpu` (`Vulkan 31`)** | 2 | 0 | `399,3 ms` | `5,41×` | **`267 ms`** | **`305 Mo`** | ✅ **`16/16` validé** |

---

## 2. Tableau complet des `16` exercices (`RTX A1000 6GB`, Fedora 44)

| ID | Exercice | Rust CPU (ms) | PyTorch K / E2E (ms) | Triton K / E2E (ms) | Rust CUDA K / E2E (ms) | Rust wgpu K / E2E (ms) | Débit pic | Gagnant Kernel | Gagnant E2E |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **EX01** | Bande passante & Fusion | 10,46 | 14,08 / 58,82 | 2,23 / 44,62 | 2,12 / 43,82 | **2,11** / 74,52 | `127,09 GB/s` | **Rust wgpu** | **Rust CPU** |
| **EX02** | GEMM Dense & Tensor Cores | 119,91 | 4,94 / 14,21 | 6,23 / 15,58 | **4,74** / **14,02** | 13,41 / 26,46 | `3,63 TF` (`12,9` FP16) | **Rust CUDA** | **Rust CUDA** |
| **EX03** | Réduction & Scan Blelloch | 7,42 | 2,76 / 41,91 | **2,22** / 42,11 | 2,82 / 31,44 | 2,56 / 44,87 | `60,43 GB/s` | **Triton** | **Rust CPU** |
| **EX04** | Histogramme & Hotspot | 6,52 | 13,67 / 21,69 | 0,66 / 9,04 | **0,54** / 7,34 | 0,54 / 15,18 | `125,07 GB/s` | **Rust CUDA** | **Rust CPU** |
| **EX05** | N-Corps 3D SRAM | 70,90 | 328,43 / 328,89 | 10,39 / 10,74 | **2,32** / **2,41** | 3,13 / 3,63 | `2,32 TFLOP/s` | **Rust CUDA** | **Rust CUDA** |
| **EX06** | Stencil 2D Halo SRAM | 38,15 | 26,72 / 34,15 | **11,69** / **18,82** | 13,07 / 21,62 | 14,39 / 27,61 | `114,79 GB/s` | **Triton** | **Triton** |
| **EX07** | SpMV CSR Power-Law | 31,54 | 11,76 / 18,05 | **11,20** / **17,39** | 13,05 / 19,01 | 15,46 / 25,48 | `89,21 GB/s` | **Triton** | **Triton** |
| **EX08** | Mandelbrot & Torture `FP64` | 375,29 | 4 390,57 / 4 401,1 | 10,41 / 18,42 | **8,30** / **13,79** | 14,59 / 21,21 | `219,82 GIters/s` | **Rust CUDA** | **Rust CUDA** |
| **EX09** | FlashAttention Causale | 160,19 | **5,48** / **11,08** | 22,24 / 27,92 | 21,06 / 26,54 | 48,22 / 55,63 | `1,57` (`15,7` FP16) | **PyTorch** | **PyTorch** |
| **EX10** | Bloc LLM Fusionné | 18,99 | 28,64 / 102,14 | 4,64 / 78,17 | **4,23** / 77,85 | 4,32 / 113,43 | `103,02 GB/s` | **Rust CUDA** | **Rust CPU** |
| **EX11** | GEMV Quantifié `INT4 Q4_0` | 27,73 | 147,23 / 150,63 | 9,52 / 13,16 | **2,27** / **5,39** | 3,30 / 7,49 | `124,08 GB/s` | **Rust CUDA** | **Rust CUDA** |
| **EX12** | Training MLP + AdamW | 614,73 | 24,43 / **31,22** | 26,94 / 33,51 | **23,67** / 32,27 | 65,96 / 78,92 | `3,27 TFLOP/s` | **Rust CUDA** | **PyTorch** |
| **EX13** | AM #1 — Launch Overhead `10k` | 20,84 | 26,02 / 26,19 | 73,69 / 73,96 | **20,80** / **20,83** | 25,08 / 25,34 | `480,7 kL/s` | **Rust CUDA** | **Rust CUDA** |
| **EX14** | AM #2 — PCIe Pinned & Streams | 119,35 | 116,46 / 116,46 | **6,57** / **6,57** | 6,71 / 6,71 | 30,87 / 30,87 | `20,42 GB/s` | **Triton** | **Triton** |
| **EX15** | AM #3 — Pression VRAM & `P99` | 618,70 | 765,89 / 766,25 | **59,00** / **59,23** | 109,40 / 109,46 | 168,29 / 168,48 | `2 034 ops/s` | **Triton** | **Triton** |
| **EX16** | AM #4 — Multi-GPU HDR | 13,45 | 9,30 / 22,97 | 1,70 / 16,09 | 1,63 / 15,88 | **1,63** / 18,04 | `123,85 GB/s` | **Rust wgpu** | **Rust CPU** |

---

## 3. Spécificités observées sur `i7-13700H + RTX A1000 6GB + 32 Go DDR5`

- **Dual-GPU natif vérifié (`EX16`)** : le même binaire `Rust / wgpu` tourne sans modification sur `RTX A1000` (`1,63 ms`) **et** sur l'iGPU **`Intel UHD`** (`10,55 ms`, ratio `6,5×`).
- **Effet bridage `FP64` `1:64` + CPU `20` threads (`EX08`)** : sur la sonde `FP64 512²`, le CPU `i7-13700H` (`26,1 ms`) bat la `RTX A1000 35 W` (`28,8 ms`) !
- **Enveloppe thermique `35 W` & `6 GiB` VRAM** : la `RTX A1000` sature autour de `~127 GB/s` GDDR6 et `~3,6 TFLOP/s FP32` (`~15,7 TFLOP/s FP16`), rendant le coût de transfert PCIe (`43–113 ms`) particulièrement visible en E2E face aux `20` threads Raptor Lake DDR5.
