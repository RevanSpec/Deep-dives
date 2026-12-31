---
type: projet-lab
id: LAB-02
titre: Benchmark GPU Python vs Rust vs Rattle-CUDA (PyTorch, Triton, CUDA, Rattle-CUDA, wgpu)
statut: termine
priorite: haute
categorie: gpu
avancement: 100
date_creation: 2026-12-24
date_maj: 2026-12-31
resume: Comparaison exhaustive du calcul accéléré GPU sur NVIDIA RTX 3070 8GB & RTX A1000 6GB (Ampere sm_86) + Intel UHD (portabilité Vulkan) entre Python (PyTorch, Triton), Rust (CUDA natif cudarc/cuBLAS, wgpu Vulkan/WGSL), Rattle-CUDA (proved-o3 via rcuda_sys Driver/cuBLAS, réintégré 16/16 sur les 2 machines après LAB-05) et baseline CPU Rust sur 16 exercices en 4 séries (Roofline, Physique/Irrégulier, DL/LLM/INT4, Angles Morts GPU).
tags:
  - cat/dashboard
  - lab
  - projet
  - benchmark
  - gpu
  - python
  - rust
  - rattle
  - rattle-cuda
  - cuda
  - triton
  - wgpu
---

# 🎮 LAB-02 — Benchmark GPU : Python vs Rust vs `Rattle-CUDA` (`PyTorch` · `Triton` · `CUDA` · `Rattle-CUDA` · `wgpu`)

← Retour au [[00 - Dashboard Lab|Dashboard Général du Lab]] | [[02 - Cartographie & Protocole LAB-02|02 - Cartographie & Protocole]] | [[03 - Synthese Globale LAB-02|03 - Synthèse Globale LAB-02]]

> [!abstract] Objectif du projet
> Mesurer rigoureusement les performances GPU (**temps kernel pur `kernel_ms`**, **temps bout-en-bout `e2e_ms`**, **débit Roofline `GB/s` / `TFLOP/s`**, **temps de démarrage/JIT**, **VRAM & RAM hôte**, **efficacité énergétique `W`**) entre **Python (`PyTorch` + `Triton`)**, **Rust (`CUDA` natif via `cudarc`/`cuBLAS` + `wgpu` Vulkan/WGSL portable)**, **`Rattle-CUDA` (`proved-o3`, réintégré `16/16` sur les `2` GPU grâce au portage Driver/cuBLAS de `LAB-05`)** et une **baseline `Rust CPU` multi-thread** sur **16 exercices répartis en 4 séries** (Fondamentaux & Roofline, Physique & Irrégulier, Deep Learning/LLM/`INT4`, et 4 Angles Morts GPU).  
> *(Initialement disqualifié sur `LAB-02`, **Rattle** a été relancé sur les `16/16` exercices GPU sur les **2 machines** après le portage `LAB-05` : **`16/16` prouvés `proved-o3` & validés sur `RTX 3070`** (#1 GM Kernel `37,80×` / E2E `5,78×`) **et sur `RTX A1000` Fedora 44** (**#1 `7` victoires Kernel / `6` E2E**, **#1 GM `8,37×` / `2,94×`**, `16/16` devant `Rust/CUDA` en E2E, `-43` à `-211 Mo` RAM) — voir [[Synthese - LAB-02 - i5-10600KF + RTX 3070 + 32 Go DDR4|Synthèse RTX 3070]] & [[Synthese - LAB-02 - i7-13700H + RTX A1000 + 32 Go DDR5|Synthèse RTX A1000]].)*

---

## 🏆 Vue rapide des scores (Obsidian Base dynamique)

![[01 - Exercices.base]]

---

## 📊 Tableau comparatif & Graphique (auto-généré par le runner GPU)

<!-- DASHBOARD_SCORES_START -->
> [!summary] Synthèse GPU — Run du `2026-12-24 15:10:49`
> - **GPU** : `NVIDIA RTX A1000 6GB Laptop GPU` (`sm_86`, `6144 MiB`, driver `620.85.02`)
> - **CPU (Baseline multi-thread)** : `13th Gen Intel(R) Core(TM) i7-13700H`
> - **Piles** : `PyTorch 2.16.0+cu132` · `Triton 3.9.0` · `Rust 1.99.1 (58cf8f9c3 2026-10-13)` (`cudarc 0.19` + `wgpu 31`)
> - **Protocole** : `5` runs mesurés + `2` warmups · Validation : ✅ 100 % conforme

### ⚡ Temps Kernel GPU pur (`kernel_ms`) & Débit Roofline

| ID | Exercice | Régime | Rust CPU (ms) | PyTorch (ms) | Triton (ms) | Rust CUDA (ms) | Rust wgpu (ms) | Débit max | Plus rapide | Validé |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **EX01** | [[Exercices/EX01 - Bande Passante VRAM & Fusion\|EX01 - Bande Passante & Fusion]] | Memory-Bound (GB/s) | 10.46 | 14.08 | 2.231 | 2.116 | 2.112 | **127.09 GB/s** | **Rust wgpu** | ✅ |
| **EX02** | [[Exercices/EX02 - GEMM Dense & Tensor Cores\|EX02 - GEMM & Tensor Cores]] | Compute-Bound (TFLOP/s) | 119.9 | 4.935 | 6.226 | 4.735 | 13.41 | **3.63 TFLOP/s** | **Rust CUDA** | ✅ |
| **EX03** | [[Exercices/EX03 - Reduction & Scan Blelloch\|EX03 - Réduction & Scan]] | Sync & Shared-Mem (GB/s) | 7.423 | 2.756 | 2.221 | 2.822 | 2.556 | **60.43 GB/s** | **Triton** | ✅ |
| **EX04** | [[Exercices/EX04 - Histogramme & Contention Atomique\|EX04 - Histogramme & Atomiques]] | Atomic-Contention (GB/s) | 6.519 | 13.67 | 0.664 | 0.537 | 0.543 | **125.07 GB/s** | **Rust CUDA** | ✅ |
| **EX05** | [[Exercices/EX05 - Simulation N-Corps 3D SRAM\|EX05 - N-Corps 3D SRAM]] | SRAM-Tiling (TFLOP/s) | 70.90 | 328.4 | 10.39 | 2.315 | 3.126 | **2.32 TFLOP/s** | **Rust CUDA** | ✅ |
| **EX06** | [[Exercices/EX06 - Stencil 2D Halo & Coalescence\|EX06 - Stencil 2D Halo]] | Stencil & Halo (GB/s) | 38.15 | 26.72 | 11.69 | 13.07 | 14.39 | **114.79 GB/s** | **Triton** | ✅ |
| **EX07** | [[Exercices/EX07 - Algebre Creuse SpMV CSR Power-Law\|EX07 - SpMV CSR Power-Law]] | Irregular Sparse (GB/s) | 31.54 | 11.76 | 11.20 | 13.05 | 15.46 | **89.21 GB/s** | **Triton** | ✅ |
| **EX08** | [[Exercices/EX08 - Mandelbrot Divergence Warps & FP64\|EX08 - Mandelbrot & FP64]] | Warp-Div & FP64 (GIters/s) | 375.3 | 4 390.6 | 10.41 | 8.296 | 14.59 | **219.82 GIters/s** | **Rust CUDA** | ✅ |
| **EX09** | [[Exercices/EX09 - FlashAttention Causale SRAM\|EX09 - FlashAttention]] | SRAM-Attention (TFLOP/s) | 160.2 | 5.478 | 22.24 | 21.06 | 48.22 | **1.57 TFLOP/s** | **PyTorch** | ✅ |
| **EX10** | [[Exercices/EX10 - Bloc LLM Fusionne RMSNorm RoPE SwiGLU\|EX10 - Bloc LLM Fusionné]] | Fused LLM Block (GB/s) | 18.99 | 28.64 | 4.642 | 4.234 | 4.319 | **103.02 GB/s** | **Rust CUDA** | ✅ |
| **EX11** | [[Exercices/EX11 - GEMV Quantifie INT4 Q4_0\|EX11 - GEMV INT4 Q4_0]] | INT4 Decode (GB/s) | 27.73 | 147.2 | 9.524 | 2.271 | 3.299 | **124.08 GB/s** | **Rust CUDA** | ✅ |
| **EX12** | [[Exercices/EX12 - Entrainement Complet MLP AdamW\|EX12 - Training MLP AdamW]] | Full Training (TFLOP/s) | 614.7 | 24.43 | 26.94 | 23.66 | 65.96 | **3.27 TFLOP/s** | **Rust CUDA** | ✅ |
| **EX13** | [[Exercices/EX13 - AM Kernel Launch Overhead\|EX13 - Launch Overhead]] | Host Launch (kLaunches/s) | 20.84 | 26.02 | 73.69 | 20.80 | 25.08 | **480.74 kLaunches/s** | **Rust CUDA** | ✅ |
| **EX14** | [[Exercices/EX14 - AM PCIe Pinned Memory & Streams\|EX14 - PCIe & Streams]] | PCIe Overlap (GB/s) | 119.4 | 116.5 | 6.572 | 6.712 | 30.87 | **20.42 GB/s** | **Triton** | ✅ |
| **EX15** | [[Exercices/EX15 - AM Pression VRAM & Latence P99\|EX15 - VRAM & P99]] | VRAM Alloc & P99 (ops/s) | 618.7 | 765.9 | 59.00 | 109.4 | 168.3 | **2033.99 ops/s** | **Triton** | ✅ |
| **EX16** | [[Exercices/EX16 - AM Portabilite Multi-GPU\|EX16 - Multi-GPU wgpu]] | Multi-GPU HDR (GB/s) | 13.45 | 9.302 | 1.699 | 1.628 | 1.626 | **123.85 GB/s** | **Rust wgpu** | ✅ |

### 🔌 Temps End-to-End (`e2e_ms`, transferts PCIe inclus) & Empreinte RAM/Démarrage

| ID | Exercice | Rust CPU (ms) | PyTorch E2E (ms) | Triton E2E (ms) | Rust CUDA E2E (ms) | Rust wgpu E2E (ms) | Wall PyTorch / Rust CUDA | Plus rapide E2E |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **EX01** | [[Exercices/EX01 - Bande Passante VRAM & Fusion\|EX01 - Bande Passante & Fusion]] | 10.46 | 58.82 | 44.62 | 43.82 | 74.52 | `1 731.7` / `433.3` ms | **Rust CPU** |
| **EX02** | [[Exercices/EX02 - GEMM Dense & Tensor Cores\|EX02 - GEMM & Tensor Cores]] | 119.9 | 14.21 | 15.58 | 14.02 | 26.46 | `1 521.6` / `515.5` ms | **Rust CUDA** |
| **EX03** | [[Exercices/EX03 - Reduction & Scan Blelloch\|EX03 - Réduction & Scan]] | 7.423 | 41.91 | 42.11 | 31.44 | 44.87 | `1 359.2` / `343.2` ms | **Rust CPU** |
| **EX04** | [[Exercices/EX04 - Histogramme & Contention Atomique\|EX04 - Histogramme & Atomiques]] | 6.519 | 21.69 | 9.045 | 7.344 | 15.18 | `1 584.9` / `337.3` ms | **Rust CPU** |
| **EX05** | [[Exercices/EX05 - Simulation N-Corps 3D SRAM\|EX05 - N-Corps 3D SRAM]] | 70.90 | 328.9 | 10.74 | 2.408 | 3.632 | `1 917.6` / `280.4` ms | **Rust CUDA** |
| **EX06** | [[Exercices/EX06 - Stencil 2D Halo & Coalescence\|EX06 - Stencil 2D Halo]] | 38.15 | 34.15 | 18.82 | 21.62 | 27.61 | `1 431.5` / `318.3` ms | **Triton** |
| **EX07** | [[Exercices/EX07 - Algebre Creuse SpMV CSR Power-Law\|EX07 - SpMV CSR Power-Law]] | 31.54 | 18.05 | 17.39 | 19.01 | 25.48 | `1 326.2` / `361.9` ms | **Triton** |
| **EX08** | [[Exercices/EX08 - Mandelbrot Divergence Warps & FP64\|EX08 - Mandelbrot & FP64]] | 375.3 | 4 401.1 | 18.42 | 13.79 | 21.21 | `6 394.9` / `320.8` ms | **Rust CUDA** |
| **EX09** | [[Exercices/EX09 - FlashAttention Causale SRAM\|EX09 - FlashAttention]] | 160.2 | 11.08 | 27.92 | 26.54 | 55.63 | `1 320.4` / `333.7` ms | **PyTorch** |
| **EX10** | [[Exercices/EX10 - Bloc LLM Fusionne RMSNorm RoPE SwiGLU\|EX10 - Bloc LLM Fusionné]] | 18.99 | 102.1 | 78.17 | 77.85 | 113.4 | `1 835.6` / `559.0` ms | **Rust CPU** |
| **EX11** | [[Exercices/EX11 - GEMV Quantifie INT4 Q4_0\|EX11 - GEMV INT4 Q4_0]] | 27.73 | 150.6 | 13.16 | 5.392 | 7.492 | `1 463.9` / `269.0` ms | **Rust CUDA** |
| **EX12** | [[Exercices/EX12 - Entrainement Complet MLP AdamW\|EX12 - Training MLP AdamW]] | 614.7 | 31.22 | 33.51 | 32.27 | 78.92 | `2 104.4` / `404.2` ms | **PyTorch** |
| **EX13** | [[Exercices/EX13 - AM Kernel Launch Overhead\|EX13 - Launch Overhead]] | 20.84 | 26.19 | 73.96 | 20.83 | 25.34 | `1 266.9` / `291.6` ms | **Rust CUDA** |
| **EX14** | [[Exercices/EX14 - AM PCIe Pinned Memory & Streams\|EX14 - PCIe & Streams]] | 119.4 | 116.5 | 6.572 | 6.711 | 30.87 | `1 679.8` / `383.4` ms | **Triton** |
| **EX15** | [[Exercices/EX15 - AM Pression VRAM & Latence P99\|EX15 - VRAM & P99]] | 618.7 | 766.3 | 59.23 | 109.5 | 168.5 | `2 043.2` / `420.3` ms | **Triton** |
| **EX16** | [[Exercices/EX16 - AM Portabilite Multi-GPU\|EX16 - Multi-GPU wgpu]] | 13.45 | 22.97 | 16.09 | 15.88 | 18.04 | `1 397.7` / `312.6` ms | **Rust CPU** |

### 📈 Accélération Kernel GPU pur vs Baseline Rust CPU multi-thread (×)

```mermaid
xychart-beta
    title "Gain Kernel GPU vs Rust CPU 20 threads (×)"
    x-axis ["EX01", "EX02", "EX03", "EX04", "EX05", "EX06", "EX07", "EX08", "EX09", "EX10", "EX11", "EX12", "EX13", "EX14", "EX15", "EX16"]
    y-axis "Facteur (× plus rapide que Rust CPU)" 0 --> 60
    bar [4.9, 25.3, 2.6, 12.1, 30.6, 2.9, 2.4, 45.2, 7.6, 4.5, 12.2, 26.0, 1.0, 17.8, 5.7, 8.3]
    line [4.7, 19.3, 3.3, 9.8, 6.8, 3.3, 2.8, 36.0, 7.2, 4.1, 2.9, 22.8, 0.3, 18.2, 10.5, 7.9]
    line [5.0, 8.9, 2.9, 12.0, 22.7, 2.7, 2.0, 25.7, 3.3, 4.4, 8.4, 9.3, 0.8, 3.9, 3.7, 8.3]
```
*Barres = Rust CUDA (`cudarc`/`cuBLAS`) · 1ʳᵉ courbe = Python Triton · 2ᵉ courbe = Rust `wgpu` (Vulkan/WGSL).*
<!-- DASHBOARD_SCORES_END -->

---

## 📑 Feuille de route & Fiches par exercice (4 séries · 16 exercices cibles)

> [!important] Fiches de Synthèse par Machine (`LAB-02`) & Méthodologie
> - 🖥️ **Machine 1 (`i5-10600KF + RTX 3070 + 32 Go DDR4`)** : [[Synthese - LAB-02 - i5-10600KF + RTX 3070 + 32 Go DDR4|Synthèse LAB-02 — i5-10600KF + RTX 3070 (`16/16` ✅ · `6` piles dont **`Rattle-CUDA proved-o3`** `16/16` · `418 GB/s` · `wgpu 5 / CUDA 4 / Rattle-CUDA 3 [GM #1 37,80×] / Triton 2 / PyTorch 2`)]]
> - 💻 **Machine 2 (`i7-13700H + RTX A1000 + 32 Go DDR5`)** : [[Synthese - LAB-02 - i7-13700H + RTX A1000 + 32 Go DDR5|Synthèse LAB-02 — i7-13700H + RTX A1000 (`16/16` ✅ · `6` piles dont **`Rattle-CUDA proved-o3`** `16/16` + Dual-GPU UHD · **`Rattle-CUDA` #1 `7` K / `6` E2E [GM `8,37×` / `2,94×`]** / `Triton 4` / `CUDA 3` / `wgpu 1` / `PyTorch 1`)]]
> - 🏆 **[[03 - Synthese Globale LAB-02|03 - Synthèse Globale LAB-02 (16 Exercices, 6 Piles × 2 Machines avec Rattle-CUDA, 1 232 Runs & Matrice de Décision GPU)]]**
> - 🗺️ **[[02 - Cartographie & Protocole LAB-02|02 - Cartographie des 16 Domaines GPU, 8 Cas Limites & Protocole de Mesure]]**

### 🔵 Série 1 — Fondamentaux GPU & Modèle Roofline (`EX01` → `EX04`) — *Complète (4/4 validés ✅)*

| ID | Exercice | Régime Roofline & Cas limites | Fiche |
|---|---|---|---|
| **EX01** | Streaming, Bande Passante VRAM & Fusion (`2²⁴ + 1`) | *Memory-Bound*, fusion 5 ops (Triad + SiLU), *tail effect* impair, `GB/s` | [[Exercices/EX01 - Bande Passante VRAM & Fusion\|EX01 - Bande Passante & Fusion]] |
| **EX02** | GEMM Dense `FP32` & Tensor Cores `FP16` (`2049²`) | *Compute-Bound*, non-aligné `2048+1`, `cuBLAS` vs tuilé *shared mem*, `TFLOP/s` | [[Exercices/EX02 - GEMM Dense & Tensor Cores\|EX02 - GEMM & Tensor Cores]] |
| **EX03** | Réduction Parallèle & Prefix-Sum Blelloch (`2²⁴ - 3`) | *Sync-Bound*, *shared memory* 3 passes, bords non-puissance de 2, **bit-exact** | [[Exercices/EX03 - Reduction & Scan Blelloch\|EX03 - Réduction & Scan]] |
| **EX04** | Histogramme 256 Bins & Contention Atomique *Hotspot* | Uniforme `32 MiB` + Zipf `90 %` sur 4 bins, privatisation SRAM, **bit-exact** | [[Exercices/EX04 - Histogramme & Contention Atomique\|EX04 - Histogramme & Atomiques]] |

### 🟠 Série 2 — Calcul Scientifique, Physique & Algorithmes Irréguliers (`EX05` → `EX08`) — *Complète (4/4 validés ✅)*

| ID | Exercice | Régime & Cas limites | Fiche |
|---|---|---|---|
| **EX05** | Simulation N-Corps 3D (`16 387` corps, `268.5M` paires) | Tuilage SRAM vs VRAM, `rsqrt`, ratio de masses $10^{5}:1$, $\varepsilon^2 = 10^{-5}$ | [[Exercices/EX05 - Simulation N-Corps 3D SRAM\|EX05 - N-Corps 3D SRAM]] |
| **EX06** | Pochoir 2D 9-Points (`2050² × 40` pas + *Halo* SRAM) | *Shared memory* `18×19` anti *bank-conflicts*, sonde Coalescé vs *Strided* | [[Exercices/EX06 - Stencil 2D Halo & Coalescence\|EX06 - Stencil 2D Halo]] |
| **EX07** | Algèbre Creuse `SpMV` CSR *Power-Law* (`5.72M` NNZ) | Hubs `16 384` vs `16` NNZ (`1024×`), `cuSPARSE` vs CSR-Vector 16T, sonde naïf | [[Exercices/EX07 - Algebre Creuse SpMV CSR Power-Law\|EX07 - SpMV CSR Power-Law]] |
| **EX08** | Mandelbrot Profond `2048²` (`1024` iters) & Torture `FP64` | **Divergence de warps** extrême, mur matériel Ampere `FP64 1:64` (`54×`), sans `f64` WGSL | [[Exercices/EX08 - Mandelbrot Divergence Warps & FP64\|EX08 - Mandelbrot & FP64]] |

### 🟢 Série 3 — Deep Learning, Inférence LLM & Quantification (`EX09` → `EX12`) — *Complète (4/4 validés ✅)*

| ID | Exercice | Régime & Cas limites | Fiche |
|---|---|---|---|
| **EX09** | Attention Causale Fusionnée (*FlashAttention* SRAM `16×2048×64`) | Online Softmax SRAM (`32 Mo` VRAM), outliers, sonde `FP16` (`15.7 TFLOP/s`) | [[Exercices/EX09 - FlashAttention Causale SRAM\|EX09 - FlashAttention]] |
| **EX10** | Bloc LLM Fusionné (`RMSNorm + RoPE + SwiGLU`, `8192×4096`) | 1 passe SRAM (`416 Mo`) vs `PyTorch eager` (`1056 Mo`), $\epsilon = 10^{-6}$ & pics `±25` | [[Exercices/EX10 - Bloc LLM Fusionne RMSNorm RoPE SwiGLU\|EX10 - Bloc LLM Fusionné]] |
| **EX11** | Inférence LLM Locale — GEMV `INT4` (`Q4_0`, `11008×4096 × 10`) | Décompression registres (`26.9 Mo`, `792 GB/s` équiv. FP32) vs `PyTorch` (`380 Mo`) | [[Exercices/EX11 - GEMV Quantifie INT4 Q4_0\|EX11 - GEMV INT4 Q4_0]] |
| **EX12** | Entraînement Complet GPU (`MLP Forward + Backprop + AdamW`) | `PyTorch Autograd` vs `Rust CUDA` (`cuBLAS`+NVRTC) vs `Triton` vs `wgpu` Vulkan | [[Exercices/EX12 - Entrainement Complet MLP AdamW\|EX12 - Training MLP AdamW]] |

### 🔴 Série 4 — Les 4 Angles Morts Spécifiques au GPU (`EX13` → `EX16`) — *Complète (4/4 validés ✅)*

| ID | Angle mort couvert | Ce qui départage vraiment Python et Rust | Fiche |
|---|---|---|---|
| **EX13** | *Kernel Launch Overhead* (`10 000` micro-kernels) | `Rust CUDA` `2,08 µs` vs `Rust wgpu` `2,51 µs` vs `PyTorch` `2,60 µs` vs `Triton` `7,37 µs` | [[Exercices/EX13 - AM Kernel Launch Overhead\|EX13 - Launch Overhead]] |
| **EX14** | PCIe Gen4, *Pinned Memory* & *4 Streams* | Recouvrement `4,7×` (`20,4 GB/s` `Triton`/`CUDA`) vs `wgpu` staging (`4,35 GB/s`) | [[Exercices/EX14 - AM PCIe Pinned Memory & Streams\|EX14 - PCIe & Streams]] |
| **EX15** | Pression VRAM (`6 GiB`), Fragmentation & `P99` | `CUDACachingAllocator` + Triton (`P99 = 1,20 ms`) vs `cuMemAllocAsync` (`2,72 ms`) vs `PyTorch eager` (`15,36 ms`) | [[Exercices/EX15 - AM Pression VRAM & Latence P99\|EX15 - VRAM & P99]] |
| **EX16** | Portabilité Multi-GPU (`RTX A1000` vs `Intel UHD`) | Même binaire `Rust + wgpu` : `123,85 GB/s` sur RTX A1000 + `10,55 ms` sur Intel UHD (validé) | [[Exercices/EX16 - AM Portabilite Multi-GPU\|EX16 - Multi-GPU wgpu]] |

---

## ⚙️ Piles logicielles & Matériel de référence

| Colonne | Pile logicielle | Backend matériel | Statut |
|---|---|---|---|
| **Baseline CPU** | Rust (`rustc 1.99.1`, `-O3 LTO`, multi-thread 20 threads) | `Intel Core i7-13700H` | ✅ Opérationnelle |
| **Python / PyTorch** | CPython `3.14.11` · `PyTorch 2.16.0+cu132` (CUDA 13 + `cuBLAS`) | `NVIDIA RTX A1000 6GB` (`sm_86`) | ✅ Opérationnelle |
| **Python / Triton** | CPython `3.14.11` · `Triton 3.9.0` (kernels personnalisés) | `NVIDIA RTX A1000 6GB` (`sm_86`) | ✅ Opérationnelle |
| **Rust / CUDA** | `cudarc 0.19.10` (Driver API `13.5` + `NVRTC` + `cuBLAS` + `f16`) | `NVIDIA RTX 3070` + `RTX A1000` (`sm_86`) | ✅ Opérationnelle |
| **`Rattle-CUDA`** | `Rattle proved-o3` (`axioms = ["rcuda_sys"]`, Driver API + `cuBLAS` + `.ptx` AOT) | `NVIDIA RTX 3070` + `RTX A1000` (`sm_86`) | ✅ Opérationnelle (`16/16 × 2`) |
| **Rust / `wgpu`** | `wgpu 31.0.1` (Vulkan `1.4` Compute + shaders `WGSL`) | `NVIDIA RTX 3070` + `RTX A1000` + `Intel UHD` | ✅ Opérationnelle |

---

## 🚀 Relancer les benchmarks GPU

```bash
python3 "Projets/02 - Benchmark GPU Python Rust/Scripts/run_gpu_benchmarks.py" --runs 5 --warmup 2
```
