---
type: analyse-projet
projet: LAB-02
titre: Cartographie des Domaines GPU, 8 Cas Limites & Protocole LAB-02
date_creation: 2026-12-24
date_maj: 2026-12-24
tags:
  - cat/analyse
  - lab
  - gpu
  - cartographie
  - methodologie
  - benchmark
  - cuda
  - triton
  - wgpu
---

# 🗺️ LAB-02 — Cartographie des Domaines GPU, Cas Limites & Protocole

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-02]] | [[00 - Dashboard Lab|Dashboard Général du Lab]]

---

## 1. Architecture matérielle cible (`LABHDS001`, Fedora 44)

| Composant | Spécification mesurée | Implications pour le benchmark |
|---|---|---|
| **GPU discret principal** | **`NVIDIA RTX A1000 6GB Laptop GPU`** (`GA107GLM`, Ampere **`sm_86`**) | **6 GiB VRAM** GDDR6 (`5 501 MHz`), Tensor Cores 3ᵉ gén. (`FP16`/`BF16`/`TF32`/`INT8`/`INT4`), **`FP64` bridé 1:64**, **TGP `35 W`** |
| **Driver & APIs** | NVIDIA `620.85.02` · **CUDA Driver `13.5`** · **Vulkan `1.4.357`** · OpenCL | Exécution CUDA directe via `libcuda.so.1` + NVRTC/cuBLAS user-space ; Vulkan natif sans CUDA |
| **GPU intégré secondaire** | **`Intel Raptor Lake-P UHD Graphics`** (Vulkan `1.4.363`, Mesa `26.3.2`) | Permet le test multi-GPU **mémoire unifiée iGPU vs PCIe Gen4 discret** en `Rust + wgpu` |
| **CPU hôte (Baseline)** | **`13th Gen Intel Core i7-13700H`** (14 cœurs / 20 threads, AVX2/FMA, 30 GiB RAM) | Baseline multi-thread `Rust CPU` pour mesurer le **seuil de rentabilité CPU vs GPU** |

---

## 2. Les 5 colonnes comparées

```mermaid
flowchart LR
    LAB2["LAB-02 : Calcul GPU (Python vs Rust)"]
    LAB2 --> CPU["Baseline : Rust CPU (-O3 LTO, multi-thread)"]
    LAB2 --> PY1["Python / PyTorch 2.16 (CUDA 13, cuBLAS, eager/compile)"]
    LAB2 --> PY2["Python / Triton 3.9 (kernels sur mesure fusionnés)"]
    LAB2 --> RS1["Rust / CUDA (cudarc + NVRTC/PTX + cuBLAS)"]
    LAB2 --> RS2["Rust / wgpu (Vulkan 1.4 Compute + WGSL portable)"]
```

- **Pourquoi Rattle est exclu** : `anthropics/rattle` ne cible que le CPU Linux x86-64 (pas de backend PTX/SPIR-V ni FFI CUDA prouvée).
- **Équité des comparaisons** :
  - **Même algorithme & mêmes données d'entrée** (formules déterministes / PRNG identiques sur les 5 piles).
  - **En `FP32` strict** : `TF32` désactivé dans `PyTorch` et `cuBLAS` sur les mesures `FP32` (et mesuré séparément en `EXTRA` pour les Tensor Cores `FP16`/`TF32`).
  - **Pas de `--use_fast_math` / `ftz`** par défaut sur les mesures de conformité numérique.

---

## 3. Protocole de mesure GPU (4 métriques temps + 3 métriques ressources)

Sur GPU, une seule durée en `ms` masque les vrais goulots (PCIe, lancement de kernel, compilation JIT). Chaque exercice émet donc :

1. **`kernel_ms` (temps GPU pur)** :
   - **PyTorch / Triton / Rust CUDA** : horodatage matériel **CUDA Events** (`cuEventElapsedTime` / `torch.cuda.Event`), excluant le transfert PCIe et le temps d'orchestration CPU avant soumission.
   - **Rust `wgpu`** : **Vulkan Timestamp Queries** (`QuerySet::Timestamp`) quand supporté par l'adaptateur, avec repli chronomètre synchronisé `device.poll(Wait)` autour du submit.
   - **Rust CPU** : `std::time::Instant` autour du calcul multi-thread.
2. **`e2e_ms` (End-to-End)** : transfert Host → Device + exécution GPU + synchronisation + lecture Device → Host (indispensable pour évaluer le vrai gain face au CPU !).
3. **`wall_ms` & `startup/compile_ms`** : coût total processus (incluant import `torch`/`triton`, compilation NVRTC / Triton / SPIR-V à froid vs cache chaud).
4. **Ressources & Télémétrie (`35 W` TGP)** :
   - `vram_mb` (VRAM allouée pic), `max_rss_mb` (RAM hôte via `/usr/bin/time`),
   - **Débit Roofline** (`GB/s` pour *memory-bound*, `TFLOP/s` pour *compute-bound*),
   - **Télémétrie NVML / `nvidia-smi`** par exercice : température GPU (°C), fréquence SM (MHz) et puissance moyenne (`W`) pour détecter toute bride thermique `35 W` et calculer l'efficacité énergétique.
5. **Validation rigoureuse (gestion du non-déterminisme flottant parallèle)** :
   - **Exercices entiers (`EX03`, `EX04`, etc.)** : **checksum bit-à-bit exact** (`FNV-1a 64 bits` sur la sortie complète) — zéro tolérance.
   - **Exercices flottants (`EX01`, `EX02`, etc.)** : empreinte numérique multi-points (somme pondérée + points de bord / *tail* + norme L2) validée par **erreur relative maximale stricte** (`<= 1e-4` en `FP32`) contre la référence `Rust CPU`.

---

## 4. Cartographie complète (4 Séries · 16 Exercices · 8 Cas Limites)

### Série 1 — Fondamentaux GPU & Modèle Roofline (`EX01` → `EX04`)
- **EX01 (`ex01_bandwidth_fusion`)** : Chaîne 5 ops (`Triad + SiLU + quadratique`) sur **`N = 16 777 217` (`2²⁴ + 1`)** flottants `f32` (`268,4 Mo` trafic utile). Teste la bande passante VRAM (`GB/s`), la fusion de kernels (1 passe vs multi-passes `PyTorch eager`) et le *tail effect* impair.
- **EX02 (`ex02_gemm_dense`)** : GEMM `C = A @ B` de taille **`2049 × 2049`** (`2048 + 1`, `17,21 GFLOPs`). Mesure `FP32` pur (`TFLOP/s`) + sonde `EXTRA` **Tensor Cores `FP16`** (`cuBLAS` vs tuilage *shared memory* `Triton`/`CUDA`/`WGSL`).
- **EX03 (`ex03_reduce_scan`)** : Prefix-Sum exclusif multi-blocs (Scan de Blelloch en 3 passes) sur **`N = 16 777 213` (`2²⁴ - 3`)** entiers `u32`. Validation **bit-à-bit exacte**.
- **EX04 (`ex04_histogram_atomics`)** : Histogramme 256 bins sur `32 MiB` uniforme + `32 MiB` **torture *hotspot* (`90 %` sur 4 bins)**. Éprouve la privatisation *shared memory* face à la contention `atomicAdd`. Validation **bit-à-bit exacte**.

### Série 2 — Calcul Scientifique, Physique & Irrégulier (`EX05` → `EX08`)
- **EX05** : N-Corps 3D massif (`32 768` corps, tuilage *shared memory*, singularités $10^{-7}$).
- **EX06** : Pochoir 2D/3D (*Stencil* FDTD / diffusion chaleur + *halo cells* + comparaison accès contigu vs *strided* et *bank conflicts*).
- **EX07** : Algèbre creuse `SpMV`/`SpMM` CSR sur graphe *power-law* (déséquilibre de charge extrême).
- **EX08** : Mandelbrot profond `4096²` (divergence de warps extrême) + torture numérique `FP64` (ratio 1:64 Ampere), `FP16` overflow/underflow, `NaN`/`±Inf`/`-0.0`.

### Série 3 — Deep Learning, Inférence LLM & Quantification (`EX09` → `EX12`)
- **EX09** : Attention fusionnée *FlashAttention* en SRAM (évite l'OOM 6 GiB).
- **EX10** : Bloc LLM fusionné `RMSNorm + RoPE + SwiGLU + Softmax causal` (`FP16`/`BF16`).
- **EX11** : GEMV quantifié `INT4` (`Q4_0`, batch = 1) — décompression registres + plafond bande passante VRAM.
- **EX12** : Boucle d'entraînement complète Forward + Backward + AdamW (*register spilling* & *occupancy*).

### Série 4 — Les 4 Angles Morts Spécifiques au GPU (`EX13` → `EX16`)
- **EX13** : *Kernel Launch Overhead* (`10 000` micro-kernels) — le vrai duel de latence hôte Python vs Rust (+ CUDA Graphs / `wgpu` command buffers).
- **EX14** : PCIe Gen4, *Pinned Memory*, *Streams* asynchrones (recouvrement calcul/copie) & courbe de bascule CPU vs GPU.
- **EX15** : Pression VRAM (`~5,2 GiB` / `6 GiB`), fragmentation allocateur & latence tail `P99`.
- **EX16** : Portabilité multi-GPU (`Rust + wgpu` sur **RTX A1000** vs **Intel UHD iGPU**) et comparaison mémoire unifiée vs PCIe discret.
