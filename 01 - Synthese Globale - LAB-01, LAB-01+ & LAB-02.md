---
type: analyse
titre: Synthèse Globale Transversale — LAB-01, LAB-01+, LAB-02 & LAB-03 (CPU · OS · GPU · Moteurs)
date_creation: 2026-12-24
date_maj: 2026-12-28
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
  - python
  - python-plus
  - rust
  - rattle
  - pytorch
  - triton
  - cuda
  - wgpu
---

# 🌐 Synthèse Globale du Lab — `LAB-01`, `LAB-01+`, `LAB-02` & `LAB-03` (CPU · OS · GPU · Moteurs)

← Retour au [[00 - Dashboard Lab|Dashboard Général du Lab]] | [[Projets/01 - Benchmark Python Rust Rattle/05 - Synthese Globale LAB-01|Synthèse LAB-01]] | [[Projets/01 - Benchmark Python Rust Rattle/06 - Analyse Python+ (NumPy SciPy Numba) - Campagne i7-13700H|Analyse LAB-01+]] | [[Projets/02 - Benchmark GPU Python Rust/03 - Synthese Globale LAB-02|Synthèse LAB-02]] | [[Projets/03 - Benchmark Systemes Moteurs & Architectures Completes/03 - Synthese Globale LAB-03|Synthèse LAB-03]]

> [!abstract] Verdict exécutif transversal (`3 900+` exécutions sur `2` machines, `60` exercices uniques, `8` familles de piles, **`8 / 8` campagnes `100 %` validées**)
> Au terme des **quatre campagnes complètes exécutées intégralement sur les deux machines (`8 / 8` fiches machines `100 %` terminées)** couvrant le spectre entier du génie logiciel moderne — calcul **CPU & preuve formelle (`LAB-01` & `LAB-01+`, 28 exercices)**, **kernels GPU hétérogènes (`LAB-02`, 16 exercices)** et **systèmes, moteurs & architectures complètes (`LAB-03`, 16 exercices : Compilation DL, OS/IO Linux, Inférence LLM, Rendu 3D & Physique)** — cinq vérités empiriques redessinent la carte des langages :
> 1. **En micro-calcul numérique isolé, Python compilé (`Python+` / `Triton` / `PyTorch`) rivalise avec les langages natifs** : sur CPU, `Python+` remporte `10` (`i5`) à `16` (`i7`, `8/11` ML) exercices sur `28` en 4 colonnes ; sur GPU isolé (`LAB-02`), `Triton` n'est qu'à `+9,5 %` de `Rust/CUDA` (et remporte même `EX01` et `EX09` `303,6 tok/s` sur `RTX A1000` en `LAB-03`), tandis que **`torch.compile` remporte l'entraînement statique `EX04`** sur les deux GPU (`108,5` / `427,1 ms/step`).
> 2. **Dès qu'on assemble un moteur ou système complet (`LAB-03`), l'écosystème natif (`Rust` + `Rattle`) prend une avance écrasante (`14 / 16` sur `RTX 3070`, `13 / 16` sur `RTX A1000`)** : **`Rust / CUDA` (`6–8/16`)**, **`Rust CPU/OS` (`3–4/16`)**, **`Rust / wgpu` (`2/16`)** et **`Rattle proved-o3` (`1/16`)** dominent le réseau C10K (`418k–607k RPS`), le stockage `io_uring` (`87,8k–150,8k IOPS` `QD=64`, **`297,2k IOPS`** `QD=256` NVMe natif), la sérialisation zéro-copie (`7 735`–**`11 850 Mo/s`** Rattle), l'inférence LLM (`PagedAttention 1 021–2 089 tok/s`, `Q4_0+Spec 550–1 174 tok/s`, **`16,98 tok/J` à `32,4 W`**) et le rendu 3D / physique (`1 892–2 820 FPS`, `0,398–0,952 ms/step`, `98,3–250,3 MPart·steps/s`).
> 3. **La « taxe système » (démarrage, RAM hôte, micro-latence `P99`) reste une frontière infranchissable** : **`Rattle`** (`0,84–1,79 ms` boot, **`2,43–2,45 Mo`** RAM, **`0,19 KiB/conn`** C10K) et **`Rust`** (`1–2 ms` CPU, `267–340 ms` GPU, `178–394 Mo` RSS GPU) consomment **`38×` à `61×` moins de RAM en CPU** et **`3×` à `6×` moins de RAM hôte en GPU** que `Python+`/`Triton`/`PyTorch` (`147 Mo`–`1,33 Go`).
> 4. **`Rust / wgpu` (Vulkan/WGSL) s'impose comme le grand révélé multi-constructeurs** : validé sur `RTX A1000`, `Intel UHD` (`16/16` `LAB-02` + `4/4` `LAB-03` Piste D) et `RTX 3070`, il bat `CUDA` nu sur le pipeline graphique *GPU-Driven* (`2 820` / `1 892 FPS`, **`20,6 µs` CPU** sous Linux natif) et le fluide `SPH` `262k` (`250,3` / `98,3 MPart·steps/s`) — et **l'iGPU `Intel UHD` en `Rust / wgpu` surclasse même `Python / Triton` tournant sur la `RTX A1000` dédiée sur `3/4` exercices de la Piste D (`EX13`, `EX15`, `EX16`)** !
> 5. **Aucun langage n'est universellement optimal — chaque pile a un profil asymétrique mesurable** (cartographié dans le graphe complet de la section 2 ci-dessous).

---

## 1. Panorama consolidé des quatre campagnes (`100 %` terminées)

> [!warning] Rigueur méthodologique — Séparation stricte des deux machines (1 fiche dédiée par lab et par machine)
> Les chiffres absolus ne sont jamais mélangés d'une machine à l'autre ; chaque projet dispose désormais de **deux fiches de synthèse machine** et de fichiers JSON séparés :
> - **Machine 1 — `i5-10600KF + RTX 3070 + 32 Go DDR4`** (`6C/12T @ 4,10 GHz`, PCIe Gen3, `RTX 3070 8 Go`, WSL2 `Ubuntu-26.04` + Windows 11 Vulkan `wgpu`) : **4 / 4 labs exécutés et validés (`LAB-01`, `LAB-01+` 4 col., `LAB-02`, `LAB-03`)**.
> - **Machine 2 — `i7-13700H + RTX A1000 + 32 Go DDR5`** (`14C/20T`, PCIe Gen4, `RTX A1000 6 Go 35 W` + `Intel UHD`, Fedora 44 Linux natif + NVMe direct + Vulkan Linux natif) : **4 / 4 labs exécutés et validés (`LAB-01` avec Rattle `proved-o3`, `LAB-01+` 4 col., `LAB-02` Dual-GPU, `LAB-03` 16/16 + Dual-GPU `Intel UHD`)**.

| Lab | 🖥️ Fiche `i5-10600KF + RTX 3070 + 32 Go DDR4` | 💻 Fiche `i7-13700H + RTX A1000 + 32 Go DDR5` |
|---|---|---|
| **LAB-01** | 🟢 [[Projets/01 - Benchmark Python Rust Rattle/Synthese - LAB-01 - i5-10600KF + RTX 3070 + 32 Go DDR4\|Synthese - LAB-01 (i5 + RTX 3070)]] (`Rattle 16–12 Rust`, `2,45 Mo`) | 🟢 [[Projets/01 - Benchmark Python Rust Rattle/Synthese - LAB-01 - i7-13700H + RTX A1000 + 32 Go DDR5\|Synthese - LAB-01 (i7 + RTX A1000)]] (`Rattle 14–14 Rust`, `2,43 Mo`, `28/28 proved-o3`) |
| **LAB-01+** | 🟢 [[Projets/01 - Benchmark Python Rust Rattle/Synthese - LAB-01+ - i5-10600KF + RTX 3070 + 32 Go DDR4\|Synthese - LAB-01+ (i5 + RTX 3070)]] (`4` col. : `Rt 12 / Py+ 10 / Rs 6`) | 🟢 [[Projets/01 - Benchmark Python Rust Rattle/Synthese - LAB-01+ - i7-13700H + RTX A1000 + 32 Go DDR5\|Synthese - LAB-01+ (i7 + RTX A1000)]] (`4` col. : `Py+ 16 / Rt 7 / Rs 5`, `112/112` ✅) |
| **LAB-02** | 🟢 [[Projets/02 - Benchmark GPU Python Rust/Synthese - LAB-02 - i5-10600KF + RTX 3070 + 32 Go DDR4\|Synthese - LAB-02 (i5 + RTX 3070)]] (`CUDA 7 / wgpu 5 / Tr 2 / PT 2`, `418 GB/s`) | 🟢 [[Projets/02 - Benchmark GPU Python Rust/Synthese - LAB-02 - i7-13700H + RTX A1000 + 32 Go DDR5\|Synthese - LAB-02 (i7 + RTX A1000)]] (`CUDA 8 / Tr 5 / wgpu 2 / PT 1`, Dual-GPU) |
| **LAB-03** | 🟢 [[Projets/03 - Benchmark Systemes Moteurs & Architectures Completes/Synthese - LAB-03 - i5-10600KF + RTX 3070 + 32 Go DDR4\|Synthese - LAB-03 (i5 + RTX 3070)]] (`Rust 13 / Tr 1 / PT 1 / Rt 1`) | 🟢 [[Projets/03 - Benchmark Systemes Moteurs & Architectures Completes/Synthese - LAB-03 - i7-13700H + RTX A1000 + 32 Go DDR5\|Synthese - LAB-03 (i7 + RTX A1000)]] (`Rust 12 / Tr 2 / PT 1 / Rt 1` + `Intel UHD 4/4`) |

| Critère | **LAB-01** *(CPU & Preuve)* | **LAB-01+** *(4 col. `Python+`)* | **LAB-02** *(GPU Kernels)* | **LAB-03** *(Systèmes & Moteurs)* | **TOTAL LAB** |
|---|---|---|---|---|---|
| **Périmètre** | 28 exos (`EX01`–`EX28`) | Mêmes 28 exos (`4` colonnes) | 16 exos (`EX01`–`EX16`) | 16 exos (`4` pistes : DL, OS, LLM, 3D/Phys) | **60 exercices × 2 machines** |
| **Plateformes** | `i5` WSL2 + `i7` Fedora 44 | `i5` WSL2 + `i7` Fedora 44 | `RTX 3070` + `RTX A1000` + `Intel UHD` | `RTX 3070` (WSL2/Win) + `RTX A1000`/`UHD` (Fedora 44) | **2 CPU · 3 GPU · 2 OS** |
| **Piles comparées** | `Py` · `Rust` · **`Rattle`** | `Py` · **`Python+`** · `Rust` · **`Rattle`** | `Rust CPU` · `PyTorch` · `Triton` · `CUDA` · `wgpu` | `Rust (CPU/OS/CUDA/wgpu)` · `Rattle` · `PyTorch/compile` · `Triton` · `Python` | **8 familles de piles** |
| **Exécutions mesurées** | `504` runs *(+ intégré `LAB-01+`)* | `1 344` runs (`672` × `2` machines) | `1 040` runs (`560` + `480`) | `~1 060` runs (`104` + `108` configs) | **`3 900+` runs** |
| **Validations** | **`168 / 168`** (`100 %`) | **`224 / 224`** (`100 %`) | **`160 / 160`** (+ `16/16` UHD) | **`32 / 32`** exos (`212/212` configs) | **`100 %` validés** |
| **Vainqueur calcul / perf.** | `i5`: **Rattle `16–12` Rust** · `i7`: **`14–14`** | `i5`: **Rt `12`/Py+ `10`/Rs `6`** · `i7`: **Py+ `16`/Rt `7`/Rs `5`** | `3070`: **CUDA `7`/wgpu `5`** · `A1000`: **CUDA `8`/Tr `5`** | `3070`: **Rust `13`** · `A1000`: **Rust `12`/Tr `2`/PT `1`/Rt `1`** | — |
| **Démarrage / Wall méd.** | Rt `0,84–1,79 ms` · Rs `1,09–1,99 ms` | Rt `1,74–1,79` · **`Py+` `311–781 ms`** | wgpu `267` · CUDA `340` · Py `1 553–1 679 ms` | Rust `0,6–1,5 s` vs Py/Inductor `5,4–22 s` cold | — |
| **RAM hôte (`Max RSS`)** | Rt **`2,43–2,45 Mo`** · Rs `3,89–4,15 Mo` | Rt `2,43` · Rs `3,89` · **`Py+` `147–149 Mo`** | CUDA `313–394` · wgpu `305–402` · Py `1,0–1,14 Go` | Rattle `1,7–58 Mo` · Rust `4–494 Mo` · Py `904–3 044 Mo` | — |
| **Statut** | 🟢 **Terminé (`2/2` machines)** | 🟢 **Terminé (`2/2` machines)** | 🟢 **Terminé (`2/2` machines)** | 🟢 **Terminé (`2/2` machines)** | 🟢 **8 / 8 Terminés** |

---

## 2. Graphe de répartition des Points Forts & Points Faibles par Langage / Pile

> [!tip] Méthodologie de notation empirique (`0 → 100` sur `8` axes orthogonaux)
> Chaque pile est notée de `0` (non applicable / disqualifié) à `100` (référence absolue mesurée dans le Lab) sur **`8` axes couvrant l'intégralité des `60` exercices** : **Calcul CPU** (`LAB-01/01+`), **Systèmes/OS/IO** (`LAB-01 S5` + `LAB-03 B`), **GPU Compute & DL** (`LAB-02` + `LAB-03 A`), **Inférence LLM** (`LAB-02 S3` + `LAB-03 C`), **3D & Physique** (`LAB-03 D`), **Sobriété RAM/Boot**, **Latence `P99` & Stabilité**, et **Portabilité & Productivité**.

### 2.1 Cartographie visuelle complète — 8 Radars individuels + Matrice Forces/Faiblesses

![Répartition empirique des forces et faiblesses par langage](Assets/profil_forces_faiblesses_langages.png)

### 2.2 Comparaison directe (Mermaid natif) — Indice de Polyvalence moyen vs Nombre d'axes dominants

```mermaid
xychart-beta
    title "Score moyen transversal sur 8 axes (0-100, LAB-01 a LAB-03)"
    x-axis ["Rust CUDA", "Rust wgpu", "Rust CPU", "Rattle", "Triton", "Python+", "PyTorch", "Python pur"]
    y-axis "Score moyen (/100)" 0 --> 100
    bar [86.0, 83.1, 67.4, 55.4, 52.6, 47.5, 46.4, 29.4]
```

```mermaid
xychart-beta
    title "Empreinte RAM hote typique Max RSS (Mo - plus bas = plus sobre)"
    x-axis ["Rattle", "Rust CPU", "Python pur", "Python+", "Rust CUDA", "Rust wgpu", "Triton", "PyTorch"]
    y-axis "Max RSS (Mo)" 0 --> 1400
    bar [2.45, 4.15, 16.39, 148.8, 313, 305, 1193, 1280]
```

### 2.3 Fiche analytique Forces / Faiblesses de chaque langage & pile (preuves chiffrées)

| Langage / Pile | Moy. `/100` | Répartition (`Forts ≥65` / `Moy.` / `Faibles <35`) | 🟢 Points forts majeurs (preuves mesurées) | 🔴 Points faibles majeurs (preuves mesurées) |
|---|---:|---|---|---|
| **Rust / CUDA** (`cudarc · NVRTC · cuGraph`) | **`86,0`** | **`7` forts** · `1` moy. · `0` faible | **#1 GPU & LLM** (`8/16` `LAB-02`, `8/16` `LAB-03`, **`4/4` Piste C** : `496`/`2 089`/`1 174`/`290 tok/s`) · `EX13` `524 MRays/s` · `EX15` `P99 0,428 ms` · `0` recompilation (`EX03`) · RAM `178–394 Mo`. | **Verrouillage 100 % NVIDIA** · code NVRTC/PTX verbeux · pas d'Autograd natif (`EX04` battu par `torch.compile`). |
| **Rust / `wgpu`** (`Vulkan / WGSL`) | **`83,1`** | **`7` forts** · `1` moy. · `0` faible | **Pile la plus équilibrée** · **#1 3D & Fluide** (`EX14` **`2 820 FPS`**, `EX16` **`250 MPart·steps/s`**) · **seule pile validée Multi-GPU** (`RTX A1000` + `Intel UHD` + `RTX 3070`) · démarrage GPU record (`267 ms`). | **Pas de Tensor Cores `FP16`** ni `f64` WGSL · staging PCIe **`4,6×` plus lent** (`EX14` `LAB-02`) · moindre écosystème LLM. |
| **Rust CPU / OS** (`-O3 LTO · io_uring · tokio`) | **`67,4`** | **`5` forts** · `1` moy. · `2` faibles | **#1 Systèmes/OS** (**`3/4` Piste B** : `87,8k IOPS` `io_uring`, `418k RPS` `tokio`, `1 020 Mo/s` `monoio`, `12,4 GB/s` `sendfile`, `4,8 GB/s` `rkyv`) · bat GPU en `FP64` & `5/16` E2E · bat `Triton` en `P99` `EX15` · `4,1 Mo` RAM. | **Sans GPU** (`1×` baseline `LAB-02`, `7 MRays/s` `EX13`, `16 FPS` `EX14`) · binaire portable SSE2 par défaut (`target-cpu=native` requis). |
| **Rattle** (`proved-o3` AnTT) | **`55,4`** | **`4` forts** · `1` moy. · `3` faibles | **#1 CPU & Sobriété** (`16–12` Rust `LAB-01`, `12` victoires 4-col, `GM 62,95×`) · **#1 `EX06` `7 735 Mo/s`** · **`0,38 Mo`** sans `glibc`, **`0,19 KiB/conn`** C10K, `0,84 ms` boot · **preuve formelle AnTT** sans `unsafe` (`EX23` `2,46×` Rust). | **Strictement CPU Linux x86-64** (disqualifié `LAB-02` & GPU `LAB-03`) · `AnTT` bloque `O_DIRECT`/`io_uring` (`EX05`) · build certifié `25,7 s` · `dyn` `-25 %`. |
| **Python / Triton** (`3.8–3.9`) | **`52,6`** | **`3` forts** · `2` moy. · `3` faibles | **Meilleur DSL GPU productif** (`5/16` `LAB-02` dont `SpMV` > `cuSPARSE`, `20,4 GB/s` streams, `P99 1,20 ms` ; **#1 `EX01` Fusion `FP32`**) · `1 372 tok/s` `PagedAttention` · `1 375 FPS` `EX14`. | **Taxe hôte Python massive** (`1,08–1,32 Go` RSS, `1,68 s` wall, `7,37 µs/launch`, ordonnanceur `41×` lent `EX10`) · pas de pile en registres (`EX13` `13,3×` lent) · `P99` dégradée en physique (`36–69 ms`). |
| **`Python+`** (`NumPy · SciPy · Numba · msgspec`) | **`47,5`** | **`2` forts** · `3` moy. · `3` faibles | **Roi productif du calcul CPU** (`18–10` Rust sur `i7`, `9–2` en ML, `844×` OpenBLAS, AVX2 auto) · `msgspec` `1,28M msgs/s` · `HF tokenizers` (Rust) `45×` plus rapide en BPE. | **Démarrage `319–781 ms` (`171–400×` Rust)** · **RAM `148 Mo` (`38×`)** · plafonne en OS/Réseau (`7–10×` lent `io_uring`, `8×` lent `Granian`, `25×` lent `async`, `Mutex` bloqué). |
| **PyTorch + `torch.compile`** | **`46,4`** | **`2` forts** · `3` moy. · `3` faibles | **#1 Productivité DL & Training** (`EX09` `LAB-02` **`15,7 TFLOP/s`**, **#1 `EX04` `LAB-03` `108,5 ms/step`** & `-56 %` VRAM ckpt, **#1 `TTFT` `EX09` `15,9 ms`**) · `Autograd` & écosystème sans rival. | **Catastrophique hors DL statique** : tempête recompilations `EX03` (`P99 2,9 s`), piège `Q4_0` (`22 tok/s`), `41 %` hors-GPU `EX12`, effondrement 3D/Physique (**`231×` à `1 375×` plus lent**) · `1,14–1,33 Go` RAM. |
| **Python pur** (`CPython 3.14 stdlib`) | **`29,4`** | **`2` forts** · `0` moy. · `6` faibles | **Zéro dépendance**, prototypage instantané, `int` multiprécision C (`EX07` `LAB-01`), RAM modérée (`16 Mo`) vs `Python+`/`PyTorch`. | **`55–63×` plus lent** en calcul CPU (`844×` MatMul), GIL (`418×` `EX21`), `try/except` (`102×` `EX27`), `BPE` (`45×`), inadapté aux moteurs temps réel & GPU. |

---

## 3. Les 7 lois transversales démontrées empiriquement (`LAB-01` → `LAB-03`)

1. **Loi 1 — Calcul isolé vs Délégation au silicium (`LAB-01+` & `LAB-02`)** : en boucle numérique pure déléguée à OpenBLAS/Numba/Triton/SDPA, Python fait jeu égal ou bat Rust (`Python+` `18–10` sur `i7`, `Triton` à `+9,5 %` de CUDA). Mais la moindre fuite vers l'interpréteur (`PyTorch eager`, `threading.Lock`, `async def`, boucles `while` BVH) coûte **`25×` à `1 375×`**.
2. **Loi 2 — La « taxe système » est une constante structurelle** : sur CPU comme sur GPU, les binaires natifs (`Rattle` / `Rust`) démarrent **`5×` à `400×` plus vite** et consomment **`3×` à `60×` moins de RAM hôte** que les piles Python compilées (`Python+`, `Triton`, `PyTorch`).
3. **Loi 3 — La mémoire, la fusion et le réordonnancement dominent l'ALU** :
   - CPU : Mimalloc (`+51 %` sur `EX25`), zéro-copie (`EX06` `7,7 GB/s`).
   - GPU : fusion SRAM (`6,7×` `EX10` `LAB-02`), décompression `Q4_0` en registres (`64,8×` `LAB-02`, `-66 %` VRAM & `748 tok/s` `LAB-03 EX11`), **tri Morton Z-order SoA (`4,11×` sur `EX16` pour seulement `0,20 ms` de tri !)**, *Pinned DMA + streams* (`4,7×` sur `EX14` `LAB-02`).
4. **Loi 4 — La preuve formelle sans taxe de vitesse est réelle (`Rattle AnTT`)… avec un périmètre assumé** : `28/28` binaires prouvés `LAB-01` battant Rust `16–12` + `4/4` Piste B (`7 735 Mo/s` `EX06`, `0,19 KiB/conn` `EX07`), mais strictement cantonné au CPU Linux x86-64 et limité aux syscalls formalisés dans `Signatures.antt`.
5. **Loi 5 — Les cas limites & angles morts retournent systématiquement les benchmarks naïfs** : *Hotspots* atomiques (`25,5×`), graphes *Power-Law*, `FP64` `1:64` où le CPU bat la RTX A1000, tempêtes de recompilation `torch.compile` (`P99 2,9 s`), OOM contigu vs *PagedAttention* (`47,8 %` → `99,2 %` VRAM utile), *sampling* CPU qui mange `41 %` d'un LLM (`EX12`), *draw calls* CPU (`30,4×` plus lents que *GPU-Driven Indirect* `EX14`).
6. **Loi 6 — Portabilité vs spécialisation matérielle** : `cargo --release` SSE2 vs `-C target-cpu=native` AVX2 en CPU (`+15–31 %`) ; `Rust / wgpu` (portable multi-GPU + rasteriseur matériel `2 820 FPS` + CommandBuffer unique `250 MPart/s`) vs `Rust / CUDA` (Tensor Cores + `cuGraph` `985 ns/node`, mais verrouillé NVIDIA).
7. **Loi 7 (`LAB-03`) — Dans un moteur complet, l'architecture bout-en-bout pèse plus lourd que le meilleur micro-kernel** :
   - Un kernel rapide piloté par un ordonnanceur lent perd la course (`EX10` ordonnanceur Python `53 µs` vs Rust `1,3 µs` ; `EX12` BPE + sampling CPU `41 %` hors-GPU ; `EX15` `Rust CPU` bat `Triton` en `P99` sur `960` sous-pas).
   - Inversement, éliminer les barrières CPU↔GPU (`CUDA Graphs` `EX02/09/11/15`, `draw_indexed_indirect` `EX14`, `Sampling GPU 4 B` `EX12`, `CommandBuffer` unique Vulkan `EX16`) débloque des facteurs **`3×` à `77×`** sans changer une ligne de mathématiques !

---

## 4. Matrice de décision unifiée — Quel langage / quelle pile choisir ?

| Domaine & Contrainte prioritaire | Choix n° 1 | Choix n° 2 | À proscrire |
|---|---|---|---|
| **Système critique CPU Linux x86-64** (preuve formelle, `0 unsafe`, RAM `< 3 Mo`, sérialisation ultra-rapide) | **Rattle (`proved-o3`)** | **Rust (`-O3 LTO` + Mimalloc)** | Python / `Python+` |
| **Serveur C10K, stockage `io_uring`, broker `sendfile`, CLI, microservice `async`** | **Rust CPU/OS** (`tokio`/`monoio`/`io_uring`/`rkyv`) | **Rattle `proved-o3`** *(si Linux x86-64 & syscalls AnTT)* | `Python+` (`319–781 ms` boot, `149 Mo` RAM, `7–10×` lent I/O) |
| **Data Science, ML classique & calcul numérique CPU persistant** | **`Python+`** (`NumPy / SciPy / Numba`) | **Rust CPU** (`target-cpu=native`) | Python pur stdlib (`55–844×` lent) |
| **Recherche & Entraînement Deep Learning (`Transformer`, `SDPA`, `Autograd`, *checkpointing*)** | **`PyTorch` + `torch.compile`** | **`Python / Triton`** *(opérateurs custom)* | `torch.compile` sur formes très dynamiques (`EX03`) |
| **Moteur d'inférence LLM production** (`PagedAttention`, `INT4 Q4_0`, spéculatif, `BPE`, `Sampling GPU`) | **`Rust / CUDA`** (`cudarc` + `cuGraph`) | **`Triton` + `HF tokenizers` (Rust)** | `PyTorch eager` / `Q4_0` naïf / sampling CPU (`EX11/12`) |
| **Moteur 3D *GPU-Driven*, Path Tracing portable & Physique temps réel Multi-GPU** | **`Rust / wgpu`** *(Vulkan Indirect/Compute)* | **`Rust / CUDA` (`cuGraph`)** *(NVIDIA max perf)* | `PyTorch` (`231–1 375×` lent) · Draw calls CPU (`30×` lent) |
| **Calcul `FP64` sur GPU grand public ou traitement *one-shot* `< 100 Mo`** | **Rust CPU (multi-thread)** | **`Python+` (`Numba nogil`)** | GPU grand public (`FP64 1:64`, mur PCIe synchrone) |

---

## 5. Index complet des rapports & jeux de données du Lab

| Projet | Statut | Rapports de synthèse | Données brutes & Orchestrateurs |
|---|---|---|---|
| **LAB-01** *(28 exos CPU)* | 🟢 `100 %` (`2/2`) | [[Projets/01 - Benchmark Python Rust Rattle/00 - Dashboard Projet\|Dashboard]] · [[Projets/01 - Benchmark Python Rust Rattle/05 - Synthese Globale LAB-01\|Synthèse LAB-01]] · [[Projets/01 - Benchmark Python Rust Rattle/Synthese - LAB-01 - i5-10600KF + RTX 3070 + 32 Go DDR4\|i5]] · [[Projets/01 - Benchmark Python Rust Rattle/Synthese - LAB-01 - i7-13700H + RTX A1000 + 32 Go DDR5\|i7]] | `results_lab01plus_i5_10600kf_rtx_3070.json` & `results_lab01plus_i7_13700h_rtx_a1000.json` |
| **LAB-01+** *(28 exos 4 col. `Python+`)* | 🟢 `100 %` (`2/2`) | [[Projets/01 - Benchmark Python Rust Rattle/06 - Analyse Python+ (NumPy SciPy Numba) - Campagne i7-13700H\|Analyse Python+]] · [[Projets/01 - Benchmark Python Rust Rattle/Synthese - LAB-01+ - i5-10600KF + RTX 3070 + 32 Go DDR4\|i5]] · [[Projets/01 - Benchmark Python Rust Rattle/Synthese - LAB-01+ - i7-13700H + RTX A1000 + 32 Go DDR5\|i7]] | `results_lab01plus_i5_10600kf_rtx_3070.json` & `results_lab01plus_i7_13700h_rtx_a1000.json` |
| **LAB-02** *(16 exos GPU)* | 🟢 `100 %` (`2/2`) | [[Projets/02 - Benchmark GPU Python Rust/00 - Dashboard Projet\|Dashboard]] · [[Projets/02 - Benchmark GPU Python Rust/03 - Synthese Globale LAB-02\|Synthèse LAB-02]] · [[Projets/02 - Benchmark GPU Python Rust/Synthese - LAB-02 - i5-10600KF + RTX 3070 + 32 Go DDR4\|i5]] · [[Projets/02 - Benchmark GPU Python Rust/Synthese - LAB-02 - i7-13700H + RTX A1000 + 32 Go DDR5\|i7]] | `results_i5_10600kf_rtx_3070.json` & `results_i7_13700h_rtx_a1000.json` |
| **LAB-03** *(16 exos Systèmes & Moteurs)* | 🟢 `100 %` (`2/2`) | [[Projets/03 - Benchmark Systemes Moteurs & Architectures Completes/00 - Dashboard Projet\|Dashboard]] · [[Projets/03 - Benchmark Systemes Moteurs & Architectures Completes/03 - Synthese Globale LAB-03\|Synthèse LAB-03]] · [[Projets/03 - Benchmark Systemes Moteurs & Architectures Completes/Synthese - LAB-03 - i5-10600KF + RTX 3070 + 32 Go DDR4\|i5]] · [[Projets/03 - Benchmark Systemes Moteurs & Architectures Completes/Synthese - LAB-03 - i7-13700H + RTX A1000 + 32 Go DDR5\|i7]] | `results_i5_10600kf_rtx_3070.json` & `results_i7_13700h_rtx_a1000.json` |
| **Visualisation Forces / Faiblesses** | 🟢 | `Assets/profil_forces_faiblesses_langages.png` *(8 radars + matrice `8×8` + répartition)* | Généré depuis les 4 jeux JSON consolidés |
