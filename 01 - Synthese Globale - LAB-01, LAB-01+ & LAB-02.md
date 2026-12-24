---
type: analyse
titre: Synthèse Globale Transversale — LAB-01, LAB-01+ & LAB-02 (CPU & GPU)
date_creation: 2026-12-24
date_maj: 2026-12-24
tags:
  - cat/analyse
  - lab
  - synthese
  - benchmark
  - cpu
  - gpu
  - python
  - python-plus
  - rust
  - rattle
  - pytorch
  - triton
  - cuda
  - wgpu
---

# 🌐 Synthèse Globale — LAB-01, LAB-01+ & LAB-02 (CPU & GPU)

← Retour au [[00 - Dashboard Lab|Dashboard Général du Lab]] | [[Projets/01 - Benchmark Python Rust Rattle/05 - Synthese Globale LAB-01|Synthèse LAB-01]] | [[Projets/01 - Benchmark Python Rust Rattle/06 - Analyse Python+ (NumPy SciPy Numba) - Campagne i7-13700H|Analyse LAB-01+]] | [[Projets/02 - Benchmark GPU Python Rust/03 - Synthese Globale LAB-02|Synthèse LAB-02]]

> [!abstract] Verdict exécutif transversal (`1 568` exécutions, `44` exercices, `8` piles, `248/248` validations conformes)
> Au terme de trois campagnes reproductibles couvrant le spectre complet du calcul **CPU mono-thread / multi-thread / système (`LAB-01` & `LAB-01+`, 28 exercices)** et du calcul **GPU hétérogène (`LAB-02`, 16 exercices sur NVIDIA `RTX A1000` + portabilité `Intel UHD`)**, quatre enseignements majeurs se dégagent au-delà des idées reçues :
> 1. **En calcul numérique pur, Python a rattrapé (et parfois dépassé) Rust grâce à la délégation compilée** : sur CPU, **`Python+` (`NumPy / SciPy / Numba`) bat `Rust (-O3 LTO)` `18 – 10`** (dont **`9 – 2`** en ML, `+30 %` de moyenne géométrique) ; sur GPU, **`Python / Triton`** n'est qu'à **`+9,5 %`** de **`Rust / CUDA`** en temps kernel cumulé (`259,3` vs `236,7 ms`) et le bat sur 5 exercices, tandis que **`PyTorch SDPA`** atteint **`15,71 TFLOP/s` `FP16`** en une ligne.
> 2. **En coût système global (démarrage, RAM hôte, micro-latence, concurrence & déploiement), les langages compilés natifs dominent sans partage — sur CPU comme sur GPU** :
>    - Sur CPU : **`Rattle` (`0,84 ms` démarrage, `2,45 Mo` RAM)** et **`Rust` (`1,09–1,86 ms`, `3,9–4,2 Mo`)** écrasent **`Python+` (`318,7 ms` soit `171×` Rust, `147,2 Mo` soit `37,9×` Rust)** et conservent l'avantage sur les angles morts système (`EX21` Mutex, `EX22` `20k` coroutines `25×` plus vite, `EX25` fragmentation/`P99`).
>    - Sur GPU : **`Rust / CUDA`** (`8/16`, GM `8,11×`, `340 ms` wall, `313 Mo` RAM, `2,08 µs/launch`) et **`Rust / wgpu`** (`267 ms` wall, `305 Mo` RAM, seule pile portable NVIDIA + Intel) démarrent **`4,6×` à `6,3×` plus vite** et consomment **`3,3×` moins de RAM hôte** que **`PyTorch`** (`1 553 ms`, `1 116 Mo`) et **`Triton`** (`1 679 ms`, `1 012 Mo`).
> 3. **Le véritable goulot d'étranglement moderne n'est plus l'ALU, mais la mémoire, la fusion et les frontières d'abstraction** : en CPU (élimination de *bounds checks*, allocateur Mimalloc, cache L1/L2, GIL) comme en GPU (fusion SRAM vs explosions VRAM de `PyTorch eager` jusqu'à **`532×`** plus lent, mur PCIe synchrone battu `5/5` par le CPU puis brisé **`4,7×`** par Pinned DMA + streams, décompression `INT4 Q4_0` en registres **`64,8×`** plus rapide).
> 4. **Chaque famille technologique possède un territoire légitime irremplaçable** : **`Rattle`** prouve que la vérification formelle **AnTT** jusqu'aux octets x86-64 peut **battre Rust (`16 – 12`)** sans pénalité de vitesse (au prix d'un écosystème strictement CPU Linux x86-64, d'où sa disqualification d'office en `LAB-02`) ; **`Rust`** est la seule pile cohérente **de bout en bout CPU + CUDA + Vulkan multi-GPU** ; **`Python+` / `Triton` / `PyTorch`** restent imbattables en productivité numérique et recherche DL.

---

## 1. Panorama consolidé des trois campagnes

> [!warning] Rigueur méthodologique — Séparation stricte des deux machines
> Les campagnes ont été menées sur deux environnements distincts dont les chiffres absolus ne sont jamais mélangés :
> - **`LAB-01`** : **WSL2 `Ubuntu-26.04`** sur **`Intel Core i5-10600KF @ 4.10GHz`** (CPU 6C/12T — où **Rattle** est bootstrappé Stages 0→5).
> - **`LAB-01+` & `LAB-02`** : **Fedora 44 Linux natif** sur **`Intel Core i7-13700H`** (14C/20T, AVX2/FMA) + **`NVIDIA RTX A1000 6GB Laptop GPU`** (`sm_86`, 35 W TGP) + **`Intel Graphics (RPL-P)`** (iGPU UHD). Dans chaque campagne, **Rust `-O3 fat-LTO`** sert de point d'ancrage commun re-mesuré sur la même machine.

| Critère | **LAB-01** *(CPU Natif & Preuve)* | **LAB-01+** *(CPU `Python+`)* | **LAB-02** *(GPU Hétérogène)* | **TOTAL LAB** |
|---|---|---|---|---|
| **Périmètre** | 28 exos (`EX01`–`EX28`, 5 séries) | Mêmes 28 exos (`PROTOCOLE.md`) | 16 exos (`EX01`–`EX16`, 4 séries) | **44 exercices uniques** |
| **Plateforme matérielle** | `i5-10600KF` (WSL2 Ubuntu 26.04) | `i7-13700H` (Fedora 44) | `RTX A1000 6GB` + `Intel UHD` + `i7-13700H` | **2 CPU · 2 GPU** |
| **Piles comparées** | `Python 3.14` · `Rust 1.100` · **`Rattle proved-o3`** | `Python 3.14` · **`Python+` (`NumPy/SciPy/Numba`)** · `Rust 1.99` | `Rust CPU 20T` · `PyTorch 2.16` · `Triton 3.9` · `Rust CUDA` · `Rust wgpu` | **8 piles distinctes** |
| **Exécutions mesurées** | `504` runs (`5` + `1` warmup) | `504` runs (`5` + `1` warmup) | `560` runs (`5` + `2` warmups) | **`1 568` runs** |
| **Validations conformes** | **`84 / 84`** (`100 %` bit-à-bit / IEEE) | **`84 / 84`** (`28/28` identiques WSL2) | **`80 / 80`** (+ `16/16` Intel UHD) | **`248 / 248` (`100 %`)** |
| **Vainqueur calcul pur** | **Rattle `16 – 12` Rust** *(Py `0`)* | **`Python+ 18 – 10` Rust** *(Py `0`)* | **Rust CUDA `8` · Triton `5` · wgpu `2` · PyTorch `1`** | — |
| **Vainqueur E2E / Wall** | **Rattle** (`~0,83 s` wall) ≈ **Rust** | **Rust `0,63 s`** vs `Python+ 9,64 s` (`15,2×`) | **Rust CUDA `5`** & **Rust CPU `5`** > Triton `4` > PyTorch `2` | — |
| **GM calcul vs baseline** | Rattle **`63,4×`** · Rust `59,6×` *(vs Py pur)* | `Python+` **`56,6×`** · Rust `54,6×` *(vs Py pur)* | CUDA **`8,11×`** · Triton `6,26×` · wgpu `5,41×` · PyTorch `1,36×` *(vs CPU 20T)* | — |
| **Démarrage médian** | Rattle **`0,84 ms`** · Rust `1,09 ms` · Py `65,6 ms` | Rust **`1,86 ms`** · Py `21,1 ms` · `Python+ 318,7 ms` | CPU **`111 ms`** · wgpu **`267 ms`** · CUDA `340 ms` · PyTorch `1 553 ms` · Triton `1 679 ms` *(wall)* | — |
| **RAM hôte moy. (`Max RSS`)** | Rattle **`2,45 Mo`** · Rust `4,15 Mo` · Py `16,39 Mo` | Rust **`3,88 Mo`** · Py `15,65 Mo` · `Python+ 147,23 Mo` | CPU **`141,5 Mo`** · CUDA `393,8 Mo` · wgpu `402,0 Mo` · Triton `1 083 Mo` · PyTorch `1 139 Mo` | — |
| **Statut** | 🟢 **Terminé** (`100 %`) | 🔵 **En cours** (`85 %`, attente 4 col. Rattle) | 🟢 **Terminé** (`100 %`) | — |

---

## 2. La pyramide des performances & la facture cachée

### 2.1 Ordres de grandeur : du scalaire interprété aux Tensor Cores `FP16`

En combinant les rapports mesurés sur `LAB-01`, `LAB-01+` et `LAB-02`, on observe **cinq sauts d'ordre de grandeur successifs** entre le code Python pur et un accélérateur GPU exploité jusqu'aux Tensor Cores :

```mermaid
flowchart TB
    L0["Niveau 0 — Python pur CPython 3.14 (1× référence CPU mono-thread · 16 Mo RAM · 21–66 ms démarrage)"]
    L1["Niveau 1 — Compilé Natif CPU mono-thread : Rust -O3 LTO / Rattle proved-o3 / Python+ Numba (~55× à 63× GM · jusqu'à 844× OpenBLAS)"]
    L2["Niveau 2 — CPU Multi-Thread 8–20 threads : Rust / Rattle / Numba nogil (~400× vs Python GIL sur EX21 · baseline 1× de LAB-02)"]
    L3["Niveau 3 — GPU FP32 Programmable : Rust CUDA (8,1× GM) · Triton (6,3×) · Rust wgpu (5,4×) · pics 25× à 46× vs CPU 20T"]
    L4["Niveau 4 — GPU Spécialisé : Tensor Cores FP16 (EX02 12,9 TFLOP/s · EX09 15,7 TFLOP/s = 280× CPU) & INT4 Q4_0 (794 GB/s éq. FP32)"]

    L0 -->|"~55–63× (LLVM / AnTT / BLAS)"| L1
    L1 -->|"~6–12× (parallélisme cœurs CPU)"| L2
    L2 -->|"~5–46× (SIMT + GDDR6 160 GB/s)"| L3
    L3 -->|"~6–10× (Tensor Cores FP16 / registres INT4)"| L4
```

### 2.2 Tableau synthétique des 8 piles évaluées dans le Lab

| Pile | Catégorie | Campagne | Force majeure mesurée | Coût caché / Limite mesurée | Démarrage / Wall médian | RAM hôte moy. (`Max RSS`) |
|---|---|---|---|---|---:|---:|
| **Python pur (`3.14`)** | CPU interprété | `LAB-01 / 01+` | Zéro dépendance, prototypage immédiat, `int` multiprécision C (`EX07`) | **`55–63×` plus lent** en GM, GIL (`418×` sur `EX21`), `46 Mo` sur `20k` coroutines | `21,1–65,6 ms` *(init)* | `15,7–16,4 Mo` |
| **Python+ (`NumPy/SciPy/Numba`)** | CPU hybride JIT/BLAS | `LAB-01+` | **`18 – 10` vs Rust** en calcul pur (`9 – 2` en ML, `844×` OpenBLAS, `-mcpu=native` auto) | **Démarrage `318,7 ms` (`171×` Rust)**, **RAM `147,2 Mo` (`38×`)**, `async` (`25×` lent), `Mutex` (`2,4×` lent) | `318,7 ms` *(init)* | `147,2 Mo` |
| **Rattle (`proved-o3`)** | CPU natif + preuve AnTT | `LAB-01` | **`16 – 12` vs Rust** avec preuve formelle octets x86-64, **`0,38 Mo`** sans `glibc`, `EX23` **`2,46×`** Rust (`0 unsafe`), Mimalloc `P99` | **CPU Linux x86-64 uniquement** (disqualifié `LAB-02`), build `proved-o3` `25,7 s`, `dyn` `-25 %` | **`0,84 ms`** *(init)* | **`2,45 Mo`** |
| **Rust CPU (`-O3 fat-LTO`)** | CPU natif généraliste | `LAB-01 / 01+ / 02` | **Meilleur compromis CPU universel** : wall `0,63 s`, `EX22` `2,12 ms`, `EX20` `1,81×` Rattle, **bat GPU en `FP64` & 5/16 E2E GPU** | Binaire portable SSE2 par défaut (`target-cpu=native` requis pour AVX2), pas de preuve formelle | **`1,09–1,86 ms`** *(init)* | **`3,88–4,15 Mo`** |
| **Python / PyTorch (`2.16`)** | GPU DL haut niveau | `LAB-02` | **`15,71 TFLOP/s` `FP16`** (`EX09` en 1 ligne), `Autograd` (`EX12` `30,6 ms` E2E), écosystème DL complet | **Catastrophique en *eager* non fusionné** (`142×` `EX05`, `532×` `EX08`, `64,8×` `EX11`, `1 056 Mo` VRAM), wall `1,55 s`, RAM `1,14 Go` | `1 553 ms` *(wall)* | `1 139 Mo` |
| **Python / Triton (`3.9`)** | GPU DSL kernels Python | `LAB-02` | **2ᵉ GPU (`5/16`, GM `6,26×`)**, à `+9,5 %` de CUDA, bat `cuSPARSE` (`EX07`), **`20,4 GB/s` streams** (`EX14`), **`P99 1,20 ms`** (`EX15`), `15,3 TFLOP/s` | **Launch overhead `7,37 µs`** (`3,54×` CUDA sur `EX13`), wall `1,68 s`, RAM `1,08 Go`, headers Python requis | `1 679 ms` *(wall)* | `1 083 Mo` |
| **Rust / CUDA (`cudarc`)** | GPU natif NVIDIA | `LAB-02` | **1ᵉʳ GPU (`8/16`, GM `8,11×` Kernel / `2,77×` E2E)**, **`124,1 GB/s` `INT4`** (`794 GB/s` éq.), **`2,08 µs/launch`**, `12,9 TFLOP/s` `cuBLAS` | Verrouillage **NVIDIA uniquement**, verbosité NVRTC/PTX, `cuMemAllocAsync` (`P99 2,72 ms`) derrière le pool PyTorch | **`340 ms`** *(wall)* | **`393,8 Mo`** |
| **Rust / `wgpu` (Vulkan)** | GPU natif multi-constructeurs | `LAB-02` | **Seule pile portable validée RTX A1000 + Intel UHD (`16/16`)**, démarrage GPU le plus bas (**`267 ms`**), sature VRAM (`127 GB/s`) | **Pas de Tensor Cores**, **pas de `f64` WGSL**, staging PCIe **`4,6×` plus lent** que CUDA Pinned (`EX14`) | **`267 ms`** *(wall)* | **`402,0 Mo`** |

### 2.3 Visualisation de la facture mémoire hôte (`Max RSS` moyen en Mo)

```mermaid
xychart-beta
    title "Empreinte RAM hote moyenne Max RSS (Mo - plus bas = plus sobre)"
    x-axis ["Rattle CPU", "Rust CPU", "Python pur", "Python+", "Rust CUDA", "Rust wgpu", "Triton", "PyTorch"]
    y-axis "Max RSS moyen (Mo)" 0 --> 1200
    bar [2.45, 3.88, 15.65, 147.23, 393.8, 402.0, 1082.8, 1139.1]
```
*Note : le contraste est symétrique en CPU et en GPU — l'écosystème compilé natif (`Rattle`/`Rust`) consomme **`38×` à `60×` moins de RAM en CPU** et **`2,7×` à `3,7×` moins de RAM hôte en GPU** que l'écosystème Python scientifique/DL.*

---

## 3. Les 6 lois transversales démontrées empiriquement

### Loi 1 — En calcul pur, le mythe « Python est lent » est obsolète dès qu'on délègue au silicium
- **CPU (`LAB-01+`)** : en passant de CPython stdlib à `NumPy / SciPy / Numba`, le temps cumulé des 28 exercices s'effondre de **`30,94 s` → `639,7 ms`** (`48,4×`). `Python+` remporte **`18` exercices sur `28`** face à `Rust (-O3 LTO)`, et **`9` sur `11`** en Machine Learning (`EX02` OpenBLAS `4,64×` plus vite que la triple boucle Rust ; `EX20` CNN INT8 `2,35×` ; `EX06` N-Corps `1,77×` ; `EX15` Attention `1,65×`).
- **GPU (`LAB-02`)** : dès qu'on écrit des kernels fusionnés en **Triton** (syntaxe Python pure compilée en PTX via LLVM/MLIR), le cumul des 16 kernels tombe à **`259,3 ms`** contre **`236,7 ms`** pour `Rust / CUDA` (**écart de seulement `9,5 %`**), avec `5` victoires nettes pour Triton (`EX03` Scan, `EX06` Stencil, `EX07` SpMV devant `cuSPARSE`, `EX14` PCIe Streams, `EX15` VRAM `P99`).
- **Nuance décisive** : ce miracle ne marche **que si la boucle chaude vit intégralement dans le moteur compilé** (OpenBLAS, Numba `@njit`, `cuBLAS`/`SDPA`, ou kernel Triton). Dès qu'on retombe dans l'interpréteur Python par opérateur (`PyTorch eager` sur `EX05/08/10/11`, `threading.Lock` sur `EX21`, `async def` sur `EX22`), la sanction est immédiate (**`25×` à `532×`** de perte).

### Loi 2 — La « taxe système » (démarrage, RAM, latence fine) est une constante structurelle
Le parallélisme entre `LAB-01+` et `LAB-02` est frappant :

| Dimension hors calcul | Écosystème Python compilé (`Python+` / `Triton` / `PyTorch`) | Écosystème Natif (`Rattle` / `Rust CPU` / `Rust GPU`) | Facteur en faveur du natif |
|---|---|---|---|
| **Démarrage CPU (`LAB-01 / 01+`)** | `318,7 ms` (`Python+`) | `0,84 ms` (`Rattle`) · `1,86 ms` (`Rust`) | **`171×` à `379×`** |
| **Temps mur 28 exos CPU (`LAB-01+`)** | `9,64 s` (`Python+`) | `0,63 s` (`Rust`) | **`15,2×`** |
| **RAM CPU (`Max RSS` moy.)** | `147,2 Mo` (`Python+`) | `2,45 Mo` (`Rattle`) · `3,88 Mo` (`Rust`) | **`37,9×` à `60×`** |
| **Wall médian GPU (`LAB-02`)** | `1 553 ms` (`PyTorch`) · `1 679 ms` (`Triton`) | `267 ms` (`wgpu`) · `340 ms` (`CUDA`) | **`4,6×` à `6,3×`** |
| **RAM hôte GPU (`Max RSS` méd.)** | `1 012 Mo` (`Triton`) · `1 116 Mo` (`PyTorch`) | `305 Mo` (`wgpu`) · `313 Mo` (`CUDA`) | **`3,2×` à `3,7×`** |
| **Micro-launch GPU (`EX13`)** | `7,37 µs/launch` (`Triton`) | `2,08 µs/launch` (`Rust CUDA`) | **`3,54×`** |

> [!important] Conséquence architecturale
> - **Service persistant / entraînement long / notebook interactif** : le temps d'import (`0,3–1,7 s`) et la RAM hôte (`150 Mo`–`1,1 Go`) sont amortis sur des minutes ou des heures → `Python+`, `Triton` et `PyTorch` sont pleinement compétitifs.
> - **CLI, serverless, microservice à haute densité, embarqué, moteur d'inférence léger, jeu/rendu temps réel** : `Rattle` (CPU) et `Rust` (CPU + GPU) offrent un avantage structurel impossible à combler depuis Python.

### Loi 3 — L'ennemi n° 1 de la performance est la mémoire, la fusion et les transferts — pas le calcul brut
- **CPU** : sur `EX05` et `EX25`, le simple changement d'allocateur (**Mimalloc** dans Rattle vs `glibc malloc` dans Rust) produit **`+51 %` de débit** et divise la latence `P50` de `5,9 → 3,7 µs`. Sur `EX20`, un tampon *zero-padded* éliminant les branches de bord fait gagner **`2,35×`** à `Python+` face à Rust.
- **GPU — Fusion vs explosion VRAM** :
  - `EX01` (`5` ops) : `PyTorch eager` consomme `576 Mo` (`14,08 ms`, plus lent que le CPU !) contre `256 Mo` et **`2,11 ms`** en kernel fusionné (`6,66×`).
  - `EX10` (`RMSNorm + RoPE + SwiGLU`) : `PyTorch` matérialise **`1 056 Mo`** (`28,6 ms`) vs `416 Mo` (`4,23 ms` `Rust CUDA`, **`6,76×`**).
  - `EX11` (`INT4 Q4_0`) : `PyTorch` déquantifie en VRAM **`380 Mo`** (`147,2 ms`) vs décompression *on-the-fly* en registres **`26,9 Mo`** (`2,27 ms` `Rust CUDA` = **`124,1 GB/s` réels / `794 GB/s` équiv. FP32**, **`64,8×` plus rapide** !).
- **GPU — Le mur PCIe (`EX01/03/04/10/16` vs `EX14`)** : en une seule passe synchrone paginée, les transferts PCIe absorbent **89 % à 95 %** du temps E2E — **`Rust CPU` gagne 5 fois sur 5 en E2E** ! Mais avec **mémoire *pinned* + 4 *streams* asynchrones** (`EX14`), le débit E2E bondit de `4,3` → **`20,4 GB/s`** (`4,72×` en `Triton`, `4,57×` en `Rust CUDA`, **`18,2×` devant le CPU**).

### Loi 4 — La preuve formelle sans taxe de performance est désormais une réalité (Rattle `AnTT`)
- **28/28 binaires Rattle** ont été formellement vérifiés par **AnTT** jusqu'aux octets machine x86-64 (`proved-o3`) et devancent `Rust (-O3 fat-LTO)` **`16 – 12`** (`GM 63,4×` vs `59,6×`), avec **`2,45 Mo`** de RAM moyenne (et un plancher de **`0,38 Mo`** sans `glibc` sur 7 exercices).
- Mieux encore, la preuve devient un **levier direct d'optimisation** : sur `EX23`, les contrats `requires` prouvent l'absence de débordement sur 64 accès tableau sans aucun bloc `unsafe`, combinés à `Simd<f64, 4>::exp_faithful()`, permettant à Rattle de battre Rust stable de **`2,46×`**.
- **Contreparties honnêtes** : pas de backend GPU (disqualification d'office de `LAB-02`), ciblage exclusif Linux x86-64, génériques *Swift-style* à `-25 %` sur `EX26`, et build certifié `proved-o3` à `25,7 s` (contre `4,3 s` Rust LTO — compensé par `unproved-o3` à `0,41 s` pendant le développement).

### Loi 5 — Les 12 Angles Morts (8 CPU + 4 GPU) retournent systématiquement les classements naïfs
C'est la leçon méthodologique la plus précieuse du Lab : **un benchmark limité aux boucles classiques masque les vrais points de rupture en production**.

| Catégorie | Angle mort / Cas limite | Ce que la mesure a renversé |
|---|---|---|
| **CPU `EX21`** | Multi-thread, atomiques & `Mutex` | Rattle **`1,94×` Rust** & **`418×` GIL Python** ; `Python+` brise le GIL en calcul pur (`3,9 ms`), mais retombe sur `threading.Lock` (`60,7 ms` perdus). |
| **CPU `EX22`** | `20 000` coroutines & `&pin mut` | Rust **`2,12 ms` (`3,7 Mo`)** écrase `Python+` **`54,0 ms`** (**`25,4×`**) et Python `asyncio` (`46 Mo`). |
| **CPU `EX23`** | Contrats `AnTT` + SIMD explicite | Rattle **`2,46×`** devant Rust stable avec **zéro `unsafe`** ; `Python+` OpenBLAS+Highway suit à `1,40×` devant Rust SSE2. |
| **CPU `EX25`** | Fragmentation tas & latence `P99` | Mimalloc (Rattle) bat `glibc` (Rust) **`1,51×`** (`P99 24,7 µs`) ; `Python+` NRT consomme `167 Mo` (`11,3×` Rust). |
| **CPU `EX26`** | `Box<dyn>` & rebuild incrémental | Rattle perd `-25 %` runtime vs monomorphisation Rust, mais rebuild `unproved-o3` **`7,6×`** plus vite (`0,41 s` vs `3,11 s`). |
| **GPU `EX04`** | Hotspot atomique `90 %` sur 4 bins | `torch.bincount` s'effondre **`25,5×`** (`13,67 ms`) face à la privatisation SRAM `Rust CUDA/wgpu` (`0,54 ms`). |
| **GPU `EX07`** | Graphe creux *Power-Law* `1024×` | Kernel naïf laminé ; CSR-Adaptatif accélère CUDA `3,5×` et wgpu `9,1×`, et **`Triton` (`11,21 ms`) bat NVIDIA `cuSPARSE` (`11,74 ms`)**. |
| **GPU `EX08`** | Divergence warps & `FP64` `1:64` | `PyTorch eager` explose **`532×`** (`4,39 s`) ; en **`FP64`**, le bridage Ampere `1:64` (`54,3×`) fait que **le CPU `i7-13700H` (`26,1 ms`) bat la `RTX A1000` (`28,8 ms`)** ! |
| **GPU `EX13`** | *Launch overhead* (`10 000` micro-kernels) | **`Rust CUDA` (`2,08 µs`)** bat **`Triton` (`7,37 µs`, `3,54×`)** à cause du wrapper Python Triton ; `Rust wgpu` suit à `2,51 µs`. |
| **GPU `EX14`** | Mur PCIe vs *Pinned Async Streams* | `Triton` (`20,4 GB/s`) ≈ `Rust CUDA` (`20,0 GB/s`) battent **`Rust wgpu` (`4,35 GB/s`, `4,6×` plus lent)** faute de DMA *pinned* WebGPU. |
| **GPU `EX15`** | Pression VRAM `3 GiB` & latence `P99` | Grosse surprise : **`Triton` + `CUDACachingAllocator` (`P99 1,20 ms`)** bat **`Rust CUDA` `cuMemAllocAsync` (`2,72 ms`)** et détruit `PyTorch eager` (`15,36 ms`). |
| **GPU `EX16`** | Portabilité Multi-GPU | **`Rust / wgpu`** égale CUDA sur RTX A1000 (`123,9 GB/s`) **et tourne sans recompilation sur l'iGPU `Intel UHD`** (`10,55 ms`). |

### Loi 6 — L'écart caché « Binaire portable vs Spécialisation matérielle »
Un constat récurrent relie `LAB-01+` et `LAB-02` :
- **CPU** : par défaut, `cargo build --release` compile en **`x86-64` baseline (SSE2)**, alors que **Numba** (`-mcpu=native`) et **Rattle** exploitent **AVX2/FMA** nativement. L'expérience de contrôle de `LAB-01+` avec `RUSTFLAGS="-C target-cpu=native"` récupère immédiatement `15 %` à `31 %` sur Rust (`EX12` et `EX14` rejoignent ou dépassent `Python+`).
- **GPU** : de la même manière, **`Rust / wgpu` (Vulkan/WGSL)** paie sa portabilité universelle par l'absence de Tensor Cores `FP16`, de `f64` WGSL et de DMA *pinned* direct, là où **`Rust / CUDA`** et **`Triton`** débloquent le silicium Ampere (`sm_86`) au prix du verrouillage NVIDIA.

---

## 4. Fil conducteur algorithmique : les mêmes familles du CPU au GPU

Plusieurs algorithmes fondamentaux ont traversé **les trois campagnes** (`LAB-01` → `LAB-01+` → `LAB-02`). Leur trajectoire illustre concrètement comment le choix d'architecture change la physique du problème :

| Famille algorithmique | `LAB-01` (CPU `i5-10600KF`, mono-thread) | `LAB-01+` (CPU `i7-13700H`, `Python+` vs Rust) | `LAB-02` (GPU `RTX A1000` vs `Rust CPU 20T`) | Enseignement clé |
|---|---|---|---|---|
| **MatMul / GEMM** (`EX02` CPU → `EX02` GPU) | Rust/Rattle `248–296×` Py pur (`f64` `256²`) | `Python+` OpenBLAS **`4,64×`** Rust (`0,73` vs `3,40 ms`, **`844×`** Py pur) | `Rust CUDA cuBLAS` **`12,92 TFLOP/s` `FP16`** (`1,33 ms` en `2048²`) ≈ PyTorch `12,56` (**`97×`** CPU `FP32`) | Toujours déléguer le GEMM aux micro-noyaux dédiés (`OpenBLAS` CPU, `cuBLAS` Tensor Cores GPU). |
| **N-Corps Gravitationnel** (`EX06` CPU → `EX05` GPU) | Rattle ≈ Rust `58×` Py pur (`32` corps) | `Python+` Numba AVX2 **`1,77×`** Rust (`3,99` vs `7,08 ms`) | `Rust CUDA` SRAM **`2,32 ms`** (`4 096` corps, **`38,8×`** CPU 20T) vs `PyTorch eager` `328 ms` (**`142×`** lent) | Le *tiling* SRAM transforme un algorithme $O(N^2)$ en triomphe GPU — mais `PyTorch eager` y explose en VRAM. |
| **Mandelbrot & `FP64`** (`EX08` CPU → `EX08` GPU) | Rust ≈ Rattle `36×` Py pur (`f64`) | Rust ≈ `Python+` `34×` Py pur (`85 ms`) | `Rust CUDA` **`8,25 ms`** (`FP32`, `532×` PyTorch), mais en **`FP64`** **CPU `26,1 ms` bat RTX A1000 `28,8 ms`** | La divergence de warps punit PyTorch ; le ratio `1:64` `FP64` sur GPU grand public rend le CPU supérieur. |
| **Self-Attention Transformer** (`EX15` CPU → `EX09` GPU) | Rattle `1,27×` Rust (`224×` Py pur) | `Python+` BLAS **`1,65×`** Rust (`312×` Py pur) | `PyTorch SDPA` **`15,71 TFLOP/s` `FP16`** (`0,547 ms`, **`280×`** CPU 20T) ≈ `Triton` `15,31` (`32–40 Mo` VRAM) | FlashAttention fusionné + Tensor Cores est le roi absolu du DL moderne. |
| **Quantification `INT4 Q4_0`** (`EX28` CPU → `EX11` GPU) | Rattle **`1,31×`** Rust (`62×` Py pur) | `Python+` **`1,43×`** Rust (`89×` Py pur) | `Rust CUDA` **`2,27 ms` (`124,1 GB/s` / `794 GB/s` éq.)** vs `PyTorch` `147,2 ms` (**`64,8×`** plus lent) | En inférence LLM locale, la décompression `INT4` en registres (CUDA/Triton/wgpu) change totalement l'ordre de grandeur. |
| **Graphes Creux CSR** (`EX28` CPU → `EX07` GPU) | Rattle **`1,31×`** Rust | `Python+` **`1,43×`** Rust | **`Triton` (`11,21 ms`)** bat `cuSPARSE` (`11,74 ms`) et `Rust CUDA` (`13,0 ms`) sur graphe *Power-Law* `1024×` | L'irrégularité mémoire nécessite des stratégies adaptatives (`CSR-Vector`) plus que de la force brute. |
| **Latence Tail `P99` Allocateur** (`EX25` CPU → `EX15` GPU) | **Rattle Mimalloc** `P99 24,7 µs` > Rust `28,0 µs` > Py `202,5 µs` | **Rust** `P99 13,1 µs` (`14,8 Mo`) > `Python+` `16,4 µs` (`167 Mo`) | **`Triton` + `CUDACachingAllocator`** `P99 1,20 ms` > `Rust CUDA` `2,72 ms` > `PyTorch` `15,36 ms` | CPU comme GPU, la politique d'allocation mémoire (*slabs* Mimalloc / *pool* caching) décide de la latence `P99`. |

---

## 5. Matrice de décision unifiée — Quel outil choisir ?

| Contexte & Contrainte prioritaire | Pile recommandée | Alternative solide | À éviter absolument |
|---|---|---|---|
| **Système critique CPU Linux x86-64** (preuve formelle, sécurité mémoire zéro `unsafe`, RAM minimale `< 3 Mo`, `P99` basse) | **Rattle (`proved-o3`)** | **Rust (`-O3 LTO` + Mimalloc)** | Python pur / `Python+` |
| **CLI rapide, microservice, serveur `async`, multi-thread à verrous, parseur, outil cross-platform** | **Rust CPU (`-O3 LTO` + `target-cpu=native`)** | **Rattle** *(Linux x86-64)* | `Python+` *(démarrage `319 ms`, RAM `147 Mo`, `async` `25×` lent)* |
| **Data Science, calcul numérique CPU persistant, ML classique / prototypage rapide** | **Python+ (`NumPy / SciPy / Numba`)** | **Rust CPU** *(si contraintes RAM/déploiement)* | Python pur stdlib *(`55–844×` plus lent)* |
| **Recherche & Entraînement Deep Learning standard (`Transformer`, `SDPA`, `Autograd`, `cuBLAS`)** | **Python / PyTorch (`2.16+` CUDA)** | **Python / Triton** *(pour opérateurs custom)* | `PyTorch eager` sur chaînes custom non fusionnées |
| **Kernels GPU sur mesure en Python** (Fusion LLM, FlashAttention, Stencil, Sparse CSR, streaming PCIe, faible `P99`) | **Python / Triton (`3.9+`)** | **Rust / CUDA (`cudarc`)** *(si micro-kernels `< 5 µs` ou faible RAM)* | `PyTorch eager` *(explosion VRAM & latence)* |
| **Moteur d'inférence LLM locale (`INT4`/`Q4_0`), serveur GPU production léger, faible latence & RAM hôte** | **Rust / CUDA (`cudarc` + `cuBLAS` + `NVRTC`)** | **Python / Triton** *(si le temps de boot `1,7 s` et `1 Go` RAM conviennent)* | `PyTorch eager` *(`64,8×` plus lent en `Q4_0`)* |
| **Compute GPU portable multi-constructeurs** (NVIDIA + Intel + AMD + Apple + WebGPU, mono-binaire rapide) | **Rust / `wgpu` (Vulkan / WGSL)** | **Rust CPU** *(si `< 100 Mo` one-shot ou `FP64`)* | CUDA / Triton *(verrouillage constructeur)* |
| **Calcul scientifique `FP64` sur matériel grand public ou pipeline 1-passe `< 100 Mo`** | **Rust CPU (multi-thread)** | **`Python+` (`Numba nogil` / OpenBLAS)** | GPU grand public (`FP64 1:64`, mur PCIe synchrone) |

---

## 6. Prochaines étapes & Ouvertures du Lab

1. **Clôture finale à 4 colonnes de `LAB-01+` (prévue le 28/12/2026)** :
   - Compiler **Rattle** sur l'environnement Fedora 44 (`i7-13700H`) — ou exécuter la commande 4 colonnes déjà prête sur WSL2 `Ubuntu-26.04` — afin de mesurer **`Python pur` · `Python+` · `Rust` · `Rattle proved-o3`** sur exactement le même processeur (`112/112` checksums) et porter `LAB-01+` de `85 %` à `100 %`.
2. **Suite directe lancée — [[Projets/03 - Benchmark Systemes Moteurs & Architectures Completes/00 - Dashboard Projet|LAB-03 : Systèmes, Moteurs & Architectures Complètes]]** *(ossature & 16 exercices spécifiés, `12/16` sollicitant le GPU)* :
   - *Piste A — Compilation de graphes DL (`torch.compile` / Inductor & CUDA Graphs)* : mesurer dans quelle mesure la compilation et les *CUDA Graphs* gomment l'effondrement *eager* et le *launch overhead* (`EX01`–`EX04`, GPU).
   - *Piste B — Systèmes, Réseau & Stockage asynchrone (`io_uring`, zéro-copie, sérialisation, HTTP/RPC)* : comparer `Rust` (`tokio`/`monoio`/`rkyv`) vs `Python` (`uvloop`/`orjson`/`granian`) vs `Rattle` bonus sur des charges I/O haute concurrence (`EX05`–`EX08`, CPU/OS).
   - *Piste C — Inférence LLM complète bout-en-bout (`KV-Cache`, `PagedAttention`, `Prefill` vs `Decode`, `INT4`, `BPE`)* : prolonger `EX09` + `EX10` + `EX11` de `LAB-02` sur un vrai Transformer multi-couches (`EX09`–`EX12`, GPU+CPU).
   - *Piste D — Moteur de rendu 3D (`Path Tracing LBVH`, `GPU-Driven Culling/Rasterisation`) & Moteur de simulation physique (`Corps Rigides XPBD`, `Fluide SPH + Tissu`)* (`EX13`–`EX16`, Hybride CPU+GPU & Dual-GPU `wgpu`).

---

## 7. Index complet des rapports & jeux de données

| Campagne | Rapports principaux | Données brutes & Orchestrateurs |
|---|---|---|
| **LAB-01** *(CPU — WSL2 `i5-10600KF`)* | [[Projets/01 - Benchmark Python Rust Rattle/00 - Dashboard Projet\|Dashboard LAB-01]] · [[Projets/01 - Benchmark Python Rust Rattle/05 - Synthese Globale LAB-01\|05 - Synthèse Globale LAB-01]] · [[Projets/01 - Benchmark Python Rust Rattle/03 - Analyse Rattle pour le Machine Learning\|03 - Analyse ML]] · [[Projets/01 - Benchmark Python Rust Rattle/04 - Cartographie des Secteurs & Angles Morts (20 Exercices)\|04 - Cartographie & Angles Morts]] | `Projets/01 - Benchmark Python Rust Rattle/Resultats/latest_results.json` · `Scripts/run_benchmarks.py` |
| **LAB-01+** *(CPU `Python+` — Fedora `i7-13700H`)* | [[Projets/01 - Benchmark Python Rust Rattle/06 - Analyse Python+ (NumPy SciPy Numba) - Campagne i7-13700H\|06 - Analyse Python+ (i7-13700H)]] · `Scripts/python_plus/PROTOCOLE.md` | `Projets/01 - Benchmark Python Rust Rattle/Resultats/results_i7_13700h_pyplus.json` · `Scripts/run_benchmarks.py` |
| **LAB-02** *(GPU — `RTX A1000` + `Intel UHD`)* | [[Projets/02 - Benchmark GPU Python Rust/00 - Dashboard Projet\|Dashboard LAB-02]] · [[Projets/02 - Benchmark GPU Python Rust/03 - Synthese Globale LAB-02\|03 - Synthèse Globale LAB-02]] · [[Projets/02 - Benchmark GPU Python Rust/02 - Cartographie & Protocole LAB-02\|02 - Cartographie & Protocole]] | `Projets/02 - Benchmark GPU Python Rust/Resultats/latest_results.json` · `Scripts/run_gpu_benchmarks.py` |
