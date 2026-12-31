---
type: projet-lab
id: LAB-03
titre: Benchmark Systèmes, Moteurs & Architectures Complètes (DL, OS/IO, LLM, 3D & Physique)
statut: termine
priorite: haute
categorie: systemes-moteurs
avancement: 100
date_creation: 2026-12-24
date_maj: 2026-12-31
resume: Banc hybride CPU + GPU + OS en 4 pistes (16 exercices) — Piste A Compilation de graphes DL (torch.compile & CUDA Graphs, GPU), Piste B Systèmes/Réseau/Stockage asynchrone (io_uring, zéro-copie, HTTP/RPC, CPU/OS + Rattle), Piste C Inférence LLM bout-en-bout (KV-Cache, PagedAttention, INT4, BPE, GPU+CPU), Piste D Moteur de rendu 3D (Path Tracing BVH, GPU-Driven) & Moteur physique (Corps rigides XPBD, Fluide SPH, GPU+CPU). Rattle & Rattle-CUDA proved-o3 désormais présents sur 16/16 exercices sur les 2 machines (29 configs chacun).
tags:
  - cat/dashboard
  - lab
  - lab03
  - projet
  - benchmark
  - gpu
  - cpu
  - systeme
  - llm
  - rendu-3d
  - physique
---

# 🏗️ LAB-03 — Systèmes, Moteurs & Architectures Complètes (CPU · GPU · OS)

← Retour au [[00 - Dashboard Lab|Dashboard Général du Lab]] | [[01 - Synthese Globale - LAB-01, LAB-01+ & LAB-02|Synthèse Globale du Lab]] | [[03 - Synthese Globale LAB-03|03 - Synthèse Globale LAB-03]] | [[02 - Cartographie & Protocole LAB-03|02 - Cartographie & Protocole LAB-03]]

> [!abstract] Objectif du projet & Sollicitation GPU
> Après avoir évalué les algorithmes CPU (`LAB-01` & `LAB-01+`) puis les kernels GPU isolés (`LAB-02`), **LAB-03** passe à l'échelle des **moteurs et architectures complètes** où interagissent **GPU, CPU, mémoire hôte/VRAM et noyau Linux**.
> - **Sollicitation GPU** : **Oui — 3 pistes sur 4 (`A`, `C`, `D` — 12 exercices sur 16) sollicitent fortement le GPU** (`NVIDIA RTX 3070 8GB` & `RTX A1000 6GB` + portabilité `Intel UHD` en `wgpu`), avec désormais **`Rattle-CUDA proved-o3` sur `12/12` exercices GPU (`25` modes sur chacun des `2` GPU)**, le plus souvent en **co-exécution hybride CPU ↔ GPU** (tokenisation, *batching*, *BVH*, *culling*, boucles `60 FPS`).
> - **Sollicitation CPU / OS (`Piste B`, 4 exercices)** : pousse le noyau Linux (`io_uring`, zéro-copie, `10 000` connexions réseau, sérialisation) avec **`Rattle proved-o3` (`4/4` sur `i5` & `i7`)** → **couverture Rattle `16 / 16` complète sur les `2` machines (`29` modes Rattle chacun)**.

---

## 🏆 Vue dynamique des 16 exercices (Obsidian Base)

![[01 - Exercices.base]]

---

## 🗺️ Vue synthétique des 4 Pistes (`EX01` → `EX16`)

| Piste / Série | Exos | Sollicitation matériel | Piles principales visées | Métriques clés | Statut |
|---|---:|---|---|---|---|
| <span style="color:#6366F1;">●</span> **S1 — Piste A : Compilation DL & CUDA Graphs** (`EX01`–`EX04`) | 4 | **100 % GPU** (`RTX 3070` / `RTX A1000`) | `PyTorch eager` · `torch.compile` · `CUDA Graphs` · `Triton` · `Rust CUDA` · **`Rattle-CUDA`** | `kernel_ms`, `cold_compile_s`, `ns/node`, `P99`, `VRAM` | 🟢 Terminé (`4/4`) |
| <span style="color:#14B8A6;">●</span> **S2 — Piste B : Systèmes, Réseau & Stockage Async** (`EX05`–`EX08`) | 4 | **100 % CPU / OS Linux** (`i5-10600KF` / `i7-13700H`) | `Rust` (`io_uring`/`tokio`/`monoio`/`rkyv`/`sendfile`) · `Python` (`asyncio`/`uvloop`/`orjson`/`msgspec`/`granian`) · **`Rattle proved-o3`** (`4/4`) | `IOPS`, `RPS`, `Mo/s`, `P99`/`P99.9`, `syscalls/op`, `Max RSS` | 🟢 Terminé (`4/4`) |
| <span style="color:#84CC16;">●</span> **S3 — Piste C : Inférence LLM Bout-en-Bout** (`EX09`–`EX12`) | 4 | **GPU Intensif + CPU** (`RTX 3070` / `RTX A1000`) | `Rust CPU` · `PyTorch` (`eager`/`compile`/`CUDAGraph`) · `Triton` · `HF tokenizers` · `Rust CUDA` · **`Rattle-CUDA`** | `TTFT (ms)`, `TPOT (tok/s)`, `VRAM`, `GB/s`, `P99`, `% hors-GPU` | 🟢 Terminé (`4/4`) |
| <span style="color:#D946EF;">●</span> **S4 — Piste D : Rendu 3D & Simulation Physique** (`EX13`–`EX16`) | 4 | **Hybride CPU + GPU** (`RTX 3070` / `A1000` / `UHD`) | `Rust CPU` · **`Rust wgpu`** (Vulkan Compute/Render) · `Rust CUDA` · **`Rattle-CUDA`** · `Python Triton` · `PyTorch` | `MRays/s`, `FPS` (`P99` `< 16,67 ms`), `MPart·steps/s`, `PSNR` | 🟢 Terminé (`4/4`) |

---

## 📑 Catalogue complet des 16 exercices (`EX01` → `EX16`)

> [!important] Fiches de Synthèse par Machine (`LAB-03`), Documentation & Couleurs Graphe Obsidian
> - 🖥️ **Machine 1 (`i5-10600KF + RTX 3070 + 32 Go DDR4`)** : [[Synthese - LAB-03 - i5-10600KF + RTX 3070 + 32 Go DDR4|Synthèse LAB-03 — i5-10600KF + RTX 3070 (`16/16` ✅ · `129` configs dont **`29` `Rattle/Rattle-CUDA proved-o3` sur `16/16` exos** · `Rust 12 / Rattle 2 / Triton 1 / torch.compile 1`)]]
> - 💻 **Machine 2 (`i7-13700H + RTX A1000 + 32 Go DDR5`)** : [[Synthese - LAB-03 - i7-13700H + RTX A1000 + 32 Go DDR5|Synthèse LAB-03 — i7-13700H + RTX A1000 (`16/16` ✅ · `133` configs dont **`29` `Rattle/Rattle-CUDA proved-o3` sur `16/16` exos** · `Rust 8 / Rattle 5 / Triton 2 / torch.compile 1` + Dual-GPU `Intel UHD 4/4`)]]
> - 🏆 **[[03 - Synthese Globale LAB-03|03 - Synthèse Globale LAB-03 (Consolidation des 4 Pistes · 16/16 Exercices Validés)]]**
> - 🗺️ **[[02 - Cartographie & Protocole LAB-03|02 - Cartographie des 4 Pistes, Cas Limites & Protocole LAB-03]]**
> - 🎨 **Couleurs Graphe dédiées** (`.obsidian/graph.json`) : <span style="color:#6366F1;">●</span> Indigo `#6366F1` (`#exo/lab03-piste-a`) · <span style="color:#14B8A6;">●</span> Turquoise `#14B8A6` (`#exo/lab03-piste-b`) · <span style="color:#84CC16;">●</span> Vert Lime `#84CC16` (`#exo/lab03-piste-c`) · <span style="color:#D946EF;">●</span> Fuchsia `#D946EF` (`#exo/lab03-piste-d`).

### <span style="color:#6366F1;">●</span> Série 1 (Piste A) — Compilation de Graphes DL & CUDA Graphs (`EX01` → `EX04`) — *GPU (`RTX 3070`, WSL2)*

> [!success] Piste A terminée (`4/4` validés, `26` piles mesurées le `2026-12-25`)
> - **EX01 (Fusion 8 ops `8192×4096`)** : **Triton manuel `2,39 ms` (`239,1 GB/s`, `5,40×` vs eager)** en `FP32` · **Rust CUDA `0,80 ms` (`357,2 GB/s`, `cold 0,04 s`)** en `FP16` · `torch.compile(default)` divise la VRAM par `2,14×` (`1 440 → 672 Mo`) et accélère de `3,84×` (`3,36 ms`, `cold 5,41 s`, amorti en `568` appels).
> - **EX02 (`10 000` micro-kernels CUDA Graphs)** : **Rust CUDA `cuGraph` `9,85 ms` (`985 ns/node`, `77,1×` vs eager, `20,9×` vs direct)** devant **Triton + CUDAGraph `10,77 ms` (`1 077 ns/node`)** · capture `3,2×` plus rapide en Rust (`75,8` vs `242,6 ms`) · `torch.compile(reduce-overhead)` piégé à `2 724 ms` (`0,28×` vs eager).
> - **EX03 (Formes dynamiques `64` req. & *Graph Breaks*)** : **Rust CUDA `76,1 ms` (`P50 0,89 ms`, `P99 5,68 ms`, `0` recompil.)** devant **Triton `117,4 ms` (`P99 5,61 ms`)** et **PyTorch eager `134,2 ms` (`P99 5,82 ms`)** · tempête de recompilations prouvée pour `torch.compile(dynamic=True)` (`6 298 ms`, `P99 2 502 ms`) et `dynamic=False` (`25 895 ms`, `48` recompilations, `32` graph breaks).
> - **EX04 (Entraînement `8` couches × `50` steps AdamW `< 6 GiB`)** : **`torch.compile (std)` gagne en vitesse (`108,5 ms/step`, `11,40 TFLOP/s`, `1 633 Mo` VRAM, `TTFS 12,3 s`)** devant **Rust CUDA `std+cuGraph` (`114,4 ms`, `TTFS 0,58 s`, `RSS 494 Mo`)** · **`torch.compile (ckpt)` atteint `842 Mo` VRAM (`-56 %` vs eager)** au prix d'un surcoût recalcul de `+18,1 %` (même vitesse qu'eager standard !).

| ID | Exercice | Régime & Cas limites testés | Fiche |
|---|---|---|---|
| **EX01** | Fusion Automatique `torch.compile` (Inductor) vs Kernels Manuels | Chaîne LLM 8 ops (`8192×4096`), *cold compile* vs *warm*, VRAM intermédiaire, tailles impaires | [[Exercices/EX01 - Fusion torch.compile Inductor vs Kernels Manuels\|EX01 - Fusion Inductor]] |
| **EX02** | CUDA Graphs : Capture & Replay de `10 000` Micro-Kernels | Chaîne dépendante `10k` ops (`N=4096`), `cuGraphLaunch` vs launch direct (`2,08 µs`) vs `Triton` (`7,37 µs`) | [[Exercices/EX02 - CUDA Graphs 10k Micro-Kernels\|EX02 - CUDA Graphs 10k]] |
| **EX03** | Formes Dynamiques, *Graph Breaks* & Recompilations (`Dynamic Shapes`) | `64` requêtes hétérogènes (`seq 17→2048`) + *control flow* dynamique, tempête de recompilations, `P99`/`Max` | [[Exercices/EX03 - Formes Dynamiques & Graph Breaks\|EX03 - Dynamic Shapes]] |
| **EX04** | Entraînement Compilé + *Activation Checkpointing* sous `6 GiB` VRAM | Mini-Transformer/ResMLP `8` couches (`50` steps), AOTAutograd+Inductor vs `Rust CUDA` + `CUDA Graphs` | [[Exercices/EX04 - Entrainement Compile & Gradient Checkpointing\|EX04 - Training Compilé]] |

### <span style="color:#14B8A6;">●</span> Série 2 (Piste B) — Systèmes, Réseau & Stockage Asynchrone (`EX05` → `EX08`) — *CPU / OS Linux + Rattle `proved-o3`*

> [!success] Piste B terminée (`4/4` validés bit-à-bit, `27` piles mesurées dont `4/4` binaires Rattle `proved-o3` le `2026-12-26`)
> - **EX05 (`100 000` I/O `4 KiB` `O_DIRECT` `QD=64`)** : **Rust `io_uring (fixed)` `87 822 IOPS` (`343 Mo/s`, `91,1 kIOPS` à `QD=256`, `0,0548 syscalls/op`, `22 %` sys CPU)** vs `Rust pread 16T` (`76 140 IOPS`, `163 %` sys) vs `tokio::fs` (`61 039 IOPS`, `294 %` sys) vs `Python uvloop/asyncio` (`12,2k / 8,5k IOPS`, `7–10×` plus lent). *Découverte formelle* : AnTT (`Signatures.antt`) interdit par théorème `O_DIRECT` (`0x4000`) et `io_uring` en Rattle `proved-o3` (sonde `pread64` *buffered* : `4,15M IOPS` en *page cache*, `2,6 Mo` RAM).
> - **EX06 (Sérialisation `200 000` msgs + `10 %` adversariaux)** : **Rattle `proved-o3` zéro-alloc `7 735 Mo/s` (`54,6M msgs/s`, `3,66 ms`, `58,2 Mo` RAM)** devant **Rust `rkyv` zéro-copie `4 825 Mo/s` (`27,9M msgs/s`, `7,17 ms`)**, `prost` (`460 Mo/s`), `serde_json` (`316 Mo/s`) · côté Python, **`msgspec (MsgPack)`** atteint `1,28M msgs/s` (`156 ms`, `208 Mo`) devant `orjson` (`690k`, `924 Mo` RAM), `protobuf` (`578k`) et `json` (`219k`).
> - **EX07 (Serveur HTTP/1.1 C10K — `10 000` connexions persistantes)** : **Rust `tokio` (4W) `418 145 RPS` (`P99 885 µs`, `5,73 KiB/conn`)** en ping `64 B` · **Rust `monoio` (`io_uring` 4 cœurs)** domine le `POST 16 KiB` (**`1 020 Mo/s`** vs `738 Mo/s` Tokio et `9,8 Mo/s` Python) · **Rattle `proved-o3` (`epoll` 1 thread, 0 `glibc`)** atteint **`153 146 RPS`** (`214,5 Mo/s` POST) avec seulement **`15,5 Mo` RAM (`0,19 KiB/conn` — `30×` moins que Tokio/Monoio, `102×` moins que Granian !)** · **`Granian`** plafonne à **`50 300 RPS`** (`12 %` du débit Tokio, `211,6 Mo` RAM).
> - **EX08 (Broker Streaming `512 MiB` `8×64 MiB`, `4` prod / `4` cons, reprise `CRC32C`)** : **Rust `sendfile + mmap + CRC32C SSE4.2` `12,38 GB/s`** (`40,4 ms`, `-22 %` `%sys` vs `Rust copy` `9,85 GB/s`, `1 928` *minor page faults*) devant **Rattle `proved-o3` `sendfile` `4,17 GB/s`** (**meilleure `P99 = 61,2 µs`** du banc malgré CRC32C logiciel !) et **Python `os.sendfile` `1,65 GB/s`** (`67 062` *page faults*, `P99 685 µs`).

| ID | Exercice | Régime & Cas limites testés | Fiche |
|---|---|---|---|
| **EX05** | Stockage Asynchrone `io_uring` vs Threadpool & Zéro-Copie Disque | `100k` I/O aléatoires `4 KiB` (`256 MiB`, `QD=1..256`), `io_uring` batching vs `tokio::fs` vs `asyncio`, `P99.9` | [[Exercices/EX05 - Stockage Asynchrone io_uring & Zero-Copie\|EX05 - io_uring Disque]] |
| **EX06** | Sérialisation & Zéro-Copie (`JSON` · `Protobuf` · `rkyv`) | `200 000` messages imbriqués + trames *adversariales* UTF-8/tronquées, `orjson`/`msgspec` vs `serde`/`rkyv` | [[Exercices/EX06 - Serialisation & Zero-Copie JSON Protobuf rkyv\|EX06 - Sérialisation]] |
| **EX07** | Serveur HTTP/1.1 & RPC Haute Concurrence (`10 000` Connexions) | `10k` connexions *keep-alive* `loopback`, *backpressure*, `tokio`/`monoio` vs `uvloop`/`granian`, `P99.9` & RAM/conn | [[Exercices/EX07 - Serveur HTTP RPC 10k Connexions\|EX07 - Serveur 10k Conn.]] |
| **EX08** | Broker de Streaming Persistant (`mmap` + `sendfile` + CRC32C) | Journal *append-only* `512 MiB` multi-producteurs/consommateurs, zéro-copie noyau `sendfile`/`splice`, *page faults* | [[Exercices/EX08 - Broker Streaming mmap & sendfile\|EX08 - Streaming sendfile]] |

### <span style="color:#84CC16;">●</span> Série 3 (Piste C) — Inférence LLM Complète Bout-en-Bout (`EX09` → `EX12`) — *GPU (`RTX 3070`) + CPU*

> [!success] Piste C terminée (`4/4` validés bit-à-bit, `28` configurations de piles mesurées le `2026-12-26`)
> - **EX09 (Transformer `12` couches GQA `16Q/4KV`, Prefill `L=1024` + Decode `128` tok)** : **Rust CUDA `cuGraph` `495,5 tok/s` (`TPOT 2,02 ms`, `144,8 GB/s`, `8,84×` vs eager)** devant **PyTorch `CUDAGraph` `337,9 tok/s`** et **Rust CUDA direct `332,1 tok/s`** · en Prefill, `torch.compile` gagne (`TTFT 15,87 ms`, `cold 21,6 s`) mais Inductor désactive les CUDA Graphs sur les mutations `KV-Cache` in-place (`165,1 tok/s` en Decode) · `7/7` piles `100 %` bit-à-bit identiques (`tok_hash=3749634013`).
> - **EX10 (*PagedAttention* & *Continuous Batching*, `32` req. *heavy-tail*, `24` couches, pool `1 200 Mo`)** : **Rust CUDA `PagedAttention` `2 089,1 tok/s` (`TPOT P50 4,79 ms / P99 5,92 ms`, `99,24 %` VRAM utile, ordonnanceur CPU `1,30 µs/iter`, `Max RSS 205 Mo`)** devant **Triton `PagedAttention` `1 372,3 tok/s`** (`P99 17,41 ms`, ordonnanceur Python `53,35 µs/iter` — `41×` plus lent) et **PyTorch contigu paddé `212,0 tok/s`** (plafonné OOM à `6` slots vs `23` en paginé, `47,8 %` VRAM utile seulement) · `3` préemptions / `0` OOM, erreur `2,98e-4`.
> - **EX11 (LLM Quantifié `~352M` params `FP16`/`W8A16`/`Q4_0` + Spéculatif `K=4`)** : **Rust CUDA `Q4_0 + Spec K=4` `1 173,5 tok/s` à `α=0,75` (`1 940,1 tok/s` à `α=0,90`, `9,30 tok/J` soit `11,9×` l'efficacité énergétique de PyTorch FP16 !)** devant **Rust CUDA `Q4_0 + cuGraph` `748,0 tok/s`** (`232,9 Mo` VRAM, `-66 %` vs FP16, `KL = 0,0010`), **`INT8 W8A16` `420,0 tok/s`** (`388,9 Mo`, `KL = 0,0000`) et **`FP16` `306,2 tok/s`** (`681,4 Mo`) · preuve du piège `PyTorch Q4_0` déquantification naïve (`22,2 tok/s`, `2,3×` plus lent que FP16 !) · `11/11` piles validées bit-à-bit.
> - **EX12 (Pipeline Complet BPE `32k` + `256` Decode + Sampling `Top-k/Top-p` GPU vs CPU)** : **Rust natif + BPE Rust + Sampling GPU `290,3 tok/s E2E` (`3,45 ms/tok`, `3,4 %` hors-GPU, `4 B` D2H/tok, démarrage à froid `1 476 ms`, `491 Mo` RAM)** contre **`73,9 tok/s E2E`** en **`PyTorch + BPE Py + Sampling CPU`** (`41,3 %` du temps perdu hors Transformer ! `125 KiB`/tok D2H, `5 949 ms` cold wall) · **`HuggingFace tokenizers` (Rust)** divise le BPE Python par **`45×`** (`60,0 → 1,33 ms`) et le `TTFT E2E` par `2×` (`124,5 → 62,8 ms`) · `6/6` piles `100 %` bit-à-bit identiques (`sha256:123c517340185166`).

| ID | Exercice | Régime & Cas limites testés | Fiche |
|---|---|---|---|
| **EX09** | Transformer Multi-Couches (GQA) : `Prefill` vs `Decode` (`KV-Cache`) | `12` couches (`d=1024`, GQA `16/4`, `FP16`), bascule *Compute-Bound* (`TTFT` `L=1024`) → *Bandwidth/Launch-Bound* (`TPOT` `128` tok) | [[Exercices/EX09 - Transformer Multi-Couches Prefill vs Decode\|EX09 - Prefill vs Decode]] |
| **EX10** | `KV-Cache` Paginé (*PagedAttention*) & *Continuous Batching* | `32` séquences hétérogènes (`64→2048`), pages `16` tokens, fragmentation VRAM proche de `6 GiB`, `tok/s` & `P99` | [[Exercices/EX10 - PagedAttention & Continuous Batching\|EX10 - PagedAttention]] |
| **EX11** | Inférence Quantifiée (`FP16` · `INT8` · `INT4 Q4_0`) & *Speculative Decoding* | Modèle complet `12` couches quantifié + sonde spéculative `K=4` tokens, VRAM réelle, `tok/s`, portabilité `Intel UHD` (`wgpu`) | [[Exercices/EX11 - Inference LLM Quantifiee INT4 & Speculative Decoding\|EX11 - LLM INT4 & Specul.]] |
| **EX12** | Pipeline Complet : Tokenisation BPE + Orchestration + *Sampling* GPU | BPE CPU + `Prefill` + `256` *Decode* + `Top-k/Top-p` : copie `32k` logits D2H vs *sampling* GPU (`4 octets`/token) | [[Exercices/EX12 - Pipeline Complet BPE & Sampling GPU\|EX12 - Pipeline BPE]] |

### <span style="color:#D946EF;">●</span> Série 4 (Piste D) — Moteur de Rendu 3D & Simulation Physique (`EX13` → `EX16`) — *Hybride CPU + GPU (`RTX 3070` CUDA + Windows Vulkan `wgpu`)*

> [!success] Piste D terminée (`4/4` validés, `23` configurations de piles mesurées le `2026-12-26`)
> - **EX13 (*Path Tracing* Monte Carlo & `LBVH` `100k` tris, `1280×720`, `16 spp`, `4` rebonds)** : **Rust CUDA (Megakernel) `523,7 MRays/s` (`152,9 ms`, `build LBVH 4,48 ms`, `PSNR 82,71 dB`, `MAE 1e-6`)** ≈ `CUDA Wavefront` (`520,5 MRays/s`) devant **`Rust / wgpu` Vulkan natif (`345,6 MRays/s`, `PSNR 77,39 dB`, `66 %` de CUDA nu en WGSL portable !)** · `Python / Triton` chute à `39,4 MRays/s` (`13,3×` lent, faute de pile BVH en registres par thread) et `PyTorch eager` s'effondre à `0,38 MRays/s` (**`1 375×`** derrière CUDA, `18,5×` derrière `Rust CPU` `7,04 MRays/s`).
> - **EX14 (Pipeline *GPU-Driven* `100 000` instances, `3` LOD, G-Buffer `1080p`, `120` frames)** : **`Rust / wgpu` Indirect gagne haut la main à `2 819,8 FPS` (`0,355 ms/f`, `P99 0,493 ms`, `CPU 49,2 µs`, `0` readback)** devant `Rust CUDA Compute Raster` (`1 406,7 FPS`, `2,0×` plus lent que le rasteriseur matériel Vulkan !), `Triton` (`1 375,3 FPS`), `wgpu Draw Calls CPU naïf` (`92,8 FPS`, **`30,4×` plus lent**, `161×` plus de CPU) et `Rust CPU` (`16,05 FPS`) · `5/5` piles **bit-exact** sur `7 084 171` instances visibles (`1 128 467–469 px`).
> - **EX15 (Corps Rigides `16 384` Broadphase + Narrowphase + `XPBD` + Friction Coulomb, `960` sous-pas)** : **Rust CUDA `cuGraph` `P50 0,398 / P99 0,428 ms/step` (`39×` sous le budget `60 FPS`, `1,02 %` pénétration, `0 NaN / 0 OOB`)** devant **`Rust / wgpu` (`P50 0,581 / P99 0,782 ms`, bat CUDA eager `P99 2,10 ms` grâce au CommandBuffer unique !)** · **`Rust CPU` (`P99 35,3 ms`, `7,7 Mo`) bat `Python / Triton` (`P99 35,7 ms`, `1 251 Mo`) en latence de queue** · `PyTorch eager` plafonne à `91,9 ms/step` (`492 Mo` VRAM).
> - **EX16 (Fluide `SPH` `262 144` particules + Tissu `XPBD` `128×128`, `100` pas, grille Morton `18 bits`)** : **`Rust / wgpu` Vulkan bat `CUDA` WSL2 (`250,3 MPart·steps/s`, `1,047 ms/step`, `P99 1,34 ms` vs `158,2 MPart·steps/s`, `1,658 ms/step`)** grâce au batching des `50` dispatches sans taxe WDDM · **Preuve Z-order : `Rust CUDA sans reorder` s'effondre de `4,11×` (`38,5 MPart·steps/s`, `6,82 ms/step`)** · `Triton` `12,4 MPart·steps/s` (`21,1 ms`) · `Rust CPU` `3,48` (`75,4 ms`) · `PyTorch eager` `0,53` (`491,6 ms`, **`470×` plus lent que `wgpu`**).

| ID | Exercice | Régime & Cas limites testés | Fiche |
|---|---|---|---|
| **EX13** | Moteur de Rendu 3D : *Path Tracing* Monte Carlo & `LBVH` GPU | Construction `LBVH` (`100k` triangles) + rendu `1280×720` (`4` rebonds, `16` spp), divergence rayons secondaires, `MRays/s`, Dual-GPU | [[Exercices/EX13 - Rendu 3D Path Tracing & LBVH GPU\|EX13 - Path Tracing BVH]] |
| **EX14** | Pipeline Graphique *GPU-Driven* (`Culling` · `LOD` · `DrawIndirect`) | `100 000` instances (`2M` triangles), *frustum culling* + compactage GPU + G-Buffer `1080p` *headless*, 0 *readback*, `P99` `120` frames | [[Exercices/EX14 - Pipeline Graphique GPU-Driven Culling & Rasterisation\|EX14 - GPU-Driven 3D]] |
| **EX15** | Moteur Physique Corps Rigides (`Broadphase` + Collisions + `XPBD`) | `16 384` corps rigides (`240` pas, `4` sous-pas), grille spatiale + *narrowphase* + empilement/friction, budget `< 16,67 ms` (`60 FPS`) | [[Exercices/EX15 - Moteur Physique Corps Rigides Broadphase & XPBD\|EX15 - Corps Rigides XPBD]] |
| **EX16** | Fluide `SPH` (`262 144` Particules) + Couplage Tissu Déformable `XPBD` | *Dam Break* 3D (`262k` particules, hachage + Radix Sort + 27 cellules) + tissu `128×128`, stabilité CFL, `MPart·steps/s`, Dual-GPU | [[Exercices/EX16 - Fluide SPH 262k Particules & Tissu XPBD\|EX16 - Fluide SPH + Tissu]] |

---

## ✅ Plan d'actions

- [x] Créer l'ossature complète du projet `LAB-03` (`Dashboard`, `Base`, `Cartographie & Protocole`, `16` fiches d'exercices)
- [x] Implémenter & exécuter la **Série 1 — Piste A** (`EX01` → `EX04`, `26` piles validées sur `RTX 3070`)
- [x] Implémenter & exécuter la **Série 2 — Piste B** (`EX05` → `EX08`, `27` piles validées bit-à-bit dont `4/4` Rattle `proved-o3`)
- [x] Implémenter & exécuter la **Série 3 — Piste C** (`EX09` → `EX12`, `28` piles validées bit-à-bit sur `RTX 3070`)
- [x] Implémenter & exécuter la **Série 4 — Piste D** (`EX13` → `EX16`, `23` piles validées sur `RTX 3070` CUDA + Windows Vulkan `wgpu`)
- [x] Rédiger la synthèse globale [[03 - Synthese Globale LAB-03|03 - Synthese Globale LAB-03.md]] et mettre à jour le Dashboard Général & la Synthèse Globale du Lab
