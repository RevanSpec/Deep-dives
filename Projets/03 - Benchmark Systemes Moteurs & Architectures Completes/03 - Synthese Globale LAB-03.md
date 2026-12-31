---
type: analyse
titre: Synthèse Globale LAB-03 — Systèmes, Moteurs & Architectures Complètes (EX01 → EX16)
projet: LAB-03
date_creation: 2026-12-26
date_maj: 2026-12-31
tags:
  - cat/analyse
  - lab
  - lab03
  - synthese
  - benchmark
  - gpu
  - cpu
  - systeme
  - llm
  - rendu-3d
  - physique
  - rust
  - rattle
  - rattle-cuda
  - pytorch
  - triton
  - cuda
  - wgpu
---

# 🏗️ Synthèse Globale LAB-03 — Systèmes, Moteurs & Architectures Complètes (`EX01` → `EX16`)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-03]] | [[Synthese - LAB-03 - i5-10600KF + RTX 3070 + 32 Go DDR4|Fiche RTX 3070]] | [[Synthese - LAB-03 - i7-13700H + RTX A1000 + 32 Go DDR5|Fiche RTX A1000]] | [[00 - Dashboard Lab|Dashboard Général du Lab]] | [[01 - Synthese Globale - LAB-01, LAB-01+ & LAB-02|Synthèse Globale du Lab]] | [[02 - Cartographie & Protocole LAB-03|Cartographie & Protocole]]

> [!abstract] Verdict exécutif — `16 / 16` exercices validés (`100 %`) sur **2 machines** : `129` configs sur `RTX 3070` + `133` configs sur `RTX A1000 + Intel UHD` (**`29` modes `Rattle / Rattle-CUDA proved-o3` couvrant `16/16` exercices sur chaque machine**)
> En passant des micro-benchmarks isolés (`LAB-01` & `LAB-02`) aux **architectures systèmes et moteurs complets** (`Compilation DL`, `OS/IO Linux`, `Inférence LLM bout-en-bout`, `Rendu 3D & Physique`), **`LAB-03`** révèle un basculement majeur : **dès qu'un pipeline combine plusieurs couches (CPU + GPU + mémoire + ordonnanceur + I/O), l'avantage de l'écosystème natif (`Rust` / `CUDA` / `wgpu` / `Rattle` / `Rattle-CUDA`) passe d'un léger avantage kernel à un gouffre architectural (`2×` à `1 375×`)**.
> - **Machine 1 — `i5-10600KF + RTX 3070` (`129` configs, WSL2 + Win Vulkan)** : **Rust `12 / 16`** (`7` CUDA · `3` OS · `2` `wgpu`) · **`Rattle / Rattle-CUDA proved-o3` `2 / 16`** (`EX03` `73,6 ms`, `EX06` `7 735 Mo/s` + `EX02` direct `1,80×`, `EX04` `3/4` modes, `EX14` `+4,1 %`, `EX15` `P99 0,420 ms`, `-48` à `-326 Mo` RAM) · **Triton `1 / 16`** (`EX01`) · **`torch.compile` `1 / 16`** (`EX04`).
> - **Machine 2 — `i7-13700H + RTX A1000 + Intel UHD` (`133` configs, Fedora 44 natif)** : **Rust `8 / 16`** (`3` CUDA · `3` OS · `2` `wgpu`) · **`Rattle / Rattle-CUDA proved-o3` `5 / 16`** (**`EX06` `11 850 Mo/s`**, **`EX11` `556,1 tok/s` / `17,06 tok/J`**, **`EX12` `174,2 tok/s E2E` / BPE `0,74 ms`**, **`EX13` `150,5 MRays/s`**, **`EX15` `P50 0,948 ms`** + `-45` à `-320 Mo` RAM sur `25/25` modes GPU) · **Triton `2 / 16`** (`EX01`, `EX09`) · **`torch.compile` `1 / 16`** (`EX04`) + **Dual-GPU `Intel UHD` `4/4`** battant `Triton` sur `RTX A1000` sur `3/4` exos Piste D !

---

## 1. Environnement matériel & Protocole mesuré

- **CPU / OS** : `Intel Core i5-10600KF @ 4.10GHz` (`6C/12T`, suffixe `F` sans iGPU Intel UHD) · WSL2 `Ubuntu-26.04` (`Linux x86_64`) + natif Windows 11 Vulkan pour `Rust / wgpu 31.0.1` sur le même GPU physique.
- **GPU** : `NVIDIA GeForce RTX 3070` (`8 192 MiB GDDR6`, Ampere `sm_86`, driver `621.47`, CUDA `13.5`).
- **Compilateurs & Piles** : `Python 3.14.4` · `PyTorch 2.14.1+cu130` · `Triton 3.8.0` · `Rust 1.100.1` (`WSL2`) & `Rust 1.94.1` (`Windows MSVC wgpu 31.0.1`) · `Rattle proved-o3` (`AnTT` formellement prouvé, `4/4` binaires Piste B + **`12/12` binaires GPU `Rattle-CUDA proved-o3` avec `axioms = ["rcuda_sys"]`, `25` modes validés**).
- **Rigueur** : `5` runs mesurés + `1` warmup (`min(2–3)` sur baselines très lentes), validation numérique stricte (bit-à-bit sur `EX05`–`EX12`, `EX14` ; `PSNR 77–83 dB` sur `EX13` ; `0 NaN / 0 OOB` et cohérence physique `< 1,1 %` pénétration sur `EX15`–`EX16`). Données brutes consolidées dans `Resultats/latest_results.json`.

---

## 2. Tableau maître consolidé des `16` exercices (`EX01` → `EX16`)

| Piste | ID | Exercice | Gagnant absolu | Meilleur score mesuré | 2ᵉ / Challenger notable | Enseignement / Cas limite prouvé | Valid |
|---|---|---|---|---|---|---|---|
| <span style="color:#6366F1;">●</span> **A** | **EX01** | Fusion `torch.compile` vs Manuels | **Python / Triton** *(FP32)* | **`2,39 ms`** (`239,1 GB/s`, `5,40×` eager) | `Rust CUDA` `2,46 ms` FP32 / **`0,80 ms` FP16** · `torch.compile` `3,36 ms` | Inductor réduit la VRAM `2,14×`, mais coûte `5,41 s` à froid (`568` appels pour amortir). | ✅ |
| <span style="color:#6366F1;">●</span> **A** | **EX02** | CUDA Graphs `10k` Micro-Kernels | **Rust / CUDA (`cuGraph`)** | **`985 ns/node`** (`9,85 ms`, `77,1×` eager) | `Triton + CUDAGraph` `10,77 ms` · `CUDA direct` `206 ms` | `cuGraph` efface `20,9×` d'overhead ; `torch.compile(reduce-overhead)` piégé à `2 724 ms`. | ✅ |
| <span style="color:#6366F1;">●</span> **A** | **EX03** | Formes Dynamiques & *Graph Breaks* | **`Rattle-CUDA` (`proved-o3`)** | **`73,6 ms` tot.** (`P50 0,79 / P99 6,17 ms`) | `Rust CUDA` `76,1 ms` (`P99 5,68 ms`) · `Triton` `117,4 ms` | **`Rattle-CUDA` gagne avec `0` recompil.** (`-48 Mo` RAM) ; tempête `torch.compile` : `dynamic=True` `6 298 ms`, `static` `25 895 ms` (`48` recomp.). | ✅ |
| <span style="color:#6366F1;">●</span> **A** | **EX04** | Training Compilé + *Checkpointing* | **`torch.compile` (std)** | **`108,5 ms/step`** (`11,40 TFLOP/s`) | `Rust CUDA cuGraph` `114,4 ms` (`TTFS 0,58 s` vs `12,3 s`) | `torch.compile (ckpt)` tombe à **`842 Mo` VRAM (`-56 %`)** au prix de `+18,1 %` recalcul. | ✅ |
| <span style="color:#14B8A6;">●</span> **B** | **EX05** | Stockage Async `io_uring` `O_DIRECT` | **Rust `io_uring` (fixed)** | **`87 822 IOPS`** (`343 Mo/s`, `0,055` sysc/op) | `Rust pread 16T` `76,1k` (`163 %` sys) · `tokio::fs` `61,0k` (`294 %` sys) | `io_uring` divise le CPU noyau par `7–13×` (`22 %` sys) ; `AnTT` interdit `O_DIRECT` en Rattle. | ✅ |
| <span style="color:#14B8A6;">●</span> **B** | **EX06** | Sérialisation Zéro-Copie (`200k` msgs) | **Rattle `proved-o3`** | **`7 735 Mo/s`** (`54,6M msgs/s`, `3,66 ms`) | `Rust rkyv` `4 825 Mo/s` (`27,9M`) · `Python msgspec` `1,28M` | Zéro-alloc/zéro-copie écrase JSON (`24×` vs `serde_json`, `250×` vs `json` stdlib), `20k` attaques rejetées. | ✅ |
| <span style="color:#14B8A6;">●</span> **B** | **EX07** | Serveur HTTP/1.1 C10K (`10k` conn.) | **Rust `tokio` (4W)** | **`418 145 RPS`** (`P99 885 µs`, `5,7 KiB/c`) | `monoio` **`1 020 Mo/s` POST** · **Rattle `153k RPS` (`0,19 KiB/c` !)** | `Granian` plafonne à `50,3k RPS` (`212 Mo` RAM) ; Rattle consomme `102×` moins par connexion. | ✅ |
| <span style="color:#14B8A6;">●</span> **B** | **EX08** | Broker Streaming `mmap` + `sendfile` | **Rust `sendfile + mmap`** | **`12,38 GB/s`** (`40,4 ms`, `-22 %` `%sys`) | `Rust copy` `9,85 GB/s` · **Rattle `4,17 GB/s` (`P99 61,2 µs` !)** | `Python sendfile` plafonne à `1,65 GB/s` (`67k` *page faults*, `P99 685 µs`). | ✅ |
| <span style="color:#84CC16;">●</span> **C** | **EX09** | Transformer `12`L `Prefill` vs `Decode` | **Rust / CUDA (`cuGraph`)** | **`495,5 tok/s`** (`TPOT 2,02 ms`, `8,84×` eager) | `PyTorch CUDAGraph` `337,9 tok/s` · `torch.compile` **`15,87 ms` TTFT** | Bascule *Compute-Bound* → *Bandwidth/Launch-Bound* ; Inductor bloque CUDA Graphs sur `KV-Cache` in-place. | ✅ |
| <span style="color:#84CC16;">●</span> **C** | **EX10** | *PagedAttention* & *Continuous Batch.* | **Rust / CUDA Paged** | **`2 089,1 tok/s`** (`P99 5,92 ms`, `99,2 %` VRAM) | `Triton Paged` `1 372,3 tok/s` (`P99 17,4 ms`, sched `53,4 µs`) | Contigu paddé OOM à `6` slots (`212 tok/s`, `47,8 %` VRAM) vs `23` slots / `0 OOM` en paginé ; sched Rust `41×` plus vite. | ✅ |
| <span style="color:#84CC16;">●</span> **C** | **EX11** | LLM Quantifié `INT4` & Spéculatif `K=4` | **Rust / CUDA `Q4_0+Spec`** | **`1 173,5 tok/s`** (`α=0,75` · `1 940` à `0,90`) | `Rust Q4_0+cuGraph` **`748,0 tok/s` (`233 Mo`, `-66 %`)** · `Triton` `617` | `9,30 tok/J` (`11,9×` PyTorch FP16) ; piège `PyTorch Q4_0` déquant naïf (`22,2 tok/s`, `2,3×` sous FP16 !). | ✅ |
| <span style="color:#84CC16;">●</span> **C** | **EX12** | Pipeline Complet BPE `32k` + Sampling | **Rust natif + Samp. GPU** | **`290,3 tok/s E2E`** (`3,45 ms/tok`, `3,4 %` CPU) | `PyTorch + HF BPE + GPU` `197,3 tok/s` · `PyTorch CPU samp` `73,9` | `PyTorch CPU sampling` gaspille **`41,3 %` hors-GPU** (`125 KiB`/tok D2H vs `4 B`) ; `HF tokenizers` Rust `45×` plus rapide que BPE Python. | ✅ |
| <span style="color:#D946EF;">●</span> **D** | **EX13** | Path Tracing Monte Carlo & `LBVH` `100k` | **Rust / CUDA (Mega)** | **`523,7 MRays/s`** (`152,9 ms` @ `16 spp`) | `CUDA WF` `520,5` · **`Rust wgpu` `345,6`** (`66 %` CUDA) · `Triton` `39,4` | `PSNR 77–83 dB` (`MAE ≤ 2e-6`) ; Triton `13,3×` lent sans pile BVH en registres ; `PyTorch eager` `0,38 MRays/s` (**`1 375×` lent**). | ✅ |
| <span style="color:#D946EF;">●</span> **D** | **EX14** | Pipeline Graphique *GPU-Driven* `100k` | **Rust / `wgpu` Indirect** | **`2 819,8 FPS`** (`0,355 ms`, `CPU 49,2 µs`) | `CUDA Raster` `1 407 FPS` · `Triton` `1 375` · `wgpu CPU draws` `92,8` | **Vulkan matériel bat CUDA logiciel `2,0×`** et écrase les draw calls CPU **`30,4×`** (`161×` moins de temps CPU), `5/5` LOD bit-exacts. | ✅ |
| <span style="color:#D946EF;">●</span> **D** | **EX15** | Corps Rigides `16 384` Broadphase+`XPBD` | **Rust / CUDA (`cuGraph`)** | **`P50 0,398 / P99 0,428 ms`** (`39×` < `60 FPS`) | **`Rust wgpu` `P99 0,782 ms`** · `CUDA dir.` `2,10` · `Rust CPU` `P99 35,3` | `Rust CPU` (`7,7 Mo`) bat `Triton` (`1 251 Mo`) en `P99` (`35,3` vs `35,7 ms`) ! `PyTorch eager` `91,9 ms/step` (`492 Mo` VRAM). | ✅ |
| <span style="color:#D946EF;">●</span> **D** | **EX16** | Fluide `SPH` `262k` + Tissu `XPBD` `128²` | **Rust / `wgpu` (Vulkan)** | **`250,3 MPart·steps/s`** (`1,047 ms`, `P99 1,34`) | `Rust CUDA SoA` `158,2` (`1,66 ms`) · **`sans reorder` `38,5` (`6,82 ms`)** | **Preuve Z-order : supprimer `0,20 ms` de tri SoA coûte `+5,16 ms` (`4,11×` plus lent !)** ; `wgpu` batché en 1 CommandBuffer bat CUDA WSL2 WDDM ; `PyTorch` `492 ms/step` (`470×`). | ✅ |

---

## 3. Enseignements approfondis par Piste

### 3.1 Piste A — Compilation de Graphes DL & CUDA Graphs (`EX01` → `EX04`)
1. **`torch.compile` (Inductor) est une arme puissante… mais fragile hors du *happy path*** : sur des formes statiques et des graphes propres (`EX01` fusion `-53 %` VRAM / `3,84×`, `EX04` entraînement `108,5 ms/step` et `-56 %` VRAM en *checkpointing*), Inductor rivalise avec ou bat le code CUDA manuel grâce à `cuBLASLt` + fusion automatique. En revanche, dès que les formes varient (`EX03` : `48` recompilations, `P99 = 2 502–2 938 ms`) ou qu'une chaîne comporte des milliers d'ops (`EX02` : `2 724 ms`), la compilation s'effondre.
2. **Les `CUDA Graphs` sont indispensables dès que le temps par kernel tombe sous `20 µs`** : sur `EX02`, `cuGraphLaunch` comprime `10 000` lancements de `206 ms` → **`9,85 ms` (`985 ns/node`)**, et en `EX15` il ramène la latence `P99` d'un moteur physique à `960` sous-pas de `2,10 ms` → **`0,428 ms` (`4,9×` mieux)**.

### 3.2 Piste B — Systèmes, Réseau & Stockage Asynchrone (`EX05` → `EX08`)
1. **La maîtrise des primitives noyau (`io_uring`, `sendfile`, `mmap`, zéro-copie) crée un facteur `5×` à `100×` hors de portée de Python** :
   - Disque (`EX05`) : `io_uring` fixed buffers soumet des lots complets en `0,055` *syscall*/op (`22 %` CPU noyau) là où `tokio::fs` (`spawn_blocking`) brûle `294 %` CPU et `Python asyncio` plafonne `10×` plus bas (`8,5k` vs `87,8k IOPS`).
   - Réseau C10K (`EX07`) : `Rust tokio` (`418k RPS`) et `monoio` (`1 020 Mo/s` POST `16 KiB`) surclassent `Python uvloop` (`60k RPS`) et même **`Granian`** (`50,3k RPS` — preuve que le passage de frontière ASGI Python/Rust plafonne la charge utile malgré un cœur Rust !).
2. **Rattle `proved-o3` brille en systèmes purs… et révèle le vrai périmètre de la preuve formelle `AnTT`** :
   - Triomphe spectaculaire sur `EX06` (**`7 735 Mo/s`**, `1,6×` devant `Rust rkyv`), sobriété stupéfiante sur `EX07` C10K (**`153k RPS` mono-thread pour `15,5 Mo` RAM = `0,19 KiB/connexion`**) et meilleure `P99` du banc sur `EX08` (`61,2 µs`).
   - Découverte fondamentale sur `EX05` : le modèle formel noyau `Signatures.antt` interdit par construction `O_DIRECT` (`0x4000`) et `io_uring` (non encore modélisés dans la théorie de preuve) — illustrant concrètement la frontière entre **sûreté prouvée** et **accès complet aux syscalls récents de Linux**.

### 3.3 Piste C — Inférence LLM Bout-en-Bout (`EX09` → `EX12`)
1. **Le service LLM moderne est un système hybride CPU + Mémoire + GPU, pas un simple `matmul`** :
   - **Decode (`EX09`)** : `Rust CUDA cuGraph` (`495,5 tok/s`) écrase `PyTorch eager` (`56,0 tok/s`, `8,84×`) et même `torch.compile` (`165,1 tok/s`), car Inductor renonce aux CUDA Graphs dès qu'un `KV-Cache` est muté *in-place*.
   - **Pagination (`EX10`)** : *PagedAttention* fait bondir l'occupation VRAM utile de `47,8 %` → **`99,24 %`** (`6` slots OOM → `23` slots concurrents, `212` → **`2 089 tok/s`**, `9,85×`), et l'ordonnanceur CPU Rust (`1,30 µs/iter`) est **`41×` plus rapide** que Python (`53,35 µs`), divisant la latence `P99` par `3×` (`5,92` vs `17,41 ms`).
   - **Quantification + Spéculatif (`EX11`)** : la décompression `Q4_0` *on-the-fly* en registres réduit la VRAM de **`-66 %`** (`681 → 233 Mo`) et multiplie le débit par `2,44×` (`306 → 748 tok/s` en `cuGraph`), puis le décodage spéculatif `K=4` pousse à **`1 173,5 tok/s`** (`α=0,75`) et **`1 940,1 tok/s`** (`α=0,90`, **`9,30 tok/J`** = **`11,9×`** l'efficacité énergétique de `PyTorch FP16` !).
   - **Bout-en-bout (`EX12`)** : en `PyTorch` naïf avec *sampling* CPU (`125 KiB`/token D2H), **`41,3 %` du temps total est perdu hors du Transformer** (`73,9 tok/s`), contre **`3,4 %`** en `Rust natif + BPE Rust + Sampling GPU` (**`290,3 tok/s E2E`**, `4 B`/tok D2H).

### 3.4 Piste D — Rendu 3D & Simulation Physique Temps Réel (`EX13` → `EX16`)
1. **`Rust / wgpu` (Vulkan matériel) sort grand révélé de la Piste D (`2` victoires absolues + `2` podiums)** :
   - Sur **`EX14`**, le pipeline *GPU-Driven* natif (`Compute Culling` → `draw_indexed_indirect`, `0` readback) atteint **`2 820 FPS`** (`0,355 ms/f`, `49,2 µs` CPU) — **`2,0×` plus rapide** que le rasteriseur logiciel CUDA (`1 407 FPS`) grâce aux unités matérielles ROP/Rasterizer de la RTX 3070, et **`30,4×` plus rapide** que les *draw calls* CPU naïfs (`92,8 FPS`).
   - Sur **`EX16`** (`262 144` particules SPH + tissu XPBD `128×128`), `Rust / wgpu` natif Windows bat même `Rust / CUDA` sous WSL2 (**`250,3` vs `158,2 MPart·steps/s`**, `1,047` vs `1,658 ms/step`) parce qu'il soumet les `50` *dispatches* du pas dans **un seul `CommandBuffer` Vulkan** sans subir la latence WDDM WSL2 des `40` micro-kernels tissu !
   - Sur **`EX13`**, `Rust / wgpu` livre **`345,6 MRays/s`** (`66 %` de `Rust CUDA` `523,7 MRays/s`, `PSNR 77,39 dB`) en WGSL 100 % portable.
2. **Les limites structurelles des DSL DL (`PyTorch` & `Triton`) explosent en 3D et physique irrégulière** :
   - **`PyTorch eager`** s'effondre littéralement : **`0,38 MRays/s`** en Path Tracing (`1 375×` derrière CUDA, `18,5×` derrière `Rust CPU`), **`91,9 ms/step`** en XPBD (`231×` derrière `cuGraph`, `492 Mo` VRAM), **`491,6 ms/step`** en SPH (`470×` derrière `wgpu`).
   - **`Python / Triton`** montre exactement ses frontières : excellent en calcul régulier (`1 375 FPS` `EX14`), il perd **`13,3×`** sur la traversée `LBVH` (`EX13`, `39,4 MRays/s` faute de pile en registres par thread) et échoue au budget `60 FPS P99` sur `EX15` (`35,7 ms`, derrière **`Rust CPU` `35,3 ms`** !) et `EX16` (`68,8 ms`) sous le poids de l'orchestration Python par pas.
3. **La localité mémoire Morton Z-order vaut un facteur `4,11×` sur GPU (`EX16`)** : désactiver uniquement le réordonnancement SoA (`0,20 ms`) tout en gardant exactement la même physique SPH fait passer le temps par pas de **`1,658 ms` → `6,818 ms`** (`158,2 → 38,5 MPart·steps/s`).

---

### 3.5 Retour complet de `Rattle-CUDA (proved-o3)` sur les `12` exercices GPU (`25` modes) — Confirmé sur les `2` machines
Grâce au portage `rcuda_sys` (Driver API + `cuBLAS` + `.ptx` AOT `sm_86`, `axioms = ["rcuda_sys"]`) issu de `LAB-05`, **Rattle couvre `16/16` exercices de `LAB-03` sur les DEUX machines** (`25/25` modes GPU validés à chaque fois, dont le SHA-256 bit-exact `123c517340185166` sur `EX12`, les comptes LOD bit-exacts sur `EX14`, et `5/5` modes `EX11`) :
- **Sur `i5-10600KF + RTX 3070` (WSL2)** : **#1 absolu sur `EX03`** (`73,6 ms`), **`1,80×`** sur `EX02` direct (`11,4` vs `20,5 µs/node`), bat `Rust/CUDA` sur **`3/4` modes `EX04`**, **`+4,1 %` sur `EX14`**, et **meilleur `P99` sur `EX15`** (`0,420` vs `0,428 ms`), en maintenant `91–97 %` du débit sur les moteurs LLM/3D lourds (`-48` à `-326 Mo` RAM).
- **Sur `i7-13700H + RTX A1000` (Fedora 44 natif)** : la suppression de WDDM/WSL2 propulse **`Rattle / Rattle-CUDA` à `5 / 16` victoires globales** : **`EX06`** (`11 850 Mo/s`), **`EX11` `Q4_0+Spec`** (**`556,1 tok/s`**, **`17,06 tok/J`** à `32,6 W` !), **`EX12`** (**`174,2 tok/s E2E`**, BPE Rattle `0,74 ms` vs `2,51 ms` Rust), **`EX13` Path Tracing** (**`150,5 MRays/s`** Wavefront, `build LBVH 2,34 ms`) et **`EX15` XPBD** (**`P50 0,948 ms`**) — tout en battant aussi `Rust/CUDA` sur `EX09` (`276,15` vs `276,06 tok/s`, **`-285` à `-320 Mo` RAM**) et `EX14` (`775,9` vs `773,8 FPS`) et en économisant **`-45` à `-320 Mo`** de RAM hôte sur `25/25` modes !

---

## 4. Répartition visuelle des victoires LAB-03 par pile (`RTX 3070` vs `RTX A1000`)

```mermaid
xychart-beta
    title "Victoires absolues sur les 16 exercices complets de LAB-03 (RTX 3070 vs RTX A1000)"
    x-axis ["Rust CUDA", "Rust CPU/OS", "Rust wgpu", "Rattle/CUDA", "Python Triton", "PyTorch compile"]
    y-axis "Nombre de victoires (sur 16)" 0 --> 10
    bar [7, 3, 2, 2, 1, 1]
    bar [3, 3, 2, 5, 2, 1]
```
*(Barres 1 = `i5-10600KF + RTX 3070` WSL2 · Barres 2 = `i7-13700H + RTX A1000` Fedora 44 natif.)*

---

## 5. Guide de décision issu de `LAB-03`

| Architecture complète à bâtir | Pile n° 1 recommandée | Alternative pertinente | Piège mesuré à éviter |
|---|---|---|---|
| **Entraînement DL statique & prototypage** | **`PyTorch` + `torch.compile` (+ *ckpt*)** | `Rust CUDA` / `Rattle-CUDA` *(si TTFS `< 1 s` critique)* | `torch.compile` sur formes dynamiques (`EX03` `P99 2,9 s`) |
| **Moteur d'inférence LLM production** | **`Rust / CUDA`** ou **`Rattle-CUDA` (`proved-o3`)** (`PagedAttention` + `Q4_0` + `cuGraph` + `BPE` + `Sampling GPU`) | `Triton` + `HF tokenizers` (Rust) | Déquantification naïve `Q4_0` (`EX11` `22 tok/s`) & sampling CPU (`EX12` `41–77 %` hors-GPU) |
| **Stockage NVMe, Broker & Serveur C10K** | **`Rust`** (`io_uring` / `tokio` / `monoio` / `sendfile` / `rkyv`) | **`Rattle proved-o3`** *(sérialisation ultra-rapide & RAM `0,19 KiB/conn`)* | `tokio::fs` sur I/O aléatoires intensives (`294 %` sys) · `ASGI Python` sur C10K (`50k` vs `418k RPS`) |
| **Moteur 3D GPU-Driven & Fluide/Physique portable** | **`Rust / wgpu`** (`Vulkan` Indirect / Compute batché) | **`Rust / CUDA` (`cuGraph`)** *(si Ray Tracing pur ou NVIDIA exclusif)* | Draw calls CPU (`EX14` `30×` lent) · Omettre le tri SoA Z-order (`EX16` `4,1×` lent) · `PyTorch` en 3D (`470–1375×` lent) |
