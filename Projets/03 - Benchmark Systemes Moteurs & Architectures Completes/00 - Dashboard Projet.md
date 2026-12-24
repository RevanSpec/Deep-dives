---
type: projet-lab
id: LAB-03
titre: Benchmark Systèmes, Moteurs & Architectures Complètes (DL, OS/IO, LLM, 3D & Physique)
statut: a-faire
priorite: haute
categorie: systemes-moteurs
avancement: 0
date_creation: 2026-12-24
date_maj: 2026-12-24
resume: Banc hybride CPU + GPU + OS en 4 pistes (16 exercices) — Piste A Compilation de graphes DL (torch.compile & CUDA Graphs, GPU), Piste B Systèmes/Réseau/Stockage asynchrone (io_uring, zéro-copie, HTTP/RPC, CPU/OS + Rattle bonus), Piste C Inférence LLM bout-en-bout (KV-Cache, PagedAttention, INT4, BPE, GPU+CPU), Piste D Moteur de rendu 3D (Path Tracing BVH, GPU-Driven) & Moteur physique (Corps rigides XPBD, Fluide SPH, GPU+CPU).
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

← Retour au [[00 - Dashboard Lab|Dashboard Général du Lab]] | [[01 - Synthese Globale - LAB-01, LAB-01+ & LAB-02|Synthèse Globale LAB-01/01+/02]] | [[02 - Cartographie & Protocole LAB-03|02 - Cartographie & Protocole LAB-03]]

> [!abstract] Objectif du projet & Sollicitation GPU
> Après avoir évalué les algorithmes CPU (`LAB-01` & `LAB-01+`) puis les kernels GPU isolés (`LAB-02`), **LAB-03** passe à l'échelle des **moteurs et architectures complètes** où interagissent **GPU, CPU, mémoire hôte/VRAM et noyau Linux**.
> - **Sollicitation GPU** : **Oui — 3 pistes sur 4 (`A`, `C`, `D` — 12 exercices sur 16) sollicitent fortement le GPU** (`NVIDIA RTX A1000 6GB` + portabilité `Intel UHD` en `wgpu`), le plus souvent en **co-exécution hybride CPU ↔ GPU** (tokenisation, *batching*, *BVH*, *culling*, boucles `60 FPS`).
> - **Sollicitation CPU / OS (`Piste B`, 4 exercices)** : pousse le noyau Linux (`io_uring`, zéro-copie, `10 000` connexions réseau, sérialisation) et permet de **réintégrer Rattle (`proved-o3`)** en bonus dès sa compilation sur Fedora 44.

---

## 🏆 Vue dynamique des 16 exercices (Obsidian Base)

![[01 - Exercices.base]]

---

## 🗺️ Vue synthétique des 4 Pistes (`EX01` → `EX16`)

| Piste / Série | Exos | Sollicitation matériel | Piles principales visées | Métriques clés | Statut |
|---|---:|---|---|---|---|
| <span style="color:#6366F1;">●</span> **S1 — Piste A : Compilation DL & CUDA Graphs** (`EX01`–`EX04`) | 4 | **100 % GPU** (`RTX A1000`) | `PyTorch eager` · `torch.compile` · `CUDA Graphs` · `Triton` · `Rust CUDA` · `Rust wgpu` | `kernel_ms`, `cold_compile_s`, `ns/node`, `P99`, `VRAM` | 🟡 Spécifié (`0/4`) |
| <span style="color:#14B8A6;">●</span> **S2 — Piste B : Systèmes, Réseau & Stockage Async** (`EX05`–`EX08`) | 4 | **100 % CPU / OS Linux** (`i7-13700H`) | `Rust` (`io_uring`/`tokio`/`monoio`/`rkyv`) · `Python` (`asyncio`/`uvloop`/`orjson`/`granian`) · **`Rattle`** *(bonus)* | `IOPS`, `RPS`, `Mo/s`, `P99`/`P99.9`, `syscalls/op`, `Max RSS` | 🟡 Spécifié (`0/4`) |
| <span style="color:#84CC16;">●</span> **S3 — Piste C : Inférence LLM Bout-en-Bout** (`EX09`–`EX12`) | 4 | **GPU Intensif + CPU** (`RTX A1000` + `Intel UHD`) | `Rust CPU` · `PyTorch` (`eager` & `compile`) · `Triton` · `Rust CUDA` · `Rust wgpu` | `TTFT (ms)`, `TPOT (tok/s)`, `VRAM`, `GB/s`, `P99` | 🟡 Spécifié (`0/4`) |
| <span style="color:#D946EF;">●</span> **S4 — Piste D : Rendu 3D & Simulation Physique** (`EX13`–`EX16`) | 4 | **Hybride CPU + GPU** (`RTX A1000` + `Intel UHD`) | `Rust CPU` · **`Rust wgpu`** (Vulkan Compute/Render) · `Rust CUDA` · `Python Triton` · `PyTorch` *(+ `Taichi`/`Warp` en option)* | `MRays/s`, `FPS` (`P99` `< 16,67 ms`), `MPart·steps/s`, `PSNR` | 🟡 Spécifié (`0/4`) |

---

## 📑 Catalogue complet des 16 exercices (`EX01` → `EX16`)

> [!important] Documentation de référence & Couleurs Graphe Obsidian
> - 🗺️ **[[02 - Cartographie & Protocole LAB-03|02 - Cartographie des 4 Pistes, Cas Limites & Protocole LAB-03]]**
> - 🎨 **Couleurs Graphe dédiées** (`.obsidian/graph.json`) : <span style="color:#6366F1;">●</span> Indigo `#6366F1` (`#exo/lab03-piste-a`) · <span style="color:#14B8A6;">●</span> Turquoise `#14B8A6` (`#exo/lab03-piste-b`) · <span style="color:#84CC16;">●</span> Vert Lime `#84CC16` (`#exo/lab03-piste-c`) · <span style="color:#D946EF;">●</span> Fuchsia `#D946EF` (`#exo/lab03-piste-d`).

### <span style="color:#6366F1;">●</span> Série 1 (Piste A) — Compilation de Graphes DL & CUDA Graphs (`EX01` → `EX04`) — *GPU*

| ID | Exercice | Régime & Cas limites testés | Fiche |
|---|---|---|---|
| **EX01** | Fusion Automatique `torch.compile` (Inductor) vs Kernels Manuels | Chaîne LLM 8 ops (`8192×4096`), *cold compile* vs *warm*, VRAM intermédiaire, tailles impaires | [[Exercices/EX01 - Fusion torch.compile Inductor vs Kernels Manuels\|EX01 - Fusion Inductor]] |
| **EX02** | CUDA Graphs : Capture & Replay de `10 000` Micro-Kernels | Chaîne dépendante `10k` ops (`N=4096`), `cuGraphLaunch` vs launch direct (`2,08 µs`) vs `Triton` (`7,37 µs`) | [[Exercices/EX02 - CUDA Graphs 10k Micro-Kernels\|EX02 - CUDA Graphs 10k]] |
| **EX03** | Formes Dynamiques, *Graph Breaks* & Recompilations (`Dynamic Shapes`) | `64` requêtes hétérogènes (`seq 17→2048`) + *control flow* dynamique, tempête de recompilations, `P99`/`Max` | [[Exercices/EX03 - Formes Dynamiques & Graph Breaks\|EX03 - Dynamic Shapes]] |
| **EX04** | Entraînement Compilé + *Activation Checkpointing* sous `6 GiB` VRAM | Mini-Transformer/ResMLP `8` couches (`50` steps), AOTAutograd+Inductor vs `Rust CUDA` + `CUDA Graphs` | [[Exercices/EX04 - Entrainement Compile & Gradient Checkpointing\|EX04 - Training Compilé]] |

### <span style="color:#14B8A6;">●</span> Série 2 (Piste B) — Systèmes, Réseau & Stockage Asynchrone (`EX05` → `EX08`) — *CPU / OS Linux*

| ID | Exercice | Régime & Cas limites testés | Fiche |
|---|---|---|---|
| **EX05** | Stockage Asynchrone `io_uring` vs Threadpool & Zéro-Copie Disque | `100k` I/O aléatoires `4 KiB` (`256 MiB`, `QD=1..256`), `io_uring` batching vs `tokio::fs` vs `asyncio`, `P99.9` | [[Exercices/EX05 - Stockage Asynchrone io_uring & Zero-Copie\|EX05 - io_uring Disque]] |
| **EX06** | Sérialisation & Zéro-Copie (`JSON` · `Protobuf` · `rkyv`) | `200 000` messages imbriqués + trames *adversariales* UTF-8/tronquées, `orjson`/`msgspec` vs `serde`/`rkyv` | [[Exercices/EX06 - Serialisation & Zero-Copie JSON Protobuf rkyv\|EX06 - Sérialisation]] |
| **EX07** | Serveur HTTP/1.1 & RPC Haute Concurrence (`10 000` Connexions) | `10k` connexions *keep-alive* `loopback`, *backpressure*, `tokio`/`monoio` vs `uvloop`/`granian`, `P99.9` & RAM/conn | [[Exercices/EX07 - Serveur HTTP RPC 10k Connexions\|EX07 - Serveur 10k Conn.]] |
| **EX08** | Broker de Streaming Persistant (`mmap` + `sendfile` + CRC32C) | Journal *append-only* `512 MiB` multi-producteurs/consommateurs, zéro-copie noyau `sendfile`/`splice`, *page faults* | [[Exercices/EX08 - Broker Streaming mmap & sendfile\|EX08 - Streaming sendfile]] |

### <span style="color:#84CC16;">●</span> Série 3 (Piste C) — Inférence LLM Complète Bout-en-Bout (`EX09` → `EX12`) — *GPU + CPU*

| ID | Exercice | Régime & Cas limites testés | Fiche |
|---|---|---|---|
| **EX09** | Transformer Multi-Couches (GQA) : `Prefill` vs `Decode` (`KV-Cache`) | `12` couches (`d=1024`, GQA `16/4`, `FP16`), bascule *Compute-Bound* (`TTFT` `L=1024`) → *Bandwidth/Launch-Bound* (`TPOT` `128` tok) | [[Exercices/EX09 - Transformer Multi-Couches Prefill vs Decode\|EX09 - Prefill vs Decode]] |
| **EX10** | `KV-Cache` Paginé (*PagedAttention*) & *Continuous Batching* | `32` séquences hétérogènes (`64→2048`), pages `16` tokens, fragmentation VRAM proche de `6 GiB`, `tok/s` & `P99` | [[Exercices/EX10 - PagedAttention & Continuous Batching\|EX10 - PagedAttention]] |
| **EX11** | Inférence Quantifiée (`FP16` · `INT8` · `INT4 Q4_0`) & *Speculative Decoding* | Modèle complet `12` couches quantifié + sonde spéculative `K=4` tokens, VRAM réelle, `tok/s`, portabilité `Intel UHD` (`wgpu`) | [[Exercices/EX11 - Inference LLM Quantifiee INT4 & Speculative Decoding\|EX11 - LLM INT4 & Specul.]] |
| **EX12** | Pipeline Complet : Tokenisation BPE + Orchestration + *Sampling* GPU | BPE CPU + `Prefill` + `256` *Decode* + `Top-k/Top-p` : copie `32k` logits D2H vs *sampling* GPU (`4 octets`/token) | [[Exercices/EX12 - Pipeline Complet BPE & Sampling GPU\|EX12 - Pipeline BPE]] |

### <span style="color:#D946EF;">●</span> Série 4 (Piste D) — Moteur de Rendu 3D & Simulation Physique (`EX13` → `EX16`) — *Hybride CPU + GPU*

| ID | Exercice | Régime & Cas limites testés | Fiche |
|---|---|---|---|
| **EX13** | Moteur de Rendu 3D : *Path Tracing* Monte Carlo & `LBVH` GPU | Construction `LBVH` (`100k` triangles) + rendu `1280×720` (`4` rebonds, `16` spp), divergence rayons secondaires, `MRays/s`, Dual-GPU | [[Exercices/EX13 - Rendu 3D Path Tracing & LBVH GPU\|EX13 - Path Tracing BVH]] |
| **EX14** | Pipeline Graphique *GPU-Driven* (`Culling` · `LOD` · `DrawIndirect`) | `100 000` instances (`2M` triangles), *frustum culling* + compactage GPU + G-Buffer `1080p` *headless*, 0 *readback*, `P99` `120` frames | [[Exercices/EX14 - Pipeline Graphique GPU-Driven Culling & Rasterisation\|EX14 - GPU-Driven 3D]] |
| **EX15** | Moteur Physique Corps Rigides (`Broadphase` + Collisions + `XPBD`) | `16 384` corps rigides (`240` pas, `4` sous-pas), grille spatiale + *narrowphase* + empilement/friction, budget `< 16,67 ms` (`60 FPS`) | [[Exercices/EX15 - Moteur Physique Corps Rigides Broadphase & XPBD\|EX15 - Corps Rigides XPBD]] |
| **EX16** | Fluide `SPH` (`262 144` Particules) + Couplage Tissu Déformable `XPBD` | *Dam Break* 3D (`262k` particules, hachage + Radix Sort + 27 cellules) + tissu `128×128`, stabilité CFL, `MPart·steps/s`, Dual-GPU | [[Exercices/EX16 - Fluide SPH 262k Particules & Tissu XPBD\|EX16 - Fluide SPH + Tissu]] |

---

## ✅ Plan d'actions

- [x] Créer l'ossature complète du projet `LAB-03` (`Dashboard`, `Base`, `Cartographie & Protocole`, `16` fiches d'exercices)
- [ ] Valider le périmètre et les dépendances Python/Rust supplémentaires (ex. `io_uring`, `uvloop`, `granian`, `orjson`, `rkyv`, option `Taichi`/`Warp` en Piste D)
- [ ] Implémenter & exécuter la **Série 1 — Piste A** (`EX01` → `EX04`)
- [ ] Implémenter & exécuter la **Série 2 — Piste B** (`EX05` → `EX08`) *(+ intégration Rattle si bootstrappé)*
- [ ] Implémenter & exécuter la **Série 3 — Piste C** (`EX09` → `EX12`)
- [ ] Implémenter & exécuter la **Série 4 — Piste D** (`EX13` → `EX16`)
- [ ] Rédiger la synthèse globale `03 - Synthese Globale LAB-03.md` et mettre à jour le Dashboard Général
