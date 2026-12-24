---
type: analyse-projet
projet: LAB-03
titre: Cartographie des 4 Pistes (A, B, C, D), Cas Limites & Protocole LAB-03
date_creation: 2026-12-24
date_maj: 2026-12-24
tags:
  - cat/analyse
  - lab
  - lab03
  - cartographie
  - methodologie
  - benchmark
  - gpu
  - cpu
  - systeme
  - llm
  - rendu-3d
  - physique
---

# 🗺️ LAB-03 — Cartographie des 4 Pistes, Cas Limites & Protocole

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-03]] | [[00 - Dashboard Lab|Dashboard Général du Lab]] | [[01 - Synthese Globale - LAB-01, LAB-01+ & LAB-02|Synthèse Globale LAB-01/01+/02]]

---

## 1. Positionnement : Pourquoi LAB-03 et quelle sollicitation GPU ?

- **LAB-01 & LAB-01+** ont mesuré les **algorithmes CPU isolés** (`Python`, `Python+`, `Rust`, `Rattle`).
- **LAB-02** a mesuré les **kernels GPU élémentaires** (`PyTorch`, `Triton`, `Rust CUDA`, `Rust wgpu`, baseline `Rust CPU`).
- **LAB-03** franchit le cap des **architectures et moteurs complets**, où la performance réelle dépend autant de la **co-exécution CPU ↔ GPU**, du **compilateur de graphes**, du **noyau Linux (`io_uring`, sockets)** et de la **stabilité temps réel (`P99` / `60 FPS`)** que de la vitesse d'un seul kernel.

```mermaid
flowchart TB
    L3["LAB-03 : Systèmes, Moteurs & Architectures Complètes (16 exercices)"]
    L3 --> PA["Piste A — Compilation DL & CUDA Graphs (EX01–EX04 · 100 % GPU)"]
    L3 --> PB["Piste B — Systèmes, Réseau & Stockage Async (EX05–EX08 · 100 % CPU/OS + Rattle bonus)"]
    L3 --> PC["Piste C — Inférence LLM Bout-en-Bout (EX09–EX12 · GPU Intensif + CPU)"]
    L3 --> PD["Piste D — Moteur de Rendu 3D & Physique (EX13–EX16 · Hybride CPU + GPU + Multi-GPU)"]
```

> [!info] Réponse directe sur l'utilisation du GPU
> - **12 exercices sur 16 (`Pistes A, C et D`) sollicitent fortement le GPU** (`NVIDIA RTX A1000 6GB` `sm_86`, plus portabilité `Intel UHD` sur `wgpu` pour les exercices compatibles `EX11`, `EX13`, `EX14`, `EX15`, `EX16`).
> - **4 exercices sur 16 (`Piste B`) sollicitent le CPU + le noyau Linux** (`io_uring`, `mmap`, `sendfile`, sockets haute concurrence, sérialisation) — ce qui permet également de **réintégrer Rattle (`proved-o3`)** sur cette piste dès sa compilation sur Fedora 44.

---

## 2. Environnement matériel & Piles logicielles par piste

### Matériel de référence (`LABHDS001`, Fedora 44 Linux `7.3.x`)
- **CPU** : `Intel Core i7-13700H` (`14` cœurs / `20` threads, AVX2/FMA, `30 GiB` RAM, NVMe).
- **GPU discret** : `NVIDIA RTX A1000 6GB Laptop GPU` (`GA107GLM`, Ampere `sm_86`, `6 GiB` GDDR6, `35 W` TGP, CUDA `13.5`, Vulkan `1.4`).
- **GPU intégré** : `Intel Raptor Lake-P UHD Graphics` (Vulkan `1.4` Mesa, mémoire unifiée — pour les validations portables `wgpu`).

### Piles comparées par piste

| Piste | Piles Python | Piles Rust | Bonus / Option |
|---|---|---|---|
| **Piste A (Compilation DL)** | `PyTorch eager` · `torch.compile` (Inductor) · `PyTorch CUDAGraph` · `Triton` | `Rust CUDA` (`cudarc` + `NVRTC` + `cuGraph`) · `Rust wgpu` *(EX04)* | Mesure séparée `cold_compile_s` vs `warm_ms` |
| **Piste B (Systèmes & I/O)** | `CPython asyncio` · `uvloop` · `orjson` / `msgspec` · `granian` | `Rust tokio` · `Rust monoio` / `io_uring` natif · `serde_json` / `prost` / `rkyv` | **Rattle (`proved-o3`)** syscalls directs sans `glibc` |
| **Piste C (Inférence LLM)** | `PyTorch` (`eager` & `compile`/`CUDAGraph`) · `Triton` (`PagedAttention`, `Q4_0`) | `Rust CPU` (baseline) · `Rust CUDA` (`cuBLAS`+NVRTC+`cuGraph`) · `Rust wgpu` | Portabilité `Intel UHD` en `wgpu` (`EX11`) |
| **Piste D (3D & Physique)** | `Python / Triton` · `PyTorch` *(+ `Numba` CPU)* | `Rust CPU` (ECS/`rayon`) · **`Rust wgpu`** (Vulkan Compute + Render) · `Rust CUDA` | Option à arbitrer : `NVIDIA Warp` ou `Taichi` côté Python |

---

## 3. Protocole de mesure & Métriques dédiées

Chaque piste ajoute ses métriques métier propres aux invariants de mesure du Lab (`5` runs mesurés + `2` warmups, `Max RSS`, `VRAM pic`, télémétrie NVML `°C / W`, validation stricte) :

1. **Piste A — Compilation DL & CUDA Graphs** :
   - `cold_compile_ms` (1ʳᵉ exécution incluant tracing Dynamo + génération Inductor/Triton/PTX) vs `warm_kernel_ms` (régime permanent),
   - `capture_ms` + `ns_per_node` (pour les CUDA Graphs),
   - `P50 / P99 / Max` latence sur formes dynamiques (`EX03`, capturant les pics de recompilation),
   - `vram_peak_mb` et nombre de *graph breaks*.
2. **Piste B — Systèmes, Réseau & Stockage Async** :
   - Débit soutenu (`IOPS`, `Mo/s`, `RPS`, `GB/s`),
   - **Distribution de latence corrigée de la *coordinated omission*** (`P50`, `P95`, `P99`, `P99.9`, `Max` en `µs`),
   - Efficacité noyau (`syscalls/op`, `%user` vs `%sys`, *page faults*, `Max RSS` et octets RAM/connexion).
3. **Piste C — Inférence LLM Bout-en-Bout** :
   - **`TTFT`** (*Time-To-First-Token*, phase `Prefill` *compute-bound*),
   - **`TPOT`** (*Time-Per-Output-Token*, `ms/tok` et `tok/s`, phase `Decode` *bandwidth/launch-bound*),
   - Débit agrégé sous *continuous batching* + taux d'utilisation VRAM (`%` utile vs gaspillé en fragmentation/padding),
   - Surcharge CPU d'orchestration (`BPE` + synchronisation `D2H` vs *sampling* GPU).
4. **Piste D — Moteur de Rendu 3D & Simulation Physique** :
   - **Rendu 3D** : temps de construction `LBVH` (`build_ms`), débit de rayons (`MRays/s`), temps de frame `P50 / P99 / P99.9` (`ms`, objectif **`< 16,67 ms`** pour `60 FPS` ou **`< 8,33 ms`** pour `120 FPS`), nombre de *readbacks* CPU↔GPU (`0` en *GPU-driven*), qualité d'image (`PSNR` / `MAE` sur sortie HDR).
   - **Physique** : temps par pas de simulation (`ms/step`, budget `< 16,67 ms`), débit `MParticules·steps/s` ou `kCorps·steps/s`, **invariants physiques stricts** (pénétration maximale, conservation de la masse/énergie, zéro `NaN`/`Inf`).

---

## 4. Règles de validation & Déterminisme

- **Bit-exact (`FNV-1a 64` / `CRC32C` / comptes exacts)** : `EX05`, `EX06`, `EX07`, `EX08`, comptage d'instances visibles `EX14`, topologie `LBVH` `EX13`, séquence de token IDs `EX12`.
- **Tolérance numérique stricte** :
  - `FP32` : erreur relative max `<= 1e-4` (`EX01`–`EX04`).
  - `FP16` / `INT4` LLM : `100 %` d'accord `argmax` + erreur relative logits `<= 5e-3` (ou divergence KL bornée entre formats de quantification sur `EX11`).
  - **Rendu 3D (`EX13`, `EX14`)** : PRNG déterministe par `(x, y, bounce, spp)` → `PSNR > 45 dB` entre piles GPU et référence CPU.
  - **Physique (`EX15`, `EX16`)** : invariants de stabilité physique + empreinte statistique déterministe (centre de masse, énergie cinétique/potentielle, front d'onde) vérifiés à chaque run.
