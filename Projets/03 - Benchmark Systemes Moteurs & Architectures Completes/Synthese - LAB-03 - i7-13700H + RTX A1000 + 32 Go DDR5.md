---
type: analyse-machine
projet: LAB-03
machine: i7-13700H + RTX A1000 + 32 Go DDR5
cpu: 13th Gen Intel Core i7-13700H (14C/20T, AVX2/FMA)
gpu: NVIDIA RTX A1000 6GB Laptop GPU (sm_86, 35 W TGP) + Intel UHD (RPL-P)
ram: 32 Go DDR5
os: Fedora 44 Linux natif (x86_64)
statut: a-faire
date_mesure: "—"
date_maj: 2026-12-27
donnees_json: Resultats/results_i7_13700h_rtx_a1000.json
tags:
  - cat/analyse
  - lab
  - lab03
  - synthese-machine
  - machine/i7-13700h-rtxa1000
---

# 💻 Synthèse LAB-03 — `i7-13700H + RTX A1000 + 32 Go DDR5`

← [[00 - Dashboard Projet|Dashboard LAB-03]] | [[Synthese - LAB-03 - i5-10600KF + RTX 3070 + 32 Go DDR4|Comparer avec i5-10600KF + RTX 3070]] | [[03 - Synthese Globale LAB-03|Synthèse Globale LAB-03]] | [[00 - Dashboard Lab|Dashboard Lab]]

> [!todo] Campagne en attente d'exécution sur le portable `i7-13700H + RTX A1000 + 32 Go DDR5` (Fedora 44)
> - **Configuration matérielle cible** : `13th Gen Intel Core i7-13700H` (`14C/20T`) · **`NVIDIA RTX A1000 6GB Laptop GPU`** (`sm_86`, `35 W` TGP, `6 GiB` VRAM) + **`Intel UHD (RPL-P)`** (Dual-GPU) · `32 Go DDR5` · **Fedora 44 Linux natif** (NVMe direct sans VHDX WSL2, Vulkan Linux natif sans WDDM).
> - **Statut** : 🟡 **À exécuter sur cette machine** (`Resultats/results_i7_13700h_rtx_a1000.json` non encore généré).
> - **Intérêt scientifique majeur de ce second run** :
>   1. **Piste A (`EX04`) & Piste C (`EX10`–`EX11`)** : tester la vraie pression **`6 GiB` VRAM** et l'efficacité énergétique `tok/J` sous enveloppe mobile `35 W` (vs `8 GiB` / `220 W` sur la `RTX 3070`).
>   2. **Piste B (`EX05`–`EX08`)** : mesurer **`io_uring` `O_DIRECT`** directement sur NVMe Linux natif Fedora 44 (sans couche VHDX Hyper-V WSL2) et le serveur C10K sur `20` threads Raptor Lake + DDR5.
>   3. **Piste D (`EX13`–`EX16`)** : exécuter les **sondes Dual-GPU `Rust / wgpu` sur l'iGPU `Intel UHD`** (`Path Tracing`, `GPU-Driven`, `XPBD`, `SPH 262k`) et comparer `CUDA` Linux natif vs `Vulkan` Linux natif sans surcoût WDDM !

---

## 1. Commande prête pour exécution sur `i7-13700H + RTX A1000` (Fedora 44)

```bash
cd "Projets/03 - Benchmark Systemes Moteurs & Architectures Completes/Scripts"
python -u run_lab03_benchmarks.py --piste all --runs 5 --warmup 1
# Puis archiver Resultats/latest_results.json -> Resultats/results_i7_13700h_rtx_a1000.json
```

---

## 2. Grille de résultats attendus (`EX01` → `EX16` — `i7-13700H + RTX A1000`)

| Piste | ID | Exercice | Statut | Meilleur score (`i7 + A1000`) | Gagnant (`i7 + A1000`) | Référence `i5 + RTX 3070` |
|---|---|---|---|---|---|---|
| **A** | **EX01** | Fusion `torch.compile` vs Manuels | ⏳ À faire | — | — | `2,39 ms` (`Triton`) / `0,80 ms` FP16 (`CUDA`) |
| **A** | **EX02** | CUDA Graphs `10k` Micro-Kernels | ⏳ À faire | — | — | `985 ns/node` (`Rust CUDA cuGraph`) |
| **A** | **EX03** | Formes Dynamiques & *Graph Breaks* | ⏳ À faire | — | — | `P99 5,68 ms` (`Rust CUDA`) |
| **A** | **EX04** | Training Compilé + *Checkpointing* | ⏳ À faire | — | — | `108,5 ms/step` (`torch.compile`) |
| **B** | **EX05** | Stockage Async `io_uring` `O_DIRECT` | ⏳ À faire | — | — | `87 822 IOPS` (`Rust io_uring fixed`) |
| **B** | **EX06** | Sérialisation Zéro-Copie (`200k`) | ⏳ À faire | — | — | `7 735 Mo/s` (`Rattle`) / `4 825` (`rkyv`) |
| **B** | **EX07** | Serveur HTTP/1.1 C10K (`10k` conn.) | ⏳ À faire | — | — | `418 145 RPS` (`Rust tokio 4W`) |
| **B** | **EX08** | Broker Streaming `mmap` + `sendfile` | ⏳ À faire | — | — | `12,38 GB/s` (`Rust sendfile`) |
| **C** | **EX09** | Transformer `12`L `Prefill` vs `Decode` | ⏳ À faire | — | — | `495,5 tok/s` (`Rust CUDA cuGraph`) |
| **C** | **EX10** | *PagedAttention* & *Continuous Batch.* | ⏳ À faire | — | — | `2 089,1 tok/s` (`Rust CUDA Paged`) |
| **C** | **EX11** | LLM `INT4 Q4_0` & Spéculatif `K=4` | ⏳ À faire | — | — | `1 173,5 tok/s` (`Rust CUDA Q4_0+Spec`) |
| **C** | **EX12** | Pipeline BPE `32k` + Sampling GPU | ⏳ À faire | — | — | `290,3 tok/s E2E` (`Rust + Samp. GPU`) |
| **D** | **EX13** | Path Tracing & `LBVH` `100k` tris | ⏳ À faire | — | — | `523,7 MRays/s` (`Rust CUDA Mega`) |
| **D** | **EX14** | Pipeline *GPU-Driven* `100k` inst. | ⏳ À faire | — | — | `2 819,8 FPS` (`Rust wgpu Indirect`) |
| **D** | **EX15** | Corps Rigides `16 384` `XPBD` | ⏳ À faire | — | — | `P50 0,398 / P99 0,428 ms` (`cuGraph`) |
| **D** | **EX16** | Fluide `SPH` `262k` + Tissu `XPBD` | ⏳ À faire | — | — | `250,3 MPart·steps/s` (`Rust wgpu`) |
