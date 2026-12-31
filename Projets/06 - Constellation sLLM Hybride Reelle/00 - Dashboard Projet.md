---
type: projet-lab
id: LAB-06
titre: Constellation sLLM Hybride Réelle — CPU + dGPU + iGPU + IPC + Vrais Poids GGUF/SafeTensors
statut: termine
priorite: haute
categorie: constellation-sllm-hybride
avancement: 100
date_creation: 2026-12-31
date_maj: 2026-12-31
resume: "Vrai orchestrateur multi-langages (Rust + Rattle proved-o3 + Rattle-CUDA + wgpu) chargeant par mmap ~2,22 Go de vrais poids ouverts quantifiés (all-MiniLM-L6-v2, microsoft/bitnet-b1.58-2B-4T i2_s, state-spaces/mamba-130m-hf, Qwen2.5-0.5B-Instruct Q4_0), mesurant les 6 frontières IPC, 5 placements hétérogènes CPU+iGPU+dGPU sous contention DDR5/TDP, la charge concurrente N=1..64 (<= 6 GiB VRAM) et 3/3 rejets AnTT."
tags:
  - cat/dashboard
  - lab
  - lab06
  - projet
  - constellation-sllm
  - rust
  - rattle
  - cuda
  - wgpu
  - ipc
  - gguf
  - safetensors
  - preuve-formelle
---

# 🧪 LAB-06 — Constellation sLLM Hybride Réelle (`CPU` + `dGPU` + `iGPU` + `IPC` + Vrais Poids `GGUF` / `SafeTensors`)

← Retour au [[00 - Dashboard Lab|Dashboard Général du Lab]] | [[Synthese - LAB-06 - i7-13700H + RTX A1000 + Intel UHD + 32 Go DDR5|Synthèse Complète i7 + RTX A1000 + Intel UHD]] | [[02 - Protocole & Verification Phase 0 - LAB-06|Protocole & Vérification Phase 0]] | [[Projets/04 - Benchmark Architectures Reseaux de Neurones & Constellation sLLM/03 - Synthese Globale LAB-04 & Guide Constellation sLLM|LAB-04 Synthèse]] | [[Projets/05 - Exploration Rattle-CUDA/00 - Dashboard Projet|LAB-05 Rattle-CUDA]]

> [!success] Verdict Empirique Final (`100 %` Terminé sur `i7-13700H + Intel UHD + RTX A1000 6GB`)
> - **L'hybride naïf (`P2` CPU BitNet+Mamba / `P3` iGPU Intel UHD BitNet) ÉCHOUE (`3,0×` à `3,8×` plus lent que `P1 Tout-dGPU`)** car toute la constellation réelle tient dans **`1,19 GiB / 6 GiB` VRAM** et `BitNet-2B I2_S` paie `6,1×` (CPU) / `12,0×` (iGPU UHD) + `+14,6 %` de contention DDR5.
> - **L'hybride intelligent (`P4` : CPU DDR5 `MiniLM` + `Rattle Router/Verif` + `Mamba-130M` en parallèle de dGPU RTX `Qwen2.5` + `BitNet-2B`, `851 MiB` VRAM) BAT `P1 Tout-dGPU`** : **`+18,4 %` débit à `N=16`** (`20,74` vs `17,52 req/s`), **`+5,8 %` débit et `-40,6 %` `TTFT P99` à `N=36`** (`616,6` vs `1 038,4 ms`), **`+10,1 %` `tok/J`** (`3,00` vs `2,72`), **`-342 MiB` VRAM** — puis plafonne à parité thermique à `N=64` tout en gardant **`-30,7 %` `TTFT P50`** et **`-19,8 %` `TTFT P99`**.
> - **Frontières IPC (`J1` + `J4`)** : sur micro-étages (`<= 3 ms`) et tenseurs (`>= 384 KiB`), seuls **`FFI` (`1,496 ns/call`)** et **`POSIX SHM` (`0,45 µs`)** préservent le gain `LAB-04` ; `gRPC` (`33–42 µs` / `5,6 ms` à `2 MiB`) et `HTTP/1.1 JSON` (`46–88 µs` / `46,7 ms` à `2 MiB`) le détruisent. Sur requêtes LLM grossières (`120–250 ms`), 2 hops plan-contrôle `1,5K` restent `< 0,2 %`, mais `HTTP/1.1 JSON` sur `384 KiB` dégrade le `TTFT P99` à `1 341 ms` (`+58 %`).
> - **`Rattle` / `Rattle-CUDA proved-o3`** : **`Qwen2.5-0.5B Q4_0`** à **`137,0 tok/s`**, **`TTFT 73,3 ms` (`-18,8 %` vs Rust/CUDA)**, **`-90,3 Mo` RAM** (`16/16` bit-exact) ; **`Mamba-130M 1T`** **`1,95×` plus rapide** que `Rust 1T` (`21,73` vs `42,28 ms/tok`) ; **`Router+Verifier`** `12,81 µs` P50 (`36/36`, `2,39 Mo` RSS) ; **`3 / 3` rejets compile-time `AnTT`**.

---

## 🎯 Modèles Ouverts Réels (`~2,22 Go` — hors Git, `~/.cache/lab06_models/`)

| Rôle dans la Constellation | Modèle Réel (HuggingFace, *ungated*) | Format & Quant | Taille Disque | Meilleur Placement Mesuré (`P4`) |
|---|---|---|---:|---|
| **1. Encodeur Sémantique** | `sentence-transformers/all-MiniLM-L6-v2` (BERT 6L, $D=384$) | `SafeTensors` (`FP32`) | `90,87 Mo` | CPU DDR5 (`15,9 ms/req`, `Warm mmap 0,83 ms`) |
| **2. Routeur & Vérificateur** | `router_verifier.safetensors` (calibré `36/36` sur MiniLM) | `SafeTensors` (`FP32`) | `0,15 Mo` | **CPU `Rattle proved-o3`** (`12,81 µs` P50, `2,39 Mo` RSS) |
| **3. Expert Q&A Ternaire** | `microsoft/bitnet-b1.58-2B-4T-gguf` (`ggml-model-i2_s.gguf`, 30L) | **`GGUF v3` (`I2_S`)** | `1 187,80 Mo` | **dGPU `RTX A1000`** (`10,57 ms/tok`, `496,9 MiB` VRAM — `max_diff 0,0` vs iGPU) |
| **4. Expert Long Contexte** | `state-spaces/mamba-130m-hf` (Mamba S6 24L, $D=768$) | `SafeTensors` (`FP32`) | `516,57 Mo` | **CPU DDR5 en parallèle** (`15,06 ms/tok` Rayon · **`21,73 ms` `1T` Rattle**, `-342 MiB` VRAM) |
| **5. Expert Décodeur GQA** | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` (`qwen2.5-0.5b-instruct-q4_0.gguf`) | **`GGUF v3` (`Q4_0`/`Q8_0`)** | `428,73 Mo` | **dGPU `RTX A1000`** (`137,0 tok/s`, **`TTFT 73,3 ms` Rattle-CUDA**, `354,2 MiB` VRAM+KV) |

---

## ✅ Avancement des Jalons (`Phase 0` → `J4` — `5 / 5` 🟢)

| Jalon | Scope | Résultats Clés Mesurés (`i7-13700H + Intel UHD + RTX A1000`) | Statut |
|---|---|---|:---:|
| **Phase 0** | Audit Go/No-Go `V0.1`→`V0.4` : 4 vrais modèles SHA-256, FFI `Rattle proved-o3 → Rust cdylib`, Dual-GPU `CUDA + wgpu Intel UHD`, PTX `sm_86` | **`4 / 4` ✅** · FFI **`1,496 ns/call`** · Dual-GPU `0,999×` dGPU / `1,257×` CPU / `1,348×` iGPU (`1,271×` net) | 🟢 Terminé |
| **Jalon 1 (`J1`)** | Banc Frontières & IPC (`Mono`, `FFI`, `POSIX SHM`, `UDS Bin/JSON`, `gRPC HTTP/2`, `HTTP/1.1 JSON`) · 4 payloads · 3 durées d'étage | **`7 / 7` bit-exact** · FFI `0,035 µs` · SHM `0,45 µs` · UDS `5–9 µs` · gRPC `33–42 µs` / `5,6 ms` (2M) · HTTP JSON `46–88 µs` / `46,7 ms` (2M) | 🟢 Terminé |
| **Jalon 2 (`J2`)** | Chargeurs `mmap` zéro-copie (`GGUF v3` + `SafeTensors`), `H2D` pinned vs pageable, inférence réelle des 4 modèles + `Rattle-CUDA` | `Warm mmap` **`10×`–`35×`** > `read()` (`48,7` vs `679 ms`) · `Rattle-CUDA Qwen` **`137 tok/s` / `TTFT -18,8 %` / `-90 Mo` RAM** · `Rattle Mamba 1T` **`1,95×`** > Rust `1T` | 🟢 Terminé |
| **Jalon 3 (`J3`)** | 5 placements hétérogènes (`P0`→`P4`) sur 36 requêtes réelles + validation 3 tiers + contention DDR5/TDP | **`P4 Hybride Intelligent`** (`1,848 s`, `77,9 tok/s`, **`TTFT P99 617 ms` `-40,6 %`**, **`3,00 tok/J`**) bat `P1` (`1,955 s`), `P2` (`5,92 s`), `P3` (`7,50 s`), `P0` (`7,72 s`) | 🟢 Terminé |
| **Jalon 4 (`J4`)** | Balayage concurrent `N = 1 → 64`, 6+2 frontières IPC *live*, budget `<= 6 GiB VRAM`, contrats `AnTT proved-o3` | **`P4` `+18,4 %` à `N=16`** (`20,74` vs `17,52 req/s`), **`TTFT P50 -30,7 %` / `P99 -19,8 %` à `N=64`**, VRAM pic `1 342 / 6 144 MiB` ✅, **`3 / 3` rejets `AnTT`** | 🟢 Terminé |

---

## 📊 Graphiques Haute Résolution (`Assets/`)

- ![[Assets/lab06_ipc_boundaries_breakeven.png]]
- ![[Assets/lab06_mmap_h2d_real_weights.png]]
- ![[Assets/lab06_heterogeneous_placement_contention.png]]
- ![[Assets/lab06_concurrent_ttft_tpot_p99.png]]

---

## 📁 Arborescence & Livrables

- **Synthèse Machine Complète** : [[Synthese - LAB-06 - i7-13700H + RTX A1000 + Intel UHD + 32 Go DDR5|Synthese - LAB-06 - i7-13700H + RTX A1000 + Intel UHD + 32 Go DDR5.md]]
- **Protocole & Audit Phase 0** : [[02 - Protocole & Verification Phase 0 - LAB-06|02 - Protocole & Vérification Phase 0 - LAB-06]]
- **Code source** (`Scripts/README.md`) :
  - `Scripts/ptx/` — Kernels CUDA `.cu` → `.ptx` (`sm_86`, 72,8 Ko) partagés à l'identique par `Rust/CUDA` et `Rattle-CUDA proved-o3`
  - `Scripts/rust_constellation/` — Workspace Cargo (`lab06_common`, `lab06_ffi_cdylib`, `lab06_phase0_dualgpu`, `lab06_ipc_bench`, `lab06_loaders`, `lab06_j2_mmap_infer`, `lab06_j3_j4_constellation`)
  - `Scripts/rattle_constellation/` — Module Bazel `Rattle proved-o3` (`lab06_sys`, `rcuda_sys`, `rattle_safe_contracts`, `rattle_contracts_neg`, `rattle_ipc_worker`, `rattle_router_verif`, `rattle_cuda_qwen`, `rattle_bitnet_mamba`)
  - `Scripts/run_lab06_benchmarks.py` & `Scripts/generate_charts.py`
- **Résultats bruts & consolidés** : `Resultats/results_lab06_i7_13700h_rtx_a1000.json`, `Resultats/latest_results.json` et 12 JSON par jalon.
