---
type: projet-lab
id: LAB-06
titre: Constellation sLLM Hybride Réelle — CPU + dGPU + iGPU + IPC + Vrais Poids GGUF/SafeTensors
statut: termine
priorite: haute
categorie: constellation-sllm-hybride
avancement: 100
date_creation: 2026-12-31
date_maj: 2027-01-01
resume: "Vrai orchestrateur multi-langages (Rust + Rattle proved-o3 + Rattle-CUDA + wgpu) validé sur 2 stations (i7-13700H+UHD+RTX A1000 Fedora 44 & i5-10600KF+RTX 3070 WSL2) chargeant par mmap ~3,29 Go de 5 vrais modèles ouverts quantifiés, mesurant les 6 frontières IPC, les placements hétérogènes, la charge concurrente N=1..64, le long contexte L=2048, la saturation VRAM PCIe Swap vs P4+ et 3/3 rejets AnTT."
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

← Retour au [[00 - Dashboard Lab|Dashboard Général du Lab]] | [[Synthese - LAB-06 - i5-10600KF + RTX 3070 + 32 Go DDR4|🖥️ Synthèse i5 + RTX 3070]] | [[Synthese - LAB-06 - i7-13700H + RTX A1000 + Intel UHD + 32 Go DDR5|💻 Synthèse i7 + UHD + RTX A1000]] | [[03 - Blueprint Constellation Scientifique v1 (Synthese LAB-04 + LAB-05 + LAB-06+)|🧬 Blueprint Constellation Scientifique v1]] | [[02 - Protocole & Verification Phase 0 - LAB-06|Protocole & Phase 0]] | [[Projets/04 - Benchmark Architectures Reseaux de Neurones & Constellation sLLM/03 - Synthese Globale LAB-04 & Guide Constellation sLLM|LAB-04 Synthèse]]

> [!success] Verdict Empirique Final (`LAB-06` + `LAB-06+` — **`100 %` Terminé sur les `2` Stations** : `i7-13700H + Intel UHD + RTX A1000 6GB` & `i5-10600KF + RTX 3070 8GB`)
> - **L'hybride naïf (`P2` CPU BitNet+Mamba / `P3` iGPU Intel UHD BitNet) ÉCHOUE sur les 2 machines (`3,0×` à `7,1×` plus lent que `P1 Tout-dGPU`)** car toute la constellation de base tient dans **`1,19 GiB` VRAM** et `BitNet-2B I2_S` paie `6,1×`–`18,5×` sur CPU (`12,0×` sur iGPU UHD + `+14,6 %` de contention DDR5). Sur `i5 DDR4`, même `P4` sous `Rust Rayon` perd contre `P1` (`4,02` vs `8,58 req/s`) par effondrement de `Rayon` sur `DDR4-2400`.
> - **🏆 `P4+` Maître `Rattle proved-o3` (`Router/Verif AnTT` + `Mamba-130M 1T Simd8` concurrent → `dlopen` FFI `MiniLM` + `RTX Qwen/BitNet`, `851 MiB` VRAM) EXPLOSE TOUS LES RECORDS SUR LES 2 STATIONS** :
>   - **Station 1 (`i7 + RTX A1000`, Fedora 44)** : **`23,61 req/s` (`94,5 tok/s`)** à `N=36` (**`+28,2 %`** vs `P1`, **`-60,4 %` `TTFT P99`** à `411 ms`, `-125 Mo` RAM) et perce le plafond thermique laptop à `N=64` (**`23,52 req/s`**, **`+27,1 %`** vs `P1`).
>   - **Station 2 (`i5 + RTX 3070`, WSL2)** : **`15,49 req/s`** à `N=16` (`+82,9 %`), **`14,63 req/s`** à `N=36` (`+70,5 %`, **`TTFT P99 416 ms` `-68,3 %`**), et **`16,04 req/s` (`64,1 tok/s`) à `N=64` (`+100,0 %` / `2,00×` devant `P1` `8,02 req/s`, zéro mur thermique desktop !)** — `3,6×`–`3,9×` devant `P4` Rayon !
> - **`Mamba-130M` concurrent (`LAB-06+` Point 2)** : **`Rattle proved-o3 1T Simd<f32, 8> × 8`** bat le **dGPU sur les 2 machines** avec `0 MiB` VRAM : **`198,40 tok/s` sur `i7 DDR5`** (`1,54×` > `RTX A1000` `128,6 tok/s`, `3,13×` > Rayon) et **`74,89 tok/s` sur `i5 DDR4`** (**`7,75×`** > Rayon `9,67 tok/s`, **`1,25×`** > `RTX 3070` WSL2 `59,9 tok/s`) !
> - **Décodeurs GQA, Long Contexte & Saturation VRAM (`LAB-06+` Points 4 & 1)** : sur `RTX 3070` (GDDR6 `448 GB/s`), **`Qwen2.5-Coder-1.5B Q4_0`** atteint **`117,9 tok/s` (`2,20×` > `RTX A1000` `53,6 tok/s`)** et **`Qwen2.5-0.5B`** `168,2` / `161,6 tok/s` (`Rattle-CUDA`, `477 Mo` RSS). En long contexte (`L = 128 → 2 048`), `Mamba` (état $O(1)$ `90 MiB`/32 sess. vs `3 640 MiB` `Qwen-1.5B`) croise dès **`L = 512`** (`i7` CPU & `RTX 3070` dGPU) et **`L = 1 024`** (`i5` CPU `Rattle 1T` `30,2 ms`). Sous saturation VRAM, **`P4+` sans swap** bat `P1 PCIe Swap` par **`2,02×` sur `PCIe Gen4` (`12,13` vs `6,01 req/s`)** et **`2,79×` sur `PCIe Gen3` (`15,18` vs `5,45 req/s`, `31,3 %` wall en swap)** (`0` swap, `0` rejet, `0` OOM).
> - **Frontières IPC (`J1` + `J4` + `LAB-06+` Point 3)** : `FFI` (`1,50` / `4,77 ns`) et `POSIX SHM` (`0,45` / `0,50 µs`, `SHM+futex 0,0 %` CPU idle) traversent WSL2 intactes, tandis que `UDS` (`9 → 44 µs`), `gRPC` (`33 → 302 µs`) et `HTTP/1.1 JSON` (`46 → 239 µs` / `46,7 → 80,7 ms` à `2 MiB`) paient `5×`–`9×` sous WSL2. **`3 / 3` rejets compile-time `AnTT` vérifiés sur les 2 stations**.

---

## 🎯 Modèles Ouverts Réels (`~2,22 Go` — hors Git, `~/.cache/lab06_models/`)

| Rôle dans la Constellation | Modèle Réel (HuggingFace, *ungated*) | Format & Quant | Taille Disque | Meilleur Placement Mesuré (`P4`) |
|---|---|---|---:|---|
| **1. Encodeur Sémantique** | `sentence-transformers/all-MiniLM-L6-v2` (BERT 6L, $D=384$) | `SafeTensors` (`FP32`) | `90,87 Mo` | CPU DDR5 (`15,9 ms/req`, `Warm mmap 0,83 ms`) |
| **2. Routeur & Vérificateur** | `router_verifier.safetensors` (calibré `36/36` sur MiniLM) | `SafeTensors` (`FP32`) | `0,15 Mo` | **CPU `Rattle proved-o3`** (`12,81 µs` P50, `2,39 Mo` RSS) |
| **3. Expert Q&A Ternaire** | `microsoft/bitnet-b1.58-2B-4T-gguf` (`ggml-model-i2_s.gguf`, 30L) | **`GGUF v3` (`I2_S`)** | `1 187,80 Mo` | **dGPU `RTX A1000`** (`10,57 ms/tok`, `496,9 MiB` VRAM — `max_diff 0,0` vs iGPU) |
| **4. Expert Long Contexte** | `state-spaces/mamba-130m-hf` (Mamba S6 24L, $D=768$) | `SafeTensors` (`FP32`) | `516,57 Mo` | **CPU DDR5 en parallèle** (`15,06 ms/tok` Rayon · **`21,73 ms` `1T` Rattle**, `-342 MiB` VRAM) |
| **5. Expert Décodeur GQA** | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` (`qwen2.5-0.5b-instruct-q4_0.gguf`) | **`GGUF v3` (`Q4_0`/`Q8_0`)** | `428,73 Mo` | **dGPU `RTX A1000`** (`137,0 tok/s`, **`TTFT 73,3 ms` Rattle-CUDA**, `354,2 MiB` VRAM+KV) |
| **6. Expert Code Sciences (`LAB-06+`)** | `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF` (`qwen2.5-coder-1.5b-instruct-q4_0.gguf`, 28L) | **`GGUF v3` (`Q4_0`/`Q6_K`)** | `1 066,23 Mo` | **dGPU `RTX A1000`** (`53,6 tok/s`, `889,5 MiB` poids, stress-test `6 GiB` & `L=2048`) |

---

## ✅ Avancement des Jalons (`Phase 0` → `LAB-06+` — `6 / 6` sur **2 Machines** 🟢)

| Jalon | Scope | 💻 `i7-13700H + UHD + RTX A1000` *(Fedora 44)* | 🖥️ `i5-10600KF + RTX 3070 8GB` *(WSL2)* | Statut |
|---|---|---|---|:---:|
| **Phase 0** | Audit Go/No-Go `V0.1`→`V0.4` : vrais modèles SHA-256, FFI `Rattle→Rust`, GPU simultané, PTX `sm_86` | **`4/4` ✅** · FFI `1,50 ns` · Dual-GPU `0,999×` dGPU / `1,257×` CPU / `1,348×` iGPU (`1,271×` net) | **`4/4` ✅** *(sans iGPU)* · FFI `4,77 ns` · CPU+RTX 3070 `1,002×` dGPU (`14,5 ms`, **`1,522×`** net) | 🟢 Terminé |
| **Jalon 1 (`J1`)** | 6 frontières IPC (`Mono`, `FFI`, `SHM`, `UDS Bin/JSON`, `gRPC H2`, `HTTP/1.1 JSON`) · 4 payloads | **`7/7` bit-exact** · FFI `0,035 µs` · SHM `0,45 µs` · UDS `5–9 µs` · gRPC `33 µs` · HTTP `46,7 ms` (2M) | **`7/7` bit-exact** · FFI `0,10 µs` · **SHM `0,50 µs`** · UDS `44 µs` · gRPC `302 µs` · HTTP `80,7 ms` (2M) | 🟢 Terminé |
| **Jalon 2 (`J2`)** | `mmap` zéro-copie (`~2,22 Go`), `H2D`, inférence 4 modèles + `Rattle-CUDA` | `Warm mmap` `13,9×` > `read()` (`48,7 ms`) · **`Rattle-CUDA Qwen` `137 tok/s` / `-90 Mo`** · `Rattle Mamba 1T` `1,95×` > Rust | **`Warm mmap` `133,6×`** > `read()` (`14,5 ms`) · **`Qwen` `168,2` / `161,6 tok/s`** (`196` pic, `477 Mo` RSS) · `Rattle Mamba 1T` `3,68×` > Rayon | 🟢 Terminé |
| **Jalon 3 (`J3`)** | Placements hétérogènes (`P0`→`P4`) sur 36 requêtes réelles + contention | **`P4` `19,48 req/s`** (`+5,8 %` vs `P1`, **`TTFT P99 -40,6 %`**, `3,00 tok/J`) · `P2`/`P3` perdent `3,0×`–`3,8×` | `P1` `8,58 req/s` bat `P4` Rayon `4,02` (`DDR4`) & `P2` `1,21` (`7,1×`), **renversé par `P4+` Maître Rattle (`14,63 req/s`, `+70,5 %`)** | 🟢 Terminé |
| **Jalon 4 (`J4`)** | Balayage concurrent `N = 1 → 64`, 6+2 frontières *live*, VRAM & `AnTT` | `P4` `+18,4 %` à `N=16` (`20,74` vs `17,52`), `TTFT P99 -19,8 %` à `N=64` · **`3/3` rejets `AnTT`** | `P1` `8,02 req/s` à `N=64` (bridé WDDM sur BitNet/Mamba), **pulvérisé par `P4+` (`16,04 req/s`, `2,00×`!)** · **`3/3` rejets `AnTT`** | 🟢 Terminé |
| **Extension `LAB-06+`** | Points 1→4 : Saturation VRAM (`PCIe Swap` vs `AnTT` vs `P4+`), `Mamba 1T × 8`, `SHM+futex`, Maître `P4+`, Long Contexte `L=2048` + `Qwen-Coder-1.5B` | **`Mamba Rattle 1T×8 = 198,4 tok/s`** (`1,54×` > RTX), **`P4+ 23,61 / 23,52 req/s`** (`+28 %`), `Qwen-1.5B 53,6 tok/s`, **`P4+ 2,02×` > Swap** | **`Mamba Rattle 1T×8 = 74,9 tok/s`** (`7,75×` > Rayon, `1,25×` > RTX WSL2), **`P4+ 16,04 req/s` (`2,00×` > P1)**, **`Qwen-1.5B 117,9 tok/s` (`2,20×`!)**, **`P4+ 2,79×` > Gen3 Swap** | 🟢 Terminé |

---

## 📊 Graphiques Haute Résolution (`Assets/` — `10` figures)

### Duel Inter-Machines & Station 2 (`i5-10600KF + RTX 3070 8GB · WSL2`)
- ![[Assets/lab06_cross_machine_i5_vs_i7.png]]
- ![[Assets/lab06_i5_rtx3070_ipc_and_mmap.png]]
- ![[Assets/lab06_i5_rtx3070_placements_and_p4plus.png]]
- ![[Assets/lab06_i5_rtx3070_long_context_and_spillover.png]]

### Station 1 (`i7-13700H + Intel UHD + RTX A1000 6GB · Fedora 44`)
- ![[Assets/lab06_ipc_boundaries_breakeven.png]]
- ![[Assets/lab06_mmap_h2d_real_weights.png]]
- ![[Assets/lab06_heterogeneous_placement_contention.png]]
- ![[Assets/lab06_concurrent_ttft_tpot_p99.png]]
- ![[Assets/lab06plus_rattle_1t_and_master_p4plus.png]]
- ![[Assets/lab06plus_long_context_and_vram_spillover.png]]

---

## 📁 Arborescence & Livrables

- **Blueprint 1ʳᵉ Constellation Scientifique (`LAB-04` + `LAB-05` + `LAB-06+`)** : [[03 - Blueprint Constellation Scientifique v1 (Synthese LAB-04 + LAB-05 + LAB-06+)|03 - Blueprint Constellation Scientifique v1]]
- **Synthèses Machine Complètes (`2 / 2`)** :
  - [[Synthese - LAB-06 - i5-10600KF + RTX 3070 + 32 Go DDR4|🖥️ Synthese - LAB-06 - i5-10600KF + RTX 3070 + 32 Go DDR4.md]]
  - [[Synthese - LAB-06 - i7-13700H + RTX A1000 + Intel UHD + 32 Go DDR5|💻 Synthese - LAB-06 - i7-13700H + RTX A1000 + Intel UHD + 32 Go DDR5.md]]
- **Protocole & Audit Phase 0** : [[02 - Protocole & Verification Phase 0 - LAB-06|02 - Protocole & Vérification Phase 0 - LAB-06]]
- **Code source** (`Scripts/README.md`) :
  - `Scripts/ptx/` — Kernels CUDA `.cu` → `.ptx` (`sm_86`, 72,8 Ko) partagés à l'identique par `Rust/CUDA` et `Rattle-CUDA proved-o3` sur les 2 GPU
  - `Scripts/rust_constellation/` — Workspace Cargo (`lab06_common`, `lab06_ffi_cdylib`, `lab06_constellation_cdylib`, `lab06_phase0_dualgpu`, `lab06_ipc_bench`, `lab06_loaders`, `lab06_j2_mmap_infer`, `lab06_j3_j4_constellation`, `lab06_plus_suite`) — iGPU optionnel pour CPU `KF`/`F`
  - `Scripts/rattle_constellation/` — Module Bazel `Rattle proved-o3` (`lab06_sys`, `rcuda_sys`, `rattle_safe_contracts`, `rattle_contracts_neg`, `rattle_ipc_worker`, `rattle_router_verif`, `rattle_cuda_qwen`, `rattle_bitnet_mamba`, `rattle_master_orchestrator`)
  - `Scripts/run_lab06_benchmarks.py` & `Scripts/generate_charts.py`
- **Résultats bruts & consolidés** : `Resultats/results_lab06_i5_10600kf_rtx_3070.json` (+ `Resultats/i5_10600kf_rtx_3070/`), `Resultats/results_lab06_i7_13700h_rtx_a1000.json`, `Resultats/latest_results.json`.
