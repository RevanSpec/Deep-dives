---
type: analyse-machine
projet: LAB-06
machine: i5-10600KF + RTX 3070 + 32 Go DDR4
cpu: Intel Core i5-10600KF (6C/12T @ 4.10 GHz, AVX2, sans iGPU)
igpu: Aucun (CPU KF sans partie graphique intégrée)
gpu: NVIDIA GeForce RTX 3070 8 Go (GA104, sm_86, 8 192 MiB GDDR6 256-bit, 270 W TDP, Driver 621.47 / CUDA 13.5)
ram: 32 Go DDR4-2400
os: WSL2 Ubuntu-26.04 (Linux 6.18.33.2-microsoft-standard-WSL2 x86_64)
statut: termine
date_mesure: 2027-01-01
date_maj: 2027-01-01
donnees_json: Resultats/results_lab06_i5_10600kf_rtx_3070.json
tags:
  - cat/analyse
  - lab
  - lab06
  - synthese-machine
  - machine/i5-10600kf-rtx3070
  - constellation-sllm
  - rust
  - rattle
  - cuda
  - ipc
  - gguf
  - safetensors
  - antt
---

# 🖥️ Synthèse LAB-06 — Constellation sLLM Hybride Réelle (`i5-10600KF + RTX 3070 8GB · WSL2`)

← [[00 - Dashboard Projet|Dashboard LAB-06]] | [[Synthese - LAB-06 - i7-13700H + RTX A1000 + Intel UHD + 32 Go DDR5|Fiche i7 + UHD + RTX A1000]] | [[03 - Blueprint Constellation Scientifique v1 (Synthese LAB-04 + LAB-05 + LAB-06+)|Blueprint Constellation Scientifique v1]] | [[02 - Protocole & Verification Phase 0 - LAB-06|Protocole & Phase 0]] | [[00 - Dashboard Lab|Dashboard Général du Lab]]

> [!summary] Verdict Final Station Fixe (`i5-10600KF DDR4 + RTX 3070 8GB WSL2`) — **Renversement spectaculaire : `P4` hybride `Rust Rayon` ÉCHOUE sur `DDR4-2400` (`-53 %` vs `P1`), mais `P4+` Maître `Rattle proved-o3` (`Mamba 1T Simd8` → FFI `RTX 3070`) EXPLOSE TOUS LES SCORES (`2,00×` devant `P1` à `N=64` sans plafond thermique, et `2,79×` devant `PCIe Gen3 Swap` sous saturation VRAM !)**
> 1. **Puissance GDDR6 de la `RTX 3070` vs taxe WDDM `/dev/dxg` WSL2 (`J2` + `J3` + `LAB-06+`)** :
>    - Sur les décodeurs GQA *bandwidth-bound* (**GDDR6 256-bit `448 GB/s`** vs `192 GB/s` sur `RTX A1000`), la `RTX 3070` domine nettement : **`Qwen2.5-Coder-1.5B-Instruct Q4_0`** atteint **`117,9 tok/s`** (**`2,20×`** plus vite que la `RTX A1000` à `53,6 tok/s`, soit `94 %` du ratio théorique de bande passante !) et **`Qwen2.5-0.5B-Instruct Q4_0`** monte à **`168,2 tok/s`** (`Rust/CUDA`, `TTFT 60,6 ms`) / **`161,6 tok/s`** médiane (`196,0 tok/s` pic, `476,6 Mo` `Max RSS`, `16/16` tokens bit-exact) en **`Rattle-CUDA proved-o3`**.
>    - À l'inverse, sur les moteurs *eager* multi-lancements sans `cuGraph` (`BitNet-2B` `210` launches/tok, `Mamba-130M` `144` launches/tok), la couche **WSL2 WDDM `/dev/dxg`** (déjà prouvée en `LAB-02` & `LAB-05`) limite `BitNet dGPU` à `21,63 ms/tok` (`46,2 tok/s` vs `94,6` sur Fedora natif) et `Mamba dGPU` à `16,69 ms/tok` (`59,9 tok/s` vs `128,6`).
> 2. **Effondrement de `Rust Rayon` sur `DDR4-2400` et sauvetage décisif par `Rattle proved-o3 1T Simd<f32, 8>` (`J3`/`J4` + `LAB-06+` Points 2 & 3)** :
>    - Sur `i5-10600KF` (`6C/12T`, `DDR4-2400`), **`Mamba-130M` CPU sous `Rust Rayon` s'effondre à `9,67 tok/s`** (`103,5–130,1 ms/tok`, `6,6×` plus lent que sur `i7 DDR5`), faisant **perdre `P4` Hybride `Rust Rayon` face à `P1 Tout-dGPU`** (`4,02` vs `8,58 req/s` à `N=36`, `-53 %`) !
>    - **En basculant vers `Rattle proved-o3 1T Simd<f32, 8> × K`**, le débit CPU de `Mamba-130M` passe à **`28,57 tok/s` (`1T`)** et **`74,89 tok/s` à `K=8`** (**`7,75×`** devant `Rust Rayon`, **`1,15×`** devant `Rust 1T × 8`, et **`1,25×` plus rapide que `Mamba-130M` sur la `RTX 3070` WSL2** pour `0 MiB` VRAM !).
>    - Résultat direct dans l'orchestrateur maître **`P4+` `Rattle proved-o3` (`Router/Verif AnTT` + `Mamba 1T` concurrent → `dlopen` FFI `RTX 3070`)** : **`15,49 req/s` à `N=16`** (`+82,9 %` vs `P1`), **`14,63 req/s` à `N=36`** (`+70,5 %` vs `P1`, **`TTFT P99 416,1 ms` `-68,3 %`**), et **`16,04 req/s` (`64,1 tok/s`) à `N=64`** (**`+100,0 %` / `2,00×` devant `P1` `8,02 req/s`**, **`-67,5 %` `TTFT P99` à `630,4 ms`**) — confirmant l'**absence totale de mur thermique sur station fixe refroidie séparément** !
> 3. **IPC & `mmap` sous WSL2 Hyper-V (`J1` + `J2`) — L'écart `SHM` vs `UDS/gRPC/HTTP` se creuse encore** :
>    - **`FFI`** (`4,77 ns/call`, `0,10 µs` à `1,5 KiB`) et **`POSIX SHM` (`0,50 µs`)** restent quasi immunisés contre la virtualisation WSL2, alors que `UDS Binaire` (`44,1 µs`, `4,9×` > Linux natif), `gRPC HTTP/2` (`301,6 µs`, `9,1×` > Linux natif) et `HTTP/1.1 JSON` (`239,2 µs` / **`80,66 ms` à `2 MiB`**) subissent une lourde pénalité noyau/socket WSL2.
>    - **`Warm mmap`** (`14,49 ms` sur `2,22 Go`) écrase `read()+Vec<u8>` (`1 935,7 ms`) par **`133,6×`**. En `H2D` (`422,8 Mo`), le gain DMA pur `Pinned` (`12,81 GB/s`) vs `Pageable` (`6,23 GB/s`) grimpe à **`2,06×`** sous WDDM, mais la copie staging (`51,0 ms`) confirme qu'il reste perdant en *one-shot* (`84,0` vs `67,9 ms`).
> 4. **Long Contexte (`L = 128 → 2 048`), Saturation VRAM `PCIe Gen3` & Contrats `AnTT` (`LAB-06+` Points 4 & 1)** :
>    - **`Mamba-130M` dGPU** (`16,9–18,5 ms` plat, état $O(1)$ `90 MiB`/32 sess.) croise `Qwen2.5-Coder-1.5B` dès **`L = 512`** (`18,2` vs `20,5 ms`) et le bat **`3,47×`** à `L = 2 048` (`16,9` vs `58,7 ms`). **Côté CPU DDR4, c'est `Rattle 1T Simd8` (`30,21 ms/tok` plat) qui rend le crossover CPU possible dès `L = 1 024`** (`30,2` vs `33,4 ms` `Qwen-1.5B`, et **`1,94×`** à `2 048`), là où `Rust Rayon` (`86–94 ms`) échoue !
>    - Sur **`PCIe Gen3`**, les rechargements réels coûtent `1,44×` à `2,17×` plus cher que sur `PCIe Gen4` (`Mamba 80,9 ms`, `BitNet 148,7 ms`, `Qwen-1.5B 274,2 ms`). Sous pression réelle **`7 027 / 8 192 MiB`** (incluant `~2,0 GiB` WDDM bureau Windows + `3 300 MiB` pool KV), **`P1 PCIe Swap` perd `31,3 %` du wall** (`16` swaps, `5,45 req/s`) et `AnTT Reject` perd `33,3 %` du trafic (`11,19 req/s`), tandis que **`P4+` Hybride sans swap sert `24/24` requêtes à `15,18 req/s` (`2,79×` > `PCIe Swap`, `+35,7 %` > `AnTT Reject`)**. **`3 / 3` rejets compile-time `AnTT` vérifiés**.

---

## 1. Environnement Matériel, Modèles Vérifiés & Audit Phase 0 (`4 / 4` ✅)

Les **5 mêmes modèles ouverts HuggingFace (`~3,29 Go`)** ont été téléchargés dans `~/.cache/lab06_models/` avec **intégrité SHA-256 `9 / 9` fichiers identique bit-à-bit** à la Station 1, et exécutés sur **exactement les mêmes `.ptx` `sm_86`** (`lab06_phase0.ptx`, `lab06_llm_kernels.ptx`, `.version 9.2`).

- **Station 2 (Desktop WSL2)** : `Intel Core i5-10600KF @ 4,10 GHz` (`6C/12T`, AVX2, **sans iGPU**), `32 Go DDR4-2400`, `NVIDIA GeForce RTX 3070 8 Go` (`sm_86`, GDDR6 256-bit `448 GB/s`, Driver `621.47` / CUDA UMD `13.5`, PCIe Gen3 x16), `WSL2 Ubuntu-26.04` (kernel `6.18.33.2`).
- **Compilateurs** : `rustc 1.100.1` (`-O3 fat-LTO`, `target-cpu=native`), `Rattle` local (`Bazel 9.3.1`, `AnTT proved-o3`, 7/7 cibles positives prouvées + 3/3 cibles négatives rejetées à la compilation).
- **Spécificité sans iGPU (`i5-10600KF`)** : les binaires `lab06_phase0_dualgpu` et `lab06_j3_j4_constellation` détectent proprement l'absence de `DeviceType::IntegratedGpu` (`igpu_available = false`), exécutent la validation simultanée 2-tiers (`CPU DDR4 + RTX 3070 CUDA`) et ignorent proprement le placement `P3` (iGPU).

### Audit Phase 0 (`V0.3` — Exécution simultanée `CPU DDR4` + `dGPU RTX 3070`, matrice `32 MiB`)

| Métrique `phase0_v03_dualgpu.json` | Station 2 (`i5-10600KF + RTX 3070` WSL2) | Station 1 (`i7-13700H + UHD + RTX A1000` Fedora) | Analyse |
|---|---:|---:|---|
| **Init CUDA (`cuda_init_ms`)** | **`784,8 ms`** | `2 063,4 ms` | Plus rapide sur desktop |
| **`CPU` isolé vs simultané** | `7,74 ms` → `9,16 ms` (`1,183×`) | `2,29 ms` → `2,88 ms` (`1,257×`) | DDR4 vs DDR5 + 6C vs 14C |
| **`dGPU RTX` isolé vs simultané** | **`14,49 ms` → `14,51 ms` (`1,002×`)** | `49,85 ms` → `49,79 ms` (`0,999×`) | **RTX 3070 `3,44×` plus rapide**, GDDR6 100 % immunisée |
| **Gain net simultané vs séquentiel** | **`1,522×`** (`14,60` vs `22,23 ms`) | `1,271×` (`49,84` vs `63,36 ms`) | Parallélisme CPU+dGPU maximal sans iGPU |
| **Validation numérique (`max_abs_diff`)** | **`4,58e-5`** (hashes `cc6423d7...` / `7fd91751...` **identiques**) | `4,58e-5` (mêmes hashes) | **Accord strict `ok = true`** |

---

## 2. Jalon 1 (`J1`) — Coût Réel des Frontières Multi-Langages sous WSL2 (`all_checksums_exact = true`)

![Frontières IPC sous WSL2 et inférence réelle Qwen2.5 sur RTX 3070](Assets/lab06_i5_rtx3070_ipc_and_mmap.png)

### 2.1 Transport pur (aller-retour P50 / P99, 0 calcul) : impact majeur de la couche WSL2

| Frontière / Transport | `1,5 KiB` *(MiniLM)* | `3,5 KiB` *(Qwen)* | `384 KiB` *(Seq 128×768)* | `2 MiB` *(KV-slice)* | Ratio WSL2 vs Fedora `i7` (`1,5 KiB`) |
|---|---:|---:|---:|---:|---:|
| **Monolithique Rust** *(réf.)* | `0,100 µs` *(P99 `0,10`)* | `0,100 µs` *(P99 `0,10`)* | `13,70 µs` *(P99 `106,3`)* | `145,1 µs` *(P99 `404,3`)* | `1,59×` |
| **FFI `Rattle → Rust cdylib`** | **`0,100 µs`** *(P99 `0,10`)* | **`0,100 µs`** *(P99 `0,10`)* | **`11,90 µs`** *(P99 `28,2`)* | **`66,4 µs`** *(P99 `119,1`)* | **`4,77 ns/call`** *(0-copie, `dot_diff=0`)* |
| **POSIX SHM (`Rattle proved-o3`)** | **`0,500 µs`** *(P99 `1,50`)* | **`0,800 µs`** *(P99 `2,20`)* | **`81,0 µs`** *(P99 `142,7`)* | **`979,9 µs`** *(P99 `1 292`)* | **`1,11×`** *(quasi-immunisé WSL2 !)* |
| **UDS Binaire (`Rattle proved-o3`)** | `44,10 µs` *(P99 `102,3`)* | `48,20 µs` *(P99 `111,6`)* | `189,8 µs` *(P99 `269,0`)* | `1,10 ms` *(P99 `1,62 ms`)* | **`4,90×`** *(taxe syscall/sched WSL2)* |
| **UDS `JSON`** | `141,9 µs` *(P99 `255,9`)* | `203,8 µs` *(P99 `301,8`)* | **`12,24 ms`** *(P99 `14,3 ms`)* | **`74,56 ms`** *(P99 `87,8 ms`)* | `5,10×` |
| **`HTTP/1.1` `JSON`** | `239,2 µs` *(P99 `362,9`)* | `318,7 µs` *(P99 `441,3`)* | **`13,01 ms`** *(P99 `14,9 ms`)* | **`80,66 ms`** *(P99 `96,7 ms`)* | `5,23×` (**`1 215×`** > FFI à `2 MiB` !) |
| **gRPC `HTTP/2` + `Protobuf`** | `301,6 µs` *(P99 `481,2`)* | `311,4 µs` *(P99 `503,9`)* | `1,50 ms` *(P99 `2,20 ms`)* | **`8,62 ms`** *(P99 `12,3 ms`)* | **`9,13×`** *(loopback TCP+Hyper-V)* |

### 2.2 Survie du gain hybride `LAB-04` sur `i5-10600KF` (`-3,0 %` sur `EX24`)

| Étage mesuré *(baseline Mono Rust `i5`)* | `FFI Rattle↔Rust` | `POSIX SHM` *(Rust)* | `UDS Binaire` *(Rust)* | `gRPC HTTP/2` | `HTTP/1.1 JSON` | Verdict WSL2 |
|---|---:|---:|---:|---:|---:|---|
| **Routeur `1,5 KiB`** (`61,4 µs` Mono) | **`59,5 µs`** (`-3,1 %`) | **`61,3 µs`** (`-0,2 %`) | `122,5 µs` (`+99,5 %`) | `393,9 µs` (`+542 %`) | `382,5 µs` (`+523 %`) | **Seuls FFI & SHM survivent** |
| **Micro-Expert `3,5 KiB`** (`632,8 µs` Mono) | **`620,2 µs`** (`-2,0 %`) | **`628,2 µs`** (`-0,7 %`) | `742,7 µs` (`+17,4 %`) | `958,1 µs` (`+51,4 %`) | `1 120,5 µs` (`+77,1 %`) | **Même UDS efface le gain sous WSL2 !** |
| **Étage Mamba `3,5 KiB`** (`6,216 ms` Mono) | **`6,334 ms`** (`+1,9 %`) | **`6,198 ms`** (`-0,3 %`) | `6,403 ms` (`+3,0 %`) | `6,814 ms` (`+9,6 %`) | `7,274 ms` (`+17,0 %`) | **gRPC/HTTP détruisent le `-3,0 %` même à `6,2 ms`** |

---

## 3. Jalon 2 (`J2`) — `mmap` Réel (`~2,22 Go`), `H2D` `PCIe Gen3` & Duel 4 Modèles

### 3.1 Chargement zéro-copie `mmap` vs `read()+Vec<u8>` sous WSL2 `ext4`

| Modèle Réel *(Format · Taille)* | `mmap Cold` *(DONTNEED)* | `mmap Warm` *(Page Cache)* | `mmap WILLNEED` | `read() + Vec<u8>` | Gain `Warm mmap` vs `read()` | `RSS` / `PSS` |
|---|---:|---:|---:|---:|---:|---:|
| **`all-MiniLM-L6-v2`** (`90,9 Mo ST`) | `292,2 ms` (`0,31 GB/s`) | **`1,60 ms`** (`56,6 GB/s`) | `1,57 ms` | `74,07 ms` (`1,23 GB/s`) | **`46,2×`** | `89,9 / 87,8 Mo` |
| **`Qwen2.5-0.5B Q4_0`** (`428,7 Mo GGUF`) | `371,6 ms` (`1,15 GB/s`) | **`3,11 ms`** (`137,8 GB/s`) | `3,13 ms` | `255,29 ms` (`1,68 GB/s`) | **`82,1×`** | `416,1 / 413,8 Mo` |
| **`Mamba-130M`** (`516,6 Mo ST`) | `799,9 ms` (`0,65 GB/s`) | **`2,37 ms`** (`217,6 GB/s`) | `3,39 ms` | `260,20 ms` (`1,99 GB/s`) | **`109,6×`** | `591,8 / 589,1 Mo` |
| **`BitNet-2B I2_S`** (`1 187,8 Mo GGUF`) | `2 076,3 ms` (`0,57 GB/s`) | **`7,40 ms`** (`160,4 GB/s`) | **`5,44 ms`** | `1 346,13 ms` (`0,88 GB/s`) | **`181,8×`** | `1 233,5 / 1 230,8 Mo` |
| **Total Constellation (~`2,22 Go`)** | **`3 540,0 ms`** | **`14,49 ms`** | **`13,53 ms`** | **`1 935,7 ms`** | **`133,6×`** | — |

- **`H2D` `PCIe Gen3` Pageable vs Pinned (`422,78 Mo` `Qwen2.5-0.5B` → `RTX 3070`)** :
  - Transfert DMA pur : **Pinned = `33,01 ms` (`12,81 GB/s`)** vs **Pageable = `67,90 ms` (`6,23 GB/s`)** → gain DMA pur **`2,06×`** (contre `1,35×` sur Linux natif, WDDM pénalisant fortement le pageable).
  - Copie CPU *staging* `mmap → pinned` : **`51,00 ms`** → total *one-shot* = `84,01 ms > 67,90 ms` : **même loi universelle vérifiée** (pinned rentable uniquement en *streaming* réutilisé).

### 3.2 Inférence réelle des 4+1 modèles (`Rust` vs `Rattle proved-o3` vs `Rattle-CUDA proved-o3`)

| Modèle & Tâche Réelle | `Rust CPU` *(i5 DDR4)* | `Rattle CPU proved-o3` | `Rust / CUDA` *(RTX 3070)* | **`Rattle-CUDA proved-o3`** *(RTX 3070)* | Validation & Enseignement clé |
|---|---:|---:|---:|---:|---|
| **`all-MiniLM-L6-v2`** (`91 Mo ST`) | `67,10 ms/req` | — | — | — | `cos_sim` `0,3025` vs `0,0927` (**identique `i7`**) |
| **`Router + Verifier`** (`149 Ko ST`, 36 req.) | ~`40 µs` | **`36,3 µs`** *(P99 `81,9 µs`, `2,41 Mo` RSS)* | — | — | **`36 / 36` (`100 %`)**, hash `6cd73d2822e0795d` **identique `i7`** |
| **`Qwen2.5-0.5B Q4_0`** (`15` + `16` tok) | `7,91 tok/s` (`TPOT 126,4 ms`, `TTFT 1 674 ms`) | — | **`168,21 tok/s`** (`TPOT 5,95 ms`, `TTFT 60,6 ms`, `990 Mo` HWM) | **`161,55 tok/s`** *(pic **`196,0 tok/s`**, `TPOT 6,19 ms`, `TTFT 66,7 ms`, **`476,6 Mo` RSS**)* | **`16 / 16` tokens bit-exact** (`"The capital of France is Paris."`), **`+22,5 %`** vs `RTX A1000` ! |
| **`Qwen2.5-Coder-1.5B Q4_0`** (`LAB-06+`) | — | — | **`117,9 tok/s`** (`TPOT 8,48 ms`, `1 001,5 MiB` VRAM) | — | **`2,20×` plus rapide que `RTX A1000` (`53,6 tok/s`)** ! |
| **`Mamba-130M`** (`517 Mo ST`, `1T`) | `58,25 ms/tok` (`17,17 tok/s`) | **`36,27 ms/tok`** (**`27,57 tok/s`**, `711,7 Mo` RSS) | — | — | **Rattle `1T Simd<f32,8>` bat `Rust 1T` par `1,61×` et `Rust Rayon` par `3,68×` !** |
| **`Mamba-130M`** (`517 Mo ST`, `MT`) | `133,62 ms/tok` (`7,48 tok/s`, Rayon 12T) | `74,84 ms/tok` (`13,36 tok/s`, `8T`) | **`16,69 ms/tok`** (`59,9 tok/s`, `342 MiB` VRAM) | — | **Effondrement Rayon sur DDR4-2400** (`133,6 ms` vs `13,7 ms` sur `i7 DDR5`) ; même `Rattle 8T` bat Rayon ! |
| **`BitNet-b1.58-2B-4T`** (`1,19 Go I2_S`) | `400–630 ms/tok` (`1,59–2,50 tok/s`, Rayon) | **`391,90 ms/tok`** (`2,55 tok/s`, `8T`) · `838,6 ms` (`1T`) | **`21,63 ms/tok`** (`46,2 tok/s`, `497 MiB` VRAM) | — | `code3_unused = 0`, **`max_diff = 2,09e-7`** CPU↔dGPU (hash `23b934358877c9a6` **identique `i7`**) |

---

## 4. Jalons 3 & 4 (`J3`/`J4`) + `LAB-06+` Points 2 & 3 — Le Renversement `P4` vs `P4+` sur Station Fixe

![Mamba Rattle 1T concurrent et renversement P4+ sur i5-10600KF + RTX 3070](Assets/lab06_i5_rtx3070_placements_and_p4plus.png)

### 4.1 `J3` — Placements réels (`N = 36` requêtes, `4` gen tok, boot 4 modèles = `737,3 ms`, sans iGPU)

Contention mesurée `CPU Mamba || dGPU BitNet` (VRAM GDDR6 dédiée, sans iGPU) : **`CPU slowdown = 0,949×`** (`130,1 → 123,5 ms`) et **`dGPU slowdown = 1,038×`** (`21,63 → 22,45 ms`) — **quasi-zéro interférence entre DDR4 et GDDR6**.

| Placement (`N = 36` réelles) | Répartition réelle | `Wall` (s ↓) | Débit (`req/s` · `tok/s` ↑) | `TTFT` `P50` / `P99` (ms ↓) | `TPOT` `P50` / `P99` (ms ↓) | `E2E` `P50` / `P99` (ms ↓) | `dGPU W` · `tok/J` | Verdict Station 2 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`P0` Tout-CPU** | CPU : BitNet+Mamba+Qwen | `37,91 s` | `0,95` · `3,80` | `2 513` / `7 662` | `297,5` / `2 073` | `3 826` / `9 355` | `33,3 W` · `0,11` | Impraticable sur DDR4 |
| **`P1` Tout-dGPU** | RTX 3070 : BitNet+Mamba+Qwen | `4,198 s` | `8,58` · `34,31` | `493` / `1 313` | `47,3` / `261,6` | `672` / `1 409` | `53,2 W` · `0,64` | Référence mono-GPU (bridée WDDM sur BitNet/Mamba) |
| **`P2` Hybride Naïf** | CPU : BitNet+Mamba · RTX : Qwen | `29,69 s` | `1,21` · `4,85` | `1 806` / `16 290` | `211,3` / `4 360` | `2 310` / `22 239` | `39,6 W` · `0,12` | Catastrophique (`7,1×` pire que `P1`) |
| **`P3` 3-Tiers iGPU** | *(Non applicable — `i5-10600KF` sans iGPU)* | — | — | — | — | — | — | Skipped proprement |
| **`P4` Hybride `Rust Rayon`** | CPU `Rayon` : Mamba \|\| RTX : Qwen+BitNet | `8,964 s` | `4,02` · `16,06` | **`171,7`** / `7 244` | **`26,3`** / `183,8` | **`250,7`** / `7 502` | `42,9 W` · `0,37` | **Piège `Rayon DDR4`** : bon `P50`, mais **2,1× plus lent que `P1`** ! |
| 🏆 **`P4+` Maître `Rattle proved-o3`** *(LAB-06+ P3C)* | **CPU `Rattle 1T` : Router+Mamba \|\| FFI RTX : Qwen+BitNet** | **`2,461 s`** (**`-41,4 %`**) | **`14,63` · `58,5`** (**`+70,5 %`**) | `289,8` / **`416,1`** (**`-68,3 %`**) | `37,4` / **`63,7`** (**`-75,7 %`**) | — (`1 440 Mo` RSS) | — | **VAINQUEUR ABSOLU (`1,71×` > `P1`, `3,64×` > `P4` Rayon !)** |

### 4.2 `LAB-06+` Point 2 — Parallélisme `Mamba-130M` sur `i5-10600KF DDR4` (`K = 1 → 8`)

| Concurrence $K$ *(1 thread/req.)* | `Rust 1T × K` (`tok/s` ↑ · `ms/tok`) | 🏆 **`Rattle proved-o3 1T Simd<f32, 8> × K`** (`tok/s` ↑ · `ms/tok`) | Ratio **`Rattle / Rust 1T`** | vs `Rust Rayon` DDR4 (`9,67 tok/s`) | vs `RTX 3070` WSL2 (`59,9 tok/s`) |
|---:|---:|---:|---:|---:|---:|
| **`K = 1`** | `17,17 tok/s` (`58,25 ms`) | **`28,57 tok/s`** (`34,58 ms`) | **`1,66×`** | **`2,96×`** | `0,48×` |
| **`K = 2`** | `31,48 tok/s` (`63,52 ms`) | **`57,90 tok/s`** (`34,10 ms`) | **`1,84×`** | **`5,99×`** | `0,97×` *(quasi-parité RTX dès 2 cœurs !)* |
| **`K = 4`** | `48,06 tok/s` (`83,22 ms`) | **`68,00 tok/s`** (`57,12 ms`) | **`1,41×`** | **`7,03×`** | **`1,14×`** *(bat la RTX 3070 WSL2 !)* |
| **`K = 6`** | `63,29 tok/s` (`94,80 ms`) | `61,88 tok/s` (`95,68 ms`) | `0,98×` | **`6,40×`** | **`1,03×`** |
| **`K = 8`** | `65,27 tok/s` (`122,58 ms`) | **`74,89 tok/s`** (`105,02 ms`, **`365,0 Mo` RSS**) | **`1,15×`** | **`7,75×`** | **`1,25×` (pour `0 MiB` VRAM !)** |

### 4.3 `J4` & `LAB-06+` Point 3 — Montée en charge `N = 1 → 64` (Zéro plafond thermique sur Desktop !)

| Charge $N$ *(conc.)* | `P1 Tout-dGPU` (`req/s` · `TTFT P50/P99` · `W`) | `P4` Hybride `Rust Rayon` (`req/s` · `TTFT P99`) | 🏆 **`P4+` Maître `Rattle proved-o3` FFI** (`req/s` · `tok/s` · `TTFT P50/P99` · `TPOT P99`) | Gain **`P4+` vs `P1`** |
|---|---|---|---|---|
| **`N = 1`** *(1)* | `3,27 req/s` · `150 / 150 ms` · `28,7 W` | `2,91 req/s` · `190 ms` | — | — |
| **`N = 4`** *(4)* | `5,45 req/s` · `602 / 641 ms` · `29,4 W` | `4,29 req/s` · `645 ms` | — | — |
| **`N = 16`** *(8)* | `8,47 req/s` · `623 / 1 357 ms` · `54,6 W` | `3,96 req/s` · `3 667 ms` | **`15,49 req/s`** (`62,0 tok/s`) · `329` / **`496,8 ms`** · `68,7 ms` | **`+82,9 %` (`1,83×`) · `-63,4 %` P99** |
| **`N = 36`** *(6)* | `8,58 req/s` · `493 / 1 313 ms` · `53,2 W` | `4,02 req/s` · `7 244 ms` | **`14,63 req/s`** (`58,5 tok/s`) · `290` / **`416,1 ms`** · `63,7 ms` | **`+70,5 %` (`1,71×`) · `-68,3 %` P99** |
| **`N = 64`** *(8)* | `8,02 req/s` · `541 / 1 939 ms` · `51,1 W` | `6,18 req/s` · `4 922 ms` | **`16,04 req/s`** (`64,1 tok/s`) · `314` / **`630,4 ms`** · `159,1 ms` | **`+100,0 %` (`2,00×` !) · `-67,5 %` P99** |

- **`SHM spin+futex` vs *busy-spin* (`LAB-06+` Point 3A/3B)** : `SHM busy-spin` consomme **`100,0 %`** d'un cœur CPU au repos (`33,1 µs` rafale), contre **`0,0 %` CPU au repos** pour `SHM spin200+futex` (`93,5 µs` rafale / `138,7 µs` espacé `2 ms`) et `SHM pure futex` (`88,0 µs` rafale / `110,3 µs` espacé). En `P4` `Rayon` saturé (`N=36`), `Mono` (`8 842 ms`), `SHM+futex` (`8 804 ms`) et `UDS` (`8 754 ms`) sont à parité stricte, et sont tous **écrasés `3,6×` par le Maître `Rattle proved-o3` FFI (`2 461 ms`, `1 440 Mo` RSS)**.
- **Frontières *live* `J4` (`N=36`)** : le coût réseau sur `1,5 KiB` en streaming (`10 hops/req`) sous WSL2 vaut `1,98 ms/req` en `gRPC HTTP/2` (`3,66×` plus élevé que Linux natif) et `1,61 ms/req` en `HTTP/1.1 JSON` (`4,50×` plus élevé), confirmant que sous WSL2 l'avantage de `FFI` et `SHM+futex` est encore plus prononcé.
- **Contrats formels `AnTT proved-o3` (`rattle_contracts_neg`)** : **`3 / 3` rejets compile-time confirmés localement** (`neg_vram_overflow` `3,71 s`, `neg_mmap_oob` `2,79 s`, `neg_route_oob` `3,01 s`).

---

## 5. `LAB-06+` Points 4 & 1 — Séquences Longues (`L = 128 → 2 048`) & Saturation VRAM `PCIe Gen3`

![Long contexte L=128 à 2048 et saturation VRAM PCIe Gen3 sur RTX 3070](Assets/lab06_i5_rtx3070_long_context_and_spillover.png)

### 5.1 Point 4 — Loi $O(L)$ GQA vs $O(1)$ Mamba sur `RTX 3070` (`+32` tokens générés)

| Modèle & Tier Silicium | `L = 128` (`TTFT` · `TPOT`) | `L = 512` (`TTFT` · `TPOT`) | `L = 1 024` (`TTFT` · `TPOT`) | `L = 2 048` (`TTFT` · `TPOT` · `KV/State 32 sess.`) | Verdict Station 2 |
|---|---|---|---|---|---|
| **`Qwen2.5-0.5B Q4_0`** *(RTX 3070)* | `0,66 s` · **`8,47 ms`** (`118,0 tok/s`) | `4,18 s` · **`14,39 ms`** (`69,5 tok/s`) | `13,96 s` · `26,45 ms` (`37,8 tok/s`) | `49,28 s` · `46,75 ms` (`21,4 tok/s`) · `1 560 MiB` | `5,5×` ralentissement TPOT (`128 → 2 048`) |
| **`Qwen2.5-Coder-1.5B Q4_0`** *(RTX 3070)* | `1,09 s` · `10,89 ms` (`91,9 tok/s`) | `6,55 s` · `20,47 ms` (`48,9 tok/s`) | `19,72 s` · `33,42 ms` (`29,9 tok/s`) | `65,63 s` · `58,65 ms` (`17,0 tok/s`) · **`3 640 MiB`** | `2,20×` > `RTX A1000` court, mais `5,4×` ralentissement à `2 048` |
| 🏆 **`Mamba-130M`** *(RTX 3070)* | `2,01 s` · `18,00 ms` (`55,6 tok/s`) | `9,05 s` · **`18,21 ms`** (`54,9 tok/s`) | `22,13 s` · **`18,51 ms`** (`54,0 tok/s`) | **`35,21 s`** · **`16,92 ms`** (`59,1 tok/s`) · **`90 MiB`** | Croise `Qwen-1.5B` dès **`L = 512`**, bat `Qwen-1.5B` **`3,47×`** à `2 048` ! |
| 🏆 **`Mamba-130M` `Rattle 1T`** *(CPU DDR4 · `0 MiB` VRAM)* | `30,21 ms` plat *(vérifié `160` tok, `33,1 tok/s`, `365 Mo` RSS)* | `30,21 ms` plat | **`30,21 ms`** *(bat `Qwen-1.5B` `33,42 ms` !)* | **`30,21 ms`** *(bat `Qwen-0.5B` `1,55×` & `Qwen-1.5B` **`1,94×`** !)* · `90 MiB RAM` | **`Rattle 1T` sauve le crossover CPU sur `DDR4` dès `L = 1 024` !** |
| **`Mamba-130M` `Rust Rayon`** *(CPU DDR4)* | `11,78 s` · `90,36 ms` | `46,32 s` · `93,66 ms` | `60,50 s` · `92,29 ms` | `172,91 s` · `86,33 ms` (`11,6 tok/s`) | Trop lent sur DDR4 (`3×` pire que `Rattle 1T`) |

### 5.2 Point 1 — Saturation VRAM réelle sous `WDDM + PCIe Gen3` (`7 027 / 8 192 MiB`, `24` requêtes)

Sous Windows + WSL2, le bureau WDDM occupe déjà `~1 980 MiB` sur les `8 192 MiB` de la `RTX 3070`, laissant **`~6,05 GiB` réellement disponibles** pour WSL2. Avec `Qwen2.5-Coder-1.5B` (`889,5 MiB`) + `Qwen2.5-0.5B` + `BitNet-2B` (`496,9 MiB`) + pool KV réel `3 300 MiB`, la carte atteint **`7 027 / 8 192 MiB`** (`85,8 %`, soit `~5 047 MiB` pour le processus).
Temps réels mesurés de rechargement sur **`PCIe Gen3`** : **`Mamba-130M = 80,9 ms`** (`1,44×` > Gen4) · **`BitNet-2B = 148,7 ms`** (`1,55×` > Gen4) · **`Qwen2.5-Coder-1.5B = 274,2 ms`** (`2,17×` > Gen4 !).

| Stratégie sous pression réelle `7 027 / 8 192 MiB` (`24` req.) | `Wall` (s ↓) | Débit effectif (`req/s` ↑) | Requêtes servies / rejetées | Swaps `PCIe Gen3` & temps perdu | `TTFT` `P50 / P99` | Verdict Station 2 |
|---|---:|---:|---:|---:|---:|---|
| **`P1_spillover_pcie_swap`** *(éviction PCIe Gen3)* | `4,406 s` | `5,45 req/s` (`21,8 tok/s`) | `24 / 24` (`0 %` rejet) | **`16` swaps · `1 378 ms` (`31,3 %` du wall !)** | `181,9` / `223,1 ms` | **Effondré par `PCIe Gen3` (`86,1 ms`/swap moy.)** |
| **`P1_antt_strict_reject`** *(garde-fou `AnTT`)* | `1,430 s` | `11,19 req/s` | **`16 / 24` (`33,3 %` rejetés)** | `0` swap · `0` OOM | `53,5` / `93,2 ms` | Sûr mais sacrifie 1/3 des requêtes |
| 🏆 **`P4+` Hybride sans swap** *(RTX `Qwen1.5B+BitNet` \|\| CPU `Mamba 1T`)* | **`1,581 s`** | **`15,18 req/s`** (`60,7 tok/s`) | **`24 / 24` (`0 %` rejet)** | **`0` swap (`0 ms`) · `0` OOM** | `242,2` / **`479,2 ms`** | **`2,79×` > `PCIe Swap`, `+35,7 %` > `AnTT Reject` !** |

---

## 6. Duel Inter-Machines (`i5-10600KF + RTX 3070 WSL2` vs `i7-13700H + RTX A1000 Fedora 44`)

![Comparatif inter-machines i5-10600KF + RTX 3070 vs i7-13700H + RTX A1000](Assets/lab06_cross_machine_i5_vs_i7.png)

| Dimension Mesurée | 🖥️ `i5-10600KF + RTX 3070 8GB` *(DDR4 · PCIe Gen3 · WSL2)* | 💻 `i7-13700H + Intel UHD + RTX A1000 6GB` *(DDR5 · PCIe Gen4 · Fedora 44)* | Loi Physique / Système Révélée |
|---|---:|---:|---|
| **`Qwen2.5-Coder-1.5B Q4_0`** *(dGPU, court)* | **`117,9 tok/s`** (`8,48 ms`) | `53,6 tok/s` (`18,67 ms`) | **Bande passante GDDR6** (`448` vs `192 GB/s` → **`2,20×`**) |
| **`Qwen2.5-0.5B Q4_0`** *(Rust / Rattle-CUDA)* | **`168,2` / `161,6 tok/s`** *(pic `196` · RSS `477 Mo`)* | `137,4` / `137,0 tok/s` *(RSS `546 Mo`)* | **`RTX 3070` `+22,5 %`** · `Rattle-CUDA` sobre sur les 2 |
| **`BitNet-2B I2_S` / `Mamba-130M`** *(dGPU eager)* | `46,2` / `59,9 tok/s` | **`94,6` / `128,6 tok/s`** | **Taxe WDDM `/dev/dxg` WSL2 (`2,1×`)** sur launches *eager* → `cuGraph` impératif sous WSL2 |
| **`Mamba-130M` CPU (`Rayon` vs `Rattle 1T × 8`)** | `9,67` → **`74,89 tok/s`** (**`7,75×`**) | `63,4` → **`198,40 tok/s`** (**`3,13×`**) | `DDR5` (`2,65×` > `DDR4`), mais **`Rattle 1T × 8` bat le dGPU sur les 2 stations** (`1,25×` & `1,54×`) ! |
| **`J1` IPC (`1,5 KiB`)** `FFI` / `SHM` / `UDS` / `gRPC` | `0,10` / **`0,50`** / `44,1` / `301,6 µs` | **`0,035`** / **`0,45`** / **`9,0`** / **`33,0 µs`** | **`FFI` & `SHM` traversent WSL2 intactes** ; `UDS`/`gRPC` paient `5×`–`9×` |
| **Reload `PCIe`** (`Mamba` / `BitNet` / `Qwen-1.5B`) | `80,9` / `148,7` / `274,2 ms` *(Gen3)* | **`56,3` / `96,2` / `126,2 ms`** *(Gen4)* | `PCIe Gen3` alourdit encore le *swapping* (`1,44×`–`2,17×`) |
| **`P1` vs `P4 Rayon` vs `P4+ Rattle` (`N=64`)** | `8,02` vs `6,18` vs **`16,04 req/s`** (**`2,00×` vs `P1` !**) | `18,50` vs `18,44` vs **`23,52 req/s`** (**`+27,1 %` vs `P1`**) | **Desktop = zéro plafond thermique** ; **`P4+` Maître Rattle triomphe universellement** |
| **Saturation VRAM (`P1 Swap` vs `P4+`)** | `5,45` vs **`15,18 req/s`** (**`2,79×` !**) | `6,01` vs **`12,13 req/s`** (**`2,02×`**) | **`P4+` sans swap gagne encore plus fort sur `RTX 3070` (`+25 %` absolu vs `i7`!)** |

---

## 7. Données Brutes & Reproductibilité

- **JSON consolidé Station 2** : `Resultats/results_lab06_i5_10600kf_rtx_3070.json`
- **16 JSON détaillés par jalon** : `Resultats/i5_10600kf_rtx_3070/` (`phase0_v03_dualgpu.json`, `j1_*`, `j2_*`, `j3_*`, `j4_*`, `lab06plus_p1..p4*.json`)
- **Graphiques Station 2 & Comparatif** : `Assets/lab06_i5_rtx3070_*.png` & `Assets/lab06_cross_machine_i5_vs_i7.png`
- **Preuve formelle `AnTT`** : `7 / 7` cibles positives `proved-o3` + **`3 / 3` rejets compile-time** (`neg_vram_overflow`, `neg_mmap_oob`, `neg_route_oob`).
