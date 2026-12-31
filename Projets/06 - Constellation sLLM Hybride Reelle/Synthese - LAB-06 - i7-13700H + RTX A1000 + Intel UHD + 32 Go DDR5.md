---
type: analyse-machine
projet: LAB-06
machine: i7-13700H + RTX A1000 + Intel UHD + 32 Go DDR5
cpu: 13th Gen Intel Core i7-13700H (14C/20T, AVX2/AVX-VNNI, 24 MiB L3)
igpu: Intel(R) Graphics (RPL-P) (Vulkan 1.4.363 Mesa 26.3.2, DDR5 partagée)
gpu: NVIDIA RTX A1000 6GB Laptop GPU (GA107GLM, sm_86, 6 144 MiB GDDR6, 35 W TGP, Driver 620.85.02 / CUDA 13.5)
ram: 32 Go DDR5
os: Fedora 44 Linux natif (Linux 7.3.11-200.fc44.x86_64 x86_64)
statut: termine
date_mesure: 2026-12-31
date_maj: 2026-12-31
donnees_json: Resultats/results_lab06_i7_13700h_rtx_a1000.json
tags:
  - cat/analyse
  - lab
  - lab06
  - synthese-machine
  - machine/i7-13700h-rtxa1000
  - constellation-sllm
  - rust
  - rattle
  - cuda
  - wgpu
  - ipc
  - gguf
  - safetensors
  - antt
---

# 💻 Synthèse LAB-06 — Constellation sLLM Hybride Réelle (`i7-13700H + Intel UHD + RTX A1000 6GB`)

← [[00 - Dashboard Projet|Dashboard LAB-06]] | [[03 - Blueprint Constellation Scientifique v1 (Synthese LAB-04 + LAB-05 + LAB-06+)|Blueprint Constellation Scientifique v1]] | [[02 - Protocole & Verification Phase 0 - LAB-06|Protocole & Phase 0]] | [[Projets/04 - Benchmark Architectures Reseaux de Neurones & Constellation sLLM/03 - Synthese Globale LAB-04 & Guide Constellation sLLM|LAB-04 Constellation]] | [[00 - Dashboard Lab|Dashboard Général du Lab]]

> [!summary] Verdict Final LAB-06 — **OUI, l'architecture hybride bat le Tout-dGPU (`+18,4 %` débit, `-40,6 %` `TTFT P99`, `-342 MiB` VRAM, `+10,1 %` `tok/J`), MAIS elle échoue lourdement (`-67 %` à `-74 %`) dès qu'on place naïvement un expert 2B sur CPU/iGPU ou qu'on franchit une frontière réseau/JSON sur des étages fins ou des tenseurs**
> 1. **Frontières multi-langages & IPC (`J1` + `J4`) — Loi des deux régimes** :
>    - Sur **micro-étages** (`<= 3 ms`, comme `LAB-04 EX24` où le gain hybride vaut `-3,0 %` à `-10,4 %`) ou sur le **plan tenseur** (`>= 384 KiB`), **seuls `FFI in-process` (`1,496 ns/call`, zéro-copie) et `POSIX SHM` (`0,45 µs`) préservent le gain hybride**. `UDS binaire` (`5,2–9,0 µs`) l'efface sous `150 µs` ; **`gRPC HTTP/2` (`33–42 µs` / `911 µs` à `384K`)** et **`HTTP/1.1 JSON` (`46–88 µs` / `8,94 ms` à `384K` / `46,7 ms` à `2 MiB`)** le **détruisent complètement** (`+246 %` à `+335 %` sur un routeur `25 µs`, `2,0×` en `P99` même sur un étage Mamba `2,6 ms`).
>    - En revanche, sur une **constellation réelle `130M–2B`** à grain grossier (`TTFT 120–250 ms`), **2 appels plan-contrôle `1,5 KiB`** en `gRPC`/`HTTP/1.1` (`0,13–0,21 ms/req`) restent négligeables (`< 0,2 %`), tandis qu'un transfert **plan-tenseur `384 KiB` en `HTTP/1.1 JSON`** fait grimper le **`TTFT P99` à `1 341 ms`** (`+58 %` vs `848 ms` Mono). De plus, sous saturation CPU `Rayon`, un daemon `SHM` *busy-spin* vole 1 cœur (`2,046 s` vs `1,975 s` pour `UDS` bloquant).
> 2. **Placement hétérogène simultané (`J3` + `J4`) — L'hybride naïf perd, l'hybride conscient du ratio mémoire/bande passante gagne** :
>    - Toute la constellation réelle (`Qwen2.5-0.5B Q4_0` + `BitNet-2B I2_S` + `Mamba-130M` + 16 slots KV) tient dans **`1 193 MiB` VRAM** (`1 342 MiB` pic NVML = **`21,8 %`** des `6 144 MiB`).
>    - **Placement naïf (`P2` CPU BitNet+Mamba / `P3` iGPU Intel UHD BitNet)** : **battu `3,0×` à `3,8×`** par `P1 Tout-dGPU` (`1,95 s` / `73,7 tok/s` vs `5,92 s` `P2` et `7,50 s` `P3`) car `BitNet-2B I2_S` paie une pénalité **`6,1×` sur CPU DDR5 (`64,4 ms/tok`)** et **`12,0×` sur Intel UHD (`126,6 ms/tok`)** face à la `RTX A1000` (`10,6 ms/tok`), tout en infligeant **`+14,6 %` à `+21,7 %` de contention DDR5** au CPU. *(Paradoxe remarquable : `P3` obtient le meilleur `TTFT P50` à `117 ms` en libérant CPU et dGPU pour 2/3 des requêtes, mais explose à `5 820 ms` en `TTFT P99` à cause de la file BitNet sur iGPU.)*
>    - **Placement hybride intelligent (`P4` : CPU DDR5 `MiniLM` + `Rattle Router/Verif` + `Mamba-130M` en parallèle réel avec dGPU RTX `Qwen2.5` + `BitNet-2B`, `851 MiB` VRAM)** : **bat `P1 Tout-dGPU` sur tous les fronts** : **`+18,4 %` débit à `N=16`** (`20,74` vs `17,52 req/s`), **`+5,8 %` débit et `-40,6 %` `TTFT P99` à `N=36`** (`616,6` vs `1 038,4 ms`), **`+10,1 %` d'efficacité énergétique (`3,00` vs `2,72 tok/J`)**, et **`-342 MiB` (`-28,7 %`) de VRAM libérée**. Au-delà (`N = 32..64`), l'enveloppe thermique partagée du châssis laptop (`CPU 100 °C` + `dGPU 33,5 W`) ramène le débit à parité (`18,44` vs `18,50 req/s`), mais `P4` conserve **`-30,7 %` sur `TTFT P50`** et **`-19,8 %` sur `TTFT P99`**.
> 3. **Vrais poids & Rattle `proved-o3` (`J2` + `J4`) — Renversement `1T` vs `MT` et victoire `Rattle-CUDA`** :
>    - **`Rattle-CUDA proved-o3`** sur `Qwen2.5-0.5B-Instruct Q4_0` (`16/16` tokens bit-exact `"The capital of France is Paris."`) égale `Rust/CUDA` en débit (**`137,0` vs `137,4 tok/s`**), réduit le **`TTFT` de `-18,8 %`** (`73,3` vs `90,3 ms`) et économise **`-90,3 Mo` de RAM** (`546,1` vs `636,5 Mo`).
>    - Sur **`Mamba-130M`** réel (`517 Mo SafeTensors`), **`Rattle proved-o3 1T Simd<f32, 8>` (`21,73 ms/tok`, `46,0 tok/s`) écrase `Rust 1T` (`42,28 ms/tok`) par `1,95×`**, mais en mono-requête multi-thread `Rust Rayon` (`13,66 ms/tok`) devance `Rattle 8T` (`28,85 ms/tok`) faute de thread-pool persistant dans Rattle (`96` barrières OS/token).
>    - **`AnTT proved-o3`** prouve la couche critique (`rattle_safe_contracts`, 0 `unsafe`, 0 axiome) et bloque **`3 / 3` violations à la compilation** (`neg_vram_overflow`, `neg_mmap_oob`, `neg_route_oob`).

> 4. **Extension `LAB-06+` (Points 1 à 4 — Percée du plafond thermique, `Mamba 198 tok/s CPU`, Long Contexte `2 048` & Saturation réelle `6 GiB VRAM`)** :
>    - **Point 2 (`Mamba-130M` concurrent `K = 1 → 8`)** : **`Rattle proved-o3 1T Simd<f32, 8> × 8`** atteint **`198,40 tok/s` sur CPU DDR5** (`0 MiB` VRAM, `365 Mo` RSS) — **`1,99×`** devant `Rust 1T × 8` (`99,84 tok/s`), **`3,13×`** devant `Rust Rayon` sérialisé (`63,38 tok/s`), et **`1,54×` plus rapide que `Mamba-130M` sur la `RTX A1000`** (`128,6 tok/s`) !
>    - **Point 3 (`SHM spin+futex` + Maître `Rattle proved-o3 → Rust cdylib`)** : `SHM spin+futex` ramène le CPU au repos de **`98,0 %` à `0,0 %`** et récupère `-101 ms` sous charge saturée. Surtout, l'orchestrateur maître **`P4+` `Rattle proved-o3` (`Router/Verif AnTT` + `Mamba 1T` concurrent → `dlopen` FFI `MiniLM` + `RTX Qwen/BitNet`, `851 MiB` VRAM)** atteint **`23,61 req/s` (`94,5 tok/s`)** à `N=36` (**`+28,2 %`** vs `P1`, **`-60,4 %` `TTFT P99`** à `411 ms`, `-125 Mo` RAM) et **perce le plafond thermique laptop à `N=64`** (**`23,52 req/s`**, **`+27,1 %`** vs `P1`, `TPOT P99 47,4 ms` vs `197,4 ms` sous `P4` Rayon).
>    - **Point 4 (Séquences longues `L = 128 → 2 048` + `32` gen tok, incluant `Qwen2.5-Coder-1.5B-Instruct Q4_0` + `Q6_K`)** : **`Mamba-130M` CPU DDR5 (`TPOT` plat `17,6 → 17,9 ms`, état $O(1)$ `90 MiB` / 32 sess.) croise et bat `Qwen2.5-0.5B` dGPU dès `L = 512`** (`17,7 ms`), puis devient **`2,88×` plus rapide en `TPOT` à `L = 2 048`** (`17,9` vs `51,7 ms`) et **`3,91×`** face à `Qwen2.5-Coder-1.5B` (`70,1 ms`, dont le KV-cache `32` sessions atteint **`3 640 MiB`**, `40,4×` plus gros que Mamba !).
>    - **Point 1 (Saturation réelle `6 144 MiB` VRAM sur `RTX A1000`, `5 246 MiB` actifs)** : le *PCIe swapping* réel (`56,3 ms` Mamba / `96,2 ms` BitNet / `126,2 ms` Qwen-1.5B) brûle **`29,3 %`** du temps total (`16` swaps) et effondre `P1` à **`6,01 req/s`** (`3,99 s`) ; le rejet strict `AnTT` évite tout OOM mais rejette **`33,3 %`** des requêtes (`8,19 req/s`) ; **`P4+` Hybride sans swap** sert **`24 / 24` requêtes (`0` swap, `0 %` rejet)** à **`12,13 req/s` (`1,98 s`, `2,02×` plus rapide que `P1 PCIe Swap`)** !

---

## 1. Protocole, Modèles Ouverts Réels & Audit Phase 0 (`4 / 4` ✅)

Tous les benchmarks de `LAB-06` utilisent **exclusivement de vrais modèles ouverts HuggingFace (*ungated*)** stockés hors Git dans `~/.cache/lab06_models/` (~2,22 Go, intégrité vérifiée par SHA-256 dans `manifest.json`) et chargés par `mmap` zéro-copie dans nos moteurs *from scratch* en `Rust`, `Rattle proved-o3`, `CUDA PTX sm_86` et `wgpu Vulkan`.

| Rôle dans la Constellation | Modèle Réel (HuggingFace) | Format & Quant | Taille Disque | Tenseurs | Vérification Empirique |
|---|---|---|---:|---:|---|
| **1. Encodeur Sémantique** | `sentence-transformers/all-MiniLM-L6-v2` (BERT 6L, $D=384$) | `SafeTensors` (`FP32`) | `90,87 Mo` | `104` | `15,93 ms/req` CPU · `cos_sim` intra-domaine `0,302` vs inter `0,093` |
| **2. Routeur & Vérificateur** | `router_verifier.safetensors` (ResMLP `384→64→3` + Verif `384→32→2`) | `SafeTensors` (`FP32`) | `0,15 Mo` | `8` | **`36 / 36` (`100 %`)** sur vrais embeddings MiniLM · `12,81 µs` P50 (`Rattle proved-o3`, `2,39 Mo` RSS) |
| **3. Expert Q&A Ternaire** | `microsoft/bitnet-b1.58-2B-4T-gguf` (`ggml-model-i2_s.gguf`, 30L, $D=2560$) | **`GGUF v3` (`I2_S`)** | `1 187,80 Mo` | `332` | **`code3_unused = 0 / 262 144`**, `scale = 1,21885`, **`max_diff = 0,0`** CPU↔iGPU et **`2,09e-7`** CPU↔dGPU (hash `23b934358877c9a6` identique sur les 3 tiers) |
| **4. Expert Long Contexte** | `state-spaces/mamba-130m-hf` (Mamba S6 24L, $D=768, E=1536, N=16$) | `SafeTensors` (`FP32`) | `516,57 Mo` | `242` | Hash identique `e3dfeecef52e75b8` Rust↔Rattle · `max_diff = 7,15e-5` CPU↔dGPU |
| **5. Expert Décodeur GQA** | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` (`qwen2.5-0.5b-instruct-q4_0.gguf`, 24L, `14Q/2KV`) | **`GGUF v3` (`Q4_0`/`Q8_0`)** | `428,73 Mo` | `291` | **`16 / 16` tokens bit-exact** (`"The capital of France is Paris.<\|im_end\|>"`) sur Rust CPU, Rust/CUDA et `Rattle-CUDA proved-o3` |

### Découvertes critiques de la Phase 0 (`V0.1` → `V0.4`)

- **Asymétrie formelle `Rust ↔ Rattle proved-o3` (`V0.2`)** : l'audit du modèle de menace (`THREAT_MODEL_DETAILS.md`) confirme que `rattle_join` (Rust appelant Rattle) force systématiquement `--unproved`. À l'inverse, un binaire **`rattle_binary(proved=True, o3=True, axioms=["lab06_sys"])`** chargeant un `cdylib` Rust (`liblab06_ffi_cdylib.so`) par `dlopen` obtient un **verdict formel `AnTT proved-o3` conditionnel** pour un coût FFI pur de **`1,496 ns / call`**, zéro copie (`dot_diff = 0,0`, `Max RSS = 9,29 Mo`).
- **Dual-GPU simultané + 1er signal de contention DDR5 (`V0.3`, `phase0_v03_dualgpu.json`)** : exécution sans conflit driver de `CUDA RTX A1000` + `wgpu Vulkan Intel(R) Graphics (RPL-P)` + `CPU DDR5 Rayon` dans le même processus (`max_abs_diff = 4,58e-5` dGPU / `1,91e-5` iGPU). Résultat immédiat : la **GDDR6 dédiée est totalement immunisée** (`dGPU slowdown = 0,999×`, `49,85 → 49,79 ms`), tandis que le **bus DDR5 partagé ralentit simultanément le CPU (`1,257×`, `2,29 → 2,88 ms`) et l'iGPU (`1,348×`, `11,22 → 15,13 ms`)**, laissant un gain net 3-tiers de **`1,271×`** face à l'exécution séquentielle (`49,84` vs `63,36 ms`).

---

## 2. Jalon 1 (`J1`) — Coût Réel des Frontières Multi-Langages & Seuil de Rentabilité

Tous les transports ont été mesurés bout-en-bout (`j1_rattle_ffi.json` + `j1_ipc_boundaries.json`) avec **`all_checksums_exact = true`** (`7 / 7` cas identiques bit-à-bit entre `Rust` et travailleurs isolés `Rattle proved-o3`).

![Coût réel des frontières multi-langages et seuil de survie du gain hybride LAB-04](Assets/lab06_ipc_boundaries_breakeven.png)

### 2.1 Transport pur (aller-retour P50 / P99, 0 calcul) sur 4 tailles de tenseurs réels

| Frontière / Transport | `1,5 KiB` *(emb. MiniLM)* | `3,5 KiB` *(hidden Qwen)* | `384 KiB` *(seq 128×768)* | `2 MiB` *(KV-slice)* | Isolation OS / Preuve `AnTT` |
|---|---:|---:|---:|---:|---|
| **Monolithique Rust** *(réf. in-process)* | `0,063 µs` *(P99 `0,065`)* | `0,128 µs` *(P99 `0,129`)* | `12,70 µs` *(P99 `15,48`)* | `71,38 µs` *(P99 `104,4`)* | Mono-processus Rust |
| **FFI `Rattle → Rust cdylib`** *(0-copie)* | **`0,035 µs`** *(P99 `0,036`)* | **`0,062 µs`** *(P99 `0,063`)* | **`6,36 µs`** *(P99 `10,26`)* | **`80,26 µs`** *(P99 `86,2`)* | In-process · `proved-o3` conditionnel (`1,496 ns/call`) |
| **POSIX SHM (`Rattle proved-o3` isolé)** | **`0,449 µs`** *(P99 `0,485`)* | **`0,655 µs`** *(P99 `0,808`)* | **`37,90 µs`** *(P99 `43,89`)* | **`327,2 µs`** *(P99 `357,1`)* | **Processus OS isolé** · `proved-o3` (`155 µs` Rust↔Rust à 2M) |
| **UDS Binaire (`Rattle proved-o3` isolé)** | `9,00 µs` *(P99 `12,37`)* | `5,16 µs` *(P99 `11,31`)* | `51,49 µs` *(P99 `64,41`)* | `327,6 µs` *(P99 `386,9`)* | Processus OS isolé · `AF_UNIX` bloquant (`5,81/4,74 µs` Rust) |
| **gRPC `HTTP/2` + `Protobuf`** *(loopback)* | `33,03 µs` *(P99 `87,86`)* | `42,13 µs` *(P99 `109,2`)* | `911,1 µs` *(P99 `1 265`)* | **`5,60 ms`** *(P99 `8,43 ms`)* | Réseau TCP/HTTP2 · sérialisation Protobuf |
| **UDS `JSON`** | `27,82 µs` *(P99 `61,31`)* | `65,11 µs` *(P99 `111,7`)* | **`7,96 ms`** *(P99 `8,34 ms`)* | **`45,88 ms`** *(P99 `48,7 ms`)* | Processus OS isolé · sérialisation texte JSON |
| **`HTTP/1.1` `JSON`** *(keep-alive)* | `45,75 µs` *(P99 `94,51`)* | `87,80 µs` *(P99 `170,1`)* | **`8,94 ms`** *(P99 `10,19 ms`)* | **`46,71 ms`** *(P99 `48,8 ms`)* | Réseau HTTP · **`582×` plus lent que FFI à `2 MiB`** ! |

### 2.2 Survie du gain hybride `LAB-04` (`-3,0 %` i5 / `-10,4 %` i7) selon la granularité

| Étage mesuré *(baseline Mono Rust)* | `FFI Rattle↔Rust` | `POSIX SHM` *(Rust)* | `UDS Binaire` *(Rust)* | `gRPC HTTP/2 Proto` | `HTTP/1.1 JSON` | Verdict survie gain `LAB-04` |
|---|---:|---:|---:|---:|---:|---|
| **Routeur `1,5 KiB`** (`24,44 µs` Mono) | `25,18 µs` (**`+3,0 %`**) | `25,47 µs` (**`+4,2 %`**) | `30,10 µs` (`+23,2 %`) | `106,3 µs` (**`+335 %`** · `P99 198`) | `84,57 µs` (**`+246 %`** · `P99 245`) | **Seuls FFI & SHM survivent** |
| **Micro-Expert `3,5 KiB`** (`256,4 µs` Mono) | `252,6 µs` (**`-1,5 %`**) | `259,3 µs` (**`+1,1 %`**) | `267,9 µs` (`+4,5 %`) | `423,8 µs` (**`+65,3 %`** · `P99 770`) | `414,3 µs` (**`+61,6 %`** · `P99 741`) | **FFI, SHM & UDS survivent** ; gRPC/HTTP détruisent le gain |
| **Étage Mamba `3,5 KiB`** (`2,584 ms` Mono) | `2,568 ms` (**`-0,6 %`**) | `2,568 ms` (**`-0,6 %`**) | `2,607 ms` (**`+0,9 %`**) | `2,840 ms` (**`+9,9 %`** · **`P99 5,35 ms`**) | `2,866 ms` (**`+10,9 %`** · `P99 3,10 ms`) | **gRPC/HTTP effacent le `-10,4 %` même à `2,6 ms` !** |

> [!important] Seuil de rentabilité exact d'une frontière IPC (pour préserver un gain hybride de `10 %`)
> - **FFI C-ABI (`1,5 ns`)** : rentable à partir d'un étage de **`> 1 µs`**.
> - **POSIX SHM (`0,45 µs`)** : rentable à partir de **`> 10 µs`** tout en offrant une **isolation mémoire OS complète** (un worker `Rattle proved-o3` 0-axiome reste prouvé indépendamment de l'orchestrateur Rust).
> - **UDS Binaire (`5–9 µs`)** : rentable à partir de **`> 150–300 µs`**.
> - **gRPC HTTP/2 Protobuf (`33–42 µs`, `P99 109 µs`)** : rentable uniquement sur des appels grossiers **`> 5–10 ms`** et **strictement interdit** sur le plan tenseur (`>= 384 KiB`) ou en streaming token-par-token.
> - **`HTTP/1.1 JSON`** : **à proscrire** pour tout transfert de vecteurs flottants (`9 ms` à `384 KiB`, `46,7 ms` à `2 MiB`).

---

## 3. Jalon 2 (`J2`) — `mmap` Réel (`~2,22 Go`), `H2D` Pinned vs Pageable & Inférence 4 Modèles

![Chargement mmap réel des 4 modèles ouverts et duel Qwen2.5-0.5B Q4_0 CPU vs Rust/CUDA vs Rattle-CUDA](Assets/lab06_mmap_h2d_real_weights.png)

### 3.1 Chargement zéro-copie `mmap` vs `read()+copy` (`j2_full_4models.json`)

| Modèle Réel *(Format · Taille)* | `mmap Cold` *(NVMe `DONTNEED`)* | `mmap Warm` *(Page Cache)* | `mmap WILLNEED` | `read() + Vec<u8>` | Gain `Warm mmap` vs `read()` | `RSS` / `PSS` |
|---|---:|---:|---:|---:|---:|---:|
| **`all-MiniLM-L6-v2`** (`SafeTensors` · `90,9 Mo`) | `30,64 ms` (`2,97 GB/s`) | **`0,83 ms`** (`109,2 GB/s`) | `0,78 ms` | `29,12 ms` (`3,12 GB/s`) | **`35,0×`** | `89,9 / 87,7 Mo` |
| **`Qwen2.5-0.5B Q4_0`** (`GGUF v3` · `428,7 Mo`) | `101,02 ms` (`4,24 GB/s`) | **`3,94 ms`** (`108,9 GB/s`) | `3,78 ms` | `122,32 ms` (`3,50 GB/s`) | **`31,1×`** | `416,2 / 413,9 Mo` |
| **`Mamba-130M`** (`SafeTensors` · `516,6 Mo`) | `125,43 ms` (`4,12 GB/s`) | **`6,37 ms`** (`81,1 GB/s`) | `5,90 ms` | `154,64 ms` (`3,34 GB/s`) | **`24,3×`** | `581,1 / 558,5 Mo` |
| **`BitNet-b1.58-2B-4T I2_S`** (`GGUF v3` · `1 187,8 Mo`) | `322,52 ms` (`3,68 GB/s`) | **`37,59 ms`** (`31,6 GB/s`) | `36,26 ms` | `373,27 ms` (`3,18 GB/s`) | **`9,9×`** | `1 222,8 / 1 200,1 Mo` |
| **Total Constellation (~`2,22 Go`)** | **`579,6 ms`** | **`48,7 ms`** | **`46,7 ms`** | **`679,3 ms`** | **`13,9×`** | — |

- **Piège empirique `H2D` Pageable vs Pinned (`422,78 Mo` de poids `Qwen2.5-0.5B` vers `RTX A1000`)** :
  - Transfert DMA `H2D` pur : **Pinned = `33,45 ms` (`12,64 GB/s`)** vs **Pageable = `45,02 ms` (`9,39 GB/s`)** → gain DMA pur **`1,35×`**.
  - **MAIS** la copie CPU préalable du fichier `mmap` vers le tampon `pinned` coûte **`41,54 ms`**, portant le total *one-shot* à **`74,99 ms > 45,02 ms`** ! Le `pinned memory` n'est rentable **que** si le buffer est réutilisé en *streaming* (transferts répétés / *layer offloading*), jamais pour un chargement unique depuis `mmap`.

### 3.2 Duel `Rust` vs `Rattle proved-o3` vs `Rattle-CUDA proved-o3` sur les 4 vrais modèles

| Modèle & Tâche Réelle | `Rust CPU` | `Rattle CPU proved-o3` | `Rust / CUDA` *(même `.ptx`)* | **`Rattle-CUDA proved-o3`** *(même `.ptx`)* | Validation & Enseignement clé |
|---|---:|---:|---:|---:|---|
| **`Router + Verifier`** (`149 Ko ST`, 36 req.) | ~`15 µs` | **`12,81 µs`** *(P99 `16,69 µs`, `2,39 Mo` RSS)* | — | — | **`36 / 36` exactitude** · 0 `unsafe` logique |
| **`Qwen2.5-0.5B Q4_0`** (`15` prompt + `16` gen) | `52,92 tok/s` (`TPOT 18,90 ms`, `TTFT 216,7 ms`) | — | `137,36 tok/s` (`TPOT 7,28 ms`, `TTFT 90,29 ms`, `636,5 Mo` RSS) | **`137,00 tok/s`** (`TPOT 7,30 ms`, **`TTFT 73,28 ms` `-18,8 %`**, **`546,1 Mo` RSS `-90,3 Mo`**) | **`16 / 16` tokens bit-exact** (`"The capital of France is Paris."`), `478 MiB` VRAM total (`330 MiB` poids) |
| **`Mamba-130M`** (`517 Mo ST`, 24L, **`1T`**) | `42,28 ms/tok` (`23,7 tok/s`) | **`21,73 ms/tok`** (**`46,02 tok/s`**, `710,4 Mo` RSS) | — | — | **Rattle `Simd<f32, 8>` bat Rust `1T` par `1,95×`** sur vrais poids `130M` (hash `e3dfeecef52e75b8` identique) ! |
| **`Mamba-130M`** (`517 Mo ST`, 24L, **`MT`**) | **`13,66 ms/tok`** (`73,22 tok/s`, Rayon) | `28,85 ms/tok` (`34,67 tok/s`, `8T`) | **`7,78 ms/tok`** (`128,6 tok/s`, `342 MiB` VRAM) | — | **Limite Rattle MT confirmée** : sans *thread-pool* persistant, `std::thread::scope` paie 96 barrières OS/token (`> 1T`) ! |
| **`BitNet-b1.58-2B-4T`** (`1,19 Go I2_S`, 30L) | **`60,32 ms/tok`** (`16,58 tok/s`, Rayon 20T) | `135,57 ms/tok` (`7,38 tok/s`, 8T) · `417,98 ms` (1T) | **`10,57 ms/tok`** (`94,6 tok/s`, `497 MiB` VRAM) | — | `wgpu Intel UHD` = `126,56 ms/tok` (`8,0 tok/s`, **`max_diff = 0,0`** vs CPU !) |

> [!tip] Enseignement majeur sur `Rattle` CPU (`Mamba-130M`)
> En **mono-requête multi-thread**, `Rust Rayon` domine (`13,66` vs `28,85 ms`), **mais en service concurrent** ($N$ requêtes simultanées à 1 thread/requête, où le parallélisme vient des requêtes et non des barrières internes), **`Rattle proved-o3 Simd<f32, 8>` à `21,73 ms/tok` (`1T`) quasi-double la capacité par cœur CPU de `Rust 1T` (`42,28 ms/tok`)** ! C'est exactement la niche `LAB-04` qui survit à l'échelle `130M` paramètres réels.

---

## 4. Jalon 3 (`J3`) — Placement Hétérogène Simultané (5 Architectures) & Contention Réelle

Toutes les mesures portent sur le **même lot équilibré de 36 requêtes réelles** (`12 BitNet-2B` + `12 Mamba-130M` + `12 Qwen2.5-0.5B`, `4` tokens générés/requête, `144` tokens au total), avec encodage réel `all-MiniLM-L6-v2` + routage/vérification réel (`j3_heterogeneous_placement.json`). Boot complet des 4 modèles + CUDA + Vulkan : **`2 443,7 ms`**.

![Comparaison des 5 placements hétérogènes réels et mesure de la contention DDR5 CPU vs iGPU](Assets/lab06_heterogeneous_placement_contention.png)

### 4.1 Contention matérielle DDR5 mesurée sur vrais modèles (`Mamba-130M` CPU + `BitNet-2B` Intel UHD simultanés)

- `Mamba-130M` sur CPU seul : **`15,06 ms/tok`** → avec `BitNet-2B` actif sur iGPU Intel UHD (`1 500 MHz`) : **`17,25 ms/tok`** → **ralentissement CPU `+14,6 %` (`1,146×`)** *(et jusqu'à `+21,7 %` à froid avant montée thermique)* par saturation asymétrique des canaux DDR5.
- `BitNet-2B` sur iGPU Intel UHD seul : **`126,56 ms/tok`** → avec `Mamba-130M` actif sur CPU : **`126,72 ms/tok`** (`1,001×`, quasi-insensible).
- `dGPU RTX A1000` (GDDR6 dédiée) : **`0,999×`** (zéro contention mémoire avec CPU/iGPU).

### 4.2 Verdict comparatif des 5 placements (`N = 36` requêtes réelles, budget `<= 6 144 MiB` VRAM)

| Placement | Répartition réelle des 3 experts | `Wall` (s ↓) | Débit (`req/s` · `tok/s` ↑) | `TTFT` `P50` / `P99` (ms ↓) | `TPOT` `P50` / `P99` (ms ↓) | `E2E` `P50` / `P99` (ms ↓) | `VRAM` poids / pic | `dGPU W` · **`tok/J`** | Temp. `CPU` / `dGPU` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`P0` Tout-CPU** | CPU : BitNet + Mamba + Qwen | `7,72 s` | `4,66` · `18,65` | `418` / `1 524` | `62,8` / `126,3` | `748` / `1 694` | `0` / `1 342*` | `12,0 W` · `1,56` | `100 °C` / `47 °C` |
| **`P1` Tout-dGPU** | RTX : BitNet + Mamba + Qwen | `1,955 s` | `18,42` · `73,67` | `190` / `1 038` | **`15,3`** / **`62,2`** | `239` / `1 062` | `1 193` / `1 342 MiB` | `27,0 W` · `2,72` | `80 °C` / `52 °C` |
| **`P2` Hybride Naïf** | CPU : BitNet+Mamba · RTX : Qwen | `5,918 s` | `6,08` · `24,33` | `292` / `2 604` | `46,0` / `778,2` | `418` / `3 962` | `354` / `1 342*` | `17,9 W` · `1,36` | `96 °C` / `51 °C` |
| **`P3` Hybride 3-Tiers** | CPU : Mamba · **UHD : BitNet** · RTX : Qwen | `7,498 s` | `4,80` · `19,20` | **`117`** / `5 820` | `18,3` / `2 133` | **`171`** / `6 952` | `354` / `1 342*` | `15,5 W` · `1,24` | **`73 °C`** / `51 °C` |
| 🏆 **`P4` Hybride Intelligent** | **CPU : MiniLM+Router+Mamba \|\| RTX : Qwen+BitNet** | **`1,848 s`** (**`-5,5 %`**) | **`19,48` · `77,93`** (**`+5,8 %`**) | `195` / **`616,6`** (**`-40,6 %`**) | `17,6` / `177,4` | `259` / **`681,9`** (**`-35,8 %`**) | **`851`** / `1 342*` (**`-342 MiB`**) | `26,0 W` · **`3,00`** (**`+10,1 %`**) | `98 °C` / `54 °C` |

*\*Les 3 moteurs CUDA sont préchargés une seule fois dans le processus de benchmark (`1 342 MiB` pic NVML, soit `21,8 %` des `6 144 MiB`) ; la colonne `VRAM poids` indique l'empreinte réellement requise par le placement en production (`851 MiB` pour `P4`, soit `-28,7 %` vs `P1`).*

> [!warning] Leçons architecturales décisives de `J3`
> 1. **Ne jamais déporter un expert `>= 2B` *memory-bound* (`BitNet-2B I2_S`) hors du dGPU tant qu'il tient en VRAM** : sa pénalité `6,1×` (CPU DDR5) ou `12,0×` (Intel UHD `wgpu`) crée un goulet *Head-Of-Line* qui détruit le débit (`P2`/`P3` `3,0×` à `3,8×` plus lents que `P1`) et fait exploser le `P99` (`2,6 s` à `5,8 s`).
> 2. **Règle d'or du placement hybride (`P4`)** : ne déporter sur CPU DDR5 **que** les étages dont le ratio `latence_CPU / latence_dGPU <= 2×` (`all-MiniLM-L6-v2`, `Rattle proved-o3 Router/Verifier 12,8 µs`, et `Mamba-130M` à `15,1 ms` vs `7,8 ms` dGPU = `1,94×`). Leur exécution **simultanée** en parallèle des experts lourds sur dGPU (`Qwen2.5` + `BitNet-2B`) **bat le Tout-dGPU** (`+5,8 %` débit, **`-40,6 %` `TTFT P99`**, **`+10,1 %` `tok/J`**, **`-342 MiB` VRAM**).
> 3. **Rôle réel de l'iGPU Intel UHD (`P3`)** : inadapté à un expert 2B interactif (`126,6 ms/tok` = `P99` catastrophique), mais précieux pour un **traitement *background* asynchrone** (ré-indexation, embeddings différés ou garde-fou non bloquant) car il abaisse la température CPU de `27 °C` (`73 °C` vs `100 °C` en `P0`) et libère totalement les cœurs P/E.

---

## 5. Jalon 4 (`J4`) — Charge Concurrente ($N = 1 \rightarrow 64$), Frontières *Live* & Preuve `AnTT`

![Montée en charge concurrente N=1 à 64 et impact bout-en-bout des frontières IPC en plan contrôle vs plan tenseur](Assets/lab06_concurrent_ttft_tpot_p99.png)

### 5.1 Balayage concurrent $N = 1, 4, 16, 32, 64$ requêtes (VRAM pic `1 342 / 6 144 MiB` ✅ `100 %`)

| Charge $N$ *(conc.)* | `P1 Tout-dGPU` (`req/s` · `TTFT P50/P99` · `W`) | 🏆 **`P4 Hybride Intelligent`** (`req/s` · `TTFT P50/P99` · `W`) | `P2 Hybride Naïf` (`req/s` · `TTFT P99`) | `P3 3-Tiers UHD` (`req/s` · `TTFT P50/P99`) | Verdict `P4` vs `P1` |
|---|---|---|---|---|---|
| **`N = 1`** *(1)* | `15,88 req/s` · `30 / 30 ms` · `29,4 W` | **`16,34 req/s`** · **`30 / 30 ms`** · `27,8 W` | `2,76` · `149 ms` | `1,39` · `367 / 367 ms` | `P4` `+2,9 %` |
| **`N = 4`** *(4)* | `16,18 req/s` · `166 / 213 ms` · `16,8 W` | **`18,62 req/s`** · **`117 / 183 ms`** · `18,6 W` (`4,00 tok/J`) | `4,85` · `606 ms` | `2,31` · `777 / 1 400 ms` | **`P4` `+15,1 %` débit · `-29,5 %` P50** |
| **`N = 16`** *(8)* | `17,52 req/s` · `230 / 887 ms` · `19,4 W` | **`20,74 req/s`** · `243` / **`621 ms`** · `32,0 W` | `5,49` · `2 216 ms` | `3,98` · `439 / 3 033 ms` | **`P4` `+18,4 %` débit · `-29,9 %` P99** |
| **`N = 32`** *(8)* | `18,41 req/s` · `237 / 1 715 ms` · `25,7 W` | `18,35 req/s` · `252` / **`1 201 ms`** · `33,6 W` (`CPU 100 °C`) | `5,70` · `3 630 ms` | `4,53` · `207 / 5 642 ms` | Parité débit *(plafond thermique)* · **`P4` `-30,0 %` P99** |
| **`N = 64`** *(8)* | `18,50 req/s` · `231 / 1 576 ms` · `30,3 W` | `18,44 req/s` · **`160 / 1 264 ms`** · `33,4 W` (`CPU 97 °C`) | `5,47` · `4 720 ms` | `4,81` · **`114`** / `7 038 ms` | Parité débit · **`P4` `-30,7 %` P50 · `-19,8 %` P99** |

> [!note] Découverte thermique laptop (`N = 16 → 64`)
> Jusqu'à `N = 16` (`< 1 s` de rafale), l'inertie thermique permet au CPU (`4,0–4,2 GHz`) et au dGPU (`32 W`) de cumuler pleinement leurs débits (**`20,74 req/s`**, **`+18,4 %`** sur `P1`). Sur une charge soutenue (`N = 32..64`, `> 3 s`), le caloduc partagé (`CPU 97–100 °C` + `dGPU 33,5 W / 58 °C`) bride le turbo CPU, ramenant le débit agrégé de `P4` à parité avec `P1` (`18,44` vs `18,50 req/s`) — mais le parallélisme de files de `P4` continue d'abaisser le **`TTFT P50` de `-30,7 %`** et le **`TTFT P99` de `-19,8 %`**. Sur un poste fixe refroidi séparément (`i5-10600KF + RTX 3070`), le gain de débit `+15 %` à `+20 %` se maintiendra sans plafond thermique !

### 5.2 Comparaison *live* des 6 frontières multi-langages bout-en-bout (`P4`, `N = 36` requêtes réelles)

| Frontière *Live* exécutée dans `P4` (`N = 36`) | Plan & Payload par requête | `Wall` (s ↓) | Débit (`req/s` ↑) | `TTFT` `P50` / `P99` (ms ↓) | `E2E` `P50` / `P99` (ms ↓) | Observation système empirique |
|---|---|---:|---:|---:|---:|---|
| **1. `Mono Rust`** *(in-process)* | Contrôle `1,5 KiB` × 2 | `1,941 s` | `18,54` | `126,4` / `847,9` | `246,2` / `928,5` | Référence monolithique |
| **2. `FFI Rattle proved-o3`** *(0-copie)* | Contrôle `1,5 KiB` × 2 (`+3 ns`) | **`1,935 s`** | **`18,60`** | `140,6` / `1 248` | `220,5` / `1 296` | **Surcoût transport strictement nul (`0,000 %`)** |
| **3. `UDS Bin Rattle proved-o3`** *(isolé)* | Contrôle `1,5 KiB` × 2 (`AF_UNIX`) | `1,975 s` | `18,23` | `123,1` / **`736,6`** | `218,9` / **`785,1`** | **Meilleur compromis isolation OS + `P99` sous charge CPU** (`+1,7 %` wall) |
| **4. `gRPC HTTP/2 Proto`** *(persistant)* | Contrôle `1,5 KiB` × 2 (`0,135 ms`) | `1,990 s` | `18,09` | `130,3` / `1 093,5` | `208,6` / `1 145` | Négligeable en plan contrôle (`+2,5 %` wall) |
| **5. `HTTP/1.1 JSON`** *(persistant)* | Contrôle `1,5 KiB` × 2 (`0,209 ms`) | `1,984 s` | `18,15` | `135,0` / `686,9` | `229,4` / `993,6` | Acceptable uniquement pour petits JSON `<= 2 KiB` (`+2,2 %` wall) |
| **6. `POSIX SHM Rattle proved-o3`** *(spin-poll)* | Contrôle `1,5 KiB` × 2 (`0,45 µs`) | `2,046 s` | `17,60` | **`120,1`** / `873,5` | **`210,3`** / `938,4` | **Piège *busy-spin*** : le worker SHM pollant à 100 % vole 1 cœur à `Rayon` (`+5,4 %` wall) → préférer `SHM + futex` ! |
| **7. `gRPC HTTP/2 Proto` (Plan Tenseur)** | **Tenseur `384 KiB`** + verif `1,5K` | `2,005 s` | `17,95` | `114,0` / `974,0` | `219,3` / `1 047` | Protobuf binaire absorbe `384 KiB` (`~0,9 ms/hop`, `+3,3 %` wall) |
| **8. `HTTP/1.1 JSON` (Plan Tenseur)** | **Tenseur `384 KiB`** + verif `1,5K` | **`2,044 s`** | `17,61` | **`144,5` / `1 340,6`** | **`237,3` / `1 391,0`** | **Dérive `P99` (+58 % TTFT P99 vs Mono)** : `9 ms/hop` de sérialisation texte JSON brûlés sur le CPU ! |

*(Surcoût réseau mesuré en streaming token-par-token, 10 hops/req de `1,5 KiB` : `gRPC HTTP/2 = 0,541 ms/req`, `HTTP/1.1 JSON = 0,358 ms/req` ; mais dès que le payload atteint `384 KiB` ou `2 MiB`, `HTTP/1.1 JSON` coûte respectivement `8,94 ms` et `46,71 ms` par hop — soit `467 ms` pour 10 hops !)*

### 5.3 Contrats formels `AnTT proved-o3` & tests négatifs rejetés à la compilation (`3 / 3` ✅)

Le module pur **`rattle_safe_contracts`** (`0 unsafe`, **`0 axiome étranger`**, prouvé en `proved-o3`) formalise et vérifie mathématiquement avant toute exécution :
- `check_mmap_slice` / `checked_mmap_end` : absence d'overflow entier et de lecture hors-bornes sur tout header/tenseur `GGUF` ou `SafeTensors`.
- `admit_vram_request` / `commit_vram_budget` : impossibilité statique de dépasser le budget strict `<= 6 144 MiB` (`used + req <= budget`).
- `checked_route_argmax3` / `select_expert_id` : garantie statique qu'aucun routeur ne peut indexer un expert inexistant (`route < 3`).

| Cible négative Bazel (`rattle_contracts_neg`) | Bug critique injecté volontairement | Verdict `AnTT` à la compilation | Statut |
|---|---|---|:---:|
| **`neg_vram_overflow`** | Appel à `commit_vram_budget(5800, 1024, 6144)` (`6824 > 6144`) | **Rejeté** — violation de la précondition `used + req <= budget` | ✅ Bloqué |
| **`neg_mmap_oob`** | Appel à `checked_mmap_end(4096, 1024, 4096)` (`5120 > 4096`) | **Rejeté** — violation de la borne `off + len <= file_len` | ✅ Bloqué |
| **`neg_route_oob`** | Appel à `select_expert_id(3)` hors `[0..3)` | **Rejeté** — violation de la précondition `route < 3` | ✅ Bloqué |

---

## 6. Extension `LAB-06+` — Stress-Tests Réels (Points 1 à 4)

Pour lever les 4 derniers angles morts apparus lors des campagnes `J1`–`J4`, **`LAB-06+`** ajoute un 5ᵉ vrai modèle ouvert (**`Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF` `Q4_0` + `output.weight Q6_K`**, `1 066,2 Mo`, SHA-256 `aa8353e0...`, `53,6 tok/s` sur `RTX A1000`, texte vérifié `"The capital of France is Paris."`), un kernel CUDA `gemv_q6_k_f32` + attention GQA *warp-shuffle*, le protocole `Linux SYS_futex` sur `POSIX SHM`, et un véritable **orchestrateur maître polyglotte `rattle_master_orchestrator` (`proved-o3`)**.

![LAB-06+ Points 2 et 3 : Mamba-130M Rattle 1T concurrent 198 tok/s et Maître Rattle proved-o3 P4+ perçant le plafond thermique](Assets/lab06plus_rattle_1t_and_master_p4plus.png)

### 6.1 Point 2 — Parallélisme multi-requêtes `Mamba-130M` : `Rattle proved-o3 1T Simd<f32, 8>` bat la `RTX A1000` (`1,54×`) sur CPU DDR5 (`lab06plus_p2_rattle_1t_mamba_concurrent.json`)

Sur les **exactement mêmes poids réels `mamba-130m-hf` (`516,6 Mo SafeTensors`)**, chaque worker traite sa propre session (`2,81 MiB` d'état $O(1)$) sur 1 thread dédié (zéro `Mutex`, zéro barrière `Rayon`, poids `mmap` partagés en lecture seule) :

| Concurrence $K$ *(1 thread/req.)* | `Rust 1T × K` (`tok/s` ↑ · `ms/tok`) | 🏆 **`Rattle proved-o3 1T Simd<f32, 8> × K`** (`tok/s` ↑ · `ms/tok`) | Ratio **`Rattle / Rust 1T`** | vs `Rust Rayon` sérialisé (`63,4 tok/s`) | vs **`RTX A1000` dGPU (`128,6 tok/s`)** |
|---:|---:|---:|---:|---:|---:|
| **`K = 1`** | `26,93 tok/s` (`37,13 ms`) | **`45,32 tok/s`** (`21,91 ms`) | **`1,68×`** | `0,71×` | `0,35×` |
| **`K = 2`** | `50,27 tok/s` (`39,79 ms`) | **`67,02 tok/s`** (`29,00 ms`) | **`1,33×`** | **`1,06×`** *(bat Rayon à 2 cœurs !)* | `0,52×` |
| **`K = 4`** | `85,55 tok/s` (`46,76 ms`) | **`147,07 tok/s`** (`26,99 ms`) | **`1,72×`** | **`2,32×`** | **`1,14×`** *(bat déjà la RTX !)* |
| **`K = 6`** | `87,11 tok/s` (`68,87 ms`) | **`140,78 tok/s`** (`37,63 ms`) | **`1,62×`** | **`2,22×`** | **`1,09×`** |
| **`K = 8`** | `99,84 tok/s` (`80,13 ms`) | **`198,40 tok/s`** (`38,41 ms`, **`365,1 Mo` RSS**) | **`1,99×`** | **`3,13×`** | **`1,54×` (pour `0 MiB` VRAM !)** |

### 6.2 Point 3 — `POSIX SHM spin+futex` vs *busy-spin* & Orchestrateur Maître `Rattle proved-o3 → Rust cdylib` (`P4+`) (`lab06plus_p3_shm_futex_and_ffi_master.json`)

| Banc / Mode (`Rattle proved-o3` Routeur + Vérif) | Latence rafale `P50 / P99` | Latence espacée `2 ms` `P50` | **CPU au repos (`500 ms`)** | `P4` Saturé `N=36` `Wall` (`req/s` · `TTFT P99`) | Enseignement clé |
|---|---:|---:|---:|---:|---|
| **`SHM busy-spin`** *(LAB-06 initial)* | `13,34 / 17,92 µs` | `15,38 µs` | **`98,0 %`** *(1 cœur brûlé !)* | `2 086,1 ms` (`17,26 req/s` · `618 ms`) | Vole 1 cœur à `Rayon` (`+6,8 %` wall) |
| **`SHM spin(200) + SYS_futex`** | **`15,30 / 45,52 µs`** | `133,0 µs` | **`0,0 %`** | **`1 985,2 ms`** (`18,13 req/s` · `538 ms`) | **Récupère `-101 ms` (`76 %` de la perte) & `0 %` CPU idle** |
| **`SHM futex pur (spin=0)`** | `16,18 / 20,85 µs` | `60,50 µs` | **`0,0 %`** | — | Réveil noyau stable (`P99 20,9 µs` en rafale) |
| **`UDS Binaire Rattle`** *(bloquant)* | — | — | **`0,0 %`** | **`1 958,2 ms`** (`18,38 req/s` · `530 ms`) | Quasi-identique au Mono (`1 952,8 ms`, `+0,27 %`) |

Et en inversant la maîtrise pour faire de **`Rattle proved-o3`** le **processus maître** (`rattle_master_orchestrator` : `Router/Verif AnTT` + `Mamba-130M 1T Simd8` concurrent → `dlopen` FFI zéro-copie dans `liblab06_constellation_cdylib.so` pour `MiniLM` + `RTX A1000` `Qwen2.5 + BitNet-2B`, `851 MiB` VRAM, `boot 356–378 ms`) :

| Charge $N$ *(conc.)* | `P1 Tout-dGPU` (`req/s` · `TTFT P99`) | `P4` Hybride `Rust Rayon` (`req/s` · `TTFT P99`) | 🏆 **`P4+` Maître `Rattle proved-o3` + `Mamba 1T` → FFI CUDA** | Gain **`P4+` vs `P1`** |
|---|---:|---:|---|---|
| **`N = 16`** *(8)* | `17,52 req/s` · `886,6 ms` | `20,74 req/s` · `621,2 ms` | **`22,02 req/s`** (`88,1 tok/s`) · **`TTFT P99 373,3 ms`** (`TPOT P99 48,1 ms`) | **`+25,7 %` débit · `-57,9 %` P99** |
| **`N = 36`** *(6)* | `18,42 req/s` · `1 038,4 ms` | `19,48 req/s` · `616,6 ms` | **`23,61 req/s`** (`94,5 tok/s`) · **`TTFT P99 411,4 ms`** (`TPOT P99 39,5 ms`, **`1 501 Mo` RSS `-125 Mo`**) | **`+28,2 %` débit · `-60,4 %` P99** |
| **`N = 64`** *(8)* | `18,50 req/s` · `1 575,8 ms` | `18,44 req/s` · `1 263,8 ms` *(plafond 100 °C)* | **`23,52 req/s`** (`94,1 tok/s`) · **`TTFT P99 917,9 ms`** (**`TPOT P99 47,4 ms`** vs `197,4 ms` P4 !) | **`+27,1 %` débit *(perce le mur thermique !)* · `-41,8 %` P99** |

![LAB-06+ Points 4 et 1 : Séquences longues L=128 à 2048 et saturation réelle 6 GiB VRAM PCIe Swap vs AnTT vs P4+](Assets/lab06plus_long_context_and_vram_spillover.png)

### 6.3 Point 4 — Vraies séquences longues (`L = 128 → 2 048` + `32` tokens générés) : point de croisement empirique $L^* = 512$ (`lab06plus_p4_long_context.json`)

| Modèle & Tier Silicium | `L = 128` (`TTFT` · `TPOT` · `KV/State 32 sess.`) | `L = 512` (`TTFT` · `TPOT` · `32 sess.`) | `L = 1 024` (`TTFT` · `TPOT` · `32 sess.`) | `L = 2 048` (`TTFT` · `TPOT` · `32 sess.`) | Complexité vérifiée |
|---|---|---|---|---|---|
| **`Qwen2.5-0.5B Q4_0`** *(RTX dGPU)* | `0,81 s` · `9,46 ms` · `120 MiB` | `5,17 s` · `17,73 ms` · `408 MiB` | `16,15 s` · `29,18 ms` · `792 MiB` | `55,25 s` · **`51,69 ms`** (`19,3 tok/s`) · **`1 560 MiB`** | $O(L^2)$ prefill · $O(L)$ KV (`5,5×` ralentissement TPOT) |
| **`Qwen2.5-Coder-1.5B Q4_0`** *(RTX dGPU)* | `2,19 s` · `21,46 ms` · `280 MiB` | `10,89 s` · `29,90 ms` · `952 MiB` | `28,07 s` · `42,55 ms` · `1 848 MiB` | `83,46 s` · **`70,11 ms`** (`14,3 tok/s`) · **`3 640 MiB`** *(FP16: `1 820 MiB`)* | $O(L^2)$ prefill · $O(L)$ KV (`3,3×` ralentissement TPOT) |
| **`BitNet-2B I2_S`** *(30L, 5 KV)* | `750 MiB` KV (`32` sess. FP32) | `2 550 MiB` | `4 950 MiB` | **`9 750 MiB`** *(FP16: **`4 875 MiB`** — explose 6 GiB !)* | KV-cache `2,7×` plus lourd que Qwen-1.5B |
| 🏆 **`Mamba-130M`** *(RTX dGPU)* | `0,96 s` · **`7,58 ms`** · **`90 MiB`** | `3,88 s` · **`7,54 ms`** · **`90 MiB`** | `7,83 s` · **`7,59 ms`** · **`90 MiB`** | **`15,69 s`** · **`7,88 ms`** (`127 tok/s`) · **`90 MiB`** | **$O(L)$ prefill · $O(1)$ TPOT & État (`40,4×` < Qwen-1.5B !)** |
| 🏆 **`Mamba-130M`** *(CPU DDR5 · `0 MiB` VRAM)* | `2,19 s` · `17,59 ms` · `90 MiB RAM` | `9,12 s` · **`17,70 ms`** · `90 MiB` | `18,14 s` · **`17,77 ms`** · `90 MiB` | **`36,92 s`** · **`17,94 ms`** (`55,8 tok/s`) · `90 MiB` | **Dès `L = 512`, `Mamba CPU` égale/bat `Qwen-0.5B dGPU` (`2,88×` en TPOT à `2 048`) !** |

*(Vérifié aussi en `Rattle proved-o3 1T` sur `160` tokens : `22,45 ms/tok` strictement constant, `2,812 MiB` d'état, `365,0 Mo` RSS.)*

### 6.4 Point 1 — Saturation réelle `6 144 MiB` VRAM sur `RTX A1000` : *PCIe Swapping* vs Rejet `AnTT` vs `P4+` Hybride (`lab06plus_p1_vram_spillover.json`)

Charge réelle sur `RTX A1000 6GB` : **`Qwen2.5-Coder-1.5B Q4_0` (`889,5 MiB`)** + `Qwen2.5-0.5B` + `BitNet-2B` (`496,9 MiB`) + pool réel KV-cache `3 300 MiB` alloué en VRAM = **`5 246 / 6 144 MiB` (`85,4 %`)**, ne laissant plus la place d'héberger simultanément `BitNet` et `Mamba` (`342,1 MiB`) sur le dGPU.
Temps réels mesurés de rechargement PCIe (`mmap` → `RTX A1000`) : **`Mamba-130M = 56,3 ms`** · **`BitNet-2B = 96,2 ms`** · **`Qwen2.5-Coder-1.5B = 126,2 ms`**.

| Stratégie sous pression réelle `5 246 / 6 144 MiB` (`24` requêtes) | `Wall` (s ↓) | Débit effectif (`req/s` ↑) | Requêtes servies / rejetées | Swaps PCIe & temps perdu | `VRAM` pic / OOM | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **`P1_spillover_pcie_swap`** *(Tout-dGPU avec éviction PCIe)* | `3,990 s` | `6,01 req/s` (`24,1 tok/s`) | `24 / 24` (`0 %` rejet) | **`16` swaps · `1 167 ms` (`29,3 %` du wall !)** | `5 246 MiB` / `0` | **Effondré par le *PCIe thrashing*** (`73 ms`/swap moy.) |
| **`P1_antt_strict_reject`** *(Tout-dGPU garde-fou `AnTT`)* | `1,954 s` | `8,19 req/s` | **`16 / 24` (`33,3 %` rejetés !)** | `0` swap | `5 246 MiB` / **`0` OOM** | Sûr (zéro crash OOM) mais perd 1/3 du trafic |
| 🏆 **`P4+` Hybride sans swap** *(RTX `Qwen1.5B+BitNet` \|\| CPU `Mamba`)* | **`1,978 s`** | **`12,13 req/s`** (`48,5 tok/s`) | **`24 / 24` (`0 %` rejet)** | **`0` swap (`0 ms`)** | `5 246 MiB` / **`0` OOM** | **`2,02×` plus rapide que `PCIe Swap`, `+48,1 %` débit effectif vs `AnTT Reject` !** |

---

## 7. Règles Architecturales Définitives (Ce que `LAB-06` + `LAB-06+` Corrigent de `LAB-04`)

| Dimension | Hypothèse analytique `LAB-04` (`EX24`) | Réalité mesurée `LAB-06` (Vrais poids `2,2 Go` + `IPC` + 3 tiers silicium) |
|---|---|---|
| **Frontière `Rust ↔ Rattle`** | Gratuite (`0 ns`) | **Vrai uniquement en `FFI` (`1,5 ns/call`) ou `SHM+futex` (`0,45 µs`)** ; `gRPC`/`HTTP JSON` détruisent le gain hybride sur étages `< 3 ms` ou tenseurs `>= 384 KiB`. |
| **Placement `BitNet-2B I2_S`** | CPU DDR5 (`EX20` synthétique) | **Faux dès qu'un dGPU `>= 6 GiB` est présent** : `BitNet-2B` va sur **dGPU** (`10,6 ms` vs `64,4 ms` CPU / `126,6 ms` iGPU) pour seulement `497 MiB` VRAM. |
| **Placement `Mamba-130M` & `Router`** | CPU hybride `Rust + Rattle` | **CONFIRMÉ & AMPLIFIÉ (`P4`)** : `Mamba-130M` (`15,1 ms` CPU vs `7,8 ms` dGPU ; **`21,7 ms` `1T` en `Rattle proved-o3`**) + `Rattle Router/Verif` (`12,8 µs`) sur CPU **en parallèle** de `Qwen+BitNet` sur dGPU **battent le Tout-dGPU** (`+18,4 %` débit, `-40,6 %` `TTFT P99`, `-342 MiB` VRAM). |
| **Rôle de l'iGPU `Intel UHD`** | Accélérateur d'expert gratuit | **Contention DDR5 réelle (`+14,6 %` à `+21,7 %` CPU)** et `126,6 ms/tok` sur 2B → à réserver aux **tâches asynchrones hors chemin critique** (embeddings batch / ré-indexation). |
| **Chargement `mmap` & `H2D`** | Non modélisé | **`Warm mmap` `10×`–`35×` plus rapide que `read()`** (`48,7` vs `679 ms` sur `2,22 Go`) ; `H2D` pinned (`12,64 GB/s`) perd contre pageable (`9,39 GB/s`) en *one-shot* à cause des `41,5 ms` de copie *staging*. |
| **Décodeur GPU `Rattle-CUDA`** | Absent de `LAB-04` | **Supérieur à `Rust/CUDA` en E2E sur `Qwen2.5-0.5B Q4_0`** : même débit (`137 tok/s`), **`TTFT -18,8 %`** (`73,3` vs `90,3 ms`), **`-90,3 Mo` RAM** et `3/3` rejets statiques `AnTT`. |

---

## 8. Données Brutes, Reproductibilité & Architecture Cible

- **Blueprint de la 1ʳᵉ Constellation Scientifique (`LAB-04` + `LAB-05` + `LAB-06+`)** : [[03 - Blueprint Constellation Scientifique v1 (Synthese LAB-04 + LAB-05 + LAB-06+)|03 - Blueprint Constellation Scientifique v1 (Math, Physique, Code Sciences, Validation, Lean 4, Rédaction)]]
- **JSON consolidé machine** : `Resultats/results_lab06_i7_13700h_rtx_a1000.json` & `Resultats/latest_results.json`
- **JSON détaillés par jalon (`16` fichiers)** : `phase0_v03_dualgpu.json`, `j1_rattle_ffi.json`, `j1_ipc_boundaries.json`, `j2_full_4models.json`, `j2_rattle_router_verif.json`, `j2_rattle_vs_rust_qwen_5runs.json`, `j2_rattle_mamba_1t.json`, `j2_rattle_mamba_8t.json`, `j2_rattle_bitnet_1t.json`, `j2_rattle_bitnet_8t.json`, `j3_heterogeneous_placement.json`, `j4_concurrent_constellation.json`, `lab06plus_p1_vram_spillover.json`, `lab06plus_p2_rattle_1t_mamba_concurrent.json`, `lab06plus_p3_shm_futex_and_ffi_master.json`, `lab06plus_p4_long_context.json`.
- **Scripts reproductibles** : `Scripts/run_lab06_benchmarks.py` · `Scripts/generate_charts.py` · `Scripts/README.md`.
