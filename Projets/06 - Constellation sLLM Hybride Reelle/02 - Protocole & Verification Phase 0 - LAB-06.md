---
type: protocole-projet
projet: LAB-06
titre: Protocole & Vérification Phase 0 — Constellation sLLM Hybride Réelle (CPU + GPU + iGPU + IPC + GGUF/SafeTensors)
date_creation: 2026-12-31
date_maj: 2026-12-31
statut: termine
machine: i7-13700H + Intel UHD RPL-P + RTX A1000 6GB + 32 Go DDR5
os: Fedora 44 Linux natif
tags:
  - cat/documentation
  - lab
  - lab06
  - protocole
  - constellation-sllm
  - ipc
  - gguf
  - safetensors
  - rust
  - rattle
  - cuda
  - wgpu
---

# 🧪 LAB-06 — Protocole Expérimental & Vérification Phase 0

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-06]] | [[00 - Dashboard Lab|Dashboard Général du Lab]]

---

## 1. Hypothèse Centrale & Règles d'Équité

Dans **LAB-04 (`EX24`)**, l'orchestration analytique d'une constellation hybride `Rust + Rattle` réduisait le temps streaming de **`-3,0 %`** sur `i5-10600KF` (`33,15` vs `34,18 ms`) et **`-10,4 %`** sur `i7-13700H` (`16,77` vs `18,72 ms`). Ce chiffre supposait :
1. Zéro coût de frontière entre `Rust` et `Rattle`,
2. Des poids synthétiques en RAM sans parsing `GGUF` / `SafeTensors` ni `mmap`,
3. Un seul processeur (CPU) sans placement simultané sur **dGPU** (`RTX A1000 6GB` / `RTX 3070`) ni **iGPU** (`Intel UHD RPL-P`),
4. Aucune contention mémoire (`DDR5` partagée CPU $\leftrightarrow$ iGPU), ni `PCIe`, ni budget `VRAM` serré (`<= 6 GiB`).

**LAB-06 lève ces 4 idéalisations simultanément** selon les règles suivantes :
- **Poids réels ouverts chargés par `mmap`** : zéro poids aléatoires pour les modèles spécialistes (`all-MiniLM-L6-v2`, `microsoft/bitnet-b1.58-2B-4T`, `state-spaces/mamba-130m-hf`, `Qwen2.5-0.5B-Instruct`). Tous les binaires lisent les **mêmes fichiers** depuis `~/.cache/lab06_models/` avec intégrité SHA-256 vérifiée.
- **Mêmes kernels silicium** : les kernels CUDA `.ptx` (`sm_86`) sont compilés une seule fois via `libnvrtc.so.13` et chargés à l'identique par `Rust/CUDA` et `Rattle-CUDA proved-o3`. L'iGPU Intel UHD exécute les shaders WGSL via `wgpu 31.0.1` (Vulkan Mesa).
- **Preuve formelle réelle** : chaque binaire `Rattle` est audité en mode **`proved-o3`** (avec déclaration explicite de ses axiomes de frontière le cas échéant — et comparaison entre un worker `Rattle proved-o3` **0-axiome** isolé par SHM/UDS vs un appel **FFI in-process** à verdict conditionnel).
- **Validation stricte** : accords bit-à-bit sur les routes choisies, les IDs de tokens générés (décodage glouton déterministe $T=0$) et les checksums, + tolérance relative `<= 5e-3` sur les observables flottants entre CPU / iGPU / dGPU.
- **Budget strict** : **`VRAM <= 6 144 MiB`** mesuré via NVML (`nvidia-smi` + `cuMemGetInfo`), `Max RSS` via `os.wait4(ru_maxrss)` et `PSS` multi-processus via `/proc/<pid>/smaps_rollup`.

---

## 2. Environnement Matériel Mesuré (Station 1 — Linux Natif)

- **CPU** : `Intel Core i7-13700H` (`14C/20T` : 6 P-cores + 8 E-cores, AVX2 + AVX-VNNI, 24 MiB L3)
- **RAM** : `32 Go DDR5` (partagée entre CPU et iGPU Intel UHD)
- **iGPU** : `Intel Graphics (RPL-P)` (Vulkan `1.4.363` Mesa `26.3.2`, fréquence dynamique `0–1500 MHz` via `/sys/class/drm/card1/gt_act_freq_mhz`)
- **dGPU** : `NVIDIA RTX A1000 6GB Laptop GPU` (`GA107GLM`, `sm_86`, `6 144 MiB GDDR6`, TDP `35 W`, Driver `620.85.02` / CUDA UMD `13.5`)
- **Compilateurs** : `rustc 1.99.1` (`-O3`, `target-cpu=native`), `Rattle` local bootstrappé (`~/rattle`, `Bazel 9.3.1`, `AnTT proved-o3`), `libnvrtc.so.13` + `libcublas.so.13`.

---

## 3. Phase 0 — Checklist d'Audit Go / No-Go (`V0.1` → `V0.4`)

| ID | Vérification Critique | Résultat Empirique (`i7-13700H + Intel UHD + RTX A1000`) | Statut |
|---|---|---|---|
| **V0.1** | **Modèles Réels & Formats Binaires (`GGUF v3` + `SafeTensors`)** | **OUI** — 4 vrais modèles HuggingFace *ungated* (~2,2 Go) + `router_verifier.safetensors` (`149 Ko`, `36/36` exactitude sur vrais embeddings `all-MiniLM-L6-v2`). `Qwen2.5-0.5B-Instruct` (`Q4_0`/`Q8_0`/`F32`, 291 tenseurs), `BitNet-b1.58-2B-4T` (`I2_S` 2-bit ternaire + scale `f32`, 332 tenseurs), `mamba-130m-hf` (`F32`, 242 tenseurs), `all-MiniLM-L6-v2` (`F32`, 104 tenseurs). | ✅ Validé |
| **V0.2** | **Frontière FFI In-Process `Rust ↔ Rattle proved-o3`** | **OUI (Voie A directe)** — Asymétrie confirmée dans `THREAT_MODEL_DETAILS.md` : `rattle_join` (Rust appelant Rattle) est toujours `--unproved`, mais **`rattle_binary proved-o3` appelant un `cdylib` Rust (`liblab06_ffi_cdylib.so`) via `dlopen` obtient un verdict formel `AnTT proved-o3` conditionnel (`axioms = ["lab06_sys"]`)** avec un coût pur de **`1,496 ns / call`**, zéro copie (`0,035 µs` sur `1,5 KiB`), `dot_diff = 0,0` et `Max RSS = 9,29 Mo`. | ✅ Validé |
| **V0.3** | **Exécution Simultanée Dual-GPU (`RTX A1000 CUDA` + `Intel UHD wgpu`)** | **OUI** — Exécution simultanée 3-tiers dans le même processus (`CUDA RTX A1000` + `wgpu Vulkan Intel(R) Graphics RPL-P` + `CPU DDR5 Rayon`) sans conflit driver (`max_abs_diff = 4,58e-5` dGPU / `1,91e-5` iGPU). **Premier signal de contention DDR5 mesuré** (`phase0_v03_dualgpu.json`) : `dGPU slowdown = 0,999×` (GDDR6 dédiée immune), **`CPU = 1,257×`** (+25,7 %), **`iGPU = 1,348×`** (+34,8 %), gain net 3-tiers = **`1,271×`** vs séquentiel (`49,84` vs `63,36 ms`). | ✅ Validé |
| **V0.4** | **Chaîne PTX `sm_86` & Piles IPC Complètes** | **OUI** — Compilation NVRTC `13.2` (`libnvrtc.so.13`) vers `.target sm_86` (`lab06_llm_kernels.ptx`, 72,8 Ko, 9 kernels : `Q4_0`, `Q8_0`, `I2_S`, `F32`, `RMSNorm`, `RoPE`, `GQA`, `SwiGLU`, `ReLU²`, `Argmax`) partagés à l'identique par `Rust/CUDA` et `Rattle-CUDA proved-o3` + 6 transports IPC (`Mono`, `FFI`, `POSIX SHM`, `UDS Bin/JSON`, `gRPC HTTP/2 Protobuf`, `HTTP/1.1 JSON`). | ✅ Validé |

---

## 4. Plan Détaillé des 4 Jalons (`J1` → `J4`)

1. **`J1` — Banc Frontières & IPC (`Rust ↔ Rattle proved-o3`)** :
   - 5 transports réels : **Monolithique**, **FFI C-ABI in-process** (zéro-copie), **POSIX SHM ring-buffer atomique** (processus `Rattle proved-o3` isolé 0-axiome), **Unix Domain Socket** (`binaire` vs `JSON`), **gRPC (`HTTP/2` + `Protobuf`)** & **`HTTP/1.1` JSON**.
   - 4 tailles de payloads réels : `1,5 KiB` (embedding MiniLM `384×f32`), `3,5 KiB` (état caché Qwen/Mamba `896×f32`), `384 KiB` (séquence `128×768×f32`), `2 MiB` (tranche KV-Cache).
   - 4 durées d'étage : `50 µs` (Routeur/Vérif), `500 µs` (micro-expert), `5 ms` (Mamba/BitNet step), `20 ms` (GQA decode burst) → **courbe exacte du seuil de rentabilité hybride**.
2. **`J2` — Chargeurs `mmap` Réels (`GGUF v3` + `SafeTensors`) & Inférence Vraie** :
   - Parseurs zéro-copie *from scratch* en `Rust` et en `Rattle proved-o3` (avec preuve `AnTT` d'absence de lecture hors-bornes sur les headers/offsets).
   - Mesure `Cold mmap` (`posix_fadvise(DONTNEED)`), `Warm mmap`, `read()+alloc`, et transfert `H2D` pinned vs pageable vers `RTX A1000`.
   - Exécution réelle bout-en-bout des 4 modèles (+ `router_verifier.safetensors` calibré sur vrais embeddings `all-MiniLM-L6-v2`) avec validation textuelle et numérique croisée.
3. **`J3` — Placement Hétérogène Simultané & Quantification de la Contention** :
   - 4 placements mesurés sur le même flux hétérogène de requêtes réelles :
     - **`P0`** : Tout-CPU (`Rust` / `Rattle`),
     - **`P1`** : Tout-dGPU (`RTX A1000` seul, budget `<= 6 GiB`),
     - **`P2`** : Hybride 2-tiers (`CPU DDR5` Routeur/Encodeur/BitNet/Mamba + `dGPU RTX` GQA via `Rust/CUDA` et `Rattle-CUDA`),
     - **`P3`** : Hybride 3-tiers (`CPU` Routeur/Vérif/Encodeur + `iGPU Intel UHD wgpu` BitNet/Mamba + `dGPU RTX` GQA).
   - Mesure isolée vs simultanée de la **contention DDR5 (CPU $\leftrightarrow$ iGPU)**, **PCIe (H2D $\leftrightarrow$ compute)** et **TDP/Thermique (35W dGPU + package CPU/iGPU)**.
4. **`J4` — Charge Concurrente ($N = 1, 4, 16, 32, 64$ req.), `TTFT`/`TPOT P99`, Budget `6 GiB` & Preuve `AnTT`** :
   - Orchestrateur complet multi-requêtes comparant les 5 frontières IPC et les placements gagnants.
   - Métriques : `TTFT P50/P95/P99`, `TPOT P50/P95/P99`, débit `req/s` & `tok/s`, pic `VRAM` (`<= 6 144 MiB`), pic `RAM RSS/PSS`, `tok/J`.
   - Contrats formels `AnTT proved-o3` sur la couche critique (budget VRAM, bornes de tenseurs `mmap`, indices d'experts routeur) + tests négatifs rejetés à la compilation.
