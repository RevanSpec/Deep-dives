---
type: analyse-machine
projet: LAB-05
machine: i5-10600KF + RTX 3070 + 32 Go DDR4
cpu: Intel Core i5-10600KF (6C/12T @ 4.10 GHz)
gpu: NVIDIA GeForce RTX 3070 8 Go (sm_86, driver 621.47, CUDA 13.5)
ram: 32 Go DDR4-2400
os: WSL2 Ubuntu-26.04 (Linux 6.18.33.2-microsoft-standard-WSL2 x86_64)
statut: termine
date_mesure: 2026-12-29
date_maj: 2026-12-29
donnees_json: Resultats/results_lab05_i5_10600kf_rtx_3070.json
tags:
  - cat/analyse
  - lab
  - lab05
  - synthese-machine
  - machine/i5-10600kf-rtx3070
  - rattle
  - cuda
  - antt
---

# 🖥️ Synthèse LAB-05 — `Rattle-CUDA` sur `i5-10600KF + RTX 3070 + 32 Go DDR4`

← [[00 - Dashboard Projet|Dashboard LAB-05]] | [[02 - Protocole & Verification Phase 0 - LAB-05|Protocole & Phase 0]] | [[00 - Dashboard Lab|Dashboard Général du Lab]]

> [!summary] Verdict Exécutif — **`Rattle-CUDA` (`proved-o3`) fonctionne en Voie A directe, égale ou devance `Rust / CUDA` sur les charges `cuGraph` & *PagedAttention*, économise `-32 Mo` de RAM hôte et prouve statiquement l'absence de débordement VRAM via `AnTT`**
> - **Station** : `Intel Core i5-10600KF @ 4,10 GHz` (`WSL2 Ubuntu-26.04`, kernel `6.18.33.2`) + `NVIDIA GeForce RTX 3070 8 Go` (`sm_86`, driver `621.47`, CUDA `13.5`).
> - **Chaînes** : `Rattle proved-o3` (`Bazel 9.4.0` / `.bazelversion 9.3.1`, verdicts conditionnels `AnTT` avec `axioms = ["rcuda_sys"]`) vs `Rust 1.100.1` (`cudarc 0.19.10`, `-O3 fat-LTO`).
> - **Équité silicium garantie** : les 4 fichiers `.ptx` (`sm_86`, `.version 9.0`) ont été précompilés **une seule fois** via `NVRTC 13.0.88` et chargés octet pour octet à l'identique par `Rust / CUDA` et `Rattle-CUDA` (`SHA256` archivés dans le JSON).
> - **Données brutes** : `Resultats/results_lab05_i5_10600kf_rtx_3070.json` (`1` warmup + `5` runs mesurés par configuration, `2026-12-29`).

---

## 1. Verdict Phase 0 — Audit Go / No-Go (`4 / 4` ✅ → **Voie A Directe**)

| Point d'audit | Statut | Détails techniques vérifiés empiriquement |
|---|:---:|---|
| **V0.1 — Driver WSL2 & PTX `sm_86`** | ✅ **OUI** | `/usr/lib/wsl/lib/libcuda.so.1` opérationnel (`cuInit(0) = 0`, `cuDeviceGetCount = 1`, driver `13050`, `RTX 3070 8192 MiB sm_86`). `nvcc` Linux n'est pas installé sous WSL2 (`/usr/local/cuda` absent) ; précompilation unique `.cu → .ptx sm_86` effectuée via **`libnvrtc.so.13`** (`NVRTC 13.0.88`, même compilateur NVVM que `LAB-03 cudarc`). |
| **V0.2 — FFI C dans Rattle** | ✅ **OUI** | Support **natif** dans le compilateur Rattle : `unsafe extern "C" { #[total] pub safe fn ...; }`, structures `#[repr(C)]`, `#[link_name]`, et passage direct de slices `&[T]` / `&mut [T]` dépliés proprement en `(ptr, len)` côté C (sans pointeurs bruts côté Rattle). |
| **V0.3 — Lien dynamique Bazel (`glibc` / `-ldl`)** | ✅ **OUI** | `rattle_library` et `rattle_binary` acceptent nativement `cc_deps = [":rcuda_shim_c"]` avec `linkopts = ["-ldl"]`. Rattle bascule automatiquement sur un binaire ELF hôte lié dynamiquement (`libc.so.6`, `libgcc_s.so.1`, `/lib64/ld-linux-x86-64.so.2`) qui appelle `dlopen("/usr/lib/wsl/lib/libcuda.so.1", RTLD_NOW)` en mémoire partagée (`PHASE0_GPU_COUNT=1`). |
| **V0.4 — Vérificateur `AnTT` (`proved-o3`)** | ✅ **OUI** *(verdict conditionnel)* | `bazel build` en `proved = True, o3 = True` avec `axioms = ["rcuda_sys"]` réussit et produit `<cible>.verdict.axioms`. `AnTT` prouve formellement l'ensemble du code Rattle (MIR) sous l'hypothèse explicite des contrats d'axiomes FFI ; le verdict signale honnêtement que le shim C, le linker, `libc` et le driver CUDA restent hors périmètre de preuve. |

> [!tip] Architecture retenue : **Voie A (Directe)**
> Aucun IPC ni lanceur séparé n'est nécessaire : un micro-shim C de ~250 lignes (`rcuda_shim.c`, compilé en `-O3` via `cc_library` avec `-ldl`) résout une seule fois ~30 symboles Driver API (`cuInit`, `cuCtxCreate_v2`, `cuModuleLoadData`, `cuMemAlloc_v2`, `cuMemcpy*Async_v2`, `cuLaunchKernel`, `cuStreamBeginCapture_v2`, `cuGraphInstantiateWithFlags`, `cuGraphLaunch`, etc.) et expose des lanceurs à arité fixe (pile `void *params[]` sans allocation tas). **Tous les jalons `J1`, `J2` et `J3` ont pu être compilés et validés en `proved-o3`.**

---

## 2. Jalon 1 (`J1`) — Hello GPU (`vector_add.ptx`) & Taxe Système réelle

Charge : `vector_add.ptx` (`SHA256 cbbdbc2f...`, `1 148 B`) sur $N = 1\,048\,576$ `f32` (`12,00 Mo` VRAM, `grid_x = 4096`, `block_x = 256`), `1` warmup + `5` runs en processus frais.

| Métrique | `Rust / CUDA` *(même `.ptx`)* | **`Rattle-CUDA` (`proved-o3`, même `.ptx`)** | Ratio `Rattle / Rust` | Références `LAB-01` / `LAB-02` |
|---|---:|---:|---:|---|
| **Validation bit-à-bit CPU** | ✅ `0` écart (`fnv:923326817ae22325`) | ✅ **`0` écart (`fnv:923326817ae22325`)** | Identique | `100 %` bit-exact sur $1\,048\,576$ `f32` |
| **`TTFK` (médiane / P99)** | `207,75 ms` / `240,40 ms` | **`199,96 ms`** / **`225,88 ms`** | **`0,962×`** (`-3,7 %`) | `LAB-02` Rust+NVRTC : `340 ms` |
| **Compute GPU pur (`kernel_ms`)** | `0,0381 ms` (`38,1 µs`) | `0,0383 ms` (`38,3 µs`) | `1,005×` | Silicium identique (`38 µs`) |
| **E2E (`H2D + Kernel + D2H`)** | `3,131 ms` | `3,604 ms` | `1,151×` | Bus PCIe Gen3 (`12 Mo` transférés) |
| **`Wall` complet processus** | `269,81 ms` | **`265,70 ms`** | **`0,985×`** | Démarrage + init + calcul + teardown |
| **`VmRSS` avant `cuCtxCreate`** | `2,19 Mo` (`VmHWM 2,20 Mo`) | **`1,89 Mo`** (`VmHWM 2,01 Mo`) | **`0,863×`** | `LAB-01` Rattle CPU pur : `2,45 Mo` |
| **`VmHWM` après `cuCtxCreate` + 1er kernel** | `142,48 Mo` | **`110,34 Mo`** | **`0,774×`** (`-32,1 Mo`) | Taxe brute `libcuda.so.1` ≈ **`+108,3 Mo`** |
| **`Max RSS` pic OS (`ru_maxrss`)** | `146,28 Mo` | **`114,06 Mo`** | **`0,780×`** (`-32,2 Mo`) | `LAB-02/03` Rust+NVRTC : `178–394 Mo` |

> [!important] Ce que révèle `J1` sur la « Taxe GPU » réelle
> 1. **Avant `cuCtxCreate`**, Rattle-CUDA (pourtant lié dynamiquement à `libc.so.6`) démarre à **`1,89 Mo` de RSS** — inférieur à Rust (`2,19 Mo`) et proche du Rattle CPU-only (`2,45 Mo`).
> 2. **Dès `cuCtxCreate`**, le driver NVIDIA `libcuda.so.1` + couche WSL2 `/dev/dxg` impose un plancher incompressible d'environ **`+108 Mo` de RSS** et **`~200 ms` de `TTFK`** (le coût du contexte GPU domine la sobriété du langage hôte).
> 3. **Malgré tout, Rattle-CUDA économise constamment `~32,2 Mo` de RAM hôte (`-22 %`) face à `Rust / cudarc`** sur chaque exercice (`114,1` vs `146,3 Mo`), grâce à l'allocateur Mimalloc et à l'appel direct `cuCtxCreate_v2` sans surcouche `cudarc` / `cuDevicePrimaryCtxRetain`.

---

## 3. Jalon 2 (`J2`) — Duel Hôte Pur face à `Rust / CUDA` (`EX02`, `EX10`, `EX11`)

Règle stricte : **exactement les mêmes fichiers `.ptx` (`sm_86`)**, `1` warmup + `5` runs mesurés sur la `RTX 3070`.

| Banc `LAB-03` | Métrique principale | `Rust / CUDA` *(même `.ptx`)* | **`Rattle-CUDA` (`proved-o3`, même `.ptx`)** | Ratio `Rattle` vs `Rust` | `P99` (`Rust` vs `Rattle`) | `Max RSS` (`Rust` vs `Rattle`) | Réf. `LAB-03` *(cudarc + NVRTC)* | Checksum |
|---|---|---:|---:|---:|---|---|---|---:|
| **`EX02` Direct** (`10k` launches) | Temps / `ns/node` | **`127,11 ms`** (`12 711 ns`) | `134,08 ms` (`13 408 ns`) | `1,055×` *(`+697 ns/call`)* | `147,9 ms` vs `161,8 ms` | `134,5 Mo` vs **`102,4 Mo`** (`-32,1`) | `205,32 ms` (`175,8 Mo`) | ✅ Exact |
| **`EX02` `cuGraph`** (`10k` nœuds) | Replay / `ns/node` | `10,116 ms` (`1 011,6 ns`) | **`10,147 ms` (`1 014,7 ns`)** | **`1,003×`** *(`+3,1 ns/node`)* | `10,54 ms` vs **`10,18 ms`** | `218,3 Mo` vs **`186,3 Mo`** (`-32,1`) | `9,85 ms` (`257,5 Mo`) | ✅ Exact |
| **`EX02` `cuGraph`** *(capture)* | `capture_ms` (`10k` nœuds) | **`83,27 ms`** | `87,16 ms` | `1,047×` | — | `wall 425,7` vs **`412,0 ms`** | `75,83 ms` | ✅ Exact |
| **`EX10` *PagedAttention*** (`24L`) | Débit (`tok/s`) | `2 071,74 tok/s` | **`2 087,10 tok/s`** | **`1,007×`** *(Rattle +0,7 %)* | `5,944 ms` vs `5,969 ms` | `162,1 Mo` vs **`129,9 Mo`** (`-32,2`) | `2 089,1 tok/s` (`204,9 Mo`) | ✅ Exact |
| **`EX10`** *(ordonnanceur CPU)* | `sched_us` (µs/iter) | **`1,10 µs`** | `1,60 µs` | `1,45×` *(vs `53,4 µs` Py)* | `P50 4,808` vs **`4,798 ms`** | `VRAM 1 224 Mo` (`99,24 %` utile) | `1,30 µs` (`514` iters, `3` préempt.) | ✅ Exact |
| **`EX11` `Q4_0` Direct** (`12L`) | Débit (`tok/s` · `TPOT`) | **`457,66 tok/s`** (`2,185 ms`) | `448,81 tok/s` (`2,228 ms`) | `0,981×` | `2,510 ms` vs `3,416 ms` | `135,5 Mo` vs **`103,1 Mo`** (`-32,4`) | `459,8 tok/s` (`678,7 Mo`) | ✅ Bit-exact |
| **`EX11` `Q4_0 + cuGraph`** (`12L`) | Débit (`tok/s` · `TPOT`) | `733,52 tok/s` (`1,363 ms`) | **`736,40 tok/s`** (`1,358 ms`) | **`1,004×`** *(Rattle +0,4 %)* | `1,437 ms` vs `1,482 ms` | `137,1 Mo` vs **`105,0 Mo`** (`-32,1`) | `748,0 tok/s` (`680,3 Mo`) | ✅ Bit-exact |

### Analyse technique fine du duel Hôte Pur (`J2`)

1. **Coût exact du pont FFI Rattle $\leftrightarrow$ C (`EX02 Direct`)** : sur `10 000` appels consécutifs, l'adaptateur ABI de Rattle + appel `rcuda_launch_ex02` coûte **`+697 ns/lancement`** (`+5,5 %`) par rapport à `Rust / cudarc` (`134,08` vs `127,11 ms`). En revanche, dès qu'on passe sur **`cuGraph`** (`EX02 cuGraph` et `EX11 Q4_0 + cuGraph`), le coût hôte tombe à **`+3,1 ns/node` (`1,003×`)** — et **Rattle bat même Rust en `P99` (`10,18 ms` vs `10,54 ms`, écart-type `11,5×` plus faible : `0,016` vs `0,189 ms`)**, en `wall_ms` (`412,0` vs `425,7 ms`), et en débit sur **`EX10` (`2 087,1` vs `2 071,7 tok/s`)** et **`EX11 Q4_0 + cuGraph` (`736,4` vs `733,5 tok/s`)** !
2. **Empreinte RAM hôte systématiquement inférieure de `32 Mo` en Rattle-CUDA** :
   - `EX02 direct` : `102,4` vs `134,5 Mo` (`-23,9 %`)
   - `EX02 cuGraph` : `186,3` vs `218,3 Mo` (`-14,7 %`)
   - `EX10 PagedAttention` : `129,9` vs `162,1 Mo` (`-19,8 %`)
   - `EX11 Q4_0 + cuGraph` : **`105,0` vs `137,1 Mo`** (`-23,4 %`, et **`-84,6 %` / `6,5×` moins de RAM** que le `680,3 Mo` de `LAB-03` qui chargeait `cuBLAS` + `NVRTC` en mémoire pour un modèle `Q4_0` de `232,94 Mo` de VRAM !).
3. **Validation numérique irréprochable** :
   - `EX02` : `fp:45.3601:2874.6783:0.53605:0.53590:0.86762:48.8438` (strictement identique sur les 6 flottants).
   - `EX10` : `paged_err = 3,0e-4` (`< 1e-3`), `preemptions = 3`, `max_batch = 23`, `iters = 514`, `useful_vram_pct = 99,24 %`, checksums alignés à `10^-7`.
   - `EX11` : `fp:2333683852.0:444.6961:19.51562:3873.0:13281.0` — **tous les 65 tokens générés (`tok_hash = 2333683852`) et la norme L2 finale (`444.6961`) sont identiques au dernier chiffre près** entre `Rattle-CUDA`, `Rust/CUDA` et `LAB-03`.
4. **Point d'attention honnête (`EX11 wall_ms`)** : le `wall_ms` total d'`EX11` est de `529,9 ms` en Rattle vs `431,4 ms` en Rust (`+98,5 ms`), uniquement pendant la phase d'initialisation des 85 matrices `Q4_0` où `pack_gpu_q4` synchronise le stream avant de libérer le buffer FP16 temporaire (aucun impact sur le débit de décodage `736,4 tok/s`).

---

## 4. Jalon 3 (`J3`) — Contrats Formels Host $\leftrightarrow$ GPU (`AnTT` `proved-o3`)

En Rattle natif (**sans** `#![dialect(Rust)]`), nous avons construit la bibliothèque **`j3_safe_gpu`** (`0` bloc `extern`, `0` axiome interne — seul `rcuda_sys` porte les axiomes Driver API) exposant `DeviceBuf<T>` (RAII `Drop` → `cuMemFree`) et des primitives munies de préconditions vérifiées statiquement par **`AnTT`** :

```rattle
pub struct DeviceBuf<T> { ptr: u64, pub len: usize, _marker: PhantomData<T> }

impl DeviceBuf<f32> {
    #[total]
    pub fn alloc(n: usize) -> Option<DeviceBuf<f32>>
        requires no_byte_overflow { n < 268435456 }
        ensures tracked_len { elim result [ Some b ↦ b.len ≡ n | None ↦ ⊤ ] }

    #[total]
    pub fn copy_from_host(&mut self, src: &[f32], stream: u64) -> i32
        requires exact_h2d_len { length src.now ≡ self.old.len }
        ensures keep_len { self.new.len ≡ self.old.len }

    #[total]
    pub fn copy_to_host(&self, dst: &mut [f32], stream: u64) -> i32
        requires exact_d2h_len { length dst.old ≡ self.now.len }
}

#[total]
pub fn launch_vector_add(
    func: u64, grid_x: u32, block_x: u32, stream: u64,
    a: &DeviceBuf<f32>, b: &DeviceBuf<f32>, out: &mut DeviceBuf<f32>, n: u32,
) -> i32
    requires block_pos { 0 < block_x }
    requires grid_fits_out { grid_x * block_x ≤ out.old.len }
    requires grid_fits_n { grid_x * block_x ≤ n }
    requires n_fits_a { n ≤ a.now.len }
    requires n_fits_b { n ≤ b.now.len }
    requires n_fits_out { n ≤ out.old.len }
    ensures keep_out_len { out.new.len ≡ out.old.len }
```

### Matrice des 4 tests formels (`1` positif GPU + `3` négatifs rejetés à la compilation)

| Test `J3` | Cible Bazel (`proved = True, o3 = True`) | Résultat attendu | Verdict empirique | Étape de rejet / Preuve exacte |
|---|---|---|---|---|
| **Positif** *(sain)* | `//j3_contracts:j3_contracts` | Compile, prouve & exécute sur RTX 3070 | ✅ **PASSÉ (`8,5 s`)** | `J3_PROVED_OK\|mismatches=0\|checksum=fnv:923326817ae22325` + `.verdict.axioms` émis |
| **Négatif #1** *(obligatoire)* | `//j3_contracts:j3_neg_grid_overflow` (`4097 * 256 > 1 048 576`) | Rejet compilation `AnTT` | ✅ **REJETÉ (`exit 1`)** | `RattleTheorem` (`AnTT`) — **aucun binaire émis, GPU jamais touché** |
| **Négatif #2** *(bonus H2D)* | `//j3_contracts:j3_neg_h2d_mismatch` (`1024 != 2048`) | Rejet compilation `AnTT` | ✅ **REJETÉ (`exit 1`)** | `RattleTheorem` (`AnTT`) — `copy_from_host-requires-clause-exact_h2d_len` |
| **Négatif #3** *(aliasing)* | `//j3_contracts:j3_neg_aliasing` (`&d_a` et `&mut d_a`) | Rejet compilation Rattle | ✅ **REJETÉ (`exit 1`)** | `RattleBodies` (borrow checker) — emprunt mutable & immuable simultané |

### Extraits exacts des messages du vérificateur (`AnTT` & compilateur Rattle)

- **Test négatif #1 — Débordement de grille (`4097 × 256 = 1 048 832 > 1 048 576`)** :
```text
ERROR: Checking the theorem of //j3_contracts:j3_neg_grid_overflow.crate failed: (Exit 1)
error: `buggy_grid_overflow` has goals that its tactic doesn't prove
    goal launch_vector_add-requires-clause-grid_fits_out, line 15 :
        ⟦grid_x * block_x ≤ out.old.len⟧ where grid_x = 4097, block_x = 256, out = { old = in-Some-alloc-2.field-0; ... }
    goal launch_vector_add-requires-clause-grid_fits_n, line 15 :
        ⟦grid_x * block_x ≤ n⟧ where grid_x = 4097, block_x = 256, n = 1048576
```

- **Test négatif #2 — Discordance de taille H2D (`1024 ≠ 2048`)** :
```text
ERROR: Checking the theorem of //j3_contracts:j3_neg_h2d_mismatch.crate failed: (Exit 1)
error: `buggy_h2d_mismatch` has goals that its tactic doesn't prove
    goal copy_from_host-requires-clause-exact_h2d_len, line 14 :
        ⟦length src.now ≡ self.old.len⟧ where self = { old = in-Some.field-0; ... }, src = args.src
```

- **Test négatif #3 — Aliasing sur le buffer de sortie (`&d_a` + `&mut d_a`)** :
```text
ERROR: Running the bodies step of //j3_contracts:j3_neg_aliasing.crate failed: (Exit 1)
error: this is mutably borrowed while it is already borrowed
  --> j3_contracts/src/neg_aliasing.rt:14:55
14 |     launch_vector_add(func, 4096, 256, 0, &d_a, &d_b, &mut d_a, 1_048_576)
   |                                           ^^^^        ^^^^^^^^
```

---

## 5. Conclusions stratégiques & Limites honnêtes

1. **Rattle n'est plus cantonné au CPU** : contrairement au statut « disqualifié d'office » de `LAB-02`, **`Rattle proved-o3` pilote nativement un GPU NVIDIA via la Driver API (`Voie A directe`)** à parité parfaite de performances avec `Rust / CUDA` sur les charges de production pilotées par `cuGraph` (`EX02` `1,003×`, `EX11` `736,4` vs `733,5 tok/s`) et *PagedAttention* (`EX10` `2 087,1` vs `2 071,7 tok/s`), tout en consommant **`32 Mo` de RAM hôte en moins** à chaque exécution.
2. **Une valeur inédite impossible en Rust standard** : là où `Rust / cudarc` ne vérifie les dimensions de grille et de copies qu'au *runtime* (ou pas du tout sur `launch_builder`), **`Rattle + AnTT` prouve statiquement à la compilation** (`0` coût runtime) qu'aucun lancement (`grid * block <= out.len`, `block > 0`) ni transfert (`src.len == dst.len`) ne dépasse la capacité allouée en VRAM, en plus d'interdire statiquement l'aliasing du buffer de sortie.
3. **Frontière de confiance explicite (`.verdict.axioms`)** : comme Rattle l'imprime lui-même dans chaque fichier `.verdict.axioms`, la preuve est **conditionnelle** : elle garantit mathématiquement l'orchestrateur hôte Rattle (MIR), mais fait confiance au micro-shim C (`rcuda_shim.c`), au binaire `.ptx` compilé, à `libc` et au driver NVIDIA (`libcuda.so.1`). La vérification formelle du code PTX / GPU lui-même reste hors périmètre.
