---
type: analyse-machine
projet: LAB-05
machine: i7-13700H + RTX A1000 + 32 Go DDR5
cpu: 13th Gen Intel Core i7-13700H (14C/20T, AVX2/FMA)
gpu: NVIDIA RTX A1000 6GB Laptop GPU (sm_86, 35 W TGP, driver 620.85.02, CUDA 13.5)
ram: 32 Go DDR5
os: Fedora 44 Linux natif (Linux 7.3.11-200.fc44.x86_64 x86_64, glibc 2.43)
statut: termine
date_mesure: 2026-12-31
date_maj: 2026-12-31
donnees_json: Resultats/results_lab05_i7_13700h_rtx_a1000.json
tags:
  - cat/analyse
  - lab
  - lab05
  - synthese-machine
  - machine/i7-13700h-rtxa1000
  - rattle
  - cuda
  - antt
---

# 💻 Synthèse LAB-05 — `Rattle-CUDA` sur `i7-13700H + RTX A1000 + 32 Go DDR5`

← [[00 - Dashboard Projet|Dashboard LAB-05]] | [[Synthese - LAB-05 - i5-10600KF + RTX 3070 + 32 Go DDR4|Comparer avec i5-10600KF + RTX 3070]] | [[02 - Protocole & Verification Phase 0 - LAB-05|Protocole & Phase 0]] | [[00 - Dashboard Lab|Dashboard Général du Lab]]

> [!summary] Verdict Exécutif — **Sur Linux natif (`Fedora 44`), la taxe FFI `Rattle-CUDA` chute à `+0,7 ns/launch` (`0,9995×` vs Rust sur `10k` appels directs), le `TTFK` est `-15,4 %` plus rapide que Rust (`105,6` vs `124,8 ms`), la RAM baisse systématiquement de `-34 Mo`, et `3/3` bugs Host$\leftrightarrow$GPU sont bloqués à la compilation par `AnTT`**
> - **Station** : `13th Gen Intel Core i7-13700H` (`14C/20T`, Raptor Lake, `32 Go DDR5`, **Fedora 44 Linux natif**, kernel `7.3.11-200.fc44.x86_64`, `glibc 2.43`) + **`NVIDIA RTX A1000 6GB Laptop GPU`** (`sm_86`, `6 144 MiB GDDR6`, `35 W` TGP, driver `620.85.02`, CUDA `13.5`).
> - **Chaînes** : `Rattle proved-o3` (`Bazel 9.4.0` / `.bazelversion 9.3.1`, verdicts conditionnels `AnTT` avec `axioms = ["rcuda_sys"]`) vs `Rust 1.99.1` (`cudarc 0.19.10`, `-O3 fat-LTO`).
> - **Équité silicium garantie (cross-machine)** : les **exactement mêmes 4 fichiers `.ptx` (`sm_86`, `.version 9.0`)** que sur la `RTX 3070` (`SHA256` identiques octet pour octet) ont été exécutés directement sur la `RTX A1000` (`sm_86` Ampere GA107) par `Rust / CUDA` et `Rattle-CUDA`.
> - **Données brutes** : `Resultats/results_lab05_i7_13700h_rtx_a1000.json` (`1` warmup + `5` runs mesurés par configuration, `2026-12-31`).

---

## 1. Verdict Phase 0 — Validation Linux Natif (`4 / 4` ✅ → **Voie A Directe**)

| Point d'audit | Statut | Détails techniques vérifiés sur Fedora 44 natif |
|---|:---:|---|
| **V0.1 — Driver Linux natif & PTX `sm_86`** | ✅ **OUI** | Fallback natif de `rcuda_shim.c` vers `dlopen("libcuda.so.1", RTLD_NOW)` (`/lib64/libcuda.so.1`, driver `620.85.02`, CUDA `13.5`, `RTX A1000 6GB sm_86`). Les 4 `.ptx` précompilés `sm_86` s'exécutent sans aucune recompilation. |
| **V0.2 — FFI C dans Rattle** | ✅ **OUI** | Compilation identique de `rcuda_sys` (`unsafe extern "C"`, `#[repr(C)]`, passages de slices `&[T]`/`&mut [T]`) avec le compilateur Rattle bootstrappé localement (`/home/odin/rattle/rattle`). |
| **V0.3 — Lien dynamique Bazel (`glibc` / `-ldl`)** | ✅ **OUI** | Les 5 binaires `proved-o3` (`j1_vector_add`, `j2_ex02`, `j2_ex10`, `j2_ex11`, `j3_contracts`) se compilent et se prouvent en `240,7 s` à froid (`340` actions Bazel) et se lient proprement à `libc.so.6` + `libgcc_s.so.1`. |
| **V0.4 — Vérificateur `AnTT` (`proved-o3`)** | ✅ **OUI** *(verdict conditionnel)* | `5 / 5` binaires positifs vérifiés en `proved = True, o3 = True` (`axioms = ["rcuda_sys"]`) avec émission de `.verdict.axioms`, et `3 / 3` cibles négatives `J3` rejetées à la compilation. |

---

## 2. Jalon 1 (`J1`) — Hello GPU (`vector_add.ptx`) & Taxe Système Linux Natif vs WSL2

Charge : `vector_add.ptx` (`SHA256 cbbdbc2f...`, `1 148 B`) sur $N = 1\,048\,576$ `f32` (`12,00 Mo` VRAM, `grid_x = 4096`, `block_x = 256`), `1` warmup + `5` runs en processus frais.

| Métrique | `Rust / CUDA` *(même `.ptx`)* | **`Rattle-CUDA` (`proved-o3`, même `.ptx`)** | Ratio `Rattle / Rust` | Comparaison vs `i5 + RTX 3070` *(WSL2)* |
|---|---:|---:|---:|---|
| **Validation bit-à-bit CPU** | ✅ `0` écart (`fnv:923326817ae22325`) | ✅ **`0` écart (`fnv:923326817ae22325`)** | Identique | `100 %` identique sur les 2 GPU `sm_86` |
| **`TTFK` (médiane / P99)** | `124,75 ms` / `129,12 ms` | **`105,60 ms`** / **`108,96 ms`** | **`0,846×`** (**`-15,4 %`**) | **`1,89×` plus rapide que WSL2** (`200,0 ms`) ! |
| **Compute GPU pur (`kernel_ms`)** | `0,1049 ms` (`104,9 µs`) | **`0,1047 ms`** (`104,7 µs`) | **`0,998×`** | Silicium `RTX A1000` (`38,3 µs` sur `3070`) |
| **E2E (`H2D + Kernel + D2H`)** | `2,483 ms` | **`2,400 ms`** | **`0,966×`** | PCIe Gen4 natif (`2,40` vs `3,60 ms` WSL2) |
| **`Wall` complet processus** | `271,00 ms` | **`232,08 ms`** | **`0,856×`** (**`-14,4 %`**) | Init + calcul + teardown **`-38,9 ms`** |
| **`VmRSS` avant `cuCtxCreate`** | `2,12 Mo` (`VmHWM 2,14 Mo`) | **`1,86 Mo`** (`VmHWM 1,93 Mo`) | **`0,877×`** | Identique à WSL2 (`1,89 Mo` avant ctx) |
| **`VmHWM` après `cuCtxCreate` + 1er kernel** | `222,22 Mo` | **`188,23 Mo`** | **`0,847×`** (**`-34,0 Mo`**) | Driver Linux `620.85` : `+186,3 Mo` (`+108 Mo` WSL2) |
| **`Max RSS` pic OS (`ru_maxrss`)** | `225,70 Mo` | **`191,74 Mo`** | **`0,850×`** (**`-34,0 Mo`**) | Économie constante de **`-34 Mo`** vs Rust |

> [!important] Enseignement majeur Linux natif vs WSL2 sur `J1`
> 1. **Disparition de la latence WDDM/DXG** : sur Fedora 44 natif, le `TTFK` de `Rattle-CUDA` tombe à **`105,60 ms`** (presque `2×` plus rapide que les `199,96 ms` sous WSL2) et **creuse l'écart face à `Rust / cudarc` (`-15,4 %`, `-19,2 ms`)**.
> 2. **Économie RAM identique voire supérieure (`-34,0 Mo`)** : bien que le driver NVIDIA Linux natif `620.85.02` réserve un plancher mémoire plus large que la façade WSL2 (`+186 Mo` vs `+108 Mo` à `cuCtxCreate`), **`Rattle-CUDA` économise systématiquement `33,9` à `34,5 Mo` de `Max RSS` sur chaque banc face à `Rust / cudarc`**.

---

## 3. Jalon 2 (`J2`) — Duel Hôte Pur sur Linux Natif (`EX02`, `EX10`, `EX11`)

Règle stricte : **exactement les mêmes fichiers `.ptx` (`sm_86`)**, `1` warmup + `5` runs mesurés sur la `NVIDIA RTX A1000 6GB` (`35 W` TGP).

| Banc `LAB-03` | Métrique principale | `Rust / CUDA` *(même `.ptx`)* | **`Rattle-CUDA` (`proved-o3`, même `.ptx`)** | Ratio `Rattle` vs `Rust` | `P99` (`Rust` vs `Rattle`) | `Max RSS` (`Rust` vs `Rattle`) | Réf. `LAB-03` `i7+A1000` *(cudarc + NVRTC)* | Checksum |
|---|---|---:|---:|---:|---|---|---|---:|
| **`EX02` Direct** (`10k` launches) | Temps / `ns/node` | `15,30 ms` (`1 530,0 ns`) | **`15,31 ms` (`1 530,7 ns`)** | **`0,9995×`** *(**`+0,7 ns/call`** !)* | `15,34 ms` vs `15,34 ms` | `214,3 Mo` vs **`179,9 Mo`** (`-34,4`) | `15,38 ms` (`257,5 Mo`) | ✅ Exact |
| **`EX02` `cuGraph`** (`10k` nœuds) | Replay / `ns/node` | **`9,639 ms`** (`963,9 ns`) | `10,540 ms` (`1 054,0 ns`) | `0,915×` *(`stdev 90×` plus bas)* | `11,08 ms` vs **`10,55 ms`** | `298,2 Mo` vs **`264,0 Mo`** (`-34,2`) | `9,58 ms` (`338,8 Mo`) | ✅ Exact |
| **`EX02` `cuGraph`** *(capture)* | `capture_ms` (`10k` nœuds) | **`37,85 ms`** | `40,54 ms` | `0,934×` | — | `wall 338,0` vs `353,0 ms` | `38,70 ms` | ✅ Exact |
| **`EX10` *PagedAttention*** (`24L`) | Débit (`tok/s`) | **`1 020,25 tok/s`** | `1 018,31 tok/s` | **`0,9981×`** *(`-0,19 %`)* | `13,300 ms` vs `13,323 ms` | `241,6 Mo` vs **`207,7 Mo`** (`-33,9`) | `1 020,7 tok/s` (`282,7 Mo`) | ✅ Exact |
| **`EX10`** *(ordonnanceur CPU)* | `sched_us` (µs/iter) | **`0,23 µs`** | **`0,25 µs`** | `1,087×` *(vs `79,0 µs` Py)* | `P50 10,958` vs `10,996 ms` | `VRAM 1 224 Mo` (`99,24 %` utile) | `0,76 µs` (`514` iters, `3` préempt.) | ✅ Exact |
| **`EX11` `Q4_0` Direct** (`12L`) | Débit (`tok/s` · `TPOT`) | **`378,92 tok/s`** (`2,639 ms`) | `378,32 tok/s` (`2,643 ms`) | **`0,9984×`** *(`-0,16 %`)* | `2,640 ms` vs `2,647 ms` | `215,2 Mo` vs **`180,6 Mo`** (`-34,5`) | `376,1 tok/s` (`745,9 Mo`) | ✅ Bit-exact |
| **`EX11` `Q4_0 + cuGraph`** (`12L`) | Débit (`tok/s` · `TPOT`) | **`399,34 tok/s`** (`2,504 ms`) | `399,08 tok/s` (`2,506 ms`) | **`0,9993×`** *(`-0,07 %`)* | `2,507 ms` vs `2,510 ms` | `216,4 Mo` vs **`182,4 Mo`** (`-34,0`) | `397,2 tok/s` (`747,3 Mo`) | ✅ Bit-exact |

### Analyse technique fine — Ce que la mesure sur Linux natif révèle (`i7 + A1000` vs `i5 + 3070`)

1. **Révélation n°1 — Le pont FFI `Rattle-CUDA` est quasiment sans coût (`+0,7 ns/launch`) sur Linux natif** :
   - Sous WSL2 (`i5 + RTX 3070`), les `10 000` lancements directs d'`EX02` prenaient `127,11 ms` (Rust) vs `134,08 ms` (Rattle), faisant apparaître un écart apparent de `+697 ns/call` amplifié par la virtualisation `/dev/dxg`.
   - Sur **Fedora 44 natif (`i7-13700H`)**, les `10 000` lancements directs tombent à **`15,30 ms` en Rust (`1 530,0 ns/call`)** et **`15,31 ms` en Rattle (`1 530,7 ns/call`)** — soit **`+0,7 ns/appel` (`+0,05 %`)**, et **`Rattle-CUDA` bat même Rust en temps `wall` (`297,7` vs `316,7 ms`, `-6,0 %`)** grâce à son `TTFK` inférieur !
2. **Révélation n°2 — Parité absolue sur les charges LLM (`EX10` & `EX11`) et efficacité énergétique (`13,28 tok/J`)** :
   - **`EX10` *PagedAttention*** : **`1 018,3` vs `1 020,3 tok/s` (`0,998×`)** ; l'ordonnanceur CPU `Rattle` tourne à **`0,25 µs/iter`** (contre `0,23 µs` en Rust et **`79,0 µs`** pour l'ordonnanceur Python de `Triton` en `LAB-03` — **`316×` plus rapide** !).
   - **`EX11` `Q4_0 + cuGraph`** : **`399,08` vs `399,34 tok/s` (`0,9993×`)** avec un `wall_ms` meilleur en Rattle (**`720,0 ms`** vs `721,9 ms`), une consommation mesurée de **`30,06 W`** (soit **`13,28 tok/J`** vs `12,97 tok/J` Rust), et **`182,4 Mo` de RAM hôte** contre `216,4 Mo` en Rust PTX (`-34,0 Mo`) et **`747,3 Mo` en `LAB-03` Rust+NVRTC (`-564,9 Mo`, `-75,6 %` de RAM)** !
3. **Stabilité `P99` sur `EX02 cuGraph`** : bien que la médiane `cuGraph` soit à `10,54 ms` en Rattle vs `9,64 ms` en Rust (`0,915×`, sous variation de fréquence boost mobile `1 597–1 635 MHz`), **`Rattle-CUDA` affiche une meilleure latence `P99` (`10,55` vs `11,08 ms`)** et un écart-type **`90×` plus faible (`0,007 ms` vs `0,645 ms`)**.
4. **Validation numérique `100 %` conforme** :
   - `J1` : `fnv:923326817ae22325` (`0` écart sur `1 048 576` `f32`).
   - `EX02` : `fp:45.3601:2874.6783:0.53605:0.53590:0.86762:48.8438` (strictement identique).
   - `EX10` : `paged_err = 3,0e-4`, `preemptions = 3`, `max_batch = 23`, `iters = 514`, `useful_vram_pct = 99,24 %`.
   - `EX11` : `fp:2333683852.0:444.6961:19.51562:3873.0:13281.0` (`tok_hash = 2333683852` **100 % bit-exact** sur les 65 tokens générés, identique entre `Rattle-CUDA`, `Rust/CUDA`, `RTX A1000` et `RTX 3070`).

---

## 4. Jalon 3 (`J3`) — Contrats Formels Host $\leftrightarrow$ GPU (`AnTT` `proved-o3`)

Reproduction complète sur Fedora 44 (`i7-13700H + RTX A1000`) des 4 cibles `J3` :

| Test `J3` | Cible Bazel (`proved = True, o3 = True`) | Résultat attendu | Verdict empirique (`Fedora 44`) | Diagnostic exact |
|---|---|---|---|---|
| **Positif** *(sain)* | `//j3_contracts:j3_contracts` | Compile, prouve & exécute sur `RTX A1000` | ✅ **PASSÉ** | `J3_PROVED_OK\|mismatches=0\|checksum=fnv:923326817ae22325` (`bit_exact = True`) |
| **Négatif #1** *(débordement grille)* | `//j3_contracts:j3_neg_grid_overflow` (`4097 * 256 > 1 048 576`) | Rejet compilation `AnTT` | ✅ **REJETÉ (`exit 1`)** | `RattleTheorem` (`AnTT`) — `grid_fits_out` & `grid_fits_n` non prouvables |
| **Négatif #2** *(discordance H2D)* | `//j3_contracts:j3_neg_h2d_mismatch` (`1024 != 2048`) | Rejet compilation `AnTT` | ✅ **REJETÉ (`exit 1`)** | `RattleTheorem` (`AnTT`) — `copy_from_host-requires-clause-exact_h2d_len` |
| **Négatif #3** *(aliasing sortie)* | `//j3_contracts:j3_neg_aliasing` (`&d_a` et `&mut d_a`) | Rejet compilation Rattle | ✅ **REJETÉ (`exit 1`)** | `RattleBodies` — `this is mutably borrowed while it is already borrowed` |

---

## 5. Synthèse Comparative Cross-Machine (`i5 + RTX 3070` WSL2 vs `i7 + RTX A1000` Fedora 44)

| Métrique `Rattle-CUDA` (`proved-o3`) | 🖥️ `i5-10600KF + RTX 3070` *(WSL2)* | 💻 `i7-13700H + RTX A1000` *(Fedora 44)* | Enseignement cross-machine |
|---|---:|---:|---|
| **`J1` `TTFK`** (`Rattle` vs `Rust`) | `199,96` vs `207,75 ms` (`-3,7 %`) | **`105,60`** vs `124,75 ms` (**`-15,4 %`**) | Linux natif divise le `TTFK` par `1,89×` et amplifie l'avance de Rattle |
| **`J1` Économie `Max RSS`** | `114,1` vs `146,3 Mo` (`-32,2 Mo`) | `191,7` vs `225,7 Mo` (**`-34,0 Mo`**) | Gain RAM hôte constant (`-32` à `-34 Mo`) indépendant de l'OS |
| **`EX02` Direct — Taxe FFI `Rattle`** | `+697 ns/call` (`+5,5 %`) | **`+0,7 ns/call` (`+0,05 %`)** | Sur Linux natif, l'overhead FFI `Rattle ↔ C` est quasi nul |
| **`EX10` *PagedAttention*** (`Rattle / Rust`) | `2 087,1` / `2 071,7 tok/s` (`1,007×`) | `1 018,3` / `1 020,3 tok/s` (`0,998×`) | Parité parfaite (`±0,5 %`) ; ordonnanceur `0,25 µs` sur `i7 DDR5` |
| **`EX11` `Q4_0 + cuGraph`** (`Rattle / Rust`) | `736,4` / `733,5 tok/s` (`1,004×`) | `399,1` / `399,3 tok/s` (`0,999×`) | Parité parfaite + `-75,6 %` à `-84,6 %` de RAM vs `LAB-03` NVRTC |
| **`J3` Preuve `AnTT` + Rejets compile** | ✅ Positif + `3/3` rejets | ✅ Positif + `3/3` rejets | Reproductibilité formelle `100 %` identique sur les 2 plateformes |
