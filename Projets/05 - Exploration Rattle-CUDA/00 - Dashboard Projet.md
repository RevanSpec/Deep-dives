---
type: projet-lab
id: LAB-05
titre: Exploration Rattle-CUDA — FFI Driver API, Overhead Hôte & Contrats Formels Host-GPU
statut: termine
priorite: haute
categorie: gpu-preuve-formelle
avancement: 100
date_creation: 2026-12-29
date_maj: 2026-12-31
resume: "Portage expérimental de Rattle (proved-o3, AnTT) sur 2 GPU NVIDIA (RTX 3070 WSL2 & RTX A1000 Fedora 44 natif) via la CUDA Driver API (libcuda.so.1, Voie A directe), duel hôte pur face à Rust/CUDA sur les mêmes kernels .ptx sm_86 (EX02, EX10, EX11) et preuve formelle statique Host <-> GPU (DeviceBuf<T>, bornes de grille, H2D/D2H exact, anti-aliasing) avec 3 tests négatifs rejetés à la compilation sur les 2 machines."
tags:
  - cat/dashboard
  - lab
  - lab05
  - projet
  - rattle
  - cuda
  - gpu
  - ffi
  - antt
  - preuve-formelle
---

# 🧪 LAB-05 — Exploration `Rattle-CUDA` : FFI Driver API, Overhead Hôte & Contrats Formels Host $\leftrightarrow$ GPU

← Retour au [[00 - Dashboard Lab|Dashboard Général du Lab]] | [[Synthese - LAB-05 - i5-10600KF + RTX 3070 + 32 Go DDR4|Fiche i5 + RTX 3070]] | [[Synthese - LAB-05 - i7-13700H + RTX A1000 + 32 Go DDR5|Fiche i7 + RTX A1000]] | [[02 - Protocole & Verification Phase 0 - LAB-05|Protocole & Phase 0]]

> [!summary] 🏆 Verdict `LAB-05` — **4/4 Phase 0 (`Voie A Directe`) · 100 % `proved-o3` validé sur `2` GPU `sm_86` (`RTX 3070` WSL2 & `RTX A1000` Fedora 44) · 3/3 rejets `AnTT` à la compilation**
> - **Phase 0 (`Go / No-Go`)** : **OUI sur les 4 critères** — Rattle supporte nativement `unsafe extern "C"`, `cc_deps` (`cc_library` + `-ldl` + `dlopen("libcuda.so.1")` WSL2 & Linux natif) et les **verdicts formels conditionnels `AnTT` en `proved-o3`** (`axioms = ["rcuda_sys"]`).
> - **`J1` (`vector_add.ptx`, $1\,048\,576$ `f32`)** : bit-exact (`fnv:923326817ae22325`) sur les 2 GPU · **`TTFK`** : **`199,96` vs `207,75 ms`** (`-3,7 %`, `RTX 3070` WSL2) et **`105,60` vs `124,75 ms`** (**`-15,4 %`**, `RTX A1000` Fedora 44) · **`Max RSS`** : **`-32,2 Mo`** (`114,1` vs `146,3 Mo`, `3070`) et **`-34,0 Mo`** (`191,7` vs `225,7 Mo`, `A1000`).
> - **`J2` (Duel Hôte Pur sur les mêmes `.ptx` `sm_86`, `proved-o3`)** :
>   - `EX02` Direct (`10k` lancements) : `+697 ns/call` sous WSL2 (`134,1` vs `127,1 ms`), mais tombe à **`+0,7 ns/call` (`+0,05 %`, `15,31` vs `15,30 ms`) sur Linux natif Fedora 44** — preuve que la taxe FFI `Rattle ↔ C` est quasi nulle hors WDDM !
>   - `EX02` `cuGraph` (`10k` nœuds) : `10,15 ms` (`P99 10,18` < Rust `10,54 ms`, `3070`) & `10,54 ms` (`P99 10,55` < Rust `11,08 ms`, `stdev 90×` plus bas, `A1000`).
>   - `EX10` *PagedAttention* (`24L`, GQA 4:1) : **`2 087,1`** vs `2 071,7 tok/s` (`3070`, `-32,2 Mo`) & **`1 018,3`** vs `1 020,3 tok/s` (`A1000`, `sched 0,25 µs`, `-33,9 Mo`).
>   - `EX11` Décodeur `Q4_0 + cuGraph` (`12L ~352M`) : **`736,4`** vs `733,5 tok/s` (`3070`, `105,0 Mo`) & **`399,1`** vs `399,3 tok/s` (`A1000`, **`13,28 tok/J`**, `182,4 Mo` vs `747,3 Mo` `LAB-03`) — `tok_hash = 2333683852` **100 % bit-exact**.
> - **`J3` (Contrats Formels `AnTT` `proved-o3`)** : façade `DeviceBuf<T>` prouvée et exécutée (`mismatches = 0`) + **`3/3` bugs volontaires rejetés à la compilation sur les 2 plateformes** (`grid_x * block_x > out.len`, `src.len != dev.len` H2D, aliasing `&d_a` / `&mut d_a`).

---

## ✅ Avancement des Jalons

| Jalon | Scope | Mode Rattle | Validation | Statut |
|---|---|---|:---:|:---:|
| **Phase 0** | Audit `V0.1`→`V0.4` (`libcuda.so.1`, `extern "C"`, `cc_deps`/`-ldl`, `AnTT` `axioms`) | `unproved-o3` & `proved-o3` | ✅ `4 / 4` (`Voie A`) | 🟢 Terminé |
| **Jalon 1 (`J1`)** | `rcuda_sys` + `vector_add.ptx` ($N = 1\,048\,576$), `TTFK` & `Max RSS` avant/après `cuCtxCreate` | **`proved-o3`** | ✅ Bit-exact (`0` écart) | 🟢 Terminé |
| **Jalon 2 (`J2`)** | Duel Hôte Pur sur mêmes `.ptx` (`EX02` direct & `cuGraph`, `EX10` *PagedAttention*, `EX11` `Q4_0`) | **`proved-o3`** | ✅ `5 / 5` conformes | 🟢 Terminé |
| **Jalon 3 (`J3`)** | Façade `DeviceBuf<T>` + contrats `requires` (`AnTT`) + 3 tests négatifs de rejet à la compilation | **`proved-o3`** (natif) | ✅ Positif + `3 / 3` rejets | 🟢 Terminé |

---

## 📁 Livrables & Reproductibilité

- **Fiches de Synthèse par Machine (`2 / 2` 🟢)** :
  - 🖥️ [[Synthese - LAB-05 - i5-10600KF + RTX 3070 + 32 Go DDR4|Synthese - LAB-05 - i5-10600KF + RTX 3070 + 32 Go DDR4]] (`WSL2` · `TTFK 200 ms`, `EX10 2 087` & `EX11 736,4 tok/s`, `-32,2 Mo` RAM, `3/3` rejets `AnTT`)
  - 💻 [[Synthese - LAB-05 - i7-13700H + RTX A1000 + 32 Go DDR5|Synthese - LAB-05 - i7-13700H + RTX A1000 + 32 Go DDR5]] (`Fedora 44 natif` · `TTFK 105,6 ms` `-15,4 %`, `EX02 direct +0,7 ns/call`, `EX10 1 018` & `EX11 399,1 tok/s`, `-34,0 Mo` RAM, `3/3` rejets `AnTT`)
- **Protocole & Checklist Phase 0** : [[02 - Protocole & Verification Phase 0 - LAB-05|02 - Protocole & Vérification Phase 0 - LAB-05]]
- **Résultats JSON bruts** : `Resultats/results_lab05_i5_10600kf_rtx_3070.json`, `Resultats/results_lab05_i7_13700h_rtx_a1000.json` (et `Resultats/latest_results.json`)
- **Code source & Runner** :
  - `Scripts/ptx/` — `vector_add`, `ex02_micro_step`, `ex10_paged_attention`, `ex11_q4_llm` (`.cu` + `.ptx` `sm_86` précompilés une seule fois)
  - `Scripts/rattle/` — `rcuda_sys` (`rcuda_shim.c` + bindings FFI), `j1_vector_add`, `j2_ex02`, `j2_ex10`, `j2_ex11`, `j3_safe_gpu`, `j3_contracts` (positif + 3 négatifs)
  - `Scripts/rust_cuda/` — Référence `Rust 1.100.1` (`cudarc 0.19.10`) chargeant exactement les mêmes `.ptx`
  - `Scripts/run_lab05_benchmarks.py` — Orchestrateur automatisé (`1` warmup + `5` runs, `os.wait4` `ru_maxrss`, télémétrie NVML, vérification `J3`)
