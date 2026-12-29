---
type: protocole-projet
projet: LAB-05
titre: Protocole & Vérification Phase 0 — Portage Rattle-CUDA (FFI Driver API & Preuve Formelle Host-GPU)
date_creation: 2026-12-29
date_maj: 2026-12-29
statut: termine
machine: i5-10600KF + RTX 3070 + 32 Go DDR4
os: WSL2 Ubuntu-26.04
tags:
  - cat/documentation
  - lab
  - lab05
  - rattle
  - cuda
  - gpu
  - ffi
  - antt
  - preuve-formelle
---

# 🧪 LAB-05 — Protocole : Exploration `Rattle-CUDA` (FFI Driver API, Overhead Hôte & Contrats Formels Host $\leftrightarrow$ GPU)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-05]] | [[Synthese - LAB-05 - i5-10600KF + RTX 3070 + 32 Go DDR4|Synthèse LAB-05]] | [[00 - Dashboard Lab|Dashboard Général du Lab]]

> [!abstract] Objectif de `LAB-05`
> Vérifier empiriquement si **Rattle** (`Bazel 9.3.1`, `proved-o3` / `unproved-o3`) peut piloter un GPU NVIDIA via la **CUDA Driver API** (`libcuda.so.1`) et des kernels `.ptx` précompilés, puis mesurer :
> 1. La **faisabilité réelle** du pont FFI / lien dynamique sous WSL2 (`Phase 0`),
> 2. L'**overhead hôte pur** (démarrage, `Max RSS` post-contexte, lancement direct, `cuGraphLaunch`, ordonnanceur CPU) face à la référence **`Rust / CUDA`** (`cudarc`) sur les mêmes `.ptx`,
> 3. La possibilité d'apporter une valeur inédite par rapport à Rust : **prouver statiquement côté hôte (`AnTT`)** qu'aucune grille (`grid * block <= buf.len`) ni copie H2D/D2H ne déborde en VRAM.

---

## 1. Environnement matériel & Références de comparaison

- **Station** : `Intel Core i5-10600KF @ 4.10 GHz` (`6C/12T`, WSL2 `Ubuntu-26.04`) + `NVIDIA GeForce RTX 3070` (`8 GiB GDDR6`, Ampere `sm_86`, CUDA `13.5`).
- **Compilateur cible** : Rattle local (`~/rattle`, `Bazel 9.3.1`) vs baseline `Rust 1.100.1` (`cudarc`, `LAB-02` & `LAB-03`).
- **Bibliothèque driver WSL2** : `/usr/lib/wsl/lib/libcuda.so.1` *(ne pas lier `/usr/local/cuda/lib64/stubs/libcuda.so` qui échoue à l'exécution avec `CUDA_ERROR_STUB_LIBRARY`)*.
- **Règle d'équité stricte** : tous les kernels GPU sont compilés une seule fois en `.ptx` (`sm_86`) et chargés à l'identique par `Rattle` et par `Rust / CUDA`. Le silicium exécute exactement les mêmes instructions : **seul le code hôte est mesuré**.

---

## 2. Phase 0 — Audit Go / No-Go du compilateur Rattle

- [x] **V0.1 — Vérification Driver WSL2 & Compilation PTX `sm_86`** — ✅ **OUI** (`/usr/lib/wsl/lib/libcuda.so.1`, `cuInit=0`, `cuDeviceGetCount=1`, driver `13050` ; précompilation `.cu -> .ptx sm_86` via `libnvrtc.so.13` / NVRTC `13.0.88`, `nvcc` Linux absent sous WSL2).
- [x] **V0.2 — Support FFI C dans la grammaire Rattle** — ✅ **OUI** (natif : `unsafe extern "C"`, `#[repr(C)]`, passages de slices `&[T]`/`&mut [T]` dépliés en `(ptr, len)`).
- [x] **V0.3 — Lien dynamique (`glibc` / `cc_library` / `-ldl`) sous Bazel** — ✅ **OUI** (natif : `cc_deps`, `linkopts = ["-ldl"]`, binaire ELF dynamique `libc.so.6` + `dlopen` → **Voie A Directe retenue**).
- [x] **V0.4 — Comportement du vérificateur `AnTT` (`proved-o3`)** — ✅ **OUI (verdict conditionnel)** (`proved = True, o3 = True, axioms = ["rcuda_sys"]`, génération automatique de `.verdict.axioms`).

---

## 3. Plan expérimental — Les 3 Jalons (`J1` → `J3`)

- [x] **Jalon 1 (`J1`)** — Hello GPU (`rcuda_sys`) & Taxe Système réelle (`vector_add.ptx`, $N = 1\,048\,576$ `f32`, validation bit-à-bit, `TTFK`, `Max RSS` avant/après `cuCtxCreate`).
- [x] **Jalon 2 (`J2`)** — Duel Hôte Pur face à `Rust / CUDA` sur les mêmes `.ptx` (`EX02` direct & `cuGraph`, `EX10` *PagedAttention*, `EX11` décodeur `Q4_0` direct & `cuGraph`, `5` runs mesurés + `1` warmup).
- [x] **Jalon 3 (`J3`)** — Contrats Formels Host $\leftrightarrow$ GPU (`DeviceBuf<T>`, `requires` vérifiés par `AnTT` en `proved-o3`, plus 3 tests négatifs rejetés à la compilation : débordement de grille, discordance H2D, aliasing de sortie).
