# Scripts reproductibles — LAB-05 (`Rattle-CUDA`)

Ce dossier contient l'ensemble des sources, kernels PTX partagés et scripts de benchmark du projet **LAB-05 — Exploration `Rattle-CUDA`**.

## Architecture retenue (`Voie A — Directe`)

- **`ptx/`** : les 4 kernels CUDA `.cu` (`vector_add.cu`, `ex02_micro_step.cu`, `ex10_paged_attention.cu`, `ex11_q4_llm.cu`), le compilateur léger `compile_ptx.c` (via `libnvrtc.so.13`, `--gpu-architecture=compute_86` → `.target sm_86`) et les 4 fichiers `.ptx` précompilés **une seule fois** et chargés à l'identique par `Rust / CUDA` et `Rattle-CUDA`.
- **`rust_cuda/`** : crate baseline `Rust 1.100.1` (`cudarc 0.19.10`, `dynamic-loading`, `-O3 fat-LTO`) chargeant les **mêmes `.ptx`** pour `J1` (`j1_vector_add`) et `J2` (`j2_ex02`, `j2_ex10`, `j2_ex11`).
- **`rattle/`** : module Bazel `9.3.1` (`proved-o3` avec verdicts conditionnels `AnTT` et `axioms = ["rcuda_sys"]`) :
  - `rcuda_sys/` : micro-shim C (`rcuda_shim.c`, `cc_library` avec `-ldl`, `dlopen("/usr/lib/wsl/lib/libcuda.so.1")`) + déclarations `unsafe extern "C"` et contrats de frontière.
  - `j1_vector_add/` : Hello GPU (`vector_add.ptx`, $N = 1\,048\,576$ `f32`, `TTFK`, `Max RSS` avant/après `cuCtxCreate`, validation bit-à-bit).
  - `j2_ex02/`, `j2_ex10/`, `j2_ex11/` : portages `proved-o3` des 3 exercices critiques de `LAB-03` (`10k` micro-kernels + `cuGraph`, *PagedAttention* 24L GQA 4:1, décodeur LLM `Q4_0` 12L + `cuGraph`).
  - `j3_safe_gpu/` & `j3_contracts/` : façade sûre `DeviceBuf<T>` en Rattle natif (hors `#![dialect(Rust)]`) avec préconditions `AnTT` (`H2D`/`D2H` exact, `block_x > 0`, `grid_x * block_x <= out.len`, anti-aliasing statique sur `&mut DeviceBuf<T>`) + 3 tests négatifs rejetés à la compilation (`j3_neg_grid_overflow`, `j3_neg_h2d_mismatch`, `j3_neg_aliasing`).
- **`run_lab05_benchmarks.py`** : orchestrateur reproductible (`1` warmup + `5` runs mesurés, `os.wait4` `ru_maxrss`, télémétrie NVML, validation checksums + tests négatifs `J3`) exportant `../Resultats/results_lab05_i5_10600kf_rtx_3070.json`.

## Reproduire la campagne (WSL2 `Ubuntu-26.04`)

```bash
python3 "/mnt/c/Deep-dives/Projets/05 - Exploration Rattle-CUDA/Scripts/run_lab05_benchmarks.py"
```
