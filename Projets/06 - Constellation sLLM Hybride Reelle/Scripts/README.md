# Scripts LAB-06 — Constellation sLLM Hybride Réelle

Ce dossier regroupe l'ensemble du code *from scratch* de **LAB-06** (`Rust`, `Rattle proved-o3`, `Rattle-CUDA`, `CUDA PTX sm_86`, `wgpu Vulkan` sur iGPU `Intel UHD`, `IPC` multi-frontières & parseurs `mmap` `GGUF v3` / `SafeTensors`).

## Architecture des sous-dossiers

- `ptx/` — Kernels CUDA (`lab06_phase0.cu`, `lab06_llm_kernels.cu`) précompilés une seule fois en `.ptx` (`sm_86`) via `compile_ptx.c` (`libnvrtc.so.13`) et partagés à l'identique par `Rust/CUDA` et `Rattle-CUDA proved-o3` :
  - `gemv_q4_0_f32`, `gemv_q8_0_f32`, `gemv_q6_k_f32`, `gemv_i2_s_f32`, `gemv_f32`, `rms_norm_f32`, `rope_and_kv_store_f32`, `gqa_decode_attn_f32` (warp-shuffle), `swiglu_mul_f32`, `relu2_mul_f32`, `vec_add_inplace_f32`, `argmax_f32`.
- `rust_constellation/` — Workspace Cargo (`edition = 2024`, `-O3`, `lto = "fat"`, `-C target-cpu=native`) :
  - `crates/lab06_common` : protocole SHM/UDS/gRPC HTTP/2 Protobuf (`prost`)/JSON, télémétrie matérielle (`nvidia-smi`, `coretemp`, `spd5118`, `gt_act_freq_mhz`, `RSS/PSS`), checksums FNV-1a.
  - `crates/lab06_ffi_cdylib` : bibliothèque dynamique C-ABI (`liblab06_ffi_cdylib.so`) appelée in-process zéro-copie par `Rattle proved-o3`.
  - `crates/lab06_constellation_cdylib` : backend Rust (`MiniLM` + `RTX A1000 CUDA Qwen2.5 + BitNet-2B`) exposé en C-ABI (`liblab06_constellation_cdylib.so`) pour `rattle_master_orchestrator`.
  - `crates/lab06_phase0_dualgpu` : audit Phase 0 (`V0.3`) exécutant simultanément `CUDA` + `wgpu` iGPU (optionnel sur CPU `KF`/`F` sans iGPU) + `CPU Rayon`.
  - `crates/lab06_ipc_bench` : banc Jalon 1 (`J1`) comparant 6 frontières (`Mono`, `SHM`, `UDS Bin`, `UDS JSON`, `gRPC HTTP/2 Protobuf`, `HTTP/1.1 JSON`) avec travailleurs Rust et `Rattle proved-o3`.
  - `crates/lab06_loaders` : parseurs zéro-copie `mmap` (`GGUF v3 Q4_0/Q8_0/Q6_K/I2_S` + `SafeTensors`) et moteurs CPU *from scratch* (`all-MiniLM-L6-v2`, `Qwen2.5`, `Mamba-130M` Rayon & 1T, `BitNet-b1.58-2B-4T`).
  - `crates/lab06_j2_mmap_infer` : banc Jalon 2 (`J2`) Cold/Warm `mmap` vs `read()`, `H2D` Pageable vs Pinned, calibration `router_verifier.safetensors` et validation CPU vs CUDA.
  - `crates/lab06_j3_j4_constellation` : orchestrateur complet Jalons 3 & 4 (`J3` placements `P0`→`P4` dont `P4 Hybride Intelligent` et `P3` iGPU optionnel sur CPU sans iGPU, `J4` charge concurrente `N = 1..64` + budget `<= 6 144 MiB VRAM` + 6+2 frontières IPC *live*).
  - `crates/lab06_plus_suite` : extension **`LAB-06+`** (`--p1` saturation réelle `6 GiB VRAM` + *PCIe swap*, `--p2` `Mamba-130M` concurrent `K=1..8`, `--p3` `SHM spin+futex` & pilote `P4+`, `--p4` séquences longues `L = 128 → 2 048 + 32` tok sur `Qwen2.5-0.5B`, `Qwen2.5-Coder-1.5B` & `Mamba-130M`).
- `rattle_constellation/` — Module Bazel `Rattle proved-o3` (`AnTT`) :
  - `lab06_sys` : shim C Voie A (`dlopen` Rust cdylib, POSIX SHM + Linux `SYS_futex`, `AF_UNIX` UDS, `mmap`).
  - `rcuda_sys` : shim CUDA Driver API (reprise `LAB-05`).
  - `rattle_safe_contracts` : contrats formels `AnTT` **0 `unsafe` / 0 axiome** (`check_mmap_slice`, `checked_mmap_end`, `admit_vram_request`, `commit_vram_budget`, `checked_route_argmax3`, `select_expert_id`).
  - `rattle_contracts_neg` : 3 tests négatifs volontaires (`neg_vram_overflow`, `neg_mmap_oob`, `neg_route_oob`) rejetés à la compilation par `AnTT`.
  - `rattle_ipc_worker` : pilote FFI (`1,5 ns/call`) + travailleurs SHM & UDS `proved-o3`.
  - `rattle_router_verif` : Routeur + Vérificateur `proved-o3` sur vrai `router_verifier.safetensors` `mmap` (`12,8 µs` P50, `2,39 Mo` RSS) + services `shm` & `shm_futex`.
  - `rattle_cuda_qwen` : Décodeur `Qwen2.5-0.5B-Instruct Q4_0` complet en `Rattle-CUDA proved-o3` (`137 tok/s`, `TTFT 73,3 ms`, `16/16` tokens bit-exact).
  - `rattle_bitnet_mamba` : Duel CPU `Rattle proved-o3 Simd<f32, 8>` vs `Rust` sur `mamba-130m-hf` (`1T`, `8T` & `mamba_concurrent K=1..8` jusqu'à `198,4 tok/s`) et `bitnet-b1.58-2B-4T`.
  - `rattle_master_orchestrator` : **Vrai Orchestrateur Maître Polyglotte `P4+`** (`Rattle proved-o3` Routeur/Verif `AnTT` + `Mamba-130M 1T` concurrent → `dlopen` FFI `liblab06_constellation_cdylib.so`, **`23,61 req/s`**).
- `run_lab06_benchmarks.py` : orchestrateur maître consolidant tous les JSON (`LAB-06` + `LAB-06+`) dans `Resultats/` (`--sub-dir` & `--target-name` par machine).
- `generate_charts.py` : génère les 10 figures haute résolution (`--target all|i7|i5`) dans `Assets/`.

## Reproductibilité

Les 5 modèles ouverts (~3,29 Go, *ungated* HuggingFace) sont stockés hors Git dans `~/.cache/lab06_models/` avec intégrité SHA-256 vérifiée dans `~/.cache/lab06_models/manifest.json`.
