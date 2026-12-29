---
type: analyse-projet
projet: LAB-04
titre: Cartographie des 24 Architectures de Réseaux de Neurones & Protocole LAB-04
date_creation: 2026-12-29
date_maj: 2026-12-29
tags:
  - cat/analyse
  - lab
  - lab04
  - cartographie
  - methodologie
  - deep-learning
  - architectures-nn
  - constellation-sllm
  - python-plus
  - rust
  - rattle
---

# 🗺️ LAB-04 — Cartographie des 24 Architectures & Protocole Expérimental

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-04]] | [[00 - Dashboard Lab|Dashboard Général du Lab]]

---

## 1. Problématique & Vision « Constellation sLLM »

Une **constellation sLLM** remplace un modèle monolithique massif par un graphe de **micro-modèles spécialisés** coopérant à faible latence et faible empreinte mémoire :
- **Routeurs & classifieurs d'intention** (latence `< 1 ms`, démarrage instantané, RAM `< 5 Mo`),
- **Encodeurs sémantiques / signaux / vision / graphes** (extraction d'embeddings, RAG, KG-RAG, AST, audio/OCR),
- **Spécialistes séquentiels & génératifs** (micro-décodeurs GQA+RoPE, BitNet `1.58-bit`, Mamba SSM, RWKV, Sparse MoE),
- **Modules de mémoire, contrôle & vérification** (Hopfield, NTM, SNN événementiels, Flow Matching latent, vérificateurs formellement sûrs).

**Question centrale de `LAB-04`** : sur CPU réel, parmi **`Python+` (`NumPy / SciPy / Numba`)**, **`Rust` natif (`-C target-cpu=native`, `-O3 LTO`, `Rayon`)** et **`Rattle` (`proved-o3`, `Simd<f32, 8>`, `std::thread`, preuve formelle `AnTT`)**, **quelle architecture de réseau de neurones fonctionne le mieux avec quel langage, et pour quelles raisons micro-architecturales (BLAS vs non-BLAS, localité cache, irrégularité mémoire, branches/sparsité, parallélisme, démarrage, RAM, sûreté formelle) ?**

---

## 2. Règles d'équité & Conditions réelles

1. **Strictement 3 langages *from scratch*** :
   - **`Python+`** : CPython `3.14.4` + **`NumPy 2.5.5` + `SciPy 1.18.1` + `Numba 0.68.1`** (venv `~/.venvs/lab01_pyplus`). Aucun framework DL externe (pas de PyTorch/TensorFlow/ONNX). OpenBLAS (`@`) et Numba `@njit(cache=True, parallel=True)` utilisés à leur plein potentiel réel.
   - **`Rust`** : `rustc 1.100.1`, `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, **`-C target-cpu=native`** (AVX2 + FMA activés comme en production), bibliothèque partagée `lab04_nn` (`src/lib.rs`) avec GEMM/GEMV bloqués L1/L2 + **`Rayon`** (`ThreadPoolBuilder`).
   - **`Rattle`** : compilateur bootstrappé `proved-o3` (vérification formelle **AnTT** complète jusqu'aux octets machine x86-64, zéro `unsafe`, zéro `glibc`, allocateur **Mimalloc** vérifié), bibliothèque partagée `nn_common` avec noyaux SIMD explicites `Simd<f32, 8>` et contrats `requires` éliminant les *bounds checks*, plus parallélisme `std::thread::scope`.
2. **Double mode CPU systématique** :
   - **Mode `MT` (Conditions réelles sans bride)** : `8` threads (`LAB04_THREADS=8`, `OPENBLAS_NUM_THREADS=8`, `NUMBA_NUM_THREADS=8`, Rayon `8` workers, Rattle `8` threads).
   - **Mode `1T` (Référence mono-thread)** : `1` thread (`LAB04_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `NUMBA_NUM_THREADS=1`) afin d'isoler l'efficacité intrinsèque des noyaux et de mesurer le **facteur de scaling `MT / 1T`** de chaque langage sur chaque architecture.
3. **Précision & Validation numérique stricte** :
   - Calculs de réseaux en **`FP32` (`f32`)** (standard industriel CPU), sauf quantification explicite (`EX19` BitNet `1.58-bit` / `Q4_0`, `EX24`) et intégration/statistiques haute précision si requis.
   - Initialisation **100 % déterministe** via `SplitMix64` partagé à l'identique entre les 3 langages (mêmes poids, mêmes entrées, mêmes hyperparamètres, même ordre d'étapes).
   - **Validation automatique à double niveau** :
     - *Observables discrets (`exact`)* : classes `argmax`, IDs de tokens générés, experts routés Top-K, comptes de spikes, indices de récupération — **accord `100 %` bit-à-bit exigé** entre `Python+`, `Rust` et `Rattle` (en `1T` comme en `MT`).
     - *Observables continus (`v0, v1, v2`)* : `loss_init`, `loss_final`, norme $L_2$ de sortie, entropie/énergie — tolérance relative stricte **`<= 5e-3`** (pour tolérer l'ordre d'accumulation FMA/OpenBLAS vs SIMD `f32` sans masquer aucun bug).
4. **Métriques mesurées** (`5` runs mesurés + `1` warmup par couple `(langage, mode)`, hors compilation JIT Numba pré-chauffée avant `t0` mais avec coût d'import/cache mesuré dans `wall_ms` et `startup_ms`) :
   - `compute_ms` (`médiane`, `min`, `max`, `écart-type`)
   - `b1_p50_us` & `b1_p99_us` (latence en ligne *streaming* `B=1`)
   - `batch_ms` (inférence par lot) et `train_ms` (sur les `12` architectures incluant Backprop / AdamW / LoRA / BPTT / Flow Matching)
   - `wall_ms` & `startup_ms = wall_ms - compute_ms` (coût de démarrage à froid pour *spawning* dynamique de micro-modèles)
   - `max_rss_mb` (empreinte mémoire pic via `/usr/bin/time -f MAXRSS=%M` — crucial pour co-héberger `N` micro-modèles)
   - `rattle_proved` (statut de preuve formelle AnTT `proved-o3`) et temps de build.

---

## 3. Catalogue complet des 24 architectures (`8` familles)

| ID | Famille | Architecture | Inférence `B=1` & `Batch` | Training / Fine-tuning | Profil dominant attendu |
|---|---|---|---|---|---|
| **EX01** | F1 Dense | **ResMLP / SwiGLU + RMSNorm** | `64× B=1` + `B=64` | ✅ Backprop + AdamW | GEMM/GEMV dense (OpenBLAS vs SIMD) |
| **EX02** | F1 Dense | **VAE (Variational Autoencoder)** | `64× B=1` + `B=64` | ✅ ELBO + KL + AdamW | Dense + `exp`/`ln`/reparamétrisation |
| **EX03** | F1 Dense | **KAN (Kolmogorov-Arnold B-Splines)** | `64× B=1` + `B=64` | ✅ Spline Backprop + AdamW | Non-BLAS, évaluation B-splines sur arêtes |
| **EX04** | F1 Dense | **Modern Hopfield & RBF** | `64× B=1` + `B=64` | — | Retrieval mémoire associative + Softmax itératif |
| **EX05** | F2 Conv | **TCN (Causal Dilated Conv1D)** | `32× B=1` + `B=16` | ✅ Backprop Conv1D + AdamW | Accès stridés dilatés `d=1,2,4,8` |
| **EX06** | F2 Conv | **CNN 2D Moderne (DW-Sep / ConvNeXt)** | `32× B=1` + `B=16` | ✅ Backprop + AdamW | Depthwise `3×3` mémoire-bound + Pointwise `1×1` |
| **EX07** | F2 Conv | **U-Net 2D (Skip Connections)** | `16× B=1` + `B=8` | — | Multi-échelle, concaténations, upsampling |
| **EX08** | F3 Récurrent | **GRU (2 couches)** | `32× B=1` streaming + `B=16` | ✅ BPTT + AdamW | Dépendance temporelle stricte, `sigmoid`/`tanh` |
| **EX09** | F3 Récurrent | **LSTM (2 couches, 4 portes)** | `32× B=1` streaming + `B=16` | ✅ BPTT + AdamW | Séquentiel lourd (4 portes + cell state) |
| **EX10** | F3 Récurrent | **RWKV (Time-Mix WKV + Channel-Mix)** | `64` tok `B=1` + `B=16×32` | — | Récurrence exponentielle $O(1)$ état/token |
| **EX11** | F4 SSM/Long | **Mamba (Selective SSM S6)** | `64` pas `B=1` + `B=8×128` | — | Scan sélectif data-dependent ($\Delta, B, C$), non-BLAS |
| **EX12** | F4 SSM/Long | **Hyena / Long-Conv FFT** | `16× L=1024` + `B=8×1024` | — | FFT Radix-2 complexe + filtrage spectral |
| **EX13** | F5 Transformer | **Transformer Encodeur (BERT/MiniLM)** | `32× B=1` + `B=16` | ✅ Fine-tuning LoRA `r=8` | Attention bidirectionnelle + FFN + LoRA |
| **EX14** | F5 Transformer | **Transformer Décodeur (GQA+RoPE+KV)** | Prefill `64` + `64` tok + Top-k | ✅ Fine-tuning LoRA `r=8` | Bascule Prefill compute → Decode bandwidth |
| **EX15** | F5 Transformer | **Sparse MoE (Top-2 Routing, 8 experts)** | `64` tok `B=1` + `B=32×16` | ✅ Routeur + Experts Train | Routage conditionnel dynamique & dispatch creux |
| **EX16** | F5 Transformer | **Cross-Attention / Perceiver IO** | `32× B=1` + `B=16` | — | Compression `L=512 → M=32` latents |
| **EX17** | F6 Graphes | **GNN (GCN + GraphSAGE CSR)** | `64` ego-graphes + `V=4096` | ✅ Backprop GCN + AdamW | SpMM CSR irrégulier *Power-Law* |
| **EX18** | F6 Graphes | **GAT (Graph Attention Network)** | `64` requêtes + `V=2048` | — | Attention dynamique par arête + Softmax par nœud |
| **EX19** | F7 Edge/Spec | **BitNet `1.58-bit` & `INT4 Q4_0`** | `64` tok `B=1` + `B=32` | — | Bit-packing, add/sub ternaire sans mult float |
| **EX20** | F7 Edge/Spec | **SNN (Spiking NN LIF événementiel)** | `64` seq `B=1` + `B=32` | — | Propagation creuse événementielle (~10% spikes) |
| **EX21** | F7 Edge/Spec | **Diffusion / Flow Matching Latent** | `32` gén. `B=1` + `B=32` | ✅ Flow-Matching + AdamW | Boucle itérative `20` pas ODE conditionnée en $t$ |
| **EX22** | F7 Edge/Spec | **Neural ODE / Liquid NN (LTC/RK4)** | `64` traj `B=1` + `B=32` | — | Intégration RK4 sur $\Delta t$ irréguliers |
| **EX23** | F7 Edge/Spec | **NTM / Mémoire Épisodique Différentiable** | `64` pas `B=1` + `B=16×32` | — | Adressage cosinus + écriture erase/add |
| **EX24** | F8 Intégrateur | **Constellation sLLM Bout-en-Bout** | `32` req. multi-modèles | + Hybride polyglotte | Orchestration complète Routeur→Encodeur→4 Experts→Vérif |
