---
type: projet-lab
id: LAB-04
titre: Benchmark Architectures Réseaux de Neurones & Constellation sLLM (Python+ · Rust · Rattle)
statut: termine
priorite: haute
categorie: ia-architectures
avancement: 100
date_creation: 2026-12-29
date_maj: 2026-12-31
resume: "Mise en conditions réelles de 24 architectures de réseaux de neurones (8 familles : Dense/KAN, Conv/U-Net, RNN/RWKV, Mamba/Hyena, Transformers/MoE, GNN/GAT, BitNet/SNN/Diffusion/ODE/NTM + Constellation sLLM bout-en-bout) implémentées from scratch en Python+ (NumPy/SciPy/Numba), Rust natif AVX2+Rayon et Rattle proved-o3 (SIMD+threads), en 1T et Multi-Thread, pour cartographier le langage optimal de chaque micro-modèle d'une constellation sLLM."
tags:
  - cat/dashboard
  - lab
  - lab04
  - projet
  - benchmark
  - deep-learning
  - architectures-nn
  - constellation-sllm
  - python-plus
  - rust
  - rattle
---

# 🧠 LAB-04 — Architectures de Réseaux de Neurones & Constellation sLLM (`Python+` · `Rust` · `Rattle`)

← Retour au [[00 - Dashboard Lab|Dashboard Général du Lab]] | [[03 - Synthese Globale LAB-04 & Guide Constellation sLLM|03 - Synthèse Globale & Guide Constellation sLLM]] | [[Synthese - LAB-04 - i5-10600KF + RTX 3070 + 32 Go DDR4|Fiche i5-10600KF]] | [[Synthese - LAB-04 - i7-13700H + RTX A1000 + 32 Go DDR5|Fiche i7-13700H]] | [[02 - Cartographie & Protocole LAB-04|02 - Protocole]]

> [!summary] 🏆 Verdict `LAB-04` (`24 / 24` architectures validées · `24 / 24` Rattle `proved-o3` · **`2` machines / `1 728` runs**)
> - 🖥️ **`i5-10600KF` (WSL2, `864` runs)** : **Rust `10` · Python+ `8` · Rattle `6`** (`MT 8T`) · cumul **`8 415 ms` Rattle** / `8 535 ms` Rust vs `14 286 ms` `Py+` (`Wall` : **`8,62 s`** vs `40,41 s`) · `Max RSS` **`15,4 Mo`** vs `177,4 Mo` · **`EX24`** : **Rust `62,2 ms`** / **Rattle `74,5 ms`** vs `Py+` `460,9 ms` (hybride **`33,2 ms`** streaming, `8,98×`).
> - 💻 **`i7-13700H` (Fedora 44 natif, `864` runs)** : **Rust `12` · Python+ `8` · Rattle `4`** (`MT 8T`) · cumul **`3 086 ms` Rust** / `3 605 ms` Rattle vs `4 173 ms` `Py+` (`Wall` : **`3,25 s` Rust** / `3,74 s` Rattle vs `12,28 s` `Py+`) · `Max RSS` **`15,3 Mo` Rattle** (`18/24` RAM) vs `176,8 Mo` `Py+` · **`EX24`** : **Rust `34,7 ms`** (`4 611 req/s`) / **Rattle `41,9 ms`** (meilleur `P99 1 103 µs`, `5,5 Mo`) vs `Py+` `211,1 ms` (hybride **`16,77 ms`** streaming, `7,32×`).
> - Voir [[03 - Synthese Globale LAB-04 & Guide Constellation sLLM|Synthèse Globale & Guide Constellation sLLM]] · [[Synthese - LAB-04 - i5-10600KF + RTX 3070 + 32 Go DDR4|Fiche i5]] · [[Synthese - LAB-04 - i7-13700H + RTX A1000 + 32 Go DDR5|Fiche i7]]. *(Le tableau détaillé ci-dessous affiche la campagne de référence `i5-10600KF`.)*

![[Assets/lab04_constellation_sllm_hybrid.png]]

> [!abstract] Objectif stratégique — De la mesure isolée à la **Constellation sLLM**
> Après les algorithmes CPU (`LAB-01`/`01+`), les kernels GPU (`LAB-02`) et les systèmes/moteurs complets (`LAB-03`), **`LAB-04`** met en **conditions réelles** l'ensemble du spectre des **architectures de réseaux de neurones modernes (`24` exercices en `8` familles)** dans les **3 langages CPU (`Python+`, `Rust`, `Rattle proved-o3`)**, sans framework Deep Learning externe.
> - **Double régime réel** : inférence en ligne (`streaming B=1`, latences `P50`/`P99`) + inférence *batch* (débit) + phase d'**entraînement / fine-tuning** (`Backprop + AdamW` / `LoRA` / `BPTT` / `Flow Matching`) sur les `12` architectures clés.
> - **Double mode matériel** : **Multi-Thread sans bride (`MT`, `8` threads)** avec optimisations réelles (`OpenBLAS/Numba`, `Rust -C target-cpu=native + Rayon`, `Rattle proved-o3 + Simd<f32, 8> + threads`) **+ référence Mono-Thread (`1T`)** pour mesurer l'efficacité de passage à l'échelle de chaque pile.
> - **Finalité long terme** : établir la **matrice de décision empirique de la Constellation sLLM** — quel langage affecter à chaque micro-modèle (routeur, encodeur, spécialiste SSM/Mamba, GNN-RAG, décodeur quantifié BitNet/Q4_0, vérificateur) et **pourquoi**.

---

## 🏆 Vue dynamique des 24 architectures (Obsidian Base)

![[01 - Exercices.base]]

---

## 🗺️ Panorama des 8 Familles d'Architectures (`EX01` → `EX24`)

<!-- LAB04_SUMMARY_START -->

| Famille | Exercices | Validés | Victoires `MT` (`Py+` / `Rust` / `Rattle`) | Victoires `1T` (`Py+` / `Rust` / `Rattle`) | Statut |
|---|---|:---:|:---:|:---:|---|
| <span style="color:#0EA5E9;">●</span> **F1 — Denses & Représentations** | `EX01`–`EX04` | 4/4 | `3` / `1` / `0` | `3` / `1` / `0` | 🟢 Terminé (`4/4`) |
| <span style="color:#FB923C;">●</span> **F2 — Convolutions & Spatial** | `EX05`–`EX07` | 3/3 | `0` / `3` / `0` | `2` / `1` / `0` | 🟢 Terminé (`3/3`) |
| <span style="color:#10B981;">●</span> **F3 — Récurrents & État O(1)** | `EX08`–`EX10` | 3/3 | `2` / `1` / `0` | `3` / `0` / `0` | 🟢 Terminé (`3/3`) |
| <span style="color:#2DD4BF;">●</span> **F4 — State Space & Long Contexte** | `EX11`–`EX12` | 2/2 | `1` / `0` / `1` | `1` / `0` / `1` | 🟢 Terminé (`2/2`) |
| <span style="color:#8B5CF6;">●</span> **F5 — Transformers & Routage** | `EX13`–`EX16` | 4/4 | `1` / `1` / `2` | `2` / `2` / `0` | 🟢 Terminé (`4/4`) |
| <span style="color:#F43F5E;">●</span> **F6 — Graphes & Relationnel** | `EX17`–`EX18` | 2/2 | `0` / `1` / `1` | `1` / `1` / `0` | 🟢 Terminé (`2/2`) |
| <span style="color:#FACC15;">●</span> **F7 — Edge, Basse Précision & Spécialisés** | `EX19`–`EX23` | 5/5 | `1` / `2` / `2` | `0` / `3` / `2` | 🟢 Terminé (`5/5`) |
| <span style="color:#E879F9;">●</span> **F8 — Intégrateur Constellation sLLM** | `EX24` | 1/1 | `0` / `1` / `0` | `0` / `1` / `0` | 🟢 Terminé (`1/1`) |

<!-- LAB04_SUMMARY_END -->

---

## 📊 Tableau maître des résultats (`MT` réel · `1T` référence · `Max RSS` · `Startup`)

<!-- LAB04_RESULTS_START -->

| ID | Architecture | `Py+` MT (ms) | `Rust` MT (ms) | `Rattle` MT (ms) | Gagnant `MT` | `1T` `Py+`/`Rs`/`Rt` (ms) | `B=1` P99 `Py+`/`Rs`/`Rt` (µs) | RAM `Py+`/`Rs`/`Rt` (Mo) | Proved | OK |
|---|---|---:|---:|---:|---|---:|---:|---:|:---:|:---:|
| **EX01** | [[Exercices/EX01 - ResMLP SwiGLU & RMSNorm\|ResMLP SwiGLU]] | **130.89** | 314.19 | 294.23 | **Python+** | 171.7 / 215.6 / 217.2 | 555 / 687 / 828 | 185.4 / 24.6 / 23.4 | ✅ | ✅ |
| **EX02** | [[Exercices/EX02 - Autoencodeur Variationnel VAE\|VAE (ELBO)]] | **32.37** | 63.88 | 47.86 | **Python+** | 25.4 / 29.1 / 40.1 | 71 / 16 / 37 | 160.7 / 4.9 / 2.3 | ✅ | ✅ |
| **EX03** | [[Exercices/EX03 - KAN Kolmogorov-Arnold Network\|KAN B-Splines]] | 12.70 | **4.18** | 6.44 | **Rust** | 10.6 / 5.9 / 6.5 | 79 / 6 / 7 | 158.2 / 3.6 / 1.2 | ✅ | ✅ |
| **EX04** | [[Exercices/EX04 - Modern Hopfield & RBF Network\|Hopfield & RBF]] | **43.47** | 96.09 | 76.61 | **Python+** | 45.7 / 72.2 / 49.8 | 143 / 124 / 75 | 158.2 / 3.5 / 0.8 | ✅ | ✅ |
| **EX05** | [[Exercices/EX05 - TCN Causal Dilated Conv1D\|TCN Conv1D]] | 1013.60 | **253.66** | 254.03 | **Rust** | 882.1 / 304.2 / 341.0 | 7454 / 3233 / 3389 | 169.2 / 10.4 / 10.9 | ✅ | ✅ |
| **EX06** | [[Exercices/EX06 - CNN 2D Moderne Depthwise-Separable\|CNN 2D ConvNeXt]] | 586.01 | **384.72** | 394.80 | **Rust** | 377.6 / 454.1 / 530.5 | 2581 / 2854 / 3231 | 175.2 / 12.0 / 12.6 | ✅ | ✅ |
| **EX07** | [[Exercices/EX07 - U-Net 2D Skip Connections\|U-Net 2D]] | 558.85 | **430.65** | 1081.66 | **Rust** | 1268.7 / 1313.7 / 2241.6 | 25993 / 14749 / 45294 | 165.8 / 8.7 / 7.6 | ✅ | ✅ |
| **EX08** | [[Exercices/EX08 - GRU 2 Couches & BPTT\|GRU + BPTT]] | 341.35 | **324.06** | 355.07 | **Rust** | 301.9 / 320.3 / 348.6 | 6523 / 3460 / 3069 | 170.9 / 12.8 / 14.8 | ✅ | ✅ |
| **EX09** | [[Exercices/EX09 - LSTM 2 Couches & BPTT\|LSTM + BPTT]] | **447.84** | 680.02 | 678.58 | **Python+** | 376.5 / 427.5 / 446.2 | 6799 / 5186 / 6892 | 173.3 / 16.0 / 17.3 | ✅ | ✅ |
| **EX10** | [[Exercices/EX10 - RWKV Time-Mix & Channel-Mix\|RWKV O(1)]] | **324.61** | 712.10 | 643.81 | **Python+** | 393.7 / 405.4 / 453.2 | 1100 / 1211 / 1204 | 167.7 / 12.7 / 10.3 | ✅ | ✅ |
| **EX11** | [[Exercices/EX11 - Mamba Selective SSM S6\|Mamba S6 SSM]] | 3797.37 | 509.67 | **458.98** | **Rattle** | 452.5 / 469.9 / 327.6 | 1008 / 802 / 814 | 168.3 / 11.2 / 8.9 | ✅ | ✅ |
| **EX12** | [[Exercices/EX12 - Hyena Long-Conv FFT\|Hyena FFT]] | **974.67** | 1886.23 | 1436.81 | **Python+** | 899.5 / 2351.2 / 2037.4 | 48443 / 110355 / 79117 | 270.8 / 63.7 / 61.5 | ✅ | ✅ |
| **EX13** | [[Exercices/EX13 - Transformer Encodeur BERT & LoRA\|Transf. Enc + LoRA]] | 1255.63 | 954.33 | **875.66** | **Rattle** | 1016.0 / 917.6 / 1036.9 | 23476 / 19575 / 18142 | 191.8 / 27.4 / 30.9 | ✅ | ✅ |
| **EX14** | [[Exercices/EX14 - Transformer Decodeur GQA RoPE KV-Cache\|Transf. Dec GQA]] | **237.13** | 294.64 | 253.82 | **Python+** | 242.8 / 255.7 / 268.6 | 1632 / 1294 / 1071 | 176.1 / 15.6 / 16.0 | ✅ | ✅ |
| **EX15** | [[Exercices/EX15 - Sparse MoE Top-2 Routing\|Sparse MoE Top-2]] | 347.58 | **292.19** | 316.80 | **Rust** | 336.7 / 414.8 / 437.5 | 881 / 741 / 758 | 237.7 / 86.0 / 85.9 | ✅ | ✅ |
| **EX16** | [[Exercices/EX16 - Cross-Attention & Perceiver IO\|Perceiver IO]] | 534.85 | 343.58 | **334.42** | **Rattle** | 524.3 / 360.0 / 411.1 | 6780 / 7250 / 7552 | 185.7 / 25.2 / 23.4 | ✅ | ✅ |
| **EX17** | [[Exercices/EX17 - GNN GCN & GraphSAGE CSR\|GNN CSR + Train]] | 850.86 | **165.14** | 195.80 | **Rust** | 121.4 / 176.7 / 248.6 | 168 / 13 / 28 | 186.2 / 20.3 / 17.3 | ✅ | ✅ |
| **EX18** | [[Exercices/EX18 - GAT Graph Attention Network\|GAT 4-Head CSR]] | 271.05 | 45.18 | **40.58** | **Rattle** | 108.2 / 39.2 / 51.7 | 1193 / 132 / 285 | 163.9 / 5.7 / 3.2 | ✅ | ✅ |
| **EX19** | [[Exercices/EX19 - BitNet 1.58-bit & INT4 Q4_0\|BitNet 1.58b / Q4]] | 952.81 | 287.53 | **249.83** | **Rattle** | 2161.1 / 587.1 / 467.3 | 12825 / 4762 / 3923 | 164.7 / 5.0 / 2.3 | ✅ | ✅ |
| **EX20** | [[Exercices/EX20 - SNN Spiking Neural Network LIF\|SNN LIF Creux]] | **37.92** | 38.45 | 39.61 | **Python+** | 77.3 / 76.9 / 68.5 | 563 / 525 / 542 | 159.2 / 3.5 / 1.3 | ✅ | ✅ |
| **EX21** | [[Exercices/EX21 - Diffusion & Flow Matching Latent\|Flow Matching]] | 847.96 | 362.44 | **273.17** | **Rattle** | 813.6 / 178.5 / 200.1 | 26162 / 3565 / 2486 | 168.8 / 12.0 / 9.4 | ✅ | ✅ |
| **EX22** | [[Exercices/EX22 - Neural ODE & Liquid Neural Network\|Neural ODE LTC]] | 191.52 | **23.37** | 24.32 | **Rust** | 427.6 / 42.7 / 44.9 | 2487 / 332 / 365 | 160.7 / 3.8 / 1.1 | ✅ | ✅ |
| **EX23** | [[Exercices/EX23 - NTM Memoire Episodique Differentielle\|NTM Mémoire]] | 34.03 | **6.44** | 7.35 | **Rust** | 102.8 / 16.3 / 24.0 | 255 / 67 / 94 | 161.7 / 4.9 / 2.2 | ✅ | ✅ |
| **EX24** | [[Exercices/EX24 - Constellation sLLM Bout-en-Bout\|Constellation sLLM]] | 460.85 | **62.15** | 74.51 | **Rust** | 1375.2 / 171.8 / 204.8 | 18695 / 2385 / 2428 | 178.7 / 8.1 / 5.7 | ✅ | ✅ |

<!-- LAB04_RESULTS_END -->

---

## 📁 Rapports, Visuels & Reproductibilité

- **Synthèse Globale & Guide Constellation sLLM** : [[03 - Synthese Globale LAB-04 & Guide Constellation sLLM|03 - Synthèse Globale LAB-04 & Guide Constellation sLLM]]
- **Fiches Machine dédiées (`2 / 2` 🟢)** :
  - 🖥️ [[Synthese - LAB-04 - i5-10600KF + RTX 3070 + 32 Go DDR4|Synthese - LAB-04 - i5-10600KF + RTX 3070 + 32 Go DDR4]] (`24/24` ✅ & `proved-o3` · `Rust 10 · Py+ 8 · Rattle 6` · cumul `8,41 s` Rattle)
  - 💻 [[Synthese - LAB-04 - i7-13700H + RTX A1000 + 32 Go DDR5|Synthese - LAB-04 - i7-13700H + RTX A1000 + 32 Go DDR5]] (`24/24` ✅ & `proved-o3` · `Rust 12 · Py+ 8 · Rattle 4` · cumul `3,09 s` Rust / `3,61 s` Rattle · `EX24` `34,7 ms` / hybride `16,8 ms`)
- **Protocole complet** : [[02 - Cartographie & Protocole LAB-04|02 - Cartographie & Protocole LAB-04]]
- **Visuels haute résolution** : `Assets/lab04_architectures_24_overview.png` · `Assets/lab04_constellation_sllm_hybrid.png`
- **Scripts** :
  - `Scripts/python_plus/` — `nn_common.py` + `ex01`..`ex24` (`NumPy / SciPy / Numba`)
  - `Scripts/rust/` — Crate `lab04_nn` (`-C target-cpu=native`, `-O3 fat-LTO`, `Rayon`)
  - `Scripts/rattle/` — Module Bazel `lab04_rattle_nn` (`nn_common` + `ex01`..`ex24`, `Simd<f32, 8>`, `proved-o3`)
  - `Scripts/run_benchmarks.py` & `Scripts/generate_charts.py` — Orchestrateur automatisé `1T` + `MT` + graphiques
- **Résultats bruts** : `Resultats/latest_results.json`, `Resultats/results_i5_10600kf_rtx_3070.json` & `Resultats/results_i7_13700h_rtx_a1000.json`

![[Assets/lab04_architectures_24_overview.png]]
