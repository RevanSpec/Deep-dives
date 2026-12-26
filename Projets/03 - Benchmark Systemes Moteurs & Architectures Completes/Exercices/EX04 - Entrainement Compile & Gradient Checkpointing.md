---
type: exercice-lab03
projet: LAB-03
piste: Piste A
serie: Série 1 — Piste A : Compilation DL & CUDA Graphs
exercice_id: EX04
titre: Entraînement Compilé Complet & Activation Checkpointing sous 6 GiB VRAM
sollicite_gpu: GPU (100 %)
regime: Full Training & VRAM Budget (6 GiB)
metrique_cle: TFLOP/s & vram_peak_mb
statut: termine
parametres: "ResMLP / Mini-Transformer 8 couches · 50 steps AdamW · avec/sans checkpointing"
meilleur_score: "108.47 ms/step (11.40 TFLOP/s)"
gagnant: "torch.compile (std)"
validation_ok: true
tags:
  - exo/lab03-piste-a
  - lab
  - lab03
  - piste-a
  - gpu
  - training
  - torch-compile
  - checkpointing
  - vram
  - exercice
---

# 🏋️ EX04 — Entraînement Compilé & *Activation Checkpointing* (`6 GiB` VRAM)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-03]] | [[02 - Cartographie & Protocole LAB-03|Cartographie & Protocole]]

---

## 🎯 Objectif & Problème mesuré

Dans `LAB-02 EX12`, l'entraînement portait sur un MLP 3 couches léger où `PyTorch Autograd` brillait par sa concision. Cet exercice passe à une **architecture profonde de `8` couches** calibrée pour pousser la VRAM de la **`RTX A1000 6GB`** près de sa limite, afin de comparer **AOTAutograd + Inductor (`torch.compile`)**, l'**activation checkpointing** (échange calcul ↔ VRAM) et une implémentation **`Rust CUDA` (`cuBLAS` + NVRTC + `CUDA Graphs`)**.

## 📐 Spécification technique

- **Architecture** : `8` blocs résiduels (`RMSNorm → Linear up → SiLU → Linear down + Residual`, $B = 256$, $D = 1024$, $D_{\text{ff}} = 2048$, précision mixte `FP16`/`FP32` master weights + `AdamW`).
- **Deux régimes mesurés sur `50` pas d'optimisation** :
  1. **Standard** (toutes les activations conservées en VRAM),
  2. ***Gradient / Activation Checkpointing*** (recalcul des activations pendant le `Backward` pour diviser la VRAM pic par `~3×`).

## 🧪 Cas limites éprouvés

1. **Frontière mémoire `6 GiB` VRAM** : comportement près de la saturation (gestion des allocations temporaires du `Backward` et des états `m`/`v` d'`AdamW`).
2. **Temps jusqu'au 1ᵉʳ pas (*Time-to-First-Step*)** : compilation `Forward + Backward + Optimizer` de `torch.compile` face à `Rust CUDA`.
3. **Compromis recalcul vs mémoire** : surcoût exact (en `%`) du *checkpointing* sur chaque pile.
4. **Dérive numérique sur `50` steps** : les courbes de *loss* doivent converger de manière strictement cohérente sur toutes les piles.

## ⚙️ Piles comparées & Métriques

- **Piles** : `PyTorch eager` · `PyTorch torch.compile` · `Rust CUDA` (`cuBLAS` + NVRTC + `CUDA Graph`) · `Rust wgpu` *(sonde portabilité)*.
- **Métriques** : `step_ms`, `time_to_first_step_s`, `TFLOP/s`, `vram_peak_mb` (standard vs checkpointed), `max_rss_mb`, courbe de *loss*.
- **Validation** : `loss` initiale, intermédiaire (`step 25`) et finale (`step 50`) + norme L2 des poids finaux dans la tolérance stricte.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
> [!summary] Campagne mesurée le `2026-12-25 23:26:19` — `NVIDIA GeForce RTX 3070` (`8` couches ResMLP `M=6144, D=1024, D_ff=2048`, `50` steps AdamW, `FP32` strict, budget `< 6 GiB` VRAM vérifié)
> - **Validation** : ✅ Convergence strictement identique (loss step 1/25/50 + norme L2 poids finaux) · **Gagnant** : **torch.compile (std)**

| Pile | `step_ms` | Débit (TFLOP/s) | `TTFS` (`s`) | VRAM pic (Mo) | `loss_1 → loss_50` | `Max RSS` (Mo) | Err. rel. |
|---|---:|---:|---:|---:|---|---:|---:|
| **PyTorch eager (std)** | **127.863** | **9.67** | 0.37 s | **1912.5** | `0.54868 → 0.33301` | 1337.7 | `2.6e-04` |
| **torch.compile (std)** | **108.474** | **11.40** | 12.28 s | **1632.5** | `0.54868 → 0.33233` | 1196.3 | `3.5e-03` |
| **PyTorch eager (ckpt)** | **148.645** | **8.32** | 0.40 s | **888.4** | `0.54868 → 0.33301` | 1341.5 | `2.6e-04` |
| **torch.compile (ckpt)** | **128.116** | **9.65** | 12.81 s | **841.9** | `0.54868 → 0.33233` | 1197.4 | `3.5e-03` |
| **Rust / CUDA (std)** | **115.238** | **10.73** | 0.55 s | **1816.3** | `0.54868 → 0.33310` | 493.4 | `0.0e+00` |
| **Rust / CUDA (std + cuGraph)** | **114.426** | **10.81** | 0.58 s | **1816.3** | `0.54868 → 0.33310` | 494.4 | `0.0e+00` |
| **Rust / CUDA (ckpt)** | **135.301** | **9.14** | 0.58 s | **976.1** | `0.54868 → 0.33310` | 493.6 | `0.0e+00` |
| **Rust / CUDA (ckpt + cuGraph)** | **135.541** | **9.13** | 0.57 s | **976.1** | `0.54868 → 0.33310` | 494.4 | `0.0e+00` |
<!-- BENCH_TABLE_END -->
