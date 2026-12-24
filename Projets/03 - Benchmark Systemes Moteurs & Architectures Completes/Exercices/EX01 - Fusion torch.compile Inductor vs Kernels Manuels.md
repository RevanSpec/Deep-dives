---
type: exercice-lab03
projet: LAB-03
piste: Piste A
serie: Série 1 — Piste A : Compilation DL & CUDA Graphs
exercice_id: EX01
titre: Fusion Automatique torch.compile (Inductor) vs Kernels Manuels
sollicite_gpu: GPU (100 %)
regime: Graph Fusion & Compile Overhead
metrique_cle: GB/s & cold_compile_s
statut: a-faire
parametres: "Chaîne LLM 8 ops (8192×4096) · FP32 & FP16 · tail impair"
meilleur_score: "—"
gagnant: "—"
validation_ok: false
tags:
  - exo/lab03-piste-a
  - lab
  - lab03
  - piste-a
  - gpu
  - torch-compile
  - inductor
  - triton
  - cuda
  - exercice
---

# 🔥 EX01 — Fusion Automatique `torch.compile` (Inductor) vs Kernels Manuels

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-03]] | [[02 - Cartographie & Protocole LAB-03|Cartographie & Protocole]]

---

## 🎯 Objectif & Problème mesuré

En `LAB-02`, `PyTorch eager` a été laminé par la matérialisation de tenseurs intermédiaires en GDDR6 (`EX01` : `576` vs `256 Mo` VRAM ; `EX10` : `1 056` vs `416 Mo` VRAM, `6,76×` plus lent que `Rust CUDA`). Cet exercice mesure jusqu'où **TorchInductor (`torch.compile`)** parvient à générer automatiquement des kernels Triton fusionnés équivalents à du code écrit à la main, **et combien coûte la compilation à froid**.

## 📐 Spécification technique

- **Pipeline fusionné (8 opérateurs chaînés en une passe cible)** :
  1. `RMSNorm` sur la dernière dimension ($D = 4096$, $M = 8192$, $\epsilon = 10^{-6}$),
  2. Application de **RoPE** (fréquences trigonométriques par paire $(2k, 2k+1)$),
  3. Projections / combinaisons élémentaires `SwiGLU` ($\text{SiLU}(u) \odot v$),
  4. Ajout résiduel + clamping de stabilité + normalisation quadratique de sortie.
- **Sonde secondaire** : même pipeline sur dimensions non alignées ($M = 8193, D = 4097$) et comparaison `FP32` vs `FP16`.

## 🧪 Cas limites éprouvés

1. **Coût de compilation à froid (`cold_compile_s`)** vs temps en régime chaud (`warm_kernel_ms`) : calcul du **seuil d'amortissement** (nombre d'appels nécessaires pour rentabiliser `torch.compile`).
2. **Empreinte VRAM pic (`vram_peak_mb`)** : vérifier si Inductor élimine effectivement les `~640 Mo` de tenseurs intermédiaires d'`eager`.
3. **Modes Inductor** : `default` vs `reduce-overhead` vs `max-autotune`.
4. **Excursion numérique large** (`[-25, +25]`) pour vérifier l'absence de dérive `SiLU`/`exp` générée par Inductor.

## ⚙️ Piles comparées & Métriques

- **Piles** : `PyTorch eager` · `PyTorch torch.compile (default / max-autotune)` · `Python / Triton` (kernel manuel) · `Rust / CUDA` (NVRTC manuel).
- **Métriques** : `warm_kernel_ms`, `cold_compile_s`, `GB/s`, `vram_peak_mb`, `max_rss_mb`, seuil d'amortissement (`N_calls`).
- **Validation** : erreur relative maximale `< 1e-4` (`FP32`) / `< 5e-3` (`FP16`) contre la référence déterministe sur somme, norme L2 et points de bord.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
*(En attente d'implémentation et d'exécution — statut `a-faire`.)*
<!-- BENCH_TABLE_END -->
