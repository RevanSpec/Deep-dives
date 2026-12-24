---
type: exercice-lab03
projet: LAB-03
piste: Piste C
serie: Série 3 — Piste C : Inférence LLM Bout-en-Bout
exercice_id: EX11
titre: Inférence LLM Quantifiée (FP16, INT8, INT4 Q4_0) & Décodage Spéculatif
sollicite_gpu: GPU Intensif (RTX A1000 + Intel UHD)
regime: Quantized Decode & Speculative Verification
metrique_cle: tok/s, VRAM (Mo) & KL-div
statut: a-faire
parametres: "Modèle 12 couches (~350M params) · FP16 vs W8A16 vs Q4_0 · sonde Speculative K=4"
meilleur_score: "—"
gagnant: "—"
validation_ok: false
tags:
  - exo/lab03-piste-c
  - lab
  - lab03
  - piste-c
  - gpu
  - llm
  - int4
  - quantization
  - speculative-decoding
  - multi-gpu
  - exercice
---

# 🗜️ EX11 — Inférence LLM Quantifiée (`FP16` · `INT8` · `INT4 Q4_0`) & Décodage Spéculatif

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-03]] | [[02 - Cartographie & Protocole LAB-03|Cartographie & Protocole]]

---

## 🎯 Objectif & Problème mesuré

Dans `LAB-02 EX11`, le kernel `GEMV INT4 Q4_0` de `Rust CUDA` a atteint `124,1 GB/s` réels (`794 GB/s` équivalent `FP32`), écrasant `PyTorch` de **`64,8×`**. Ici, nous appliquons la quantification **à un modèle complet de `12` couches (`~350M` paramètres)** pour mesurer le gain bout-en-bout (`tok/s` et `VRAM`) entre `FP16`, `INT8 W8A16` et `INT4 Q4_0`, puis nous évaluons le **décodage spéculatif** (vérification parallèle de `K = 4` tokens candidats en un seul passage de lecture des poids !).

## 📐 Spécification technique

- **Modèle complet quantifié (`12` couches, `d_model = 1536`, `d_ff = 4096`)** :
  - `FP16` : `~700 Mo` de poids en VRAM,
  - `INT8 (W8A16, groupe 32)` : `~370 Mo`,
  - `INT4 (Q4_0, groupe 32)` : `~195 Mo` (décompression *on-the-fly* en registres — tenant aisément dans la `RTX A1000` **et** sur l'iGPU `Intel UHD` en `wgpu` !).
- **Sonde Décodage Spéculatif (`K = 4`)** :
  - Un *draft* déterministe propose `4` tokens candidats (avec taux d'acceptation contrôlé $\alpha \in \{0.5, 0.75, 0.9\}$), vérifiés en **un seul appel `GEMM` de batch `K+1 = 5`** (transformant un `GEMV` *bandwidth-bound* en mini-`GEMM` qui amortit la lecture des poids !).

## 🧪 Cas limites éprouvés

1. **Gain réel `FP16 → INT4` en bout-en-bout** : quelle part du gain théorique `3,5×` sur les poids survit une fois ajoutés `RMSNorm`, `RoPE`, `KV-Cache` et l'attention ?
2. **Effet de levier du Décodage Spéculatif (`K = 4`)** : accélération nette en `tok/s` en fonction du taux d'acceptation $\alpha$, et coût du *rollback* du `KV-Cache` lors d'un rejet.
3. **Précision numérique** : mesure de la divergence KL / dérive `argmax` de `INT8` et `INT4 Q4_0` face à la référence `FP16`.
4. **Portabilité Dual-GPU (`Rust wgpu`)** : exécution du même binaire LLM `INT4 Q4_0` sur **`NVIDIA RTX A1000`** ET sur l'iGPU **`Intel UHD`** (mémoire unifiée).

## ⚙️ Piles comparées & Métriques

- **Piles** : `Rust CPU` (baseline `Q4_0`) · `PyTorch` (`FP16` / déquantification `Q4_0`) · `Python / Triton` (`W8A16` / `Q4_0`) · `Rust / CUDA` (`Q4_0` registres + `CUDA Graph`) · **`Rust / wgpu`** (`RTX A1000` + `Intel UHD`).
- **Métriques** : `tok/s` (`FP16`, `INT8`, `INT4`, `INT4 + Speculative K=4`), `vram_peak_mb`, bande passante effective (`GB/s`), divergence KL vs `FP16`, `W` et `tok/Joule`.
- **Validation** : conformité stricte des logits par format (`FP16`, `INT8`, `Q4_0`) et équivalence mathématique exacte entre décodage standard et décodage spéculatif (même suite de tokens !).

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
*(En attente d'implémentation et d'exécution — statut `a-faire`.)*
<!-- BENCH_TABLE_END -->
