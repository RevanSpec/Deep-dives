---
type: exercice-lab03
projet: LAB-03
piste: Piste C
serie: Série 3 — Piste C : Inférence LLM Bout-en-Bout
exercice_id: EX09
titre: Transformer Multi-Couches (GQA) — Prefill vs Decode avec KV-Cache
sollicite_gpu: GPU Intensif + CPU
regime: Compute-Bound (Prefill) → Bandwidth/Launch-Bound (Decode)
metrique_cle: TTFT (ms) & TPOT (tok/s)
statut: a-faire
parametres: "12 couches Llama-like (d=1024, GQA 16Q/4KV, d_ff=2816, FP16) · L=1024 Prefill + 128 Decode"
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
  - kv-cache
  - prefill
  - decode
  - exercice
---

# 🧠 EX09 — Transformer Multi-Couches (`GQA`) : `Prefill` vs `Decode` (`KV-Cache`)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-03]] | [[02 - Cartographie & Protocole LAB-03|Cartographie & Protocole]]

---

## 🎯 Objectif & Problème mesuré

Dans `LAB-02`, nous avons mesuré isolément `FlashAttention` (`EX09`), `RMSNorm+RoPE+SwiGLU` (`EX10`) et `GEMV` (`EX11`). Dans un vrai LLM, l'exécution bascule brutalement entre deux régimes physiques opposés :
1. **`Prefill` (traitement du prompt `L = 1 024`)** : *Compute-Bound* (GEMM denses sur Tensor Cores `FP16`), mesuré par le **Time-To-First-Token (`TTFT`)**.
2. **`Decode` (génération auto-régressive `128` tokens avec `KV-Cache`)** : *Memory-Bandwidth-Bound* + *Launch-Overhead-Bound* (`12` couches × `~10` kernels = `~120` lancements par token !), mesuré par le **Time-Per-Output-Token (`TPOT` / `tok/s`)**.

## 📐 Spécification technique

- **Architecture déterministe `Llama-like` (`~160M` paramètres en `FP16`, `~320 Mo` poids)** :
  - `12` couches identiques (`RMSNorm` pré-attention → projections `Q/K/V` en **Grouped-Query Attention `16` têtes Q / `4` têtes KV**, `head_dim = 64` → `RoPE` → mise à jour `KV-Cache` → Attention causale → projection `O` + résiduel → `RMSNorm` → FFN `SwiGLU` `d_ff = 2816` + résiduel).
  - Poids synthétiques déterministes bornés (initialisation stable pour éviter toute saturation `FP16`).
- **Scénario** : `Prefill` d'un prompt de `1 024` tokens, puis génération de `128` tokens consécutifs en mode *greedy* (`argmax`).

## 🧪 Cas limites éprouvés

1. **Effondrement du *launch overhead* en `Decode`** : `128` tokens × `~120` kernels = **`~15 360` lancements GPU** — écart massif attendu entre `PyTorch eager` / `Triton` sans graphe vs **`CUDA Graphs` / `Rust CUDA`**.
2. **Efficacité `GQA` (ratio `4:1` Q/KV)** : lecture réduite du `KV-Cache` sans duplication naïve de `K/V` en VRAM.
3. **Transition `Prefill → Decode`** : gestion propre des positions `RoPE` (`pos = 0..1023` puis `1024..1151`) et de l'extension incrémentale du cache.
4. **Budget VRAM sur `6 GiB`** : poids + `KV-Cache` + activations temporaires.

## ⚙️ Piles comparées & Métriques

- **Piles** : `Rust CPU` (baseline) · `PyTorch eager` · `PyTorch + torch.compile / CUDAGraph` · `Python / Triton` · `Rust / CUDA` (`cuBLAS` + NVRTC + `cuGraph`) · `Rust / wgpu`.
- **Métriques** : `TTFT (ms)`, `TPOT (ms/tok)` & `tok/s`, efficacité bande passante `Decode` (`%` des `128 GB/s` utiles), `vram_peak_mb`, `max_rss_mb`.
- **Validation** : `100 %` d'accord `argmax` sur les `128` tokens générés + erreur relative logits `< 5e-3` (`FP16`).

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
*(En attente d'implémentation et d'exécution — statut `a-faire`.)*
<!-- BENCH_TABLE_END -->
