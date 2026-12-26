---
type: exercice-lab03
projet: LAB-03
piste: Piste A
serie: Série 1 — Piste A : Compilation DL & CUDA Graphs
exercice_id: EX03
titre: Formes Dynamiques, Graph Breaks & Tempête de Recompilations
sollicite_gpu: GPU (100 %)
regime: Dynamic Shapes & P99 Tail Latency
metrique_cle: P50 / P99 / Max (ms)
statut: termine
parametres: "64 requêtes variables (batch 1..8, seq 17..2048) + control flow dynamique"
meilleur_score: "P99 5.68 ms (tot 76.1 ms)"
gagnant: "Rust / CUDA (paramétrique)"
validation_ok: true
tags:
  - exo/lab03-piste-a
  - lab
  - lab03
  - piste-a
  - gpu
  - torch-compile
  - dynamic-shapes
  - p99
  - exercice
---

# 🌪️ EX03 — Formes Dynamiques, *Graph Breaks* & Recompilations

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-03]] | [[02 - Cartographie & Protocole LAB-03|Cartographie & Protocole]]

---

## 🎯 Objectif & Problème mesuré

En production (serveurs d'inférence, traitement de flux), les tenseurs n'ont jamais une forme fixe. Cet exercice éprouve le **principal angle mort des compilateurs DL (`torch.compile` / `CUDA Graphs`)** : une séquence de requêtes à géométries variées avec branchements dépendant des données, provoquant *guard failures*, *graph breaks* et tempêtes de recompilations qui font exploser la **latence `P99` / `Max`**.

## 📐 Spécification technique

- **Flux déterministe de `64` requêtes consécutives** :
  - `batch_size` $\in \{1, 2, 3, 4, 6, 8\}$,
  - `seq_len` tiré de façon déterministe entre `17` et `2 048` (incluant des nombres premiers / non-multiples de `16` et `64`),
  - **Branchement conditionnel dépendant des données** (ex. routage MoE simplifié / masque creux dépendant d'un seuil `scalar.item()` ou filtrage `nonzero`).
- Chaque requête exécute un bloc `LayerNorm → Projection → Routage conditionnel → FFN SwiGLU`.

## 🧪 Cas limites éprouvés

1. **`torch.compile(dynamic=False)`** : mesure de l'explosion de latence liée au dépassement de `cache_size_limit` et au repli *eager*.
2. **`torch.compile(dynamic=True)` (SymPy / Symbolic Shapes)** : vérifie si la spécialisation symbolique élimine les recompilations — et à quel coût de performance en régime permanent.
3. **Résilience des kernels natifs paramétriques (`Triton` & `Rust CUDA`)** : zéro recompilation quelle que soit la forme `(B, L)`, latence `P99` plate.
4. **Coût mémoire compilateur** (`max_rss_mb`) après `64` formes distinctes.

## ⚙️ Piles comparées & Métriques

- **Piles** : `PyTorch eager` · `torch.compile(dynamic=False)` · `torch.compile(dynamic=True)` · `Triton` · `Rust CUDA`.
- **Métriques** : temps total des `64` requêtes, `P50 / P95 / P99 / Max` par requête (`ms`), nombre de recompilations / *graph breaks*, `max_rss_mb`, `vram_peak_mb`.
- **Validation** : conformité numérique (`max_rel_err < 1e-4`) sur chacune des `64` sorties.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
> [!summary] Campagne mesurée le `2026-12-25 23:26:19` — `NVIDIA GeForce RTX 3070` (`64` requêtes dynamiques `B ∈ {1..8}`, `L ∈ [17..2048]` + routage conditionnel `scalar.item()` & `nonzero`)
> - **Validation** : ✅ 100 % conforme sur les 64 sorties · **Gagnant (`P99` / Total)** : **Rust / CUDA (paramétrique)**

| Pile | Total `64` req. (ms) | `P50` (ms) | `P95` (ms) | `P99` (ms) | `Max` (ms) | Recompilations | Graph Breaks | VRAM pic (Mo) | `Max RSS` (Mo) | Err. rel. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PyTorch eager** | **134.19** | 1.679 | 5.021 | **5.815** | 6.393 | 0 | 0 | 644.5 | 1203.6 | `2.8e-09` |
| **torch.compile (dynamic=False)** | **25894.93** | 2.224 | 1549.174 | **2937.994** | 4638.320 | 48 | 32 | 730.0 | 1514.8 | `2.1e-09` |
| **torch.compile (dynamic=True)** | **6298.07** | 1.674 | 5.363 | **2502.221** | 5339.726 | 4 | 2 | 623.8 | 1254.2 | `6.5e-10` |
| **Python / Triton** | **117.41** | 1.470 | 4.404 | **5.608** | 6.074 | 0 | 0 | 678.7 | 1120.5 | `1.8e-09` |
| **Rust / CUDA (paramétrique)** | **76.14** | 0.887 | 2.253 | **5.681** | 10.767 | 0 | 0 | 778.0 | 530.6 | `0.0e+00` |
<!-- BENCH_TABLE_END -->
