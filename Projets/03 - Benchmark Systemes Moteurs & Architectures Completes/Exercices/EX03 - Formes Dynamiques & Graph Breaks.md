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
statut: a-faire
parametres: "64 requêtes variables (batch 1..8, seq 17..2048) + control flow dynamique"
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
*(En attente d'implémentation et d'exécution — statut `a-faire`.)*
<!-- BENCH_TABLE_END -->
