---
type: exercice-lab03
projet: LAB-03
piste: Piste C
serie: Série 3 — Piste C : Inférence LLM Bout-en-Bout
exercice_id: EX10
titre: KV-Cache Paginé (PagedAttention) & Continuous Batching sous 6 GiB VRAM
sollicite_gpu: GPU Intensif + CPU
regime: VRAM Paging, Dynamic Scheduling & P99
metrique_cle: tok/s agrégé & % VRAM utile
statut: a-faire
parametres: "32 séquences hétérogènes (64→2048 tok) · pages de 16 tokens · plafond 5 GiB VRAM"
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
  - paged-attention
  - kv-cache
  - batching
  - vram
  - exercice
---

# 📄 EX10 — `KV-Cache` Paginé (*PagedAttention*) & *Continuous Batching*

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-03]] | [[02 - Cartographie & Protocole LAB-03|Cartographie & Protocole]]

---

## 🎯 Objectif & Problème mesuré

Un moteur d'inférence en production (vLLM, TensorRT-LLM, mistral.rs) ne sert pas une requête isolée mais des dizaines de séquences de longueurs très différentes qui arrivent et se terminent à tout moment. Avec un `KV-Cache` contigu paddé à `max_seq_len`, **60 % à 80 % de la VRAM est gaspillée** (critique sur `6 GiB` !). Cet exercice compare l'implémentation d'un **allocateur de pages `KV` + kernel *PagedAttention* + ordonnanceur *Continuous Batching*** entre Python (`PyTorch`/`Triton`) et Rust (`CUDA`/`wgpu`).

## 📐 Spécification technique

- **Charge simulée déterministe** : `32` requêtes arrivant de façon échelonnée avec des longueurs de prompt (`64` à `1 536` tokens) et de génération (`32` à `512` tokens) hétérogènes (distribution *heavy-tail*).
- **Gestion mémoire paginée** :
  - Pool VRAM fixe découpé en **blocs physiques de `block_size = 16` tokens** (`[num_blocks, n_kv_heads, block_size, head_dim]`),
  - Table de pages par séquence (`block_table[seq_id, logical_block] -> physical_block`),
  - Allocation à la demande à chaque franchissement de multiple de `16`, libération immédiate dès la fin de séquence (`EOS`), et politique de file d'attente / *preemption* si la VRAM libre tombe sous le seuil de sécurité (`5,0 GiB`).
- **Kernel *PagedAttention*** : calcul d'attention sur blocs physiques non contigus via la `block_table` (avec `GQA 4:1` et réduction en SRAM).

## 🧪 Cas limites éprouvés

1. **Fragmentation interne/externe VRAM** : comparaison directe du débit maximal (`batch` effectif soutenable) entre `KV-Cache` contigu paddé (qui déclenche OOM sur `6 GiB` !) et `KV-Cache` paginé (`< 4 %` de gaspillage).
2. **Indirection mémoire du kernel *PagedAttention*** : coût exact des lectures non contiguës via `block_table` face à un cache contigu.
3. **Latence de l'ordonnanceur CPU (*Continuous Batching*)** : temps de mise à jour des tables de pages et préparation des lots à chaque itération (Python vs Rust).
4. **Latence `P99` par token** sous saturation proche de `5 GiB`.

## ⚙️ Piles comparées & Métriques

- **Piles** : `PyTorch` (cache contigu paddé de référence + version paginée) · `Python / Triton` (kernel *PagedAttention*) · `Rust / CUDA` (allocateur pages + kernel *PagedAttention*) · `Rust / wgpu`.
- **Métriques** : débit agrégé (`tok/s` total), `TPOT` `P50 / P99 (ms)`, taux d'utilisation VRAM utile (`%`), temps CPU d'ordonnancement par itération (`µs`), nombre d'OOM/préemptions.
- **Validation** : sortie *PagedAttention* strictement identique à l'attention contiguë de référence (`max_rel_err < 1e-3`).

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
*(En attente d'implémentation et d'exécution — statut `a-faire`.)*
<!-- BENCH_TABLE_END -->
