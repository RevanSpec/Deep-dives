---
type: exercice-lab03
projet: LAB-03
piste: Piste C
serie: Série 3 — Piste C : Inférence LLM Bout-en-Bout
exercice_id: EX12
titre: Pipeline Complet Host-GPU — Tokenisation BPE, Orchestration & Sampling GPU
sollicite_gpu: Hybride GPU + CPU
regime: Host-Device Sync, Tokenization & Sampling
metrique_cle: E2E ms/tok & % temps hors-GPU
statut: termine
parametres: "Vocab 32 000 BPE · Prefill texte brut + 256 Decode · Top-k=40 / Top-p=0.9 + répétition"
meilleur_score: "290 tok/s E2E (3.44 ms/tok)"
gagnant: "Rust natif + BPE Rust + Sampling GPU"
validation_ok: true
tags:
  - exo/lab03-piste-c
  - lab
  - lab03
  - piste-c
  - gpu
  - cpu
  - llm
  - bpe
  - sampling
  - pipeline
  - exercice
---

# 🔗 EX12 — Pipeline Complet *Host ↔ GPU* : Tokenisation `BPE` & *Sampling* GPU

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-03]] | [[02 - Cartographie & Protocole LAB-03|Cartographie & Protocole]]

---

## 🎯 Objectif & Problème mesuré

Les benchmarks GPU isolés omettent tout ce qui encadre le Transformer en production : la **tokenisation `BPE` d'un prompt texte brut**, la **boucle d'orchestration hôte**, la **pénalité de répétition**, le **filtrage `Top-k` / `Top-p` (*Nucleus Sampling*)** sur un vocabulaire de `32 000` tokens, et le décodage incrémental UTF-8. Cet exercice révèle le **coût caché des synchronisations `CPU ↔ GPU`** (`256` copies de `32 000` logits `D2H` vs *sampling* directement sur GPU ne transférant qu'un seul `u32` de `4 octets` !).

## 📐 Spécification technique

- **Entrée** : document texte déterministe de `~4 KiB` (code + prose UTF-8 multi-octets) encodé avec une table de fusions **`BPE` déterministe de `32 000` tokens**.
- **Pipeline complet chronométré de bout en bout** :
  1. Encodage `BPE` CPU (`texte → token_ids`),
  2. Transfert `H2D` + `Prefill` multi-couches,
  3. **`256` étapes `Decode`** comprenant chacune :
     - Forward Transformer + tête `LM_Head` (`d_model → 32 000` logits),
     - Application de la **pénalité de répétition** ($\theta = 1.15$), température ($T = 0.8$), filtrage **`Top-k = 40` + `Top-p = 0.9`**, tirage PRNG déterministe,
     - Décodage incrémental du token en texte UTF-8 (avec gestion des séquences UTF-8 multi-octets coupées entre deux tokens).
- **Deux architectures de *sampling* comparées** :
  - *Naïve* : copie des `32 000` logits `D2H` (`128 KiB`) + tri/sampling sur CPU à chaque token,
  - *GPU-resident* : kernel de pénalité + *Top-k/Top-p* directement sur GPU, seul le `token_id` (`4 octets`) remonte vers le CPU (voire génération asynchrone par rafales).

## 🧪 Cas limites éprouvés

1. **Part exacte du temps passé hors calcul Transformer (`%` CPU / PCIe / sync)** : comparaison Python (`PyTorch` + boucle Python) vs **`Rust` 100 % natif** (zéro frontière FFI Python).
2. **Surcharge `D2H` `32k` logits × `256` tokens** vs *sampling* résident GPU (`4 octets/token`).
3. **Tokenisation `BPE` pure Python vs Rust** (et coût d'initialisation de la table `32k`).
4. **Démarrage à froid complet (`wall_ms`)** : temps total depuis le lancement du processus jusqu'au 256ᵉ token émis.

## ⚙️ Piles comparées & Métriques

- **Piles** : `Python / PyTorch` (BPE Python vs `tokenizers` Rust, sampling CPU vs GPU) · `Python / Triton` · **`Rust` 100 % natif (`CUDA` + BPE Rust + sampling GPU)** · `Rust / wgpu`.
- **Métriques** : `wall_ms` total (cold), `TTFT_e2e_ms` (BPE inclus), `e2e_tok_s`, décomposition `% BPE / % Transformer / % Sampling / % Sync`, `Max RSS`, `vram_peak_mb`.
- **Validation** : suite exacte des `256` token IDs et texte UTF-8 final **bit-à-bit identiques** (avec PRNG déterministe partagé).

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
> [!summary] Campagne mesurée le `2026-12-26 09:47:55` — `NVIDIA GeForce RTX 3070` · `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (Document UTF-8 `~4 KiB` · BPE `32 000` fusions avec coupures multi-octets · Prefill + `256` Decode · `θ=1.15`, `T=0.8`, `Top-k=40`, `Top-p=0.9`)
> - **Validation** : ✅ `256` token IDs + texte UTF-8 final **100 % bit-à-bit identiques** (`sha256:123c517340185166`) · **Gagnant E2E** : **Rust natif + BPE Rust + Sampling GPU**

| Pile | Débit E2E (`tok/s`) | `ms/tok` | `TTFT` E2E (ms) | BPE (ms) | Cold `wall` (ms) | `% BPE / % Tr / % Samp / % Sync` | `% hors-GPU` | D2H / tok | `Max RSS` (Mo) | Checksum |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| **PyTorch + BPE Py + Sampling CPU** | **73.9** | **13.530** | 122.7 | 60.29 | 5949 | 1.8% / 58.7% / 32.2% / 7.3% | **41.3 %** | `125 KiB` | 1352.0 | ✅ |
| **PyTorch + BPE Py + Sampling GPU** | **109.0** | **9.174** | 124.5 | 60.03 | 5076 | 2.6% / 84.2% / 12.7% / 0.5% | **15.8 %** | `4 B` | 1485.9 | ✅ |
| **PyTorch + HF tokenizers (Rust) + GPU** | **111.4** | **8.975** | 62.8 | 1.33 | 4874 | 0.2% / 86.0% / 13.2% / 0.6% | **14.0 %** | `4 B` | 1498.4 | ✅ |
| **Triton + BPE Py + Sampling GPU** | **114.7** | **8.715** | 122.8 | 60.16 | 5887 | 2.8% / 84.3% / 12.2% / 0.6% | **15.7 %** | `4 B` | 1428.6 | ✅ |
| **Rust natif + BPE Rust + Sampling CPU** | **274.5** | **3.643** | 135.5 | 4.04 | 1508 | 0.4% / 96.7% / 0.9% / 2.0% | **3.3 %** | `125 KiB` | 490.2 | ✅ |
| **Rust natif + BPE Rust + Sampling GPU** | **290.3** | **3.445** | 136.0 | 3.99 | 1476 | 0.5% / 96.6% / 0.6% / 2.3% | **3.4 %** | `4 B` | 491.2 | ✅ |
<!-- BENCH_TABLE_END -->
