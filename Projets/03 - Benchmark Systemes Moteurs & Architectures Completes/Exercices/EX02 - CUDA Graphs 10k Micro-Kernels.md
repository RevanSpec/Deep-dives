---
type: exercice-lab03
projet: LAB-03
piste: Piste A
serie: Série 1 — Piste A : Compilation DL & CUDA Graphs
exercice_id: EX02
titre: CUDA Graphs — Capture & Replay de 10 000 Micro-Kernels
sollicite_gpu: GPU (100 %)
regime: Host Launch Overhead (ns/node)
metrique_cle: ns/node & kLaunches/s
statut: a-faire
parametres: "10 000 micro-kernels dépendants (N = 4 096 f32) · Replay CUDA Graph"
meilleur_score: "—"
gagnant: "—"
validation_ok: false
tags:
  - exo/lab03-piste-a
  - lab
  - lab03
  - piste-a
  - gpu
  - cuda-graphs
  - launch-overhead
  - triton
  - cuda
  - exercice
---

# ⚡ EX02 — CUDA Graphs : Capture & Replay de `10 000` Micro-Kernels

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-03]] | [[02 - Cartographie & Protocole LAB-03|Cartographie & Protocole]]

---

## 🎯 Objectif & Problème mesuré

Dans `LAB-02 EX13`, le surcoût de soumission hôte a pénalisé `Triton` (`7,37 µs/launch`, `3,54×` plus lent que `Rust CUDA` à `2,08 µs/launch`). Cet exercice teste la contre-mesure canonique sur GPU NVIDIA — les **CUDA Graphs (`cuGraphLaunch` / `torch.cuda.CUDAGraph`)** — pour mesurer jusqu'à quelle latence par nœud (`< 1 µs` ?) l'orchestration CPU disparaît réellement.

## 📐 Spécification technique

- **Chaîne dépendante stricte de `10 000` micro-opérations** sur un vecteur de `N = 4 096` `f32` (`16 KiB`, résidant intégralement en cache L2 GPU) :
  $$y^{(k+1)}_i = \alpha_k \cdot y^{(k)}_i + \beta_k \cdot x_i + \gamma_k \quad (k = 0 \dots 9\,999)$$
- Deux variantes mesurées :
  1. **Graphe statique pur** (replay complet des `10 000` nœuds en un seul `cuGraphLaunch`),
  2. **Graphe à mise à jour dynamique** (modification d'un tampon de paramètres en VRAM sans re-capturer le graphe).

## 🧪 Cas limites éprouvés

1. **Coût de capture et d'instanciation (`capture_ms` + `instantiate_ms`)** pour un graphe profond de `10 000` nœuds.
2. **Latence plancher matérielle par nœud (`ns/node`)** : comparaison `CUDA Graph` depuis Python (`PyTorch` / `Triton`) vs depuis `Rust CUDA` (`cuGraphExecLaunch`) — Python rattrape-t-il totalement Rust une fois le graphe capturé ?
3. **Coût de `torch.compile(mode="reduce-overhead")`** (qui automatise les *CUDAGraph Trees*).
4. **Dérive mémoire VRAM** lors de captures répétées.

## ⚙️ Piles comparées & Métriques

- **Piles** : `PyTorch eager` · `PyTorch CUDAGraph` · `torch.compile(reduce-overhead)` · `Triton + CUDAGraph` · `Rust CUDA` (direct) · **`Rust CUDA` (`cuGraph`)**.
- **Métriques** : `replay_ms`, `ns/node`, `capture_ms`, `wall_ms`, `vram_peak_mb`, `max_rss_mb`.
- **Validation** : empreinte flottante stricte (`max_rel_err < 1e-4`) sur l'état final $y^{(10\,000)}$ contre la référence séquentielle.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
*(En attente d'implémentation et d'exécution — statut `a-faire`.)*
<!-- BENCH_TABLE_END -->
