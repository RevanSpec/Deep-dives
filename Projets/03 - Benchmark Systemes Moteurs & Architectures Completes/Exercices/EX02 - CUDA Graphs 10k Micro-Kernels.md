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
statut: termine
parametres: "10 000 micro-kernels dépendants (N = 4 096 f32) · Replay CUDA Graph"
meilleur_score: "985 ns/node (9.85 ms)"
gagnant: "Rust / CUDA (cuGraph)"
validation_ok: true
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
> [!summary] Campagne mesurée le `2026-12-25 23:26:19` — `NVIDIA GeForce RTX 3070` (`WSL2` / driver `621.47`)
> - **Validation** : ✅ 100 % conforme (replay statique + mise à jour dynamique VRAM sans re-capture) · **Gagnant** : **Rust / CUDA (cuGraph)**

| Pile | `replay_ms` (`10k` ops) | `ns / node` | `kLaunches/s` | Gain vs Eager | `capture_ms` | `cold_compile_s` | VRAM (Mo) | `Max RSS` (Mo) | Err. rel. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **PyTorch eager** | **758.684** | **75 868.4** | 13.2 | 1.00× | 0.0 | 0.00 s | 0.19 | 899.0 | `1.2e-05` |
| **PyTorch CUDAGraph** | **48.551** | **4 855.1** | 206.0 | 15.63× | 515.9 | 0.00 s | 0.19 | 1301.4 | `1.2e-05` |
| **torch.compile (reduce-overhead)** | **2723.610** | **272 361.0** | 3.7 | 0.28× | 0.0 | 3.06 s | 0.19 | 1027.3 | `0.0e+00` |
| **Triton (direct)** | **330.145** | **33 014.5** | 30.3 | 2.30× | 0.0 | 1.09 s | 0.18 | 849.3 | `0.0e+00` |
| **Triton + CUDAGraph** | **10.773** | **1 077.3** | 928.3 | 70.43× | 242.6 | 2.01 s | 0.18 | 927.4 | `0.0e+00` |
| **Rust / CUDA (direct)** | **205.320** | **20 532.0** | 48.7 | 3.70× | 0.0 | 0.03 s | 0.18 | 175.8 | `0.0e+00` |
| **Rust / CUDA (cuGraph)** | **9.846** | **984.6** | 1015.6 | 77.05× | 75.8 | 0.03 s | 0.18 | 257.5 | `0.0e+00` |
<!-- BENCH_TABLE_END -->
