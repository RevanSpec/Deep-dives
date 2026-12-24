---
type: exercice-lab03
projet: LAB-03
piste: Piste D
serie: Série 4 — Piste D : Rendu 3D & Simulation Physique
exercice_id: EX13
titre: Moteur de Rendu 3D — Path Tracing Monte Carlo & LBVH sur GPU
sollicite_gpu: Hybride GPU + CPU (RTX A1000 + Intel UHD)
regime: Extreme Warp Divergence & BVH Traversal
metrique_cle: MRays/s & build_bvh_ms
statut: a-faire
parametres: "Scène 100 000 triangles · LBVH GPU · Rendu 1280×720 (4 rebonds, 16 spp, HDR)"
meilleur_score: "—"
gagnant: "—"
validation_ok: false
tags:
  - exo/lab03-piste-d
  - lab
  - lab03
  - piste-d
  - gpu
  - rendu-3d
  - path-tracing
  - bvh
  - wgpu
  - multi-gpu
  - exercice
---

# 🔦 EX13 — Moteur de Rendu 3D : *Path Tracing* Monte Carlo & `LBVH` sur GPU

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-03]] | [[02 - Cartographie & Protocole LAB-03|Cartographie & Protocole]]

---

## 🎯 Objectif & Problème mesuré

Le *Path Tracing* physiquement réaliste est l'un des workloads les plus impitoyables pour un GPU : contrairement aux calculs denses de Deep Learning, les **rayons secondaires (réflexions, réfractions, diffusion globale)** partent dans toutes les directions et provoquent une **divergence de warps extrême**, des **accès mémoire totalement incohérents dans l'arbre `BVH`** et une pression maximale sur les registres (*stack spilling*). Cet exercice évalue un moteur de rendu 3D complet (**construction `LBVH` + lancer de rayons Monte Carlo**) sur GPU discret, iGPU intégré et CPU.

## 📐 Spécification technique

- **Scène procédurale déterministe (`100 000` triangles)** : Cornell Box complexe enrichie de maillages procéduraux (tores, surfaces subdivisées, colonnades) combinant **3 matériaux PBR** (diffus Lambertien, métallique GGX rugueux, diélectrique verre $n = 1.5$ avec Fresnel) et `2` sources lumineuses surfaciques.
- **Pipeline en 2 étapes chronométrées séparément** :
  1. **Construction `LBVH` (Karras 2012)** : calcul des codes de Morton 30 bits → Radix Sort → construction parallèle de l'arbre binaire → calcul bottom-up des boîtes englobantes `AABB`.
  2. **Rendu *Path Tracing* `1280 × 720` (`921 600` pixels)** : `16` échantillons par pixel (`spp`), jusqu'à `4` rebonds avec *Next Event Estimation* (éclairage direct), *Russian Roulette* et accumulation en tampon `HDR` linéaire (`f32`).
- **Variante architecturale** : comparer *Megakernel* (un gros shader par pixel) vs *Wavefront Path Tracing* (files de rayons triés par matériau/état pour réduire la divergence).

## 🧪 Cas limites éprouvés

1. **Divergence de warps & incohérence cache L1/L2** sur les rebonds 2 à 4 (rayons piégés dans le verre / réflexions multiples).
2. **Profondeur de pile `BVH` (`stack[32]`)** : pression registres vs *local memory spilling* sur `sm_86` et `WGSL`.
3. **Construction dynamique `LBVH` par frame** : temps de reconstruction complet pour une scène animée (`build_bvh_ms`).
4. **Portabilité Dual-GPU (`Rust / wgpu`)** : exécution exacte du même moteur de rendu sur **`NVIDIA RTX A1000`** et **`Intel UHD`** (et comparaison face à `Rust CUDA`, `Triton` et `Rust CPU`).

## ⚙️ Piles comparées & Métriques

- **Piles** : `Rust CPU` (multi-thread `rayon` + BVH) · **`Rust / wgpu`** (`WGSL` Compute, `RTX A1000` + `Intel UHD`) · `Rust / CUDA` (`NVRTC`) · `Python / Triton` · `Python / PyTorch` *(+ option `Taichi`/`Warp`)*.
- **Métriques** : `build_bvh_ms`, `render_ms`, **`MRays/s`** (millions de rayons tracés par seconde), `FPS` équivalent à `1 spp`, `vram_peak_mb`, `W` et `MRays/Joule`.
- **Validation** : topologie `AABB` racine exacte + **`PSNR > 45 dB`** / `MAE < 1e-3` sur l'image `HDR` rendue (PRNG déterministe par `(x, y, spp, bounce)`) face à la référence `Rust CPU`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
*(En attente d'implémentation et d'exécution — statut `a-faire`.)*
<!-- BENCH_TABLE_END -->
