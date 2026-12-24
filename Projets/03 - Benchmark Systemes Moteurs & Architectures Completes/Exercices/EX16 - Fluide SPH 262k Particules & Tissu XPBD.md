---
type: exercice-lab03
projet: LAB-03
piste: Piste D
serie: Série 4 — Piste D : Rendu 3D & Simulation Physique
exercice_id: EX16
titre: Simulation Physique Continue — Fluide SPH (262 144 Particules) & Tissu XPBD
sollicite_gpu: GPU Intensif + Dual-GPU (RTX A1000 + Intel UHD)
regime: Particle Hashing, Radix Sort & 27-Cell Neighbor Search
metrique_cle: MParticules·steps/s & ms/step
statut: a-faire
parametres: "Dam Break 3D 262 144 particules SPH + Tissu déformable XPBD 128×128 · 100 pas"
meilleur_score: "—"
gagnant: "—"
validation_ok: false
tags:
  - exo/lab03-piste-d
  - lab
  - lab03
  - piste-d
  - gpu
  - physique
  - sph
  - fluide
  - tissu
  - xpbd
  - multi-gpu
  - exercice
---

# 🌊 EX16 — Fluide `SPH` (`262 144` Particules) & Couplage Tissu Déformable `XPBD`

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-03]] | [[02 - Cartographie & Protocole LAB-03|Cartographie & Protocole]]

---

## 🎯 Objectif & Problème mesuré

Prolongement direct du N-Corps `EX05` de `LAB-02` vers la **physique continue temps réel** : une simulation fluide **`SPH` (*Smoothed Particle Hydrodynamics*) 3D à `262 144` particules** couplée à un **tissu déformable `XPBD` (`128 × 128 = 16 384` sommets)** qui intercepte la vague. Contrairement au N-Corps dense $O(N^2)$ de `LAB-02`, les interactions ici sont **locales à rayon fini $h$**, ce qui impose à **chaque pas de temps** une reconstruction dynamique complète de la structure de voisinage (**hachage spatial 3D → Radix Sort GPU → réordonnancement mémoire pour la cohérence cache → parcours des `27` cellules voisines**).

## 📐 Spécification technique

- **Scénario déterministe (« *Dam Break* 3D sur rideau de tissu »)** :
  - Colonne d'eau 3D de **`262 144` (`64 × 64 × 64`) particules `SPH`** relâchée dans un bassin rectangulaire,
  - Un **tissu `XPBD` suspendu (`128 × 128` sommets, `~65 000` contraintes de distance + cisaillement + flexion)** placé sur la trajectoire de la vague, subissant la poussée hydrodynamique et freinant localement le fluide (couplage bidirectionnel).
- **Pipeline par pas de temps (`100` pas, $\Delta t = 2 \times 10^{-3}\text{ s}$ respectant la condition CFL)** :
  1. **Hachage spatial 3D** (`cell_id` de taille $h$, clé Morton Z-order pour localité 3D) + **Radix Sort GPU** des `262 144` particules + table `cell_start / cell_end`,
  2. **Réordonnancement SoA** des tableaux `pos / vel` selon l'ordre trié (critique pour la coalescence L1/L2 !),
  3. **Passe Densité & Pression** : noyau *Poly6* sur les `27` cellules voisines + équation d'état de Tait ($p_i = k\left[(\rho_i/\rho_0)^7 - 1\right]$),
  4. **Passe Forces** : gradient de pression *Spiky* + viscosité *Laplacian* + tension de surface + **couplage fluide ↔ sommets du tissu**,
  5. **Solveur `XPBD` Tissu (`4` itérations)** : résolution par *graph coloring* (damier rouge/noir) sans race condition + intégration symplectique.

## 🧪 Cas limites éprouvés

1. **Coût du réordonnancement dynamique (`Hash + Radix Sort + Scatter`)** : quelle fraction du pas de temps est consacrée à maintenir la localité spatiale vs le calcul physique pur ?
2. **Effondrement du *cache hit rate* sans réordonnancement Z-order** (sonde comparative activable).
3. **Explosion numérique / instabilité CFL** : zéro `NaN`/`Inf` toléré sur les `262 144` particules + `16 384` sommets après impact violent contre le tissu et les parois.
4. **Portabilité Dual-GPU (`Rust / wgpu`)** : exécution du simulateur complet `SPH + Tissu` sur **`NVIDIA RTX A1000`** et sur l'iGPU **`Intel UHD`** (débit `MParticules·steps/s` et tenue du budget `60 FPS`).

## ⚙️ Piles comparées & Métriques

- **Piles** : `Rust CPU` (baseline multi-thread) · `Rust / CUDA` · **`Rust / wgpu`** (`RTX A1000` + `Intel UHD`) · `Python / Triton` · `Python / PyTorch` *(+ option `Taichi`/`NVIDIA Warp`)*.
- **Métriques** : `ms/step` (`P50 / P99`), **`MParticules·steps/s`**, ventilation `% Sort+Reorder / % SPH Density+Force / % Tissu XPBD`, `vram_peak_mb`, `Max RSS`, `W` et efficacité énergétique.
- **Validation** : conservation stricte de la masse (`262 144` particules confinées, `0 NaN`), densité moyenne proche de $\rho_0$, position du front d'onde et déformation maximale du tissu conformes entre toutes les piles.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
*(En attente d'implémentation et d'exécution — statut `a-faire`.)*
<!-- BENCH_TABLE_END -->
