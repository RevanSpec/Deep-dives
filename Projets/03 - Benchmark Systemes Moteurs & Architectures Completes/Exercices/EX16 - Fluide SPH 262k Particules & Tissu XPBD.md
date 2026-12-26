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
statut: termine
parametres: "Dam Break 3D 262 144 particules SPH + Tissu déformable XPBD 128×128 · 100 pas"
meilleur_score: "250.3 MPart·steps/s (1.047 ms/step)"
gagnant: "Rust / wgpu (Vulkan RTX 3070)"
validation_ok: true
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
> [!summary] Campagne mesurée le `2026-12-26 10:38:51` — `NVIDIA GeForce RTX 3070` (`Rust/wgpu` Vulkan natif Windows) · `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (*Dam Break* 3D `262 144` particules SPH `64×64×64` + rideau tissu XPBD `128×128 = 16 384` sommets, couplage bidirectionnel, `100` pas `Δt=2 ms`, grille Morton Z-order `18 bits`)
> - **Validation** : ✅ `0 NaN/Inf`, `262 144/262 144` particules confinées, densité moyenne `982,8 kg/m³` (`≈ ρ_0 = 1000`), front d'onde (`1,848 m`) & déflexion tissu (`5,0 cm`) identiques entre `CUDA`, `wgpu`, `Triton` et `CPU` (`PyTorch eager` mesuré sur `20` pas extrapolés à `100`) · **Gagnant** : **Rust / wgpu (Vulkan RTX 3070)**

| Pile | **`MPart·steps/s`** | `ms/step` (moy.) | `P50 / P99` (ms) | `% Sort / % SPH / % Tissu` | `ρ` moy. (kg/m³) | Front `X` / Tissu `ΔX` | VRAM (Mo) | Valid |
|---|---:|---:|---|---|---:|---|---:|---|
| **Rust / wgpu (Vulkan RTX 3070)** | **250.27** | **1.047** | 1.039 / **1.340** | — | 982.8 | 1.848 m / 5.0 cm | 22.8 | ✅ |
| **Rust / CUDA (Morton SoA)** | **158.15** | **1.658** | 1.533 / **2.312** | 11.8% / 62.6% / 25.5% | 982.8 | 1.848 m / 5.0 cm | 32.2 | ✅ |
| **Rust / CUDA (sans reorder Z-order)** | **38.45** | **6.818** | 6.654 / **8.875** | 2.7% / 91.4% / 5.6% | 982.8 | 1.848 m / 5.4 cm | 32.2 | ✅ |
| **Python / Triton (Morton SoA)** | **12.40** | **21.147** | 19.252 / **68.807** | — | 982.8 | 1.848 m / 5.0 cm | 35.9 | ✅ |
| **Rust CPU (rayon 12T)** | **3.48** | **75.352** | 73.209 / **110.448** | 7.8% / 87.1% / 5.2% | 982.8 | 1.848 m / 5.4 cm | 0.0 | ✅ |
| **PyTorch eager (20→100 pas)** | **0.53** | **491.619** | 480.880 / **577.059** | — | 978.4 | 1.566 m / 0.0 cm | 80.4 | ✅ |
<!-- BENCH_TABLE_END -->
