---
type: exercice-lab03
projet: LAB-03
piste: Piste D
serie: Série 4 — Piste D : Rendu 3D & Simulation Physique
exercice_id: EX15
titre: Moteur Physique Corps Rigides — Broadphase Spatiale, Collisions & Solveur XPBD
sollicite_gpu: Hybride CPU + GPU
regime: Irregular Contacts, Spatial Hash & Real-Time 60 FPS
metrique_cle: ms/step (budget < 16.67 ms) & stabilité
statut: a-faire
parametres: "16 384 corps rigides · 240 pas (Δt=1/60s, 4 sous-pas) · Broadphase + Narrowphase + XPBD friction"
meilleur_score: "—"
gagnant: "—"
validation_ok: false
tags:
  - exo/lab03-piste-d
  - lab
  - lab03
  - piste-d
  - gpu
  - cpu
  - physique
  - corps-rigides
  - xpbd
  - collisions
  - exercice
---

# 🧱 EX15 — Moteur Physique Corps Rigides : *Broadphase*, Collisions & Solveur `XPBD`

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-03]] | [[02 - Cartographie & Protocole LAB-03|Cartographie & Protocole]]

---

## 🎯 Objectif & Problème mesuré

Un moteur de corps rigides (PhysX, Jolt, Rapier, MuJoCo/MJX) est un cas d'école redoutable pour comparer **CPU multi-thread (`Rust ECS`)** et **GPU (`CUDA` / `wgpu` / `Triton` / `PyTorch`)** : il combine une **phase massivement parallèle** (intégration, grille spatiale) avec une **phase très irrégulière et couplée** (détection de paires de contacts variables + résolution itérative de contraintes d'empilement avec friction). L'objectif est de mesurer qui tient le **budget temps réel strict de `60 FPS` (`< 16,67 ms/pas`, `P99`)** sur **`16 384` corps rigides** sans sacrifier la stabilité physique.

## 📐 Spécification technique

- **Scénario déterministe (« Entonnoir & Avalanche »)** : **`16 384` corps rigides** (sphères et capsules/boîtes orientées de rayons hétérogènes `1:3`, ratios de masse `1:10`) lâchés dans une enceinte avec obstacles inclinés, s'empilant au fond sous gravité $g = -9.81\text{ m/s}^2$.
- **Boucle de simulation (`240` pas = `4 secondes` simulées à $\Delta t = 1/60\text{ s}$, découpés en `4` sous-pas de $\Delta t / 4$)** :
  1. **Prédiction** (intégration symplectique positions & quaternions d'orientation),
  2. ***Broadphase* spatiale** : hachage sur grille uniforme 3D + tri/comptage par cellule (reconstruit à chaque pas),
  3. ***Narrowphase*** : génération dynamique des manifolds de contact (normale, profondeur de pénétration, point d'application),
  4. **Solveur `XPBD` (*Extended Position Based Dynamics*)** : résolution des contraintes de non-pénétration + **friction statique & dynamique de Coulomb** ($\mu_s = 0.6, \mu_d = 0.4$) + restitution, en mode *Jacobi amorti* (100 % parallèle GPU) ou *Gauss-Seidel coloré*,
  5. **Mise à jour des vitesses linéaires et angulaires**.

## 🧪 Cas limites éprouvés

1. ***Hotspot* de contacts denses** : lorsque les `16 384` corps s'accumulent dans le goulot de l'entonnoir, certaines cellules atteignent des dizaines de contacts simultanés (stress atomiques + déséquilibre de charge).
2. **Stabilité des empilements & ratio de masses `10:1`** : vérifier que le solveur parallèle GPU ne « s'effondre » pas ni n'explose en énergie (`NaN`/`Inf` strictement interdits, pénétration moyenne bornée).
3. **Seuil de rentabilité CPU vs GPU** : sur un moteur à nombreux petits kernels par sous-pas (`4` sous-pas × `5` phases = `20` kernels/pas = `4 800` lancements), `Rust CPU` (cache L1/L2, zéro launch overhead) rivalise-t-il avec `Triton`/`PyTorch` ?
4. **Budget temps réel `P99 < 16,67 ms`** sur les `240` pas.

## ⚙️ Piles comparées & Métriques

- **Piles** : `Rust CPU` (layout SoA/ECS + `rayon`) · `Rust / CUDA` · `Rust / wgpu` (`RTX A1000` + `Intel UHD`) · `Python / Triton` · `Python / PyTorch` *(+ option `Python+ Numba` CPU / `NVIDIA Warp`)*.
- **Métriques** : `ms/step` (`P50 / P99 / Max`), temps décomposé (`Broadphase` / `Narrowphase` / `Solver`), nombre de contacts actifs/step, pénétration maximale (`mm`), énergie totale finale, `vram_peak_mb`, `Max RSS`.
- **Validation** : zéro `NaN`/`Inf`, conservation des limites de l'enceinte (`100 %` corps contenus), pénétration moyenne `< 2 %` du rayon, et cohérence du centre de masse & de la hauteur d'empilement entre toutes les piles.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
*(En attente d'implémentation et d'exécution — statut `a-faire`.)*
<!-- BENCH_TABLE_END -->
