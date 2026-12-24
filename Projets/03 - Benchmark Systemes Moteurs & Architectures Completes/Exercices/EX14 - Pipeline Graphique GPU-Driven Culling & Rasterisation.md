---
type: exercice-lab03
projet: LAB-03
piste: Piste D
serie: Série 4 — Piste D : Rendu 3D & Simulation Physique
exercice_id: EX14
titre: Pipeline Graphique GPU-Driven — Frustum Culling, LOD & Rasterisation 100k Instances
sollicite_gpu: Hybride GPU + CPU (Vulkan Render/Compute)
regime: GPU-Driven Rendering & Frame Pacing (P99)
metrique_cle: FPS & frame P99 (ms)
statut: a-faire
parametres: "100 000 instances (2M triangles) · Frustum Culling + DrawIndirect · 1920×1080 headless · 120 frames"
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
  - gpu-driven
  - rasterisation
  - wgpu
  - vulkan
  - exercice
---

# 🎬 EX14 — Pipeline Graphique *GPU-Driven* (`Culling` · `LOD` · Rasterisation `100k` Instances)

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-03]] | [[02 - Cartographie & Protocole LAB-03|Cartographie & Protocole]]

---

## 🎯 Objectif & Problème mesuré

Dans un moteur 3D moderne (Unreal Nanite, Bevy, moteurs AAA Vulkan/DX12), soumettre `100 000` objets un par un depuis le CPU crée un goulot d'étranglement catastrophique (*draw call bottleneck*). La réponse industrielle est le rendu ***GPU-Driven*** : un *compute shader* met à jour la scène, élimine les objets hors-champ (*Frustum Culling*), sélectionne le niveau de détail (*LOD*), compacte les instances visibles par *Prefix-Sum* et génère directement le tampon **`DrawIndexedIndirect`** — **sans aucun *readback* vers le CPU**. Cet exercice mesure cet avantage architectural en comparant le vrai pipeline Vulkan de **`Rust / wgpu`** aux approches compute (`Rust CUDA`, `Python`) et CPU.

## 📐 Spécification technique

- **Scène massive animée sur `120` frames consécutives** (trajectoire de caméra orbitale déterministe) :
  - **`100 000` instances 3D** (grille/ville procédurale + objets mobiles, totalisant `~2 millions` de triangles avant culling), `3` niveaux de *LOD* selon la distance caméra.
- **Pipeline par frame (`1920 × 1080` hors-écran / *headless*, `G-Buffer` Albedo + Normales + Depth `f32`)** :
  1. **Passe 1 (Compute — Animation & Culling)** : mise à jour des matrices modèle + test sphère/AABB contre les `6` plans du frustum + sélection du *LOD* (`0, 1, 2`).
  2. **Passe 2 (Compute — Compactage de flux)** : *Prefix-Sum* des instances visibles + écriture de la table d'indices compactée et du descripteur `DrawIndirect` directement en VRAM.
  3. **Passe 3 (Rasterisation)** :
     - En **`Rust / wgpu`** : vraie passe matérielle Vulkan **`render_pass.draw_indexed_indirect()`** exploitant les unités ROP/Rasterizer fixes du GPU (`RTX A1000` et `Intel UHD`) !
     - En **`Rust / CUDA`** et **`Python`** : rasteriseur *tile-based* logiciel en *compute* (ou comparaison avec `wgpu-py` côté Python pour isoler le surcoût d'orchestration hôte !).

## 🧪 Cas limites éprouvés

1. **Boucle CPU de *draw calls* naïfs vs *GPU-Driven* `0 readback`** : quantification exacte des *CPU-GPU sync bubbles*.
2. **Stabilité de cadence (*Frame Pacing*) sur `120` frames** : `P50 / P99 / P99.9 / Max` (`ms/frame`) — détection du moindre *stutter* (GC Python, réallocation de tampons, soumission lente).
3. **Stress *overdraw* & petits triangles** : caméra regardant l'horizon dense (`~40 000` instances visibles simultanément) vs vue dégagée (`~5 000` instances).
4. **Exécution *headless* portable** sur `NVIDIA RTX A1000` **et** `Intel UHD` via `Rust / wgpu`.

## ⚙️ Piles comparées & Métriques

- **Piles** : **`Rust / wgpu`** (*GPU-Driven* Vulkan Compute + Render, `RTX A1000` + `Intel UHD`) · `Python / wgpu-py` (même pipeline Vulkan piloté depuis Python) · `Rust / CUDA` (culling + rasteriseur compute tuilé) · `Rust CPU` (culling + rasteriseur tuilé multi-thread).
- **Métriques** : temps moyen `ms/frame`, **`FPS`**, `frame P99 / P99.9 (ms)`, temps CPU par frame (`µs`), instances visibles/frame, `vram_peak_mb`, `Max RSS`.
- **Validation** : nombre exact d'instances visibles par *LOD* à chaque frame (**bit-exact**) + empreinte du Z-buffer et du G-Buffer sur frames clés (`frame 0, 60, 119`).

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
*(En attente d'implémentation et d'exécution — statut `a-faire`.)*
<!-- BENCH_TABLE_END -->
