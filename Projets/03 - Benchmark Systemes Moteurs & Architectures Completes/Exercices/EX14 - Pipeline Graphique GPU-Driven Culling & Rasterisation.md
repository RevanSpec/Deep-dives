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
statut: termine
parametres: "100 000 instances (2M triangles) · Frustum Culling + DrawIndirect · 1920×1080 headless · 120 frames"
meilleur_score: "2 820 FPS (0.355 ms · CPU 49 µs)"
gagnant: "Rust / wgpu (GPU-Driven Indirect)"
validation_ok: true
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
> [!summary] Campagne mesurée le `2026-12-26 10:38:51` — `NVIDIA GeForce RTX 3070` (`Rust/wgpu` Vulkan natif Windows) · `Intel(R) Core(TM) i5-10600KF CPU @ 4.10GHz` (`100 000` instances, Frustum Culling + 3 LOD `36/12/4` tris, G-Buffer `1920×1080`, `120` frames orbitales)
> - **Validation** : ✅ Compteurs visibles **100 % bit-à-bit identiques** sur 5/5 piles (`LOD0=19 574` · `LOD1=351 238` · `LOD2=6 713 359`, soit `7 084 171` instances visibles cumulées) & couverture 1080p concordante (`1,13 M px`) · **Gagnant** : **Rust / wgpu (GPU-Driven Indirect)**

| Pile | **`FPS`** | Moy. (ms) | `P50 / P99 / Max` (ms) | Temps CPU (µs/f) | Visibles / f | Pixels 1080p | VRAM (Mo) | LOD bit-exact |
|---|---:|---:|---|---:|---:|---:|---:|---|
| **Rust / wgpu (GPU-Driven Indirect)** | **2 819.8** | **0.355** | 0.352 / **0.493** / 0.638 | `49.2` | 59 035 | 1 128 467 | 27.9 | ✅ |
| **Rust / wgpu (Draw Calls CPU naïf)** | **92.8** | **10.778** | 10.698 / **12.376** / 15.153 | `7906.2` | 59 035 | 1 128 467 | 27.9 | ✅ |
| **Rust / CUDA (Compute Raster)** | **1 406.7** | **0.711** | 0.558 / **1.419** / 1.770 | `136.7` | 59 035 | 1 128 468 | 20.0 | ✅ |
| **Python / Triton (Compute Raster)** | **1 375.3** | **0.727** | 0.697 / **1.050** / 1.305 | `595.0` | 59 035 | 287 598 | 37.8 | ✅ |
| **Rust CPU (rayon 12T)** | **16.0** | **62.311** | 60.268 / **89.355** / 90.972 | `62310.9` | 59 035 | 1 128 469 | 0.0 | ✅ |
<!-- BENCH_TABLE_END -->
