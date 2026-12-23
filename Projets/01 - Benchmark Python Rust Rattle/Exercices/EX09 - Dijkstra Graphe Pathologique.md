---
type: exercice-benchmark
projet: LAB-01
serie: Série 2 — Complexes & Cas limites
exercice_id: EX09
titre: Dijkstra sur Graphe Pathologique
categorie: Graphes & Tas Binaire
statut: complet
parametres: "20 000 sommets × 14 sources"
python_ms: 1470.672
rust_ms: 58.887
rattle_ms: 57.646
python_min_ms: 1365.428
rust_min_ms: 56.95
rattle_min_ms: 56.382
speedup_rust_vs_python: 24.97
speedup_rattle_vs_python: 25.51
speedup_rattle_vs_rust: 1.02
gagnant: Rattle
checksum: "253502:196530:51a3f4498d3a3892"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-23
tags:
  - exo/s2-complexes
  - lab
  - benchmark
  - exercice
  - serie2
  - graphes
  - cas-limites
python_rss_mb: 24.92
rust_rss_mb: 5.88
rattle_rss_mb: 3.9
---

# 🕸️ EX09 — Dijkstra sur Graphe Pathologique & Cas Limites

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[00 - Dashboard Lab|Dashboard Lab]]

---

## 🎯 Description & Cas limites testés

- **Calcul complexe** : Plus courts chemins de **Dijkstra** avec le même **tas binaire min-heap 2-aire** implémenté à l'identique dans les 3 langages sur un graphe orienté de `20 000` sommets (~130 000 arcs), relancé depuis **14 sommets sources** (dont un à l'intérieur d'une composante isolée).
- **Cas limites topologiques & numériques intégrés** :
  1. **Cycles de poids zéro (`w = 0`) & boucles réflexives (`u → u` à poids `0` et `7`)** : fait boucler à l'infini toute relaxation écrite avec `<=` au lieu de `<` strict.
  2. **Multi-arcs parallèles décroissants (`500, 250, 80, 15, 2`)** : génère volontairement des vagues d'entrées obsolètes (*stale entries*) dans le tas binaire.
  3. **Ponts proches de `u64::MAX` (`INF - 1000`)** : exige une addition saturante (`saturating_add` vers `INF = u64::MAX`) pour empêcher un débordement entier 64 bits de créer un raccourci fantôme de poids quasi-nul !
  4. **Îlots déconnectés (`19 500 .. 20 000`)** : vérifie à la fois les sommets inatteignables (`dist == INF`) et un départ *depuis* un cycle isolé de 2 sommets.
- **Checksum déterministe** : `<total_reachable>:<total_stale_popped>:<fnv1a_distances_hex>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **1 470.7** | 1 365.4 | 1 520.3 | 71.42 | 24.92 | 1.0× (réf.) |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **58.89** | 56.95 | 61.55 | 1.924 | 5.88 | **25.0×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **57.65** | 56.38 | 63.34 | 2.734 | 3.90 | **25.5×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `253502:196530:51a3f4498d3a3892`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-23)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python vs Rust (`-O3`)** : Rust exécute **Dijkstra sur Graphe Pathologique** en **58.89 ms** contre **1 470.7 ms** pour Python — soit un facteur d'accélération de **25.0×** en temps de calcul pur.
- **Python vs Rattle (`-O3`)** : Rattle termine en **57.65 ms**, soit **25.5×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.02×** (57.65 ms vs 58.89 ms).
- **Explication technique** : Les multi-arcs décroissants, cycles de poids 0 et sauts aléatoires sur 20 000 sommets provoquent des défauts de cache L2/L3 et un brassage intense du tas binaire min-heap, tout en validant la saturation à `u64::MAX`.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex09_dijkstra_pathological.py`
- **Rust** : `Scripts/rust/src/bin/ex09_dijkstra_pathological.rs`
- **Rattle** : `Scripts/rattle/ex09_dijkstra_pathological/src/main.rt` (`BUILD.bazel`)
