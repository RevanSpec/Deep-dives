---
type: exercice-benchmark
projet: LAB-01
serie: Série 2 — Complexes & Cas limites
exercice_id: EX09
titre: Dijkstra sur Graphe Pathologique
categorie: Graphes & Tas Binaire
statut: complet
parametres: "20 000 sommets × 14 sources"
python_ms: 1341.938
rust_ms: 66.388
rattle_ms: 59.303
python_min_ms: 1309.323
rust_min_ms: 62.427
rattle_min_ms: 58.153
speedup_rust_vs_python: 20.21
speedup_rattle_vs_python: 22.63
speedup_rattle_vs_rust: 1.12
gagnant: Rattle
checksum: "253502:196530:51a3f4498d3a3892"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-25
tags:
  - exo/s2-complexes
  - lab
  - benchmark
  - exercice
  - serie2
  - graphes
  - cas-limites
python_rss_mb: 24.81
rust_rss_mb: 5.92
rattle_rss_mb: 3.9
python_plus_ms: 81.492
python_plus_min_ms: 79.623
python_plus_rss_mb: 157.8
speedup_pyplus_vs_python: 16.47
speedup_rust_vs_pyplus: 1.23
speedup_rattle_vs_pyplus: 1.37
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
| **Python (`3.14.4`)** | ✅ Mesuré | **1 341.9** | 1 309.3 | 1 368.5 | 25.05 | 24.81 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **81.49** | 79.62 | 92.46 | 5.355 | 157.80 | **16.5×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **66.39** | 62.43 | 73.32 | 3.925 | 5.92 | **20.2×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **59.30** | 58.15 | 61.09 | 1.106 | 3.90 | **22.6×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `253502:196530:51a3f4498d3a3892`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **Dijkstra sur Graphe Pathologique** en **81.49 ms** contre **1 341.9 ms** pour Python pur — soit un gain de **16.5×**.
- **Python vs Rust (`-O3`)** : Rust exécute **Dijkstra sur Graphe Pathologique** en **66.39 ms** contre **1 341.9 ms** pour Python — soit un facteur d'accélération de **20.2×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Rust devance Python+ de **1.23×** (66.39 ms vs 81.49 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **59.30 ms**, soit **22.6×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.12×** (59.30 ms vs 66.39 ms).
- **Explication technique** : Les multi-arcs décroissants, cycles de poids 0 et sauts aléatoires sur 20 000 sommets provoquent des défauts de cache L2/L3 et un brassage intense du tas binaire min-heap, tout en validant la saturation à `u64::MAX`.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex09_dijkstra_pathological.py`
- **Rust** : `Scripts/rust/src/bin/ex09_dijkstra_pathological.rs`
- **Rattle** : `Scripts/rattle/ex09_dijkstra_pathological/src/main.rt` (`BUILD.bazel`)
