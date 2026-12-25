---
type: exercice-benchmark
projet: LAB-01
exercice_id: EX05
titre: Fréquence de Mots & HashMap
categorie: Texte & Structures
statut: complet
parametres: "300 000 mots (vocabulaire 2 048)"
python_ms: 211.065
rust_ms: 16.519
rattle_ms: 10.948
python_min_ms: 205.681
rust_min_ms: 16.319
rattle_min_ms: 10.831
speedup_rust_vs_python: 12.78
speedup_rattle_vs_python: 19.28
speedup_rattle_vs_rust: 1.51
gagnant: Rattle
checksum: "2039:300000:a735d117bf69816b"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-25
tags:
  - exo/s1-fondamentaux
  - lab
  - benchmark
  - exercice
  - texte
  - hashmap
serie: Série 1 — Fondamentaux
python_rss_mb: 19.61
rust_rss_mb: 4.75
rattle_rss_mb: 2.8
python_plus_ms: 12.519
python_plus_min_ms: 12.391
python_plus_rss_mb: 166.69
speedup_pyplus_vs_python: 16.86
speedup_rust_vs_pyplus: 0.76
speedup_rattle_vs_pyplus: 1.14
---

# 📝 EX05 — Fréquence de Mots & HashMap

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[00 - Dashboard Lab|Dashboard Lab]]

---

## 🎯 Description & Protocole

- **Objectif** : Analyser un corpus texte synthétique déterministe de `300 000` mots (généré en mémoire avant le chronomètre à partir d'un vocabulaire de 2 048 mots avec ponctuation et casse mélangée), normaliser chaque token, compter les occurrences dans une table de hachage et trier le classement des mots.
- **Algorithme identique** :
  1. Génération du texte en amont (hors chronomètre) via Xorshift64* (graine `0x123456789ABCDEF0`), avec distribution non uniforme (Zipf-like simplifiée via carré d'indice).
  2. Zone chronométrée : découpage en tokens ASCII alphabétiques, passage en minuscules, comptage dans `dict` (Python) / `HashMap<String, usize>` (Rust & Rattle — basé sur `hashbrown`), puis tri décroissant par `(count DESC, word ASC)`.
  3. Empreinte FNV-1a 64 bits sur les 10 mots les plus fréquents + leurs compteurs + nombre de mots distincts.
- **Ce qui est stressé** : Allocations dynamiques de chaînes (`String`), allocateur mémoire (Python pymalloc vs système/jemalloc Rust vs Mimalloc vérifié de Rattle), performances des tables de hachage (`dict` en C dans CPython vs `hashbrown` en Rust/Rattle).
- **Checksum déterministe** : `<distinct_words>:<total_tokens>:<top10_fnv1a_hex>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **211.1** | 205.7 | 212.1 | 2.778 | 19.61 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **12.52** | 12.39 | 13.39 | 0.413 | 166.69 | **16.9×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **16.52** | 16.32 | 17.30 | 0.390 | 4.75 | **12.8×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **10.95** | 10.83 | 11.20 | 0.135 | 2.80 | **19.3×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `2039:300000:a735d117bf69816b`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **Fréquence de Mots & HashMap** en **12.52 ms** contre **211.1 ms** pour Python pur — soit un gain de **16.9×**.
- **Python vs Rust (`-O3`)** : Rust exécute **Fréquence de Mots & HashMap** en **16.52 ms** contre **211.1 ms** pour Python — soit un facteur d'accélération de **12.8×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Python+ devance Rust de **1.32×** (12.52 ms vs 16.52 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **10.95 ms**, soit **19.3×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.51×** (10.95 ms vs 16.52 ms).
- **Explication technique** : L'écart est typiquement plus modéré que sur le calcul numérique pur, car `dict` et `str` en CPython sont déjà optimisés en C — mais la boucle caractère par caractère et les allocations de tokens gardent un avantage très net au code natif compilé.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex05_wordfreq.py`
- **Rust** : `Scripts/rust/src/bin/ex05_wordfreq.rs`
- **Rattle** : `Scripts/rattle/ex05_wordfreq/src/main.rt` (`BUILD.bazel`)
