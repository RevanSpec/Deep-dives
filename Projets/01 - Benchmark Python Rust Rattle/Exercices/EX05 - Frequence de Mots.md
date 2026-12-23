---
type: exercice-benchmark
projet: LAB-01
exercice_id: EX05
titre: Fréquence de Mots & HashMap
categorie: Texte & Structures
statut: complet
parametres: "300 000 mots (vocabulaire 2 048)"
python_ms: 212.296
rust_ms: 16.335
rattle_ms: 10.771
python_min_ms: 205.803
rust_min_ms: 16.139
rattle_min_ms: 10.752
speedup_rust_vs_python: 13.0
speedup_rattle_vs_python: 19.71
speedup_rattle_vs_rust: 1.52
gagnant: Rattle
checksum: "2039:300000:a735d117bf69816b"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-23
tags:
  - exo/s1-fondamentaux
  - lab
  - benchmark
  - exercice
  - texte
  - hashmap
serie: Série 1 — Fondamentaux
python_rss_mb: 19.52
rust_rss_mb: 4.67
rattle_rss_mb: 2.8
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
| **Python (`3.14.4`)** | ✅ Mesuré | **212.3** | 205.8 | 222.1 | 6.206 | 19.52 | 1.0× (réf.) |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **16.34** | 16.14 | 16.77 | 0.249 | 4.67 | **13.0×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **10.77** | 10.75 | 10.97 | 0.094 | 2.80 | **19.7×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `2039:300000:a735d117bf69816b`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-23)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python vs Rust (`-O3`)** : Rust exécute **Fréquence de Mots & HashMap** en **16.34 ms** contre **212.3 ms** pour Python — soit un facteur d'accélération de **13.0×** en temps de calcul pur.
- **Python vs Rattle (`-O3`)** : Rattle termine en **10.77 ms**, soit **19.7×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.52×** (10.77 ms vs 16.34 ms).
- **Explication technique** : L'écart est typiquement plus modéré que sur le calcul numérique pur, car `dict` et `str` en CPython sont déjà optimisés en C — mais la boucle caractère par caractère et les allocations de tokens gardent un avantage très net au code natif compilé.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex05_wordfreq.py`
- **Rust** : `Scripts/rust/src/bin/ex05_wordfreq.rs`
- **Rattle** : `Scripts/rattle/ex05_wordfreq/src/main.rt` (`BUILD.bazel`)
