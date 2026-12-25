---
type: exercice-benchmark
projet: LAB-01
serie: Série 5 — Angles Morts
exercice_id: EX27
titre: AM #7 — Gestion d'Erreurs Result/? & Parseur Adversarial
categorie: Erreurs, Sécurité & Parsing
statut: complet
parametres: "150k paquets TLV/UTF-8 (50% fuzz)"
python_ms: 714.183
rust_ms: 6.923
rattle_ms: 6.035
python_min_ms: 667.839
rust_min_ms: 6.724
rattle_min_ms: 5.992
python_rss_mb: 20.58
rust_rss_mb: 12.39
rattle_rss_mb: 11.55
speedup_rust_vs_python: 103.16
speedup_rattle_vs_python: 118.34
speedup_rattle_vs_rust: 1.15
gagnant: Rattle
checksum: "75000:12500:12500:12500:12500:12500:12500:000000000072d9f0"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-25
tags:
  - exo/s5-angles-morts
  - lab
  - benchmark
  - exercice
  - serie5
  - securite
  - result-errors
  - parser
python_plus_ms: 6.887
python_plus_min_ms: 6.756
python_plus_rss_mb: 159.9
speedup_pyplus_vs_python: 103.7
speedup_rust_vs_pyplus: 0.99
speedup_rattle_vs_pyplus: 1.14
---

# 🛡️ EX27 — Angle Mort #7 : Gestion d'Erreurs (`Result`/`?`) & Parseur Binaire Adversarial

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[04 - Cartographie des Secteurs & Angles Morts (20 Exercices)|Cartographie & Angles Morts]]

---

## 🎯 Angle mort couvert & Ce qu'il teste

- **Angle mort #7** : Débit sur chemin d'erreur intensif (`50 %` d'échecs) et robustesse sur données binaires fuzzées/malveillantes.
- **Protocole** : Corpus déterministe de **`150 000` trames binaires** (`tag + varint LEB128 + payload UTF-8 + u32 + CRC32`) contenant **75 000 trames valides** et **75 000 trames corrompues** réparties sur `6` classes d'attaques : troncature, débordement Varint > 64 bits, tag inconnu, UTF-8 invalide (`0xFF`, *overlong* `0xC0 0xAF`, *surrogate* `0xED 0xA0 0x80`), dépassement de borne métier et CRC32 falsifié. Décodé sur `4` niveaux imbriqués via `Result<..., ParseError>` + `?` (Rust/Rattle `panic = abort`) vs exceptions `try`/`except` Python.
- **Checksum déterministe** : `<ok>:<e0>:<e1>:<e2>:<e3>:<e4>:<e5>:<ok_hash_hex>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **714.2** | 667.8 | 743.4 | 28.38 | 20.58 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **6.887** | 6.756 | 8.198 | 0.603 | 159.90 | **103.7×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **6.923** | 6.724 | 7.203 | 0.192 | 12.39 | **103.2×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **6.035** | 5.992 | 6.145 | 0.068 | 11.55 | **118.3×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `75000:12500:12500:12500:12500:12500:12500:000000000072d9f0`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **AM #7 — Gestion d'Erreurs Result/? & Parseur Adversarial** en **6.887 ms** contre **714.2 ms** pour Python pur — soit un gain de **103.7×**.
- **Python vs Rust (`-O3`)** : Rust exécute **AM #7 — Gestion d'Erreurs Result/? & Parseur Adversarial** en **6.923 ms** contre **714.2 ms** pour Python — soit un facteur d'accélération de **103.2×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Python+ devance Rust de **1.01×** (6.887 ms vs 6.923 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **6.035 ms**, soit **118.3×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.15×** (6.035 ms vs 6.923 ms).
- **Explication technique** : Nourrit un décodeur binaire TLV/Varint/UTF-8/CRC32 avec 50 % de paquets adversariaux corrompus (6 modes d'échec) : mesure la propagation `Result`/`?` en `panic = abort` face au coût massif des exceptions `try`/`except` en Python.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex27_am_error_parser.py`
- **Rust** : `Scripts/rust/src/bin/ex27_am_error_parser.rs`
- **Rattle** : `Scripts/rattle/ex27_am_error_parser/src/main.rt` (`BUILD.bazel`)
