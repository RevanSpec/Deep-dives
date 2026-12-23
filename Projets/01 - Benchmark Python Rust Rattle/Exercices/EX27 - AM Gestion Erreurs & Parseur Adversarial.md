---
type: exercice-benchmark
projet: LAB-01
serie: Série 5 — Angles Morts
exercice_id: EX27
titre: AM #7 — Gestion d'Erreurs Result/? & Parseur Adversarial
categorie: Erreurs, Sécurité & Parsing
statut: complet
parametres: "150k paquets TLV/UTF-8 (50% fuzz)"
python_ms: 636.675
rust_ms: 6.7
rattle_ms: 6.269
python_min_ms: 629.369
rust_min_ms: 6.575
rattle_min_ms: 6.059
python_rss_mb: 20.77
rust_rss_mb: 12.4
rattle_rss_mb: 11.55
speedup_rust_vs_python: 95.03
speedup_rattle_vs_python: 101.56
speedup_rattle_vs_rust: 1.07
gagnant: Rattle
checksum: "75000:12500:12500:12500:12500:12500:12500:000000000072d9f0"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-23
tags:
  - exo/s5-angles-morts
  - lab
  - benchmark
  - exercice
  - serie5
  - securite
  - result-errors
  - parser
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
| **Python (`3.14.4`)** | ✅ Mesuré | **636.7** | 629.4 | 659.1 | 12.12 | 20.77 | 1.0× (réf.) |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **6.700** | 6.575 | 6.922 | 0.142 | 12.40 | **95.0×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **6.269** | 6.059 | 6.359 | 0.133 | 11.55 | **101.6×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `75000:12500:12500:12500:12500:12500:12500:000000000072d9f0`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-23)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python vs Rust (`-O3`)** : Rust exécute **AM #7 — Gestion d'Erreurs Result/? & Parseur Adversarial** en **6.700 ms** contre **636.7 ms** pour Python — soit un facteur d'accélération de **95.0×** en temps de calcul pur.
- **Python vs Rattle (`-O3`)** : Rattle termine en **6.269 ms**, soit **101.6×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.07×** (6.269 ms vs 6.700 ms).
- **Explication technique** : Nourrit un décodeur binaire TLV/Varint/UTF-8/CRC32 avec 50 % de paquets adversariaux corrompus (6 modes d'échec) : mesure la propagation `Result`/`?` en `panic = abort` face au coût massif des exceptions `try`/`except` en Python.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex27_am_error_parser.py`
- **Rust** : `Scripts/rust/src/bin/ex27_am_error_parser.rs`
- **Rattle** : `Scripts/rattle/ex27_am_error_parser/src/main.rt` (`BUILD.bazel`)
