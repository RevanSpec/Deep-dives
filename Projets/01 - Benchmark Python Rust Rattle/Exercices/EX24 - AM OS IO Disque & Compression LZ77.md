---
type: exercice-benchmark
projet: LAB-01
serie: Série 5 — Angles Morts
exercice_id: EX24
titre: AM #4 — OS I/O Disque sans glibc & Compression LZ77
categorie: Système I/O & Compression
statut: complet
parametres: "150k CSV + 1 MiB LZ77 disque"
python_ms: 601.498
rust_ms: 17.595
rattle_ms: 17.868
python_min_ms: 582.505
rust_min_ms: 17.492
rattle_min_ms: 16.891
python_rss_mb: 16.33
rust_rss_mb: 4.82
rattle_rss_mb: 2.88
speedup_rust_vs_python: 34.19
speedup_rattle_vs_python: 33.66
speedup_rattle_vs_rust: 0.98
gagnant: Rust
checksum: "150000:217718220136:274848:dec3bb148a682605:dec3bb148a682605"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-23
tags:
  - exo/s5-angles-morts
  - lab
  - benchmark
  - exercice
  - serie5
  - io-systeme
  - compression
  - lz77
---

# 💾 EX24 — Angle Mort #4 : Entrées/Sorties Système Linux sans `glibc` & Compression LZ77

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[04 - Cartographie des Secteurs & Angles Morts (20 Exercices)|Cartographie & Angles Morts]]

---

## 🎯 Angle mort couvert & Ce qu'il teste

- **Angle mort #4** : Rattle n'utilise ni `glibc`, ni `mmap`, ni `io_uring`, mais des wrappers formellement vérifiés autour des appels système Linux (`os::linux`).
- **Protocole en 2 phases** :
  1. **Streaming CSV disque (`150 000` lignes)** : écriture bufferisée (`64 KiB`) sur `/tmp`, fermeture, réouverture, lecture streaming + parsing entier manuel, puis suppression (`unlink`).
  2. **Compression & Décompression LZ77 sans perte (`1 MiB`) + aller-retour disque** : fenêtre glissante `4 095` octets + table de hachage 3 octets (implémentée à l'identique dans les 3 langages sans appel caché à C `zlib`), écriture du flux compressé sur disque, relecture, décompression intégrale et validation FNV-1a 64 bits.
- **Checksum déterministe** : `<csv_rows>:<csv_sum>:<compressed_len>:<fnv1a_orig_hex>:<fnv1a_decomp_hex>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **601.5** | 582.5 | 650.8 | 31.25 | 16.33 | 1.0× (réf.) |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **17.59** | 17.49 | 18.30 | 0.367 | 4.82 | **34.2×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **17.87** | 16.89 | 18.48 | 0.621 | 2.88 | **33.7×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `150000:217718220136:274848:dec3bb148a682605:dec3bb148a682605`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-23)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python vs Rust (`-O3`)** : Rust exécute **AM #4 — OS I/O Disque sans glibc & Compression LZ77** en **17.59 ms** contre **601.5 ms** pour Python — soit un facteur d'accélération de **34.2×** en temps de calcul pur.
- **Python vs Rattle (`-O3`)** : Rattle termine en **17.87 ms**, soit **33.7×** plus rapide que Python.
- **Rust vs Rattle** : Rust devance Rattle de **1.02×** (17.59 ms vs 17.87 ms).
- **Explication technique** : Teste les appels système Linux natifs de Rattle (`os::linux` sans `glibc` ni `mmap`) face à `libc` Rust et Python sur du streaming disque CSV (150k lignes) suivi d'un aller-retour compressé LZ77 1 MiB vérifié sans perte.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex24_am_io_compression.py`
- **Rust** : `Scripts/rust/src/bin/ex24_am_io_compression.rs`
- **Rattle** : `Scripts/rattle/ex24_am_io_compression/src/main.rt` (`BUILD.bazel`)
