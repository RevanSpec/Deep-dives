---
type: exercice-benchmark
projet: LAB-01
serie: Série 5 — Angles Morts
exercice_id: EX24
titre: AM #4 — OS I/O Disque sans glibc & Compression LZ77
categorie: Système I/O & Compression
statut: complet
parametres: "150k CSV + 1 MiB LZ77 disque"
python_ms: 688.972
rust_ms: 20.389
rattle_ms: 20.19
python_min_ms: 647.437
rust_min_ms: 19.223
rattle_min_ms: 18.016
python_rss_mb: 16.2
rust_rss_mb: 4.75
rattle_rss_mb: 2.9
speedup_rust_vs_python: 33.79
speedup_rattle_vs_python: 34.12
speedup_rattle_vs_rust: 1.01
gagnant: Rattle
checksum: "150000:217718220136:274848:dec3bb148a682605:dec3bb148a682605"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-25
tags:
  - exo/s5-angles-morts
  - lab
  - benchmark
  - exercice
  - serie5
  - io-systeme
  - compression
  - lz77
python_plus_ms: 28.897
python_plus_min_ms: 24.299
python_plus_rss_mb: 163.82
speedup_pyplus_vs_python: 23.84
speedup_rust_vs_pyplus: 1.42
speedup_rattle_vs_pyplus: 1.43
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
| **Python (`3.14.4`)** | ✅ Mesuré | **689.0** | 647.4 | 1 016.5 | 160.2 | 16.20 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **28.90** | 24.30 | 36.12 | 4.396 | 163.82 | **23.8×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **20.39** | 19.22 | 22.84 | 1.700 | 4.75 | **33.8×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **20.19** | 18.02 | 23.02 | 2.162 | 2.90 | **34.1×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `150000:217718220136:274848:dec3bb148a682605:dec3bb148a682605`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **AM #4 — OS I/O Disque sans glibc & Compression LZ77** en **28.90 ms** contre **689.0 ms** pour Python pur — soit un gain de **23.8×**.
- **Python vs Rust (`-O3`)** : Rust exécute **AM #4 — OS I/O Disque sans glibc & Compression LZ77** en **20.39 ms** contre **689.0 ms** pour Python — soit un facteur d'accélération de **33.8×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Rust devance Python+ de **1.42×** (20.39 ms vs 28.90 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **20.19 ms**, soit **34.1×** plus rapide que Python.
- **Rust vs Rattle** : Rattle devance Rust de **1.01×** (20.19 ms vs 20.39 ms).
- **Explication technique** : Teste les appels système Linux natifs de Rattle (`os::linux` sans `glibc` ni `mmap`) face à `libc` Rust et Python sur du streaming disque CSV (150k lignes) suivi d'un aller-retour compressé LZ77 1 MiB vérifié sans perte.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex24_am_io_compression.py`
- **Rust** : `Scripts/rust/src/bin/ex24_am_io_compression.rs`
- **Rattle** : `Scripts/rattle/ex24_am_io_compression/src/main.rt` (`BUILD.bazel`)
