---
type: exercice-benchmark
projet: LAB-01
serie: Série 2 — Complexes & Cas limites
exercice_id: EX07
titre: Arithmétique 128 bits, Carmichael & Pollard-Rho
categorie: Crypto & Bornes u64::MAX
statut: complet
parametres: "18 pièges + 4 000 MR + 250 Rho"
python_ms: 142.126
rust_ms: 17.456
rattle_ms: 17.739
python_min_ms: 140.558
rust_min_ms: 17.381
rattle_min_ms: 17.681
speedup_rust_vs_python: 8.14
speedup_rattle_vs_python: 8.01
speedup_rattle_vs_rust: 0.98
gagnant: Python+
checksum: "5:164:3642f3b980e25b04"
checksum_valide: true
environnement: Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)
date_mesure: 2026-12-25
tags:
  - exo/s2-complexes
  - lab
  - benchmark
  - exercice
  - serie2
  - crypto
  - u128
  - cas-limites
python_rss_mb: 10.46
rust_rss_mb: 2.0
rattle_rss_mb: 0.38
python_plus_ms: 5.399
python_plus_min_ms: 5.337
python_plus_rss_mb: 154.82
speedup_pyplus_vs_python: 26.32
speedup_rust_vs_pyplus: 0.31
speedup_rattle_vs_pyplus: 0.3
---

# 🔐 EX07 — Arithmétique 128 bits, Bornes `u64::MAX` & Pollard-Rho

← Retour au [[00 - Dashboard Projet|Dashboard Projet LAB-01]] | [[00 - Dashboard Lab|Dashboard Lab]]

---

## 🎯 Description & Cas limites testés

- **Calcul complexe** :
  - Test de primalité déterministe **Miller-Rabin 64 bits** (7 bases de Sinclair) + factorisation complète d'entiers par **Pollard-Rho (variante de Brent)** avec exponentiation et multiplication modulaires passant obligatoirement par des **entiers 128 bits (`u128`)** pour calculer `(a * b) % m` sans débordement lorsque $m \approx 2^{64}$.
  - Exécuté sur 18 cas pièges + `4 000` grands impairs de 62–64 bits + `250` factorisations complètes de nombres de 55–56 bits vérifiées par re-multiplication.
- **Cas limites extrêmes intégrés** :
  1. **Bornes dégénérées** : `0`, `1`, `2`, `3`, `4`, `2^63`.
  2. **Plafond `u64::MAX` ($2^{64}-1 = 18\,446\,744\,073\,709\,551\,615$)** : factorisation complète de `u64::MAX` lui-même ($3 \times 5 \times 17 \times 257 \times 641 \times 65537 \times 6700417$), test du **plus grand nombre premier sur 64 bits** (`u64::MAX - 58`), de `u64::MAX - 82`, du premier de Mersenne $M_{61} = 2^{61}-1$, et du carré $4294967291^2 \approx 2^{64}$ !
  3. **Nombres de Carmichael & pseudo-premiers forts** : `561`, `1729`, `2047`, `41041`, `825265`, `321197185`, et `341550071728321` (qui trompe toutes les bases premières de `2` à `17`).
- **Checksum déterministe** : `<edge_primes>:<random_primes>:<fnv1a_facteurs_hex>`.

---

## 📊 Résultats mesurés

<!-- BENCH_TABLE_START -->
| Langage | Statut | Médiane calcul (ms) | Min (ms) | Max (ms) | Écart-type (ms) | Max RSS (Mo) | Gain vs Python |
|---|---|---:|---:|---:|---:|---:|---:|
| **Python (`3.14.4`)** | ✅ Mesuré | **142.1** | 140.6 | 144.2 | 1.404 | 10.46 | 1.0× (réf.) |
| **Python+ (`NumPy 2.5.5 · SciPy 1.18.1 · Numba 0.68.1`)** | ✅ Mesuré | **5.399** | 5.337 | 5.432 | 0.036 | 154.82 | **26.3×** |
| **Rust (`1.100.1 (20ddd0171 2026-11-25)`, `-O3 LTO`)** | ✅ Mesuré | **17.46** | 17.38 | 17.65 | 0.108 | 2.00 | **8.14×** |
| **Rattle (`bootstrapped (proved-o3)`)** | ✅ Mesuré | **17.74** | 17.68 | 18.56 | 0.375 | 0.38 | **8.01×** |

> [!check] Validation déterministe
> **✅ Checksums strictement identiques** — Empreinte : `5:164:3642f3b980e25b04`  
> Environnement : `Linux 6.18.33.2-microsoft-standard-WSL2 (x86_64)` (5 runs mesurés + 1 warmup, le 2026-12-25)
<!-- BENCH_TABLE_END -->

---

## 🔍 Synthèse & Analyse

<!-- BENCH_ANALYSIS_START -->
- **Python pur vs Python+ (NumPy/SciPy/Numba)** : Python+ exécute **Arithmétique 128 bits, Carmichael & Pollard-Rho** en **5.399 ms** contre **142.1 ms** pour Python pur — soit un gain de **26.3×**.
- **Python vs Rust (`-O3`)** : Rust exécute **Arithmétique 128 bits, Carmichael & Pollard-Rho** en **17.46 ms** contre **142.1 ms** pour Python — soit un facteur d'accélération de **8.1×** en temps de calcul pur.
- **Python+ vs Rust (`-O3`)** : Python+ devance Rust de **3.23×** (5.399 ms vs 17.46 ms).
- **Python vs Rattle (`-O3`)** : Rattle termine en **17.74 ms**, soit **8.0×** plus rapide que Python.
- **Rust vs Rattle** : Rust devance Rattle de **1.02×** (17.46 ms vs 17.74 ms).
- **Explication technique** : Chaque multiplication modulaire 64 bits passe par un produit et un reste **128 bits (`u128 % u128`)** : on mesure directement la qualité de génération de code pour la division 128 bits (`__udivti3` / réduction 128→64) face aux `int` multiprécision de Python.
<!-- BENCH_ANALYSIS_END -->

---

## 💻 Scripts de l'exercice

- **Python** : `Scripts/python/ex07_bigint_crypto.py`
- **Rust** : `Scripts/rust/src/bin/ex07_bigint_crypto.rs`
- **Rattle** : `Scripts/rattle/ex07_bigint_crypto/src/main.rt` (`BUILD.bazel`)
