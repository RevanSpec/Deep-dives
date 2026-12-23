---
type: doc-technique
tags:
  - cat/documentation
---

# Benchmarks Rattle (`anthropics/rattle`) — LAB-01

Ce dossier est un module Bazel autonome compatible avec `anthropics/rattle` (Linux x86-64 / WSL2).

## Cibles disponibles par exercice

Chaque dossier `ex0X_*/BUILD.bazel` expose deux cibles :

- `//ex0X_*:ex0X_*_unproved` : compilation O3 rapide (`o3 = True, proved = False`), idéale pour itérer et mesurer les performances du backend O3.
- `//ex0X_*:ex0X_*` : compilation O3 **formellement vérifiée** (`o3 = True`), où AnTT vérifie la sûreté mémoire jusqu'aux octets x86-64 émis.

## Exemple de lancement manuel sous WSL2

```bash
cd "/mnt/c/Deep-dives/Projets/01 - Benchmark Python Rust Rattle/Scripts/rattle"
bazel run --override_module=rattle=$HOME/rattle/rattle //ex01_sieve:ex01_sieve_unproved
```

Ou via l'orchestrateur unifié (recommandé) :

```bash
python3 "/mnt/c/Deep-dives/Projets/01 - Benchmark Python Rust Rattle/Scripts/run_benchmarks.py" --rattle-repo ~/rattle
```
