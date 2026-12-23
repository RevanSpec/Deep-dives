# Python+ (NumPy · SciPy · Numba) — Protocole LAB-01

Variante « Python haute performance » des 28 exercices, mesurée comme **4e colonne** à côté du Python pur.

## Environnement

- Interpréteur : venv WSL2 `~/.venvs/lab01_pyplus/bin/python` (CPython `3.14.4`, le même que Python pur)
- Bibliothèques autorisées : **NumPy, SciPy, Numba** (+ bibliothèque standard). Rien d'autre (pas de scikit-learn, PyTorch, gmpy2, uvloop…).
- Variables imposées par le runner (et par `check_pyplus.py`) :
  - `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` → BLAS mono-thread (comme Rust/Rattle)
  - `NUMBA_CACHE_DIR=~/.cache/lab01_numba` → cache disque des fonctions JIT
  - `NUMBA_NUM_THREADS=8` → seulement utile à `EX21` (seul exercice parallèle dans les 3 autres langages)

## Règles d'équité (obligatoires)

1. **Même algorithme, mêmes constantes, même PRNG** que `Scripts/python/exNN_*.py` et `Scripts/rust/src/bin/exNN_*.rs`. On ne change que la *mise en œuvre* : vectorisation NumPy, SciPy, ou boucles compilées Numba `@njit`.
2. **Checksum strictement identique** à celui des 3 autres langages (référence : `Resultats/latest_results.json` → `exercises[<key>].checksum`).
3. **Même zone chronométrée** que la version Python pur (ex. `EX05` ne chronomètre que le comptage, `EX27` que le parsing).
4. **Compilation JIT exclue du chrono** (comme la compilation `rustc` est exclue pour Rust) : toutes les fonctions `@njit(cache=True)` sont déclenchées une fois **avant** `t0` (appel de chauffe sur une petite entrée, ou `fn.compile(signature)`). Le coût d'import NumPy/Numba et de chargement du cache reste visible dans `wall_ms`.
5. **Mono-thread** partout sauf `EX21` (pas de `parallel=True`/`prange` ailleurs).
6. **Pas de `fastmath=True`** (respect strict IEEE-754, sinon les checksums divergent).
7. Sortie standard (une seule ligne `RESULT`, plus `EXTRA` pour `EX25`) :
   `RESULT|exercise=<key>|lang=python_plus|elapsed_ms=<float>|checksum=<str>`

## Pièges Numba à connaître

- `uint64` mélangé avec un littéral `int` Python → **promotion en `float64`** ! Toujours écrire `np.uint64(0x9E3779B97F4A7C15)` et caster explicitement (`np.uint64(x)`), y compris pour les décalages (`z >> np.uint64(30)`).
- Les multiplications `uint64` débordent en modulo 2^64 (comportement voulu pour SplitMix64/FNV-1a) : pas besoin de `& MASK64`.
- Pas d'entiers 128 bits en Numba : pour `EX07`, utiliser une réduction de Montgomery (`mulhi` 64×64 via des moitiés de 32 bits) ou un équivalent exact.
- `round()` Python ≠ `(x + 0.5) as i64` : reproduire exactement l'arrondi de la version de référence.

## Vérification

```bash
python3 "/mnt/c/Deep-dives/Projets/01 - Benchmark Python Rust Rattle/Scripts/python_plus/check_pyplus.py" ex01_sieve ex02_matmul
```

Le script lance chaque exercice 3 fois avec le venv et les variables ci-dessus, compare le checksum à la référence et affiche la médiane face à Python pur, Rust et Rattle.
