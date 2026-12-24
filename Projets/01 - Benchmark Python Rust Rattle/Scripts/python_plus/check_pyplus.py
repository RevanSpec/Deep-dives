#!/usr/bin/env python3
"""Vérifie les scripts Python+ (NumPy/SciPy/Numba) : checksum identique + temps médian vs Python/Rust/Rattle.

Usage (WSL2) : python3 check_pyplus.py ex01_sieve [ex02_matmul ...] [--runs 3]
"""

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
RESULTS = PROJECT / "Resultats" / "latest_results.json"
VENV_PY = Path.home() / ".venvs" / "lab01_pyplus" / "bin" / "python"
RESULT_RE = re.compile(r"RESULT\|exercise=([^|]+)\|lang=([^|]+)\|elapsed_ms=([0-9.]+)\|checksum=(\S+)")


def pyplus_env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMBA_NUM_THREADS": "8",
            "NUMBA_CACHE_DIR": str(Path.home() / ".cache" / "lab01_numba"),
        }
    )
    return env


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    runs = 3
    if "--runs" in sys.argv:
        runs = int(sys.argv[sys.argv.index("--runs") + 1])
        if str(runs) in args:
            args.remove(str(runs))
    ref = json.loads(RESULTS.read_text(encoding="utf-8"))["exercises"]
    if not args or "--all" in sys.argv:
        args = list(ref.keys())
    all_ok = True
    for key in args:
        script = HERE / f"{key}.py"
        if not script.is_file():
            print(f"[{key}] script introuvable : {script}")
            all_ok = False
            continue
        expected = ref[key]["checksum"]
        times: list[float] = []
        chks: set[str] = set()
        err = None
        for _ in range(runs + 1):  # 1er run = chauffe du cache Numba
            p = subprocess.run([str(VENV_PY), str(script)], capture_output=True, text=True, env=pyplus_env())
            if p.returncode != 0:
                err = (p.stdout + p.stderr)[-3000:]
                break
            m = RESULT_RE.search(p.stdout)
            if not m or m.group(2) != "python_plus" or m.group(1) != key:
                err = f"Ligne RESULT invalide :\n{p.stdout[-1500:]}"
                break
            times.append(float(m.group(3)))
            chks.add(m.group(4))
        if err:
            print(f"[{key}] ❌ ERREUR\n{err}")
            all_ok = False
            continue
        times = times[1:]
        med = statistics.median(times)
        langs = ref[key]["languages"]
        py = langs["python"]["compute_ms"]["median"]
        rs = langs["rust"]["compute_ms"]["median"]
        rt = langs["rattle"]["compute_ms"]["median"]
        ok = chks == {expected}
        all_ok &= ok
        status = "✅ checksum OK" if ok else f"❌ checksum {chks} != attendu {expected}"
        print(
            f"[{key}] {status} | Python+ {med:.3f} ms | Python {py:.1f} ms ({py / med:.1f}×) | "
            f"Rust {rs:.3f} ms ({rs / med:.2f}×) | Rattle {rt:.3f} ms ({rt / med:.2f}×)"
        )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
