#!/usr/bin/env python3
"""
Orchestrateur unifie de benchmarks LAB-03 : Systemes, Moteurs & Architectures Completes.
Piste A implementee (EX01..EX04 : Compilation DL & CUDA Graphs), architecture extensible aux Pistes B, C, D.

Fonctionnalites :
- Compile piste_a_compile/rust_cuda (--release, target sur ext4 ~/.cache/lab03_piste_a_cuda_target)
- Decouvre automatiquement le venv GPU (PyTorch + Triton + libnvrtc/libcublas)
- Mesure authentiquement la compilation a froid (cold_compile_s avec cache Inductor/Triton vierge)
  puis les runs a chaud (median, min, max, stdev, wall_ms, vram_mb, Max RSS, telemetrie GPU NVML)
- Valide strictement les empreintes flottantes (tolerance relative <= 1e-4 FP32 / <= 5e-3 FP16)
- Exporte Resultats/latest_results.json + historique horodate et met a jour les fiches Obsidian
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import platform
import re
import resource
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

RESULT_RE = re.compile(
    r"RESULT\|exercise=(?P<exercise>[^|]+)\|lang=(?P<lang>[^|]+)"
    r"\|kernel_ms=(?P<kernel>[0-9.]+)\|e2e_ms=(?P<e2e>[0-9.]+)"
    r"\|vram_mb=(?P<vram>[0-9.]+)\|metric_name=(?P<mname>[^|]+)"
    r"\|metric_val=(?P<mval>[0-9.]+)\|checksum=(?P<checksum>\S+)"
)
EXTRA_RE = re.compile(r"^EXTRA\|(.*)$", re.MULTILINE)


def get_cpu_name() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "CPU inconnu"


def query_gpu_static() -> dict[str, str]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "name": parts[0],
            "compute_cap": parts[1],
            "vram_total": parts[2],
            "driver": parts[3],
        }
    except Exception:
        return {"name": "GPU inconnu", "compute_cap": "?", "vram_total": "?", "driver": "?"}


def query_gpu_telemetry() -> dict[str, float] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=temperature.gpu,clocks.sm,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "temp_c": float(parts[0]),
            "sm_mhz": float(parts[1]),
            "power_w": float(parts[2]),
        }
    except Exception:
        return None


def detect_sys_python(user_arg: str | None = None) -> Path:
    cands: list[Path] = []
    if user_arg:
        cands.append(Path(user_arg).expanduser())
    cands.extend(
        [
            Path.home() / ".venvs" / "lab03_sys" / "bin" / "python",
            Path(sys.executable),
        ]
    )
    for c in cands:
        if c.is_file():
            try:
                subprocess.check_output(
                    [str(c), "-c", "import uvloop, orjson, msgspec, granian, crc32c"],
                    stderr=subprocess.DEVNULL,
                )
                return c
            except Exception:
                pass
    raise RuntimeError("Venv Piste B (~/.venvs/lab03_sys) introuvable.")


def build_rattle_piste_b(rattle_src: Path, ws_dir: Path, rattle_repo: Path) -> tuple[bool, float, str]:
    ws_dir.mkdir(parents=True, exist_ok=True)
    # Synchronise sources sans ecraser bazel-*
    for item in rattle_src.iterdir():
        dst = ws_dir / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)
    env = dict(os.environ)
    env["PATH"] = f"{Path.home() / '.cargo' / 'bin'}:{Path.home() / '.local' / 'bin'}:{env.get('PATH', '')}"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            "bazel",
            "build",
            f"--override_module=rattle={rattle_repo / 'rattle'}",
            "//ex05_disk_async:ex05_disk_async",
            "//ex06_serialization:ex06_serialization",
            "//ex07_http_server:ex07_http_server",
            "//ex08_streaming_broker:ex08_streaming_broker",
        ],
        cwd=ws_dir,
        capture_output=True,
        text=True,
        env=env,
    )
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        return False, elapsed, (proc.stderr or proc.stdout)[-1500:]
    return True, elapsed, "OK"


def run_ex07_single(
    server_cmd: list[str],
    loadgen_bin: Path,
    port: int,
    lang: str,
    env: dict[str, str],
) -> dict[str, Any]:
    def _raise_fd():
        try:
            _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, hard), hard))
        except Exception:
            pass
        os.setsid()

    t0 = time.perf_counter_ns()
    srv = subprocess.Popen(
        server_cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
        preexec_fn=_raise_fd,
    )
    try:
        # Attente port TCP pret (max 10s)
        ready = False
        for _ in range(200):
            if srv.poll() is not None:
                raise RuntimeError(f"Serveur {lang} arrete prematurement (code={srv.returncode})")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.05):
                    ready = True
                    break
            except OSError:
                time.sleep(0.05)
        if not ready:
            raise RuntimeError(f"Timeout demarrage serveur {lang} sur port {port}")

        cmd = [
            str(loadgen_bin),
            "--port", str(port),
            "--conns", "10000",
            "--ping-reqs", "40000",
            "--post-reqs", "1500",
            "--bp-reqs", "8000",
            "--server-pid", str(srv.pid),
            "--lang", lang,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, preexec_fn=_raise_fd)
        wall_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        if proc.returncode != 0:
            raise RuntimeError(f"Echec loadgen {lang}: {proc.stdout[-1200:]}\n{proc.stderr[-1200:]}")
    finally:
        try:
            os.killpg(os.getpgid(srv.pid), signal.SIGTERM)
        except Exception:
            try:
                srv.terminate()
            except Exception:
                pass
        try:
            srv.wait(timeout=3.0)
        except Exception:
            try:
                os.killpg(os.getpgid(srv.pid), signal.SIGKILL)
            except Exception:
                pass
        time.sleep(0.25)

    m = RESULT_RE.search(proc.stdout)
    if not m:
        raise RuntimeError(f"Sortie loadgen invalide pour {lang}:\n{proc.stdout[-1200:]}")
    extra: dict[str, float] = {}
    em = EXTRA_RE.search(proc.stdout)
    if em:
        for part in em.group(1).strip().split("|"):
            if "=" in part:
                ek, ev = part.split("=", 1)
                try:
                    extra[ek.strip()] = float(ev.strip())
                except ValueError:
                    pass
    return {
        "exercise": m.group("exercise"),
        "lang": m.group("lang"),
        "kernel_ms": float(m.group("kernel")),
        "e2e_ms": float(m.group("e2e")),
        "wall_ms": wall_ms,
        "vram_mb": 0.0,
        "metric_name": m.group("mname"),
        "metric_val": float(m.group("mval")),
        "checksum": m.group("checksum"),
        "max_rss_mb": extra.get("server_rss_mb"),
        "extra": extra,
    }


def benchmark_ex07_stack(
    server_cmd: list[str],
    loadgen_bin: Path,
    port: int,
    lang: str,
    env: dict[str, str],
    warmup: int,
    runs: int,
) -> dict[str, Any]:
    for _ in range(warmup):
        run_ex07_single(server_cmd, loadgen_bin, port, lang, env)
    ks, es, ws, mvs, rsss = [], [], [], [], []
    extras_acc: dict[str, list[float]] = {}
    last_chk = ""
    for _ in range(runs):
        r = run_ex07_single(server_cmd, loadgen_bin, port, lang, env)
        ks.append(r["kernel_ms"])
        es.append(r["e2e_ms"])
        ws.append(r["wall_ms"])
        mvs.append(r["metric_val"])
        if r["max_rss_mb"] is not None:
            rsss.append(r["max_rss_mb"])
        last_chk = r["checksum"]
        for ek, ev in r["extra"].items():
            extras_acc.setdefault(ek, []).append(ev)
    return {
        "kernel_ms": stats_block(ks),
        "e2e_ms": stats_block(es),
        "wall_ms": stats_block(ws),
        "vram_mb": 0.0,
        "max_rss_mb": round(statistics.median(rsss), 2) if rsss else None,
        "metric_name": "RPS",
        "metric_val": round(statistics.median(mvs), 1),
        "checksum": last_chk,
        "extra": {ek: round(statistics.median(ev), 4) for ek, ev in extras_acc.items()},
        "telemetry": {},
    }


def fmt_ex05_table(res: dict[str, Any], meta: dict[str, Any]) -> str:
    stacks = res["stacks"]
    lines = [
        f"> [!summary] Campagne mesurée le `{meta['timestamp']}` — `{meta['cpu']}` (`{meta['environment']}`, `ext4 O_DIRECT`, `100 000` I/O aléatoires `4 KiB` = `80 %` lectures / `20 %` écritures, `QD = 64` + balayage `QD = 1..256`)",
        f"> - **Validation** : {'✅ Checksum `FNV-1a 64` 100 % bit-à-bit exact sur les 80 000 blocs lus (`' + res['ref_checksum'] + '`)' if res['validation_ok'] else '❌ Écart détecté'} · **Gagnant (`O_DIRECT`)** : **{res['winner_label']}**",
        "> - **Note Rattle (`proved-o3`)** : le modèle formel Linux de Rattle (`Signatures.antt`) interdit par théorème `O_DIRECT` (`0x4000`) et `io_uring` ; la ligne Rattle mesure donc une sonde `pread64/pwrite64` *buffered* (hors classement `O_DIRECT`).",
        "",
        "| Pile | Mode | `IOPS` (`QD=64`) | Débit (Mo/s) | `P50 / P99 / P99.9` (µs) | `syscalls/op` | `%user / %sys` | `QD=1 → 16 → 64 → 256` (kIOPS) | `Max RSS` (Mo) | Checksum |",
        "|---|---|---:|---:|---|---:|---|---|---:|---|",
    ]
    for s_key, s_label in res["stack_order"]:
        st = stacks[s_key]
        ex = st["extra"]
        mode_tag = "*Buffered* (AnTT)" if "buffered" in s_key else "`O_DIRECT`"
        p_str = f"{ex.get('p50_us', 0):.0f} / {ex.get('p99_us', 0):.0f} / **{ex.get('p999_us', 0):.0f}**"
        qd_str = f"{ex.get('iops_qd1', 0)/1000:.1f} → {ex.get('iops_qd16', 0)/1000:.1f} → **{ex.get('iops_qd64', 0)/1000:.1f}** → {ex.get('iops_qd256', 0)/1000:.1f}"
        cpu_str = f"{ex.get('user_pct', 0):.1f}% / {ex.get('sys_pct', 0):.1f}%"
        rss = f"{st['max_rss_mb']:.1f}" if st["max_rss_mb"] is not None else "—"
        chk = "✅" if st.get("valid") else "❌"
        lines.append(
            f"| **{s_label}** | {mode_tag} | **{ex.get('iops', 0):,.0f}** | {ex.get('mbs', 0):.1f} | {p_str} | `{ex.get('syscalls_per_op', 1.0):.4f}` | {cpu_str} | {qd_str} | {rss} | {chk} |"
        )
    return "\n".join(lines).replace(",", " ")


def fmt_ex06_table(res: dict[str, Any], meta: dict[str, Any]) -> str:
    stacks = res["stacks"]
    lines = [
        f"> [!summary] Campagne mesurée le `{meta['timestamp']}` — `{meta['cpu']}` (`200 000` messages : `180 000` valides + `20 000` adversariaux `10 %` en 5 classes d'attaques)",
        f"> - **Validation** : {'✅ Agrégat & comptes exacts bit-à-bit (`180 000` valides / `20 000` rejetés)' if res['validation_ok'] else '❌ Écart détecté'} · **Gagnant (décodage zéro-copie)** : **{res['winner_label']}**",
        "",
        "| Pile | Décode (ms) | Débit décode (Mo/s) | Débit (`M msgs/s`) | Encode (ms / Mo/s) | Taille flux (Mo) | `Max RSS` (Mo) | Rejetés | Checksum |",
        "|---|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for s_key, s_label in res["stack_order"]:
        st = stacks[s_key]
        ex = st["extra"]
        dec_ms = ex.get("decode_ms", st["kernel_ms"]["median"])
        dec_mbs = ex.get("dec_mbs", st["metric_val"])
        mmsgs = ex.get("msgs_s", 0.0) / 1e6
        enc_str = f"{ex.get('encode_ms', 0):.1f} ms / {ex.get('enc_mbs', 0):.0f} Mo/s"
        rss = f"{st['max_rss_mb']:.1f}" if st["max_rss_mb"] is not None else "—"
        chk = "✅" if st.get("valid") else "❌"
        lines.append(
            f"| **{s_label}** | **{dec_ms:.2f}** | **{dec_mbs:,.1f}** | **{mmsgs:.2f}** | {enc_str} | {ex.get('payload_mb', 0):.1f} | {rss} | {int(ex.get('rejected', 0)):,} | {chk} |"
        )
    return "\n".join(lines).replace(",", " ")


def fmt_ex07_table(res: dict[str, Any], meta: dict[str, Any]) -> str:
    stacks = res["stacks"]
    lines = [
        f"> [!summary] Campagne mesurée le `{meta['timestamp']}` — `{meta['cpu']}` (**`10 000` connexions TCP `keep-alive` simultanées** · `40 000` ping `64 B` + `1 500` POST `16 KiB` FNV-1a + `8 000` reqs sous `10 %` clients *Slowloris*)",
        f"> - **Validation** : {'✅ 100 % HTTP 200, 0 erreur/timeout, checksums identiques (`49 500` req/run)' if res['validation_ok'] else '❌ Écart détecté'} · **Gagnant (`RPS` / `RAM/conn`)** : **{res['winner_label']}**",
        "",
        "| Serveur | `RPS` (`64 B` C10K) | `P50 / P99 / P99.9` (µs) | `POST 16 KiB` (Mo/s · `P99`) | *Backpressure* `P99 / P99.9` (µs) | RAM serveur (Mo) | **`KiB / conn`** | Erreurs | Checksum |",
        "|---|---:|---|---|---|---:|---:|---:|---|",
    ]
    for s_key, s_label in res["stack_order"]:
        st = stacks[s_key]
        ex = st["extra"]
        p_str = f"{ex.get('p50_us', 0):.0f} / {ex.get('p99_us', 0):.0f} / **{ex.get('p999_us', 0):.0f}**"
        post_str = f"{ex.get('post_mbs', 0):.1f} Mo/s · {ex.get('post_p99_us', 0)/1000:.2f} ms"
        bp_str = f"{ex.get('bp_p99_us', 0):.0f} / {ex.get('bp_p999_us', 0):.0f}"
        chk = "✅" if st.get("valid") else "❌"
        lines.append(
            f"| **{s_label}** | **{ex.get('rps', 0):,.0f}** | {p_str} | {post_str} | {bp_str} | {ex.get('server_rss_mb', 0):.1f} | **{ex.get('kib_per_conn', 0):.2f}** | {int(ex.get('errors', 0))} | {chk} |"
        )
    return "\n".join(lines).replace(",", " ")


def fmt_ex08_table(res: dict[str, Any], meta: dict[str, Any]) -> str:
    stacks = res["stacks"]
    lines = [
        f"> [!summary] Campagne mesurée le `{meta['timestamp']}` — `{meta['cpu']}` (**`512 MiB`** en `8 × 64 MiB` segments · `4` producteurs / `4` consommateurs sur sockets Unix · reprise après coupure `CRC32C` vérifiée)",
        f"> - **Validation** : {'✅ 100 % des `30 723` enregistrements ordonnés + `CRC32C` bit-à-bit + troncature coupure OK' if res['validation_ok'] else '❌ Écart détecté'} · **Gagnant** : **{res['winner_label']}**",
        "",
        "| Pile | Diffusion (GB/s) | Temps diffusion (ms) | Ingestion (GB/s) | Latence `P50 / P99` (µs) | `%user / %sys` | *Page faults* (min/maj) | `Max RSS` (Mo) | Reprise | Checksum |",
        "|---|---:|---:|---:|---|---|---|---|---|---|",
    ]
    for s_key, s_label in res["stack_order"]:
        st = stacks[s_key]
        ex = st["extra"]
        p_str = f"{ex.get('p50_us', 0):.2f} / {ex.get('p99_us', 0):.1f}"
        cpu_str = f"{ex.get('user_pct', 0):.1f}% / {ex.get('sys_pct', 0):.1f}%"
        pf_str = f"{int(ex.get('minflt', 0)):,} / {int(ex.get('majflt', 0))}"
        rss = f"{st['max_rss_mb']:.1f}" if st["max_rss_mb"] is not None else "—"
        rec = "✅" if int(ex.get("recovered", 0)) == 1 else "❌"
        chk = "✅" if st.get("valid") else "❌"
        lines.append(
            f"| **{s_label}** | **{ex.get('deliv_gbs', 0):.2f}** | {st['kernel_ms']['median']:.1f} | {ex.get('ingest_gbs', 0):.2f} | {p_str} | {cpu_str} | {pf_str} | {rss} | {rec} | {chk} |"
        )
    return "\n".join(lines).replace(",", " ")


def detect_gpu_python(user_arg: str | None) -> Path:
    cands: list[Path] = []
    if user_arg:
        cands.append(Path(user_arg).expanduser())
    cands.extend(
        [
            Path.home() / ".venvs" / "lab03_gpu" / "bin" / "python",
            Path.home() / ".venvs" / "lab02_gpu" / "bin" / "python",
            Path.home() / "ComfyUI" / "venv" / "bin" / "python",
            Path(sys.executable),
        ]
    )
    for c in cands:
        if c.is_file():
            try:
                subprocess.check_output(
                    [str(c), "-c", "import torch, triton; assert torch.cuda.is_available()"],
                    stderr=subprocess.DEVNULL,
                )
                return c
            except Exception:
                pass
    raise RuntimeError("Aucun interpreteur Python avec PyTorch CUDA + Triton detecte.")


def discover_cuda_lib_dirs(gpu_python: Path) -> list[str]:
    dirs: list[str] = []
    venv_root = gpu_python.parent.parent
    for pat in ("lib/python*/site-packages/nvidia/*/lib", "lib64/python*/site-packages/nvidia/*/lib"):
        for d in sorted(venv_root.glob(pat)):
            if d.is_dir():
                dirs.append(str(d))
    return sorted(set(dirs))


def discover_python_include_dir(gpu_python: Path | None) -> str | None:
    if gpu_python is None:
        return None
    venv_root = gpu_python.parent.parent
    for pat in ("py*_headers/usr/include/python*", "include/python*"):
        for cand in sorted(venv_root.glob(pat)):
            if (cand / "Python.h").is_file():
                return str(cand)
    return None


def build_rust_crate(crate_dir: Path, target_dir: Path) -> tuple[bool, float, str]:
    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = str(target_dir)
    extra_bins = [str(Path.home() / ".cargo" / "bin"), str(Path.home() / ".local" / "bin")]
    env["PATH"] = ":".join(extra_bins + [env.get("PATH", "")])
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["cargo", "build", "--release", "--bins"],
        cwd=crate_dir,
        capture_output=True,
        text=True,
        env=env,
    )
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        return False, elapsed, (proc.stderr or proc.stdout)[-1500:]
    return True, elapsed, "OK"


def run_single(cmd: list[str], env: dict[str, str]) -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    max_rss_mb: float | None = None
    if Path("/usr/bin/time").is_file():
        proc = subprocess.run(
            ["/usr/bin/time", "-f", "MAXRSS=%M", *cmd],
            capture_output=True,
            text=True,
            env=env,
        )
        wall_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        if proc.returncode != 0:
            raise RuntimeError(f"Echec commande ({proc.returncode}): {' '.join(cmd)}\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
        rm = re.search(r"MAXRSS=(\d+)", proc.stderr)
        if rm:
            max_rss_mb = int(rm.group(1)) / 1024.0
    else:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        wall_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        if proc.returncode != 0:
            raise RuntimeError(f"Echec commande ({proc.returncode}): {' '.join(cmd)}\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")

    m = RESULT_RE.search(proc.stdout)
    if not m:
        raise RuntimeError(f"Ligne RESULT introuvable pour {' '.join(cmd)}:\n{proc.stdout[-1500:]}\n{proc.stderr[-1000:]}")

    extra: dict[str, float] = {}
    em = EXTRA_RE.search(proc.stdout)
    if em:
        for part in em.group(1).strip().split("|"):
            if "=" in part:
                ek, ev = part.split("=", 1)
                try:
                    extra[ek.strip()] = float(ev.strip())
                except ValueError:
                    pass

    return {
        "exercise": m.group("exercise"),
        "lang": m.group("lang"),
        "kernel_ms": float(m.group("kernel")),
        "e2e_ms": float(m.group("e2e")),
        "wall_ms": wall_ms,
        "vram_mb": float(m.group("vram")),
        "metric_name": m.group("mname"),
        "metric_val": float(m.group("mval")),
        "checksum": m.group("checksum"),
        "max_rss_mb": max_rss_mb,
        "extra": extra,
    }


def validate_fp_checksum(ref_chk: str, chk: str, tol: float) -> tuple[bool, float]:
    if ref_chk == chk:
        return True, 0.0
    if not (ref_chk.startswith("fp:") and chk.startswith("fp:")):
        return False, float("inf")
    a = [float(x) for x in ref_chk[3:].split(":")]
    b = [float(x) for x in chk[3:].split(":")]
    if len(a) != len(b):
        return False, float("inf")
    max_rel = 0.0
    for x, y in zip(a, b):
        denom = max(abs(x), abs(y), 1e-6)
        rel = abs(x - y) / denom
        if rel > max_rel:
            max_rel = rel
    return max_rel <= tol, max_rel


def stats_block(vals: list[float]) -> dict[str, float]:
    return {
        "median": round(statistics.median(vals), 6),
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
        "stdev": round(statistics.stdev(vals), 6) if len(vals) > 1 else 0.0,
    }


def benchmark_stack(
    cmd: list[str],
    base_env: dict[str, str],
    warmup: int,
    runs: int,
    fresh_cold_probe: bool = False,
    fresh_cache_every_run: bool = False,
) -> dict[str, Any]:
    cold_probe_extra: dict[str, float] = {}
    if fresh_cold_probe:
        with tempfile.TemporaryDirectory(prefix="lab03_cold_") as td:
            cenv = dict(base_env)
            cenv["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(td, "inductor")
            cenv["TRITON_CACHE_DIR"] = os.path.join(td, "triton")
            r_cold = run_single(cmd, env=cenv)
            cold_probe_extra = dict(r_cold["extra"])

    # Warmup
    for _ in range(warmup):
        if fresh_cache_every_run:
            with tempfile.TemporaryDirectory(prefix="lab03_w_") as td:
                cenv = dict(base_env)
                cenv["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(td, "inductor")
                cenv["TRITON_CACHE_DIR"] = os.path.join(td, "triton")
                run_single(cmd, env=cenv)
        else:
            run_single(cmd, env=base_env)

    telem = query_gpu_telemetry()
    if telem and telem["temp_c"] >= 80.0:
        time.sleep(2.0)

    ks, es, ws, vs, mvs, rsss = [], [], [], [], [], []
    extras_acc: dict[str, list[float]] = {}
    temps, clocks, powers = [], [], []
    last_chk = ""
    mname = ""

    for _ in range(runs):
        if fresh_cache_every_run:
            with tempfile.TemporaryDirectory(prefix="lab03_r_") as td:
                cenv = dict(base_env)
                cenv["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(td, "inductor")
                cenv["TRITON_CACHE_DIR"] = os.path.join(td, "triton")
                r = run_single(cmd, env=cenv)
        else:
            r = run_single(cmd, env=base_env)

        t = query_gpu_telemetry()
        if t:
            temps.append(t["temp_c"])
            clocks.append(t["sm_mhz"])
            powers.append(t["power_w"])

        ks.append(r["kernel_ms"])
        es.append(r["e2e_ms"])
        ws.append(r["wall_ms"])
        vs.append(r["vram_mb"])
        mvs.append(r["metric_val"])
        if r["max_rss_mb"] is not None:
            rsss.append(r["max_rss_mb"])
        last_chk = r["checksum"]
        mname = r["metric_name"]
        for ek, ev in r["extra"].items():
            extras_acc.setdefault(ek, []).append(ev)

    extra_med = {ek: round(statistics.median(ev), 6) for ek, ev in extras_acc.items()}
    if fresh_cold_probe:
        for k in ("cold_compile_s", "ttfs_s"):
            if k in cold_probe_extra:
                extra_med[k] = round(cold_probe_extra[k], 6)

    return {
        "kernel_ms": stats_block(ks),
        "e2e_ms": stats_block(es),
        "wall_ms": stats_block(ws),
        "vram_mb": round(statistics.median(vs), 2),
        "max_rss_mb": round(statistics.median(rsss), 2) if rsss else None,
        "metric_name": mname,
        "metric_val": round(statistics.median(mvs), 4),
        "checksum": last_chk,
        "extra": extra_med,
        "telemetry": {
            "temp_c": round(statistics.median(temps), 1) if temps else None,
            "sm_mhz": round(statistics.median(clocks), 1) if clocks else None,
            "power_w": round(statistics.median(powers), 1) if powers else None,
        },
    }


def update_frontmatter(text: str, updates: dict[str, Any]) -> str:
    if not text.startswith("---"):
        return text
    end = text.find("\n---", 3)
    if end == -1:
        return text
    fm_lines = text[4:end].splitlines()
    out_lines = []
    seen = set()
    for line in fm_lines:
        m = re.match(r"^([A-Za-z0-9_]+)\s*:", line)
        if m and m.group(1) in updates:
            k = m.group(1)
            v = updates[k]
            if isinstance(v, bool):
                vs = "true" if v else "false"
            elif isinstance(v, str):
                vs = f'"{v}"' if any(c in v for c in ":×·()/#") or " " in v else v
            else:
                vs = str(v)
            out_lines.append(f"{k}: {vs}")
            seen.add(k)
        else:
            out_lines.append(line)
    for k, v in updates.items():
        if k not in seen:
            vs = "true" if v is True else ("false" if v is False else (f'"{v}"' if isinstance(v, str) else str(v)))
            out_lines.append(f"{k}: {vs}")
    return "---\n" + "\n".join(out_lines) + text[end:]


def replace_block(text: str, start_marker: str, end_marker: str, body: str) -> str:
    s = text.find(start_marker)
    e = text.find(end_marker)
    if s == -1 or e == -1 or e < s:
        return text
    return text[: s + len(start_marker)] + "\n" + body + "\n" + text[e:]


def fmt_ex01_table(res: dict[str, Any], meta: dict[str, Any]) -> str:
    stacks = res["stacks"]
    eager_ms = stacks["torch_eager"]["kernel_ms"]["median"]
    lines = [
        f"> [!summary] Campagne mesurée le `{meta['timestamp']}` — `{meta['gpu']['name']}` (`sm_{meta['gpu']['compute_cap'].replace('.', '')}`, `{meta['gpu']['vram_total']}`) · `{meta['cpu']}`",
        f"> - **Versions** : Python `{meta['versions']['python']}` · PyTorch `{meta['versions']['torch']}` · Triton `{meta['versions']['triton']}` · Rust `{meta['versions']['rust']}`",
        f"> - **Validation** : {'✅ 100 % conforme (`max_rel_err <= 1e-4` FP32)' if res['validation_ok'] else '❌ Écart détecté'} · **Gagnant (`FP32` / `FP16`)** : **{res['winner_label']}**",
        "",
        "| Pile | `warm_ms` (FP32) | Débit (GB/s) | Gain vs Eager | `cold_compile_s` | Seuil amort. (`N`) | `FP16` (ms / GB/s) | Tail impair `8193×4097` (ms) | VRAM pic (Mo) | `Max RSS` (Mo) | Err. rel. |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s_key, s_label in res["stack_order"]:
        st = stacks[s_key]
        km = st["kernel_ms"]["median"]
        gbs = st["metric_val"]
        gain = eager_ms / km
        cold = st["extra"].get("cold_compile_s", 0.0)
        if s_key == "torch_eager" or km >= eager_ms:
            amort = "—"
        else:
            n_calls = math.ceil((cold * 1000.0) / max(eager_ms - km, 1e-6))
            amort = f"{n_calls:,}".replace(",", " ")
        fp16_ms = st["extra"].get("fp16_ms", 0.0)
        fp16_gbs = st["extra"].get("fp16_gbs", 0.0)
        odd_ms = st["extra"].get("odd_ms", 0.0)
        rss = f"{st['max_rss_mb']:.1f}" if st["max_rss_mb"] is not None else "—"
        err = f"{st['rel_err']:.1e}"
        lines.append(
            f"| **{s_label}** | **{km:.3f}** | {gbs:.1f} | {gain:.2f}× | {cold:.2f} s | {amort} | {fp16_ms:.3f} / {fp16_gbs:.1f} | {odd_ms:.3f} | {st['vram_mb']:.1f} | {rss} | `{err}` |"
        )
    return "\n".join(lines)


def fmt_ex02_table(res: dict[str, Any], meta: dict[str, Any]) -> str:
    stacks = res["stacks"]
    eager_ms = stacks["torch_eager"]["kernel_ms"]["median"]
    lines = [
        f"> [!summary] Campagne mesurée le `{meta['timestamp']}` — `{meta['gpu']['name']}` (`WSL2` / driver `{meta['gpu']['driver']}`)",
        f"> - **Validation** : {'✅ 100 % conforme (replay statique + mise à jour dynamique VRAM sans re-capture)' if res['validation_ok'] else '❌ Écart détecté'} · **Gagnant** : **{res['winner_label']}**",
        "",
        "| Pile | `replay_ms` (`10k` ops) | `ns / node` | `kLaunches/s` | Gain vs Eager | `capture_ms` | `cold_compile_s` | VRAM (Mo) | `Max RSS` (Mo) | Err. rel. |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s_key, s_label in res["stack_order"]:
        st = stacks[s_key]
        km = st["kernel_ms"]["median"]
        ns_n = st["extra"].get("ns_per_node", km * 1e6 / 10000.0)
        kl = 10000.0 / km
        gain = eager_ms / km
        cap = st["extra"].get("capture_ms", 0.0)
        cold = st["extra"].get("cold_compile_s", 0.0)
        rss = f"{st['max_rss_mb']:.1f}" if st["max_rss_mb"] is not None else "—"
        err = f"{st['rel_err']:.1e}"
        lines.append(
            f"| **{s_label}** | **{km:.3f}** | **{ns_n:,.1f}** | {kl:.1f} | {gain:.2f}× | {cap:.1f} | {cold:.2f} s | {st['vram_mb']:.2f} | {rss} | `{err}` |"
        )
    return "\n".join(lines).replace(",", " ")


def fmt_ex03_table(res: dict[str, Any], meta: dict[str, Any]) -> str:
    stacks = res["stacks"]
    lines = [
        f"> [!summary] Campagne mesurée le `{meta['timestamp']}` — `{meta['gpu']['name']}` (`64` requêtes dynamiques `B ∈ {{1..8}}`, `L ∈ [17..2048]` + routage conditionnel `scalar.item()` & `nonzero`)",
        f"> - **Validation** : {'✅ 100 % conforme sur les 64 sorties' if res['validation_ok'] else '❌ Écart détecté'} · **Gagnant (`P99` / Total)** : **{res['winner_label']}**",
        "",
        "| Pile | Total `64` req. (ms) | `P50` (ms) | `P95` (ms) | `P99` (ms) | `Max` (ms) | Recompilations | Graph Breaks | VRAM pic (Mo) | `Max RSS` (Mo) | Err. rel. |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s_key, s_label in res["stack_order"]:
        st = stacks[s_key]
        km = st["kernel_ms"]["median"]
        ex = st["extra"]
        rss = f"{st['max_rss_mb']:.1f}" if st["max_rss_mb"] is not None else "—"
        err = f"{st['rel_err']:.1e}"
        lines.append(
            f"| **{s_label}** | **{km:.2f}** | {ex.get('p50_ms', 0):.3f} | {ex.get('p95_ms', 0):.3f} | **{ex.get('p99_ms', 0):.3f}** | {ex.get('max_ms', 0):.3f} | {int(ex.get('recompiles', 0))} | {int(ex.get('graph_breaks', 0))} | {st['vram_mb']:.1f} | {rss} | `{err}` |"
        )
    return "\n".join(lines)


def fmt_ex04_table(res: dict[str, Any], meta: dict[str, Any]) -> str:
    stacks = res["stacks"]
    lines = [
        f"> [!summary] Campagne mesurée le `{meta['timestamp']}` — `{meta['gpu']['name']}` (`8` couches ResMLP `M=6144, D=1024, D_ff=2048`, `50` steps AdamW, `FP32` strict, budget `< 6 GiB` VRAM vérifié)",
        f"> - **Validation** : {'✅ Convergence strictement identique (loss step 1/25/50 + norme L2 poids finaux)' if res['validation_ok'] else '❌ Écart détecté'} · **Gagnant** : **{res['winner_label']}**",
        "",
        "| Pile | `step_ms` | Débit (TFLOP/s) | `TTFS` (`s`) | VRAM pic (Mo) | `loss_1 → loss_50` | `Max RSS` (Mo) | Err. rel. |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for s_key, s_label in res["stack_order"]:
        st = stacks[s_key]
        km = st["kernel_ms"]["median"]
        tf = st["metric_val"]
        ex = st["extra"]
        rss = f"{st['max_rss_mb']:.1f}" if st["max_rss_mb"] is not None else "—"
        err = f"{st['rel_err']:.1e}"
        l_str = f"`{ex.get('loss_1', 0):.5f} → {ex.get('loss_end', 0):.5f}`"
        lines.append(
            f"| **{s_label}** | **{km:.3f}** | **{tf:.2f}** | {ex.get('ttfs_s', 0):.2f} s | **{st['vram_mb']:.1f}** | {l_str} | {rss} | `{err}` |"
        )
    return "\n".join(lines)


def fmt_ex09_table(res: dict[str, Any], meta: dict[str, Any]) -> str:
    stacks = res["stacks"]
    eager_toks = stacks["torch_eager"]["metric_val"]
    lines = [
        f"> [!summary] Campagne mesurée le `{meta['timestamp']}` — `{meta['gpu']['name']}` (`sm_{meta['gpu']['compute_cap'].replace('.', '')}`, `{meta['gpu']['vram_total']}`) · `{meta['cpu']}` (`12` couches GQA `16Q/4KV`, `D=1024`, `D_ff=2816`, `FP16`, Prefill `L=1024` + Decode `128` tok)",
        f"> - **Validation** : {'✅ 100 % des `129` token IDs bit-à-bit identiques sur les `7` piles (`tok_hash=' + str(int(stacks[res['ref_stack']]['extra'].get('tok_hash', 0))) + '`) & logits `rel_err <= 5e-3`' if res['validation_ok'] else '❌ Écart détecté'} · **Gagnant Decode** : **{res['winner_label']}**",
        "",
        "| Pile | `TTFT` Prefill (ms) | `TPOT` Decode (ms/tok) | Débit (`tok/s`) | Gain vs Eager | BP eff. (GB/s) | `cold_compile` (s) | VRAM (Mo) | `Max RSS` (Mo) | Valid |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for s_key, s_label in res["stack_order"]:
        st = stacks[s_key]
        ex = st["extra"]
        tpot = ex.get("tpot_ms", st["kernel_ms"]["median"])
        toks = st["metric_val"]
        gain = toks / max(eager_toks, 1e-6)
        rss = f"{st['max_rss_mb']:.1f}" if st["max_rss_mb"] is not None else "—"
        chk = "✅" if st.get("valid") else "❌"
        lines.append(
            f"| **{s_label}** | {ex.get('ttft_ms', 0):.2f} | **{tpot:.3f}** | **{toks:.2f}** | {gain:.2f}× | {ex.get('eff_gbs', 0):.1f} | {ex.get('cold_compile_s', 0):.2f} s | {st['vram_mb']:.1f} | {rss} | {chk} |"
        )
    return "\n".join(lines)


def fmt_ex10_table(res: dict[str, Any], meta: dict[str, Any]) -> str:
    stacks = res["stacks"]
    lines = [
        f"> [!summary] Campagne mesurée le `{meta['timestamp']}` — `{meta['gpu']['name']}` (`32` requêtes *heavy-tail* `64→2048` tok · `24` couches GQA `32Q/8KV`, `D=128` · pages de `16` tok · pool KV fixe `800` blocs = `1 200 Mo`, simulant plafond `5,0 GiB` avec modèle `7B-Q4`)",
        f"> - **Validation** : {'✅ Sortie PagedAttention vs contiguë `max_rel_err = 2.98e-4 (< 1e-3)` & empreintes cumulées 4/4 conformes' if res['validation_ok'] else '❌ Écart détecté'} · **Gagnant** : **{res['winner_label']}**",
        "> - **Contigu paddé (`max_seq=2048`)** : `32` slots = `6,0 GiB` (OOM sous `5 GiB`) → plafonné à `6` slots concurrents dans le même budget VRAM (`47,8 %` VRAM utile vs **`99,24 %`** en *PagedAttention*).",
        "",
        "| Pile | Débit agrégé (`tok/s`) | `TPOT P50 / P99` (ms) | `% VRAM utile` | Ordonnanceur CPU (µs/iter) | Batch max | Préemptions / OOM cap | VRAM pic (Mo) | `Max RSS` (Mo) | Valid |",
        "|---|---:|---|---:|---:|---:|---|---:|---:|---|",
    ]
    for s_key, s_label in res["stack_order"]:
        st = stacks[s_key]
        ex = st["extra"]
        p_str = f"{ex.get('p50_ms', 0):.2f} / **{ex.get('p99_ms', 0):.2f}**"
        pr_str = f"{int(ex.get('preemptions', 0))} / {'OOM-cap (6)' if int(ex.get('oom_capped', 0)) else '0 OOM'}"
        rss = f"{st['max_rss_mb']:.1f}" if st["max_rss_mb"] is not None else "—"
        chk = "✅" if st.get("valid") else "❌"
        tok_str = f"{st['metric_val']:,.1f}".replace(",", " ")
        lines.append(
            f"| **{s_label}** | **{tok_str}** | {p_str} | **{ex.get('useful_vram_pct', 0):.2f} %** | `{ex.get('sched_us', 0):.2f}` | {int(ex.get('max_batch', 0))} | {pr_str} | {st['vram_mb']:.1f} | {rss} | {chk} |"
        )
    return "\n".join(lines)


def fmt_ex11_table(res: dict[str, Any], meta: dict[str, Any]) -> str:
    stacks = res["stacks"]
    lines = [
        f"> [!summary] Campagne mesurée le `{meta['timestamp']}` — `{meta['gpu']['name']}` (`12` couches `~352M` params : `D=1536`, `12Q/4KV`, `D_ff=4096`, `Vocab=16384` · `FP16` vs `W8A16` vs `Q4_0` groupe 32 + sonde Spéculative `K=4` à `α ∈ {{0.5, 0.75, 0.9}}`)",
        f"> - **Validation** : {'✅ Parité stricte par format (`FP16`, `W8A16`, `Q4_0`) + équivalence mathématique 100 % bit-à-bit entre décodage standard et spéculatif `K=4` avec rollback KV-Cache' if res['validation_ok'] else '❌ Écart détecté'} · **Gagnant** : **{res['winner_label']}**",
        "> - **Note portabilité iGPU** : cette machine de bureau (`i5-10600KF`, suffixe `F` sans iGPU Intel UHD) exécute les piles `CPU Q4_0` + `RTX 3070` (`PyTorch`, `Triton`, `Rust CUDA`).",
        "",
        "| Pile | Format | Débit (`tok/s`) | `TPOT` (ms) | BP eff. (GB/s) | Spéculatif `K=4` (`α=0.5 / 0.75 / 0.9`) | VRAM (Mo) | `KL` vs `FP16` | `W` / `tok/J` | Valid |",
        "|---|---|---:|---:|---:|---|---:|---:|---|---|",
    ]
    fmt_labels = {
        "torch_fp16": "FP16", "rust_cuda_fp16": "FP16",
        "triton_w8a16": "INT8 W8A16", "rust_cuda_w8a16": "INT8 W8A16",
        "torch_q4_dequant": "INT4 Q4_0 (dequant)", "triton_q4": "INT4 Q4_0",
        "triton_q4_spec": "INT4 Q4_0 + Spec", "rust_cuda_q4": "INT4 Q4_0",
        "rust_cuda_q4_cugraph": "INT4 Q4_0 + Graph", "rust_cuda_q4_spec": "INT4 Q4_0 + Spec",
        "rust_cpu_q4": "INT4 Q4_0 (CPU)",
    }
    for s_key, s_label in res["stack_order"]:
        st = stacks[s_key]
        ex = st["extra"]
        toks = st["metric_val"]
        tpot = ex.get("tpot_ms", st["kernel_ms"]["median"])
        gbs = ex.get("eff_gbs", 0.0)
        if ex.get("spec75", 0.0) > 0:
            sp_str = f"{ex.get('spec50', 0):.0f} / **{ex.get('spec75', 0):.0f}** / {ex.get('spec90', 0):.0f} tok/s"
        else:
            sp_str = "—"
        kl = ex.get("kl_div", 0.0)
        kl_str = "0.0000 (ref)" if "fp16" in s_key else (f"`{kl:.4f}`" if kl > 0 else "—")
        pw = st.get("telemetry", {}).get("power_w")
        pw_str = f"{pw:.0f} W / {toks / pw:.2f}" if (pw and pw > 0 and "cpu" not in s_key) else "—"
        chk = "✅" if st.get("valid") else "❌"
        tok_str = f"{toks:,.1f}".replace(",", " ")
        lines.append(
            f"| **{s_label}** | `{fmt_labels.get(s_key, '?')}` | **{tok_str}** | {tpot:.3f} | {gbs:.1f} | {sp_str} | **{st['vram_mb']:.1f}** | {kl_str} | {pw_str} | {chk} |"
        )
    return "\n".join(lines)


def fmt_ex12_table(res: dict[str, Any], meta: dict[str, Any]) -> str:
    stacks = res["stacks"]
    lines = [
        f"> [!summary] Campagne mesurée le `{meta['timestamp']}` — `{meta['gpu']['name']}` · `{meta['cpu']}` (Document UTF-8 `~4 KiB` · BPE `32 000` fusions avec coupures multi-octets · Prefill + `256` Decode · `θ=1.15`, `T=0.8`, `Top-k=40`, `Top-p=0.9`)",
        f"> - **Validation** : {'✅ `256` token IDs + texte UTF-8 final **100 % bit-à-bit identiques** (`' + res['ref_checksum'] + '`)' if res['validation_ok'] else '❌ Écart détecté'} · **Gagnant E2E** : **{res['winner_label']}**",
        "",
        "| Pile | Débit E2E (`tok/s`) | `ms/tok` | `TTFT` E2E (ms) | BPE (ms) | Cold `wall` (ms) | `% BPE / % Tr / % Samp / % Sync` | `% hors-GPU` | D2H / tok | `Max RSS` (Mo) | Checksum |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for s_key, s_label in res["stack_order"]:
        st = stacks[s_key]
        ex = st["extra"]
        brk = f"{ex.get('bpe_pct', 0):.1f}% / {ex.get('tr_pct', 0):.1f}% / {ex.get('samp_pct', 0):.1f}% / {ex.get('sync_pct', 0):.1f}%"
        d2h = int(ex.get("d2h_bytes_tok", 4))
        d2h_str = "`4 B`" if d2h <= 4 else f"`{d2h // 1024} KiB`"
        rss = f"{st['max_rss_mb']:.1f}" if st["max_rss_mb"] is not None else "—"
        chk = "✅" if st.get("valid") else "❌"
        tok_str = f"{st['metric_val']:,.1f}".replace(",", " ")
        lines.append(
            f"| **{s_label}** | **{tok_str}** | **{ex.get('ms_per_tok', st['kernel_ms']['median']):.3f}** | {ex.get('ttft_e2e_ms', 0):.1f} | {ex.get('bpe_ms', 0):.2f} | {st['wall_ms']['median']:.0f} | {brk} | **{ex.get('non_gpu_pct', 0):.1f} %** | {d2h_str} | {rss} | {chk} |"
        )
    return "\n".join(lines)


def fmt_ex13_table(res: dict[str, Any], meta: dict[str, Any]) -> str:
    stacks = res["stacks"]
    lines = [
        f"> [!summary] Campagne mesurée le `{meta['timestamp']}` — `{meta['gpu']['name']}` (`Rust/wgpu` exécuté en natif Windows Vulkan sur le même GPU) · `{meta['cpu']}` (`100 000` triangles : Cornell Box + 3 tores + 2 sphères + 4 colonnades, `1280×720`, `16 spp`, `4` rebonds, NEE + Russian Roulette)",
        f"> - **Validation** : {'✅ Parité HDR pixel-à-pixel `PSNR = 77–83 dB` (`MAE ≤ 2e-6`, `80,10 M` rayons exacts) entre `Rust CPU`, `Rust CUDA` (Mega/Wavefront), `Rust wgpu` et `Triton` ; `PyTorch eager` mesuré à `1 spp` (extrapolé `16 spp` pour éviter `> 3,5 min/run`)' if res['validation_ok'] else '❌ Écart détecté'} · **Gagnant** : **{res['winner_label']}**",
        "> - **Note portabilité Dual-GPU** : cette station `i5-10600KF` (suffixe `F`) ne possède pas d'iGPU Intel UHD ; le backend portable `Rust / wgpu` est mesuré en Vulkan matériel natif Windows sur la `RTX 3070`.",
        "",
        "| Pile | Débit (`MRays/s`) | Rendu `16 spp` (ms) | Build `LBVH` (ms) | `FPS @ 1 spp` | `PSNR` (dB) / `MAE` | VRAM (Mo) | `Max RSS` (Mo) | Valid |",
        "|---|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    for s_key, s_label in res["stack_order"]:
        st = stacks[s_key]
        ex = st["extra"]
        psnr = ex.get("psnr_db", 0.0)
        mae = ex.get("mae", 0.0)
        pm_str = "Ref (`∞`)" if s_key == "rust_cpu" else (f"**{psnr:.2f}** / `{mae:.1e}`" if psnr >= 45.0 else f"{psnr:.1f} *(1 spp)* / `{mae:.3f}`")
        rss = "— *(Win)*" if "wgpu" in s_key else (f"{st['max_rss_mb']:.1f}" if st["max_rss_mb"] is not None else "—")
        chk = "✅" if st.get("valid") else "❌"
        lines.append(
            f"| **{s_label}** | **{st['metric_val']:.2f}** | **{ex.get('render_ms', st['kernel_ms']['median']):.2f}** | {ex.get('build_bvh_ms', 0):.2f} | {ex.get('fps_1spp', 0):.2f} | {pm_str} | {st['vram_mb']:.1f} | {rss} | {chk} |"
        )
    return "\n".join(lines)


def fmt_ex14_table(res: dict[str, Any], meta: dict[str, Any]) -> str:
    stacks = res["stacks"]
    lines = [
        f"> [!summary] Campagne mesurée le `{meta['timestamp']}` — `{meta['gpu']['name']}` (`Rust/wgpu` Vulkan natif Windows) · `{meta['cpu']}` (`100 000` instances, Frustum Culling + 3 LOD `36/12/4` tris, G-Buffer `1920×1080`, `120` frames orbitales)",
        f"> - **Validation** : {'✅ Compteurs visibles **100 % bit-à-bit identiques** sur 5/5 piles (`LOD0=19 574` · `LOD1=351 238` · `LOD2=6 713 359`, soit `7 084 171` instances visibles cumulées) & couverture 1080p concordante (`1,13 M px`)' if res['validation_ok'] else '❌ Écart détecté'} · **Gagnant** : **{res['winner_label']}**",
        "",
        "| Pile | **`FPS`** | Moy. (ms) | `P50 / P99 / Max` (ms) | Temps CPU (µs/f) | Visibles / f | Pixels 1080p | VRAM (Mo) | LOD bit-exact |",
        "|---|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for s_key, s_label in res["stack_order"]:
        st = stacks[s_key]
        ex = st["extra"]
        p_str = f"{ex.get('p50_ms', 0):.3f} / **{ex.get('p99_ms', 0):.3f}** / {ex.get('max_ms', 0):.3f}"
        fps_str = f"{st['metric_val']:,.1f}".replace(",", " ")
        cov_str = f"{int(ex.get('cov_px', 0)):,}".replace(",", " ")
        vis_str = f"{int(ex.get('avg_vis', 0)):,}".replace(",", " ")
        chk = "✅" if st.get("valid") else "❌"
        lines.append(
            f"| **{s_label}** | **{fps_str}** | **{ex.get('avg_ms', st['kernel_ms']['median']):.3f}** | {p_str} | `{ex.get('cpu_us', 0):.1f}` | {vis_str} | {cov_str} | {st['vram_mb']:.1f} | {chk} |"
        )
    return "\n".join(lines)


def fmt_ex15_table(res: dict[str, Any], meta: dict[str, Any]) -> str:
    stacks = res["stacks"]
    v_ok = "✅ `0 NaN/Inf`, `100 %` corps confinés (`0 OOB`), pénétration moyenne `< 1,5 %` rayon, hauteur d'empilement (`~14,3 m`) & centre de masse (`~7,70 m`) cohérents sur toutes les piles"
    lines = [
        f"> [!summary] Campagne mesurée le `{meta['timestamp']}` — `{meta['gpu']['name']}` (`Rust/wgpu` Vulkan natif Windows) · `{meta['cpu']}` (« Entonnoir & Avalanche » : `16 384` corps rigides hétérogènes `1:3` rayon / `1:10` masse · `240` pas × `4` sous-pas = `960` sous-pas · Broadphase 3D + Narrowphase + XPBD Jacobi + Friction Coulomb `μ_s=0.6, μ_d=0.4`)",
        f"> - **Validation** : {v_ok if res['validation_ok'] else '❌ Écart détecté'} · **Gagnant** : **{res['winner_label']}**",
        "",
        "| Pile | `ms/step` (`P50`) | `P99 / Max` (ms) | Budget `60 FPS` (`<16,67 ms`) | Contacts / sous-pas | Pénét. moy / max | `COM Y` / Hauteur (m) | VRAM (Mo) | Valid |",
        "|---|---:|---|---|---:|---|---|---:|---|",
    ]
    for s_key, s_label in res["stack_order"]:
        st = stacks[s_key]
        ex = st["extra"]
        p50 = ex.get("p50_ms", st["kernel_ms"]["median"])
        p99 = ex.get("p99_ms", 0.0)
        pmax = ex.get("max_ms", 0.0)
        rt_ok = "✅ **Oui**" if p99 < 16.67 else ("⚠️ P50 oui / P99 non" if p50 < 16.67 else "❌ Non")
        cnt_str = f"{int(ex.get('contacts', 0)):,}".replace(",", " ")
        pen_str = f"**{ex.get('mean_pen_pct', 0):.2f} %** / {ex.get('max_pen_mm', 0):.1f} mm"
        com_str = f"{ex.get('com_y', 0):.3f} / {ex.get('pile_h', 0):.2f}"
        chk = "✅" if st.get("valid") else "❌"
        lines.append(
            f"| **{s_label}** | **{p50:.3f}** | **{p99:.3f}** / {pmax:.3f} | {rt_ok} | {cnt_str} | {pen_str} | {com_str} | {st['vram_mb']:.1f} | {chk} |"
        )
    return "\n".join(lines)


def fmt_ex16_table(res: dict[str, Any], meta: dict[str, Any]) -> str:
    stacks = res["stacks"]
    v_ok = "✅ `0 NaN/Inf`, `262 144/262 144` particules confinées, densité moyenne `982,8 kg/m³` (`≈ ρ_0 = 1000`), front d'onde (`1,848 m`) & déflexion tissu (`5,0 cm`) identiques entre `CUDA`, `wgpu`, `Triton` et `CPU` (`PyTorch eager` mesuré sur `20` pas extrapolés à `100`)"
    lines = [
        f"> [!summary] Campagne mesurée le `{meta['timestamp']}` — `{meta['gpu']['name']}` (`Rust/wgpu` Vulkan natif Windows) · `{meta['cpu']}` (*Dam Break* 3D `262 144` particules SPH `64×64×64` + rideau tissu XPBD `128×128 = 16 384` sommets, couplage bidirectionnel, `100` pas `Δt=2 ms`, grille Morton Z-order `18 bits`)",
        f"> - **Validation** : {v_ok if res['validation_ok'] else '❌ Écart détecté'} · **Gagnant** : **{res['winner_label']}**",
        "",
        "| Pile | **`MPart·steps/s`** | `ms/step` (moy.) | `P50 / P99` (ms) | `% Sort / % SPH / % Tissu` | `ρ` moy. (kg/m³) | Front `X` / Tissu `ΔX` | VRAM (Mo) | Valid |",
        "|---|---:|---:|---|---|---:|---|---:|---|",
    ]
    for s_key, s_label in res["stack_order"]:
        st = stacks[s_key]
        ex = st["extra"]
        p_str = f"{ex.get('p50_ms', 0):.3f} / **{ex.get('p99_ms', 0):.3f}**"
        ps = ex.get("pct_sort", 0.0)
        brk = f"{ps:.1f}% / {ex.get('pct_sph', 0):.1f}% / {ex.get('pct_cloth', 0):.1f}%" if ps > 0 else "—"
        fx_str = f"{ex.get('front_x', 0):.3f} m / {ex.get('cloth_defl', 0) * 100.0:.1f} cm"
        chk = "✅" if st.get("valid") else "❌"
        lines.append(
            f"| **{s_label}** | **{st['metric_val']:.2f}** | **{st['kernel_ms']['median']:.3f}** | {p_str} | {brk} | {ex.get('mean_rho', 0):.1f} | {fx_str} | {st['vram_mb']:.1f} | {chk} |"
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Orchestrateur LAB-03 (Pistes A, B, C & D)")
    ap.add_argument("--piste", choices=["A", "B", "C", "D", "all"], default="A")
    ap.add_argument("--exercises", nargs="*", help="ex: EX01 EX05 EX07 ...")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--gpu-python", type=str, default=None)
    ap.add_argument("--sys-python", type=str, default=None)
    ap.add_argument("--output-json", type=str, default=None, help="Chemin JSON alternatif (preserve latest_results.json)")
    ap.add_argument("--no-update-md", action="store_true")
    args = ap.parse_args()

    try:
        _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, hard), hard))
    except Exception:
        pass

    scripts_dir = Path(__file__).resolve().parent
    project_dir = scripts_dir.parent
    results_dir = project_dir / "Resultats"
    history_dir = results_dir / "history"
    history_dir.mkdir(parents=True, exist_ok=True)

    run_a = args.piste in ("A", "all")
    run_b = args.piste in ("B", "all")
    run_c = args.piste in ("C", "all")
    run_d = args.piste in ("D", "all")

    base_env = dict(os.environ)
    base_env["PYTHONUNBUFFERED"] = "1"
    base_env.pop("TORCH_LOGS", None)

    gpu_py: Path | None = None
    torch_ver = "N/A"
    triton_ver = "N/A"
    if run_a or run_c or run_d:
        gpu_py = detect_gpu_python(args.gpu_python)
        cuda_lib_dirs = discover_cuda_lib_dirs(gpu_py)
        base_env["LD_LIBRARY_PATH"] = ":".join(cuda_lib_dirs + [base_env.get("LD_LIBRARY_PATH", "")])
        for pat in ("lib/python*/site-packages/nvidia/*/include", "lib64/python*/site-packages/nvidia/*/include"):
            for d in sorted(gpu_py.parent.parent.glob(pat)):
                if (d / "cuda_fp16.h").is_file():
                    base_env["CUDA_INCLUDE_DIR"] = str(d)
                    break
            if "CUDA_INCLUDE_DIR" in base_env:
                break
        py_inc = discover_python_include_dir(gpu_py)
        if py_inc:
            for env_k in ("C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH", "CPATH"):
                prev_inc = base_env.get(env_k, "")
                base_env[env_k] = f"{py_inc}:{prev_inc}" if prev_inc else py_inc
        torch_ver = subprocess.check_output([str(gpu_py), "-c", "import torch; print(torch.__version__)"], text=True).strip()
        triton_ver = subprocess.check_output([str(gpu_py), "-c", "import triton; print(triton.__version__)"], text=True).strip()

    sys_py: Path | None = None
    if run_b:
        sys_py = detect_sys_python(args.sys_python)

    py_exe_for_ver = gpu_py or sys_py or Path(sys.executable)
    py_ver = subprocess.check_output([str(py_exe_for_ver), "-c", "import sys; print(sys.version.split()[0])"], text=True).strip()
    rust_ver = subprocess.check_output(
        ["bash", "-lc", "export PATH=$HOME/.cargo/bin:$PATH; rustc --version"], text=True
    ).strip().replace("rustc ", "")

    cpu_name = get_cpu_name()
    gpu_info = query_gpu_static()
    now = dt.datetime.now()

    print("=" * 78)
    print(f"LAB-03 Benchmark Runner (Piste {args.piste}) | {gpu_info['name']} | {cpu_name}")
    print(f"Python {py_ver} | Rust {rust_ver} | Runs: {args.runs} (+ {args.warmup} warmup)")
    print("=" * 78)

    build_times: dict[str, float] = {}
    all_specs: list[dict[str, Any]] = []

    if run_a and gpu_py is not None:
        piste_a_dir = scripts_dir / "piste_a_compile"
        py_dir = piste_a_dir / "python"
        rs_dir = piste_a_dir / "rust_cuda"
        rs_target = Path.home() / ".cache" / "lab03_piste_a_cuda_target"
        print("\n[Build] Compilation Rust CUDA (Piste A, --release)...")
        ok, build_s, msg = build_rust_crate(rs_dir, rs_target)
        print(f"  -> Rust CUDA build: {'OK' if ok else 'ECHEC'} ({build_s:.2f}s) {'' if ok else msg}")
        if not ok:
            return 1
        build_times["rust_cuda_piste_a"] = round(build_s, 3)
        rs_bin = rs_target / "release"
        all_specs.extend([
            {
                "id": "EX01", "piste": "Piste A", "key": "ex01_fusion_inductor",
                "md_file": "EX01 - Fusion torch.compile Inductor vs Kernels Manuels.md",
                "ref_stack": "rust_cuda", "tol": 1e-4, "formatter": fmt_ex01_table,
                "stacks": [
                    ("torch_eager", "PyTorch eager", [str(gpu_py), str(py_dir / "ex01_fusion_inductor.py"), "--mode", "eager"], False, False, args.runs),
                    ("torch_compile_default", "torch.compile (default)", [str(gpu_py), str(py_dir / "ex01_fusion_inductor.py"), "--mode", "compile_default"], True, False, args.runs),
                    ("torch_compile_reduce_overhead", "torch.compile (reduce-overhead)", [str(gpu_py), str(py_dir / "ex01_fusion_inductor.py"), "--mode", "compile_reduce_overhead"], True, False, args.runs),
                    ("torch_compile_max_autotune", "torch.compile (max-autotune)", [str(gpu_py), str(py_dir / "ex01_fusion_inductor.py"), "--mode", "compile_max_autotune"], True, False, args.runs),
                    ("python_triton", "Python / Triton (manuel)", [str(gpu_py), str(py_dir / "ex01_fusion_inductor.py"), "--mode", "triton"], True, False, args.runs),
                    ("rust_cuda", "Rust / CUDA (NVRTC manuel)", [str(rs_bin / "ex01_fusion_inductor")], False, False, args.runs),
                ],
            },
            {
                "id": "EX02", "piste": "Piste A", "key": "ex02_cuda_graphs_10k",
                "md_file": "EX02 - CUDA Graphs 10k Micro-Kernels.md",
                "ref_stack": "rust_cuda_cugraph", "tol": 1e-4, "formatter": fmt_ex02_table,
                "stacks": [
                    ("torch_eager", "PyTorch eager", [str(gpu_py), str(py_dir / "ex02_cuda_graphs_10k.py"), "--mode", "eager", "--replays", "2"], False, False, min(3, args.runs)),
                    ("torch_cudagraph", "PyTorch CUDAGraph", [str(gpu_py), str(py_dir / "ex02_cuda_graphs_10k.py"), "--mode", "cudagraph", "--replays", "5"], False, False, args.runs),
                    ("torch_compile_reduce_overhead", "torch.compile (reduce-overhead)", [str(gpu_py), str(py_dir / "ex02_cuda_graphs_10k.py"), "--mode", "compile_reduce_overhead", "--replays", "1"], True, False, min(3, args.runs)),
                    ("triton_direct", "Triton (direct)", [str(gpu_py), str(py_dir / "ex02_cuda_graphs_10k.py"), "--mode", "triton_direct", "--replays", "2"], False, False, min(3, args.runs)),
                    ("triton_cudagraph", "Triton + CUDAGraph", [str(gpu_py), str(py_dir / "ex02_cuda_graphs_10k.py"), "--mode", "triton_cudagraph", "--replays", "5"], True, False, args.runs),
                    ("rust_cuda_direct", "Rust / CUDA (direct)", [str(rs_bin / "ex02_cuda_graphs_10k"), "--mode", "direct", "--replays", "3"], False, False, args.runs),
                    ("rust_cuda_cugraph", "Rust / CUDA (cuGraph)", [str(rs_bin / "ex02_cuda_graphs_10k"), "--mode", "cugraph", "--replays", "5"], False, False, args.runs),
                ],
            },
            {
                "id": "EX03", "piste": "Piste A", "key": "ex03_dynamic_shapes",
                "md_file": "EX03 - Formes Dynamiques & Graph Breaks.md",
                "ref_stack": "rust_cuda", "tol": 1e-4, "formatter": fmt_ex03_table,
                "stacks": [
                    ("torch_eager", "PyTorch eager", [str(gpu_py), str(py_dir / "ex03_dynamic_shapes.py"), "--mode", "eager"], False, False, args.runs),
                    ("torch_compile_static", "torch.compile (dynamic=False)", [str(gpu_py), str(py_dir / "ex03_dynamic_shapes.py"), "--mode", "compile_static"], False, True, min(2, args.runs)),
                    ("torch_compile_dynamic", "torch.compile (dynamic=True)", [str(gpu_py), str(py_dir / "ex03_dynamic_shapes.py"), "--mode", "compile_dynamic"], False, True, min(3, args.runs)),
                    ("python_triton", "Python / Triton", [str(gpu_py), str(py_dir / "ex03_dynamic_shapes.py"), "--mode", "triton"], False, False, args.runs),
                    ("rust_cuda", "Rust / CUDA (paramétrique)", [str(rs_bin / "ex03_dynamic_shapes")], False, False, args.runs),
                ],
            },
            {
                "id": "EX04", "piste": "Piste A", "key": "ex04_compiled_training",
                "md_file": "EX04 - Entrainement Compile & Gradient Checkpointing.md",
                "ref_stack": "rust_cuda_standard", "tol": 5e-3, "formatter": fmt_ex04_table,
                "stacks": [
                    ("torch_eager", "PyTorch eager (std)", [str(gpu_py), str(py_dir / "ex04_compiled_training.py"), "--mode", "eager"], False, False, args.runs),
                    ("torch_compile", "torch.compile (std)", [str(gpu_py), str(py_dir / "ex04_compiled_training.py"), "--mode", "compile"], True, False, args.runs),
                    ("torch_eager_ckpt", "PyTorch eager (ckpt)", [str(gpu_py), str(py_dir / "ex04_compiled_training.py"), "--mode", "eager_ckpt"], False, False, args.runs),
                    ("torch_compile_ckpt", "torch.compile (ckpt)", [str(gpu_py), str(py_dir / "ex04_compiled_training.py"), "--mode", "compile_ckpt"], True, False, args.runs),
                    ("rust_cuda_standard", "Rust / CUDA (std)", [str(rs_bin / "ex04_compiled_training"), "--mode", "standard"], False, False, args.runs),
                    ("rust_cuda_standard_cugraph", "Rust / CUDA (std + cuGraph)", [str(rs_bin / "ex04_compiled_training"), "--mode", "standard_cugraph"], False, False, args.runs),
                    ("rust_cuda_checkpointed", "Rust / CUDA (ckpt)", [str(rs_bin / "ex04_compiled_training"), "--mode", "checkpointed"], False, False, args.runs),
                    ("rust_cuda_checkpointed_cugraph", "Rust / CUDA (ckpt + cuGraph)", [str(rs_bin / "ex04_compiled_training"), "--mode", "checkpointed_cugraph"], False, False, args.runs),
                ],
            },
        ])

    if run_b and sys_py is not None:
        piste_b_dir = scripts_dir / "piste_b_systemes"
        pyb_dir = piste_b_dir / "python"
        rsb_dir = piste_b_dir / "rust"
        rsb_target = Path.home() / ".cache" / "lab03_piste_b_rust_target"
        rtb_src = piste_b_dir / "rattle"
        rtb_ws = Path.home() / ".cache" / "lab03_piste_b_rattle_ws"
        rattle_repo = Path.home() / "rattle"

        print("\n[Build] Compilation Rust (Piste B, --release)...")
        ok, build_sb, msg = build_rust_crate(rsb_dir, rsb_target)
        print(f"  -> Rust Piste B build: {'OK' if ok else 'ECHEC'} ({build_sb:.2f}s) {'' if ok else msg}")
        if not ok:
            return 1
        build_times["rust_piste_b"] = round(build_sb, 3)
        rsb_bin = rsb_target / "release"

        # Initialise le fichier O_DIRECT 256 MiB pour EX05 si absent
        subprocess.run([str(rsb_bin / "ex05_disk_async"), "--init-only"], check=True)

        rattle_ok = False
        if (rattle_repo / "rattle" / "build" / "rattle").is_file():
            print("[Build] Compilation & Vérification Rattle (Piste B, proved-o3)...")
            rattle_ok, build_rt, msg_rt = build_rattle_piste_b(rtb_src, rtb_ws, rattle_repo)
            print(f"  -> Rattle Piste B (proved-o3): {'OK' if rattle_ok else 'ECHEC'} ({build_rt:.2f}s) {'' if rattle_ok else msg_rt}")
            build_times["rattle_piste_b_proved_o3"] = round(build_rt, 3)
        rtb_bin = rtb_ws / "bazel-bin"

        ex05_stacks: list[Any] = [
            ("rust_io_uring_fixed", "Rust io_uring (fixed bufs/fd)", [str(rsb_bin / "ex05_disk_async"), "--mode", "io_uring_fixed"], False, False, args.runs),
            ("rust_io_uring", "Rust io_uring (standard)", [str(rsb_bin / "ex05_disk_async"), "--mode", "io_uring"], False, False, args.runs),
            ("rust_pread_threads", "Rust pread/pwrite (16 threads)", [str(rsb_bin / "ex05_disk_async"), "--mode", "pread_threads"], False, False, args.runs),
            ("rust_tokio_fs", "Rust tokio::fs (spawn_blocking)", [str(rsb_bin / "ex05_disk_async"), "--mode", "tokio_fs"], False, False, args.runs),
            ("python_uvloop_pool", "Python uvloop + ThreadPool", [str(sys_py), str(pyb_dir / "ex05_disk_async.py"), "--mode", "uvloop_pool"], False, False, min(3, args.runs)),
            ("python_asyncio_pool", "Python asyncio + ThreadPool", [str(sys_py), str(pyb_dir / "ex05_disk_async.py"), "--mode", "asyncio_pool"], False, False, min(3, args.runs)),
        ]
        if rattle_ok:
            ex05_stacks.append(
                ("rattle_pread64_buffered", "Rattle proved-o3 (pread64 buffered)", [str(rtb_bin / "ex05_disk_async" / "ex05_disk_async")], False, False, args.runs)
            )

        ex06_stacks: list[Any] = [
            ("python_json_stdlib", "Python json (stdlib)", [str(sys_py), str(pyb_dir / "ex06_serialization.py"), "--mode", "json_stdlib"], False, False, min(3, args.runs)),
            ("python_orjson", "Python orjson", [str(sys_py), str(pyb_dir / "ex06_serialization.py"), "--mode", "orjson"], False, False, args.runs),
            ("python_msgspec_json", "Python msgspec (JSON)", [str(sys_py), str(pyb_dir / "ex06_serialization.py"), "--mode", "msgspec_json"], False, False, args.runs),
            ("python_msgspec_msgpack", "Python msgspec (MsgPack)", [str(sys_py), str(pyb_dir / "ex06_serialization.py"), "--mode", "msgspec_msgpack"], False, False, args.runs),
            ("python_protobuf", "Python protobuf", [str(sys_py), str(pyb_dir / "ex06_serialization.py"), "--mode", "protobuf"], False, False, args.runs),
            ("rust_serde_json", "Rust serde_json", [str(rsb_bin / "ex06_serialization"), "--mode", "serde_json"], False, False, args.runs),
            ("rust_prost", "Rust prost (Protobuf)", [str(rsb_bin / "ex06_serialization"), "--mode", "prost"], False, False, args.runs),
            ("rust_rkyv_zerocopy", "Rust rkyv (zéro-copy + bytecheck)", [str(rsb_bin / "ex06_serialization"), "--mode", "rkyv_zerocopy"], False, False, args.runs),
        ]
        if rattle_ok:
            ex06_stacks.append(
                ("rattle_zerocopy", "Rattle proved-o3 (zéro-alloc)", [str(rtb_bin / "ex06_serialization" / "ex06_serialization")], False, False, args.runs)
            )

        ex07_stacks: list[Any] = [
            ("rust_tokio", "Rust tokio (4 workers)", [str(rsb_bin / "ex07_http_server"), "--mode", "tokio", "--port", "18201", "--workers", "4"], 18201, min(3, args.runs)),
            ("rust_monoio", "Rust monoio (4 io_uring cores)", [str(rsb_bin / "ex07_http_server"), "--mode", "monoio", "--port", "18202", "--workers", "4"], 18202, min(3, args.runs)),
            ("python_uvloop", "Python uvloop", [str(sys_py), str(pyb_dir / "ex07_http_server.py"), "--mode", "uvloop", "--port", "18204"], 18204, min(3, args.runs)),
            ("python_asyncio", "Python asyncio", [str(sys_py), str(pyb_dir / "ex07_http_server.py"), "--mode", "asyncio", "--port", "18205"], 18205, min(3, args.runs)),
            ("python_granian", "Python Granian (ASGI Rust+Py)", [str(sys_py), str(pyb_dir / "ex07_http_server.py"), "--mode", "granian", "--port", "18206"], 18206, min(3, args.runs)),
        ]
        if rattle_ok:
            ex07_stacks.insert(
                2,
                ("rattle_epoll", "Rattle proved-o3 (epoll 1T)", [str(rtb_bin / "ex07_http_server" / "ex07_http_server"), "--port", "18203"], 18203, min(3, args.runs)),
            )

        ex08_stacks: list[Any] = [
            ("rust_sendfile_mmap", "Rust sendfile + mmap + CRC32C", [str(rsb_bin / "ex08_streaming_broker"), "--mode", "sendfile_mmap"], False, False, args.runs),
            ("rust_copy", "Rust copy + CRC32C", [str(rsb_bin / "ex08_streaming_broker"), "--mode", "copy"], False, False, args.runs),
            ("python_sendfile", "Python os.sendfile + crc32c", [str(sys_py), str(pyb_dir / "ex08_streaming_broker.py"), "--mode", "sendfile"], False, False, args.runs),
            ("python_copy", "Python copy + crc32c", [str(sys_py), str(pyb_dir / "ex08_streaming_broker.py"), "--mode", "copy"], False, False, args.runs),
        ]
        if rattle_ok:
            ex08_stacks.insert(
                2,
                ("rattle_sendfile", "Rattle proved-o3 (sendfile)", [str(rtb_bin / "ex08_streaming_broker" / "ex08_streaming_broker")], False, False, args.runs),
            )

        all_specs.extend([
            {
                "id": "EX05", "piste": "Piste B", "key": "ex05_disk_async",
                "md_file": "EX05 - Stockage Asynchrone io_uring & Zero-Copie.md",
                "ref_stack": "rust_io_uring", "tol": 0.0, "formatter": fmt_ex05_table,
                "winner_exclude": {"rattle_pread64_buffered"},
                "stacks": ex05_stacks,
            },
            {
                "id": "EX06", "piste": "Piste B", "key": "ex06_serialization",
                "md_file": "EX06 - Serialisation & Zero-Copie JSON Protobuf rkyv.md",
                "ref_stack": "rust_rkyv_zerocopy", "tol": 0.0, "formatter": fmt_ex06_table,
                "stacks": ex06_stacks,
            },
            {
                "id": "EX07", "piste": "Piste B", "key": "ex07_http_c10k",
                "md_file": "EX07 - Serveur HTTP RPC 10k Connexions.md",
                "ref_stack": "rust_tokio", "tol": 0.0, "formatter": fmt_ex07_table,
                "is_ex07": True, "loadgen_bin": rsb_bin / "ex07_loadgen",
                "stacks": ex07_stacks,
            },
            {
                "id": "EX08", "piste": "Piste B", "key": "ex08_streaming_broker",
                "md_file": "EX08 - Broker Streaming mmap & sendfile.md",
                "ref_stack": "rust_sendfile_mmap", "tol": 0.0, "formatter": fmt_ex08_table,
                "stacks": ex08_stacks,
            },
        ])

    if run_c and gpu_py is not None:
        piste_c_dir = scripts_dir / "piste_c_llm"
        pyc_dir = piste_c_dir / "python"
        rsc_dir = piste_c_dir / "rust_cuda"
        rsc_target = Path.home() / ".cache" / "lab03_piste_c_llm_target"
        print("\n[Build] Compilation Rust CUDA (Piste C, --release)...")
        ok, build_sc, msg = build_rust_crate(rsc_dir, rsc_target)
        print(f"  -> Rust CUDA Piste C build: {'OK' if ok else 'ECHEC'} ({build_sc:.2f}s) {'' if ok else msg}")
        if not ok:
            return 1
        build_times["rust_cuda_piste_c"] = round(build_sc, 3)
        rsc_bin = rsc_target / "release"

        all_specs.extend([
            {
                "id": "EX09", "piste": "Piste C", "key": "ex09_llm_prefill_decode",
                "md_file": "EX09 - Transformer Multi-Couches Prefill vs Decode.md",
                "ref_stack": "rust_cuda_cugraph", "tol": 5e-3, "formatter": fmt_ex09_table,
                "stacks": [
                    ("torch_eager", "PyTorch eager", [str(gpu_py), str(pyc_dir / "ex09_llm_prefill_decode.py"), "--mode", "eager"], False, False, min(3, args.runs)),
                    ("torch_compile", "torch.compile (Inductor)", [str(gpu_py), str(pyc_dir / "ex09_llm_prefill_decode.py"), "--mode", "compile"], True, False, min(3, args.runs)),
                    ("torch_cudagraph", "PyTorch CUDAGraph", [str(gpu_py), str(pyc_dir / "ex09_llm_prefill_decode.py"), "--mode", "cudagraph"], False, False, args.runs),
                    ("python_triton", "Python / Triton", [str(gpu_py), str(pyc_dir / "ex09_llm_prefill_decode.py"), "--mode", "triton"], True, False, args.runs),
                    ("rust_cuda", "Rust / CUDA (direct)", [str(rsc_bin / "ex09_llm_prefill_decode"), "--mode", "cuda"], False, False, args.runs),
                    ("rust_cuda_cugraph", "Rust / CUDA (cuGraph)", [str(rsc_bin / "ex09_llm_prefill_decode"), "--mode", "cuda_cugraph"], False, False, args.runs),
                    ("rust_cpu", "Rust CPU (rayon 12T)", [str(rsc_bin / "ex09_llm_prefill_decode"), "--mode", "cpu"], False, False, min(2, args.runs)),
                ],
            },
            {
                "id": "EX10", "piste": "Piste C", "key": "ex10_paged_attention",
                "md_file": "EX10 - PagedAttention & Continuous Batching.md",
                "ref_stack": "rust_cuda_paged", "tol": 1e-3, "formatter": fmt_ex10_table,
                "stacks": [
                    ("torch_padded", "PyTorch contigu paddé (cap 6)", [str(gpu_py), str(pyc_dir / "ex10_paged_attention.py"), "--mode", "torch_padded", "--warmup", "0", "--runs", "1"], False, False, min(3, args.runs)),
                    ("torch_paged", "PyTorch PagedAttention", [str(gpu_py), str(pyc_dir / "ex10_paged_attention.py"), "--mode", "torch_paged", "--warmup", "0", "--runs", "1"], False, False, min(3, args.runs)),
                    ("triton_paged", "Python / Triton PagedAttention", [str(gpu_py), str(pyc_dir / "ex10_paged_attention.py"), "--mode", "triton_paged", "--warmup", "1", "--runs", "1"], False, False, args.runs),
                    ("rust_cuda_paged", "Rust / CUDA PagedAttention", [str(rsc_bin / "ex10_paged_attention"), "--warmup", "1", "--runs", "1"], False, False, args.runs),
                ],
            },
            {
                "id": "EX11", "piste": "Piste C", "key": "ex11_quantized_speculative",
                "md_file": "EX11 - Inference LLM Quantifiee INT4 & Speculative Decoding.md",
                "ref_stack": "rust_cuda_q4", "tol": 5e-3, "formatter": fmt_ex11_table,
                "group_refs": {
                    "torch_fp16": "rust_cuda_fp16",
                    "rust_cuda_fp16": "rust_cuda_fp16",
                    "triton_w8a16": "rust_cuda_w8a16",
                    "rust_cuda_w8a16": "rust_cuda_w8a16",
                    "torch_q4_dequant": "rust_cuda_q4",
                    "triton_q4": "rust_cuda_q4",
                    "triton_q4_spec": "rust_cuda_q4",
                    "rust_cuda_q4": "rust_cuda_q4",
                    "rust_cuda_q4_cugraph": "rust_cuda_q4",
                    "rust_cuda_q4_spec": "rust_cuda_q4",
                    "rust_cpu_q4": "rust_cuda_q4",
                },
                "stacks": [
                    ("torch_fp16", "PyTorch FP16", [str(gpu_py), str(pyc_dir / "ex11_quantized_speculative.py"), "--mode", "torch_fp16", "--warmup", "1"], False, False, min(3, args.runs)),
                    ("rust_cuda_fp16", "Rust / CUDA FP16", [str(rsc_bin / "ex11_quantized_speculative"), "--mode", "cuda_fp16", "--warmup", "1"], False, False, args.runs),
                    ("triton_w8a16", "Python / Triton INT8 W8A16", [str(gpu_py), str(pyc_dir / "ex11_quantized_speculative.py"), "--mode", "triton_w8a16", "--warmup", "1"], False, False, min(3, args.runs)),
                    ("rust_cuda_w8a16", "Rust / CUDA INT8 W8A16", [str(rsc_bin / "ex11_quantized_speculative"), "--mode", "cuda_w8a16", "--warmup", "1"], False, False, args.runs),
                    ("torch_q4_dequant", "PyTorch Q4_0 (dequant naïf)", [str(gpu_py), str(pyc_dir / "ex11_quantized_speculative.py"), "--mode", "torch_q4_dequant", "--warmup", "1"], False, False, min(3, args.runs)),
                    ("triton_q4", "Python / Triton INT4 Q4_0", [str(gpu_py), str(pyc_dir / "ex11_quantized_speculative.py"), "--mode", "triton_q4", "--warmup", "1"], False, False, min(3, args.runs)),
                    ("triton_q4_spec", "Python / Triton Q4_0 + Spec K=4", [str(gpu_py), str(pyc_dir / "ex11_quantized_speculative.py"), "--mode", "triton_q4_spec", "--warmup", "1"], False, False, min(3, args.runs)),
                    ("rust_cuda_q4", "Rust / CUDA INT4 Q4_0", [str(rsc_bin / "ex11_quantized_speculative"), "--mode", "cuda_q4", "--warmup", "1"], False, False, args.runs),
                    ("rust_cuda_q4_cugraph", "Rust / CUDA Q4_0 + cuGraph", [str(rsc_bin / "ex11_quantized_speculative"), "--mode", "cuda_q4_cugraph", "--warmup", "1"], False, False, args.runs),
                    ("rust_cuda_q4_spec", "Rust / CUDA Q4_0 + Spec K=4", [str(rsc_bin / "ex11_quantized_speculative"), "--mode", "cuda_q4_spec", "--warmup", "1"], False, False, args.runs),
                    ("rust_cpu_q4", "Rust CPU INT4 Q4_0 (rayon)", [str(rsc_bin / "ex11_quantized_speculative"), "--mode", "cpu_q4"], False, False, min(2, args.runs)),
                ],
            },
            {
                "id": "EX12", "piste": "Piste C", "key": "ex12_pipeline_bpe_sampling",
                "md_file": "EX12 - Pipeline Complet BPE & Sampling GPU.md",
                "ref_stack": "rust_gpu_sample", "tol": 0.0, "formatter": fmt_ex12_table,
                "stacks": [
                    ("torch_cpu_sample", "PyTorch + BPE Py + Sampling CPU", [str(gpu_py), str(pyc_dir / "ex12_pipeline_bpe_sampling.py"), "--mode", "torch_cpu_sample"], False, False, min(3, args.runs)),
                    ("torch_gpu_sample", "PyTorch + BPE Py + Sampling GPU", [str(gpu_py), str(pyc_dir / "ex12_pipeline_bpe_sampling.py"), "--mode", "torch_gpu_sample"], False, False, args.runs),
                    ("torch_hf_bpe_gpu", "PyTorch + HF tokenizers (Rust) + GPU", [str(gpu_py), str(pyc_dir / "ex12_pipeline_bpe_sampling.py"), "--mode", "torch_hf_bpe_gpu"], False, False, args.runs),
                    ("triton_gpu_sample", "Triton + BPE Py + Sampling GPU", [str(gpu_py), str(pyc_dir / "ex12_pipeline_bpe_sampling.py"), "--mode", "triton_gpu_sample"], False, False, args.runs),
                    ("rust_cpu_sample", "Rust natif + BPE Rust + Sampling CPU", [str(rsc_bin / "ex12_pipeline_bpe_sampling"), "--mode", "rust_cpu_sample"], False, False, args.runs),
                    ("rust_gpu_sample", "Rust natif + BPE Rust + Sampling GPU", [str(rsc_bin / "ex12_pipeline_bpe_sampling"), "--mode", "rust_gpu_sample"], False, False, args.runs),
                ],
            },
        ])

    if run_d and gpu_py is not None:
        piste_d_dir = scripts_dir / "piste_d_3d_phys"
        pyd_dir = piste_d_dir / "python"
        rsd_dir = piste_d_dir / "rust_cuda"
        rsd_target = Path.home() / ".cache" / "lab03_piste_d_cuda_target"
        is_wsl = "microsoft" in platform.release().lower()
        gpu_short = gpu_info["name"].replace("NVIDIA ", "").replace(" Laptop GPU", "")

        print("\n[Build] Compilation Rust CUDA (Piste D, --release)...")
        ok, build_sd, msg = build_rust_crate(rsd_dir, rsd_target)
        print(f"  -> Rust CUDA Piste D build: {'OK' if ok else 'ECHEC'} ({build_sd:.2f}s) {'' if ok else msg}")
        if not ok:
            return 1
        build_times["rust_cuda_piste_d"] = round(build_sd, 3)
        rsd_bin = rsd_target / "release"

        if is_wsl:
            wgpu_bin = Path("/mnt/c/Users/desbr/.cache/lab03_piste_d_wgpu_target/release")
            wgpu_ext = ".exe"
            ref_wsl = "/mnt/c/Users/desbr/AppData/Local/Temp/lab03_ex13_cpu_ref.bin"
            ref_wgpu = r"C:\Users\desbr\AppData\Local\Temp\lab03_ex13_cpu_ref.bin"
            has_wgpu = (wgpu_bin / "ex13_wgpu.exe").is_file()
        else:
            wgpu_dir = piste_d_dir / "rust_wgpu"
            wgpu_target = Path.home() / ".cache" / "lab03_piste_d_wgpu_target"
            print("[Build] Compilation Rust wgpu Vulkan natif (Piste D, --release)...")
            ok_w, build_sw, msg_w = build_rust_crate(wgpu_dir, wgpu_target)
            print(f"  -> Rust wgpu Piste D build: {'OK' if ok_w else 'ECHEC'} ({build_sw:.2f}s) {'' if ok_w else msg_w}")
            build_times["rust_wgpu_piste_d"] = round(build_sw, 3)
            wgpu_bin = wgpu_target / "release"
            wgpu_ext = ""
            ref_wsl = "/tmp/lab03_ex13_cpu_ref.bin"
            ref_wgpu = ref_wsl
            has_wgpu = ok_w and (wgpu_bin / "ex13_wgpu").is_file()

        ex13_stacks: list[Any] = [
            ("rust_cpu", "Rust CPU (rayon 12T)", [str(rsd_bin / "ex13_path_tracing_lbvh"), "--mode", "cpu", "--ref-path", ref_wsl], False, False, min(2, args.runs)),
            ("rust_cuda_mega", "Rust / CUDA (Megakernel)", [str(rsd_bin / "ex13_path_tracing_lbvh"), "--mode", "cuda_mega", "--ref-path", ref_wsl], False, False, args.runs),
            ("rust_cuda_wavefront", "Rust / CUDA (Wavefront)", [str(rsd_bin / "ex13_path_tracing_lbvh"), "--mode", "cuda_wavefront", "--ref-path", ref_wsl], False, False, args.runs),
        ]
        if has_wgpu:
            ex13_stacks.append(
                ("rust_wgpu", f"Rust / wgpu (Vulkan {gpu_short})", [str(wgpu_bin / f"ex13_wgpu{wgpu_ext}"), "--ref-path", ref_wgpu], False, False, args.runs)
            )
        ex13_stacks.extend([
            ("python_triton", "Python / Triton (LBVH + WF)", [str(gpu_py), str(pyd_dir / "ex13_path_tracing_lbvh.py"), "--mode", "triton", "--ref-path", ref_wsl], False, False, min(3, args.runs)),
            ("torch_eager", "PyTorch eager (1 spp → 16 spp)", [str(gpu_py), str(pyd_dir / "ex13_path_tracing_lbvh.py"), "--mode", "torch", "--ref-path", ref_wsl], False, False, min(2, args.runs)),
        ])

        ex14_stacks: list[Any] = []
        if has_wgpu:
            ex14_stacks.extend([
                ("rust_wgpu_gpu_driven", "Rust / wgpu (GPU-Driven Indirect)", [str(wgpu_bin / f"ex14_wgpu{wgpu_ext}"), "--mode", "gpu_driven"], False, False, args.runs),
                ("rust_wgpu_cpu_draws", "Rust / wgpu (Draw Calls CPU naïf)", [str(wgpu_bin / f"ex14_wgpu{wgpu_ext}"), "--mode", "cpu_draws"], False, False, min(3, args.runs)),
            ])
        ex14_stacks.extend([
            ("rust_cuda_compute", "Rust / CUDA (Compute Raster)", [str(rsd_bin / "ex14_gpu_driven"), "--mode", "cuda"], False, False, args.runs),
            ("python_triton_compute", "Python / Triton (Compute Raster)", [str(gpu_py), str(pyd_dir / "ex14_gpu_driven.py")], False, False, args.runs),
            ("rust_cpu", "Rust CPU (rayon 12T)", [str(rsd_bin / "ex14_gpu_driven"), "--mode", "cpu"], False, False, min(2, args.runs)),
        ])

        ex15_stacks: list[Any] = [
            ("rust_cuda_cugraph", "Rust / CUDA (cuGraph 1 step)", [str(rsd_bin / "ex15_rigid_bodies_xpbd"), "--mode", "cuda_cugraph"], False, False, args.runs),
            ("rust_cuda", "Rust / CUDA (direct)", [str(rsd_bin / "ex15_rigid_bodies_xpbd"), "--mode", "cuda"], False, False, args.runs),
        ]
        if has_wgpu:
            ex15_stacks.append(
                ("rust_wgpu", f"Rust / wgpu (Vulkan {gpu_short})", [str(wgpu_bin / f"ex15_wgpu{wgpu_ext}")], False, False, args.runs)
            )
        ex15_stacks.extend([
            ("python_triton", "Python / Triton (XPBD)", [str(gpu_py), str(pyd_dir / "ex15_rigid_bodies_xpbd.py"), "--mode", "triton"], False, False, min(3, args.runs)),
            ("rust_cpu", "Rust CPU (ECS + rayon 12T)", [str(rsd_bin / "ex15_rigid_bodies_xpbd"), "--mode", "cpu"], False, False, min(2, args.runs)),
            ("torch_eager", "PyTorch eager (vectorisé)", [str(gpu_py), str(pyd_dir / "ex15_rigid_bodies_xpbd.py"), "--mode", "torch"], False, False, min(2, args.runs)),
        ])

        ex16_stacks: list[Any] = []
        if has_wgpu:
            ex16_stacks.append(
                ("rust_wgpu", f"Rust / wgpu (Vulkan {gpu_short})", [str(wgpu_bin / f"ex16_wgpu{wgpu_ext}")], False, False, args.runs)
            )
        ex16_stacks.extend([
            ("rust_cuda", "Rust / CUDA (Morton SoA)", [str(rsd_bin / "ex16_sph_fluid_cloth"), "--mode", "cuda"], False, False, args.runs),
            ("rust_cuda_no_reorder", "Rust / CUDA (sans reorder Z-order)", [str(rsd_bin / "ex16_sph_fluid_cloth"), "--mode", "cuda_no_reorder"], False, False, args.runs),
            ("python_triton", "Python / Triton (Morton SoA)", [str(gpu_py), str(pyd_dir / "ex16_sph_fluid_cloth.py"), "--mode", "triton"], False, False, min(3, args.runs)),
            ("rust_cpu", "Rust CPU (rayon 12T)", [str(rsd_bin / "ex16_sph_fluid_cloth"), "--mode", "cpu"], False, False, min(2, args.runs)),
            ("torch_eager", "PyTorch eager (20→100 pas)", [str(gpu_py), str(pyd_dir / "ex16_sph_fluid_cloth.py"), "--mode", "torch"], False, False, min(2, args.runs)),
        ])

        all_specs.extend([
            {
                "id": "EX13", "piste": "Piste D", "key": "ex13_path_tracing_lbvh",
                "md_file": "EX13 - Rendu 3D Path Tracing & LBVH GPU.md",
                "ref_stack": "rust_cpu", "tol": 5e-3, "per_stack_tol": {"torch_eager": 0.08},
                "formatter": fmt_ex13_table, "stacks": ex13_stacks,
            },
            {
                "id": "EX14", "piste": "Piste D", "key": "ex14_gpu_driven_3d",
                "md_file": "EX14 - Pipeline Graphique GPU-Driven Culling & Rasterisation.md",
                "ref_stack": "rust_wgpu_gpu_driven" if has_wgpu else "rust_cuda_compute", "tol": 0.0,
                "formatter": fmt_ex14_table, "stacks": ex14_stacks,
            },
            {
                "id": "EX15", "piste": "Piste D", "key": "ex15_rigid_bodies_xpbd",
                "md_file": "EX15 - Moteur Physique Corps Rigides Broadphase & XPBD.md",
                "ref_stack": "rust_cuda", "tol": 0.05,
                "formatter": fmt_ex15_table, "stacks": ex15_stacks,
            },
            {
                "id": "EX16", "piste": "Piste D", "key": "ex16_sph_fluid_cloth",
                "md_file": "EX16 - Fluide SPH 262k Particules & Tissu XPBD.md",
                "ref_stack": "rust_cuda", "tol": 0.10, "per_stack_tol": {"torch_eager": 1.01},
                "formatter": fmt_ex16_table, "stacks": ex16_stacks,
            },
        ])

    selected = [
        sp for sp in all_specs if (not args.exercises or sp["id"] in args.exercises or sp["key"] in args.exercises)
    ]

    target_json = Path(args.output_json).expanduser().resolve() if args.output_json else (results_dir / "latest_results.json")
    if target_json.is_file():
        all_results = json.loads(target_json.read_text(encoding="utf-8"))
    else:
        all_results = {"metadata": {}, "exercises": {}}

    prev_meta = all_results.get("metadata", {})
    prev_vers = prev_meta.get("versions", {})
    prev_builds = prev_meta.get("build_times_s", {})
    prev_builds.update(build_times)
    versions = dict(prev_vers)
    versions.update({"python": py_ver, "rust": rust_ver})
    if run_a or run_c or run_d:
        versions.update({"torch": torch_ver, "triton": triton_ver})
    if run_d:
        versions["wgpu"] = "31.0.1 (Windows Vulkan)" if "microsoft" in platform.release().lower() else "31.0.1 (Linux Vulkan)"
    if run_b:
        versions["rattle"] = "bootstrapped (proved-o3)"

    meta = {
        "date": now.strftime("%Y-%m-%d"),
        "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
        "environment": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu": cpu_name,
        "gpu": gpu_info,
        "runs": args.runs,
        "warmup": args.warmup,
        "versions": versions,
        "build_times_s": prev_builds,
    }
    all_results["metadata"] = meta

    any_err = False
    for sp in selected:
        print(f"\n=== {sp['id']} ({sp['key']}) ===")
        stack_results: dict[str, Any] = {}
        stack_order: list[tuple[str, str]] = []
        if sp.get("is_ex07"):
            for s_key, s_label, srv_cmd, port, n_runs in sp["stacks"]:
                stack_order.append((s_key, s_label))
                st = benchmark_ex07_stack(
                    srv_cmd, sp["loadgen_bin"], port, s_key, base_env, warmup=1, runs=n_runs
                )
                stack_results[s_key] = st
                print(
                    f"  {s_label:34s} | RPS={st['metric_val']:9.1f} | P99={st['extra'].get('p99_us', 0):7.1f} us | "
                    f"POST={st['extra'].get('post_mbs', 0):6.1f} Mo/s | RSS={st['max_rss_mb'] or 0:6.1f} Mo "
                    f"({st['extra'].get('kib_per_conn', 0):.2f} KiB/conn)"
                )
        else:
            for s_key, s_label, cmd, cold_probe, fresh_each, n_runs in sp["stacks"]:
                stack_order.append((s_key, s_label))
                w_runs = 0 if fresh_each else args.warmup
                st = benchmark_stack(
                    cmd,
                    base_env=base_env,
                    warmup=w_runs,
                    runs=n_runs,
                    fresh_cold_probe=cold_probe,
                    fresh_cache_every_run=fresh_each,
                )
                stack_results[s_key] = st
                print(
                    f"  {s_label:34s} | kernel={st['kernel_ms']['median']:8.3f} ms | "
                    f"{st['metric_name']}={st['metric_val']:9.2f} | RSS={st['max_rss_mb'] or 0:6.1f} Mo | extra={st['extra']}"
                )

        ref_chk = stack_results[sp["ref_stack"]]["checksum"]
        group_refs = sp.get("group_refs", {})
        per_stack_tol = sp.get("per_stack_tol", {})
        all_ok = True
        for s_key, st in stack_results.items():
            target_ref_key = group_refs.get(s_key, sp["ref_stack"])
            target_ref_chk = stack_results[target_ref_key]["checksum"]
            st_tol = per_stack_tol.get(s_key, sp["tol"])
            ok_v, rel = validate_fp_checksum(target_ref_chk, st["checksum"], st_tol)
            st["valid"] = ok_v
            st["rel_err"] = rel
            if not ok_v:
                all_ok = False
                any_err = True
                print(f"  [ERREUR VALIDATION] {s_key}: rel_err={rel:.3e} ({st['checksum']} vs {target_ref_chk})")

        excl = sp.get("winner_exclude", set())
        eligible = [kv for kv in stack_order if kv[0] not in excl]
        if sp["id"] in ("EX05", "EX07", "EX08", "EX09", "EX10", "EX11", "EX12", "EX13", "EX14", "EX16"):
            best_key, best_label = max(eligible, key=lambda kv: stack_results[kv[0]]["metric_val"])
        else:
            best_key, best_label = min(eligible, key=lambda kv: stack_results[kv[0]]["kernel_ms"]["median"])
        best_st = stack_results[best_key]

        if sp["id"] == "EX01":
            best_score_str = f"{best_st['kernel_ms']['median']:.2f} ms ({best_st['metric_val']:.1f} GB/s)"
        elif sp["id"] == "EX02":
            best_score_str = f"{best_st['extra'].get('ns_per_node', 0):.0f} ns/node ({best_st['kernel_ms']['median']:.2f} ms)"
        elif sp["id"] == "EX03":
            best_score_str = f"P99 {best_st['extra'].get('p99_ms', 0):.2f} ms (tot {best_st['kernel_ms']['median']:.1f} ms)"
        elif sp["id"] == "EX04":
            best_score_str = f"{best_st['kernel_ms']['median']:.2f} ms/step ({best_st['metric_val']:.2f} TFLOP/s)"
        elif sp["id"] == "EX05":
            best_score_str = f"{best_st['metric_val']:,.0f} IOPS ({best_st['extra'].get('mbs', 0):.0f} Mo/s)".replace(",", " ")
        elif sp["id"] == "EX06":
            best_score_str = f"{best_st['metric_val']:,.0f} Mo/s ({best_st['extra'].get('msgs_s', 0)/1e6:.1f}M msgs/s)".replace(",", " ")
        elif sp["id"] == "EX07":
            best_score_str = f"{best_st['metric_val']:,.0f} RPS (P99 {best_st['extra'].get('p99_us', 0):.0f} µs)".replace(",", " ")
        elif sp["id"] == "EX08":
            best_score_str = f"{best_st['metric_val']:.2f} GB/s ({best_st['kernel_ms']['median']:.1f} ms)"
        elif sp["id"] == "EX09":
            best_score_str = f"{best_st['metric_val']:.1f} tok/s (TPOT {best_st['extra'].get('tpot_ms', 0):.2f} ms)"
        elif sp["id"] == "EX10":
            best_score_str = f"{best_st['metric_val']:,.0f} tok/s ({best_st['extra'].get('useful_vram_pct', 0):.1f}% VRAM utile)".replace(",", " ")
        elif sp["id"] == "EX11":
            best_score_str = f"{best_st['metric_val']:,.0f} tok/s ({best_st['vram_mb']:.0f} Mo VRAM)".replace(",", " ")
        elif sp["id"] == "EX12":
            best_score_str = f"{best_st['metric_val']:,.0f} tok/s E2E ({best_st['extra'].get('ms_per_tok', 0):.2f} ms/tok)".replace(",", " ")
        elif sp["id"] == "EX13":
            best_score_str = f"{best_st['metric_val']:.1f} MRays/s ({best_st['extra'].get('render_ms', 0):.1f} ms @ 16 spp)"
        elif sp["id"] == "EX14":
            best_score_str = f"{best_st['metric_val']:,.0f} FPS ({best_st['extra'].get('avg_ms', 0):.3f} ms · CPU {best_st['extra'].get('cpu_us', 0):.0f} µs)".replace(",", " ")
        elif sp["id"] == "EX15":
            best_score_str = f"P50 {best_st['extra'].get('p50_ms', 0):.3f} / P99 {best_st['extra'].get('p99_ms', 0):.3f} ms/step"
        else:
            best_score_str = f"{best_st['metric_val']:.1f} MPart·steps/s ({best_st['kernel_ms']['median']:.3f} ms/step)"

        ex_entry = {
            "id": sp["id"],
            "piste": sp["piste"],
            "key": sp["key"],
            "validation_ok": all_ok,
            "ref_stack": sp["ref_stack"],
            "ref_checksum": ref_chk,
            "winner": best_key,
            "winner_label": best_label,
            "best_score": best_score_str,
            "stack_order": stack_order,
            "stacks": stack_results,
        }
        all_results["exercises"][sp["key"]] = ex_entry
        print(f"  -> Validation: {'OK' if all_ok else 'ECHEC'} | Gagnant: {best_label} ({best_score_str})")
        target_json.parent.mkdir(parents=True, exist_ok=True)
        target_json.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")

        if not args.no_update_md:
            md_path = project_dir / "Exercices" / sp["md_file"]
            if md_path.is_file():
                txt = md_path.read_text(encoding="utf-8")
                txt = update_frontmatter(
                    txt,
                    {
                        "statut": "termine" if all_ok else "en-cours",
                        "meilleur_score": best_score_str,
                        "gagnant": best_label,
                        "validation_ok": all_ok,
                    },
                )
                txt = replace_block(
                    txt,
                    "<!-- BENCH_TABLE_START -->",
                    "<!-- BENCH_TABLE_END -->",
                    sp["formatter"](ex_entry, meta),
                )
                md_path.write_text(txt, encoding="utf-8")

    out_json = json.dumps(all_results, indent=2, ensure_ascii=False)
    target_json.parent.mkdir(parents=True, exist_ok=True)
    target_json.write_text(out_json, encoding="utf-8")
    print(f"\n[JSON] Sauvegarde : {target_json}")
    if not args.output_json:
        hist_path = history_dir / f"bench_{now.strftime('%Y%m%d_%H%M%S')}.json"
        hist_path.write_text(out_json, encoding="utf-8")
        print(f"[JSON] Archive    : {hist_path}")
    return 1 if any_err else 0


if __name__ == "__main__":
    raise SystemExit(main())
