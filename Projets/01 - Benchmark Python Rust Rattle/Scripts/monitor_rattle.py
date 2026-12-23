#!/usr/bin/env python3
"""
Moniteur de progression en temps reel du bootstrap Rattle (Stages 0 -> 5).

Pourquoi ce script :
  `./bootstrap.sh` d'Anthropic reste tres silencieux sur stdout (parfois 30-60 min sans ligne),
  alors qu'il genere des milliers de fichiers intermediaires (.antt, .object, .bodies) dans build/.
  Ce script inspecte directement ces artefacts et les processus actifs pour afficher l'avancement exact.

Usages (depuis Ubuntu WSL2 ou via `wsl -d Ubuntu-26.04 -- python3 ...`) :
  - Diagnostic instantane :
      python3 monitor_rattle.py
  - Tableau de bord live rafraichi toutes les 5s :
      python3 monitor_rattle.py --watch
  - Flux continu horodate dans le terminal (et keepalive WSL2) toutes les 30s :
      python3 monitor_rattle.py --stream 30
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import subprocess
import sys
import time
from pathlib import Path


def make_bar(ratio: float, width: int = 24) -> str:
    ratio = max(0.0, min(1.0, ratio))
    filled = int(round(ratio * width))
    return "█" * filled + "░" * (width - filled)


def fmt_age(seconds: float) -> str:
    if seconds < 60:
        return f"il y a {int(seconds)}s"
    if seconds < 3600:
        return f"il y a {int(seconds // 60)}m{int(seconds % 60):02d}s"
    return f"il y a {int(seconds // 3600)}h{int((seconds % 3600) // 60):02d}m"


def fmt_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    return f"{m}m{s:02d}s"


def get_active_workers() -> list[str]:
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pcpu,rss,etime,comm,args", "--sort=-pcpu"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return []
    workers: list[str] = []
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 4)
        if len(parts) < 5:
            continue
        pcpu, rss_kb, etime, comm, args = parts
        if comm in ("antt", "rattle", "bootstrap", "rustc", "cargo", "cc1", "ld", "rust-lld") or "/rattle/" in args:
            if "monitor_rattle.py" in args or "tee " in args:
                continue
            ram_mb = int(rss_kb) // 1024
            short_arg = args
            if len(short_arg) > 72:
                short_arg = short_arg[:34] + " ... " + short_arg[-33:]
            workers.append(f"{comm:<8} | CPU {pcpu:>5}% | RAM {ram_mb:>5} Mo | t={etime:>7} | {short_arg}")
        if len(workers) >= 5:
            break
    return workers


def get_ram_summary() -> str:
    try:
        mem: dict[str, int] = {}
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                k, v = line.split(":", 1)
                mem[k.strip()] = int(v.strip().split()[0])
        total_gb = mem.get("MemTotal", 0) / (1024 * 1024)
        avail_gb = mem.get("MemAvailable", 0) / (1024 * 1024)
        used_gb = total_gb - avail_gb
        return f"{used_gb:.1f} / {total_gb:.1f} Go utilisés"
    except Exception:
        return "N/A"


def inspect_progress(rattle_root: Path) -> dict:
    inner = rattle_root / "rattle"
    build = inner / "build"
    log_file = rattle_root / "bootstrap.log"
    status_file = rattle_root / "bootstrap.status"

    log_text = log_file.read_text(encoding="utf-8", errors="replace") if log_file.is_file() else ""
    start_ts = log_file.stat().st_ctime if log_file.is_file() else time.time()
    # Utiliser l'heure de creation de build/stage1 si disponible pour l'elapsed
    st1_dir = build / "stage1"
    if st1_dir.is_dir():
        start_ts = min(start_ts, st1_dir.stat().st_mtime)
    # Chercher la date de creation de la session tmux si dispo
    try:
        tmux_created = subprocess.check_output(
            ["tmux", "display-message", "-p", "-t", "rattle-bootstrap", "#{session_created}"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        if tmux_created.isdigit():
            start_ts = float(tmux_created)
    except Exception:
        pass

    elapsed = time.time() - start_ts

    # Determiner le stage courant via bootstrap.log et les dossiers
    if status_file.is_file():
        code = status_file.read_text(encoding="utf-8").strip()
        stage = 6 if code == "0" else -1
    elif "Stage 5" in log_text:
        stage = 5
    elif "Stage 4" in log_text:
        stage = 4
    elif "Stage 3" in log_text:
        stage = 3
    elif "Stage 2" in log_text:
        stage = 2
    elif "Stage 1" in log_text:
        stage = 1
    else:
        stage = 0

    total_crates = 76
    crates_manifest = build / "stage1" / "bootstrap.crates"
    if crates_manifest.is_file():
        lines = [ln for ln in crates_manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            total_crates = len(lines)

    sub_phase = ""
    stage_pct = 0.0
    detail = ""
    latest_file = None
    latest_mtime = 0.0

    def scan_latest(folder: Path) -> None:
        nonlocal latest_file, latest_mtime
        if not folder.is_dir():
            return
        for entry in os.scandir(folder):
            try:
                st = entry.stat(follow_symlinks=False)
                if entry.is_file(follow_symlinks=False) and st.st_mtime > latest_mtime:
                    latest_mtime = st.st_mtime
                    latest_file = entry.name
            except OSError:
                pass

    if stage == 0:
        antt_bin = build / "cargo" / "release" / "antt"
        sub_phase = "Compilation Cargo d'AnTT + génération des tables x86"
        cargo_deps = list((build / "cargo" / "x86_64-unknown-linux-musl" / "release" / "deps").glob("*")) if (build / "cargo").is_dir() else []
        stage_pct = min(0.95, len(cargo_deps) / 80.0) if not antt_bin.is_file() else 0.98
        detail = f"{len(cargo_deps)} artefacts Cargo générés"
        scan_latest(build / "cargo" / "x86_64-unknown-linux-musl" / "release" / "deps")

    elif stage == 1:
        work = build / "stage1" / "bootstrap.work"
        src = work / "src"
        scan_latest(work)
        scan_latest(src)

        syntax_total = len(list(work.glob("Syntax*.list"))) if work.is_dir() else 509
        syntax_done = len(list(src.glob("Syntax*.antt"))) if src.is_dir() else 0
        crates_named = len(list(src.glob("Crate_*.antt"))) if src.is_dir() else 0
        parts_done = len(list(src.glob("Part*.antt"))) if src.is_dir() else 0
        mir_done = len(list(src.glob("Mir*.antt"))) if src.is_dir() else 0

        m_mir = re.search(r"MIR:\s*(\d+)\s*batches", log_text)
        mir_total = int(m_mir.group(1)) if m_mir else 0

        if (work / "statics").is_file() or (work / "made").is_file():
            m_pieces = re.search(r"code:\s*(\d+)\s*pieces", log_text)
            pieces_total = int(m_pieces.group(1)) if m_pieces else 0
            pieces_done = len(list(work.glob("Piece*"))) // 2 if work.is_dir() else 0
            if pieces_total > 0:
                # Compter précisement les fichiers Piece<N> finaux (sans .log/.out)
                exact_pieces = len([p for p in work.glob("Piece*") if re.fullmatch(r"Piece\d+", p.name)])
                sub_phase = "1e/5 — Émission des octets machine x86-64 (assemble.sh)"
                stage_pct = 0.93 + 0.069 * min(1.0, exact_pieces / pieces_total)
                detail = f"Blocs x86-64 : {exact_pieces} / {pieces_total} (Crates 76/76 | MIR {mir_done}/{mir_total or mir_done})"
            else:
                surveys = len(re.findall(r"^survey:\s*\d+\s*items", log_text, flags=re.MULTILINE))
                sub_phase = "1e/5 — Parcours du graphe de symboles & preuve Layout (assemble.sh)"
                stage_pct = min(0.93, 0.90 + 0.0008 * surveys)
                detail = f"Vagues survey : {surveys} | Crates 76/76 | MIR {mir_done}/{mir_total or mir_done}"
        elif mir_total > 0 or mir_done > 0:
            sub_phase = "1d/5 — Traduction MIR (AnTT)"
            mir_ratio = (mir_done / mir_total) if mir_total else 0.5
            stage_pct = 0.55 + 0.35 * min(1.0, mir_ratio)
            detail = f"Batches MIR : {mir_done} / {mir_total or '?'} (Crates nommés : {crates_named}/{total_crates})"
        elif syntax_total > 0 and syntax_done < syntax_total:
            sub_phase = "1b/5 — Analyse syntaxique (batches)"
            stage_pct = 0.05 + 0.20 * (syntax_done / max(1, syntax_total))
            detail = f"Batches syntaxe : {syntax_done} / {syntax_total}"
        elif crates_named < total_crates and syntax_done > 0:
            names_lines = re.findall(r"^names:\s*(\S+)", log_text, flags=re.MULTILINE)
            cur_crate = names_lines[-1] if names_lines else "?"
            sub_phase = f"1c/5 — Résolution des noms & macros (crate en cours : {cur_crate})"
            # core est le crate 1/76 mais represente ~25% du travail de nommage (23+ parts de macros)
            core_bonus = min(0.08, parts_done * 0.003) if crates_named == 0 else 0.08
            stage_pct = 0.25 + core_bonus + 0.22 * (crates_named / max(1, total_crates))
            detail = f"Crates résolus : {crates_named} / {total_crates} | Macros dépliées : {parts_done} parts"
        else:
            sub_phase = "1a/5 — Vérification du théorème backend (Theorem.antt)"
            stage_pct = 0.03
            detail = "Preuve formelle du backend minimal en cours dans AnTT"

    elif stage in (2, 3, 4, 5):
        st_dir = build / f"stage{stage}"
        scan_latest(st_dir)
        objs = len(list(st_dir.glob("*.object"))) if st_dir.is_dir() else 0
        bodies = len(list(st_dir.glob("*.bodies"))) if st_dir.is_dir() else 0
        ifaces = len(list(st_dir.glob("*.interface"))) if st_dir.is_dir() else 0
        expected = 209
        if stage == 2:
            sub_phase = "Compilation complète avec prouveur (Stage 1 -> Stage 2)"
            stage_pct = min(0.98, (objs + 0.3 * ifaces) / (1.3 * expected))
            detail = f"Objets : {objs}/{expected} | Interfaces : {ifaces}/{expected}"
        else:
            opt_label = "dev build" if stage == 3 else "optimisation -O3 PGO"
            sub_phase = f"Compilation {opt_label} (Stage {stage - 1} -> Stage {stage})"
            stage_pct = min(0.98, (0.4 * bodies + 0.6 * objs) / expected)
            detail = f"Bodies : {bodies}/{expected} | Objets optimisés : {objs}/{expected}"

    elif stage == 6:
        sub_phase = "Terminé avec succès ! (Stages 4 et 5 identiques octet par octet)"
        stage_pct = 1.0
        detail = f"Compilateur prêt : {inner / 'build' / 'rattle'}"
    else:
        code = status_file.read_text(encoding="utf-8").strip() if status_file.is_file() else "?"
        sub_phase = f"Arrêté avec erreur (code={code})"
        stage_pct = 0.0
        detail = f"Consulter {log_file}"

    # Poids approximatifs de la duree totale par stage : S0=8%, S1=47%, S2=15%, S3=10%, S4=10%, S5=10%
    weights = {0: (0.00, 0.08), 1: (0.08, 0.47), 2: (0.55, 0.15), 3: (0.70, 0.10), 4: (0.80, 0.10), 5: (0.90, 0.10)}
    if stage == 6:
        global_pct = 1.0
    elif stage < 0:
        global_pct = 0.0
    else:
        base, span = weights[stage]
        global_pct = base + span * stage_pct

    age_str = fmt_age(time.time() - latest_mtime) if latest_mtime > 0 else "N/A"
    return {
        "stage": stage,
        "stage_pct": stage_pct,
        "global_pct": global_pct,
        "sub_phase": sub_phase,
        "detail": detail,
        "elapsed": elapsed,
        "latest_file": latest_file or "aucun",
        "latest_age": age_str,
        "ram": get_ram_summary(),
        "workers": get_active_workers(),
        "done": stage in (6, -1),
    }


def render_card(info: dict) -> str:
    now_str = dt.datetime.now().strftime("%H:%M:%S")
    st_icons = []
    for s in range(6):
        if info["stage"] == 6 or s < info["stage"]:
            st_icons.append(f"[S{s} ✅]")
        elif s == info["stage"]:
            st_icons.append(f"[S{s} 🔄 {info['stage_pct']*100:4.1f}%]")
        else:
            st_icons.append(f"[S{s} ⏳]")

    lines = [
        "=" * 78,
        f"🔔 Rattle Bootstrap Monitor — {now_str} | Durée écoulée : {fmt_duration(info['elapsed'])} | RAM : {info['ram']}",
        "-" * 78,
        "Pipeline : " + " → ".join(st_icons),
        f"Global   : [{make_bar(info['global_pct'], 28)}] {info['global_pct']*100:5.1f}% (estimation pondérée)",
        f"Étape    : {info['sub_phase']}",
        f"Compteur : {info['detail']}",
        f"Activité : dernier fichier écrit `{info['latest_file']}` ({info['latest_age']})",
    ]
    if info["workers"]:
        lines.append("Processus actifs Rattle/AnTT :")
        for w in info["workers"]:
            lines.append(f"  • {w}")
    else:
        lines.append("Processus actifs Rattle/AnTT : (aucun processus détecté)")
    lines.append("=" * 78)
    return "\n".join(lines)


def render_stream_line(info: dict) -> str:
    now_str = dt.datetime.now().strftime("%H:%M:%S")
    st_label = "FINI" if info["stage"] == 6 else ("ERREUR" if info["stage"] < 0 else f"Stage {info['stage']}/5 ({info['stage_pct']*100:4.1f}%)")
    worker_hint = info["workers"][0].split("|")[0].strip() + " " + info["workers"][0].split("|")[1].strip() if info["workers"] else "idle"
    return (
        f"[{now_str} | +{fmt_duration(info['elapsed'])}] "
        f"Global [{make_bar(info['global_pct'], 16)}] {info['global_pct']*100:4.1f}% | "
        f"{st_label} | {info['detail']} | Dernier fichier: {info['latest_file']} ({info['latest_age']}) | {worker_hint}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Moniteur temps reel du bootstrap Rattle")
    parser.add_argument("--rattle-dir", type=str, default=str(Path.home() / "rattle"))
    parser.add_argument("--watch", action="store_true", help="Affichage TUI rafraichi toutes les 5 secondes")
    parser.add_argument("--stream", type=int, default=0, metavar="SEC", help="Affiche une ligne d'etat toutes les SEC secondes jusqu'a la fin")
    args = parser.parse_args()

    rattle_root = Path(args.rattle_dir).expanduser()

    if args.watch:
        try:
            while True:
                info = inspect_progress(rattle_root)
                sys.stdout.write("\033[2J\033[H" + render_card(info) + "\n(Ctrl+C pour quitter le moniteur — le bootstrap continue dans tmux)\n")
                sys.stdout.flush()
                if info["done"]:
                    break
                time.sleep(5)
        except KeyboardInterrupt:
            print("\nMoniteur fermé (le bootstrap continue en arrière-plan dans tmux).")
        return 0

    if args.stream > 0:
        info = inspect_progress(rattle_root)
        print(render_card(info), flush=True)
        while not info["done"]:
            time.sleep(max(5, args.stream))
            info = inspect_progress(rattle_root)
            print(render_stream_line(info), flush=True)
        print(render_card(info), flush=True)
        return 0 if info["stage"] == 6 else 1

    info = inspect_progress(rattle_root)
    print(render_card(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
