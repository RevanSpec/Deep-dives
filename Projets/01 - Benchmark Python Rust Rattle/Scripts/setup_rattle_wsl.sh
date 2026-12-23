#!/usr/bin/env bash
# Script d'installation et de bootstrap de Rattle (anthropics/rattle) sous WSL2 Ubuntu x86-64
#
# Usages :
#   1) Preparer l'environnement + valider Stage 0 (AnTT) sans lancer les 4-6h de bootstrap complet :
#        bash setup_rattle_wsl.sh --prepare-only
#   2) Lancer le bootstrap complet en session tmux persistante (recommande) :
#        bash setup_rattle_wsl.sh --tmux
#   3) Lancer le bootstrap complet au premier plan :
#        bash setup_rattle_wsl.sh

set -euo pipefail

MODE="foreground"
for arg in "$@"; do
  case "$arg" in
    --prepare-only) MODE="prepare-only" ;;
    --tmux)         MODE="tmux" ;;
    --foreground)   MODE="foreground" ;;
    *) echo "Option inconnue: $arg (attendu: --prepare-only | --tmux | --foreground)" >&2; exit 1 ;;
  esac
done

RATTLE_DIR="${RATTLE_DIR:-$HOME/rattle}"
LOCAL_BIN="$HOME/.local/bin"
mkdir -p "$LOCAL_BIN"
GNU_COREUTILS_DIR=""
if [[ -x "/usr/libexec/coreutils/ls" ]]; then
  GNU_COREUTILS_DIR="/usr/libexec/coreutils:"
fi
export PATH="$HOME/.cargo/bin:$LOCAL_BIN:${GNU_COREUTILS_DIR}$PATH"

echo "=== [1/5] Verification de l'environnement Linux x86-64 ==="
ARCH="$(uname -m)"
if [[ "$ARCH" != "x86_64" ]]; then
  echo "ERREUR: Architecture $ARCH non supportee (x86_64 requis)." >&2
  exit 1
fi
if ! grep -qi avx2 /proc/cpuinfo; then
  echo "ERREUR: Instructions CPU AVX2 requises par Rattle." >&2
  exit 1
fi
echo "Architecture : $ARCH (AVX2 detecte)"
free -h

echo ""
echo "=== [2/5] Verification de rustup & toolchains (stable + toolchain AnTT + musl) ==="
if ! command -v rustup >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
  # shellcheck disable=SC1090
  source "$HOME/.cargo/env"
fi
rustup target add x86_64-unknown-linux-musl
rustc --version
cargo --version

echo ""
echo "=== [3/5] Verification de Bazelisk (commande 'bazel') ==="
if ! command -v bazel >/dev/null 2>&1; then
  BAZELISK_URL="https://github.com/bazelbuild/bazelisk/releases/latest/download/bazelisk-linux-amd64"
  curl -fL "$BAZELISK_URL" -o "$LOCAL_BIN/bazel"
  chmod +x "$LOCAL_BIN/bazel"
  echo "Bazelisk installe dans $LOCAL_BIN/bazel"
fi
USE_BAZEL_VERSION=9.3.1 bazel --version

echo ""
echo "=== [4/5] Clonage de anthropics/rattle dans $RATTLE_DIR & cible musl AnTT ==="
if [[ ! -d "$RATTLE_DIR/.git" ]]; then
  git clone --depth 1 https://github.com/anthropics/rattle.git "$RATTLE_DIR"
else
  echo "Depot deja present dans $RATTLE_DIR"
fi

# Ajout de la cible musl sur la toolchain exacte epinglee par antt/rust-toolchain.toml
(cd "$RATTLE_DIR/antt" && rustup target add x86_64-unknown-linux-musl)

# Calcul prudent du nombre de jobs paralleles selon la RAM disponible (~4.5 GiB/job)
AVAIL_KB=$(awk '/^MemAvailable/ { print $2 }' /proc/meminfo)
DEFAULT_JOBS=$(( AVAIL_KB / 4700000 ))
if (( DEFAULT_JOBS < 1 )); then DEFAULT_JOBS=1; fi
if (( DEFAULT_JOBS > 5 )); then DEFAULT_JOBS=5; fi
export JOBS="${JOBS:-$DEFAULT_JOBS}"

if [[ "$MODE" == "prepare-only" ]]; then
  echo ""
  echo "=== [5/5] Mode --prepare-only : Validation du Stage 0 (compilation d'AnTT) ==="
  cd "$RATTLE_DIR/rattle"
  export ANTT_CACHE_DIR="$PWD/build/stage1/antt-cache"
  mkdir -p build/stage1
  source bootstrap/steps.sh
  build_antt --config profile.release.lto=false --config profile.release.codegen-units=16
  echo "AnTT (Stage 0) compile et valide avec succes : $PWD/build/cargo/release/antt"
  "$PWD/build/cargo/release/antt" --help | head -n 5 || true
  echo ""
  echo "Environnement Ubuntu pret a 100% !"
  echo "Pour lancer les 4-6h de bootstrap complet en arriere-plan (tmux) :"
  echo "  bash \"/mnt/c/Deep-dives/Projets/01 - Benchmark Python Rust Rattle/Scripts/setup_rattle_wsl.sh\" --tmux"
  exit 0
fi

if [[ "$MODE" == "tmux" ]]; then
  SESSION="rattle-bootstrap"
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "La session tmux '$SESSION' tourne deja ! Suivre avec : tmux attach -t $SESSION"
    exit 0
  fi
  echo ""
  echo "=== [5/5] Lancement du bootstrap Rattle en session tmux '$SESSION' (JOBS=$JOBS) ==="
  rm -f "$RATTLE_DIR/bootstrap.status"
  tmux new-session -d -s "$SESSION" \
    "export PATH=\"$HOME/.cargo/bin:$LOCAL_BIN:${GNU_COREUTILS_DIR}\$PATH\" JOBS=$JOBS; cd \"$RATTLE_DIR/rattle\" && (./bootstrap.sh 2>&1 | tee \"$RATTLE_DIR/bootstrap.log\"; ec=\${PIPESTATUS[0]}; echo \$ec > \"$RATTLE_DIR/bootstrap.status\"; echo \"--- BOOTSTRAP TERMINE (code=\$ec) ---\"); read"
  echo "Bootstrap lance en arriere-plan !"
  echo "  - Voir la progression en direct : wsl -d Ubuntu-26.04 -- tmux attach -t $SESSION"
  echo "  - Lire le fichier de log        : wsl -d Ubuntu-26.04 -- tail -n 30 $RATTLE_DIR/bootstrap.log"
  exit 0
fi

echo ""
echo "=== [5/5] Lancement du bootstrap Rattle au premier plan (JOBS=$JOBS, duree : 4 a 6h) ==="
cd "$RATTLE_DIR/rattle"
./bootstrap.sh 2>&1 | tee "$RATTLE_DIR/bootstrap.log"
