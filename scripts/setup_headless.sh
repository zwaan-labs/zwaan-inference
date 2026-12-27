#!/usr/bin/env bash
# Headless Linux / Google Colab bootstrap for Zwaan Inference (zero systemd dependency).
# Builds native Rust binaries (zwaan, zwaand) and the requested reference backend.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

BACKEND="${ZWAAN_BACKEND:-${ARGUS_BACKEND:-auto}}"
PREFIX="${ZWAAN_PREFIX:-${ARGUS_PREFIX:-$HOME/.local}}"
START_DAEMON="${ZWAAN_START_DAEMON:-${ARGUS_START_DAEMON:-0}}"
PORT="${ZWAAN_PORT:-${ARGUS_PORT:-8899}}"
HOST="${ZWAAN_HOST:-${ARGUS_HOST:-127.0.0.1}}"

usage() {
    cat <<EOF
Usage: $0 [--backend auto|cpu|cuda|rocm|vulkan] [--start] [--port 8899] [--host 127.0.0.1]

Builds Zwaan Rust binaries (zwaan, zwaand) and patched llama-server without systemd.
Suitable for Google Colab, cloud VMs, and headless containers.
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --backend) BACKEND="$2"; shift 2 ;;
        --start)   START_DAEMON=1; shift ;;
        --port)    PORT="$2"; shift 2 ;;
        --host)    HOST="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

# 1. Verify or install Rust toolchain only if cargo is missing (respect user's existing rustup)
if ! command -v cargo >/dev/null 2>&1; then
    if [ -f "$HOME/.cargo/env" ]; then
        # shellcheck disable=SC1091
        source "$HOME/.cargo/env"
    fi
fi
if ! command -v cargo >/dev/null 2>&1; then
    echo "[zwaan-headless] Rust toolchain not found. Install via: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y" >&2
    exit 1
fi

# 2. Build & install zwaan + zwaand (explicitly without systemd)
echo "[zwaan-headless] Building Rust control plane (zwaan, zwaand)..."
ZWAAN_INSTALL_BIN="$PREFIX/bin" "$SCRIPT_DIR/install_zwaan.sh"

# 3. Build llama-server + reference adapter for the chosen backend
echo "[zwaan-headless] Building reference llama.cpp backend (backend=$BACKEND)..."
"$SCRIPT_DIR/build_backend.sh" "$BACKEND"

export PATH="$PREFIX/bin:$PATH"
export ZWAAN_REPO_ROOT="$REPO_ROOT"

echo "[zwaan-headless] Verifying environment with zwaan doctor..."
"$PREFIX/bin/zwaan" doctor || true

if [ "$START_DAEMON" = "1" ]; then
    LOG_FILE="${ZWAAN_LOG_FILE:-/tmp/zwaand.log}"
    echo "[zwaan-headless] Starting zwaand on http://$HOST:$PORT (log: $LOG_FILE)..."
    nohup "$PREFIX/bin/zwaand" --host "$HOST" --port "$PORT" --manage-backend >"$LOG_FILE" 2>&1 &
    DAEMON_PID=$!
    echo "$DAEMON_PID" > /tmp/zwaand.pid
    for _ in $(seq 1 40); do
        if curl -sf "http://$HOST:$PORT/health" >/dev/null 2>&1; then
            echo "[zwaan-headless] zwaand healthy (pid=$DAEMON_PID, url=http://$HOST:$PORT)"
            exit 0
        fi
        if ! kill -0 "$DAEMON_PID" 2>/dev/null; then
            echo "[zwaan-headless] zwaand exited early; tail $LOG_FILE:" >&2
            tail -n 40 "$LOG_FILE" >&2 || true
            exit 1
        fi
        sleep 0.25
    done
    echo "[zwaan-headless] Timed out waiting for /health; inspect $LOG_FILE" >&2
    exit 1
fi
