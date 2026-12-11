#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

SMTP_PORT="${SMTP_PORT:-1025}"
WEB_PORT="${WEB_PORT:-8025}"
CONTAINER_NAME="crypto-agent-mailpit"

# Check if port 1025 is already listening
if python3 -c "import socket; s=socket.socket(); s.settimeout(0.5); exit(0 if s.connect_ex(('127.0.0.1', ${SMTP_PORT})) == 0 else 1)" 2>/dev/null; then
    echo "Local SMTP inbox is already running!"
    echo "  -> SMTP endpoint : localhost:${SMTP_PORT}"
    echo "  -> Webmail UI    : http://localhost:${WEB_PORT}"
    exit 0
fi

# Option 1: System or project-local mailpit binary
if command -v mailpit >/dev/null 2>&1; then
    echo "Starting local 'mailpit' binary (SMTP :${SMTP_PORT}, Web UI :${WEB_PORT})..."
    nohup mailpit --smtp "127.0.0.1:${SMTP_PORT}" --listen "127.0.0.1:${WEB_PORT}" >/tmp/mailpit.log 2>&1 &
    sleep 1
    echo "Mailpit started! Open Webmail UI at: http://localhost:${WEB_PORT}"
    exit 0
elif [ -x "./bin/mailpit" ]; then
    echo "Starting './bin/mailpit' binary (SMTP :${SMTP_PORT}, Web UI :${WEB_PORT})..."
    nohup ./bin/mailpit --smtp "127.0.0.1:${SMTP_PORT}" --listen "127.0.0.1:${WEB_PORT}" >/tmp/mailpit.log 2>&1 &
    sleep 1
    echo "Mailpit started! Open Webmail UI at: http://localhost:${WEB_PORT}"
    exit 0
fi

# Option 2: Docker axllent/mailpit container
if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    echo "Starting Mailpit via Docker (axllent/mailpit) on ports ${SMTP_PORT} (SMTP) and ${WEB_PORT} (Web UI)..."
    docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
    docker run -d \
        --name "${CONTAINER_NAME}" \
        --restart unless-stopped \
        -p "127.0.0.1:${SMTP_PORT}:1025" \
        -p "127.0.0.1:${WEB_PORT}:8025" \
        axllent/mailpit
    echo "Mailpit container '${CONTAINER_NAME}' is live!"
    echo "  -> Webmail UI : http://localhost:${WEB_PORT}"
    echo "  -> Stop with  : docker stop ${CONTAINER_NAME}"
    exit 0
fi

# Option 3: Offer automatic user-space download of standalone Mailpit Linux binary into ./bin/mailpit
if [ "${1:-}" = "--install-binary" ]; then
    mkdir -p ./bin
    ARCH="$(uname -m)"
    case "$ARCH" in
        x86_64) MP_ARCH="amd64" ;;
        aarch64|arm64) MP_ARCH="arm64" ;;
        *) echo "Unsupported architecture: $ARCH" >&2; exit 1 ;;
    esac
    echo "Downloading standalone Mailpit binary (linux-${MP_ARCH}) into ./bin/mailpit..."
    curl -fsSL "https://github.com/axllent/mailpit/releases/latest/download/mailpit-linux-${MP_ARCH}.tar.gz" \
        | tar -xz -C ./bin mailpit
    chmod +x ./bin/mailpit
    echo "Starting './bin/mailpit' (SMTP :${SMTP_PORT}, Web UI :${WEB_PORT})..."
    nohup ./bin/mailpit --smtp "127.0.0.1:${SMTP_PORT}" --listen "127.0.0.1:${WEB_PORT}" >/tmp/mailpit.log 2>&1 &
    sleep 1
    echo "Mailpit started! Open Webmail UI at: http://localhost:${WEB_PORT}"
    exit 0
fi

echo "Neither Docker (running daemon) nor a local 'mailpit' binary was found."
echo "To install the standalone Mailpit binary locally into ./bin/mailpit without root or Docker, run:"
echo "  ./start_local_inbox.sh --install-binary"
echo "(Note: './run_now.sh' still works 100% offline without Mailpit and saves reports/LATEST_REPORT.pdf directly.)"
exit 1
