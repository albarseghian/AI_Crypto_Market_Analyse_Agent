#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -x ".venv/bin/python" ]; then
    echo "Virtual environment (.venv) not found. Running ./setup.sh first..."
    bash ./setup.sh
fi

exec .venv/bin/python run_now.py "$@"
