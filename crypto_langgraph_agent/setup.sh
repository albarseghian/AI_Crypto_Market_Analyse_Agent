#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "=== [1/5] Checking Python 3.11+ ==="
PYTHON_BIN=""
for candidate in python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
        ver=$("$candidate" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
        major="${ver%%.*}"
        minor="${ver##*.}"
        if [ "$major" -eq 3 ] && [ "$minor" -ge 11 ]; then
            PYTHON_BIN="$candidate"
            break
        fi
    fi
done

if [ -z "$PYTHON_BIN" ]; then
    echo "ERROR: Python 3.11+ is required." >&2
    exit 1
fi
echo "Using $($PYTHON_BIN --version)"

echo "=== [2/5] Creating virtual environment (.venv) & installing dependencies ==="
if [ ! -d ".venv" ]; then
    "$PYTHON_BIN" -m venv .venv
fi
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

mkdir -p data artifacts reports docs

if [ ! -f ".env" ]; then
    cp .env.example .env
    echo "Created .env from .env.example (100% local archiving + optional Mailpit localhost:1025 configured)."
fi

echo "=== [3/5] Checking Ollama service & model ==="
MODEL_NAME=$(grep -E '^OLLAMA_MODEL=' .env | cut -d'=' -f2 | tr -d '[:space:]' || true)
MODEL_NAME="${MODEL_NAME:-llama3.2}"

if command -v ollama >/dev/null 2>&1; then
    if ! ollama list >/dev/null 2>&1; then
        echo "Ollama daemon not responding; attempting to start 'ollama serve' in background..."
        nohup ollama serve >/tmp/ollama_serve.log 2>&1 &
        sleep 3
    fi
    if ollama list | awk 'NR>1 {print $1}' | grep -Eq "^${MODEL_NAME}(:|$)"; then
        echo "Ollama model '${MODEL_NAME}' is already available."
    else
        echo "Pulling Ollama model '${MODEL_NAME}'..."
        ollama pull "${MODEL_NAME}" || {
            echo "Warning: Failed to pull ${MODEL_NAME}, trying fallback qwen2.5:7b..."
            ollama pull qwen2.5:7b
        }
    fi
else
    echo "WARNING: 'ollama' CLI not found on PATH. Please install Ollama from https://ollama.com"
fi

echo "=== [4/5] Running initial ML model training ==="
.venv/bin/python -m ml.train

echo "=== [5/5] Exporting LangGraph workflow diagram ==="
.venv/bin/python -m agent.graph --export-diagram

echo "Setup complete! Run './run_now.sh' anytime or '.venv/bin/python scheduler.py' for the 10:00 PM daemon."
