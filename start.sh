#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
# FaceGuard – Quick Start Script
# ─────────────────────────────────────────────────────────────
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo ""
echo "  ██████╗  ██████╗  ██████╗ ███████╗"
echo " ██╔════╝ ██╔═══██╗██╔════╝ ██╔════╝"
echo " ██║  ███╗██║   ██║██║  ███╗█████╗  "
echo " ██║   ██║██║   ██║██║   ██║██╔══╝  "
echo " ╚██████╔╝╚██████╔╝╚██████╔╝███████╗"
echo "  ╚═════╝  ╚═════╝  ╚═════╝ ╚══════╝"
echo "  FaceGuard – Masked Face Recognition"
echo ""

# ── Python check ──────────────────────────────────────────────
if ! command -v python3 &>/dev/null; then
  echo "[ERROR] Python 3 is required. Please install Python 3.9+."
  exit 1
fi

PYTHON=python3

# ── Virtual env ───────────────────────────────────────────────
if [ ! -d ".venv" ]; then
  echo "[SETUP] Creating virtual environment…"
  $PYTHON -m venv .venv
fi

source .venv/bin/activate
PYTHON=".venv/bin/python"

# ── Dependencies ──────────────────────────────────────────────
echo "[SETUP] Installing / verifying dependencies…"
pip install -q --upgrade pip
pip install -q -r requirements.txt

# ── Launch ────────────────────────────────────────────────────
echo ""
echo "[START] FaceGuard starting on http://localhost:8000"
echo "        Press Ctrl+C to stop."
echo ""

cd backend
$PYTHON -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload --log-level info
