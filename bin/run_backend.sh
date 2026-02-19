#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# run_backend.sh  –  Start the DriveSafe AI FastAPI backend
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

echo "🛡️  DriveSafe AI – Backend"
echo "================================"

# Activate virtualenv if present
if [ -d ".venv" ]; then
  source .venv/bin/activate
  echo "✓ Activated virtual environment"
fi

# Check Python version
python --version 2>&1 | grep -E "Python 3\.(1[0-9]|[2-9][0-9])" > /dev/null || {
  echo "❌ Python 3.10+ required"
  exit 1
}

# Install dependencies if needed
if ! python -c "import fastapi" 2>/dev/null; then
  echo "Installing dependencies…"
  pip install -r requirements.txt
fi

# Optional: Create models directory
mkdir -p models/trained

echo "Starting server at http://localhost:8000"
echo "API docs: http://localhost:8000/docs"
echo ""

exec uvicorn src.backend.app:app \
  --host 0.0.0.0 \
  --port 8000 \
  --reload \
  --log-level info
