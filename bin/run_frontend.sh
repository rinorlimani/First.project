#!/usr/bin/env bash
# run_frontend.sh  –  Start the DriveSafe AI React frontend
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRONTEND_DIR="$(dirname "$SCRIPT_DIR")/src/frontend"
cd "$FRONTEND_DIR"

echo "🛡️  DriveSafe AI – Frontend"
echo "================================"

# Check Node version
node --version 2>&1 | grep -E "v(18|19|20|21|22)" > /dev/null || {
  echo "❌ Node.js 18+ required"
  exit 1
}

# Install dependencies
if [ ! -d "node_modules" ]; then
  echo "Installing npm packages…"
  npm install
fi

export REACT_APP_API_URL="${REACT_APP_API_URL:-http://localhost:8000}"
echo "API endpoint: $REACT_APP_API_URL"
echo "Starting frontend at http://localhost:3000"
echo ""

exec npm start
