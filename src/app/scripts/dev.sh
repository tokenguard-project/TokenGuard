#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
APP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

if [ -x "$APP_DIR/backend/.venv/bin/python" ]; then
  PYTHON_BIN="$APP_DIR/backend/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
else
  PYTHON_BIN="python"
fi

echo "======================================"
echo "  TokReduce Dev Mode (Linux/Mac)"
echo "======================================"
echo ""

# Backend
echo "[1/3] Starting backend..."
cd "$REPO_ROOT"
"$PYTHON_BIN" -m pip install -r "$APP_DIR/backend/requirements.txt" 2>/dev/null || true
PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
  "$PYTHON_BIN" -m uvicorn src.engine.main:app --app-dir "$REPO_ROOT" --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!
echo "       Backend PID: $BACKEND_PID"

# Frontend
echo "[2/3] Starting frontend..."
cd "$APP_DIR/frontend"
npm install 2>/dev/null || true
NEXT_PUBLIC_API_BASE_URL="http://127.0.0.1:8000" npx next dev --webpack -p 3000 &
FRONTEND_PID=$!
echo "       Frontend PID: $FRONTEND_PID"

# Desktop
echo "[3/3] Starting Electron desktop..."
cd "$APP_DIR/desktop"
npm install 2>/dev/null || true
npx tsc && npx electron . &
DESKTOP_PID=$!
echo "       Desktop PID: $DESKTOP_PID"

echo ""
echo "All services started."
echo "  Backend  : http://localhost:8000"
echo "  Frontend : http://localhost:3000"
echo "  Desktop  : Electron window + tray"
echo ""
echo "Press Ctrl+C to stop all."

cleanup() {
  echo ""
  echo "Stopping services..."
  kill $BACKEND_PID 2>/dev/null || true
  kill $FRONTEND_PID 2>/dev/null || true
  kill $DESKTOP_PID 2>/dev/null || true
  wait
  echo "Done."
}

trap cleanup EXIT INT TERM
wait
