#!/bin/bash
set -e

DATA_DIR="${TOKEN_TOOL_DATA_DIR:-/data}"
mkdir -p "$DATA_DIR"

echo "=== TokReduce Server ==="
echo "Data dir: $DATA_DIR"

# Start backend
echo "[1/2] Starting backend..."
export PYTHONPATH="/app${PYTHONPATH:+:$PYTHONPATH}"
cd /app
python -m uvicorn src.engine.main:app --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

# Start frontend
echo "[2/2] Starting frontend..."
cd /app/src/app/frontend
npx next start -p 3000 &
FRONTEND_PID=$!

echo ""
echo "  Backend  : http://localhost:8000"
echo "  Frontend : http://localhost:3000"
echo "  Health   : http://localhost:8000/health"
echo ""

cleanup() {
    kill $BACKEND_PID $FRONTEND_PID 2>/dev/null
    exit 0
}
trap cleanup SIGTERM SIGINT
wait
