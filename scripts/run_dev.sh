#!/usr/bin/env bash
set -euo pipefail

# Run Aura backend locally.
# Usage:
#   ./scripts/run_dev.sh            # real model (needs GPU + deps)
#   AURA_DEMO_MODE=true ./scripts/run_dev.sh   # mock responses, no model

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR/backend"

export HOST="${HOST:-0.0.0.0}"
export PORT="${PORT:-8000}"
export AURA_DEMO_MODE="${AURA_DEMO_MODE:-${DEMO_MODE:-false}}"

python -m uvicorn app.main:app --host "$HOST" --port "$PORT" --reload
