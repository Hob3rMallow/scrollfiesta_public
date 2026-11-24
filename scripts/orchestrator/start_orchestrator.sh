#!/usr/bin/env bash
# Start the locally registered scheduler in the background.
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
CONFIG=${1:-${ORCH_CONFIG:-configs/orchestrator/orchestrator.json}}
mkdir -p output/orchestrator
LOG=${ORCH_LOG:-output/orchestrator/orchestrator.log}
if [ -e output/orchestrator/HOLD_START ]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] start_orchestrator: held by output/orchestrator/HOLD_START" >> "$LOG"
    exit 0
fi
PY=python/.venv/bin/python
[ -x "$PY" ] || PY=python3
EXE=$("$PY" - <<'EOF'
import os, sys
sys.path.insert(0, 'scripts')
import engine_audit
p = engine_audit.resolve('orchestrator')['path']
print(p if os.path.isabs(p) else os.path.join(os.getcwd(), p))
EOF
)
if [ ! -x "$EXE" ]; then
    echo "start_orchestrator: the orchestrator engine of this machine is not registered ($EXE is not here)." >&2
    echo "  build it and register it: python3 scripts/engine_audit.py register-local build/cmake/linux-gcc/bin" >&2
    exit 2
fi
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] start_orchestrator: $EXE serve $CONFIG" >> "$LOG"
setsid nohup "$EXE" serve "$CONFIG" >> "$LOG" 2>&1 < /dev/null &
echo "orchestrator started (pid $!); log $LOG"
