#!/bin/sh
# ==============================================================================
# DermAI Application Startup Script (Executes strictly as UID 1001)
# ==============================================================================
set -e

echo "[STARTUP] Initializing DermAI runtime environment as $(whoami) (UID $(id -u))..."

# 1. Non-root persistent storage write probe
python -c "
import sys, os
from pathlib import Path

for d in ['/app/uploads/cases', '/app/models']:
    p = Path(d)
    p.mkdir(parents=True, exist_ok=True)
    probe = p / f'.probe_{os.getpid()}.tmp'
    try:
        probe.write_bytes(b'ok')
        probe.unlink()
    except Exception as e:
        sys.stderr.write(f'[FATAL] Non-root storage check failed on {d}: {e}\n')
        sys.exit(1)
" || {
    echo "[FATAL] Storage permission check failed. Halting startup."
    exit 1
}

# 2. Provision and verify production model checkpoint
python /app/download_model.py || {
    echo "[FATAL] Model provisioning or verification failed. Halting deployment."
    exit 1
}

# 3. Resolve dynamic port (Render supplies $PORT; default to 8000)
PORT="${PORT:-8000}"
echo "[STARTUP] Starting Uvicorn on 0.0.0.0:${PORT} as UID $(id -u)..."

# 4. Exec Uvicorn as PID 1
exec uvicorn main:app --host 0.0.0.0 --port "$PORT"
