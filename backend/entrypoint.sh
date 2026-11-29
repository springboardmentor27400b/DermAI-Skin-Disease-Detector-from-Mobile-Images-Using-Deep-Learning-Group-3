#!/bin/sh
set -e

# ==============================================================================
# DermAI Container Entrypoint (Runs as root, drops to UID 1001 via gosu)
# ==============================================================================

MARKER="/app/uploads/.dermai_volume_initialized"
TEMP_MARKER="/app/uploads/.dermai_volume_init.tmp"

if [ -d "/app/uploads" ]; then
    mkdir -p /app/uploads/cases

    if [ ! -f "$MARKER" ]; then
        echo "[ENTRYPOINT] Persistent storage volume uninitialized. Executing first-time setup for UID 1001..."

        # Remove any stale temporary marker from a prior interrupted initialization
        rm -f "$TEMP_MARKER"

        # Apply ownership and least-privilege modes (0750 dirs, 0640 files) across all depths
        chown -R dermai:dermai /app/uploads
        find /app/uploads -type d -exec chmod 0750 {} +
        find /app/uploads -type f -exec chmod 0640 {} +

        # Create temporary marker and protect it before atomic rename
        touch "$TEMP_MARKER"
        chown dermai:dermai "$TEMP_MARKER"
        chmod 0640 "$TEMP_MARKER"

        # Atomically commit initialization state
        mv "$TEMP_MARKER" "$MARKER"
        echo "[ENTRYPOINT] Persistent volume successfully initialized and verified for UID 1001."
    else
        # Steady-state: Volume was verified on a prior deploy.
        # Fast-path verification: verify mount root ownership only (0 milliseconds overhead)
        chown dermai:dermai /app/uploads /app/uploads/cases
        chmod 0750 /app/uploads /app/uploads/cases
    fi
fi

# Drop root privileges cleanly and execute container command as dermai (UID 1001)
exec gosu dermai "$@"
