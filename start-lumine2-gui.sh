#!/usr/bin/env bash
# Lumine 2 control panel launcher for Linux: opens the panel that starts and stops the client.
set -uo pipefail
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP_DIR/client" || exit 1
if [[ ! -x .venv/bin/python ]]; then
    printf 'ERROR: client/.venv is missing. Run once: bash client/install.sh\n'
    read -r -p 'Press Enter to close ... ' _
    exit 1
fi
exec .venv/bin/python gui.py "$@"
