#!/usr/bin/env bash
# Control panel launcher (Linux): client/docs/INSTALL.md "Control panel".
# Opens the panel that starts and stops the client; works from any directory,
# for example from a desktop launcher. Options are passed on to gui.py.
set -uo pipefail
APP_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$APP_DIR" || exit 1
if [[ ! -x .venv/bin/python ]]; then
    printf 'ERROR: client/.venv is missing. Run once: bash client/install.sh\n' >&2
    # Started from a file manager, the terminal would close before this is read.
    if [[ -t 0 ]]; then
        read -r -p 'Press Enter to close ... ' _
    fi
    exit 1
fi
exec .venv/bin/python gui.py "$@"
