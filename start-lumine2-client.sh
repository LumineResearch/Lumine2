#!/usr/bin/env bash
# Lumine 2 Linux client launcher. Start the server first; the game must be open.
set -uo pipefail
APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CLIENT_DIR="$APP_DIR/client"
export MODEL_API_URL="${MODEL_API_URL:-http://127.0.0.1:8000/v1/chat/completions}"
HEALTH_URL="${MODEL_API_URL%/v1/chat/completions}/health"

printf '\n=== Lumine 2 Linux Client ===\n'
printf 'Server:  %s\n' "$MODEL_API_URL"
printf 'Spiel:   muss bereits laufen (Proton/Wine oder nativ)\n'
printf 'Stoppen: Strg+C oder Ctrl+F12\n\n'

if ! curl -fsS --max-time 3 "$HEALTH_URL" >/dev/null 2>&1; then
    printf 'FEHLER: Server nicht erreichbar unter %s\n' "$HEALTH_URL"
    printf 'Starte zuerst die Desktop-Verknuepfung "Lumine 2 AI Server".\n'
    read -r -p 'Enter zum Schliessen ... ' _
    exit 1
fi

cd "$CLIENT_DIR" || exit 1
if [[ ! -x .venv/bin/python ]]; then
    printf 'FEHLER: client/.venv fehlt. Einmalig ausfuehren: bash client/install.sh\n'
    read -r -p 'Enter zum Schliessen ... ' _
    exit 1
fi
exec .venv/bin/python run.py "$@"
