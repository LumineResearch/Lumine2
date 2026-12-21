#!/usr/bin/env bash
# Add the installed parts of Lumine 2 to the application menu, with the Lumine 2 icon (docs/icon.png).
# 将已安装的 Lumine 2 组件加入应用菜单，并使用 Lumine 2 图标（docs/icon.png）。
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
usage() {
    cat <<'EOF'
Usage: bash shortcuts.sh [--desktop] [--remove]
Adds "Lumine 2 Server" and "Lumine 2 Client" to the application menu for the parts installed
in this folder (server/install.sh, client/install.sh), with the Lumine 2 icon. Each opens a
terminal: the server starts with start.sh, the client asks which game to play.
  --desktop  also put them on the desktop
  --remove   remove them from the menu and the desktop
EOF
}
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
DESKTOP=0
REMOVE=0
while (($#)); do
    case "$1" in
        --desktop) DESKTOP=1 ;;
        --remove) REMOVE=1 ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown option: $1 (use --help)" ;;
    esac
    shift
done
[[ $(uname -s) == Linux ]] || fail 'Run shortcuts.sh on Linux. On Windows, run shortcuts.ps1 in PowerShell.'

MENU="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
DESK=${XDG_DESKTOP_DIR:-}
if [[ -z $DESK ]] && command -v xdg-user-dir >/dev/null; then DESK=$(xdg-user-dir DESKTOP 2>/dev/null || true); fi
DESK=${DESK:-$HOME/Desktop}

# One argument of an Exec line: quoted as the Desktop Entry specification asks, then escaped
# for the file itself (a backslash is written twice, % is a field code).
exec_argument() {
    local value=$1
    value=${value//\\/\\\\}
    value=${value//\"/\\\"}
    value=${value//\`/\\\`}
    value=${value//\$/\\\$}
    value=\"$value\"
    value=${value//\\/\\\\}
    printf '%s' "${value//%/%%}"
}

# write_entry FILE NAME COMMENT FOLDER COMMAND: COMMAND runs in FOLDER inside a terminal that
# stays open afterwards, so that errors can be read.
write_entry() {
    local file=$1 name=$2 comment=$3 folder=$4 command=$5 script
    script="cd -- \"\$1\" && $command; printf '\\nPress Enter to close this window. '; read -r _"
    {
        printf '[Desktop Entry]\nType=Application\nVersion=1.0\n'
        printf 'Name=%s\nComment=%s\n' "$name" "$comment"
        printf 'Exec=%s %s %s %s %s\n' "$(exec_argument bash)" "$(exec_argument -c)" \
            "$(exec_argument "$script")" "$(exec_argument lumine2)" "$(exec_argument "$folder")"
        printf 'Icon=%s\nTerminal=true\nCategories=Game;\nKeywords=Lumine;AI;Agent;\n' "${ICON//\\/\\\\}"
    } > "$file"
}

entries=()
[[ -x $ROOT/server/.venv/bin/python ]] && entries+=(server)
[[ -x $ROOT/client/.venv/bin/python ]] && entries+=(client)
if ((REMOVE)); then
    for part in server client; do
        rm -f -- "$MENU/lumine2-$part.desktop" "$DESK/lumine2-$part.desktop"
    done
    printf 'Removed the Lumine 2 shortcuts.\n'
    exit 0
fi
((${#entries[@]})) || fail 'Neither the server nor the client is installed here. Run server/install.sh or client/install.sh first.'
# The PNG, not the SVG: desktops draw SVG icons with different renderers (KDE Plasma: QtSvg).
ICON=$ROOT/docs/icon.png
[[ -f $ICON ]] || fail "Missing $ICON"

mkdir -p -- "$MENU"
for part in "${entries[@]}"; do
    file="$MENU/lumine2-$part.desktop"
    if [[ $part == server ]]; then
        write_entry "$file" 'Lumine 2 Server' 'Start the Lumine 2 inference server' "$ROOT/server" \
            'bash start.sh --idle-reset-secs 3600'
    else
        write_entry "$file" 'Lumine 2 Client' 'Play a game with Lumine 2' "$ROOT/client" './.venv/bin/python run.py'
    fi
    printf 'Added %s\n' "$file"
    if ((DESKTOP)); then
        mkdir -p -- "$DESK"
        install -m 755 -- "$file" "$DESK/lumine2-$part.desktop"
        # GNOME and Cinnamon only launch desktop files they were told to trust.
        command -v gio >/dev/null && gio set "$DESK/lumine2-$part.desktop" metadata::trusted true 2>/dev/null || true
        printf 'Added %s\n' "$DESK/lumine2-$part.desktop"
    fi
done
command -v update-desktop-database >/dev/null && update-desktop-database "$MENU" 2>/dev/null || true
