#!/usr/bin/env bash
# AMD ROCm 服务端环境配置与保存脚本（适用于 Linux / WSL2 + AMD Radeon RX 7900 XTX 等 ROCm GPU）。
# Server setup helper for AMD ROCm GPUs (Linux / WSL2).
set -euo pipefail
APP_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
CACHE_DIR="$APP_DIR/.install-cache"
MODEL_DIR=${MODEL_PATH:-}
VENV_DIR=${VENV_DIR:-$HOME/.venvs/lumine2-rocm}
ROCM_PATH=${ROCM_PATH:-/opt/rocm}

usage() {
    cat <<'EOF'
Usage: bash server/install_rocm.sh [--model-path /path/to/checkpoint] [--venv /path/to/venv]
Configures launch.env for AMD ROCm (including WSL2 DXG detection) and runs sash.check_install --smoke.
EOF
}
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
while (($#)); do
    case "$1" in
        --model-path) (($# >= 2)) || fail '--model-path needs a directory'; MODEL_DIR=$2; shift 2 ;;
        --venv) (($# >= 2)) || fail '--venv needs a directory'; VENV_DIR=$2; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown option: $1 (use --help)" ;;
    esac
done

[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || fail 'Run this script in Linux x86_64 / WSL2.'
[[ -d "$ROCM_PATH" ]] || fail "ROCm directory not found at $ROCM_PATH. Install ROCm first."
[[ -x "$VENV_DIR/bin/python" ]] || fail "Python venv not found at $VENV_DIR. Create it with ROCm PyTorch + Triton first."

if [[ -f "$CACHE_DIR/launch.env" ]]; then
    # shellcheck disable=SC1091
    source "$CACHE_DIR/launch.env"
    MODEL_DIR=${MODEL_DIR:-${LUMINE_MODEL_PATH:-}}
fi
if [[ -z "$MODEL_DIR" ]]; then
    MODEL_DIR="$HOME/models/Lumine2"
fi
[[ -f "$MODEL_DIR/config.json" ]] || fail "No config.json in '$MODEL_DIR'. Download Lumine2 weights first."
MODEL_DIR=$(cd -- "$MODEL_DIR" && pwd)

export ROCM_PATH
export PATH="$ROCM_PATH/bin:$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/' | paste -sd:)"
export LD_LIBRARY_PATH="$ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CC="${CC:-/usr/bin/gcc}"
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL="${TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL:-1}"

IS_WSL=0
if [[ -e /dev/dxg ]]; then
    IS_WSL=1
    export HSA_ENABLE_DXG_DETECTION="${HSA_ENABLE_DXG_DETECTION:-1}"
    export ROCPROFILER_REGISTER_ENABLED="${ROCPROFILER_REGISTER_ENABLED:-0}"
    if [[ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
        export HSA_OVERRIDE_GFX_VERSION
    elif "$ROCM_PATH/bin/rocminfo" 2>/dev/null | grep -q 'gfx1100'; then
        export HSA_OVERRIDE_GFX_VERSION=11.0.0
    fi
fi

mkdir -p "$CACHE_DIR"
export PYTHONPATH="$APP_DIR${PYTHONPATH:+:$PYTHONPATH}"

printf '\n[1/2] 验证 AMD ROCm GPU 与 SASH 内核 / Verifying AMD ROCm GPU and SASH kernels\n'
"$VENV_DIR/bin/python" -m sash.check_install --smoke

printf '\n[2/2] 保存启动配置 / Saving launch configuration\n'
tmp_env="$CACHE_DIR/launch.env.tmp.$$"
{
    printf 'LUMINE_MODEL_PATH=%q\n' "$MODEL_DIR"
    printf 'LUMINE_VENV_DIR=%q\n' "$VENV_DIR"
    printf 'LUMINE_ROCM_PATH=%q\n' "$ROCM_PATH"
    printf 'LUMINE_CC=%q\n' "$CC"
    printf 'LUMINE_TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=%q\n' "$TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"
    if ((IS_WSL)); then
        printf 'LUMINE_HSA_ENABLE_DXG_DETECTION=%q\n' "${HSA_ENABLE_DXG_DETECTION:-1}"
        printf 'LUMINE_ROCPROFILER_REGISTER_ENABLED=%q\n' "${ROCPROFILER_REGISTER_ENABLED:-0}"
        if [[ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
            printf 'LUMINE_HSA_OVERRIDE_GFX_VERSION=%q\n' "$HSA_OVERRIDE_GFX_VERSION"
        fi
    fi
} > "$tmp_env"
mv -f "$tmp_env" "$CACHE_DIR/launch.env"

printf '\nAMD ROCm server setup complete!\n'
printf 'Start server with: cd "%s" && bash start.sh --idle-reset-secs 3600\n' "$APP_DIR"
