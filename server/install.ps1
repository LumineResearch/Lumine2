# Install the native Windows x64 server with matching CUDA PyTorch and FlashAttention wheels.
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
if (-not [Environment]::Is64BitOperatingSystem -or $env:OS -ne 'Windows_NT') {
    throw 'This installer requires 64-bit Windows.'
}

$uv = (Get-Command uv -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1).Source
if (-not $uv) { throw 'Install uv (winget install --id astral-sh.uv), reopen PowerShell and rerun this script.' }
$venv = Join-Path $PSScriptRoot '.venv-windows'
$python = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    if (Test-Path -LiteralPath $venv) { throw 'server/.venv-windows already exists but is not a Windows environment.' }
    & $uv venv --python 3.13 $venv
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
& $python -c "import platform,sys,sysconfig; sys.exit(0 if sys.version_info[:2] == (3,13) and platform.machine() == 'AMD64' and not sysconfig.get_config_var('Py_GIL_DISABLED') else 'Expected standard CPython 3.13 x64 in server/.venv-windows')"
if ($LASTEXITCODE) { exit $LASTEXITCODE }

& $uv pip install --python $python --index-url https://download.pytorch.org/whl/cu130 'torch==2.12.0+cu130' 'torchvision==0.27.0+cu130'
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$checkGpu = @'
import sys
import torch

if not torch.cuda.is_available():
    sys.exit("CUDA is unavailable. Check the NVIDIA Windows driver and its CUDA 13.0 support.")
major, minor = torch.cuda.get_device_capability()
print(f"Detected {torch.cuda.get_device_name()} (CUDA compute capability {major}.{minor})")
if (major, minor) < (8, 9):
    sys.exit("This FP8 inference engine requires CUDA compute capability 8.9 or later.")
'@
$checkGpu | & $python -
if ($LASTEXITCODE) { exit $LASTEXITCODE }
# The prebuilt Windows FA2 extension must match both the CUDA and PyTorch ABI.
$wheelName = 'flash_attn-2.8.3+cu130torch2.12-cp313-cp313-win_amd64.whl'
$wheelDir = Join-Path $PSScriptRoot '.install-cache\wheels'
$wheel = Join-Path $wheelDir $wheelName
$release = 'https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.9.25'
$sha256 = '9785f431f5504dce39869e8bea394219034d668f602bfcfa283fa0b588c74dcf'
if (-not (Test-Path -LiteralPath $wheel)) {
    New-Item -ItemType Directory -Force -Path $wheelDir | Out-Null
    $pending = Join-Path $wheelDir ([IO.Path]::GetRandomFileName())
    try {
        & curl.exe --fail --location --retry 3 --output $pending "$release/$wheelName"
        if ($LASTEXITCODE) { exit $LASTEXITCODE }
        if ((Get-FileHash -LiteralPath $pending).Hash -ne $sha256) { throw 'FlashAttention wheel checksum mismatch.' }
        try { [IO.File]::Move($pending, $wheel) }
        catch [IO.IOException] {
            # Another installer may have published the same wheel meanwhile.
            if (-not (Test-Path -LiteralPath $wheel -PathType Leaf)) { throw }
        }
    } finally {
        if (Test-Path -LiteralPath $pending) { Remove-Item -LiteralPath $pending }
    }
}
if ((Get-FileHash -LiteralPath $wheel).Hash -ne $sha256) { throw "Invalid wheel checksum: $wheel" }
& $uv pip install --python $python $wheel --editable $PSScriptRoot
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $python -X utf8 -m sash.check_install --smoke
if ($LASTEXITCODE) { exit $LASTEXITCODE }
Write-Host 'GPU smoke test passed. Start with .\start.ps1 -ModelPath <checkpoint-directory>'
