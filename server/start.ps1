# Run the original SASH API on localhost. The checkpoint path may also be set in MODEL_PATH.
[CmdletBinding()]
param(
    [string]$ModelPath = $env:MODEL_PATH,
    [ValidateRange(1, 65535)][int]$Port = 8000,
    [string[]]$ServerArgs = @()
)
$ErrorActionPreference = 'Stop'
if (-not $ModelPath) { throw 'Supply -ModelPath <checkpoint-directory> or set MODEL_PATH.' }
$checkpoint = (Resolve-Path -LiteralPath $ModelPath).ProviderPath
if (-not (Test-Path -LiteralPath (Join-Path $checkpoint 'config.json') -PathType Leaf)) {
    throw "No config.json in $checkpoint"
}
$index = Join-Path $checkpoint 'model.safetensors.index.json'
if (Test-Path -LiteralPath $index -PathType Leaf) {
    $weights = (Get-Content -Raw -Encoding UTF8 -LiteralPath $index | ConvertFrom-Json).weight_map
    foreach ($shard in ($weights.PSObject.Properties.Value | Sort-Object -Unique)) {
        if (-not (Test-Path -LiteralPath (Join-Path $checkpoint $shard) -PathType Leaf)) {
            throw "Incomplete checkpoint in $checkpoint. Missing $shard"
        }
    }
} elseif (-not (Get-ChildItem -LiteralPath $checkpoint -Filter '*.safetensors' -File)) {
    throw "No safetensors model weights in $checkpoint"
}
$venv = Join-Path $PSScriptRoot '.venv-windows'
$python = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venv)) {
    # Earlier native installations used .venv. A Linux venv has no Scripts/python.exe.
    $python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
}
if (-not (Test-Path -LiteralPath $python)) { throw 'Run server/install.ps1 first.' }
$previousModelPath = $env:MODEL_PATH
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:MODEL_PATH = $checkpoint
    & $python -X utf8 -m sash.server --host 127.0.0.1 --port $Port --idle-reset-secs 3600 @ServerArgs
    exit $LASTEXITCODE
} finally {
    $env:MODEL_PATH = $previousModelPath
    Pop-Location
}
