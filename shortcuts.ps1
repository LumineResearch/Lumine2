# Add the installed parts of Lumine 2 to the Start menu, with the Lumine 2 icon (docs\icon.ico).
# 将已安装的 Lumine 2 组件加入开始菜单，并使用 Lumine 2 图标（docs\icon.ico）。
# Usage: powershell -ExecutionPolicy Bypass -File .\shortcuts.ps1 [-Desktop] [-Remove]
#   -Desktop  also put them on the desktop
#   -Remove   remove them from the Start menu and the desktop
# The Server shortcut is for a native Windows server (server\install.ps1). A server in WSL2,
# the default setup, is started from WSL2; this script then adds the Client shortcut only.
# Lumine 2 Server 快捷方式仅适用于原生 Windows 服务端（server\install.ps1）。默认的 WSL2
# 服务端需在 WSL2 中启动，此时本脚本只创建客户端快捷方式。
[CmdletBinding()]
param([switch]$Desktop, [switch]$Remove)
$ErrorActionPreference = 'Stop'
if ($env:OS -ne 'Windows_NT') { throw 'Run shortcuts.ps1 in Windows PowerShell. On Linux, run shortcuts.sh.' }

$folders = @([Environment]::GetFolderPath('Programs'))
if ($Desktop -or $Remove) { $folders += [Environment]::GetFolderPath('Desktop') }
$names = @('Lumine 2 Server', 'Lumine 2 Client')
if ($Remove) {
    foreach ($folder in $folders) {
        foreach ($name in $names) { Remove-Item -LiteralPath (Join-Path $folder "$name.lnk") -ErrorAction SilentlyContinue }
    }
    Write-Host 'Removed the Lumine 2 shortcuts.'
    return
}

$icon = Join-Path $PSScriptRoot 'docs\icon.ico'
if (-not (Test-Path -LiteralPath $icon -PathType Leaf)) { throw "Missing $icon" }
$powershell = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
function Quote([string]$Text) { "'" + $Text.Replace("'", "''") + "'" }

# Each shortcut opens PowerShell in the part's folder and keeps it open afterwards (-NoExit), so
# that errors can be read. The server starts with start.ps1; the client asks which game to play.
$parts = @()
$server = Join-Path $PSScriptRoot 'server'
$serverInstalled = (Test-Path -LiteralPath (Join-Path $server '.venv-windows\Scripts\python.exe')) -or
    (Test-Path -LiteralPath (Join-Path $server '.venv\Scripts\python.exe'))
if ($serverInstalled) {
    # By name: after "&", PowerShell would bind a bare --idle-reset-secs to start.ps1's first
    # positional parameter (the model path) instead of passing it on to the server.
    $parts += @{ Name = $names[0]; Folder = $server; Description = 'Start the Lumine 2 inference server'
                 Command = '& ' + (Quote (Join-Path $server 'start.ps1')) + " -ServerArgs '--idle-reset-secs','3600'" }
}
$client = Join-Path $PSScriptRoot 'client'
$clientPython = Join-Path $client '.venv\Scripts\python.exe'
if (Test-Path -LiteralPath $clientPython) {
    $parts += @{ Name = $names[1]; Folder = $client; Description = 'Play a game with Lumine 2'
                 Command = '& ' + (Quote $clientPython) + ' run.py' }
}
if (-not $parts) { throw 'Neither the server nor the client is installed here. Run server\install.ps1 or client\install.ps1 first.' }
if (-not $serverInstalled) {
    Write-Host 'No native Windows server is installed here, so no Server shortcut is added. Start a server in WSL2 from WSL2.'
}

$shell = New-Object -ComObject WScript.Shell
foreach ($folder in $folders) {
    foreach ($part in $parts) {
        $path = Join-Path $folder "$($part.Name).lnk"
        $link = $shell.CreateShortcut($path)
        $link.TargetPath = $powershell
        $link.Arguments = '-NoExit -NoProfile -ExecutionPolicy Bypass -Command "' + $part.Command.Replace('"', '\"') + '"'
        $link.WorkingDirectory = $part.Folder
        $link.IconLocation = "$icon,0"
        $link.Description = $part.Description
        $link.Save()
        Write-Host "Added $path"
    }
}
