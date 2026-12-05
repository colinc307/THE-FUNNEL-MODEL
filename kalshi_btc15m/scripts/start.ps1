# Start (or resume) recording, live predictions and the dashboard on Windows. Paper trading only.
#
#   .\scripts\start.ps1               start whatever is not already running
#   .\scripts\start.ps1 -Port 8080    dashboard on another port
#   .\scripts\start.ps1 -Stop         stop all three
#
# Safe to run repeatedly: a process that is already running is skipped (and each one also holds a
# lock file, so a second copy would exit on its own). Any downtime gap is filled from 1-minute
# candles first. Processes run hidden in the background; logs go to data\<name>.log.
# If scripts are blocked:  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
param(
    [int]$Port = $(if ($env:BTC15M_WEB_PORT) { [int]$env:BTC15M_WEB_PORT } else { 8000 }),
    [switch]$Stop
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
New-Item -ItemType Directory -Force -Path (Join-Path $root "data") | Out-Null

# Python: the repo's virtual environment if there is one, else whatever `python` is on PATH.
$python = @(
    (Join-Path $root ".venv\Scripts\python.exe"),
    (Join-Path (Split-Path -Parent $root) ".venv\Scripts\python.exe")
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $python) { $python = (Get-Command python -ErrorAction Stop).Source }

function Get-Btc15m([string]$name) {
    Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" |
        # matches both `python -m btc15m <name>` and the `btc15m <name>` command (btc15m.exe launcher)
        Where-Object { $_.CommandLine -match "btc15m(\.exe)?`"?\s+$name(\s|$)" }
}

if ($Stop) {
    foreach ($name in "record", "predict", "web", "daily") {
        Get-Btc15m $name | ForEach-Object {
            Stop-Process -Id $_.ProcessId -Force
            Write-Host "stopped $name (pid $($_.ProcessId))"
        }
    }
    exit 0
}

Write-Host "filling any downtime gap (log: data\backfill.log)..."
# Start-Process does the redirection: in Windows PowerShell 5.1, redirecting a program's stderr with
# *>> turns every log line into an error record, which $ErrorActionPreference = "Stop" treats as fatal.
$bf = Start-Process -FilePath $python -ArgumentList @("-m", "btc15m", "backfill", "--days", "2") `
    -WorkingDirectory $root -NoNewWindow -Wait -PassThru `
    -RedirectStandardOutput (Join-Path $root "data\backfill.out.log") `
    -RedirectStandardError (Join-Path $root "data\backfill.log")
if ($bf.ExitCode -ne 0) { Write-Host "gap backfill failed (continuing; see data\backfill.log)" }

function Start-Btc15m([string]$name, [string[]]$extra = @()) {
    if (Get-Btc15m $name) { Write-Host "$name already running"; return }
    $p = Start-Process -FilePath $python -ArgumentList (@("-m", "btc15m", $name) + $extra) `
        -WorkingDirectory $root -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $root "data\$name.out.log") `
        -RedirectStandardError (Join-Path $root "data\$name.log")
    Write-Host "started $name (pid $($p.Id))"
    Start-Sleep -Seconds 2
}

Start-Btc15m "record"
Start-Btc15m "predict"
Start-Btc15m "web" @("--port", "$Port")
Start-Btc15m "daily" @("--loop")        # every candle collected + retrain once a day
Write-Host "dashboard: http://localhost:$Port   (stop everything: .\scripts\start.ps1 -Stop)"
