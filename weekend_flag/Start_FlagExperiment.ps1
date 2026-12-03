# Run from any PowerShell location; uses installed Windows project .venv.
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$py = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { throw "Missing project Python: $py" }
Push-Location $root
try {
    Write-Host 'Running read-only preflight: no models will be created unless this passes.'
    & $py -m weekend_flag.controller --check
    if ($LASTEXITCODE -ne 0) { throw 'Preflight FAILED; nothing was started.' }
    $queue = Join-Path $root 'results\exp_flag276_weekend_v1'
    if (-not (Test-Path $queue)) { New-Item $queue -ItemType Directory | Out-Null }
    if (Test-Path (Join-Path $queue 'controller.lock')) { throw 'Queue lock already present. Do not launch twice.' }
    if ((Test-Path (Join-Path $queue 'controller_stdout.log')) -or (Test-Path (Join-Path $queue 'controller_stderr.log'))) {
        throw 'Prior controller log files already exist. Do not overwrite. Inspect status.'
    }
    $process = Start-Process -FilePath $py `
        -ArgumentList @('-u','-m','weekend_flag.controller','--run') `
        -WorkingDirectory $root -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $queue 'controller_stdout.log') `
        -RedirectStandardError (Join-Path $queue 'controller_stderr.log')
    Write-Host "Started experimental queue with PID $($process.Id). Training begins only after second preflight passes."
    Write-Host 'To check: powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\weekend_flag\Status_FlagExperiment.ps1'
} finally { Pop-Location }
