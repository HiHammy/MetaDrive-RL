# Launch a local Windows background worker. Does not itself train anything.
# The worker will run up to five independent trainers concurrently in each batch.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$Queue = Join-Path $Root 'results\exp20_queue_v3'
$Lock = Join-Path $Queue 'queue.running.lock'
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Python missing: $Python" }
if (Test-Path -LiteralPath $Lock) { throw "Queue lock already exists; inspect Status_20Seed.ps1 and active processes before relaunching: $Lock" }
$OldLock2 = Join-Path $Root 'results\exp20_queue_v2\queue.running.lock'
if (Test-Path -LiteralPath $OldLock2) { throw "Previous v2 queue lock exists; verify previous controller is stopped before starting v3: $OldLock2" }
$OldLock = Join-Path $Root 'results\exp20_queue\queue.running.lock'
if (Test-Path -LiteralPath $OldLock) { throw "Previous v1 queue lock exists; verify previous controller is stopped before starting v3: $OldLock" }
Write-Host 'Running strict read-only preflight against original Agent B/C sources and metadata...'
Push-Location $Root
try {
    & $Python -m exp20v3.controller --check
    if ($LASTEXITCODE -ne 0) { throw 'Preflight failed. No training launched.' }
} finally { Pop-Location }
New-Item -ItemType Directory -Path $Queue -Force | Out-Null
$Stamp = (Get-Date).ToUniversalTime().ToString('yyyyMMddTHHmmssfffZ')
$Out = Join-Path $Queue ("worker_$Stamp.stdout.log")
$Err = Join-Path $Queue ("worker_$Stamp.stderr.log")
Write-Host 'Launching detached background training controller...'
$Proc = Start-Process -FilePath $Python -ArgumentList @('-u','-m','exp20v3.controller','--run') `
    -WorkingDirectory $Root -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput $Out -RedirectStandardError $Err
Write-Host "Started queue controller PID=$($Proc.Id). This does NOT mean the first training batch has passed preflight."
Write-Host "Worker stdout: $Out"
Write-Host "Worker stderr: $Err"
Write-Host "Monitor anytime: .\exp20v3\Status_20Seed.ps1"
