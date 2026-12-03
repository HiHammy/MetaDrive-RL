$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $root
$py = Join-Path $root '.venv\Scripts\python.exe'
$ctrl = Join-Path $PSScriptRoot 'controller.py'
if (!(Test-Path $py)) { throw "Python venv missing: $py" }
Write-Host 'Checking original Agent C runs, all saved checkpoints, and evaluator import...' -ForegroundColor Cyan
& $py $ctrl preflight
if ($LASTEXITCODE -ne 0) { throw 'Preflight FAILED; no evaluation workers started.' }
$out = Join-Path $root 'results\c20_checkpoint_learning_curve'
New-Item -ItemType Directory -Path $out -Force | Out-Null
$stdout = Join-Path $out 'controller.stdout.log'
$stderr = Join-Path $out 'controller.stderr.log'
if (Test-Path (Join-Path $out 'queue.running.lock')) {
    throw "Existing queue lock detected. Check status; do not start a duplicate queue."
}
$arguments = '"' + $ctrl + '" run'
$proc = Start-Process -FilePath $py -ArgumentList $arguments `
    -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput $stdout `
    -RedirectStandardError $stderr -PassThru
Write-Host "Detached queue launched: PID $($proc.Id)" -ForegroundColor Green
Write-Host 'Confirm actual worker startup using Status_LearningCurve.ps1; launch is not completion.'
