$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $root
$py = Join-Path $root '.venv\Scripts\python.exe'
$ctrl = Join-Path $PSScriptRoot 'controller.py'
if (!(Test-Path $py)) { throw "Python venv missing: $py" }
$cLock = Join-Path $root 'results\c20_checkpoint_learning_curve\queue.running.lock'
if (Test-Path $cLock) {
    throw 'Agent C learning-curve queue is still active. Finish C before starting B; launching both would overload the CPU.'
}
Write-Host 'Checking saved Agent B checkpoints and original evaluator...' -ForegroundColor Cyan
& $py $ctrl preflight
if ($LASTEXITCODE -ne 0) { throw 'Preflight FAILED; no evaluation workers started.' }
$out = Join-Path $root 'results\b20_checkpoint_learning_curve'
New-Item -ItemType Directory -Path $out -Force | Out-Null
if (Test-Path (Join-Path $out 'queue.running.lock')) {
    throw 'B queue lock already exists; check status instead of starting a duplicate.'
}
$stdout = Join-Path $out 'controller.stdout.log'
$stderr = Join-Path $out 'controller.stderr.log'
$arguments = '"' + $ctrl + '" run'
$proc = Start-Process -FilePath $py -ArgumentList $arguments `
    -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput $stdout `
    -RedirectStandardError $stderr -PassThru
Write-Host "B checkpoint queue launched: PID $($proc.Id)" -ForegroundColor Green
Write-Host 'Check Status_B_LearningCurve.ps1 for verified worker completions. Launch is not completion.'
