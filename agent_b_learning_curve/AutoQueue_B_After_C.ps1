$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $root
$waiter = Join-Path $PSScriptRoot 'Wait_For_C_Then_Run_B.ps1'
$logDir = Join-Path $root 'results\bc20_checkpoint_learning_curve'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$logOut = Join-Path $logDir 'autoqueue.stdout.log'
$logErr = Join-Path $logDir 'autoqueue.stderr.log'
$lock = Join-Path $logDir 'autoqueue.running.lock'
$done = Join-Path $logDir 'autoqueue.finished.json'
$cLock = Join-Path $root 'results\c20_checkpoint_learning_curve\queue.running.lock'
$bLock = Join-Path $root 'results\b20_checkpoint_learning_curve\queue.running.lock'
if (!(Test-Path $waiter)) { throw "Missing wait script: $waiter" }
if (Test-Path $lock) { throw "An automatic B handoff is already queued. Check $logOut; don't start duplicates." }
if (Test-Path $bLock) { throw 'Agent B is already running. No automatic queue needed.' }
if (Test-Path $done) { throw "A prior automatic handoff completed. See $done before re-queuing." }
$argv = '-NoProfile -ExecutionPolicy Bypass -File "' + $waiter + '"'
$p = Start-Process -FilePath 'powershell.exe' -ArgumentList $argv -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput $logOut -RedirectStandardError $logErr -PassThru
Write-Host "Automatic B handoff launched in background: PID $($p.Id)" -ForegroundColor Green
Write-Host 'C will continue first; B starts only after C reports verified ALL-DONE (220/220).' 
Write-Host "Status log: $logOut"
Write-Host 'After B finishes, the handoff will generate the combined B-vs-C graph.'
