$ErrorActionPreference = "Stop"

$python = ".\.venv\Scripts\python.exe"
$test = ".\agent_b\test_lane_state_dropout.py"
$train = ".\agent_b\train_agent_b_lane_state.py"
$eval = ".\agent_b\evaluate_agent_b_lane_state.py"
$run = "b_lane12_burst3_p30_smoke_s0"
$runDir = ".\results\agent_b\$run"
$logDir = ".\parallel_logs"

New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$log = "$logDir\refined_b_smoke_$stamp.txt"

if (Test-Path $runDir) {
    throw "Smoke run directory already exists: $runDir. Refusing to overwrite it."
}

Start-Transcript -Path $log
try {
    Write-Host "=== 1/4 Lane-state wrapper preflight ==="
    & $python $test
    if ($LASTEXITCODE -ne 0) { throw "Lane-state wrapper preflight failed." }

    Write-Host "=== 2/4 One-rollout refined Agent B smoke training ==="
    & $python $train `
        --run $run `
        --steps 20480 `
        --seed 0
    if ($LASTEXITCODE -ne 0) { throw "Refined Agent B smoke training failed." }

    Write-Host "=== 3/4 Clean validation smoke ==="
    & $python $eval `
        --run $run `
        --episodes 2 `
        --dropout-fraction 0.0
    if ($LASTEXITCODE -ne 0) { throw "Clean smoke evaluation failed." }

    Write-Host "=== 4/4 Matched 30% lane-state validation smoke ==="
    & $python $eval `
        --run $run `
        --episodes 2 `
        --dropout-fraction 0.30
    if ($LASTEXITCODE -ne 0) { throw "30% dropout smoke evaluation failed." }

    Write-Host ""
    Write-Host "PASS: refined Agent B end-to-end smoke completed"
    Write-Host "Run: $runDir"
    Write-Host "Log: $log"
}
finally {
    Stop-Transcript
}
