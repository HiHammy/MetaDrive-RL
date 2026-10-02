$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "================================================"
Write-Host "Agent B 0:9 Individual Feature - Full Batch"
Write-Host "================================================"
Write-Host ""
Write-Host "9 features x 10 models x 50 validation scenarios"
Write-Host "90 evaluations / 4500 episodes"
Write-Host "Evaluation only. No training. No final-test seeds."
Write-Host ""

$python = ".\.venv\Scripts\python.exe"
$script = ".\agent_b\run_obs0_9_single_feature_batch.py"

& $python $script --workers 4

if ($LASTEXITCODE -ne 0) {
    throw "Full 0:9 single-feature diagnostic failed."
}
