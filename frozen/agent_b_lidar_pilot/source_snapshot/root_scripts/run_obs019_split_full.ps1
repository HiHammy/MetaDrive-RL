$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "================================================"
Write-Host "Agent B 0:19 Split Diagnostic - Full Batch"
Write-Host "================================================"
Write-Host ""
Write-Host "3 conditions x 10 models x 50 episodes"
Write-Host "30 evaluations / 1500 validation episodes"
Write-Host "No training. No final-test seeds."
Write-Host ""

$python = ".\.venv\Scripts\python.exe"
$script = ".\agent_b\run_obs019_split_batch.py"

& $python $script --workers 4

if ($LASTEXITCODE -ne 0) {
    throw "Full 0:19 split diagnostic failed."
}
