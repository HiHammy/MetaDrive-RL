$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "================================================"
Write-Host "Agent B 0:9 Leave-One-Out - Full Batch"
Write-Host "================================================"
Write-Host ""
Write-Host "9 cases x 10 models x 50 validation scenarios"
Write-Host "90 evaluations / 4500 episodes"
Write-Host "Evaluation only. No training. No final-test seeds."
Write-Host ""

$python = ".\.venv\Scripts\python.exe"
$script = ".\agent_b\run_obs0_9_leave_one_out_batch.py"

& $python $script --workers 4

if ($LASTEXITCODE -ne 0) {
    throw "Full 0:9 leave-one-out diagnostic failed."
}
