$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "============================================"
Write-Host "All-Perception Ablation - Full Batch"
Write-Host "============================================"
Write-Host ""
Write-Host "10 models x 50 validation scenarios = 500 episodes"
Write-Host "Mask: 19:275 = 0; preserve only 0:19"
Write-Host ""

$python = ".\.venv\Scripts\python.exe"
$script = ".\agent_b\run_all_perception_ablation_batch.py"

& $python $script --workers 4

if ($LASTEXITCODE -ne 0) {
    throw "Full all-perception ablation failed."
}
