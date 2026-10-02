$ErrorActionPreference = "Stop"
Write-Host ""
Write-Host "============================================"
Write-Host "Nearby-Vehicle Ablation - Full Batch"
Write-Host "============================================"
Write-Host "10 models x 50 validation scenarios = 500 episodes"
$python = ".\.venv\Scripts\python.exe"
$script = ".\agent_b\run_nearby_vehicle_ablation_batch.py"
& $python $script --workers 4
if ($LASTEXITCODE -ne 0) { throw "Full nearby-vehicle ablation failed." }
