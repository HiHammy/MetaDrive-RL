$ErrorActionPreference = "Stop"
Write-Host ""
Write-Host "================================================"
Write-Host "Agent B Minimal Lane Features - Full Batch"
Write-Host "================================================"
Write-Host "3 conditions x 10 models x 50 scenarios = 1500 episodes"
& .\.venv\Scripts\python.exe .\agent_b\run_minimal_lane_features_batch.py --workers 4
if ($LASTEXITCODE -ne 0) { throw "Full minimal lane-feature diagnostic failed." }
