$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "============================================"
Write-Host "All-Perception Ablation Smoke Test"
Write-Host "============================================"
Write-Host ""
Write-Host "Mask 19:275 only; preserve 0:19"
Write-Host "B10 seed 0 + B20 seed 0; 5 validation scenarios each"
Write-Host ""

$python = ".\.venv\Scripts\python.exe"
$script = ".\agent_b\evaluate_all_perception_ablation.py"

$runs = @(
    "b_lidar_burst3_p10_2m_s0",
    "b_lidar_burst3_p20_2m_s0"
)

foreach ($run in $runs) {
    Write-Host ""
    Write-Host "===== $run ====="

    & $python $script `
        --run $run `
        --episodes 5 `
        --smoke-audit

    if ($LASTEXITCODE -ne 0) {
        throw "Smoke test failed for $run"
    }
}

Write-Host ""
Write-Host "SMOKE TEST COMPLETE - BOTH RUNS PASSED"
