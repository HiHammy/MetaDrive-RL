$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "================================================"
Write-Host "Agent B 0:19 Split Diagnostic - Smoke Test"
Write-Host "================================================"
Write-Host ""
Write-Host "Conditions:"
Write-Host "  ego_only : keep 0:9; zero 9:275"
Write-Host "  nav_only : keep 9:19; zero 0:9 and 19:275"
Write-Host "  zero_all : zero 0:275"
Write-Host ""
Write-Host "B10 seed 0 + B20 seed 0"
Write-Host "5 validation scenarios per condition"
Write-Host ""

$python = ".\.venv\Scripts\python.exe"
$script = ".\agent_b\evaluate_obs019_split.py"

$runs = @(
    "b_lidar_burst3_p10_2m_s0",
    "b_lidar_burst3_p20_2m_s0"
)

$conditions = @(
    "ego_only",
    "nav_only",
    "zero_all"
)

foreach ($condition in $conditions) {
    foreach ($run in $runs) {
        Write-Host ""
        Write-Host "===== $condition | $run ====="

        & $python $script `
            --run $run `
            --condition $condition `
            --episodes 5 `
            --smoke-audit

        if ($LASTEXITCODE -ne 0) {
            throw "Smoke test failed: $condition | $run"
        }
    }
}

Write-Host ""
Write-Host "================================================"
Write-Host "SMOKE TEST COMPLETE - ALL 6 RUNS PASSED"
Write-Host "================================================"
