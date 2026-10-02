$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "================================================"
Write-Host "Agent B 0:9 Leave-One-Out - Smoke Test"
Write-Host "================================================"
Write-Host ""
Write-Host "Each test keeps 8 of 9 features in 0:9."
Write-Host "One selected index is zeroed; 9:275 is also zero."
Write-Host "B10 seed 0 + B20 seed 0; 3 scenarios each."
Write-Host ""

$python = ".\.venv\Scripts\python.exe"
$script = ".\agent_b\evaluate_obs0_9_leave_one_out.py"

$runs = @(
    "b_lidar_burst3_p10_2m_s0",
    "b_lidar_burst3_p20_2m_s0"
)

for ($i = 0; $i -le 8; $i++) {
    foreach ($run in $runs) {
        Write-Host ""
        Write-Host "===== REMOVE INDEX $i | $run ====="

        & $python $script `
            --run $run `
            --leave-out-index $i `
            --episodes 3 `
            --smoke-audit

        if ($LASTEXITCODE -ne 0) {
            throw "Smoke test failed: remove index $i | $run"
        }
    }
}

Write-Host ""
Write-Host "================================================"
Write-Host "SMOKE TEST COMPLETE - ALL 18 RUNS PASSED"
Write-Host "================================================"
