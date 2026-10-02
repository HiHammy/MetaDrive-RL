$ErrorActionPreference = "Stop"
Write-Host ""
Write-Host "================================================"
Write-Host "Agent B Minimal Lane Features - Smoke Test"
Write-Host "================================================"
$python = ".\.venv\Scripts\python.exe"
$script = ".\agent_b\evaluate_minimal_lane_features.py"
$runs = @("b_lidar_burst3_p10_2m_s0","b_lidar_burst3_p20_2m_s0")
$conditions = @("keep_1_2","keep_1_2_8","keep_0_1_2_8")
foreach ($condition in $conditions) {
  foreach ($run in $runs) {
    Write-Host ""
    Write-Host "===== $condition | $run ====="
    & $python $script --run $run --condition $condition --episodes 5 --smoke-audit
    if ($LASTEXITCODE -ne 0) { throw "Smoke test failed: $condition | $run" }
  }
}
Write-Host ""
Write-Host "SMOKE TEST COMPLETE - ALL 6 RUNS PASSED"
