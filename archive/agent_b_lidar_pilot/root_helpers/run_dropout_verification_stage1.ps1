$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "============================================"
Write-Host "Agent B LiDAR Dropout Verification - Stage 1"
Write-Host "============================================"
Write-Host ""
Write-Host "This does NOT train anything."
Write-Host "This does NOT use final-test scenarios."
Write-Host "It audits the existing dropout wrapper at 0% and 100%."
Write-Host ""

$python = ".\.venv\Scripts\python.exe"
$script = ".\agent_b\verify_dropout_pipeline.py"

if (!(Test-Path $python)) {
    throw "Python venv not found at $python"
}
if (!(Test-Path $script)) {
    throw "Verification script not found at $script"
}

$runs = @(
    "b_lidar_burst3_p10_2m_s0",
    "b_lidar_burst3_p20_2m_s0"
)

foreach ($run in $runs) {
    foreach ($dropout in @(0, 1)) {
        Write-Host ""
        Write-Host "===== $run | dropout=$dropout ====="
        & $python $script `
            --run $run `
            --episodes 5 `
            --dropout-fraction $dropout `
            --dropout-burst 3 `
            --dropout-seed-base 2000033

        if ($LASTEXITCODE -ne 0) {
            throw "Verification failed for $run at dropout=$dropout"
        }
    }
}

Write-Host ""
Write-Host "============================================"
Write-Host "STAGE 1 COMPLETE - ALL FOUR AUDITS PASSED"
Write-Host "============================================"
Write-Host ""
Write-Host "Next: send ChatGPT the four verification_summary.json files,"
Write-Host "or paste the terminal output, before running Stage 2."
