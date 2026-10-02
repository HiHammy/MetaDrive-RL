$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "===================================================="
Write-Host "Agent B Dropout Verification - Stage 2 Reproduction"
Write-Host "===================================================="
Write-Host ""
Write-Host "No training. No checkpoint edits. No final-test seeds."
Write-Host "Freshly reruns B10/B20 seeds 0-4 at 0% and 100% dropout."
Write-Host "50 validation scenarios each = 1000 total episodes."
Write-Host ""

$python = ".\.venv\Scripts\python.exe"
$script = ".\agent_b\stage2_reproduce_endpoints.py"
$reference = ".\stage2_reference_original.csv"

if (!(Test-Path $python)) { throw "Python venv not found at $python" }
if (!(Test-Path $script)) { throw "Stage-2 script not found at $script" }
if (!(Test-Path $reference)) { throw "Reference CSV not found at $reference" }

& $python $script `
    --workers 4 `
    --reference $reference

if ($LASTEXITCODE -ne 0) { throw "Stage 2 failed." }

Write-Host ""
Write-Host "Stage 2 finished. Paste the final terminal block into ChatGPT."
