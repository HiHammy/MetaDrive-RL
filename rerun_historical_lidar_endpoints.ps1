# Historical LiDAR pilot endpoint reproduction
# Re-runs ONLY the frozen historical LiDAR experiment.
# It does NOT use the refined lane-state Agent B from Oct. 1-2.
#
# Conditions:
#   Agent A clean-trained: seeds 0..4
#   Agent B10 LiDAR-trained: seeds 0..4
#   Agent B20 LiDAR-trained: seeds 0..4
#   Evaluation LiDAR dropout: 0% and 100%
#   Validation scenarios: 1000..1049
#   Dropout burst: 3 policy decisions
#   Dropout RNG base: 2000033
#
# All outputs are new timestamped evaluation folders.
# Existing training runs, checkpoints, and evaluation folders are not overwritten.

$ErrorActionPreference = "Stop"

$Python = ".\.venv\Scripts\python.exe"
$BEvaluator = ".\agent_b\evaluate_agent_b.py"
$AEvaluator = ".\archive\agent_b_lidar_pilot\root_helpers\evaluate_frozen_agent_a_dropout.py"

# Frozen historical source fingerprints.
$ExpectedHashes = @{
    ".\agent_b\evaluate_agent_b.py" = "737f0fbdb106166db7ec1bcd64fc085c360dc2e37b82fa1bce436abd0a55a6d3"
    ".\agent_b\agent_b_config.py"    = "27321f1672fb475d498d4f7f60ed3900cf2c57898dc35f8d0892bd2685c16d77"
    ".\agent_b\agent_b_env.py"       = "27f5b02bb0eda3ec266c290f3f791ec6fcef5d70b6cf92f0cd3eddd595389f0b"
    ".\agent_b\sensor_dropout.py"    = "b4c657e995a81e3c357b1f75ab47a8cd9a8191dd098851960bcafb407790caa8"
    ".\archive\agent_b_lidar_pilot\root_helpers\evaluate_frozen_agent_a_dropout.py" =
        "21dbdccfb29bc4d5be4cec3532ff0309854ce1e99983eb1de96b6de6cbb5b1ee"
}

Write-Host "============================================================"
Write-Host "HISTORICAL LiDAR PILOT REPRODUCTION - PREFLIGHT"
Write-Host "============================================================"

if (-not (Test-Path $Python)) {
    throw "Python venv not found: $Python"
}

foreach ($path in $ExpectedHashes.Keys) {
    if (-not (Test-Path $path)) {
        throw "Required historical file is missing: $path"
    }

    $actual = (Get-FileHash $path -Algorithm SHA256).Hash.ToLower()
    $expected = $ExpectedHashes[$path].ToLower()

    if ($actual -ne $expected) {
        throw @"
Historical source hash mismatch:
  File:     $path
  Expected: $expected
  Actual:   $actual

STOPPING so we do not accidentally use today's refined lane-state code
for the historical LiDAR reproduction.
"@
    }

    Write-Host "PASS hash: $path"
}

# Historical LiDAR-trained run names. These are NOT the refined lane-state B runs.
foreach ($kind in @("p10","p20")) {
    foreach ($seed in 0..4) {
        $run = "b_lidar_burst3_${kind}_2m_s$seed"
        $checkpoint = ".\results\agent_b\$run\checkpoints\final.zip"
        $runjson = ".\results\agent_b\$run\run.json"

        if (-not (Test-Path $checkpoint)) {
            throw "Missing historical checkpoint: $checkpoint"
        }
        if (-not (Test-Path $runjson)) {
            throw "Missing historical run metadata: $runjson"
        }
    }
}

Write-Host ""
Write-Host "PASS: historical B10/B20 checkpoints found."
Write-Host "PASS: refined lane-state runs will NOT be used."
Write-Host ""

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$logDir = ".\parallel_logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir "historical_lidar_endpoint_repro_$stamp.txt"

Start-Transcript -Path $log

try {
    # ------------------------------------------------------------
    # Agent A: frozen clean baseline under historical LiDAR mask
    # ------------------------------------------------------------
    foreach ($p in @(0.0, 1.0)) {
        foreach ($seed in 0..4) {
            Write-Host ""
            Write-Host "============================================================"
            Write-Host "HISTORICAL AGENT A | seed=$seed | LiDAR dropout=$p"
            Write-Host "============================================================"

            & $Python $AEvaluator `
                --seed $seed `
                --episodes 50 `
                --dropout-fraction $p `
                --dropout-burst 3 `
                --dropout-seed-base 2000033 `
                --batch-tag "historical_lidar_repro_20261002"

            if ($LASTEXITCODE -ne 0) {
                throw "Historical Agent A evaluation failed: seed=$seed dropout=$p"
            }
        }
    }

    # ------------------------------------------------------------
    # Agent B10/B20: ORIGINAL LiDAR-trained policies
    # ------------------------------------------------------------
    foreach ($trainPct in @(10, 20)) {
        foreach ($p in @(0.0, 1.0)) {
            foreach ($seed in 0..4) {
                $run = "b_lidar_burst3_p${trainPct}_2m_s$seed"

                Write-Host ""
                Write-Host "============================================================"
                Write-Host "HISTORICAL B$trainPct | $run | eval LiDAR dropout=$p"
                Write-Host "============================================================"

                & $Python $BEvaluator `
                    --run $run `
                    --checkpoint final `
                    --episodes 50 `
                    --dropout-fraction $p `
                    --dropout-burst 3 `
                    --dropout-seed-base 2000033

                if ($LASTEXITCODE -ne 0) {
                    throw "Historical B$trainPct evaluation failed: seed=$seed dropout=$p"
                }
            }
        }
    }

    Write-Host ""
    Write-Host "============================================================"
    Write-Host "HISTORICAL LiDAR ENDPOINT REPRODUCTION COMPLETE"
    Write-Host "============================================================"
    Write-Host "Expected five-seed destination-success means:"
    Write-Host "  A   @   0% = 59.2%"
    Write-Host "  A   @ 100% =  0.0%"
    Write-Host "  B10 @   0% = 55.6%"
    Write-Host "  B10 @ 100% = 56.0%"
    Write-Host "  B20 @   0% = 53.6%"
    Write-Host "  B20 @ 100% = 60.8%"
    Write-Host ""
    Write-Host "Log: $log"
}
finally {
    Stop-Transcript
}
