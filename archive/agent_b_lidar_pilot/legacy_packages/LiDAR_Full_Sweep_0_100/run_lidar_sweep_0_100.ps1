# Fresh MetaDrive LiDAR dropout evaluation sweep: 0% through 100%.
# No training is performed.
# Evaluates frozen Agent A and already-trained Agent B seeds 0-4 on validation
# scenarios 1000-1049 at each severity, then writes ONE self-contained CSV.

$ErrorActionPreference = 'Stop'
$root = (Get-Location).Path
$python = Join-Path $root '.venv\Scripts\python.exe'
$aEvaluator = Join-Path $root 'evaluate_frozen_agent_a_dropout.py'
$bEvaluator = Join-Path $root 'agent_b\evaluate_agent_b.py'
$severities = @(0,10,20,30,40,50,60,70,80,90,100)
$seeds = @(0,1,2,3,4)
$dropoutSeedBase = 2000033
$burst = 3
$batchTag = 'lidar_sweep_0_100_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
$logDir = Join-Path $root "parallel_logs\$batchTag"
New-Item -ItemType Directory -Path $logDir -Force | Out-Null

function EvalLabel([int]$percent) { return ('p{0:00}' -f $percent) }

foreach ($path in @($python, $aEvaluator, $bEvaluator)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Required file missing: $path"
    }
}

foreach ($seed in $seeds) {
    $bFinal = Join-Path $root "results\agent_b\b_lidar_burst3_p20_2m_s$seed\checkpoints\final.zip"
    if (-not (Test-Path -LiteralPath $bFinal -PathType Leaf)) {
        throw "Agent B seed $seed final model missing: $bFinal"
    }
}

Write-Host 'Running frozen-Agent-A preflight...'
& $python $aEvaluator --preflight-only
if ($LASTEXITCODE -ne 0) {
    throw 'Preflight failed. No sweep jobs were launched.'
}

@{
    started_at_local = (Get-Date -Format o)
    batch_tag = $batchTag
    training = 'NONE - evaluation only'
    agents = @('A','B')
    training_seeds = $seeds
    evaluation_percentages = $severities
    validation_scenarios = @(1000,1049)
    episodes_per_evaluation = 50
    dropout_burst_decisions = $burst
    dropout_seed_base = $dropoutSeedBase
    max_parallel_policy_jobs = 2
    expected_evaluation_runs = 110
    expected_total_episodes = 5500
} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $logDir 'sweep_manifest.json') -Encoding UTF8

Write-Host "Sweep ID: $batchTag"
Write-Host "Logs: $logDir"
Write-Host 'No training will run.'
Write-Host 'Running 0%-100% for A/B, seeds 0-4, with two policy jobs at a time.'

function Start-SweepJob([string]$agent, [int]$seed) {
    return Start-Job -Name "${agent}_seed$seed" -ArgumentList $root,$python,$aEvaluator,$bEvaluator,$logDir,$batchTag,$agent,$seed,$dropoutSeedBase,$burst -ScriptBlock {
        param($root,$python,$aEvaluator,$bEvaluator,$logDir,$batchTag,$agent,$seed,$dropoutSeedBase,$burst)
        $ErrorActionPreference = 'Stop'
        Set-Location -LiteralPath $root

        foreach ($percent in @(0,10,20,30,40,50,60,70,80,90,100)) {
            $fraction = ([double]$percent) / 100.0
            $label = ('p{0:00}' -f $percent)
            $log = Join-Path $logDir "Agent${agent}_s${seed}_${label}.log"
            "Agent $agent seed $seed / $percent percent started at $(Get-Date -Format o)" | Set-Content -LiteralPath $log

            if ($agent -eq 'A') {
                & $python $aEvaluator --seed $seed --episodes 50 `
                    --dropout-fraction $fraction --dropout-burst $burst `
                    --dropout-seed-base $dropoutSeedBase --batch-tag $batchTag *>> $log
                if ($LASTEXITCODE -ne 0) {
                    throw "Agent A seed $seed / $percent percent failed; see $log"
                }
                $summaryPath = Join-Path $root "results\agent_a_dropout_eval\$batchTag\seed$seed\$label\summary.json"
            }
            else {
                $run = "b_lidar_burst3_p20_2m_s$seed"
                & $python $bEvaluator --run $run --episodes 50 `
                    --dropout-fraction $fraction --dropout-burst $burst `
                    --dropout-seed-base $dropoutSeedBase *>> $log
                if ($LASTEXITCODE -ne 0) {
                    throw "Agent B seed $seed / $percent percent failed; see $log"
                }

                # Capture the exact newly-created B evaluation folder from this log,
                # so old 10/20/30 evaluations cannot be accidentally reused.
                $saved = Select-String -LiteralPath $log -Pattern '^Validation saved:\s*(.+)$' | Select-Object -Last 1
                if ($null -eq $saved) {
                    throw "Could not locate B validation output path in $log"
                }
                $evalFolder = $saved.Matches[0].Groups[1].Value.Trim()
                $summaryPath = Join-Path $evalFolder 'summary.json'
            }

            if (-not (Test-Path -LiteralPath $summaryPath -PathType Leaf)) {
                throw "Missing summary after Agent $agent seed $seed / $percent percent: $summaryPath"
            }
            Set-Content -LiteralPath (Join-Path $logDir "Agent${agent}_s${seed}_${label}.summarypath.txt") -Value $summaryPath -Encoding UTF8
        }

        "PASS: Agent $agent seed $seed completed 0%-100% sweep"
    }
}

$queue = @()
foreach ($seed in $seeds) {
    $queue += [pscustomobject]@{ Agent='A'; Seed=$seed }
    $queue += [pscustomobject]@{ Agent='B'; Seed=$seed }
}

$next = 0
$active = @()
$failures = @()
while ($next -lt [math]::Min(2,$queue.Count)) {
    $item = $queue[$next]
    $active += (Start-SweepJob $item.Agent $item.Seed)
    Write-Host "Started Agent $($item.Agent) seed $($item.Seed)."
    $next++
}

while ($active.Count -gt 0) {
    $finished = Wait-Job -Job $active -Any
    Write-Host "Job finished: $($finished.Name) / $($finished.State)"
    try {
        Receive-Job -Job $finished -ErrorAction Stop
    }
    catch {
        $failures += "$($finished.Name): $_"
        Write-Warning "$($finished.Name) failed: $_"
    }

    if ($finished.State -ne 'Completed' -and -not ($failures | Where-Object { $_ -like "$($finished.Name):*" })) {
        $failures += "$($finished.Name): state $($finished.State)"
    }

    $fid = $finished.Id
    $active = @($active | Where-Object { $_.Id -ne $fid })
    Remove-Job -Job $finished -Force

    if ($next -lt $queue.Count) {
        $item = $queue[$next]
        $active += (Start-SweepJob $item.Agent $item.Seed)
        Write-Host "Started Agent $($item.Agent) seed $($item.Seed)."
        $next++
    }
}

if ($failures.Count -gt 0) {
    Write-Host 'One or more sweep jobs failed. No final CSV/plot will be generated.'
    $failures | ForEach-Object { Write-Warning $_ }
    throw 'Sweep incomplete.'
}

# Build ONE fresh 0%-100% CSV from this batch only.
$rows = @()
foreach ($percent in $severities) {
    $label = EvalLabel $percent
    foreach ($agent in @('A','B')) {
        foreach ($seed in $seeds) {
            $pointer = Join-Path $logDir "Agent${agent}_s${seed}_${label}.summarypath.txt"
            if (-not (Test-Path -LiteralPath $pointer -PathType Leaf)) {
                throw "Missing summary pointer: $pointer"
            }
            $summaryPath = (Get-Content -LiteralPath $pointer -Raw).Trim()
            if (-not (Test-Path -LiteralPath $summaryPath -PathType Leaf)) {
                throw "Missing summary: $summaryPath"
            }
            $s = Get-Content -LiteralPath $summaryPath -Raw | ConvertFrom-Json

            $rows += [pscustomobject]@{
                Agent=$agent
                TrainingSeed=$seed
                DropoutPercent=$percent
                Status='complete'
                DestinationSuccess=[double]$s.success_rate
                VehicleCollision=[double]$s.vehicle_collision_rate
                AnyCollision=[double]$s.any_collision_rate
                OffRoad=[double]$s.off_road_rate
                RouteCompletion=[double]$s.mean_route_completion
                MeanReward=[double]$s.mean_episode_reward
                MeanEpisodeLength=[double]$s.mean_episode_length
                ActualDropout=[double]$s.sensor_dropout.actual_masked_fraction
                Episodes=[int]$s.episodes
                SummaryPath=$summaryPath
            }
        }
    }
}

if ($rows.Count -ne 110) {
    throw "Expected 110 result rows, found $($rows.Count)."
}

$csv = Join-Path $logDir 'AB_lidar_sweep_0_100.csv'
$rows | Sort-Object {[int]$_.DropoutPercent}, Agent, {[int]$_.TrainingSeed} |
    Export-Csv -LiteralPath $csv -NoTypeInformation -Encoding UTF8


Write-Host "`nSWEEP COMPLETE"
Write-Host "Unified 0%-100% CSV: $csv"
Write-Host "Rows: $($rows.Count) (expected 110)"
Write-Host "Plotting intentionally deferred until after review."
