# B10 LiDAR training-severity ablation
# Train five independent PPO models with 10% full-frame LiDAR dropout in 3-decision bursts,
# then evaluate each frozen B10 model on the same 50 validation scenarios (1000-1049)
# at 0,10,...,100% evaluation dropout.
#
# This does NOT retrain Agent A or B20 and does NOT touch final test seeds 2000-2099.
# Run from: C:\Projects\MetaDriveRL

$ErrorActionPreference = 'Stop'
$root = (Get-Location).Path

$python = Join-Path $root '.venv\Scripts\python.exe'
$trainer = Join-Path $root 'agent_b\train_agent_b.py'
$evaluator = Join-Path $root 'agent_b\evaluate_agent_b.py'
$dropoutCode = Join-Path $root 'agent_b\sensor_dropout.py'
$aPreflight = Join-Path $root 'evaluate_frozen_agent_a_dropout.py'

# Existing unified A0/B20 sweep from the completed experiment.
$priorSweep = Join-Path $root 'parallel_logs\lidar_sweep_0_100_20260929_220502\AB_lidar_sweep_0_100.csv'

$trainingSeeds = @(0,1,2,3,4)
$severities = @(0,10,20,30,40,50,60,70,80,90,100)
$trainFraction = 0.10
$burst = 3
$evalDropoutSeedBase = 2000033
$requestedSteps = 2000000
$expectedActualSteps = 2007040
$maxConcurrent = 2

$batchId = 'b10_p10_b3_0to100_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
$logDir = Join-Path $root "parallel_logs\$batchId"

function EvalLabel([int]$percent) {
    return ('p{0:00}' -f $percent)
}

function RunName([int]$seed) {
    return "b_lidar_burst3_p10_2m_s$seed"
}

function Find-B10Summary([int]$seed, [int]$percent) {
    $run = RunName $seed
    $evalRoot = Join-Path $root "results\agent_b\$run\evaluation"
    if (-not (Test-Path -LiteralPath $evalRoot -PathType Container)) {
        return $null
    }

    $label = EvalLabel $percent
    $candidates = @(
        Get-ChildItem -LiteralPath $evalRoot -Directory `
            -Filter "final_lidar_${label}_b${burst}_*" -ErrorAction SilentlyContinue |
        Sort-Object -Property LastWriteTimeUtc -Descending
    )

    foreach ($folder in $candidates) {
        $summaryPath = Join-Path $folder.FullName 'summary.json'
        $recordPath = Join-Path $folder.FullName 'evaluation.json'

        if (-not ((Test-Path -LiteralPath $summaryPath -PathType Leaf) -and
                  (Test-Path -LiteralPath $recordPath -PathType Leaf))) {
            continue
        }

        $summary = Get-Content -LiteralPath $summaryPath -Raw | ConvertFrom-Json
        $record = Get-Content -LiteralPath $recordPath -Raw | ConvertFrom-Json

        $expectedFraction = ([double]$percent) / 100.0
        if ($record.status -eq 'complete' -and
            [int]$summary.episodes -eq 50 -and
            [math]::Abs([double]$summary.sensor_dropout.target_decision_fraction - $expectedFraction) -lt 0.000001 -and
            [int]$summary.sensor_dropout.burst_length_decisions -eq $burst) {
            return [pscustomobject]@{
                Summary = $summary
                Folder = $folder.FullName
                SummaryPath = $summaryPath
            }
        }
    }

    return $null
}

# ---------- PRE-FLIGHT ----------
foreach ($path in @($python, $trainer, $evaluator, $dropoutCode, $priorSweep)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Required file is missing: $path"
    }
}

# Refuse to overwrite or accidentally resume ambiguous B10 runs.
foreach ($seed in $trainingSeeds) {
    $run = RunName $seed
    $runDir = Join-Path $root "results\agent_b\$run"
    if (Test-Path -LiteralPath $runDir) {
        throw "B10 run already exists; refusing to overwrite: $runDir"
    }
}

# Reuse the already-proven A/B frozen preflight when available.
if (Test-Path -LiteralPath $aPreflight -PathType Leaf) {
    Write-Host 'Running frozen A/B reproducibility preflight...'
    & $python $aPreflight --preflight-only
    if ($LASTEXITCODE -ne 0) {
        throw 'Preflight failed. No B10 training jobs were launched.'
    }
}
else {
    throw "Required preflight evaluator is missing: $aPreflight"
}

New-Item -ItemType Directory -Path $logDir -Force | Out-Null

@{
    experiment = 'B10 LiDAR training-severity ablation'
    batch_id = $batchId
    started_at_local = (Get-Date -Format o)
    model_condition = 'B10'
    training_dropout_percent = 10
    training_dropout_fraction = $trainFraction
    training_dropout_burst_decisions = $burst
    training_seeds = $trainingSeeds
    requested_steps_per_training = $requestedSteps
    expected_actual_steps = $expectedActualSteps
    evaluation_dropout_percentages = $severities
    validation_scenario_seed_start = 1000
    validation_scenario_count = 50
    evaluation_dropout_seed_base = $evalDropoutSeedBase
    max_simultaneous_training_jobs = $maxConcurrent
    masked_python_slice = '35:275'
    mask_value = 0.0
    prior_a0_b20_master_csv = $priorSweep
    final_test_seeds_used = $false
} | ConvertTo-Json -Depth 5 |
    Set-Content -LiteralPath (Join-Path $logDir 'batch_manifest.json') -Encoding UTF8

Write-Host ''
Write-Host "B10 batch ID: $batchId"
Write-Host "Logs: $logDir"
Write-Host 'Training condition: 10% LiDAR dropout, burst length 3'
Write-Host 'Training seeds: 0,1,2,3,4'
Write-Host 'Evaluation: 0,10,...,100% on validation scenarios 1000-1049'
Write-Host 'No Agent A/B20 retraining. No final-test scenarios.'
Write-Host ''

# ---------- ONE TOP-LEVEL JOB = ONE TRAINING SEED + ITS 11 EVALUATIONS ----------
function Start-B10Job([int]$seed) {
    return Start-Job -Name "B10_seed$seed" `
        -ArgumentList $root,$python,$trainer,$evaluator,$logDir,$seed,$trainFraction,$burst,$evalDropoutSeedBase,$requestedSteps,$expectedActualSteps `
        -ScriptBlock {
            param(
                $root,$python,$trainer,$evaluator,$logDir,$seed,
                $trainFraction,$burst,$evalDropoutSeedBase,
                $requestedSteps,$expectedActualSteps
            )

            $ErrorActionPreference = 'Stop'
            Set-Location -LiteralPath $root

            $run = "b_lidar_burst3_p10_2m_s$seed"
            $trainLog = Join-Path $logDir "$run.train.log"

            try {
                "Training $run started at $(Get-Date -Format o)" |
                    Set-Content -LiteralPath $trainLog

                & $python $trainer `
                    --run $run `
                    --steps $requestedSteps `
                    --seed $seed `
                    --lidar-dropout-fraction $trainFraction `
                    --lidar-dropout-burst $burst *>> $trainLog

                if ($LASTEXITCODE -ne 0) {
                    throw "Training exited with code $LASTEXITCODE; see $trainLog"
                }

                $runDir = Join-Path $root "results\agent_b\$run"
                $metaPath = Join-Path $runDir 'run.json'
                $finalPath = Join-Path $runDir 'checkpoints\final.zip'

                if (-not (Test-Path -LiteralPath $metaPath -PathType Leaf)) {
                    throw "Missing run metadata: $metaPath"
                }
                if (-not (Test-Path -LiteralPath $finalPath -PathType Leaf)) {
                    throw "Missing final checkpoint: $finalPath"
                }

                $meta = Get-Content -LiteralPath $metaPath -Raw | ConvertFrom-Json

                if ($meta.status -ne 'complete') {
                    throw "Training metadata status is not complete for $run"
                }
                if ([int]$meta.actual_steps -ne [int]$expectedActualSteps) {
                    throw "Unexpected actual_steps for ${run}: $($meta.actual_steps)"
                }
                if ([int]$meta.sensor_dropout.burst_length_decisions -ne [int]$burst) {
                    throw "Unexpected training burst length for $run"
                }
                if ([math]::Abs([double]$meta.sensor_dropout.target_decision_fraction - [double]$trainFraction) -gt 0.000001) {
                    throw "Unexpected target training dropout for $run"
                }
                if ([math]::Abs([double]$meta.sensor_dropout.actual_masked_fraction - [double]$trainFraction) -gt 0.02) {
                    throw "Actual training dropout is unexpectedly far from 10% for $run"
                }

                "PASS training: $run | actual dropout=$($meta.sensor_dropout.actual_masked_fraction)" |
                    Add-Content -LiteralPath $trainLog

                # Freeze the trained model and evaluate it at all 11 severities.
                foreach ($percent in @(0,10,20,30,40,50,60,70,80,90,100)) {
                    $fraction = ([double]$percent) / 100.0
                    $label = ('p{0:00}' -f $percent)
                    $evalLog = Join-Path $logDir "$run.eval_$label.log"

                    "Evaluation $run / $percent percent started at $(Get-Date -Format o)" |
                        Set-Content -LiteralPath $evalLog

                    & $python $evaluator `
                        --run $run `
                        --episodes 50 `
                        --dropout-fraction $fraction `
                        --dropout-burst $burst `
                        --dropout-seed-base $evalDropoutSeedBase *>> $evalLog

                    if ($LASTEXITCODE -ne 0) {
                        throw "Evaluation failed for $run / $label; see $evalLog"
                    }
                }

                "PASS: $run trained at 10% + all eleven 0%-100% evaluations completed"
            }
            catch {
                "FAILED: $run : $_" | Add-Content -LiteralPath $trainLog
                throw
            }
        }
}

# ---------- QUEUE: AT MOST TWO FULL B10 JOBS AT A TIME ----------
$queue = @(0,1,2,3,4)
$next = 0
$active = @()
$failures = @()

while ($next -lt [math]::Min($maxConcurrent, $queue.Count)) {
    $seed = $queue[$next]
    $active += (Start-B10Job $seed)
    Write-Host "Started B10 seed $seed."
    $next++
}

Write-Host 'Two B10 jobs maximum will run at once. Keep this PowerShell window open and Windows awake.'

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

    if ($finished.State -ne 'Completed' -and
        -not ($failures | Where-Object { $_ -like "$($finished.Name):*" })) {
        $failures += "$($finished.Name): state $($finished.State)"
    }

    $finishedId = $finished.Id
    $active = @($active | Where-Object { $_.Id -ne $finishedId })
    Remove-Job -Job $finished -Force

    if ($next -lt $queue.Count) {
        $seed = $queue[$next]
        $active += (Start-B10Job $seed)
        Write-Host "Started B10 seed $seed; previous slot is free."
        $next++
    }
}

if ($failures.Count -gt 0) {
    $failures | ForEach-Object { Write-Warning $_ }
    throw 'B10 experiment incomplete. Review the batch logs; no incomplete rows will be treated as zero.'
}

# ---------- AGGREGATE 55 FRESH B10 EVALUATION ROWS ----------
$b10Rows = @()

foreach ($percent in $severities) {
    foreach ($seed in $trainingSeeds) {
        $found = Find-B10Summary $seed $percent
        if ($null -eq $found) {
            throw "Missing completed B10 summary: seed=$seed eval_dropout=$percent%"
        }

        $s = $found.Summary
        $run = RunName $seed

        $b10Rows += [pscustomobject]@{
            Condition = 'B10'
            TrainingDropoutPercent = 10
            ModelRun = $run
            TrainingSeed = $seed
            EvalDropoutPercent = $percent
            Status = 'complete'
            DestinationSuccess = [double]$s.success_rate
            VehicleCollision = [double]$s.vehicle_collision_rate
            AnyCollision = [double]$s.any_collision_rate
            OffRoad = [double]$s.off_road_rate
            RouteCompletion = [double]$s.mean_route_completion
            MeanReward = [double]$s.mean_episode_reward
            MeanEpisodeLength = [double]$s.mean_episode_length
            ActualEvalDropout = [double]$s.sensor_dropout.actual_masked_fraction
            Episodes = [int]$s.episodes
            SummaryPath = $found.SummaryPath
        }
    }
}

if ($b10Rows.Count -ne 55) {
    throw "Expected 55 B10 evaluation rows, found $($b10Rows.Count)."
}

$b10Csv = Join-Path $logDir 'B10_lidar_sweep_0_100.csv'
$b10Rows |
    Sort-Object EvalDropoutPercent,TrainingSeed |
    Export-Csv -LiteralPath $b10Csv -NoTypeInformation -Encoding UTF8

# ---------- BUILD ONE CLEAN 165-ROW A0 / B10 / B20 MASTER CSV ----------
$prior = Import-Csv -LiteralPath $priorSweep
if ($prior.Count -ne 110) {
    throw "Expected 110 rows in previous A0/B20 sweep, found $($prior.Count): $priorSweep"
}

$masterRows = @()

foreach ($row in $prior) {
    if ($row.Agent -eq 'A') {
        $condition = 'A0'
        $trainPct = 0
        $modelRun = "a_whitefix_clean_2m_s$($row.TrainingSeed)"
    }
    elseif ($row.Agent -eq 'B') {
        $condition = 'B20'
        $trainPct = 20
        $modelRun = "b_lidar_burst3_p20_2m_s$($row.TrainingSeed)"
    }
    else {
        throw "Unexpected Agent value in prior sweep: $($row.Agent)"
    }

    $masterRows += [pscustomobject]@{
        Condition = $condition
        TrainingDropoutPercent = $trainPct
        ModelRun = $modelRun
        TrainingSeed = [int]$row.TrainingSeed
        EvalDropoutPercent = [int]$row.DropoutPercent
        Status = $row.Status
        DestinationSuccess = [double]$row.DestinationSuccess
        VehicleCollision = [double]$row.VehicleCollision
        AnyCollision = [double]$row.AnyCollision
        OffRoad = [double]$row.OffRoad
        RouteCompletion = [double]$row.RouteCompletion
        MeanReward = [double]$row.MeanReward
        MeanEpisodeLength = [double]$row.MeanEpisodeLength
        ActualEvalDropout = [double]$row.ActualDropout
        Episodes = [int]$row.Episodes
        SummaryPath = $row.SummaryPath
    }
}

$masterRows += $b10Rows

if ($masterRows.Count -ne 165) {
    throw "Expected 165 master rows (55 A0 + 55 B10 + 55 B20), found $($masterRows.Count)."
}

$masterCsv = Join-Path $logDir 'A0_B10_B20_lidar_sweep_0_100.csv'
$masterRows |
    Sort-Object EvalDropoutPercent,Condition,TrainingSeed |
    Export-Csv -LiteralPath $masterCsv -NoTypeInformation -Encoding UTF8

# Mean curve file for plotting later.
$meanRows = @()
foreach ($condition in @('A0','B10','B20')) {
    foreach ($percent in $severities) {
        $g = @($masterRows | Where-Object {
            $_.Condition -eq $condition -and
            [int]$_.EvalDropoutPercent -eq $percent
        })
        if ($g.Count -ne 5) {
            throw "Expected 5 rows for $condition at $percent%, found $($g.Count)."
        }

        $meanRows += [pscustomobject]@{
            Condition = $condition
            TrainingDropoutPercent = [int]$g[0].TrainingDropoutPercent
            EvalDropoutPercent = $percent
            MeanDestinationSuccess = ($g | Measure-Object DestinationSuccess -Average).Average
            MeanVehicleCollision = ($g | Measure-Object VehicleCollision -Average).Average
            MeanAnyCollision = ($g | Measure-Object AnyCollision -Average).Average
            MeanOffRoad = ($g | Measure-Object OffRoad -Average).Average
            MeanRouteCompletion = ($g | Measure-Object RouteCompletion -Average).Average
            MeanReward = ($g | Measure-Object MeanReward -Average).Average
            MeanEpisodeLength = ($g | Measure-Object MeanEpisodeLength -Average).Average
        }
    }
}

$meansCsv = Join-Path $logDir 'A0_B10_B20_lidar_sweep_0_100_means.csv'
$meanRows |
    Sort-Object EvalDropoutPercent,Condition |
    Export-Csv -LiteralPath $meansCsv -NoTypeInformation -Encoding UTF8

Write-Host ''
Write-Host 'B10 EXPERIMENT COMPLETE'
Write-Host "Fresh B10 rows: $b10Csv"
Write-Host "Unified A0/B10/B20 master CSV: $masterCsv"
Write-Host "Five-seed mean curves CSV: $meansCsv"
Write-Host 'Rows: B10=55 | master=165 | means=33'
Write-Host 'No Agent A/B20 retraining was performed. Final test seeds 2000-2099 were untouched.'
