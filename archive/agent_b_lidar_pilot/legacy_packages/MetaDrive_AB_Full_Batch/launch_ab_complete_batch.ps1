# ONE-LAUNCH A/B EXPERIMENT - Windows PowerShell 5.1 / Python venv.
# Agent B: freshly train seeds 4,1,2,3 (two at a time), then evaluate each
# at 0%,10%,20%,30%. Frozen A: evaluate seeds 4,0,1,2,3 at all four levels.
# B seed 0 and its four evaluations already exist and are reused.
# The frozen A archive and existing B0 are NEVER modified.

$ErrorActionPreference = 'Stop'
$root = (Get-Location).Path
$python = Join-Path $root '.venv\Scripts\python.exe'
$bTrainer = Join-Path $root 'agent_b\train_agent_b.py'
$bEvaluator = Join-Path $root 'agent_b\evaluate_agent_b.py'
$aEvaluator = Join-Path $root 'evaluate_frozen_agent_a_dropout.py'
$b0Dir = Join-Path $root 'results\agent_b\b_lidar_burst3_p20_2m_s0'
$severities = @(0, 10, 20, 30)
$remainingB = @(4, 1, 2, 3)   # Start representative seed 4 first.
$batchId = 'ab_p20_b3_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
$logDir = Join-Path $root "parallel_logs\$batchId"

function EvalLabel([int]$percent) { return ('p{0:00}' -f $percent) }

function Find-BSummary([int]$seed, [int]$percent) {
    $run = "b_lidar_burst3_p20_2m_s$seed"
    $folder = Join-Path $root "results\agent_b\$run\evaluation"
    if (-not (Test-Path -LiteralPath $folder -PathType Container)) { return $null }
    $label = EvalLabel $percent
    $candidates = @(Get-ChildItem -LiteralPath $folder -Directory -Filter "final_lidar_${label}_b3_*" |
        Sort-Object -Property Name -Descending)
    foreach ($c in $candidates) {
        $summaryPath = Join-Path $c.FullName 'summary.json'
        $recordPath = Join-Path $c.FullName 'evaluation.json'
        if (-not ((Test-Path -LiteralPath $summaryPath) -and (Test-Path -LiteralPath $recordPath))) { continue }
        $record = Get-Content -LiteralPath $recordPath -Raw | ConvertFrom-Json
        $summary = Get-Content -LiteralPath $summaryPath -Raw | ConvertFrom-Json
        if ($record.status -eq 'complete' -and $summary.episodes -eq 50 -and
            [math]::Abs([double]$summary.sensor_dropout.target_decision_fraction - $percent / 100.0) -lt 0.000001 -and
            $summary.sensor_dropout.burst_length_decisions -eq 3) {
            return [pscustomobject]@{ Summary=$summary; Folder=$c.FullName }
        }
    }
    return $null
}

# All safety checks execute before any training/evaluation job starts.
foreach ($path in @($python, $bTrainer, $bEvaluator, $aEvaluator,
                   (Join-Path $root 'agent_b\sensor_dropout.py'),
                   (Join-Path $root 'agent_a\agent_a_env.py'),
                   (Join-Path $root 'frozen\agent_a_v1\model_sha256.txt'),
                   (Join-Path $b0Dir 'checkpoints\final.zip'))) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "Required file missing: $path" }
}
foreach ($seed in $remainingB) {
    $target = Join-Path $root "results\agent_b\b_lidar_burst3_p20_2m_s$seed"
    if (Test-Path -LiteralPath $target) {
        throw "Refusing to overwrite an existing Agent B run: $target"
    }
}
foreach ($percent in $severities) {
    if ($null -eq (Find-BSummary 0 $percent)) {
        throw "Existing Agent B seed-0 50-scenario evaluation is missing: $(EvalLabel $percent)."
    }
}
Write-Host 'Checking frozen model hashes, original source snapshots, A/B config equality, and versions...'
& $python $aEvaluator --preflight-only
if ($LASTEXITCODE -ne 0) { throw 'A/B preflight failed. No batch jobs were launched.' }

New-Item -ItemType Directory -Path $logDir -Force | Out-Null
@{
    started_at_local = (Get-Date -Format o)
    batch_id = $batchId
    agent_b_new_training_seeds = $remainingB
    agent_a_frozen_seeds = @(4,0,1,2,3)
    evaluation_percentages = $severities
    validation_scenario_seeds = @(1000,1049)
    requested_steps_per_b_training = 2000000
    b_training_dropout_fraction = 0.20
    b_training_dropout_burst_decisions = 3
    eval_dropout_seed_base = 2000033
    max_simultaneous_b_trainers = 2
    concurrent_a_evaluator = 1
} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $logDir 'batch_manifest.json') -Encoding UTF8
Write-Host "Batch ID: $batchId"
Write-Host "Logs: $logDir"

# A single Agent A job tests ALL FIVE immutable frozen models. It only writes
# under results/agent_a_dropout_eval/$batchId and the batch log directory.
$aJob = Start-Job -Name 'FrozenA_all_5_seeds' -ArgumentList $root, $python, $aEvaluator, $logDir, $batchId -ScriptBlock {
    param($root, $python, $aEvaluator, $logDir, $batchId)
    $ErrorActionPreference = 'Stop'
    Set-Location -LiteralPath $root
    $failures = @()
    foreach ($seed in @(4,0,1,2,3)) {
        $seedFailed = $false
        foreach ($percent in @(0,10,20,30)) {
            $fraction = ([double]$percent) / 100.0
            $label = ('p{0:00}' -f $percent)
            $log = Join-Path $logDir "AgentA_s${seed}_${label}.log"
            "A seed $seed / $percent percent started at $(Get-Date -Format o)" | Set-Content -LiteralPath $log
            try {
                & $python $aEvaluator --seed $seed --episodes 50 `
                    --dropout-fraction $fraction --dropout-burst 3 --dropout-seed-base 2000033 `
                    --batch-tag $batchId *>> $log
                if ($LASTEXITCODE -ne 0) { throw "Exit code $LASTEXITCODE; see $log" }
            }
            catch {
                "FAILED Agent A seed $seed / $percent percent: $_" | Add-Content -LiteralPath $log
                $failures += "Agent A seed $seed/$percent percent: $_"
                $seedFailed = $true
                break   # Do not compare dropout against an inconsistent A clean baseline.
            }
        }
        if (-not $seedFailed) { "PASS: frozen Agent A seed $seed, 0/10/20/30 percent" }
    }
    if ($failures.Count -gt 0) { throw ($failures -join '; ') }
}

# A B job trains ONE independent new model and immediately evaluates it.
function Start-BJob([int]$seed) {
    return Start-Job -Name "AgentB_seed$seed" -ArgumentList $root, $python, $bTrainer, $bEvaluator, $logDir, $seed -ScriptBlock {
        param($root, $python, $trainer, $evaluator, $logDir, $seed)
        $ErrorActionPreference = 'Stop'
        Set-Location -LiteralPath $root
        $run = "b_lidar_burst3_p20_2m_s$seed"
        $trainLog = Join-Path $logDir "$run.train.log"
        "Training $run started at $(Get-Date -Format o)" | Set-Content -LiteralPath $trainLog
        try {
            & $python $trainer --run $run --steps 2000000 --seed $seed `
                --lidar-dropout-fraction 0.20 --lidar-dropout-burst 3 *>> $trainLog
            if ($LASTEXITCODE -ne 0) { throw "Training exited $LASTEXITCODE; see $trainLog" }
            $runDir = Join-Path $root "results\agent_b\$run"
            $metaPath = Join-Path $runDir 'run.json'
            $finalPath = Join-Path $runDir 'checkpoints\final.zip'
            if (-not (Test-Path -LiteralPath $finalPath -PathType Leaf)) {
                throw "Final checkpoint missing: $finalPath"
            }
            $meta = Get-Content -LiteralPath $metaPath -Raw | ConvertFrom-Json
            if ($meta.status -ne 'complete' -or $meta.actual_steps -ne 2007040 -or
                $meta.sensor_dropout.burst_length_decisions -ne 3 -or
                [math]::Abs([double]$meta.sensor_dropout.actual_masked_fraction - 0.20) -gt 0.02) {
                throw "Unexpected training metadata for $run; see $metaPath"
            }
            "PASS: training $run; real dropout $($meta.sensor_dropout.actual_masked_fraction)" | Add-Content $trainLog
            foreach ($percent in @(0,10,20,30)) {
                $fraction = ([double]$percent) / 100.0
                $label = ('p{0:00}' -f $percent)
                $evalLog = Join-Path $logDir "$run.eval_$label.log"
                "Evaluation $run / $percent percent started at $(Get-Date -Format o)" | Set-Content -LiteralPath $evalLog
                & $python $evaluator --run $run --episodes 50 `
                    --dropout-fraction $fraction --dropout-burst 3 --dropout-seed-base 2000033 *>> $evalLog
                if ($LASTEXITCODE -ne 0) { throw "B $run evaluation $label failed; see $evalLog" }
            }
            "PASS: Agent B seed $seed trained + all four 50-scenario evaluations"
        }
        catch {
            "FAILED: $run : $_" | Add-Content -LiteralPath $trainLog
            throw
        }
    }
}

# Two simultaneous B trainers, plus one independent A evaluator.
$queue = @(4,1,2,3)
$next = 0
$activeB = @()
$bFailures = @()
while ($next -lt 2) {
    $seed = $queue[$next]
    $activeB += (Start-BJob $seed)
    Write-Host "Started Agent B seed $seed."
    $next++
}
Write-Host 'Frozen Agent A evaluations are running in parallel.'
Write-Host 'Keep this PowerShell window open and Windows awake.'

while ($activeB.Count -gt 0) {
    $finished = Wait-Job -Job $activeB -Any
    Write-Host "Job finished: $($finished.Name) / $($finished.State)"
    try { Receive-Job -Job $finished -ErrorAction Stop }
    catch { $bFailures += "$($finished.Name): $_"; Write-Warning "$($finished.Name) failed: $_" }
    if ($finished.State -ne 'Completed' -and -not ($bFailures | Where-Object { $_ -like "$($finished.Name):*" })) {
        $bFailures += "$($finished.Name): state $($finished.State)"
    }
    $finishedId = $finished.Id
    $activeB = @($activeB | Where-Object { $_.Id -ne $finishedId })
    Remove-Job -Job $finished -Force
    if ($next -lt $queue.Count) {
        $seed = $queue[$next]
        $activeB += (Start-BJob $seed)
        Write-Host "Started Agent B seed $seed; previous slot is free."
        $next++
    }
}

Wait-Job -Job $aJob | Out-Null
$aFailures = @()
try { Receive-Job -Job $aJob -ErrorAction Stop }
catch { $aFailures += "Frozen A evaluation: $_"; Write-Warning "Frozen A evaluation issue: $_" }
if ($aJob.State -ne 'Completed' -and $aFailures.Count -eq 0) {
    $aFailures += "Frozen A job state: $($aJob.State)"
}
Remove-Job -Job $aJob -Force

# Aggregate finished output, reusing B0 evaluations. Missing entries are
# explicitly marked instead of silently being assigned zero performance.
$rows = @()
foreach ($seed in @(0,1,2,3,4)) {
    foreach ($percent in $severities) {
        $label = EvalLabel $percent
        $aPath = Join-Path $root "results\agent_a_dropout_eval\$batchId\seed$seed\$label\summary.json"
        $aRecord = Join-Path $root "results\agent_a_dropout_eval\$batchId\seed$seed\$label\evaluation.json"
        if ((Test-Path -LiteralPath $aPath) -and (Test-Path -LiteralPath $aRecord)) {
            $record = Get-Content -LiteralPath $aRecord -Raw | ConvertFrom-Json
            if ($record.status -eq 'complete') {
                $s = Get-Content -LiteralPath $aPath -Raw | ConvertFrom-Json
                $rows += [pscustomobject]@{
                    Agent='A'; TrainingSeed=$seed; DropoutPercent=$percent; Status='complete';
                    DestinationSuccess=$s.success_rate; VehicleCollision=$s.vehicle_collision_rate;
                    AnyCollision=$s.any_collision_rate; OffRoad=$s.off_road_rate;
                    RouteCompletion=$s.mean_route_completion; MeanReward=$s.mean_episode_reward;
                    ActualDropout=$s.sensor_dropout.actual_masked_fraction; Episodes=$s.episodes;
                    SummaryPath=$aPath
                }
            }
        }
        $bEval = Find-BSummary $seed $percent
        if ($null -ne $bEval) {
            $s = $bEval.Summary
            $rows += [pscustomobject]@{
                Agent='B'; TrainingSeed=$seed; DropoutPercent=$percent; Status='complete';
                DestinationSuccess=$s.success_rate; VehicleCollision=$s.vehicle_collision_rate;
                AnyCollision=$s.any_collision_rate; OffRoad=$s.off_road_rate;
                RouteCompletion=$s.mean_route_completion; MeanReward=$s.mean_episode_reward;
                ActualDropout=$s.sensor_dropout.actual_masked_fraction; Episodes=$s.episodes;
                SummaryPath=(Join-Path $bEval.Folder 'summary.json')
            }
        }
    }
}
$csv = Join-Path $logDir 'AB_five_seed_comparison.csv'
$rows | Sort-Object TrainingSeed,DropoutPercent,Agent |
    Export-Csv -Path $csv -NoTypeInformation -Encoding UTF8
$rows | Sort-Object TrainingSeed,DropoutPercent,Agent |
    Format-Table Agent,TrainingSeed,DropoutPercent,DestinationSuccess,VehicleCollision,ActualDropout -AutoSize
Write-Host "Summary CSV: $csv"
Write-Host "Evaluations completed: $($rows.Count) / 40 (20 A + 20 B; B seed 0 reused)"
if ($bFailures.Count -gt 0 -or $aFailures.Count -gt 0 -or $rows.Count -ne 40) {
    $issues = (@($bFailures) + @($aFailures)) -join '; '
    throw "Batch incomplete: $issues. Review logs under $logDir and inspect missing summary rows."
}
Write-Host 'SUCCESS: all 5 frozen A and 5 independently trained B models evaluated on all four severities.'
