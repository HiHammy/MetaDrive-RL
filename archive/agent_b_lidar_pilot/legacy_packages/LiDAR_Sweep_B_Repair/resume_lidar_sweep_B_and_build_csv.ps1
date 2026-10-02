# Repair/resume script for LiDAR sweep batch lidar_sweep_0_100_20260929_220502.
# It does NO training. It waits for the completed Agent A pointer files from the
# original sweep, reruns Agent B 0%-100% with robust output-folder detection,
# then builds the combined 110-row CSV.

$ErrorActionPreference = 'Stop'
$root = (Get-Location).Path
$python = Join-Path $root '.venv\Scripts\python.exe'
$bEvaluator = Join-Path $root 'agent_b\evaluate_agent_b.py'
$batchTag = 'lidar_sweep_0_100_20260929_220502'
$logDir = Join-Path $root "parallel_logs\$batchTag"
$severities = @(0,10,20,30,40,50,60,70,80,90,100)
$seeds = @(0,1,2,3,4)
$dropoutSeedBase = 2000033
$burst = 3

function EvalLabel([int]$percent) { return ('p{0:00}' -f $percent) }

foreach ($path in @($python, $bEvaluator, $logDir)) {
    if (-not (Test-Path -LiteralPath $path)) { throw "Required path missing: $path" }
}

# Do not start the repair while the original sweep still has A work outstanding.
$missingA = @()
foreach ($seed in $seeds) {
    foreach ($percent in $severities) {
        $label = EvalLabel $percent
        $pointer = Join-Path $logDir "AgentA_s${seed}_${label}.summarypath.txt"
        if (-not (Test-Path -LiteralPath $pointer -PathType Leaf)) { $missingA += $pointer }
    }
}
if ($missingA.Count -gt 0) {
    Write-Host "Agent A is not finished yet: $($missingA.Count) of 55 A summary pointers are still missing."
    Write-Host 'Let the original sweep window finish first, then rerun this repair script.'
    exit 2
}

Write-Host 'PASS: all 55 Agent A evaluation summaries from the original sweep are present.'
Write-Host 'Repairing Agent B only. No training will run.'
Write-Host 'Agent B will be freshly evaluated at 0,10,...,100% for seeds 0-4.'

function Start-BJob([int]$seed) {
    return Start-Job -Name "B_seed$seed" -ArgumentList $root,$python,$bEvaluator,$logDir,$batchTag,$seed,$dropoutSeedBase,$burst -ScriptBlock {
        param($root,$python,$bEvaluator,$logDir,$batchTag,$seed,$dropoutSeedBase,$burst)
        $ErrorActionPreference = 'Stop'
        Set-Location -LiteralPath $root
        $run = "b_lidar_burst3_p20_2m_s$seed"
        $evalRoot = Join-Path $root "results\agent_b\$run\evaluation"

        foreach ($percent in @(0,10,20,30,40,50,60,70,80,90,100)) {
            $fraction = ([double]$percent) / 100.0
            $label = ('p{0:00}' -f $percent)
            $log = Join-Path $logDir "AgentB_REPAIR_s${seed}_${label}.log"
            "Agent B seed $seed / $percent percent repair eval started at $(Get-Date -Format o)" | Set-Content -LiteralPath $log

            $before = @()
            if (Test-Path -LiteralPath $evalRoot) {
                $before = @(Get-ChildItem -LiteralPath $evalRoot -Directory -Filter "final_lidar_${label}_b${burst}_*" -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName })
            }

            & $python $bEvaluator --run $run --episodes 50 `
                --dropout-fraction $fraction --dropout-burst $burst `
                --dropout-seed-base $dropoutSeedBase *>> $log
            if ($LASTEXITCODE -ne 0) {
                throw "Agent B seed $seed / $percent percent failed; see $log"
            }

            # Primary method: identify the folder created by THIS invocation.
            $after = @(Get-ChildItem -LiteralPath $evalRoot -Directory -Filter "final_lidar_${label}_b${burst}_*" -ErrorAction SilentlyContinue |
                Sort-Object LastWriteTimeUtc -Descending)
            $newFolder = $after | Where-Object { $before -notcontains $_.FullName } | Select-Object -First 1

            # Fallback: broad (non-anchored) parse of the evaluator's own saved path.
            if ($null -eq $newFolder) {
                $saved = Select-String -LiteralPath $log -Pattern 'Validation saved:\s*(.+)' | Select-Object -Last 1
                if ($null -ne $saved) {
                    $candidate = $saved.Matches[0].Groups[1].Value.Trim()
                    if (Test-Path -LiteralPath $candidate -PathType Container) {
                        $newFolder = Get-Item -LiteralPath $candidate
                    }
                }
            }

            if ($null -eq $newFolder) {
                throw "Could not identify the new B validation folder for seed $seed / $percent percent; see $log"
            }

            $summaryPath = Join-Path $newFolder.FullName 'summary.json'
            if (-not (Test-Path -LiteralPath $summaryPath -PathType Leaf)) {
                throw "Missing summary after Agent B seed $seed / $percent percent: $summaryPath"
            }

            Set-Content -LiteralPath (Join-Path $logDir "AgentB_s${seed}_${label}.summarypath.txt") -Value $summaryPath -Encoding UTF8
        }

        "PASS: Agent B seed $seed completed repaired 0%-100% sweep"
    }
}

$queue = @($seeds)
$next = 0
$active = @()
$failures = @()
while ($next -lt [math]::Min(2,$queue.Count)) {
    $seed = $queue[$next]
    $active += (Start-BJob $seed)
    Write-Host "Started repaired Agent B seed $seed."
    $next++
}

while ($active.Count -gt 0) {
    $finished = Wait-Job -Job $active -Any
    Write-Host "Job finished: $($finished.Name) / $($finished.State)"
    try { Receive-Job -Job $finished -ErrorAction Stop }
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
        $seed = $queue[$next]
        $active += (Start-BJob $seed)
        Write-Host "Started repaired Agent B seed $seed."
        $next++
    }
}

if ($failures.Count -gt 0) {
    $failures | ForEach-Object { Write-Warning $_ }
    throw 'Agent B repair sweep incomplete.'
}

# Build one combined CSV from A summaries produced by the original sweep and
# B summaries produced by this repair sweep.
$rows = @()
foreach ($percent in $severities) {
    $label = EvalLabel $percent
    foreach ($agent in @('A','B')) {
        foreach ($seed in $seeds) {
            $pointer = Join-Path $logDir "Agent${agent}_s${seed}_${label}.summarypath.txt"
            if (-not (Test-Path -LiteralPath $pointer -PathType Leaf)) { throw "Missing summary pointer: $pointer" }
            $summaryPath = (Get-Content -LiteralPath $pointer -Raw).Trim()
            if (-not (Test-Path -LiteralPath $summaryPath -PathType Leaf)) { throw "Missing summary: $summaryPath" }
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

if ($rows.Count -ne 110) { throw "Expected 110 result rows, found $($rows.Count)." }
$csv = Join-Path $logDir 'AB_lidar_sweep_0_100.csv'
$rows | Sort-Object {[int]$_.DropoutPercent}, Agent, {[int]$_.TrainingSeed} |
    Export-Csv -LiteralPath $csv -NoTypeInformation -Encoding UTF8

Write-Host "`nREPAIR SWEEP COMPLETE"
Write-Host "Unified 0%-100% CSV: $csv"
Write-Host "Rows: $($rows.Count) (expected 110)"
Write-Host 'No training was performed.'
