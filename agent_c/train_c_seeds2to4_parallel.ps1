# Agent C: PARALLEL TRAINING QUEUE for original 2,007,040-step seeds 2, 3, 4.
# Requires Windows PowerShell 5.1+ and existing C:\Projects\MetaDriveRL\agent_c modules.
# NEVER resumes or overwrites runs. Records failures while allowing other independently launched seeds to finish. Does not evaluate test scenarios.
# User must keep Windows powered and awake. Runs can extend well beyond one night.

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Python = Join-Path $Root '.venv\Scripts\python.exe'
$Results = Join-Path $Root 'results\agent_c'
$Queue = Join-Path $Results 'seed2to4_queue'
$Train = Join-Path $Root 'agent_c\train_agent_c.py'
$ExpectedSteps = 2007040
$Seeds = @(2, 3, 4)

New-Item -ItemType Directory -Path $Queue -Force | Out-Null
$LogFile = Join-Path $Queue 'queue.log'
$LockFile = Join-Path $Queue 'queue.running.lock'

# Atomic single-instance lock: refuse to launch a second competing queue.
$LockStream = $null
try {
    $LockStream = [System.IO.File]::Open($LockFile, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
    $LockStream.Dispose()
} catch {
    throw "Queue lock exists or cannot be created: $LockFile. Check for a running queue; never delete a lock without checking processes."
}

function Log([string]$Msg) {
    $Line = '{0} | {1}' -f (Get-Date).ToString('yyyy-MM-dd HH:mm:ss zzz'), $Msg
    Add-Content -LiteralPath $LogFile -Value $Line -Encoding UTF8
    Write-Host $Line
}

$QueueFailed = $false
$Processes = @{}
try {
    Log 'PRE-FLIGHT: checking seeds 2,3,4, Python, frozen refs, and no existing results'
    if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Python missing: $Python" }
    if (-not (Test-Path -LiteralPath $Train -PathType Leaf)) { throw "Trainer missing: $Train" }

    foreach ($Seed in $Seeds) {
        $Name = 'c_lane12_lstm64_burst3_p30_2m_s{0}' -f $Seed
        $RunDir = Join-Path $Results $Name
        if (Test-Path -LiteralPath $RunDir) {
            throw "REFUSING TO OVERWRITE existing run: $RunDir"
        }
        $BRef = Join-Path $Root ('frozen\agent_b_lane12_v1\runs\b_lane12_burst3_p30_2m_s{0}\run.json' -f $Seed)
        if (-not (Test-Path -LiteralPath $BRef -PathType Leaf)) { throw "Frozen B reference missing: $BRef" }
        $RefData = Get-Content -LiteralPath $BRef -Raw | ConvertFrom-Json
        $SeedField = if ($RefData.PSObject.Properties.Name -contains 'training_seed') {
            [int]$RefData.training_seed
        } elseif ($RefData.PSObject.Properties.Name -contains 'seed') {
            [int]$RefData.seed
        } else {
            throw "Frozen B run.json lacks a seed field for seed $Seed"
        }
        if ($RefData.status -ne 'complete' -or $SeedField -ne $Seed -or [int]$RefData.actual_steps -ne $ExpectedSteps) {
            throw "Frozen B reference invalid for seed $Seed"
        }
    }

    $FilesToHash = @(
        (Join-Path $Root 'agent_c\train_agent_c.py'),
        (Join-Path $Root 'agent_c\agent_c_config.py'),
        (Join-Path $Root 'agent_c\agent_c_env.py'),
        (Join-Path $Root 'agent_b\agent_b_env.py'),
        (Join-Path $Root 'agent_b\lane_state_dropout.py')
    )
    # Enforce exact matching Agent C code snapshots from the two original full runs.
    foreach ($BaselineSeed in @(0, 1)) {
        foreach ($FileName in @('train_agent_c.py', 'agent_c_config.py', 'agent_c_env.py')) {
            $LocalPath = Join-Path $Root ('agent_c\{0}' -f $FileName)
            $OriginalSnapshot = Join-Path $Results ('c_lane12_lstm64_burst3_p30_2m_s{0}\source\{1}' -f $BaselineSeed, $FileName)
            if (-not (Test-Path -LiteralPath $OriginalSnapshot -PathType Leaf)) { throw "Original seed $BaselineSeed snapshot missing: $OriginalSnapshot" }
            if ((Get-FileHash -LiteralPath $LocalPath -Algorithm SHA256).Hash -ne (Get-FileHash -LiteralPath $OriginalSnapshot -Algorithm SHA256).Hash) {
                throw "Agent C training code drift from original seed $BaselineSeed : $FileName. Stop and inspect."
            }
        }
    }
    $LockedHashes = @{}
    foreach ($File in $FilesToHash) {
        $LockedHashes[$File] = (Get-FileHash -LiteralPath $File -Algorithm SHA256).Hash
    }
    $FilesToHash | ForEach-Object { Get-FileHash -LiteralPath $_ -Algorithm SHA256 } |
        Select-Object Path, Hash | Format-Table -AutoSize | Out-String |
        Set-Content -LiteralPath (Join-Path $Queue 'source_hashes.txt') -Encoding UTF8

    $env:OMP_NUM_THREADS = '1'
    $env:MKL_NUM_THREADS = '1'
    $env:OPENBLAS_NUM_THREADS = '1'
    $env:PYTHONUNBUFFERED = '1'
    Log 'PREFLIGHT PASS: three new run names available. Launch mode=PARALLEL, epochs=10, steps=2007040.'

    $Processes = @{}
    $Failures = @()
    foreach ($Seed in $Seeds) {
        $Name = 'c_lane12_lstm64_burst3_p30_2m_s{0}' -f $Seed
        $RunDir = Join-Path $Results $Name
        $Stdout = Join-Path $Queue ('seed{0}.stdout.log' -f $Seed)
        $Stderr = Join-Path $Queue ('seed{0}.stderr.log' -f $Seed)
        if ((Test-Path -LiteralPath $RunDir) -or (Test-Path -LiteralPath $Stdout) -or (Test-Path -LiteralPath $Stderr)) {
            throw "Refusing to launch: seed $Seed already has output paths. No overwrites allowed."
        }
        foreach ($File in $FilesToHash) {
            if ((Get-FileHash -LiteralPath $File -Algorithm SHA256).Hash -ne $LockedHashes[$File]) {
                throw "Source code changed after preflight: $File"
            }
        }
        $TrainArgs = @(
            '-u', '-m', 'agent_c.train_agent_c',
            '--run', $Name,
            '--seed', [string]$Seed,
            '--steps', [string]$ExpectedSteps,
            '--n-steps', '20480',
            '--batch-size', '256',
            '--n-epochs', '10',
            '--milestone-steps', '20480'
        )
        try {
            $Proc = Start-Process -FilePath $Python -ArgumentList $TrainArgs -WorkingDirectory $Root `
                -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr -PassThru
            $Processes[[string]$Seed] = $Proc
            Log "START seed=$Seed pid=$($Proc.Id) run=$Name"
        } catch {
            $Failures += "seed ${Seed}: launch failed: $($_.Exception.Message)"
            Log "LAUNCH FAILED seed=$Seed : $($_.Exception.Message)"
        }
    }

    # All starts are issued before waiting for any process to finish.
    # If one fails, keep checking the others; do not discard an otherwise valid training run.
    foreach ($Seed in $Seeds) {
        if (-not $Processes.ContainsKey([string]$Seed)) { continue }
        $Proc = $Processes[[string]$Seed]
        $Proc.WaitForExit()
        $Name = 'c_lane12_lstm64_burst3_p30_2m_s{0}' -f $Seed
        $RunDir = Join-Path $Results $Name
        $Stderr = Join-Path $Queue ('seed{0}.stderr.log' -f $Seed)
        if ($Proc.ExitCode -ne 0) {
            $Failures += "seed ${Seed}: process exit $($Proc.ExitCode)"
            Log "FAILED seed=$Seed exit=$($Proc.ExitCode) stderr=$Stderr"
            continue
        }
        try {
            $MetadataPath = Join-Path $RunDir 'run.json'
            $Final = Join-Path $RunDir 'checkpoints\final.zip'
            if (-not (Test-Path -LiteralPath $MetadataPath -PathType Leaf)) { throw 'missing run.json' }
            $Md = Get-Content -LiteralPath $MetadataPath -Raw | ConvertFrom-Json
            if ($Md.status -ne 'complete' -or [int]$Md.actual_steps -ne $ExpectedSteps -or -not (Test-Path -LiteralPath $Final -PathType Leaf)) {
                throw "incomplete status=$($Md.status), steps=$($Md.actual_steps), final=$(Test-Path -LiteralPath $Final)"
            }
            if ([int]$Md.training_seed -ne $Seed -or [int]$Md.effective_ppo.n_epochs -ne 10 -or [int]$Md.effective_ppo.n_steps -ne 20480) {
                throw 'configuration mismatch'
            }
            $Frac = [double]$Md.dropout_observed.actual_masked_fraction
            if ([math]::Abs($Frac - 0.30) -gt 0.03) { throw "unexpected observed dropout: $Frac" }
            $Hours = [math]::Round([double]$Md.elapsed_seconds / 3600, 2)
            Log "COMPLETE seed=$Seed steps=$($Md.actual_steps) elapsed_h=$Hours dropout=$Frac final=$Final"
        } catch {
            $Failures += "seed ${Seed}: verification failed: $($_.Exception.Message)"
            Log "VERIFY FAILED seed=$Seed : $($_.Exception.Message)"
        }
    }

    if ($Failures.Count -gt 0) {
        throw ('One or more seeds failed; surviving seeds were allowed to finish. ' + ($Failures -join ' | '))
    }
    Log 'QUEUE COMPLETE: all three parallel seeds 2,3,4 finished and individually verified.'
} catch {
    Log ('QUEUE STOPPED: ' + $_.Exception.Message)
    Log 'Do not rerun against existing run directories. Preserve any partial runs and inspect per-seed logs.'
    $QueueFailed = $true
} finally {
    # In an unexpected error after partial launch, do not release the queue lock
    # while children are still training.
    if ($null -ne (Get-Variable Processes -ValueOnly -ErrorAction SilentlyContinue)) {
        foreach ($Proc in $Processes.Values) {
            if (-not $Proc.HasExited) { $Proc.WaitForExit() }
        }
    }
    Remove-Item -LiteralPath $LockFile -Force -ErrorAction SilentlyContinue
}
if ($QueueFailed) { exit 1 }
