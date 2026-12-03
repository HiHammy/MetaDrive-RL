$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $root
$cOut = Join-Path $root 'results\c20_checkpoint_learning_curve'
$bOut = Join-Path $root 'results\b20_checkpoint_learning_curve'
$combined = Join-Path $root 'results\bc20_checkpoint_learning_curve'
New-Item -ItemType Directory -Path $combined -Force | Out-Null
$cLock = Join-Path $cOut 'queue.running.lock'
$bLock = Join-Path $bOut 'queue.running.lock'
$cState = Join-Path $cOut 'state.json'
$bState = Join-Path $bOut 'state.json'
$lock = Join-Path $combined 'autoqueue.running.lock'
$log = Join-Path $combined 'autoqueue.progress.log'
$done = Join-Path $combined 'autoqueue.finished.json'
$lockHandle = $null
$ownsLock = $false
function Note([string]$msg) {
    $line = "[$((Get-Date).ToString('yyyy-MM-dd HH:mm:ss'))] $msg"
    $line | Tee-Object -FilePath $log -Append
}
function Read-State([string]$path) {
    if (!(Test-Path $path)) { return $null }
    try { return (Get-Content -LiteralPath $path -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop) }
    catch { return $null }  # controller updates its state.json atomically; retry on transient access
}
try {
    $lockHandle = [System.IO.File]::Open($lock, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write, [System.IO.FileShare]::None)
    $bytes = [System.Text.Encoding]::UTF8.GetBytes("PID=$PID; started=$(Get-Date -Format o)`n")
    $lockHandle.Write($bytes,0,$bytes.Length)
    $lockHandle.Dispose()
    $lockHandle = $null
    $ownsLock = $true

    Note 'Automatic handoff active. Waiting for verified Agent C completion; no additional C queue launched.'
    while ($true) {
        $c = Read-State $cState
        if ($null -ne $c -and $c.event -eq 'controller-exception') {
            throw 'Agent C controller reported failure. Will not start B; inspect C logs.'
        }
        if (!(Test-Path $cLock)) {
            if ($null -ne $c -and $c.event -eq 'ALL-DONE' -and [int]$c.verified -eq 220) { break }
            throw 'C queue is not running and did not report verified ALL-DONE (220/220). B will not start.'
        }
        Start-Sleep -Seconds 60
    }

    Note 'Agent C verified ALL-DONE (220/220), and C lock is clear. Starting Agent B.'
    $startB = Join-Path $root 'agent_b_learning_curve\Start_B_LearningCurve.ps1'
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $startB 2>&1 | ForEach-Object { Note "START-B: $_" }
    if ($LASTEXITCODE -ne 0) { throw "Agent B startup failed (exit code $LASTEXITCODE); check handoff log." }
    Note 'Agent B start command succeeded. Waiting for its checkpoint queue to finish.'
    $bLaunchAt = Get-Date
    $seenBActive = $false
    while ($true) {
        $b = Read-State $bState
        if ($null -ne $b -and $b.event -eq 'controller-exception') {
            throw 'Agent B controller reported failure; inspect B controller.stderr.log.'
        }
        if ($null -ne $b -and $b.event -eq 'ALL-DONE' -and [int]$b.verified -eq 220 -and !(Test-Path $bLock)) { break }
        if (Test-Path $bLock) { $seenBActive = $true }
        if (!$seenBActive -and ((Get-Date) - $bLaunchAt).TotalMinutes -ge 20) {
            throw 'B queue did not initialize within 20 minutes. Check B controller logs.'
        }
        if ($seenBActive -and !(Test-Path $bLock)) {
            throw 'B queue stopped without verified ALL-DONE. Check B controller logs.'
        }
        Start-Sleep -Seconds 60
    }

    Note 'Agent B verified ALL-DONE (220/220). Creating combined graph.'
    $combine = Join-Path $root 'agent_b_learning_curve\Combine_BC_LearningCurves.ps1'
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $combine 2>&1 | ForEach-Object { Note "COMBINE: $_" }
    if ($LASTEXITCODE -ne 0) { throw "Graph combination failed (exit code $LASTEXITCODE)." }
    @{status='ALL-DONE'; time=(Get-Date).ToString('o'); B=220; C=220; graph='BC20_MatchedCheckpoint_LearningCurves.svg'} | ConvertTo-Json | Set-Content -Path $done -Encoding UTF8
    Note 'ALL-DONE: both B and C finished and the combined graph is ready.'
}
catch {
    Note "HANDOFF-FAILED: $($_.Exception.Message)"
    exit 1
}
finally {
    if ($null -ne $lockHandle) { $lockHandle.Dispose() }
    if ($ownsLock -and (Test-Path $lock)) { Remove-Item -LiteralPath $lock -Force -ErrorAction SilentlyContinue }
}
