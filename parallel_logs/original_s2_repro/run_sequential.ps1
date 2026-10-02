$ErrorActionPreference = "Stop"
$root = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"

foreach ($i in 1..2) {
    $run = "a_whitefix_original_s2_repro_r$i"
    $out = Join-Path $PSScriptRoot "$run.out.txt"
    $err = Join-Path $PSScriptRoot "$run.err.txt"

    Write-Host "Starting $run at $(Get-Date)"

    $p = Start-Process `
        -FilePath $python `
        -WorkingDirectory $root `
        -ArgumentList @(
            "-u",
            ".\agent_a\train_agent_a_original_s2_repro.py",
            "--run", $run,
            "--steps", "2000000",
            "--seed", "2",
            "--max-speed-kmh", "30"
        ) `
        -RedirectStandardOutput $out `
        -RedirectStandardError $err `
        -Wait -PassThru

    $path = Join-Path $root "results\agent_a\$run"
    $meta = Join-Path $path "run.json"

    if ($p.ExitCode -ne 0 -or -not (Test-Path $meta)) {
        Write-Host "FAILED: $run"
        exit 1
    }

    $data = Get-Content $meta -Raw | ConvertFrom-Json

    if ($data.status -ne "complete" -or
        $data.actual_steps -ne 2007040 -or
        -not (Test-Path "$path\checkpoints\final.zip")) {
        Write-Host "INCOMPLETE: $run"
        exit 1
    }

    Write-Host "COMPLETE: $run at $(Get-Date)"
}

Write-Host "BOTH EXPERIMENTS COMPLETE"
