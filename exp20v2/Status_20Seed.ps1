# No-configuration status command, safe to run while training continues.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Python = Join-Path $Root '.venv\Scripts\python.exe'
Push-Location $Root
try {
    & $Python -m exp20v2.queue --status
    if ($LASTEXITCODE -ne 0) { Write-Warning 'Status script encountered an error; check worker stderr logs' }
} finally { Pop-Location }
$Events = Join-Path $Root 'results\exp20_queue_v2\events.jsonl'
if (Test-Path -LiteralPath $Events) {
    Write-Host "`nLatest queue events:"
    Get-Content -LiteralPath $Events -Tail 8
}
