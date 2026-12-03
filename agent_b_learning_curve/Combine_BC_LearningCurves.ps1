$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$py = Join-Path $root '.venv\Scripts\python.exe'
& $py (Join-Path $PSScriptRoot 'combine.py')
if ($LASTEXITCODE -ne 0) { throw 'B/C combined graph failed; verify BOTH queues are fully completed.' }
