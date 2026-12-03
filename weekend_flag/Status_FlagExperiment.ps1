$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$py = Join-Path $root '.venv\Scripts\python.exe'
Push-Location $root
try { & $py -m weekend_flag.controller --status }
finally { Pop-Location }
