$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$py = Join-Path $root '.venv\Scripts\python.exe'
& $py (Join-Path $PSScriptRoot 'controller.py') plot
if ($LASTEXITCODE -ne 0) { throw 'Plot generation failed.' }
