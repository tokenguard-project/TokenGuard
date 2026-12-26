# Run all linters: backend + frontend
param(
    [string]$PythonExecutable = "python"
)

$ErrorActionPreference = "Stop"

Write-Host "=== Running backend lint ==="
Set-Location "$PSScriptRoot\..\backend"
& $PythonExecutable -m ruff check .
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n=== Running frontend lint ==="
Set-Location "$PSScriptRoot\..\frontend"
npm run lint
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n=== All lint checks passed ==="
