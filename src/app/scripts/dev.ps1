# Start both backend and frontend dev servers
param(
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 3000,
    [string]$PythonExecutable = "python"
)

$backendDir = "$PSScriptRoot\..\backend"
$frontendDir = "$PSScriptRoot\..\frontend"

$repoRoot = (Resolve-Path "$PSScriptRoot\..\..\..").Path

Write-Host "Starting backend (FastAPI) on http://localhost:$BackendPort ..."
$backend = Start-Process -PassThru -NoNewWindow `
    -FilePath $PythonExecutable `
    -ArgumentList "-m", "uvicorn", "src.engine.main:app", "--app-dir", "`"$repoRoot`"", "--reload", "--port", $BackendPort `
    -WorkingDirectory $backendDir

Write-Host "Starting frontend (Next.js) on http://localhost:$FrontendPort ..."
$frontend = Start-Process -PassThru -NoNewWindow `
    -FilePath "cmd.exe" `
    -ArgumentList "/c", "npx next dev -p $FrontendPort" `
    -WorkingDirectory $frontendDir

Write-Host "`nBackend PID: $($backend.Id)"
Write-Host "Frontend PID: $($frontend.Id)"
Write-Host "Press Ctrl+C to stop both."

try {
    while ($true) { Start-Sleep -Seconds 1 }
} finally {
    Stop-Process $backend.Id -Force -ErrorAction SilentlyContinue
    Stop-Process $frontend.Id -Force -ErrorAction SilentlyContinue
}
