<#
  Task 12B Production Desktop Shell 启动脚本
  构建 frontend production build，然后启动 Electron 内嵌 production UI。
  Electron 主窗口直接显示生产构建后的 Next.js 前端页面。
#>
param(
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 3000,
    [string]$StartPath = "/",
    [switch]$Debug,
    [switch]$SkipBuild,
    [switch]$PreserveFrontend
)

$ErrorActionPreference = "Stop"
$repoRoot = "$PSScriptRoot\.."
$desktopDir = "$repoRoot\desktop"
$frontendDir = "$repoRoot\frontend"
$backendUrl = "http://127.0.0.1:${BackendPort}"

Write-Host "=== Task 12B: Embedded Production UI ===" -ForegroundColor Cyan

function Stop-ProcessOnTcpPort {
    param([int]$Port)

    $connections = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
    if (-not $connections) {
        return
    }

    $processIds = $connections | Select-Object -ExpandProperty OwningProcess -Unique
    foreach ($processId in $processIds) {
        if (-not $processId -or $processId -eq $PID) {
            continue
        }
        try {
            $process = Get-Process -Id $processId -ErrorAction Stop
            Write-Host "       Stopping existing process on port ${Port}: PID=$processId Name=$($process.ProcessName)" -ForegroundColor Yellow
            Stop-Process -Id $processId -Force -ErrorAction Stop
        } catch {
            Write-Host "       Failed to stop PID=$processId on port ${Port}: $($_.Exception.Message)" -ForegroundColor Red
        }
    }
}

# 1. Build frontend (production)
if (-not $SkipBuild) {
    Write-Host "[1/4] Building frontend (next build)..." -ForegroundColor Yellow
    Write-Host "       NEXT_PUBLIC_API_BASE_URL = $backendUrl"

    Push-Location $frontendDir
    try {
        $env:NEXT_PUBLIC_API_BASE_URL = $backendUrl
        npx next build
        if ($LASTEXITCODE -ne 0) {
            Write-Host "Frontend build failed!" -ForegroundColor Red
            exit 1
        }
        Write-Host "       Frontend production build complete." -ForegroundColor Green
    } finally {
        Pop-Location
    }
} else {
    Write-Host "[1/4] Skipping frontend build (-SkipBuild)." -ForegroundColor Yellow
}

# 2. Ensure desktop dependencies
if (-not (Test-Path "$desktopDir\node_modules")) {
    Write-Host "[2/4] Installing desktop dependencies..." -ForegroundColor Yellow
    Push-Location $desktopDir
    try {
        npm install
    } finally {
        Pop-Location
    }
} else {
    Write-Host "[2/4] Desktop dependencies already installed." -ForegroundColor Green
}

# 3. Compile TypeScript
Write-Host "[3/4] Compiling TypeScript..." -ForegroundColor Yellow
Push-Location $desktopDir
try {
    npx tsc
    if ($LASTEXITCODE -ne 0) {
        Write-Host "TypeScript compilation failed!" -ForegroundColor Red
        exit 1
    }
    Write-Host "       TypeScript compiled to desktop/dist/" -ForegroundColor Green
} finally {
    Pop-Location
}

# 4. Clear ELECTRON_RUN_AS_NODE and launch Electron in production mode
if (-not $PreserveFrontend) {
    Write-Host "[4/4] Ensuring frontend port uses the fresh production build..." -ForegroundColor Yellow
    Stop-ProcessOnTcpPort -Port $FrontendPort
    Start-Sleep -Milliseconds 500
} else {
    Write-Host "[4/4] Preserving existing frontend process on port $FrontendPort." -ForegroundColor Yellow
}

$oldElectronRunAsNode = $env:ELECTRON_RUN_AS_NODE
if ($env:ELECTRON_RUN_AS_NODE) {
    Remove-Item Env:ELECTRON_RUN_AS_NODE
    Write-Host "[!] Cleared ELECTRON_RUN_AS_NODE to enable Electron GUI mode" -ForegroundColor Yellow
}

Write-Host "[4/4] Starting Electron with production UI..." -ForegroundColor Yellow

$env:TOKEN_TOOL_BACKEND_PORT = "$BackendPort"
$env:TOKEN_TOOL_FRONTEND_PORT = "$FrontendPort"
$env:TOKEN_TOOL_START_PATH = "$StartPath"
$env:TOKEN_TOOL_PRODUCTION = "1"
if ($Debug) {
    $env:TOKEN_TOOL_DESKTOP_DEBUG = "1"
}

Write-Host ""
Write-Host "  Backend URL  : $backendUrl"
Write-Host "  Frontend port: $FrontendPort"
Write-Host "  Start path   : $StartPath"
Write-Host "  Mode         : Production (embedded UI)"
Write-Host "  Debug        : $(if ($Debug) { 'ON' } else { 'OFF' })"
Write-Host ""

Push-Location $desktopDir
try {
    npx electron .
} finally {
    Pop-Location
    Write-Host "Electron exited." -ForegroundColor Cyan
    # Restore ELECTRON_RUN_AS_NODE if it was set
    if ($oldElectronRunAsNode) {
        $env:ELECTRON_RUN_AS_NODE = $oldElectronRunAsNode
        Write-Host "[!] Restored ELECTRON_RUN_AS_NODE" -ForegroundColor Yellow
    }
}
