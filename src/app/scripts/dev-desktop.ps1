<#
  Task 12A Desktop Shell 开发启动脚本
  编译 TypeScript 并启动 Electron 诊断面板。
  Electron 诊断面板负责管理 backend/frontend 进程，
  通过系统浏览器打开 Web UI 进行完整功能验证。
#>
param(
    [int]$BackendPort = 8000,
    [int]$FrontendPort = 3000,
    [switch]$Debug
)

$ErrorActionPreference = "Stop"
$desktopDir = "$PSScriptRoot\..\desktop"

Write-Host "=== Task 12A: Desktop Process Manager ===" -ForegroundColor Cyan

# 1. Ensure dependencies
if (-not (Test-Path "$desktopDir\node_modules")) {
    Write-Host "[1/3] Installing desktop dependencies..." -ForegroundColor Yellow
    Push-Location $desktopDir
    try {
        npm install
    } finally {
        Pop-Location
    }
} else {
    Write-Host "[1/3] Desktop dependencies already installed." -ForegroundColor Green
}

# 2. Compile TypeScript
Write-Host "[2/3] Compiling TypeScript..." -ForegroundColor Yellow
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

# 3. Clear ELECTRON_RUN_AS_NODE to ensure Electron runs in GUI mode (not Node compatibility mode)
$oldElectronRunAsNode = $env:ELECTRON_RUN_AS_NODE
if ($env:ELECTRON_RUN_AS_NODE) {
    Remove-Item Env:ELECTRON_RUN_AS_NODE
    Write-Host "[!] Cleared ELECTRON_RUN_AS_NODE to enable Electron GUI mode" -ForegroundColor Yellow
}

# 4. Set environment and launch Electron
Write-Host "[3/3] Starting Electron diagnostic panel..." -ForegroundColor Yellow

$env:TOKEN_TOOL_BACKEND_PORT = "$BackendPort"
$env:TOKEN_TOOL_FRONTEND_PORT = "$FrontendPort"
if ($Debug) {
    $env:TOKEN_TOOL_DESKTOP_DEBUG = "1"
}

Write-Host ""
Write-Host "  Backend port : $BackendPort"
Write-Host "  Frontend port: $FrontendPort"
Write-Host "  Debug mode   : $(if ($Debug) { 'ON' } else { 'OFF' })"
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
