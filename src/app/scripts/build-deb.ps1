<#
  Build .deb package for Linux (including Bianbu RISC-V).
  Produces a Debian package that installs as a native desktop app.

  Prerequisites: WSL or Linux with dpkg-deb, Node.js, Python.
  Usage: .\src\app\scripts\build-deb.ps1 [-SkipBuild] [-Arch all|amd64|arm64|riscv64]
#>
param(
    [switch]$SkipBuild,
    [string]$Arch = "all",
    [string]$Version = "0.4.0"
)

$ErrorActionPreference = "Stop"
$repoRoot = Resolve-Path "$PSScriptRoot\..\..\.."
$pkgDir = "$repoRoot\src\app\packaging\linux"
$debRoot = "$env:TEMP\tokreduce-deb"
$frontendDir = "$repoRoot\src\app\frontend"
$backendDir = "$repoRoot\src\app\backend"
$desktopDir = "$repoRoot\src\app\desktop"
$outputDir = "$repoRoot\dist-package"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  TokReduce .deb Package Build" -ForegroundColor Cyan
Write-Host "  Arch: $Arch  Version: $Version" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# 1. Build frontend
if (-not $SkipBuild) {
    Write-Host "[1/4] Building frontend..." -ForegroundColor Yellow
    Push-Location $frontendDir
    try {
        $env:NEXT_PUBLIC_API_BASE_URL = "http://127.0.0.1:8000"
        npx next build
        if ($LASTEXITCODE -ne 0) { throw "Frontend build failed" }
        Write-Host "       Frontend build complete." -ForegroundColor Green
    } finally { Pop-Location }
} else {
    Write-Host "[1/4] Skipping frontend build." -ForegroundColor Yellow
}
Write-Host ""

# 2. Prepare DEB directory structure
Write-Host "[2/4] Preparing package structure..." -ForegroundColor Yellow

if (Test-Path $debRoot) { Remove-Item -Recurse -Force $debRoot }

$appDir = "$debRoot\usr\lib\tokreduce"
New-Item -ItemType Directory -Force -Path $appDir | Out-Null
New-Item -ItemType Directory -Force -Path "$debRoot\usr\share\applications" | Out-Null
New-Item -ItemType Directory -Force -Path "$debRoot\usr\share\icons\hicolor\256x256\apps" | Out-Null
New-Item -ItemType Directory -Force -Path "$debRoot\usr\bin" | Out-Null

# Copy DEBIAN control files
Copy-Item -Recurse "$pkgDir\DEBIAN\*" "$debRoot\DEBIAN\"
# Update architecture and version in control
$control = Get-Content "$debRoot\DEBIAN\control" -Raw
$control = $control -replace "Architecture: all", "Architecture: $Arch"
$control = $control -replace "Version: 0.4.0", "Version: $Version"
$control | Set-Content "$debRoot\DEBIAN\control" -Encoding ASCII

# Mark postinst executable
icacls "$debRoot\DEBIAN\postinst" /grant Everyone:RX 2>$null | Out-Null

# Copy app files
Copy-Item -Recurse "$desktopDir\src\linux-app\*" "$appDir\linux-app\"
Copy-Item -Recurse "$desktopDir\src\float\" "$appDir\float\"
Copy-Item -Recurse "$desktopDir\assets\" "$appDir\assets\"
Copy-Item -Recurse "$repoRoot\src\engine\" "$appDir\engine\"
Copy-Item "$backendDir\pyproject.toml" "$appDir\backend\pyproject.toml"
Copy-Item -Recurse "$frontendDir\.next\" "$appDir\frontend\.next\"
Copy-Item "$frontendDir\package.json" "$appDir\frontend\package.json"
Copy-Item -Recurse "$frontendDir\node_modules\" "$appDir\frontend\node_modules\"
Copy-Item "$frontendDir\next.config.ts" "$appDir\frontend\next.config.ts"

# Desktop entry
Copy-Item "$pkgDir\tokreduce.desktop" "$debRoot\usr\share\applications\"

# Icon (use orb PNG as app icon)
Copy-Item "$desktopDir\assets\floating-orb.png" "$debRoot\usr\share\icons\hicolor\256x256\apps\tokreduce.png"

# Entry point script
@"
#!/bin/bash
export TOKEN_TOOL_DATA_DIR="`$HOME/.tokreduce"
export TOKEN_TOOL_BACKEND_PORT="`${TOKEN_TOOL_BACKEND_PORT:-8000}"
export TOKEN_TOOL_FRONTEND_PORT="`${TOKEN_TOOL_FRONTEND_PORT:-3000}"
cd /usr/lib/tokreduce
exec python3 /usr/lib/tokreduce/linux-app/main.py
"@ | Set-Content "$debRoot\usr\bin\tokreduce" -Encoding ASCII

Write-Host "       Package structure ready." -ForegroundColor Green
Write-Host ""

# 3. Build .deb
Write-Host "[3/4] Building .deb package..." -ForegroundColor Yellow
$debName = "tokreduce_${Version}_${Arch}.deb"
$debPath = "$outputDir\$debName"

New-Item -ItemType Directory -Force -Path $outputDir | Out-Null

# Use WSL if available, otherwise try direct dpkg-deb
if (Get-Command wsl -ErrorAction SilentlyContinue) {
    $linuxRoot = ($debRoot -replace '\\', '/') -replace '^C:', '/mnt/c'
    $linuxOut = ($outputDir -replace '\\', '/') -replace '^C:', '/mnt/c'
    wsl bash -c "chmod -R 755 '$linuxRoot/DEBIAN' && dpkg-deb --build '$linuxRoot' '$linuxOut/$debName'"
    if ($LASTEXITCODE -ne 0) { throw "dpkg-deb failed" }
} else {
    Write-Host "       WSL not found. Package structure built at: $debRoot" -ForegroundColor Yellow
    Write-Host "       Run on Linux: dpkg-deb --build $debRoot $debName" -ForegroundColor Yellow
}

Write-Host "       .deb built: $debPath" -ForegroundColor Green
Write-Host ""

# 4. Verify
Write-Host "[4/4] Package contents:" -ForegroundColor Yellow
if (Get-Command wsl -ErrorAction SilentlyContinue) {
    $linuxPkg = ($debPath -replace '\\', '/') -replace '^C:', '/mnt/c'
    wsl bash -c "dpkg --contents '$linuxPkg'" 2>&1 | Select-Object -First 15
}

$size = if (Test-Path $debPath) { [math]::Round((Get-Item $debPath).Length / 1MB, 1) } else { "N/A" }
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Build Complete!" -ForegroundColor Green
Write-Host "  Output: $debPath" -ForegroundColor Green
Write-Host "  Size  : $size MB" -ForegroundColor Green
Write-Host ""
Write-Host "  Install on target (Bianbu/Ubuntu/Debian):" -ForegroundColor Cyan
Write-Host "    sudo dpkg -i $debName" -ForegroundColor Cyan
Write-Host "    # or: sudo apt install ./$debName" -ForegroundColor Cyan
Write-Host ""
