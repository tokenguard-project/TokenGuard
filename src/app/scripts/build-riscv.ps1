<#
  Build TokReduce Docker image for RISC-V (Bianbu / SpacemiT) via QEMU emulation.
  Prerequisites: Docker Desktop with QEMU binfmt support enabled.

  Usage:
    .\src\app\scripts\build-riscv.ps1
#>
param(
    [string]$Tag = "tokreduce:riscv64-latest"
)

$ErrorActionPreference = "Stop"
$repoRoot = Resolve-Path "$PSScriptRoot\..\.\"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  TokReduce RISC-V (Bianbu) Docker Build" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# 1. Ensure QEMU binfmt is registered for RISC-V
Write-Host "[1/3] Setting up QEMU for RISC-V cross-build..." -ForegroundColor Yellow
docker run --rm --privileged tonistiigi/binfmt:latest --install riscv64
Write-Host "       QEMU RISC-V binfmt ready." -ForegroundColor Green

# 2. Build and push multi-arch image
Write-Host "[2/3] Building RISC-V Docker image..." -ForegroundColor Yellow
Write-Host "       Context: $repoRoot"
Write-Host "       Tag    : $Tag"
Write-Host ""

docker buildx build `
    --platform linux/riscv64 `
    --load `
    -t "$Tag" `
    -f "$PSScriptRoot\..\docker\Dockerfile" `
    "$repoRoot"

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: RISC-V Docker build failed!" -ForegroundColor Red
    exit 1
}

Write-Host "       RISC-V image built successfully." -ForegroundColor Green
Write-Host ""

# 3. Verify
Write-Host "[3/3] Verifying image..." -ForegroundColor Yellow
docker image inspect "$Tag" --format 'Architecture: {{.Architecture}}' 2>$null
if ($LASTEXITCODE -eq 0) {
    Write-Host "       Image architecture confirmed." -ForegroundColor Green
} else {
    Write-Host "       WARNING: Could not verify image architecture." -ForegroundColor Yellow
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Build Complete!" -ForegroundColor Green
Write-Host ""
Write-Host "  Image: $Tag"
Write-Host ""
Write-Host "  Test locally (slow QEMU emulation):"
Write-Host "    docker run --rm -p 8000:8000 -p 3000:3000 $Tag"
Write-Host ""
Write-Host "  Export for deployment on Bianbu:"
Write-Host "    docker save $Tag -o tokreduce-riscv64.tar.gz"
Write-Host ""
Write-Host "  Load on Bianbu:"
Write-Host "    docker load -i tokreduce-riscv64.tar.gz"
Write-Host "    docker run -d -p 8000:8000 -p 3000:3000 --restart unless-stopped $Tag"
Write-Host ""
