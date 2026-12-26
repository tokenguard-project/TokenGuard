<#
  Enterprise Windows Packaging build script.
  Produces a NSIS installer (.exe) in dist-package/.

  Pipeline:
    1. Check prerequisites (Node.js, Python, Nuitka)
    2. Compile desktop TypeScript
    3. Build a Nuitka standalone backend without Python source files
    4. Download OTel Collector
    5. Package with electron-builder
    6. Audit the exact NSIS staging payload

  Usage:
    .\scripts\build-package.ps1 [-SkipPrereqCheck] [-SkipBuild]
#>
param(
    [switch]$SkipPrereqCheck,
    [switch]$SkipBuild,
    [switch]$Debug,
    [ValidateSet("marklong", "full")]
    [string]$Flavor = "marklong"
)

$ErrorActionPreference = "Stop"
$repoRoot = Resolve-Path "$PSScriptRoot\.."
$projectRoot = (Resolve-Path (Join-Path $repoRoot "..\..")).Path
$desktopDir = "$repoRoot\desktop"
$backendDir = "$repoRoot\backend"
if ($Flavor -eq "marklong") {
    $outputDir = "$repoRoot\dist-package-marklong"
} else {
    $outputDir = "$repoRoot\dist-package"
}
$compiledPluginDir = Join-Path $backendDir "dist\marklong-bridge-riscv64"
$pythonCmd = if ($env:TOKEN_TOOL_PYTHON) { $env:TOKEN_TOOL_PYTHON } else { "python" }

function Assert-CompiledPluginBundle {
    param(
        [Parameter(Mandatory = $true)]
        [string]$BundleDirectory
    )

    if (-not (Test-Path -LiteralPath $BundleDirectory -PathType Container)) {
        throw "The compiled RISC-V plugin bundle is missing: $BundleDirectory"
    }

    $pluginYaml = Join-Path $BundleDirectory "plugin.yaml"
    if (-not (Test-Path -LiteralPath $pluginYaml -PathType Leaf)) {
        throw "The compiled RISC-V plugin bundle is missing plugin.yaml: $BundleDirectory"
    }

    $compiledModules = @(
        Get-ChildItem -LiteralPath $BundleDirectory -File |
            Where-Object { $_.Name -like "__init__*.so" }
    )
    if ($compiledModules.Count -ne 1) {
        throw "The compiled RISC-V plugin bundle must contain exactly one compiled module: $BundleDirectory"
    }

    $unexpectedFiles = @(
        Get-ChildItem -LiteralPath $BundleDirectory -File |
            Where-Object { $_.Name -notin @("plugin.yaml", $compiledModules[0].Name) }
    )
    if ($unexpectedFiles.Count -gt 0) {
        $names = ($unexpectedFiles | ForEach-Object Name) -join ", "
        throw "The compiled RISC-V plugin bundle contains unexpected files: $names"
    }

    $sourceFiles = @(Get-ChildItem -LiteralPath $BundleDirectory -Recurse -File |
        Where-Object { $_.Extension -in @(".py", ".pyc", ".pyo", ".map") })
    if ($sourceFiles.Count -gt 0) {
        $paths = ($sourceFiles | ForEach-Object FullName) -join [Environment]::NewLine
        throw "The compiled RISC-V plugin bundle contains source files:`n$paths"
    }
}

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  TokReduce Windows Packaging Build" -ForegroundColor Cyan
Write-Host "  Task 12C: NSIS Installer" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# ============================================================
# 1. Prerequisites
# ============================================================
if (-not $SkipPrereqCheck) {
    Write-Host "[1/6] Checking prerequisites..." -ForegroundColor Yellow

    $errors = @()

    # Node.js
    try {
        $nodeVer = node --version 2>$null
        if ($LASTEXITCODE -ne 0) { throw "not found" }
        Write-Host "       Node.js: $nodeVer" -ForegroundColor Green
    } catch {
        $errors += "Node.js is required but not found in PATH"
    }

    # Python
    try {
        $pyVer = & $pythonCmd --version 2>&1
        if ($LASTEXITCODE -ne 0) { throw "not found" }
        Write-Host "       Python : $pyVer" -ForegroundColor Green
    } catch {
        $errors += "Python is required but not found. Set TOKEN_TOOL_PYTHON env var or add Python to PATH."
    }

    # Nuitka is a build-time dependency only. The distributed backend is its
    # standalone output, not this Python environment or the project source.
    try {
        & $pythonCmd -c "import nuitka" 2>&1 | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "not found" }
        Write-Host "       Nuitka: available" -ForegroundColor Green
    } catch {
        $errors += "Nuitka is required. Install with: pip install nuitka"
    }

    # Desktop node_modules
    if (-not (Test-Path "$desktopDir\node_modules")) {
        Write-Host "       Installing desktop dependencies..." -ForegroundColor Yellow
        Push-Location $desktopDir
        try {
            npm install
            if ($LASTEXITCODE -ne 0) {
                $errors += "Failed to install desktop dependencies (npm install)"
            }
        } finally {
            Pop-Location
        }
    }
    Write-Host "       Desktop dependencies: OK" -ForegroundColor Green

    if ($errors.Count -gt 0) {
        Write-Host ""
        Write-Host "Prerequisite check failed:" -ForegroundColor Red
        foreach ($e in $errors) {
            Write-Host "  - $e" -ForegroundColor Red
        }
        Write-Host ""
        Write-Host "Use -SkipPrereqCheck to bypass this check (not recommended)." -ForegroundColor Yellow
        exit 1
    }
    Write-Host "       All prerequisites met." -ForegroundColor Green
} else {
    Write-Host "[1/6] Skipping prerequisite check (-SkipPrereqCheck)." -ForegroundColor Yellow
}
Write-Host ""

# ============================================================
# 2. Compile desktop TypeScript
# ============================================================
if (-not $SkipBuild) {
    Write-Host "[2/6] Compiling desktop TypeScript..." -ForegroundColor Yellow

    Push-Location $desktopDir
    try {
        npx tsc
        if ($LASTEXITCODE -ne 0) {
            Write-Host "ERROR: TypeScript compilation failed!" -ForegroundColor Red
            exit 1
        }
        Write-Host "       TypeScript compiled to desktop/dist/" -ForegroundColor Green
    } finally {
        Pop-Location
    }
} else {
    Write-Host "[2/6] Skipping TypeScript compilation (-SkipBuild)." -ForegroundColor Yellow
}
Write-Host ""

# ============================================================
# 3. Build backend.exe with Nuitka standalone
# ============================================================
if (-not $SkipBuild) {
    Write-Host "[3/6] Building backend.exe with Nuitka standalone..." -ForegroundColor Yellow

    Push-Location $projectRoot
    try {
        $backendOutputDir = Join-Path $backendDir "dist"
        # Nuitka names standalone directories after the entry-point module
        # (`run_backend.dist`/`.build`) even when the executable itself is
        # renamed with --output-filename. Normalize that implementation detail
        # before electron-builder consumes the artifact.
        $backendArtifactDir = Join-Path $backendOutputDir "backend.dist"
        $backendBuildDir = Join-Path $backendOutputDir "backend.build"
        $nuitkaArtifactDir = Join-Path $backendOutputDir "run_backend.dist"
        $nuitkaBuildDir = Join-Path $backendOutputDir "run_backend.build"

        # Only replace the two known build directories, never the repository
        # or an arbitrary user path. NOTE: use a dedicated loop variable, not
        # $outputDir -- PowerShell foreach leaks its variable to script scope and
        # would clobber the flavor output dir used by the audit/summary below.
        foreach ($staleDir in @($backendArtifactDir, $backendBuildDir, $nuitkaArtifactDir, $nuitkaBuildDir)) {
            if (Test-Path -LiteralPath $staleDir) {
                Remove-Item -LiteralPath $staleDir -Recurse -Force
            }
        }

        $nuitkaArgs = @(
            "-m",
            "nuitka",
            "--mode=standalone",
            "--assume-yes-for-downloads",
            "--output-dir=$backendOutputDir",
            "--output-filename=backend.exe",
            "--nofollow-import-to=src.app.backend.migrations",
            "--nofollow-import-to=pytest",
            "--nofollow-import-to=unittest",
            "--nofollow-import-to=PyInstaller",
            "--noinclude-pytest-mode=nofollow",
            "--include-package=src.engine.detection.redundancy",
            "--include-package=src.engine.modeling.graph",
            "--include-package=src.harness.profile",
            "--include-package=src.harness.injection",
            "--include-package=src.harness.hooks",
            "--include-package=src.harness.skills.deploy_l1_l5",
            (Join-Path $backendDir "run_backend.py")
        )
        & $pythonCmd @nuitkaArgs
        if ($LASTEXITCODE -ne 0) {
            Write-Host "ERROR: Nuitka backend build failed!" -ForegroundColor Red
            exit 1
        }

        if (-not (Test-Path -LiteralPath $nuitkaArtifactDir -PathType Container)) {
            throw "Nuitka did not produce the expected standalone directory: $nuitkaArtifactDir"
        }
        Move-Item -LiteralPath $nuitkaArtifactDir -Destination $backendArtifactDir

        if (-not (Test-Path -LiteralPath (Join-Path $backendArtifactDir "backend.exe"))) {
            Write-Host "ERROR: Nuitka did not produce backend.dist\\backend.exe." -ForegroundColor Red
            exit 1
        }

        $prohibitedFiles = @(
            Get-ChildItem -LiteralPath $backendArtifactDir -Recurse -File |
                Where-Object {
                    $_.Extension -in ".py", ".pyc", ".pyo", ".map" -or
                    $_.FullName -match "[\\/](tests?|migrations)[\\/]"
                }
        )
        if ($prohibitedFiles.Count -gt 0) {
            $prohibitedList = ($prohibitedFiles | ForEach-Object FullName) -join [Environment]::NewLine
            throw "Enterprise backend artifact contains prohibited source files:`n$prohibitedList"
        }
        Write-Host "       backend.dist built without Python source files." -ForegroundColor Green
    } finally {
        Pop-Location
    }
} else {
    Write-Host "[3/6] Skipping Nuitka backend build (-SkipBuild)." -ForegroundColor Yellow
    Write-Host "       WARNING: Ensure backend/dist/backend.dist/backend.exe exists." -ForegroundColor Yellow
}
Write-Host ""

# ============================================================
# 4. Verify the compiled RISC-V plugin bundle
# ============================================================
Write-Host "[4/7] Verifying compiled RISC-V plugin bundle..." -ForegroundColor Yellow
Assert-CompiledPluginBundle -BundleDirectory $compiledPluginDir
Write-Host "       plugin.yaml + one compiled module ready." -ForegroundColor Green
Write-Host ""

# ============================================================
# 5. Download OTel Collector for packaging
# ============================================================
$otelcolVersion = "0.121.0"
$otelcolBinary = if ($env:TOKEN_TOOL_OTELCOL_VERSION) { $env:TOKEN_TOOL_OTELCOL_VERSION } else { $otelcolVersion }
$otelcolUrl = "https://github.com/open-telemetry/opentelemetry-collector-releases/releases/download/v${otelcolBinary}/otelcol-contrib_${otelcolBinary}_windows_amd64.tar.gz"
$otelcolDestDir = "$repoRoot\..\otel"

if ($Flavor -eq "marklong") {
    Write-Host "[5/7] Delivery flavor: skipping OTel Collector" -ForegroundColor Yellow
} else {
    Write-Host "[5/7] OTel Collector binary..." -ForegroundColor Yellow
    if (Test-Path "$otelcolDestDir\otelcol-contrib.exe") {
        Write-Host "       otelcol-contrib.exe already exists, skipping download." -ForegroundColor Green
    } else {
        Write-Host "       Downloading from ${otelcolUrl}..." -ForegroundColor Yellow
        if (-not (Test-Path $otelcolDestDir)) {
            New-Item -ItemType Directory -Path $otelcolDestDir -Force | Out-Null
        }
        $otelcolArchive = "$env:TEMP\otelcol-contrib.tar.gz"
        try {
            Invoke-WebRequest -Uri $otelcolUrl -OutFile $otelcolArchive -TimeoutSec 600
            Write-Host "       Extracting..." -ForegroundColor Yellow
            tar -xzf $otelcolArchive -C $otelcolDestDir
            Write-Host "       otelcol-contrib.exe ready." -ForegroundColor Green
        } catch {
            Write-Host "ERROR: Failed to download OTel Collector: $_" -ForegroundColor Red
            exit 1
        } finally {
            if (Test-Path $otelcolArchive) {
                Remove-Item $otelcolArchive -Force
            }
        }
    }
}
Write-Host ""

# ============================================================
# 6. Package with electron-builder
# ============================================================
Write-Host "[6/7] Packaging with electron-builder..." -ForegroundColor Yellow

# Clear ELECTRON_RUN_AS_NODE so electron-builder can spawn Electron as GUI
$oldElectronRunAsNode = $env:ELECTRON_RUN_AS_NODE
if ($env:ELECTRON_RUN_AS_NODE) {
    Remove-Item Env:ELECTRON_RUN_AS_NODE
    Write-Host "       Cleared ELECTRON_RUN_AS_NODE" -ForegroundColor Yellow
}

Push-Location $desktopDir
try {
    if ($Debug) {
        $env:DEBUG = "electron-builder"
    }

    if ($Flavor -eq "marklong") {
        npm run pack:marklong
        if ($LASTEXITCODE -ne 0) {
            Write-Host "ERROR: marklong packaging failed!" -ForegroundColor Red
            exit 1
        }
    } else {
        npx electron-builder --win --config electron-builder.yml
        if ($LASTEXITCODE -ne 0) {
            Write-Host "ERROR: electron-builder packaging failed!" -ForegroundColor Red
            exit 1
        }
    }
} finally {
    Pop-Location
    if ($oldElectronRunAsNode) {
        $env:ELECTRON_RUN_AS_NODE = $oldElectronRunAsNode
        Write-Host "       Restored ELECTRON_RUN_AS_NODE" -ForegroundColor Yellow
    }
}

Write-Host ""

# ============================================================
# 7. Audit the final NSIS staging payload
# ============================================================
Write-Host "[7/7] Auditing enterprise package contents..." -ForegroundColor Yellow
$packageAudit = Join-Path $PSScriptRoot "verify-enterprise-package.ps1"
& $packageAudit -PackageDirectory $outputDir -DesktopDirectory $desktopDir
Write-Host "       Delivery-boundary audit passed." -ForegroundColor Green
Write-Host ""

# ============================================================
# Done
# ============================================================
$pkgVersion = (Get-Content "$desktopDir\package.json" | ConvertFrom-Json).version
$expectedExe = "$outputDir\TokReduce Setup $pkgVersion.exe"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Build Complete!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
if (Test-Path $expectedExe) {
    Write-Host "  Output: $expectedExe" -ForegroundColor Green
    $fileInfo = Get-Item $expectedExe
    Write-Host "  Size  : $([math]::Round($fileInfo.Length / 1MB, 1)) MB" -ForegroundColor Green
} else {
    Write-Host "  Output directory: $outputDir" -ForegroundColor Yellow
    Write-Host "  (Expected: $expectedExe)" -ForegroundColor Yellow
}
Write-Host ""
Write-Host "  Next step: Install on a clean machine and verify:" -ForegroundColor Cyan
Write-Host "    - Floating orb and live panel load real data" -ForegroundColor Cyan
Write-Host "    - System tray works (show/hide/quit)" -ForegroundColor Cyan
Write-Host "    - Database writes to %APPDATA%\TokReduce" -ForegroundColor Cyan
Write-Host "    - No residual processes after exit" -ForegroundColor Cyan
Write-Host ""
