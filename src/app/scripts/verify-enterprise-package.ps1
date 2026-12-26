<#
  Verify the payload that electron-builder will embed in the enterprise NSIS
  installer.  The NSIS installer is generated from win-unpacked, so auditing
  this exact staging tree prevents source, internal materials, and common
  credentials from crossing the delivery boundary.

  This script is local-only.  It never contacts LongWork, the box, or a trace
  receiver, and it does not modify the package being inspected.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$PackageDirectory,
    [Parameter(Mandatory = $true)]
    [string]$DesktopDirectory
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$resolvedPackageDirectory = (Resolve-Path -LiteralPath $PackageDirectory).Path
$resolvedDesktopDirectory = (Resolve-Path -LiteralPath $DesktopDirectory).Path
$unpackedDirectory = Join-Path $resolvedPackageDirectory "win-unpacked"
$appAsar = Join-Path $unpackedDirectory "resources\app.asar"
$asarCommand = Join-Path $resolvedDesktopDirectory "node_modules\.bin\asar.cmd"

if (-not (Test-Path -LiteralPath $unpackedDirectory -PathType Container)) {
    throw "electron-builder did not produce win-unpacked at $unpackedDirectory"
}
if (-not (Test-Path -LiteralPath $appAsar -PathType Leaf)) {
    throw "electron-builder did not produce resources\\app.asar at $appAsar"
}
if (-not (Test-Path -LiteralPath $asarCommand -PathType Leaf)) {
    throw "Cannot audit app.asar because asar.cmd is unavailable at $asarCommand"
}

$prohibitedExtensions = @(".py", ".pyc", ".pyo", ".map")
$prohibitedPathSegments = @(
    "frontend",
    "renderer",
    "test",
    "tests",
    "docs",
    "plans",
    "evalruns",
    ".claude",
    "migrations",
    "__pycache__"
)
$prohibitedFileNames = @("agents.md", "memory.md")
$textExtensions = @(".env", ".ini", ".json", ".js", ".md", ".toml", ".txt", ".yaml", ".yml")
$secretPatterns = @(
    "-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "\bAKIA[0-9A-Z]{16}\b",
    '(?i)authorization\s*:\s*bearer\s+(?!\$|<|\{)[^\s"'']+'
)

function Get-ForbiddenPackageFiles {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Root
    )

    return @(
        Get-ChildItem -LiteralPath $Root -Recurse -File | Where-Object {
            $relativePath = $_.FullName.Substring($Root.Length).TrimStart([char[]]@("\", "/"))
            $segments = $relativePath -split "[\\/]"
            $_.Extension.ToLowerInvariant() -in $prohibitedExtensions -or
            $_.Name.ToLowerInvariant() -in $prohibitedFileNames -or
            @($segments | Where-Object {
                $_.ToLowerInvariant() -in $prohibitedPathSegments
            }).Count -gt 0
        }
    )
}

function Get-PotentialSecretFiles {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Root
    )

    $matches = @()
    foreach ($file in Get-ChildItem -LiteralPath $Root -Recurse -File) {
        if ($file.Extension.ToLowerInvariant() -notin $textExtensions -or $file.Length -gt 4MB) {
            continue
        }
        $text = Get-Content -LiteralPath $file.FullName -Raw
        foreach ($pattern in $secretPatterns) {
            if ($text -match $pattern) {
                $matches += $file.FullName
                break
            }
        }
    }
    return @($matches)
}

function Assert-DeliveryBoundary {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Root,
        [Parameter(Mandatory = $true)]
        [string]$Label
    )

    $forbiddenFiles = @(Get-ForbiddenPackageFiles -Root $Root)
    if ($forbiddenFiles.Count -gt 0) {
        $paths = ($forbiddenFiles | ForEach-Object FullName) -join [Environment]::NewLine
        throw "$Label contains prohibited delivery files:`n$paths"
    }

    $secretFiles = @(Get-PotentialSecretFiles -Root $Root)
    if ($secretFiles.Count -gt 0) {
        $paths = $secretFiles -join [Environment]::NewLine
        throw "$Label contains a possible credential; remove it before delivery:`n$paths"
    }
}

$asarExtractionDirectory = Join-Path ([System.IO.Path]::GetTempPath()) (
    "tokenreduce-package-audit-" + [guid]::NewGuid().ToString("N")
)
try {
    Assert-DeliveryBoundary -Root $unpackedDirectory -Label "win-unpacked"

    New-Item -ItemType Directory -Path $asarExtractionDirectory | Out-Null
    & $asarCommand extract $appAsar $asarExtractionDirectory
    if ($LASTEXITCODE -ne 0) {
        throw "asar.cmd could not extract $appAsar for delivery-boundary auditing"
    }
    Assert-DeliveryBoundary -Root $asarExtractionDirectory -Label "app.asar"
}
finally {
    if (Test-Path -LiteralPath $asarExtractionDirectory) {
        Remove-Item -LiteralPath $asarExtractionDirectory -Recurse -Force
    }
}

Write-Output "Enterprise package delivery-boundary audit passed."
