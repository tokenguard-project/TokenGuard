<#
Build the Marklong bridge plugin as a Bianbu-riscv64 CPython extension.

This is a build-only helper.  It never writes either active LongWork plugin
directory and never restarts riscv-claw.service.  Deployment is intentionally
left to marklong-lab.ps1 after an operator confirms that LongWork is idle.

The compiler venv is deliberately separate from the Hermes runtime venv.  The
script refuses to build unless both report the same CPython 3.12 extension ABI.
#>
[CmdletBinding()]
param(
    [string]$AdbPath = "adb",
    [string]$DeviceUser = "bianbu",
    [string]$BuildPython = "/home/$DeviceUser/.venv-tokenreduce-build/bin/python",
    [string]$RuntimePython = "/home/$DeviceUser/.venv-hermes-riscv/bin/python",
    [string]$PluginSource = (Join-Path $PSScriptRoot "..\..\harness\hermes_plugin\marklong_bridge"),
    [string]$OutputDirectory = (Join-Path $PSScriptRoot "..\backend\dist\marklong-bridge-riscv64")
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Invoke-Adb {
    param(
        [string]$Serial,
        [Parameter(Mandatory = $true)]
        [string[]]$Arguments
    )

    $commandArguments = @()
    if ($Serial) {
        $commandArguments += @("-s", $Serial)
    }
    $commandArguments += $Arguments
    $previousErrorActionPreference = $ErrorActionPreference
    try {
        # adb reports ordinary push progress through stderr.
        $ErrorActionPreference = "Continue"
        $output = & $AdbPath @commandArguments 2>&1
        $adbExitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousErrorActionPreference
    }
    if ($adbExitCode -ne 0) {
        throw "ADB command failed: $($Arguments -join ' ')"
    }
    return @($output)
}

function ConvertTo-RemoteSingleQuoted {
    param([string]$Value)

    $escaped = $Value.Replace("'", "'\''")
    return "'$escaped'"
}

function Invoke-RemoteUser {
    param(
        [string]$Serial,
        [Parameter(Mandatory = $true)]
        [string]$Command
    )

    $remoteCommand = "su - $DeviceUser -c " + (ConvertTo-RemoteSingleQuoted $Command)
    return Invoke-Adb $Serial @("exec-out", $remoteCommand)
}

function Get-AuthorizedDevice {
    $output = & $AdbPath devices 2>&1
    if ($LASTEXITCODE -ne 0) {
        throw "Could not run adb devices."
    }
    $devices = @(
        $output | ForEach-Object {
            $line = [string]$_
            if ($line -match '^([^\s]+)\s+device\s*$') {
                $Matches[1]
            }
        }
    )
    if ($devices.Count -ne 1) {
        throw "Expected exactly one authorized ADB device; found $($devices.Count)."
    }
    return [string]$devices[0]
}

function Get-RemotePythonExtensionSuffix {
    param(
        [string]$Serial,
        [string]$PythonPath,
        [string]$Role
    )

    $probe = @'
import platform
import sys
import sysconfig

assert sys.implementation.name == 'cpython'
assert sys.version_info[:2] == (3, 12)
assert platform.machine() == 'riscv64'
print(sysconfig.get_config_var('EXT_SUFFIX') or '')
'@.Trim()
    $command = "set -eu; " +
        (ConvertTo-RemoteSingleQuoted $PythonPath) +
        " -c " + (ConvertTo-RemoteSingleQuoted $probe)
    $suffix = (@(Invoke-RemoteUser $Serial $command) -join "`n").Trim()
    if ([string]::IsNullOrWhiteSpace($suffix)) {
        throw "$Role Python did not report a CPython extension suffix."
    }
    return $suffix
}

function Assert-NuitkaAvailable {
    param(
        [string]$Serial,
        [string]$PythonPath
    )

    try {
        $command = "set -eu; " +
            (ConvertTo-RemoteSingleQuoted $PythonPath) +
            " -c " + (ConvertTo-RemoteSingleQuoted "import Nuitka")
        Invoke-RemoteUser $Serial $command | Out-Null
    }
    catch {
        throw (
            "Nuitka is missing from the isolated Bianbu build environment. " +
            "Provision it there explicitly before rerunning; this script never mutates a shared venv."
        )
    }
}

function Assert-LocalPluginSource {
    param([string]$SourceDirectory)

    if (-not (Test-Path -LiteralPath $SourceDirectory -PathType Container)) {
        throw "Plugin source is not a directory: $SourceDirectory"
    }
    foreach ($requiredFile in @("plugin.yaml", "__init__.py")) {
        if (-not (Test-Path -LiteralPath (Join-Path $SourceDirectory $requiredFile) -PathType Leaf)) {
            throw "Plugin source is missing ${requiredFile}: $SourceDirectory"
        }
    }
}

function Assert-LocalCompiledArtifact {
    param(
        [string]$ArtifactDirectory,
        [string]$CompiledFileName
    )

    $pythonSources = @(Get-ChildItem -LiteralPath $ArtifactDirectory -Recurse -Filter "*.py" -File)
    if ($pythonSources.Count -gt 0) {
        throw "Enterprise plugin artifact contains Python source files."
    }
    $files = @(Get-ChildItem -LiteralPath $ArtifactDirectory -Recurse -File)
    $expectedNames = @("plugin.yaml", $CompiledFileName)
    if ($files.Count -ne 2 -or @($files | Where-Object { $_.Name -notin $expectedNames }).Count -gt 0) {
        throw "Enterprise plugin artifact must contain only plugin.yaml and one compiled module."
    }
    $compiledModules = @(Get-ChildItem -LiteralPath $ArtifactDirectory -Filter "__init__*.so" -File)
    if ($compiledModules.Count -ne 1) {
        throw "Enterprise plugin artifact must contain exactly one __init__*.so module."
    }
}

$resolvedPluginSource = (Resolve-Path -LiteralPath $PluginSource).Path
$resolvedOutputDirectory = [System.IO.Path]::GetFullPath($OutputDirectory)
Assert-LocalPluginSource $resolvedPluginSource
if (Test-Path -LiteralPath $resolvedOutputDirectory) {
    throw "Refusing to overwrite an existing enterprise plugin artifact: $resolvedOutputDirectory"
}

$outputParent = Split-Path -Parent $resolvedOutputDirectory
New-Item -ItemType Directory -Force -Path $outputParent | Out-Null

$serial = ""
$remoteBuildRoot = ""
$localStage = ""
try {
    $serial = Get-AuthorizedDevice
    $buildSuffix = Get-RemotePythonExtensionSuffix $serial $BuildPython "Build"
    $runtimeSuffix = Get-RemotePythonExtensionSuffix $serial $RuntimePython "Runtime"
    if ($buildSuffix -ne $runtimeSuffix) {
        throw "Build and runtime CPython extension suffixes differ: '$buildSuffix' vs '$runtimeSuffix'."
    }
    Assert-NuitkaAvailable $serial $BuildPython

    $buildId = [guid]::NewGuid().ToString("N")
    $remoteBuildRoot = "/tmp/tokenreduce-marklong-plugin-$buildId"
    if ($remoteBuildRoot -notmatch '^/tmp/tokenreduce-marklong-plugin-[0-9a-f]{32}$') {
        throw "Refusing to clean an unexpected remote build path."
    }
    $remoteSource = "$remoteBuildRoot/source/marklong_bridge"
    $remoteNuitkaOutput = "$remoteBuildRoot/nuitka-output"
    $remoteArtifactRoot = "$remoteBuildRoot/artifact"
    $remoteArtifact = "$remoteArtifactRoot/marklong_bridge"
    $remoteOwner = "${DeviceUser}:${DeviceUser}"

    Invoke-Adb $serial @("shell", "mkdir", "-p", $remoteSource) | Out-Null
    foreach ($fileName in @("plugin.yaml", "__init__.py")) {
        Invoke-Adb $serial @(
            "push",
            (Join-Path $resolvedPluginSource $fileName),
            "$remoteSource/$fileName"
        ) | Out-Null
    }
    Invoke-Adb $serial @("exec-out", "chown", "-R", $remoteOwner, $remoteBuildRoot) | Out-Null

    $nuitkaModule = "-m"
    $nuitkaPackage = "nuitka"
    $compileCommand = "set -eu; mkdir -p " +
        (ConvertTo-RemoteSingleQuoted $remoteNuitkaOutput) +
        "; cd " + (ConvertTo-RemoteSingleQuoted "$remoteBuildRoot/source") + "; " +
        (ConvertTo-RemoteSingleQuoted $BuildPython) + " $nuitkaModule $nuitkaPackage " +
        "--module --output-dir=" + (ConvertTo-RemoteSingleQuoted $remoteNuitkaOutput) +
        " marklong_bridge"
    Invoke-RemoteUser $serial $compileCommand | Out-Null

    $findCompiledCommand = "set -eu; find " +
        (ConvertTo-RemoteSingleQuoted $remoteNuitkaOutput) +
        " -maxdepth 1 -type f -name " +
        (ConvertTo-RemoteSingleQuoted "marklong_bridge*.so") + " -print"
    $compiledFileNames = @(
        @(Invoke-RemoteUser $serial $findCompiledCommand) |
            ForEach-Object {
                $compiledPath = ([string]$_).Trim()
                if (-not [string]::IsNullOrWhiteSpace($compiledPath)) {
                    Split-Path -Leaf $compiledPath
                }
            } |
            Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
    )
    if ($compiledFileNames.Count -ne 1) {
        throw "Nuitka must produce exactly one __init__*.so module; found $($compiledFileNames.Count)."
    }
    $compiledFileName = [string]$compiledFileNames[0]
    $remoteCompiledModule = "$remoteNuitkaOutput/$compiledFileName"
    $artifactFileName = $compiledFileName -replace '^marklong_bridge', '__init__'
    if ($artifactFileName -notmatch '^__init__.*\.so$') {
        throw "Nuitka produced an unexpected compiled module name: '$compiledFileName'."
    }

    $architectureCommand = "set -eu; readelf -h " +
        (ConvertTo-RemoteSingleQuoted $remoteCompiledModule) +
        " | grep -q 'RISC-V'"
    Invoke-RemoteUser $serial $architectureCommand | Out-Null

    $artifactCommand = "set -eu; mkdir -p " +
        (ConvertTo-RemoteSingleQuoted $remoteArtifact) + "; cp " +
        (ConvertTo-RemoteSingleQuoted $remoteCompiledModule) + " " +
        (ConvertTo-RemoteSingleQuoted "$remoteArtifact/$artifactFileName") + "; cp " +
        (ConvertTo-RemoteSingleQuoted "$remoteSource/plugin.yaml") + " " +
        (ConvertTo-RemoteSingleQuoted "$remoteArtifact/plugin.yaml") + "; if find " +
        (ConvertTo-RemoteSingleQuoted $remoteArtifact) +
        " -type f -name '*.py' -print -quit | grep -q .; then exit 1; fi"
    Invoke-RemoteUser $serial $artifactCommand | Out-Null

    $importProgram = "import marklong_bridge; assert hasattr(marklong_bridge, 'pre_tool_call')"
    $importCommand = "set -eu; PYTHONPATH=" +
        (ConvertTo-RemoteSingleQuoted $remoteArtifactRoot) + " " +
        (ConvertTo-RemoteSingleQuoted $RuntimePython) + " -c " +
        (ConvertTo-RemoteSingleQuoted $importProgram)
    Invoke-RemoteUser $serial $importCommand | Out-Null

    $localStage = Join-Path ([System.IO.Path]::GetTempPath()) "tokenreduce-marklong-plugin-$buildId"
    New-Item -ItemType Directory -Force -Path $localStage | Out-Null
    Invoke-Adb $serial @("pull", "$remoteArtifact/$artifactFileName", $localStage) | Out-Null
    Invoke-Adb $serial @("pull", "$remoteArtifact/plugin.yaml", $localStage) | Out-Null
    Assert-LocalCompiledArtifact $localStage $artifactFileName

    New-Item -ItemType Directory -Path $resolvedOutputDirectory | Out-Null
    Copy-Item -LiteralPath (Join-Path $localStage $artifactFileName) -Destination $resolvedOutputDirectory
    Copy-Item -LiteralPath (Join-Path $localStage "plugin.yaml") -Destination $resolvedOutputDirectory
    Assert-LocalCompiledArtifact $resolvedOutputDirectory $artifactFileName
    Write-Output "Built verified RISC-V plugin artifact at $resolvedOutputDirectory"
}
finally {
    if (-not [string]::IsNullOrWhiteSpace($remoteBuildRoot)) {
        try {
            Invoke-Adb $serial @("shell", "rm", "-rf", $remoteBuildRoot) | Out-Null
        }
        catch {
            Write-Warning "Could not remove the temporary remote plugin build directory."
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($localStage)) {
        Remove-Item -LiteralPath $localStage -Recurse -Force -ErrorAction SilentlyContinue
    }
}
