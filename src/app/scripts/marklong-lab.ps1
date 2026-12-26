[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet("Start", "Status", "Stop")]
    [string]$Action = "Start",
    [string]$AdbPath = "adb",
    [string]$BackendPython = "python",
    [string]$Token = $env:TOKEN_TOOL_HERMES_BRIDGE_TOKEN,
    [string]$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path,
    [string]$PluginBundle = "",
    [switch]$RequireCompiledPlugin,
    [int]$BackendPort = 8000,
    [ValidateSet("lan")]
    [string]$Transport = "lan",
    [string]$BridgeHost = "",
    [string]$DeviceUser = "bianbu",
    [string]$RemoteRepoRoot = "",
    [string]$RemoteRuntimeDir = "/run/user/1000",
    [string]$HermesExecutable = "",
    [switch]$SkipGatewayRestart
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$StateDir = Join-Path $env:LOCALAPPDATA "TokenReduce\marklong-lab"
$PidPath = Join-Path $StateDir "marklong-lab-backend.pid"
$StdoutPath = Join-Path $StateDir "backend.stdout.log"
$StderrPath = Join-Path $StateDir "backend.stderr.log"
$PluginSource = Join-Path $RepoRoot "src\harness\hermes_plugin\marklong_bridge"
if (-not [string]::IsNullOrWhiteSpace($PluginBundle)) {
    if (-not (Test-Path -LiteralPath $PluginBundle -PathType Container)) {
        throw "PluginBundle is not a directory: $PluginBundle"
    }
    $PluginSource = (Resolve-Path -LiteralPath $PluginBundle).Path
}
$RemoteHome = "/home/$DeviceUser/.marklong"
if ([string]::IsNullOrWhiteSpace($RemoteRepoRoot)) {
    $RemoteRepoRoot = "/home/$DeviceUser/apps/riscv_claw"
}
$RemotePlugin = "$RemoteHome/plugins/marklong-bridge"
$RemotePluginSource = "$RemoteRepoRoot/resources/gateway/plugins/marklong-bridge"
$RemoteEnv = "$RemoteHome/.marklong-bridge.env"
$RemoteDotEnv = "$RemoteHome/.env"
$ResolvedHermesExecutable = $HermesExecutable
if ([string]::IsNullOrWhiteSpace($ResolvedHermesExecutable)) {
    $ResolvedHermesExecutable = "/home/$DeviceUser/.venv-hermes-riscv/bin/hermes"
}
if ($Transport -eq "lan") {
    if ([string]::IsNullOrWhiteSpace($BridgeHost)) {
        throw "BridgeHost is required when Transport=lan."
    }
    if ($BridgeHost -eq [System.Net.IPAddress]::Any.ToString()) {
        throw "BridgeHost must identify the host WLAN address when Transport=lan."
    }
    $BackendBindHost = $BridgeHost
    $BackendUrl = "http://{0}:{1}" -f $BridgeHost, $BackendPort
    $BridgeUrl = $BackendUrl
}
# Default remote plugin target: /home/bianbu/.marklong/plugins/marklong-bridge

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
        # adb writes successful push progress to stderr; do not let PowerShell
        # promote that stream to a terminating error under Strict/Stop mode.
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

function Get-RemoteEnvironmentPrefix {
    return "export XDG_RUNTIME_DIR=$RemoteRuntimeDir; export PATH=/home/$DeviceUser/.venv-hermes-riscv/bin:`$PATH; "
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

function Ensure-StateDirectory {
    New-Item -ItemType Directory -Force -Path $StateDir | Out-Null
}

function Test-Backend {
    try {
        $health = Invoke-RestMethod `
            -Uri "$BackendUrl/health" `
            -Method Get `
            -TimeoutSec 2
        return $health.status -eq "ok"
    }
    catch {
        return $false
    }
}

function Start-Backend {
    if (Test-Backend) {
        return $false
    }
    if ([string]::IsNullOrWhiteSpace($Token)) {
        throw "TOKEN_TOOL_HERMES_BRIDGE_TOKEN is required for Start."
    }
    if ($Token -match '[\r\n]') {
        throw "The bridge token cannot contain a newline."
    }

    Ensure-StateDirectory
    if (Test-Path -LiteralPath $PidPath) {
        $rawPid = (Get-Content -LiteralPath $PidPath -Raw).Trim()
        $ownedPid = 0
        if ([int]::TryParse($rawPid, [ref]$ownedPid)) {
            $existing = Get-Process -Id $ownedPid -ErrorAction SilentlyContinue
            if ($null -ne $existing) {
                throw "The recorded backend process is still running but unhealthy (pid $ownedPid)."
            }
        }
        Remove-Item -LiteralPath $PidPath -Force
    }

    $env:TOKEN_TOOL_HERMES_BRIDGE_TOKEN = $Token
    $env:TOKEN_TOOL_HERMES_BRIDGE_URL = $BridgeUrl
    $arguments = @(
        "-m", "uvicorn", "src.engine.main:app",
        "--host", $BackendBindHost,
        "--port", [string]$BackendPort
    )
    $process = Start-Process `
        -FilePath $BackendPython `
        -ArgumentList $arguments `
        -WorkingDirectory $RepoRoot `
        -RedirectStandardOutput $StdoutPath `
        -RedirectStandardError $StderrPath `
        -WindowStyle Hidden `
        -PassThru
    $ownedPid = $process.Id
    Set-Content -LiteralPath $PidPath -Value ([string]$ownedPid) -NoNewline

    $deadline = (Get-Date).AddSeconds(30)
    while ((Get-Date) -lt $deadline) {
        if (Test-Backend) {
            return $true
        }
        Start-Sleep -Milliseconds 250
    }
    if (Get-Process -Id $ownedPid -ErrorAction SilentlyContinue) {
        Stop-Process -Id $ownedPid -Force
    }
    Remove-Item -LiteralPath $PidPath -Force -ErrorAction SilentlyContinue
    throw "The local backend did not become healthy; see $StderrPath."
}

function Write-RemoteFile {
    param(
        [string]$Serial,
        [string]$RemotePath,
        [string]$Content
    )
    Ensure-StateDirectory
    $localPath = Join-Path $StateDir ("upload-" + [guid]::NewGuid().ToString("N"))
    try {
        [System.IO.File]::WriteAllText(
            $localPath,
            $Content,
            [System.Text.UTF8Encoding]::new($false)
        )
        Invoke-Adb $Serial @("shell", "mkdir", "-p", $RemoteHome) | Out-Null
        Invoke-Adb $Serial @("push", $localPath, $RemotePath) | Out-Null
    }
    finally {
        Remove-Item -LiteralPath $localPath -Force -ErrorAction SilentlyContinue
    }
}

function Sync-RemoteApplicationEnv {
    param(
        [string]$Serial,
        [string]$RemoteOwner
    )

    $temporaryPath = "$RemoteDotEnv.tmp"
    $syncCommand = "set -eu; umask 077; trap 'rm -f $temporaryPath' EXIT; if [ -f '$RemoteDotEnv' ]; then grep -v -E '^(TOKEN_TOOL_HERMES_BRIDGE_URL|TOKEN_TOOL_HERMES_BRIDGE_TOKEN)=' '$RemoteDotEnv' > '$temporaryPath' || true; else : > '$temporaryPath'; fi; cat '$RemoteEnv' >> '$temporaryPath'; mv '$temporaryPath' '$RemoteDotEnv'"
    Invoke-RemoteUser $Serial $syncCommand | Out-Null
    Invoke-Adb $Serial @("exec-out", "chown", $RemoteOwner, $RemoteDotEnv) | Out-Null
    Invoke-Adb $Serial @("shell", "chmod", "600", $RemoteDotEnv) | Out-Null
}

function Get-PluginDeploymentFiles {
    param(
        [string]$SourceDirectory,
        [switch]$RequireCompiledPlugin
    )

    $manifest = Join-Path $SourceDirectory "plugin.yaml"
    if (-not (Test-Path -LiteralPath $manifest -PathType Leaf)) {
        throw "Plugin manifest is missing: $SourceDirectory"
    }

    if (-not $RequireCompiledPlugin) {
        $implementation = Join-Path $SourceDirectory "__init__.py"
        if (-not (Test-Path -LiteralPath $implementation -PathType Leaf)) {
            throw "Plugin implementation is missing: $SourceDirectory"
        }
        # The plugin is a multi-module package; pushing only __init__.py would
        # leave its relative imports unresolvable on the box.
        return @(
            (Get-Item -LiteralPath $manifest)
            (Get-ChildItem -LiteralPath $SourceDirectory -Filter "*.py" -File | Sort-Object Name)
        )
    }

    $pythonSources = @(Get-ChildItem -LiteralPath $SourceDirectory -Filter "*.py" -File)
    if ($pythonSources.Count -gt 0) {
        throw "Enterprise plugin bundles must not contain Python source files."
    }
    $compiledImplementations = @(
        Get-ChildItem -LiteralPath $SourceDirectory -Filter "__init__*.so" -File
    )
    if ($compiledImplementations.Count -ne 1) {
        throw "Enterprise plugin bundles must contain exactly one compiled __init__*.so module."
    }
    return @((Get-Item -LiteralPath $manifest), $compiledImplementations[0])
}

function Get-RemoteFileSha256 {
    param(
        [string]$Serial,
        [string]$RemotePath
    )

    $checksumOutput = @(
        Invoke-Adb $Serial @("exec-out", "sha256sum", $RemotePath)
    ) -join "`n"
    if ($checksumOutput -notmatch "^(?<hash>[0-9A-Fa-f]{64})\s+") {
        throw "Could not verify SHA-256 for remote plugin file: $RemotePath"
    }
    return $Matches["hash"].ToLowerInvariant()
}

function Assert-RemotePluginParity {
    param(
        [string]$Serial,
        [string[]]$RemoteTargets,
        [System.IO.FileInfo[]]$DeploymentFiles
    )

    foreach ($deploymentFile in $DeploymentFiles) {
        $fileName = $deploymentFile.Name
        $localHash = (Get-FileHash -LiteralPath $deploymentFile.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        foreach ($remoteTarget in $RemoteTargets) {
            $remoteHash = Get-RemoteFileSha256 $Serial "$remoteTarget/$fileName"
            if ($remoteHash -ne $localHash) {
                throw "Plugin SHA-256 mismatch for $fileName at $remoteTarget."
            }
        }
    }
    Write-Output "Verified identical plugin files in both LongWork load directories."
}

function Configure-RemotePlugin {
    param(
        [string]$Serial,
        [switch]$SkipGatewayRestart
    )

    $deploymentFiles = @(Get-PluginDeploymentFiles $PluginSource -RequireCompiledPlugin:$RequireCompiledPlugin)
    $remotePluginTargets = @($RemotePlugin, $RemotePluginSource)
    foreach ($remoteTarget in $remotePluginTargets) {
        Invoke-Adb $Serial @("shell", "mkdir", "-p", $remoteTarget) | Out-Null
        foreach ($deploymentFile in $deploymentFiles) {
            Invoke-Adb $Serial @(
                "push",
                $deploymentFile.FullName,
                "$remoteTarget/$($deploymentFile.Name)"
            ) | Out-Null
        }
        if ($RequireCompiledPlugin) {
            Invoke-Adb $Serial @("shell", "rm", "-f", "$remoteTarget/__init__.py") | Out-Null
        }
    }
    $remoteOwner = "${DeviceUser}:${DeviceUser}"
    Invoke-Adb $Serial @("exec-out", "chown", "-R", $remoteOwner, $RemotePlugin, $RemotePluginSource) | Out-Null
    Assert-RemotePluginParity $Serial $remotePluginTargets $deploymentFiles

    $envContent = @(
        "TOKEN_TOOL_HERMES_BRIDGE_URL=$BridgeUrl",
        "TOKEN_TOOL_HERMES_BRIDGE_TOKEN=$Token",
        ""
    ) -join "`n"
    Write-RemoteFile $Serial $RemoteEnv $envContent
    Invoke-Adb $Serial @("exec-out", "chown", $remoteOwner, $RemoteEnv) | Out-Null
    # The exact permissions command is: chmod 600 $RemoteEnv
    Invoke-Adb $Serial @("shell", "chmod", "600", $RemoteEnv) | Out-Null
    Sync-RemoteApplicationEnv $Serial $remoteOwner

    $environmentPrefix = Get-RemoteEnvironmentPrefix
    $importCommand = $environmentPrefix + "set -a; . $RemoteEnv; systemctl --user import-environment TOKEN_TOOL_HERMES_BRIDGE_URL TOKEN_TOOL_HERMES_BRIDGE_TOKEN"
    Invoke-RemoteUser $Serial $importCommand | Out-Null
    $enableCommand = $environmentPrefix + "HERMES_HOME=$RemoteHome $ResolvedHermesExecutable plugins enable marklong-bridge"
    Invoke-RemoteUser $Serial $enableCommand | Out-Null
    Write-Output "Using LAN bridge $BridgeUrl."
    if (-not $SkipGatewayRestart) {
        $restartOutput = @(
            Invoke-RemoteUser $Serial (
                $environmentPrefix + "systemctl --user restart riscv-claw.service </dev/null"
            )
        )
        $restartStatusOutput = @(
            Invoke-RemoteUser $Serial (
                $environmentPrefix + "systemctl --user is-active riscv-claw.service </dev/null"
            )
        )
        $restartStatus = ($restartStatusOutput -join "`n").Trim()
        if ($restartStatus -eq "active") {
            Write-Output "Restarted riscv-claw.service; status: active."
        }
        else {
            $restartOutputText = ($restartOutput -join "`n").Trim()
            throw "riscv-claw.service restart failed. Status: '$restartStatus'. Restart output: '$restartOutputText'"
        }
    }
}

function Stop-OwnedBackend {
    if (-not (Test-Path -LiteralPath $PidPath)) {
        return
    }
    $rawPid = (Get-Content -LiteralPath $PidPath -Raw).Trim()
    $ownedPid = 0
    if (-not [int]::TryParse($rawPid, [ref]$ownedPid)) {
        Remove-Item -LiteralPath $PidPath -Force
        return
    }
    $process = Get-Process -Id $ownedPid -ErrorAction SilentlyContinue
    if ($null -ne $process) {
        $details = Get-CimInstance Win32_Process -Filter "ProcessId=$ownedPid"
        $commandLine = [string]$details.CommandLine
        $backendHostPattern = [regex]::Escape($BackendBindHost)
        $backendPortPattern = [regex]::Escape([string]$BackendPort)
        $expectedBackendPattern = "uvicorn.*src\.engine\.main:app.*--host\s+$backendHostPattern.*--port\s+$backendPortPattern"
        if ($commandLine -notmatch $expectedBackendPattern) {
            throw "Refusing to stop pid $ownedPid because it is not the recorded Marklong backend."
        }
        Stop-Process -Id $ownedPid -Force
    }
    Remove-Item -LiteralPath $PidPath -Force
}

function Start-Lab {
    $serial = Get-AuthorizedDevice
    $startedBackend = $false
    try {
        $startedBackend = Start-Backend
        Configure-RemotePlugin $serial -SkipGatewayRestart:$SkipGatewayRestart
    }
    catch {
        if ($startedBackend) {
            Stop-OwnedBackend
        }
        throw
    }
    Write-Output "Marklong lab bridge started for ADB device $serial."
}

function Get-LabStatus {
    $serial = Get-AuthorizedDevice
    $backendReady = Test-Backend
    $pluginList = Invoke-RemoteUser $serial ((Get-RemoteEnvironmentPrefix) + "HERMES_HOME=$RemoteHome $ResolvedHermesExecutable plugins list")
    $bridgeReady = $false
    if (-not [string]::IsNullOrWhiteSpace($Token) -and $backendReady) {
        try {
            $headers = @{ Authorization = "Bearer $Token" }
            $bridgeStatus = Invoke-RestMethod `
                -Uri "$BackendUrl/api/hermes-bridge/status" `
                -Headers $headers `
                -Method Get `
                -TimeoutSec 2
            $bridgeReady = [bool]$bridgeStatus.ready
        }
        catch {
            $bridgeReady = $false
        }
    }
    [pscustomobject]@{
        device = $serial
        transport = $Transport
        bridge_url = $BridgeUrl
        backend_ready = $backendReady
        bridge_ready = $bridgeReady
        plugin_enabled = (@($pluginList) -match "marklong-bridge").Count -gt 0
    } | ConvertTo-Json -Compress
}

function Stop-Lab {
    Stop-OwnedBackend
    Write-Output "Stopped the owned Marklong backend, if one was running."
}

switch ($Action) {
    "Start" { Start-Lab }
    "Status" { Get-LabStatus }
    "Stop" { Stop-Lab }
}
