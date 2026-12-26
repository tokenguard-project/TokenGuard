<#
.SYNOPSIS
  Deploy the enterprise Trace receiver to a cloud host over SSH.

.DESCRIPTION
  Re-runnable: an existing service user, existing directories and an existing
  archive are left alone, while code, dependencies and units are refreshed.
  Never touches the archived trace data or the device registry contents.

  Requires public key authentication to the target; the script refuses to run
  rather than prompting, because a password prompt in an automated deploy has
  nobody to answer it.

  The nginx server block that terminates TLS is NOT managed here. It fronts
  live third-party traffic on the same host, so it stays a deliberate manual
  step; the script only checks that it is present.

  The target may not have fast access to the default package index; pass
  -PipIndexUrl to point pip at a closer mirror.

.EXAMPLE
  deploy-trace-receiver.ps1
  deploy-trace-receiver.ps1 -TargetHost 10.0.0.5 -SkipDependencies
  deploy-trace-receiver.ps1 -PipIndexUrl https://mirrors.aliyun.com/pypi/simple/
#>
[CmdletBinding()]
param(
    [string] $TargetHost = "124.70.181.98",
    [string] $TargetUser = "root",
    [string] $RemoteRoot = "/opt/tokenreduce-trace",
    [string] $DataRoot = "/srv/tokenreduce-traces",
    [string] $RegistryDir = "/etc/tokenreduce-traces",
    [string] $LogDir = "/var/log/tokenreduce-trace",
    [string] $RemotePython = "/opt/miniconda3/bin/python3.13",
    [string] $ServiceUser = "tokenreduce",
    [string] $PipIndexUrl = "",
    [switch] $SkipDependencies,
    [switch] $StopConflictingListener
)

$ErrorActionPreference = 'Stop'

$ServiceName = "tokenreduce-trace-receiver.service"
$ReceiverPort = 9443
$Target = "$TargetUser@$TargetHost"

# Every module the receiver imports. enterprise_trace.py is pulled in
# indirectly by the receiver, so it is the easiest one to forget.
$CodeFiles = @(
    "src/__init__.py",
    "src/engine/__init__.py",
    "src/engine/platform/__init__.py",
    "src/engine/platform/enterprise_trace.py",
    "src/engine/platform/enterprise_credentials.py",
    "src/engine/platform/enterprise_receiver.py",
    "src/engine/platform/enterprise_receiver_api.py",
    "src/engine/platform/enterprise_retention.py",
    "src/app/cloud/trace_receiver_app.py"
)

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..")).Path

# Windows PowerShell 5.1 turns every stderr line from a native command into an
# ErrorRecord, which $ErrorActionPreference='Stop' then escalates to a
# terminating error even when the command succeeded. ssh, scp, pip and tar all
# write progress to stderr routinely, so native calls run with the preference
# relaxed and are judged by their exit code instead.
function Invoke-Native([scriptblock] $Action) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $Action
    }
    finally {
        $ErrorActionPreference = $previous
    }
}

function Invoke-Remote([string] $Command) {
    $output = Invoke-Native { & ssh -o BatchMode=yes -o ConnectTimeout=15 $Target $Command 2>$null }
    if ($LASTEXITCODE -ne 0) {
        throw "Remote command failed with exit code ${LASTEXITCODE}: $Command"
    }
    return $output
}

function Test-RemoteCondition([string] $Command) {
    Invoke-Native { & ssh -o BatchMode=yes -o ConnectTimeout=15 $Target $Command 2>$null } | Out-Null
    $exitCode = $LASTEXITCODE
    return $exitCode -eq 0
}

function Copy-ToRemote([string] $LocalPath, [string] $RemotePath) {
    Invoke-Native { & scp -o BatchMode=yes $LocalPath "${Target}:$RemotePath" 2>$null } | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to copy $LocalPath to ${Target}:$RemotePath (exit code $LASTEXITCODE)."
    }
}

# Step 1: verify SSH public key authentication works.
Write-Host "Checking SSH key authentication to $Target ..."
$null = Invoke-Native { & ssh -o BatchMode=yes -o ConnectTimeout=15 $Target "true" 2>$null }
if ($LASTEXITCODE -ne 0) {
    throw "Cannot reach $Target over SSH with key authentication. Install your public key first (BatchMode refuses password prompts)."
}

# Step 2: hard gate on the remote interpreter version.
Write-Host "Checking the remote interpreter version ..."
$interpreterOk = Test-RemoteCondition "$RemotePython -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'"
if (-not $interpreterOk) {
    throw "$RemotePython on $TargetHost is missing or older than Python 3.11; the receiver cannot run there."
}

# Step 3: create the service user and directories; existing ones are left
# alone. Never delete anything under $DataRoot, which holds archived traces.
Write-Host "Creating the service user and data directories ..."
$setupCommand = "id $ServiceUser >/dev/null 2>&1 || useradd --system --no-create-home --shell /usr/sbin/nologin $ServiceUser; mkdir -p $RemoteRoot $RemoteRoot/deps $DataRoot $RegistryDir $LogDir; chown -R ${ServiceUser}:${ServiceUser} $DataRoot $LogDir $RegistryDir; chmod 750 $DataRoot; chmod 700 $RegistryDir; chmod 755 $LogDir"
Invoke-Remote $setupCommand | Out-Null

# Step 4: transfer the code in one tarball instead of nine scp round trips.
Write-Host "Transferring the receiver code ..."
$tempArchive = Join-Path $env:TEMP "tokenreduce-trace-code.tar.gz"
try {
    Invoke-Native { & tar -czf $tempArchive -C $RepoRoot $CodeFiles } | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create the local code archive (exit code $LASTEXITCODE)."
    }
    Copy-ToRemote $tempArchive "/tmp/tokenreduce-trace-code.tar.gz"
    # Only $RemoteRoot/src (the old code) is removed; $RemoteRoot/deps survives.
    $extractCommand = "rm -rf $RemoteRoot/src && mkdir -p $RemoteRoot && tar -xzf /tmp/tokenreduce-trace-code.tar.gz -C $RemoteRoot && rm -f /tmp/tokenreduce-trace-code.tar.gz"
    Invoke-Remote $extractCommand | Out-Null
}
finally {
    Remove-Item -LiteralPath $tempArchive -Force -ErrorAction SilentlyContinue
}

# Step 5: install dependencies, unless skipped.
if ($SkipDependencies) {
    Write-Host "Skipping dependency installation (-SkipDependencies)."
}
else {
    Write-Host "Installing dependencies into $RemoteRoot/deps ..."
    $indexArgument = if ($PipIndexUrl) { " --index-url $PipIndexUrl" } else { "" }
    Invoke-Remote "$RemotePython -m pip install --quiet --timeout 60 --retries 5$indexArgument --target $RemoteRoot/deps fastapi uvicorn" | Out-Null
}

# Step 6: handle a listener already holding the port. If it belongs to this
# unit, step 8's restart takes it over; a foreign process needs explicit consent
# before we stop it, so that a manual nohup'ed listener is never killed silently.
Write-Host "Checking for a conflicting listener on port $ReceiverPort ..."
$portBusy = Test-RemoteCondition "ss -tln | grep -q ':$ReceiverPort '"
if ($portBusy) {
    $serviceOwned = Test-RemoteCondition "systemctl is-active --quiet $ServiceName"
    if (-not $serviceOwned) {
        if (-not $StopConflictingListener) {
            throw "Port $ReceiverPort on $TargetHost is held by a process outside $ServiceName. Re-run with -StopConflictingListener to stop it first."
        }
        Write-Host "Stopping the process holding port $ReceiverPort ..."
        Invoke-Remote "fuser -k $ReceiverPort/tcp || true" | Out-Null
    }
}

# Step 7: install the systemd unit and the logrotate config.
Write-Host "Installing the systemd unit and logrotate config ..."
Copy-ToRemote "$RepoRoot/src/app/deploy/tokenreduce-trace-receiver.service" "/etc/systemd/system/$ServiceName"
Copy-ToRemote "$RepoRoot/src/app/deploy/tokenreduce-trace.logrotate" "/etc/logrotate.d/tokenreduce-trace"
Invoke-Remote "chmod 644 /etc/systemd/system/$ServiceName /etc/logrotate.d/tokenreduce-trace" | Out-Null

# Step 8: start the service and verify it actually came up.
Write-Host "Starting the service ..."
Invoke-Remote "systemctl daemon-reload" | Out-Null
Invoke-Remote "systemctl enable $ServiceName" | Out-Null
Invoke-Remote "systemctl restart $ServiceName" | Out-Null
$activeState = (Invoke-Remote "systemctl is-active $ServiceName || true" | Out-String).Trim()
if ($activeState -ne "active") {
    $statusOutput = (Invoke-Remote "systemctl status $ServiceName --no-pager --lines=20" | Out-String).Trim()
    throw "Service $ServiceName is not active (state: '$activeState'). Status output: $statusOutput"
}

# Step 9: warn, but do not fail, if the nginx server block is missing.
$nginxBlockPresent = Test-RemoteCondition "test -f /etc/nginx/conf.d/tokenreduce-trace.conf"
if (-not $nginxBlockPresent) {
    Write-Warning "No /etc/nginx/conf.d/tokenreduce-trace.conf on $TargetHost; the receiver is reachable on loopback only until that server block is installed by hand."
}

# Step 10: print the self-check hint.
Write-Host "Deployed. Receiver is listening on 127.0.0.1:$ReceiverPort as $ServiceName."
Write-Host "Self-check: curl -s -o /dev/null -w '%{http_code}' -X POST http://127.0.0.1:$ReceiverPort/v1/trace-batches   # expect 415"
