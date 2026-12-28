# TokenGuard Windows end-to-end smoke test.
#
# Exercises install -> start -> doctor -> status -> named-pipe probe -> stop ->
# uninstall against isolated temporary host configs under $env:TEMP.  It never
# reads or writes the real ~/.claude, ~/.codex, ~/.dsh or ~/.tokenguard.
# Compatible with both Windows PowerShell 5.1 and PowerShell 7.

$ErrorActionPreference = 'Stop'

function Write-Ok {
    param([string]$Message)
    Write-Host "[OK] $Message"
}

function Write-Fail {
    param([string]$Message)
    Write-Host "[FAIL] $Message"
}

function Assert-True {
    param([bool]$Condition, [string]$Message)
    if (-not $Condition) {
        throw $Message
    }
}

function Write-Utf8NoBom {
    param([string]$Path, [string]$Content)
    $parent = Split-Path -Path $Path -Parent
    if (-not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    $encoding = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($Path, $Content, $encoding)
}

function Test-BackupExists {
    param([string]$TargetPath)
    $dir = Split-Path -Path $TargetPath -Parent
    $leaf = Split-Path -Path $TargetPath -Leaf
    $pattern = $leaf + ".tokenguard.bak.*"
    $hits = @(Get-ChildItem -Path $dir -Filter $pattern -File -ErrorAction SilentlyContinue)
    return ($hits.Count -gt 0)
}

function Invoke-Python {
    param([string[]]$Arguments)
    $outFile = Join-Path $tmpRoot "python_stdout.txt"
    $errFile = Join-Path $tmpRoot "python_stderr.txt"
    if (Test-Path -LiteralPath $outFile) {
        Remove-Item -LiteralPath $outFile -Force
    }
    if (Test-Path -LiteralPath $errFile) {
        Remove-Item -LiteralPath $errFile -Force
    }
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $pythonExe @Arguments 1> $outFile 2> $errFile
        $exit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevPref
    }
    $stdout = ""
    if (Test-Path -LiteralPath $outFile) {
        $stdout = [System.IO.File]::ReadAllText($outFile)
    }
    $stderr = ""
    if (Test-Path -LiteralPath $errFile) {
        $stderr = [System.IO.File]::ReadAllText($errFile)
    }
    return @{ ExitCode = $exit; StdOut = $stdout; StdErr = $stderr }
}

function Convert-JsonOrFail {
    param([hashtable]$Result, [string]$Step)
    $errText = ([string]$Result.StdErr).Trim()
    Assert-True ($Result.ExitCode -eq 0) ("$Step exited with code " + $Result.ExitCode + ": " + $errText)
    Assert-True (-not [string]::IsNullOrWhiteSpace($Result.StdOut)) ("$Step produced no JSON output (python=$pythonExe, stderr=$errText)")
    try {
        $obj = $Result.StdOut | ConvertFrom-Json
    } catch {
        throw "$Step returned invalid JSON: $($Result.StdOut)"
    }
    Assert-True ($null -ne $obj) "$Step returned no JSON object"
    return $obj
}

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path

# Resolve Python 3.11+ interpreter before any environment override (prefer active PATH python).
function Test-Python311 {
    param([string]$ExePath)
    if ([string]::IsNullOrWhiteSpace($ExePath)) { return $null }
    try {
        $prevPref = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        $LASTEXITCODE = 0
        $out = & $ExePath -c "import sys; assert sys.version_info >= (3, 11); print(sys.executable)" 2>$null
        $ErrorActionPreference = $prevPref
        if ($LASTEXITCODE -eq 0 -and $null -ne $out) {
            $first = @($out) | Select-Object -First 1
            if ($null -ne $first -and ([string]$first).Trim().Length -gt 0) {
                return ([string]$first).Trim()
            }
        }
    } catch {
        return $null
    }
    return $null
}

$pythonExe = $null
if (-not [string]::IsNullOrWhiteSpace($env:TOKENGUARD_PYTHON)) {
    $pythonExe = Test-Python311 $env:TOKENGUARD_PYTHON
}
if ($null -eq $pythonExe) {
    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($null -ne $pythonCmd) {
        $pythonExe = Test-Python311 $pythonCmd.Source
    }
}
if ($null -eq $pythonExe) {
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($null -ne $pyLauncher) {
        foreach ($ver in @("-3.13", "-3.12", "-3.11")) {
            try {
                $prevPref = $ErrorActionPreference
                $ErrorActionPreference = 'Continue'
                $LASTEXITCODE = 0
                $candidate = & py $ver -c "import sys; print(sys.executable)" 2>$null
                $ErrorActionPreference = $prevPref
                if ($LASTEXITCODE -eq 0 -and $null -ne $candidate) {
                    $first = @($candidate) | Select-Object -First 1
                    if ($null -ne $first -and ([string]$first).Trim().Length -gt 0) {
                        $pythonExe = ([string]$first).Trim()
                        break
                    }
                }
            } catch {
                $pythonExe = $null
            }
        }
    }
}
if ($null -eq $pythonExe) {
    Write-Fail "could not locate a Python interpreter"
    exit 1
}

$tmpRoot = Join-Path $env:TEMP ("tg_win_e2e_smoke_" + $PID)
$stateDir = Join-Path $tmpRoot "state"
$claudeDir = Join-Path $tmpRoot "claude"
$codexHome = Join-Path $tmpRoot "codex"
$dshHome = Join-Path $tmpRoot "dsh"
$claudeSettings = Join-Path $claudeDir "settings.json"
$codexHooks = Join-Path $codexHome "hooks.json"
$codexConfig = Join-Path $codexHome "config.toml"
$dshPatch = Join-Path $dshHome "cordis.patch.yml"

$envNames = @(
    'TOKENGUARD_CONFIG_PATH',
    'CLAUDE_CONFIG_DIR',
    'CODEX_HOME',
    'DSH_HOME'
)
$savedEnv = @{}
foreach ($name in $envNames) {
    $savedEnv[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
}

$daemonPid = $null
$exitCode = 0
$pushed = $false

try {
    Push-Location -Path $repoRoot
    $pushed = $true

    if (Test-Path -LiteralPath $tmpRoot) {
        Remove-Item -LiteralPath $tmpRoot -Recurse -Force
    }
    foreach ($dir in @($tmpRoot, $stateDir, $claudeDir, $codexHome, $dshHome)) {
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
    }
    $env:TOKENGUARD_CONFIG_PATH = Join-Path $stateDir "plugin_config.json"
    $env:CLAUDE_CONFIG_DIR = $claudeDir
    $env:CODEX_HOME = $codexHome
    $env:DSH_HOME = $dshHome

    # Pre-seed user configs so backup and lossless restore are exercised.
    Write-Utf8NoBom $claudeSettings '{"hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "echo user-claude-hook"}]}]}}'
    Write-Utf8NoBom $codexHooks '{"hooks": {"PreToolUse": [{"matcher": "shell", "hooks": [{"type": "command", "command": "echo user-codex-hook"}]}]}}'
    Write-Utf8NoBom $codexConfig ("[user_marker]`nkeep = true`n")
    Write-Utf8NoBom $dshPatch ("- insert:`n    - id: user-demo-plugin`n      name: 'demo/plugin.ts'`n")

    # 1. install
    $res = Invoke-Python -Arguments @(
        "-m", "src.harness.user_plugin.cli",
        "install",
        "--state-dir", $stateDir,
        "--hosts", "claude,codex,dsh",
        "--local-only",
        "--claude-settings", $claudeSettings,
        "--codex-home", $codexHome,
        "--dsh-home", $dshHome,
        "--python-exe", $pythonExe,
        "--json"
    )
    $obj = Convert-JsonOrFail -Result $res -Step "install"
    Assert-True ([bool]$obj.ok) "install reported ok=false: $($res.StdOut)"
    foreach ($hostName in @("claude", "codex", "dsh")) {
        $hostReport = $obj.install.$hostName
        Assert-True ($null -ne $hostReport -and [bool]$hostReport.installed) "install did not install host $hostName"
    }
    Write-Ok "install"

    # 1b. backups
    foreach ($target in @($claudeSettings, $codexHooks, $codexConfig, $dshPatch)) {
        Assert-True (Test-BackupExists -TargetPath $target) "missing backup for $target"
    }
    Write-Ok "backups created"

    # 2. start
    $res = Invoke-Python -Arguments @(
        "-m", "src.harness.user_plugin.cli",
        "start",
        "--state-dir", $stateDir,
        "--json"
    )
    $obj = Convert-JsonOrFail -Result $res -Step "start"
    Assert-True ([bool]$obj.ok) "start reported ok=false: $($res.StdOut)"
    Assert-True ($null -ne $obj.pid) "start returned no daemon pid"
    $daemonPid = [int]$obj.pid
    Write-Ok "start (pid $daemonPid)"

    # 3. doctor
    $res = Invoke-Python -Arguments @(
        "-m", "src.harness.user_plugin.cli",
        "doctor",
        "--state-dir", $stateDir,
        "--claude-settings", $claudeSettings,
        "--codex-home", $codexHome,
        "--dsh-home", $dshHome,
        "--json"
    )
    $obj = Convert-JsonOrFail -Result $res -Step "doctor"
    Assert-True ([bool]$obj.ok) "doctor reported ok=false: $($res.StdOut)"
    Assert-True ([bool]$obj.daemon.running) "doctor: daemon not running"
    Assert-True ([bool]$obj.hosts.all_installed) "doctor: hosts not all installed"
    Assert-True ([bool]$obj.probes.all_ok) "doctor: probes not all ok"
    Write-Ok "doctor"

    # 4. status
    $res = Invoke-Python -Arguments @(
        "-m", "src.harness.user_plugin.cli",
        "status",
        "--state-dir", $stateDir,
        "--json"
    )
    $obj = Convert-JsonOrFail -Result $res -Step "status"
    Assert-True ([bool]$obj.ok) "status reported ok=false"
    Assert-True ([bool]$obj.daemon.running) "status: daemon not running"
    Write-Ok "status"

    # 5. named-pipe probe
    $snippet = 'import json,sys; from src.harness.user_plugin.config import load_config, effective_pipe_address; from src.harness.user_plugin.win_compat import probe_windows_named_pipe; cfg=load_config(sys.argv[1]); print(json.dumps(probe_windows_named_pipe(effective_pipe_address(cfg), timeout_s=2.0)))'
    $res = Invoke-Python -Arguments @("-c", $snippet, $stateDir)
    $obj = Convert-JsonOrFail -Result $res -Step "pipe probe"
    Assert-True ([bool]$obj.reachable) "pipe probe: pipe not reachable: $($res.StdOut)"
    Assert-True ($null -eq $obj.error) "pipe probe: error=$($obj.error)"
    Write-Ok "named-pipe probe"

    # 6. stop
    $res = Invoke-Python -Arguments @(
        "-m", "src.harness.user_plugin.cli",
        "stop",
        "--state-dir", $stateDir,
        "--json"
    )
    $obj = Convert-JsonOrFail -Result $res -Step "stop"
    Assert-True ([bool]$obj.ok) "stop reported ok=false"
    $deadline = (Get-Date).AddSeconds(5)
    while ((Get-Date) -lt $deadline) {
        $still = Get-Process -Id $daemonPid -ErrorAction SilentlyContinue
        if ($null -eq $still) {
            break
        }
        Start-Sleep -Milliseconds 200
    }
    Assert-True ($null -eq (Get-Process -Id $daemonPid -ErrorAction SilentlyContinue)) "daemon process $daemonPid is still running after stop"
    Write-Ok "stop"

    # 7. uninstall
    $res = Invoke-Python -Arguments @(
        "-m", "src.harness.user_plugin.cli",
        "uninstall",
        "--state-dir", $stateDir,
        "--hosts", "claude,codex,dsh",
        "--claude-settings", $claudeSettings,
        "--codex-home", $codexHome,
        "--dsh-home", $dshHome,
        "--json"
    )
    $obj = Convert-JsonOrFail -Result $res -Step "uninstall"
    Assert-True ([bool]$obj.ok) "uninstall reported ok=false"

    $claudeText = [System.IO.File]::ReadAllText($claudeSettings)
    Assert-True ($claudeText.Contains("user-claude-hook")) "claude settings lost the user hook"
    Assert-True (-not $claudeText.Contains("hook_client.py")) "claude settings still contains hook_client.py"

    $codexHooksText = [System.IO.File]::ReadAllText($codexHooks)
    Assert-True ($codexHooksText.Contains("user-codex-hook")) "codex hooks lost the user hook"
    Assert-True (-not $codexHooksText.Contains("hook_client.py")) "codex hooks still contains hook_client.py"

    $codexConfigText = [System.IO.File]::ReadAllText($codexConfig)
    Assert-True ($codexConfigText.Contains("user_marker")) "codex config lost user_marker"

    $dshText = [System.IO.File]::ReadAllText($dshPatch)
    Assert-True ($dshText.Contains("user-demo-plugin")) "dsh patch lost the user plugin"
    Assert-True (-not $dshText.Contains("dsh_plugin/index.ts")) "dsh patch still references dsh_plugin/index.ts"

    foreach ($target in @($claudeSettings, $codexHooks, $codexConfig, $dshPatch)) {
        Assert-True (Test-BackupExists -TargetPath $target) "backup disappeared before cleanup for $target"
    }
    Write-Ok "uninstall and lossless restore"

    Write-Ok "all Windows E2E smoke checks passed"
}
catch {
    Write-Fail $_.Exception.Message
    $exitCode = 1
}
finally {
    if ($null -ne $daemonPid) {
        try {
            $alive = Get-Process -Id $daemonPid -ErrorAction SilentlyContinue
            if ($null -ne $alive) {
                & $pythonExe -m src.harness.user_plugin.cli stop --state-dir $stateDir --json *> $null
                $deadline = (Get-Date).AddSeconds(3)
                while ((Get-Date) -lt $deadline) {
                    $alive = Get-Process -Id $daemonPid -ErrorAction SilentlyContinue
                    if ($null -eq $alive) {
                        break
                    }
                    Start-Sleep -Milliseconds 150
                }
                $alive = Get-Process -Id $daemonPid -ErrorAction SilentlyContinue
                if ($null -ne $alive) {
                    Stop-Process -Id $daemonPid -Force -ErrorAction SilentlyContinue
                }
            }
        } catch {
            # Cleanup must never mask an earlier failure.
        }
    }
    foreach ($name in $envNames) {
        [Environment]::SetEnvironmentVariable($name, $savedEnv[$name], 'Process')
    }
    try {
        if (Test-Path -LiteralPath $tmpRoot) {
            Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
        }
        if (Test-Path -LiteralPath $tmpRoot) {
            if ($exitCode -eq 0) {
                Write-Fail "temporary directory was not removed: $tmpRoot"
            }
            $exitCode = 1
        } else {
            Write-Ok "cleanup restored environment and removed $tmpRoot"
        }
    } catch {
        if ($exitCode -eq 0) {
            Write-Fail "cleanup failed: $($_.Exception.Message)"
        }
        $exitCode = 1
    }
    if ($pushed) {
        Pop-Location
    }
}
exit $exitCode
