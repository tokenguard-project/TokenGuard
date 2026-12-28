<#
.SYNOPSIS
TokenGuard one-command local installer / uninstaller for Windows PowerShell.

.DESCRIPTION
Installs TokenGuard silently for Claude Code, Codex (CLI / Desktop / IDE),
DSH, Antigravity, and Cursor, starts the background daemon, and runs `tokenguard doctor`.

Supports both GNU-style flags (`--hosts`, `--no-trust-codex-hooks`, `--python`,
`--state-dir`, `--uninstall`, `--dry-run`, `--help`) and PowerShell-style flags
(`-Hosts`, `-NoTrustCodexHooks`, `-Python`, `-StateDir`, `-Uninstall`, `-DryRun`,
`-Help`).
#>

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$HostsArg = ""
$AllHosts = @("claude", "codex", "dsh", "antigravity", "cursor")
$LocalOnly = $false
$ApiKeyEnv = ""
$SemanticMode = ""
$TrustCodexHooks = $true
$PythonArg = ""
$StateDir = ""
$Uninstall = $false
$DryRun = $false

function Show-Usage {
    @"
Usage: .\install.ps1 [OPTIONS]

TokenGuard supports Claude Code, Codex CLI / Codex Desktop, DSH, Antigravity, and Cursor.
Auto mode uses host-native semantic models when available. No DeepSeek key is required.

Options:
  --hosts <list>          claude,codex,dsh,antigravity,cursor, or "auto" / "all".
                          Default: auto-detect, falling back to all five for install.
  --local-only            Disable semantic model calls.
  --semantic-mode <mode>  Select auto, full, or local_only.
  --api-key-env <name>    Environment variable name for an optional API key.
  --trust-codex-hooks     Trust TokenGuard Codex hooks automatically (default).
  --no-trust-codex-hooks  Skip writing Codex hook trust entries.
  --python <exe>          Python 3.11+ executable to use.
  --state-dir <dir>       Custom TokenGuard state directory (default: ~/.tokenguard).
  --uninstall             Stop background daemon and cleanly remove host hooks.
  --dry-run               Print commands that would run without executing them.
  -h, --help              Show this help message and exit.

Examples:
  .\install.ps1
  .\install.ps1 --hosts claude,codex --state-dir "$env:USERPROFILE\.tokenguard"
  .\install.ps1 --dry-run
  .\install.ps1 --uninstall
"@
}

function Write-Info([string]$Message) {
    Write-Host "[tokenguard] $Message"
}

function Write-Warn([string]$Message) {
    Write-Warning "[tokenguard] $Message"
}

function Format-CommandLine([string]$Exe, [string[]]$CmdArgs) {
    $parts = New-Object System.Collections.Generic.List[string]
    foreach ($token in @($Exe) + $CmdArgs) {
        if ($token -match '[\s"`]') {
            $escaped = $token.Replace('"', '\"')
            $parts.Add("`"$escaped`"")
        } else {
            $parts.Add($token)
        }
    }
    return ($parts -join " ")
}

function Invoke-Step([string]$Exe, [string[]]$CmdArgs, [switch]$IgnoreExitCode) {
    if ($DryRun) {
        Write-Host ("[dry-run] " + (Format-CommandLine $Exe $CmdArgs))
        return 0
    }
    & $Exe @CmdArgs
    $code = $LASTEXITCODE
    if (-not $IgnoreExitCode -and $code -ne 0) {
        throw "Command failed with exit code ${code}: $(Format-CommandLine $Exe $CmdArgs)"
    }
    return $code
}

function Flatten-ArgValue($Val) {
    if ($Val -is [System.Array]) {
        return (($Val | ForEach-Object { [string]$_ }) -join ",")
    }
    return [string]$Val
}

# Parse both GNU-style (--flag) and PowerShell-style (-Flag) arguments.
$i = 0
while ($i -lt $args.Count) {
    $raw = Flatten-ArgValue $args[$i]
    $name = $raw
    $inlineVal = $null
    if ($raw -like "--*=*" -or $raw -like "-*=*") {
        $eqIdx = $raw.IndexOf("=")
        $name = $raw.Substring(0, $eqIdx)
        $inlineVal = $raw.Substring($eqIdx + 1)
    }

    switch -Regex ($name.ToLowerInvariant()) {
        '^(--hosts|-hosts)$' {
            if ($null -ne $inlineVal) {
                $HostsArg = $inlineVal
                $i += 1
            } elseif (($i + 1) -lt $args.Count) {
                $HostsArg = Flatten-ArgValue $args[$i + 1]
                $i += 2
            } else {
                $HostsArg = ""
            }
            if ([string]::IsNullOrWhiteSpace($HostsArg)) {
                Write-Error "--hosts requires a value (e.g. antigravity,cursor)" -ErrorAction Continue
                exit 2
            }
        }
        '^(--local-only|-localonly)$' {
            $LocalOnly = $true
            $i += 1
        }
        '^(--api-key-env|-apikeyenv|--semantic-mode|-semanticmode)$' {
            $i += 1
            $value = $inlineVal
            if ($null -eq $value -and $i -lt $args.Count) {
                $value = [string]$args[$i]
                $i += 1
            }
            if ([string]::IsNullOrWhiteSpace($value) -or $value.StartsWith("-")) {
                Write-Error "$name requires a value" -ErrorAction Continue
                exit 2
            }
            if ($name -in @("--api-key-env", "-ApiKeyEnv")) {
                $ApiKeyEnv = $value
            } else {
                $SemanticMode = $value
            }
        }
        '^(--trust-codex-hooks|-trustcodexhooks)$' {
            $TrustCodexHooks = $true
            $i += 1
        }
        '^(--no-trust-codex-hooks|-notrustcodexhooks)$' {
            $TrustCodexHooks = $false
            $i += 1
        }
        '^(--python|-python)$' {
            if ($null -ne $inlineVal) {
                $PythonArg = $inlineVal
                $i += 1
            } elseif (($i + 1) -lt $args.Count) {
                $PythonArg = [string]$args[$i + 1]
                $i += 2
            } else {
                Write-Error "--python requires a path or executable name" -ErrorAction Continue
                exit 2
            }
        }
        '^(--state-dir|-statedir)$' {
            if ($null -ne $inlineVal) {
                $StateDir = $inlineVal
                $i += 1
            } elseif (($i + 1) -lt $args.Count) {
                $StateDir = [string]$args[$i + 1]
                $i += 2
            } else {
                Write-Error "--state-dir requires a directory path" -ErrorAction Continue
                exit 2
            }
        }
        '^(--uninstall|-uninstall)$' {
            $Uninstall = $true
            $i += 1
        }
        '^(--dry-run|-dryrun)$' {
            $DryRun = $true
            $i += 1
        }
        '^(-h|--help|-help|/\?)$' {
            Show-Usage
            exit 0
        }
        default {
            Write-Error "Unknown option: $raw" -ErrorAction Continue
            Show-Usage
            exit 2
        }
    }
}

function Detect-Hosts {
    $found = New-Object System.Collections.Generic.List[string]
    $homeDir = $env:USERPROFILE
    if (-not $homeDir) { $homeDir = $HOME }

    if ((Get-Command claude -ErrorAction SilentlyContinue) -or (Test-Path (Join-Path $homeDir ".claude"))) {
        $found.Add("claude")
    }
    $codexDir = if ($env:CODEX_HOME) { $env:CODEX_HOME } else { Join-Path $homeDir ".codex" }
    if ((Get-Command codex -ErrorAction SilentlyContinue) -or (Test-Path $codexDir)) {
        $found.Add("codex")
    }
    $dshDir = if ($env:DSH_HOME) { $env:DSH_HOME } else { Join-Path $homeDir ".dsh" }
    if ((Get-Command dsh -ErrorAction SilentlyContinue) -or (Test-Path $dshDir)) {
        $found.Add("dsh")
    }

    if ($Uninstall -and -not $HostsArg) {
        $found.Clear()
        $found.AddRange([string[]]@("claude", "codex", "dsh"))
    }
    $geminiDir = Join-Path $homeDir ".gemini"
    if ((Get-Command agy -CommandType Application -ErrorAction SilentlyContinue) -or
        (Test-Path -LiteralPath (Join-Path $geminiDir "antigravity-cli") -PathType Container) -or
        (Test-Path -LiteralPath (Join-Path $geminiDir "antigravity") -PathType Container) -or
        (Test-Path -LiteralPath (Join-Path $geminiDir "antigravity-ide") -PathType Container) -or
        (Test-Path -LiteralPath (Join-Path $geminiDir "config") -PathType Container)) {
        $found.Add("antigravity")
    }
    if ((Test-Path -LiteralPath (Join-Path $homeDir ".cursor") -PathType Container) -or
        (Get-Command cursor,agent,cursor-agent -CommandType Application -ErrorAction SilentlyContinue)) {
        $found.Add("cursor")
    }
    if ($found.Count -eq 0) {
        return $AllHosts
    }
    return $found.ToArray()
}

function Normalize-Hosts([string]$Raw) {
    if ($Raw.Trim() -eq "all") {
        return $AllHosts
    }
    if ($Raw.Trim() -eq "auto") {
        return Detect-Hosts
    }
    $out = New-Object System.Collections.Generic.List[string]
    foreach ($part in ($Raw -split '[,\s]+')) {
        $clean = $part.Trim().ToLowerInvariant()
        if (-not $clean) { continue }
        if ($AllHosts -notcontains $clean) {
            Write-Error "Unsupported host '$clean'. Valid hosts: $($AllHosts -join ',') (or auto, all)." -ErrorAction Continue
            exit 2
        }
        if (-not $out.Contains($clean)) {
            $out.Add($clean)
        }
    }
    if ($out.Count -eq 0) {
        Write-Error "--hosts must specify at least one host ($($AllHosts -join ','))." -ErrorAction Continue
        exit 2
    }
    return $out.ToArray()
}

if ($HostsArg) {
    $HostList = Normalize-Hosts $HostsArg
} else {
    $HostList = Detect-Hosts
}
$HostsCsv = $HostList -join ","

function Test-Python311([string]$Exe) {
    try {
        & $Exe -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" *> $null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

function Resolve-Python {
    if ($PythonArg) {
        $cmd = Get-Command $PythonArg -ErrorAction SilentlyContinue
        $resolved = if ($cmd) { $cmd.Source } elseif (Test-Path $PythonArg) { (Resolve-Path $PythonArg).Path } else { $null }
        if (-not $resolved) {
            if ($DryRun) {
                Write-Warn "Python executable '$PythonArg' not found; continuing in --dry-run mode."
                return $PythonArg
            }
            throw "Python executable not found: $PythonArg"
        }
        if (-not (Test-Python311 $resolved)) {
            if ($DryRun) {
                Write-Warn "'$resolved' is older than Python 3.11; real install requires Python 3.11+."
            } else {
                throw "TokenGuard requires Python 3.11+, but '$resolved' is older."
            }
        }
        return $resolved
    }

    foreach ($cand in @("python3", "python")) {
        $cmd = Get-Command $cand -ErrorAction SilentlyContinue
        if ($cmd -and (Test-Python311 $cmd.Source)) {
            return $cmd.Source
        }
    }
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        foreach ($ver in @("-3.13", "-3.12", "-3.11", "-3")) {
            try {
                $resolved = (& $pyLauncher.Source $ver -c "import sys; print(sys.executable if sys.version_info >= (3, 11) else '')" 2>$null).Trim()
                if ($resolved) { return $resolved }
            } catch {
                continue
            }
        }
    }

    if ($DryRun) {
        Write-Warn "No Python 3.11+ found on PATH; using 'python' for --dry-run preview (pass --python <exe> for real install)."
        return "python"
    }
    throw "TokenGuard requires Python 3.11+. Install Python 3.11+ or pass --python <path-to-python.exe>."
}

$BundledBin = ""
$CandidateBundledBin = Join-Path (Join-Path $RepoRoot "bin") "tokenguard.exe"
$CandidateBundledInternal = Join-Path (Join-Path $RepoRoot "bin") "_internal"
if ((Test-Path $CandidateBundledBin) -and (Test-Path $CandidateBundledInternal)) {
    $BundledBin = $CandidateBundledBin
}

if ($BundledBin) {
    $PythonExe = $BundledBin
    if ($PythonArg) {
        Write-Warn "Standalone binary package detected; ignoring --python '$PythonArg'."
    }
} else {
    $PythonExe = Resolve-Python
}

function Invoke-TokenGuardCli([string[]]$CliArgs, [switch]$IgnoreExitCode) {
    if ($BundledBin) {
        return Invoke-Step $BundledBin $CliArgs -IgnoreExitCode:$IgnoreExitCode
    }

    $pyDir = Split-Path -Parent $PythonExe
    $scriptsExe = if ($pyDir) { Join-Path (Join-Path $pyDir "Scripts") "tokenguard.exe" } else { "" }
    $siblingExe = if ($pyDir) { Join-Path $pyDir "tokenguard.exe" } else { "" }

    if (-not $DryRun) {
        if ($siblingExe -and (Test-Path $siblingExe)) {
            return Invoke-Step $siblingExe $CliArgs -IgnoreExitCode:$IgnoreExitCode
        }
        if ($scriptsExe -and (Test-Path $scriptsExe)) {
            return Invoke-Step $scriptsExe $CliArgs -IgnoreExitCode:$IgnoreExitCode
        }
    }

    $prevPythonPath = $env:PYTHONPATH
    try {
        if (-not $DryRun) {
            $env:PYTHONPATH = if ($prevPythonPath) { "$RepoRoot;$prevPythonPath" } else { $RepoRoot }
        }
        return Invoke-Step $PythonExe (@("-m", "src.harness.user_plugin.cli") + $CliArgs) -IgnoreExitCode:$IgnoreExitCode
    } finally {
        if (-not $DryRun) {
            $env:PYTHONPATH = $prevPythonPath
        }
    }
}

function Install-Package {
    if ($BundledBin) {
        Write-Info "Using bundled standalone TokenGuard binary: $BundledBin"
        return
    }
    if ($DryRun) {
        Invoke-Step $PythonExe @("-m", "pip", "install", "-e", $RepoRoot, "--no-build-isolation") | Out-Null
        return
    }

    Write-Info "Installing TokenGuard package (editable)..."
    $code = Invoke-Step $PythonExe @("-m", "pip", "install", "-e", $RepoRoot, "--no-build-isolation") -IgnoreExitCode
    if ($code -eq 0) { return }

    Write-Warn "Editable install with --no-build-isolation failed; retrying standard editable install..."
    $code = Invoke-Step $PythonExe @("-m", "pip", "install", "-e", $RepoRoot) -IgnoreExitCode
    if ($code -eq 0) { return }

    $reqCandidates = @(
        (Join-Path $RepoRoot "requirements.txt"),
        (Join-Path $RepoRoot "src\app\backend\requirements.txt")
    )
    foreach ($req in $reqCandidates) {
        if (Test-Path $req) {
            Write-Warn "Editable install failed; falling back to requirements install: $req"
            Invoke-Step $PythonExe @("-m", "pip", "install", "-r", $req) | Out-Null
            return
        }
    }
    throw "Failed to install TokenGuard dependencies."
}

$DefaultHomeDir = if ($env:USERPROFILE) { $env:USERPROFILE } else { $HOME }
$DisplayStateDir = if ($StateDir) { $StateDir } else { Join-Path $DefaultHomeDir ".tokenguard" }
$LogPathHint = Join-Path $DisplayStateDir "savings.log"

if ($Uninstall) {
    if ($BundledBin) {
        Write-Info "Uninstalling TokenGuard (hosts: $HostsCsv, binary: $BundledBin)"
    } else {
        Write-Info "Uninstalling TokenGuard (hosts: $HostsCsv, python: $PythonExe)"
    }
    $stopArgs = @("stop")
    $uninstArgs = @("uninstall", "--hosts", $HostsCsv)
    if ($StateDir) {
        $stopArgs += @("--state-dir", $StateDir)
        $uninstArgs += @("--state-dir", $StateDir)
    }
    Invoke-TokenGuardCli $stopArgs -IgnoreExitCode | Out-Null
    Invoke-TokenGuardCli $uninstArgs | Out-Null
    Write-Info "TokenGuard daemon stopped and host hooks removed cleanly."
    exit 0
}

if ($BundledBin) {
    Write-Info "Installing TokenGuard (hosts: $HostsCsv, binary: $BundledBin)"
} else {
    Write-Info "Installing TokenGuard (hosts: $HostsCsv, python: $PythonExe)"
}

if ($LocalOnly -or $SemanticMode -eq "local_only") {
    Write-Info "Local-only mode disables semantic model calls."
} else {
    Write-Info "TokenGuard supports host-native semantic models without a built-in API key."
}

# 1. Install package / dependencies.
Install-Package

# 2. Install host hooks and start silent background daemon.
$installArgs = @("install", "--hosts", $HostsCsv, "--python-exe", $PythonExe, "--start")
if ($LocalOnly) {
    $installArgs += "--local-only"
}
if ($ApiKeyEnv) {
    $installArgs += @("--api-key-env", $ApiKeyEnv)
}
if ($SemanticMode) {
    $installArgs += @("--semantic-mode", $SemanticMode)
}
if ($TrustCodexHooks -and ($HostList -contains "codex")) {
    $installArgs += "--trust-codex-hooks"
}
if ($StateDir) {
    $installArgs += @("--state-dir", $StateDir)
}
Invoke-TokenGuardCli $installArgs | Out-Null

# 3. Verify installation end to end.
$doctorArgs = @("doctor")
if ($StateDir) {
    $doctorArgs += @("--state-dir", $StateDir)
}
Invoke-TokenGuardCli $doctorArgs | Out-Null

# 4. Print concise copy-paste next steps.
Write-Host ""
Write-Info "TokenGuard is installed and running silently in the background."
if ($HostList -contains "codex") {
    Write-Info "Codex Desktop: restart Codex Desktop or start a new session to activate hooks."
}
if ($BundledBin) {
    Write-Info "Optional: add `"$(Join-Path $RepoRoot 'bin')`" to PATH to run 'tokenguard' directly."
}
Write-Host ""
Write-Host "Next steps:"
if ($BundledBin) {
    if ($StateDir) {
        Write-Host "  1) Watch silent savings log : & `"$BundledBin`" savings --watch --state-dir `"$StateDir`"  (or: Get-Content -Wait `"$LogPathHint`")"
        Write-Host "  2) Check compact status pill: & `"$BundledBin`" status --pill --state-dir `"$StateDir`""
        Write-Host "  3) Pause anytime (off mode) : & `"$BundledBin`" set-mode off --state-dir `"$StateDir`""
        Write-Host ""
        Write-Host "To uninstall cleanly anytime: .\install.ps1 --uninstall --state-dir `"$StateDir`""
    } else {
        Write-Host "  1) Watch silent savings log : & `"$BundledBin`" savings --watch  (or: Get-Content -Wait `"$LogPathHint`")"
        Write-Host "  2) Check compact status pill: & `"$BundledBin`" status --pill"
        Write-Host "  3) Pause anytime (off mode) : & `"$BundledBin`" set-mode off"
        Write-Host ""
        Write-Host "To uninstall cleanly anytime: .\install.ps1 --uninstall"
    }
} elseif ($StateDir) {
    Write-Host "  1) Watch silent savings log : tokenguard savings --watch --state-dir `"$StateDir`"  (or: Get-Content -Wait `"$LogPathHint`")"
    Write-Host "  2) Check compact status pill: tokenguard status --pill --state-dir `"$StateDir`""
    Write-Host "  3) Pause anytime (off mode) : tokenguard set-mode off --state-dir `"$StateDir`""
    Write-Host ""
    Write-Host "To uninstall cleanly anytime: .\install.ps1 --uninstall --state-dir `"$StateDir`""
} else {
    Write-Host "  1) Watch silent savings log : tokenguard savings --watch  (or: Get-Content -Wait `"$LogPathHint`")"
    Write-Host "  2) Check compact status pill: tokenguard status --pill"
    Write-Host "  3) Pause anytime (off mode) : tokenguard set-mode off"
    Write-Host ""
    Write-Host "To uninstall cleanly anytime: .\install.ps1 --uninstall"
}
