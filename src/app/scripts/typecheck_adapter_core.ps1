# Phase 12 Adapter Core Python quality gate.
#
# Verifies the pinned tool versions, then runs, in order:
#   1. ruff check over the three active gate areas (agent adapters, the graph
#      public type-hint files, telemetry);
#   2. mypy over the fixed adapter-core scope declared in mypy.ini.
#
# Any diagnostic keeps the tool's own non-zero exit code; this script never
# swallows a failure and returns 0.

param(
    [Parameter(Mandatory = $true)]
    [string]$PythonExecutable
)

$ErrorActionPreference = 'Stop'

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path

$expectedRuffVersion = 'ruff 0.16.2'
$expectedMypyVersion = 'mypy 1.18.2'

$ruffVersion = & $PythonExecutable -m ruff --version
if ($LASTEXITCODE -ne 0 -or "$ruffVersion" -notlike "$expectedRuffVersion*") {
    Write-Output (
        "PHASE12_RUFF_TOOL_VERSION_MISMATCH: expected '{0}' from {1}, got '{2}'" -f
        $expectedRuffVersion, $PythonExecutable, "$ruffVersion"
    )
    exit 2
}

$mypyVersion = & $PythonExecutable -m mypy --version
if ($LASTEXITCODE -ne 0 -or "$mypyVersion" -notlike "$expectedMypyVersion*") {
    Write-Output (
        "PHASE12_MYPY_UNAVAILABLE: expected '{0}' from {1}, got '{2}'" -f
        $expectedMypyVersion, $PythonExecutable, "$mypyVersion"
    )
    exit 2
}

Push-Location $repoRoot
try {
    & $PythonExecutable -m ruff check `
        --config src/app/backend/pyproject.toml `
        src/engine/agent_adapters `
        src/engine/modeling/graph/builder.py `
        src/engine/modeling/graph/edges.py `
        src/engine/platform/api/telemetry.py
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }

    & $PythonExecutable -m mypy --config-file mypy.ini
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
finally {
    Pop-Location
}

exit 0
