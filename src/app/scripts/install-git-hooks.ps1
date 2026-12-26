# Installs the repository's local git hooks (lesson #35: config.py carries a
# real API key and must never reach a commit, even by accident).
#
# Usage: powershell -ExecutionPolicy Bypass -File src/app/scripts/install-git-hooks.ps1
#
# Works both in a plain checkout and in a linked worktree: `.git` may be a
# file there, so the hooks directory is resolved through git itself.

$ErrorActionPreference = "Stop"

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..\..")

$hooksDir = & git -C $repoRoot rev-parse --git-path hooks
if ($LASTEXITCODE -ne 0 -or -not $hooksDir) {
    throw "git rev-parse --git-path hooks failed"
}
# In a linked worktree this is the MAIN repository's shared hooks directory
# (git resolves hooks through the common dir) and comes back rooted.
if ([System.IO.Path]::IsPathRooted($hooksDir)) {
    $hooksDir = [System.IO.Path]::GetFullPath($hooksDir)
} else {
    $hooksDir = [System.IO.Path]::GetFullPath((Join-Path $repoRoot $hooksDir))
}
if (-not (Test-Path $hooksDir)) {
    New-Item -ItemType Directory -Path $hooksDir | Out-Null
}

$preCommit = Join-Path $hooksDir "pre-commit"
@"
#!/bin/sh
# Installed by src/app/scripts/install-git-hooks.ps1 (lesson #35).
# Only the REPOSITORY-ROOT config.py carries a real API key; other files
# named config.py (e.g. src/engine/platform/foundation/config.py) are
# normal business files and must stay committable.
if git diff --cached --name-only | grep -E '^config\.py$' >/dev/null; then
    echo "commit rejected: config.py is staged (lesson #35)" >&2
    echo "unstage it with: git restore --staged config.py" >&2
    exit 1
fi
"@ | Out-File -FilePath $preCommit -Encoding ascii -NoNewline

Write-Host "Installed $preCommit"
