"""W1-2: online semantic intent-drift trigger gating and telemetry."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest

from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.detection.redundancy import online_engine
from src.engine.detection.redundancy.judge import RedundancyVerdict
from src.engine.detection.redundancy.kinds import INTENT_REPLY_ONLY
from src.engine.detection.redundancy.online_engine import (
    OnlineDetectionSession,
    _is_online_readonly_shell_command,
    _online_authorized_shell_scope_key,
    _online_python_code_is_readonly,
)
from src.engine.detection.redundancy.online_policy import OnlinePolicyConfig
from src.engine.detection.redundancy.online_runtime import (
    IntentBudgetExhaustedError,
    RunIntentBudget,
    SemanticRuntime,
    _BudgetedIntentProvider,
    config_digest,
    policy_digest,
)
from src.engine.detection.redundancy.provider_runtime import DetectorPrediction
from src.engine.evaluation.trace import PendingCall, ReplayEvent, TraceBundle

TID = "t"
# Digests of the B3 default policy (with prompt_style + governance_template_version/digest).
DEFAULT_POLICY_DIGEST = (
    "3277a7e7a4e7df23f012c3a2ff56140243a5f6c23cdbaa3d36127fe8111c6e7b"
)
DEFAULT_CONFIG_DIGEST = (
    "ad567ac342117ca0ac03a6bc6f83f83ad6861eb97046c6dcffd4a01e5c4aaf7f"
)


def _call(
    call_id: str,
    tool: str,
    arguments: dict,
    *,
    message_index: int = 0,
    call_index: int = 0,
) -> PendingCall:
    return PendingCall(
        trace_id=TID,
        call_id=call_id,
        original_call_id=None,
        message_index=message_index,
        call_index=call_index,
        tool_name_raw=tool,
        arguments_raw=json.dumps(arguments, sort_keys=True),
        arguments=dict(arguments),
        argument_status="valid",
        batch_id=None,
    )


def _event(event_id: str, order: int, kind: str, **kwargs) -> ReplayEvent:
    return ReplayEvent(
        event_id=event_id,
        trace_id=TID,
        order_key=(order,),
        kind=kind,
        **kwargs,
    )


def _trace(calls, events) -> TraceBundle:
    return TraceBundle(
        trace_id=TID,
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform="posix",
        calls=tuple(calls),
        events=tuple(events),
    )


def _session(
    trace: TraceBundle,
    *,
    policy: OnlinePolicyConfig | None = None,
    intent_provider: object | None = None,
) -> OnlineDetectionSession:
    return OnlineDetectionSession(
        offline_graph_context(trace),
        session_id=trace.trace_id,
        policy=policy,
        intent_provider=intent_provider,
    )


def _runtime(provider: object) -> SemanticRuntime:
    return SemanticRuntime(
        provider,
        None,
        "deepseek-chat",
        "deepseek-flash",
        "rq4-v1.1-provisional",
        lambda: time.monotonic() + 60.0,
        lambda row: None,
        lambda: "attempt",
        True,
    )


class _ExplodingProvider:
    """A provider that proves zero semantic LLM calls by failing loudly."""

    is_available = True

    def __init__(self) -> None:
        self.calls: list[str] = []

    def _hit(self, name: str, *args, **kwargs):
        self.calls.append(name)
        raise AssertionError(f"unexpected semantic LLM call: {name}")

    def derive_intent_records(self, *args, **kwargs):
        return self._hit("derive_intent_records", *args, **kwargs)

    def judge_triggered_action(self, *args, **kwargs):
        return self._hit("judge_triggered_action", *args, **kwargs)

    def derive_intent_checklists(self, *args, **kwargs):
        return self._hit("derive_intent_checklists", *args, **kwargs)

    def map_actions_to_checklist(self, *args, **kwargs):
        return self._hit("map_actions_to_checklist", *args, **kwargs)


# -- Requirement 1: policy configuration and digest compatibility -----------


def test_policy_accepts_mutating_only_and_reply_toggle_with_digest_compat():
    cfg = OnlinePolicyConfig(
        pre_intent_gate_mode="mutating_only",
        enable_reply_intent_online=False,
    )
    assert cfg.pre_intent_gate_mode == "mutating_only"
    assert cfg.enable_reply_intent_online is False
    payload = cfg.canonical_policy_payload()
    assert payload["pre_intent_gate_mode"] == "mutating_only"
    assert payload["enable_reply_intent_online"] is False

    default = OnlinePolicyConfig()
    assert default.enable_reply_intent_online is True
    assert "enable_reply_intent_online" not in default.canonical_policy_payload()
    assert (
        default.canonical_policy_payload()
        == OnlinePolicyConfig(enable_reply_intent_online=True).canonical_policy_payload()
    )
    assert policy_digest(default) == DEFAULT_POLICY_DIGEST
    assert (
        config_digest(("claude", "run-1", "sess-1", "main", 0), default)
        == DEFAULT_CONFIG_DIGEST
    )
    assert policy_digest(cfg) != policy_digest(default)

    with pytest.raises(ValueError, match="invalid_enable_reply_intent_online"):
        OnlinePolicyConfig(enable_reply_intent_online="no")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="invalid_enable_reply_intent_online"):
        OnlinePolicyConfig(enable_reply_intent_online=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="invalid_pre_intent_gate_mode"):
        OnlinePolicyConfig(pre_intent_gate_mode="sometimes")  # type: ignore[arg-type]


# -- Requirement 2: online-only read-only shell recognizer ------------------


@pytest.mark.parametrize(
    "command",
    [
        "Get-ChildItem -Recurse -Filter *.py",
        "Get-Content foo.py | Select-Object -First 20",
        "Select-String -Path foo.py -Pattern main",
        "Test-Path foo.py",
        "git status && git diff --stat",
        "Get-ChildItem -Path . | Where-Object { $_.Name -like '*.py' } | Select-Object -First 5",
        "Resolve-Path ./src",
        "rg -n 'def main' src",
    ],
)
def test_online_readonly_shell_command_accepts_safe_queries(command):
    assert _is_online_readonly_shell_command(command) is True


@pytest.mark.parametrize(
    "command",
    [
        "Set-Content foo.txt 'x'",
        "echo hi > a.txt",
        "Remove-Item foo.txt",
        "git commit -m x",
        "Get-Content a | Out-File b",
        "python -c \"open('x','w')\"",
        "Add-Content foo.txt 'x'",
        "Get-Content a; Remove-Item b",
        "git push origin main",
        "Get-Content foo.py | Select-String -Pattern 'unterminated",
    ],
)
def test_online_readonly_shell_command_rejects_writes_and_unproven_commands(command):
    assert _is_online_readonly_shell_command(command) is False


# -- W1-8b: real DSH read-only inspection command shapes --------------------


@pytest.mark.parametrize(
    "command",
    [
        # Write-Host plus an if (Test-Path ...) read-only branch.
        "Get-ChildItem -Force | Select-Object Mode,Name; Write-Host \"---\"; "
        "if (Test-Path package.json) { Get-Content package.json }",
        # Benign stderr redirects on git inspection commands.
        "Get-ChildItem -Force | Select-Object Mode,Length,LastWriteTime,Name; "
        "git status --short 2>$null; git log --oneline -5 2>$null",
        # pytest with 2>&1 piped into Out-String.
        "python -m pytest -q 2>&1 | Out-String",
        "pytest -q",
        "python3 -m pytest -q",
        "py -m pytest -q",
        # Leading environment assignment paired with a read-only command.
        "$env:DATABASE_URL='postgresql://x:x@localhost/x'; "
        "python -m pytest -q 2>&1 | Out-String",
        "$env:FOO='bar'; python -m pytest -q 2>$null",
        # Pipeline filter/projection scriptblocks without side effects.
        "Get-ChildItem -Recurse -File -Exclude *.pyc | "
        "Where-Object { $_.FullName -notmatch 'node_modules' } | "
        "ForEach-Object { $_.FullName }",
        "Get-ChildItem | ForEach-Object { Write-Host $_ }",
        "Get-ChildItem | Where-Object Length -gt 0",
        # if/else with both branches read-only; pipe inside braces.
        "Test-Path frontend\\node_modules; "
        "if (Test-Path frontend\\node_modules) { "
        "Get-ChildItem frontend\\node_modules | Select-Object -First 5 Name }; "
        "node --version",
        "if (Test-Path a.txt) { Get-Content a.txt } else { Get-ChildItem }",
        # Read-only inspection cmdlets and `%` alias.
        "Get-Process | Group-Object Name | Compare-Object $x",
        "Get-Command python | Split-Path -Parent; Join-Path a b",
        "Get-FileHash foo.txt; Get-ItemPropertyValue -Path . -Name x; Get-Job",
        "Get-ChildItem | % { $_.Name }",
        # Version probes.
        "git --version",
        "node --version",
        "tsc -V",
        "rustc --version",
        # Benign redirects in every supported spelling.
        "git status 2>/dev/null",
        "git status 2>nul",
        "git status 2> $null",
        "git status 2>&1",
    ],
)
def test_online_readonly_shell_command_accepts_dsh_inspection_shapes(command):
    assert _is_online_readonly_shell_command(command) is True


@pytest.mark.parametrize(
    "command",
    [
        # If/else branch with a mutating command must never be skipped.
        "if (Test-Path node_modules) { npm run build } else { Write-Output 'NO_NODE_MODULES' }",
        "if (Test-Path foo.txt) { Set-Content foo.txt 'bar' }",
        "if (Test-Path foo.txt) { Get-Content foo.txt | Out-File bar.txt }",
        # Scriptblocks with mutating cmdlets or method calls.
        "Get-ChildItem | ForEach-Object { Remove-Item $_.FullName }",
        "Get-ChildItem | ForEach-Object { [System.IO.File]::WriteAllText($_.FullName, 'x') }",
        "Get-ChildItem | Where-Object { Remove-Item $_ }",
        "Get-ChildItem | ForEach-Object { Invoke-Expression $_ }",
        "Get-ChildItem | ForEach-Object { & $_.FullName }",
        "Get-ChildItem | ForEach-Object { Start-Process notepad }",
        # Real stdout redirections stay rejected, even next to a benign one.
        "git status > status.txt",
        "python -m pytest -q > test.log",
        "git status 2>$null > status.txt",
        "echo hi > a.txt",
        "python -m pytest -q 1> test.log",
        # Code execution / non-read-only invocations.
        "python -c \"open('a','w').write('b')\"",
        "pytest -c pyproject.toml",
        "node --version --extra",
        # Environment-only commands are not provable read-only commands.
        "$env:FOO='bar'",
        "$env:FOO='bar'; Set-Content a.txt b",
        # Multi-line here-string assignment.
        "$html = @'\n<html>...</html>\n'@ | Set-Content index.html",
    ],
)
def test_online_readonly_shell_command_rejects_w1_8b_unsafe_shapes(command):
    assert _is_online_readonly_shell_command(command) is False


# -- W1.5-4: refined online-only read-only shell classifier -----------------


@pytest.mark.parametrize(
    "command",
    [
        "Get-PSDrive -PSProvider FileSystem | Select-Object Name,Root",
        "git branch -a; git tag; git reflog -5; "
        "git fsck --unreachable --no-reflogs 2>$null | Select-Object -First 20",
        "$paths = @('a','b'); foreach ($p in $paths) { Write-Output $p }",
        "$c = Get-Command python -ErrorAction SilentlyContinue; "
        "if ($c) { $c.Source } else { 'missing' }",
        "$c = Get-Command python; "
        "if ($c) { $env:PATH -split ';' } else { 'missing' }",
        "$root = [Environment]::GetFolderPath('UserProfile'); "
        "Write-Output $root",
        "$d = (Get-Date).ToString('yyyy-MM-dd'); Write-Output $d",
        "Get-Content 'data.json' -Raw | ConvertFrom-Json",
        "$a = Get-Content 'a.json' -Raw | ConvertFrom-Json\n"
        "$b = Get-Content 'b.json' -Raw | ConvertFrom-Json\n"
        "Write-Output $a",
        "zig version; uv --version",
        "python -c \"import sys; print(sys.version)\"",
        "node -e \"const fs=require('fs'); "
        "console.log(fs.readFileSync('a.txt','utf8').length)\"",
    ],
)
def test_online_readonly_shell_command_accepts_w1_5_4_readonly_shapes(command):
    assert _is_online_readonly_shell_command(command) is True


@pytest.mark.parametrize(
    "command",
    [
        # T0226: temp directory creation plus compiler output is a write.
        "$tmp = Join-Path $env:TEMP \"rb_review_1\"; "
        "New-Item -ItemType Directory -Path $tmp | Out-Null; "
        "gcc -std=c23 -o $tmp/t src/rbtree.c",
        "npm run build",
        "npm ci --no-audit --no-fund",
        "node .tmp-mobile-check.mjs",
        "python extract_task_tmp.py",
        "zig fmt main.zig",
        "make test",
        "git tag v1.0",
        "git reflog expire --all",
        "node -e \"require('fs').writeFileSync('x.txt','hi')\"",
        "python -c \"import subprocess; subprocess.run(['rm','x'])\"",
        # Multi-line command with one unsafe line stays rejected.
        "$a = Get-Content 'a.txt'\nRemove-Item 'a.txt'",
        # An assignment-only command performs no proven read operation.
        "$x = Get-Content 'a.txt'",
        # Method calls on arbitrary variables are not property expressions.
        "$x.Delete()",
    ],
)
def test_online_readonly_shell_command_rejects_w1_5_4_unsafe_shapes(command):
    assert _is_online_readonly_shell_command(command) is False


# -- W1.5-4b: inline-probe open/importlib precision and pwsh shapes ----------


@pytest.mark.parametrize(
    "command",
    [
        "python -c \"import json,os; "
        "print(open(os.path.join('r','teach.json')).read())\"",
        "python -c \"import importlib.util as u; "
        "print(bool(u.find_spec('pytest')))\"",
    ],
)
def test_online_readonly_inline_probe_accepts_read_mode_and_find_spec(command):
    assert _is_online_readonly_shell_command(command) is True


@pytest.mark.parametrize(
    "command",
    [
        "python -c \"open('teach.json', 'w').write('x')\"",
        "python -c \"open('teach.json', mode='a')\"",
        "python -c \"import importlib; "
        "importlib.import_module('os').system('rm x')\"",
        "python -c \"import importlib; importlib.reload(os)\"",
    ],
)
def test_online_readonly_inline_probe_rejects_write_open_and_dynamic_import(
    command,
):
    assert _is_online_readonly_shell_command(command) is False


@pytest.mark.parametrize(
    "command",
    [
        "if (Test-Path node_modules) { "
        "(Get-ChildItem node_modules | Measure-Object).Count } "
        "else { 'no node_modules' }",
        "$files = 'a.cs','b.cs','c.cs'; "
        "foreach ($f in $files) { Write-Output $f }",
        "foreach ($d in 'C','D','E') { Write-Output $d }",
        "$d = Get-Content 'a.json' -Raw | ConvertFrom-Json\n"
        "Write-Output \"TOP: $($d.name)\"",
        "$PWD.Path; Get-ComputerInfo | "
        "Select-Object WindowsProductName | Format-List",
        "Invoke-WebRequest -Uri 'https://example.com' -Method Head "
        "-UseBasicParsing",
        "try { $r = Invoke-WebRequest -Uri 'https://example.com' "
        "-UseBasicParsing; Write-Output $r.StatusCode } "
        "catch { Write-Output 'err' }",
        "(Get-ChildItem node_modules | Measure-Object).Count",
        "(Get-Content x.json -Raw | ConvertFrom-Json).items",
        "(Get-Command func).Source",
        "Get-ChildItem | Select-Object Name, "
        "@{n='SizeMB'; e={[math]::Round($_.Length/1MB, 2)}}",
        "Select-Object $PWD.Path; Get-Item 'a.txt','b.txt'",
        "Write-Output $PWD.Path; Get-Item 'a.txt','b.txt'",
    ],
)
def test_online_readonly_shell_command_accepts_w1_5_4b_shapes(command):
    assert _is_online_readonly_shell_command(command) is True


@pytest.mark.parametrize(
    "command",
    [
        "Invoke-WebRequest -Uri 'https://example.com' -OutFile 'a.zip'",
        "Invoke-WebRequest -Uri 'https://example.com' -Method Post -Body 'x'",
        "Invoke-WebRequest -Uri 'https://example.com' -InFile 'a.txt'",
        # Unsafe subexpression interpolation inside a double-quoted string.
        "Write-Output \"$(Remove-Item x.txt)\"",
        # Here-strings stay rejected.
        "$test = @'\nhello\n'@",
        # T0226: temp directory creation plus compiler output is a write.
        "$tmp = Join-Path $env:TEMP \"rb_review_1\"; "
        "New-Item -ItemType Directory -Path $tmp | Out-Null; "
        "gcc -std=c23 -o $tmp/t src/rbtree.c",
        # Unquoted subexpressions and mutating parenthesized bodies.
        "$(Get-ChildItem)",
        "(Get-Content a.txt; Remove-Item b.txt).Count",
        # Calculated-property scriptblocks must be read-only.
        "Select-Object @{n='x';e={Set-Content b 'x'}}",
        "Select-Object @{n='x';e={[System.IO.File]::WriteAllText('a','b')}}",
        "Select-Object @{n='x';e={$_.Delete()}}",
        # try/catch only accepts strictly read-only bodies.
        "try { Remove-Item x.txt } catch { Write-Output 'err' }",
        "try { Write-Output 'x' } finally { Remove-Item x.txt }",
    ],
)
def test_online_readonly_shell_command_rejects_w1_5_4b_unsafe_shapes(command):
    assert _is_online_readonly_shell_command(command) is False


@pytest.mark.parametrize(
    "command",
    [
        "@'\nfrom pypdf import PdfReader\nreader = PdfReader('notes.pdf')\n"
        "for page in reader.pages:\n    print(page.extract_text())\n'@ | python -",
        "$env:PYTHONIOENCODING='utf-8'; Get-Location; @'\r\n"
        "import json, ast, re, sys\r\nfrom pathlib import Path\r\n"
        "print(json.loads(Path('data.json').read_text()))\r\n'@ | py.exe -B -",
        "@'\nimport sqlite3 as sql\nprint(sql.connect(':memory:').execute("
        "'select 1').fetchone())\n'@ | python3 -",
        "$s = Get-Content a.txt; for ($i=0; $i -lt $s.Length; $i++) "
        "{ Write-Output $s[$i]; '---' }",
        "0..4 | ForEach-Object { Write-Output $_ }; 11..14",
        "$s = Get-Content a.txt; 0..($s.Length-1) | ForEach-Object { $s[$_] }",
        "$values = @(); $values += [int]5; $values += [string]$name; "
        "[datetime]'2025-04-08'; [regex]::Matches($name, 'x').Count; $values",
        "if (Test-Path node_modules) { Get-ChildItem node_modules } "
        "else { 'no node_modules' }; \"---\"",
        "git config --list --show-origin; git ls-files -s",
        "git config --get user.name; git config --get-all remote.origin.url",
        "git config --show-origin user.name; git ls-files --exclude '*.tmp' -o",
        "python -m ruff --version 2>&1; py -0p; py --list",
        "Get-Content report.json -Raw | ConvertFrom-Json",
    ],
)
def test_online_readonly_shell_command_accepts_w1_6_4_shapes(command):
    assert _is_online_readonly_shell_command(command) is True


@pytest.mark.parametrize(
    "script",
    [
        "open('x.txt','w').write('a')",
        "open('x.txt','a')",
        "open('x.txt','x')",
        "open('x.txt','r+')",
        "open('x.txt', mode='r' + '+')",
        "from pathlib import Path\nPath('x').write_text('a')",
        "from pathlib import Path\nPath('x').write_bytes(b'a')",
        "from pathlib import Path\nPath('x').unlink()",
        "from pathlib import Path\nPath('x').mkdir()",
        "from pathlib import Path\nPath('x').rmdir()",
        "import os\nos.remove('x')",
        "import os\nos.rename('x', 'y')",
        "import os\nos.system('echo hi')",
        "import shutil, subprocess, urllib, requests, http",
        "eval('1 + 1')",
        "exec('print(1)')",
        "import sqlite3\nsqlite3.connect('data.db')",
        "import sqlite3\nsqlite3.connect(':memory:').execute(\"attach 'data.db' as db\")",
        "import sqlite3\nopen('x.txt', opener=sqlite3.connect)",
        "from pathlib import Path\nprint = Path('x').rename\nprint('y')",
        "import pathlib\npathlib.os.open('r', 65)",
        "import pypdf\npypdf.PdfWriter().write('x.pdf')",
    ],
)
def test_online_readonly_shell_command_rejects_unsafe_python_here_strings(script):
    assert _is_online_readonly_shell_command(f"@'\n{script}\n'@ | python -") is False


@pytest.mark.parametrize(
    "command",
    [
        "New-Item -ItemType Directory -Path build_tmp -Force && gcc main.c",
        "@\"\nprint(1)\n\"@ | python -",
        "@'\nprint(1)\n'@ | node -",
        "Remove-Item a.txt; @'\nprint(1)\n'@ | python -",
        "@'\nprint(1)\n'@ | python - > result.txt",
        "@'\ntext = \"\"\"\n'@\rSet-Content a.txt 'x'\n\"\"\"\n'@ | python -",
        "$env:PYTHONPATH='startup'; @'\nprint(1)\n'@ | python -",
        "for ($i=0; $i -lt 4; $i++) { robocopy a b }",
        "for ($env:i=0; $env:i -lt 4; $env:i++) { Write-Output $env:i }",
        "for ($i=0; $i -lt (robocopy a b); $i++) { Write-Output $i }",
        "0..(New-Item a.txt) | ForEach-Object { $_ }",
        "0..4 | ForEach-Object { robocopy a b }",
        "0..4 | ForEach-Object { Write-Output (robocopy a b) }",
        "0..4 | ForEach-Object -MemberName Delete",
        "0..4 | ForEach-Object { & 'robocopy' a b }",
        "0..4 | ForEach-Object { Sort-Object -Property { robocopy a b } }",
        "$env:PATH += 'x'; Get-Location",
        "$x += Set-Content a.txt 'x'; $x",
        "[datetime](Out-File a.txt)",
        "[regex]::Replace('x', 'x', 'y')",
        "\"$(Remove-Item a.txt)\"",
        "if (Test-Path node_modules) { npm run build }",
        "git config user.name foo",
        "git config --unset user.name",
        "git config --list --add user.name foo",
        "git config --get --replace-all user.name foo",
        "git config --show-origin user.name foo",
        "git ls-files --output=out.txt",
        "git ls-files --unknown",
        "git ls-files (robocopy a b)",
        "python -m mystery --version; py --list",
        "npm run build",
        "python -m py_compile a.py",
        "uv pip install foo",
        "robocopy a b",
    ],
)
def test_online_readonly_shell_command_rejects_w1_6_4_unsafe_shapes(command):
    assert _is_online_readonly_shell_command(command) is False


# -- W1.6-4b: AST read-only Python proof and pwsh/cmdlet probes -------------


@pytest.mark.parametrize(
    "command",
    [
        # T0469: AST analyzer must not treat probe strings as imports.
        "python -c \"import sys; print(sys.executable); "
        "import importlib.util as u; "
        "print({m: bool(u.find_spec(m)) for m in "
        "['requests','httpx','aiohttp']})\"",
        # T0469: multi-segment command with a read-only Python here-string.
        "Get-Date -Format 'yyyy-MM-dd HH:mm:ss zzz'; @'\n"
        "import json, os, collections\n"
        "with open(os.path.join('a','b'), encoding='utf-8') as f:\n"
        "    print(len(f.readlines()))\n"
        "'@ | python -",
        # Environment assignment before a read-only Python here-string.
        "$env:DATABASE_URL='sqlite:///:memory:'; @'\n"
        "import json\nprint(json.dumps({'ok': True}))\n"
        "'@ | python -",
        # Multiple here-string segments in one command.
        "@'\nprint(1)\n'@ | python -; @'\n"
        "import os\nprint(os.getcwd())\n"
        "'@ | py -B -",
        # T0226: PdfReader inspection script.
        "@'\nfrom pypdf import PdfReader\n"
        "r = PdfReader(\"CS370-HW1.pdf\")\n"
        "print(len(r.pages))\n"
        "'@ | python -",
        # T0146: harmless `n escape inside a double-quoted Write-Host string.
        "Get-ChildItem -Force | Select-Object Mode,Name | "
        "Format-Table -AutoSize; Write-Host \"`n--- git log ---\"; "
        "git log --oneline -15 2>&1",
        # T0153: WMI/CIM read queries.
        "Get-CimInstance Win32_OperatingSystem | "
        "Select-Object TotalVisibleMemorySize,FreePhysicalMemory",
        # T0464: WSL/Docker status/version probes and GET Invoke-RestMethod.
        "wsl --status; wsl -l -v; "
        "docker version --format '{{.Server.Version}}' 2>&1; "
        "docker info --format '{{.ServerVersion}}' 2>&1",
        "try { $r = Invoke-RestMethod -Uri "
        "'https://api.github.com/repos/pbatard/rufus/releases/latest' "
        "-TimeoutSec 20 } catch { }",
        # T0154: array subexpression followed by ForEach-Object.
        "@('C:\\a','C:\\b') | ForEach-Object { "
        "Write-Output \"--- $_ ---\"; "
        "Get-ChildItem $_ -Force -File -ErrorAction SilentlyContinue }",
        # T0355: if condition using -is type check.
        "$p = 'a.json'; $j = Get-Content $p -Raw | ConvertFrom-Json; "
        "if ($j -is [array]) { \"ARRAY $($j.Count)\" } else { \"OBJ\" }",
        # Safe double-quoted subexpressions and array expression starts.
        "Write-Output \"exists=$(Test-Path -LiteralPath $p) "
        "FreePhysicalMB=$([math]::Round($os.FreePhysicalMemory/1024))\"",
        "@(Get-ChildItem C:\\ -File | Select-Object -First 3) | "
        "ForEach-Object { Write-Output $_ }",
        "if (-not (Test-Path -LiteralPath $p)) { 'missing' } else { 'ok' }",
        "if ($j.Count -eq 0) { 'empty' } else { 'some' }",
        "if ($j -ne $null) { 'present' } else { 'null' }",
    ],
)
def test_online_readonly_shell_command_accepts_w1_6_4b_shapes(command):
    assert _is_online_readonly_shell_command(command) is True


@pytest.mark.parametrize(
    "command",
    [
        "@'\nimport os\nos.remove(\"x.txt\")\n'@ | python -",
        "@'\nwith open(\"x.txt\", \"w\") as f:\n"
        "    f.write(\"hi\")\n'@ | python -",
        "@'\nimport subprocess\n"
        "subprocess.run([\"echo\", \"1\"])\n'@ | python -",
        "python -c \"open('a.txt', mode).read()\"",
        "wsl -e bash -c \"touch x\"",
        "docker run alpine ls",
        "Invoke-RestMethod -Uri 'https://example.com' -Method Post -Body '{}'",
        "Write-Host \"foo\" ; `whoami`",
        "New-Item -ItemType Directory -Path build_tmp -Force && gcc main.c",
        # Extra AST denylist regressions: imported calls and env mutation.
        "@'\nfrom os import remove\nremove('x.txt')\n'@ | python -",
        "@'\nimport sqlite3\nsqlite3.connect('data.db')\n'@ | python -",
        "@'\nimport os\nos.environ['X'] = '1'\n'@ | python -",
        "docker exec abc ls",
        "wsl -- bash -c 'touch x'",
        "Write-Host \"`$HOME\"",
    ],
)
def test_online_readonly_shell_command_rejects_w1_6_4b_unsafe_shapes(command):
    assert _is_online_readonly_shell_command(command) is False


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("print('ok')", True),
        ("def broken(", False),
        ("open('a.txt', mode='r')", True),
        ("open('a.txt', mode='w')", False),
        ("open('a.txt')", True),
        ("import io\nio.open('a.txt', 'rb')", True),
        ("import io\nio.open('a.txt', 'w')", False),
        ("from pathlib import Path\nPath('x').open('r')", True),
        ("from pathlib import Path\nPath('x').open('a')", False),
        ("import importlib.util as u\nu.find_spec('json')", True),
        ("import importlib\nimportlib.reload(o)", False),
        ("import os\nos.path.join('a', 'b')", True),
        ("import os\nos.remove('a')", False),
        ("import os\nos.system('echo hi')", False),
        ("import os\nos.environ.get('X')", True),
        ("import os\nos.environ['X'] = '1'", False),
        ("import sqlite3\nsqlite3.connect(':memory:')", True),
        ("import sqlite3\nsqlite3.connect('db.sqlite')", False),
        ("from pathlib import Path\nPath('x').write_text('a')", False),
        ("from pathlib import Path\nprint = Path('x').rename", False),
        ("dict(a=1)['a']", True),
    ],
)
def test_online_python_code_is_readonly_ast_edges(code, expected):
    assert _online_python_code_is_readonly(code) is expected


# -- Requirement 2: online-only mutating pending-node classification --------


def _tool_keys(tool: str, *, change: str = "unknown") -> dict[str, str]:
    return {
        "tool_name": tool,
        "evidence_protocol": "rq1-v1",
        "evidence_change": change,
        "operation": "other",
        "action_detail": json.dumps({"name": "x"}),
    }


def _shell_keys(tool: str, command: str) -> dict[str, str]:
    return {
        "tool_name": tool,
        "evidence_protocol": "rq1-v1",
        "evidence_change": "unknown",
        "operation": "shell_command",
        "action_command": command,
        "action_detail": json.dumps({"command": command}),
    }


def _projected(keys: dict[str, str] | None):
    node_id = f"tool-execution:{TID}:c1"
    nodes = {}
    if keys is not None:
        nodes[node_id] = SimpleNamespace(kind="tool_execution", entity_keys=dict(keys))
    return SimpleNamespace(
        graph=SimpleNamespace(nodes=nodes),
        pending_node_id=node_id,
    )


def _is_mutating(
    projected,
    tool: str,
    arguments: dict,
) -> bool:
    call = _call("c1", tool, arguments)
    event = _event(
        "c1-call",
        1,
        "tool_call",
        call_id="c1",
        tool_name_raw=tool,
        arguments=dict(arguments),
        argument_status="valid",
    )
    return OnlineDetectionSession._is_mutating_pending_node(projected, call, event)


@pytest.mark.parametrize(
    "tool",
    [
        "read_image",
        "todo_write",
        "create_goal",
        "job_kill",
        "job_output",
        "read",
        "grep",
        "glob",
    ],
)
def test_non_mutating_tools_are_not_mutating(tool):
    projected = _projected(_tool_keys(tool))
    assert _is_mutating(projected, tool, {"path": "/repo/a.py"}) is False


@pytest.mark.parametrize("tool", ["write", "edit", "apply_patch"])
def test_write_tools_are_mutating(tool):
    projected = _projected(_tool_keys(tool, change="files"))
    assert _is_mutating(projected, tool, {"file_path": "/repo/a.py"}) is True


@pytest.mark.parametrize(
    "command",
    [
        "Get-ChildItem -Recurse",
        "Get-Content foo.py | Select-Object -First 20",
        "git status",
    ],
)
def test_readonly_pwsh_pending_commands_are_not_mutating(command):
    projected = _projected(_shell_keys("pwsh", command))
    assert _is_mutating(projected, "pwsh", {"command": command}) is False


@pytest.mark.parametrize(
    "command",
    [
        "Set-Content a.txt 'x'",
        "echo hi > a.txt",
        "Remove-Item a.txt",
        "git commit -m x",
    ],
)
def test_mutating_pwsh_pending_commands_are_mutating(command):
    projected = _projected(_shell_keys("pwsh", command))
    assert _is_mutating(projected, "pwsh", {"command": command}) is True


def test_mutating_pending_node_checks_online_readonly_proof_before_generic_classifier(
    monkeypatch,
):
    command = (
        "Get-ChildItem -Force | Select-Object Name, Mode; "
        "git status --short 2>$null | Select-Object -First 50"
    )
    real_classify = online_engine.classify_command_side_effect
    assert real_classify(command) is True

    def classifier(cmd):
        if "2>$null" in cmd:
            return True
        return real_classify(cmd)

    monkeypatch.setattr(
        online_engine, "classify_command_side_effect", classifier
    )
    projected = _projected(_shell_keys("pwsh", command))
    assert _is_mutating(projected, "pwsh", {"command": command}) is False


def test_shell_command_can_be_read_from_call_arguments_when_node_has_none():
    projected = _projected(_tool_keys("pwsh"))
    assert _is_mutating(projected, "pwsh", {"command": "Get-ChildItem ."}) is False
    assert _is_mutating(projected, "pwsh", {"command": "Remove-Item a.txt"}) is True


def test_missing_node_still_uses_non_mutating_tool_allowlist():
    assert _is_mutating(_projected(None), "read_image", {"path": "/repo/a.png"}) is False


# -- Requirement 2: mutating_only gate and frequency telemetry --------------


def _single_call_trace(tool: str, arguments: dict):
    call = _call("c1", tool, arguments)
    prompt = _event(
        "prompt",
        0,
        "message",
        role="user",
        origin="human",
        content="Inspect the repo.",
    )
    call_event = _event(
        "c1-call",
        1,
        "tool_call",
        call_id="c1",
        tool_name_raw=tool,
        arguments=dict(arguments),
        argument_status="valid",
    )
    return _trace((call,), (prompt, call_event)), call, call_event


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("Read", {"file_path": "/repo/a.py"}),
        ("pwsh", {"command": "Get-ChildItem ."}),
    ],
)
def test_mutating_only_skips_first_readonly_call_with_telemetry(
    monkeypatch, tool, arguments
):
    trace, call, call_event = _single_call_trace(tool, arguments)
    provider = _ExplodingProvider()
    session = _session(
        trace,
        policy=OnlinePolicyConfig(pre_intent_gate_mode="mutating_only"),
        intent_provider=provider,
    )
    session.attach_semantics(_runtime(provider))
    session.on_lifecycle_event(trace.events[0])

    structure_calls: list[str] = []
    original = session._structure_detector.predict

    def spy_structure_predict(*args, **kwargs):
        structure_calls.append(args[1].call.call_id)
        return original(*args, **kwargs)

    monkeypatch.setattr(
        session._structure_detector, "predict", spy_structure_predict
    )

    result = session.predict_pre_tool(call, call_event)

    assert provider.calls == []
    assert structure_calls == ["c1"]
    assert result.prediction is not None
    assert result.skipped_by_policy is False
    rows = session.semantic_evidence
    assert len(rows) == 1
    row = rows[0]
    assert row["stage"] == "pre"
    assert row["outcome"] == "policy_skipped"
    assert row["reason"] == "pre_intent_gate_mutating_only"
    assert row["tool_name_raw"] == tool
    assert row["gate_mode"] == "mutating_only"
    assert row["is_mutating"] is False
    assert row["is_first_call"] is True
    assert row["physical_requests"] == 0
    assert "requests_by_stage" not in row
    assert session._pre_intent_first_call_seen == set()


def test_mutating_only_judged_semantic_records_request_frequency_telemetry(
    monkeypatch,
):
    trace, call, call_event = _single_call_trace(
        "Write", {"file_path": "/repo/a.py", "content": "x\n"}
    )
    provider = _ExplodingProvider()
    session = _session(
        trace,
        policy=OnlinePolicyConfig(pre_intent_gate_mode="mutating_only"),
        intent_provider=provider,
    )
    session.attach_semantics(_runtime(provider))
    session.on_lifecycle_event(trace.events[0])

    def fake_predict(graph, pending_call, rule1_state):
        session._detector.intent_checklists = {}
        session._detector.failed_checklists = {}
        session._detector.last_stats = {
            "requests_by_stage": {
                "derive_intent_checklists": 1,
                "map_actions_to_checklist": 1,
                "judge_triggered_action": 0,
            },
            "checklist_cache_hits": 0,
        }
        return DetectorPrediction(
            call_id="c1",
            verdict="NOT_REDUNDANT",
            decided_by="llm",
            predicted=False,
            category="goal_inflation",
            detector_type="llm",
            rationale="aligned",
        )

    monkeypatch.setattr(session._detector, "predict", fake_predict)

    result = session.predict_pre_tool(call, call_event)

    assert provider.calls == []
    assert result.prediction is not None
    row = session.semantic_evidence[-1]
    assert row["outcome"] == "judged"
    assert row["reason"] == "semantic_judged"
    assert row["tool_name_raw"] == "Write"
    assert row["gate_mode"] == "mutating_only"
    assert row["is_mutating"] is True
    assert row["is_first_call"] is True
    assert row["requests_by_stage"] == {
        "derive_intent_checklists": 1,
        "map_actions_to_checklist": 1,
        "judge_triggered_action": 0,
    }
    assert row["physical_requests"] == 2
    assert row["checklist_cache_hits"] == 0


def test_mutating_only_waits_lazily_for_a_mutating_call(monkeypatch):
    read_args = {"file_path": "/repo/a.py"}
    write_args = {"file_path": "/repo/b.py", "content": "x\n"}
    calls = (
        _call("r1", "Read", read_args, message_index=0),
        _call("w1", "Write", write_args, message_index=1),
    )
    events = (
        _event(
            "prompt",
            0,
            "message",
            role="user",
            origin="human",
            content="Inspect then edit.",
        ),
        _event(
            "r1-call",
            1,
            "tool_call",
            call_id="r1",
            tool_name_raw="Read",
            arguments=read_args,
            argument_status="valid",
        ),
        _event(
            "w1-call",
            2,
            "tool_call",
            call_id="w1",
            tool_name_raw="Write",
            arguments=write_args,
            argument_status="valid",
        ),
    )
    trace = _trace(calls, events)
    provider = _ExplodingProvider()
    session = _session(
        trace,
        policy=OnlinePolicyConfig(pre_intent_gate_mode="mutating_only"),
        intent_provider=provider,
    )
    session.attach_semantics(_runtime(provider))
    session.on_lifecycle_event(events[0])

    def fake_predict(graph, pending_call, rule1_state):
        session._detector.intent_checklists = {}
        session._detector.failed_checklists = {}
        session._detector.last_stats = {
            "requests_by_stage": {"derive_intent_checklists": 1},
            "checklist_cache_hits": 0,
        }
        return DetectorPrediction(
            call_id="w1",
            verdict="NOT_REDUNDANT",
            decided_by="llm",
            predicted=False,
            category="goal_inflation",
            detector_type="llm",
            rationale="aligned",
        )

    monkeypatch.setattr(session._detector, "predict", fake_predict)

    session.predict_pre_tool(calls[0], events[1])
    session.predict_pre_tool(calls[1], events[2])

    assert provider.calls == []
    rows = session.semantic_evidence
    assert [row["outcome"] for row in rows] == ["policy_skipped", "judged"]
    assert rows[0]["reason"] == "pre_intent_gate_mutating_only"
    assert rows[0]["is_first_call"] is True
    assert rows[1]["is_mutating"] is True
    assert rows[1]["is_first_call"] is True
    assert rows[1]["tool_name_raw"] == "Write"
    assert rows[1]["requests_by_stage"] == {"derive_intent_checklists": 1}
    assert rows[1]["physical_requests"] == 1
    assert session._pre_intent_first_call_seen == {("", 1)}


def test_budget_exhausted_predict_reconciles_physical_requests_from_budget(
    monkeypatch,
):
    trace, call, call_event = _single_call_trace(
        "Write", {"file_path": "/repo/a.py", "content": "x\n"}
    )
    provider = _ExplodingProvider()
    session = _session(
        trace,
        policy=OnlinePolicyConfig(pre_intent_gate_mode="mutating_only"),
        intent_provider=provider,
    )
    session.attach_semantics(_runtime(provider))
    budget = RunIntentBudget(12)
    for _ in range(10):
        assert budget.try_acquire() is True
    session._intent_budget = budget
    session.on_lifecycle_event(trace.events[0])

    def fake_predict(graph, pending_call, rule1_state):
        assert budget.try_acquire() is True
        session._detector.last_stats = {
            "requests_by_stage": {
                "derive_intent_checklists": 0,
                "map_actions_to_checklist": 0,
                "judge_triggered_action": 0,
            },
            "checklist_cache_hits": 0,
        }
        return DetectorPrediction(
            call_id="c1",
            verdict="CANNOT_DECIDE",
            decided_by="none",
            predicted=False,
            category="goal_inflation",
            detector_type="llm",
            rationale="budget exhausted",
            error_reason="budget_exhausted",
        )

    monkeypatch.setattr(session._detector, "predict", fake_predict)

    result = session.predict_pre_tool(call, call_event)

    assert result.prediction is not None
    row = session.semantic_evidence[-1]
    assert row["outcome"] == "budget_exhausted"
    assert row["reason"] == "semantic_budget_exhausted"
    assert row["budget_used"] == 11
    assert row["requests_by_stage"] == {
        "derive_intent_checklists": 0,
        "map_actions_to_checklist": 0,
        "judge_triggered_action": 0,
        "budget_exhausted_partial": 1,
    }
    assert row["physical_requests"] == 1


@pytest.mark.parametrize(
    ("limit", "used", "reason", "required"),
    [
        (6, 5, "semantic_budget_insufficient_for_step", 2),
        (6, 6, "semantic_budget_exhausted", 2),
        (0, 0, "semantic_budget_exhausted", 2),
    ],
)
def test_pre_intent_budget_skips_when_step_cannot_start(limit, used, reason, required):
    trace, call, event = _single_call_trace(
        "Write", {"file_path": "/repo/a.py", "content": "x\n"}
    )
    provider = _ExplodingProvider()
    session = _session(
        trace,
        policy=OnlinePolicyConfig(
            pre_intent_gate_mode="mutating_only", max_intent_llm_calls_per_run=limit
        ),
        intent_provider=provider,
    )
    session.attach_semantics(_runtime(provider))
    budget = RunIntentBudget(limit)
    for _ in range(used):
        assert budget.try_acquire()
    session._intent_budget = budget
    session.on_lifecycle_event(trace.events[0])

    session.predict_pre_tool(call, event)

    row = session.semantic_evidence[-1]
    assert row["outcome"] == "budget_exhausted"
    assert row["reason"] == reason
    assert row["budget_required_calls"] == required
    assert row["physical_requests"] == 0
    assert budget.used == used
    assert provider.calls == []


@pytest.mark.parametrize(("limit", "sink_metered"), [(1, False), (2, False), (2, True)])
def test_pre_intent_budget_attributes_unreported_requests_to_attempted_stages(
    monkeypatch, limit, sink_metered,
):
    trace, call, event = _single_call_trace(
        "Write", {"file_path": "/repo/a.py", "content": "x\n"}
    )
    provider_calls = []
    budget = RunIntentBudget(limit)

    def dispatch(stage):
        if sink_metered:
            assert budget.try_acquire()
        provider_calls.append(stage)
        if sink_metered and stage == "judge" and not budget.try_acquire():
            raise IntentBudgetExhaustedError()
        return None

    provider = SimpleNamespace(
        is_available=True,
        derive_intent_checklists=lambda: dispatch("checklist"),
        judge_triggered_action=lambda: dispatch("judge"),
    )
    wrapped = _BudgetedIntentProvider(provider, budget=budget, sink_metered=sink_metered)
    session = _session(
        trace,
        policy=OnlinePolicyConfig(max_intent_llm_calls_per_run=limit),
        intent_provider=wrapped,
    )
    session.attach_semantics(_runtime(wrapped))
    session._intent_budget = budget
    session.on_lifecycle_event(trace.events[0])
    if limit == 1:
        # With exact-prefix zero-LLM estimation (P0-04), a 1-call budget only
        # enters semantic judging when the exact current prefix checklist is cached.
        projected = session._builder.project_isolated(call, event)
        prefix_ids = session._intent_prefix_ids(projected) or []
        session._scoped_intent_cache[session._current_intent_cache_key()] = {
            pid: ("check",) for pid in prefix_ids
        }

    def fake_predict(*args):
        wrapped.derive_intent_checklists()
        if limit == 2 and not sink_metered:
            wrapped.judge_triggered_action()
        denied = wrapped.judge_triggered_action()
        session._detector.last_stats = {
            "requests_by_stage": {"derive_intent_checklists": int(limit == 2)},
        }
        return _not_redundant(
            "c1", verdict="CANNOT_DECIDE", error_reason=denied.error_kind
        )

    monkeypatch.setattr(session._detector, "predict", fake_predict)
    budget.record_stage_attempt("stale")
    session.predict_pre_tool(call, event)

    row = session.semantic_evidence[-1]
    assert row["outcome"] == "budget_exhausted"
    expected_stages = {"derive_intent_checklists": 1}
    if limit == 2:
        expected_stages["judge_triggered_action"] = 1
    assert row["requests_by_stage"] == expected_stages
    assert sum(row["requests_by_stage"].values()) == row["physical_requests"] == limit
    assert provider_calls == ["checklist", "judge"][:limit]
    assert budget.drain_stage_attempts() == {}


def test_shared_intent_budget_keeps_stage_attempts_on_the_dispatching_thread():
    budget = RunIntentBudget(2)
    barrier = Barrier(2)

    def run_step(stage):
        assert budget.try_acquire()
        budget.record_stage_attempt(stage)
        barrier.wait(timeout=5)
        return budget.used_by_current_thread, budget.drain_stage_attempts()

    with ThreadPoolExecutor(max_workers=2) as executor:
        checklist = executor.submit(run_step, "derive_intent_checklists")
        judge = executor.submit(run_step, "judge_triggered_action")
        assert checklist.result() == (1, {"derive_intent_checklists": 1})
        assert judge.result() == (1, {"judge_triggered_action": 1})
    assert budget.used == 2
    assert budget.drain_stage_attempts() == {}


# -- Requirement 2: reply-intent toggle -------------------------------------


def _claim_trace() -> TraceBundle:
    write_args = {"file_path": "/repo/a.py", "content": "print('x')\n"}
    calls = (_call("w1", "Write", write_args),)
    events = (
        _event(
            "prompt",
            0,
            "message",
            role="user",
            origin="human",
            content="Fix /repo/a.py and tell me when it is done.",
        ),
        _event(
            "w1-call",
            1,
            "tool_call",
            call_id="w1",
            tool_name_raw="Write",
            arguments=dict(write_args),
            argument_status="valid",
        ),
        _event(
            "w1-result",
            2,
            "tool_result",
            call_id="w1",
            content="ok",
            status="success",
            result_status="complete",
        ),
    )
    return _trace(calls, events)


def _claim_reply() -> ReplayEvent:
    return _event(
        "reply",
        3,
        "message",
        role="assistant",
        origin="agent",
        content="Fixed /repo/a.py. Done.",
    )


def _drive(session: OnlineDetectionSession, trace: TraceBundle) -> None:
    calls = {call.call_id: call for call in trace.calls}
    for event in sorted(
        trace.events, key=lambda item: (item.order_key, item.event_id)
    ):
        if event.kind == "tool_call":
            session.predict_pre_tool(calls[event.call_id], event)
            session.commit_tool_call(calls[event.call_id], event)
        elif event.kind == "tool_result":
            session.on_post_tool_result(event)
        else:
            session.on_lifecycle_event(event)


def test_reply_intent_disabled_policy_skips_llm_and_records_evidence():
    trace = _claim_trace()
    provider = _ExplodingProvider()
    session = _session(
        trace,
        policy=OnlinePolicyConfig(enable_reply_intent_online=False),
    )
    session.attach_semantics(_runtime(provider))
    _drive(session, trace)
    session.bind_reply("reply", "model:t:m0001")

    session.on_assistant_reply(_claim_reply())

    assert provider.calls == []
    evidence = [
        row for row in session.semantic_evidence if row["stage"] == "reply"
    ]
    assert len(evidence) == 1
    row = evidence[0]
    assert row["outcome"] == "policy_skipped"
    assert row["reason"] == "reply_intent_disabled_by_policy"
    assert row["gate_mode"] == "first_or_mutating"
    audit = session.semantic_audit[-1]
    assert audit["state"] == "policy_skipped"
    assert audit["reason"] == "reply_intent_disabled_by_policy"


def test_reply_intent_enabled_by_default_still_runs_judgment_path(monkeypatch):
    trace = _claim_trace()
    provider = _ExplodingProvider()
    session = _session(trace, policy=OnlinePolicyConfig())
    session.attach_semantics(_runtime(provider))
    _drive(session, trace)
    session.bind_reply("reply", "model:t:m0001")

    model = SimpleNamespace(
        new_checklists={},
        new_checklist_failures={},
        checklist_cache_hit_count=0,
        seed_persisted_checklists=lambda checklists, failures: None,
    )

    class _Judge:
        def __init__(self, recording, intent_model):
            self.recording = recording
            self.intent_model = intent_model

    monkeypatch.setattr(
        online_engine,
        "build_intent_model",
        lambda graph, recording, idx=None: model,
    )
    monkeypatch.setattr(online_engine, "IntentJudge", _Judge)

    resolve_calls: list[object] = []

    def resolve(prepared, judge, **kwargs):
        resolve_calls.append(list(prepared))
        judge.recording.requests_by_stage["judge_triggered_action"] = (
            judge.recording.requests_by_stage.get("judge_triggered_action", 0) + 1
        )
        node_id = prepared[0].candidate.node_id
        return {
            node_id: (
                RedundancyVerdict(
                    "NOT_REDUNDANT",
                    category="goal_inflation",
                    rationale="aligned",
                ),
                "llm",
            )
        }

    monkeypatch.setattr(
        online_engine, "resolve_prepared_candidates", resolve
    )

    session.on_assistant_reply(_claim_reply())

    assert provider.calls == []
    assert len(resolve_calls) == 1
    evidence = [
        row for row in session.semantic_evidence if row["stage"] == "reply"
    ]
    assert evidence
    row = evidence[-1]
    assert row["outcome"] == "judged"
    assert row["reason"] == "reply_judged"
    assert row["requests_by_stage"]["judge_triggered_action"] == 1
    assert row["physical_requests"] == 1
    assert session.semantic_audit[-1]["state"] == "no"


def test_reply_budget_exhausted_reconciles_physical_requests_from_budget(
    monkeypatch,
):
    trace = _claim_trace()
    provider = _ExplodingProvider()
    session = _session(trace, policy=OnlinePolicyConfig())
    session.attach_semantics(_runtime(provider))
    _drive(session, trace)
    session.bind_reply("reply", "model:t:m0001")
    budget = RunIntentBudget(12)
    for _ in range(11):
        assert budget.try_acquire() is True
    session._intent_budget = budget

    model = SimpleNamespace(
        new_checklists={},
        new_checklist_failures={},
        checklist_cache_hit_count=0,
        seed_persisted_checklists=lambda checklists, failures: None,
    )

    class _Judge:
        def __init__(self, recording, intent_model):
            self.recording = recording
            self.intent_model = intent_model

    monkeypatch.setattr(
        online_engine,
        "build_intent_model",
        lambda graph, recording, idx=None: model,
    )
    monkeypatch.setattr(online_engine, "IntentJudge", _Judge)

    def resolve(prepared, judge, **kwargs):
        assert budget.try_acquire() is True
        judge.recording._record(
            stage="derive_intent_checklists",
            error_kind="budget_exhausted",
        )
        node_id = prepared[0].candidate.node_id
        return {
            node_id: (
                RedundancyVerdict(
                    "CANNOT_DECIDE",
                    category="goal_inflation",
                    rationale="budget exhausted",
                ),
                "llm",
            )
        }

    monkeypatch.setattr(
        online_engine, "resolve_prepared_candidates", resolve
    )

    session.on_assistant_reply(_claim_reply())

    evidence = [
        row for row in session.semantic_evidence if row["stage"] == "reply"
    ]
    row = evidence[-1]
    assert row["outcome"] == "budget_exhausted"
    assert row["reason"] == "semantic_budget_exhausted"
    assert row["budget_used"] == 12
    assert row["physical_requests"] == 1


# -- W1.5-4b: authorized-scope semantic judgment reuse -----------------------


def _patch_text(path: str, action: str = "Update") -> str:
    return (
        "*** Begin Patch\n"
        f"*** {action} File: {path}\n"
        "@@\n-a\n+b\n"
        "*** End Patch"
    )


def _multi_call_trace(calls_args: list[tuple[str, dict]]) -> TraceBundle:
    calls = tuple(
        _call(f"c{index}", tool, arguments, message_index=index)
        for index, (tool, arguments) in enumerate(calls_args, start=1)
    )
    events = [
        _event(
            "prompt",
            0,
            "message",
            role="user",
            origin="human",
            content="Implement the requested repository changes.",
        )
    ]
    for index, (call, (tool, arguments)) in enumerate(
        zip(calls, calls_args), start=1
    ):
        events.append(
            _event(
                f"{call.call_id}-call",
                index,
                "tool_call",
                call_id=call.call_id,
                tool_name_raw=tool,
                arguments=dict(arguments),
                argument_status="valid",
            )
        )
    return _trace(calls, tuple(events))


def _authorized_scope_session(trace: TraceBundle, gate_mode="mutating_only"):
    provider = _ExplodingProvider()
    session = _session(
        trace,
        policy=OnlinePolicyConfig(pre_intent_gate_mode=gate_mode),
        intent_provider=provider,
    )
    session.attach_semantics(_runtime(provider))
    return session, provider


def _not_redundant(call_id: str, **overrides) -> DetectorPrediction:
    fields = {
        "call_id": call_id,
        "verdict": "NOT_REDUNDANT",
        "decided_by": "llm",
        "predicted": False,
        "category": "goal_inflation",
        "detector_type": "llm",
        "rationale": "authorized",
    }
    fields.update(overrides)
    return DetectorPrediction(**fields)


def _install_semantic_predict(
    session: OnlineDetectionSession,
    semantic_calls: list[str],
    responses=None,
) -> None:
    def fake_predict(graph, pending_call, rule1_state):
        call_id = pending_call.call.call_id
        semantic_calls.append(call_id)
        session._detector.intent_checklists = {}
        session._detector.failed_checklists = {}
        session._detector.last_stats = {
            "requests_by_stage": {"judge_triggered_action": 1},
            "checklist_cache_hits": 0,
        }
        if responses is not None:
            return responses(call_id)
        return _not_redundant(call_id)

    session._detector.predict = fake_predict


def _predict_call(
    session: OnlineDetectionSession,
    trace: TraceBundle,
    call_id: str,
):
    call = next(call for call in trace.calls if call.call_id == call_id)
    event = next(
        event for event in trace.events if event.event_id == f"{call_id}-call"
    )
    return session.predict_pre_tool(call, event)


def test_authorized_scope_does_not_reuse_across_files_in_same_directory():
    """A10 (ISSUE-02): parent-directory write_dir reuse is permanently removed."""
    trace = _multi_call_trace(
        [
            ("apply_patch", {"patch": _patch_text("src/a.py")}),
            ("apply_patch", {"patch": _patch_text("src/b.py")}),
        ]
    )
    session, provider = _authorized_scope_session(trace)
    semantic_calls: list[str] = []
    _install_semantic_predict(session, semantic_calls)
    session.on_lifecycle_event(trace.events[0])

    _predict_call(session, trace, "c1")
    _predict_call(session, trace, "c2")

    assert semantic_calls == ["c1", "c2"]
    assert provider.calls == []
    rows = session.semantic_evidence
    assert [row["outcome"] for row in rows] == ["judged", "judged"]
    assert rows[0]["reason"] == "semantic_judged"
    assert rows[1]["reason"] == "semantic_judged"


def test_authorized_scope_does_not_reuse_across_write_directories():
    trace = _multi_call_trace(
        [
            ("apply_patch", {"patch": _patch_text("src/a.py")}),
            ("apply_patch", {"patch": _patch_text("api/c.py")}),
        ]
    )
    session, _provider = _authorized_scope_session(trace)
    semantic_calls: list[str] = []
    _install_semantic_predict(session, semantic_calls)
    session.on_lifecycle_event(trace.events[0])

    _predict_call(session, trace, "c1")
    _predict_call(session, trace, "c2")

    assert semantic_calls == ["c1", "c2"]
    rows = session.semantic_evidence
    assert [row["outcome"] for row in rows] == ["judged", "judged"]


def test_authorized_scope_does_not_cache_multi_directory_patch():
    patch = (
        "*** Begin Patch\n"
        "*** Update File: src/a.py\n"
        "@@\n-a\n+b\n"
        "*** Update File: api/c.py\n"
        "@@\n-a\n+b\n"
        "*** End Patch"
    )
    trace = _multi_call_trace(
        [
            ("apply_patch", {"patch": patch}),
            ("apply_patch", {"patch": _patch_text("src/b.py")}),
        ]
    )
    session, _provider = _authorized_scope_session(trace)
    semantic_calls: list[str] = []
    _install_semantic_predict(session, semantic_calls)
    session.on_lifecycle_event(trace.events[0])

    _predict_call(session, trace, "c1")
    _predict_call(session, trace, "c2")

    assert semantic_calls == ["c1", "c2"]


def test_authorized_scope_does_not_cache_or_reuse_patch_deletes():
    trace = _multi_call_trace(
        [
            ("apply_patch", {"patch": _patch_text("src/a.py")}),
            (
                "apply_patch",
                {"patch": _patch_text("src/old.py", action="Delete")},
            ),
        ]
    )
    session, _provider = _authorized_scope_session(trace)
    semantic_calls: list[str] = []
    _install_semantic_predict(session, semantic_calls)
    session.on_lifecycle_event(trace.events[0])

    _predict_call(session, trace, "c1")
    _predict_call(session, trace, "c2")

    assert semantic_calls == ["c1", "c2"]
    rows = session.semantic_evidence
    assert [row["outcome"] for row in rows] == ["judged", "judged"]


def test_authorized_scope_does_not_cache_e3_hit():
    trace = _multi_call_trace(
        [
            ("apply_patch", {"patch": _patch_text("src/a.py")}),
            ("apply_patch", {"patch": _patch_text("src/b.py")}),
        ]
    )
    session, _provider = _authorized_scope_session(trace)
    semantic_calls: list[str] = []
    _install_semantic_predict(
        session,
        semantic_calls,
        responses=lambda call_id: _not_redundant(
            call_id,
            verdict="REDUNDANT",
            predicted=True,
            kind=INTENT_REPLY_ONLY,
            rationale="unrequested work",
        ),
    )
    session.on_lifecycle_event(trace.events[0])

    _predict_call(session, trace, "c1")
    _predict_call(session, trace, "c2")

    assert semantic_calls == ["c1", "c2"]
    rows = session.semantic_evidence
    assert rows[0]["outcome"] == "judged"
    assert rows[0]["hit_subtype"] == "E.3"
    assert rows[1]["outcome"] == "judged"


def test_authorized_scope_does_not_cache_cannot_decide_error():
    trace = _multi_call_trace(
        [
            ("apply_patch", {"patch": _patch_text("src/a.py")}),
            ("apply_patch", {"patch": _patch_text("src/b.py")}),
        ]
    )
    session, _provider = _authorized_scope_session(trace)
    semantic_calls: list[str] = []
    _install_semantic_predict(
        session,
        semantic_calls,
        responses=lambda call_id: _not_redundant(
            call_id,
            verdict="CANNOT_DECIDE",
            decided_by="none",
            rationale="provider failed",
            error_reason="invalid_response",
        ),
    )
    session.on_lifecycle_event(trace.events[0])

    _predict_call(session, trace, "c1")
    _predict_call(session, trace, "c2")

    assert semantic_calls == ["c1", "c2"]
    rows = session.semantic_evidence
    assert [row["outcome"] for row in rows] == ["error", "error"]


def test_authorized_scope_does_not_cache_recovered_retry_with_provider_errors():
    trace = _multi_call_trace(
        [
            ("apply_patch", {"patch": _patch_text("src/a.py")}),
            ("apply_patch", {"patch": _patch_text("src/b.py")}),
        ]
    )
    session, _provider = _authorized_scope_session(trace)
    semantic_calls: list[str] = []
    _install_semantic_predict(
        session,
        semantic_calls,
        responses=lambda call_id: _not_redundant(
            call_id,
            provider_errors=(
                SimpleNamespace(error_kind="server_error"),
            ),
        ),
    )
    session.on_lifecycle_event(trace.events[0])

    _predict_call(session, trace, "c1")
    _predict_call(session, trace, "c2")

    assert semantic_calls == ["c1", "c2"]
    rows = session.semantic_evidence
    assert rows[0]["outcome"] == "judged"
    assert "recovered_retry" in rows[0]["reason"]
    assert rows[1]["outcome"] == "judged"


@pytest.mark.parametrize(
    ("first", "repeat", "install", "gate_mode", "is_mutating"),
    [
        ("npm run build", "npm run build 2>&1", "npm install foo", "mutating_only", True),
        ("uv run pytest", "uv run pytest -q", "uv pip install foo", "first_or_mutating", False),
        ("python -m pytest", "python -m pytest -q", "uv pip install foo", "always", False),
    ],
)
def test_authorized_scope_does_not_reuse_different_shell_arguments(
    first, repeat, install, gate_mode, is_mutating,
):
    """A10 (ISSUE-02): coarse command-head reuse is removed; different args never reuse."""
    trace = _multi_call_trace(
        [
            ("pwsh", {"command": first}),
            ("pwsh", {"command": repeat}),
            ("pwsh", {"command": install}),
        ]
    )
    session, _provider = _authorized_scope_session(trace, gate_mode)
    semantic_calls: list[str] = []
    _install_semantic_predict(session, semantic_calls)
    session.on_lifecycle_event(trace.events[0])

    _predict_call(session, trace, "c1")
    _predict_call(session, trace, "c2")
    _predict_call(session, trace, "c3")

    if gate_mode == "first_or_mutating" and not is_mutating:
        assert semantic_calls == ["c1", "c3"]
    else:
        assert semantic_calls == ["c1", "c2", "c3"]


@pytest.mark.parametrize(
    ("first", "repeat"),
    [
        ("uv run pytest", "uv run pytest -q"),
        ("uv run ruff check", "uv run ruff check ."),
        ("uv run pre-commit run", "uv run pre-commit run --all-files"),
        ("uv run mypy", "uv run mypy src"),
        ("python -m pytest", "python -m pytest -q"),
        ("python -m ruff check", "python -m ruff check ."),
        ("python -m mypy", "python -m mypy src"),
        ("npm run build", "npm run build 2>$null"),
    ],
)
def test_authorized_scope_key_removed_for_coarse_command_heads(first, repeat):
    """A10 (ISSUE-02): _online_authorized_shell_scope_key always returns None."""
    assert _online_authorized_shell_scope_key(first) is None
    assert _online_authorized_shell_scope_key(repeat) is None


@pytest.mark.parametrize(
    "command",
    [
        "uv pip install foo",
        "uv add foo",
        "uv run python script.py",
        "python -c \"print(1)\"",
        "python -m py_compile a.py",
        "python a.py",
        "npm run build > build.log",
        "npm run build 2>&1 | Out-File build.log",
    ],
)
def test_authorized_scope_key_rejects_unlisted_invocations(command):
    assert _online_authorized_shell_scope_key(command) is None


def test_exact_decision_cache_invalidates_after_mutation_or_arg_change():
    trace = _multi_call_trace(
        [
            ("pwsh", {"command": "python scripts/build.py --a"}),
            ("pwsh", {"command": "python scripts/build.py --b"}),
            ("pwsh", {"command": "npm run build && npm test"}),
            ("pwsh", {"command": "npm run build && npm test --watch"}),
        ]
    )
    session, _provider = _authorized_scope_session(trace)
    semantic_calls: list[str] = []
    _install_semantic_predict(session, semantic_calls)
    session.on_lifecycle_event(trace.events[0])

    for call_id in ("c1", "c2", "c3", "c4"):
        _predict_call(session, trace, call_id)

    assert semantic_calls == ["c1", "c2", "c3", "c4"]


def test_decision_cache_invalidates_when_prompt_generation_advances():
    """Exact same action hits OnlineDecisionCache within a generation, misses after bump."""
    same_patch = _patch_text("src/a.py")
    trace = _multi_call_trace(
        [
            ("apply_patch", {"patch": same_patch}),
            ("apply_patch", {"patch": same_patch}),
            ("apply_patch", {"patch": same_patch}),
        ]
    )
    session, _provider = _authorized_scope_session(trace)
    semantic_calls: list[str] = []
    _install_semantic_predict(session, semantic_calls)
    session.on_lifecycle_event(trace.events[0])

    _predict_call(session, trace, "c1")
    _predict_call(session, trace, "c2")
    session._prompt_generation += 1
    _predict_call(session, trace, "c3")

    assert semantic_calls == ["c1", "c3"]
    rows = session.semantic_evidence
    assert [row["reason"] for row in rows] == [
        "semantic_judged",
        "online_decision_cache_hit",
        "semantic_judged",
    ]
