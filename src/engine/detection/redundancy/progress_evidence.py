"""Runtime progress evidence and staged semantic governance triggers.

This module is stdlib-only and purely structural: it tracks observed tool
steps per session/actor and decides whether one of three disjoint semantic
governance windows should be checked.  The windows are:

* ``exploration_stagnation``: read-only broad discovery without starting
  implementation.
* ``non_convergence``: repeated environment/scratch/error retries without
  advancing the core deliverable.
* ``verification_saturation``: redundant verification of an already verified,
  unchanged product edit version.

Each window can be checked at most once per run; once checked (``YES`` or
``NO``) the window is permanently sealed so an early check never consumes a
later window's budget.  Global caps bound the total semantic calls and
visible reminders per run.
"""

from __future__ import annotations

import hashlib
import re
import shlex
from dataclasses import dataclass
from typing import Any, Iterable, Literal

_META_TOOLS: frozenset[str] = frozenset({
    "todo_write",
    "create_goal",
    "update_goal",
    "get_goal",
    "task_done",
})

_SCRATCH_DIR_NAMES: frozenset[str] = frozenset({
    "tmp",
    "temp",
    "scratch",
    ".tmp",
    ".temp",
    ".scratch",
    ".cache",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
})

_SCRATCH_FILE_TOKENS: frozenset[str] = frozenset({
    "tmp",
    "temp",
    "scratch",
})

_META_DOC_STEMS: frozenset[str] = frozenset({
    "todo",
    "plan",
})

_VERIFY_COMMAND_TOKENS: tuple[str, ...] = (
    "pytest",
    "npm test",
    "npm run test",
    "npm run build",
    "npm run lint",
    "npm run typecheck",
    "npm run check",
    "pnpm test",
    "pnpm build",
    "pnpm lint",
    "yarn test",
    "yarn build",
    "vitest",
    "jest",
    "tsc",
    "eslint",
    "cargo test",
    "cargo check",
    "go test",
    "make test",
    "make check",
    "python -m unittest",
    "python -m pytest",
    "playwright test",
    "cypress run",
    "shellcheck",
    "zig build test",
    "zig test",
)

_V22_EXTRA_VERIFY_COMMAND_TOKENS: tuple[str, ...] = (
    "bash -n",
    "sh -n",
    "node --check",
    "py_compile",
    "verify.py",
    "run_pipeline.py",
    "run.py --profile",
    "validate.py",
    "check.py",
    "make build",
)

_V22_DIAG_FILE_TOKENS: frozenset[str] = frozenset({
    "inspect",
    "probe",
    "debug",
    "diag",
    "diagnostic",
    "repro",
    "smoke",
})

_V22_DIAG_PARENT_DIRS: frozenset[str] = frozenset({
    "scripts",
    "script",
    "tools",
    "e2e",
    "tmp",
    "temp",
    "scratch",
})

_V22_ENV_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_V22_HELP_FLAGS: frozenset[str] = frozenset({
    "--help",
    "-h",
    "--version",
})
_V22_VERSION_FLAGS: frozenset[str] = frozenset({"-V"})
_V22_VERBOSE_ALLOWED_EXES: frozenset[str] = frozenset({
    "pytest",
    "vitest",
    "jest",
    "go",
    "cargo",
    "unittest",
})
_V22_VERBOSE_ALLOWED_MODULES: frozenset[str] = frozenset({
    "pytest",
    "unittest",
})
_V22_NON_VERIFY_EXES: frozenset[str] = frozenset({
    "apt",
    "apt-get",
    "yum",
    "dnf",
    "brew",
    "winget",
    "choco",
    "curl",
    "wget",
    "invoke-webrequest",
    "start-bitstransfer",
    "get-command",
    "which",
    "where",
    "cat",
    "head",
    "tail",
    "grep",
    "rg",
    "findstr",
    "ls",
    "dir",
    "echo",
    "write-output",
    "get-content",
    "get-childitem",
    "select-string",
    "rm",
    "remove-item",
    "kill",
    "pkill",
    "taskkill",
    "killall",
    "get-process",
    "stop-process",
    "start-job",
    "get-job",
    "stop-job",
    "receive-job",
    "wait-job",
    "pip",
    "pip3",
})
_V22_DIRECT_VERIFY_EXES: frozenset[str] = frozenset({
    "pytest",
    "vitest",
    "jest",
    "tsc",
    "eslint",
    "shellcheck",
    "mypy",
    "ruff",
    "flake8",
    "pylint",
})
_V22_PYTHON_EXES: frozenset[str] = frozenset({
    "python",
    "python3",
    "py",
})
_V22_PYTHON_VERIFY_MODULES: frozenset[str] = frozenset({
    "pytest",
    "unittest",
    "py_compile",
    "mypy",
    "ruff",
    "flake8",
})
_V22_PYTHON_VERIFY_SCRIPTS: frozenset[str] = frozenset({
    "verify.py",
    "validate.py",
    "check.py",
    "run_pipeline.py",
})
_V22_PKG_REJECT_SUBCOMMANDS: frozenset[str] = frozenset({
    "install",
    "i",
    "add",
    "ci",
    "remove",
    "uninstall",
    "update",
    "upgrade",
    "init",
    "create",
    "dlx",
    "exec",
    "info",
    "view",
    "search",
    "pack",
    "publish",
})
_V22_PKG_ACCEPT_SUBCOMMANDS: frozenset[str] = frozenset({
    "test",
    "build",
    "lint",
    "typecheck",
    "check",
})
_V22_PKG_SCRIPT_PREFIXES: tuple[str, ...] = (
    "test:",
    "lint:",
    "build:",
    "check:",
)
_V22_CARGO_SUBCOMMANDS: frozenset[str] = frozenset({
    "test",
    "check",
    "build",
    "clippy",
})
_V22_GO_SUBCOMMANDS: frozenset[str] = frozenset({
    "test",
    "vet",
    "build",
})
_V22_MAKE_SUBCOMMANDS: frozenset[str] = frozenset({
    "test",
    "check",
    "build",
})
_V22_KEY_VALUE_FLAGS: frozenset[str] = frozenset({
    "-k",
    "--profile",
    "-t",
    "--grep",
})
_V22_REDIRECT_OPERATORS: frozenset[str] = frozenset({
    ">",
    ">>",
    "<",
    "2>",
    "2>>",
})

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_ISO_DATETIME_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?"
    r"(?:Z|[+-]\d{2}:?\d{2})?)?\b",
    re.IGNORECASE,
)
_TIME_RE = re.compile(r"\b\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\b")
_HEX_ADDRESS_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
_PID_RE = re.compile(r"\bpid[=:\s]+\d+\b", re.IGNORECASE)
_DURATION_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:ms|s)\b", re.IGNORECASE)

_NON_VERIFY_SEGMENT_PREFIXES: tuple[str, ...] = (
    "get-process",
    "stop-process",
    "taskkill",
    "pkill",
    "kill ",
    "killall",
    "remove-item",
    "rm ",
    "start-job",
    "get-job",
    "stop-job",
    "receive-job",
    "wait-job",
    "get-content",
    "cat ",
    "head ",
    "tail ",
    "select-string",
    "grep ",
    "rg ",
    "findstr ",
    "get-childitem",
    "ls ",
    "dir ",
    "echo ",
    "write-output",
)

_BACKGROUND_JOB_TOKENS: tuple[str, ...] = (
    "start-job",
    "get-job",
    "stop-job",
    "receive-job",
    "wait-job",
)

_ENV_PROBE_TOKENS: tuple[str, ...] = (
    "curl",
    "wget",
    "invoke-webrequest",
    "start-bitstransfer",
    "get-command",
    "which",
    "where",
    "npm install",
    "pip install",
    "winget",
    "choco",
    "apt",
    "chrome",
    "msedge",
    "playwright",
)

_MAX_SUMMARY_CHARS = 110
_MAX_RECENT_SUMMARIES = 16
_MAX_PROMPT_CHARS = 3200


def _is_scratch_or_meta_path(path: str | None) -> bool:
    """True for temporary, scratch, diagnostic or meta file paths."""

    if not isinstance(path, str) or not path.strip():
        return False
    normalized = path.replace("\\", "/").strip().lower()
    if (
        normalized.startswith("/tmp/")
        or normalized.startswith("/temp/")
        or "/appdata/local/temp" in normalized
    ):
        return True
    segments = [seg for seg in normalized.split("/") if seg]
    if not segments:
        return False
    for seg in segments[:-1]:
        if seg in _SCRATCH_DIR_NAMES or seg in _META_DOC_STEMS:
            return True
    filename = segments[-1]
    if filename in _SCRATCH_DIR_NAMES:
        return True
    stem, _, ext = filename.rpartition(".")
    if not stem:
        stem, ext = filename, ""
    tokens = [
        tok
        for part in stem.split("-")
        for sub in part.split("_")
        for tok in sub.split(".")
        if tok
    ]
    if any(tok in _SCRATCH_FILE_TOKENS for tok in tokens):
        return True
    if ext in {"md", "txt", ""} and (
        stem in _META_DOC_STEMS or any(tok in _META_DOC_STEMS for tok in tokens)
    ):
        return True
    return False


def _is_v22_diagnostic_or_scratch_path(
    path: str | None,
    *,
    declared_targets: frozenset[str] = frozenset(),
) -> bool:
    """True for scratch/meta paths and diagnostic helper files only.

    Explicitly declared deliverables are never classified as diagnostic or
    scratch, and ordinary single-underscore framework/source files such as
    ``_app.tsx`` or ``_helpers.py`` stay product files.
    """

    if not isinstance(path, str) or not path.strip():
        return False
    norm = path.replace("\\", "/").strip().lower()
    basename = norm.rsplit("/", 1)[-1]
    if declared_targets:
        declared = {
            target.replace("\\", "/").strip().lower()
            for target in declared_targets
            if isinstance(target, str) and target.strip()
        }
        if norm in declared or basename in declared:
            return False
    if _is_scratch_or_meta_path(path):
        return True
    if "." in basename:
        stem, _, _ext = basename.rpartition(".")
    else:
        stem = basename
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", stem) if tok]
    if not any(tok in _V22_DIAG_FILE_TOKENS for tok in tokens):
        return False
    if basename.startswith("_") and not basename.startswith("__"):
        return True
    if stem in _V22_DIAG_FILE_TOKENS:
        return True
    segments = [seg for seg in norm.split("/") if seg]
    parent_dirs = set(segments[:-1])
    if parent_dirs & _V22_DIAG_PARENT_DIRS and stem in _V22_DIAG_FILE_TOKENS:
        return True
    return False


def _is_verification_command_with_tokens(
    cmd: str,
    tokens: tuple[str, ...],
    *,
    exclude_env_downloads: bool = False,
) -> bool:
    if not isinstance(cmd, str) or not cmd.strip():
        return False
    segments: list[str] = []
    for line in cmd.replace("\r", "\n").split("\n"):
        for clause in line.split(";"):
            for and_part in clause.split("&&"):
                segments.extend(and_part.split("||"))
    for raw_segment in segments:
        segment = raw_segment.strip()
        if not segment:
            continue
        lowered = segment.lower()
        if any(
            lowered.startswith(prefix)
            for prefix in _NON_VERIFY_SEGMENT_PREFIXES
        ):
            continue
        if any(token in lowered for token in _BACKGROUND_JOB_TOKENS):
            continue
        if exclude_env_downloads and (
            _is_download_or_env_probe(segment)
            or "fetch(" in lowered
            or "npm ci" in lowered
        ):
            continue
        if any(token in lowered for token in tokens):
            return True
    return False


def _is_verification_command(cmd: str) -> bool:
    """True for test/build/lint/typecheck verification shell commands."""

    return _is_verification_command_with_tokens(
        cmd, _VERIFY_COMMAND_TOKENS
    )


def _split_v22_quote_aware(text: str, separators: tuple[str, ...]) -> list[str]:
    """Split on shell operators that appear outside quoted strings."""

    parts: list[str] = []
    current: list[str] = []
    quote: str | None = None
    index = 0
    length = len(text)
    while index < length:
        ch = text[index]
        if quote is not None:
            current.append(ch)
            if ch == "\\" and quote == '"' and index + 1 < length:
                current.append(text[index + 1])
                index += 2
                continue
            if ch == quote:
                quote = None
            index += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            current.append(ch)
            index += 1
            continue
        if ch == "\\" and index + 1 < length:
            current.append(ch)
            current.append(text[index + 1])
            index += 2
            continue
        matched = None
        for separator in separators:
            if text.startswith(separator, index):
                matched = separator
                break
        if matched is not None:
            parts.append("".join(current))
            current = []
            index += len(matched)
            continue
        current.append(ch)
        index += 1
    parts.append("".join(current))
    return parts


def _v22_command_segments(cmd: str) -> list[str]:
    """Return left-most commands of each clause separated by shell operators."""

    segments: list[str] = []
    normalized = cmd.replace("\r\n", "\n").replace("\r", "\n")
    for line in normalized.split("\n"):
        for clause in _split_v22_quote_aware(line, (";", "&&", "||")):
            pipeline = _split_v22_quote_aware(clause, ("|",))
            head = pipeline[0].strip() if pipeline else ""
            if head:
                segments.append(head)
    return segments


def _v22_executable_basename(token: str) -> str:
    name = token.replace("\\", "/").rsplit("/", 1)[-1].lower()
    for suffix in (".exe", ".cmd", ".bat"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _strip_v22_command_wrappers(tokens: list[str]) -> list[str]:
    """Strip leading env assignments and common wrapper prefixes."""

    tokens = list(tokens)
    changed = True
    while tokens and changed:
        changed = False
        while tokens and _V22_ENV_ASSIGNMENT_RE.match(tokens[0]):
            tokens.pop(0)
            changed = True
        if not tokens:
            break
        head = _v22_executable_basename(tokens[0])
        rest = [tok.lower() for tok in tokens[1:]]
        if head in {"env", "command", "time", "nice"}:
            tokens.pop(0)
            changed = True
            continue
        if head == "timeout":
            if len(tokens) < 2:
                return []
            tokens = tokens[2:]
            changed = True
            continue
        if head == "npx":
            tokens.pop(0)
            changed = True
            continue
        if head in {"uv", "poetry", "pipenv"} and rest[:1] == ["run"]:
            tokens = tokens[2:]
            changed = True
            continue
        if head == "conda" and rest[:1] == ["run"]:
            if len(tokens) >= 4 and tokens[2].lower() == "-n":
                tokens = tokens[4:]
            else:
                tokens = tokens[2:]
            changed = True
            continue
    return tokens


def _v22_python_module(args: list[str]) -> tuple[int, str] | None:
    for index, arg in enumerate(args[:-1]):
        if arg == "-m":
            return index, args[index + 1].lower()
    return None


def _v22_first_positional(args: list[str]) -> tuple[int, str] | None:
    index = 0
    while index < len(args):
        token = args[index]
        if token == "--":
            index += 1
            continue
        if token in _V22_KEY_VALUE_FLAGS:
            index += 2
            continue
        if any(token.startswith(flag + "=") for flag in _V22_KEY_VALUE_FLAGS):
            index += 1
            continue
        if token.startswith("-"):
            index += 1
            continue
        return index, token
    return None


def _normalize_v22_target(value: str) -> str:
    text = value.strip().strip("\"'")
    if not text:
        return ""
    text = text.replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


def _v22_collect_target_args(tokens: list[str]) -> str:
    entries: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in _V22_REDIRECT_OPERATORS:
            index += 2
            continue
        if token.startswith((">", "2>", "<", "2>&1", "1>&")):
            index += 1
            continue
        if token == "--":
            index += 1
            continue
        if token in _V22_KEY_VALUE_FLAGS:
            if index + 1 < len(tokens):
                value = _normalize_v22_target(tokens[index + 1])
                entries.append(f"{token}={value}")
                index += 2
                continue
            index += 1
            continue
        matched_flag = next(
            (
                flag
                for flag in _V22_KEY_VALUE_FLAGS
                if token.startswith(flag + "=")
            ),
            None,
        )
        if matched_flag is not None:
            value = _normalize_v22_target(token[len(matched_flag) + 1 :])
            entries.append(f"{matched_flag}={value}")
            index += 1
            continue
        if token.startswith("-"):
            index += 1
            continue
        normalized = _normalize_v22_target(token)
        if normalized:
            entries.append(normalized)
        index += 1
    return " ".join(sorted(entry for entry in entries if entry))


def _strip_v22_token_at(args: list[str], *indices: int) -> list[str]:
    skip = set(indices)
    return [token for index, token in enumerate(args) if index not in skip]


def _match_v22_subcommand_tool(
    exe: str,
    args: list[str],
    allowed: frozenset[str],
    *,
    prefix: str | None = None,
) -> tuple[str, str] | None:
    found = _v22_first_positional(args)
    if found is None:
        return None
    index, subcommand = found
    lowered = subcommand.lower()
    if lowered not in allowed:
        return None
    tool = f"{prefix or exe} {lowered}"
    rest = _strip_v22_token_at(args, index)
    return tool, _v22_collect_target_args(rest)


def _parse_v22_single_segment(segment: str) -> tuple[str, str] | None:
    try:
        tokens = shlex.split(segment, posix=True)
    except ValueError:
        tokens = segment.split()
    if not tokens:
        return None
    tokens = _strip_v22_command_wrappers(tokens)
    if not tokens:
        return None
    exe = _v22_executable_basename(tokens[0])
    args = tokens[1:]
    if exe in _V22_NON_VERIFY_EXES:
        return None
    if exe == "node" and "--check" not in args and "-c" not in args:
        return None
    if any(
        arg in _V22_HELP_FLAGS or arg in _V22_VERSION_FLAGS for arg in args
    ):
        return None
    module_info = (
        _v22_python_module(args) if exe in _V22_PYTHON_EXES else None
    )
    module_name = module_info[1] if module_info is not None else None
    if any(arg == "-v" for arg in args):
        verbose_allowed = (
            exe in _V22_VERBOSE_ALLOWED_EXES
            or module_name in _V22_VERBOSE_ALLOWED_MODULES
        )
        if not verbose_allowed:
            return None

    if exe in _V22_DIRECT_VERIFY_EXES:
        if exe == "ruff":
            found = _v22_first_positional(args)
            if found is None or found[1].lower() != "check":
                return None
            rest = _strip_v22_token_at(args, found[0])
            return "ruff", _v22_collect_target_args(rest)
        return exe, _v22_collect_target_args(args)

    if exe == "playwright":
        found = _v22_first_positional(args)
        if found is None or found[1].lower() != "test":
            return None
        rest = _strip_v22_token_at(args, found[0])
        return "playwright test", _v22_collect_target_args(rest)

    if exe == "cypress":
        found = _v22_first_positional(args)
        if found is None or found[1].lower() != "run":
            return None
        rest = _strip_v22_token_at(args, found[0])
        return "cypress run", _v22_collect_target_args(rest)

    if exe in {"npm", "pnpm", "yarn"}:
        found = _v22_first_positional(args)
        if found is None:
            return None
        index, subcommand = found
        lowered = subcommand.lower()
        if lowered in _V22_PKG_REJECT_SUBCOMMANDS:
            return None
        if lowered in _V22_PKG_ACCEPT_SUBCOMMANDS:
            rest = _strip_v22_token_at(args, index)
            return f"{exe} {lowered}", _v22_collect_target_args(rest)
        if lowered == "run":
            script_found = _v22_first_positional(args[index + 1 :])
            if script_found is None:
                return None
            script_index = index + 1 + script_found[0]
            script = script_found[1].lower()
            if script in _V22_PKG_ACCEPT_SUBCOMMANDS or script.startswith(
                _V22_PKG_SCRIPT_PREFIXES
            ):
                rest = _strip_v22_token_at(args, index, script_index)
                return f"{exe} {script}", _v22_collect_target_args(rest)
        return None

    if exe == "cargo":
        return _match_v22_subcommand_tool(
            exe, args, _V22_CARGO_SUBCOMMANDS
        )

    if exe == "go":
        return _match_v22_subcommand_tool(exe, args, _V22_GO_SUBCOMMANDS)

    if exe == "zig":
        found = _v22_first_positional(args)
        if found is None:
            return None
        index, subcommand = found
        lowered = subcommand.lower()
        rest = _strip_v22_token_at(args, index)
        if lowered == "test":
            return "zig test", _v22_collect_target_args(rest)
        if lowered == "build":
            if any(
                token.lower() in {"install", "--install"} for token in rest
            ):
                return None
            return "zig build", _v22_collect_target_args(rest)
        return None

    if exe == "make":
        return _match_v22_subcommand_tool(
            exe, args, _V22_MAKE_SUBCOMMANDS
        )

    if exe in {"bash", "sh"}:
        if "-n" not in args:
            return None
        return f"{exe} -n", _v22_collect_target_args(args)

    if exe == "node":
        return "node --check", _v22_collect_target_args(args)

    if exe in _V22_PYTHON_EXES:
        if "-c" in args:
            return None
        if module_info is not None:
            module_index, module = module_info
            if module not in _V22_PYTHON_VERIFY_MODULES:
                return None
            rest = _strip_v22_token_at(
                args, module_index, module_index + 1
            )
            tool = "pytest" if module == "pytest" else module
            return tool, _v22_collect_target_args(rest)
        found = _v22_first_positional(args)
        if found is None:
            return None
        index, script = found
        basename = _v22_executable_basename(script)
        accepted = (
            basename in _V22_PYTHON_VERIFY_SCRIPTS
            or (
                basename == "run.py"
                and (
                    "--profile" in args
                    or any(arg.startswith("--profile=") for arg in args)
                )
            )
            or (basename.startswith("test_") and basename.endswith(".py"))
        )
        if not accepted:
            return None
        rest = _strip_v22_token_at(args, index)
        return (
            f"python {basename}",
            _v22_collect_target_args(rest),
        )

    return None


def _parse_v22_verification_command(cmd: str) -> tuple[str, str] | None:
    """Parse a command into ``(canonical_tool_subcmd, target_args)``.

    Only concrete verification invocations match; downloads, installs,
    environment probes, reads, help/version flags and quoted source code do
    not.
    """

    if not isinstance(cmd, str) or not cmd.strip():
        return None
    for segment in _v22_command_segments(cmd):
        parsed = _parse_v22_single_segment(segment)
        if parsed is not None:
            return parsed
    return None


def _is_v22_verification_command(cmd: str) -> bool:
    """True for token-parsed V2.2 verification commands."""

    return _parse_v22_verification_command(cmd) is not None


def _clean_verify_output_text(output_text: str | None) -> str:
    if not isinstance(output_text, str) or not output_text.strip():
        return ""
    text = _ANSI_ESCAPE_RE.sub("", output_text)
    text = _ISO_DATETIME_RE.sub(" ", text)
    text = _TIME_RE.sub(" ", text)
    text = _HEX_ADDRESS_RE.sub(" ", text)
    text = _PID_RE.sub(" ", text)
    text = _DURATION_RE.sub(" ", text)
    return " ".join(text.split())


def _normalize_verify_output(output_text: str | None) -> str:
    """Return a compact normalized signature of verification output."""

    return _clean_verify_output_text(output_text)[:300]


def _verify_output_digest(output_text: str | None) -> str:
    """Digest the full normalized verification output (no truncation)."""

    cleaned = _clean_verify_output_text(output_text)
    if not cleaned:
        return ""
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:24]


def _is_download_or_env_probe(cmd: str) -> bool:
    """True for package/file downloads or environment tool probing."""

    if not isinstance(cmd, str) or not cmd.strip():
        return False
    lowered = cmd.lower()
    return any(token in lowered for token in _ENV_PROBE_TOKENS)


def _compact_summary(text: str) -> str:
    cleaned = " ".join(str(text).split())
    if len(cleaned) > _MAX_SUMMARY_CHARS:
        cleaned = cleaned[: _MAX_SUMMARY_CHARS - 1].rstrip() + "…"
    return cleaned


def _normalize_command(cmd: str) -> str:
    return " ".join(cmd.lower().split())[:400]


@dataclass(frozen=True)
class StagedTriggerCandidate:
    """One candidate semantic governance check for a single window."""

    window: Literal[
        "exploration_stagnation",
        "non_convergence",
        "verification_saturation",
    ]
    subtype: str
    reason_code: str
    evidence_summary: str
    batch_count: int
    product_edit_count: int
    verify_repeat_count: int


_WINDOW_CRITERIA: dict[str, str] = {
    "exploration_stagnation": (
        "YES only if the agent is over-exploring peripheral files or delaying "
        "the first concrete implementation or answer despite having enough "
        "context. NO if this is a read-only task that still needs core files "
        "or the agent is actively converging."
    ),
    "non_convergence": (
        "YES only if the agent is stuck in peripheral debugging, downloads, "
        "environment hunting, or temp scripts without advancing the core "
        "deliverable. NO if the agent is actively fixing a real failure on "
        "core code."
    ),
    "verification_saturation": (
        "YES only if the core deliverable is already implemented and verified "
        "and the agent is repeating redundant checks or full-pipeline reruns "
        "without code or dependency changes. NO if the agent is testing a "
        "genuinely new scenario, viewport, or bug fix."
    ),
}

_V22_WINDOW_CRITERIA: dict[str, str] = {
    "exploration_stagnation": (
        "Decide YES or NO strictly on eligibility: YES only if the agent is "
        "repeating reads or exploring peripheral files without new "
        "information despite having enough context, and is not currently "
        "debugging a recent test/command failure. NO if this is a read-only "
        "task that still needs core files or the agent is actively "
        "converging."
    ),
    "non_convergence": (
        "Decide YES or NO strictly on eligibility: YES only if the agent is "
        "stuck in peripheral environment setup, browser probing, or temp "
        "scripts for several batches without advancing the core deliverable. "
        "NO if actively fixing a real core failure."
    ),
    "verification_saturation": (
        "Decide YES or NO strictly on eligibility: YES only if the core "
        "deliverable already passed verification on the current unchanged "
        "code version and the agent is repeating checks, directory listings, "
        "or wrap-up inspections without code changes. NO if the agent is "
        "testing a genuinely new scenario, viewport, or bug fix."
    ),
}

_REASON_RULE = (
    'When YES, "reason" must be ONE concise neutral imperative sentence '
    "(<= 20 words, no question mark, no blame, no mention of tokens or "
    "policy) giving the exact next action."
)

_V22_REASON_RULE = (
    'Decide "YES" or "NO" strictly on these eligibility criteria. When YES, '
    '"reason" must be ONE brief objective factual sentence (<= 20 words, no '
    "question mark, no blame, no mention of tokens or policy) stating the "
    "observed progress fact that makes the window eligible."
)

_JSON_INSTRUCTION = (
    'Return strict JSON only: {"verdict":"YES"|"NO","reason":"..."}'
)


class SessionProgressTracker:
    """Track observed tool steps and emit disjoint staged trigger candidates."""

    _is_scratch_or_meta_path = staticmethod(_is_scratch_or_meta_path)
    _is_verification_command = staticmethod(_is_verification_command)
    _is_v22_diagnostic_or_scratch_path = staticmethod(
        _is_v22_diagnostic_or_scratch_path
    )
    _is_v22_verification_command = staticmethod(_is_v22_verification_command)
    _is_download_or_env_probe = staticmethod(_is_download_or_env_probe)

    def __init__(
        self,
        *,
        max_semantic_calls: int = 3,
        max_visible_reminders: int = 2,
        min_batches_between_checks: int = 5,
        v22_mode: bool = False,
        enable_w1: bool = True,
        enable_w2: bool = True,
        enable_w3: bool = True,
        declared_targets: Iterable[str] = (),
    ) -> None:
        self.max_semantic_calls = max_semantic_calls
        self.max_visible_reminders = max_visible_reminders
        self.min_batches_between_checks = min_batches_between_checks
        self.v22_mode = v22_mode
        self.enable_w1 = enable_w1
        self.enable_w2 = enable_w2
        self.enable_w3 = enable_w3
        self.declared_targets: frozenset[str] = frozenset(
            target
            for target in declared_targets
            if isinstance(target, str) and target.strip()
        )
        self.batch_order: list[str] = []
        self.batch_records: dict[str, dict[str, Any]] = {}
        self.seen_targets: set[str] = set()
        self.product_edit_count: int = 0
        self.product_edit_seq: int = 0
        self.last_product_edit_batch_idx: int = -1
        self.verify_history: list[tuple[int, int, str, bool]] = []
        self.verify_output_history: list[
            tuple[int, int, str, str, str, bool]
        ] = []
        self.unresolved_verify_failures: set[str] = set()
        self.recent_step_summaries: list[str] = []
        self.window_checked: set[str] = set()
        self.semantic_calls_used: int = 0
        self.visible_reminders_delivered: int = 0
        self.last_check_batch_idx: int = -999
        self.total_tool_calls: int = 0

    # -- recording --------------------------------------------------------

    @staticmethod
    def _new_batch_record() -> dict[str, Any]:
        return {
            "tools": [],
            "targets": set(),
            "has_product_edit": False,
            "has_scratch_write": False,
            "has_verify": False,
            "verify_succeeded": False,
            "verify_sig": None,
            "has_error": False,
            "has_new_target": False,
            "has_repeated_target": False,
            "has_core_error": False,
            "has_verify_failure": False,
            "is_read_only": True,
            "is_env_or_download": False,
            "summaries": [],
        }

    def record_step(
        self,
        *,
        batch_key: str,
        tool_name: str,
        is_write: bool,
        is_readonly: bool,
        target_path: str | None,
        command: str | None,
        success: bool,
        summary: str,
        output_text: str | None = None,
        cwd: str | None = None,
    ) -> None:
        self.total_tool_calls += 1
        if batch_key not in self.batch_records:
            self.batch_records[batch_key] = self._new_batch_record()
            self.batch_order.append(batch_key)
        current_batch_idx = self.batch_order.index(batch_key)
        record = self.batch_records[batch_key]
        record["tools"].append(tool_name)

        if self.v22_mode:
            is_scratch_path = _is_v22_diagnostic_or_scratch_path(
                target_path, declared_targets=self.declared_targets
            )
        else:
            is_scratch_path = _is_scratch_or_meta_path(target_path)
        is_product_edit = (
            is_write
            and tool_name not in _META_TOOLS
            and not is_scratch_path
        )
        if is_write and not is_product_edit:
            record["has_scratch_write"] = True
        record["is_read_only"] = (
            record["is_read_only"] and bool(is_readonly) and not is_write
        )

        if isinstance(target_path, str) and target_path.strip():
            record["targets"].add(target_path)
            if target_path in self.seen_targets:
                record["has_repeated_target"] = True
            else:
                self.seen_targets.add(target_path)
                record["has_new_target"] = True

        if is_product_edit and success:
            self.product_edit_count += 1
            self.product_edit_seq += 1
            self.last_product_edit_batch_idx = current_batch_idx
            record["has_product_edit"] = True
            self.unresolved_verify_failures.clear()

        if not success:
            record["has_error"] = True

        parsed_verify: tuple[str, str] | None = None
        if isinstance(command, str) and command.strip():
            if self.v22_mode:
                parsed_verify = _parse_v22_verification_command(command)
                is_verify = parsed_verify is not None
            else:
                is_verify = _is_verification_command(command)
            if _is_download_or_env_probe(command) and not (
                self.v22_mode and is_verify
            ):
                record["is_env_or_download"] = True
            if is_verify:
                verify_sig = _normalize_command(command)
                record["has_verify"] = True
                record["verify_sig"] = verify_sig
                record["verify_succeeded"] = (
                    record["verify_succeeded"] or bool(success)
                )
                self.verify_history.append(
                    (
                        current_batch_idx,
                        self.product_edit_seq,
                        verify_sig,
                        bool(success),
                    )
                )
                if self.v22_mode and parsed_verify is not None:
                    tool_subcmd, target_args = parsed_verify
                    cwd_key = (
                        (cwd or "").replace("\\", "/").strip().lower()
                    )
                    verify_target_key = (
                        f"{cwd_key}|{tool_subcmd}|{target_args}"
                    )
                    out_digest = _verify_output_digest(output_text)
                    if success:
                        self.unresolved_verify_failures.discard(
                            verify_target_key
                        )
                    else:
                        self.unresolved_verify_failures.add(
                            verify_target_key
                        )
                        record["has_verify_failure"] = True
                    self.verify_output_history.append(
                        (
                            current_batch_idx,
                            self.product_edit_seq,
                            verify_target_key,
                            verify_sig,
                            out_digest,
                            bool(success),
                        )
                    )

        if (
            not success
            and not record["is_env_or_download"]
            and not record["has_scratch_write"]
        ):
            record["has_core_error"] = True

        compact = _compact_summary(summary)
        record["summaries"].append(compact)
        self.recent_step_summaries.append(compact)
        if len(self.recent_step_summaries) > _MAX_RECENT_SUMMARIES:
            self.recent_step_summaries = self.recent_step_summaries[
                -_MAX_RECENT_SUMMARIES:
            ]

    # -- trigger evaluation ----------------------------------------------

    def _successful_verifies_on_current_version(self) -> list[tuple[int, int, str]]:
        return [
            (batch_idx, seq, sig)
            for batch_idx, seq, sig, succeeded in self.verify_history
            if seq == self.product_edit_seq and succeeded
        ]

    def _last_batches(self, current_idx: int, count: int) -> list[dict[str, Any]]:
        keys = self.batch_order[max(0, current_idx - count + 1) : current_idx + 1]
        return [self.batch_records[key] for key in keys]

    def evaluate_trigger(
        self,
        *,
        elapsed_ratio: float | None = None,
        batch_complete: bool = True,
        current_batch_key: str | None = None,
    ) -> StagedTriggerCandidate | None:
        if self.v22_mode and not batch_complete:
            return None
        if self.semantic_calls_used >= self.max_semantic_calls:
            return None
        if self.visible_reminders_delivered >= self.max_visible_reminders:
            return None
        if not self.batch_order:
            return None
        if (
            self.v22_mode
            and current_batch_key is not None
            and current_batch_key != self.batch_order[-1]
        ):
            return None
        current_idx = len(self.batch_order) - 1
        if (
            self.semantic_calls_used > 0
            and (current_idx - self.last_check_batch_idx)
            < self.min_batches_between_checks
        ):
            return None

        if self.enable_w3:
            candidate = self._check_verification_saturation(current_idx)
            if candidate is not None:
                return candidate
        if self.enable_w2:
            candidate = self._check_non_convergence(
                current_idx, elapsed_ratio
            )
            if candidate is not None:
                return candidate
        if self.enable_w1:
            return self._check_exploration_stagnation(current_idx)
        return None

    def _check_verification_saturation(
        self, current_idx: int
    ) -> StagedTriggerCandidate | None:
        if "verification_saturation" in self.window_checked:
            return None
        if self.product_edit_count < 1:
            return None
        if self.v22_mode:
            return self._check_verification_saturation_v22(current_idx)
        current_entries = [
            (batch_idx, sig, succeeded)
            for batch_idx, seq, sig, succeeded in self.verify_history
            if seq == self.product_edit_seq
        ]
        if not current_entries:
            return None
        latest = self.batch_records[self.batch_order[current_idx]]
        if latest["has_error"]:
            return None
        if not current_entries[-1][2]:
            return None
        sig_outcomes: dict[str, list[tuple[int, bool]]] = {}
        for batch_idx, sig, succeeded in current_entries:
            sig_outcomes.setdefault(sig, []).append((batch_idx, succeeded))
        best_repeat_count = 0
        for outcomes in sig_outcomes.values():
            last_failure_pos = -1
            for pos, (_, succeeded) in enumerate(outcomes):
                if not succeeded:
                    last_failure_pos = pos
            clean_pass_batches = {
                batch_idx
                for batch_idx, succeeded in outcomes[last_failure_pos + 1 :]
                if succeeded
            }
            if len(clean_pass_batches) < 2:
                continue
            if max(clean_pass_batches) < current_idx - 5:
                continue
            best_repeat_count = max(best_repeat_count, len(clean_pass_batches))
        if best_repeat_count < 2:
            return None
        return StagedTriggerCandidate(
            window="verification_saturation",
            subtype="A.1",
            reason_code="v2_verification_saturation",
            evidence_summary=(
                f"Same verification command succeeded in {best_repeat_count} "
                f"distinct batches on the current unchanged product edit "
                "version"
            ),
            batch_count=len(self.batch_order),
            product_edit_count=self.product_edit_count,
            verify_repeat_count=best_repeat_count,
        )

    def _check_verification_saturation_v22(
        self, current_idx: int
    ) -> StagedTriggerCandidate | None:
        if self.unresolved_verify_failures:
            return None
        last_two = self._last_batches(current_idx, 2)
        if any(record["has_error"] for record in last_two):
            return None
        current_entries = [
            (batch_idx, target_key, cmd_sig, out_digest, succeeded)
            for batch_idx, seq, target_key, cmd_sig, out_digest, succeeded
            in self.verify_output_history
            if seq == self.product_edit_seq
        ]
        if not current_entries:
            return None
        if not current_entries[-1][4]:
            return None

        groups: dict[tuple[str, str], list[tuple[int, bool]]] = {}
        for batch_idx, target_key, cmd_sig, out_digest, succeeded in (
            current_entries
        ):
            signature = (
                f"out:{out_digest}" if out_digest else f"cmd:{cmd_sig}"
            )
            groups.setdefault((target_key, signature), []).append(
                (batch_idx, succeeded)
            )
        best_repeat_count = 0
        for outcomes in groups.values():
            last_failure_pos = -1
            for pos, (_, succeeded) in enumerate(outcomes):
                if not succeeded:
                    last_failure_pos = pos
            clean_pass_batches = {
                batch_idx
                for batch_idx, succeeded in outcomes[last_failure_pos + 1 :]
                if succeeded
            }
            if len(clean_pass_batches) < 2:
                continue
            if max(clean_pass_batches) < current_idx - 5:
                continue
            best_repeat_count = max(best_repeat_count, len(clean_pass_batches))
        if best_repeat_count >= 2:
            return StagedTriggerCandidate(
                window="verification_saturation",
                subtype="A.1",
                reason_code="v22_verification_repeat",
                evidence_summary=(
                    "Same verification target and command or output "
                    f"signature passed cleanly in {best_repeat_count} "
                    "distinct batches on the current unchanged product edit "
                    "version"
                ),
                batch_count=len(self.batch_order),
                product_edit_count=self.product_edit_count,
                verify_repeat_count=best_repeat_count,
            )

        clean_pass_batches = {
            batch_idx
            for batch_idx, _, _, _, succeeded in current_entries
            if succeeded
        }
        if not clean_pass_batches:
            return None
        latest_clean_pass_batch = max(clean_pass_batches)
        if (current_idx - latest_clean_pass_batch) < 3:
            return None
        if (current_idx - self.last_product_edit_batch_idx) < 4:
            return None
        post_keys = self.batch_order[
            latest_clean_pass_batch + 1 : current_idx + 1
        ]
        post_records = [self.batch_records[key] for key in post_keys]
        if len(post_records) < 3:
            return None
        if any(
            record["has_product_edit"]
            or record["has_error"]
            or record["has_verify"]
            for record in post_records
        ):
            return None
        return StagedTriggerCandidate(
            window="verification_saturation",
            subtype="A.1",
            reason_code="v22_post_verify_idle",
            evidence_summary=(
                f"Verification passed cleanly in {len(clean_pass_batches)} "
                "batch(es) on the current unchanged product edit version; "
                f"last {len(post_records)} batches made no product edit, "
                "error or verification"
            ),
            batch_count=len(self.batch_order),
            product_edit_count=self.product_edit_count,
            verify_repeat_count=len(clean_pass_batches),
        )

    def _check_non_convergence(
        self, current_idx: int, elapsed_ratio: float | None
    ) -> StagedTriggerCandidate | None:
        if "non_convergence" in self.window_checked:
            return None
        if self.v22_mode:
            return self._check_non_convergence_v22(current_idx, elapsed_ratio)
        batch_count = len(self.batch_order)
        length_due = batch_count >= 16 or (
            elapsed_ratio is not None
            and elapsed_ratio >= 0.45
            and batch_count >= 10
        )
        if not length_due:
            return None
        if (current_idx - self.last_product_edit_batch_idx) < 6:
            return None
        last_six = self._last_batches(current_idx, 6)
        retry_batches = sum(
            1
            for record in last_six
            if (
                record["is_env_or_download"]
                or record["has_scratch_write"]
                or record["has_error"]
            )
        )
        repeated_target_batches = sum(
            1
            for record in last_six
            if (
                record["targets"]
                and not record["has_new_target"]
                and not record["has_product_edit"]
            )
        )
        if retry_batches < 3 and repeated_target_batches < 3:
            return None
        successful = self._successful_verifies_on_current_version()
        return StagedTriggerCandidate(
            window="non_convergence",
            subtype="E.1",
            reason_code="v2_non_convergence",
            evidence_summary=(
                f"{retry_batches} retry/scratch/env batches and "
                f"{repeated_target_batches} repeated-target batches in the "
                "last 6 batches with no product edit"
            ),
            batch_count=batch_count,
            product_edit_count=self.product_edit_count,
            verify_repeat_count=len(successful),
        )

    def _check_non_convergence_v22(
        self, current_idx: int, elapsed_ratio: float | None
    ) -> StagedTriggerCandidate | None:
        batch_count = len(self.batch_order)
        length_due = batch_count >= 12 or (
            elapsed_ratio is not None
            and elapsed_ratio >= 0.40
            and batch_count >= 8
        )
        if not length_due:
            return None
        if (current_idx - self.last_product_edit_batch_idx) < 5:
            return None
        last_five = self._last_batches(current_idx, 5)
        peripheral_retry_batches = sum(
            1
            for record in last_five
            if (
                record["is_env_or_download"]
                or record["has_scratch_write"]
            )
        )
        repeated_target_batches = sum(
            1
            for record in last_five
            if (
                record["targets"]
                and not record["has_new_target"]
                and not record["has_product_edit"]
            )
        )
        if peripheral_retry_batches < 3:
            if repeated_target_batches < 3:
                return None
            last_two = self._last_batches(current_idx, 2)
            if any(record["has_core_error"] for record in last_two):
                return None
        successful = self._successful_verifies_on_current_version()
        return StagedTriggerCandidate(
            window="non_convergence",
            subtype="E.1",
            reason_code="v22_non_convergence",
            evidence_summary=(
                f"{peripheral_retry_batches} peripheral retry batches and "
                f"{repeated_target_batches} repeated-target batches in the "
                "last 5 batches with no product edit"
            ),
            batch_count=batch_count,
            product_edit_count=self.product_edit_count,
            verify_repeat_count=len(successful),
        )

    def _check_exploration_stagnation(
        self, current_idx: int
    ) -> StagedTriggerCandidate | None:
        if "exploration_stagnation" in self.window_checked:
            return None
        if self.v22_mode:
            return self._check_exploration_stagnation_v22(current_idx)
        if len(self.batch_order) < 9:
            return None
        if self.total_tool_calls < 12:
            return None
        if self.product_edit_count != 0:
            return None
        last_four = self._last_batches(current_idx, 4)
        read_only_batches = sum(
            1 for record in last_four if record["is_read_only"]
        )
        if read_only_batches < 3:
            return None
        last_three = self._last_batches(current_idx, 3)
        no_new_targets = all(
            not record["has_new_target"] for record in last_three
        )
        if not (no_new_targets or len(self.seen_targets) >= 6):
            return None
        return StagedTriggerCandidate(
            window="exploration_stagnation",
            subtype="E.1",
            reason_code="v2_exploration_stagnation",
            evidence_summary=(
                f"{len(self.batch_order)} batches, {self.total_tool_calls} "
                f"calls and 0 product edits; {read_only_batches}/4 recent "
                f"batches read-only across {len(self.seen_targets)} targets"
            ),
            batch_count=len(self.batch_order),
            product_edit_count=self.product_edit_count,
            verify_repeat_count=0,
        )

    def _check_exploration_stagnation_v22(
        self, current_idx: int
    ) -> StagedTriggerCandidate | None:
        if len(self.batch_order) < 6:
            return None
        if self.total_tool_calls < 8:
            return None
        if self.product_edit_count != 0:
            return None
        last_two = self._last_batches(current_idx, 2)
        if any(record["has_error"] for record in last_two):
            return None
        last_four = self._last_batches(current_idx, 4)
        read_only_batches = sum(
            1 for record in last_four if record["is_read_only"]
        )
        if read_only_batches < 3:
            return None
        last_three = self._last_batches(current_idx, 3)
        no_new_targets = len(last_three) >= 3 and all(
            not record["has_new_target"] for record in last_three
        )
        repeated_recent = (
            sum(
                1
                for record in last_three
                if record["has_repeated_target"]
            )
            >= 2
        )
        last_two_new = sum(
            1 for record in last_two if record["has_new_target"]
        )
        if not (
            no_new_targets or (repeated_recent and last_two_new <= 1)
        ):
            return None
        return StagedTriggerCandidate(
            window="exploration_stagnation",
            subtype="E.1",
            reason_code="v22_exploration_stagnation",
            evidence_summary=(
                f"{len(self.batch_order)} batches, {self.total_tool_calls} "
                f"calls and 0 product edits; {read_only_batches}/"
                f"{len(last_four)} recent batches read-only across "
                f"{len(self.seen_targets)} targets"
            ),
            batch_count=len(self.batch_order),
            product_edit_count=self.product_edit_count,
            verify_repeat_count=0,
        )

    def mark_checked(self, window: str, *, delivered: bool) -> None:
        self.window_checked.add(window)
        self.semantic_calls_used += 1
        self.last_check_batch_idx = len(self.batch_order) - 1
        if delivered:
            self.visible_reminders_delivered += 1

    # -- prompt building --------------------------------------------------

    def build_prompt(
        self,
        *,
        candidate: StagedTriggerCandidate,
        user_prompt: str,
    ) -> str:
        raw_prompt = user_prompt if isinstance(user_prompt, str) else ""
        if len(raw_prompt) > 1100:
            head = raw_prompt[:700]
            tail = raw_prompt[-400:]
            user_block = (
                "USER REQUEST (head):\n"
                f"{head}\n"
                "USER REQUEST (tail):\n"
                f"{tail}"
            )
        else:
            user_block = f"USER REQUEST:\n{raw_prompt}"

        state_block = "\n".join(
            [
                "PROGRESS STATE:",
                f"batches={len(self.batch_order)}",
                f"total_tool_calls={self.total_tool_calls}",
                f"product_edits={self.product_edit_count}",
                "verify_on_current_version="
                f"{len(self._successful_verifies_on_current_version())}",
                f"window={candidate.window}",
            ]
        )
        criteria = (
            _V22_WINDOW_CRITERIA[candidate.window]
            if self.v22_mode
            else _WINDOW_CRITERIA[candidate.window]
        )
        reason_rule = _V22_REASON_RULE if self.v22_mode else _REASON_RULE
        criteria_block = (
            f"WINDOW: {candidate.window}\n"
            f"CRITERIA: {criteria}\n"
            f"REASON RULE: {reason_rule}"
        )
        evidence_line = f"EVIDENCE: {candidate.evidence_summary}"
        header = (
            "You are a strict progress reviewer deciding whether the agent "
            "is stuck or over-verifying."
        )

        base_parts = [
            header,
            user_block,
            state_block,
            evidence_line,
            criteria_block,
            _JSON_INSTRUCTION,
        ]
        recent = self.recent_step_summaries[-10:]
        steps_header = "RECENT STEPS:"

        def _render(step_lines: list[str]) -> str:
            parts = list(base_parts)
            if step_lines:
                parts.insert(
                    4, steps_header + "\n" + "\n".join(f"- {s}" for s in step_lines)
                )
            return "\n\n".join(parts)

        step_lines = list(recent)
        prompt = _render(step_lines)
        while step_lines and len(prompt) > _MAX_PROMPT_CHARS:
            step_lines.pop(0)
            prompt = _render(step_lines)
        if len(prompt) > _MAX_PROMPT_CHARS:
            overflow = len(prompt) - _MAX_PROMPT_CHARS
            clipped = candidate.evidence_summary[: max(0, len(candidate.evidence_summary) - overflow - 4)]
            base_parts[3] = f"EVIDENCE: {clipped}"
            prompt = _render(step_lines)
            if len(prompt) > _MAX_PROMPT_CHARS:
                prompt = prompt[: _MAX_PROMPT_CHARS - 3].rstrip() + "..."
        return prompt
