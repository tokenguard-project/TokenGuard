"""Balance stage 2: judge only the call that follows a proven intervention.

Pure data and one decision.  Nothing here reads or writes state, emits text
or re-evaluates the seven deletion-safety attributes: the carrier
coordinator (``src.harness.balance_followup``) decides *which* call is the
single next call, and this module only classifies it.  The decision order
is fixed and readable from :func:`classify_next_call`:

1. not provably the single next call of the same session and turn -> unknown;
2. a real failure -> ``next_tool_error`` (the original error goes back to the
   model unchanged; this is a signal, never a false-positive verdict);
3. the same launch directory and either the same strict identity, or the
   same *single* effective identity with the effective directory proven
   unchanged on both sides -> ``retry_after_intervention``;
4. otherwise ``no_signal`` when the call completed, ``unknown`` when not.

A ``no_signal`` never proves the intervention was safe.  Identities come
from the existing identity functions only; when they return ``None`` the
loose branch abstains instead of growing a parser.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import posixpath
import re
from dataclasses import dataclass
from typing import Literal, Mapping

from src.engine.modeling.tool_action_identity import (
    _effective_dequote_word,
    _effective_split_statements,
    _effective_word_tokens,
    canonical_command_text,
    compute_effective_action_identity,
    extract_tool_action,
)

RETRY_AFTER_INTERVENTION = "retry_after_intervention"
NEXT_TOOL_ERROR = "next_tool_error"
NO_SIGNAL = "no_signal"
UNKNOWN = "unknown"

Signal = Literal[
    "retry_after_intervention", "next_tool_error", "no_signal", "unknown"
]
InterventionSource = Literal["hook_deny", "mcp_cancel"]
# pending: no result yet; intervened: this tool's own deny/cancel; the
# host's cancel and an undecodable status are not failures either.
CallOutcome = Literal[
    "pending", "success", "error", "intervened", "host_cancelled", "undecodable"
]

# Tools whose input is one Git Bash command with a full command identity.
# The supervised tool maps to the same Bash identity as a native Bash call.
COMMAND_TOOLS = frozenset({"Bash", "mcp__q_cleanup__supervised_execute"})

_DIRECTORY_WORDS = frozenset({"cd", "pushd", "popd", "for", "while", "until"})


@dataclass(frozen=True)
class CommandIdentity:
    """The existing strict and single-effective identities of one command."""

    strict: str
    effective: str | None
    directory_stable: bool


@dataclass(frozen=True)
class InterventionFact:
    """One intervention that actually went out: a hook deny or a proven cancel."""

    host_session_id: str
    turn: int
    call_id: str
    source: InterventionSource
    identity: CommandIdentity
    cwd: str | None
    deny_text: str
    revision: str | None


@dataclass(frozen=True)
class NextCall:
    """The call the coordinator proved to be the single next call."""

    host_session_id: str
    turn: int
    call_id: str
    identity: CommandIdentity | None
    cwd: str | None
    outcome: CallOutcome
    single_next: bool


def command_identity(tool_name: str, command: object) -> CommandIdentity | None:
    """Identities of a command tool call, or ``None`` for anything else.

    Read/Write and other non-command tools never get a command identity.
    """
    if tool_name not in COMMAND_TOOLS:
        return None
    if not isinstance(command, str) or not command.strip():
        return None
    action = extract_tool_action({"tool_name": tool_name, "full_command": command})
    if action.execution_mode != "external" or not action.action_identity:
        return None
    return CommandIdentity(
        strict=action.action_identity,
        effective=compute_effective_action_identity("Bash", command),
        directory_stable=_directory_stable(command),
    )


def _directory_stable(command: str) -> bool:
    """True only when no statement of *command* can switch directory.

    The v5 effective identity drops ``cd`` statements, so an equal effective
    identity says nothing about where the script actually ran.  This reads
    the existing statement split only; anything it cannot split is unstable.
    """
    statements = _effective_split_statements(canonical_command_text(command))
    if not statements:
        return False
    for statement in statements:
        words = _effective_word_tokens(statement)
        if not words:
            return False
        if _effective_dequote_word(words[0]) in _DIRECTORY_WORDS:
            return False
    return True


def classify_next_call(fact: InterventionFact, call: NextCall) -> Signal:
    """Classify the single next call after *fact*; see the module docstring."""
    if not _belongs_to_single_next_call(fact, call):
        return UNKNOWN
    if call.outcome == "error":
        return NEXT_TOOL_ERROR
    if _same_context(fact, call) and (
        _same_strict(fact, call) or _same_single_effective(fact, call)
    ):
        return RETRY_AFTER_INTERVENTION
    return NO_SIGNAL if call.outcome == "success" else UNKNOWN


def _belongs_to_single_next_call(fact: InterventionFact, call: NextCall) -> bool:
    return (
        call.single_next
        and call.host_session_id == fact.host_session_id
        and call.turn == fact.turn
        and call.call_id != fact.call_id
    )


def _same_context(fact: InterventionFact, call: NextCall) -> bool:
    return fact.cwd is not None and call.cwd is not None and fact.cwd == call.cwd


def _same_strict(fact: InterventionFact, call: NextCall) -> bool:
    return call.identity is not None and call.identity.strict == fact.identity.strict


def _same_single_effective(fact: InterventionFact, call: NextCall) -> bool:
    other = call.identity
    return (
        other is not None
        and fact.identity.effective is not None
        and other.effective == fact.identity.effective
        and fact.identity.directory_stable
        and other.directory_stable
    )


# ---------------------------------------------------------------------------
# Cross-host tool identity (P1-5)
# ---------------------------------------------------------------------------
#
# The stage-2 judge above only understands command tools.  The lightweight
# pre-block loop must recognise the same action across hosts, whose tool names
# differ (``Bash`` / ``exec_command``, ``Read`` / ``read_file``, ...), and it
# must never merge calls that are merely similar.  These aliases cover the
# hosts the balance loop is deployed against; a name outside every set simply
# gets no identity, which the loop treats as unknown instead of guessing.

ToolOperation = Literal["shell", "file_read", "search", "file_edit", "mcp"]
# Path semantics are explicit and host-independent; ``None`` means the legacy
# call sites that only know their own machine (see ``tool_path_key``).
Platform = Literal["windows", "posix"]

SHELL_TOOL_ALIASES: frozenset[str] = frozenset(
    {
        "Bash",
        "bash",
        "exec_command",
        "shell",
        "run_command",
        "mcp__q_cleanup__supervised_execute",
    }
)
READ_TOOL_ALIASES: frozenset[str] = frozenset(
    {"Read", "read", "read_file", "view_file"}
)
CONTENT_SEARCH_TOOL_ALIASES: frozenset[str] = frozenset(
    {"Grep", "grep", "ripgrep", "search", "grep_files"}
)
GLOB_TOOL_ALIASES: frozenset[str] = frozenset({"Glob", "glob", "list_dir"})
SEARCH_TOOL_ALIASES: frozenset[str] = (
    CONTENT_SEARCH_TOOL_ALIASES | GLOB_TOOL_ALIASES
)
EDIT_TOOL_ALIASES: frozenset[str] = frozenset(
    {"Edit", "edit", "Write", "write", "apply_patch", "MultiEdit"}
)
WRITE_TOOL_ALIASES: frozenset[str] = frozenset({"Write", "write"})

# ``\x1f`` separates the fields of every canonical key.  The loop re-reads the
# path field of read/search keys when a workspace mutation must invalidate a
# persistence window, so the layout is part of this module's contract.
_FIELD_SEP = "\x1f"

_READ_RANGE_KEYS: tuple[str, ...] = (
    "offset",
    "limit",
    "start_line",
    "end_line",
)
_EDIT_CHANGE_KEYS: tuple[str, ...] = (
    "old_string",
    "new_string",
    "content",
    "patch",
    "replace_all",
    "edits",
    "input",
)

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_WINDOWS_DRIVE_ABSOLUTE_RE = re.compile(r"^[A-Za-z]:/")

# Alias groups per tool schema.  Values must fold; distinct values are an
# unresolvable conflict and therefore an unknown action.
_COMMAND_ALIASES: tuple[str, ...] = ("command", "cmd")
_SHELL_CWD_ALIASES: tuple[str, ...] = ("workdir", "cwd")
_READ_PATH_ALIASES: tuple[str, ...] = ("file_path", "path")
_SEARCH_PATTERN_ALIASES: tuple[str, ...] = ("pattern", "query")
_SEARCH_ROOT_ALIASES: tuple[str, ...] = ("path", "root")
_LIST_DIR_ROOT_ALIASES: tuple[str, ...] = ("path", "root", "dir_path")
_EDIT_PATH_ALIASES: tuple[str, ...] = ("file_path", "path", "target_file")
_EDIT_PATCH_ALIASES: tuple[str, ...] = ("patch", "input")
_MCP_SERVER_ALIASES: tuple[str, ...] = ("server", "mcp_server_name")
_MCP_TOOL_ALIASES: tuple[str, ...] = ("tool", "mcp_tool_name")
_MCP_ENDPOINT_ALIASES: tuple[str, ...] = (
    _MCP_SERVER_ALIASES + _MCP_TOOL_ALIASES
)

_CONFLICT = object()

_LEGACY_PLATFORM = "legacy"
_UNKNOWN_PLATFORM = "unknown"


@dataclass(frozen=True)
class ToolActionIdentity:
    """Canonical identity of one tool call across host-specific tool names.

    *operation* is the coarse action class; *canonical_key* is a stable string
    whose equality means "the same action" for non-shell operations.  *cwd*
    anchors relative paths and is required to equate shell actions.
    *command_identity* is populated only for ``shell`` actions and reuses the
    stage-2 command identity rules.  *version* separates the v2 identity
    layout from older counters (which never migrate); *variant* separates tool
    families that share an operation (``Grep``/``Glob``, ``Edit``/``Write``);
    *options_digest* pins every parameter that was not consumed into the
    canonical key, so no range, page, context, timeout or unknown option is
    silently dropped.
    """

    operation: ToolOperation
    canonical_key: str
    cwd: str | None
    command_identity: CommandIdentity | None = None
    version: int = 2
    variant: str = ""
    options_digest: str = ""


def _platform_kind(path_platform: Platform | None) -> str:
    """Resolve the caller's platform, distinguishing legacy from unknown.

    ``None`` is a legacy call site that only knows the local machine, so the
    old L264-279 rule (backslash folding and ``os.name`` case folding) still
    applies.  An explicit but unrecognised value is unknown: it must never
    prove two calls reusable.
    """
    if path_platform is None:
        return _LEGACY_PLATFORM
    if isinstance(path_platform, str):
        value = path_platform.strip().casefold()
        if value == "windows":
            return "windows"
        if value == "posix":
            return "posix"
    return _UNKNOWN_PLATFORM


def _is_absolute(text: str, kind: str) -> bool:
    if kind == "windows" or kind == _LEGACY_PLATFORM:
        # Callers replace backslashes before this test.
        return (
            text.startswith("/")
            or text.startswith("//")
            or _WINDOWS_DRIVE_ABSOLUTE_RE.match(text) is not None
        )
    return text.startswith("/")


def _has_unprovable_parent(text: str, separator: str) -> bool:
    return any(part == ".." for part in text.split(separator))


def _injected(text: str) -> bool:
    return _FIELD_SEP in text or "\x00" in text


def tool_path_key(path: str, *, cwd: str | None = None,
                 path_platform: Platform | None = None) -> str:
    """Normalise a tool path into the key used inside canonical identities.

    Returns ``""`` when no provable key exists: an empty path, a separator
    injection, a relative path without an absolute base, or a ``..`` segment
    whose collapse a lexical normaliser cannot prove (symlinks).  A relative
    path is anchored to *cwd*.  Explicit ``posix`` keeps case and treats a
    backslash as a literal filename byte; explicit ``windows`` folds
    separators, drive letters and case.  Only a legacy call that omits the
    platform keeps the older local rule.
    """
    kind = _platform_kind(path_platform)
    if kind == _UNKNOWN_PLATFORM:
        return ""
    if not isinstance(path, str):
        return ""
    text = path.strip()
    if not text or _injected(text):
        return ""

    if kind == "posix":
        if not _is_absolute(text, kind):
            if cwd is None or not isinstance(cwd, str) or not cwd.strip():
                return ""
            base = tool_path_key(cwd, path_platform=path_platform)
            if not base:
                return ""
            text = base.rstrip("/") + "/" + text
        if _has_unprovable_parent(text, "/"):
            return ""
        return posixpath.normpath(text)

    # Windows and the legacy local rule both fold ``\`` into ``/``.
    text = text.replace("\\", "/")
    if _injected(text):
        return ""
    if _WINDOWS_DRIVE_RE.match(text) and not _is_absolute(text, kind):
        # ``C:relative`` is drive-relative: its base is per-drive state that
        # no lexical rule can prove.
        return ""
    if not _is_absolute(text, kind):
        if cwd is None or not isinstance(cwd, str) or not cwd.strip():
            return ""
        base = (
            cwd.strip().replace("\\", "/").rstrip("/")
            if kind == _LEGACY_PLATFORM
            else tool_path_key(cwd, path_platform=path_platform)
        )
        if not base:
            return ""
        text = base + "/" + text
    if _has_unprovable_parent(text, "/"):
        return ""
    text = posixpath.normpath(text)
    if kind == "windows" or (
        kind == _LEGACY_PLATFORM and os.name == "nt"
    ):
        text = text.casefold()
    return text


def _normalized_cwd(
    cwd: str | None,
    path_platform: Platform | None = None,
) -> str | None:
    if cwd is None or not isinstance(cwd, str) or not cwd.strip():
        return None
    key = tool_path_key(cwd, path_platform=path_platform)
    return key or None


def _alias_text(values: Mapping[str, object], keys: tuple[str, ...]) -> object:
    """Fold synonymous fields; a distinct duplicate is an unresolvable conflict."""
    found: list[str] = []
    for key in keys:
        value = values.get(key)
        if isinstance(value, str) and value.strip():
            found.append(value)
    if not found:
        return None
    first = found[0]
    if any(value != first for value in found[1:]):
        return _CONFLICT
    return first


class _UnsupportedType(Exception):
    """A value outside canonical JSON; the action must stay unknown."""


def _jsonable(value: object) -> object:
    if value is None or isinstance(value, bool) or isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _UnsupportedType
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Mapping):
        result: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise _UnsupportedType
            result[key] = _jsonable(item)
        return result
    raise _UnsupportedType


def _canonical_text(value: object) -> str | None:
    try:
        normalised = _jsonable(value)
    except _UnsupportedType:
        return None
    return json.dumps(
        normalised,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _digest(value: object) -> str | None:
    """Stable SHA-256 of canonical JSON, or ``None`` for unsupported types."""
    text = _canonical_text(value)
    if text is None:
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _options_digest(
    values: Mapping[str, object],
    consumed: frozenset[str],
) -> str | None:
    remaining = {
        key: value for key, value in values.items() if key not in consumed
    }
    return _digest(remaining)


def _shell_identity(
    tool_input: Mapping[str, object],
    cwd: str | None,
    *,
    path_platform: Platform | None = None,
) -> ToolActionIdentity | None:
    command = _alias_text(tool_input, _COMMAND_ALIASES)
    if command is None or command is _CONFLICT:
        return None
    launch = _alias_text(tool_input, _SHELL_CWD_ALIASES)
    if launch is _CONFLICT:
        return None
    if isinstance(launch, str):
        # The tool definition's launch directory wins over the event cwd; a
        # relative workdir is anchored to that event cwd.
        launch_key = tool_path_key(
            launch, cwd=cwd, path_platform=path_platform
        )
        if not launch_key:
            return None
    else:
        launch_key = _normalized_cwd(cwd, path_platform)
    options = _options_digest(
        tool_input, frozenset(_COMMAND_ALIASES + _SHELL_CWD_ALIASES)
    )
    if options is None:
        return None
    # Every shell alias is given the canonical "Bash" name so the supervised
    # tool and a native Bash call share one strict identity.
    action = extract_tool_action({"tool_name": "Bash", "full_command": command})
    if action.execution_mode != "external" or not action.action_identity:
        return None
    identity = CommandIdentity(
        strict=action.action_identity,
        effective=compute_effective_action_identity("Bash", command),
        directory_stable=_directory_stable(command),
    )
    return ToolActionIdentity(
        operation="shell",
        canonical_key=f"shell{_FIELD_SEP}{identity.strict}",
        cwd=launch_key,
        command_identity=identity,
        variant="shell",
        options_digest=options,
    )


def _read_identity(
    tool_input: Mapping[str, object],
    cwd: str | None,
    *,
    path_platform: Platform | None = None,
) -> ToolActionIdentity | None:
    path = _alias_text(tool_input, _READ_PATH_ALIASES)
    if path is None or path is _CONFLICT:
        return None
    path_key = tool_path_key(path, cwd=cwd, path_platform=path_platform)
    if not path_key:
        return None
    range_parts: list[str] = []
    for key in _READ_RANGE_KEYS:
        if key in tool_input and tool_input[key] is not None:
            scalar = _canonical_text(tool_input[key])
            if scalar is None:
                return None
            range_parts.append(f"{key}={scalar}")
    options = _options_digest(
        tool_input, frozenset(_READ_PATH_ALIASES + _READ_RANGE_KEYS)
    )
    if options is None:
        return None
    return ToolActionIdentity(
        operation="file_read",
        canonical_key=(
            f"file_read{_FIELD_SEP}{path_key}"
            f"{_FIELD_SEP}{','.join(range_parts)}"
        ),
        cwd=_normalized_cwd(cwd, path_platform),
        variant="read",
        options_digest=options,
    )


def _search_like_identity(
    variant: str,
    tool_input: Mapping[str, object],
    cwd: str | None,
    path_platform: Platform | None,
) -> ToolActionIdentity | None:
    pattern = _alias_text(tool_input, _SEARCH_PATTERN_ALIASES)
    if pattern is None or pattern is _CONFLICT:
        return None
    root = _alias_text(tool_input, _SEARCH_ROOT_ALIASES)
    if root is _CONFLICT:
        return None
    if isinstance(root, str):
        root_key = tool_path_key(root, cwd=cwd, path_platform=path_platform)
    else:
        root_key = _normalized_cwd(cwd, path_platform) or ""
    if not root_key:
        return None
    pattern_digest = _digest(pattern)
    options = _options_digest(
        tool_input, frozenset(_SEARCH_PATTERN_ALIASES + _SEARCH_ROOT_ALIASES)
    )
    if pattern_digest is None or options is None:
        return None
    return ToolActionIdentity(
        operation="search",
        canonical_key=(
            f"search{_FIELD_SEP}{root_key}{_FIELD_SEP}{pattern_digest}"
        ),
        cwd=_normalized_cwd(cwd, path_platform),
        variant=variant,
        options_digest=options,
    )


def _search_identity(
    tool_input: Mapping[str, object],
    cwd: str | None,
    *,
    path_platform: Platform | None = None,
) -> ToolActionIdentity | None:
    return _search_like_identity(
        "content_search", tool_input, cwd, path_platform
    )


def _glob_identity(
    tool_input: Mapping[str, object],
    cwd: str | None,
    *,
    path_platform: Platform | None = None,
    tool_name: str = "Glob",
) -> ToolActionIdentity | None:
    if tool_name == "list_dir":
        pattern = _alias_text(tool_input, _SEARCH_PATTERN_ALIASES)
        if pattern is _CONFLICT:
            return None
        root = _alias_text(tool_input, _LIST_DIR_ROOT_ALIASES)
        if root is _CONFLICT:
            return None
        if isinstance(root, str):
            root_key = tool_path_key(
                root, cwd=cwd, path_platform=path_platform
            )
        else:
            root_key = _normalized_cwd(cwd, path_platform) or ""
        if not root_key:
            return None
        effective_pattern = pattern if isinstance(pattern, str) else "*"
        pattern_digest = _digest(effective_pattern)
        options = _options_digest(
            tool_input,
            frozenset(_SEARCH_PATTERN_ALIASES + _LIST_DIR_ROOT_ALIASES),
        )
        if pattern_digest is None or options is None:
            return None
        return ToolActionIdentity(
            operation="search",
            canonical_key=(
                f"search{_FIELD_SEP}{root_key}{_FIELD_SEP}{pattern_digest}"
            ),
            cwd=_normalized_cwd(cwd, path_platform),
            variant="path_glob",
            options_digest=options,
        )
    return _search_like_identity("path_glob", tool_input, cwd, path_platform)


def _folded_change_aliases(
    tool_input: Mapping[str, object],
    patch: str | None,
) -> dict[str, object]:
    changes = {
        key: tool_input[key]
        for key in _EDIT_CHANGE_KEYS
        if key in tool_input
    }
    if patch is None:
        return changes
    present = [
        tool_input[key]
        for key in _EDIT_PATCH_ALIASES
        if key in tool_input
    ]
    if all(value == patch for value in present):
        changes.pop("patch", None)
        changes.pop("input", None)
        changes["patch"] = patch
    return changes


def _edit_identity(
    tool_name: str,
    tool_input: Mapping[str, object],
    cwd: str | None,
    *,
    path_platform: Platform | None = None,
) -> ToolActionIdentity | None:
    path = _alias_text(tool_input, _EDIT_PATH_ALIASES)
    if path is _CONFLICT:
        return None
    patch_text = _alias_text(tool_input, _EDIT_PATCH_ALIASES)
    if patch_text is _CONFLICT:
        return None
    if isinstance(path, str):
        target_key = tool_path_key(path, cwd=cwd, path_platform=path_platform)
        if not target_key:
            return None
    elif tool_name == "apply_patch" and isinstance(patch_text, str):
        patch_digest = _digest(patch_text)
        if patch_digest is None:
            return None
        target_key = f"patch{_FIELD_SEP}{patch_digest}"
    else:
        return None

    changes = _folded_change_aliases(
        tool_input, patch_text if isinstance(patch_text, str) else None
    )
    if not changes:
        return None
    digest = _digest(changes)
    options = _options_digest(
        tool_input, frozenset(_EDIT_PATH_ALIASES + _EDIT_CHANGE_KEYS)
    )
    if digest is None or options is None:
        return None
    variant = "write" if tool_name in WRITE_TOOL_ALIASES else "edit"
    return ToolActionIdentity(
        operation="file_edit",
        canonical_key=(
            f"file_edit{_FIELD_SEP}{target_key}{_FIELD_SEP}{digest}"
        ),
        cwd=_normalized_cwd(cwd, path_platform),
        variant=variant,
        options_digest=options,
    )


def _mcp_parts(
    tool_name: str,
    tool_input: Mapping[str, object],
) -> tuple[str, str, frozenset[str]] | None:
    """Return ``(server, tool, consumed_keys)`` or ``None``.

    When the name supplies the endpoint, every business argument is preserved
    (a business field may legitimately be called ``server``).  Otherwise only
    the endpoint alias fields are consumed.
    """
    if tool_name.startswith("mcp__"):
        parts = tool_name.split("__", 2)
        if len(parts) == 3 and parts[1].strip() and parts[2].strip():
            return parts[1].strip(), parts[2].strip(), frozenset()
    server = _alias_text(tool_input, _MCP_SERVER_ALIASES)
    tool = _alias_text(tool_input, _MCP_TOOL_ALIASES)
    if (
        not isinstance(server, str)
        or not isinstance(tool, str)
    ):
        return None
    consumed = frozenset(
        key for key in _MCP_ENDPOINT_ALIASES if key in tool_input
    )
    return server.strip(), tool.strip(), consumed


def _mcp_identity(
    tool_name: str,
    tool_input: Mapping[str, object] | None,
) -> ToolActionIdentity | None:
    if tool_input is None or not isinstance(tool_input, Mapping):
        return None
    parts = _mcp_parts(tool_name, tool_input)
    if parts is None:
        return None
    server, tool, consumed = parts
    if not server or not tool or _injected(server) or _injected(tool):
        return None
    args = {
        key: value
        for key, value in tool_input.items()
        if key not in consumed
    }
    core_digest = _digest({"server": server, "tool": tool, "args": args})
    options = _digest(args)
    if core_digest is None or options is None:
        return None
    return ToolActionIdentity(
        operation="mcp",
        canonical_key=(
            f"mcp{_FIELD_SEP}{server}{_FIELD_SEP}{tool}"
            f"{_FIELD_SEP}{core_digest}"
        ),
        cwd=None,
        variant="mcp",
        options_digest=options,
    )


def generic_tool_identity(
    tool_name: str,
    tool_input: Mapping[str, object] | None,
    *,
    cwd: str | None = None,
    path_platform: Platform | None = None,
) -> ToolActionIdentity | None:
    """Return the cross-host identity of *tool_name*, or ``None``.

    Dispatch is by the action class, not by the host's spelling of the tool.
    Anything unrecognised, missing a parameter the identity depends on, or
    carrying an unknown explicit platform returns ``None`` -- the caller must
    then treat the call as unknown rather than merge it with something else.
    """
    if not isinstance(tool_name, str) or not tool_name.strip():
        return None
    if _platform_kind(path_platform) == _UNKNOWN_PLATFORM:
        return None
    name = tool_name.strip()
    if not isinstance(tool_input, Mapping):
        return None
    values: Mapping[str, object] = tool_input

    if name in SHELL_TOOL_ALIASES:
        return _shell_identity(values, cwd, path_platform=path_platform)
    if name in READ_TOOL_ALIASES:
        return _read_identity(values, cwd, path_platform=path_platform)
    if name in CONTENT_SEARCH_TOOL_ALIASES:
        return _search_identity(values, cwd, path_platform=path_platform)
    if name in GLOB_TOOL_ALIASES:
        return _glob_identity(
            values, cwd, path_platform=path_platform, tool_name=name
        )
    if name in EDIT_TOOL_ALIASES:
        return _edit_identity(
            name, values, cwd, path_platform=path_platform
        )
    if name.startswith("mcp__"):
        return _mcp_identity(name, values)
    if (
        ("server" in values or "mcp_server_name" in values)
        and ("tool" in values or "mcp_tool_name" in values)
    ):
        return _mcp_identity(name, values)
    return None


def same_tool_action(
    a: ToolActionIdentity | None,
    b: ToolActionIdentity | None,
) -> bool:
    """True when *a* and *b* are the same action under the stage identity rules.

    Version, operation, variant and the unconsumed-option digest must all
    match first, so a v1 counter never migrates into the v2 layout and a
    similar-but-different call never shares a counter.  Shell actions then
    require the same proven launch directory and either the same strict
    identity or the same single effective identity with a proven-stable
    directory on both sides.  Every other action compares canonical keys.
    """
    if a is None or b is None:
        return False
    if a.version != b.version:
        return False
    if a.operation != b.operation:
        return False
    if a.variant != b.variant:
        return False
    if a.options_digest != b.options_digest:
        return False
    if a.operation == "shell":
        left, right = a.command_identity, b.command_identity
        if left is None or right is None:
            return False
        if a.cwd is None or b.cwd is None or a.cwd != b.cwd:
            return False
        if left.strict == right.strict:
            return True
        return (
            left.effective is not None
            and left.effective == right.effective
            and left.directory_stable
            and right.directory_stable
        )
    return a.canonical_key == b.canonical_key
