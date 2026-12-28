"""Which earlier observations still count as evidence for one RQ1 call.

Every call gets three request-only attributes (what it observes, what it may
change, which files it reads). For a judged call R, an earlier observation O
counts only if O finished successfully before R's request and nothing that
may affect O ran in between: no human message or compaction, and no other
call whose execution interval meets [O's request, R's request] while it may
change what O saw. Intervals come from the call states the replay adapter
already synthesizes, so a call without an end (including a background task
with no end evidence) is still running.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import posixpath
import re
import shlex
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from src.engine import settings
from src.engine.modeling.observation.formats import (
    PageRange,
    Range,
    _PAGE_MARK,
    _READ_DEFAULT_LIMIT,
    _camelcase_edit_strings,
    _decoded_tool_member,
    _js_code_mask,
    _js_const_bindings,
    _js_decode_argument,
    _js_scan_calls,
    _mapping,
    _page_range,
    _tool_read_range,
    codex_exec_shell_commands,
    codex_exec_single_call,
)
from src.engine.modeling.tool_action_identity import canonical_command_text
from src.engine.modeling.tool_result import (
    TOOL_CALL_CANCELLED, TOOL_WRITE_READ_REQUIRED, TOOL_WRITE_VALIDATION_REJECTED,
    tool_result_refusal, tool_result_user_text,
)
from src.engine.modeling.observation.background import command_background
from src.engine.semantics.shell_words import (
    command_effect,
    readonly_xargs_script,
    windows_check_command,
)
from src.engine.balance.shell_forms import (
    appended_filter_base,
    classify_command,
    numbered_output_range,
    without_stderr_redirects,
)
from src.engine.semantics.message_origin import (
    COMPACTION_SUMMARY_PREFIX,
    TASK_NOTIFICATION_PREFIX,
    TEAMMATE_MESSAGE_PREFIX,
    _CLIENT_WRITTEN_PREFIXES,
    is_human_message,
    is_user_intent_message,
    message_effect_unknown,
)
from src.engine.semantics.results import (
    EVIDENCE_A3_USER_REJECTED as _A3_USER_REJECTED,
    _A3_PERMISSION_DENIED,
    _PARTIAL_VIEW,
    _TRUNCATION,
    _UNCHANGED_STUB,
)
from src.engine.semantics.tools import (
    _COPILOT_CLI_BOOKKEEPING,
    _BOOKKEEPING,
    CHECK_COMMAND,
    FILE_READ,
    FILES,
    NO_CHANGE,
    READ_ONLY_COMMAND,
    SEARCH,
    UNKNOWN,
    WEB,
    read_only_subagent,
)

if TYPE_CHECKING:
    from src.engine.modeling.observation.actions import AdaptedCall
    from src.engine.modeling.observation.call_state import CallState
    from src.engine.modeling.observation.records import ReplayEvent


def _a3_user_word_event(event: "ReplayEvent") -> bool:
    if event.kind != "tool_result":
        return False
    text = event.content or ""
    return bool(
        tool_result_user_text(text)
        or (_A3_USER_REJECTED.search(text)
            and re.search(r"the user said:\s*\S", text, re.IGNORECASE | re.DOTALL))
    )


def _has_other_control_chars(text: str) -> bool:
    """True for a control character other than tab, newline and carriage return."""
    return any(
        unicodedata.category(char) == "Cc" and char not in "\t\n\r"
        for char in text
    )


def _a3_refused_event(event: "ReplayEvent") -> bool:
    """A result that proves the call never executed."""
    if event.kind != "tool_result":
        return False
    text = event.content or ""
    return bool(
        tool_result_refusal(text) or _A3_USER_REJECTED.search(text)
        or TOOL_CALL_CANCELLED.search(text)
        or TOOL_WRITE_VALIDATION_REJECTED.search(text) or _A3_PERMISSION_DENIED.search(text)
    )


def _agent_meta_tools() -> frozenset[str]:
    """The agent's own management tools, the same list E leaves out (they change nothing)."""
    from src.engine.detection.redundancy.e_scope import _META_TOOLS  # noqa: PLC0415
    return _META_TOOLS


@dataclass(frozen=True)
class CallEvidence:
    observation: str | None
    change: str
    change_paths: tuple[str, ...] = ()
    read_paths: tuple[str, ...] | None = ()
    """Files read or checked: ``()`` none, ``None`` unknown (all files)."""


def call_evidence(adapted: "AdaptedCall") -> CallEvidence:
    """Classify one call from its request alone."""
    operation = adapted.operation
    raw_name = str(getattr(adapted.call, "tool_name_raw", None)
                   or _mapping(adapted.call).get("tool_name_raw") or "").casefold()
    parameters = _mapping(adapted.parameters)
    if operation == "compound_tool":
        from .actions import adapt_call
        context = {"source": adapted.source, "channel": adapted.channel, "dialect": adapted.family,
                   "cwd": adapted.cwd, "path_platform": adapted.path_platform}
        members = [call_evidence(adapt_call({"tool_name_raw": name, "arguments": arguments}, context))
                   for name, arguments in adapted.nested_calls]
        if not members or any(member.change == UNKNOWN for member in members):
            return CallEvidence(None, UNKNOWN, read_paths=None)
        paths = tuple(dict.fromkeys(path for member in members for path in member.change_paths))
        reads = (None if any(member.read_paths is None for member in members) else
                 tuple(dict.fromkeys(path for member in members for path in member.read_paths)))
        return CallEvidence(None, FILES if paths else NO_CHANGE, change_paths=paths, read_paths=reads)
    if operation == "file_read":
        if adapted.read_targets:
            return CallEvidence(FILE_READ, NO_CHANGE, read_paths=adapted.read_targets)
        return CallEvidence(None, NO_CHANGE, read_paths=None)
    if operation in {"search", "list_files"}:
        path = parameters.get("path")
        scope = (path,) if isinstance(path, str) and path else None
        return CallEvidence(SEARCH, NO_CHANGE, read_paths=scope)
    if operation in {"read_only_query", "pure_computation"}:
        return CallEvidence(READ_ONLY_COMMAND, NO_CHANGE,
                            read_paths=None if operation == "read_only_query" else ())
    if operation in {"file_write", "file_edit", "file_delete", "notebook_edit", "patch"}:
        if adapted.write_targets:
            return CallEvidence(None, FILES, change_paths=adapted.write_targets)
        return CallEvidence(None, UNKNOWN, read_paths=())
    if operation == "shell_command":
        command = adapted.tool_action.command
        background = command_background(adapted.parameters) or parameters.get("run_in_background") is True
        if adapted.shell_read is not None and not background:
            if adapted.read_targets:
                return CallEvidence(FILE_READ, NO_CHANGE, read_paths=adapted.read_targets)
            return CallEvidence(None, NO_CHANGE, read_paths=None)
        if not background:
            from src.engine.semantics.shell import find_read
            if settings.enabled("RQ1_A1_FIND_READ") and find_read(command) is not None:
                # A traversal printing each file's read is a deferred file
                # read: the touched paths live only in its result, so the
                # observation registers without paths.
                return CallEvidence(FILE_READ, NO_CHANGE, read_paths=None)
            kind = classify_command(command)
            if (kind is None and getattr(adapted, "family", "") == "antigravity"
                    and _windows_absolute(adapted.cwd or "") and windows_check_command(command)):
                kind = "check"
            if kind == "read_only":
                return CallEvidence(READ_ONLY_COMMAND, NO_CHANGE, read_paths=None)
            if kind == "check":
                return CallEvidence(CHECK_COMMAND, UNKNOWN, read_paths=None)
            if readonly_xargs_script(command):
                return CallEvidence(None, NO_CHANGE, read_paths=None)
            effect = command_effect(command)
            if effect == "read_only" and settings.enabled("RQ1_A1_EFFECT_OBS"):
                # A provable local read is a stable observation even when the
                # narrow classify table does not name its command shape.
                return CallEvidence(READ_ONLY_COMMAND, NO_CHANGE, read_paths=None)
            if effect in {"read_only", "remote"}:
                # Provable no-change clears the repeat-read barrier without
                # becoming a covered observation: remote/process state can
                # differ between identical calls, and the observation side is
                # only trusted with the narrow classify table.
                return CallEvidence(None, NO_CHANGE, read_paths=None)
        return CallEvidence(None, UNKNOWN, read_paths=None)
    if operation == "process_io":
        if raw_name == "update_plan":
            return CallEvidence(None, NO_CHANGE)
        chars = parameters.get("chars")
        if raw_name == "write_stdin" and (chars is None or chars == ""):
            return CallEvidence(None, NO_CHANGE)
        return CallEvidence(None, UNKNOWN, read_paths=None)
    if operation.startswith("remote_"):
        return CallEvidence(WEB, NO_CHANGE)
    if operation == "subagent" and read_only_subagent(parameters):
        # A built-in read-only agent type cannot write, even while it is still running.
        return CallEvidence(None, NO_CHANGE, read_paths=None)
    if raw_name == "manage_task":
        action = next((value for key, value in parameters.items()
                       if key.casefold() == "action"), "")
        if str(action).casefold() in {"status", "list"}:
            # Asking a managed task for its status or listing tasks changes nothing.
            return CallEvidence(READ_ONLY_COMMAND, NO_CHANGE, read_paths=None)
    if (raw_name in _BOOKKEEPING or operation == "bookkeeping" or raw_name in _agent_meta_tools()
            or adapted.family == "copilot_cli" and raw_name in _COPILOT_CLI_BOOKKEEPING):
        return CallEvidence(None, NO_CHANGE)
    if operation == "agent_message":
        return CallEvidence(None, NO_CHANGE, read_paths=())
    if raw_name == "read_lints" or operation == "lint_check":
        return CallEvidence(None, NO_CHANGE, read_paths=None)
    if raw_name == "exec" and settings.enabled("RQ1_P_A4_EXEC_NOOP") and _js_without_tool_call(
        parameters.get("code") if parameters else adapted.parameters
    ):
        # Codex code mode has no filesystem API of its own: a script that never
        # reaches a ``tools.*`` call only computes and prints.
        return CallEvidence(None, NO_CHANGE, read_paths=None)
    if raw_name == "exec" and _js_only_read_only_commands(parameters.get("code") if parameters else adapted.parameters):
        # Codex code mode stays a generic call; it changes nothing when it only runs read-only commands.
        return CallEvidence(None, NO_CHANGE, read_paths=None)
    # fix1126-d (attr-pri4 P4-10): the Copilot tools that are read-only queries
    # in their own right, when the tool table left them generic.
    if raw_name == "terminal_last_command":
        return CallEvidence(READ_ONLY_COMMAND, NO_CHANGE, read_paths=None)
    if raw_name in {"copilot_getchangedfiles", "copilot_get_changed_files"}:
        return CallEvidence(SEARCH, NO_CHANGE, read_paths=None)
    return CallEvidence(None, UNKNOWN, read_paths=None)


_JS_TOOLS_REFERENCE = re.compile(r"\btools\b")
_JS_RUNTIME_REFERENCE = re.compile(r"\b(?:require|import|process|Deno|Bun)\b")


def _js_without_tool_call(code: Any) -> bool:
    """A Codex code-mode script that never mentions the tool namespace."""
    if not isinstance(code, str) or not code.strip():
        return False
    return not (_JS_TOOLS_REFERENCE.search(code) or _JS_RUNTIME_REFERENCE.search(code))


def _js_only_read_only_commands(code: Any) -> bool:
    """The code's every ``tools.*`` call decodes to a read-only shell command."""
    if not isinstance(code, str):
        return False
    calls: list[tuple[str, str]] = []
    if _js_scan_calls(code, 0, calls) is None or not calls:
        return False
    bindings = _js_const_bindings(code, _js_code_mask(code))
    for name, arg in calls:
        member = _decoded_tool_member(name, _js_decode_argument(arg, bindings))
        if member[0] != "exec_command" or classify_command(member[1]["cmd"]) != "read_only":
            return False
    return True


def _d1_embedded_commands(raw: Any) -> list[str]:
    """Shell commands nested inside a code-mode ``exec`` wrapper's code text.

    ``codex_exec_nested_calls`` decodes every ``tools.*`` call site whose
    argument is a literal, whatever wrapper the program uses
    (``Promise.allSettled``, loops, ``text(JSON.stringify(...))``); call sites
    whose arguments don't decode simply contribute no command.
    """
    if not isinstance(raw, str):
        return []
    code = raw
    try:
        decoded = json.loads(raw)
    except (TypeError, ValueError):
        decoded = None
    if isinstance(decoded, str):
        code = decoded
    return codex_exec_shell_commands(code)


def _msys_root(text: str) -> str | None:
    """The drive letter an msys ``/x/...`` path maps to, if it has one."""
    if len(text) > 2 and text[0] == "/" and text[1].isalpha() and text[2] == "/":
        return text[1].upper()
    return None


def normalize_path(path: str, cwd: str | None) -> str:
    """Slash-normalize and resolve against a known cwd; case is kept (A6)."""
    text = path.replace("\\", "/")
    absolute = text.startswith("/") or (len(text) > 1 and text[1] == ":")
    if not absolute and cwd:
        text = cwd.replace("\\", "/").rstrip("/") + "/" + text
    from src.engine import settings
    if settings.enabled("RQ1_A1_PATH_FORMS"):
        if len(text) > 1 and text[1] == ":" and text[0].isalpha():
            text = text[0].upper() + text[1:]
        else:
            letter = _msys_root(text)
            base = (cwd or "").replace("\\", "/")
            if letter is not None and (
                    (len(base) > 1 and base[1] == ":")
                    or _msys_root(base) is not None):
                text = letter + ":" + text[2:]
    return posixpath.normpath(text)


def _relative(path: str) -> bool:
    return not (path.startswith("/") or (len(path) > 1 and path[1] == ":"))


def _windows_absolute(path: str) -> bool:
    """A drive-letter path (``C:/...``/``C:\\...``); Windows compares these case-insensitively."""
    return len(path) > 2 and path[0].isalpha() and path[1] == ":" and path[2] in "/\\"


def may_be_same_file(first: str, second: str) -> bool:
    """Equal, or a cwd-less relative path that the other path ends with.

    A drive-letter path names the same file regardless of case (``C:\\`` vs
    ``c:/``); other platforms keep the exact comparison.
    """
    if first == second:
        return True
    if _windows_absolute(first) or _windows_absolute(second):
        first = first.replace("\\", "/").casefold()
        second = second.replace("\\", "/").casefold()
        if first == second:
            return True
        from src.engine import settings
        if settings.enabled("RQ1_A1_PATH_FORMS"):
            for index, side in enumerate((first, second)):
                letter = _msys_root(side)
                if letter is not None:
                    swapped = (letter.lower() + ":" + side[2:], letter + ":" + side[2:])
                    other = (second, first)[index]
                    if other in swapped:
                        return True
    for shorter, longer in ((first, second), (second, first)):
        if _relative(shorter) and longer.endswith("/" + shorter.removeprefix("./")):
            return True
    return False


def request_ranges(adapted: "AdaptedCall") -> tuple[Range | PageRange | None, ...]:
    """The range each read target asks for, aligned to ``read_targets``.

    ``None`` is a read whose lines cannot be known (``tail``): it covers
    nothing and is never judged itself.  A PDF read asks for pages, not lines;
    that range is ``("pages", first, last)`` and never covers a line range.
    """
    if adapted.shell_read is not None:
        return tuple((target.start, target.end) if target.start is not None else None
                     for target in adapted.shell_read.targets)
    return tuple(_tool_read_range(adapted) for _ in adapted.read_targets)


def request_range_map(adapted: "AdaptedCall") -> dict[str, list | None]:
    """``{normalized path: [start, end|None] | ["pages", first, last] | None}``."""
    return {normalize_path(path, adapted.cwd): (list(span) if span else None)
            for path, span in zip(adapted.read_targets, request_ranges(adapted))}


@dataclass(frozen=True)
class _Visible:
    call_id: str
    request_at: int
    evidence: CallEvidence
    signature: str
    paths: tuple[str, ...]
    """Normalized read targets (observations) or written paths (writes)."""
    ranges: tuple[Range | None, ...] = ()
    numbered: bool = False
    filter_base: str | None = None
    """Signature of this command without one appended head/tail/grep stage."""
    command_identity: str | None = None
    """Resource identity of a read-only/check command: the adapted canonical
    command text plus working directory and path platform. Harness bookkeeping
    fields must not split one command into two resources."""
    command_filter_base: str | None = None
    """``command_identity`` without one appended head/tail/grep stage."""
    operation: str = ""


def _signature_parameters(adapted: "AdaptedCall", parameters: Any = None) -> Any:
    name = getattr(adapted.call, "tool_name_raw", None) or _mapping(adapted.call).get("tool_name_raw")
    parameters = adapted.parameters if parameters is None else parameters
    if name == "Bash" and isinstance(parameters, Mapping):
        return {key: value for key, value in parameters.items() if key != "description"}
    # 10-25 rule comparison (V95): RQ1_FETCH_IGNORE_PURPOSE=1 leaves a fetch's purpose out of its signature.
    if (settings.enabled("RQ1_FETCH_IGNORE_PURPOSE") and adapted.operation == "remote_fetch"
            and isinstance(parameters, Mapping)):
        return {key: value for key, value in parameters.items() if key != "purpose"}
    return parameters


def _recorded_undefined(value: Any) -> bool:
    """Whether the export rendered a request value as ``undefined``."""
    if isinstance(value, str):
        return "undefined" in value.casefold()
    if isinstance(value, Mapping):
        return any(_recorded_undefined(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_recorded_undefined(item) for item in value)
    return False


def _signature(adapted: "AdaptedCall", parameters: Any = None) -> str:
    recorded = _signature_parameters(adapted, parameters)
    if not adapted.request_complete:
        # An incomplete export normally never names the same request as another
        # call (A1).  A listing whose recorded arguments are non-empty and not
        # rendered as ``undefined`` still does: both calls lost the same
        # result-shaping parameter, and the record says they asked for the same
        # directory.
        if (not (settings.enabled("RQ1_P_A1_SPECSTORY_STATUS")
                 and adapted.operation == "list_files")
                or not recorded or _recorded_undefined(recorded)):
            call_id = getattr(adapted.call, "call_id", None) or _mapping(adapted.call).get("call_id")
            return json.dumps(["incomplete", call_id])
    name = getattr(adapted.call, "tool_name_raw", None) or _mapping(adapted.call).get("tool_name_raw")
    return json.dumps([name, recorded,
                       adapted.cwd, adapted.path_platform], ensure_ascii=False,
                      sort_keys=True, default=str)


def _filter_base_signature(adapted: "AdaptedCall", observation: str | None) -> str | None:
    if observation not in {READ_ONLY_COMMAND, CHECK_COMMAND} or not adapted.request_complete:
        return None
    command = adapted.tool_action.command
    base = appended_filter_base(command)
    parameters = _mapping(adapted.parameters)
    keys = [key for key, value in parameters.items() if value == command]
    if base is None or len(keys) != 1:
        return None
    return _signature(adapted, {**parameters, keys[0]: base})


def _command_identity(adapted: "AdaptedCall") -> str:
    """Resource identity of a read-only/check command: the adapted canonical
    command text plus working directory and path platform, not the raw request
    parameters.  A call whose adaptation resolved no command, and an incomplete
    request (A1), keeps the raw request signature."""
    command = adapted.tool_action.command
    if not adapted.request_complete or not isinstance(command, str) or not command.strip():
        return _signature(adapted)
    return _command_identity_text(command, adapted)


def _command_identity_text(command: str, adapted: "AdaptedCall") -> str:
    return json.dumps(["command", canonical_command_text(command),
                       adapted.cwd, adapted.path_platform],
                      ensure_ascii=False, sort_keys=True, default=str)


def _command_filter_base(adapted: "AdaptedCall") -> str | None:
    """The command identity without one appended head/tail/grep stage."""
    command = adapted.tool_action.command
    if not adapted.request_complete or not isinstance(command, str) or not command.strip():
        return None
    base = appended_filter_base(command)
    if base is None:
        return None
    return _command_identity_text(base, adapted)


def visible_call(call_id: str, request_at: int, adapted: "AdaptedCall") -> _Visible:
    """Request-only facts of one call; callers may cache them per call."""
    evidence = call_evidence(adapted)
    raw_paths = evidence.change_paths if evidence.change == FILES else adapted.read_targets
    reads = evidence.observation == FILE_READ
    command = evidence.observation in {READ_ONLY_COMMAND, CHECK_COMMAND}
    return _Visible(
        call_id=call_id, request_at=request_at, evidence=evidence,
        signature=_signature(adapted),
        paths=tuple(normalize_path(path, adapted.cwd) for path in raw_paths),
        ranges=request_ranges(adapted) if reads else (),
        numbered=reads and adapted.shell_read is not None and adapted.shell_read.numbered,
        filter_base=_filter_base_signature(adapted, evidence.observation),
        command_identity=_command_identity(adapted) if command else None,
        command_filter_base=_command_filter_base(adapted) if command else None,
        operation=adapted.operation,
    )


def _visible_calls(
    events: Sequence["ReplayEvent"], calls: Mapping[str, "AdaptedCall"], before: int,
    cache: dict[str, _Visible] | None,
) -> list[_Visible]:
    visible = []
    for index, event in enumerate(events[:before]):
        if event.kind != "tool_call" or not event.call_id or event.call_id not in calls:
            continue
        if cache is None:
            visible.append(visible_call(event.call_id, index, calls[event.call_id]))
            continue
        item = cache.get(event.call_id)
        if item is None or item.request_at != index:
            item = cache[event.call_id] = visible_call(event.call_id, index, calls[event.call_id])
        visible.append(item)
    return visible


_READ_TRUNCATION = re.compile(
    _TRUNCATION.pattern + r"|^[ \t]*(?:Content truncated: showing bytes\b"
    r"|The above content was truncated\b|(?:NOTE: )?The output was truncated\b"
    r"|The tool's output was truncated\b|<truncated \d+ (?:bytes|lines|characters)\b)",
    re.MULTILINE | re.IGNORECASE,
)
_RETURNED_LINE = re.compile(r"^[ \t]*(\d+)(?:: |\. |\t|→)")


# 11-18: a read result that opens with its own line range ("Read `init.lua`, lines 1728 to 1800", how
# VS Code Copilot's read_file is exported) shows unnumbered file lines from that start line.  When the
# result is cut short, the full lines before the cut are proven; the last, possibly partial, one is not.
_DECLARED_READ_START = re.compile(r"\A\s*Read `[^`\n]+`, lines (\d+) to (\d+)\n")


def _declared_start_shown(span: Range | PageRange, content: str | None) -> list | None:
    header = _DECLARED_READ_START.match(content or "")
    if header is None or len(span) != 2 or span[0] is None or int(header.group(1)) != span[0]:
        return None
    body = (content or "")[header.end():]
    cut = _READ_TRUNCATION.search(body)
    if cut is None:
        return None
    lines = body[:cut.start()].split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    full = len(lines) - 1
    if full <= 0:
        return None
    end = span[0] + full - 1
    if span[1] is not None:
        end = min(end, span[1])
    return [span[0], end]


def _shown_range(span: Range | PageRange, content: str | None) -> list | None:
    """The proven part of ``span``: shown lines, or the requested pages."""
    if _UNCHANGED_STUB.match(content or ""):
        return None
    if _READ_TRUNCATION.search(content or ""):
        if len(span) != 2:
            return None
        numbers = []
        for line in (content or "").splitlines():
            match = _RETURNED_LINE.match(line)
            if match is None:
                if numbers:
                    break
                continue
            number = int(match.group(1))
            if numbers and number != numbers[-1] + 1:
                break
            numbers.append(number)
        if not numbers:
            return _declared_start_shown(span, content)
        start = max(span[0], numbers[0])
        end = numbers[-1] if span[1] is None else min(span[1], numbers[-1])
        return [start, end] if start <= end else None
    if len(span) == 3 and span[0] == _PAGE_MARK:
        return list(span)
    if re.match(r"\s*<system-reminder>\s*Warning: the file exists but is shorter than the provided offset",
                content or ""):
        return None
    partial = _PARTIAL_VIEW.search(content or "")
    if partial is None:
        return list(span)
    start = max(span[0], int(partial.group(1)))
    end = int(partial.group(2)) if span[1] is None else min(span[1], int(partial.group(2)))
    return [start, end] if start <= end else None


def _last_contents(events: Sequence["ReplayEvent"], before: int) -> dict[str, tuple[str, bool]]:
    """Each call's last non-empty result content before ``before`` and whether it is complete."""
    last: dict[str, tuple[str, bool]] = {}
    for event in events[:before]:
        if event.kind == "tool_result" and event.call_id and event.content:
            complete = event.result_status == "complete" and not _TRUNCATION.search(event.content)
            last[event.call_id] = (event.content, complete)
    return last


def _last_results(events: Sequence["ReplayEvent"], before: int) -> dict[str, "ReplayEvent"]:
    """Each call's last result event before ``before`` (content may be empty)."""
    last: dict[str, "ReplayEvent"] = {}
    for event in events[:before]:
        if event.kind == "tool_result" and event.call_id:
            last[event.call_id] = event
    return last


_PREFIX_SCAN_KEY = "\x00evidence-prefix-scan"


class _PrefixScan:
    """Incremental ``_visible_calls`` / ``_last_contents`` / ``_last_results``.

    The builder asks for the same three prefix views at every tool call, each
    of which used to rescan the whole prefix.  One forward sweep maintains
    them; callers may move backwards (a new build pass), which rewinds once.
    """

    __slots__ = ("events", "calls", "cache", "position", "visible", "contents",
                 "results", "reset_at", "rejected", "compacted_originals")

    def __init__(self, events, calls, cache):
        self.events = events
        self.calls = calls
        self.cache = cache
        self.position = 0
        self.visible: list[_Visible] = []
        self.contents: dict[str, tuple[str, bool]] = {}
        self.results: dict[str, "ReplayEvent"] = {}
        self.reset_at = -1
        self.rejected: set = set()
        self.compacted_originals: set = set()

    def _rewind(self) -> None:
        self.position = 0
        self.visible = []
        self.contents = {}
        self.results = {}
        self.reset_at = -1
        self.rejected = set()
        self.compacted_originals = set()

    def advance(self, before: int) -> None:
        if before < self.position:
            self._rewind()
        events, calls, cache = self.events, self.calls, self.cache
        while self.position < before:
            index = self.position
            event = events[index]
            kind = event.kind
            if kind == "tool_call" and event.call_id and event.call_id in calls:
                item = cache.get(event.call_id)
                if item is None or item.request_at != index:
                    item = visible_call(event.call_id, index, calls[event.call_id])
                    cache[event.call_id] = item
                self.visible.append(item)
            elif kind == "tool_result" and event.call_id:
                self.results[event.call_id] = event
                if event.content:
                    complete = (event.result_status == "complete"
                                and not _TRUNCATION.search(event.content))
                    self.contents[event.call_id] = (event.content, complete)
            if kind == "tool_result" and TOOL_WRITE_VALIDATION_REJECTED.search(event.content or ""):
                self.rejected.add(event.call_id)
            if kind == "context_reset":
                self.reset_at = index
            if kind == "context_trim":
                self.compacted_originals.update(
                    event.source_ref.get("compacted_tool_ids", ()))
            self.position += 1


def _prefix_scan(events, calls, before: int, cache: dict | None) -> _PrefixScan | None:
    if cache is None:
        return None
    scan = cache.get(_PREFIX_SCAN_KEY)
    if (scan is None or scan.events is not events or scan.calls is not calls):
        scan = _PrefixScan(events, calls, cache)
        cache[_PREFIX_SCAN_KEY] = scan
    scan.advance(before)
    return scan


def _forgotten_by(compacted_originals: set, adapted: "AdaptedCall") -> bool:
    original = _original_id(adapted)
    return original is not None and original in compacted_originals


def _latest_end_excluding(ends: list[tuple[float, str]]):
    """``f(owner)`` = latest end among ``ends`` not owned by ``owner``."""
    top = sorted(ends, reverse=True)[:2]

    def latest(owner: str) -> float:
        for end, call_id in top:
            if call_id != owner:
                return end
        return -math.inf
    return latest


def end_of(state: "CallState | None") -> float:
    """When a call stopped affecting later observations.

    A call that never ran is over before anything starts; one without an end
    (including a background task with no end evidence) is still running.
    """
    if state is not None and state.status == "not_executed":
        return -math.inf
    if state is None or state.execution_ended_at is None:
        return math.inf
    return state.execution_ended_at


def _resets(event: "ReplayEvent") -> bool:
    return (event.kind == "context_reset" or is_human_message(event) or message_effect_unknown(event)
            or (event.kind == "tool_result" and bool(tool_result_user_text(event.content or ""))))


def _original_id(adapted: "AdaptedCall") -> str | None:
    return getattr(adapted.call, "original_call_id", None) or _mapping(adapted.call).get("original_call_id")


def _forgotten(events, adapted):
    original = _original_id(adapted)
    return any(event.kind == "context_trim" and original is not None
               and original in event.source_ref.get("compacted_tool_ids", ()) for event in events)


def _apply_edit(content: str, exact: bool, edit: Mapping) -> tuple[str, bool] | None:
    old, new = edit.get("old_string"), edit.get("new_string")
    if not isinstance(old, str) or not old or not isinstance(new, str):
        return None
    count = -1 if edit.get("replace_all") else 1
    if old in content:
        return content.replace(old, new, count), exact
    def normalized(text):
        return text.replace("\r\n", "\n").translate(str.maketrans("‘’“”", "''\"\""))
    content, old, new = normalized(content), normalized(old), normalized(new)
    if old in content:
        return content.replace(old, new, count), False
    if not exact and old in content + "\n":
        return (content + "\n").replace(old, new, count), False
    return None


def _patch_text_of(adapted: "AdaptedCall") -> str | None:
    args = _mapping(adapted.parameters)
    patch = args.get("patch")
    if isinstance(patch, str):
        return patch
    if adapted.family == "opencode" and isinstance(args.get("patchText"), str):
        return args["patchText"]
    if adapted.family == "copilot_cli":
        # The patch rides in the ``input`` argument; the log sometimes keeps
        # only its JSON envelope string.
        patch = args.get("input")
        if not isinstance(patch, str) and isinstance(adapted.parameters, str) \
                and adapted.parameters.strip().startswith("{"):
            try:
                decoded = json.loads(adapted.parameters)
            except json.JSONDecodeError:
                decoded = None
            if isinstance(decoded, Mapping):
                patch = decoded.get("input")
        if isinstance(patch, str):
            return patch
    if isinstance(adapted.parameters, str) and "*** " in adapted.parameters:
        return adapted.parameters
    return None


def _write_content_of(adapted: "AdaptedCall", args: Mapping) -> str | None:
    """A whole write's complete content input under any of the clients' keys."""
    value = args.get("content")
    if isinstance(value, str):
        return value
    if adapted.family == "antigravity":
        for key in ("CodeContent", "Content"):
            value = args.get(key)
            if isinstance(value, str):
                return value
    if adapted.family == "copilot_cli" and isinstance(args.get("file_text"), str):
        return args["file_text"]
    return None


def _edit_pairs(adapted: "AdaptedCall") -> list[tuple[str, str, bool]] | None:
    """Every (old, new, replace_all) pair a write call states, if complete."""
    args = _mapping(adapted.parameters)
    edits = args.get("edits")
    if not (isinstance(edits, list) and edits):
        # Antigravity renders the same call with chunk entries.
        edits = args.get("ReplacementChunks")
    if isinstance(edits, list) and edits:
        pairs = []
        for edit in edits:
            if not isinstance(edit, Mapping):
                return None
            old = edit.get("old_string")
            new = edit.get("new_string")
            if not isinstance(old, str) or not isinstance(new, str):
                old, new = _camelcase_edit_strings(edit)
            if not isinstance(old, str) or not isinstance(new, str):
                return None
            pairs.append((old, new, bool(
                edit.get("replace_all") or edit.get("replaceAll") or edit.get("AllowMultiple"))))
        return pairs
    old = args.get("old_string")
    new = args.get("new_string")
    if not isinstance(old, str) or not isinstance(new, str):
        # SpecStory / Cursor render the same edit with camelCase keys.
        old, new = _camelcase_edit_strings(args)
    if not isinstance(old, str) or not isinstance(new, str):
        return None
    return [(old, new, bool(args.get("replace_all") or args.get("replaceAll")))]


def _apply_patch_text(content: str, patch: str) -> tuple[str, bool] | None:
    """Apply one Codex ``apply_patch`` envelope to known content."""
    lines = patch.strip().splitlines()
    if (len(lines) < 2 or lines[0].strip() != "*** Begin Patch"
            or lines[-1].strip() != "*** End Patch"):
        return None
    sections: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for line in lines[1:-1]:
        if line.startswith("*** Update File: "):
            current = {"kind": "update", "path": line[len("*** Update File: "):].strip(), "hunks": []}
            sections.append(current)
        elif line.startswith("*** Add File: "):
            current = {"kind": "add", "path": line[len("*** Add File: "):].strip(), "hunks": [[]]}
            sections.append(current)
        elif line.startswith("*** Delete File: "):
            current = {"kind": "delete", "path": line[len("*** Delete File: "):].strip(), "hunks": []}
            sections.append(current)
        elif line.startswith("*** Move to: "):
            if current is None:
                return None
            current["move"] = line[len("*** Move to: "):].strip()
        elif line.startswith("@@"):
            if current is None or current["kind"] != "update":
                return None
            current["hunks"].append([])
        elif current is not None and current["kind"] in {"update", "add"}:
            if not current["hunks"]:
                current["hunks"].append([])
            current["hunks"][-1].append(line)
        else:
            return None
    if len(sections) != 1:
        return None
    section = sections[0]
    if section.get("move"):
        return None
    if section["kind"] == "add":
        text = "\n".join(line[1:] for line in section["hunks"][0] if line.startswith("+"))
        return text, True
    if section["kind"] == "delete":
        return "", True
    file_lines = content.split("\n")
    for hunk in section["hunks"]:
        before: list[str] = []
        after: list[str] = []
        for line in hunk:
            if not line:
                before.append("")
                after.append("")
                continue
            tag, text = line[0], line[1:]
            if tag == " ":
                before.append(text)
                after.append(text)
            elif tag == "-":
                before.append(text)
            elif tag == "+":
                after.append(text)
            elif tag == "\\":
                continue
            else:
                return None
        if not before:
            return None
        positions = [
            index for index in range(len(file_lines) - len(before) + 1)
            if file_lines[index:index + len(before)] == before
        ]
        if len(positions) != 1:
            return None
        index = positions[0]
        file_lines[index:index + len(before)] = after
    return "\n".join(file_lines), True


def _apply_adapted_write(
    adapted: "AdaptedCall", content: str, exact: bool
) -> tuple[str, bool] | None:
    """Apply one whole write call to known content, or abstain."""
    args = _mapping(adapted.parameters)
    name = adapted.tool_action.tool_name
    patch = _patch_text_of(adapted)
    if patch is not None:
        return _apply_patch_text(content, patch)
    if name == "Write" or adapted.operation == "file_write":
        value = _write_content_of(adapted, args)
        return (value, True) if isinstance(value, str) else None
    pairs = _edit_pairs(adapted)
    if pairs is None:
        return None
    for old, new, replace_all in pairs:
        applied = _apply_edit(
            content, exact,
            {"old_string": old, "new_string": new, "replace_all": replace_all},
        )
        if applied is None:
            return None
        content, exact = applied
    return content, exact


def _line_hash(line: str) -> str:
    return hashlib.sha1(line.rstrip("\r").encode("utf-8")).hexdigest()[:16]


def _line_hashes(text: str) -> set[str]:
    return {_line_hash(line) for line in text.split("\n") if line.strip()}


def _added_line_hashes(adapted: "AdaptedCall") -> list[str]:
    """Hashes of nonblank lines an edit adds: in the new text, not the old."""
    patch = _patch_text_of(adapted)
    if patch is not None:
        lines = patch.strip().splitlines()
        if (len(lines) < 2 or lines[0].strip() != "*** Begin Patch"
                or lines[-1].strip() != "*** End Patch"):
            return []
        removed = {_line_hash(line[1:]) for line in lines[1:-1]
                   if line.startswith("-") and not line.startswith("---") and line[1:].strip()}
        added = {_line_hash(line[1:]) for line in lines[1:-1]
                 if line.startswith("+") and not line.startswith("+++") and line[1:].strip()}
        return sorted(added - removed)
    pairs = _edit_pairs(adapted)
    if not pairs:
        return []
    hashes: set[str] = set()
    for old, new, _replace_all in pairs:
        if len(old) > 2_000_000 or len(new) > 2_000_000:
            continue
        old_lines = {_line_hash(line) for line in old.split("\n") if line.strip()}
        new_lines = {_line_hash(line) for line in new.split("\n") if line.strip()}
        hashes.update(new_lines - old_lines)
    return sorted(hashes)


def _adapted_single_path(adapted: "AdaptedCall") -> str | None:
    args = _mapping(adapted.parameters)
    target = args.get("file_path")
    if not isinstance(target, str) or not target:
        targets = adapted.write_targets or ()
        target = targets[0] if len(targets) == 1 else None
    return normalize_path(target, adapted.cwd) if isinstance(target, str) and target else None


def _patch_whole_file_target(adapted: "AdaptedCall") -> bool | None:
    """Whether a patch replaces its single file wholesale (add/delete only)."""
    patch = _patch_text_of(adapted)
    if not isinstance(patch, str):
        return None
    kinds: list[str] = []
    for line in patch.splitlines():
        for kind in ("Update File", "Add File", "Delete File"):
            if line.startswith(f"*** {kind}:"):
                kinds.append(kind)
    if kinds and all(kind != "Update File" for kind in kinds):
        return True
    return None


_D1_PARTIAL_WRITE_KEYS = frozenset({
    "edits", "old_string", "oldString", "oldText", "old_str", "oldContent",
    "Target", "TargetContent", "insert_line", "insertLine", "start_line",
    "line_number", "patch", "patchText", "diff",
})

# RQ1_D1_RANGE_PARTIAL: line-range spellings that also prove a range-scoped
# edit rather than a whole-file rewrite (e.g. the specstory textEditGroup
# adapter's ``line_ranges``).
_D1_RANGE_WRITE_KEYS = frozenset({
    "line_ranges", "lineRanges", "line_range", "ranges", "startLine",
    "endLine", "line",
})


def _write_target_for_content(adapted: "AdaptedCall") -> tuple[str, bool] | None:
    """The one path a pending write covers, with whether it rewrites the file."""
    name = adapted.tool_action.tool_name
    targets = adapted.write_targets or ()
    if adapted.operation == "shell_command":
        command = adapted.tool_action.command
        target = _command_whole_file_target(command)
        return (normalize_path(target, adapted.cwd), True) if target else None
    if name == "MultiEdit":
        # The Claude adapter has no MultiEdit mapping; its request still names
        # exactly one file.
        path = _adapted_single_path(adapted)
        return (path, False) if path else None
    if len(targets) != 1:
        return None
    path = normalize_path(targets[0], adapted.cwd)
    if name == "Write" or adapted.operation == "file_write":
        # Non-canonical write tools (specstory textEditGroup, custom edit
        # forms) all map to file_write; arguments that name a line range or
        # an old/new pair prove a partial edit, not a whole-file rewrite.
        args = _mapping(adapted.parameters)
        if (_D1_PARTIAL_WRITE_KEYS & args.keys()
                or _edit_pairs(adapted)
                or (settings.enabled("RQ1_D1_RANGE_PARTIAL")
                    and _D1_RANGE_WRITE_KEYS & args.keys())):
            return path, False
        return path, True
    if adapted.operation in {"file_edit", "patch", "notebook_edit"}:
        whole = _patch_whole_file_target(adapted)
        if whole:
            return path, True
        return path, False
    return None


_D1_MOVE_HEADS = {"cp", "mv", "copy", "move", "move-item", "copy-item", "install"}
_D1_WRITE_CALL = re.compile(
    r"""Path\(\s*['"](?P<path>[^'"]+)['"]\s*\)\s*\.\s*"""
    r"""(?:write_text|write_bytes)\s*\(""")
_D1_OPEN_WRITE = re.compile(
    r"""open\(\s*['"](?P<path>[^'"]+)['"]\s*,\s*['"](?:w|wb|x|xt|wt)\b""")
_D1_TO_FILE = re.compile(
    r"""\.toFile\(\s*['"](?P<path>[^'"]+)['"]""")
_D1_FS_WRITE = re.compile(
    r"""(?:writeFileSync|writeFile)\(\s*['"](?P<path>[^'"]+)['"]""")
_D1_PS_CONTENT = re.compile(
    r"""(?i)\b(?:Set-Content|Out-File)\s+(?:-(?:Path|FilePath)\s+)?['"]?(?P<path>[^\s'"|&;]+)""")
_D1_APPLY_PATCH_TARGET = re.compile(
    r"\*\*\*\s+(?:Add File|Delete File):\s*(?P<path>[^\n]+)")


def _chain_head(word: str) -> str:
    head = word.strip("'\"").replace("\\", "/").rsplit("/", 1)[-1].casefold()
    for suffix in (".exe", ".bat", ".cmd", ".ps1"):
        if head.endswith(suffix):
            return head[: -len(suffix)]
    return head


def _d1_strip_heredoc_bodies(segment: str) -> str:
    """Drop heredoc body lines: their text is stdin data, not shell syntax."""
    lines = segment.split("\n")
    out: list[str] = []
    skipping: str | None = None
    for line in lines:
        if skipping is not None:
            if line.strip() == skipping:
                skipping = None
            continue
        out.append(line)
        match = re.search(r"<<-?\s*['\"]?(\w+)", line)
        if match:
            skipping = match.group(1)
    return "\n".join(out)


_D1_CODE_HEREDOC_HEADS = {
    "python", "python2", "python3", "py", "node", "nodejs", "deno", "bun",
    "ruby", "perl", "php", "pwsh", "powershell", "bash", "sh", "zsh", "ksh",
    "julia", "apply_patch",
}


def _d1_heredoc_blocks(command: str) -> list[str]:
    """Every ``<<DELIM`` invocation together with its body, in order."""
    lines = command.split("\n")
    blocks: list[list[str]] = []
    current: list[str] | None = None
    ending: str | None = None
    for line in lines:
        if current is not None:
            current.append(line)
            if line.strip() == ending:
                blocks.append(current)
                current = None
                ending = None
            continue
        match = re.search(r"<<-?\s*['\"]?(\w+)", line)
        if match:
            current = [line]
            ending = match.group(1)
    if current is not None:
        blocks.append(current)
    return ["\n".join(block) for block in blocks]


def _d1_heredoc_data_lines(command: str) -> set[int]:
    """Line numbers of heredoc bodies that carry inert data, not code.

    A body feeding an interpreter (``python - <<PY``) is code whose write
    calls really run; a body feeding ``cat``/``tee``/``git commit -F`` text
    sinks is data whose ``>`` characters and code-looking text are not shell
    syntax and must not synthesize write targets.
    """
    lines = command.split("\n")
    data: set[int] = set()
    skipping: str | None = None
    code = False
    for index, line in enumerate(lines):
        if skipping is not None:
            if line.strip() == skipping:
                skipping = None
                continue
            if not code:
                data.add(index)
            continue
        match = re.search(r"<<-?\s*['\"]?(\w+)", line)
        if match:
            skipping = match.group(1)
            prefix = re.split(r"&&|\|\||[|;&]", line[: match.start()])[-1]
            head = _chain_head(prefix.strip().split(" ", 1)[0]) if prefix.strip() else ""
            code = head in _D1_CODE_HEREDOC_HEADS
    return data


def _command_segment_targets(segment: str) -> tuple[str, ...]:
    """Every file one shell segment provably replaces, as a tuple."""
    stripped = _d1_strip_heredoc_bodies(segment)
    try:
        lexer = shlex.shlex(stripped, posix=False, punctuation_chars="|&;<>()")
        lexer.whitespace_split = True
        words = list(lexer)
    except ValueError:
        words = []
    targets: list[str] = []
    chains = [[]]
    for word in words:
        if word == "|":
            chains.append([])
        else:
            chains[-1].append(word)
    for chain in chains:
        if not chain:
            continue
        head = _chain_head(chain[0])
        args = [word.strip("'\"") for word in chain[1:]]
        if head in _D1_MOVE_HEADS:
            sources = [word for word in args if word and not word.startswith("-")]
            dir_copy = (
                head in {"cp", "copy", "install"}
                and any(re.fullmatch(r"-[a-zA-Z]*[arRdD][a-zA-Z]*", word)
                        or word in {"--recursive", "--archive", "--directory",
                                    "--parents"}
                        for word in args)
            ) or (
                head in {"move-item", "copy-item"}
                and any(word.casefold() == "-recurse" for word in args)
            )
            if not dir_copy and len(sources) == 2:
                source, destination = sources
                if destination.endswith(("/", "\\")):
                    destination = destination.rstrip("/\\") + "/" + posixpath.basename(
                        source.replace("\\", "/"))
                targets.append(destination)
        elif head == "tee" and not any(word in {"-a", "--append"} for word in args):
            targets.extend(word for word in args if word and not word.startswith("-"))
        elif head == "apply_patch" or (head in {"bash", "sh"} and "*** " in segment):
            targets.extend(
                match.group("path").strip().strip("'\"")
                for match in _D1_APPLY_PATCH_TARGET.finditer(segment)
            )
        for index, word in enumerate(chain):
            if word in {">", "&>"} or re.fullmatch(r"[12]>", word):
                previous = chain[index - 1] if index else ""
                if previous.endswith(("-", "=", "<", ">", "!")):
                    continue
                if (settings.enabled("RQ1_P_D1FP_BRACE_TARGET")
                        and previous.endswith(":") and "{" in previous):
                    # ``{name:>width}`` inside a format string lexes a stray
                    # ``>``; the fragment before it is no command to redirect.
                    continue
                if index + 1 < len(chain) and not _bare(chain[index + 1]).startswith("&"):
                    targets.append(_bare(chain[index + 1]))
    for pattern in (_D1_WRITE_CALL, _D1_OPEN_WRITE, _D1_TO_FILE, _D1_FS_WRITE,
                    _D1_PS_CONTENT):
        targets.extend(match.group("path") for match in pattern.finditer(segment))
    targets = [target for target in targets if _d1_provable_target(target)]
    return tuple(dict.fromkeys(targets))


def _command_segment_target(segment: str) -> str | None:
    """The file one shell segment replaces wholesale, if provable."""
    targets = _command_segment_targets(segment)
    return targets[0] if len(targets) == 1 else None


_D1_NULL_TARGETS = frozenset({"/dev/null", "/dev/zero", "/dev/stdout",
                              "/dev/stderr", "/dev/stdin", "nul", "nul:",
                              "$null", "con", "con:"})


def _d1_provable_target(path: str) -> bool:
    """Whether the extracted target can stand in as a real file path.

    ``2>/dev/null``-style sinks discard output.  ``$tmpdir/x`` carries a
    shell variable we cannot resolve, and a target with whitespace or
    parentheses is regex debris, not a path.
    """
    target = path.strip("'\"")
    if not target or target.replace("\\", "/").casefold() in _D1_NULL_TARGETS:
        return False
    if "$" in target or re.search(r"[\s()]", target):
        return False
    if re.fullmatch(r"\d+", target):
        # ``cmd > 0``-style debris: fd numbers, not files.
        return False
    if settings.enabled("RQ1_P_D1FP_BRACE_TARGET") and re.search(r"[{}]", target):
        # ``{x:>4}`` format-spec or brace-expansion debris: no file name here.
        return False
    # A target must carry at least one path-ish or word character; ``=`` and
    # other operator debris are not file names.
    return bool(re.search(r"[A-Za-z0-9_./\\~$-]", target))


def _bare(word: str) -> str:
    return word.strip("'\"")


def _command_whole_file_target(command: str | None) -> str | None:
    """The file a command replaces wholesale, if provable.

    Recognized forms per segment: ``cp``/``mv``/``copy``/``move``/
    ``Move-Item``/``Copy-Item``/``install`` destinations, truncating ``>``
    redirects, ``tee``, ``apply_patch`` add/delete sections, Python
    ``write_text``/``write_bytes``/``open(,'w')``, ``.toFile()`` and
    ``writeFileSync`` calls, and PowerShell ``Set-Content``/``Out-File``.
    Ambiguous commands (several distinct targets, appends) abstain.
    """
    if not isinstance(command, str) or not command.strip():
        return None
    targets: list[str] = []
    # Heredoc bodies must be stripped before splitting: ``&&`` or ``>`` text
    # inside a body would otherwise break segments and fake redirect targets.
    for segment in re.split(r"&&|\|\||;", _d1_strip_heredoc_bodies(command)):
        target = _command_segment_target(segment)
        if target:
            targets.append(target)
    # Write-call regexes run on the raw command: they fire inside interpreter
    # heredocs (``python - <<PY``) but not inside data heredocs, whose lines
    # are inert text.
    data_lines = _d1_heredoc_data_lines(command)
    for line_number, line in enumerate(command.split("\n")):
        if line_number in data_lines:
            continue
        for pattern in (_D1_WRITE_CALL, _D1_OPEN_WRITE, _D1_TO_FILE,
                        _D1_FS_WRITE, _D1_PS_CONTENT, _D1_APPLY_PATCH_TARGET):
            targets.extend(match.group("path").strip().strip("'\"")
                           for match in pattern.finditer(line))
    targets = [target for target in targets if _d1_provable_target(target)]
    unique = [target for target in dict.fromkeys(targets)]
    return unique[0] if len(unique) == 1 else None


def _detail_edit_pairs(raw: object) -> list[tuple[str, str]]:
    if not isinstance(raw, str) or not raw:
        return []
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return []
    if not isinstance(payload, dict):
        return []
    edits = payload.get("edits")
    if not (isinstance(edits, list) and edits):
        # Antigravity renders the same call with chunk entries.
        edits = payload.get("ReplacementChunks")
    if isinstance(edits, list):
        pairs = []
        for edit in edits:
            if isinstance(edit, Mapping):
                old = edit.get("old_string")
                new = edit.get("new_string")
                if not isinstance(old, str) or not isinstance(new, str):
                    old, new = _camelcase_edit_strings(edit)
                if isinstance(old, str) and isinstance(new, str):
                    pairs.append((old, new))
        return pairs
    old = payload.get("old_string")
    new = payload.get("new_string")
    if not isinstance(old, str) or not isinstance(new, str):
        old, new = _camelcase_edit_strings(payload)
    return [(old, new)] if isinstance(old, str) and isinstance(new, str) else []


def d1_restores_prior_old(prior_detail: object, pending_detail: object) -> bool:
    """Whether the later edit writes exactly the text the earlier edit replaced."""
    prior = _detail_edit_pairs(prior_detail)
    pending = _detail_edit_pairs(pending_detail)
    if not prior or not pending:
        return False
    prior_old = "\n".join(old for old, _new in prior).strip()
    pending_written = "\n".join(new for _old, new in pending).strip()
    return bool(prior_old) and pending_written == prior_old


def d1_replaces_prior_new(prior_detail: object, pending_detail: object) -> bool:
    """Whether one later edit replaces the earlier edit's whole new text."""
    prior = _detail_edit_pairs(prior_detail)
    pending = _detail_edit_pairs(pending_detail)
    if not prior or not pending:
        return False
    prior_new = "\n".join(new for _old, new in prior).strip()
    return bool(prior_new) and any(old.strip() == prior_new for old, _new in pending)


def d1_removes_added_lines(prior_detail: object, pending_detail: object) -> bool:
    """Whether a later edit's replaced range contains all lines the prior added."""
    prior = _detail_edit_pairs(prior_detail)
    pending = _detail_edit_pairs(pending_detail)
    if not prior or not pending:
        return False
    added: set[str] = set()
    for old, new in prior:
        added.update(_line_hash(line) for line in new.split("\n") if line.strip())
        added.difference_update(_line_hash(line) for line in old.split("\n") if line.strip())
    pending_old: set[str] = set()
    pending_new: set[str] = set()
    for old, new in pending:
        pending_old.update(_line_hash(line) for line in old.split("\n") if line.strip())
        pending_new.update(_line_hash(line) for line in new.split("\n") if line.strip())
    prior_old = "\n".join(old for old, _new in prior).strip()
    prior_new = "\n".join(new for _old, new in prior).strip()
    pending_replaced = "\n".join(old for old, _new in pending)
    pending_written = "\n".join(new for _old, new in pending).strip()
    # Replacing the whole text the earlier edit wrote supersedes that write —
    # unless added lines of substance survive in the replacement (m0375 keeps
    # most of the block; m0473 only re-adds a closing brace).
    if prior_new and prior_new in pending_replaced:
        if not added:
            return False
        line_text = {
            _line_hash(line): line.strip()
            for _old, new in prior
            for line in new.split("\n")
            if line.strip()
        }
        return not any(
            re.search(r"\w", line_text.get(h, ""))
            for h in added & pending_new
        )
    # Lines the earlier edit added that the later edit re-writes survive the
    # replacement, so the overwrite is partial no matter what else matches.
    if added and (added & pending_new):
        return False
    if not added:
        return False
    if added <= pending_old:
        return True
    # A truncated export can hide part of the later old_string; restoring the
    # exact earlier old text is proof.
    return bool(prior_old) and pending_written == prior_old


def d1_write_evidence(
    events: Sequence["ReplayEvent"], calls: Mapping[str, "AdaptedCall"],
    states: Mapping[str, "CallState"], *, pending_call_id: str, request_at: int,
    cache: dict[str, _Visible] | None = None,
) -> dict[str, Any] | None:
    """Content facts D.1 needs for one pending write, or ``None``."""
    if not settings.enabled("RQ1_A3_D1_SPEC"):
        return None
    adapted = calls[pending_call_id]
    target = _write_target_for_content(adapted)
    if target is None:
        return None
    path, whole_file = target
    added = _added_line_hashes(adapted)
    evidence: dict[str, Any] = {
        "path": path, "whole_file": whole_file, "added_lines": added,
    }
    if whole_file:
        # The replacement's own line set lets the caller keep an earlier write
        # whose added lines survive in the new content (a partial overwrite).
        content = _write_content_of(adapted, _mapping(adapted.parameters))
        if content is None:
            patch = _patch_text_of(adapted)
            if isinstance(patch, str):
                applied = _apply_patch_text("", patch)
                content = applied[0] if applied is not None else None
        if isinstance(content, str) and len(content) <= 2_000_000:
            evidence["content_lines"] = sorted(_line_hashes(content))
        return evidence
    known = _known_file_content(
        events, calls, states, path=path, request_at=request_at, cache=cache, broad=True,
    )
    if known is None:
        return evidence
    # Huge files are not worth copying and hashing for one line-level fact; an
    # unknown after-content is an abstention, never a guess.
    if len(known[0]) > 2_000_000:
        return evidence
    applied = _apply_adapted_write(adapted, known[0], known[1])
    if applied is not None and len(applied[0]) <= 2_000_000:
        evidence["content_lines"] = sorted(_line_hashes(applied[0]))
    return evidence


def _whole_read(adapted, content):
    args = _mapping(adapted.parameters)
    limit = args.get("limit")
    if (not adapted.request_complete or args.get("offset") not in (None, 0, 1)
            or (limit is not None and (type(limit) is not int or limit <= 0))):
        return None
    if _UNCHANGED_STUB.match(content or ""):
        return None
    if re.fullmatch(r"\s*<system-reminder>\s*Warning: the file exists but the contents are empty\s*</system-reminder>\s*", content):
        return ""
    if _PARTIAL_VIEW.search(content) or "shorter than the provided offset" in content:
        return None
    lines = content.split("\n<system-reminder>", 1)[0].rstrip("\n").split("\n")
    if len(lines) >= (limit if limit is not None else _READ_DEFAULT_LIMIT):
        return None
    output = []
    for number, line in enumerate(lines, 1):
        match = re.fullmatch(r" *(\d+)(?:→|\t)(.*)", line)
        if match is None or int(match[1]) != number or len(match[2]) >= 2000:
            return None
        output.append(match[2])
    return "\n".join(output)


def _known_file_content(events, calls, states, *, path, request_at, cache=None,
                        broad: bool = False):
    scan = _prefix_scan(events, calls, request_at, cache)
    if scan is not None:
        visible, contents, results = scan.visible, scan.contents, scan.results
    else:
        visible = _visible_calls(events, calls, request_at, cache)
        contents = _last_contents(events, request_at)
        results = _last_results(events, request_at)
    structured_enabled = settings.enabled("RQ1_P_C2_ORIGINAL_FILE")

    def same(item, value: str) -> bool:
        if len(item.paths) != 1:
            return False
        if settings.enabled("RQ1_P_C2_ORIGINAL_FILE"):
            return may_be_same_file(item.paths[0], value)
        return item.paths == (value,)

    source = None
    structured_origin = False
    for item in visible:
        adapted, state = calls[item.call_id], states.get(item.call_id)
        if (adapted.family != "claude" and not broad) or state is None or state.status != "success":
            continue
        if state.execution_ended_at is None or state.execution_ended_at >= request_at:
            continue
        name = adapted.tool_action.tool_name
        args = _mapping(adapted.parameters)
        result = results.get(item.call_id)
        source_ref = (result.source_ref if result is not None else None) or {}
        structured_file = source_ref.get("file_content")
        structured_original = source_ref.get("original_file")
        content_value = _write_content_of(adapted, args)
        if (name == "Write" and same(item, path)
                and isinstance(content_value, str)
                and len(content_value) <= 2_000_000):
            source = item, content_value, True
            structured_origin = False
        elif (structured_enabled and name == "Read" and same(item, path)
              and isinstance(structured_file, str) and len(structured_file) <= 2_000_000
              and source_ref.get("file_lines") == source_ref.get("file_total")
              and source_ref.get("file_start") in (None, 1)
              and not state.background):
            # The client recorded the whole file it returned; the transcript's
            # rendered text may omit or number lines.
            source = item, structured_file, False
            structured_origin = True
        elif (structured_enabled and name in {"Edit", "MultiEdit"}
              and (same(item, path) or (
                  _adapted_single_path(adapted) is not None
                  and may_be_same_file(_adapted_single_path(adapted), path)))
              and isinstance(structured_original, str)
              and len(structured_original) <= 2_000_000):
            # ``originalFile`` is the file before this edit; applying the edit
            # gives the full content after it.
            applied = _apply_adapted_write(adapted, structured_original, True)
            if applied is not None:
                source = item, applied[0], applied[1]
                structured_origin = True
        elif name == "Read" and same(item, path) and not state.background:
            text, complete = contents.get(item.call_id, ("", False))
            if isinstance(text, str) and len(text) > 2_000_000:
                continue
            parsed = _whole_read(adapted, text) if complete else None
            if parsed is not None:
                source = item, parsed, False
                structured_origin = False
        elif (broad and adapted.shell_read is not None and same(item, path)
              and item.ranges == ((1, None),) and not item.numbered and not state.background):
            text, complete = contents.get(item.call_id, ("", False))
            if complete and isinstance(text, str) and len(text) <= 2_000_000:
                # A shell read's text is the file's lines, not necessarily its
                # exact bytes (the transport may drop a trailing newline).
                source = item, text.split("\n<system-reminder>", 1)[0].rstrip("\n"), False
                structured_origin = False
    if source is None:
        return None
    origin, content, exact = source
    between = events[origin.request_at + 1:request_at]
    if structured_origin:
        # A client-recorded file content is not erased by a new user turn: only
        # compaction, a user rejection, or a change to the file invalidates it.
        reset = any(
            event.kind == "context_reset"
            or message_effect_unknown(event)
            or (event.kind == "tool_result" and bool(tool_result_user_text(event.content or "")))
            for event in between
        )
    else:
        reset = any(_resets(event) for event in between)
    if (reset or _forgotten(between, calls[origin.call_id])
            or any(event.kind in {"message", "tool_result"} and re.search(
                r"modified(?: since read)?, either by the user or by a linter", event.content or "", re.I)
                   for event in between)):
        return None
    rejected = (scan.rejected if scan is not None else
                {event.call_id for event in events[:request_at]
                 if event.kind == "tool_result" and TOOL_WRITE_VALIDATION_REJECTED.search(event.content or "")})
    for item in visible:
        if item.call_id == origin.call_id:
            continue
        adapted, state = calls[item.call_id], states.get(item.call_id)
        name = adapted.tool_action.tool_name
        if state is not None and state.status == "not_executed":
            continue
        if name in {"Edit", "MultiEdit", "Write", "NotebookEdit"} and item.call_id in rejected:
            continue
        end = state.execution_ended_at if state and state.execution_ended_at is not None else math.inf
        if end <= origin.request_at:
            continue
        same_file_write = item.evidence.change == FILES and any(
            may_be_same_file(written, path) for written in item.paths)
        multi_edit = adapted.tool_action.tool_name == "MultiEdit"
        if broad and multi_edit and _adapted_single_path(adapted) == path:
            same_file_write = True
        if (broad and same_file_write
                and item.request_at > origin.request_at):
            if state is None or state.status != "success" or end >= request_at:
                return None
            applied = _apply_adapted_write(adapted, content, exact)
            if applied is None:
                return None
            content, exact = applied
        elif (adapted.family == "claude" and name == "Edit" and item.paths == (path,)
                and item.request_at > origin.request_at):
            if state is None or state.status != "success" or end >= request_at:
                return None
            applied = _apply_edit(content, exact, _mapping(adapted.parameters))
            if applied is None:
                return None
            content, exact = applied
        elif item.evidence.change == UNKNOWN or same_file_write:
            if structured_origin and item.evidence.change == UNKNOWN and not same_file_write:
                # A query or container/image operation does not write this file.
                if _command_may_change_file(adapted, path):
                    return None
                continue
            return None
    return content, exact, origin.call_id


def known_file_content(
    events: Sequence["ReplayEvent"], calls: Mapping[str, "AdaptedCall"],
    states: Mapping[str, "CallState"], *, path: str, request_at: int,
    cache: dict[str, _Visible] | None = None,
) -> tuple[str, bool] | None:
    """Complete current content, with whether its bytes are known exactly."""
    known = _known_file_content(events, calls, states, path=path, request_at=request_at, cache=cache)
    return known[:2] if known is not None else None


def _read_numbers(content: str) -> list[int]:
    """The consecutive line numbers a Claude ``Read`` result shows, else ``[]``."""
    lines = content.split("\n<system-reminder>", 1)[0].rstrip("\n").split("\n")
    numbers: list[int] = []
    for line in lines:
        match = re.fullmatch(r" *(\d+)(?:→|\t)(.*)", line)
        if match is None or len(match.group(2)) >= 2000:
            return []
        numbers.append(int(match.group(1)))
    return numbers


def _read_interval(
    item: "_Visible", adapted: "AdaptedCall", content: str, path_index: int,
) -> tuple[int, int, bool] | None:
    """``(first, last, proves_eof)`` for one successful read result."""
    span = item.ranges[path_index]
    if span is None:
        return None
    name = adapted.tool_action.tool_name
    if item.numbered:
        proven = numbered_output_range(content)
        if proven is None or proven[0] != span[0]:
            return None
        first, last = proven
        return first, last, span[1] is None or last < span[1]
    if name == "Read":
        if _PARTIAL_VIEW.search(content):
            return None
        numbers = _read_numbers(content)
        if not numbers or numbers != list(range(numbers[0], numbers[0] + len(numbers))):
            return None
        if numbers[0] != span[0] or span[1] is None:
            return None
        return numbers[0], numbers[-1], len(numbers) < span[1] - span[0] + 1
    if adapted.shell_read is not None:
        text = content.split("\n<system-reminder>", 1)[0].rstrip("\n")
        lines = text.split("\n") if text else []
        if not lines:
            return None
        limit = None if span[1] is None else span[1] - span[0] + 1
        if limit is not None and len(lines) > limit:
            return None
        return span[0], span[0] + len(lines) - 1, limit is None or len(lines) < limit
    return None


_EVIDENCE_CD_PREFIX = re.compile(
    r"^\s*cd\s+(?P<dir>'[^']*'|\"[^\"]*\"|\S+)\s*&&\s*")


def _command_copy_move_paths(
    command: str, cwd: str | None
) -> tuple[str, str] | None:
    """``(source, destination)`` for a simple ``cp``/``mv``, else ``None``."""
    match = _EVIDENCE_CD_PREFIX.match(command)
    directory = match.group("dir").strip("'\"") if match is not None else None
    rest = command[match.end():] if match is not None else command
    try:
        words = shlex.split(rest, posix=True)
    except ValueError:
        return None
    if len(words) < 3 or words[0] not in {"cp", "mv"}:
        return None
    operands = [word for word in words[1:] if not word.startswith("-")]
    if len(operands) != 2:
        return None
    source, destination = operands
    base = normalize_path(directory, cwd) if directory else cwd
    source_path = normalize_path(source, base)
    destination_path = normalize_path(destination, base)
    if destination.endswith(("/", "\\")):
        destination_path = posixpath.join(
            destination_path, posixpath.basename(source_path))
    return source_path, destination_path


def _command_known_not_to_change(
    command: str, cwd: str | None, path: str
) -> bool:
    """A ``cp``/``mv`` whose source and destination are both other files."""
    parsed = _command_copy_move_paths(command, cwd)
    if parsed is None:
        return False
    source, destination = parsed
    if may_be_same_file(source, path) or may_be_same_file(destination, path):
        return False
    if path.startswith(destination.rstrip("/") + "/"):
        return False
    name = posixpath.basename(path).casefold()
    if (posixpath.basename(source).casefold() == name
            or posixpath.basename(destination).casefold() == name):
        return False
    return True


_SAFE_QUERY_PROGRAM = re.compile(
    r"^(?:docker|git|ls|dir|find|tree|get-childitem|gci|cat|type|head|tail|wc|"
    r"stat|file|which|where|whoami|pwd|echo|date)\b",
    re.IGNORECASE,
)
_UNSAFE_PROGRAM_WRITE = re.compile(
    r"^(?:npm|yarn|pnpm)\s+(?:install|i|add|remove|rm|uninstall|update|upgrade)\b"
    r"|^(?:pip|pip3|poetry|uv)\s+(?:install|add|remove|uninstall|sync|lock)\b"
    r"|^(?:cargo|go|composer|bundle|gem|apt|apt-get|brew)\s+"
    r"(?:install|add|remove|uninstall|update|upgrade|get|build)\b"
    r"|^git\s+(?:checkout|reset|clean|apply|stash|merge|rebase|pull|switch|restore)\b"
    r"|^(?:make|cmake|ninja)\b",
    re.IGNORECASE,
)
_COMMAND_WRITE_SHAPE = re.compile(
    r"(?:^|[\s;&|])(?:touch|tee|cp|mv|rm)\b|"
    r"(?:^|[\s;&|])(?:sed|perl)\s+-i(?:\S*)?\b",
    flags=re.IGNORECASE,
)
_COMMAND_WRITE_REDIRECT = re.compile(
    r"(?<![<>&])(?:\d*>{1,2}|&>{1,2})(?!&)\s*\S+",
)


def _text_names_path(text: str, path: str, basename: str) -> bool:
    normalized = text.replace("/", "\\").casefold()
    for value in (path, basename):
        if value and re.search(
            rf"(?<![A-Za-z0-9_.-]){re.escape(value)}(?![A-Za-z0-9_.-])",
            normalized,
        ):
            return True
    return False


def _command_may_change_file(
    adapted: "AdaptedCall", path: str
) -> bool:
    """Whether a command that was not classified as a write may still change *path*.

    The definition invalidates known content only for a write to the source, a
    command whose text shows it writes that file (redirect, cp, mv, rm, sed -i),
    or a command that names the source.  Other unknown-effect commands (a query,
    a container/image operation) do not.
    """
    if (adapted.operation == "bookkeeping"
            or adapted.tool_action.tool_name.casefold() in _BOOKKEEPING):
        return False
    command = adapted.tool_action.command
    if not isinstance(command, str) or not command.strip():
        return True
    if _command_known_not_to_change(command, adapted.cwd, path):
        return False
    normalized = normalize_path(path, adapted.cwd)
    basename = posixpath.basename(normalized)
    if _text_names_path(command, normalized, basename):
        return True
    sanitized = re.sub(
        r"\b(?:docker|podman|kubectl)\s+(?:rm|rmi)\b", " ", command,
        flags=re.IGNORECASE,
    )
    if _COMMAND_WRITE_SHAPE.search(sanitized):
        return True
    if _COMMAND_WRITE_REDIRECT.search(without_stderr_redirects(sanitized)):
        return True
    first = command.strip().split(None, 1)[0].strip("'\"").casefold()
    if _UNSAFE_PROGRAM_WRITE.search(command.strip()):
        return True
    if _SAFE_QUERY_PROGRAM.search(first):
        return False
    # An unrecognized program is an abstention: keep the conservative barrier.
    return True


def _merged_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for first, last in sorted(intervals):
        if merged and first <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], last))
        else:
            merged.append((first, last))
    return merged


def full_file_content_known(
    events: Sequence["ReplayEvent"], calls: Mapping[str, "AdaptedCall"],
    states: Mapping[str, "CallState"], *, path: str, request_at: int,
    cache: dict[str, _Visible] | None = None,
) -> bool:
    """Whether the file's entire content was known at ``request_at``.

    A single whole read is enough; several reads also count when their proven
    line ranges join into the whole file and one of them proves where it ends.
    After that point a successful edit keeps the knowledge (its exact effect is
    known), a validation-rejected edit changes nothing, and any other write or
    unknown-effect call makes it abstain.  A later read of the whole file is
    seen by the fast path above.
    """
    known = _known_file_content(
        events, calls, states, path=path, request_at=request_at, cache=cache, broad=True,
    )
    if known is not None:
        return True
    scan = _prefix_scan(events, calls, request_at, cache)
    if scan is not None:
        visible, contents = scan.visible, scan.contents
        reset_at = scan.reset_at
        rejected = scan.rejected
    else:
        visible = _visible_calls(events, calls, request_at, cache)
        contents = _last_contents(events, request_at)
        # A new user turn does not erase what the session already read; only a
        # context reset does.  Individual reads removed by compaction are
        # skipped by ``_forgotten`` below.
        reset_at = max(
            (index for index, event in enumerate(events[:request_at])
             if event.kind == "context_reset"),
            default=-1,
        )
        rejected = {
            event.call_id for event in events[:request_at]
            if event.kind == "tool_result"
            and TOOL_WRITE_VALIDATION_REJECTED.search(event.content or "")
        }
    full = False
    intervals: list[tuple[int, int]] = []
    eof_line: int | None = None
    for item in visible:
        if item.request_at <= reset_at:
            continue
        adapted = calls[item.call_id]
        if (scan is not None and _forgotten_by(scan.compacted_originals, adapted)) or (
                scan is None and _forgotten(events[:request_at], adapted)):
            continue
        state = states.get(item.call_id)
        if state is not None and state.status == "not_executed":
            continue
        name = adapted.tool_action.tool_name
        same_write = (
            item.evidence.change == FILES
            and any(may_be_same_file(written, path) for written in item.paths)
        ) or (name == "MultiEdit" and _adapted_single_path(adapted) == path)
        if same_write:
            if item.call_id in rejected:
                continue
            if (state is not None and state.status == "success"
                    and state.execution_ended_at is not None
                    and state.execution_ended_at < request_at):
                if full:
                    continue
                intervals.clear()
                eof_line = None
                continue
            full = False
            intervals.clear()
            eof_line = None
            continue
        if item.evidence.change == UNKNOWN:
            command = adapted.tool_action.command
            if (isinstance(command, str)
                    and _command_known_not_to_change(command, adapted.cwd, path)):
                continue
            full = False
            intervals.clear()
            eof_line = None
            continue
        if item.evidence.observation != FILE_READ or path not in item.paths:
            continue
        if (state is None or state.status != "success" or state.background
                or state.execution_ended_at is None
                or state.execution_ended_at >= request_at):
            continue
        content, complete = contents.get(item.call_id, (None, False))
        if not complete or not isinstance(content, str):
            continue
        interval = _read_interval(item, adapted, content, item.paths.index(path))
        if interval is None:
            continue
        first, last, proves_eof = interval
        if full:
            continue
        intervals.append((first, last))
        if proves_eof:
            if eof_line is not None and eof_line != last:
                return False
            eof_line = last
        if eof_line is None:
            continue
        merged = _merged_intervals(intervals)
        if (merged and merged[0][0] == 1 and merged[-1][1] == eof_line
                and all(end <= eof_line for _start, end in merged)):
            full = True
    return full


_PS_GET_REPLACE = re.compile(
    r"^\s*\(\s*Get-Content(?:\s+-Path)?\s+(?P<src>'[^']*'|\"[^\"]*\"|\S+?)\s*\)\s*"
    r"-replace\s+(?P<old>'[^']*'|\"[^\"]*\")\s*,\s*(?P<new>'[^']*'|\"[^\"]*\")\s*"
    r"\|\s*(?:Set-Content|Out-File)(?:\s+-FilePath|\s+-Path)?\s+"
    r"(?P<dst>'[^']*'|\"[^\"]*\"|\S+)\s*$",
    re.IGNORECASE,
)
_PS_COPY = re.compile(
    r"^\s*\(?\s*Get-Content(?:\s+-Path)?\s+(?P<src>'[^']*'|\"[^\"]*\"|\S+?)\s*\)?\s*"
    r"\|\s*(?:Set-Content|Out-File)(?:\s+-FilePath|\s+-Path)?\s+"
    r"(?P<dst>'[^']*'|\"[^\"]*\"|\S+)\s*$",
    re.IGNORECASE,
)
_SED_INPLACE = re.compile(
    r"^\s*sed\s+-i\S*\s+(?:-e\s+)?(?P<expr>'s/(?P<old>[^/]*)/(?P<new>[^/]*)/[gI]*'"
    r"|\"s/(?P<old2>[^/]*)/(?P<new2>[^/]*)/[gI]*\""
    r"|s/(?P<old3>[^/]*)/(?P<new3>[^/]*)/[gI]*)\s+"
    r"(?P<path>'[^']*'|\"[^\"]*\"|\S+)\s*$",
)
_ECHO_REDIRECT = re.compile(
    r"^\s*echo\s+(?P<text>'[^']*'|\"[^\"]*\"|\S+)\s*>\s*"
    r"(?P<path>'[^']*'|\"[^\"]*\"|\S+)\s*$",
)
_TOUCH = re.compile(r"^\s*touch\s+(?P<path>'[^']*'|\"[^\"]*\"|\S+)\s*$")


def _unquote_shell_word(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
        return value[1:-1].replace("''", "'")
    return value


def _command_noop_transform(command: str | None):
    """``(path, after(content))`` for a command that rewrites one file."""
    if not isinstance(command, str) or not command.strip():
        return None
    match = _PS_GET_REPLACE.fullmatch(command)
    if match is not None:
        source = normalize_path(_unquote_shell_word(match.group("src")), None)
        target = normalize_path(_unquote_shell_word(match.group("dst")), None)
        if source != target:
            return None
        old = _unquote_shell_word(match.group("old"))
        new = _unquote_shell_word(match.group("new"))
        return target, lambda content: content.replace(old, new) if old else content
    match = _PS_COPY.fullmatch(command)
    if match is not None:
        source = normalize_path(_unquote_shell_word(match.group("src")), None)
        target = normalize_path(_unquote_shell_word(match.group("dst")), None)
        if source != target:
            return None
        return target, lambda content: content
    match = _SED_INPLACE.fullmatch(command)
    if match is not None:
        old = _unquote_shell_word(match.group("old") or match.group("old2") or match.group("old3") or "")
        new = _unquote_shell_word(match.group("new") or match.group("new2") or match.group("new3") or "")
        return _unquote_shell_word(match.group("path")), lambda content: content.replace(old, new) if old else content
    match = _ECHO_REDIRECT.fullmatch(command)
    if match is not None:
        text = _unquote_shell_word(match.group("text"))
        return _unquote_shell_word(match.group("path")), lambda _content: text
    match = _TOUCH.fullmatch(command)
    if match is not None:
        return _unquote_shell_word(match.group("path")), lambda content: content
    return None


def _command_noop_literal(command: str) -> tuple[str, str] | None:
    """``(path, old)`` for a literal-replace command that rewrites one file."""
    if not isinstance(command, str) or not command.strip():
        return None
    match = _PS_GET_REPLACE.fullmatch(command)
    if match is not None:
        return (match.group("dst").strip("'\""),
                _unquote_shell_word(match.group("old")))
    match = _SED_INPLACE.fullmatch(command)
    if match is not None:
        return (match.group("path").strip("'\""),
                _unquote_shell_word(
                    match.group("old") or match.group("old2") or match.group("old3") or ""))
    return None


_SEARCH_PROGRAM = re.compile(r"\b(?:grep|rg|findstr|select-string)\b", re.IGNORECASE)
_SEARCH_HIT = re.compile(r"^\s*\d+[:|-]|^[^:\n]+:\d+:")


def _search_output_shows(text: str, probe: str) -> bool:
    """A search result line proves the literal was present."""
    for line in (text or "").splitlines():
        if probe and probe in line and _SEARCH_HIT.match(line):
            return True
    return False


def _search_failed(text: str) -> bool:
    return bool(re.search(
        r"ParserError|no such file|cannot (?:access|find)|not recognized|"
        r"CommandNotFound|InvalidEndOfLine",
        text or "",
        re.IGNORECASE,
    ))


def _previous_search_proved_absent(
    events: Sequence["ReplayEvent"], calls: Mapping[str, "AdaptedCall"],
    states: Mapping[str, "CallState"], *, path: str, literal: str, request_at: int,
) -> str | None:
    """An earlier search of the same file for a part of *literal* found no hit.

    The search must name the file, be a literal search (``grep -n``,
    ``Select-String``, ``rg``/``findstr`` with line numbers) and have a result
    that neither errored nor showed a matching line.  A match line carries a
    line number, so the echoed command text itself is not a match.
    """
    results = _last_results(events, request_at)
    basename = posixpath.basename(path)
    for item in _visible_calls(events, calls, request_at, None):
        adapted, state = calls[item.call_id], states.get(item.call_id)
        if state is None or state.status not in {"success", "unknown"}:
            continue
        if state.execution_ended_at is None or state.execution_ended_at >= request_at:
            continue
        command = adapted.tool_action.command
        if not isinstance(command, str) or not _SEARCH_PROGRAM.search(command):
            continue
        if not _text_names_path(command, path, basename):
            continue
        probe = None
        for token in re.findall(r"'[^']*'|\"[^\"]*\"|\S+", command):
            candidate = token.strip("'\"")
            if candidate and candidate in literal:
                probe = candidate
                break
        if probe is None:
            continue
        result = results.get(item.call_id)
        if result is None:
            continue
        text = (result.content if result is not None else "") or ""
        if _search_failed(text) or _search_output_shows(text, probe):
            continue
        return item.call_id
    return None


def _command_noop_prediction(
    events: Sequence["ReplayEvent"], calls: Mapping[str, "AdaptedCall"],
    states: Mapping[str, "CallState"], *, pending_call_id: str, request_at: int,
    cache: dict[str, _Visible] | None = None,
) -> dict[str, Any] | None:
    adapted = calls[pending_call_id]
    command = adapted.tool_action.command
    parsed = _command_noop_transform(command)
    if parsed is None:
        return None
    target, transform = parsed
    path = normalize_path(target, adapted.cwd)
    if "REDACTED" in path.replace("\\", "/").rsplit("/", 1)[-1]:
        return None
    known = _known_file_content(
        events, calls, states, path=path, request_at=request_at, cache=cache, broad=True,
    )
    if known is not None and "REDACTED" not in known[0]:
        content, _exact, source = known
        after = transform(content)
        if after is not None and after == content:
            return {"kind": "noop_write", "form": "same_content", "source": source}
    if settings.enabled("RQ1_P_B1_COMMAND_NOOP"):
        literal = _command_noop_literal(command)
        if literal is not None:
            literal_path, old = literal
            if normalize_path(literal_path, adapted.cwd) == path and old:
                previous = _previous_search_proved_absent(
                    events, calls, states, path=path, literal=old,
                    request_at=request_at,
                )
                if previous is not None:
                    return {
                        "kind": "noop_write", "form": "absent_source",
                        "source": previous,
                    }
    return None


def _patch_is_noop(patch: str) -> bool:
    lines = patch.strip().splitlines()
    if (len(lines) < 2 or lines[0].strip() != "*** Begin Patch"
            or lines[-1].strip() != "*** End Patch"):
        return False
    if any(line.startswith(("*** Add File:", "*** Delete File:", "*** Move to:"))
           for line in lines[1:-1]):
        return False
    changed = [
        line for line in lines[1:-1]
        if (line.startswith("+") and not line.startswith("+++"))
        or (line.startswith("-") and not line.startswith("---"))
    ]
    return not changed


def write_prediction(
    events: Sequence["ReplayEvent"], calls: Mapping[str, "AdaptedCall"],
    states: Mapping[str, "CallState"], *, pending_call_id: str, request_at: int,
    cache: dict[str, _Visible] | None = None,
) -> dict[str, Any] | None:
    """Predict a rejected replacement or a no-change write from request-time evidence."""
    adapted = calls[pending_call_id]
    name = adapted.tool_action.tool_name
    b1 = settings.enabled("RQ1_A3_B1_SPEC")
    known_content = settings.enabled("RQ1_A3_KNOWN_CONTENT")
    if b1 and adapted.operation == "shell_command":
        return _command_noop_prediction(
            events, calls, states, pending_call_id=pending_call_id,
            request_at=request_at, cache=cache,
        )
    claude_write = adapted.family == "claude" and name in {"Edit", "MultiEdit", "Write"}
    other_write = b1 and adapted.operation in {"file_edit", "file_write", "patch", "notebook_edit"}
    if (not (claude_write or other_write)
            or adapted.parameter_status != "valid" or not adapted.request_complete):
        return None
    args = _mapping(adapted.parameters)
    targets = adapted.write_targets or ()
    path = args.get("file_path") if name == "MultiEdit" else targets[0] if len(targets) == 1 else None
    if not isinstance(path, str) or not path or "REDACTED" in path.replace("\\", "/").rsplit("/", 1)[-1]:
        return None
    path = normalize_path(path, adapted.cwd)
    patch = _patch_text_of(adapted)
    pairs = None if patch is not None else _edit_pairs(adapted)
    if patch is None and name != "Write" and adapted.operation != "file_write":
        if pairs is None or not pairs or any(
            not old or "REDACTED" in old or "REDACTED" in new
            for old, new, _replace_all in pairs
        ):
            return None
        if all(old == new for old, new, _replace_all in pairs):
            return {"kind": "noop_write", "form": "same_strings"}
    if patch is not None and b1 and _patch_is_noop(patch):
        return {"kind": "noop_write", "form": "same_strings"}
    known = _known_file_content(
        events, calls, states, path=path, request_at=request_at, cache=cache,
        broad=known_content or b1,
    )
    if known is None or "REDACTED" in known[0]:
        return None
    content, exact, source = known
    before = content
    if name == "Write" or adapted.operation == "file_write":
        return {"kind": "noop_write", "form": "same_content", "source": source} if exact and _write_content_of(adapted, args) == content else None
    if patch is not None:
        applied = _apply_patch_text(content, patch)
        if applied is None:
            return None
        if b1 and applied[0] == before:
            return {"kind": "noop_write", "form": "same_content", "source": source}
        return None
    assert pairs is not None
    for index, (old, new, replace_all) in enumerate(pairs):
        applied = _apply_edit(
            content, exact,
            {"old_string": old, "new_string": new, "replace_all": replace_all},
        )
        if applied is None:
            if not (known_content or claude_write):
                return None
            if settings.enabled("RQ1_A3_REPLACE_CTRL") and _has_other_control_chars(content):
                return None
            return {"kind": "replace_mismatch", "edit_index": index, "source": source}
        content, exact = applied
    if b1 and content == before:
        return {"kind": "noop_write", "form": "same_content", "source": source}
    return None


_POLL_TIMESTAMP = re.compile(r"<timestamp>.*?</timestamp>\s*", re.DOTALL)


def _poll_output_fingerprint(text: str, target_kind: str, fingerprint) -> str:
    """The task output, without the per-poll envelope's volatile timestamp."""
    if target_kind == "claude":
        text = _POLL_TIMESTAMP.sub("", text)
    return fingerprint(text)


def repeated_poll(
    events: Sequence["ReplayEvent"], calls: Mapping[str, "AdaptedCall"], *,
    call_id: str, fingerprint,
) -> str | None:
    """The latest poll proves an ended task returned identical output again."""
    from src.engine.modeling.observation.background import poll_target, poll_shows_end, receipt_identity
    pending = calls[call_id]
    target = poll_target(pending.tool_action.tool_name, pending.parameters, pending.family)
    if target is None:
        return None
    at = next((i for i, event in enumerate(events) if event.kind == "tool_call" and event.call_id == call_id), None)
    if at is None:
        return None
    prior = [(i, event.call_id) for i, event in enumerate(events[:at])
             if event.kind == "tool_call" and event.call_id in calls and poll_target(
                 calls[event.call_id].tool_action.tool_name, calls[event.call_id].parameters, calls[event.call_id].family) == target]
    if not prior:
        return None
    start, previous = prior[-1]
    def last(identifier, sequence):
        return next((event for event in reversed(sequence) if event.kind == "tool_result" and event.call_id == identifier), None)
    q, p = last(previous, events[:at]), last(call_id, events[at + 1:])
    if any(event is None or event.status != "success" or event.result_status != "complete" or not event.content for event in (q, p)):
        return None
    if not poll_shows_end(target[0], q.content) or (
        _poll_output_fingerprint(q.content, target[0], fingerprint)
        != _poll_output_fingerprint(p.content, target[0], fingerprint)
        if settings.enabled("RQ1_A3_POLL_ENDED")
        else fingerprint(q.content) != fingerprint(p.content)
    ):
        return None
    between = events[start + 1:at]
    if any(_resets(event) for event in between) or _forgotten(between, calls[previous]):
        return None
    for event in between:
        if event.kind != "tool_result" or event.call_id == previous or event.call_id not in calls:
            continue
        identity = receipt_identity(event.content or "", calls[event.call_id].tool_action.tool_name)
        if identity and identity[1] == target[1] and (identity[0] == target[0] or target[0] == "claude" and identity[0] in {"claude_bash", "claude_agent"}):
            return None
    return previous


def _search_url(url: str) -> str:
    text = re.sub(r"^https?://", "", url.split("#", 1)[0]).rstrip("/.,;")
    host, separator, rest = text.partition("/")
    # Queries without a slash still belong to the case-sensitive suffix.
    host, query, suffix = host.partition("?")
    return host.lower().removeprefix("www.") + (query + suffix if query else "") + separator + rest


def _search_urls_from_value(value: object) -> set[str]:
    """Every ``url`` field in a decoded search result structure."""
    urls: set[str] = set()

    def walk(item: object) -> None:
        if isinstance(item, list):
            for child in item:
                walk(child)
        elif isinstance(item, dict):
            url = item.get("url")
            if isinstance(url, str) and url.startswith(("http://", "https://")):
                urls.add(url)
            for child in item.values():
                if isinstance(child, (dict, list)):
                    walk(child)

    walk(value)
    return urls


def _links_array(text: str) -> list | None:
    """The balanced JSON array after a Claude-style ``Links:`` marker."""
    marker = text.find("Links:")
    if marker < 0:
        return None
    rest = text[marker + len("Links:"):].lstrip()
    if not rest.startswith("["):
        return None
    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(rest):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                try:
                    value = json.loads(rest[: index + 1])
                except (TypeError, ValueError):
                    return None
                return value if isinstance(value, list) else None
    return None


def search_items(content: str) -> frozenset[str]:
    try:
        parsed = json.loads(content)
    except (ValueError, TypeError):
        parsed = None
    items = set()

    def documents(value):
        if isinstance(value, list):
            for child in value:
                documents(child)
        elif isinstance(value, dict) and isinstance(value.get("document"), dict) and value["document"].get("id") is not None:
            items.add("doc:" + str(value["document"]["id"]))

    apb_result = isinstance(parsed, dict) and isinstance(parsed.get("result"), list)
    if apb_result:
        documents(parsed["result"])
    body = parsed["content"] if isinstance(parsed, dict) and isinstance(parsed.get("content"), str) else content
    urls = set()
    if parsed is not None and not apb_result:
        urls.update(_search_urls_from_value(parsed))
    links = _links_array(body)
    if links is not None:
        urls.update(_search_urls_from_value(links))
    urls.update(re.findall(r"\]\((https?://[^)\s]+)\)", body))
    if not items:
        # APB document results carry arbitrary page text (and its URLs) inside
        # ``document.contents``; those are not result items.  Only non-APB
        # renderings fall back to bare URLs.
        urls.update(re.findall(r'''https?://[^\s)\]>"'|]+''', body))
    items.update("url:" + _search_url(url) for url in urls)
    return frozenset(items)


def seen_search(
    events: Sequence["ReplayEvent"], calls: Mapping[str, "AdaptedCall"],
    states: Mapping[str, "CallState"], *, call_id: str, request_at: int,
) -> list[str] | None:
    """Earlier visible searches/fetches that cover every returned item."""
    # 10-26 user decision: search A.1 only recognises a verbatim-identical
    # request (web_repeat); "every returned item was seen" is not flagged by
    # default.  RQ1_SEARCH_SEEN_MIN=<share> keeps the old share comparison for
    # controlled runs (1.0 reproduces the previous behaviour).
    share_setting = settings.text("RQ1_SEARCH_SEEN_MIN")
    if share_setting is None or not share_setting.strip():
        return None
    pending = calls[call_id]
    if pending.operation != "remote_search":
        return None
    results = [event for event in events[request_at + 1:] if event.kind == "tool_result" and event.call_id == call_id]
    if not results or results[-1].status != "success" or results[-1].result_status != "complete":
        return None
    wanted = search_items(results[-1].content or "")
    if not wanted:
        return None
    seen, providers = set(), []
    for index, event in enumerate(events[:request_at]):
        if event.kind != "tool_call" or event.call_id not in calls:
            continue
        adapted, state = calls[event.call_id], states.get(event.call_id)
        between = events[index + 1:request_at]
        if (adapted.operation not in {"remote_search", "remote_fetch"}
                or state is None or state.status != "success"
                or state.execution_ended_at is None or state.execution_ended_at >= request_at
                or any(_resets(event) for event in between) or _forgotten(between, adapted)):
            continue
        items = frozenset()
        if adapted.operation == "remote_search":
            last = next((result for result in reversed(events[:request_at]) if result.kind == "tool_result" and result.call_id == event.call_id), None)
            if last is not None and last.result_status == "complete":
                items = search_items(last.content or "")
        elif adapted.operation == "remote_fetch":
            urls = (_mapping(adapted.parameters) or {}).get("url")
            urls = [urls] if isinstance(urls, str) else urls if isinstance(urls, list) else []
            items = {"url:" + _search_url(url) for url in urls if isinstance(url, str)}
        if wanted.intersection(items):
            providers.append(event.call_id)
            seen.update(items)
    # 10-25 rule comparison (V95): RQ1_SEARCH_SEEN_MIN=<share> accepts that share of the items seen.
    share = float(share_setting)
    return list(dict.fromkeys(providers)) if len(wanted & seen) >= share * len(wanted) else None
