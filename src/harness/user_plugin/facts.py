"""Trusted-facts enricher for user-plugin mode.

Standalone and lightweight: it tracks completed read/search observations,
promotes them at sequential model boundaries and attaches conservative
``trusted_facts`` / ``facts`` / ``proof_facts`` envelopes to host events.  It
never imports the runner's ``live_orchestrator`` module and never mutates the
caller's event mapping.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from inspect import signature
from pathlib import Path
from typing import Any

from src.engine.agent_adapters import claude_online as _claude_adapter
from src.engine.agent_adapters import codex as _codex_adapter
from src.engine.agent_adapters import dsh as _dsh_adapter
from src.engine.agent_adapters.harness_identity import canonical_user_plugin_host
from src.engine.agent_adapters.normalized_bridge import (
    _GRAPH_TOOL_NAMES as _NORMALIZED_GRAPH_TOOL_NAMES,
)
from src.engine.agent_adapters.normalized_event import NormalizedEvent, ToolEvidence
from src.engine.balance.followup import generic_tool_identity, tool_path_key
from src.engine.balance.online_proof import canonical_request_digest
from src.engine.detection.redundancy.online_governor import (
    is_proven_readonly_shell,
)
from src.engine.modeling.observation.records import PendingCall
from src.engine.semantics.shell_effects import command_write_facts
from src.harness.user_plugin.host_registry import get_host_adapter

HOST_FACTS_KEY: dict[str, str] = {
    "claude": "trusted_facts",
    "codex": "facts",
    "dsh": "proof_facts",
    "antigravity": "facts",
    "cursor": "facts",
}
_STATE_KEY = "_user_trusted_facts_state"
_SHELL_TOOL_NAMES = frozenset(
    {
        "bash",
        "sh",
        "zsh",
        "shell",
        "shell_command",
        "powershell",
        "pwsh",
        "terminal",
        "exec_command",
        "run_command",
        "write_stdin",
    }
)
_WRITE_TOOL_NAMES = frozenset(
    {
        "write",
        "notebookedit",
        "patch",
        "apply_patch",
        "write_file",
        "write_to_file",
        "create_file",
        "delete_file",
        "replace_file_content",
        "multi_replace_file_content",
    }
)
_WRITE_OPS = frozenset({"file_edit", "file_write", "write", "file_delete"})
_FULL_WRITE_TOOL_NAMES = frozenset(
    {"write", "write_file", "write_to_file", "create_file"}
)
_EXACT_EDIT_TOOL_NAMES = frozenset(
    {
        "edit",
        "edit_file",
        "multiedit",
        "replace_file_content",
        "multi_replace_file_content",
    }
)
_PATH_INPUT_KEYS = (
    "file_path",
    "filePath",
    "path",
    "target_file",
    "Path",
    "AbsolutePath",
    "TargetFile",
    "SearchPath",
    "SearchDirectory",
    "DirectoryPath",
)
_WRITE_CONTENT_KEYS = (
    "content",
    "text",
    "new_content",
    "file_text",
    "Content",
    "CodeContent",
)
_KNOWN_FILE_MAX_BYTES = 2_000_000
_ANTIGRAVITY_READ_MAX_LINES = 800
_ANTIGRAVITY_READ_MAX_BYTES = 46_080
_CLAUDE_NUMBERED_LINE_RE = re.compile(r"^\s*(\d+)(?:→|\t)(.*)$")
_DSH_STRIP_NUMBERED_LINE_RE = re.compile(r"^\s*(\d+):\s?(.*)$")
_CLAUDE_BOUNDARY_EVENTS = frozenset(
    {"UserPromptSubmit", "Stop", "SubagentStop"}
)
_CODEX_BOUNDARY_EVENTS = frozenset(
    {"UserPromptSubmit", "Stop", "SubagentStop"}
)
_DSH_BOUNDARY_EVENTS = frozenset(
    {
        "agent/pre-step",
        "user/message",
        "assistant/message",
        "agent/turn-end",
        "session/context",
    }
)
_READ_SPAN_KEYS = (
    "offset",
    "limit",
    "start_line",
    "end_line",
    "line_start",
    "line_end",
    "range",
    "ranges",
    "lines",
)
_SAFE_PUBLIC_REF_RE = re.compile(r"[A-Za-z0-9._-]{1,32}")
_TRUNCATED_READ_RE = re.compile(
    r"(?im)(?:warning:\s*truncated output|output\s+(?:was\s+)?truncated|"
    r"output\s+capped|capped\s+at\s+\d+|"
    r"truncated\s+at\s+\d+\s*(?:bytes|kb|chars)|"
    r"[\[(]\s*truncated\b|(?:\.\.\.|…)\s*truncated\b|"
    r"^\s*truncated(?:\s+(?:output|to|after)\b[^\r\n]*|[.!]?\s*$)|"
    r"(?:lines?|characters?|bytes?)\s+(?:were\s+)?omitted\b|"
    r"\boutput\s+(?:was\s+)?clipped\b|\bfile has \d+ more lines\b|"
    r"(?:^|[\[(]|\.\.\.|…|[.!]\s+)\s*use offset\b[^\r\n]*\blimit\b)"
)
_READ_LINE_SUMMARY_RE = re.compile(
    r"(?i)\bshowing lines\s+(\d+)\s*(?:[-–—−]|\.\.\.?|\bto\b)\s*(\d+)\s+of\s+(\d+)\b"
)
_GENERIC_LINE_SUMMARY_RE = re.compile(
    r"(?i)\bshowing lines\b.*\bof\s+\d+\b"
)
_DSH_EOF_FOOTER_RE = re.compile(r"\(End of file - total (\d+) lines\)")
_DSH_PARTIAL_FOOTER_RE = re.compile(r"\(Showing lines (\d+)-(\d+) of (\d+)\.")
_DSH_NUMBERED_LINE_RE = re.compile(r"^\s*(\d+):")
_OUTPUT_CAPPED_RE = re.compile(
    r"(?i)(?:\boutput\s+capped\b|\bcapped\s+at\s+\d+|"
    r"\btruncated\s+at\s+\d+\s*(?:bytes|kb|chars))"
)
_SINGLE_TARGET_OPERATIONS = frozenset(
    {"file_read", "search", "file_edit", "shell"}
)
_IN_FLIGHT_TTL_SECONDS: float = 120.0
_PATCH_PATH_RE = re.compile(
    r"^\s*\*\*\* (?:(?:Update|Add|Delete) File|Move to):\s*(.+?)\s*$"
)
_PATCH_MARKER_LINES = frozenset(
    {"*** Begin Patch", "*** End Patch", "*** End of File"}
)
_READONLY_SHELL_COMMAND_KEYS = ("command", "cmd", "script")
_FACTS_READONLY_POSIX_HEADS = frozenset(
    {
        "cat",
        "head",
        "tail",
        "ls",
        "grep",
        "rg",
        "wc",
        "stat",
        "pwd",
        "find",
        "nl",
    }
)
_FACTS_READONLY_SEPARATOR_HEADS = frozenset({"echo", "printf"})
_FACTS_READONLY_PIPELINE_FILTERS = frozenset({"sort", "uniq", "cut", "tr"})
_SED_RANGE_PRINT_RE = re.compile(
    r"^\s*(\d+)\s*,\s*(\d+)\s*p(?:\s*;\s*\d+\s*q)?\s*$"
)
_SED_SINGLE_PRINT_RE = re.compile(r"^\s*(\d+)\s*p(?:\s*;\s*\d+\s*q)?\s*$")
_SED_TO_EOF_PRINT_RE = re.compile(r"^\s*(\d+)\s*,\s*\$\s*p\s*$")
_EXIT_CODE_TEXT_RE = re.compile(
    r"(?im)(?:(?:^|\n)\s*(?:process|command)\s+exited\s+with\s+"
    r"(?:exit\s+)?(?:code|status)\s+(-?\d+)\b|"
    r"(?:^|\n)\s*exit\s+code\s*[:=]\s*(-?\d+)\s*$)"
)
_SHELL_LAUNCHER_HEADS = frozenset({"sh", "bash", "zsh"})
_SHELL_LAUNCHER_FLAGS = frozenset({"-c", "-lc", "-cl"})
_FACTS_READONLY_GIT_SUBCOMMANDS = frozenset(
    {
        "status",
        "diff",
        "log",
        "show",
        "rev-parse",
        "ls-files",
        "grep",
        "blame",
        "branch",
    }
)
_GIT_GLOBAL_VALUE_FLAGS = frozenset({"-C", "--git-dir", "--work-tree"})
_GIT_GLOBAL_BOOL_FLAGS = frozenset(
    {"--no-pager", "-P", "--paginate", "--bare", "--no-optional-locks"}
)
_GIT_BRANCH_READONLY_FLAGS = frozenset(
    {
        "-a",
        "--all",
        "-r",
        "--remotes",
        "-v",
        "-vv",
        "--verbose",
        "-l",
        "--list",
        "--show-current",
        "--merged",
        "--no-merged",
        "--contains",
        "--no-contains",
        "--points-at",
        "--sort",
        "--format",
        "--color",
        "--no-color",
        "--abbrev",
        "--no-abbrev",
    }
)
_SED_SAFE_SIMPLE_SCRIPT_RE = re.compile(r"^[\s\d,$;!pqd=]+$")
_SED_SAFE_SUBST_RE = re.compile(
    r"^(?:(?:\d+|\$|/[^/]*/)(?:,(?:\d+|\$|/[^/]*/))?\s*)?"
    r"s([^\s\\])(?:\\.|(?!\1).)*\1(?:\\.|(?!\1).)*\1[gipI0-9]*$"
)
_TRANSIENT_FAILURE_RE = re.compile(
    r"(?i)(?:\b(?:timed?\s*out|timeout|eagain|econnreset|econnrefused|"
    r"etimedout|connection\s+(?:reset|refused|closed|aborted)|"
    r"rate\s*limit(?:ed)?|too\s+many\s+requests|service\s+unavailable|"
    r"bad\s+gateway|gateway\s+timeout|temporarily\s+unavailable|"
    r"interrupted|cancelled|canceled|permission\s+denied|"
    r"user\s+denied|hook\s+denied|approval\s+denied|denied\s+by\s+user)\b|"
    r"\bhttp\s*(?:429|502|503|504)\b)"
)


@dataclass
class _InFlightCall:
    call_id: str
    attempt_id: str
    tool_name: str
    tool_input: dict[str, Any]
    cwd: str | None
    kind: str
    target: str | None
    write_targets: tuple[str, ...]
    digest: str | None
    start_write_seq: int
    batch_id: int
    turn_seq: int
    started_at: float = field(default_factory=time.monotonic)
    invalidated: bool = False


@dataclass
class _CompletedRead:
    call_id: str
    attempt_id: str
    tool_name: str
    operation: str
    selector: str
    target: str
    digest: str
    actor: str
    epoch: int
    ranges: tuple[tuple[int, int], ...]
    complete: bool
    truncated: bool
    full_file: bool
    status: str
    source_id: str
    ref: str | None
    public_anchor: dict[str, Any] | None
    public_anchor_text: str | None
    completeness_kind: str
    write_seq: int
    completed_batch_id: int
    completed_turn_seq: int
    visible: bool = False
    visibility_source: str = "unknown"
    arguments_json: str = ""
    file_stat: tuple[int, int, int] | None = None
    stat_path: str | None = None


@dataclass(frozen=True)
class _ShellFileReadSpec:
    path: str
    ranges: tuple[tuple[int, int], ...]
    full_file: bool


@dataclass
class _CachedFileRead:
    path: str
    ranges: tuple[tuple[int, int], ...]
    full_file: bool
    write_seq: int
    completed_batch_id: int
    epoch: int
    visible: bool = False
    source_call_id: str = ""
    file_stat: tuple[int, int, int] | None = None
    stat_path: str | None = None


@dataclass
class _KnownFileState:
    target: str
    fs_path: str
    disk_text: str
    observed_content: str
    sha256: str
    size: int
    mtime_ns: int
    producer_call_id: str
    source_operation: str
    complete: bool  # The producer returned a verified full-file read.
    ref: str | None
    public_anchor: dict[str, Any] | None
    public_anchor_text: str | None
    actor: str
    epoch: int
    write_seq: int
    completed_batch_id: int
    completed_turn_seq: int
    visible: bool = False
    visibility_source: str = "unknown"


@dataclass
class _ScopeFactsState:
    lock: threading.RLock = field(default_factory=threading.RLock)
    last_tool_evidence: ToolEvidence | None = None
    normalized_turn: str | None = None
    in_flight: dict[str, _InFlightCall] = field(default_factory=dict)
    completed_reads: dict[str, _CompletedRead] = field(default_factory=dict)
    file_reads: dict[str, _CachedFileRead] = field(default_factory=dict)
    pending_file_reads: dict[str, list[_CachedFileRead]] = field(
        default_factory=dict
    )
    pending_pre_guards: dict[str, dict[str, Any]] = field(default_factory=dict)
    known_files: dict[str, _KnownFileState] = field(default_factory=dict)
    failing_cmd_streaks: dict[tuple[str, str], tuple[int, int, int, str]] = (
        field(default_factory=dict)
    )
    context_files: dict[str, tuple[str, tuple[int, int, int]]] = field(
        default_factory=dict
    )
    context_files_synced_at_stop: bool = False
    had_mutating_shell_in_turn: bool = False
    write_fence_seq: int = 0
    batch_seq: int = 0
    turn_seq: int = 0
    had_post_since_last_batch_advance: bool = False
    last_epoch: int | None = None
    dsh_pre_params: dict[
        str, tuple[str, dict[str, Any], str | None]
    ] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def _norm_path(raw: object, *, cwd: str | None, platform: str) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    normalized = tool_path_key(raw.strip(), cwd=cwd, path_platform=platform)
    return normalized or None


def _paths_intersect(a: str, b: str) -> bool:
    if a == b:
        return True
    ra = a.rstrip("/")
    rb = b.rstrip("/")
    return (bool(ra) and b.startswith(ra + "/")) or (
        bool(rb) and a.startswith(rb + "/")
    )


def _positive_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 1 else None


def _is_sequence(value: object) -> bool:
    return isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    )


def _read_request_spec(
    tool_input: object,
) -> tuple[tuple[tuple[int, int], ...] | None, bool, int | None]:
    """Return ``(requested_ranges, full_file, open_offset)``."""
    if not isinstance(tool_input, Mapping):
        return None, False, None
    present = {
        key: tool_input[key]
        for key in _READ_SPAN_KEYS
        if tool_input.get(key) is not None
    }
    if not present:
        return (), True, None
    keys = set(present)
    if keys <= {"offset", "limit"}:
        if "limit" not in present:
            offset = _positive_int(present["offset"])
            if offset is None:
                return None, False, None
            return None, False, offset
        limit = _positive_int(present["limit"])
        offset = _positive_int(present.get("offset", 1))
        if limit is None or offset is None:
            return None, False, None
        return ((offset, offset + limit - 1),), False, None
    if keys == {"start_line", "end_line"}:
        start = _positive_int(present["start_line"])
        end = _positive_int(present["end_line"])
        if start is None or end is None or end < start:
            return None, False, None
        return ((start, end),), False, None
    return None, False, None


def _read_request_span(
    tool_input: object,
) -> tuple[tuple[tuple[int, int], ...] | None, bool]:
    requested, full_file, _open_offset = _read_request_spec(tool_input)
    return requested, full_file


def _extract_output_text(output: object) -> tuple[str | None, bool]:
    truncated = False
    text: str | None = None
    if output is None:
        return None, False
    if isinstance(output, str):
        text = output
    elif isinstance(output, Mapping):
        if output.get("truncated") is True:
            truncated = True
        for key in (
            "content",
            "text",
            "output",
            "stdout",
            "stderr",
            "result",
            "body",
            "error",
            "message",
        ):
            value = output.get(key)
            if isinstance(value, str) and value.strip():
                text = value
                break
            if _is_sequence(value):
                parts = [
                    block["text"]
                    for block in value
                    if isinstance(block, Mapping)
                    and isinstance(block.get("text"), str)
                ]
                if parts:
                    text = "\n".join(parts)
                    break
        if text is None:
            for key in (
                "content",
                "text",
                "output",
                "stdout",
                "stderr",
                "result",
                "body",
                "error",
                "message",
            ):
                value = output.get(key)
                if isinstance(value, str):
                    text = value
                    break
        file_obj = output.get("file")
        if isinstance(file_obj, Mapping):
            if file_obj.get("truncated") is True:
                truncated = True
            if text is None and isinstance(file_obj.get("content"), str):
                text = file_obj["content"]
    elif _is_sequence(output):
        parts = [
            block["text"]
            for block in output
            if isinstance(block, Mapping) and isinstance(block.get("text"), str)
        ]
        if parts:
            text = "\n".join(parts)
        else:
            return None, False
    else:
        return None, False
    if text is not None and (
        _TRUNCATED_READ_RE.search(text) or _OUTPUT_CAPPED_RE.search(text)
    ):
        truncated = True
    return text, truncated


def _unwrap_dsh_read_content(
    text: str,
) -> tuple[str, int | None, tuple[int, int, int] | None]:
    if "<content>" not in text or "</content>" not in text:
        return text, None, None
    if "<path>" not in text and "<type>file</type>" not in text:
        return text, None, None
    start = text.find("<content>") + len("<content>")
    end = text.find("</content>", start)
    if end < 0:
        return text, None, None
    dsh_eof_total: int | None = None
    dsh_partial: tuple[int, int, int] | None = None
    body_lines: list[str] = []
    for line in text[start:end].splitlines():
        if _OUTPUT_CAPPED_RE.search(line):
            body_lines.append(line)
            continue
        eof_match = _DSH_EOF_FOOTER_RE.search(line)
        if eof_match is not None:
            dsh_eof_total = int(eof_match.group(1))
            continue
        partial_match = _DSH_PARTIAL_FOOTER_RE.search(line)
        if partial_match is not None:
            dsh_partial = (
                int(partial_match.group(1)),
                int(partial_match.group(2)),
                int(partial_match.group(3)),
            )
            continue
        body_lines.append(line)
    while body_lines and not body_lines[0].strip():
        body_lines.pop(0)
    while body_lines and not body_lines[-1].strip():
        body_lines.pop()
    return "\n".join(body_lines), dsh_eof_total, dsh_partial


def _dsh_eof_lines_verified(text: str, total: int) -> bool:
    lines = text.splitlines()
    if len(lines) == total:
        return True
    numbered = [
        int(match.group(1))
        for line in lines
        if (match := _DSH_NUMBERED_LINE_RE.match(line)) is not None
    ]
    return numbered == list(range(1, total + 1))


def _read_output_parts(
    output: object,
    *,
    is_full_file_request: bool = True,
    requested_span: tuple[int, int] | None = None,
    open_offset: int | None = None,
) -> tuple[
    str | None, bool, bool, int | None, tuple[int, int, int] | None
]:
    hard_truncated = False
    truncated = False
    text: str | None = None
    if output is None:
        return None, False, False, None, None
    if isinstance(output, str):
        text = output
    elif isinstance(output, Mapping):
        if output.get("truncated") is True or output.get("isTruncated") is True:
            hard_truncated = True
            truncated = True
        for key in ("content", "text", "output", "stdout", "result", "body"):
            value = output.get(key)
            if isinstance(value, str):
                text = value
                break
            if _is_sequence(value):
                parts = [
                    block["text"]
                    for block in value
                    if isinstance(block, Mapping)
                    and isinstance(block.get("text"), str)
                ]
                if parts:
                    text = "\n".join(parts)
                    break
        file_obj = output.get("file")
        if isinstance(file_obj, Mapping):
            if (
                file_obj.get("truncated") is True
                or file_obj.get("isTruncated") is True
            ):
                hard_truncated = True
                truncated = True
            if text is None:
                f_content = file_obj.get("content")
                if isinstance(f_content, str):
                    text = f_content
            num_lines = _positive_int(file_obj.get("numLines"))
            total_lines = _positive_int(file_obj.get("totalLines"))
            start_line = _positive_int(file_obj.get("startLine")) or 1
            if is_full_file_request:
                if start_line > 1 or (
                    num_lines is not None
                    and total_lines is not None
                    and (start_line + num_lines - 1) < total_lines
                ):
                    truncated = True
            elif requested_span is not None:
                req_start, req_end = requested_span
                if start_line > req_start:
                    truncated = True
                elif num_lines is not None and total_lines is not None:
                    expected_end = min(req_end, total_lines)
                    if (start_line + num_lines - 1) < expected_end:
                        truncated = True
            elif open_offset is not None:
                if start_line > open_offset:
                    truncated = True
        if text is None:
            return None, truncated, hard_truncated, None, None
    elif _is_sequence(output):
        parts = [
            block["text"]
            for block in output
            if isinstance(block, Mapping) and isinstance(block.get("text"), str)
        ]
        if not parts:
            return None, False, False, None, None
        text = "\n".join(parts)
    else:
        return None, False, False, None, None
    if _OUTPUT_CAPPED_RE.search(text):
        hard_truncated = True
        truncated = True
    text, dsh_eof_total, dsh_partial = _unwrap_dsh_read_content(text)
    if _TRUNCATED_READ_RE.search(text):
        hard_truncated = True
        truncated = True
    for match in _READ_LINE_SUMMARY_RE.finditer(text):
        shown_start = int(match[1])
        shown_end = int(match[2])
        total = int(match[3])
        if is_full_file_request:
            if shown_start > 1 or shown_end < total:
                truncated = True
        elif requested_span is not None:
            req_start, req_end = requested_span
            expected_end = min(req_end, total)
            if shown_start > req_start or shown_end < expected_end:
                truncated = True
        elif open_offset is not None:
            if shown_start > open_offset:
                truncated = True
    if dsh_eof_total is not None and is_full_file_request:
        if not _dsh_eof_lines_verified(text, dsh_eof_total):
            hard_truncated = True
            truncated = True
    if dsh_partial is not None:
        shown_start, shown_end, total = dsh_partial
        if is_full_file_request:
            if shown_start > 1 or shown_end < total:
                truncated = True
        elif requested_span is not None:
            req_start, req_end = requested_span
            expected_end = min(req_end, total)
            if shown_start > req_start or shown_end < expected_end:
                truncated = True
        elif open_offset is not None:
            if shown_start > open_offset:
                truncated = True
    return text, truncated, hard_truncated, dsh_eof_total, dsh_partial


def _read_returned_ranges(
    tool_input: object, output: object
) -> tuple[tuple[tuple[int, int], ...], bool, bool, bool]:
    requested, full_file, open_offset = _read_request_spec(tool_input)
    if requested is None and open_offset is None:
        return (), False, False, False
    (
        text,
        truncated,
        hard_truncated,
        dsh_eof_total,
        dsh_partial,
    ) = _read_output_parts(
        output,
        is_full_file_request=full_file,
        requested_span=(requested[0] if requested else None),
        open_offset=open_offset,
    )
    if text is None:
        return (), False, truncated, full_file
    if hard_truncated:
        return (), False, True, full_file
    file_obj = output.get("file") if isinstance(output, Mapping) else None
    summary_spans: list[tuple[int, int, int]] = []
    body_lines: list[str] = []
    for line in text.splitlines():
        match = _READ_LINE_SUMMARY_RE.search(line)
        if match is not None:
            summary_spans.append((int(match[1]), int(match[2]), int(match[3])))
            continue
        if _GENERIC_LINE_SUMMARY_RE.search(line):
            return (), False, False, full_file
        body_lines.append(line)
    if summary_spans:
        while body_lines and not body_lines[0].strip():
            body_lines.pop(0)
        while body_lines and not body_lines[-1].strip():
            body_lines.pop()
    line_count = len(body_lines)
    start_line: int | None = None
    num_lines: int | None = None
    total_lines: int | None = None
    has_structured_meta = False
    if isinstance(file_obj, Mapping):
        for key in ("startLine", "numLines", "totalLines"):
            if key not in file_obj:
                continue
            raw_value = _positive_int(file_obj.get(key))
            if raw_value is None:
                return (), False, False, full_file
            has_structured_meta = True
            if key == "startLine":
                start_line = raw_value
            elif key == "numLines":
                num_lines = raw_value
            else:
                total_lines = raw_value
    if num_lines is not None and line_count != num_lines:
        return (), False, False, full_file
    if start_line is not None:
        if full_file:
            if start_line != 1:
                return (), False, False, full_file
        elif requested and start_line != requested[0][0]:
            return (), False, False, full_file
        elif open_offset is not None and start_line != open_offset:
            return (), False, False, full_file
    if total_lines is not None:
        effective_start = (
            start_line
            if start_line is not None
            else (open_offset if open_offset is not None else 1)
        )
        if effective_start + line_count - 1 > total_lines:
            return (), False, False, full_file
        if full_file and line_count != total_lines and not truncated:
            return (), False, False, full_file
    if summary_spans and has_structured_meta:
        shown_start, shown_end, shown_total = summary_spans[0]
        if start_line is not None and start_line != shown_start:
            return (), False, False, full_file
        if start_line is not None and num_lines is not None:
            if start_line + num_lines - 1 != shown_end:
                return (), False, False, full_file
        elif start_line is not None and line_count:
            if start_line + line_count - 1 != shown_end:
                return (), False, False, full_file
        if total_lines is not None and total_lines != shown_total:
            return (), False, False, full_file

    # Offset-only reads: record the exact contiguous range returned from offset.
    if open_offset is not None:
        if truncated or line_count == 0:
            return (), False, truncated, False
        if dsh_partial is not None:
            shown_start, shown_end, _shown_total = dsh_partial
            if (
                shown_start != open_offset
                or shown_end < shown_start
                or line_count != shown_end - shown_start + 1
            ):
                return (), False, False, False
            return ((shown_start, shown_end),), True, False, False
        if summary_spans:
            shown_start, shown_end, _total = summary_spans[0]
            if (
                shown_start != open_offset
                or shown_end < shown_start
                or line_count != shown_end - shown_start + 1
            ):
                return (), False, False, False
            return ((shown_start, shown_end),), True, False, False
        return ((open_offset, open_offset + line_count - 1),), True, False, False

    if dsh_eof_total is not None and full_file:
        if _dsh_eof_lines_verified(text, dsh_eof_total):
            return ((1, dsh_eof_total),), True, False, True
        return (), False, False, True
    if dsh_partial is not None:
        shown_start, shown_end, shown_total = dsh_partial
        if full_file:
            if shown_start <= 1 and shown_end >= shown_total:
                return ((1, shown_end),), True, False, True
            if (
                shown_start == 1
                and shown_end >= 1
                and shown_end < shown_total
                and line_count == shown_end - shown_start + 1
            ):
                return ((1, shown_end),), True, False, False
            return (), False, True, True
        req_start, req_end = requested[0]
        if shown_start <= req_start and shown_end >= min(req_end, shown_total):
            return ((shown_start, shown_end),), True, False, False
        return (), False, True, False
    if line_count == 0:
        return (), False, truncated, full_file
    if summary_spans:
        shown_start, shown_end, shown_total = summary_spans[0]
        if shown_end < shown_start or line_count != shown_end - shown_start + 1:
            return (), False, False, full_file
        if full_file:
            if shown_start == 1 and shown_end == shown_total:
                return ((1, shown_end),), True, False, True
            if shown_start == 1 and shown_end < shown_total:
                return ((1, shown_end),), True, False, False
            return (), False, True, True
    if full_file:
        if total_lines is not None and line_count < total_lines:
            effective_start = start_line if start_line is not None else 1
            if (
                effective_start == 1
                and num_lines is not None
                and line_count == num_lines
            ):
                return ((1, num_lines),), True, False, False
            return (), False, truncated, True
        if truncated:
            return (), False, True, True
        if total_lines is not None and line_count != total_lines:
            return (), False, False, True
        return ((1, line_count),), True, False, True
    if truncated:
        return (), False, True, False
    start, req_end = requested[0]
    if line_count > req_end - start + 1:
        return (), False, False, False
    if summary_spans:
        shown_start, shown_end, _total = summary_spans[0]
        if shown_start != start or shown_end > req_end:
            return (), False, False, False
        return ((shown_start, shown_end),), True, False, False
    expected_count = req_end - start + 1
    if line_count < expected_count:
        eof_proven = (
            total_lines is not None
            and total_lines <= req_end
            and (start + line_count - 1) == total_lines
        )
        if not eof_proven:
            return (), False, False, False
        return ((start, start + line_count - 1),), True, False, False
    return ((start, start + line_count - 1),), True, False, False


def _sanitize_ref_component(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


def _build_public_anchor(
    *,
    tool_name: str,
    operation: str,
    target: str | None,
    ranges: Sequence[tuple[int, int]] = (),
    full_file: bool = False,
    symbol: str | None = None,
) -> tuple[str | None, dict[str, Any] | None, str | None]:
    if not isinstance(target, str) or not target.strip():
        return None, None, None
    target_clean = target.strip()
    base = Path(target_clean.replace("\\", "/")).name
    if not base and operation == "shell":
        base = "cmd"
    if not base:
        return None, None, None
    tool_label = (tool_name or "").strip() or (operation or "").strip()
    ranges_list = [[int(start), int(end)] for start, end in ranges]
    symbol_clean = (
        symbol.strip() if isinstance(symbol, str) and symbol.strip() else None
    )
    public_anchor: dict[str, Any] = {
        "tool": tool_label,
        "operation": operation,
        "path": target_clean,
        "ranges": ranges_list,
        "full_file": bool(full_file),
        "symbol": symbol_clean,
    }
    location = ""
    if ranges_list:
        location = ":" + ",".join(
            f"L{start}-{end}" for start, end in ranges_list
        )
    if symbol_clean:
        location += f"#{symbol_clean}"
    if not location and operation == "file_read" and full_file:
        location = " (full)"
    public_anchor_text = f"{tool_label} {target_clean}{location}".strip()
    stem = _sanitize_ref_component(base)
    if not stem:
        return None, None, None
    if ranges_list:
        suffix = f".L{ranges_list[0][0]}-{ranges_list[0][1]}"
    elif symbol_clean:
        suffix = _sanitize_ref_component(symbol_clean)
    elif operation == "file_read" and full_file:
        suffix = ".full"
    elif operation == "file_edit" and full_file:
        suffix = ".write"
    elif operation == "search":
        suffix = ".search"
    elif operation == "shell":
        suffix = ".cmd"
    else:
        suffix = ""
    max_len = 32
    if len(suffix) > max_len - 1:
        suffix = suffix[: max_len - 1]
    keep = max_len - len(suffix)
    safe_ref = f"{stem[:keep]}{suffix}"
    if _SAFE_PUBLIC_REF_RE.fullmatch(safe_ref) is None:
        return None, None, None
    return safe_ref, public_anchor, public_anchor_text


def _merged_ranges(
    ranges: Sequence[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    merged: list[tuple[int, int]] = []
    for low, high in sorted(ranges):
        if merged and low <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], high))
        else:
            merged.append((low, high))
    return tuple(merged)


def _ranges_cover(
    available: Sequence[tuple[int, int]],
    required: Sequence[tuple[int, int]],
) -> bool:
    merged = _merged_ranges(available)
    return all(
        any(start <= low and high <= end for start, end in merged)
        for low, high in required
    )


def _classify_read_completeness(
    *, complete: bool, truncated: bool, full_file: bool
) -> str:
    if truncated:
        return "host_truncated"
    if complete and full_file:
        return "full_file"
    if complete and not full_file:
        return "requested_range_complete"
    return "unknown"


def _identity_resource(identity: Any) -> str | None:
    if identity is None:
        return None
    operation = getattr(identity, "operation", None)
    if operation not in _SINGLE_TARGET_OPERATIONS:
        return None
    if operation == "shell":
        return getattr(identity, "cwd", None) or None
    parts = str(getattr(identity, "canonical_key", "")).split("\x1f")
    if len(parts) >= 2 and parts[1] and parts[1] != "patch":
        return parts[1]
    return None


def _resolve_fs_path(
    path: str | None, *, cwd: str | None = None
) -> str | None:
    if not isinstance(path, str) or not path.strip():
        return None
    raw = path.strip()
    if os.path.isabs(raw) or not cwd:
        return raw
    return os.path.join(cwd, raw)


def _stat_file_path(
    path: str | None, *, cwd: str | None = None
) -> tuple[int, int, int] | None:
    resolved = _resolve_fs_path(path, cwd=cwd)
    if not resolved:
        return None
    try:
        st = os.stat(resolved)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def _raw_read_path(tool_input: Mapping[str, Any]) -> str | None:
    for key in ("file_path", "filePath", "path", "target_file"):
        value = tool_input.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _match_safe_stderr_redirect(text: str, index: int) -> int:
    """Return end index if ``text[index:]`` is a standalone ``2>&1`` or ``2>/dev/null``."""
    length = len(text)
    if index + 1 >= length or text[index] != "2" or text[index + 1] != ">":
        return 0
    if index > 0 and text[index - 1] not in " \t;&|\r\n":
        return 0
    pos = index + 2
    if text.startswith("&1", pos):
        end = pos + 2
        if end == length or text[end] in " \t;&|\r\n":
            return end
        return 0
    while pos < length and text[pos] in " \t":
        pos += 1
    if text.startswith("/dev/null", pos):
        end = pos + len("/dev/null")
        if end == length or text[end] in " \t;&|\r\n":
            return end
        return 0
    return 0


def _split_shell_pipeline(command: str) -> list[list[str]] | None:
    """Split a simple single/piped shell command without metacharacters."""
    stages: list[list[str]] = []
    stage: list[str] = []
    buf: list[str] = []
    started = False
    quote = ""
    index = 0
    while index < len(command):
        ch = command[index]
        if ch in "\r\n\x00" or ch == "`":
            return None
        if ch == "$" and index + 1 < len(command) and command[index + 1] == "(":
            return None
        if quote:
            if ch == quote:
                quote = ""
            else:
                buf.append(ch)
            index += 1
            continue
        if not started:
            redir_end = _match_safe_stderr_redirect(command, index)
            if redir_end:
                index = redir_end
                continue
        if ch in "'\"":
            quote = ch
            started = True
            index += 1
            continue
        if ch in "><;&(){}":
            return None
        if ch.isspace():
            if started:
                stage.append("".join(buf))
                buf.clear()
                started = False
            index += 1
            continue
        if ch == "|":
            if started:
                stage.append("".join(buf))
                buf.clear()
                started = False
            if not stage:
                return None
            stages.append(stage)
            stage = []
            index += 1
            continue
        buf.append(ch)
        started = True
        index += 1
    if quote:
        return None
    if started:
        stage.append("".join(buf))
    if not stage:
        return None
    stages.append(stage)
    return stages


def _is_safe_sed_script(script: str) -> bool:
    text = script.strip()
    if not text:
        return False
    if _SED_SAFE_SIMPLE_SCRIPT_RE.fullmatch(text):
        return True
    parts = [part.strip() for part in text.split(";") if part.strip()]
    if not parts:
        return False
    for part in parts:
        if _SED_SAFE_SIMPLE_SCRIPT_RE.fullmatch(part):
            continue
        if _SED_SAFE_SUBST_RE.fullmatch(part):
            continue
        return False
    return True


def _is_readonly_sed(args: Sequence[str]) -> bool:
    scripts: list[str] = []
    index = 0
    end_of_opts = False
    while index < len(args):
        token = args[index]
        if end_of_opts or not token.startswith("-") or token == "-":
            if not scripts:
                scripts.append(token)
            index += 1
            continue
        if token == "--":
            end_of_opts = True
            index += 1
            continue
        if token in {"-i", "--in-place", "-f", "--file"} or token.startswith(
            ("--in-place=", "--file=", "-i", "-f")
        ):
            return False
        if token in {"-e", "--expression"}:
            if index + 1 >= len(args):
                return False
            scripts.append(args[index + 1])
            index += 2
            continue
        if token.startswith("--expression="):
            scripts.append(token.split("=", 1)[1])
            index += 1
            continue
        if token in {
            "-n",
            "--quiet",
            "--silent",
            "-E",
            "-r",
            "--regexp-extended",
            "-u",
            "--unbuffered",
        }:
            index += 1
            continue
        if token.startswith("-") and not token.startswith("--"):
            short_flags = token[1:]
            if any(flag in short_flags for flag in ("i", "f")):
                return False
            if set(short_flags) <= {"n", "E", "r", "u"}:
                index += 1
                continue
        return False
    return bool(scripts) and all(_is_safe_sed_script(s) for s in scripts)


def _is_readonly_git(args: Sequence[str]) -> bool:
    index = 0
    while index < len(args):
        token = args[index]
        if token in _GIT_GLOBAL_BOOL_FLAGS:
            index += 1
            continue
        if token in _GIT_GLOBAL_VALUE_FLAGS:
            if index + 1 >= len(args):
                return False
            index += 2
            continue
        if token.startswith(("--git-dir=", "--work-tree=")):
            index += 1
            continue
        if token.startswith("-"):
            return False
        break
    if index >= len(args):
        return False
    subcmd = args[index].casefold()
    if subcmd not in _FACTS_READONLY_GIT_SUBCOMMANDS:
        return False
    sub_args = args[index + 1 :]
    if subcmd == "branch":
        for token in sub_args:
            if not token.startswith("-"):
                return False
            flag_name = token.split("=", 1)[0]
            if flag_name not in _GIT_BRANCH_READONLY_FLAGS:
                return False
    return True


def _is_readonly_pytest(head: str, args: Sequence[str]) -> bool:
    if head == "pytest":
        return True
    if head in {"python", "python3"}:
        index = 0
        while index < len(args) and args[index] in {"-B", "-u", "-s", "-E"}:
            index += 1
        return (
            index + 1 < len(args)
            and args[index] == "-m"
            and args[index + 1] == "pytest"
        )
    return False


def _shell_command_text(tool_input: object) -> str | None:
    if not isinstance(tool_input, Mapping):
        return None
    commands: list[str] = []
    for key in _READONLY_SHELL_COMMAND_KEYS:
        if key not in tool_input:
            continue
        value = tool_input.get(key)
        if value is None:
            continue
        if not isinstance(value, str):
            return None
        if value.strip():
            commands.append(value.strip())
    if not commands or len(set(commands)) != 1:
        return None
    return commands[0]


def _tokenize_simple_words(command: str) -> list[str] | None:
    """Split a command string into shell words without executing metacharacters."""
    words: list[str] = []
    buf: list[str] = []
    started = False
    quote = ""
    index = 0
    while index < len(command):
        ch = command[index]
        if ch in "\r\n\x00":
            return None
        if quote:
            if ch == quote:
                quote = ""
            elif quote == '"' and ch == "\\" and index + 1 < len(command):
                next_ch = command[index + 1]
                if next_ch in {'"', "\\", "$", "`"}:
                    buf.append(next_ch)
                    index += 2
                    continue
                buf.append(ch)
            else:
                buf.append(ch)
            index += 1
            continue
        if ch in "'\"":
            quote = ch
            started = True
            index += 1
            continue
        if ch.isspace():
            if started:
                words.append("".join(buf))
                buf.clear()
                started = False
            index += 1
            continue
        buf.append(ch)
        started = True
        index += 1
    if quote:
        return None
    if started:
        words.append("".join(buf))
    return words


def _unwrap_shell_launcher(command: str) -> str:
    """Unwrap a leading ``(/bin/)?(sh|bash|zsh) (-(c|lc)|-l -c) 'body'`` launcher."""
    text = command.strip()
    if not text:
        return text
    words = _tokenize_simple_words(text)
    if not words or len(words) not in (3, 4):
        return text
    head = words[0].replace("\\", "/").rsplit("/", 1)[-1].casefold()
    if head.endswith(".exe"):
        head = head[:-4]
    if head not in _SHELL_LAUNCHER_HEADS:
        return text
    if len(words) == 3 and words[1] in _SHELL_LAUNCHER_FLAGS:
        inner = words[2].strip()
        if inner:
            return inner
    if (
        len(words) == 4
        and words[1] in {"-l", "--login"}
        and words[2] == "-c"
    ):
        inner = words[3].strip()
        if inner:
            return inner
    return text


def _normalize_shell_command_for_retry(command: str) -> str:
    unwrapped = _unwrap_shell_launcher(command.strip())
    return " ".join(unwrapped.split())


def _split_compound_shell(command: str) -> list[str] | None:
    """Split top-level ``&&`` / ``;`` / newline sub-commands safely, respecting quotes."""
    unwrapped = _unwrap_shell_launcher(command.strip())
    if not unwrapped:
        return None
    parts: list[str] = []
    buf: list[str] = []
    quote = ""
    index = 0
    length = len(unwrapped)
    while index < length:
        ch = unwrapped[index]
        if ch == "\x00" or ch == "`":
            return None
        if ch == "$" and index + 1 < length and unwrapped[index + 1] == "(":
            return None
        if quote:
            if ch in "\r\n":
                return None
            buf.append(ch)
            if ch == quote:
                quote = ""
            elif quote == '"' and ch == "\\" and index + 1 < length:
                buf.append(unwrapped[index + 1])
                index += 2
                continue
            index += 1
            continue
        if ch in "\r\n":
            if buf and buf[-1] == "\\":
                return None
            sub = "".join(buf).strip()
            if sub:
                parts.append(sub)
            buf.clear()
            index += 1
            continue
        redir_end = _match_safe_stderr_redirect(unwrapped, index)
        if redir_end:
            buf.append(unwrapped[index:redir_end])
            index = redir_end
            continue
        if ch in "'\"":
            quote = ch
            buf.append(ch)
            index += 1
            continue
        if ch in "><(){}":
            return None
        if ch == "|" and index + 1 < length and unwrapped[index + 1] == "|":
            return None
        if ch == "&":
            if index + 1 < length and unwrapped[index + 1] == "&":
                sub = "".join(buf).strip()
                if not sub:
                    return None
                parts.append(sub)
                buf.clear()
                index += 2
                continue
            return None
        if ch == ";":
            sub = "".join(buf).strip()
            if sub:
                parts.append(sub)
            buf.clear()
            index += 1
            continue
        buf.append(ch)
        index += 1
    if quote:
        return None
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts or None


def _is_readonly_single_shell_pipeline(
    subcmd: str, *, allow_separator_echo: bool = False
) -> bool:
    stages = _split_shell_pipeline(subcmd)
    if not stages:
        return False
    for stage_index, words in enumerate(stages):
        if not words:
            return False
        head = words[0].replace("\\", "/").rsplit("/", 1)[-1].casefold()
        if head.endswith(".exe"):
            head = head[:-4]
        args = words[1:]
        if (
            allow_separator_echo
            and len(stages) == 1
            and head in _FACTS_READONLY_SEPARATOR_HEADS
        ):
            continue
        if head in _FACTS_READONLY_POSIX_HEADS:
            if head == "rg":
                for token in args:
                    low = token.casefold()
                    if (
                        low in {"--pre", "--pre-glob", "-z", "--search-zip"}
                        or low.startswith("--pre=")
                        or low.startswith("--pre-glob=")
                        or (
                            low.startswith("-")
                            and not low.startswith("--")
                            and "z" in low[1:]
                        )
                    ):
                        return False
            elif head == "find":
                for token in args:
                    if token == "-delete" or token.startswith(
                        ("-exec", "-ok", "-fprint", "-fls")
                    ):
                        return False
            continue
        if head == "sed":
            if not _is_readonly_sed(args):
                return False
            continue
        if head == "git":
            if not _is_readonly_git(args):
                return False
            continue
        if _is_readonly_pytest(head, args):
            continue
        if stage_index > 0 and head in _FACTS_READONLY_PIPELINE_FILTERS:
            if head == "sort" and any(
                token == "-o" or token.startswith(("-o", "--output"))
                for token in args
            ):
                return False
            continue
        return False
    return True


def _is_facts_readonly_shell(
    tool_name: object, tool_input: object
) -> bool:
    """True for proven read-only shell commands tracked in user-plugin facts."""
    if is_proven_readonly_shell(tool_name, tool_input):
        return True
    if not isinstance(tool_name, str) or not isinstance(tool_input, Mapping):
        return False
    low_tool = tool_name.strip().casefold()
    # Interactive PTY stdin writes can mutate files arbitrarily regardless of
    # any accompanying parameters, so they are never proven read-only.
    if low_tool == "write_stdin":
        return False
    if low_tool not in _SHELL_TOOL_NAMES:
        return False
    command = _shell_command_text(tool_input)
    if not command:
        return False
    unwrapped = _unwrap_shell_launcher(command)
    if command_write_facts(command) or command_write_facts(unwrapped):
        return False
    subcmds = _split_compound_shell(unwrapped)
    if not subcmds:
        return False
    is_compound = len(subcmds) > 1
    non_sep_count = 0
    for subcmd in subcmds:
        if not _is_readonly_single_shell_pipeline(
            subcmd, allow_separator_echo=is_compound
        ):
            return False
        stages = _split_shell_pipeline(subcmd)
        if stages:
            head = (
                stages[0][0].replace("\\", "/").rsplit("/", 1)[-1].casefold()
            )
            if head not in _FACTS_READONLY_SEPARATOR_HEADS:
                non_sep_count += 1
    return non_sep_count > 0


def _parse_sed_range_script(
    script: str,
) -> tuple[tuple[tuple[int, int], ...] | None, bool]:
    """Return ``(ranges, full_file)`` for a single print-range sed script."""
    text = script.strip()
    m_range = _SED_RANGE_PRINT_RE.fullmatch(text)
    if m_range is not None:
        start = int(m_range.group(1))
        end = int(m_range.group(2))
        if start >= 1 and end >= start:
            return ((start, end),), False
        return None, False
    m_single = _SED_SINGLE_PRINT_RE.fullmatch(text)
    if m_single is not None:
        line_no = int(m_single.group(1))
        if line_no >= 1:
            return ((line_no, line_no),), False
        return None, False
    m_eof = _SED_TO_EOF_PRINT_RE.fullmatch(text)
    if m_eof is not None:
        start = int(m_eof.group(1))
        if start == 1:
            return (), True
    return None, False


def _parse_head_line_count(args: Sequence[str]) -> tuple[int | None, list[str]]:
    """Return ``(line_count, file_args)`` for ``head``; ``None`` if unsupported."""
    count = 10
    files: list[str] = []
    index = 0
    end_of_opts = False
    while index < len(args):
        token = args[index]
        if end_of_opts or not token.startswith("-") or token == "-":
            files.append(token)
            index += 1
            continue
        if token == "--":
            end_of_opts = True
            index += 1
            continue
        if token in {"-n", "--lines"}:
            if index + 1 >= len(args):
                return None, []
            val = args[index + 1]
            if not val.isdigit() or int(val) < 1:
                return None, []
            count = int(val)
            index += 2
            continue
        if token.startswith("--lines="):
            val = token.split("=", 1)[1]
            if not val.isdigit() or int(val) < 1:
                return None, []
            count = int(val)
            index += 1
            continue
        if token.startswith("-n") and token[2:].isdigit() and int(token[2:]) >= 1:
            count = int(token[2:])
            index += 1
            continue
        if len(token) >= 2 and token[1:].isdigit() and int(token[1:]) >= 1:
            count = int(token[1:])
            index += 1
            continue
        if token in {"-q", "--quiet", "--silent", "-v", "--verbose"}:
            index += 1
            continue
        return None, []
    return count, files


def _parse_sed_read_stage(
    args: Sequence[str],
) -> tuple[tuple[tuple[int, int], ...] | None, bool, list[str]]:
    """Return ``(ranges, full_file, file_args)`` for a read-only ``sed -n``."""
    quiet = False
    scripts: list[str] = []
    files: list[str] = []
    index = 0
    end_of_opts = False
    while index < len(args):
        token = args[index]
        if end_of_opts or not token.startswith("-") or token == "-":
            if not scripts:
                scripts.append(token)
            else:
                files.append(token)
            index += 1
            continue
        if token == "--":
            end_of_opts = True
            index += 1
            continue
        if token in {"-n", "--quiet", "--silent"}:
            quiet = True
            index += 1
            continue
        if token in {"-e", "--expression"}:
            if index + 1 >= len(args):
                return None, False, []
            scripts.append(args[index + 1])
            index += 2
            continue
        if token.startswith("--expression="):
            scripts.append(token.split("=", 1)[1])
            index += 1
            continue
        if token in {"-E", "-r", "--regexp-extended", "-u", "--unbuffered"}:
            index += 1
            continue
        if token.startswith("-") and not token.startswith("--"):
            short = token[1:]
            if set(short) <= {"n", "E", "r", "u"}:
                if "n" in short:
                    quiet = True
                index += 1
                continue
        return None, False, []
    if not quiet or len(scripts) != 1:
        return None, False, []
    ranges, full_file = _parse_sed_range_script(scripts[0])
    if ranges is None:
        return None, False, []
    return ranges, full_file, files


def _parse_cat_or_nl_files(head: str, args: Sequence[str]) -> list[str] | None:
    files: list[str] = []
    index = 0
    end_of_opts = False
    nl_value_flags = frozenset({"-b", "-s", "-w", "-n", "-v", "-i", "-l"})
    while index < len(args):
        token = args[index]
        if end_of_opts or not token.startswith("-") or token == "-":
            if token != "-":
                files.append(token)
            index += 1
            continue
        if token == "--":
            end_of_opts = True
            index += 1
            continue
        if head == "nl" and token in nl_value_flags:
            if index + 1 >= len(args):
                return None
            index += 2
            continue
        index += 1
    return files


def _extract_pipeline_file_reads(
    subcmd: str, *, cwd: str | None, platform: str
) -> tuple[list[_ShellFileReadSpec], bool]:
    """Return ``(specs, is_pure_file_read_or_separator)`` for one pipeline."""
    stages = _split_shell_pipeline(subcmd)
    if not stages:
        return [], False
    first = stages[0]
    head = first[0].replace("\\", "/").rsplit("/", 1)[-1].casefold()
    if head.endswith(".exe"):
        head = head[:-4]
    args = first[1:]

    if len(stages) == 1 and head in _FACTS_READONLY_SEPARATOR_HEADS:
        return [], True

    if head in {"cat", "nl"}:
        raw_files = _parse_cat_or_nl_files(head, args)
        if not raw_files:
            return [], False
        norm_files: list[str] = []
        for raw in raw_files:
            norm = _norm_path(raw, cwd=cwd, platform=platform)
            if not norm:
                return [], False
            norm_files.append(norm)
        if len(stages) == 1:
            return [
                _ShellFileReadSpec(path=p, ranges=(), full_file=True)
                for p in norm_files
            ], True
        if len(stages) == 2 and len(norm_files) == 1:
            s2_head = (
                stages[1][0].replace("\\", "/").rsplit("/", 1)[-1].casefold()
            )
            s2_args = stages[1][1:]
            if s2_head == "sed":
                ranges, full_file, extra = _parse_sed_read_stage(s2_args)
                if ranges is not None and not extra:
                    return [
                        _ShellFileReadSpec(
                            path=norm_files[0],
                            ranges=ranges,
                            full_file=full_file,
                        )
                    ], True
            elif s2_head == "head":
                count, extra = _parse_head_line_count(s2_args)
                if count is not None and not extra:
                    return [
                        _ShellFileReadSpec(
                            path=norm_files[0],
                            ranges=((1, count),),
                            full_file=False,
                        )
                    ], True
            elif s2_head in {"cat", "nl"}:
                extra = _parse_cat_or_nl_files(s2_head, s2_args)
                if extra == []:
                    return [
                        _ShellFileReadSpec(
                            path=norm_files[0], ranges=(), full_file=True
                        )
                    ], True
        return [], False

    if head == "sed":
        if len(stages) > 2:
            return [], False
        if len(stages) == 2:
            s2_head = (
                stages[1][0].replace("\\", "/").rsplit("/", 1)[-1].casefold()
            )
            if s2_head not in {"cat", "nl"}:
                return [], False
        ranges, full_file, raw_files = _parse_sed_read_stage(args)
        if ranges is None or not raw_files:
            return [], False
        specs: list[_ShellFileReadSpec] = []
        for raw in raw_files:
            if raw == "-":
                return [], False
            norm = _norm_path(raw, cwd=cwd, platform=platform)
            if not norm:
                return [], False
            specs.append(
                _ShellFileReadSpec(
                    path=norm, ranges=ranges, full_file=full_file
                )
            )
        return specs, True

    if head == "head":
        if len(stages) > 1:
            return [], False
        count, raw_files = _parse_head_line_count(args)
        if count is None or not raw_files:
            return [], False
        specs = []
        for raw in raw_files:
            if raw == "-":
                return [], False
            norm = _norm_path(raw, cwd=cwd, platform=platform)
            if not norm:
                return [], False
            specs.append(
                _ShellFileReadSpec(
                    path=norm, ranges=((1, count),), full_file=False
                )
            )
        return specs, True

    return [], False


def _extract_shell_file_reads(
    command: str, *, cwd: str | None, platform: str
) -> tuple[tuple[_ShellFileReadSpec, ...], bool]:
    """Extract all file-read specs from a verified read-only shell command."""
    unwrapped = _unwrap_shell_launcher(command.strip())
    if (
        not unwrapped
        or command_write_facts(command)
        or command_write_facts(unwrapped)
    ):
        return (), False
    subcmds = _split_compound_shell(unwrapped)
    if not subcmds:
        return (), False
    is_compound = len(subcmds) > 1
    for subcmd in subcmds:
        if not _is_readonly_single_shell_pipeline(
            subcmd, allow_separator_echo=is_compound
        ):
            return (), False
    specs: list[_ShellFileReadSpec] = []
    all_pure = True
    for subcmd in subcmds:
        sub_specs, pure = _extract_pipeline_file_reads(
            subcmd, cwd=cwd, platform=platform
        )
        specs.extend(sub_specs)
        if not pure:
            all_pure = False
    return tuple(specs), (all_pure and bool(specs))


def _file_line_count_at_most(path: str, limit: int) -> bool:
    """True when *path* is an existing local file with at most *limit* lines."""
    if limit < 1 or not isinstance(path, str) or not path:
        return False
    try:
        if not os.path.isfile(path):
            return False
        count = 0
        with open(path, "rb") as handle:
            for _line in handle:
                count += 1
                if count > limit:
                    return False
        return count > 0
    except OSError:
        return False


def _extract_exit_code(
    payload: Mapping[str, Any] | None,
    output: object,
    *,
    is_err: bool = False,
) -> int | None:
    """Extract integer shell exit code from hook payload or tool output."""
    sources: list[Mapping[str, Any]] = []
    if isinstance(payload, Mapping):
        sources.append(payload)
    if isinstance(output, Mapping):
        sources.append(output)
        for nested_key in ("metadata", "result", "details"):
            nested = output.get(nested_key)
            if isinstance(nested, Mapping):
                sources.append(nested)
    for src in sources:
        for key in (
            "exit_code",
            "exitCode",
            "returncode",
            "return_code",
            "status_code",
        ):
            val = src.get(key)
            if isinstance(val, int) and not isinstance(val, bool):
                return val
    text, _truncated = _extract_output_text(output)
    if isinstance(text, str) and text.strip():
        match = _EXIT_CODE_TEXT_RE.search(text)
        if match is not None:
            raw_num = match.group(1) or match.group(2)
            if raw_num is not None:
                try:
                    return int(raw_num)
                except ValueError:
                    pass
    if is_err:
        return None
    return None


def _extract_patch_targets(
    patch_text: str, *, cwd: str | None, platform: str
) -> tuple[str, ...]:
    """Extract normalized paths from Codex apply_patch text.

    Returns ``()`` conservatively when no patch file headers are present, an
    unrecognized ``*** `` header appears, or any target path cannot be
    normalized.
    """
    if not isinstance(patch_text, str) or not patch_text.strip():
        return ()
    found: list[str] = []
    for raw_line in patch_text.splitlines():
        line = raw_line.rstrip("\r")
        match = _PATCH_PATH_RE.match(line)
        if match is not None:
            norm = _norm_path(match.group(1), cwd=cwd, platform=platform)
            if not norm:
                return ()
            if norm not in found:
                found.append(norm)
            continue
        stripped = line.strip()
        if stripped.startswith("*** ") and stripped not in _PATCH_MARKER_LINES:
            return ()
    return tuple(found)


def _is_deterministic_failure(output: object) -> bool:
    """True when an error output is complete, non-empty, and non-transient."""
    text, truncated = _extract_output_text(output)
    if truncated or not isinstance(text, str) or not text.strip():
        return False
    if _TRANSIENT_FAILURE_RE.search(text):
        return False
    return True


def _is_exact_edit_tool(normalized_name: str) -> bool:
    return normalized_name in _EXACT_EDIT_TOOL_NAMES or normalized_name.startswith(
        "str_replace"
    )


def _classify_call(
    *,
    tool_name: str,
    tool_input: Mapping[str, Any],
    cwd: str | None,
    platform: str,
    raw_tool_input: object = None,
) -> tuple[str, str | None, tuple[str, ...]]:
    low_name = (tool_name or "").strip().casefold()
    identity_tool_name = "shell" if low_name in _SHELL_TOOL_NAMES else tool_name
    identity = generic_tool_identity(
        identity_tool_name, tool_input, cwd=cwd, path_platform=platform
    )
    op = identity.operation if identity is not None else None

    if op in {"shell", "shell_command"} or low_name in _SHELL_TOOL_NAMES:
        if _is_facts_readonly_shell(tool_name, tool_input):
            tgt = _identity_resource(identity)
            if tgt is None:
                tgt = _norm_path(cwd, cwd=cwd, platform=platform) or cwd
            return "readonly_shell", tgt, ()
        return "shell", None, ()

    if op == "file_read":
        tgt = _identity_resource(identity)
        if tgt is None:
            for key in ("file_path", "filePath", "path", "target_file"):
                tgt = _norm_path(
                    tool_input.get(key), cwd=cwd, platform=platform
                )
                if tgt:
                    break
        return "read", tgt, ()

    if op == "search":
        tgt = _identity_resource(identity)
        if tgt is None:
            tgt = _norm_path(cwd, cwd=cwd, platform=platform) or cwd
        return "search", tgt, ()

    if (
        op in _WRITE_OPS
        or low_name in _WRITE_TOOL_NAMES
        or _is_exact_edit_tool(low_name)
    ):
        write_targets: list[str] = []
        id_tgt = _identity_resource(identity)
        if id_tgt and id_tgt not in write_targets:
            write_targets.append(id_tgt)
        for key in ("file_path", "filePath", "path", "target_file"):
            norm = _norm_path(tool_input.get(key), cwd=cwd, platform=platform)
            if norm and norm not in write_targets:
                write_targets.append(norm)
        patch_candidates: list[str] = []
        for key in ("patch", "input"):
            val = tool_input.get(key)
            if isinstance(val, str) and val.strip():
                patch_candidates.append(val)
        if isinstance(raw_tool_input, str) and raw_tool_input.strip():
            patch_candidates.append(raw_tool_input)
        for patch_text in patch_candidates:
            parsed = _extract_patch_targets(
                patch_text, cwd=cwd, platform=platform
            )
            if not parsed:
                return "write", None, ()
            for norm in parsed:
                if norm not in write_targets:
                    write_targets.append(norm)
        return "write", None, tuple(write_targets)

    return "other", None, ()


def _proof_flags(
    *,
    visible: bool | None = None,
    deterministic_failure: bool | None = None,
    authorized: bool | None = None,
    recoverable: bool | None = None,
    effects_safe: bool | None = None,
    unchanged: bool | None = None,
    no_new_diagnostics: bool | None = None,
    explicit_repeat: bool | None = None,
    fresh_required: bool | None = None,
    uncertain_commit: bool | None = None,
    requires_new_effect: bool | None = None,
    direct_feedback: bool | None = None,
    transient_fault: bool | None = None,
    diagnostics_equivalent: bool | None = None,
    transport: bool | None = None,
) -> dict[str, bool | None]:
    return {
        "visible": visible,
        "deterministic_failure": deterministic_failure,
        "authorized": authorized,
        "recoverable": recoverable,
        "effects_safe": effects_safe,
        "unchanged": unchanged,
        "no_new_diagnostics": no_new_diagnostics,
        "explicit_repeat": explicit_repeat,
        "fresh_required": fresh_required,
        "uncertain_commit": uncertain_commit,
        "requires_new_effect": requires_new_effect,
        "direct_feedback": direct_feedback,
        "transient_fault": transient_fault,
        "diagnostics_equivalent": diagnostics_equivalent,
        "transport": transport,
    }


def _canonical_arguments_json(tool_input: Mapping[str, Any]) -> str:
    try:
        return json.dumps(dict(tool_input), sort_keys=True)
    except (TypeError, ValueError):
        return json.dumps(dict(tool_input), sort_keys=True, default=str)


def _search_output_complete(output: object) -> tuple[bool, bool]:
    text, truncated = _extract_output_text(output)
    if truncated:
        return False, True
    if text is None:
        return False, False
    return True, False


def _settled_calls(state: _ScopeFactsState) -> dict[str, int]:
    settled = getattr(state, "_settled_calls", None)
    if not isinstance(settled, dict):
        settled = {}
        state._settled_calls = settled
    return settled


def _has_competing_write(state: _ScopeFactsState, target: str) -> bool:
    for call in state.in_flight.values():
        if call.kind == "shell":
            return True
        if call.kind == "write":
            if not call.write_targets:
                return True
            if any(
                _paths_intersect(target, written)
                for written in call.write_targets
            ):
                return True
    return False


def _promote_eligible_reads(
    state: _ScopeFactsState, epoch: int
) -> None:
    for rec in state.completed_reads.values():
        if (
            not rec.visible
            and rec.status in {"success", "deterministic_failure"}
            and rec.completed_batch_id < state.batch_seq
            and rec.write_seq == state.write_fence_seq
            and rec.epoch == epoch
            and not _has_competing_write(state, rec.target)
        ):
            rec.visible = True
            rec.visibility_source = "user_plugin_sequential_boundary"
    promoted_call_ids: list[str] = []
    for call_id, entries in list(state.pending_file_reads.items()):
        remaining: list[_CachedFileRead] = []
        for entry in entries:
            if (
                entry.write_seq != state.write_fence_seq
                or entry.epoch != epoch
            ):
                continue
            if (
                entry.completed_batch_id < state.batch_seq
                and not _has_competing_write(state, entry.path)
            ):
                existing = state.file_reads.get(entry.path)
                if (
                    existing is not None
                    and existing.write_seq == state.write_fence_seq
                    and existing.epoch == epoch
                    and existing.file_stat == entry.file_stat
                ):
                    merged_full = existing.full_file or entry.full_file
                    merged_ranges = (
                        ()
                        if merged_full
                        else _merged_ranges(
                            (*existing.ranges, *entry.ranges)
                        )
                    )
                    state.file_reads[entry.path] = _CachedFileRead(
                        path=entry.path,
                        ranges=merged_ranges,
                        full_file=merged_full,
                        write_seq=state.write_fence_seq,
                        completed_batch_id=entry.completed_batch_id,
                        epoch=epoch,
                        visible=True,
                        source_call_id=entry.source_call_id,
                        file_stat=entry.file_stat,
                        stat_path=entry.stat_path or existing.stat_path,
                    )
                else:
                    state.file_reads[entry.path] = _CachedFileRead(
                        path=entry.path,
                        ranges=(() if entry.full_file else entry.ranges),
                        full_file=entry.full_file,
                        write_seq=state.write_fence_seq,
                        completed_batch_id=entry.completed_batch_id,
                        epoch=epoch,
                        visible=True,
                        source_call_id=entry.source_call_id,
                        file_stat=entry.file_stat,
                        stat_path=entry.stat_path,
                    )
            else:
                remaining.append(entry)
        if remaining:
            state.pending_file_reads[call_id] = remaining
        else:
            promoted_call_ids.append(call_id)
    for call_id in promoted_call_ids:
        state.pending_file_reads.pop(call_id, None)
    for known in state.known_files.values():
        if (
            not known.visible
            and known.completed_batch_id < state.batch_seq
            and known.write_seq == state.write_fence_seq
            and known.epoch == epoch
            and not _has_competing_write(state, known.target)
        ):
            known.visible = True
            known.visibility_source = "user_plugin_sequential_boundary"


def _evict_stale_file_entries(state: _ScopeFactsState, path: str) -> None:
    """Remove cached file reads and completed file_read producers for *path*."""
    state.file_reads.pop(path, None)
    stale_ids = [
        cid
        for cid, rec in state.completed_reads.items()
        if rec.operation == "file_read" and rec.target == path
    ]
    for cid in stale_ids:
        state.completed_reads.pop(cid, None)


def _cached_file_covers(
    state: _ScopeFactsState,
    *,
    path: str,
    ranges: Sequence[tuple[int, int]],
    full_file: bool,
    epoch: int,
    cwd: str | None = None,
) -> bool:
    cached = state.file_reads.get(path)
    if (
        cached is None
        or not cached.visible
        or cached.write_seq != state.write_fence_seq
        or cached.epoch != epoch
    ):
        return False
    live_stat = _stat_file_path(cached.stat_path or path, cwd=cwd)
    if live_stat != cached.file_stat:
        _evict_stale_file_entries(state, path)
        return False
    if cached.full_file:
        return True
    if full_file:
        return False
    if not ranges:
        return False
    return _ranges_cover(cached.ranges, ranges)


def _extract_raw_path(tool_input: Mapping[str, Any]) -> str | None:
    for key in _PATH_INPUT_KEYS:
        val = tool_input.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _resolve_tool_input_fs_path(
    tool_input: Mapping[str, Any], cwd: str | None
) -> Path | None:
    raw = _extract_raw_path(tool_input)
    if not raw:
        return None
    candidate = Path(raw)
    if not candidate.is_absolute():
        if not isinstance(cwd, str) or not cwd.strip():
            return None
        candidate = Path(cwd.strip()) / candidate
    return candidate


def _read_disk_file_snapshot(
    fs_path: Path, *, max_bytes: int = _KNOWN_FILE_MAX_BYTES
) -> tuple[str, str, int, int] | None:
    """Return ``(text, sha256_hex, size, mtime_ns)`` or ``None`` (fail-closed)."""
    try:
        st1 = fs_path.stat()
    except OSError:
        return None
    if not stat.S_ISREG(st1.st_mode):
        return None
    if st1.st_size > max_bytes:
        return None
    try:
        raw_bytes = fs_path.read_bytes()
    except OSError:
        return None
    if len(raw_bytes) != st1.st_size:
        return None
    try:
        st2 = fs_path.stat()
    except OSError:
        return None
    if st2.st_size != st1.st_size or st2.st_mtime_ns != st1.st_mtime_ns:
        return None
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        return None
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return None
    digest = hashlib.sha256(raw_bytes).hexdigest()
    return text, digest, st1.st_size, st1.st_mtime_ns


def _extract_write_content(tool_input: Mapping[str, Any]) -> str | None:
    for key in _WRITE_CONTENT_KEYS:
        val = tool_input.get(key)
        if isinstance(val, str):
            return val
    return None


def _extract_single_edit_pair(
    mapping: Mapping[str, Any],
) -> tuple[str, str, bool] | None:
    old_val: object = None
    for key in (
        "old_string",
        "old_str",
        "oldText",
        "old",
        "target",
        "Target",
        "TargetContent",
    ):
        if key in mapping:
            old_val = mapping.get(key)
            break
    new_val: object = None
    for key in (
        "new_string",
        "new_str",
        "newText",
        "new",
        "replacement",
        "Replacement",
        "ReplacementContent",
    ):
        if key in mapping:
            new_val = mapping.get(key)
            break
    if not isinstance(old_val, str) or not old_val:
        return None
    if not isinstance(new_val, str):
        return None
    raw_replace_all = mapping.get("replace_all", False)
    if not isinstance(raw_replace_all, bool):
        return None
    return old_val, new_val, raw_replace_all


def _extract_edit_pairs(
    tool_name: str, tool_input: Mapping[str, Any]
) -> list[tuple[str, str, bool]] | None:
    command = str(tool_input.get("command", "")).strip().casefold()
    if command not in {"", "str_replace", "replace"}:
        return None
    low_name = (tool_name or "").strip().casefold()
    raw_edits = tool_input.get("edits")
    if low_name == "multiedit" or raw_edits is not None:
        if not _is_sequence(raw_edits) or not raw_edits:
            return None
        pairs: list[tuple[str, str, bool]] = []
        for item in raw_edits:
            if not isinstance(item, Mapping):
                return None
            pair = _extract_single_edit_pair(item)
            if pair is None:
                return None
            pairs.append(pair)
        return pairs
    pair = _extract_single_edit_pair(tool_input)
    return [pair] if pair is not None else None


def _apply_exact_edits(
    content: str, pairs: Sequence[tuple[str, str, bool]]
) -> tuple[str | None, str | None]:
    """Apply edits sequentially and identify strings absent from the original."""
    current = content
    for old, new, replace_all in pairs:
        if not old:
            return None, None
        occurrences = current.count(old)
        if occurrences == 0:
            return None, old if old not in content else None
        if not replace_all and occurrences > 1:
            return None, None
        if replace_all:
            current = current.replace(old, new)
        else:
            current = current.replace(old, new, 1)
    return current, None


def _match_written_content_to_disk(
    written: str, disk_text: str
) -> str | None:
    if written == disk_text:
        return disk_text
    if "\r\n" in disk_text and written == disk_text.replace("\r\n", "\n"):
        return written
    return None


def _strip_numbered_lines(
    lines: Sequence[str], pattern: re.Pattern[str]
) -> list[str] | None:
    out: list[str] = []
    for expected, line in enumerate(lines, start=1):
        match = pattern.match(line)
        if match is None or int(match.group(1)) != expected:
            return None
        out.append(match.group(2))
    return out


def _match_read_output_to_disk(
    output: object, disk_text: str
) -> str | None:
    """Verify full-file read output against on-disk bytes; fail closed on mismatch."""
    text, truncated, hard_truncated, _eof, dsh_partial = _read_output_parts(
        output, is_full_file_request=True
    )
    if text is None or truncated or hard_truncated:
        return None
    if dsh_partial is not None:
        shown_start, shown_end, shown_total = dsh_partial
        if shown_start > 1 or shown_end < shown_total:
            return None
    cleaned = text.split("\n<system-reminder>", 1)[0]
    if cleaned == disk_text:
        return disk_text
    disk_lf = disk_text.replace("\r\n", "\n") if "\r\n" in disk_text else disk_text
    if "\r\n" in disk_text and cleaned == disk_lf:
        return cleaned
    body_lines = [
        line
        for line in cleaned.splitlines()
        if _READ_LINE_SUMMARY_RE.search(line) is None
    ]
    disk_lines = disk_lf.splitlines()
    if body_lines == disk_lines and len(cleaned.splitlines()) == len(body_lines):
        return disk_lf if "\r\n" in disk_text else disk_text
    for pattern in (_CLAUDE_NUMBERED_LINE_RE, _DSH_STRIP_NUMBERED_LINE_RE):
        stripped = _strip_numbered_lines(body_lines, pattern)
        if stripped is not None and stripped == disk_lines:
            return disk_lf if "\r\n" in disk_text else disk_text
    return None


def _invalidate_target_entries(state: _ScopeFactsState, target: str) -> None:
    state.known_files.pop(target, None)
    stale_reads = [
        cid
        for cid, rec in state.completed_reads.items()
        if _paths_intersect(rec.target, target)
    ]
    for cid in stale_reads:
        state.completed_reads.pop(cid, None)


def _verified_write_facts(
    state: _ScopeFactsState,
    *,
    target: str,
    tool_name: str,
    tool_input: Mapping[str, Any],
    cwd: str | None,
    host: str,
    actor: str,
    epoch: int,
    digest: str | None,
) -> dict[str, Any]:
    """Build write proofs from a recorded producer and a stable disk snapshot."""
    known = state.known_files.get(target)
    if known is None or not digest:
        return {}
    if (
        known.actor != actor
        or known.epoch != epoch
        or known.write_seq != state.write_fence_seq
        or known.visible is not True
        or known.visibility_source != "user_plugin_sequential_boundary"
        or not isinstance(known.producer_call_id, str)
        or not known.producer_call_id.strip()
    ):
        return {}
    fs_path = _resolve_tool_input_fs_path(tool_input, cwd)
    if fs_path is None:
        return {}
    snap = _read_disk_file_snapshot(fs_path)
    if snap is None:
        _invalidate_target_entries(state, target)
        return {}
    live_text, live_sha256, live_size, live_mtime_ns = snap
    if (
        live_sha256 != known.sha256
        or live_size != known.size
        or live_mtime_ns != known.mtime_ns
    ):
        # External modification detected: invalidate stale known state & reads.
        _invalidate_target_entries(state, target)
        return {}

    source_id = f"user-plugin:{host}" if host else "user-plugin"
    low_name = (tool_name or "").strip().casefold()
    # Strict UTF-8 decoding of the raw, BOM-free bytes is lossless. Compare
    # against that text, since the host's observed content may normalize CRLF.
    if low_name in _FULL_WRITE_TOOL_NAMES:
        if tool_input.get("append") is True or tool_input.get("Append") is True:
            return {}
        if _extract_write_content(tool_input) != live_text:
            return {}
        noop_form = "same_content"
    elif _is_exact_edit_tool(low_name):
        pairs = _extract_edit_pairs(tool_name, tool_input)
        if not pairs:
            return {}
        applied, missing_old = _apply_exact_edits(live_text, pairs)
        if known.complete is True and missing_old is not None:
            return {
                "infeasible_edit_proof": {
                    "disk_verified": True,
                    "complete_read": True,
                    "reason": "old_string_not_found",
                    "target": target,
                    "producer": known.producer_call_id,
                    "source_id": source_id,
                    "actor": actor,
                    "proof_epoch": epoch,
                    "request_digest": digest,
                }
            }
        if applied != live_text:
            return {}
        noop_form = (
            "same_strings"
            if all(old == new for old, new, _ in pairs)
            else "same_content"
        )
    else:
        return {}

    if known.ref is None:
        return {}
    return {
        "noop_write_proof": {
            "target": known.target,
            "form": noop_form,
            "producer": known.producer_call_id,
            "producer_operation": known.source_operation,
            "source_id": source_id,
            "ref": known.ref,
            "public_anchor": known.public_anchor,
            "public_anchor_text": known.public_anchor_text,
            "content_sha256": known.sha256,
            "disk_size": known.size,
            "disk_mtime_ns": known.mtime_ns,
            "disk_verified": True,
            "actor": known.actor,
            "epoch": known.epoch,
            "visibility_source": known.visibility_source,
            "request_digest": digest,
        }
    }


def _competing_write_for(
    state: _ScopeFactsState, call_id: str, target: str | None
) -> bool:
    for other_id, other in state.in_flight.items():
        if other_id == call_id:
            continue
        if other.kind == "shell":
            return True
        if other.kind == "write":
            if not other.write_targets:
                return True
            if target is None:
                return True
            if any(
                _paths_intersect(target, written)
                for written in other.write_targets
            ):
                return True
    return False


def _shell_match_key(arguments: str | None) -> str | None:
    if not isinstance(arguments, str) or not arguments.strip():
        return None
    try:
        parsed = json.loads(arguments)
    except (TypeError, ValueError):
        return _normalize_shell_command_for_retry(arguments) or None
    if isinstance(parsed, Mapping):
        cmd = _shell_command_text(parsed)
        if cmd:
            return _normalize_shell_command_for_retry(cmd) or None
    return None


def _find_visible_producer(
    state: _ScopeFactsState,
    *,
    target: str,
    digest: str,
    actor: str,
    epoch: int,
    required: Sequence[tuple[int, int]] = (),
    full_file: bool = True,
    operation: str = "file_read",
    arguments: str | None = None,
    cwd: str | None = None,
) -> _CompletedRead | None:
    found: _CompletedRead | None = None
    wanted_shell_key = (
        _shell_match_key(arguments) if operation == "shell" else None
    )
    stale_call_ids: list[str] = []
    evict_file_cache = False
    for call_id, rec in list(state.completed_reads.items()):
        if (
            rec.status not in {"success", "deterministic_failure"}
            or rec.operation != operation
            or rec.target != target
            or rec.actor != actor
            or rec.epoch != epoch
            or rec.write_seq != state.write_fence_seq
            or rec.visible is not True
            or rec.visibility_source != "user_plugin_sequential_boundary"
            or rec.complete is not True
            or rec.truncated
            or rec.ref is None
        ):
            continue
        if operation in {"search", "shell"}:
            if rec.completed_turn_seq != state.turn_seq:
                continue
            if operation == "shell":
                rec_shell_key = _shell_match_key(rec.arguments_json)
                if wanted_shell_key and rec_shell_key:
                    if rec_shell_key != wanted_shell_key:
                        continue
                else:
                    if rec.digest != digest:
                        continue
                    if arguments is not None and rec.arguments_json != arguments:
                        continue
            else:
                if rec.digest != digest:
                    continue
                if arguments is not None and rec.arguments_json != arguments:
                    continue
        else:
            if rec.digest != digest:
                continue
            live_stat = _stat_file_path(rec.stat_path or target, cwd=cwd)
            if live_stat != rec.file_stat:
                stale_call_ids.append(call_id)
                evict_file_cache = True
                continue
            if required:
                if not _ranges_cover(rec.ranges, required):
                    continue
            elif not full_file or not rec.full_file:
                continue
        found = rec
    for call_id in stale_call_ids:
        state.completed_reads.pop(call_id, None)
    if evict_file_cache:
        state.file_reads.pop(target, None)
    return found


# ---------------------------------------------------------------------------
# Enricher
# ---------------------------------------------------------------------------


def reset_scope(scope: Any) -> None:
    """Clear the per-scope trusted-facts state."""

    if scope is None:
        return
    facts = getattr(scope, "facts", None)
    if isinstance(facts, dict):
        facts.pop(_STATE_KEY, None)


class UserTrustedFactsEnricher:
    """Attach conservative trusted facts to host events for one scope."""

    def __call__(
        self, host: str, event: Mapping[str, Any], scope: Any
    ) -> Mapping[str, Any] | None:
        return self.enrich(host, event, scope)

    def reset_scope(self, scope: Any) -> None:
        reset_scope(scope)

    def enrich(
        self,
        host: str,
        event: Mapping[str, Any],
        scope: Any,
        *,
        normalized: NormalizedEvent | None = None,
    ) -> Mapping[str, Any] | None:
        if not isinstance(event, Mapping):
            return event
        canonical = canonical_user_plugin_host(host)
        facts_key = HOST_FACTS_KEY.get(canonical or "")
        if facts_key is None:
            return event
        if event.get("kind") == "ack":
            return event

        # Caller-supplied events must never smuggle untrusted B.1/C.2 write
        # proofs past the enricher; always strip those keys and recompute from
        # this scope's verified state.
        untrusted_write_proof_keys = (
            "noop_write_proof",
            "infeasible_edit_proof",
        )
        caller_keys = [facts_key]
        if "proof_facts" not in caller_keys:
            caller_keys.append("proof_facts")
        if canonical == "dsh":
            caller_keys.append("proof")
        stripped_caller: dict[str, dict[str, Any]] = {}
        had_caller_facts = False
        for key in caller_keys:
            if key not in event:
                continue
            had_caller_facts = True
            raw_val = event.get(key)
            if isinstance(raw_val, Mapping):
                cleaned = {
                    k: v
                    for k, v in raw_val.items()
                    if k not in untrusted_write_proof_keys
                }
                if cleaned:
                    stripped_caller[key] = cleaned

        if canonical == "claude":
            if event.get("kind") != "hook":
                if not had_caller_facts:
                    return event
                out = dict(event)
                for key in caller_keys:
                    if key in stripped_caller:
                        out[key] = stripped_caller[key]
                    else:
                        out.pop(key, None)
                return out
            facts = self._enrich_claude(event, scope)
        elif canonical == "codex":
            facts = self._enrich_codex(event, scope)
        elif canonical == "dsh":
            facts = self._enrich_dsh(event, scope)
        elif canonical == "antigravity":
            facts = (
                self.enrich_normalized(normalized, scope)
                if normalized is not None
                else self._enrich_antigravity(event, scope)
            )
        elif canonical == "cursor":
            facts = (
                self.enrich_normalized(normalized, scope)
                if normalized is not None
                else self._enrich_cursor(event, scope)
            )
        else:
            return event

        if facts is None and not had_caller_facts:
            return event
        out = dict(event)
        for key in caller_keys:
            if key in stripped_caller:
                out[key] = stripped_caller[key]
            else:
                out.pop(key, None)
        if facts is not None:
            existing = out.get(facts_key)
            if isinstance(existing, Mapping):
                merged = dict(existing)
                merged.update(facts)
                out[facts_key] = merged
            else:
                out[facts_key] = facts
        return out

    def _enrich_antigravity(
        self, event: Mapping[str, Any], scope: Any
    ) -> dict[str, Any] | None:
        return self._enrich_normalized_hook("antigravity", event, scope)

    def _enrich_cursor(
        self, event: Mapping[str, Any], scope: Any
    ) -> dict[str, Any] | None:
        return self._enrich_normalized_hook("cursor", event, scope)

    def _enrich_normalized_hook(
        self, host: str, event: Mapping[str, Any], scope: Any,
    ) -> dict[str, Any] | None:
        pre_norm = event.get("_normalized_event")
        if isinstance(pre_norm, NormalizedEvent):
            return self.enrich_normalized(pre_norm, scope)
        payload = event.get("payload", event)
        if not isinstance(payload, Mapping):
            return None
        normalize = get_host_adapter(host).normalize
        try:
            signature(normalize).bind(payload, deduplicate=False)
        except (TypeError, ValueError):
            normalized = normalize(payload)
        else:
            normalized = normalize(payload, deduplicate=False)
        return self.enrich_normalized(normalized, scope)

    def enrich_normalized(
        self, event: NormalizedEvent | None, scope: Any
    ) -> dict[str, Any] | None:
        """Track proof facts for normalized events without re-normalizing."""
        if event is None:
            return None
        state = self._state_for(scope)
        actor = self._scope_actor(scope)
        epoch = self._scope_epoch(scope)
        platform = self._scope_platform(scope)
        with state.lock:
            self._sync_epoch(state, epoch)
            if event.event_type == "context_reset":
                self._invalidate_all(state)
                state.context_files.clear()
                state.context_files_synced_at_stop = False
                state.had_mutating_shell_in_turn = False
                return None
            if event.event_type in {"user_prompt", "turn_end", "assistant_reply"}:
                self._advance_boundary(state, epoch)
                return None
            if event.event_type not in {"tool_pre", "tool_post", "tool_failure"}:
                return None

            evidence = get_host_adapter(event.host).extract_evidence(event)
            if evidence is None:
                return None
            state.last_tool_evidence = evidence

            tool_input = dict(event.arguments)
            arg_cwd = tool_input.get("cwd")
            cwd = (
                arg_cwd
                if isinstance(arg_cwd, str) and arg_cwd.strip()
                else event.cwd
            )
            canonical_tool = event.canonical_tool_name or ""
            graph_tool_name = (
                _NORMALIZED_GRAPH_TOOL_NAMES.get(canonical_tool, canonical_tool)
                if canonical_tool and canonical_tool != "other"
                else None
            )
            classify_tool_name = (
                graph_tool_name or event.native_tool_name or canonical_tool
            )
            call_id = event.tool_call_id or event.event_id
            attempt_id = event.event_id
            pending_call = PendingCall(
                trace_id="",
                call_id=call_id,
                original_call_id=None,
                message_index=0,
                call_index=0,
                tool_name_raw=graph_tool_name,
                arguments_raw=None,
                arguments=dict(event.arguments),
                argument_status="valid",
                source_ref={},
            )

            byte_offset = tool_input.get("byte_offset")
            has_nonzero_byte_offset = (
                isinstance(byte_offset, int)
                and not isinstance(byte_offset, bool)
                and byte_offset > 0
            )

            if event.event_type == "tool_pre":
                self._maybe_sequential_advance(state, epoch)
                facts = self._pre_call_facts(
                    state=state,
                    call=pending_call,
                    call_id=call_id,
                    attempt_id=attempt_id,
                    tool_name=classify_tool_name,
                    tool_input=tool_input,
                    cwd=cwd,
                    platform=platform,
                    host=event.host,
                    actor=actor,
                    epoch=epoch,
                    is_final_deliverable=False,
                )
                if has_nonzero_byte_offset:
                    state.pending_pre_guards.pop(call_id, None)
                if (
                    "noop_write_proof" in facts
                    and call_id not in state.pending_pre_guards
                ):
                    w_target = str(facts["noop_write_proof"].get("target") or "")
                    w_base = Path(w_target.replace("\\", "/")).name or w_target
                    state.pending_pre_guards[call_id] = {
                        "subtype": "B.1",
                        "reason_code": "noop_write_verified",
                        "paths": [w_target] if w_target else [],
                        "message": (
                            f"B.1: {w_base} on disk already has the exact "
                            "content you are about to write. Skip this "
                            "redundant no-op write."
                        ),
                        "est_saved_chars": max(
                            1200,
                            self._estimate_paths_chars([w_target])
                            if w_target
                            else 1200,
                        ),
                    }
                if canonical_tool == "shell" and call_id not in state.pending_pre_guards:
                    cmd_text = _shell_command_text(tool_input)
                    if cmd_text:
                        norm_cwd = (
                            _norm_path(cwd, cwd=cwd, platform=platform)
                            or (cwd or "")
                        )
                        cmd_key = (
                            norm_cwd,
                            _normalize_shell_command_for_retry(cmd_text),
                        )
                        streak = state.failing_cmd_streaks.get(cmd_key)
                        if (
                            streak is not None
                            and streak[0] >= 2
                            and streak[2] == epoch
                        ):
                            state.pending_pre_guards[call_id] = {
                                "subtype": "C.1",
                                "reason_code": "repeated_failing_command",
                                "message": (
                                    f"C.1: Command `{cmd_text[:80]}` already "
                                    f"failed {streak[0]} times without "
                                    "intervening edits. Inspect the error or "
                                    "change approach before retrying."
                                ),
                                "est_saved_chars": 2000,
                            }
                if graph_tool_name in {"Write", "Edit"}:
                    file_stat = _stat_file_path(_raw_read_path(tool_input), cwd=cwd)
                    if file_stat is not None:
                        facts.setdefault("file_stat", file_stat)
                facts["tool_evidence"] = asdict(evidence)
                return facts

            # tool_post / tool_failure
            is_err = (
                event.event_type == "tool_failure"
                or bool(event.tool_error)
                or event.tool_succeeded is False
            )
            had_in_flight = call_id in state.in_flight
            cmd_text = (
                _shell_command_text(tool_input)
                if canonical_tool == "shell"
                else None
            )
            norm_cwd = (
                _norm_path(cwd, cwd=cwd, platform=platform) or (cwd or "")
            )
            cmd_key = (
                (norm_cwd, _normalize_shell_command_for_retry(cmd_text))
                if cmd_text
                else None
            )

            if (
                evidence.output_observed
                and had_in_flight
                and not (
                    canonical_tool == "file_read"
                    and (evidence.output_truncated or evidence.is_async_pending)
                )
            ):
                output_obj: object = (
                    event.tool_error or event.tool_output
                    if is_err
                    else event.tool_output
                )
                if output_obj is None and not is_err:
                    output_obj = evidence.details
                post_facts = self._complete_call(
                    state=state,
                    call=pending_call,
                    call_id=call_id,
                    attempt_id=attempt_id,
                    tool_name=classify_tool_name,
                    tool_input=tool_input,
                    output=output_obj,
                    cwd=cwd,
                    platform=platform,
                    actor=actor,
                    epoch=epoch,
                    is_err=is_err,
                    source_id=f"{event.host}_post_tool_use",
                    dedupe_settled=False,
                    exit_code=evidence.exit_code,
                )
                self._update_normalized_shell_streak(
                    state,
                    canonical_tool=canonical_tool,
                    cmd_key=cmd_key,
                    is_err=is_err,
                    error_text=str(event.tool_error or ""),
                    epoch=epoch,
                )
                post_facts["tool_evidence"] = asdict(evidence)
                if evidence.succeeded is not None and not evidence.is_async_pending:
                    post_facts["call_succeeded"] = evidence.succeeded
                return post_facts

            in_flight = state.in_flight.pop(call_id, None)
            if in_flight is not None:
                kind = in_flight.kind
                target = in_flight.target
                write_targets = in_flight.write_targets
                digest = in_flight.digest
                stale = (
                    in_flight.start_write_seq < state.write_fence_seq
                    or in_flight.invalidated
                )
            else:
                kind, target, write_targets = _classify_call(
                    tool_name=classify_tool_name,
                    tool_input=tool_input,
                    cwd=cwd,
                    platform=platform,
                )
                digest = canonical_request_digest(pending_call)
                stale = False

            post_write_targets: tuple[str, ...] | None = None
            if kind == "write":
                post_write_targets = write_targets
                single_target = (
                    write_targets[0] if len(write_targets) == 1 else None
                )
                prior_known = (
                    state.known_files.get(single_target)
                    if (
                        not is_err
                        and not stale
                        and single_target is not None
                        and not _competing_write_for(
                            state, call_id, single_target
                        )
                    )
                    else None
                )
                if write_targets:
                    self._invalidate_paths(state, write_targets)
                else:
                    self._invalidate_all(state)
                if not is_err and not stale and write_targets:
                    self._record_context_write_targets(
                        state,
                        write_targets,
                        tool_name=classify_tool_name,
                        tool_input=tool_input,
                        cwd=cwd,
                    )
                if (
                    not is_err
                    and not stale
                    and single_target is not None
                    and not _competing_write_for(state, call_id, single_target)
                ):
                    self._record_normalized_write_known_file(
                        state=state,
                        call_id=call_id,
                        attempt_id=attempt_id,
                        tool_name=classify_tool_name,
                        tool_input=tool_input,
                        cwd=cwd,
                        single_target=single_target,
                        prior_known=prior_known,
                        digest=digest,
                        actor=actor,
                        epoch=epoch,
                        source_id=f"{event.host}_post_tool_use",
                    )
            elif kind == "shell":
                state.had_mutating_shell_in_turn = True
                if is_err:
                    self._invalidate_reads_only(state)
                else:
                    self._invalidate_all(state)
                self._update_normalized_shell_streak(
                    state,
                    canonical_tool=canonical_tool,
                    cmd_key=cmd_key,
                    is_err=is_err,
                    error_text=str(event.tool_error or ""),
                    epoch=epoch,
                )
            elif kind == "readonly_shell":
                self._update_normalized_shell_streak(
                    state,
                    canonical_tool=canonical_tool,
                    cmd_key=cmd_key,
                    is_err=is_err,
                    error_text=str(event.tool_error or ""),
                    epoch=epoch,
                )
                if not is_err and not stale and cmd_text and not evidence.is_async_pending:
                    specs, _all_pure = _extract_shell_file_reads(
                        cmd_text, cwd=cwd, platform=platform
                    )
                    if specs:
                        cached_entries: list[_CachedFileRead] = []
                        for spec in specs:
                            spec_full = spec.full_file
                            if (
                                not spec_full
                                and len(spec.ranges) == 1
                                and spec.ranges[0][0] == 1
                                and _file_line_count_at_most(
                                    spec.path, spec.ranges[0][1]
                                )
                            ):
                                spec_full = True
                            spec_stat_path = _resolve_fs_path(
                                spec.path, cwd=cwd
                            )
                            spec_stat = _stat_file_path(
                                spec_stat_path, cwd=cwd
                            )
                            if spec_full and spec_stat is not None and spec_stat_path:
                                self._touch_context_file(
                                    state, spec.path, spec_stat_path, spec_stat
                                )
                            cached_entries.append(
                                _CachedFileRead(
                                    path=spec.path,
                                    ranges=(() if spec_full else spec.ranges),
                                    full_file=spec_full,
                                    write_seq=state.write_fence_seq,
                                    completed_batch_id=state.batch_seq,
                                    epoch=epoch,
                                    visible=False,
                                    source_call_id=call_id,
                                    file_stat=spec_stat,
                                    stat_path=spec_stat_path,
                                )
                            )
                        state.pending_file_reads[call_id] = cached_entries
                elif (
                    is_err
                    and not stale
                    and digest is not None
                    and target is not None
                    and _is_deterministic_failure(
                        event.tool_error or event.tool_output
                    )
                ):
                    ref, public_anchor, public_anchor_text = _build_public_anchor(
                        tool_name=classify_tool_name,
                        operation="shell",
                        target=target,
                        ranges=(),
                        full_file=True,
                    )
                    state.completed_reads[call_id] = _CompletedRead(
                        call_id=call_id,
                        attempt_id=attempt_id,
                        tool_name=classify_tool_name,
                        operation="shell",
                        selector="read_only_command",
                        target=target,
                        digest=digest,
                        actor=actor,
                        epoch=epoch,
                        ranges=(),
                        complete=True,
                        truncated=False,
                        full_file=True,
                        status="deterministic_failure",
                        source_id=f"{event.host}_post_tool_use",
                        ref=ref,
                        public_anchor=public_anchor,
                        public_anchor_text=public_anchor_text,
                        completeness_kind="full_file",
                        write_seq=state.write_fence_seq,
                        completed_batch_id=state.batch_seq,
                        completed_turn_seq=state.turn_seq,
                        visible=False,
                        visibility_source="unknown",
                        arguments_json=_canonical_arguments_json(tool_input),
                    )
            elif kind == "read" and not is_err and not stale and target is not None:
                if not has_nonzero_byte_offset:
                    requested, full_file, _open_off = _read_request_spec(
                        tool_input
                    )
                    if full_file or requested is not None:
                        fs_path = (
                            _resolve_tool_input_fs_path(tool_input, cwd)
                            if full_file
                            else None
                        )
                        snap = (
                            _read_disk_file_snapshot(fs_path)
                            if fs_path is not None
                            else None
                        )
                        cache_ranges: tuple[tuple[int, int], ...] = (
                            () if full_file else (requested or ())
                        )
                        cache_full = full_file
                        skip_cache = False
                        populate_known = full_file
                        if (
                            full_file
                            and event.host == "antigravity"
                            and snap is not None
                        ):
                            disk_text, _sha, size, _mtime = snap
                            if size > _ANTIGRAVITY_READ_MAX_BYTES:
                                # Antigravity truncates at 46,080 bytes; do not
                                # assume full-file visibility or block slices.
                                skip_cache = True
                                populate_known = False
                            elif (
                                len(disk_text.splitlines())
                                > _ANTIGRAVITY_READ_MAX_LINES
                            ):
                                # Antigravity truncates at 800 lines; allow
                                # paginated continuation reads (801+) safely.
                                cache_full = False
                                cache_ranges = ((1, _ANTIGRAVITY_READ_MAX_LINES),)
                                populate_known = False
                        if not skip_cache:
                            read_stat_path = _resolve_fs_path(
                                _raw_read_path(tool_input) or target, cwd=cwd
                            )
                            read_file_stat = _stat_file_path(
                                read_stat_path, cwd=cwd
                            )
                            if (
                                cache_full
                                and read_file_stat is not None
                                and read_stat_path
                            ):
                                self._touch_context_file(
                                    state, target, read_stat_path, read_file_stat
                                )
                            state.pending_file_reads[call_id] = [
                                _CachedFileRead(
                                    path=target,
                                    ranges=cache_ranges,
                                    full_file=cache_full,
                                    write_seq=state.write_fence_seq,
                                    completed_batch_id=state.batch_seq,
                                    epoch=epoch,
                                    visible=False,
                                    source_call_id=call_id,
                                    file_stat=read_file_stat,
                                    stat_path=read_stat_path,
                                )
                            ]
                        if populate_known and snap is not None and fs_path is not None:
                            disk_text, sha256_hex, size, mtime_ns = snap
                            ref, public_anchor, public_anchor_text = (
                                _build_public_anchor(
                                    tool_name=classify_tool_name,
                                    operation="file_read",
                                    target=target,
                                    ranges=(),
                                    full_file=True,
                                )
                            )
                            state.known_files[target] = _KnownFileState(
                                target=target,
                                fs_path=str(fs_path),
                                disk_text=disk_text,
                                observed_content=disk_text,
                                sha256=sha256_hex,
                                size=size,
                                mtime_ns=mtime_ns,
                                producer_call_id=call_id,
                                source_operation="file_read",
                                complete=False,
                                ref=ref,
                                public_anchor=public_anchor,
                                public_anchor_text=public_anchor_text,
                                actor=actor,
                                epoch=epoch,
                                write_seq=state.write_fence_seq,
                                completed_batch_id=state.batch_seq,
                                completed_turn_seq=state.turn_seq,
                                visible=False,
                                visibility_source="unknown",
                            )

            state.had_post_since_last_batch_advance = True
            facts: dict[str, Any] = {"tool_evidence": asdict(evidence)}
            if evidence.succeeded is not None and not evidence.is_async_pending:
                facts["call_succeeded"] = evidence.succeeded
            if post_write_targets is not None:
                facts["mutated_paths"] = (
                    list(post_write_targets) if post_write_targets else None
                )
            return facts

    @staticmethod
    def _update_normalized_shell_streak(
        state: _ScopeFactsState,
        *,
        canonical_tool: str,
        cmd_key: tuple[str, str] | None,
        is_err: bool,
        error_text: str,
        epoch: int,
    ) -> None:
        if canonical_tool != "shell" or cmd_key is None:
            return
        if is_err:
            if error_text and _TRANSIENT_FAILURE_RE.search(error_text):
                return
            prev = state.failing_cmd_streaks.get(cmd_key)
            count = (
                prev[0] + 1
                if (prev is not None and prev[2] == epoch)
                else 1
            )
            state.failing_cmd_streaks[cmd_key] = (
                count,
                state.write_fence_seq,
                epoch,
                error_text[:200],
            )
        else:
            state.failing_cmd_streaks.pop(cmd_key, None)

    @staticmethod
    def _record_normalized_write_known_file(
        *,
        state: _ScopeFactsState,
        call_id: str,
        attempt_id: str,
        tool_name: str,
        tool_input: Mapping[str, Any],
        cwd: str | None,
        single_target: str,
        prior_known: _KnownFileState | None,
        digest: str | None,
        actor: str,
        epoch: int,
        source_id: str,
    ) -> None:
        low_write_name = (tool_name or "").strip().casefold()
        fs_path = _resolve_tool_input_fs_path(tool_input, cwd)
        snap = (
            _read_disk_file_snapshot(fs_path) if fs_path is not None else None
        )
        if snap is None or fs_path is None:
            return
        disk_text, sha256_hex, size, mtime_ns = snap
        observed: str | None = None
        if low_write_name in _FULL_WRITE_TOOL_NAMES:
            if tool_input.get("append") is True or tool_input.get("Append") is True:
                return
            written = _extract_write_content(tool_input)
            if written is not None:
                observed = _match_written_content_to_disk(written, disk_text)
        elif (
            _is_exact_edit_tool(low_write_name)
            and prior_known is not None
            and prior_known.actor == actor
            and prior_known.epoch == epoch
        ):
            pairs = _extract_edit_pairs(tool_name, tool_input)
            if pairs:
                applied, _ = _apply_exact_edits(
                    prior_known.observed_content, pairs
                )
                if (
                    applied is None
                    and prior_known.disk_text != prior_known.observed_content
                ):
                    applied, _ = _apply_exact_edits(
                        prior_known.disk_text, pairs
                    )
                if applied is not None:
                    observed = _match_written_content_to_disk(
                        applied, disk_text
                    )
        if observed is None:
            return
        ref, public_anchor, public_anchor_text = _build_public_anchor(
            tool_name=tool_name,
            operation="file_edit",
            target=single_target,
            ranges=(),
            full_file=True,
        )
        state.known_files[single_target] = _KnownFileState(
            target=single_target,
            fs_path=str(fs_path),
            disk_text=disk_text,
            observed_content=observed,
            sha256=sha256_hex,
            size=size,
            mtime_ns=mtime_ns,
            producer_call_id=call_id,
            source_operation="file_edit",
            complete=False,
            ref=ref,
            public_anchor=public_anchor,
            public_anchor_text=public_anchor_text,
            actor=actor,
            epoch=epoch,
            write_seq=state.write_fence_seq,
            completed_batch_id=state.batch_seq,
            completed_turn_seq=state.turn_seq,
            visible=False,
            visibility_source="unknown",
        )
        if low_write_name in _FULL_WRITE_TOOL_NAMES and digest is not None:
            state.completed_reads[call_id] = _CompletedRead(
                call_id=call_id,
                attempt_id=attempt_id,
                tool_name=tool_name,
                operation="file_edit",
                selector="file_write",
                target=single_target,
                digest=digest,
                actor=actor,
                epoch=epoch,
                ranges=(),
                complete=True,
                truncated=False,
                full_file=True,
                status="success",
                source_id=source_id,
                ref=ref,
                public_anchor=public_anchor,
                public_anchor_text=public_anchor_text,
                completeness_kind="full_file",
                write_seq=state.write_fence_seq,
                completed_batch_id=state.batch_seq,
                completed_turn_seq=state.turn_seq,
                visible=False,
                visibility_source="unknown",
                arguments_json=_canonical_arguments_json(tool_input),
                file_stat=_stat_file_path(str(fs_path), cwd=None),
                stat_path=str(fs_path),
            )

    # -- scope state -------------------------------------------------------

    @staticmethod
    def _state_for(scope: Any) -> _ScopeFactsState:
        facts = getattr(scope, "facts", None) if scope is not None else None
        if isinstance(facts, dict):
            state = facts.get(_STATE_KEY)
            if not isinstance(state, _ScopeFactsState):
                state = _ScopeFactsState()
                facts[_STATE_KEY] = state
            return state
        return _ScopeFactsState()

    @staticmethod
    def _scope_session(scope: Any) -> Any:
        return getattr(scope, "session", None)

    def _scope_actor(self, scope: Any) -> str:
        key = getattr(scope, "scope_key", None)
        if isinstance(key, (tuple, list)) and len(key) > 3:
            actor = key[3]
            if isinstance(actor, str) and actor:
                return actor
        return "main"

    def _scope_epoch(self, scope: Any) -> int:
        session = self._scope_session(scope)
        governor = getattr(session, "governor", None)
        epoch = getattr(governor, "proof_epoch", 0)
        if isinstance(epoch, bool) or not isinstance(epoch, int):
            return 0
        return epoch

    def _scope_platform(self, scope: Any) -> str:
        session = self._scope_session(scope)
        binding = getattr(session, "binding", None)
        platform = getattr(binding, "path_platform", None)
        if not platform:
            platform = getattr(session, "path_platform", None)
        if platform in ("windows", "posix"):
            return platform
        return "windows" if os.name == "nt" else "posix"

    @staticmethod
    def _sync_epoch(state: _ScopeFactsState, epoch: int) -> None:
        if state.last_epoch is None:
            state.last_epoch = epoch
            return
        if state.last_epoch != epoch:
            state.write_fence_seq += 1
            state.completed_reads.clear()
            state.file_reads.clear()
            state.pending_file_reads.clear()
            state.pending_pre_guards.clear()
            state.known_files.clear()
            state.failing_cmd_streaks.clear()
            state.context_files.clear()
            state.context_files_synced_at_stop = False
            state.had_mutating_shell_in_turn = False
            state.last_epoch = epoch

    @classmethod
    def _sweep_stale_in_flight(
        cls,
        state: _ScopeFactsState,
        *,
        turn_boundary: bool = False,
        now: float | None = None,
        ttl_s: float = _IN_FLIGHT_TTL_SECONDS,
    ) -> None:
        if not state.in_flight:
            return
        current_time = time.monotonic() if now is None else now
        stale_ids = [
            call_id
            for call_id, call in state.in_flight.items()
            if (turn_boundary and call.turn_seq < state.turn_seq)
            or (current_time - call.started_at > ttl_s)
        ]
        if not stale_ids:
            return
        for call_id in stale_ids:
            call = state.in_flight.pop(call_id, None)
            if call is None:
                continue
            if call.kind == "shell":
                cls._invalidate_all(state)
            elif call.kind == "write":
                if call.write_targets:
                    cls._invalidate_paths(state, call.write_targets)
                else:
                    cls._invalidate_all(state)

    @classmethod
    def _advance_boundary(
        cls, state: _ScopeFactsState, epoch: int
    ) -> None:
        state.turn_seq += 1
        cls._sweep_stale_in_flight(state, turn_boundary=True)
        state.batch_seq += 1
        state.had_post_since_last_batch_advance = False
        _promote_eligible_reads(state, epoch)

    @classmethod
    def _maybe_sequential_advance(
        cls, state: _ScopeFactsState, epoch: int
    ) -> None:
        cls._sweep_stale_in_flight(state, turn_boundary=False)
        if not state.in_flight and state.had_post_since_last_batch_advance:
            state.batch_seq += 1
            state.had_post_since_last_batch_advance = False
            _promote_eligible_reads(state, epoch)

    @staticmethod
    def _promote_eligible_reads(
        state: _ScopeFactsState, epoch: int
    ) -> None:
        _promote_eligible_reads(state, epoch)

    @staticmethod
    def _invalidate_reads_only(state: _ScopeFactsState) -> None:
        state.write_fence_seq += 1
        state.completed_reads.clear()
        state.file_reads.clear()
        state.pending_file_reads.clear()
        state.known_files.clear()
        state.pending_pre_guards.clear()
        for call in state.in_flight.values():
            call.invalidated = True

    @staticmethod
    def _invalidate_all(state: _ScopeFactsState) -> None:
        state.write_fence_seq += 1
        state.completed_reads.clear()
        state.file_reads.clear()
        state.pending_file_reads.clear()
        state.known_files.clear()
        state.pending_pre_guards.clear()
        state.failing_cmd_streaks.clear()
        for call in state.in_flight.values():
            call.invalidated = True

    @classmethod
    def _invalidate_paths(
        cls, state: _ScopeFactsState, write_targets: Sequence[str]
    ) -> None:
        targets = tuple(t for t in write_targets if isinstance(t, str) and t)
        if not targets:
            cls._invalidate_all(state)
            return
        state.failing_cmd_streaks.clear()
        stale_reads = [
            call_id
            for call_id, rec in state.completed_reads.items()
            if any(_paths_intersect(rec.target, wt) for wt in targets)
        ]
        for call_id in stale_reads:
            state.completed_reads.pop(call_id, None)
        stale_files = [
            path
            for path in state.file_reads
            if any(_paths_intersect(path, wt) for wt in targets)
        ]
        for path in stale_files:
            state.file_reads.pop(path, None)
        for call_id, entries in list(state.pending_file_reads.items()):
            kept = [
                entry
                for entry in entries
                if not any(_paths_intersect(entry.path, wt) for wt in targets)
            ]
            if kept:
                state.pending_file_reads[call_id] = kept
            else:
                state.pending_file_reads.pop(call_id, None)
        stale_known = [
            k_target
            for k_target in state.known_files
            if any(_paths_intersect(k_target, wt) for wt in targets)
        ]
        for k_target in stale_known:
            state.known_files.pop(k_target, None)
        for call in state.in_flight.values():
            if call.target is None or any(
                _paths_intersect(call.target, wt) for wt in targets
            ):
                call.invalidated = True

    def consume_pre_guard(
        self, scope: Any, call_id: str | None
    ) -> dict[str, Any] | None:
        """Pop and return any pending pre-tool guard verdict for *call_id*."""
        if not call_id:
            return None
        state = self._state_for(scope)
        with state.lock:
            return state.pending_pre_guards.pop(call_id, None)

    def discard_in_flight(
        self, scope: Any, call_id: str | None
    ) -> None:
        """Remove a denied in-flight call so sequential promotion stays clean."""
        if not call_id:
            return
        state = self._state_for(scope)
        with state.lock:
            state.in_flight.pop(call_id, None)
            state.pending_pre_guards.pop(call_id, None)

    @staticmethod
    def _touch_context_file(
        state: _ScopeFactsState,
        norm_path: str,
        stat_path: str,
        file_stat: tuple[int, int, int],
    ) -> None:
        """Record *norm_path* as most-recently accessed in ``state.context_files``."""
        state.context_files.pop(norm_path, None)
        state.context_files[norm_path] = (stat_path, file_stat)

    @classmethod
    def _record_context_write_targets(
        cls,
        state: _ScopeFactsState,
        write_targets: Sequence[str],
        *,
        tool_name: str | None,
        tool_input: Mapping[str, Any],
        cwd: str | None,
    ) -> None:
        """Refresh context-file stats for full writes or previously read files."""
        low_name = (tool_name or "").strip().casefold()
        is_full_write = (
            low_name in _FULL_WRITE_TOOL_NAMES
            and tool_input.get("append") is not True
            and tool_input.get("Append") is not True
        )
        for wt in write_targets:
            if not wt:
                continue
            existing = state.context_files.get(wt)
            if existing is None and not is_full_write:
                continue
            stat_path = existing[0] if existing is not None else _resolve_fs_path(wt, cwd=cwd)
            if not stat_path:
                continue
            cur_stat = _stat_file_path(stat_path, cwd=cwd)
            if cur_stat is not None:
                cls._touch_context_file(state, wt, stat_path, cur_stat)
            else:
                state.context_files.pop(wt, None)

    @staticmethod
    def _format_context_display_path(stat_path: str, cwd: str | None) -> str:
        """Format *stat_path* concisely relative to *cwd* when inside workspace."""
        if cwd:
            try:
                real_cwd = os.path.realpath(cwd)
                real_path = os.path.realpath(stat_path)
                rel = os.path.relpath(real_path, real_cwd).replace("\\", "/")
                if rel and not rel.startswith("../") and rel != "..":
                    return rel
            except (OSError, ValueError):
                pass
        return Path(stat_path.replace("\\", "/")).name or stat_path

    def refresh_context_files_on_stop(
        self, scope: Any, *, cwd: str | None = None
    ) -> None:
        """Snapshot post-turn file stats so inter-turn external edits are detected."""
        state = self._state_for(scope)
        with state.lock:
            if not state.context_files:
                state.context_files_synced_at_stop = False
                state.had_mutating_shell_in_turn = False
                return
            for norm_path, (stat_path, saved_stat) in list(
                state.context_files.items()
            ):
                cur_stat = _stat_file_path(stat_path, cwd=cwd)
                if cur_stat is None:
                    state.context_files.pop(norm_path, None)
                elif cur_stat != saved_stat:
                    if state.had_mutating_shell_in_turn:
                        # A mutating shell command may have changed this file
                        # without the agent seeing the new bytes; evict safely.
                        state.context_files.pop(norm_path, None)
                    else:
                        # Changes during a non-shell-mutating turn came from the
                        # agent's own edit/apply_patch calls.
                        state.context_files[norm_path] = (stat_path, cur_stat)
            state.context_files_synced_at_stop = bool(state.context_files)
            state.had_mutating_shell_in_turn = False

    def summarize_context_files(
        self,
        scope: Any,
        *,
        cwd: str | None = None,
        max_files: int = 8,
    ) -> tuple[list[str], list[str]]:
        """Return ``(unmodified_paths, externally_changed_paths)`` via os.stat."""
        state = self._state_for(scope)
        unmodified: list[str] = []
        changed: list[str] = []
        with state.lock:
            synced_at_stop = state.context_files_synced_at_stop
            state.context_files_synced_at_stop = False
            state.had_mutating_shell_in_turn = False
            if not state.context_files:
                return unmodified, changed
            for norm_path, (stat_path, saved_stat) in list(
                state.context_files.items()
            ):
                cur_stat = _stat_file_path(stat_path, cwd=cwd)
                display = self._format_context_display_path(stat_path, cwd)
                if cur_stat is None:
                    state.context_files.pop(norm_path, None)
                elif cur_stat != saved_stat:
                    state.context_files.pop(norm_path, None)
                    if synced_at_stop:
                        changed.append(display)
                else:
                    unmodified.append(display)
        unmodified = sorted(
            list(dict.fromkeys(reversed(unmodified)))[:max_files]
        )
        changed = sorted(list(dict.fromkeys(reversed(changed)))[:max_files])
        return unmodified, changed

    # -- host dispatch -----------------------------------------------------

    def _enrich_claude(
        self, event: Mapping[str, Any], scope: Any
    ) -> Mapping[str, Any] | None:
        payload = event.get("payload")
        if not isinstance(payload, Mapping):
            payload = event
        try:
            ev = _claude_adapter.parse_claude_hook_payload(payload)
        except Exception:  # noqa: BLE001 - fail open
            return None
        state = self._state_for(scope)
        actor = self._scope_actor(scope)
        epoch = self._scope_epoch(scope)
        platform = self._scope_platform(scope)
        with state.lock:
            self._sync_epoch(state, epoch)
            name = ev.hook_event_name
            if name == "PostCompact":
                self._invalidate_all(state)
                state.context_files.clear()
                state.context_files_synced_at_stop = False
                state.had_mutating_shell_in_turn = False
                return None
            if name in _CLAUDE_BOUNDARY_EVENTS:
                self._advance_boundary(state, epoch)
                return None
            if name == "PreToolUse":
                self._maybe_sequential_advance(state, epoch)
                if not ev.call_id:
                    return None
                call = self._pending_call(
                    _claude_adapter, ev
                )
                return self._pre_call_facts(
                    state=state,
                    call=call,
                    call_id=ev.call_id,
                    attempt_id=ev.call_id,
                    tool_name=ev.tool_name,
                    tool_input=ev.tool_input,
                    cwd=ev.cwd,
                    platform=platform,
                    host="claude",
                    actor=actor,
                    epoch=epoch,
                    is_final_deliverable=False,
                )
            if name in {"PostToolUse", "PostToolUseFailure"}:
                if not ev.call_id:
                    return None
                result_status = _claude_adapter._result_status(ev)
                call = self._pending_call(_claude_adapter, ev)
                if result_status == "unknown":
                    self._settle_unknown(
                        state,
                        call=call,
                        call_id=ev.call_id,
                        tool_name=ev.tool_name,
                        tool_input=ev.tool_input,
                        cwd=ev.cwd,
                        platform=platform,
                        dedupe_settled=False,
                    )
                    facts: dict[str, Any] = {
                        "call_succeeded": None,
                        "attempt": ev.call_id,
                        "tool_name": ev.tool_name,
                        "tool_input": dict(ev.tool_input),
                    }
                    if ev.cwd:
                        facts["cwd"] = ev.cwd
                    return facts
                is_err = result_status in {"error", "interrupted"}
                output: object = ev.tool_response
                if is_err and ev.error:
                    output = {"output": output, "error": ev.error}
                exit_code = _extract_exit_code(
                    payload, ev.tool_response, is_err=is_err
                )
                return self._complete_call(
                    state=state,
                    call=call,
                    call_id=ev.call_id,
                    attempt_id=ev.call_id,
                    tool_name=ev.tool_name,
                    tool_input=ev.tool_input,
                    output=output,
                    cwd=ev.cwd,
                    platform=platform,
                    actor=actor,
                    epoch=epoch,
                    is_err=is_err,
                    source_id="claude_post_tool_use",
                    dedupe_settled=False,
                    exit_code=exit_code,
                )
        return None

    def _enrich_codex(
        self, event: Mapping[str, Any], scope: Any
    ) -> Mapping[str, Any] | None:
        payload = (
            event.get("payload")
            if isinstance(event.get("payload"), Mapping)
            else event
        )
        try:
            ev = _codex_adapter.parse_codex_hook_payload(payload)
        except Exception:  # noqa: BLE001 - fail open
            return None
        state = self._state_for(scope)
        actor = self._scope_actor(scope)
        epoch = self._scope_epoch(scope)
        platform = self._scope_platform(scope)
        raw_tool_input = ev.tool_input
        tool_input = _codex_adapter._arguments_mapping(ev.tool_input) or {}
        with state.lock:
            self._sync_epoch(state, epoch)
            name = ev.hook_event_name
            if name == "PostCompact":
                self._invalidate_all(state)
                state.context_files.clear()
                state.context_files_synced_at_stop = False
                state.had_mutating_shell_in_turn = False
                return None
            if name in _CODEX_BOUNDARY_EVENTS:
                self._advance_boundary(state, epoch)
                return None
            if name == "PreToolUse":
                if not ev.call_id:
                    return None
                self._maybe_sequential_advance(state, epoch)
                call = self._pending_call(_codex_adapter, ev)
                return self._pre_call_facts(
                    state=state,
                    call=call,
                    call_id=ev.call_id,
                    attempt_id=ev.call_id,
                    tool_name=ev.tool_name,
                    tool_input=tool_input,
                    cwd=ev.cwd,
                    platform=platform,
                    host="codex",
                    actor=actor,
                    epoch=epoch,
                    is_final_deliverable=False,
                    raw_tool_input=raw_tool_input,
                )
            if name == "PostToolUse":
                if not ev.call_id:
                    return None
                call = self._pending_call(_codex_adapter, ev)
                status_name, result_status = (
                    _codex_adapter._classify_post_result(ev)
                )
                output: object = ev.tool_response
                if result_status == "truncated":
                    output = {"output": output, "truncated": True}
                if result_status == "unknown":
                    self._settle_unknown(
                        state,
                        call=call,
                        call_id=ev.call_id,
                        tool_name=ev.tool_name,
                        tool_input=tool_input,
                        cwd=ev.cwd,
                        platform=platform,
                        dedupe_settled=False,
                        raw_tool_input=raw_tool_input,
                    )
                    facts: dict[str, Any] = {
                        "call_succeeded": None,
                        "attempt": ev.call_id,
                        "tool_name": ev.tool_name,
                        "tool_input": dict(tool_input),
                    }
                    if ev.cwd:
                        facts["cwd"] = ev.cwd
                    return facts
                exit_code = _extract_exit_code(
                    payload, ev.tool_response, is_err=(status_name != "success")
                )
                return self._complete_call(
                    state=state,
                    call=call,
                    call_id=ev.call_id,
                    attempt_id=ev.call_id,
                    tool_name=ev.tool_name,
                    tool_input=tool_input,
                    output=output,
                    cwd=ev.cwd,
                    platform=platform,
                    actor=actor,
                    epoch=epoch,
                    is_err=status_name != "success",
                    source_id=f"codex-source:{ev.call_id}",
                    dedupe_settled=False,
                    raw_tool_input=raw_tool_input,
                    exit_code=exit_code,
                )
        return None

    def _enrich_dsh(
        self, event: Mapping[str, Any], scope: Any
    ) -> Mapping[str, Any] | None:
        try:
            ev = _dsh_adapter.parse_dsh_event(event)
        except Exception:  # noqa: BLE001 - fail open
            return None
        state = self._state_for(scope)
        actor = self._scope_actor(scope)
        epoch = self._scope_epoch(scope)
        platform = self._scope_platform(scope)
        with state.lock:
            self._sync_epoch(state, epoch)
            name = ev.event_name
            if name in _DSH_BOUNDARY_EVENTS or name == "session/prompt":
                self._advance_boundary(state, epoch)
                return None
            if name == "tools/pre-execute" and ev.call_id:
                state.dsh_pre_params[ev.call_id] = (
                    ev.tool_name,
                    dict(ev.tool_input),
                    ev.cwd,
                )
                self._maybe_sequential_advance(state, epoch)
                call = self._pending_call(_dsh_adapter, ev)
                return self._pre_call_facts(
                    state=state,
                    call=call,
                    call_id=ev.call_id,
                    attempt_id=ev.attempt_id or ev.call_id,
                    tool_name=ev.tool_name,
                    tool_input=ev.tool_input,
                    cwd=ev.cwd,
                    platform=platform,
                    host="dsh",
                    actor=actor,
                    epoch=epoch,
                    is_final_deliverable=ev.is_final_deliverable is True,
                )
            if (
                name in {"tools/post-execute", "tools/result"}
                and ev.call_id
            ):
                filled = self._fill_dsh_pre(state, ev)
                call = self._pending_call(_dsh_adapter, filled)
                should_complete = (
                    name == "tools/post-execute"
                    and not ev.is_error
                    and ev.tool_output is not None
                ) or (
                    name == "tools/result"
                    and ev.transient is not True
                )
                if should_complete:
                    return self._complete_call(
                        state=state,
                        call=call,
                        call_id=ev.call_id,
                        attempt_id=ev.attempt_id or ev.call_id,
                        tool_name=filled.tool_name,
                        tool_input=filled.tool_input,
                        output=filled.tool_output,
                        cwd=filled.cwd,
                        platform=platform,
                        actor=actor,
                        epoch=epoch,
                        is_err=ev.is_error,
                        source_id=(
                            "dsh_tools_post_execute"
                            if name == "tools/post-execute"
                            else "dsh_tools_result"
                        ),
                        dedupe_settled=True,
                    )
                state.in_flight.pop(ev.call_id, None)
                state.had_post_since_last_batch_advance = True
                return self._post_facts(
                    attempt_id=ev.attempt_id or ev.call_id,
                    tool_name=filled.tool_name,
                    tool_input=filled.tool_input,
                    cwd=filled.cwd,
                    is_err=ev.is_error,
                    rec=None,
                )
        return None

    @staticmethod
    def _pending_call(adapter: Any, ev: Any) -> Any:
        try:
            call, _event = adapter.to_pending_call_and_event(ev, seq=0)
            return call
        except Exception:  # noqa: BLE001 - fail open
            return None

    @staticmethod
    def _fill_dsh_pre(state: _ScopeFactsState, ev: Any) -> Any:
        call_id = ev.call_id
        pre = state.dsh_pre_params.get(call_id) if call_id else None
        if pre is None:
            return ev
        pre_name, pre_input, pre_cwd = pre
        if ev.tool_name and pre_name and ev.tool_name != pre_name:
            return ev
        if ev.tool_input and pre_input and ev.tool_input != pre_input:
            return ev
        return replace(
            ev,
            tool_name=ev.tool_name or pre_name,
            tool_input=(
                dict(ev.tool_input) if ev.tool_input else dict(pre_input)
            ),
            cwd=ev.cwd if ev.cwd is not None else pre_cwd,
        )

    # -- fact builders -----------------------------------------------------

    @staticmethod
    def _pre_facts(
        *,
        cwd: str | None,
        prod: _CompletedRead | None,
        required: Sequence[tuple[int, int]],
        is_final_deliverable: bool,
    ) -> dict[str, Any]:
        facts: dict[str, Any] = {
            "is_final_deliverable": is_final_deliverable
        }
        if cwd:
            facts["cwd"] = cwd
        if prod is not None:
            is_det_failure = prod.status == "deterministic_failure"
            facts.update(
                {
                    "target": prod.target,
                    "selector": prod.selector,
                    "operation": prod.operation,
                    "producer": prod.attempt_id,
                    "required": [list(r) for r in required],
                    "source_id": prod.source_id,
                    "visibility_source": prod.visibility_source,
                    "completeness_kind": prod.completeness_kind,
                    "requested_range_complete": (
                        prod.completeness_kind == "requested_range_complete"
                    ),
                    "host_truncated": (
                        prod.completeness_kind == "host_truncated"
                    ),
                    "full_file": prod.full_file,
                    "public_anchor": prod.public_anchor,
                    "public_anchor_text": prod.public_anchor_text,
                    "flags": _proof_flags(
                        visible=True,
                        deterministic_failure=is_det_failure,
                        authorized=(
                            False if is_final_deliverable else True
                        ),
                        recoverable=True,
                        effects_safe=True,
                        unchanged=True,
                        no_new_diagnostics=True,
                        explicit_repeat=False,
                        fresh_required=False,
                        uncertain_commit=False,
                        requires_new_effect=bool(is_final_deliverable),
                        direct_feedback=is_det_failure,
                        transient_fault=False,
                        diagnostics_equivalent=is_det_failure,
                        transport=True,
                    ),
                }
            )
        return facts

    @staticmethod
    def _post_facts(
        *,
        attempt_id: str,
        tool_name: str,
        tool_input: Mapping[str, Any],
        cwd: str | None,
        is_err: bool,
        rec: _CompletedRead | None,
        write_targets: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        facts: dict[str, Any] = {
            "call_succeeded": not is_err,
            "attempt": attempt_id,
            "tool_name": tool_name,
            "tool_input": dict(tool_input),
        }
        if cwd:
            facts["cwd"] = cwd
        if rec is not None:
            rec_facts: dict[str, Any] = {
                "target": rec.target,
                "selector": rec.selector,
                "operation": rec.operation,
                "digest": rec.digest,
                "status": rec.status,
                "actor": rec.actor,
                "epoch": rec.epoch,
                "expires_at": time.time() + 3600.0,
                "ranges": [list(r) for r in rec.ranges],
                "complete": rec.complete,
                "truncated": rec.truncated,
                "completeness_kind": rec.completeness_kind,
                "requested_range_complete": (
                    rec.completeness_kind == "requested_range_complete"
                ),
                "host_truncated": (
                    rec.completeness_kind == "host_truncated"
                ),
                "full_file": rec.full_file,
                "full_target": rec.full_file,
                "public_anchor": rec.public_anchor,
                "public_anchor_text": rec.public_anchor_text,
                "inputs": [],
                "input_coverage": bool(rec.complete and not rec.truncated),
                "source_id": rec.source_id,
                "mutated_paths": (
                    (list(write_targets) if write_targets else None)
                    if write_targets is not None
                    else []
                ),
            }
            if rec.ref is not None:
                rec_facts["ref"] = rec.ref
            facts.update(rec_facts)
        elif write_targets is not None:
            facts["mutated_paths"] = (
                list(write_targets) if write_targets else None
            )
        return facts

    # -- call lifecycle ----------------------------------------------------

    def _pre_call_facts(
        self,
        *,
        state: _ScopeFactsState,
        call: Any,
        call_id: str,
        attempt_id: str,
        tool_name: str,
        tool_input: Mapping[str, Any],
        cwd: str | None,
        platform: str,
        host: str,
        actor: str,
        epoch: int,
        is_final_deliverable: bool,
        raw_tool_input: object = None,
    ) -> dict[str, Any]:
        self._sweep_stale_in_flight(state, turn_boundary=False)
        kind, target, write_targets = _classify_call(
            tool_name=tool_name,
            tool_input=tool_input,
            cwd=cwd,
            platform=platform,
            raw_tool_input=raw_tool_input,
        )
        digest = canonical_request_digest(call) if call is not None else None
        requested, full_file = _read_request_span(tool_input)
        competing_target = (
            target
            if target is not None
            else (write_targets[0] if len(write_targets) == 1 else None)
        )
        competing_write = _competing_write_for(
            state, call_id, competing_target
        )
        state.in_flight[call_id] = _InFlightCall(
            call_id=call_id,
            attempt_id=attempt_id,
            tool_name=tool_name,
            tool_input=dict(tool_input),
            cwd=cwd,
            kind=kind,
            target=target,
            write_targets=write_targets,
            digest=digest,
            start_write_seq=state.write_fence_seq,
            batch_id=state.batch_seq,
            turn_seq=state.turn_seq,
        )
        prod: _CompletedRead | None = None
        write_facts: dict[str, Any] = {}
        if (
            digest is not None
            and target is not None
            and not competing_write
            and kind in {"read", "search", "readonly_shell"}
        ):
            if kind == "read":
                if requested is not None:
                    prod = _find_visible_producer(
                        state,
                        target=target,
                        digest=digest,
                        actor=actor,
                        epoch=epoch,
                        required=requested,
                        full_file=full_file,
                        operation="file_read",
                        cwd=cwd,
                    )
            elif kind == "search":
                prod = _find_visible_producer(
                    state,
                    target=target,
                    digest=digest,
                    actor=actor,
                    epoch=epoch,
                    required=(),
                    full_file=True,
                    operation="search",
                    arguments=_canonical_arguments_json(tool_input),
                    cwd=cwd,
                )
            else:
                prod = _find_visible_producer(
                    state,
                    target=target,
                    digest=digest,
                    actor=actor,
                    epoch=epoch,
                    required=(),
                    full_file=True,
                    operation="shell",
                    arguments=_canonical_arguments_json(tool_input),
                    cwd=cwd,
                )
        elif (
            kind == "write"
            and not competing_write
            and not is_final_deliverable
            and len(write_targets) == 1
        ):
            w_target = write_targets[0]
            write_facts = _verified_write_facts(
                state,
                target=w_target,
                tool_name=tool_name,
                tool_input=tool_input,
                cwd=cwd,
                host=host,
                actor=actor,
                epoch=epoch,
                digest=digest,
            )
            if "noop_write_proof" in write_facts and digest is not None:
                prod = _find_visible_producer(
                    state,
                    target=w_target,
                    digest=digest,
                    actor=actor,
                    epoch=epoch,
                    required=(),
                    full_file=True,
                    operation="file_edit",
                    cwd=cwd,
                )
        required = (
            ()
            if kind in {"search", "readonly_shell", "write"}
            else (requested or ())
        )
        self._evaluate_pre_guards(
            state=state,
            call_id=call_id,
            kind=kind,
            target=target,
            tool_input=tool_input,
            cwd=cwd,
            platform=platform,
            epoch=epoch,
            requested=requested,
            full_file=full_file,
            competing_write=competing_write,
            is_final_deliverable=is_final_deliverable,
        )
        facts = self._pre_facts(
            cwd=cwd,
            prod=prod,
            required=required,
            is_final_deliverable=is_final_deliverable,
        )
        facts.update(write_facts)
        return facts

    @staticmethod
    def _estimate_paths_chars(paths: Sequence[str]) -> int:
        total = 0
        for path in paths:
            try:
                if os.path.isfile(path):
                    total += min(os.path.getsize(path), 64_000)
            except OSError:
                continue
        return total

    @classmethod
    def _evaluate_pre_guards(
        cls,
        *,
        state: _ScopeFactsState,
        call_id: str,
        kind: str,
        target: str | None,
        tool_input: Mapping[str, Any],
        cwd: str | None,
        platform: str,
        epoch: int,
        requested: tuple[tuple[int, int], ...] | None,
        full_file: bool,
        competing_write: bool,
        is_final_deliverable: bool,
    ) -> None:
        state.pending_pre_guards.pop(call_id, None)
        if is_final_deliverable or competing_write:
            return

        # Compound / cross-tool unmodified duplicate file read guard (A.1;
        # gated off on V30 in sessions.py).
        if kind == "read" and target is not None and requested is not None:
            if _cached_file_covers(
                state,
                path=target,
                ranges=requested,
                full_file=full_file,
                epoch=epoch,
                cwd=cwd,
            ):
                base = Path(target.replace("\\", "/")).name or target
                state.pending_pre_guards[call_id] = {
                    "subtype": "A.1",
                    "reason_code": "duplicate_cached_file_read",
                    "paths": [target],
                    "message": (
                        f"A.1: {base} (requested lines) is already in context "
                        "and unmodified since your prior read. Reuse the "
                        "loaded content instead of re-reading."
                    ),
                    "est_saved_chars": max(
                        1200, cls._estimate_paths_chars([target])
                    ),
                }
        elif kind == "readonly_shell":
            cmd = _shell_command_text(tool_input)
            if cmd:
                specs, all_pure = _extract_shell_file_reads(
                    cmd, cwd=cwd, platform=platform
                )
                if all_pure and specs and all(
                    _cached_file_covers(
                        state,
                        path=spec.path,
                        ranges=spec.ranges,
                        full_file=spec.full_file,
                        epoch=epoch,
                        cwd=cwd,
                    )
                    for spec in specs
                ):
                    unique_paths = list(dict.fromkeys(s.path for s in specs))
                    labels = ", ".join(
                        Path(p.replace("\\", "/")).name or p
                        for p in unique_paths[:3]
                    )
                    state.pending_pre_guards[call_id] = {
                        "subtype": "A.1",
                        "reason_code": "compound_duplicate_file_read",
                        "paths": unique_paths,
                        "message": (
                            f"A.1: {labels} already loaded in context and "
                            "unmodified since your prior read. Reuse the "
                            "existing content instead of re-reading."
                        ),
                        "est_saved_chars": max(
                            1200, cls._estimate_paths_chars(unique_paths)
                        ),
                    }

    def _settle_unknown(
        self,
        state: _ScopeFactsState,
        *,
        call: Any,
        call_id: str,
        tool_name: str,
        tool_input: Mapping[str, Any],
        cwd: str | None,
        platform: str,
        dedupe_settled: bool,
        raw_tool_input: object = None,
    ) -> None:
        settled = _settled_calls(state)
        if dedupe_settled and call_id in settled:
            state.in_flight.pop(call_id, None)
            state.had_post_since_last_batch_advance = True
            return
        in_flight = state.in_flight.get(call_id)
        if in_flight is not None:
            kind = in_flight.kind
            write_targets = in_flight.write_targets
        else:
            kind, _target, write_targets = _classify_call(
                tool_name=tool_name,
                tool_input=tool_input,
                cwd=cwd,
                platform=platform,
                raw_tool_input=raw_tool_input,
            )
        state.in_flight.pop(call_id, None)
        if kind == "shell":
            self._invalidate_all(state)
        elif kind == "write":
            if write_targets:
                self._invalidate_paths(state, write_targets)
            else:
                self._invalidate_all(state)
        settled[call_id] = state.write_fence_seq
        state.had_post_since_last_batch_advance = True

    def _complete_call(
        self,
        *,
        state: _ScopeFactsState,
        call: Any,
        call_id: str,
        attempt_id: str,
        tool_name: str,
        tool_input: Mapping[str, Any],
        output: object,
        cwd: str | None,
        platform: str,
        actor: str,
        epoch: int,
        is_err: bool,
        source_id: str,
        dedupe_settled: bool,
        raw_tool_input: object = None,
        exit_code: int | None = None,
        verified_full_read_only: bool = False,
    ) -> dict[str, Any]:
        settled = _settled_calls(state)
        existing = state.completed_reads.get(call_id)
        if dedupe_settled and call_id in settled:
            state.in_flight.pop(call_id, None)
            state.had_post_since_last_batch_advance = True
            dup_kind, _dup_tgt, dup_write_targets = _classify_call(
                tool_name=tool_name,
                tool_input=tool_input,
                cwd=cwd,
                platform=platform,
                raw_tool_input=raw_tool_input,
            )
            if is_err:
                state.completed_reads.pop(call_id, None)
                stale_known_ids = [
                    k_target
                    for k_target, known in state.known_files.items()
                    if known.producer_call_id == call_id
                ]
                for k_target in stale_known_ids:
                    state.known_files.pop(k_target, None)
                if dup_kind == "shell":
                    self._invalidate_all(state)
                elif dup_kind == "write":
                    if dup_write_targets:
                        self._invalidate_paths(state, dup_write_targets)
                    else:
                        self._invalidate_all(state)
                rec = None
            else:
                rec = (
                    existing
                    if existing is not None
                    and existing.write_seq == state.write_fence_seq
                    else None
                )
            return self._post_facts(
                attempt_id=attempt_id,
                tool_name=tool_name,
                tool_input=tool_input,
                cwd=cwd,
                is_err=is_err,
                rec=rec,
                write_targets=(
                    dup_write_targets if dup_kind == "write" else None
                ),
            )

        in_flight = state.in_flight.get(call_id)
        if in_flight is not None:
            kind = in_flight.kind
            target = in_flight.target
            write_targets = in_flight.write_targets
            digest = in_flight.digest
        else:
            kind, target, write_targets = _classify_call(
                tool_name=tool_name,
                tool_input=tool_input,
                cwd=cwd,
                platform=platform,
                raw_tool_input=raw_tool_input,
            )
            digest = (
                canonical_request_digest(call) if call is not None else None
            )

        rec_result: _CompletedRead | None = None
        post_write_targets: tuple[str, ...] | None = None
        shell_cmd = (
            _shell_command_text(tool_input)
            if kind in {"shell", "readonly_shell"}
            else None
        )
        shell_failed = bool(
            is_err or (exit_code is not None and exit_code != 0)
        )
        if kind == "shell":
            state.had_mutating_shell_in_turn = True
            self._invalidate_all(state)
        elif kind == "write":
            post_write_targets = write_targets
            write_stale = in_flight is not None and (
                in_flight.start_write_seq < state.write_fence_seq
                or in_flight.invalidated
            )
            single_target = (
                write_targets[0] if len(write_targets) == 1 else None
            )
            prior_known = (
                state.known_files.get(single_target)
                if (
                    not is_err
                    and not write_stale
                    and single_target is not None
                    and not _competing_write_for(state, call_id, single_target)
                )
                else None
            )
            if write_targets:
                self._invalidate_paths(state, write_targets)
            else:
                self._invalidate_all(state)
            if not is_err and not write_stale and write_targets:
                self._record_context_write_targets(
                    state,
                    write_targets,
                    tool_name=tool_name,
                    tool_input=tool_input,
                    cwd=cwd,
                )
            if (
                not is_err
                and not write_stale
                and single_target is not None
                and not _competing_write_for(state, call_id, single_target)
            ):
                low_write_name = (tool_name or "").strip().casefold()
                fs_path = _resolve_tool_input_fs_path(tool_input, cwd)
                snap = (
                    _read_disk_file_snapshot(fs_path)
                    if fs_path is not None
                    else None
                )
                if snap is not None and fs_path is not None:
                    disk_text, sha256_hex, size, mtime_ns = snap
                    if low_write_name in _FULL_WRITE_TOOL_NAMES:
                        written = _extract_write_content(tool_input)
                        observed = (
                            _match_written_content_to_disk(written, disk_text)
                            if written is not None
                            else None
                        )
                        if observed is not None:
                            (
                                ref,
                                public_anchor,
                                public_anchor_text,
                            ) = _build_public_anchor(
                                tool_name=tool_name,
                                operation="file_edit",
                                target=single_target,
                                ranges=(),
                                full_file=True,
                            )
                            state.known_files[single_target] = _KnownFileState(
                                target=single_target,
                                fs_path=str(fs_path),
                                disk_text=disk_text,
                                observed_content=observed,
                                sha256=sha256_hex,
                                size=size,
                                mtime_ns=mtime_ns,
                                producer_call_id=call_id,
                                source_operation="file_edit",
                                complete=False,
                                ref=ref,
                                public_anchor=public_anchor,
                                public_anchor_text=public_anchor_text,
                                actor=actor,
                                epoch=epoch,
                                write_seq=state.write_fence_seq,
                                completed_batch_id=state.batch_seq,
                                completed_turn_seq=state.turn_seq,
                                visible=False,
                                visibility_source="unknown",
                            )
                            if digest is not None:
                                rec_result = _CompletedRead(
                                    call_id=call_id,
                                    attempt_id=attempt_id,
                                    tool_name=tool_name,
                                    operation="file_edit",
                                    selector="file_write",
                                    target=single_target,
                                    digest=digest,
                                    actor=actor,
                                    epoch=epoch,
                                    ranges=(),
                                    complete=True,
                                    truncated=False,
                                    full_file=True,
                                    status="success",
                                    source_id=source_id,
                                    ref=ref,
                                    public_anchor=public_anchor,
                                    public_anchor_text=public_anchor_text,
                                    completeness_kind="full_file",
                                    write_seq=state.write_fence_seq,
                                    completed_batch_id=state.batch_seq,
                                    completed_turn_seq=state.turn_seq,
                                    visible=False,
                                    visibility_source="unknown",
                                    arguments_json=_canonical_arguments_json(
                                        tool_input
                                    ),
                                    file_stat=_stat_file_path(
                                        str(fs_path), cwd=None
                                    ),
                                    stat_path=str(fs_path),
                                )
                                state.completed_reads[call_id] = rec_result
                    elif (
                        _is_exact_edit_tool(low_write_name)
                        and prior_known is not None
                        and prior_known.actor == actor
                        and prior_known.epoch == epoch
                    ):
                        pairs = _extract_edit_pairs(tool_name, tool_input)
                        if pairs:
                            applied, _ = _apply_exact_edits(
                                prior_known.observed_content, pairs
                            )
                            if (
                                applied is None
                                and prior_known.disk_text
                                != prior_known.observed_content
                            ):
                                applied, _ = _apply_exact_edits(
                                    prior_known.disk_text, pairs
                                )
                            observed = (
                                _match_written_content_to_disk(
                                    applied, disk_text
                                )
                                if applied is not None
                                else None
                            )
                            if observed is not None:
                                (
                                    ref,
                                    public_anchor,
                                    public_anchor_text,
                                ) = _build_public_anchor(
                                    tool_name=tool_name,
                                    operation="file_edit",
                                    target=single_target,
                                    ranges=(),
                                    full_file=True,
                                )
                                state.known_files[
                                    single_target
                                ] = _KnownFileState(
                                    target=single_target,
                                    fs_path=str(fs_path),
                                    disk_text=disk_text,
                                    observed_content=observed,
                                    sha256=sha256_hex,
                                    size=size,
                                    mtime_ns=mtime_ns,
                                    producer_call_id=call_id,
                                    source_operation="file_edit",
                                    complete=False,
                                    ref=ref,
                                    public_anchor=public_anchor,
                                    public_anchor_text=public_anchor_text,
                                    actor=actor,
                                    epoch=epoch,
                                    write_seq=state.write_fence_seq,
                                    completed_batch_id=state.batch_seq,
                                    completed_turn_seq=state.turn_seq,
                                    visible=False,
                                    visibility_source="unknown",
                                )
        elif kind in {"read", "search", "readonly_shell"}:
            stale = in_flight is not None and (
                in_flight.start_write_seq < state.write_fence_seq
                or in_flight.invalidated
            )
            if not stale and digest is not None and target is not None:
                symbol_value = tool_input.get("symbol") or tool_input.get(
                    "pattern"
                )
                symbol = (
                    symbol_value
                    if isinstance(symbol_value, str)
                    else None
                )
                effective_err = shell_failed if kind == "readonly_shell" else is_err
                if not effective_err:
                    verified_read = False
                    if kind == "read":
                        operation, selector = "file_read", "read"
                        ranges, complete, truncated, full_file = (
                            _read_returned_ranges(tool_input, output)
                        )
                    elif kind == "search":
                        operation, selector = "search", "search"
                        ranges = ()
                        full_file = True
                        complete, truncated = _search_output_complete(output)
                    else:
                        operation, selector = "shell", "read_only_command"
                        ranges = ()
                        full_file = True
                        complete, truncated = _search_output_complete(output)
                    (
                        ref,
                        public_anchor,
                        public_anchor_text,
                    ) = _build_public_anchor(
                        tool_name=tool_name,
                        operation=operation,
                        target=target,
                        ranges=ranges,
                        full_file=full_file,
                        symbol=symbol,
                    )
                    completeness_kind = _classify_read_completeness(
                        complete=complete,
                        truncated=truncated,
                        full_file=full_file,
                    )
                    read_stat_path = (
                        _resolve_fs_path(
                            _raw_read_path(tool_input) or target, cwd=cwd
                        )
                        if kind == "read"
                        else None
                    )
                    read_file_stat = (
                        _stat_file_path(read_stat_path, cwd=cwd)
                        if kind == "read"
                        else None
                    )
                    rec_result = _CompletedRead(
                        call_id=call_id,
                        attempt_id=attempt_id,
                        tool_name=tool_name,
                        operation=operation,
                        selector=selector,
                        target=target,
                        digest=digest,
                        actor=actor,
                        epoch=epoch,
                        ranges=ranges,
                        complete=complete,
                        truncated=truncated,
                        full_file=full_file,
                        status="success",
                        source_id=source_id,
                        ref=ref,
                        public_anchor=public_anchor,
                        public_anchor_text=public_anchor_text,
                        completeness_kind=completeness_kind,
                        write_seq=state.write_fence_seq,
                        completed_batch_id=state.batch_seq,
                        completed_turn_seq=state.turn_seq,
                        visible=False,
                        visibility_source="unknown",
                        arguments_json=_canonical_arguments_json(tool_input),
                        file_stat=read_file_stat,
                        stat_path=read_stat_path,
                    )
                    state.completed_reads[call_id] = rec_result
                    if not truncated and complete:
                        if kind == "read":
                            state.pending_file_reads[call_id] = [
                                _CachedFileRead(
                                    path=target,
                                    ranges=(() if full_file else ranges),
                                    full_file=full_file,
                                    write_seq=state.write_fence_seq,
                                    completed_batch_id=state.batch_seq,
                                    epoch=epoch,
                                    visible=False,
                                    source_call_id=call_id,
                                    file_stat=read_file_stat,
                                    stat_path=read_stat_path,
                                )
                            ]
                            if full_file:
                                if read_file_stat is not None and read_stat_path:
                                    self._touch_context_file(
                                        state,
                                        target,
                                        read_stat_path,
                                        read_file_stat,
                                    )
                                fs_path = _resolve_tool_input_fs_path(
                                    tool_input, cwd
                                )
                                snap = (
                                    _read_disk_file_snapshot(fs_path)
                                    if fs_path is not None
                                    else None
                                )
                                if snap is not None and fs_path is not None:
                                    disk_text, sha256_hex, size, mtime_ns = snap
                                    observed = _match_read_output_to_disk(
                                        output, disk_text
                                    )
                                    if observed is not None:
                                        verified_read = True
                                        state.known_files[target] = (
                                            _KnownFileState(
                                                target=target,
                                                fs_path=str(fs_path),
                                                disk_text=disk_text,
                                                observed_content=observed,
                                                sha256=sha256_hex,
                                                size=size,
                                                mtime_ns=mtime_ns,
                                                producer_call_id=call_id,
                                                source_operation="file_read",
                                                complete=True,
                                                ref=ref,
                                                public_anchor=public_anchor,
                                                public_anchor_text=public_anchor_text,
                                                actor=actor,
                                                epoch=epoch,
                                                write_seq=state.write_fence_seq,
                                                completed_batch_id=state.batch_seq,
                                                completed_turn_seq=state.turn_seq,
                                                visible=False,
                                                visibility_source="unknown",
                                            )
                                        )
                        elif kind == "readonly_shell" and shell_cmd:
                            specs, _all_pure = _extract_shell_file_reads(
                                shell_cmd, cwd=cwd, platform=platform
                            )
                            if specs:
                                cached_entries: list[_CachedFileRead] = []
                                for spec in specs:
                                    spec_full = spec.full_file
                                    if (
                                        not spec_full
                                        and len(spec.ranges) == 1
                                        and spec.ranges[0][0] == 1
                                        and _file_line_count_at_most(
                                            spec.path, spec.ranges[0][1]
                                        )
                                    ):
                                        spec_full = True
                                    spec_stat_path = _resolve_fs_path(
                                        spec.path, cwd=cwd
                                    )
                                    spec_stat = _stat_file_path(
                                        spec_stat_path, cwd=cwd
                                    )
                                    if (
                                        spec_full
                                        and spec_stat is not None
                                        and spec_stat_path
                                    ):
                                        self._touch_context_file(
                                            state,
                                            spec.path,
                                            spec_stat_path,
                                            spec_stat,
                                        )
                                    cached_entries.append(
                                        _CachedFileRead(
                                            path=spec.path,
                                            ranges=(
                                                ()
                                                if spec_full
                                                else spec.ranges
                                            ),
                                            full_file=spec_full,
                                            write_seq=state.write_fence_seq,
                                            completed_batch_id=state.batch_seq,
                                            epoch=epoch,
                                            visible=False,
                                            source_call_id=call_id,
                                            file_stat=spec_stat,
                                            stat_path=spec_stat_path,
                                        )
                                    )
                                state.pending_file_reads[call_id] = (
                                    cached_entries
                                )
                    if verified_full_read_only and kind == "read" and not verified_read:
                        state.completed_reads.pop(call_id, None)
                        state.pending_file_reads.pop(call_id, None)
                        rec_result = None
                elif _is_deterministic_failure(output):
                    if kind == "read":
                        operation, selector = "file_read", "read"
                        req_ranges, req_full, _open_off = _read_request_spec(
                            tool_input
                        )
                        ranges = req_ranges or ()
                        full_file = req_full
                    elif kind == "search":
                        operation, selector = "search", "search"
                        ranges = ()
                        full_file = True
                    else:
                        operation, selector = "shell", "read_only_command"
                        ranges = ()
                        full_file = True
                    (
                        ref,
                        public_anchor,
                        public_anchor_text,
                    ) = _build_public_anchor(
                        tool_name=tool_name,
                        operation=operation,
                        target=target,
                        ranges=ranges,
                        full_file=full_file,
                        symbol=symbol,
                    )
                    det_stat_path = (
                        _resolve_fs_path(
                            _raw_read_path(tool_input) or target, cwd=cwd
                        )
                        if kind == "read"
                        else None
                    )
                    det_file_stat = (
                        _stat_file_path(det_stat_path, cwd=cwd)
                        if kind == "read"
                        else None
                    )
                    rec_result = _CompletedRead(
                        call_id=call_id,
                        attempt_id=attempt_id,
                        tool_name=tool_name,
                        operation=operation,
                        selector=selector,
                        target=target,
                        digest=digest,
                        actor=actor,
                        epoch=epoch,
                        ranges=ranges,
                        complete=True,
                        truncated=False,
                        full_file=full_file,
                        status="deterministic_failure",
                        source_id=source_id,
                        ref=ref,
                        public_anchor=public_anchor,
                        public_anchor_text=public_anchor_text,
                        completeness_kind=(
                            "full_file"
                            if full_file
                            else "requested_range_complete"
                        ),
                        write_seq=state.write_fence_seq,
                        completed_batch_id=state.batch_seq,
                        completed_turn_seq=state.turn_seq,
                        visible=False,
                        visibility_source="unknown",
                        arguments_json=_canonical_arguments_json(tool_input),
                        file_stat=det_file_stat,
                        stat_path=det_stat_path,
                    )
                    state.completed_reads[call_id] = rec_result

        state.in_flight.pop(call_id, None)
        state.had_post_since_last_batch_advance = True
        settled[call_id] = state.write_fence_seq
        return self._post_facts(
            attempt_id=attempt_id,
            tool_name=tool_name,
            tool_input=tool_input,
            cwd=cwd,
            is_err=is_err,
            rec=rec_result,
            write_targets=post_write_targets,
        )


__all__ = [
    "HOST_FACTS_KEY",
    "UserTrustedFactsEnricher",
    "reset_scope",
]
