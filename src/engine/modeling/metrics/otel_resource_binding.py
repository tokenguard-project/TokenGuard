"""OTel transport projection for span → resource attribution.

This module is the *only* place that reads ``OtelSpan.attributes_json``,
``span.type`` and the vendor tool-name attribute keys.  It projects raw
OTel spans onto the source-neutral binding core in
:mod:`src.engine.modeling.metrics.span_resource_binding`, which owns the
binding semantics (:class:`ResourceBindingState`,
:class:`ResourceBindingOutcome` and the action-window resolvers).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from sqlalchemy.orm import Session

from src.engine.modeling.metrics.span_resource_binding import (
    ResourceBindingOutcome,
    _bound,
    _get_cmdline,
    _not_applicable,
    _row_to_sample,
    _unavailable,
)
from src.engine.modeling.normalizer.schemas import (
    ProcessBinding,
    ResourceSample,
    ResourceVector,
)
from src.engine.modeling.tool_action_identity import extract_tool_action, process_matches_action
from src.engine.platform.storage.models import (
    AgentAction,
    APICall,
    OtelSpan,
    ResourceSampleRecord,
    Segment,
)

if TYPE_CHECKING:
    from src.engine.collection.monitoring.session_resource_monitor import SessionResourceMonitor

_logger = logging.getLogger(__name__)

# Span types that indicate remote inference — no local process.
_REMOTE_SPAN_TYPES = frozenset({"llm_request", "model_call"})

# Span types that may fork a child process (exec / Bash-style tools).
# Plan 11: "tool" added for Claude Code official span.type="tool".
_EXEC_SPAN_TYPES = frozenset({"exec", "tool_execution", "tool"})

# Tool names heuristically treated as external-subprocess tools.
_SUBPROCESS_TOOL_NAMES = frozenset({
    "bash", "Bash", "WorkspaceBash", "exec", "run", "shell", "terminal",
    "Execute", "execute", "zsh", "sh",
})

# Ordered tuple of attribute keys checked when resolving a tool name.
# First non-empty value wins.  Covers both Claude Code and OpenClaw namespaces.
# Plan 11: "tool_name" (bare key from Claude Code OTel) added at front.
_TOOL_NAME_ATTR_KEYS = (
    "tool_name",
    "tool.name",
    "gen_ai.tool.name",
    "openclaw.toolName",
    "claude_code.tool.name",
    "exec.target",
    "openclaw.exec.target",
)


# Shell tool names that should match any shell process
_SHELL_NAMES: frozenset[str] = frozenset({"bash", "zsh", "sh", "shell"})


def extract_otel_tool_name(attrs: dict) -> str:
    """Return the first non-empty tool-name value found in *attrs*.

    Walks :data:`_TOOL_NAME_ATTR_KEYS` in order so Claude Code
    (``tool.name``) and OpenClaw (``openclaw.toolName``, etc.) are both
    handled without changing downstream logic.

    This is the public entry point; internal callers may also use
    :func:`_extract_otel_tool_name` directly.
    """
    return _extract_otel_tool_name(attrs)


def cmdline_matches_otel_tool(tool_name: str, cmdline: list[str]) -> tuple[bool, bool]:
    """Check whether *cmdline* matches *tool_name*, returning ``(matched, exact_match)``.

    Matching rules (in order, first match wins):

    1. **Exact match** — the executable basename equals *tool_name*
       (case-insensitive, with ``.exe`` extension normalisation on Windows).
       Returns ``(True, True)`` → ``confidence="high"``.
    2. **Shell match** — both *tool_name* and the executable basename are shell
       names (bash/zsh/sh/shell).  Returns ``(True, True)`` → ``confidence="high"``.
    3. **Full-path match** — *tool_name* appears as a path component (bounded by
       ``/``, ``\\``, or ``.``) in ``cmdline[0]``.  Returns ``(True, False)``
       → ``confidence="medium"``.
    4. **Partial match** — *tool_name* appears anywhere in the cmdline argv
       (case-insensitive).  Returns ``(True, False)`` → ``confidence="medium"``.
    5. **No match** — returns ``(False, False)``.

    An empty *cmdline* always returns ``(False, False)``.

    **Kill-authority note:** Only exact and shell matches produce
    ``exact_match=True`` (high confidence).  The resolver only trusts
    ``command_match`` with ``confidence in {"medium", "high"}``, so
    partial matches can still enter terminate — but this function's
    ``exact_match`` return value controls whether the binding is
    ``"high"`` vs ``"medium"``.  The anti-mis-kill guard relies on
    strict basename equality here.
    """
    if not cmdline or not tool_name:
        return False, False

    tool_lower = tool_name.lower()
    exe = cmdline[0].split("/")[-1].split("\\")[-1] if cmdline else ""
    exe_lower = exe.lower()

    # 1. Exact match: basename equality (case-insensitive).
    if tool_lower == exe_lower:
        return True, True

    # Windows: normalise .exe extension — "python" matches "python.exe".
    if exe_lower.endswith(".exe") and tool_lower == exe_lower[:-4]:
        return True, True

    # 2. Shell match: both sides are known shell names.
    if tool_lower in _SHELL_NAMES and exe_lower in _SHELL_NAMES:
        return True, True

    # 3. Full-path match: tool_name appears as a bounded path component
    #    in cmdline[0] (e.g. "git" in "/usr/bin/git").  Not exact —
    #    the exe basename is different, but the tool name is a directory
    #    or path segment.  Returns medium confidence.
    cmd0_lower = cmdline[0].lower()
    if _contains_path_component(cmd0_lower, tool_lower):
        return True, False

    # 4. Partial match: tool_name appears as a word-boundary token in argv.
    if any(_contains_word(tool_lower, arg) for arg in cmdline):
        return True, False

    return False, False


def _contains_word(needle: str, text: str) -> bool:
    """Return True if *needle* appears as a whole word in *text* (case-insensitive).

    Uses ``\b`` word-boundary regex so ``"sh"`` does NOT match ``"powershell"``
    or ``"bashful"``, but DOES match ``"sh -c"`` or ``"/bin/sh"``.
    """
    import re
    return bool(re.search(rf"\b{re.escape(needle)}\b", text, re.IGNORECASE))


def _contains_path_component(path_lower: str, needle: str) -> bool:
    """Return True if *needle* appears as a bounded path component in *path_lower*.

    A path component is bounded by ``/``, ``\\``, or ``.`` (extension boundary).
    This prevents ``"sh"`` matching ``"powershell.exe"`` or ``"bash"`` matching
    ``"/bin/bashful"``, while still allowing ``"git"`` to match ``"/usr/bin/git"``.
    """
    import re
    # Escape the needle for regex, then require it to be bounded by
    # path separators, start/end of string, or a dot.
    escaped = re.escape(needle)
    pattern = rf"(?:^|[/\\]){escaped}(?:$|[/\\]|\.)"
    return bool(re.search(pattern, path_lower))


def _extract_otel_tool_name(attrs: dict) -> str:
    """Return the first non-empty tool-name value found in *attrs*.

    Walks :data:`_TOOL_NAME_ATTR_KEYS` in order so Claude Code
    (``tool.name``) and OpenClaw (``openclaw.toolName``, etc.) are both
    handled without changing downstream logic.
    """
    for key in _TOOL_NAME_ATTR_KEYS:
        val = attrs.get(key, "")
        if val:
            return str(val)
    return ""


def resolve_otel_span_resource_binding(
    db: Session,
    span: OtelSpan,
    *,
    monitor: SessionResourceMonitor | None = None,
    cmdline_map: dict[int, list[str]] | None = None,
) -> ResourceBindingOutcome:
    """Resolve *span* to a binding outcome without writing anything.

    Pure with respect to the entity tables — samples are read, projections
    are not touched, so callers can inspect the outcome before persisting.
    """
    attrs: dict[str, Any] = span.attributes_json or {}
    span_type: str = attrs.get("span.type", "")

    # -- Remote spans: no local process exists. --------------------------------
    if span_type in _REMOTE_SPAN_TYPES:
        return _not_applicable("REMOTE_INFERENCE")

    # -- Resolve time window from OtelSpan timestamps. -------------------------
    t_start, t_end = _span_window(span)
    if t_start is None or t_end is None:
        return _unavailable("INVALID_SPAN_WINDOW")

    # -- Load resource samples for this session in the span window. -----------
    # Expand the window by 200ms on each side to catch samples near the boundaries
    # (tool spans can be very short, e.g., 14ms, while sampling interval is 300ms)
    _WINDOW_EXPAND_S = 0.2  # 200ms
    rows: list[ResourceSampleRecord] = (
        db.query(ResourceSampleRecord)
        .filter(
            ResourceSampleRecord.session_id == (span.session_id or ""),
            ResourceSampleRecord.ts >= t_start - _WINDOW_EXPAND_S,
            ResourceSampleRecord.ts <= t_end + _WINDOW_EXPAND_S,
        )
        .all()
    )
    if not rows:
        return _unavailable("NO_RESOURCE_SAMPLES")

    samples = [_row_to_sample(r) for r in rows]

    # -- Determine binding strategy. ------------------------------------------
    tool_name: str = _extract_otel_tool_name(attrs)
    is_exec_span = span_type in _EXEC_SPAN_TYPES

    # An explicit ``exec`` span is by definition an external command execution,
    # so always attempt command-match regardless of the tool-name allowlist.
    # A generic ``tool_execution`` span is only treated as a subprocess tool when
    # its name is on the allowlist (many tool_executions run in-process, e.g. Read).
    attempt_command_match = span_type == "exec" or (
        is_exec_span and _looks_like_subprocess_tool(tool_name)
    )

    if attempt_command_match:
        return _bind_command_match(
            samples=samples,
            rows=rows,
            t_start=t_start,
            t_end=t_end,
            tool_name=tool_name,
            monitor=monitor,
            cmdline_map=cmdline_map,
            span_attrs=attrs,
        )
    if is_exec_span:
        # In-process tool: the work happened inside the agent's own process,
        # so no child process — and therefore no PID-scoped cost — exists.
        return _not_applicable("IN_PROCESS_TOOL")
    return _unavailable("UNSUPPORTED_SPAN_TYPE")


def bind_otel_span_resources(
    db: Session,
    span: OtelSpan,
    *,
    monitor: SessionResourceMonitor | None = None,
    cmdline_map: dict[int, list[str]] | None = None,
) -> tuple[ResourceVector, ProcessBinding]:
    """Bind resource samples to *span* and return (ResourceVector, ProcessBinding).

    The results are also written back to the matching ``Segment``, ``APICall``,
    or ``AgentAction`` row if one exists.

    Only unique exact-PID matches produce a non-empty vector; every
    unavailable/not-applicable case returns an empty vector whose
    ``missing_reason`` carries the machine-readable reason code.

    Parameters:
        db: SQLAlchemy session (read/write).
        span: The ``OtelSpan`` ORM row to attribute resources to.
        monitor: Optional live :class:`SessionResourceMonitor`; used to resolve
            cmdline for PIDs not already in *cmdline_map*.
        cmdline_map: Optional override map of ``{pid: cmdline_argv}``; useful
            in tests to inject known cmdlines without a live monitor.

    Returns:
        ``(ResourceVector, ProcessBinding)``.
    """
    outcome = resolve_otel_span_resource_binding(
        db, span, monitor=monitor, cmdline_map=cmdline_map
    )
    _write_back(db, span, outcome.resource, outcome.process_binding)
    return outcome.resource, outcome.process_binding


# ── Helpers ───────────────────────────────────────────────────────────────────


def _span_window(span: OtelSpan) -> tuple[float | None, float | None]:
    """Convert OtelSpan nanosecond timestamps to Unix epoch seconds."""
    start_ns = span.start_time_unix_nano
    end_ns = span.end_time_unix_nano
    if not start_ns or not end_ns:
        return None, None
    return start_ns / 1e9, end_ns / 1e9


def _looks_like_subprocess_tool(tool_name: str) -> bool:
    """Return True if *tool_name* looks like an external-subprocess tool."""
    if not tool_name:
        return False
    lower = tool_name.lower()
    return lower in {t.lower() for t in _SUBPROCESS_TOOL_NAMES}


def _bind_command_match(
    *,
    samples: list[ResourceSample],
    rows: list[ResourceSampleRecord],
    t_start: float,
    t_end: float,
    tool_name: str,
    monitor: SessionResourceMonitor | None,
    cmdline_map: dict[int, list[str]] | None,
    span_attrs: dict[str, Any] | None = None,
) -> ResourceBindingOutcome:
    """Try to match a forked subprocess to the span via cmdline matching.

    Plan 11: For external tools (Bash/WorkspaceBash), uses exact command
    identity matching via shared ``process_matches_action()``.  For
    non-external tools, keeps the legacy ``cmdline_matches_otel_tool()``.
    Zero or multiple exact matches are explicit UNAVAILABLE outcomes —
    never an aggregate over the other PIDs' samples.
    """
    # Collect first-seen timestamp per PID.
    first_seen: dict[int, float] = {}
    for row in rows:
        if row.pid not in first_seen or row.ts < first_seen[row.pid]:
            first_seen[row.pid] = row.ts

    # PIDs that first appeared inside the window (i.e. were spawned during the span).
    _WINDOW_TOLERANCE_S = 0.2  # 200ms
    window_pids = {
        pid for pid, ts in first_seen.items()
        if (t_start - _WINDOW_TOLERANCE_S) <= ts <= (t_end + _WINDOW_TOLERANCE_S)
    }

    # Plan 11: sanitized logging — pid counts only, no full cmdline
    _logger.info(
        "bind_otel_span_resources: tool_name=%s, t_start=%.3f, t_end=%.3f, "
        "pid_count=%d, window_pid_count=%d",
        tool_name, t_start, t_end, len(first_seen), len(window_pids),
    )

    # Plan 11: external tools use exact command identity matching
    is_external = tool_name.casefold() in ("bash", "workspacebash")
    if is_external:
        if span_attrs:
            tool_action = extract_tool_action(span_attrs)
            if tool_action.command and tool_action.action_identity:
                return _bind_exact_action_match(
                    samples=samples,
                    window_pids=window_pids,
                    t_start=t_start,
                    t_end=t_end,
                    tool_action=tool_action,
                    tool_name=tool_name,
                    first_seen_count=len(first_seen),
                    monitor=monitor,
                    cmdline_map=cmdline_map,
                )
        # External tool without command/identity → fail closed with an
        # explicit reason; never fall into heuristic matching.
        _logger.info(
            "bind_otel_span_resources: external tool_name=%s has no command — "
            "unavailable (fail closed)",
            tool_name,
        )
        return _unavailable("EXTERNAL_ACTION_IDENTITY_MISSING")

    # Legacy: heuristic cmdline_matches_otel_tool for non-external tools
    for pid in window_pids:
        cmdline = _get_cmdline(pid, monitor, cmdline_map)
        matched, is_exact = cmdline_matches_otel_tool(tool_name, cmdline)
        if matched:
            return _bound(
                pid, samples, t_start, t_end, "high" if is_exact else "medium"
            )

    # No child match — explicit unavailable outcome.
    _logger.info(
        "bind_otel_span_resources: no command_match for tool_name=%s, "
        "window_pid_count=%d — unavailable",
        tool_name, len(window_pids),
    )
    return _unavailable("EXTERNAL_ACTION_PID_NOT_FOUND")


def _bind_exact_action_match(
    *,
    samples: list[ResourceSample],
    window_pids: set[int],
    t_start: float,
    t_end: float,
    tool_action,
    tool_name: str,
    first_seen_count: int,
    monitor: SessionResourceMonitor | None,
    cmdline_map: dict[int, list[str]] | None,
) -> ResourceBindingOutcome:
    """Plan 11: match external tools via exact command identity.

    Returns a BOUND outcome for the unique matching PID; zero or multiple
    matches are explicit UNAVAILABLE outcomes.
    """
    id_prefix = tool_action.action_identity[:12] if tool_action.action_identity else "none"
    matching_pids: list[int] = []

    for pid in window_pids:
        cmdline = _get_cmdline(pid, monitor, cmdline_map)
        if process_matches_action(cmdline, tool_action):
            matching_pids.append(pid)

    _logger.info(
        "bind_otel_span_resources: exact_action_match tool_name=%s action_id=%s... "
        "pid_count=%d, window_pid_count=%d, match_count=%d",
        tool_name, id_prefix, first_seen_count, len(window_pids), len(matching_pids),
    )

    if len(matching_pids) == 1:
        return _bound(matching_pids[0], samples, t_start, t_end, "high")

    if len(matching_pids) > 1:
        _logger.info(
            "bind_otel_span_resources: ambiguous action match tool_name=%s action_id=%s... "
            "match_count=%d — unavailable",
            tool_name, id_prefix, len(matching_pids),
        )
        return _unavailable("EXTERNAL_ACTION_PID_AMBIGUOUS")
    return _unavailable("EXTERNAL_ACTION_PID_NOT_FOUND")


def _write_back(
    db: Session,
    span: OtelSpan,
    rv: ResourceVector,
    pb: ProcessBinding,
) -> None:
    """Write *rv* and *pb* to the projected ORM row matching *span.span_id*.

    Checks Segment, APICall, AgentAction in order and updates the first match.
    Commits are left to the caller.
    """
    span_id = span.span_id
    rv_dict = rv.model_dump()
    pb_dict = pb.model_dump()

    # Check Segment first (interaction/root spans).
    row: Segment | APICall | AgentAction | None = (
        db.query(Segment).filter(Segment.span_id == span_id).first()
    )
    if row is None:
        row = db.query(APICall).filter(APICall.span_id == span_id).first()
    if row is None:
        row = db.query(AgentAction).filter(AgentAction.span_id == span_id).first()

    if row is not None:
        row.resource_usage = rv_dict
        row.process_binding = pb_dict
        _logger.debug(
            "bind_otel_span_resources: updated %s span_id=%s confidence=%s method=%s",
            type(row).__name__,
            span_id,
            rv.confidence,
            pb.binding_method,
        )
    else:
        _logger.debug(
            "bind_otel_span_resources: no projected row for span_id=%s "
            "(OTel-only session — results not persisted to entity tables)",
            span_id,
        )
