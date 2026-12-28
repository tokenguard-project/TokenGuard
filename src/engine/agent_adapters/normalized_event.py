"""Shared inbound event and tool evidence records for product host adapters."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

__all__ = [
    "CanonicalToolName",
    "NormalizedEvent",
    "NormalizedEventType",
    "ToolEvidence",
    "is_mutating_canonical_tool",
    "normalize_path_str",
    "stable_args_digest",
]

NormalizedEventType = Literal[
    "session_start",
    "user_prompt",
    "tool_pre",
    "tool_post",
    "tool_failure",
    "assistant_reply",
    "turn_end",
    "subagent_start",
    "subagent_stop",
    "context_reset",
]

CanonicalToolName = Literal[
    "shell",
    "file_read",
    "file_write",
    "file_edit",
    "file_delete",
    "search",
    "glob",
    "web_search",
    "mcp",
    "subagent_dispatch",
    "subagent_control",
    "task_control",
    "other",
]


@dataclass(frozen=True)
class NormalizedEvent:
    """One adapter event with a stable ID for deduplication.

    ``host`` is a canonical product host ID. ``surface`` is ``cli``,
    ``desktop``, ``ide``, ``app`` or ``unknown``. A conversation identifies
    the native thread, while the root session and actor lineage group related
    threads. ``generation`` distinguishes contexts across resets.

    ``arguments`` holds canonical keys such as ``command``, ``path``,
    ``content``, ``edits``, ``start_line``, ``end_line``, ``byte_offset``,
    ``pattern``, ``query``, ``role``, ``prompt``, ``server`` and ``tool``.
    ``raw_arguments`` preserves the native payload. Adapters must set
    ``user_prompt`` only for trusted human input and attest it with
    ``is_trusted_human_input``. Tool output, system messages and delegated
    prompts carry no such authority.

    ``invocation_num`` and ``initial_num_steps`` support Antigravity's
    PreInvocation deduplication. Missing tool status means the outcome is
    unknown. Treat payload mappings and values as read-only snapshots.
    """

    host: str
    surface: str = field(default="cli", kw_only=True)
    event_type: NormalizedEventType
    event_id: str
    conversation_id: str
    root_session_id: str
    actor_id: str = "main"
    parent_actor_id: str | None = None
    generation: int = 1
    turn_id: str | None = None
    step_index: int | None = None
    tool_call_id: str | None = None
    native_tool_name: str | None = None
    canonical_tool_name: CanonicalToolName | None = None
    arguments: Mapping[str, Any] = field(default_factory=dict)
    raw_arguments: Mapping[str, Any] = field(default_factory=dict)
    user_prompt: str | None = None
    assistant_text: str | None = None
    tool_output: Any = None
    tool_error: str | None = None
    tool_succeeded: bool | None = None
    cwd: str | None = None
    workspace_roots: tuple[str, ...] = ()
    model_id: str | None = None
    transcript_path: str | None = None
    artifact_directory: str | None = None
    invocation_num: int | None = None
    initial_num_steps: int | None = None
    subagent_id: str | None = None
    parent_conversation_id: str | None = None
    native_event_name: str = ""
    is_trusted_human_input: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolEvidence:
    """Facts an adapter can substantiate about a native tool call.

    ``succeeded=None`` represents an unknown outcome. Output observation and
    truncation are tracked separately from success, and an asynchronous call
    can remain pending until a terminal event arrives. ``byte_offset`` is
    separate from the observed line range. ``confidence`` describes the
    strength of the supplied evidence. Treat ``details`` as read-only.
    """

    host: str
    canonical_tool_name: CanonicalToolName
    native_tool_name: str
    tool_call_id: str | None
    path: str | None = None
    command: str | None = None
    succeeded: bool | None = None
    exit_code: int | None = None
    output_observed: bool = False
    output_truncated: bool = False
    output_digest: str | None = None
    byte_offset: int | None = None
    start_line: int | None = None
    end_line: int | None = None
    is_async_pending: bool = False
    confidence: Literal["verified", "partial", "unverified"] = "verified"
    details: Mapping[str, Any] = field(default_factory=dict)


def normalize_path_str(value: object) -> str | None:
    """Trim a wire path and use forward slashes without resolving it on disk."""
    if not isinstance(value, str) or "\0" in value:
        return None
    return value.strip().replace("\\", "/") or None


def _json_mapping(value: object) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"Unsupported tool argument type: {type(value).__name__}")


def stable_args_digest(args: Mapping[str, Any]) -> str:
    """Hash JSON-compatible arguments independently of mapping insertion order."""
    payload = json.dumps(
        args, sort_keys=True, separators=(",", ":"), default=_json_mapping
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def is_mutating_canonical_tool(name: str | None) -> bool:
    """Return whether the canonical tool can modify files or execute commands."""
    return name in {"file_write", "file_edit", "file_delete", "shell"}
