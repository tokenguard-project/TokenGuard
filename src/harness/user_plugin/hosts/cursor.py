"""Normalize Cursor hooks and render Cursor's event-specific responses."""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Mapping
from threading import Lock
from typing import Any
from uuid import uuid4

from src.engine.agent_adapters.normalized_bridge import NormalizedBridge, normalized_graph_context
from src.engine.agent_adapters.normalized_event import (
    CanonicalToolName,
    NormalizedEvent,
    NormalizedEventType,
    ToolEvidence,
    normalize_path_str,
    stable_args_digest,
)
from src.engine.modeling.graph.direct_agent import DirectGraphContext
from src.harness.user_plugin.host_contracts import (
    CoreDecision,
    DeliverySurface,
    HookResponse,
    HostInstallation,
    neutral_hook_response,
)
from src.harness.user_plugin.host_metadata import HOST_METADATA_TABLE
from src.harness.user_plugin.usage_cursor import CursorUsageReader

__all__ = ["CursorHostAdapter"]

_EVENTS: dict[str, NormalizedEventType] = {
    "sessionStart": "session_start",
    "sessionEnd": "turn_end",
    "beforeSubmitPrompt": "user_prompt",
    "preToolUse": "tool_pre",
    "postToolUse": "tool_post",
    "postToolUseFailure": "tool_failure",
    "subagentStart": "subagent_start",
    "subagentStop": "subagent_stop",
    "preCompact": "context_reset",
    "stop": "turn_end",
    "beforeShellExecution": "tool_pre",
    "afterShellExecution": "tool_post",
    "beforeMCPExecution": "tool_pre",
    "afterMCPExecution": "tool_post",
    "beforeReadFile": "tool_pre",
    "afterFileEdit": "tool_post",
}
_LEGACY_TOOLS = {
    "beforeShellExecution": "Shell", "afterShellExecution": "Shell",
    "beforeMCPExecution": "MCP:", "afterMCPExecution": "MCP:",
    "beforeReadFile": "Read", "afterFileEdit": "Edit",
}
_TOOLS: dict[str, CanonicalToolName] = {
    "shell": "shell", "read": "file_read", "write": "file_write", "edit": "file_edit",
    "strreplace": "file_edit", "delete": "file_delete", "grep": "search", "glob": "glob",
    "task": "subagent_dispatch", "list": "glob", "fetch": "web_search",
    "readlints": "other", "writeshellstdin": "shell",
    "listmcpresources": "mcp", "fetchmcpresource": "mcp",
}
_FILE_TOOLS = {"file_read", "file_write", "file_edit", "file_delete", "search", "glob"}
_ARGUMENT_ALIASES = {
    "path": ("file_path", "filePath"),
    "content": ("contents",),
    "working_directory": ("cwd", "workdir"),
    "server": ("server_name", "mcp_server"),
    "tool": ("mcp_tool",),
}
_LEGACY_INPUT_FIELDS = (
    "command", "working_directory", "workdir", "path", "file_path", "filePath", "offset",
    "limit", "content", "contents", "old_string", "new_string", "edits", "server", "server_name",
    "mcp_server", "tool", "mcp_tool", "arguments", "parameters",
)
_CACHE_LIMIT = 2048
_PENDING_PER_SIGNATURE = 16
_MAX_OUTPUT_JSON_CHARS = 256 * 1024


def _string(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _integer(value: object) -> int | None:
    return value if type(value) is int else None


def _digest(value: Mapping[str, Any]) -> str | None:
    try:
        return stable_args_digest(value)
    except (TypeError, ValueError, RecursionError):
        return None


def _tool_arguments(
    payload: Mapping[str, Any], event_name: str,
) -> tuple[str, CanonicalToolName, dict[str, Any], dict[str, Any]]:
    legacy_tool = _LEGACY_TOOLS.get(event_name)
    native = _string(payload.get("tool_name")) or legacy_tool or ""
    supplied = payload.get("tool_input")
    if isinstance(supplied, Mapping):
        raw = dict(supplied)
    elif legacy_tool:
        raw = {key: payload[key] for key in _LEGACY_INPUT_FIELDS if key in payload}
    else:
        raw = {}

    args = dict(raw)
    canonical = _TOOLS.get(native.casefold(), "other")
    if legacy_tool == "MCP:" or native.casefold().startswith("mcp:"):
        canonical = "mcp"
        name = native[4:].strip() if native.casefold().startswith("mcp:") else native
        server, separator, tool = name.partition(":")
        if not separator:
            server, separator, tool = name.partition("/")
        if separator:
            args.setdefault("server", server.strip())
            args.setdefault("tool", tool.strip())
        elif name:
            args.setdefault("tool", name)
        aliases = ("server", "tool")
    elif canonical in _FILE_TOOLS or native.casefold() == "readlints":
        aliases = ("path", "content")
    elif canonical == "shell":
        aliases = ("working_directory",)
    else:
        aliases = ()
    for key in aliases:
        for alias in _ARGUMENT_ALIASES[key]:
            if alias in args:
                args.setdefault(key, args.pop(alias))
    for key in ("path", "working_directory"):
        if key in args:
            args[key] = normalize_path_str(args[key])
    return native, canonical, args, raw


def _parse_tool_output(value: Any) -> Any:
    if isinstance(value, str) and len(value) <= _MAX_OUTPUT_JSON_CHARS:
        try:
            return json.loads(value)
        except (ValueError, RecursionError):
            pass
    return value


def _tool_result(
    payload: Mapping[str, Any], event_type: NormalizedEventType, canonical: CanonicalToolName,
) -> tuple[Any, str | None, bool | None, dict[str, Any]]:
    raw = payload.get("tool_output", payload.get("output", payload.get("result")))
    output = _parse_tool_output(raw)
    fields = dict(output) if isinstance(output, Mapping) else {}
    for field in ("exit_code", "exitCode", "stdout", "stderr", "error", "error_message", "success", "truncated",
                  "output_truncated", "redacted", "output_redacted"):
        if field in payload:
            fields[field] = payload[field]
    error = fields.get("error")
    error_text = _string(error.get("message") if isinstance(error, Mapping) else error)
    error_text = error_text or _string(fields.get("error_message"))
    details = {
        field: fields[field] for field in ("stdout", "stderr") if isinstance(fields.get(field), str)
    }
    if isinstance(fields.get("output"), str) and "stdout" not in details:
        details["output"] = fields["output"]
    output_observed = raw is not None or bool(details)
    length_only = canonical == "file_read" and fields.keys() == {"content_length"}
    if length_only:
        output_observed = False
    redacted = any(fields.get(key) is True for key in ("redacted", "output_redacted"))
    if error:
        details["error"] = error_text or error
    exit_code = _integer(fields.get("exit_code"))
    if exit_code is None:
        exit_code = _integer(fields.get("exitCode"))
    if exit_code is not None:
        details["exit_code"] = exit_code
    succeeded = fields.get("success")
    if (event_type == "tool_failure" or error_text or bool(error)
            or exit_code not in (None, 0) or succeeded is False):
        succeeded = False
    elif exit_code == 0 or (succeeded is None and payload.get("hook_event_name") == "postToolUse"):
        succeeded = True
    return output, error_text, succeeded if isinstance(succeeded, bool) else None, {
        "output_observed": output_observed,
        "output_truncated": length_only or redacted or any(
            fields.get(key) is True for key in ("truncated", "output_truncated")
        ),
        "output_redacted": redacted,
        "result_details": details,
    }


class CursorHostAdapter:
    """Adapt the Cursor Agent hook protocol to the shared governance core."""

    host_id = "cursor"
    metadata = HOST_METADATA_TABLE[host_id]
    capabilities = metadata.capabilities

    def __init__(self) -> None:
        self._lock = Lock()
        self._seen_ids: OrderedDict[tuple[Any, ...], bool] = OrderedDict()
        self._pending: OrderedDict[tuple[Any, ...], list[tuple[bool, str | None]]] = OrderedDict()

    def _deduplicate(
        self,
        *,
        scope: tuple[str, str | None],
        call_id: str | None,
        phase: str,
        canonical: CanonicalToolName,
        digest: str | None,
        sequence: int | None,
        legacy: bool,
    ) -> tuple[bool, bool]:
        with self._lock:
            native_key = (*scope, call_id, phase, canonical)
            if call_id is not None:
                other_legacy = self._seen_ids.get(native_key)
                if other_legacy is not None:
                    self._seen_ids.move_to_end(native_key)
                    return other_legacy != legacy, False
            if digest is None:
                if call_id is not None:
                    self._seen_ids[native_key] = legacy
                    if len(self._seen_ids) > _CACHE_LIMIT:
                        self._seen_ids.popitem(last=False)
                return False, call_id is None

            key = (*scope, canonical, digest, phase, sequence)
            pending = self._pending.get(key, [])
            match = next(
                (index for index, (other_legacy, other_id) in enumerate(pending)
                 if other_legacy != legacy and (call_id == other_id or not (call_id and other_id))),
                None,
            )
            if call_id is not None:
                self._seen_ids[native_key] = pending[match][0] if match is not None else legacy
                self._seen_ids.move_to_end(native_key)
                if len(self._seen_ids) > _CACHE_LIMIT:
                    self._seen_ids.popitem(last=False)
            if match is not None:
                # With no wire sequence, pair generic and specific hooks once in arrival order.
                if sequence is None:
                    pending.pop(match)
                    if not pending:
                        del self._pending[key]
                elif pending[match][1] is None:
                    pending[match] = (pending[match][0], call_id)
                return True, False
            ambiguous = bool(pending) and call_id is None
            pending.append((legacy, call_id))
            if len(pending) > _PENDING_PER_SIGNATURE:
                pending.pop(0)
            self._pending[key] = pending
            self._pending.move_to_end(key)
            if len(self._pending) > _CACHE_LIMIT:
                self._pending.popitem(last=False)
            return False, ambiguous

    def normalize(
        self, payload: Mapping[str, Any], *, deduplicate: bool = True,
    ) -> NormalizedEvent | None:
        event_name = _string(payload.get("hook_event_name"))
        conversation = _string(payload.get("conversation_id"))
        if event_name is None or conversation is None or event_name not in _EVENTS:
            return None
        event_type = _EVENTS[event_name]
        turn = _string(payload.get("generation_id"))
        step = _integer(payload.get("sequence"))
        if step is None:
            step = _integer(payload.get("seq"))
        if step is None:
            step = _integer(payload.get("step_index"))
        call_id = _string(payload.get("tool_use_id")) or _string(payload.get("tool_call_id"))
        parent = _string(payload.get("parent_conversation_id"))
        subagent = _string(payload.get("subagent_id"))
        roots = payload.get("workspace_roots")
        workspace = (
            tuple(path for root in roots if (path := normalize_path_str(root)))
            if isinstance(roots, (tuple, list)) else ()
        )
        cwd = normalize_path_str(payload.get("cwd")) or (workspace[0] if workspace else None)
        event_id = _string(payload.get("event_id"))
        prompt = payload.get("prompt") if event_type == "user_prompt" else None
        tool_fields: dict[str, Any] = {}
        if event_type in {"tool_pre", "tool_post", "tool_failure"}:
            native, canonical, args, raw = _tool_arguments(payload, event_name)
            if canonical == "shell":
                # The shared graph uses the event cwd when it projects a Bash call.
                cwd = _string(args.get("working_directory")) or cwd
            phase = "pre" if event_type == "tool_pre" else "post"
            digest = None
            if args or step is not None:
                digest = _digest({"native_tool": native, "arguments": args} if canonical == "other" else args)
            ambiguous = call_id is None and digest is None
            if deduplicate:
                duplicate, ambiguous = self._deduplicate(
                    scope=(conversation, turn), call_id=call_id, phase=phase, canonical=canonical,
                    digest=digest, sequence=step, legacy=event_name in _LEGACY_TOOLS,
                )
                if duplicate:
                    return None
            if call_id:
                event_id = (_digest({
                    "conversation": conversation, "turn": turn, "call": call_id, "phase": phase,
                    "tool": native if canonical == "other" else canonical, "args": digest,
                }) if digest is not None or not args else None)
            elif step is not None and digest is not None and not ambiguous:
                event_id = event_id or _digest({"conversation": conversation, "turn": turn,
                    "phase": phase, "tool": canonical, "args": digest, "sequence": step})
            tool_fields = {"native_tool_name": native or None, "canonical_tool_name": canonical,
                           "arguments": args, "raw_arguments": raw}
            metadata: dict[str, Any] = {"ambiguous_tool_identity": True} if ambiguous else {}
            if event_type != "tool_pre":
                output, error, succeeded, result_metadata = _tool_result(payload, event_type, canonical)
                metadata.update(result_metadata)
                tool_fields.update(tool_output=output, tool_error=error, tool_succeeded=succeeded)
            tool_fields["metadata"] = metadata
        elif turn is not None and event_type in {"user_prompt", "turn_end"}:
            event_id = event_id or _digest({"conversation": conversation, "turn": turn,
                                            "event": event_name})

        return NormalizedEvent(
            host=self.host_id, surface=_string(payload.get("surface")) or "ide",
            event_type=event_type, event_id=event_id or uuid4().hex,
            conversation_id=conversation, root_session_id=(
                _string(payload.get("root_session_id")) or parent or conversation
            ),
            actor_id=_string(payload.get("actor_id")) or subagent or "main",
            parent_actor_id=_string(payload.get("parent_actor_id")),
            generation=_integer(payload.get("generation")) or 1,
            turn_id=turn, step_index=step, tool_call_id=call_id,
            user_prompt=prompt if isinstance(prompt, str) else None,
            is_trusted_human_input=event_type == "user_prompt", cwd=cwd,
            workspace_roots=workspace, model_id=(
                _string(payload.get("model_id")) or _string(payload.get("model"))
            ),
            transcript_path=_string(payload.get("transcript_path")), subagent_id=subagent,
            parent_conversation_id=parent, native_event_name=event_name, **tool_fields,
        )

    def extract_evidence(self, event: NormalizedEvent) -> ToolEvidence | None:
        if event.canonical_tool_name is None:
            return None
        args = event.arguments
        details = dict(event.metadata.get("result_details", {}))
        if event.tool_error:
            details["error"] = event.tool_error
        if event.metadata.get("output_redacted"):
            details["redacted"] = True
        observed = event.metadata.get("output_observed", event.tool_output is not None)
        truncated = event.metadata.get("output_truncated") is True
        output = event.tool_output
        if output is None and observed:
            output = {field: details[field] for field in ("stdout", "stderr") if field in details}
        confidence = "verified"
        if event.metadata.get("ambiguous_tool_identity"):
            confidence = "unverified"
        elif truncated or event.metadata.get("output_redacted") or event.tool_succeeded is None:
            confidence = "partial"
        return ToolEvidence(
            host=self.host_id, canonical_tool_name=event.canonical_tool_name,
            native_tool_name=event.native_tool_name or "", tool_call_id=event.tool_call_id,
            path=_string(args.get("path")), command=_string(args.get("command")),
            succeeded=event.tool_succeeded, exit_code=_integer(details.get("exit_code")),
            output_observed=observed, output_truncated=truncated,
            output_digest=_digest({"output": output}) if observed else None,
            byte_offset=_integer(args.get("byte_offset")), start_line=_integer(args.get("start_line")),
            end_line=_integer(args.get("end_line")), confidence=confidence, details=details,
        )

    def render(self, event: NormalizedEvent, decision: CoreDecision) -> HookResponse:
        event_name = event.native_event_name
        if _EVENTS.get(event_name) == "tool_pre" and decision.action == "deny_pre":
            return HookResponse(
                payload={
                    "permission": "deny",
                    "agent_message": decision.agent_text or "Blocked by TokenGuard.",
                    "user_message": decision.user_text or "TokenGuard blocked a redundant or restricted action.",
                },
                delivery_surface="stdout_json", delivery_ids=decision.delivery_ids,
                blocked=True, is_neutral=False,
            )
        if event_name == "preToolUse" and decision.action == "rewrite_input":
            if decision.updated_arguments is not None:
                return HookResponse(
                    payload={"permission": "allow", "updated_input": dict(decision.updated_arguments)},
                    delivery_surface="stdout_json", delivery_ids=decision.delivery_ids, is_neutral=False,
                )
        if event_name == "postToolUse" and decision.action == "inject_context" and decision.context:
            return HookResponse(
                payload={"additional_context": decision.context}, delivery_surface="post_tool_context",
                delivery_ids=decision.delivery_ids, injected=True, is_neutral=False,
            )
        return neutral_hook_response()

    def graph_context(self, platform: str = "win32") -> DirectGraphContext:
        return normalized_graph_context(self.host_id, platform=platform)

    def create_bridge(self) -> NormalizedBridge:
        return NormalizedBridge(host=self.host_id)

    def usage_reader(self) -> CursorUsageReader:
        return CursorUsageReader()

    def installation(self) -> HostInstallation:
        from src.harness.user_plugin.installer_cursor import CursorInstallation

        return CursorInstallation()

    def receipt_surfaces(self, response: HookResponse) -> tuple[DeliverySurface, ...]:
        return () if response.is_neutral else (response.delivery_surface,)
