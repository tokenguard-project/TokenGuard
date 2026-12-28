"""Normalize Antigravity hooks and render TokenGuard's native responses."""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from collections.abc import Mapping
from threading import Lock
from typing import Any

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
from src.harness.user_plugin.usage_antigravity import (
    AntigravityUsageReader,
    detect_antigravity_surface,
)

__all__ = ["AntigravityHostAdapter", "validate_antigravity_output"]

_EVENT_TYPES: dict[str, NormalizedEventType] = {
    "SessionStart": "session_start",
    "PreInvocation": "session_start",
    "PreToolUse": "tool_pre",
    "PostToolUse": "tool_post",
    "PostInvocation": "assistant_reply",
    "Stop": "turn_end",
}
_TOOL_NAMES: dict[str, CanonicalToolName] = {
    "run_command": "shell",
    "read_file": "file_read",
    "view_file": "file_read",
    "write_file": "file_write",
    "write_to_file": "file_write",
    "edit_file": "file_edit",
    "replace_file_content": "file_edit",
    "multi_replace_file_content": "file_edit",
    "grep_search": "search",
    "find_by_name": "glob",
    "list_dir": "glob",
    "search_web": "web_search",
    "invoke_subagent": "subagent_dispatch",
    "manage_subagents": "subagent_control",
    "manage_task": "task_control",
}
_TOOL_FIELDS: dict[CanonicalToolName, dict[str, tuple[str, ...]]] = {
    "shell": {
        "command": ("CommandLine", "command", "cmd"),
        "is_async_hint": ("WaitMsBeforeAsync",),
        "bypass_sandbox": ("BypassSandbox",),
        "background": (
            "Background",
            "RunInBackground",
            "IsBackground",
            "IsDaemon",
            "background",
        ),
    },
    "file_read": {
        "start_line": ("StartLine", "start_line"),
        "end_line": ("EndLine", "end_line"),
        "byte_offset": ("ByteOffset", "byte_offset"),
    },
    "file_write": {
        "content": ("Content", "CodeContent", "content"),
        "overwrite": ("Overwrite", "overwrite"),
        "append": ("Append", "append"),
    },
    "file_edit": {"edits": ("Edits", "ReplacementChunks")},
    "search": {"pattern": ("Query", "Pattern", "query", "pattern")},
    "glob": {"pattern": ("Pattern", "Query", "pattern")},
    "web_search": {"query": ("query", "Query")},
    "subagent_dispatch": {
        "role": ("Role",),
        "prompt": ("Prompt",),
        "type_name": ("TypeName",),
        "workspace": ("Workspace",),
    },
    "subagent_control": {"action": ("Action",), "conversation_ids": ("ConversationIds",)},
    "task_control": {"action": ("Action",), "task_id": ("TaskId",)},
}
_PATH_ARG_KEYS: tuple[str, ...] = (
    "Path",
    "AbsolutePath",
    "TargetFile",
    "SearchPath",
    "SearchDirectory",
    "DirectoryPath",
    "file_path",
    "filePath",
    "path",
    "target_file",
)
_MAX_SEEN_TURNS = 4096
_MAX_PENDING_CONVERSATIONS = 512
_OUTPUT_KEYS = {
    "SessionStart": {"injectSteps"},
    "PreInvocation": {"injectSteps", "terminationBehavior"},
    "PostInvocation": {"injectSteps", "terminationBehavior"},
    "PreToolUse": {
        "decision",
        "reason",
        "overwrite",
        "permissionOverrides",
        "allowTool",
        "denyReason",
    },
    "PostToolUse": {"overwriteResult"},
    "Stop": {"decision", "reason"},
}
_ASYNC_WAIT_HINT_MS = 1000


def _is_json_value(value: Any) -> bool:
    if isinstance(value, dict):
        return all(isinstance(key, str) and _is_json_value(item) for key, item in value.items())
    if isinstance(value, list):
        return all(_is_json_value(item) for item in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return value is None or isinstance(value, (bool, int, str))


def _valid_injected_step(step: Any) -> bool:
    if not isinstance(step, dict) or len(step) != 1:
        return False
    kind, value = next(iter(step.items()))
    if kind in ("userMessage", "ephemeralMessage"):
        return isinstance(value, str)
    if not isinstance(value, dict):
        return False
    if kind == "systemMessage":
        return (
            value.keys() <= {"systemMessage", "metadata"}
            and isinstance(value.get("systemMessage"), str)
            and isinstance(value.get("metadata", {}), dict)
        )
    return (
        kind == "errorMessage"
        and value.keys() == {"userMessage"}
        and isinstance(value["userMessage"], str)
    )


def validate_antigravity_output(
    native_event_name: str, payload: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate documented event-specific protojson shapes before writing stdout."""
    if not isinstance(payload, Mapping) or payload.keys() - _OUTPUT_KEYS.get(
        native_event_name, set()
    ):
        return {}
    output = dict(payload)
    try:
        if not _is_json_value(output):
            return {}
    except RecursionError:
        return {}
    for key in ("decision", "reason", "denyReason", "overwriteResult"):
        if key in output and not isinstance(output[key], str):
            return {}
    if native_event_name == "PreToolUse":
        if output.get("decision", "allow") not in {"allow", "deny", "ask", "force_ask"}:
            return {}
        if not isinstance(output.get("overwrite", {}), dict):
            return {}
        if not isinstance(output.get("allowTool", True), bool):
            return {}
        overrides = output.get("permissionOverrides", [])
        if not isinstance(overrides, list) or not all(isinstance(item, str) for item in overrides):
            return {}
    if "terminationBehavior" in output:
        allowed = (
            ("", "terminate", "force_continue")
            if native_event_name == "PostInvocation"
            else ("", "terminate")
        )
        if output["terminationBehavior"] not in allowed:
            return {}
    if "injectSteps" in output:
        steps = output["injectSteps"]
        if not isinstance(steps, list) or not all(_valid_injected_step(step) for step in steps):
            return {}
    if native_event_name == "Stop" and output and "decision" not in output:
        return {}
    return output


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _index(value: Any) -> int | None:
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and len(value) <= 20 and value.isascii() and value.isdecimal():
        return int(value)  # Protojson encodes 64-bit integers as decimal strings.
    return None


def _tool_arguments(name: CanonicalToolName, raw: Mapping[str, Any]) -> dict[str, Any]:
    arguments = {}
    for key, native_keys in _TOOL_FIELDS.get(name, {}).items():
        for native_key in native_keys:
            if native_key in raw:
                arguments[key] = raw[native_key]
                break
    if name == "shell":
        for cwd_key in ("Cwd", "cwd"):
            if cwd_key in raw:
                cwd_val = normalize_path_str(raw.get(cwd_key))
                if cwd_val is not None:
                    arguments["cwd"] = cwd_val
                    break
    if name in {"file_read", "file_write", "file_edit", "search", "glob"}:
        for path_key in _PATH_ARG_KEYS:
            path = normalize_path_str(raw.get(path_key))
            if path is not None:
                arguments["path"] = path
                break
    if name == "file_edit" and "edits" not in arguments:
        target = raw.get("Target") if "Target" in raw else raw.get("TargetContent")
        replacement = (
            raw.get("Replacement") if "Replacement" in raw else raw.get("ReplacementContent")
        )
        if isinstance(target, str) and isinstance(replacement, str):
            arguments["edits"] = [{"target": target, "replacement": replacement}]
    return arguments


class AntigravityHostAdapter:
    """Adapt the shared Antigravity CLI, app and IDE hook protocol."""

    host_id = "antigravity"
    metadata = HOST_METADATA_TABLE[host_id]
    capabilities = metadata.capabilities

    def __init__(self) -> None:
        self._lock = Lock()
        self._seen_turns: OrderedDict[tuple[str, str, int | None, str], None] = OrderedDict()
        self._pending: OrderedDict[str, list[tuple[str, tuple[str, ...]]]] = OrderedDict()

    def normalize(self, payload: Mapping[str, Any]) -> NormalizedEvent | None:
        name = _text(payload.get("hookEventName"))
        conversation_id = _text(payload.get("conversationId"))
        if name not in _EVENT_TYPES or not conversation_id:
            return None
        event_type = _EVENT_TYPES[name]
        transcript = _text(payload.get("transcriptPath"))
        artifacts = _text(payload.get("artifactDirectoryPath"))
        surface = detect_antigravity_surface(transcript)
        if surface == "unknown":
            surface = detect_antigravity_surface(artifacts)
        invocation_num = _index(payload.get("invocationNum"))
        initial_steps = _index(payload.get("initialNumSteps"))
        step_index = _index(payload.get("stepIdx"))
        execution_num = _index(payload.get("executionNum"))
        error = _text(payload.get("error"))
        metadata: dict[str, Any] = {}
        prompt = digest = None
        if name == "PreInvocation":
            new_prompt = self._new_prompt(
                payload, surface, conversation_id, invocation_num, initial_steps
            )
            if new_prompt is not None:
                event_type = "user_prompt"
                prompt, digest = new_prompt
            else:
                metadata.update(pre_invocation_followup=True, invocation_num=invocation_num)
        if name == "Stop":
            metadata.update(
                execution_num=execution_num,
                termination_reason=_text(payload.get("terminationReason")),
            )
            if isinstance(payload.get("continuationActive"), bool):
                metadata["continuation_active"] = payload["continuationActive"]
            if error:
                metadata["error"] = error

        tool_name = tool_id = canonical_name = None
        arguments: dict[str, Any] = {}
        raw: dict[str, Any] = {}
        if name in {"PreToolUse", "PostToolUse"}:
            tool_call = payload.get("toolCall")
            if isinstance(tool_call, Mapping):
                tool_name = _text(tool_call.get("name"))
                tool_id = _text(tool_call.get("id"))
                args = tool_call.get("args")
                if isinstance(args, Mapping):
                    raw = dict(args)
            canonical_name = _TOOL_NAMES.get(tool_name, "other")
            arguments = _tool_arguments(canonical_name, raw)
        if name == "PostToolUse" and error:
            event_type = "tool_failure"

        event_id = stable_args_digest(
            {
                "host": self.host_id,
                "surface": surface,
                "conversation": conversation_id,
                "name": name,
                "type": event_type,
                "step": step_index,
                "call": tool_id,
                "tool": tool_name,
                "arguments": raw if canonical_name and tool_id is None else None,
                "invocation": invocation_num,
                "initial_steps": initial_steps,
                "execution": execution_num,
                "prompt_digest": digest,
            }
        )
        workspaces = payload.get("workspacePaths")
        return NormalizedEvent(
            host=self.host_id,
            surface=surface,
            event_type=event_type,
            event_id=event_id,
            conversation_id=conversation_id,
            root_session_id=conversation_id,
            step_index=step_index,
            tool_call_id=tool_id,
            native_tool_name=tool_name,
            canonical_tool_name=canonical_name,
            arguments=arguments,
            raw_arguments=raw,
            user_prompt=prompt,
            is_trusted_human_input=prompt is not None,
            tool_error=error if name == "PostToolUse" else None,
            tool_succeeded=not bool(error) if name == "PostToolUse" else None,
            cwd=normalize_path_str(payload.get("cwd")),
            workspace_roots=tuple(path for item in workspaces if (path := normalize_path_str(item)))
            if isinstance(workspaces, (list, tuple))
            else (),
            model_id=_text(payload.get("modelName")),
            transcript_path=transcript,
            artifact_directory=artifacts,
            invocation_num=invocation_num,
            initial_num_steps=initial_steps,
            native_event_name=name,
            metadata=metadata,
        )

    def _new_prompt(
        self,
        payload: Mapping[str, Any],
        surface: str,
        conversation_id: str,
        invocation_num: int | None,
        initial_steps: int | None,
    ) -> tuple[str, str] | None:
        prompt = _text(payload.get("lastUserInput")) if invocation_num == 0 else None
        if prompt is None:
            return None
        digest = hashlib.sha256(prompt.encode("utf-8", "surrogatepass")).hexdigest()
        key = (surface, conversation_id, initial_steps, digest)
        with self._lock:
            if key in self._seen_turns:
                return None
            self._seen_turns[key] = None
            while len(self._seen_turns) > _MAX_SEEN_TURNS:
                self._seen_turns.popitem(last=False)
        return prompt, digest

    def extract_evidence(self, event: NormalizedEvent) -> ToolEvidence | None:
        if event.event_type not in {"tool_pre", "tool_post", "tool_failure"}:
            return None
        args = event.arguments
        succeeded = None if event.event_type == "tool_pre" else not bool(event.tool_error)
        wait = _index(args.get("is_async_hint"))
        async_pending = (
            event.canonical_tool_name == "shell"
            and succeeded is not False
            and (
                args.get("background") is True or (wait is not None and wait <= _ASYNC_WAIT_HINT_MS)
            )
        )
        return ToolEvidence(
            host=event.host,
            canonical_tool_name=event.canonical_tool_name or "other",
            native_tool_name=event.native_tool_name or "",
            tool_call_id=event.tool_call_id,
            path=_text(args.get("path")),
            command=_text(args.get("command")),
            succeeded=succeeded,
            output_observed=False,
            start_line=_index(args.get("start_line")),
            end_line=_index(args.get("end_line")),
            byte_offset=_index(args.get("byte_offset")),
            is_async_pending=async_pending,
            confidence="partial",
        )

    def queue_injection(
        self, conversation_id: str, text: str, delivery_ids: tuple[str, ...]
    ) -> None:
        """Hold guidance until the conversation's next PreInvocation hook."""
        if _text(text) is not None:
            with self._lock:
                self._pending.setdefault(conversation_id, []).append((text, delivery_ids))
                self._pending.move_to_end(conversation_id)
                while len(self._pending) > _MAX_PENDING_CONVERSATIONS:
                    self._pending.popitem(last=False)

    def pop_pending_injection(self, conversation_id: str) -> tuple[str, tuple[str, ...]] | None:
        """Consume queued text and its delivery IDs in arrival order."""
        with self._lock:
            pending = self._pending.pop(conversation_id, None)
        if not pending:
            return None
        return (
            "\n\n".join(dict.fromkeys(text for text, _ in pending)),
            tuple(dict.fromkeys(delivery_id for _, ids in pending for delivery_id in ids)),
        )

    def clear_pending(self, conversation_id: str) -> None:
        """Discard any undelivered PostToolUse guidance for *conversation_id*."""
        with self._lock:
            self._pending.pop(conversation_id, None)

    def clear_conversation(self, conversation_id: str, *, clear_turns: bool = False) -> None:
        """Clean up queued injections (and optionally seen turn keys) for one conversation."""
        with self._lock:
            self._pending.pop(conversation_id, None)
            if clear_turns:
                for key in [k for k in self._seen_turns if k[1] == conversation_id]:
                    self._seen_turns.pop(key, None)

    def clear_all(self) -> None:
        """Clear all pending injections and seen-turn caches."""
        with self._lock:
            self._pending.clear()
            self._seen_turns.clear()

    def render(
        self,
        event: NormalizedEvent,
        decision: CoreDecision,
        *,
        allow_queue: bool = True,
    ) -> HookResponse:
        name = event.native_event_name
        if name == "PreToolUse":
            if decision.action == "deny_pre":
                reason = (
                    decision.agent_text or decision.user_text or "TokenGuard blocked this action."
                )
                output = {"decision": "deny", "reason": reason}
            elif decision.action == "rewrite_input" and decision.updated_arguments:
                output = {"decision": "allow", "overwrite": dict(decision.updated_arguments)}
            else:
                return neutral_hook_response()
            validated = validate_antigravity_output(name, output)
            if validated:
                return HookResponse(
                    payload=validated,
                    delivery_surface="stdout_json",
                    delivery_ids=decision.delivery_ids,
                    blocked=decision.action == "deny_pre",
                    is_neutral=False,
                )
        elif name in {"PreInvocation", "SessionStart", "PostToolUse"}:
            context = _text(decision.context) if decision.action == "inject_context" else None
            if context is not None:
                if name == "SessionStart":
                    return self._render_injection(name, context, decision.delivery_ids)
                if allow_queue:
                    self.queue_injection(event.conversation_id, context, decision.delivery_ids)
            if name == "PreInvocation":
                if not allow_queue:
                    return neutral_hook_response()
                pending = self.pop_pending_injection(event.conversation_id)
                if pending is not None:
                    return self._render_injection(name, *pending)
        return neutral_hook_response()

    @staticmethod
    def _render_injection(name: str, text: str, delivery_ids: tuple[str, ...]) -> HookResponse:
        output = validate_antigravity_output(
            name,
            {
                "injectSteps": [{"systemMessage": {"systemMessage": text}}],
            },
        )
        if not output:
            return neutral_hook_response()
        return HookResponse(
            payload=output,
            delivery_surface="pre_invocation_inject",
            delivery_ids=delivery_ids,
            injected=True,
            is_neutral=False,
        )

    def graph_context(self, platform: str = "win32") -> DirectGraphContext:
        return normalized_graph_context(self.host_id, platform=platform)

    def create_bridge(self) -> NormalizedBridge:
        return NormalizedBridge(host=self.host_id)

    def usage_reader(self) -> AntigravityUsageReader:
        return AntigravityUsageReader()

    def installation(self) -> HostInstallation:
        from src.harness.user_plugin.installer_antigravity import AntigravityInstallation

        return AntigravityInstallation()

    def receipt_surfaces(self, response: HookResponse) -> tuple[DeliverySurface, ...]:
        return () if response.is_neutral else (response.delivery_surface,)
