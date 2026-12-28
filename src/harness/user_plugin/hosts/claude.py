"""Claude Code adapter backed by the existing hook, usage and installer code."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.engine.agent_adapters.claude_online import (
    ClaudeOnlineHookBridge,
    _extract_exit_code,
    _is_human_prompt,
    _is_multimodal_or_truncated_response,
    parse_claude_hook_payload,
    render_claude_hook_output,
    to_post_result_event,
)
from src.engine.agent_adapters.normalized_event import (
    CanonicalToolName,
    NormalizedEvent,
    NormalizedEventType,
    ToolEvidence,
    normalize_path_str,
    stable_args_digest,
)
from src.engine.detection.redundancy.online_governor import (
    GovernanceAuditRecord,
    GovernanceDecision,
)
from src.engine.detection.redundancy.online_policy import (
    BehaviorMajorClass,
    InterventionAction,
    OnlineDeliveryPayload,
)
from src.engine.modeling.graph.direct_agent import DirectGraphContext
from src.harness.user_plugin import installer, usage
from src.harness.user_plugin.config import (
    HostInstallRecord,
    InstallManifest,
    PluginConfig,
    load_config,
    load_manifest,
    save_manifest,
)
from src.harness.user_plugin.host_contracts import (
    CoreDecision,
    DeliverySurface,
    HookResponse,
    HostInstallStatus,
    HostUsageSnapshot,
    neutral_hook_response,
)
from src.harness.user_plugin.host_metadata import (
    HOST_METADATA_TABLE,
    default_host_config_path,
    detect_installed_hosts,
)
from src.harness.user_plugin.policy import _claude_graph_context

__all__ = ["ClaudeUsageReader", "ClaudeInstallation", "ClaudeHostAdapter"]

_HOOK_EVENTS: dict[str, NormalizedEventType] = {
    "SessionStart": "session_start",
    "UserPromptSubmit": "user_prompt",
    "PreToolUse": "tool_pre",
    "PostToolUse": "tool_post",
    "PostToolUseFailure": "tool_failure",
    "Stop": "turn_end",
    "SessionEnd": "turn_end",
    "SubagentStart": "subagent_start",
    "SubagentStop": "subagent_stop",
    "PostCompact": "context_reset",
    "ContextCompacted": "context_reset",
    "CompactCompleted": "context_reset",
}

# Shared translations at the legacy adapters' boundary. The native bridges
# continue to own tool classification for their existing governance paths.
_TOOL_ALIASES: dict[str, CanonicalToolName] = {
    "bash": "shell",
    "shell": "shell",
    "shell_command": "shell",
    "exec_command": "shell",
    "workspacebash": "shell",
    "read": "file_read",
    "read_file": "file_read",
    "view_file": "file_read",
    "read_image": "file_read",
    "notebookread": "file_read",
    "write": "file_write",
    "write_file": "file_write",
    "edit": "file_edit",
    "edit_file": "file_edit",
    "multiedit": "file_edit",
    "notebookedit": "file_edit",
    "apply_patch": "file_edit",
    "delete_file": "file_delete",
    "grep": "search",
    "search": "search",
    "search_files": "search",
    "glob": "glob",
    "websearch": "web_search",
    "web_search": "web_search",
    "web_search_call": "web_search",
    "search_query": "web_search",
    "agent": "subagent_dispatch",
    "task": "subagent_dispatch",
    "spawn_agent": "subagent_dispatch",
    "spawn_subagent": "subagent_dispatch",
    "send_input": "subagent_control",
    "wait_agent": "subagent_control",
    "close_agent": "subagent_control",
    "resume_agent": "subagent_control",
    "sendmessage": "subagent_control",
    "send_message": "subagent_control",
    "taskcreate": "task_control",
    "taskupdate": "task_control",
    "taskget": "task_control",
    "tasklist": "task_control",
    "update_plan": "task_control",
    "todowrite": "task_control",
}


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _integer(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _graph_platform(platform: str) -> str:
    return "windows" if platform in {"win32", "windows"} else "posix"


def _event_id(host: str, name: str, payload: Mapping[str, Any]) -> str:
    return _text(payload.get("event_id")) or f"{host}:{name}:{stable_args_digest(payload)}"


def _tool(name: str, raw: Mapping[str, Any]) -> tuple[CanonicalToolName | None, dict[str, Any]]:
    if not name:
        return None, {}
    key = name.casefold()
    canonical = _TOOL_ALIASES.get(key, "mcp" if key.startswith("mcp__") else "other")
    args = dict(raw)
    if canonical == "shell":
        command = _text(raw.get("command")) or _text(raw.get("cmd"))
        if command is not None:
            args["command"] = command
    if canonical in {"file_read", "file_write", "file_edit", "file_delete"}:
        for field in ("path", "file_path", "filePath", "notebook_path", "target_file", "file"):
            if (path := normalize_path_str(raw.get(field))) is not None:
                args["path"] = path
                break
    if canonical == "mcp" and name.count("__") >= 2:
        _, server, tool_name = name.split("__", 2)
        if server and tool_name:
            args.setdefault("server", server)
            args.setdefault("tool", tool_name)
    return canonical, args


def _tool_evidence(host: str, event: NormalizedEvent) -> ToolEvidence | None:
    if (
        event.host != host
        or event.event_type not in {"tool_pre", "tool_post", "tool_failure"}
        or not event.native_tool_name
        or event.canonical_tool_name is None
    ):
        return None
    observed = event.event_type != "tool_pre" and event.tool_output is not None
    truncated = event.metadata.get("output_truncated") is True
    pending = event.metadata.get("provisional") is True and event.tool_succeeded is None
    digest = None
    if observed:
        try:
            digest = stable_args_digest({"output": event.tool_output})
        except (TypeError, ValueError):
            pass
    incomplete = (
        truncated
        or pending
        or not event.tool_call_id
        or (event.event_type != "tool_pre" and event.tool_succeeded is None)
    )
    return ToolEvidence(
        host=host,
        canonical_tool_name=event.canonical_tool_name,
        native_tool_name=event.native_tool_name,
        tool_call_id=event.tool_call_id,
        path=normalize_path_str(event.arguments.get("path")),
        command=_text(event.arguments.get("command")),
        succeeded=event.tool_succeeded,
        exit_code=_integer(event.metadata.get("exit_code")),
        output_observed=observed,
        output_truncated=truncated,
        output_digest=digest,
        byte_offset=_integer(event.arguments.get("byte_offset")),
        start_line=_integer(event.metadata.get("observed_start_line")),
        end_line=_integer(event.metadata.get("observed_end_line")),
        is_async_pending=pending,
        confidence="partial" if incomplete else "verified",
    )


def _hook_decision(event: NormalizedEvent, decision: CoreDecision) -> GovernanceDecision:
    """Translate the shared decision for the existing Claude/Codex renderers."""
    blocked = decision.action == "deny_pre"
    action = InterventionAction.BLOCK_PRE if blocked else InterventionAction.GUIDE_POST
    if blocked:
        message = _text(decision.agent_text) or _text(decision.user_text) or decision.reason_code
    else:
        message = _text(decision.context) or _text(decision.agent_text)
    stage = "pre" if event.event_type == "tool_pre" else "post"
    delivery_id = next(iter(decision.delivery_ids), None)
    return GovernanceDecision(
        allow_execution=not blocked,
        action=action,
        hit=None,
        balance=None,
        payload=OnlineDeliveryPayload(
            delivery_id=delivery_id or "",
            session_id=event.conversation_id,
            call_id=event.tool_call_id,
            policy_subtype=decision.subtype or "",
            raw_subtype=decision.subtype or "",
            major_class=BehaviorMajorClass.INTENT_DRIFT,
            action=action,
            message=message or "",
            policy_revision="",
            stage=stage,
        ),
        audit=GovernanceAuditRecord(
            delivery_id=delivery_id,
            session_id=event.conversation_id,
            turn_id=event.turn_id or "",
            call_id=event.tool_call_id,
            stage=stage,
            detected=False,
            policy_subtype=decision.subtype,
            raw_subtype=decision.subtype,
            policy_action=action.value,
            balance_decision=None,
            allow_execution=not blocked,
            decided_at=0,
            reason_code=decision.reason_code,
        ),
    )


def _hook_response(
    payload: Mapping[str, Any],
    decision: CoreDecision,
    surface: DeliverySurface = "stdout_json",
) -> HookResponse:
    if not payload:
        return neutral_hook_response()
    return HookResponse(
        payload=payload,
        delivery_surface=surface,
        delivery_ids=decision.delivery_ids,
        blocked=decision.action == "deny_pre",
        injected=decision.action == "inject_context",
        is_neutral=False,
    )


def _receipt_surfaces(response: HookResponse) -> tuple[DeliverySurface, ...]:
    return (
        ()
        if response.is_neutral or response.delivery_surface == "none"
        else (response.delivery_surface,)
    )


def _rewrite_payload(event: NormalizedEvent, decision: CoreDecision) -> dict[str, Any]:
    if event.native_event_name != "PreToolUse" or not decision.updated_arguments:
        return {}
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "allow",
            "updatedInput": dict(decision.updated_arguments),
        },
    }


def _usage_snapshot(
    host: str,
    conversation_id: str,
    transcript_path: str | None,
    search_root: Path | None,
    baseline_offsets: Mapping[str, int] | None,
) -> HostUsageSnapshot:
    current = usage.extract_session_usage(
        host,
        conversation_id,
        log_path=Path(transcript_path) if transcript_path else None,
        search_root=search_root,
    )
    snapshot = usage.diff_usage(current, baseline_offsets)
    details = snapshot.to_dict()
    scopes = current.scope_breakdown or {}
    return HostUsageSnapshot(
        host=host,
        conversation_id=conversation_id,
        model_id=snapshot.model,
        input_tokens=snapshot.input_tokens or 0,
        output_tokens=snapshot.output_tokens or 0,
        cache_read_tokens=snapshot.cache_read_tokens or 0,
        cache_write_tokens=snapshot.cache_write_tokens or 0,
        reasoning_tokens=snapshot.reasoning_tokens or 0,
        usage_coverage=snapshot.usage_coverage,
        measurement_kind="unavailable" if snapshot.usage_coverage == "missing" else "measured",
        source_path=snapshot.source_path,
        events_parsed=sum(
            scopes.get(scope, {}).get("request_count", 0)
            for scope in ("main", "subagents", "teammates")
        ),
        metadata=details,
    )


class _LegacyInstallation:
    host_id: str

    def default_config_path(self, home: Path | None = None) -> Path:
        return default_host_config_path(self.host_id, home)

    def detect(self, home: Path | None = None) -> bool:
        return self.host_id in detect_installed_hosts(home)

    def _config(self, home: Path | None, config_path: Path | None) -> PluginConfig:
        if home is None and config_path is not None:
            parent = config_path.expanduser().resolve().parent
            home = parent.parent if parent.name == f".{self.host_id}" else parent
        return load_config(state_dir=home / ".tokenguard" if home is not None else None)

    def _record(self, state_dir: str, record: Mapping[str, Any] | None) -> HostInstallRecord | None:
        if record is None:
            return load_manifest(state_dir).get_host(self.host_id)
        data = record.get("record", record)
        parsed = HostInstallRecord.from_dict(data)
        if parsed.host != self.host_id:
            raise ValueError(f"Expected a {self.host_id} installation record")
        return parsed

    def _registered_command(self, state_dir: str, target: Path, fallback: str) -> str:
        record = self._record(state_dir, None)
        if record and installer._record_matches_target(record, target, self.host_id):
            for entry in record.installed_entries:
                if isinstance(entry, Mapping) and entry.get("event"):
                    if (command := _text(entry.get("command"))) is not None:
                        return command
        return fallback

    def _installed(
        self,
        state_dir: str,
        record: HostInstallRecord,
        report: dict[str, Any],
        backup_dir: Path | None,
    ) -> dict[str, Any]:
        manifest = load_manifest(state_dir)
        manifest.set_host(record)
        save_manifest(manifest, state_dir)
        if backup_dir is not None and record.backup_paths:
            backup_dir.mkdir(parents=True, exist_ok=True)
            directory = Path(tempfile.mkdtemp(prefix=f"{self.host_id}-", dir=backup_dir))
            report["backup_paths"] = [
                str(shutil.copy2(path, directory))
                for path in record.backup_paths
                if Path(path).is_file()
            ]
        return {**report, "record": record.to_dict()}

    def _uninstalled(self, state_dir: str, report: dict[str, Any]) -> dict[str, Any]:
        manifest = load_manifest(state_dir)
        current = manifest.get_host(self.host_id)
        if current and installer._record_matches_target(
            current, Path(report["config_path"]), self.host_id
        ):
            manifest.remove_host(self.host_id)
            save_manifest(manifest, state_dir)
        return report

    def _status(
        self,
        home: Path | None,
        target: Path,
        installed: bool,
        details: Mapping[str, Any],
        errors: tuple[str, ...] = (),
    ) -> HostInstallStatus:
        return HostInstallStatus(
            host=self.host_id,
            detected=target.is_file() or self.detect(home),
            installed=installed,
            config_path=str(target),
            healthy=installed and not errors,
            registration_kind=HOST_METADATA_TABLE[self.host_id].registration_kind,
            details=details,
            errors=errors,
        )


class ClaudeUsageReader:
    host_id = "claude"

    def discover_logs(
        self,
        *,
        conversation_id: str | None = None,
        transcript_path: str | None = None,
        home: Path | None = None,
    ) -> tuple[Path, ...]:
        if not (conversation_id or transcript_path):
            return ()
        target = Path(transcript_path) if transcript_path else None
        root = home / ".claude" / "projects" if home is not None else None
        identity = conversation_id or (target.stem if target is not None else "")
        logs = usage.find_claude_session_logs(
            identity,
            root,
            main_log_path=target,
        )
        return tuple(path for scope in ("main", "subagents", "teammates") for path in logs[scope])

    def extract_usage(
        self,
        *,
        conversation_id: str,
        transcript_path: str | None = None,
        home: Path | None = None,
        baseline_offsets: Mapping[str, int] | None = None,
    ) -> HostUsageSnapshot:
        root = home / ".claude" / "projects" if home is not None else None
        return _usage_snapshot(
            self.host_id, conversation_id, transcript_path, root, baseline_offsets
        )


class ClaudeInstallation(_LegacyInstallation):
    host_id = "claude"

    def install(
        self,
        *,
        hook_command: str,
        config_path: Path | None = None,
        home: Path | None = None,
        backup_dir: Path | None = None,
    ) -> dict[str, Any]:
        if not hook_command.strip():
            raise ValueError("A Claude hook command is required")
        cfg = self._config(home, config_path)
        target = (
            config_path.expanduser() if config_path is not None else self.default_config_path(home)
        )
        merged = installer._install_json_hooks(
            target,
            hook_command,
            self._record(cfg.state_dir, None),
            events=installer.CLAUDE_HOOK_EVENTS,
            host=self.host_id,
        )
        record = HostInstallRecord(
            host=self.host_id,
            config_paths=(str(target),),
            backup_paths=merged["backup_paths"],
            installed_entries=merged["installed_entries"],
            version=installer.INSTALLER_VERSION,
        )
        return self._installed(
            cfg.state_dir,
            record,
            {
                "host": self.host_id,
                "ok": True,
                "installed": True,
                "changed": merged["changed"],
                "config_path": str(target),
                "backup_paths": merged["backup_paths"],
                "command": hook_command,
                "events": list(installer.CLAUDE_HOOK_EVENTS),
                "warnings": [],
            },
            backup_dir,
        )

    def uninstall(
        self,
        *,
        config_path: Path | None = None,
        home: Path | None = None,
        record: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        cfg = self._config(home, config_path)
        target = (
            self.default_config_path(home)
            if home is not None and config_path is None
            else config_path
        )
        report = installer._uninstall_claude(
            self._record(cfg.state_dir, record),
            target,
            InstallManifest(),
        )
        return self._uninstalled(cfg.state_dir, report)

    def verify(
        self,
        *,
        config_path: Path | None = None,
        home: Path | None = None,
    ) -> HostInstallStatus:
        cfg = self._config(home, config_path)
        target = (
            config_path.expanduser() if config_path is not None else self.default_config_path(home)
        )
        default_command = installer.build_claude_hook_command(
            cfg.python_exe,
            installer.hook_client_path_for(cfg.repo_root),
            cfg.state_dir,
        )
        command = self._registered_command(cfg.state_dir, target, default_command)
        exists, missing, warnings = installer._verify_json_hooks(
            target,
            command,
            "claude_settings_invalid",
            events=installer.CLAUDE_HOOK_EVENTS,
        )
        return self._status(
            home,
            target,
            exists and not missing,
            {
                "exists": exists,
                "missing_events": missing,
                "command": command,
                "warnings": warnings,
            },
            tuple(warnings),
        )


class ClaudeHostAdapter:
    host_id = "claude"
    metadata = HOST_METADATA_TABLE[host_id]
    capabilities = metadata.capabilities

    def graph_context(self, platform: str = "win32") -> DirectGraphContext:
        return _claude_graph_context(_graph_platform(platform))

    def create_bridge(self) -> ClaudeOnlineHookBridge:
        return ClaudeOnlineHookBridge()

    def normalize(self, payload: Mapping[str, Any]) -> NormalizedEvent | None:
        try:
            native = parse_claude_hook_payload(payload)
            event_type = _HOOK_EVENTS.get(native.hook_event_name)
            if event_type is None:
                return None
            event_id = _event_id(self.host_id, native.hook_event_name, payload)
        except (TypeError, ValueError):
            return None
        prompt = native.prompt if event_type == "user_prompt" and _is_human_prompt(native) else None
        tool, arguments = _tool(native.tool_name, native.tool_input)
        result = None
        facts: dict[str, Any] = {}
        succeeded = None
        error = None
        if event_type in {"tool_post", "tool_failure"}:
            result = to_post_result_event(native, seq=0)
            exit_code = _extract_exit_code(native.tool_response)
            if result.status == "error" or exit_code not in (None, 0):
                event_type, succeeded = "tool_failure", False
                error = result.source_ref["error_slot"]["message"]
            elif result.status == "success":
                succeeded = True
            facts = {
                "exit_code": exit_code,
                "output_truncated": _is_multimodal_or_truncated_response(
                    native.tool_response, result.content or "", None
                ),
            }
            file_result = (
                native.tool_response.get("file")
                if tool == "file_read" and isinstance(native.tool_response, Mapping)
                else None
            )
            if isinstance(file_result, Mapping):
                start = _integer(file_result.get("startLine"))
                count = _integer(file_result.get("numLines"))
                if start is not None and start > 0 and count is not None and count > 0:
                    facts.update(observed_start_line=start, observed_end_line=start + count - 1)
        return NormalizedEvent(
            host=self.host_id,
            event_type=event_type,
            event_id=event_id,
            conversation_id=native.session_id,
            root_session_id=(
                _text(payload.get("root_session_id"))
                or native.parent_session_id
                or native.session_id
            ),
            actor_id=native.agent_id or "main",
            parent_actor_id=native.parent_agent_id,
            turn_id=_text(payload.get("turn_id")),
            tool_call_id=native.call_id,
            native_tool_name=native.tool_name or None,
            canonical_tool_name=tool,
            arguments=arguments,
            raw_arguments=native.tool_input,
            user_prompt=prompt,
            is_trusted_human_input=prompt is not None,
            assistant_text=native.last_assistant_message,
            tool_output=native.tool_response if result is not None else None,
            tool_succeeded=succeeded,
            tool_error=error,
            cwd=normalize_path_str(native.cwd),
            transcript_path=native.transcript_path,
            subagent_id=native.agent_id
            if event_type in {"subagent_start", "subagent_stop"}
            else None,
            parent_conversation_id=native.parent_session_id,
            model_id=_text(payload.get("model")),
            native_event_name=native.hook_event_name,
            metadata=facts,
        )

    def extract_evidence(self, event: NormalizedEvent) -> ToolEvidence | None:
        return _tool_evidence(self.host_id, event)

    def render(self, event: NormalizedEvent, decision: CoreDecision) -> HookResponse:
        name = event.native_event_name
        if event.host != self.host_id or decision.action == "neutral":
            return neutral_hook_response()
        if decision.action == "rewrite_input":
            return _hook_response(_rewrite_payload(event, decision), decision)
        if decision.action == "deny_pre" and name != "PreToolUse":
            return neutral_hook_response()
        if decision.action == "inject_context" and name not in {
            "SessionStart",
            "UserPromptSubmit",
            "PreToolUse",
            "PostToolUse",
            "PostToolUseFailure",
            "SubagentStart",
        }:
            return neutral_hook_response()
        surface: DeliverySurface = "stdout_json"
        if decision.action == "inject_context":
            if name in {"PostToolUse", "PostToolUseFailure"}:
                surface = "post_tool_context"
            elif name in {"SessionStart", "UserPromptSubmit"}:
                surface = "pre_invocation_inject"
        payload = render_claude_hook_output(_hook_decision(event, decision), hook_event_name=name)
        return _hook_response(payload, decision, surface)

    receipt_surfaces = staticmethod(_receipt_surfaces)

    def usage_reader(self) -> ClaudeUsageReader:
        return ClaudeUsageReader()

    def installation(self) -> ClaudeInstallation:
        return ClaudeInstallation()
