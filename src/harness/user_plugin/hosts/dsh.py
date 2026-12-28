"""DeepSeek Harness adapter backed by the existing Cordis bridge and readers."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.engine.agent_adapters.dsh import (
    DshOnlineBridge,
    _extract_dsh_exit_code,
    _is_dsh_multimodal_or_truncated,
    _tool_output_text,
    has_dsh_delegation_marker,
    is_dsh_synthetic_message,
    parse_dsh_event,
    validate_dsh_output,
)
from src.engine.agent_adapters.normalized_event import (
    NormalizedEvent,
    NormalizedEventType,
    ToolEvidence,
    normalize_path_str,
)
from src.engine.modeling.graph.direct_agent import DirectGraphContext
from src.harness.user_plugin import installer, usage
from src.harness.user_plugin.config import InstallManifest
from src.harness.user_plugin.host_contracts import (
    CoreDecision,
    HookResponse,
    HostInstallStatus,
    HostUsageSnapshot,
    neutral_hook_response,
)
from src.harness.user_plugin.host_metadata import HOST_METADATA_TABLE
from src.harness.user_plugin.hosts.claude import (
    _event_id,
    _graph_platform,
    _hook_response,
    _LegacyInstallation,
    _receipt_surfaces,
    _text,
    _tool,
    _tool_evidence,
    _usage_snapshot,
)
from src.harness.user_plugin.policy import _dsh_graph_context

__all__ = ["DshUsageReader", "DshInstallation", "DshHostAdapter"]

_EVENTS: dict[str, NormalizedEventType] = {
    "user/message": "user_prompt",
    "assistant/message": "assistant_reply",
    "tools/pre-execute": "tool_pre",
    "tools/post-execute": "tool_post",
    "tools/result": "tool_post",
    "agent/turn-end": "turn_end",
    "session/end": "turn_end",
}


class DshUsageReader:
    host_id = "dsh"

    def discover_logs(
        self,
        *,
        conversation_id: str | None = None,
        transcript_path: str | None = None,
        home: Path | None = None,
    ) -> tuple[Path, ...]:
        target = (
            Path(transcript_path)
            if transcript_path
            else usage.find_dsh_session_log(conversation_id or "", home / ".dsh" if home else None)
        )
        if target is None or not target.is_file():
            return ()
        identity = conversation_id or target.name.removesuffix(".zstd").removesuffix(".jsonl")
        return (target, *usage.find_dsh_child_session_logs(target, identity))

    def extract_usage(
        self,
        *,
        conversation_id: str,
        transcript_path: str | None = None,
        home: Path | None = None,
        baseline_offsets: Mapping[str, int] | None = None,
    ) -> HostUsageSnapshot:
        root = home / ".dsh" if home is not None else None
        return _usage_snapshot(
            self.host_id, conversation_id, transcript_path, root, baseline_offsets
        )


class DshInstallation(_LegacyInstallation):
    """Register the packaged Cordis plugin at the selected DSH home."""

    host_id = "dsh"

    def default_config_path(self, home: Path | None = None) -> Path:
        if home is None:
            return installer._default_dsh_home() / "cordis.patch.yml"
        return super().default_config_path(home)

    def _target(self, home: Path | None, config_path: Path | None) -> Path:
        target = (
            config_path.expanduser() if config_path is not None else self.default_config_path(home)
        )
        if target.name != "cordis.patch.yml":
            raise ValueError("DSH plugin registration requires cordis.patch.yml")
        return target

    def install(
        self,
        *,
        hook_command: str,
        config_path: Path | None = None,
        home: Path | None = None,
        backup_dir: Path | None = None,
    ) -> dict[str, Any]:
        # DSH loads a Cordis module from the configured product root. Its
        # registration format has no command or per-hook shell handler.
        target = self._target(home, config_path)
        cfg = self._config(home, config_path)
        manifest = InstallManifest()
        report = installer._install_dsh(
            cfg,
            self._record(cfg.state_dir, None),
            target.parent,
            manifest,
        )
        record = manifest.get_host(self.host_id)
        assert record is not None
        return self._installed(cfg.state_dir, record, report, backup_dir)

    def uninstall(
        self,
        *,
        config_path: Path | None = None,
        home: Path | None = None,
        record: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        cfg = self._config(home, config_path)
        override = (
            self._target(home, config_path).parent
            if config_path is not None or home is not None
            else None
        )
        report = installer._uninstall_dsh(
            Path(cfg.state_dir),
            self._record(cfg.state_dir, record),
            override,
            InstallManifest(),
        )
        return self._uninstalled(cfg.state_dir, report)

    def verify(
        self,
        *,
        config_path: Path | None = None,
        home: Path | None = None,
    ) -> HostInstallStatus:
        target = self._target(home, config_path)
        cfg = self._config(home, config_path)
        entry = installer.dsh_plugin_entry_path(cfg.repo_root)
        exists = target.exists()
        installed = False
        warnings = []
        if exists:
            try:
                data = installer._parse_patch_list(installer._read_text_lossless(target), target)
            except (ValueError, OSError, UnicodeDecodeError):
                warnings.append("dsh_cordis_patch_invalid")
            else:
                installed = installer._dsh_contains(data, entry.as_posix())
        entry_exists = entry.is_file()
        python_exists = Path(cfg.python_exe).is_file()
        if not entry_exists:
            warnings.append("dsh_plugin_entry_missing")
        errors = tuple(warnings) + (() if python_exists else ("dsh_python_exe_missing",))
        return self._status(
            home,
            target,
            installed,
            {
                "exists": exists,
                "plugin_id": installer.DSH_PLUGIN_ID,
                "plugin_entry": entry.as_posix(),
                "plugin_entry_exists": entry_exists,
                "pythonpath_ready": entry_exists and python_exists,
                "warnings": warnings,
            },
            errors,
        )


class DshHostAdapter:
    host_id = "dsh"
    metadata = HOST_METADATA_TABLE[host_id]
    capabilities = metadata.capabilities

    def graph_context(self, platform: str = "win32") -> DirectGraphContext:
        return _dsh_graph_context(_graph_platform(platform))

    def create_bridge(self) -> DshOnlineBridge:
        return DshOnlineBridge()

    def normalize(self, payload: Mapping[str, Any]) -> NormalizedEvent | None:
        try:
            native = parse_dsh_event(payload)
            event_type = _EVENTS.get(native.event_name)
            if native.event_name == "agent/pre-step":
                # Pre-step has a response channel, but starts neither a
                # human prompt nor a tool call.
                event_type = "session_start"
            if event_type is None:
                return None
            event_id = _event_id(self.host_id, native.event_name, payload)
        except (TypeError, ValueError):
            return None
        prompt = None
        if (
            event_type == "user_prompt"
            and not has_dsh_delegation_marker(payload)
            and not is_dsh_synthetic_message(payload)
            and all(
                not isinstance(marker, str) or marker.strip().casefold() in {"", "human", "user"}
                for marker in (
                    native.origin,
                    native.role,
                    payload.get("origin"),
                    payload.get("source"),
                    payload.get("message_origin"),
                    payload.get("messageOrigin"),
                )
            )
        ):
            prompt = native.visible_text
        tool, arguments = _tool(native.tool_name, native.tool_input)
        output = None
        succeeded = None
        error = None
        facts: dict[str, Any] = {
            "run_id": native.run_id,
            "attempt_id": native.attempt_id,
            "step_id": native.step_id,
        }
        if event_type == "tool_post":
            output = native.tool_output
            exit_code = _extract_dsh_exit_code(native)
            pending = native.event_name == "tools/post-execute"
            if native.is_error or exit_code not in (None, 0):
                event_type, succeeded = "tool_failure", False
                error = _text(payload.get("error"))
            elif not pending:
                succeeded = True
            facts.update(
                exit_code=exit_code,
                provisional=pending,
                output_truncated=_is_dsh_multimodal_or_truncated(
                    output,
                    _tool_output_text(output),
                    native.proof_facts,
                ),
            )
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
            parent_actor_id=_text(payload.get("parent_agent_id")),
            parent_conversation_id=native.parent_session_id,
            generation=native.generation,
            turn_id=native.turn_id or None,
            tool_call_id=native.call_id,
            native_tool_name=native.tool_name or None,
            canonical_tool_name=tool,
            arguments=arguments,
            raw_arguments=native.tool_input,
            user_prompt=prompt,
            is_trusted_human_input=prompt is not None,
            assistant_text=native.visible_text if event_type == "assistant_reply" else None,
            tool_output=output,
            tool_succeeded=succeeded,
            tool_error=error,
            cwd=normalize_path_str(native.cwd),
            model_id=_text(payload.get("model")),
            transcript_path=_text(payload.get("transcript_path")),
            native_event_name=native.event_name,
            metadata=facts,
        )

    def extract_evidence(self, event: NormalizedEvent) -> ToolEvidence | None:
        return _tool_evidence(self.host_id, event)

    def render(self, event: NormalizedEvent, decision: CoreDecision) -> HookResponse:
        if event.host != self.host_id:
            return neutral_hook_response()
        if event.native_event_name == "tools/pre-execute":
            if decision.action != "deny_pre":
                return HookResponse(payload={"decision": "allow"})
            reason = (
                _text(decision.agent_text)
                or _text(decision.user_text)
                or _text(decision.reason_code)
                or "The online governor denied this call."
            )
            payload = {"decision": "deny", "reason": reason}
            validate_dsh_output(payload)
            return _hook_response(payload, decision)
        if event.native_event_name == "agent/pre-step" and decision.action == "inject_context":
            message = _text(decision.context) or _text(decision.agent_text)
            lease = _text(decision.metadata.get("lease"))
            if message and lease and len(decision.delivery_ids) == 1 and decision.delivery_ids[0]:
                payload = {
                    "additionalContexts": [message],
                    "lease": lease,
                    "delivery_id": decision.delivery_ids[0],
                }
                validate_dsh_output(payload)
                return _hook_response(payload, decision, "bridge_guidance")
        return neutral_hook_response()

    receipt_surfaces = staticmethod(_receipt_surfaces)

    def usage_reader(self) -> DshUsageReader:
        return DshUsageReader()

    def installation(self) -> DshInstallation:
        return DshInstallation()
