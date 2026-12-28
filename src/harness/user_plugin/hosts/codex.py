"""Codex adapter backed by the existing hook, usage and installer code."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.engine.agent_adapters.claude_online import _extract_exit_code
from src.engine.agent_adapters.codex import (
    CodexOnlineHookBridge,
    canonical_hook_tool,
    parse_codex_hook_payload,
    render_codex_hook_output,
    to_post_result_event,
    validate_codex_0160_output,
)
from src.engine.agent_adapters.dsh import has_dsh_delegation_marker, is_dsh_synthetic_message
from src.engine.agent_adapters.normalized_event import (
    NormalizedEvent,
    ToolEvidence,
    normalize_path_str,
)
from src.engine.modeling.graph.direct_agent import DirectGraphContext
from src.engine.modeling.observation.formats import codex_exec_single_call
from src.harness.user_plugin import installer, usage
from src.harness.user_plugin.config import HostInstallRecord, InstallManifest
from src.harness.user_plugin.host_contracts import (
    CoreDecision,
    HookResponse,
    HostInstallStatus,
    HostUsageSnapshot,
    neutral_hook_response,
)
from src.harness.user_plugin.host_metadata import HOST_METADATA_TABLE
from src.harness.user_plugin.hosts.claude import (
    _HOOK_EVENTS,
    _event_id,
    _graph_platform,
    _hook_decision,
    _hook_response,
    _LegacyInstallation,
    _receipt_surfaces,
    _rewrite_payload,
    _text,
    _tool,
    _tool_evidence,
    _usage_snapshot,
)
from src.harness.user_plugin.policy import _codex_graph_context

__all__ = ["CodexUsageReader", "CodexInstallation", "CodexHostAdapter"]


class CodexUsageReader:
    host_id = "codex"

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
            else usage.find_codex_session_log(
                conversation_id or "", home / ".codex" if home else None
            )
        )
        return (target,) if target is not None and target.is_file() else ()

    def extract_usage(
        self,
        *,
        conversation_id: str,
        transcript_path: str | None = None,
        home: Path | None = None,
        baseline_offsets: Mapping[str, int] | None = None,
    ) -> HostUsageSnapshot:
        root = home / ".codex" if home is not None else None
        return _usage_snapshot(
            self.host_id, conversation_id, transcript_path, root, baseline_offsets
        )


class CodexInstallation(_LegacyInstallation):
    host_id = "codex"

    def default_config_path(self, home: Path | None = None) -> Path:
        if home is None:
            return installer._default_codex_home() / "hooks.json"
        return super().default_config_path(home)

    def _target(self, home: Path | None, config_path: Path | None) -> Path:
        target = (
            config_path.expanduser() if config_path is not None else self.default_config_path(home)
        )
        if target.name != "hooks.json":
            raise ValueError("Codex hook registration requires hooks.json")
        return target

    def install(
        self,
        *,
        hook_command: str,
        config_path: Path | None = None,
        home: Path | None = None,
        backup_dir: Path | None = None,
    ) -> dict[str, Any]:
        if not hook_command.strip():
            raise ValueError("A Codex hook command is required")
        target = self._target(home, config_path)
        cfg = self._config(home, config_path)
        previous = self._record(cfg.state_dir, None)
        native_command = installer.build_codex_hook_command(
            cfg.python_exe,
            installer.hook_client_path_for(cfg.repo_root),
            cfg.state_dir,
        )
        if hook_command == native_command:
            manifest = InstallManifest()
            report = installer._install_codex(cfg, previous, target.parent, manifest, force=False)
            record = manifest.get_host(self.host_id)
            assert record is not None
        else:
            # The legacy entry point constructs its own command. Use its JSON
            # merger and TOML editor directly for an explicit caller command.
            config_toml = target.with_name("config.toml")
            merged = installer._install_json_hooks(
                target,
                hook_command,
                previous,
                events=installer.CODEX_HOOK_EVENTS,
                host=self.host_id,
            )
            backups = merged["backup_paths"]
            enabled, changed, warnings = installer._install_codex_config(
                config_toml,
                force=False,
                backups=backups,
            )
            entries = list(merged["installed_entries"])
            if previous and installer._record_matches_target(previous, target, self.host_id):
                entries.extend(
                    entry
                    for entry in previous.installed_entries
                    if isinstance(entry, Mapping)
                    and entry.get("kind") == installer._CODEX_TRUST_ENTRY_KIND
                )
            record = HostInstallRecord(
                host=self.host_id,
                config_paths=(str(target), str(config_toml)),
                backup_paths=backups,
                installed_entries=entries,
                version=installer.INSTALLER_VERSION,
            )
            report = {
                "host": self.host_id,
                "ok": True,
                "installed": True,
                "changed": merged["changed"] or changed,
                "config_path": str(target),
                "codex_config_path": str(config_toml),
                "backup_paths": backups,
                "command": hook_command,
                "events": list(installer.CODEX_HOOK_EVENTS),
                "features_hooks_enabled": enabled,
                "warnings": warnings,
                "trust_notice": installer.CODEX_TRUST_NOTICE,
            }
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
        report = installer._uninstall_codex(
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
        default_command = installer.build_codex_hook_command(
            cfg.python_exe,
            installer.hook_client_path_for(cfg.repo_root),
            cfg.state_dir,
        )
        command = self._registered_command(cfg.state_dir, target, default_command)
        exists, missing, warnings = installer._verify_json_hooks(
            target,
            command,
            "codex_hooks_invalid",
            events=installer.CODEX_HOOK_EVENTS,
        )
        config_toml = target.with_name("config.toml")
        enabled: bool | None = None
        if config_toml.is_file():
            try:
                features = tomllib.loads(installer._read_text_lossless(config_toml)).get("features")
            except (tomllib.TOMLDecodeError, OSError, UnicodeDecodeError):
                warnings.append("codex_config_invalid")
            else:
                if isinstance(features, Mapping) and isinstance(features.get("hooks"), bool):
                    enabled = features["hooks"]
        if enabled is False:
            warnings.append("codex_hooks_explicitly_disabled")
        clients = installer._detect_codex_clients()
        trust = installer._inspect_codex_hook_trust(
            target.parent,
            command,
            clients=clients,
            state_dir=cfg.state_dir,
        )
        if trust.get("status") in {"untrusted", "modified"}:
            warnings.append("codex_hooks_untrusted")
        errors = tuple(warnings)
        if clients.get("desktop_installed"):
            warnings.append("codex_desktop_restart_recommended")
        return self._status(
            home,
            target,
            exists and not missing,
            {
                "exists": exists,
                "missing_events": missing,
                "command": command,
                "codex_config_path": str(config_toml),
                "features_hooks_enabled": enabled,
                "codex_clients": clients,
                "hook_trust_status": trust.get("status", "unknown"),
                "untrusted_hook_keys": trust.get("untrusted_hook_keys", []),
                "trust_notice": installer.CODEX_TRUST_NOTICE,
                "warnings": warnings,
            },
            errors,
        )


class CodexHostAdapter:
    host_id = "codex"
    metadata = HOST_METADATA_TABLE[host_id]
    capabilities = metadata.capabilities

    def graph_context(self, platform: str = "win32") -> DirectGraphContext:
        return _codex_graph_context(_graph_platform(platform))

    def create_bridge(self) -> CodexOnlineHookBridge:
        return CodexOnlineHookBridge()

    def normalize(self, payload: Mapping[str, Any]) -> NormalizedEvent | None:
        try:
            native = parse_codex_hook_payload(payload)
            event_type = _HOOK_EVENTS.get(native.hook_event_name)
            if event_type is None:
                return None
            event_id = _event_id(self.host_id, native.hook_event_name, payload)
        except (TypeError, ValueError):
            return None
        prompt = None
        if event_type == "user_prompt" and not (
            has_dsh_delegation_marker(payload) or is_dsh_synthetic_message(payload)
        ):
            for field in ("prompt", "user_prompt", "text"):
                if (prompt := _text(native.references.get(field))) is not None:
                    break
        raw = native.tool_input if isinstance(native.tool_input, Mapping) else {}
        name, args = canonical_hook_tool(native.tool_name, raw)
        if name.casefold() == "exec":
            code = raw.get("code") if isinstance(native.tool_input, Mapping) else native.tool_input
            if (inner := codex_exec_single_call(code)) is not None:
                name, arguments = inner
                args.update(arguments)
        tool, arguments = _tool(name, args)
        output = None
        error = None
        succeeded = None
        facts: dict[str, Any] = {}
        if native.tool_name and not isinstance(native.tool_input, Mapping):
            facts["native_tool_input"] = native.tool_input
        if event_type == "tool_post":
            post = to_post_result_event(native, seq=0)
            exit_code = _extract_exit_code(native.tool_response)
            succeeded = post.status == "success" and exit_code in (None, 0)
            if post.status != "denied":
                output = native.tool_response
            if not succeeded:
                event_type = "tool_failure"
                error = _text(payload.get("error"))
                if error is None and isinstance(native.tool_response, Mapping):
                    error = _text(native.tool_response.get("error"))
            facts.update(
                result_status=post.result_status,
                exit_code=exit_code,
                output_truncated=post.result_status == "truncated",
            )
        parent = _text(native.references.get("parent_session_id"))
        subagent = _text(native.references.get("subagent_id"))
        return NormalizedEvent(
            host=self.host_id,
            event_type=event_type,
            event_id=event_id,
            conversation_id=native.session_id,
            root_session_id=_text(payload.get("root_session_id")) or parent or native.session_id,
            actor_id=native.agent or subagent or "main",
            parent_actor_id=_text(payload.get("parent_agent_id")),
            parent_conversation_id=parent,
            turn_id=_text(payload.get("turn_id")),
            tool_call_id=native.call_id,
            native_tool_name=native.tool_name or None,
            canonical_tool_name=tool,
            arguments=arguments,
            raw_arguments=raw,
            user_prompt=prompt,
            is_trusted_human_input=prompt is not None,
            assistant_text=native.last_assistant_message,
            tool_output=output,
            tool_succeeded=succeeded,
            tool_error=error,
            cwd=normalize_path_str(native.cwd),
            model_id=native.model,
            transcript_path=_text(payload.get("transcript_path")),
            subagent_id=subagent,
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
            payload = _rewrite_payload(event, decision)
            if payload:
                validate_codex_0160_output(payload, hook_event_name=name)
            return _hook_response(payload, decision)
        if name not in {"PreToolUse", "PostToolUse", "Stop"}:
            return neutral_hook_response()
        if decision.action == "deny_pre" and name != "PreToolUse":
            return neutral_hook_response()
        payload = render_codex_hook_output(_hook_decision(event, decision), hook_event_name=name)
        return _hook_response(
            payload,
            decision,
            "post_tool_context" if name == "PostToolUse" else "stdout_json",
        )

    receipt_surfaces = staticmethod(_receipt_surfaces)

    def usage_reader(self) -> CodexUsageReader:
        return CodexUsageReader()

    def installation(self) -> CodexInstallation:
        return CodexInstallation()
