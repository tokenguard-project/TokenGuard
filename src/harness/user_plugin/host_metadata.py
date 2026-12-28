"""Product host contracts for installers, hook clients and adapter registration.

This module uses only the standard library and can also be imported directly
by a hook script in isolated Python.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

__all__ = [
    "HOST_METADATA_TABLE",
    "PRODUCT_HOSTS",
    "HostCapabilities",
    "HostMetadata",
    "default_host_config_path",
    "detect_installed_hosts",
    "get_host_metadata",
    "is_supported_product_host",
]

PRODUCT_HOSTS: Final[tuple[str, ...]] = ("claude", "codex", "dsh", "antigravity", "cursor")


@dataclass(frozen=True)
class HostCapabilities:
    """Hook operations and observable evidence exposed by a product host.

    Injection adds context while preserving the original tool output.
    Observation fields describe the evidence the host can supply. A
    model-visible receipt requires evidence that the model saw the payload.
    The active governance policy decides which advertised operations to use.
    """

    can_deny_pre: bool
    can_rewrite_input: bool
    can_inject_pre_invocation: bool
    can_inject_post_tool: bool
    can_observe_tool_result: bool
    can_observe_tool_error: bool
    can_observe_usage: bool
    has_stable_tool_call_id: bool
    has_subagent_lifecycle: bool
    has_model_visible_receipt: bool
    supports_written_retry_release: bool
    supports_whole_step_codex_bypass: bool = False

    def to_native_binding_dict(self) -> dict[str, bool]:
        """Map to native capability names. Pass enabled keys to ``Binding``."""
        return {
            "pre_tool_deny": self.can_deny_pre,
            "prompt_context": self.can_inject_pre_invocation or self.can_inject_post_tool,
            "model_visible": self.has_model_visible_receipt,
            "written_retry_release": self.supports_written_retry_release,
            "whole_step_codex_bypass": self.supports_whole_step_codex_bypass,
        }


@dataclass(frozen=True)
class HostMetadata:
    """Default registration, capabilities and judge candidates for one host.

    ``hook_events`` lists the events registered by the product integration.
    ``default_config_relpath`` is relative to the user's home directory.
    The CLI and API key fields list executable and environment variable names
    in preference order. Model aliases are resolved by the judge router.
    """

    host_id: str
    display_name: str
    surfaces: tuple[str, ...]
    hook_events: tuple[str, ...]
    default_config_relpath: str
    registration_kind: Literal[
        "claude_settings",
        "codex_hooks",
        "dsh_cordis",
        "antigravity_named_hook",
        "cursor_v1_hooks",
    ]
    capabilities: HostCapabilities
    native_cli_candidates: tuple[str, ...]
    default_cheap_model: str
    env_api_key_candidates: tuple[str, ...]


HOST_METADATA_TABLE: Final[Mapping[str, HostMetadata]] = MappingProxyType(
    {
        "claude": HostMetadata(
            host_id="claude",
            display_name="Claude Code",
            surfaces=("cli", "desktop"),
            hook_events=(
                "PreToolUse",
                "PostToolUse",
                "PostToolUseFailure",
                "UserPromptSubmit",
                "PostCompact",
                "Stop",
                "SubagentStart",
                "SubagentStop",
                "TeammateIdle",
                "TaskCompleted",
            ),
            default_config_relpath=".claude/settings.json",
            registration_kind="claude_settings",
            capabilities=HostCapabilities(
                can_deny_pre=True,
                can_rewrite_input=True,
                can_inject_pre_invocation=True,
                can_inject_post_tool=True,
                can_observe_tool_result=True,
                can_observe_tool_error=True,
                can_observe_usage=True,
                has_stable_tool_call_id=True,
                has_subagent_lifecycle=True,
                has_model_visible_receipt=False,
                supports_written_retry_release=True,
            ),
            native_cli_candidates=("claude",),
            default_cheap_model="haiku",
            env_api_key_candidates=("ANTHROPIC_API_KEY",),
        ),
        "codex": HostMetadata(
            host_id="codex",
            display_name="Codex",
            surfaces=("cli", "desktop", "ide"),
            hook_events=(
                "PreToolUse",
                "PostToolUse",
                "UserPromptSubmit",
                "PostCompact",
                "SessionStart",
                "Stop",
            ),
            default_config_relpath=".codex/hooks.json",
            registration_kind="codex_hooks",
            capabilities=HostCapabilities(
                can_deny_pre=True,
                can_rewrite_input=True,
                can_inject_pre_invocation=False,
                can_inject_post_tool=True,
                can_observe_tool_result=True,
                can_observe_tool_error=True,
                can_observe_usage=True,
                has_stable_tool_call_id=True,
                has_subagent_lifecycle=True,
                has_model_visible_receipt=False,
                supports_written_retry_release=True,
                supports_whole_step_codex_bypass=True,
            ),
            native_cli_candidates=("codex",),
            default_cheap_model="auto-cheap",
            env_api_key_candidates=("OPENAI_API_KEY",),
        ),
        "dsh": HostMetadata(
            host_id="dsh",
            display_name="DeepSeek Harness",
            surfaces=("cli",),
            hook_events=(
                "tools/pre-execute",
                "tools/post-execute",
                "tools/result",
                "agent/pre-step",
                "llm/stream",
                "session/event",
            ),
            default_config_relpath=".dsh/cordis.patch.yml",
            registration_kind="dsh_cordis",
            capabilities=HostCapabilities(
                can_deny_pre=True,
                can_rewrite_input=False,
                can_inject_pre_invocation=True,
                can_inject_post_tool=False,
                can_observe_tool_result=True,
                can_observe_tool_error=True,
                can_observe_usage=True,
                has_stable_tool_call_id=True,
                has_subagent_lifecycle=True,
                has_model_visible_receipt=True,
                supports_written_retry_release=False,
            ),
            native_cli_candidates=("dsh",),
            default_cheap_model="deepseek-flash",
            env_api_key_candidates=("DEEPSEEK_API_KEY",),
        ),
        "antigravity": HostMetadata(
            host_id="antigravity",
            display_name="Antigravity",
            surfaces=("cli", "app", "ide"),
            hook_events=("SessionStart", "PreInvocation", "PreToolUse", "PostToolUse", "Stop"),
            default_config_relpath=".gemini/config/hooks.json",
            registration_kind="antigravity_named_hook",
            capabilities=HostCapabilities(
                can_deny_pre=True,
                can_rewrite_input=True,
                can_inject_pre_invocation=True,
                can_inject_post_tool=False,  # PostToolUse only supports result replacement.
                can_observe_tool_result=False,  # The original result is absent from the hook.
                can_observe_tool_error=True,
                can_observe_usage=True,
                has_stable_tool_call_id=True,
                has_subagent_lifecycle=False,
                has_model_visible_receipt=False,
                supports_written_retry_release=False,
            ),
            native_cli_candidates=("agy",),
            default_cheap_model="auto-cheap",
            env_api_key_candidates=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        ),
        "cursor": HostMetadata(
            host_id="cursor",
            display_name="Cursor",
            surfaces=("ide", "cli"),
            hook_events=(
                "sessionStart",
                "beforeSubmitPrompt",
                "preToolUse",
                "postToolUse",
                "postToolUseFailure",
                "subagentStart",
                "subagentStop",
                "stop",
                "sessionEnd",
            ),
            default_config_relpath=".cursor/hooks.json",
            registration_kind="cursor_v1_hooks",
            capabilities=HostCapabilities(
                can_deny_pre=True,
                can_rewrite_input=True,
                can_inject_pre_invocation=False,
                can_inject_post_tool=True,
                can_observe_tool_result=True,
                can_observe_tool_error=True,
                can_observe_usage=False,  # The observed transcript supports estimates only.
                has_stable_tool_call_id=True,
                has_subagent_lifecycle=True,
                has_model_visible_receipt=False,
                supports_written_retry_release=False,
            ),
            native_cli_candidates=("agent", "cursor-agent"),
            default_cheap_model="auto-cheap",
            env_api_key_candidates=(),
        ),
    }
)


def get_host_metadata(host: str) -> HostMetadata:
    """Look up a canonical product host ID, raising ``KeyError`` if unknown."""
    return HOST_METADATA_TABLE[host]


def is_supported_product_host(host: object) -> bool:
    """Return whether the value is an exact canonical product host ID."""
    return isinstance(host, str) and host in HOST_METADATA_TABLE


def default_host_config_path(host: str, home: Path | None = None) -> Path:
    """Return the host's default global config path under the supplied home."""
    return (Path.home() if home is None else home) / get_host_metadata(host).default_config_relpath


def detect_installed_hosts(home: Path | None = None) -> tuple[str, ...]:
    """Detect host installation indicators in product order without launching hosts.

    Use PATH and host-specific home directories as evidence. Cursor's editor
    and Antigravity's application surfaces can be present without a judge CLI.
    When a home is supplied, use it for filesystem detection.
    """
    import os
    import shutil

    user_home = Path.home() if home is None else home
    search_dirs = {
        "claude": (user_home / ".claude",),
        "codex": (user_home / ".codex",),
        "dsh": (user_home / ".dsh",),
        "antigravity": tuple(
            user_home / ".gemini" / name
            for name in ("antigravity-cli", "antigravity", "antigravity-ide")
        ),
        "cursor": (user_home / ".cursor",),
    }
    if home is None:
        for host, env_name in (("codex", "CODEX_HOME"), ("dsh", "DSH_HOME")):
            override = os.environ.get(env_name)
            if override and override.strip():
                search_dirs[host] += (Path(override),)

    detected: list[str] = []
    for host in PRODUCT_HOSTS:
        candidates = get_host_metadata(host).native_cli_candidates
        if host == "cursor":
            candidates += ("cursor",)  # The editor launcher is installation evidence.
        if (
            any(shutil.which(name) is not None for name in candidates)
            or any(directory.is_dir() for directory in search_dirs[host])
            or default_host_config_path(host, user_home).is_file()
        ):
            detected.append(host)
    return tuple(detected)
