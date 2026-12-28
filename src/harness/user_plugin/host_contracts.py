"""Shared contracts for product host adapters, usage readers and installers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from src.engine.agent_adapters.normalized_event import NormalizedEvent, ToolEvidence
from src.harness.user_plugin.host_metadata import HostCapabilities, HostMetadata

__all__ = [
    "CoreDecision",
    "DecisionAction",
    "DeliverySurface",
    "HookResponse",
    "HostAdapter",
    "HostInstallStatus",
    "HostInstallation",
    "HostUsageSnapshot",
    "MeasurementKind",
    "UsageCoverage",
    "UsageReader",
    "neutral_hook_response",
]

DecisionAction = Literal["neutral", "deny_pre", "inject_context", "rewrite_input"]
DeliverySurface = Literal[
    "none", "stdout_json", "pre_invocation_inject", "post_tool_context", "bridge_guidance"
]
UsageCoverage = Literal["full", "partial", "missing"]
MeasurementKind = Literal["measured", "estimated", "unavailable"]


@dataclass(frozen=True)
class CoreDecision:
    """A governance decision for an adapter to render on a legal surface."""

    action: DecisionAction = "neutral"
    subtype: str | None = None
    reason_code: str | None = None
    agent_text: str | None = None
    user_text: str | None = None
    context: str | None = None
    updated_arguments: Mapping[str, Any] | None = None
    delivery_ids: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HookResponse:
    """Host-native output and the delivery IDs represented in that output."""

    payload: Mapping[str, Any] = field(default_factory=dict)
    exit_code: int = 0
    delivery_surface: DeliverySurface = "none"
    delivery_ids: tuple[str, ...] = ()
    blocked: bool = False
    injected: bool = False
    is_neutral: bool = True


@dataclass(frozen=True)
class HostUsageSnapshot:
    """Usage and measurement provenance for one native conversation."""

    host: str
    conversation_id: str
    surface: str = "cli"
    model_id: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    per_model_usage: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    usage_coverage: UsageCoverage = "missing"
    measurement_kind: MeasurementKind = "unavailable"
    pricing_confidence: Literal["exact", "estimated", "unknown"] = "unknown"
    source_path: str | None = None
    events_parsed: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HostInstallStatus:
    """Detection, registration and health evidence for one host."""

    host: str
    detected: bool
    installed: bool
    config_path: str | None = None
    healthy: bool = False
    registration_kind: str = ""
    details: Mapping[str, Any] = field(default_factory=dict)
    errors: tuple[str, ...] = ()


@runtime_checkable
class UsageReader(Protocol):
    host_id: str

    def discover_logs(
        self,
        *,
        conversation_id: str | None = None,
        transcript_path: str | None = None,
        home: Path | None = None,
    ) -> tuple[Path, ...]: ...

    def extract_usage(
        self,
        *,
        conversation_id: str,
        transcript_path: str | None = None,
        home: Path | None = None,
        baseline_offsets: Mapping[str, int] | None = None,
    ) -> HostUsageSnapshot: ...


@runtime_checkable
class HostInstallation(Protocol):
    host_id: str

    def default_config_path(self, home: Path | None = None) -> Path: ...

    def detect(self, home: Path | None = None) -> bool: ...

    def install(
        self,
        *,
        hook_command: str,
        config_path: Path | None = None,
        home: Path | None = None,
        backup_dir: Path | None = None,
    ) -> dict[str, Any]: ...

    def uninstall(
        self,
        *,
        config_path: Path | None = None,
        home: Path | None = None,
        record: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    def verify(
        self, *, config_path: Path | None = None, home: Path | None = None
    ) -> HostInstallStatus: ...


@runtime_checkable
class HostAdapter(Protocol):
    host_id: str
    metadata: HostMetadata
    capabilities: HostCapabilities

    def normalize(self, payload: Mapping[str, Any]) -> NormalizedEvent | None: ...

    def graph_context(self, platform: str = "win32") -> Any: ...

    def create_bridge(self) -> Any: ...

    def extract_evidence(self, event: NormalizedEvent) -> ToolEvidence | None: ...

    def render(self, event: NormalizedEvent, decision: CoreDecision) -> HookResponse: ...

    def receipt_surfaces(self, response: HookResponse) -> tuple[DeliverySurface, ...]: ...

    def usage_reader(self) -> UsageReader: ...

    def installation(self) -> HostInstallation: ...


def neutral_hook_response() -> HookResponse:
    """Return a neutral response with an empty payload and no delivery."""
    return HookResponse()
