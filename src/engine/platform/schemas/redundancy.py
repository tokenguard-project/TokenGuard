"""Client-facing schemas for session redundancy analysis and cleanup."""

from __future__ import annotations

import dataclasses
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _default_bash_path() -> str:
    if os.name == "nt":
        return "C:/Program Files/Git/bin/bash.exe"
    resolved = shutil.which("bash")
    if resolved and Path(resolved).is_absolute():
        return resolved
    return "/bin/bash"


def _require_non_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


def _deduplicate_ids(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        _require_non_blank(value)
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _dataclass_to_dict(value: object) -> object:
    """Recursively convert frozen service dataclasses into plain dicts.

    The API layer returns service dataclasses validated against these
    response models; nested payloads are plain dicts so no per-item
    response models are needed.
    """
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    if isinstance(value, (list, tuple)):
        return [_dataclass_to_dict(item) for item in value]
    return value


class _RedundancyModel(BaseModel):
    model_config = ConfigDict(extra="forbid", from_attributes=True)


class FindingSelectionRequest(_RedundancyModel):
    """The current-state process route's selection: explicit legacy only.

    ``PROCESS_KILL`` exists only on the legacy profile, so the wire contract
    pins ``adapter_variant`` to ``legacy`` and requires the policy revision
    the kill plans (and later confirmations) are frozen under.  ``modern``
    values, a blank revision or missing fields are 422s before any service
    or process I/O runs.
    """

    finding_ids: list[str] = Field(min_length=1)
    adapter_variant: Literal["legacy"]
    policy_revision: str

    @field_validator("finding_ids")
    @classmethod
    def normalize_finding_ids(cls, value: list[str]) -> list[str]:
        return _deduplicate_ids(value)

    @field_validator("policy_revision")
    @classmethod
    def validate_policy_revision(cls, value: str) -> str:
        return _require_non_blank(value)


class ExecutePreviewRequest(_RedundancyModel):
    preview_id: str = Field(min_length=1)

    @field_validator("preview_id")
    @classmethod
    def validate_preview_id(cls, value: str) -> str:
        return _require_non_blank(value)


_ALLOWED_CONSTRAINT_CATEGORIES = ("irrelevant_read", "idle_loop", "goal_inflation")


class CarrierOptions(_RedundancyModel):
    """Per-carrier switches for the Claude launch bundle (a1/o2/b2)."""

    a1: bool = True
    o2: bool = False
    b2: bool = False


class RuntimeOptions(_RedundancyModel):
    """Claude-side runtime facts the supervised MCP server needs."""

    session_id: str
    working_directory: str
    bash_path: str = Field(default_factory=_default_bash_path)
    # Balance followup (stages 2/3): operator-set, never a model tool field.
    # observe/guide need an absolute session-scoped state file path.
    balance_followup: Literal["off", "observe", "guide"] = "off"
    followup_state_path: str | None = None
    # Stage-1 safety gate on the modern a1/b2 carriers: operator-set, off
    # leaves every compiled byte unchanged.
    safety_gate: Literal["off", "observe", "apply"] = "off"

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, value: str) -> str:
        return _require_non_blank(value)

    @field_validator("working_directory", "bash_path")
    @classmethod
    def validate_absolute_path(cls, value: str) -> str:
        if not value.strip() or not Path(value).is_absolute():
            raise ValueError("must be an absolute path")
        return value

    @model_validator(mode="after")
    def validate_followup(self) -> RuntimeOptions:
        path = self.followup_state_path
        if self.balance_followup == "off":
            if path is not None:
                raise ValueError("followup_state_path requires balance_followup")
            return self
        if path is None or not path.strip() or not Path(path).is_absolute():
            raise ValueError("balance_followup requires an absolute followup_state_path")
        return self


class HookOptions(_RedundancyModel):
    """Optional balance-hook options forwarded to the hook runner argv."""

    balance_batch2_mode: Literal["shadow", "enforce"] | None = None
    balance_identity: Literal["strict", "core", "effective"] | None = None
    balance_readonly_head: list[str] = Field(default_factory=list)


class CompileConstraintsRequest(_RedundancyModel):
    """Compile request that accepts finding and/or category selection.

    Not a ``FindingSelectionRequest`` any more: category-only selection lets
    an evaluation cell compile its launch bundle before any OTel signal (and
    therefore any finding row) exists.
    """

    level: Literal["L1", "L2", "L3", "L4", "L5"]
    finding_ids: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    # Optional on the wire so the endpoint — not a Pydantic default — owns the
    # explicit-field contract: the compile ENDPOINT demands both fields for
    # every Claude request and answers 422 otherwise.
    adapter_variant: Literal["modern", "legacy"] | None = None
    policy_revision: str | None = None
    carriers: CarrierOptions = Field(default_factory=CarrierOptions)
    runtime: RuntimeOptions | None = None
    audit_dir: str | None = None
    hook_options: HookOptions | None = None

    @field_validator("finding_ids")
    @classmethod
    def normalize_finding_ids(cls, value: list[str]) -> list[str]:
        return _deduplicate_ids(value)

    @field_validator("categories")
    @classmethod
    def normalize_categories(cls, value: list[str]) -> list[str]:
        result: list[str] = []
        for item in value:
            _require_non_blank(item)
            if item not in _ALLOWED_CONSTRAINT_CATEGORIES:
                raise ValueError(
                    f"category must be one of {_ALLOWED_CONSTRAINT_CATEGORIES}"
                )
            if item not in result:
                result.append(item)
        return result

    @field_validator("audit_dir")
    @classmethod
    def validate_audit_dir(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip() or not Path(value).is_absolute():
            raise ValueError("audit_dir must be an absolute path")
        return value

    @model_validator(mode="after")
    def validate_selection_and_carriers(self) -> CompileConstraintsRequest:
        if not (self.carriers.a1 or self.carriers.o2 or self.carriers.b2):
            raise ValueError("at least one carrier must be enabled")
        if self.adapter_variant is None and (
            (self.carriers.a1 or self.carriers.o2)
            and not self.finding_ids
            and not self.categories
        ):
            # Native-direct only: a Claude compile gets its precise
            # CLAUDE_MODERN_FINDINGS_REQUIRED answer from the endpoint.
            raise ValueError(
                "finding_ids or categories is required when a1 or o2 is enabled"
            )
        if self.carriers.b2 and self.runtime is None:
            raise ValueError("runtime is required when b2 is enabled")
        if self.runtime is not None and self.runtime.balance_followup != "off":
            if self.adapter_variant != "modern":
                raise ValueError("balance_followup requires the modern Claude route")
            if not (self.carriers.a1 or self.carriers.b2):
                raise ValueError("balance_followup requires the a1 or b2 carrier")
        if (
            self.runtime is not None
            and self.runtime.safety_gate != "off"
            and self.adapter_variant != "modern"
        ):
            raise ValueError("safety_gate requires the modern Claude route")
        return self


class ClientCategorySpanSummaryResponse(_RedundancyModel):
    category: str
    category_label: str
    span_count: int = Field(ge=0)
    finding_count: int = Field(ge=0)


class ClientSpanCompositionResponse(_RedundancyModel):
    key: str
    label: str
    span_count: int = Field(ge=0)


class ClientSpanSummaryResponse(_RedundancyModel):
    total_span_count: int = Field(ge=0)
    normal_span_count: int = Field(ge=0)
    redundant_span_count: int = Field(ge=0)
    utilization_score: int | None = Field(default=None, ge=0, le=100)
    unbound_finding_count: int = Field(ge=0)
    unmatched_finding_span_count: int = Field(ge=0)
    category_filters: list[ClientCategorySpanSummaryResponse]
    composition: list[ClientSpanCompositionResponse]


class ClientCurrentExecutionResponse(_RedundancyModel):
    status: Literal[
        "running_external",
        "not_running",
        "constrain_only",
        "unavailable",
        "ambiguous",
    ]
    reason_code: str
    process_count: int = Field(ge=0)
    can_kill_now: bool
    observed_at: datetime | None = None

    @model_validator(mode="after")
    def validate_kill_authority(self) -> ClientCurrentExecutionResponse:
        expected = self.status == "running_external" and self.process_count > 0
        if self.can_kill_now != expected:
            raise ValueError("can_kill_now must match a running external process")
        return self


class ClientSessionStateResponse(_RedundancyModel):
    session_id: str
    analysis: dict[str, Any]
    findings: list[dict[str, Any]] = Field(default_factory=list)
    constraint_suggestions: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("analysis", "findings", "constraint_suggestions", mode="before")
    @classmethod
    def _coerce_dataclass_payloads(cls, value: object) -> object:
        return _dataclass_to_dict(value)

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, value: str) -> str:
        return _require_non_blank(value)


class ClientPreviewResponse(_RedundancyModel):
    preview_id: str | None = None
    session_id: str
    expires_at: datetime | None = None
    items: list[dict[str, Any]] = Field(default_factory=list)
    executable_count: int = Field(default=0, ge=0)
    non_executable_count: int = Field(default=0, ge=0)

    @field_validator("items", mode="before")
    @classmethod
    def _coerce_preview_items(cls, value: object) -> object:
        return _dataclass_to_dict(value)

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, value: str) -> str:
        return _require_non_blank(value)

    @model_validator(mode="after")
    def validate_ticket_presence(self) -> ClientPreviewResponse:
        actual_executable = sum(bool(item.get("executable")) for item in self.items)
        if self.executable_count != actual_executable:
            raise ValueError("executable_count must match items")
        if self.non_executable_count != len(self.items) - actual_executable:
            raise ValueError("non_executable_count must match items")
        has_ticket = self.preview_id is not None
        has_executable_items = self.executable_count > 0
        if has_ticket != has_executable_items:
            raise ValueError("preview_id must match executable item count")
        if has_ticket and not self.preview_id.strip():
            raise ValueError("preview_id must not be blank")
        if has_ticket != (self.expires_at is not None):
            raise ValueError("expires_at must match preview_id")
        return self


class ClientExecutionReportResponse(_RedundancyModel):
    preview_id: str
    status: Literal["complete", "partial"]
    items: list[dict[str, Any]] = Field(default_factory=list)
    killed_count: int = Field(default=0, ge=0)
    skipped_count: int = Field(default=0, ge=0)
    no_longer_redundant_count: int = Field(default=0, ge=0)
    undecidable_count: int = Field(default=0, ge=0)
    failed_count: int = Field(default=0, ge=0)

    @field_validator("items", mode="before")
    @classmethod
    def _coerce_execution_items(cls, value: object) -> object:
        items = _dataclass_to_dict(value)
        if isinstance(items, list):
            # Match the previous strict response shape: mechanism and
            # agent_contract never crossed this API boundary.
            declared = ("finding_id", "status", "reason_code", "message")
            return [
                {key: item[key] for key in declared if key in item}
                for item in items
                if isinstance(item, dict)
            ]
        return items

    @field_validator("preview_id")
    @classmethod
    def validate_preview_id(cls, value: str) -> str:
        return _require_non_blank(value)

    @model_validator(mode="after")
    def validate_counts(self) -> ClientExecutionReportResponse:
        actual = {
            "killed": 0,
            "skipped": 0,
            "no_longer_redundant": 0,
            "undecidable": 0,
            "failed": 0,
        }
        for item in self.items:
            status = item.get("status")
            if status == "killed":
                actual["killed"] += 1
            elif status in {"skipped_not_running", "skipped_constrain_only"}:
                actual["skipped"] += 1
            elif status == "no_longer_redundant":
                actual["no_longer_redundant"] += 1
            elif status == "undecidable":
                actual["undecidable"] += 1
            else:
                actual["failed"] += 1
        expected = {
            "killed": self.killed_count,
            "skipped": self.skipped_count,
            "no_longer_redundant": self.no_longer_redundant_count,
            "undecidable": self.undecidable_count,
            "failed": self.failed_count,
        }
        if actual != expected:
            raise ValueError("execution counts must match items")
        return self


class _ClientConstraintBundleResponseBase(_RedundancyModel):
    deployment_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_session_id: str
    level: Literal["L1", "L2", "L3", "L4", "L5"]
    selected_finding_ids: list[str] = Field(min_length=1)
    prompt_text: str
    session_scoped: bool
    status: Literal["compiled"]

    @field_validator("source_session_id")
    @classmethod
    def validate_source_session_id(cls, value: str) -> str:
        return _require_non_blank(value)

    @field_validator("selected_finding_ids")
    @classmethod
    def normalize_selected_finding_ids(cls, value: list[str]) -> list[str]:
        return _deduplicate_ids(value)


class ClientClaudeLaunchBundleResponse(_ClientConstraintBundleResponseBase):
    """The v3 launch bundle: every carrier switch the Claude host consumes."""

    artifact_schema_version: Literal[3] = 3
    selected_finding_ids: list[str] = Field(default_factory=list)
    adapter_variant: Literal["modern", "legacy"]
    policy_revision: str
    delivery_receipt_ids: list[str] = Field(min_length=1)
    settings_json: dict[str, Any]
    hook_runner_argv: list[str]
    pattern_summary: list[str] = Field(default_factory=list)
    skill_actions: list[str] = Field(default_factory=list)
    mcp_config_json: dict[str, Any] = Field(default_factory=dict)
    supervised_mode: Literal["off", "voluntary", "forced"] = "off"
    carriers: dict[str, bool]
    canonical_json: str

    @field_validator("carriers")
    @classmethod
    def validate_carriers_keys(cls, value: dict[str, bool]) -> dict[str, bool]:
        if set(value) != {"a1", "o2", "b2"}:
            raise ValueError("carriers must have exactly the keys a1, o2, b2")
        return value


ClientConstraintBundleResponse = ClientClaudeLaunchBundleResponse


__all__ = [
    "CarrierOptions",
    "ClientCategorySpanSummaryResponse",
    "ClientConstraintBundleResponse",
    "ClientClaudeLaunchBundleResponse",
    "ClientCurrentExecutionResponse",
    "ClientExecutionReportResponse",
    "ClientPreviewResponse",
    "ClientSessionStateResponse",
    "ClientSpanCompositionResponse",
    "ClientSpanSummaryResponse",
    "CompileConstraintsRequest",
    "ExecutePreviewRequest",
    "FindingSelectionRequest",
    "HookOptions",
    "RuntimeOptions",
]
