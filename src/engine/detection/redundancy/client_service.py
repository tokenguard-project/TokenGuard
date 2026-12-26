"""Application adapter for persisted redundancy analysis state.

This module owns the history-analysis lifecycle exposed to the future client
API.  Current-state preview, execution, and constraint compilation are added
by later plan tasks; this increment only orchestrates analysis and readback.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Mapping, Sequence

from sqlalchemy.engine.url import make_url
from sqlalchemy.orm import Session as DBSession

from src.engine.agent_adapters.claude import (
    ClaudeAdapterError,
    ClaudePlanRequest,
    register_claude_route,
)
from src.engine.agent_adapters.contracts import (
    AdapterVariant,
    AgentAdapterKey,
    AgentKind,
    InterventionCapability,
    InterventionPlan,
)
from src.engine.agent_adapters.hermes import HermesAdapter
from src.engine.agent_adapters.intervention_planner import (
    InterventionPlanner,
    InterventionPlanningError,
)
from src.engine.agent_adapters.intervention_target_store import (
    InterventionTargetSource,
    InterventionTargetStore,
    InterventionTargetStoreError,
)
from src.engine.agent_adapters.openclaw import OpenClawAdapter
from src.engine.agent_adapters.registry import AgentAdapterRegistry
from src.engine.collection.ingestion.direct_agent_events import (
    SUPPORTED_DIRECT_SOURCE_KINDS,
)
from src.engine.collection.monitoring.process_identity import SessionRootBinding
from src.engine.detection.redundancy.batching import load_intent_batch_config
from src.engine.detection.redundancy.cleanup_control import (
    CLAIM_RENEWAL,
    CleanupClaim,
    CleanupControlConflict,
    CleanupControlService,
    CleanupRequestSnapshot,
    CleanupTargetSpec,
)
from src.engine.detection.redundancy.decision_cache import DecisionCacheRepository
from src.engine.detection.redundancy.incremental_locator import plan_affected_candidates
from src.engine.detection.redundancy.incremental_state import (
    GraphShadowResult,
    SessionAnalysisCache,
    SessionAnalysisCacheStore,
    guard_incremental_graph,
    load_graph_incremental_config,
    load_raw_delta,
)
from src.engine.detection.redundancy.intent import (
    INTENT_CHECKLIST_PROMPT_VERSION,
    INTENT_RECORDS_PROMPT_VERSION,
)
from src.engine.detection.redundancy.pipeline import (
    LocatorReport,
    locate_redundant_nodes,
)
from src.engine.detection.redundancy.premise_rework import scan_premise_rework
from src.engine.detection.redundancy.realtime.fact_cache import IncrementalFactCache
from src.engine.detection.redundancy.realtime.guard import (
    CurrentStateGuard,
    GuardExecutionReport,
    PreviewStaleError,
)
from src.engine.detection.redundancy.realtime.live_action_registry import (
    FindingLiveSelector,
    LiveActionRegistry,
    LiveActionTarget,
    LiveStructuralRepetition,
)
from src.engine.detection.redundancy.semantic_executor import SemanticRequestExecutor
from src.engine.detection.redundancy.structural_facts import scan_repeat_error
from src.engine.diagnosis.policies import RuntimePolicy, validate_level
from src.engine.modeling.graph.incremental import IncrementalGraphBuilder
from src.engine.platform.storage.database import database_write_lock
from src.engine.platform.storage.direct_agent_records import (
    LEGACY_READ_ONLY,
    classify_legacy_direct_record,
)
from src.engine.platform.storage.models import (
    BehaviorNodeRecord,
    CausalChainPattern,
    CausalEdgeRecord,
    Intervention,
    RedundancyAnalysisRun,
    RedundancyFindingRecord,
    SupervisedExecutionRecord,
)
from src.engine.platform.storage.models import (
    Session as SessionModel,
)
from src.harness.hooks.context_registration import render_modern_context_hook_settings
from src.harness.hooks.registration import (
    apply_followup_registration,
    apply_safety_gate_registration,
    render_followup_hook_config,
    render_modern_session_hook_config,
)
from src.harness.mcp.supervised_server import B2_STANDING_GUIDANCE
from src.harness.profile.session_profile import build_session_redundancy_profile


@dataclass(frozen=True)
class ClientTokenUsage:
    total: int | None
    input: int | None
    output: int | None
    cache_read: int | None
    cache_write: int | None


@dataclass(frozen=True)
class ClientCategorySpanSummary:
    category: str
    category_label: str
    span_count: int
    finding_count: int


@dataclass(frozen=True)
class ClientSpanComposition:
    key: str
    label: str
    span_count: int


@dataclass(frozen=True)
class ClientSpanSummary:
    total_span_count: int
    normal_span_count: int
    redundant_span_count: int
    utilization_score: int | None
    unbound_finding_count: int
    unmatched_finding_span_count: int
    category_filters: list[ClientCategorySpanSummary]
    composition: list[ClientSpanComposition]


def _empty_span_summary() -> ClientSpanSummary:
    return ClientSpanSummary(
        total_span_count=0,
        normal_span_count=0,
        redundant_span_count=0,
        utilization_score=None,
        unbound_finding_count=0,
        unmatched_finding_span_count=0,
        category_filters=[],
        composition=[],
    )


@dataclass(frozen=True)
class ClientAnalysis:
    status: str
    provider_available: bool | None
    graph_node_count: int
    graph_edge_count: int
    candidate_count: int
    finding_count: int
    undecidable_count: int
    error_code: str | None
    error_message: str | None
    last_success_at: datetime | None
    updated_at: datetime | None
    span_summary: ClientSpanSummary = field(default_factory=_empty_span_summary)
    legacy_policy_revision: str | None = None


@dataclass(frozen=True)
class ClientFinding:
    finding_id: str
    session_id: str
    node_id: str
    span_id: str | None
    display_label: str
    category: str
    decided_by: str
    rationale: str
    criteria: dict
    evidence: dict
    chain_signature: str | None
    token_usage: ClientTokenUsage
    current_execution: "ClientCurrentExecution"
    can_constrain_future: bool
    # The versioned redundancy kind (``kinds.py``) beside the category, or
    # None for a finding recorded without one.
    kind: str | None = None


@dataclass(frozen=True)
class ClientCurrentExecution:
    status: str
    reason_code: str
    process_count: int
    can_kill_now: bool
    observed_at: datetime | None

    def __post_init__(self) -> None:
        expected = self.status == "running_external" and self.process_count > 0
        if self.can_kill_now != expected:
            raise ValueError("can_kill_now violates current execution invariant")


# Tool families used ONLY to explain a non-killable finding (FIX-D3, Plan 14):
# killability is decided by process reality (a unique live external process
# under a trusted root), never by the tool name. These buckets choose the
# friendly reason code when no live external process exists.
_IN_PROCESS_TOOLS = frozenset(
    {"Edit", "Glob", "Read", "Write", "NotebookEdit", "Grep"}
)
_REMOTE_REQUEST_TOOLS = frozenset({"llm_request", "model_call", "api_request"})
# A model request reaches the graph as an ``llm_decision`` node, and the
# builder writes no ``tool_name`` onto it (only tool nodes get one), so the
# tool-name bucket above can never recognize it. Without this kind the
# session's own thinking steps fall through to ACTION_IDENTITY_MISSING —
# reported as "could not tell", when the truth is the opposite: we know
# exactly what it is and know it has no local process to terminate.
_REMOTE_REQUEST_KINDS = frozenset({"llm_decision"})


def _current_execution(status: str, reason_code: str) -> ClientCurrentExecution:
    return ClientCurrentExecution(
        status=status,
        reason_code=reason_code,
        process_count=0,
        can_kill_now=False,
        observed_at=None,
    )


@dataclass(frozen=True)
class ClientSessionState:
    session_id: str
    analysis: ClientAnalysis
    findings: list[ClientFinding]
    constraint_suggestions: list["ClientConstraintSuggestion"] = field(default_factory=list)


@dataclass(frozen=True)
class ClientConstraintSuggestion:
    suggestion_key: str
    prompt_hint: str
    triggered_finding_ids: list[str]
    recommended_level: str = "L3"


def _build_constraint_suggestions(
    session_id: str,
    patterns: Sequence[object],
    findings: Sequence[object],
) -> list[ClientConstraintSuggestion]:
    """Build sanitized hints bound to trusted, eligible findings."""
    finding_ids_by_signature: dict[str, set[str]] = {}
    for finding in findings:
        signature = str(getattr(finding, "chain_signature", "") or "").strip()
        finding_id = str(getattr(finding, "finding_id", "") or "").strip()
        if (
            getattr(finding, "session_id", None) != session_id
            or getattr(finding, "can_constrain_future", False) is not True
            or not signature
            or not finding_id
        ):
            continue
        finding_ids_by_signature.setdefault(signature, set()).add(finding_id)

    result: list[ClientConstraintSuggestion] = []
    seen: set[str] = set()
    for pattern in patterns:
        signature = str(getattr(pattern, "chain_signature", "") or "").strip()
        verdict = str(getattr(pattern, "verdict", "") or "")
        triggered_finding_ids = sorted(finding_ids_by_signature.get(signature, ()))
        if (
            not signature
            or not triggered_finding_ids
            or signature in seen
            or getattr(pattern, "enabled", True) is not True
            or verdict not in {"confirmed_redundant", "likely_redundant", "confirmed", "likely"}
            or int(getattr(pattern, "false_positive_count", 0) or 0) >= 3
        ):
            continue
        hint = str(getattr(pattern, "prompt_hint", "") or "")
        hint = re.sub(r"[\x00-\x1f\x7f]", " ", hint)
        hint = re.sub(
            r"\b(?:span|finding|node|trace)_id\s*[:=]\s*\S+",
            "",
            hint,
            flags=re.IGNORECASE,
        )
        hint = " ".join(hint.split())[:240].strip()
        if not hint:
            continue
        seen.add(signature)
        result.append(
            ClientConstraintSuggestion(
                suggestion_key=hashlib.sha256(f"{session_id}:{signature}".encode()).hexdigest(),
                prompt_hint=hint,
                triggered_finding_ids=triggered_finding_ids,
            )
        )
    return result


@dataclass(frozen=True)
class ClientPreviewItem:
    finding_id: str
    display_label: str
    action: str
    reason_path: str
    visibility: str
    process_count: int
    executable: bool
    reason_code: str
    message: str


@dataclass(frozen=True)
class ClientPreview:
    preview_id: str | None
    session_id: str
    expires_at: datetime | None
    items: list[ClientPreviewItem]
    executable_count: int
    non_executable_count: int


@dataclass(frozen=True)
class ClientExecutionItem:
    finding_id: str
    status: str
    reason_code: str
    message: str
    mechanism: str | None = None
    agent_contract: str | None = None


@dataclass(frozen=True)
class ClientExecutionReport:
    preview_id: str
    status: str
    items: list[ClientExecutionItem]
    killed_count: int
    skipped_count: int
    no_longer_redundant_count: int
    undecidable_count: int
    failed_count: int
    cleanup_request_id: str | None = None


@dataclass(frozen=True)
class ClientConstraintBundle:
    deployment_id: str
    artifact_schema_version: int
    source_session_id: str
    level: str
    selected_finding_ids: list[str]
    prompt_text: str
    settings_json: dict
    hook_runner_argv: list[str]
    pattern_summary: list[str]
    skill_actions: list[str]
    session_scoped: bool
    status: str
    canonical: dict
    canonical_json: str = ""
    carriers: dict = field(default_factory=dict)
    mcp_config_json: dict = field(default_factory=dict)
    supervised_mode: str = "off"
    delivery_state: str = "advisory"
    requires_restart: bool = False
    scope: str | None = None
    delivery_reason: str = ""
    adapter_variant: str | None = None
    policy_revision: str | None = None
    delivery_receipt_ids: list[str] = field(default_factory=list)


class RedundancyClientError(RuntimeError):
    def __init__(self, code: str, message: str, *, status_code: int = 409) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class LegacyDirectSessionReadOnlyError(RedundancyClientError):
    """A historic direct session was used for a lifecycle action it can never run."""

    def __init__(self, session_id: str) -> None:
        super().__init__(
            "LEGACY_DIRECT_SESSION_READ_ONLY",
            f"session {session_id!r} is a historic direct-agent session: it is "
            f"read-only and supports no analyze, preview, execute, cancel or "
            f"compile action",
            status_code=410,
        )
        self.status_code = 410


class _CleanupClaimBlocked(RuntimeError):
    pass


_CLEANUP_RENEW_INTERVAL_SECONDS = CLAIM_RENEWAL.total_seconds()
_CLEANUP_TERMINAL_WAIT_SECONDS = 5.0
_CLEANUP_TERMINAL_POLL_SECONDS = 0.05


class _CleanupLeaseKeeper:
    def __init__(
        self,
        bind: object,
        session_id: str,
        claims: dict[str, CleanupClaim],
        clock: Callable[[], datetime],
    ) -> None:
        self._bind = bind
        self._session_id = session_id
        self._claims = tuple(claims.values())
        self._clock = clock
        self._stop = threading.Event()
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()
        if self._error is not None:
            raise _CleanupClaimBlocked("cleanup target ownership renewal failed") from self._error

    def _run(self) -> None:
        while not self._stop.wait(_CLEANUP_RENEW_INTERVAL_SECONDS):
            try:
                with DBSession(bind=self._bind) as lease_db:
                    control = CleanupControlService(lease_db)
                    for claim in self._claims:
                        renewed = control.renew_claim(
                            self._session_id,
                            claim.target_id,
                            claim.claim_token,
                            self._clock(),
                        )
                        if renewed is None:
                            raise _CleanupClaimBlocked("cleanup target ownership was lost")
                    lease_db.commit()
            except Exception as exc:
                self._error = exc
                return


@dataclass
class _PreviewTicket:
    preview_id: str
    session_id: str
    expires_at: datetime
    created_at: datetime
    targets_by_finding_id: dict[str, LiveActionTarget]
    fingerprints_by_finding_id: dict[str, str]
    preview_items_by_finding_id: dict[str, ClientPreviewItem]
    status: str = "previewed"
    result: ClientExecutionReport | None = None
    kill_plans_by_finding_id: dict[str, InterventionPlan] = field(default_factory=dict)
    policy_revision: str | None = None


SessionAnalysisResult = ClientSessionState


# Bump this when any graph, structural, intent, checklist, or action-map
# algorithm changes.  Stale cached decisions whose algorithm_version differs
# from the current value are automatically invalidated.
# 1.2.0: findings, contributions, cached decisions and KB entries carry the
# redundancy kind; runs from 1.1.0 left it NULL, so they are re-analysed.
# 1.3.0: tool results carry a bounded output excerpt and E-r2 premise-rework
# candidates are judged by their own three questions; older runs never saw
# either, so they are re-analysed and their cached decisions do not match.
_ALGORITHM_VERSION = "1.3.0"
HERMES_GRAPH_ADAPTER_VERSION = "hermes_graph_v3"
# v3: bound tool evidence gives OpenClaw tool nodes the shared action identity,
# result excerpt/hash, outcome and duration; v2 graphs never had them.
OPENCLAW_OTEL_GRAPH_ADAPTER_VERSION = "openclaw_otel_graph_v3"


def _uses_native_diagnostics_graph(source_kind: str | None) -> bool:
    return source_kind in SUPPORTED_DIRECT_SOURCE_KINDS


_CATEGORY_LABELS = {
    "goal_inflation": "任务范围膨胀",
    "idle_loop": "空转循环",
    "irrelevant_read": "无关读取",
    "high_token_low_output": "高 Token 低产出",
}


def _build_span_summary(
    db: DBSession,
    session_id: str,
    findings: list[RedundancyFindingRecord],
) -> ClientSpanSummary:
    total_span_ids = {
        span_id
        for (span_id,) in (
            db.query(BehaviorNodeRecord.primary_span_id)
            .filter(
                BehaviorNodeRecord.session_id == session_id,
                BehaviorNodeRecord.primary_span_id.isnot(None),
            )
            .distinct()
            .all()
        )
        if span_id
    }
    if not total_span_ids:
        unbound_count = sum(row.span_id is None for row in findings)
        unmatched_count = sum(row.span_id is not None for row in findings)
        return ClientSpanSummary(
            total_span_count=0,
            normal_span_count=0,
            redundant_span_count=0,
            utilization_score=None,
            unbound_finding_count=unbound_count,
            unmatched_finding_span_count=unmatched_count,
            category_filters=[],
            composition=[],
        )

    span_categories: dict[str, set[str]] = {}
    category_span_ids: dict[str, set[str]] = {}
    category_finding_counts: dict[str, int] = {}
    unbound_count = 0
    unmatched_count = 0

    for finding in findings:
        span_id = finding.span_id
        if span_id is None:
            unbound_count += 1
            continue
        if span_id not in total_span_ids:
            unmatched_count += 1
            continue
        span_categories.setdefault(span_id, set()).add(finding.category)
        category_span_ids.setdefault(finding.category, set()).add(span_id)
        category_finding_counts[finding.category] = (
            category_finding_counts.get(finding.category, 0) + 1
        )

    redundant_span_ids = set(span_categories)
    normal_count = len(total_span_ids) - len(redundant_span_ids)
    category_filters = [
        ClientCategorySpanSummary(
            category=category,
            category_label=_CATEGORY_LABELS.get(category, category),
            span_count=len(category_span_ids[category]),
            finding_count=category_finding_counts[category],
        )
        for category in sorted(category_span_ids)
    ]

    composition_counts: dict[str, int] = {}
    for categories in span_categories.values():
        key = (
            "multiple_categories"
            if len(categories) > 1
            else next(iter(categories))
        )
        composition_counts[key] = composition_counts.get(key, 0) + 1

    composition: list[ClientSpanComposition] = []
    if normal_count:
        composition.append(
            ClientSpanComposition(
                key="normal",
                label="正常 Span",
                span_count=normal_count,
            )
        )
    for key in sorted(
        value for value in composition_counts if value != "multiple_categories"
    ):
        composition.append(
            ClientSpanComposition(
                key=key,
                label=_CATEGORY_LABELS.get(key, key),
                span_count=composition_counts[key],
            )
        )
    if composition_counts.get("multiple_categories"):
        composition.append(
            ClientSpanComposition(
                key="multiple_categories",
                label="多类冗余",
                span_count=composition_counts["multiple_categories"],
            )
        )

    total_count = len(total_span_ids)
    return ClientSpanSummary(
        total_span_count=total_count,
        normal_span_count=normal_count,
        redundant_span_count=len(redundant_span_ids),
        utilization_score=round(normal_count * 100 / total_count),
        unbound_finding_count=unbound_count,
        unmatched_finding_span_count=unmatched_count,
        category_filters=category_filters,
        composition=composition,
    )

_NON_ACTION_NODE_KINDS = frozenset({"prompt", "permission_wait"})
_EXTERNAL_HOOK_TOOLS = frozenset({"Bash", "WorkspaceBash"})
_WORKSPACE_MUTATION_TOOLS = frozenset({"Write", "Edit", "NotebookEdit", "MultiEdit"})
_SHA256_HEX = re.compile(r"[0-9a-f]{64}\Z")


def _is_actionable_finding_node(node: BehaviorNodeRecord | None) -> bool:
    return node is None or node.kind not in _NON_ACTION_NODE_KINDS


def _is_workspace_mutation_node(node: BehaviorNodeRecord) -> bool:
    if node.kind != "tool_execution" or not isinstance(node.entity_keys, dict):
        return False
    raw_name = node.entity_keys.get("tool_name")
    if not isinstance(raw_name, str):
        return False
    normalized = raw_name.rsplit("__", 1)[-1]
    return normalized in _WORKSPACE_MUTATION_TOOLS


def _normalize_selection(finding_ids: list[str]) -> list[str]:
    if not finding_ids:
        raise RedundancyClientError(
            "INVALID_FINDING_SELECTION",
            "At least one finding must be selected",
            status_code=422,
        )
    result: list[str] = []
    seen: set[str] = set()
    for finding_id in finding_ids:
        if not finding_id or not finding_id.strip():
            raise RedundancyClientError(
                "INVALID_FINDING_SELECTION",
                "Finding IDs must not be blank",
                status_code=422,
            )
        if finding_id not in seen:
            seen.add(finding_id)
            result.append(finding_id)
    return result


def _client_preview_action(action: str) -> str:
    if action == "resume":
        return "no_longer_redundant"
    if action == "not_killable":
        return "not_running"
    return action if action in {"kill", "undecidable"} else "undecidable"


def _client_visibility(visibility: str) -> str:
    return visibility if visibility in {"L1a_log", "L1b_process"} else "L1b_process"


def _preview_message(action: str, process_count: int) -> str:
    if action == "kill":
        return f"发现 {process_count} 个可安全终止的子进程"
    if action == "not_killable":
        return "没有属于当前根进程树的存活进程"
    if action == "no_longer_redundant":
        return "当前状态已不再确认冗余"
    return "当前状态无法确定，保持进程运行"


def _display_label(
    record: RedundancyFindingRecord,
    node: BehaviorNodeRecord | None,
) -> str:
    if node is not None and node.what:
        return node.what
    return _CATEGORY_LABELS.get(record.category, record.category)


def _live_target_key(target: LiveActionTarget) -> tuple[str, int, str, int, float]:
    return (
        target.session_id,
        target.root_generation,
        target.tool_use_id,
        target.anchor.pid,
        target.anchor.create_time,
    )


def _non_live_preview_item(
    record: RedundancyFindingRecord,
    node: BehaviorNodeRecord | None,
    current: ClientCurrentExecution,
) -> ClientPreviewItem:
    action = {
        "not_running": "not_running",
        "constrain_only": "constrain_only",
    }.get(current.status, "undecidable")
    return ClientPreviewItem(
        finding_id=record.id,
        display_label=_display_label(record, node),
        action=action,
        reason_path="none",
        visibility="L1b_process",
        process_count=0,
        executable=False,
        reason_code=current.reason_code,
        message=_preview_message(action, 0),
    )


def _execution_report(
    preview_id: str,
    report: GuardExecutionReport,
    preview_items_by_finding_id: dict[str, ClientPreviewItem],
    cleanup_request_id: str,
) -> ClientExecutionReport:
    items: list[ClientExecutionItem] = []
    counts = {
        "killed": 0,
        "skipped_not_running": 0,
        "skipped_constrain_only": 0,
        "no_longer_redundant": 0,
        "undecidable": 0,
        "failed": 0,
    }
    guard_ids: set[str] = set()
    for item in report.items:
        guard_ids.add(item.finding_id)
        if item.status == "failed":
            status = "failed"
        elif item.action == "kill":
            status = "killed"
        elif item.action == "not_killable":
            status = "skipped_not_running"
        elif item.action == "resume":
            status = "no_longer_redundant"
        else:
            status = "undecidable"
        counts[status] += 1
        items.append(
            ClientExecutionItem(
                finding_id=item.finding_id,
                status=status,
                reason_code={
                    "failed": "OS_TERMINATION_FAILED",
                    "killed": "LIVE_PROCESS_TERMINATED",
                    "skipped_not_running": "PROCESS_EXITED",
                    "no_longer_redundant": "NO_LONGER_REDUNDANT",
                    "undecidable": "CURRENT_STATE_UNDECIDABLE",
                }[status],
                message=_execution_message(status),
                mechanism="B1",
                agent_contract="tool_failure_with_context",
            )
        )
    for finding_id, preview_item in preview_items_by_finding_id.items():
        if finding_id in guard_ids:
            continue
        status = {
            "not_running": "skipped_not_running",
            "constrain_only": "skipped_constrain_only",
            "no_longer_redundant": "no_longer_redundant",
            "undecidable": "undecidable",
        }.get(preview_item.action, "undecidable")
        counts[status] += 1
        items.append(
            ClientExecutionItem(
                finding_id=finding_id,
                status=status,
                reason_code=preview_item.reason_code,
                message=_execution_message(status),
            )
        )
    items.sort(key=lambda item: item.finding_id)
    return ClientExecutionReport(
        preview_id=preview_id,
        status=report.status,
        items=items,
        killed_count=counts["killed"],
        skipped_count=(
            counts["skipped_not_running"] + counts["skipped_constrain_only"]
        ),
        no_longer_redundant_count=counts["no_longer_redundant"],
        undecidable_count=counts["undecidable"],
        failed_count=counts["failed"],
        cleanup_request_id=cleanup_request_id,
    )


def _execution_message(status: str) -> str:
    return {
        "killed": "当前冗余行为已终止",
        "skipped_not_running": "没有可终止的存活子进程",
        "skipped_constrain_only": "当前项仅可用于未来约束",
        "no_longer_redundant": "当前状态已不再确认冗余",
        "undecidable": "当前状态无法确定，保持进程运行",
        "failed": "当前项执行失败",
    }[status]


def _default_hook_runner_base_argv() -> tuple[str, ...]:
    if getattr(sys, "frozen", False):
        return (sys.executable,)
    repo_root = Path(__file__).resolve().parents[4]
    return (sys.executable, str(repo_root / "src" / "app" / "backend" / "run_backend.py"))


def _supervised_mcp_template(
    runner_base_argv: Sequence[str],
    db_url: str,
    runtime: object,
    *,
    source_session_id: str,
    policy_revision: str,
    finding_ids: tuple[str, ...],
    followup: tuple[str, str] | None = None,
    safety_gate: tuple[str, str] | None = None,
) -> dict[str, object]:
    """The b2 MCP config, with concrete runtime facts (no placeholders).

    Claude Code does not substitute ``${...}`` in MCP configs, so the
    session id, working directory, and bash path must be baked in at
    compile time from the request's runtime options.  The supervised route
    facts (variant/revision/finding ids) are appended in a fixed order
    after ``--db-url``; the runtime never invents finding ids.  With
    followup on, its mode and state path close the argv -- the same path
    the hooks get; off adds nothing.
    """
    if not runner_base_argv:
        raise ValueError("supervised MCP runner must be nonempty")
    session_id = getattr(runtime, "session_id", None)
    working_directory = getattr(runtime, "working_directory", None)
    bash_path = getattr(runtime, "bash_path", None)
    if not isinstance(session_id, str) or not session_id.strip():
        raise RedundancyClientError(
            "RUNTIME_REQUIRED",
            "carriers.b2 requires runtime.session_id",
            status_code=422,
        )
    if not isinstance(working_directory, str) or not working_directory.strip():
        raise RedundancyClientError(
            "RUNTIME_REQUIRED",
            "carriers.b2 requires runtime.working_directory",
            status_code=422,
        )
    if not isinstance(bash_path, str) or not bash_path.strip():
        bash_path = "C:/Program Files/Git/bin/bash.exe"
    if session_id != source_session_id:
        raise RedundancyClientError(
            "CLAUDE_RUNTIME_SESSION_MISMATCH",
            "carriers.b2 runtime.session_id must equal the compiled session",
            status_code=422,
        )
    if not finding_ids:
        raise RedundancyClientError(
            "CLAUDE_MODERN_FINDINGS_REQUIRED",
            "carriers.b2 requires at least one configured finding plan",
            status_code=422,
        )
    return {
        "mcpServers": {
            "q_cleanup": {
                "type": "stdio",
                "command": runner_base_argv[0],
                "args": [
                    *runner_base_argv[1:],
                    "--mcp-supervised-execute",
                    "--session-id",
                    session_id,
                    "--cwd",
                    working_directory,
                    "--bash-path",
                    bash_path,
                    "--db-url",
                    db_url,
                    "--adapter-variant",
                    "modern",
                    "--policy-revision",
                    policy_revision,
                    *(
                        flag
                        for finding_id in finding_ids
                        for flag in ("--finding-id", finding_id)
                    ),
                    *(
                        (
                            "--balance-followup",
                            followup[0],
                            "--followup-state-path",
                            followup[1],
                        )
                        if followup is not None
                        else ()
                    ),
                    *(
                        (
                            "--safety-gate",
                            safety_gate[0],
                            "--gate-audit-log",
                            safety_gate[1],
                        )
                        if safety_gate is not None
                        else ()
                    ),
                ],
            }
        }
    }


def _followup_options(
    runtime: object | None,
    session_id: str,
    variant: AdapterVariant,
    selected_carriers: Mapping[str, bool],
) -> tuple[str, str] | None:
    """``(mode, state_path)`` for balance followup, or ``None`` when off.

    Validated before any planning, so a refused request leaves no receipt.
    """
    mode = getattr(runtime, "balance_followup", "off") if runtime is not None else "off"
    path = getattr(runtime, "followup_state_path", None) if runtime is not None else None
    if mode == "off" and path is None:
        return None
    if mode not in ("observe", "guide"):
        raise RedundancyClientError(
            "INVALID_BALANCE_FOLLOWUP",
            "runtime.balance_followup must be off, observe, or guide "
            "(followup_state_path needs observe or guide)",
            status_code=422,
        )
    if variant != AdapterVariant.MODERN or not (
        selected_carriers["a1"] or selected_carriers["b2"]
    ):
        raise RedundancyClientError(
            "BALANCE_FOLLOWUP_ROUTE_UNSUPPORTED",
            "balance followup needs the modern route with the a1 or b2 carrier",
            status_code=422,
        )
    if not isinstance(path, str) or not path.strip() or not Path(path).is_absolute():
        raise RedundancyClientError(
            "BALANCE_FOLLOWUP_STATE_REQUIRED",
            "balance followup needs an absolute runtime.followup_state_path",
            status_code=422,
        )
    if getattr(runtime, "session_id", None) != session_id:
        raise RedundancyClientError(
            "CLAUDE_RUNTIME_SESSION_MISMATCH",
            "runtime.session_id must equal the compiled session",
            status_code=422,
        )
    return mode, path.replace("\\", "/")


def _safety_gate_mode(
    runtime: object | None,
    variant: AdapterVariant,
    selected_carriers: Mapping[str, bool],
    audit_dir: str | None,
) -> str:
    """The runtime's safety-gate mode; anything but off is modern-only."""
    mode = getattr(runtime, "safety_gate", "off") if runtime is not None else "off"
    if mode not in ("off", "observe", "apply"):
        raise RedundancyClientError(
            "INVALID_SAFETY_GATE",
            "runtime.safety_gate must be off, observe, or apply",
            status_code=422,
        )
    if mode != "off" and variant != AdapterVariant.MODERN:
        raise RedundancyClientError(
            "SAFETY_GATE_ROUTE_UNSUPPORTED",
            "the safety gate needs the modern Claude route",
            status_code=422,
        )
    if mode != "off" and selected_carriers["b2"] and not audit_dir:
        # The supervised server refuses an active gate without its log.
        raise RedundancyClientError(
            "SAFETY_GATE_AUDIT_DIR_REQUIRED",
            "the supervised safety gate needs audit_dir for supervised-gate.jsonl",
            status_code=422,
        )
    return mode


def _merge_hook_fragments(
    base: dict, extra: dict
) -> dict:
    """Merge two ``{"hooks": {...}}`` fragments: key union, list concat."""
    merged = json.loads(json.dumps(base, ensure_ascii=False))
    for event, entries in (extra.get("hooks") or {}).items():
        hook_list = merged.setdefault("hooks", {}).setdefault(event, [])
        hook_list.extend(entries)
    return merged


def _safe_hook_database_url(db: DBSession) -> str:
    try:
        bind = db.get_bind()
        url = make_url(getattr(bind, "url"))
    except Exception as exc:
        raise RedundancyClientError(
            "HOOK_DATABASE_UNSUPPORTED",
            "The hook database URL is unavailable",
        ) from exc

    if url.get_backend_name() != "sqlite" or url.username or url.password:
        raise RedundancyClientError(
            "HOOK_DATABASE_UNSUPPORTED",
            "Constraint hooks require a credential-free SQLite database",
        )
    sensitive_query_keys = {"password", "passwd", "secret", "token", "api_key"}
    if any(key.lower() in sensitive_query_keys for key in url.query):
        raise RedundancyClientError(
            "HOOK_DATABASE_UNSUPPORTED",
            "Constraint hooks do not accept credential-bearing database URLs",
        )
    return url.render_as_string(hide_password=False)


def _stage_counts(intent_model, llm_judge):
    """Per-stage request/retry counts, keeping the legacy path's keys only when used."""
    records_path = bool(getattr(intent_model, "_records_cache", None)) or bool(
        getattr(llm_judge, "trigger_request_count", 0)
    )
    requests: dict[str, int] = {}
    retries: dict[str, int] = {}
    recovered: dict[str, int] = {}
    if records_path:
        requests["derive_intent_records"] = intent_model.checklist_request_count
        retries["derive_intent_records"] = intent_model.format_retry_count
        recovered["derive_intent_records"] = intent_model.format_retry_recovered
        requests["judge_triggered_action"] = llm_judge.trigger_request_count
        retries["judge_triggered_action"] = llm_judge.format_retry_count_by_stage.get(
            "judge_triggered_action", 0
        )
        recovered["judge_triggered_action"] = (
            llm_judge.format_retry_recovered_by_stage.get("judge_triggered_action", 0)
        )
    else:
        requests["derive_intent_checklists"] = intent_model.checklist_request_count
        retries["derive_intent_checklists"] = intent_model.format_retry_count
        recovered["derive_intent_checklists"] = intent_model.format_retry_recovered
    for stage in ("map_actions_to_checklist", "confirm_intent_flag", "judge_premise_rework", "judge_repeat_error", "judge_low_yield", "refusal_lift"):
        count = getattr(llm_judge, {
            "map_actions_to_checklist": "mapping_request_count",
            "confirm_intent_flag": "confirm_request_count",
            "judge_premise_rework": "premise_request_count",
            "judge_repeat_error": "repeat_error_request_count",
            "judge_low_yield": "low_yield_request_count",
            "refusal_lift": "refusal_lift_request_count",
        }[stage], 0)
        if count:
            requests[stage] = count
            retries[stage] = llm_judge.format_retry_count_by_stage.get(stage, 0)
            recovered[stage] = llm_judge.format_retry_recovered_by_stage.get(stage, 0)
    return requests, retries, recovered


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    return None


def _token_usage(
    record: RedundancyFindingRecord,
    node: BehaviorNodeRecord | None,
) -> ClientTokenUsage:
    resource_usage = node.resource_usage if node is not None else None
    token = resource_usage.get("token") if isinstance(resource_usage, dict) else None
    if not isinstance(token, dict):
        return ClientTokenUsage(
            total=record.wasted_tokens,
            input=None,
            output=None,
            cache_read=None,
            cache_write=None,
        )

    input_tokens = _as_int(token.get("input_tokens"))
    output_tokens = _as_int(token.get("output_tokens"))
    total = _as_int(token.get("total_tokens"))
    if total is None and input_tokens is not None and output_tokens is not None:
        total = input_tokens + output_tokens
    return ClientTokenUsage(
        total=total,
        input=input_tokens,
        output=output_tokens,
        cache_read=_as_int(token.get("cache_read_tokens")),
        cache_write=_as_int(token.get("cache_write_tokens")),
    )


def _session_hook_blocked_finding_ids(db: DBSession, session_id: str) -> set[str]:
    """Return finding ids the user already confirmed to block for this session."""
    blocked: set[str] = set()
    for row in db.query(Intervention).filter(Intervention.action == "hook_block").all():
        try:
            payload = json.loads(row.result) if row.result else {}
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict) or payload.get("session_id") != session_id:
            continue
        for entry in payload.get("targets") or []:
            if isinstance(entry, dict):
                finding_id = entry.get("finding_id")
                if isinstance(finding_id, str) and finding_id:
                    blocked.add(finding_id)
    return blocked


_LEGACY_REVISION_READY_STATUSES = frozenset({"complete", "partial"})


def legacy_policy_revision(run: RedundancyAnalysisRun | None) -> str | None:
    """The single exporter of the legacy policy revision (Phase 11 Task 1).

    The revision is a server-side fact derived only from the current
    ``RedundancyAnalysisRun``: a positive ``located_revision`` on a
    ``complete``/``partial`` run reads ``claude-legacy-locator-v1:<n>``.
    Every other run state — and any non-positive or non-integer located
    revision — exports ``None``.  Neither the state projection nor
    ``preview_current`` may assemble this string from anything else.
    """
    if run is None or run.status not in _LEGACY_REVISION_READY_STATUSES:
        return None
    located = run.located_revision
    if isinstance(located, bool) or not isinstance(located, int) or located <= 0:
        return None
    return f"claude-legacy-locator-v1:{located}"


class RedundancyClientService:
    """Coordinate persisted categorical analysis for client consumers."""

    def __init__(
        self,
        *,
        provider_factory: Callable[[], object],
        live_action_registry: LiveActionRegistry,
        root_binding_resolver: Callable[[str], SessionRootBinding],
        controller_factory: Callable[[], object],
        probe_factory: Callable[[], object],
        hook_runner_base_argv: Sequence[str] | None = None,
        preview_ttl_seconds: int = 30,
        preview_capacity: int = 128,
        preview_clock: Callable[[], datetime] | None = None,
        guard_factory: Callable[[DBSession, object, object], object] | None = None,
        semantic_executor: SemanticRequestExecutor | None = None,
        hermes_adapter: HermesAdapter | None = None,
        openclaw_adapter: OpenClawAdapter | None = None,
    ) -> None:
        self._provider_factory = provider_factory
        self._live_action_registry = live_action_registry
        self._root_binding_resolver = root_binding_resolver
        self._controller_factory = controller_factory
        self._probe_factory = probe_factory
        self._hook_runner_base_argv = (
            tuple(hook_runner_base_argv)
            if hook_runner_base_argv is not None
            else _default_hook_runner_base_argv()
        )
        self._preview_ttl_seconds = preview_ttl_seconds
        self._preview_capacity = preview_capacity
        self._preview_clock = preview_clock or _utcnow
        self._guard_factory = guard_factory
        # The Hermes boundary is injected by the composition root: a
        # hermes/direct session analysed without one is a coded error, never
        # a silent fall back to a generic graph.
        self._hermes_adapter = hermes_adapter
        # The OpenClaw boundary is likewise injected by the composition root:
        # a bound openclaw/otel session analysed without one is a coded error,
        # never a silent fall back to the generic Claude builder.
        self._openclaw_adapter = openclaw_adapter
        self._lock = threading.RLock()
        self._persist_lock = threading.RLock()
        self._analysis_inflight: set[str] = set()
        self._preview_tickets: dict[str, _PreviewTicket] = {}
        # Instance-level agent adapter boundary (phase 6): exactly the two
        # Claude routes, registered on this service's own registry — never a
        # module-global registry and never an import-time registration.
        self._agent_adapter_registry = AgentAdapterRegistry()
        register_claude_route(self._agent_adapter_registry, AdapterVariant.MODERN)
        register_claude_route(self._agent_adapter_registry, AdapterVariant.LEGACY)
        self._intervention_planner = InterventionPlanner(self._agent_adapter_registry)
        self._intervention_target_store = InterventionTargetStore()
        self._modern_adapter = self._agent_adapter_registry.require(
            AgentAdapterKey(AgentKind.CLAUDE_CODE, AdapterVariant.MODERN)
        ).intervention
        self._legacy_adapter = self._agent_adapter_registry.require(
            AgentAdapterKey(AgentKind.CLAUDE_CODE, AdapterVariant.LEGACY)
        ).intervention
        self._semantic_executor = semantic_executor or SemanticRequestExecutor(
            max_workers=load_intent_batch_config().global_concurrency
        )
        self._closed = False
        self._decision_cache = DecisionCacheRepository()
        self._session_cache = SessionAnalysisCacheStore()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._semantic_executor.close(cancel_pending=True)

    def _enforce_legacy_direct_session_gate(
        self, db: DBSession, session_id: str
    ) -> None:
        """Refuse lifecycle actions on historic direct sessions before anything else.

        This gate runs before provider, graph builder, process resolver,
        Planner, Store, adapter delivery and any database write. A valid
        historic row raises :class:`LegacyDirectSessionReadOnlyError`; a
        polluted historic identity propagates the classifier's own conflict
        error unchanged.
        """
        session = db.get(SessionModel, session_id)
        if session is None:
            return
        classification = classify_legacy_direct_record(
            session.source_kind, session.agent_kind, session.ingress_kind
        )
        if classification == LEGACY_READ_ONLY:
            raise LegacyDirectSessionReadOnlyError(session_id)

    def analyze_session(
        self,
        db: DBSession,
        session_id: str,
        *,
        cancellation_token=None,
        queue_delay_ms: float = 0.0,
        scheduler_metrics: dict[str, int] | None = None,
    ) -> SessionAnalysisResult:
        """Run one persisted graph/locator analysis for ``session_id``.

        Phases:
        0. Lock, single-flight guard, create provider, no-op guard.
        1. Short write — snapshot revision + versions, mark *running*, commit.
        2. Short write — build graph, commit (releases SQLite writer).
        3. Short read  — load graph, build intent context, commit.
        4. Pure memory / network — locate (no DB session held).
        5. Short write — persist findings, KB, run summary under
           ``_persist_lock``, commit.
        """
        self._enforce_legacy_direct_session_gate(db, session_id)
        analysis_started = time.monotonic()
        scheduler_metrics = scheduler_metrics or {}
        with self._lock:
            if self._closed:
                raise RuntimeError("redundancy_service_closed")
            if session_id in self._analysis_inflight:
                return self.get_state(db, session_id)

            # ── Create provider (reads config, no connection yet) ──
            provider = self._provider_factory()
            provider_key = self._resolve_provider_key(provider)
            source_session = db.get(SessionModel, session_id)
            # The Hermes identity is the session's own agent facts, never the
            # source kind: only hermes/direct takes the adapter path, and the
            # graph algorithm version follows that same identity.
            hermes_direct = bool(
                source_session
                and source_session.agent_kind == "hermes"
                and source_session.ingress_kind == "direct"
            )
            openclaw_otel = bool(
                source_session
                and source_session.agent_kind == "openclaw"
                and source_session.ingress_kind == "otel"
            )
            if hermes_direct and self._hermes_adapter is None:
                raise RedundancyClientError(
                    "HERMES_ADAPTER_NOT_CONFIGURED",
                    f"session {session_id!r} is hermes/direct but no "
                    "HermesAdapter was injected; a generic graph is "
                    "never a fallback",
                    status_code=503,
                )
            if openclaw_otel and self._openclaw_adapter is None:
                raise RedundancyClientError(
                    "OPENCLAW_ADAPTER_NOT_CONFIGURED",
                    f"session {session_id!r} is openclaw/otel but no "
                    "OpenClawAdapter was injected; the generic Claude builder "
                    "is never a fallback",
                    status_code=503,
                )
            algorithm_version = (
                OPENCLAW_OTEL_GRAPH_ADAPTER_VERSION
                if openclaw_otel
                else HERMES_GRAPH_ADAPTER_VERSION
                if hermes_direct
                else _ALGORITHM_VERSION
            )

            run = self._get_or_create_run(db, session_id)
            previous_provider_key = run.provider_key or ""

            # ── Revision no-op guard (Task 9) ──────────────────────
            if self._can_skip_analysis(
                db, session_id, run,
                algorithm_version=algorithm_version,
                provider_key=provider_key,
            ):
                run.analysis_metrics_json = {
                    **(run.analysis_metrics_json or {}),
                    "analysis_mode": "no_op",
                    "queue_delay_ms": round(queue_delay_ms, 3),
                    "total_duration_ms": round(
                        (time.monotonic() - analysis_started) * 1000, 3
                    ),
                    "source_revision": run.source_revision,
                    "graph_revision": run.graph_revision,
                    "located_revision": run.located_revision,
                    "graph_node_count": run.graph_node_count,
                    "graph_edge_count": run.graph_edge_count,
                    "candidate_count": run.candidate_count,
                    "evaluated_candidate_count": 0,
                    "structural_count": 0,
                    "cache_hit_count": 0,
                    "llm_candidate_count": 0,
                    "checklist_cache_hit_count": 0,
                    "checklist_request_count": 0,
                    **{field: dict.fromkeys(
                        ("derive_intent_checklists", "map_actions_to_checklist", "judge_premise_rework", "judge_repeat_error"), 0
                    ) for field in ("requests_by_stage", "format_retry_count_by_stage", "format_retry_recovered_by_stage")},
                    "llm_batch_count": 0,
                    "llm_request_count": 0,
                    "batch_item_counts": [],
                    "peak_session_llm_concurrency": 0,
                    "peak_global_llm_concurrency": self._semantic_executor.diagnostics()[
                        "peak_active"
                    ],
                    "coalesced_submission_count": scheduler_metrics.get(
                        "coalesced_submission_count", 0
                    ),
                    "trailing_pass_count": scheduler_metrics.get(
                        "trailing_pass_count", 0
                    ),
                    "no_op_pass_count": int(
                        (run.analysis_metrics_json or {}).get("no_op_pass_count", 0)
                    )
                    + 1,
                    "semantic_cache_hit_count": 0,
                    "graph_shadow_fallback_count": 0,
                    "graph_shadow_fallback_reason": None,
                }
                run.updated_at = _utcnow()
                with database_write_lock:
                    db.commit()
                self._close_provider(provider)
                return self.get_state(db, session_id)

            # Snapshot current input revision so graph / located revisions
            # can be advanced against it.
            session = db.get(SessionModel, session_id)
            current_revision = (
                session.analysis_input_revision if session else 0
            )
            run.source_revision = current_revision
            run.algorithm_version = algorithm_version
            run.provider_key = provider_key
            run.status = "running"
            run.error_code = None
            run.error_message = None
            run.started_at = _utcnow()
            run.completed_at = None
            run.updated_at = _utcnow()
            with database_write_lock:
                db.commit()
            self._analysis_inflight.add(session_id)

        provider_available: bool | None = None
        cache_leased = False
        graph_committed = False
        draft_published = False
        try:
            provider_available = bool(getattr(provider, "is_available", False))
            if cancellation_token is not None and cancellation_token.cancelled:
                return self._mark_analysis_cancelled(db, session_id, provider)

            canonical = self._session_cache.acquire(
                session_id, algorithm_version=algorithm_version
            )
            cache_leased = canonical is not None
            draft = (
                canonical.clone()
                if canonical is not None
                else SessionAnalysisCache(
                    IncrementalGraphBuilder(),
                    IncrementalFactCache(),
                    algorithm_version=algorithm_version,
                )
            )
            raw = load_raw_delta(db, session_id, canonical)
            if raw.cold and canonical is not None:
                draft = SessionAnalysisCache(
                    IncrementalGraphBuilder(),
                    IncrementalFactCache(),
                    algorithm_version=algorithm_version,
                )

            # ── Direct graph paths ────────────────────────────────────
            # A hermes/direct session is graphed by its injected adapter.
            # There is no other direct graph: the retired legacy facade is
            # gone, so a native-diagnostics session whose identity does not
            # resolve to an active adapter route is rejected before any
            # graph row is written.
            hermes_direct = bool(
                session
                and session.agent_kind == "hermes"
                and session.ingress_kind == "direct"
            )
            openclaw_otel = bool(
                session
                and session.agent_kind == "openclaw"
                and session.ingress_kind == "otel"
            )
            if (
                session
                and not hermes_direct
                and not openclaw_otel
                and _uses_native_diagnostics_graph(session.source_kind)
            ):
                raise RedundancyClientError(
                    "SESSION_ROUTE_UNSUPPORTED",
                    f"session {session_id!r} has no active agent adapter "
                    "route: only the Claude, Hermes and OpenClaw adapters "
                    "are served",
                    status_code=422,
                )
            native_graph = None
            if openclaw_otel:
                # The adapter owns the OpenClaw dialect: bound ledger + raw
                # attributed spans in, normalized observation out; the service
                # adopts only the graph. A contract error here is a visible
                # analysis failure, never a generic-graph fallback.
                observation = self._openclaw_adapter.build_graph_observation(
                    db, session_id
                )
                normalized = self._openclaw_adapter.normalize(observation)
                native_graph = normalized.graph
                native_raw = None
            elif hermes_direct:
                from src.engine.detection.redundancy.incremental_state import (  # noqa: PLC0415
                    load_direct_raw_delta,
                )
                # The loader reads the shared direct-event table and returns
                # DirectAgentEvent tuples (its historical name is a Stage 9
                # rename).  The adapter owns the Hermes dialect: direct events
                # in, normalized observation out; the service adopts only the
                # graph, and PENDING resource observations stay the adapter's
                # statement that binding has not run — never fabricated
                # BOUNDs.
                direct_raw = load_direct_raw_delta(db, session_id, None)
                observation = self._hermes_adapter.build_graph_observation(
                    session_id, tuple(direct_raw.direct_events)
                )
                normalized = self._hermes_adapter.normalize(observation)
                native_graph = normalized.graph
                native_raw = direct_raw
            if native_graph is not None:
                previous_graph = draft.builder.graph
                delta = draft.builder.adopt_graph(
                    native_graph,
                    previous_graph,
                    mode="full",
                    fallback_reason=None,
                )
                shadow = GraphShadowResult(
                    delta=delta,
                    sampled=False,
                    mismatch=False,
                    used_full_graph=True,
                    fallback_reason=None,
                )
                if native_raw is not None:
                    raw = native_raw
                    draft.source_kind = session.source_kind
                    draft.direct_cursor = native_raw.direct_cursor
                    draft.seen_direct_count = native_raw.direct_count
                else:
                    draft.source_kind = session.source_kind
                # Store graph directly (skip incremental delta path)
                from src.engine.modeling.graph.storage import replace_session_graph
                try:
                    with database_write_lock:
                        replace_session_graph(db, session_id, native_graph)
                        run = self._get_or_create_run(db, session_id)
                        run.graph_revision = run.source_revision
                        db.commit()
                    graph_committed = True
                    draft.graph_revision = current_revision
                    draft.span_cursor = raw.span_cursor
                    draft.log_cursor = raw.log_cursor
                    draft.seen_span_count = raw.span_count
                    draft.seen_log_count = raw.log_count
                    # Skip the OTel delta/shadow path below
                except Exception:
                    db.rollback()
                    self._session_cache.discard(session_id)
                    raise
            if native_graph is None:
                previous_graph = draft.builder.graph
                delta = draft.builder.extend(list(raw.spans), list(raw.logs))
                shadow = guard_incremental_graph(
                    draft.builder,
                    previous_graph,
                    delta,
                    session_id=session_id,
                    revision=current_revision,
                    config=load_graph_incremental_config(),
                    force_full=bool(
                        session
                        and session.status
                        in {"completed", "failed", "cancelled", "ended"}
                    ),
                )
                delta = shadow.delta
                draft.span_cursor = raw.span_cursor
                draft.log_cursor = raw.log_cursor
                draft.seen_span_count = raw.span_count
                draft.seen_log_count = raw.log_count

                from src.engine.modeling.graph.storage import (  # noqa: PLC0415
                    apply_graph_delta,
                    replace_session_graph,
                )
                try:
                    with database_write_lock:
                        if raw.cold or shadow.used_full_graph or delta.build_mode in {
                            "full",
                            "full_fallback",
                            "shadow_full",
                        }:
                            replace_session_graph(db, session_id, draft.builder.graph)
                        else:
                            apply_graph_delta(db, session_id, draft.builder.graph, delta)
                        run = self._get_or_create_run(db, session_id)
                        run.graph_revision = run.source_revision
                        db.commit()
                    graph_committed = True
                except Exception:
                    db.rollback()
                    self._session_cache.discard(session_id)
                    raise
                draft.graph_revision = current_revision

            loaded_graph = draft.builder.graph
            from src.engine.modeling.graph.queries import GraphIndex  # noqa: PLC0415
            idx = GraphIndex(loaded_graph)
            facts = draft.fact_cache.compute_incremental(loaded_graph, delta)
            from src.engine.platform.storage.models import (  # noqa: PLC0415
                RedundancyFindingContributionRecord,
            )
            previous_finding_sources = {
                row.source_candidate_node_id
                for row in db.query(RedundancyFindingContributionRecord)
                .filter_by(session_id=session_id)
                .all()
            }
            force_full = raw.cold or previous_provider_key != provider_key
            from src.engine.detection.redundancy.intent import intent_turns  # noqa: PLC0415
            current_intent_turns = intent_turns(loaded_graph, idx=idx)
            # The planner's state diff and the locator's candidate
            # preparation read the same E-r2 and repeat-error candidates;
            # each scan re-sorts the node set per candidate, so the round
            # runs it exactly once.
            premise_rework_scan = scan_premise_rework(loaded_graph)
            repeat_error_scan = scan_repeat_error(loaded_graph)
            affected_plan = plan_affected_candidates(
                loaded_graph,
                delta,
                fact_changed_node_ids=draft.fact_cache.last_changed_node_ids,
                previous_candidate_ids=draft.previous_candidate_ids,
                previous_finding_node_ids=previous_finding_sources,
                retry_node_ids=(
                    draft.retry_node_ids | draft.pending_affected_node_ids
                ),
                previous_intent_turns=draft.previous_intent_turns,
                current_intent_turns=current_intent_turns,
                previous_premise_rework=draft.previous_premise_rework,
                premise_rework_scan=premise_rework_scan,
                previous_repeat_error=draft.previous_repeat_error,
                repeat_error_scan=repeat_error_scan,
            )
            affected_ids = set(affected_plan.affected_candidate_node_ids)
            candidate_node_ids = None if force_full else affected_ids
            draft.pending_affected_node_ids.update(affected_ids)
            draft.previous_intent_turns = current_intent_turns
            draft.previous_premise_rework = dict(affected_plan.premise_rework_state)
            draft.previous_repeat_error = dict(affected_plan.repeat_error_state)
            if shadow.mismatch:
                self._session_cache.discard(session_id)
            else:
                self._session_cache.publish(session_id, draft)
            draft_published = True

            from src.engine.detection.redundancy.intent import build_intent_model  # noqa: PLC0415
            from src.engine.detection.redundancy.judge import IntentJudge  # noqa: PLC0415

            intent_model = build_intent_model(loaded_graph, provider, idx=idx)
            cached_decisions = {
                item.node_id: item
                for item in self._decision_cache.list_decisions(db, session_id)
            }
            cached_checklists = self._decision_cache.list_checklists(
                db,
                session_id=session_id,
                provider_key=provider_key,
                prompt_version=INTENT_RECORDS_PROMPT_VERSION,
            )
            from .intent import IntentChecklist  # noqa: PLC0415
            intent_model.seed_persisted_checklists(
                {
                    item.key.intent_prefix_hash: IntentChecklist(
                        item.checklist, item.open_authorization, item.constraints,
                        item.cancelled_refusal_labels,
                        item.item_entry_numbers, item.constraint_entry_numbers,
                        item.records, item.request_count, item.limit_count,
                        item.records_protocol,
                    )
                    for item in cached_checklists
                }
            )
            llm_judge = IntentJudge(
                provider,
                intent_model,
                semantic_executor=self._semantic_executor,
                cancellation_token=cancellation_token,
            )
            # Release DB session before any network I/O.
            db.commit()

            # ── Phase 4: Pure memory / network — NO DB ───────────────
            cache_writes = []
            cache_metrics: dict[str, int] = {}
            report = locate_redundant_nodes(
                loaded_graph,
                llm_judge,
                session_id,
                idx=idx,
                escalation=None,
                decision_cache=cached_decisions,
                provider_key=provider_key,
                policy_version=algorithm_version,
                cache_writes=cache_writes,
                cache_metrics=cache_metrics,
                facts=facts,
                candidate_node_ids=candidate_node_ids,
                premise_rework_scan=premise_rework_scan,
                repeat_error_scan=repeat_error_scan,
                cached_verdicts={
                    node_id: (cached.verdict, cached.decided_by)
                    for node_id, cached in cached_decisions.items()
                    if candidate_node_ids is not None
                    and node_id not in candidate_node_ids
                },
                no_longer_candidate_node_ids=set(
                    affected_plan.no_longer_candidate_node_ids
                ),
            )
            if cancellation_token is not None and cancellation_token.cancelled:
                return self._mark_analysis_cancelled(db, session_id, provider)

            # ── Phase 5: Persist findings + KB (short write, locked) ─
            with self._persist_lock, database_write_lock:
                from src.engine.detection.redundancy.storage import (  # noqa: PLC0415
                    replace_session_findings,
                    replace_source_finding_contributions,
                    sync_chain_pattern_contributions,
                )

                if raw.cold:
                    replace_session_findings(
                        db,
                        session_id,
                        report.findings,
                        preserve_node_ids=report.undecidable_node_ids,
                    )
                findings_by_source: dict[str, list] = {}
                for finding in report.findings:
                    source_id = finding.criteria.get(
                        "source_candidate_node_id", finding.node_id
                    )
                    findings_by_source.setdefault(source_id, []).append(finding)
                for source_id in report.evaluated_node_ids:
                    verdict_entry = report.resolved_verdicts.get(source_id)
                    verdict_name = (
                        verdict_entry[0].verdict
                        if verdict_entry is not None
                        else "CANNOT_DECIDE"
                    )
                    source_findings = findings_by_source.get(source_id, [])
                    replace_source_finding_contributions(
                        db,
                        session_id,
                        source_id,
                        verdict_name,
                        source_findings,
                    )
                    if verdict_name == "CANNOT_DECIDE":
                        continue
                    grouped: dict[str, list] = {}
                    for finding in source_findings:
                        grouped.setdefault(finding.chain_signature, []).append(finding)
                    sync_chain_pattern_contributions(
                        db,
                        source_kind="historical",
                        session_id=session_id,
                        source_key=source_id,
                        grouped_findings=grouped,
                    )
                for source_id in report.no_longer_candidate_node_ids:
                    replace_source_finding_contributions(
                        db, session_id, source_id, "NOT_REDUNDANT", []
                    )
                    sync_chain_pattern_contributions(
                        db,
                        source_kind="historical",
                        session_id=session_id,
                        source_key=source_id,
                        grouped_findings={},
                    )

                for cached in cache_writes:
                    self._decision_cache.put_decision(
                        db, replace(cached, session_id=session_id)
                    )
                from src.engine.detection.redundancy.decision_cache import (  # noqa: PLC0415
                    CachedChecklist,
                    ChecklistCacheKey,
                )
                for prefix_hash, checklist in intent_model.new_checklists.items():
                    self._decision_cache.put_checklist(
                        db,
                        CachedChecklist(
                            ChecklistCacheKey(
                                session_id,
                                prefix_hash,
                                provider_key,
                                (
                                    INTENT_RECORDS_PROMPT_VERSION
                                    if checklist.records_protocol
                                    else INTENT_CHECKLIST_PROMPT_VERSION
                                ),
                            ),
                            checklist.checklist,
                            checklist.open_authorization,
                            checklist.constraints,
                            checklist.cancelled_refusal_labels,
                            checklist.item_entry_numbers,
                            checklist.constraint_entry_numbers,
                            checklist.records,
                            checklist.request_count,
                            checklist.limit_count,
                            checklist.records_protocol,
                        ),
                    )

                run = self._get_or_create_run(db, session_id)
                run.provider_available = provider_available
                run.graph_node_count = len(loaded_graph.nodes)
                run.graph_edge_count = len(loaded_graph.edges)
                run.candidate_count = report.candidate_count
                run.undecidable_count = report.undecidable_count
                run.status = self._status_for(report, provider_available)
                run.error_code = None
                run.error_message = None
                run.completed_at = _utcnow()
                run.last_success_at = run.completed_at
                run.last_success_source_revision = run.source_revision
                run.updated_at = _utcnow()
                run.located_revision = run.source_revision
                run.analysis_metrics_json = {
                    **(run.analysis_metrics_json or {}),
                    "analysis_mode": (
                        "full"
                        if raw.cold
                        or shadow.used_full_graph
                        or shadow.delta.build_mode in {
                            "full",
                            "full_fallback",
                            "shadow_full",
                        }
                        else "incremental"
                    ),
                    "queue_delay_ms": round(queue_delay_ms, 3),
                    "total_duration_ms": round(
                        (time.monotonic() - analysis_started) * 1000, 3
                    ),
                    "source_revision": run.source_revision,
                    "graph_revision": run.graph_revision,
                    "located_revision": run.located_revision,
                    "graph_node_count": len(loaded_graph.nodes),
                    "graph_edge_count": len(loaded_graph.edges),
                    "candidate_count": report.candidate_count,
                    "semantic_cache_hit_count": cache_metrics.get("hit_count", 0),
                    "evaluated_candidate_count": report.evaluated_candidate_count,
                    "reused_candidate_count": report.reused_candidate_count,
                    "structural_count": report.decided_by_counts.get(
                        "structural", 0
                    ),
                    "cache_hit_count": cache_metrics.get("hit_count", 0),
                    "llm_candidate_count": llm_judge.llm_candidate_count,
                    "checklist_cache_hit_count": (
                        intent_model.checklist_cache_hit_count
                    ),
                    "checklist_request_count": intent_model.checklist_request_count,
                    "requests_by_stage": _stage_counts(
                        intent_model, llm_judge
                    )[0],
                    "format_retry_count_by_stage": _stage_counts(
                        intent_model, llm_judge
                    )[1],
                    "format_retry_recovered_by_stage": _stage_counts(
                        intent_model, llm_judge
                    )[2],
                    "llm_batch_count": sum(_stage_counts(intent_model, llm_judge)[0].values()),
                    "llm_request_count": sum(_stage_counts(intent_model, llm_judge)[0].values()),
                    "mapping_request_count": llm_judge.mapping_request_count,
                    "confirm_request_count": llm_judge.confirm_request_count,
                    "trigger_request_count": llm_judge.trigger_request_count,
                    "trigger_skipped_by_filter": llm_judge.trigger_skipped_by_filter,
                    "batch_item_counts": [
                        *intent_model.checklist_batch_item_counts,
                        *llm_judge.mapping_batch_item_counts,
                    ],
                    "peak_session_llm_concurrency": max(
                        llm_judge.peak_session_concurrency,
                        min(1, intent_model.checklist_request_count),
                    ),
                    "peak_global_llm_concurrency": self._semantic_executor.diagnostics()[
                        "peak_active"
                    ],
                    "coalesced_submission_count": scheduler_metrics.get(
                        "coalesced_submission_count", 0
                    ),
                    "trailing_pass_count": scheduler_metrics.get(
                        "trailing_pass_count", 0
                    ),
                    "no_op_pass_count": int(
                        (run.analysis_metrics_json or {}).get("no_op_pass_count", 0)
                    ),
                    "graph_shadow_sampled": shadow.sampled,
                    "graph_shadow_fallback_count": int(
                        shadow.fallback_reason
                        not in {
                            None,
                            "initial_build",
                            "periodic_full_rebuild",
                            "session_completion",
                            "incremental_disabled",
                        }
                    ),
                    "graph_shadow_fallback_reason": shadow.fallback_reason,
                    "graph_shadow_node_difference_count": shadow.node_difference_count,
                    "graph_shadow_edge_difference_count": shadow.edge_difference_count,
                }
                db.flush()
                run.finding_count = self._finding_count(db, session_id)
                db.commit()

            from src.engine.detection.redundancy.recall import recall_candidates  # noqa: PLC0415
            evaluated = set(report.evaluated_node_ids)
            draft.pending_affected_node_ids.difference_update(evaluated)
            draft.pending_affected_node_ids.difference_update(
                report.no_longer_candidate_node_ids
            )
            draft.retry_node_ids = set(report.undecidable_node_ids) & evaluated
            draft.previous_candidate_ids = frozenset(
                candidate.node_id for candidate in recall_candidates(loaded_graph)
            )
            draft.located_revision = current_revision
            if not shadow.mismatch:
                self._session_cache.publish(session_id, draft)

            self._close_provider(provider)
            return self.get_state(db, session_id)
        except Exception as exc:
            db.rollback()
            if graph_committed and not draft_published:
                self._session_cache.discard(session_id)
            run = self._get_or_create_run(db, session_id)
            run.status = "failed"
            run.provider_available = provider_available
            run.error_code = "ANALYSIS_FAILED"
            run.error_message = str(exc)
            run.completed_at = _utcnow()
            run.updated_at = _utcnow()
            with database_write_lock:
                db.commit()
            self._close_provider(provider)
            raise
        finally:
            if cache_leased:
                self._session_cache.release(session_id)
            with self._lock:
                self._analysis_inflight.discard(session_id)

    def _mark_analysis_cancelled(
        self, db: DBSession, session_id: str, provider: object
    ) -> SessionAnalysisResult:
        db.rollback()
        run = self._get_or_create_run(db, session_id)
        run.status = "failed"
        run.error_code = "ANALYSIS_CANCELLED"
        run.error_message = "Analysis cancelled during shutdown"
        run.completed_at = _utcnow()
        run.updated_at = _utcnow()
        with database_write_lock:
            db.commit()
        self._close_provider(provider)
        return self.get_state(db, session_id)

    def get_state(self, db: DBSession, session_id: str) -> ClientSessionState:
        """Read the client state represented by a persisted analysis run."""
        run = (
            db.query(RedundancyAnalysisRun)
            .filter(RedundancyAnalysisRun.session_id == session_id)
            .one_or_none()
        )
        if run is None:
            return self._empty_state(session_id)

        self._materialize_live_structural_repetitions(db, session_id)

        rows = (
            db.query(RedundancyFindingRecord)
            .filter(RedundancyFindingRecord.session_id == session_id)
            .all()
        )
        node_ids = {row.node_id for row in rows}
        node_rows = (
            db.query(BehaviorNodeRecord)
            .filter(
                BehaviorNodeRecord.session_id == session_id,
                BehaviorNodeRecord.node_id.in_(node_ids),
            )
            .all()
            if node_ids
            else []
        )
        nodes = {node.node_id: node for node in node_rows}
        rows = [
            row
            for row in rows
            if _is_actionable_finding_node(nodes.get(row.node_id))
        ]
        rows.sort(key=lambda row: self._finding_sort_key(row, nodes.get(row.node_id)))
        unresolved_constraint_ids = set()
        if rows:
            constraint_profile = build_session_redundancy_profile(
                db,
                session_id,
                selected_finding_ids=[row.id for row in rows],
                word_warnings=False,
            )
            unresolved_constraint_ids = set(constraint_profile.unresolved_finding_ids)
        hook_blocked_ids = _session_hook_blocked_finding_ids(db, session_id)
        findings = [
            self._finding_to_dto(
                row,
                nodes.get(row.node_id),
                can_constrain_future=(
                    row.id not in unresolved_constraint_ids
                    and row.id not in hook_blocked_ids
                ),
            )
            for row in rows
        ]
        signatures = {finding.chain_signature for finding in findings if finding.chain_signature}
        patterns = (
            db.query(CausalChainPattern)
            .filter(
                CausalChainPattern.chain_signature.in_(signatures),
                CausalChainPattern.enabled.is_(True),
            )
            .all()
            if signatures
            else []
        )
        suggestions = _build_constraint_suggestions(session_id, patterns, findings)
        span_summary = _build_span_summary(db, session_id, rows)

        return ClientSessionState(
            session_id=session_id,
            analysis=ClientAnalysis(
                status=run.status,
                provider_available=run.provider_available,
                graph_node_count=run.graph_node_count or 0,
                graph_edge_count=run.graph_edge_count or 0,
                candidate_count=run.candidate_count or 0,
                finding_count=len(findings),
                undecidable_count=run.undecidable_count or 0,
                error_code=run.error_code,
                error_message=run.error_message,
                last_success_at=run.last_success_at,
                updated_at=run.updated_at,
                span_summary=span_summary,
                legacy_policy_revision=legacy_policy_revision(run),
            ),
            findings=findings,
            constraint_suggestions=suggestions,
        )

    def _materialize_live_structural_repetitions(
        self, db: DBSession, session_id: str
    ) -> None:
        """Persist fail-closed live retry evidence as an ordinary Finding.

        The registry supplies the repeated-action fact.  A completed span can
        anchor the current action directly.  A still-running action has no
        completed OTel span yet, so its node and prior-to-current feedback edge
        are synthesized deterministically from registry evidence.  Synthesis
        requires the prior action node and no intervening workspace mutation.
        """
        list_candidates = getattr(
            self._live_action_registry,
            "list_live_structural_repetitions",
            None,
        )
        if list_candidates is None:
            return
        candidates = list_candidates(session_id)
        if not candidates:
            return

        nodes = (
            db.query(BehaviorNodeRecord)
            .filter(BehaviorNodeRecord.session_id == session_id)
            .all()
        )
        changed = False
        for candidate in candidates:
            matching = [
                node for node in nodes
                if node.kind == "tool_execution"
                and isinstance(node.entity_keys, dict)
                and node.entity_keys.get("action_identity") == candidate.action_identity
                and node.entity_keys.get("tool_use_id") == candidate.tool_use_id
            ]
            prior_nodes = [
                node for node in nodes
                if node.kind == "tool_execution"
                and isinstance(node.entity_keys, dict)
                and node.entity_keys.get("tool_use_id")
                == candidate.prior_tool_use_id
            ]
            prior_node = (
                max(prior_nodes, key=lambda item: (item.when_end, item.node_id))
                if prior_nodes
                else None
            )
            if matching:
                node = max(matching, key=lambda item: (item.when_start, item.node_id))
            else:
                if prior_node is None:
                    continue
                decided_at = candidate.decided_at or candidate.observed_at
                current_start = decided_at.timestamp() * 1_000_000_000
                if any(
                    _is_workspace_mutation_node(item)
                    and prior_node.when_end < item.when_start <= current_start
                    for item in nodes
                ):
                    continue
                node = self._synthesize_live_current_node(
                    db,
                    session_id,
                    candidate,
                    current_start,
                    nodes,
                )
                changed = True
            if prior_node is not None:
                changed = self._ensure_live_retry_feedback_edge(
                    db,
                    session_id,
                    candidate.tool_use_id,
                    prior_node,
                    node,
                ) or changed
            if not node.resource_usage:
                observed_ns = candidate.observed_at.timestamp() * 1_000_000_000
                duration_ms = max(
                    1,
                    int((observed_ns - node.when_start) / 1_000_000),
                )
                node.resource_usage = {"execution": {"duration_ms": duration_ms}}
                changed = True
            exists = (
                db.query(RedundancyFindingRecord)
                .filter(
                    RedundancyFindingRecord.session_id == session_id,
                    RedundancyFindingRecord.node_id == node.node_id,
                )
                .one_or_none()
            )
            if exists is not None:
                continue
            finding_id = hashlib.sha256(
                (
                    "live-structural-repetition:v1:"
                    f"{session_id}:{candidate.tool_use_id}:{node.node_id}"
                ).encode("utf-8")
            ).hexdigest()[:12]
            db.add(
                RedundancyFindingRecord(
                    id=finding_id,
                    session_id=session_id,
                    node_id=node.node_id,
                    span_id=node.primary_span_id,
                    category="idle_loop",
                    decided_by="structural",
                    criteria={
                        "rule": "failed_action_repeated_while_running",
                        "source_candidate_node_id": node.node_id,
                        "tool_use_id": candidate.tool_use_id,
                        "prior_tool_use_id": candidate.prior_tool_use_id,
                    },
                    evidence={
                        "action_identity": candidate.action_identity,
                        "observed_at": candidate.observed_at.isoformat(),
                    },
                    chain_signature=(
                        "live-repetition:" + candidate.action_identity
                    ),
                    rationale=(
                        "structural: failed external action repeated with the "
                        "same exact action identity while still running"
                    ),
                )
            )
            changed = True
        if changed:
            with database_write_lock:
                db.commit()

    @staticmethod
    def _synthesize_live_current_node(
        db: DBSession,
        session_id: str,
        candidate: LiveStructuralRepetition,
        when_start: float,
        nodes: list[BehaviorNodeRecord],
    ) -> BehaviorNodeRecord:
        node_id = f"live-exec:{candidate.tool_use_id}"
        existing = next(
            (item for item in nodes if item.node_id == node_id),
            None,
        )
        if existing is not None:
            return existing
        node = BehaviorNodeRecord(
            node_id=node_id,
            session_id=session_id,
            kind="tool_execution",
            node_mode="normalized",
            what=f"{candidate.tool_name}: tool_execution (live)",
            entity_keys={
                "tool_name": candidate.tool_name,
                "action_command": candidate.action_command,
                "action_identity": candidate.action_identity,
                "tool_use_id": candidate.tool_use_id,
                "live_synthesized": True,
            },
            when_start=when_start,
            when_end=0.0,
            resource_usage=None,
            status="running",
        )
        db.add(node)
        nodes.append(node)
        return node

    @staticmethod
    def _ensure_live_retry_feedback_edge(
        db: DBSession,
        session_id: str,
        tool_use_id: str,
        prior_node: BehaviorNodeRecord,
        node: BehaviorNodeRecord,
    ) -> bool:
        edge_id = f"live-retry-feedback:{tool_use_id}"
        exists = db.query(CausalEdgeRecord).filter(
            CausalEdgeRecord.session_id == session_id,
            CausalEdgeRecord.edge_id == edge_id,
        ).one_or_none()
        if exists is not None:
            return False
        db.add(
            CausalEdgeRecord(
                edge_id=edge_id,
                session_id=session_id,
                source_node_id=prior_node.node_id,
                target_node_id=node.node_id,
                edge_type="feedback",
                source_confidence="exact",
                confidence=1.0,
                direction_reason=(
                    "live registry: same-identity external retry while the "
                    "prior action failed"
                ),
                evidence_keys=[],
            )
        )
        return True

    def preview_current(
        self,
        db: DBSession,
        session_id: str,
        finding_ids: list[str],
        *,
        adapter_variant: AdapterVariant,
        policy_revision: str,
    ) -> ClientPreview:
        """The current-state process route: explicit legacy only.

        ``PROCESS_KILL`` exists only on the legacy profile, so a modern
        variant can never borrow this route; the kill plans for every
        selected real finding are built BEFORE any root/probe/controller
        I/O, freezing the route facts on the ticket.
        """
        if adapter_variant != AdapterVariant.LEGACY:
            raise RedundancyClientError(
                "UNSUPPORTED_INTERVENTION_CAPABILITY",
                "the current-state process route is legacy-only",
                status_code=422,
            )
        if not isinstance(policy_revision, str) or not policy_revision.strip():
            raise RedundancyClientError(
                "CLAUDE_POLICY_REVISION_REQUIRED",
                "the current-state route requires a non-blank policy_revision",
                status_code=422,
            )
        # Wire facts validated without any database access; the historic
        # session gate still runs before any root/probe/controller or write.
        self._enforce_legacy_direct_session_gate(db, session_id)
        # The revision is the server's own fact, exported through the same
        # helper as the state projection, and checked before the Planner,
        # any process read or any other side effect (Phase 11 Task 1).
        exported_revision = legacy_policy_revision(
            db.query(RedundancyAnalysisRun)
            .filter(RedundancyAnalysisRun.session_id == session_id)
            .one_or_none()
        )
        if exported_revision is None:
            raise RedundancyClientError(
                "CLAUDE_ANALYSIS_NOT_READY",
                "the current analysis state cannot export a legacy policy "
                "revision for the current-state route",
                status_code=409,
            )
        if policy_revision != exported_revision:
            raise RedundancyClientError(
                "CLAUDE_POLICY_REVISION_STALE",
                "the submitted policy_revision does not match the current "
                f"analysis revision {exported_revision!r}",
                status_code=409,
            )
        ordered_ids = _normalize_selection(finding_ids)
        records, nodes = self._selected_finding_records(db, session_id, ordered_ids)
        kill_plans_by_finding_id: dict[str, InterventionPlan] = {}
        savepoint = db.begin_nested()
        try:
            kill_plans = self._legacy_adapter.plan_selected(
                db,
                ClaudePlanRequest(
                    session_id=session_id,
                    finding_ids=tuple(ordered_ids),
                    policy_revision=policy_revision,
                    capability=InterventionCapability.PROCESS_KILL,
                    confirmation_source=InterventionTargetSource.KILL,
                ),
            )
            kill_plans_by_finding_id = {
                plan.targets[0].finding_id: plan for plan in kill_plans
            }
            savepoint.commit()
        except (
            ClaudeAdapterError,
            InterventionPlanningError,
            InterventionTargetStoreError,
        ) as exc:
            savepoint.rollback()
            raise self._claude_boundary_error(exc) from exc
        root = self._root_binding_resolver(session_id)
        current_by_finding_id: dict[str, ClientCurrentExecution] = {}
        candidate_targets: dict[str, LiveActionTarget] = {}
        for record in records:
            current, target = self._resolve_current_target(
                record, nodes.get(record.node_id), root
            )
            current_by_finding_id[record.id] = current
            if target is not None:
                candidate_targets[record.id] = target

        owners_by_key: dict[tuple[str, int, str, int, float], str] = {}
        for finding_id in sorted(candidate_targets):
            owners_by_key.setdefault(
                _live_target_key(candidate_targets[finding_id]), finding_id
            )
        targets_by_finding_id = {
            finding_id: target
            for finding_id, target in candidate_targets.items()
            if owners_by_key[_live_target_key(target)] == finding_id
        }

        if targets_by_finding_id and root.is_authoritative:
            guard = self._make_guard(
                db, self._controller_factory(), self._probe_factory()
            )
            live_preview = guard.preview_selected_live_targets(
                session_id, root, targets_by_finding_id
            )
        else:
            live_preview = None

        items: list[ClientPreviewItem] = []
        executable_targets: dict[str, LiveActionTarget] = {}
        fingerprints_by_finding_id: dict[str, str] = {}
        for record in records:
            target = candidate_targets.get(record.id)
            if target is None:
                item = _non_live_preview_item(
                    record,
                    nodes.get(record.node_id),
                    current_by_finding_id[record.id],
                )
            elif owners_by_key[_live_target_key(target)] != record.id:
                item = ClientPreviewItem(
                    finding_id=record.id,
                    display_label=_display_label(record, nodes.get(record.node_id)),
                    action="constrain_only",
                    reason_path="none",
                    visibility="L1b_process",
                    process_count=0,
                    executable=False,
                    reason_code="DUPLICATE_LIVE_TARGET",
                    message="This finding refers to an already selected live target",
                )
            else:
                disposition = (
                    live_preview.dispositions_by_finding_id.get(record.id)
                    if live_preview is not None
                    else None
                )
                action = (
                    _client_preview_action(disposition.action)
                    if disposition is not None
                    else "undecidable"
                )
                executable = (
                    action == "kill"
                    and bool(disposition.pids)
                    and record.id in live_preview.fingerprints_by_finding_id
                ) if disposition is not None and live_preview is not None else False
                reason_code = {
                    "kill": "LIVE_PROCESS_MATCH",
                    "no_longer_redundant": "NO_LONGER_REDUNDANT",
                    "not_running": "PROCESS_EXITED",
                }.get(action, "CURRENT_STATE_UNDECIDABLE")
                item = ClientPreviewItem(
                    finding_id=record.id,
                    display_label=_display_label(record, nodes.get(record.node_id)),
                    action=action,
                    reason_path=(disposition.reason_path if disposition else "none"),
                    visibility=_client_visibility(
                        disposition.visibility if disposition else "L1b_process"
                    ),
                    process_count=(len(disposition.pids) if executable else 0),
                    executable=executable,
                    reason_code=reason_code,
                    message=_preview_message(
                        action, len(disposition.pids) if disposition else 0
                    ),
                )
                if executable:
                    executable_targets[record.id] = target
                    fingerprints_by_finding_id[record.id] = (
                        live_preview.fingerprints_by_finding_id[record.id]
                    )
            items.append(item)

        executable_count = sum(item.executable for item in items)
        if executable_count == 0:
            return ClientPreview(
                preview_id=None,
                session_id=session_id,
                expires_at=None,
                items=items,
                executable_count=0,
                non_executable_count=len(items),
            )

        now = self._preview_clock()
        expires_at = now + timedelta(seconds=self._preview_ttl_seconds)
        with self._lock:
            self._reserve_preview_slot(now)
            preview_id = str(uuid.uuid4())
            self._preview_tickets[preview_id] = _PreviewTicket(
                preview_id=preview_id,
                session_id=session_id,
                expires_at=expires_at,
                created_at=now,
                targets_by_finding_id=executable_targets,
                fingerprints_by_finding_id=fingerprints_by_finding_id,
                preview_items_by_finding_id={item.finding_id: item for item in items},
                kill_plans_by_finding_id=kill_plans_by_finding_id,
                policy_revision=policy_revision,
            )

        return ClientPreview(
            preview_id=preview_id,
            session_id=session_id,
            expires_at=expires_at,
            items=items,
            executable_count=executable_count,
            non_executable_count=len(items) - executable_count,
        )

    def request_supervised_cancel(
        self,
        db: DBSession,
        session_id: str,
        execution_id: str,
    ) -> dict:
        """Cancel a *running* supervised execution by id (Line-B B2 self-cancel).

        Unlike ``execute_preview`` (finding -> preview -> execute), this is the
        pragmatic Line-B trigger: the eval watcher has already observed a running
        supervised *repeat* in the DB -- the real-time signal OTel cannot deliver
        inside the ~45s blocking-call window -- and asks the product to cancel it
        by execution id.  The running ``SupervisedExecutionRecord`` is the
        evidence; no ``RedundancyFindingRecord`` is required (cleanup_control
        skips the finding check for B2 specs).  Creating and activating the B2
        cleanup request is enough: the supervised MCP server's poll loop claims
        it and self-terminates, writing ``state="cancelled"``.
        """
        self._enforce_legacy_direct_session_gate(db, session_id)
        now = self._preview_clock()
        execution = (
            db.query(SupervisedExecutionRecord)
            .filter(
                SupervisedExecutionRecord.session_id == session_id,
                SupervisedExecutionRecord.execution_id == execution_id,
            )
            .one_or_none()
        )
        if execution is None:
            return {"status": "not_found", "request_id": None, "finding_id": None}
        if execution.state != "running":
            return {
                "status": "not_running",
                "state": execution.state,
                "request_id": None,
                "finding_id": None,
            }
        finding_id = f"supervised-cancel:{execution_id}"
        preview_id = f"supervised-cancel:{execution_id}"
        control = CleanupControlService(db)
        try:
            request = control.create_request(
                session_id,
                preview_id,
                [
                    CleanupTargetSpec(
                        finding_id=finding_id,
                        target_kind="tool_execution",
                        action_identity=execution.action_identity,
                        supervised_execution_id=execution_id,
                    )
                ],
                now,
            )
            if request.state == "requested":
                request = control.activate_request(session_id, request.request_id, now)
            if request is None or request.state != "active":
                db.rollback()
                return {
                    "status": "not_activated",
                    "request_id": None,
                    "finding_id": finding_id,
                }
            db.commit()
        except (CleanupControlConflict, ValueError) as exc:
            db.rollback()
            return {
                "status": "blocked",
                "request_id": None,
                "finding_id": finding_id,
                "detail": f"{type(exc).__name__}: {exc}",
            }
        return {
            "status": "requested",
            "request_id": request.request_id,
            "finding_id": finding_id,
        }

    def execute_preview(
        self,
        db: DBSession,
        session_id: str,
        preview_id: str,
    ) -> ClientExecutionReport:
        self._enforce_legacy_direct_session_gate(db, session_id)
        now = self._preview_clock()
        with self._lock:
            ticket = self._preview_tickets.get(preview_id)
            if ticket is None or ticket.session_id != session_id:
                raise RedundancyClientError(
                    "PREVIEW_EXPIRED",
                    "The preview has expired or is unknown",
                )
            if ticket.status == "executing":
                raise RedundancyClientError(
                    "PREVIEW_IN_PROGRESS",
                    "The preview is already executing",
                )
            if ticket.status == "executed" and ticket.result is not None:
                return ticket.result
            if ticket.status == "failed":
                raise RedundancyClientError(
                    "PREVIEW_EXECUTION_UNKNOWN",
                    "The previous preview execution result is unknown",
                )
            if ticket.expires_at <= now:
                del self._preview_tickets[preview_id]
                raise RedundancyClientError(
                    "PREVIEW_EXPIRED",
                    "The preview has expired",
                )
            ticket.status = "executing"

        supervised_by_finding_id: dict[str, str] = {}
        try:
            for finding_id, target in ticket.targets_by_finding_id.items():
                executions = db.query(SupervisedExecutionRecord.execution_id).filter(
                    SupervisedExecutionRecord.session_id == session_id,
                    SupervisedExecutionRecord.action_identity == target.action_identity,
                    SupervisedExecutionRecord.state == "running",
                ).all()
                if len(executions) > 1:
                    raise _CleanupClaimBlocked(
                        "supervised execution identity is ambiguous"
                    )
                if executions:
                    supervised_by_finding_id[finding_id] = executions[0][0]
        except Exception as exc:
            db.rollback()
            self._mark_ticket_failed(preview_id)
            raise RedundancyClientError(
                "PREVIEW_EXECUTION_BLOCKED",
                "The preview could not uniquely bind supervised cleanup targets",
                status_code=409,
            ) from exc

        b1_targets = {
            finding_id: target
            for finding_id, target in ticket.targets_by_finding_id.items()
            if finding_id not in supervised_by_finding_id
        }
        root = None
        if b1_targets:
            root = self._root_binding_resolver(session_id)
            if not root.is_authoritative:
                with self._lock:
                    self._preview_tickets.pop(preview_id, None)
                code = (
                    "ROOT_PID_AMBIGUOUS"
                    if root.status == "ambiguous"
                    else "ROOT_PID_UNTRUSTED"
                    if root.status == "bound"
                    else "ROOT_PID_UNAVAILABLE"
                )
                raise RedundancyClientError(
                    code,
                    "The session root process cannot authorize execution",
                )

        control = CleanupControlService(db)
        claims_by_finding_id: dict[str, CleanupClaim] = {}
        try:
            request = control.create_request(
                session_id,
                preview_id,
                [
                    CleanupTargetSpec(
                        finding_id=finding_id,
                        target_kind="tool_execution",
                        action_identity=target.action_identity,
                        **(
                            {
                                "supervised_execution_id": supervised_by_finding_id[
                                    finding_id
                                ]
                            }
                            if finding_id in supervised_by_finding_id
                            else {"source_tool_use_id": target.tool_use_id}
                        ),
                    )
                    for finding_id, target in sorted(ticket.targets_by_finding_id.items())
                ],
                now,
            )
            if request.state == "requested":
                request = control.activate_request(session_id, request.request_id, now)
            if request is None or request.state != "active":
                raise _CleanupClaimBlocked("cleanup request could not be activated")
            db.commit()

            with db.begin_nested():
                for finding_id, target in sorted(b1_targets.items()):
                    claim = control.claim_b1(
                        session_id,
                        target.tool_use_id,
                        target.action_identity,
                        now,
                    )
                    if claim is None:
                        raise _CleanupClaimBlocked("cleanup target ownership unavailable")
                    claims_by_finding_id[finding_id] = claim
            db.commit()
        except CleanupControlConflict as exc:
            db.rollback()
            self._mark_ticket_failed(preview_id)
            raise RedundancyClientError(
                "PREVIEW_EXECUTION_UNKNOWN",
                "The preview execution result is unknown",
            ) from exc
        except Exception as exc:
            db.rollback()
            self._mark_ticket_failed(preview_id)
            raise RedundancyClientError(
                "PREVIEW_EXECUTION_BLOCKED",
                "The preview could not securely claim all cleanup targets",
                status_code=409,
            ) from exc

        keeper = None
        keeper_stopped = not bool(claims_by_finding_id)
        if claims_by_finding_id:
            keeper = _CleanupLeaseKeeper(
                db.get_bind(), session_id, claims_by_finding_id, self._preview_clock
            )
            keeper.start()

        def ensure_cleanup_ownership(
            finding_id: str, _target: LiveActionTarget
        ) -> None:
            nonlocal keeper_stopped
            if not keeper_stopped:
                assert keeper is not None
                keeper.stop()
                keeper_stopped = True
            claim = claims_by_finding_id[finding_id]
            renewed = control.renew_claim(
                session_id,
                claim.target_id,
                claim.claim_token,
                self._preview_clock(),
            )
            if renewed is None:
                raise _CleanupClaimBlocked("cleanup target ownership was lost")
            db.commit()

        try:
            if b1_targets:
                controller = self._controller_factory()
                probe = self._probe_factory()
                guard = self._make_guard(db, controller, probe)
                try:
                    report = guard.execute_selected_live_targets(
                        session_id,
                        root,
                        b1_targets,
                        {
                            finding_id: ticket.fingerprints_by_finding_id[finding_id]
                            for finding_id in b1_targets
                        },
                        operation_prefix=preview_id,
                        ownership_gate=ensure_cleanup_ownership,
                    )
                finally:
                    if not keeper_stopped:
                        assert keeper is not None
                        keeper.stop()
                        keeper_stopped = True
            else:
                report = GuardExecutionReport(status="complete", items=[])
        except PreviewStaleError as exc:
            try:
                self._complete_cleanup_claims(
                    db,
                    control,
                    session_id,
                    preview_id,
                    claims_by_finding_id,
                    outcome="preview_stale",
                    failure_reason=exc.code,
                )
            except Exception as persistence_exc:
                db.rollback()
                self._mark_ticket_failed(preview_id)
                raise RedundancyClientError(
                    "PREVIEW_EXECUTION_UNKNOWN",
                    "The preview execution result is unknown",
                ) from persistence_exc
            with self._lock:
                self._preview_tickets.pop(preview_id, None)
            raise RedundancyClientError(exc.code, str(exc), status_code=409) from exc
        except Exception as exc:
            try:
                self._complete_cleanup_claims(
                    db,
                    control,
                    session_id,
                    preview_id,
                    claims_by_finding_id,
                    outcome="execution_unknown",
                    failure_reason="PREVIEW_EXECUTION_UNKNOWN",
                )
            except Exception:
                db.rollback()
            self._mark_ticket_failed(preview_id)
            raise RedundancyClientError(
                "PREVIEW_EXECUTION_UNKNOWN",
                "The preview execution result is unknown",
            ) from exc

        reported_finding_ids = {item.finding_id for item in report.items}
        if any(item.status == "unknown" for item in report.items) or (
            claims_by_finding_id.keys() - reported_finding_ids
        ):
            try:
                self._complete_cleanup_claims(
                    db,
                    control,
                    session_id,
                    preview_id,
                    claims_by_finding_id,
                    outcome="execution_unknown",
                    failure_reason="PREVIEW_EXECUTION_UNKNOWN",
                )
            except Exception:
                db.rollback()
            self._mark_ticket_failed(preview_id)
            raise RedundancyClientError(
                "PREVIEW_EXECUTION_UNKNOWN",
                "The preview execution result is unknown",
            )

        # Each proven B1 kill is confirmed through the structured Store in
        # the same order the guard reported it.  If the external kill
        # already happened but the structured confirmation fails, the side
        # effect is exposed (CLAUDE_KILL_CONFIRMATION_FAILED) — never
        # re-executed, never reported as a clean success.
        for item in report.items:
            if item.action != "kill" or item.status == "failed":
                continue
            kill_plan = ticket.kill_plans_by_finding_id.get(item.finding_id)
            if kill_plan is None:
                continue
            try:
                self._legacy_adapter.record_confirmed_action(
                    db,
                    ClaudePlanRequest(
                        session_id=session_id,
                        finding_ids=(item.finding_id,),
                        policy_revision=ticket.policy_revision,
                        capability=InterventionCapability.PROCESS_KILL,
                        confirmation_source=InterventionTargetSource.KILL,
                    ),
                    kill_plan.targets[0].action.action_id,
                )
                db.commit()
            except (
                ClaudeAdapterError,
                InterventionPlanningError,
                InterventionTargetStoreError,
            ) as exc:
                db.rollback()
                self._mark_ticket_failed(preview_id)
                raise RedundancyClientError(
                    "CLAUDE_KILL_CONFIRMATION_FAILED",
                    "the process was terminated but its structured kill "
                    f"confirmation failed: {exc}",
                    status_code=409,
                ) from exc

        client_report = _execution_report(
            preview_id,
            report,
            {
                finding_id: preview_item
                for finding_id, preview_item in ticket.preview_items_by_finding_id.items()
                if finding_id not in supervised_by_finding_id
            },
            request.request_id,
        )
        execution_items = {item.finding_id: item for item in client_report.items}
        try:
            for finding_id, claim in claims_by_finding_id.items():
                item = execution_items[finding_id]
                completion = control.complete_claim(
                    session_id,
                    claim.target_id,
                    claim.claim_token,
                    f"{preview_id}:{finding_id}",
                    item.status,
                    self._preview_clock(),
                    failure_reason=(
                        item.reason_code if item.status == "failed" else None
                    ),
                )
                if completion is None:
                    raise RuntimeError("cleanup completion could not be persisted")
            db.commit()
        except Exception as exc:
            db.rollback()
            self._mark_ticket_failed(preview_id)
            raise RedundancyClientError(
                "PREVIEW_EXECUTION_UNKNOWN",
                "The preview execution result is unknown",
            ) from exc
        if supervised_by_finding_id:
            client_report = self._append_b2_results(
                db,
                control,
                client_report,
                session_id,
                request.request_id,
                supervised_by_finding_id,
            )
        with self._lock:
            current = self._preview_tickets.get(preview_id)
            if current is None:
                raise RedundancyClientError(
                    "PREVIEW_EXECUTION_UNKNOWN",
                    "The preview execution result is unknown",
                )
            current.status = "executed"
            current.result = client_report
        return client_report

    def _append_b2_results(
        self,
        db: DBSession,
        control: CleanupControlService,
        report: ClientExecutionReport,
        session_id: str,
        request_id: str,
        supervised_by_finding_id: dict[str, str],
    ) -> ClientExecutionReport:
        deadline = time.monotonic() + _CLEANUP_TERMINAL_WAIT_SECONDS
        snapshot = control.get_request(session_id, request_id, self._preview_clock())
        while snapshot is not None and any(
            target.finding_id in supervised_by_finding_id
            and target.state not in {"completed", "expired", "failed"}
            for target in snapshot.targets
        ) and time.monotonic() < deadline:
            time.sleep(_CLEANUP_TERMINAL_POLL_SECONDS)
            db.expire_all()
            snapshot = control.get_request(
                session_id, request_id, self._preview_clock()
            )
        if snapshot is None:
            raise RuntimeError("cleanup request disappeared during B2 wait")

        items = list(report.items)
        by_finding_id = {target.finding_id: target for target in snapshot.targets}
        for finding_id in sorted(supervised_by_finding_id):
            target = by_finding_id[finding_id]
            if (
                target.state == "completed"
                and target.outcome == "cancelled_by_user_cleanup"
            ):
                status = "killed"
                reason_code = "LIVE_PROCESS_TERMINATED"
            elif target.state in {"completed", "failed", "expired"}:
                status = "failed"
                reason_code = target.failure_reason or "OS_TERMINATION_FAILED"
            else:
                status = "undecidable"
                reason_code = "CLEANUP_PENDING"
            items.append(
                ClientExecutionItem(
                    finding_id=finding_id,
                    status=status,
                    reason_code=reason_code,
                    message=_execution_message(status),
                    mechanism="B2",
                    agent_contract="cancelled_by_user_cleanup",
                )
            )
        items.sort(key=lambda item: item.finding_id)
        counts = {
            name: sum(item.status == name for item in items)
            for name in (
                "killed",
                "skipped_not_running",
                "skipped_constrain_only",
                "no_longer_redundant",
                "undecidable",
                "failed",
            )
        }
        return ClientExecutionReport(
            preview_id=report.preview_id,
            cleanup_request_id=report.cleanup_request_id,
            status="partial" if counts["undecidable"] else report.status,
            items=items,
            killed_count=counts["killed"],
            skipped_count=(
                counts["skipped_not_running"]
                + counts["skipped_constrain_only"]
            ),
            no_longer_redundant_count=counts["no_longer_redundant"],
            undecidable_count=counts["undecidable"],
            failed_count=counts["failed"],
        )

    def _complete_cleanup_claims(
        self,
        db: DBSession,
        control: CleanupControlService,
        session_id: str,
        preview_id: str,
        claims_by_finding_id: dict[str, CleanupClaim],
        *,
        outcome: str,
        failure_reason: str,
    ) -> None:
        for finding_id, claim in claims_by_finding_id.items():
            completion = control.complete_claim(
                session_id,
                claim.target_id,
                claim.claim_token,
                f"{preview_id}:{finding_id}",
                outcome,
                self._preview_clock(),
                failure_reason=failure_reason,
            )
            if completion is None:
                raise RuntimeError("cleanup failure completion could not be persisted")
        db.commit()

    def get_cleanup_request(
        self,
        db: DBSession,
        session_id: str,
        request_id: str,
    ) -> CleanupRequestSnapshot:
        snapshot = CleanupControlService(db).get_request(
            session_id, request_id, self._preview_clock()
        )
        if snapshot is None:
            raise RedundancyClientError(
                "CLEANUP_REQUEST_NOT_FOUND",
                "The cleanup request is unknown for this session",
                status_code=404,
            )
        return snapshot

    def compile_constraints(
        self,
        db: DBSession,
        session_id: str,
        finding_ids: list[str],
        level: str,
        *,
        adapter_variant: str | None = None,
        policy_revision: str | None = None,
        categories: Sequence[str] = (),
        carriers: Mapping[str, bool] | None = None,
        runtime: object | None = None,
        audit_dir: str | None = None,
        hook_options: Mapping[str, object] | None = None,
        supervised_mode: str | None = None,
    ) -> ClientConstraintBundle:
        self._enforce_legacy_direct_session_gate(db, session_id)
        if adapter_variant is not None:
            return self._compile_claude_route(
                db,
                session_id,
                finding_ids,
                level,
                adapter_variant=adapter_variant,
                policy_revision=policy_revision,
                categories=categories,
                carriers=carriers,
                runtime=runtime,
                audit_dir=audit_dir,
                hook_options=hook_options,
                supervised_mode=supervised_mode,
            )
        selected_carriers = (
            {
                "a1": bool(carriers.get("a1", False)),
                "o2": bool(carriers.get("o2", False)),
                "b2": bool(carriers.get("b2", False)),
            }
            if carriers is not None
            else {"a1": True, "o2": False, "b2": False}
        )
        if supervised_mode is None:
            supervised_mode = "forced" if selected_carriers["b2"] else "off"
        if supervised_mode not in {"off", "voluntary", "forced"}:
            raise RedundancyClientError(
                "INVALID_SUPERVISED_MODE",
                "supervised_mode must be off, voluntary, or forced",
                status_code=422,
            )
        validate_level(level)
        tuple(dict.fromkeys(categories))
        selected_ids = sorted(_normalize_selection(finding_ids)) if finding_ids else []

        # Resolve ownership before constructing any hook artifact. This keeps
        # cross-session or unknown IDs from reaching the deploy compiler. A
        # category-only selection has no rows to own, so it skips this check.
        if selected_ids:
            self._selected_finding_records(db, session_id, selected_ids)

        # A Claude OTel session without an explicit variant is the retired
        # compile route: the variant must be named, never inferred. There is
        # no other route: Hermes and OpenClaw compile through their own
        # adapters, and the endpoint refuses them before this service runs.
        raise RedundancyClientError(
            "CLAUDE_ADAPTER_VARIANT_REQUIRED",
            "Claude constraint compilation requires an explicit adapter_variant",
            status_code=422,
        )

    def _compile_claude_route(
        self,
        db: DBSession,
        session_id: str,
        finding_ids: list[str],
        level: str,
        *,
        adapter_variant: str,
        policy_revision: str | None,
        categories: Sequence[str],
        carriers: Mapping[str, bool] | None,
        runtime: object | None,
        audit_dir: str | None,
        hook_options: Mapping[str, object] | None,
        supervised_mode: str | None,
    ) -> ClientConstraintBundle:
        """The explicit Claude compile route (modern carriers, or legacy o2).

        Fixed order: route/field validation -> per-carrier planning inside
        ONE savepoint -> artifact construction -> canonical/deployment id ->
        only then delivery in carrier+finding order.  An invalid finding
        aborts the whole bundle before a single receipt exists.
        """
        if adapter_variant == "modern":
            variant = AdapterVariant.MODERN
        elif adapter_variant == "legacy":
            variant = AdapterVariant.LEGACY
        else:
            raise RedundancyClientError(
                "INVALID_CLAUDE_ADAPTER_VARIANT",
                "adapter_variant must be modern or legacy",
                status_code=422,
            )
        if not isinstance(policy_revision, str) or not policy_revision.strip():
            raise RedundancyClientError(
                "CLAUDE_POLICY_REVISION_REQUIRED",
                "Claude constraint compilation requires a non-blank policy_revision",
                status_code=422,
            )
        if categories or hook_options is not None:
            # The compiled Claude routes are plan-driven: category/profile
            # re-authorization is never reachable from compile.
            raise RedundancyClientError(
                "CLAUDE_MODERN_FIELD_FORBIDDEN",
                "Claude compile rejects categories and hook_options",
                status_code=422,
            )
        selected_carriers = (
            {
                "a1": bool(carriers.get("a1", False)),
                "o2": bool(carriers.get("o2", False)),
                "b2": bool(carriers.get("b2", False)),
            }
            if carriers is not None
            else {"a1": True, "o2": False, "b2": False}
        )
        if not any(selected_carriers.values()):
            raise RedundancyClientError(
                "INVALID_CONSTRAINT_CARRIERS",
                "at least one carrier must be enabled",
                status_code=422,
            )
        if variant == AdapterVariant.LEGACY and (
            selected_carriers["a1"] or selected_carriers["b2"]
        ):
            # The a1 gate and the b2 carrier are modern-only; the legacy
            # compile route is o2-only by capability profile.
            raise RedundancyClientError(
                "UNSUPPORTED_INTERVENTION_CAPABILITY",
                "the legacy compile route supports only the o2 carrier",
                status_code=422,
            )
        if supervised_mode is None:
            supervised_mode = "forced" if selected_carriers["b2"] else "off"
        if supervised_mode not in {"off", "voluntary", "forced"}:
            raise RedundancyClientError(
                "INVALID_SUPERVISED_MODE",
                "supervised_mode must be off, voluntary, or forced",
                status_code=422,
            )
        if variant == AdapterVariant.LEGACY and supervised_mode != "off":
            raise RedundancyClientError(
                "INVALID_SUPERVISED_MODE",
                "the legacy compile route runs with supervised_mode off",
                status_code=422,
            )
        followup = _followup_options(runtime, session_id, variant, selected_carriers)
        safety_gate = _safety_gate_mode(runtime, variant, selected_carriers, audit_dir)
        selected_level = validate_level(level)
        if not finding_ids:
            raise RedundancyClientError(
                "CLAUDE_MODERN_FINDINGS_REQUIRED",
                "Claude compile requires at least one real finding id",
                status_code=422,
            )
        selected_ids = _normalize_selection(finding_ids)

        session = db.query(SessionModel).filter(SessionModel.id == session_id).first()
        if session is not None and _uses_native_diagnostics_graph(session.source_kind):
            raise RedundancyClientError(
                "CLAUDE_VARIANT_UNSUPPORTED_FOR_DIRECT_INGRESS",
                "native-direct sessions cannot take a Claude adapter variant",
                status_code=422,
            )

        adapter = (
            self._modern_adapter
            if variant == AdapterVariant.MODERN
            else self._legacy_adapter
        )
        carrier_capabilities = (
            ("a1", InterventionCapability.PRE_TOOL_DENY),
            ("o2", InterventionCapability.PROMPT_CONTEXT),
            ("b2", InterventionCapability.IN_FLIGHT_CANCEL),
        )

        # One savepoint around ALL planning: an invalid finding anywhere
        # rolls the session claim back with it — no half-completed claim.
        plans_by_carrier: dict[str, tuple[InterventionPlan, ...]] = {}
        savepoint = db.begin_nested()
        try:
            for carrier, capability in carrier_capabilities:
                if not selected_carriers[carrier]:
                    continue
                plans_by_carrier[carrier] = adapter.plan_selected(
                    db,
                    ClaudePlanRequest(
                        session_id=session_id,
                        finding_ids=tuple(selected_ids),
                        policy_revision=policy_revision,
                        capability=capability,
                    ),
                )
            savepoint.commit()
        except (
            ClaudeAdapterError,
            InterventionPlanningError,
            InterventionTargetStoreError,
        ) as exc:
            savepoint.rollback()
            raise self._claude_boundary_error(exc) from exc

        # Artifact construction: no renderer runs before every plan exists.
        db_url = _safe_hook_database_url(db)
        hook_runner_base = [*self._hook_runner_base_argv]
        settings_json: dict = {"hooks": {}}
        hook_runner: list[str] = []
        pattern_summary: list[str] = []

        if variant == AdapterVariant.MODERN:
            if selected_carriers["a1"]:
                a1_artifact = render_modern_session_hook_config(
                    plans=plans_by_carrier["a1"],
                    runtime_policy=RuntimePolicy(level=selected_level),
                    hook_runner_argv=[
                        *hook_runner_base,
                        "--hook-evaluate",
                        "--db-url",
                        db_url,
                    ],
                    audit_log=(
                        f"{audit_dir}/hook-evaluate.jsonl" if audit_dir else None
                    ),
                )
                if followup is not None:
                    # One runner per event: the a1 evaluator plus the
                    # passive followup bookkeeping (stages 2/3).
                    a1_artifact = apply_followup_registration(
                        a1_artifact, mode=followup[0], state_path=followup[1]
                    )
                a1_artifact = apply_safety_gate_registration(
                    a1_artifact, mode=safety_gate
                )
                settings_json = a1_artifact.settings_json_fragment
                hook_runner = list(a1_artifact.hook_runner_argv)
                pattern_summary = list(a1_artifact.pattern_summary)
            elif followup is not None:
                # b2 without a1: the passive followup hooks only -- no finding
                # is named, so no a1 rule is switched on for tracking.
                passive_artifact = render_followup_hook_config(
                    session_id=session_id,
                    policy_revision=policy_revision,
                    hook_runner_argv=[
                        *hook_runner_base,
                        "--hook-evaluate",
                        "--db-url",
                        db_url,
                    ],
                    mode=followup[0],
                    state_path=followup[1],
                )
                settings_json = passive_artifact.settings_json_fragment
                hook_runner = list(passive_artifact.hook_runner_argv)
            if selected_carriers["o2"]:
                o2_artifact = render_modern_context_hook_settings(
                    plans=plans_by_carrier["o2"],
                    hook_runner_argv=[*hook_runner_base, "--db-url", db_url],
                    audit_log=(
                        f"{audit_dir}/context-hook.jsonl" if audit_dir else None
                    ),
                )
                settings_json = _merge_hook_fragments(
                    settings_json, o2_artifact.settings_json_fragment
                )
                hook_runner = hook_runner or list(o2_artifact.hook_runner_argv)
            mcp_config_json: dict = {}
            if selected_carriers["b2"]:
                if runtime is None:
                    raise RedundancyClientError(
                        "RUNTIME_REQUIRED",
                        "carriers.b2 requires runtime session facts",
                        status_code=422,
                    )
                mcp_config_json = _supervised_mcp_template(
                    hook_runner_base,
                    db_url,
                    runtime,
                    source_session_id=session_id,
                    policy_revision=policy_revision,
                    finding_ids=tuple(selected_ids),
                    followup=followup,
                    safety_gate=(
                        (safety_gate, f"{audit_dir}/supervised-gate.jsonl")
                        if safety_gate != "off"
                        else None
                    ),
                )
            prompt_text = B2_STANDING_GUIDANCE if selected_carriers["b2"] else ""
        else:
            # Legacy o2: the prompt is the plans' own deny text, in plan
            # order; no settings, no runner, no MCP carrier.
            settings_json = {"hooks": {}}
            hook_runner = []
            mcp_config_json = {}
            prompt_text = "\n".join(
                plan.targets[0].deny_text for plan in plans_by_carrier["o2"]
            )

        delivery_order = [
            plan
            for carrier in ("a1", "o2", "b2")
            for plan in plans_by_carrier.get(carrier, ())
        ]
        delivery_receipt_ids = [plan.plan_id for plan in delivery_order]

        canonical = {
            "artifact_schema_version": 3,
            "source_session_id": session_id,
            "level": selected_level,
            "selected_finding_ids": selected_ids,
            "categories": [],
            "carriers": selected_carriers,
            "prompt_text": prompt_text,
            "settings_json": settings_json,
            "hook_runner_argv": hook_runner,
            "pattern_summary": pattern_summary,
            "skill_actions": [],
            "mcp_config_json": mcp_config_json,
            "supervised_mode": supervised_mode,
            "audit_dir": audit_dir,
            "hook_options": None,
            "session_scoped": True,
            "adapter_variant": variant.value,
            "policy_revision": policy_revision,
            "delivery_receipt_ids": delivery_receipt_ids,
        }
        canonical_json = json.dumps(
            canonical,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        deployment_id = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

        # Delivery happens only after the whole bundle is determined.
        for plan in delivery_order:
            adapter.deliver(plan)

        return ClientConstraintBundle(
            deployment_id=deployment_id,
            artifact_schema_version=3,
            source_session_id=session_id,
            level=selected_level,
            selected_finding_ids=selected_ids,
            prompt_text=prompt_text,
            settings_json=settings_json,
            hook_runner_argv=hook_runner,
            pattern_summary=pattern_summary,
            skill_actions=[],
            session_scoped=True,
            status="compiled",
            canonical=canonical,
            canonical_json=canonical_json,
            carriers=selected_carriers,
            mcp_config_json=mcp_config_json,
            supervised_mode=supervised_mode,
            adapter_variant=variant.value,
            policy_revision=policy_revision,
            delivery_receipt_ids=delivery_receipt_ids,
        )

    @staticmethod
    def _claude_boundary_error(exc: Exception) -> RedundancyClientError:
        """Preserve a coded adapter/planning/store error verbatim.

        Store content conflicts and corrupt rows carried a side-effect-free
        read/write state, so they keep 409; every other coded Claude
        boundary error is a 422 request error.
        """
        code = getattr(exc, "code", "CLAUDE_CONSTRAINT_COMPILE_FAILED")
        status_code = (
            409
            if code
            in {
                "INTERVENTION_TARGET_CONTENT_CONFLICT",
                "CORRUPT_INTERVENTION_TARGET_RECORD",
            }
            else 422
        )
        return RedundancyClientError(code, str(exc), status_code=status_code)

    def _make_guard(self, db: DBSession, controller: object, probe: object) -> object:
        if self._guard_factory is not None:
            return self._guard_factory(db, controller, probe)
        return CurrentStateGuard(db, controller, probe)

    def _selected_finding_records(
        self,
        db: DBSession,
        session_id: str,
        finding_ids: list[str],
    ) -> tuple[list[RedundancyFindingRecord], dict[str, BehaviorNodeRecord]]:
        rows = (
            db.query(RedundancyFindingRecord)
            .filter(
                RedundancyFindingRecord.session_id == session_id,
                RedundancyFindingRecord.id.in_(finding_ids),
            )
            .all()
        )
        by_id = {row.id: row for row in rows}
        if len(by_id) != len(finding_ids):
            raise RedundancyClientError(
                "INVALID_FINDING_SELECTION",
                "Every finding must belong to the requested session",
                status_code=422,
            )
        node_ids = {row.node_id for row in rows}
        node_rows = (
            db.query(BehaviorNodeRecord)
            .filter(
                BehaviorNodeRecord.session_id == session_id,
                BehaviorNodeRecord.node_id.in_(node_ids),
            )
            .all()
            if node_ids
            else []
        )
        nodes = {node.node_id: node for node in node_rows}
        if any(
            not _is_actionable_finding_node(nodes.get(row.node_id))
            for row in rows
        ):
            raise RedundancyClientError(
                "INVALID_FINDING_SELECTION",
                "Every finding must refer to an actionable behavior",
                status_code=422,
            )
        return [by_id[finding_id] for finding_id in finding_ids], nodes

    def _reserve_preview_slot(self, now: datetime) -> None:
        for preview_id, ticket in list(self._preview_tickets.items()):
            if ticket.status != "executing" and ticket.expires_at <= now:
                del self._preview_tickets[preview_id]
        for preview_id, ticket in list(self._preview_tickets.items()):
            if ticket.status == "executed":
                del self._preview_tickets[preview_id]
        if len(self._preview_tickets) < self._preview_capacity:
            return
        previewed = [
            ticket
            for ticket in self._preview_tickets.values()
            if ticket.status == "previewed"
        ]
        if previewed:
            oldest = min(previewed, key=lambda ticket: ticket.created_at)
            del self._preview_tickets[oldest.preview_id]
        if len(self._preview_tickets) >= self._preview_capacity:
            raise RedundancyClientError(
                "PREVIEW_CAPACITY_EXHAUSTED",
                "All preview slots are currently executing",
                status_code=503,
            )

    def _mark_ticket_failed(self, preview_id: str) -> None:
        with self._lock:
            ticket = self._preview_tickets.get(preview_id)
            if ticket is not None:
                ticket.status = "failed"

    @staticmethod
    def _resolve_provider_key(provider: object) -> str:
        """Derive a stable key from the provider identity.

        Does NOT include the API key.  When the base URL or model changes
        old semantic caches are automatically invalidated.
        """
        base = getattr(provider, "_api_base", "") or ""
        model = getattr(provider, "_model", "") or ""
        if base or model:
            return f"{base}:{model}"
        return "unknown"

    @staticmethod
    def _close_provider(provider: object) -> None:
        """Safely close *provider* if it supports ``close()``."""
        close = getattr(provider, "close", None)
        if close is not None:
            try:
                close()
            except Exception:
                pass

    @staticmethod
    def _can_skip_analysis(
        db: DBSession,
        session_id: str,
        run: "RedundancyAnalysisRun",
        *,
        algorithm_version: str | None = None,
        provider_key: str | None = None,
    ) -> bool:
        """Return True when *run* proves the current revision is fully analysed.

        Conditions (all must be met):
        - The run has completed at least once (``last_success_at`` is set).
        - ``status == "complete"`` (no undecidable items, not partial/failed).
        - ``undecidable_count == 0``.
        - ``graph_revision == located_revision`` (graph and findings are in sync).
        - ``last_success_source_revision`` equals the current session revision.
        - ``algorithm_version`` matches (provider/key/version change → re-analyse).
        - ``provider_key`` matches (model/host change → re-analyse).
        """
        if run.last_success_at is None:
            return False
        if run.status != "complete":
            return False
        if (run.undecidable_count or 0) > 0:
            return False
        if (run.graph_revision or 0) != (run.located_revision or 0):
            return False

        session = db.get(SessionModel, session_id)
        current_revision = session.analysis_input_revision if session else 0
        if (run.last_success_source_revision or 0) != current_revision:
            return False

        if algorithm_version is not None and run.algorithm_version != algorithm_version:
            return False
        if provider_key is not None and run.provider_key != provider_key:
            return False

        return True

    @staticmethod
    def _status_for(report: LocatorReport, provider_available: bool) -> str:
        del provider_available
        if report.undecidable_count > 0:
            return "partial"
        return "complete"

    @staticmethod
    def _get_or_create_run(db: DBSession, session_id: str) -> RedundancyAnalysisRun:
        run = (
            db.query(RedundancyAnalysisRun)
            .filter(RedundancyAnalysisRun.session_id == session_id)
            .one_or_none()
        )
        if run is None:
            run = RedundancyAnalysisRun(session_id=session_id)
            db.add(run)
            db.flush()
        return run

    @staticmethod
    def _finding_count(db: DBSession, session_id: str) -> int:
        return (
            db.query(RedundancyFindingRecord)
            .filter(RedundancyFindingRecord.session_id == session_id)
            .count()
        )

    @staticmethod
    def _empty_state(session_id: str) -> ClientSessionState:
        return ClientSessionState(
            session_id=session_id,
            analysis=ClientAnalysis(
                status="not_started",
                provider_available=None,
                graph_node_count=0,
                graph_edge_count=0,
                candidate_count=0,
                finding_count=0,
                undecidable_count=0,
                error_code=None,
                error_message=None,
                last_success_at=None,
                updated_at=None,
                span_summary=_empty_span_summary(),
                legacy_policy_revision=None,
            ),
            findings=[],
        )

    def _finding_to_dto(
        self,
        record: RedundancyFindingRecord,
        node: BehaviorNodeRecord | None,
        *,
        can_constrain_future: bool,
    ) -> ClientFinding:
        return ClientFinding(
            finding_id=record.id,
            session_id=record.session_id,
            node_id=record.node_id,
            span_id=record.span_id,
            display_label=(
                node.what
                if node is not None and node.what
                else _CATEGORY_LABELS.get(record.category, record.category)
            ),
            category=record.category,
            decided_by=record.decided_by or "structural",
            rationale=record.rationale or "",
            criteria=record.criteria or {},
            evidence=record.evidence or {},
            chain_signature=record.chain_signature,
            token_usage=_token_usage(record, node),
            current_execution=self._resolve_current_execution(record, node),
            can_constrain_future=can_constrain_future,
            kind=record.kind,
        )

    def _resolve_current_execution(
        self,
        record: RedundancyFindingRecord,
        node: BehaviorNodeRecord | None,
    ) -> ClientCurrentExecution:
        current, _target = self._resolve_current_target(record, node)
        return current

    def _resolve_current_target(
        self,
        record: RedundancyFindingRecord,
        node: BehaviorNodeRecord | None,
        root: SessionRootBinding | None = None,
    ) -> tuple[ClientCurrentExecution, LiveActionTarget | None]:
        decided_by = record.decided_by or "structural"
        entity_keys = node.entity_keys if node is not None and node.entity_keys else {}
        tool_name = entity_keys.get("tool_name")
        action_identity = entity_keys.get("action_identity")
        tool_use_id = (
            str(entity_keys["tool_use_id"])
            if entity_keys.get("tool_use_id")
            else None
        )
        # A historic ``tw:action:`` identity is read-only: current-state
        # cleanup never targets it, whatever its category.
        if tool_use_id and tool_use_id.startswith("tw:action:"):
            return (
                _current_execution("unavailable", "LEGACY_DIRECT_ACTION_READ_ONLY"),
                None,
            )
        if decided_by != "structural":
            return (
                _current_execution("constrain_only", "FINDING_NOT_ONLINE_ELIGIBLE"),
                None,
            )

        # FIX-D3 (Plan 14): killability = process reality, not tool name. Only
        # an external action with a computed action_identity can resolve to a
        # unique live external process; when present, attempt live resolution
        # under a trusted root REGARDLESS of tool name. The rule-7 root gate is
        # unchanged (untrusted/ambiguous root -> honest reason code).
        if isinstance(tool_name, str) and isinstance(action_identity, str) and action_identity:
            root = root or self._root_binding_resolver(record.session_id)
            if root.status == "ambiguous":
                return _current_execution("ambiguous", "ROOT_PID_AMBIGUOUS"), None
            if root.status != "bound":
                return _current_execution("unavailable", "ROOT_PID_UNAVAILABLE"), None
            if not root.can_authorize_kill:
                return _current_execution("unavailable", "ROOT_PID_UNTRUSTED"), None

            resolution = self._live_action_registry.resolve_finding(
                FindingLiveSelector(
                    finding_id=record.id,
                    node_id=record.node_id,
                    category=record.category,
                    decided_by=decided_by,
                    tool_name=tool_name,
                    action_identity=action_identity,
                    tool_use_id=tool_use_id,
                )
            )
            if resolution.status == "running_external":
                target = resolution.target
                if (
                    target is None
                    or target.session_id != record.session_id
                    or target.root.pid != root.pid
                    or target.root.create_time != root.create_time
                    or target.root_generation != root.generation
                    or target.root_provenance != root.provenance
                ):
                    return (
                        _current_execution("ambiguous", "PROCESS_MATCH_AMBIGUOUS"),
                        None,
                    )
            current = ClientCurrentExecution(
                status=resolution.status,
                reason_code=resolution.reason_code,
                process_count=resolution.process_count,
                can_kill_now=(
                    resolution.status == "running_external"
                    and resolution.process_count > 0
                ),
                observed_at=resolution.observed_at,
            )
            return current, resolution.target if current.can_kill_now else None

        # No qualifying action_identity: there is no killable external process
        # for this finding. The tool name now only chooses HOW we explain that
        # (FIX-D3) — an in-process Claude tool (Edit/Read/...) has no separate
        # terminable child; a remote request (llm_request/... or an
        # ``llm_decision`` node, which carries no tool name at all) has no
        # local PID; anything else simply lacks an action identity to resolve.
        if tool_name in _IN_PROCESS_TOOLS:
            return _current_execution("constrain_only", "IN_PROCESS_TOOL"), None
        node_kind = node.kind if node is not None else None
        if tool_name in _REMOTE_REQUEST_TOOLS or node_kind in _REMOTE_REQUEST_KINDS:
            return _current_execution("constrain_only", "REMOTE_REQUEST"), None
        return _current_execution("unavailable", "ACTION_IDENTITY_MISSING"), None

    @staticmethod
    def _finding_sort_key(
        record: RedundancyFindingRecord,
        node: BehaviorNodeRecord | None,
    ) -> tuple[bool, int, str, str]:
        total = _token_usage(record, node).total
        created_at = record.created_at.isoformat() if record.created_at else ""
        return (total is None, -(total or 0), created_at, record.id)

__all__ = [
    "ClientAnalysis",
    "ClientCategorySpanSummary",
    "ClientConstraintBundle",
    "ClientCurrentExecution",
    "ClientExecutionItem",
    "ClientExecutionReport",
    "ClientFinding",
    "ClientPreview",
    "ClientPreviewItem",
    "ClientSessionState",
    "ClientSpanComposition",
    "ClientSpanSummary",
    "ClientTokenUsage",
    "RedundancyClientError",
    "RedundancyClientService",
    "SessionAnalysisResult",
]
