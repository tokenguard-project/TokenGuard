"""The strict two-sided OpenClawAdapter (phase 8 continuation).

One object is the whole OpenClaw boundary. Its observation side reads only
the 8A ledger (``bound`` correlation records) and the attributed
``openclaw.*`` raw spans of one session and delegates every mapping decision
to the fixed graph dialect. Its intervention side plans and confirms through
the shared Planner/Store public APIs — same categories, same deny kinds,
same deny text — with the ``openclaw-intervention-plan-v1`` canonical id.
Nothing here invents a decision from legacy audit JSON, a tool target, a
PID or the redaction markers: the only OpenClaw action identity is the one
byte recipe the dialect produced.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Literal, cast

from sqlalchemy import select
from sqlalchemy.orm import Session as DBSession

from src.engine.agent_adapters.contracts import (
    ActionResourceObservation,
    AdapterHealth,
    AdapterHealthStatus,
    AdapterVariant,
    AgentAdapterKey,
    AgentKind,
    DeliveryReceipt,
    DeliveryStatus,
    IngressKind,
    InterventionAdapter,
    InterventionCapability,
    InterventionPlan,
    ObservationAdapter,
    ObservationBatch,
)
from src.engine.agent_adapters.deny_text import (
    DenyKind,
    DenyTextContractError,
    fires_on_for,
)
from src.engine.agent_adapters.intervention_planner import (
    InterventionPlanner,
    LocatorFindingForIntervention,
)
from src.engine.agent_adapters.intervention_target_store import (
    InterventionTargetSource,
    InterventionTargetStore,
    StoredInterventionTarget,
)
from src.engine.agent_adapters.registry import (
    AgentAdapterRegistry,
    RegisteredAgentAdapter,
)
from src.engine.detection.redundancy.contracts import (
    ALLOWED_REDUNDANCY_CATEGORIES,
)
from src.engine.detection.redundancy.kinds import RedundancyKindError, allows_in_flight
from src.engine.modeling.graph.edges import CausalGraph
from src.engine.modeling.graph.openclaw import (
    OpenClawOtelGraphError,
    build_openclaw_otel_graph,
)
from src.engine.platform.storage.models import (
    BehaviorNodeRecord,
    OpenClawActionCorrelationRecord,
    OtelSpan,
    RedundancyAnalysisRun,
    RedundancyFindingRecord,
)
from src.engine.platform.storage.models import Session as SessionModel

OpenClawContextStatus = Literal["not_ready", "empty", "prompt", "error"]

_TOOL_SPAN_NAME = "openclaw.tool.execution"

@dataclass(frozen=True)
class _ResolvedOpenClawFinding:
    """The validated locator facts for one finding, ready for the planner."""

    finding_id: str
    node_id: str
    category: str
    action_identity: str
    action_display: str
    kind: str | None = None


class OpenClawAdapterError(ValueError):
    """An OpenClaw-specific boundary input or state was invalid."""

    code: str

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        message = code if not detail else f"{code}: {detail}"
        super().__init__(message)


def _is_blank(value: object) -> bool:
    return not isinstance(value, str) or not value.strip()


def _deny_kind_for_category(category: str, kind: str | None = None) -> DenyKind:
    """The planning deny kind from the shared ``fires_on_for`` table.

    The same table as the Claude and Hermes routes, so the text is always
    the category's own; a redundancy *kind* is only checked, never used to
    choose wording.
    """
    try:
        return fires_on_for(category, kind)
    except DenyTextContractError as exc:
        if exc.code == "UNKNOWN_FIRES_ON_CATEGORY":
            raise OpenClawAdapterError(
                "OPENCLAW_FINDING_CATEGORY_INVALID",
                f"category {category!r} not in "
                f"{sorted(ALLOWED_REDUNDANCY_CATEGORIES)}",
            ) from None
        raise OpenClawAdapterError("OPENCLAW_FINDING_KIND_INVALID", str(exc)) from None


def _canonical_plan_id(
    *,
    session_id: str,
    capability: str,
    policy_revision: str,
    finding_id: str,
    category: str,
    action_identity: str,
    target_display: str,
    deny_kind: str,
    kind: str | None = None,
) -> str:
    """SHA-256 of the complete canonical plan JSON, per §1.5.

    A redundancy kind joins the payload only when present.
    """
    payload = {
        "schema": "openclaw-intervention-plan-v1",
        "agent_kind": "openclaw",
        "variant": AdapterVariant.DEFAULT.value,
        "session_id": session_id,
        "capability": capability,
        "policy_revision": policy_revision,
        "finding_id": finding_id,
        "category": category,
        "action_identity": action_identity,
        "target_display": target_display,
        "deny_kind": deny_kind,
    }
    if kind is not None:
        payload["kind"] = kind
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Carriers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OpenClawGraphObservation:
    """The only raw carrier ``normalize`` accepts."""

    session_id: str
    graph: CausalGraph
    resource_observations: tuple[ActionResourceObservation, ...]


@dataclass(frozen=True)
class OpenClawPlanRequest:
    """One explicit OpenClaw planning request over located findings."""

    session_id: str
    finding_ids: tuple[str, ...]
    policy_revision: str
    capability: InterventionCapability


@dataclass(frozen=True)
class OpenClawContextResult:
    """Stable data contract consumed by the OpenClaw turn bridge."""

    session_id: str
    analysis_revision: int
    status: OpenClawContextStatus
    prompt_text: str | None = None
    prompt_sha256: str | None = None
    error_code: str | None = None


@dataclass(frozen=True)
class OpenClawGateDecision:
    """The answer one ``before_tool_call`` gate query gets, and no more."""

    session_id: str
    decision: Literal["allow", "block"]
    message: str | None = None


@dataclass(frozen=True)
class OpenClawConfirmedTarget:
    """The gate carrier for one real cancel/kill confirmation."""

    target: str
    kind: Literal["cancel", "kill"]
    display_command: str
    deny_reason: str


@dataclass(frozen=True)
class OpenClawConfirmedMap:
    """Confirmed carriers by action identity, plus rows that abstained."""

    targets: dict[str, OpenClawConfirmedTarget]
    abstained: tuple[tuple[str, str], ...]


_CLIENT_HEALTH_STATUSES = frozenset({"healthy", "degraded", "unavailable"})


@dataclass(frozen=True)
class OpenClawClientHealthReport:
    """The plugin's own health snapshot, posted to the health route."""

    client_instance_id: str
    status: str
    reason_code: str | None
    failed_request_count: int

    def __post_init__(self) -> None:
        if _is_blank(self.client_instance_id):
            raise OpenClawAdapterError(
                "INVALID_OPENCLAW_CLIENT_HEALTH",
                "client_instance_id must be a non-blank string",
            )
        if self.status not in _CLIENT_HEALTH_STATUSES:
            raise OpenClawAdapterError(
                "INVALID_OPENCLAW_CLIENT_HEALTH",
                f"status {self.status!r} not in {sorted(_CLIENT_HEALTH_STATUSES)}",
            )
        if self.status == "healthy":
            if self.reason_code is not None:
                raise OpenClawAdapterError(
                    "INVALID_OPENCLAW_CLIENT_HEALTH",
                    "a healthy client report must not carry a reason_code",
                )
        elif _is_blank(self.reason_code):
            raise OpenClawAdapterError(
                "INVALID_OPENCLAW_CLIENT_HEALTH",
                f"status {self.status!r} requires a non-blank reason_code",
            )
        if (
            isinstance(self.failed_request_count, bool)
            or not isinstance(self.failed_request_count, int)
            or self.failed_request_count < 0
        ):
            raise OpenClawAdapterError(
                "INVALID_OPENCLAW_CLIENT_HEALTH",
                "failed_request_count must be a non-negative integer",
            )


# ---------------------------------------------------------------------------
# Preflight helpers
# ---------------------------------------------------------------------------


def _require_openclaw_session(db: DBSession, session_id: str) -> SessionModel:
    """Steps 1 of the fixed preflight: an exact otel_raw/openclaw/otel claim."""
    session = db.get(SessionModel, session_id)
    if session is None:
        raise OpenClawAdapterError(
            "OPENCLAW_SESSION_NOT_FOUND",
            f"session {session_id!r} does not exist",
        )
    if (
        session.source_kind != "otel_raw"
        or session.agent_kind != AgentKind.OPENCLAW.value
        or session.ingress_kind != IngressKind.OTEL.value
    ):
        raise OpenClawAdapterError(
            "OPENCLAW_SESSION_IDENTITY_MISMATCH",
            f"session {session_id!r} is "
            f"({session.source_kind!r}, {session.agent_kind!r}, "
            f"{session.ingress_kind!r}); only otel_raw/openclaw/otel is "
            "claimed by this adapter",
        )
    return session


def _bound_records(
    db: DBSession, session_id: str
) -> list[OpenClawActionCorrelationRecord]:
    return (
        db.query(OpenClawActionCorrelationRecord)
        .filter(
            OpenClawActionCorrelationRecord.session_id == session_id,
            OpenClawActionCorrelationRecord.state == "bound",
        )
        .all()
    )


def _analysis_run(db: DBSession, session_id: str) -> RedundancyAnalysisRun | None:
    return (
        db.query(RedundancyAnalysisRun)
        .filter(RedundancyAnalysisRun.session_id == session_id)
        .one_or_none()
    )


def _require_ready_analysis(
    db: DBSession, session_id: str
) -> tuple[SessionModel, int, str]:
    """A session whose located analysis may be planned from."""
    session = _require_openclaw_session(db, session_id)
    run = _analysis_run(db, session_id)
    if run is None or run.status in {"not_started", "pending", "running"}:
        raise OpenClawAdapterError(
            "OPENCLAW_ANALYSIS_NOT_READY",
            f"session {session_id!r} has no located analysis yet "
            f"(status {None if run is None else run.status!r})",
        )
    if run.status == "failed":
        raise OpenClawAdapterError(
            cast(str | None, run.error_code) or "ANALYSIS_FAILED",
            f"session {session_id!r} analysis failed",
        )
    if run.status not in {"complete", "partial"}:
        raise OpenClawAdapterError(
            "INVALID_ANALYSIS_STATUS",
            f"session {session_id!r} analysis status {run.status!r} is not "
            "one this adapter may plan from",
        )
    located_revision = int(run.located_revision or 0)
    if located_revision <= 0:
        raise OpenClawAdapterError(
            "OPENCLAW_ANALYSIS_NOT_READY",
            f"session {session_id!r} has no located revision yet",
        )
    return (
        session,
        located_revision,
        f"openclaw-locator-v1:{located_revision}",
    )


# ---------------------------------------------------------------------------
# The adapter
# ---------------------------------------------------------------------------


class OpenClawAdapter(ObservationAdapter, InterventionAdapter):
    """The strict OpenClaw boundary: one instance is exactly one route."""

    def __init__(
        self,
        *,
        registry: AgentAdapterRegistry,
        target_store: InterventionTargetStore | None = None,
    ) -> None:
        if not isinstance(registry, AgentAdapterRegistry):
            raise OpenClawAdapterError(
                "INVALID_OPENCLAW_REGISTRY",
                f"registry {registry!r} must be the caller-owned "
                "AgentAdapterRegistry",
            )
        self._key = AgentAdapterKey(AgentKind.OPENCLAW, AdapterVariant.DEFAULT)
        self._capabilities = registry.profile_for(self._key).capabilities
        self._registry = registry
        self._target_store = (
            target_store if target_store is not None else InterventionTargetStore()
        )
        self._planner = InterventionPlanner(registry)
        self._health = AdapterHealth(
            adapter_key=self._key,
            status=AdapterHealthStatus.HEALTHY,
            reason_code=None,
        )

    # -- Route identity -----------------------------------------------------

    @property
    def key(self) -> AgentAdapterKey:
        return self._key

    @property
    def ingress_kind(self) -> IngressKind:
        return IngressKind.OTEL

    @property
    def capabilities(self) -> frozenset[InterventionCapability]:
        return self._capabilities

    # -- Observation side ---------------------------------------------------

    def build_graph_observation(
        self, db: DBSession, session_id: str
    ) -> OpenClawGraphObservation:
        """Build the observation from the session's own proven 8A facts only.

        The session must exist with exactly ``otel_raw``/``openclaw``/
        ``otel`` and at least one ``bound`` correlation record; the mapped
        spans are exactly those raw rows already attributed to the session.
        The dialect enforces the per-tool-span bound-record invariant.
        """
        if _is_blank(session_id):
            raise OpenClawAdapterError(
                "INVALID_OPENCLAW_GRAPH_OBSERVATION",
                "session_id must be a non-blank string",
            )
        _require_openclaw_session(db, session_id)
        records = _bound_records(db, session_id)
        if not records:
            raise OpenClawAdapterError(
                "OPENCLAW_ACTION_CORRELATION_REQUIRED",
                f"session {session_id!r} has no bound correlation record",
            )
        spans = (
            db.query(OtelSpan)
            .filter(
                OtelSpan.session_id == session_id,
                OtelSpan.span_name.like("openclaw.%"),
            )
            .order_by(OtelSpan.span_id.asc())
            .all()
        )
        try:
            graph, observations = build_openclaw_otel_graph(
                session_id=session_id,
                spans=tuple(spans),
                correlations=tuple(records),
            )
        except OpenClawOtelGraphError as error:
            raise OpenClawAdapterError(
                error.code, str(error)
            ) from error
        return OpenClawGraphObservation(
            session_id=session_id,
            graph=graph,
            resource_observations=tuple(observations),
        )

    def normalize(self, raw: object) -> ObservationBatch:
        """Normalize the one accepted carrier into an observation batch."""
        if not isinstance(raw, OpenClawGraphObservation):
            raise OpenClawAdapterError(
                "INVALID_OPENCLAW_OBSERVATION",
                f"expected an OpenClawGraphObservation, got "
                f"{type(raw).__name__!r}; raw dicts and rows never cross "
                "this boundary",
            )
        if _is_blank(raw.session_id):
            raise OpenClawAdapterError(
                "INVALID_OPENCLAW_OBSERVATION",
                "session_id must be a non-blank string",
            )
        if not isinstance(raw.graph, CausalGraph):
            raise OpenClawAdapterError(
                "INVALID_OPENCLAW_OBSERVATION",
                f"graph must be a CausalGraph, got {type(raw.graph).__name__!r}",
            )
        if not isinstance(raw.resource_observations, tuple):
            raise OpenClawAdapterError(
                "INVALID_OPENCLAW_OBSERVATION",
                "resource_observations must be a tuple",
            )
        for node in raw.graph.nodes.values():
            if getattr(node, "session_id", None) != raw.session_id:
                raise OpenClawAdapterError(
                    "INVALID_OPENCLAW_OBSERVATION",
                    f"graph node {node.node_id!r} belongs to session "
                    f"{getattr(node, 'session_id', None)!r}, not "
                    f"{raw.session_id!r}",
                )
        for observation in raw.resource_observations:
            if not isinstance(observation, ActionResourceObservation):
                raise OpenClawAdapterError(
                    "INVALID_OPENCLAW_OBSERVATION",
                    "resource_observations must contain "
                    "ActionResourceObservation instances",
                )
            if observation.action.session_id != raw.session_id:
                raise OpenClawAdapterError(
                    "INVALID_OPENCLAW_OBSERVATION",
                    f"resource observation {observation.action.action_id!r} "
                    "belongs to another session",
                )
        return ObservationBatch(
            adapter_key=self._key,
            ingress_kind=IngressKind.OTEL,
            session_id=raw.session_id,
            graph=raw.graph,
            resource_observations=raw.resource_observations,
        )

    # -- Planning side ------------------------------------------------------

    def plan_selected(
        self, db: DBSession, request: OpenClawPlanRequest
    ) -> tuple[InterventionPlan, ...]:
        """One single-target plan per requested finding, in request order."""
        return self._plans_for_request(db, request)

    def _plans_for_request(
        self,
        db: DBSession,
        request: OpenClawPlanRequest,
        forced_deny_kind: DenyKind | None = None,
    ) -> tuple[InterventionPlan, ...]:
        self._validate_plan_request(request)
        resolved = self._resolve_locator_findings(db, request)
        plans: list[InterventionPlan] = []
        for finding in resolved:
            # A confirmation rebuilds the plan with the forced confirmed_*
            # deny kind, exactly as the Claude route does.
            deny_kind = forced_deny_kind or _deny_kind_for_category(
                finding.category, finding.kind
            )
            # The canonical id is fixed BEFORE the shared planner runs, so
            # the capability preflight happens before any deny text renders.
            plan_id = _canonical_plan_id(
                session_id=request.session_id,
                capability=request.capability.value,
                policy_revision=request.policy_revision,
                finding_id=finding.finding_id,
                category=finding.category,
                action_identity=finding.action_identity,
                target_display=finding.action_display,
                deny_kind=deny_kind,
                kind=finding.kind,
            )
            plans.append(
                self._planner.plan(
                    plan_id=plan_id,
                    adapter_key=self._key,
                    required_capability=request.capability,
                    policy_revision=request.policy_revision,
                    deny_kind=deny_kind,
                    findings=(
                        LocatorFindingForIntervention(
                            finding_id=finding.finding_id,
                            session_id=request.session_id,
                            category=finding.category,
                            action_identity=finding.action_identity,
                            target_display=finding.action_display,
                            kind=finding.kind,
                        ),
                    ),
                )
            )
        return tuple(plans)

    @staticmethod
    def _validate_plan_request(request: OpenClawPlanRequest) -> None:
        if not isinstance(request, OpenClawPlanRequest):
            raise OpenClawAdapterError(
                "INVALID_OPENCLAW_PLAN_REQUEST",
                f"expected an OpenClawPlanRequest, got {type(request).__name__!r}",
            )
        if (
            _is_blank(request.session_id)
            or _is_blank(request.policy_revision)
            or not isinstance(request.capability, InterventionCapability)
        ):
            raise OpenClawAdapterError(
                "INVALID_OPENCLAW_PLAN_REQUEST",
                "session_id/policy_revision must be non-blank strings and "
                "capability must be an InterventionCapability",
            )
        if not isinstance(request.finding_ids, tuple) or not request.finding_ids:
            raise OpenClawAdapterError(
                "INVALID_OPENCLAW_PLAN_REQUEST",
                "finding_ids must be a non-empty tuple",
            )
        seen: set[object] = set()
        for finding_id in request.finding_ids:
            if _is_blank(finding_id):
                raise OpenClawAdapterError(
                    "INVALID_OPENCLAW_PLAN_REQUEST",
                    f"finding_ids entries must be non-blank (got {finding_id!r})",
                )
            if finding_id in seen:
                raise OpenClawAdapterError(
                    "INVALID_OPENCLAW_PLAN_REQUEST",
                    f"finding_ids entries must be unique ({finding_id!r} twice)",
                )
            seen.add(finding_id)

    def _resolve_locator_findings(
        self, db: DBSession, request: OpenClawPlanRequest
    ) -> tuple[_ResolvedOpenClawFinding, ...]:
        """The fixed §1.5 seven-step preflight, in order, no fallback."""
        _require_openclaw_session(db, request.session_id)
        if not _bound_records(db, request.session_id):
            raise OpenClawAdapterError(
                "OPENCLAW_ACTION_CORRELATION_REQUIRED",
                f"session {request.session_id!r} has no bound correlation "
                "record",
            )
        resolved: list[_ResolvedOpenClawFinding] = []
        seen_action_identities: set[str] = set()
        for finding_id in request.finding_ids:
            finding = db.get(RedundancyFindingRecord, finding_id)
            if finding is None:
                raise OpenClawAdapterError(
                    "OPENCLAW_FINDING_NOT_FOUND",
                    f"finding {finding_id!r} does not exist",
                )
            if finding.session_id != request.session_id:
                raise OpenClawAdapterError(
                    "OPENCLAW_FINDING_SESSION_MISMATCH",
                    f"finding {finding_id!r} belongs to session "
                    f"{finding.session_id!r}, not {request.session_id!r}",
                )
            category = finding.category
            if (
                not isinstance(category, str)
                or category not in ALLOWED_REDUNDANCY_CATEGORIES
            ):
                raise OpenClawAdapterError(
                    "OPENCLAW_FINDING_CATEGORY_INVALID",
                    f"finding {finding_id!r} has category {category!r}, not "
                    f"in {sorted(ALLOWED_REDUNDANCY_CATEGORIES)}",
                )
            nodes = list(
                db.scalars(
                    select(BehaviorNodeRecord).where(
                        BehaviorNodeRecord.session_id == request.session_id,
                        BehaviorNodeRecord.node_id == finding.node_id,
                    )
                ).all()
            )
            if len(nodes) != 1:
                raise OpenClawAdapterError(
                    "OPENCLAW_FINDING_NODE_NOT_FOUND",
                    f"expected exactly one behavior node "
                    f"({request.session_id!r}, {finding.node_id!r}), "
                    f"found {len(nodes)}",
                )
            entity_keys = nodes[0].entity_keys
            action_identity = (
                entity_keys.get("action_identity")
                if isinstance(entity_keys, dict)
                else None
            )
            if not isinstance(action_identity, str) or not action_identity.strip():
                raise OpenClawAdapterError(
                    "OPENCLAW_ACTION_IDENTITY_REQUIRED",
                    f"node {finding.node_id!r} carries no non-blank "
                    "entity_keys['action_identity']",
                )
            action_command = (
                entity_keys.get("action_command")
                if isinstance(entity_keys, dict)
                else None
            )
            if not isinstance(action_command, str) or not action_command.strip():
                raise OpenClawAdapterError(
                    "OPENCLAW_ACTION_DISPLAY_REQUIRED",
                    f"node {finding.node_id!r} carries no non-blank "
                    "entity_keys['action_command']",
                )
            if action_identity in seen_action_identities:
                raise OpenClawAdapterError(
                    "DUPLICATE_OPENCLAW_ACTION_IDENTITY",
                    f"action_identity {action_identity!r} appears twice in "
                    "one plan request",
                )
            seen_action_identities.add(action_identity)
            _deny_kind_for_category(category, finding.kind)
            resolved.append(
                _ResolvedOpenClawFinding(
                    finding_id=finding_id,
                    node_id=nodes[0].node_id,
                    category=category,
                    action_identity=action_identity,
                    action_display=action_command,
                    kind=finding.kind,
                )
            )
        return tuple(resolved)

    # -- Confirmation writes ------------------------------------------------

    def record_manual_selection(
        self, db: DBSession, session_id: str, finding_ids: tuple[str, ...]
    ) -> tuple[DeliveryReceipt, ...]:
        """Persist the selected findings as structured MANUAL targets."""
        if _is_blank(session_id) or not isinstance(finding_ids, tuple) or not finding_ids:
            raise OpenClawAdapterError(
                "INVALID_OPENCLAW_MANUAL_REQUEST",
                "session_id must be non-blank and finding_ids must be a "
                "non-empty tuple",
            )
        _session, _located, policy_revision = _require_ready_analysis(
            db, session_id
        )
        plans = self._plans_for_request(
            db,
            OpenClawPlanRequest(
                session_id=session_id,
                finding_ids=finding_ids,
                policy_revision=policy_revision,
                capability=InterventionCapability.PRE_TOOL_DENY,
            ),
        )
        receipts: list[DeliveryReceipt] = []
        for plan in plans:
            records = self._target_store.record_confirmed(
                db, plan, source=InterventionTargetSource.MANUAL
            )
            for record in records:
                receipts.append(
                    DeliveryReceipt(
                        plan_id=plan.plan_id,
                        adapter_key=self._key,
                        status=DeliveryStatus.DELIVERED,
                        external_receipt_id=record.record_id,
                        reason_code=None,
                    )
                )
        return tuple(receipts)

    def record_confirmed_action(
        self,
        db: DBSession,
        session_id: str,
        *,
        action_identity: str | None,
        execution_id: str,
        cleanup_request_id: str | None,
        cleanup_target_id: str | None,
    ) -> DeliveryReceipt:
        """Record one proven supervised cancellation as a CANCEL target.

        Only an execution whose call carries an operator cancel snapshot
        (``request_supervised_cancel``) can be confirmed, and only when the
        claimed request, target and identity are exactly the snapshot's: a
        synthetic B2 request or any other cancellation has no real finding
        behind it and is refused.  The snapshot's finding is re-planned at
        the snapshot's policy revision with the forced ``confirmed_cancel``
        deny kind and written through the shared Store, whose own conflict
        checks (e.g. an older MANUAL row) surface unchanged.
        """
        snapshots = [
            (record.tool_evidence_json or {}).get("cancel") or {}
            for record in db.query(OpenClawActionCorrelationRecord)
            .filter(OpenClawActionCorrelationRecord.session_id == session_id)
            .all()
        ]
        matching = [snap for snap in snapshots if snap.get("execution_id") == execution_id]
        if len(matching) != 1:
            raise OpenClawAdapterError(
                "OPENCLAW_CANCEL_NOT_REQUESTED",
                f"execution {execution_id!r} has no operator cancel request",
            )
        snapshot = matching[0]
        if (
            snapshot.get("request_id") != cleanup_request_id
            or snapshot.get("target_id") != cleanup_target_id
            or snapshot.get("action_identity") != action_identity
        ):
            raise OpenClawAdapterError(
                "OPENCLAW_CANCEL_SNAPSHOT_MISMATCH",
                f"execution {execution_id!r} was cancelled by another request",
            )
        try:
            in_flight = allows_in_flight(snapshot.get("kind"))
        except RedundancyKindError:
            in_flight = False
        if not in_flight:
            raise OpenClawAdapterError(
                "OPENCLAW_CANCEL_KIND_REFUSED",
                f"a {snapshot.get('kind')} finding is never confirmed as a cancel",
            )
        (plan,) = self._plans_for_request(
            db,
            OpenClawPlanRequest(
                session_id=session_id,
                finding_ids=(snapshot["finding_id"],),
                policy_revision=snapshot["policy_revision"],
                capability=InterventionCapability.IN_FLIGHT_CANCEL,
            ),
            forced_deny_kind="confirmed_cancel",
        )
        if plan.targets[0].action.action_id != action_identity:
            raise OpenClawAdapterError(
                "OPENCLAW_CANCEL_SNAPSHOT_MISMATCH",
                f"finding {snapshot['finding_id']!r} no longer names this identity",
            )
        stored = self._target_store.record_confirmed(
            db, plan, source=InterventionTargetSource.CANCEL
        )
        return DeliveryReceipt(
            plan_id=plan.plan_id,
            adapter_key=self._key,
            status=DeliveryStatus.DELIVERED,
            external_receipt_id=stored[0].record_id,
            reason_code=None,
        )

    def confirmed_target_map(
        self, db: DBSession, session_id: str
    ) -> "OpenClawConfirmedMap":
        """The session's real cancel/kill rows as gate carriers.

        Only structured Store rows whose source is CANCEL or KILL are mapped
        (MANUAL selections are never a confirmation).  Each row's display is
        re-resolved from its own finding and node; a row whose identity can
        no longer be verified there abstains with a reason instead of
        blocking.
        """
        targets: dict[str, OpenClawConfirmedTarget] = {}
        abstained: list[tuple[str, str]] = []
        for stored in self._target_store.list_confirmed(db, session_id):
            if stored.source is InterventionTargetSource.CANCEL:
                kind: Literal["cancel", "kill"] = "cancel"
            elif stored.source is InterventionTargetSource.KILL:
                kind = "kill"
            else:
                continue
            action = stored.target.action
            finding = db.get(RedundancyFindingRecord, stored.target.finding_id)
            node = (
                db.scalars(
                    select(BehaviorNodeRecord).where(
                        BehaviorNodeRecord.session_id == action.session_id,
                        BehaviorNodeRecord.node_id == finding.node_id,
                    )
                ).one_or_none()
                if finding is not None and finding.session_id == action.session_id
                else None
            )
            keys = node.entity_keys if node is not None else None
            command = keys.get("action_command") if isinstance(keys, dict) else None
            if (
                not isinstance(keys, dict)
                or keys.get("action_identity") != action.action_id
                or _is_blank(command)
            ):
                abstained.append((stored.record_id, "OPENCLAW_CONFIRMED_TARGET_UNVERIFIABLE"))
                continue
            targets[action.action_id] = OpenClawConfirmedTarget(
                target=action.action_id,
                kind=kind,
                display_command=command,
                deny_reason=stored.target.deny_text,
            )
        return OpenClawConfirmedMap(targets=targets, abstained=tuple(abstained))

    def confirmed_targets(
        self, db: DBSession, session_id: str
    ) -> tuple[StoredInterventionTarget, ...]:
        """The session's structured confirmed targets, in Store order."""
        return self._target_store.list_confirmed(db, session_id)

    # -- Gate ---------------------------------------------------------------

    def gate(
        self, db: DBSession, session_id: str, action_identity: str
    ) -> OpenClawGateDecision:
        """Answer one gate query with the persisted structured target only."""
        if _is_blank(session_id) or _is_blank(action_identity):
            raise OpenClawAdapterError(
                "INVALID_OPENCLAW_GATE_REQUEST",
                "session_id and action_identity must be non-blank strings",
            )
        matches = [
            record
            for record in self._target_store.list_confirmed(db, session_id)
            if record.target.action.action_id == action_identity
        ]
        if not matches:
            return OpenClawGateDecision(session_id=session_id, decision="allow")
        if len(matches) > 1:
            raise OpenClawAdapterError(
                "DUPLICATE_OPENCLAW_CONFIRMED_TARGET",
                f"session {session_id!r} has {len(matches)} confirmed targets "
                f"for action identity {action_identity!r}",
            )
        return OpenClawGateDecision(
            session_id=session_id,
            decision="block",
            message=matches[0].target.deny_text,
        )

    # -- Context ------------------------------------------------------------

    def build_context(self, db: DBSession, session_id: str) -> OpenClawContextResult:
        """Emit the operator's active selection as prompt context.

        Same path as Claude's modern context route: plan the selected
        findings for PROMPT_CONTEXT, join their deny texts with ``"\\n"`` in
        selection order, and emit through the shared ``emit_context``
        (truncation, once-per-text throttle).  Located findings alone inject
        nothing; a disabled selection is ``empty`` and a stale one
        ``not_ready`` -- neither sends outdated text.
        """
        if _is_blank(session_id):
            raise OpenClawAdapterError(
                "INVALID_OPENCLAW_CONTEXT_REQUEST",
                "session_id must be a non-blank string",
            )
        try:
            _session, located_revision, policy_revision = _require_ready_analysis(
                db, session_id
            )
        except OpenClawAdapterError as error:
            session = db.get(SessionModel, session_id)
            revision = int(getattr(session, "analysis_input_revision", 0) or 0)
            if error.code == "OPENCLAW_ANALYSIS_NOT_READY":
                return OpenClawContextResult(
                    session_id=session_id,
                    analysis_revision=revision,
                    status="not_ready",
                )
            return OpenClawContextResult(
                session_id=session_id,
                analysis_revision=revision,
                status="error",
                error_code=error.code,
            )

        # Imported here: both modules import this one.
        from src.engine.agent_adapters.openclaw_intervention import (  # noqa: PLC0415
            OpenClawInterventionService,
        )
        from src.harness.hooks.openclaw_runtime import emit_openclaw_context  # noqa: PLC0415

        # The readiness tuple above is the state's own check, and the plans
        # come back at the context capability: readiness and selection are
        # each resolved exactly once for this request.
        state = OpenClawInterventionService(self).state(
            db,
            session_id,
            capability=InterventionCapability.PROMPT_CONTEXT,
            ready=(located_revision, policy_revision),
        )
        if state.status in ("not_ready", "stale"):
            return OpenClawContextResult(
                session_id=session_id,
                analysis_revision=located_revision,
                status="not_ready",
            )
        if state.status != "active":
            return OpenClawContextResult(
                session_id=session_id,
                analysis_revision=located_revision,
                status="empty",
            )
        plans = state.plans
        prompt_text = emit_openclaw_context(
            session_id, "\n".join(plan.targets[0].deny_text for plan in plans)
        )
        if prompt_text is None:
            return OpenClawContextResult(
                session_id=session_id,
                analysis_revision=located_revision,
                status="empty",
            )
        return OpenClawContextResult(
            session_id=session_id,
            analysis_revision=located_revision,
            status="prompt",
            prompt_text=prompt_text,
            prompt_sha256=hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
        )

    # -- Delivery -----------------------------------------------------------

    def deliver(self, plan: InterventionPlan) -> DeliveryReceipt:
        """OpenClaw delivers in band only: REJECTED with a fixed reason."""
        if (
            not isinstance(plan, InterventionPlan)
            or plan.adapter_key != self._key
            or plan.required_capability not in self._capabilities
        ):
            raise OpenClawAdapterError(
                "OPENCLAW_DELIVERY_PLAN_MISMATCH",
                f"plan is not bound to {self._key!r} with a capability of "
                f"{sorted(cap.value for cap in self._capabilities)}",
            )
        return DeliveryReceipt(
            plan_id=plan.plan_id,
            adapter_key=self._key,
            status=DeliveryStatus.REJECTED,
            external_receipt_id=None,
            reason_code="OPENCLAW_DELIVERY_NOT_SUPPORTED",
        )

    # -- Health -------------------------------------------------------------

    def health(self) -> AdapterHealth:
        return self._health

    def mark_backend_degraded(self, reason_code: str) -> AdapterHealth:
        """The ONLY health transition, reserved for the outer wire layer."""
        if _is_blank(reason_code):
            raise OpenClawAdapterError(
                "INVALID_OPENCLAW_HEALTH_REASON",
                "reason_code must be a non-blank string",
            )
        self._health = AdapterHealth(
            adapter_key=self._key,
            status=AdapterHealthStatus.DEGRADED,
            reason_code=reason_code,
        )
        return self._health

    def report_client_health(self, report: OpenClawClientHealthReport) -> AdapterHealth:
        """Record the plugin's snapshot; health only moves downward here."""
        if not isinstance(report, OpenClawClientHealthReport):
            raise OpenClawAdapterError(
                "INVALID_OPENCLAW_CLIENT_HEALTH",
                f"expected an OpenClawClientHealthReport, got "
                f"{type(report).__name__!r}",
            )
        if report.status != "healthy":
            self._health = AdapterHealth(
                adapter_key=self._key,
                status=AdapterHealthStatus.DEGRADED,
                reason_code=report.reason_code,
            )
        return self._health


def register_openclaw_route(registry: AgentAdapterRegistry) -> OpenClawAdapter:
    """Construct the adapter and complete a real two-sided registration."""
    adapter = OpenClawAdapter(registry=registry)
    registry.register(RegisteredAgentAdapter(adapter.key, adapter, adapter))
    return adapter


__all__ = [
    "OpenClawAdapter",
    "OpenClawAdapterError",
    "OpenClawClientHealthReport",
    "OpenClawContextResult",
    "OpenClawGateDecision",
    "OpenClawGraphObservation",
    "OpenClawPlanRequest",
    "register_openclaw_route",
]
