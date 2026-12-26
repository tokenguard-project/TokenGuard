"""The strict Hermes boundary: observation, planning, Store, health, ingress.

This is the only file that knows the Hermes carrier.  The shared planner,
target store, locator and resource binding know none of these names: they see
a DIRECT session, a ``CausalGraph``, an ``InterventionPlan`` and structured
Store rows, and every decision Hermes makes is expressed through them.

Three rules drive the whole module:

* an identity is never invented — a target without a plugin-supplied
  ``action_identity`` / ``action_display`` fails instead of being filled from
  the target, ``node.what``, a hash or the source kind;
* a session is never claimed — a Hermes request requires an existing session
  whose ``ingress_kind`` is ``direct`` and whose ``agent_kind`` is already
  ``hermes``; NULL, Claude and OpenClaw identities are all refused;
* the gate reads only structured ``intervention_targets`` rows — never the
  legacy ``Intervention.result`` JSON.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Literal, Mapping, Protocol, cast

from sqlalchemy import select
from sqlalchemy.orm import Session as DBSession

from src.engine.agent_adapters.contracts import (
    ActionIdentity,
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
    pending_resource_observation,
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
from src.engine.collection.ingestion.direct_agent_events import (
    DirectAgentEvent,
    DirectCommittedBatch,
    DirectDispatchStateConflict,
)
from src.engine.detection.redundancy.contracts import ALLOWED_REDUNDANCY_CATEGORIES
from src.engine.modeling.direct_agent_action import legacy_direct_action_identity
from src.engine.modeling.graph.direct_agent import (
    DirectAgentGraphBuilder,
    DirectGraphContext,
    DirectGraphDialect,
    DirectToolProjection,
)
from src.engine.modeling.graph.edges import CausalGraph
from src.engine.modeling.metrics.direct_resource_binding import (
    DirectBindingBatchReport,
    DirectBindingProtocol,
    bind_direct_batch_resources,
)
from src.engine.modeling.tool_action_identity import ExecutionMode, ToolActionIdentity
from src.engine.platform.storage.models import (
    BehaviorNodeRecord,
    DirectIngressDispatchRecord,
    RedundancyAnalysisRun,
    RedundancyFindingRecord,
)
from src.engine.platform.storage.models import (
    Session as SessionModel,
)

HermesContextStatus = Literal["not_ready", "empty", "prompt", "error"]

HERMES_SOURCE_KIND: Literal["hermes_diagnostics"] = "hermes_diagnostics"


class HermesAdapterError(ValueError):
    """A Hermes-specific boundary input or state was invalid."""

    code: str

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        message = code if not detail else f"{code}: {detail}"
        super().__init__(message)


def _is_blank(value: object) -> bool:
    """Return True when *value* is missing or whitespace-only."""
    return not isinstance(value, str) or not value.strip()


def _deny_kind_for_category(category: str, kind: str | None = None) -> DenyKind:
    """The planning deny kind for one allowed category (§1.6).

    It comes from the shared ``fires_on_for`` table, the same one the Claude
    route uses, so a redundancy *kind* is only checked against the category
    and never changes the text.  The confirmation path writes through the
    Store with MANUAL and never gets here.
    """
    try:
        return fires_on_for(category, kind)
    except DenyTextContractError as exc:
        if exc.code == "UNKNOWN_FIRES_ON_CATEGORY":
            raise HermesAdapterError(
                "HERMES_FINDING_CATEGORY_INVALID",
                f"category {category!r} not in "
                f"{sorted(ALLOWED_REDUNDANCY_CATEGORIES)}",
            ) from None
        raise HermesAdapterError("HERMES_FINDING_KIND_INVALID", str(exc)) from None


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
    """SHA-256 of the complete canonical plan JSON, per §1.6.

    A redundancy kind joins the payload only when present, so a kind-less
    plan keeps its historical id.
    """
    payload = {
        "schema": "hermes-intervention-plan-v1",
        "agent_kind": "hermes",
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
# Direct carriers: the Hermes graph dialect and binding protocol
# ---------------------------------------------------------------------------

# §1.4 fixes these four values for Hermes.  A Hermes graph therefore carries no
# legacy ``tw:`` node ids, legacy-shaped source refs or legacy ``TW-`` rule ids in new graphs.
HERMES_GRAPH_DIALECT = DirectGraphDialect(
    node_prefix="hermes",
    source_ref_type="direct_agent_event",
    tool_call_ref_type="direct_agent_tool_call",
    edge_prefix="DIRECT",
)


def _hermes_scoped_call_key(
    session_id: str, run_id: str, agent_id: str | None, raw_tool_call_id: str
) -> str:
    """Call-scoped identity for one Hermes tool call.

    Encodes ``(session_id, run_id, agent scope, raw tool-call id)`` so the same
    raw id in two agent scopes stays distinct.  This is a *node* identity: it is
    deliberately not the plugin's ``hermes:action:v1:`` action identity, which
    is per (tool, category, target) and would collide across repeated calls.
    """
    scope = (
        {"kind": "main", "id": "main"}
        if agent_id is None or agent_id == "main"
        else {"kind": "agent", "id": agent_id}
    )
    canonical = json.dumps(
        [session_id, run_id, scope, raw_tool_call_id],
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"hermes:call:v1:{digest}"


def _hermes_project_tool(
    tool_name: str,
    tool_category: str,
    target: str | None,
    data: Mapping[str, Any],
) -> DirectToolProjection:
    """Project a Hermes tool call onto the graph's entity keys.

    ``tool_name`` and the bounded ``target`` keep their existing treatment.  The
    action identity and display are projected **only** when the plugin supplied
    them on this event: nothing here hashes, recomputes or falls back to the
    target.
    """
    identity = data.get("action_identity")
    display = data.get("action_display")
    semantic_target = (
        target.strip() if isinstance(target, str) and target.strip() else None
    )
    return DirectToolProjection(
        raw_tool_name=tool_name,
        semantic_label=(
            f"{tool_name}: {semantic_target}" if semantic_target else tool_name
        ),
        semantic_target=semantic_target,
        canonical_tool_name=tool_name,
        action_command=(
            display if isinstance(display, str) and display.strip() else None
        ),
        action_identity=(
            identity if isinstance(identity, str) and identity.strip() else None
        ),
    )


HERMES_GRAPH_CONTEXT = DirectGraphContext(
    dialect=HERMES_GRAPH_DIALECT,
    project_tool=_hermes_project_tool,
    scoped_action_key=_hermes_scoped_call_key,
)

# The plugin's own tool categories decide whether an action may ever map onto a
# process; the display and target never do.  ``unknown`` is a real answer: the
# resolver turns it into NOT_APPLICABLE rather than guessing.
_EXTERNAL_TOOL_CATEGORIES = frozenset({"execute"})
_IN_PROCESS_TOOL_CATEGORIES = frozenset({"read", "write"})


def _hermes_execution_mode(tool_category: str) -> ExecutionMode:
    if tool_category in _EXTERNAL_TOOL_CATEGORIES:
        return "external"
    if tool_category in _IN_PROCESS_TOOL_CATEGORIES:
        return "in_process"
    return "unknown"


def _hermes_project_action(
    tool_name: str,
    tool_category: str,
    target: str | None,
    data: Mapping[str, Any],
) -> ToolActionIdentity:
    """Project a Hermes tool call onto the action the resolver may bind."""
    return ToolActionIdentity(
        tool_name=tool_name,
        execution_mode=_hermes_execution_mode(tool_category),
        command=data.get("action_display"),
        action_identity=data.get("action_identity"),
    )


HERMES_BINDING_PROTOCOL = DirectBindingProtocol(
    project_action=_hermes_project_action,
    # The shared event projection still writes the historical scoped key as the
    # AgentAction row id for every direct source, so this is the id the binder
    # must look up until the projection becomes source-aware.  The graph keeps
    # its own ``hermes:call:v1:`` identity either way.
    scoped_action_key=legacy_direct_action_identity,
    # Hermes hosts present no wrapper command line for the backend to strip;
    # saying so explicitly is what the binding protocol requires.
    normalize_argv=list,
)


# ---------------------------------------------------------------------------
# Immutable carriers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HermesGraphObservation:
    """The only raw carrier ``normalize`` accepts.

    ``build_graph_observation`` produces it; ``normalize`` only validates and
    wraps it.
    """

    session_id: str
    graph: CausalGraph
    resource_observations: tuple[ActionResourceObservation, ...]


@dataclass(frozen=True)
class HermesPlanRequest:
    """One explicit Hermes planning request over already-located findings."""

    session_id: str
    finding_ids: tuple[str, ...]
    policy_revision: str
    capability: InterventionCapability


@dataclass(frozen=True)
class HermesContextResult:
    """Stable data contract consumed by the Hermes turn bridge."""

    session_id: str
    analysis_revision: int
    status: HermesContextStatus
    prompt_text: str | None = None
    prompt_sha256: str | None = None
    error_code: str | None = None


@dataclass(frozen=True)
class HermesGateDecision:
    """The answer one ``pre_tool_call`` gate query gets, and nothing more."""

    session_id: str
    decision: Literal["allow", "block"]
    message: str | None = None


_CLIENT_HEALTH_STATUSES = frozenset({"healthy", "degraded", "unavailable"})


@dataclass(frozen=True)
class HermesClientHealthReport:
    """The plugin's own health snapshot, as posted with an events batch.

    Validated on construction: a healthy client carries no reason code, a
    degraded/unavailable one carries a non-blank one, and both counts are real
    non-negative integers.  A malformed report is refused here rather than
    silently ignored, and the outer wire layer turns that into a 422.
    """

    client_instance_id: str
    status: str
    reason_code: str | None
    queued_event_count: int
    dropped_event_count: int

    def __post_init__(self) -> None:
        if _is_blank(self.client_instance_id):
            raise HermesAdapterError(
                "INVALID_HERMES_CLIENT_HEALTH",
                "client_instance_id must be a non-blank string",
            )
        if self.status not in _CLIENT_HEALTH_STATUSES:
            raise HermesAdapterError(
                "INVALID_HERMES_CLIENT_HEALTH",
                f"status {self.status!r} not in {sorted(_CLIENT_HEALTH_STATUSES)}",
            )
        if self.status == "healthy":
            if self.reason_code is not None:
                raise HermesAdapterError(
                    "INVALID_HERMES_CLIENT_HEALTH",
                    "a healthy client report must not carry a reason_code",
                )
        elif _is_blank(self.reason_code):
            raise HermesAdapterError(
                "INVALID_HERMES_CLIENT_HEALTH",
                f"status {self.status!r} requires a non-blank reason_code",
            )
        for name, value in (
            ("queued_event_count", self.queued_event_count),
            ("dropped_event_count", self.dropped_event_count),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise HermesAdapterError(
                    "INVALID_HERMES_CLIENT_HEALTH",
                    f"{name} must be a non-negative integer, got {value!r}",
                )


@dataclass(frozen=True)
class _ResolvedHermesFinding:
    """The validated locator facts for one finding, ready for the planner."""

    finding_id: str
    node_id: str
    category: str
    action_identity: str
    action_display: str
    kind: str | None = None


@dataclass(frozen=True)
class _ReadyHermesAnalysis:
    """A session whose located analysis may be planned from."""

    session_id: str
    located_revision: int
    input_revision: int
    policy_revision: str


# ---------------------------------------------------------------------------
# Preflight helpers
# ---------------------------------------------------------------------------


def _require_hermes_session(db: DBSession, session_id: str) -> SessionModel:
    """Steps 1-2 of the fixed preflight: direct ingress and a real Hermes claim.

    A NULL ``agent_kind`` is *not* claimed here.  Claude and OpenClaw sessions
    are refused, and nothing is ever overwritten.
    """
    session = db.get(SessionModel, session_id)
    if session is None or session.ingress_kind != IngressKind.DIRECT.value:
        raise HermesAdapterError(
            "HERMES_SESSION_INGRESS_MISMATCH",
            f"session {session_id!r} does not exist or its ingress "
            f"{None if session is None else session.ingress_kind!r} is not 'direct'",
        )
    if session.agent_kind != AgentKind.HERMES.value:
        raise HermesAdapterError(
            "HERMES_SESSION_AGENT_KIND_MISMATCH",
            f"session {session_id!r} carries agent_kind "
            f"{session.agent_kind!r}, not 'hermes'; it is never claimed or "
            "overwritten",
        )
    return session


def _analysis_run(db: DBSession, session_id: str) -> RedundancyAnalysisRun | None:
    return (
        db.query(RedundancyAnalysisRun)
        .filter(RedundancyAnalysisRun.session_id == session_id)
        .one_or_none()
    )


def _require_ready_analysis(db: DBSession, session_id: str) -> _ReadyHermesAnalysis:
    """Raise a coded error unless the session has a located analysis to plan from.

    Only ``complete``/``partial`` runs with ``located_revision > 0`` qualify; a
    failed run surfaces its own error code, and an analysis status this phase
    does not know is ``INVALID_ANALYSIS_STATUS`` rather than a silent retry.
    """
    session = _require_hermes_session(db, session_id)
    run = _analysis_run(db, session_id)
    if run is None or run.status in {"not_started", "pending", "running"}:
        raise HermesAdapterError(
            "HERMES_ANALYSIS_NOT_READY",
            f"session {session_id!r} has no located analysis yet "
            f"(status {None if run is None else run.status!r})",
        )
    if run.status == "failed":
        raise HermesAdapterError(
            cast(str | None, run.error_code) or "ANALYSIS_FAILED",
            f"session {session_id!r} analysis failed",
        )
    if run.status not in {"complete", "partial"}:
        raise HermesAdapterError(
            "INVALID_ANALYSIS_STATUS",
            f"session {session_id!r} analysis status {run.status!r} is not one "
            "this adapter may plan from",
        )
    located_revision = int(run.located_revision or 0)
    if located_revision <= 0:
        raise HermesAdapterError(
            "HERMES_ANALYSIS_NOT_READY",
            f"session {session_id!r} has no located revision yet",
        )
    return _ReadyHermesAnalysis(
        session_id=session_id,
        located_revision=located_revision,
        input_revision=int(session.analysis_input_revision or 0),
        policy_revision=f"hermes-locator-v1:{located_revision}",
    )


def _resolve_hermes_locator_findings(
    db: DBSession, request: HermesPlanRequest
) -> tuple[_ResolvedHermesFinding, ...]:
    """Run the fixed §1.6 preflight and return the validated locator facts.

    Fixed order, no fallback anywhere:

    1. session exists and ``ingress_kind`` is exactly ``"direct"``;
    2. ``agent_kind`` is exactly ``hermes`` — never claimed, never overwritten;
    3. the finding exists and belongs to the request's session;
    4. its category is in the shared allowed enum;
    5. exactly one behavior node exists for (session_id, node_id);
    6. the node carries a non-blank ``entity_keys['action_identity']``;
    7. the node carries a non-blank ``entity_keys['action_command']``;
    8. two findings in one request never share an action identity.

    Steps 6/7 are never filled from ``semantic_target``, ``file_path``,
    ``node.what``, a tool hash, the source kind, a PID or legacy JSON.
    """
    _require_hermes_session(db, request.session_id)

    resolved: list[_ResolvedHermesFinding] = []
    seen_action_identities: set[str] = set()
    for finding_id in request.finding_ids:
        finding = db.get(RedundancyFindingRecord, finding_id)
        if finding is None:
            raise HermesAdapterError(
                "HERMES_FINDING_NOT_FOUND",
                f"finding {finding_id!r} does not exist",
            )
        if finding.session_id != request.session_id:
            raise HermesAdapterError(
                "HERMES_FINDING_SESSION_MISMATCH",
                f"finding {finding_id!r} belongs to session "
                f"{finding.session_id!r}, not {request.session_id!r}",
            )
        category = finding.category
        if not isinstance(category, str) or category not in ALLOWED_REDUNDANCY_CATEGORIES:
            raise HermesAdapterError(
                "HERMES_FINDING_CATEGORY_INVALID",
                f"finding {finding_id!r} has category {category!r}, not in "
                f"{sorted(ALLOWED_REDUNDANCY_CATEGORIES)}",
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
            raise HermesAdapterError(
                "HERMES_FINDING_NODE_NOT_FOUND",
                f"expected exactly one behavior node "
                f"({request.session_id!r}, {finding.node_id!r}), "
                f"found {len(nodes)}",
            )
        entity_keys = nodes[0].entity_keys
        action_identity = (
            entity_keys.get("action_identity") if isinstance(entity_keys, dict) else None
        )
        if not isinstance(action_identity, str) or not action_identity.strip():
            raise HermesAdapterError(
                "HERMES_ACTION_IDENTITY_REQUIRED",
                f"node {finding.node_id!r} carries no non-blank "
                "entity_keys['action_identity']; semantic_target, file_path, "
                "node.what and tool hashes are never promoted into one",
            )
        action_command = (
            entity_keys.get("action_command") if isinstance(entity_keys, dict) else None
        )
        if not isinstance(action_command, str) or not action_command.strip():
            raise HermesAdapterError(
                "HERMES_ACTION_DISPLAY_REQUIRED",
                f"node {finding.node_id!r} carries no non-blank "
                "entity_keys['action_command']; the target and node.what are "
                "never used as the display",
            )
        if action_identity in seen_action_identities:
            raise HermesAdapterError(
                "DUPLICATE_HERMES_ACTION_IDENTITY",
                f"action_identity {action_identity!r} appears twice in one "
                "Hermes plan request",
            )
        seen_action_identities.add(action_identity)
        _deny_kind_for_category(category, finding.kind)
        resolved.append(
            _ResolvedHermesFinding(
                finding_id=finding_id,
                node_id=nodes[0].node_id,
                category=category,
                action_identity=action_identity,
                action_display=action_command,
                kind=finding.kind,
            )
        )
    return tuple(resolved)


# ---------------------------------------------------------------------------
# The adapter
# ---------------------------------------------------------------------------


class HermesAdapter(ObservationAdapter, InterventionAdapter):
    """The strict Hermes boundary: one instance is exactly one route.

    The same object is both the observation and the intervention side and is
    registered two-sided via :func:`register_hermes_route`, so the shared
    planner finds it through ``require_capability``.
    """

    def __init__(
        self,
        *,
        registry: AgentAdapterRegistry,
        target_store: InterventionTargetStore | None = None,
    ) -> None:
        if not isinstance(registry, AgentAdapterRegistry):
            raise HermesAdapterError(
                "INVALID_HERMES_REGISTRY",
                f"registry {registry!r} must be the caller-owned "
                "AgentAdapterRegistry",
            )
        self._key = AgentAdapterKey(AgentKind.HERMES, AdapterVariant.DEFAULT)
        # The capability set is the shared catalogue profile, verbatim: the
        # registry's own equality check then holds by construction.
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
        self._client_health: HermesClientHealthReport | None = None

    # -- Route identity -----------------------------------------------------

    @property
    def key(self) -> AgentAdapterKey:
        return self._key

    @property
    def ingress_kind(self) -> IngressKind:
        return IngressKind.DIRECT

    @property
    def capabilities(self) -> frozenset[InterventionCapability]:
        return self._capabilities

    # -- Observation side ---------------------------------------------------

    def build_graph_observation(
        self, session_id: str, events: tuple[DirectAgentEvent, ...]
    ) -> HermesGraphObservation:
        """Build the Hermes graph observation from one session's direct events.

        Direct event parsing stops here: the graph goes out with the Hermes
        dialect, and every tool call leaves as PENDING because no binding has
        been resolved yet.  DIRECT PENDING is exactly that state — nothing here
        fabricates a BOUND, a command or a PID.
        """
        if _is_blank(session_id):
            raise HermesAdapterError(
                "INVALID_HERMES_GRAPH_OBSERVATION",
                "session_id must be a non-blank string",
            )
        if not isinstance(events, tuple):
            raise HermesAdapterError(
                "INVALID_HERMES_GRAPH_OBSERVATION",
                f"events must be a tuple, got {type(events).__name__!r}",
            )
        for event in events:
            if not isinstance(event, DirectAgentEvent):
                raise HermesAdapterError(
                    "INVALID_HERMES_GRAPH_OBSERVATION",
                    "events must contain DirectAgentEvent instances, got "
                    f"{type(event).__name__!r}",
                )
            if event.session_id != session_id:
                raise HermesAdapterError(
                    "INVALID_HERMES_GRAPH_OBSERVATION",
                    f"event {event.event_id!r} belongs to session "
                    f"{event.session_id!r}, not {session_id!r}",
                )

        graph = DirectAgentGraphBuilder(HERMES_GRAPH_CONTEXT).build(list(events))
        observations = tuple(
            pending_resource_observation(
                ActionIdentity(
                    session_id,
                    _hermes_scoped_call_key(
                        event.session_id,
                        event.run_id or "",
                        event.agent_id,
                        str(event.data.get("tool_call_id") or ""),
                    ),
                )
            )
            for event in events
            if event.event_type == "tool_call"
        )
        return HermesGraphObservation(
            session_id=session_id,
            graph=graph,
            resource_observations=observations,
        )

    def normalize(self, raw: object) -> ObservationBatch:
        """Normalize the one accepted carrier into an observation batch.

        Only a :class:`HermesGraphObservation` passes.  A raw dict, an
        OTel-looking dict, a ``DirectCommittedBatch``, a database row, a
        mistyped graph, a blank session or a cross-session payload is refused
        with ``INVALID_HERMES_OBSERVATION``.
        """
        if not isinstance(raw, HermesGraphObservation):
            raise HermesAdapterError(
                "INVALID_HERMES_OBSERVATION",
                f"expected a HermesGraphObservation, got {type(raw).__name__!r}; "
                "raw dicts and committed batches never cross this boundary",
            )
        if _is_blank(raw.session_id):
            raise HermesAdapterError(
                "INVALID_HERMES_OBSERVATION",
                "session_id must be a non-blank string",
            )
        if not isinstance(raw.graph, CausalGraph):
            raise HermesAdapterError(
                "INVALID_HERMES_OBSERVATION",
                f"graph must be a CausalGraph, got {type(raw.graph).__name__!r}",
            )
        if not isinstance(raw.resource_observations, tuple):
            raise HermesAdapterError(
                "INVALID_HERMES_OBSERVATION",
                "resource_observations must be a tuple",
            )
        for node in raw.graph.nodes.values():
            if getattr(node, "session_id", None) != raw.session_id:
                raise HermesAdapterError(
                    "INVALID_HERMES_OBSERVATION",
                    f"graph node {node.node_id!r} belongs to session "
                    f"{getattr(node, 'session_id', None)!r}, not "
                    f"{raw.session_id!r}",
                )
        for observation in raw.resource_observations:
            if not isinstance(observation, ActionResourceObservation):
                raise HermesAdapterError(
                    "INVALID_HERMES_OBSERVATION",
                    "resource_observations must contain "
                    "ActionResourceObservation instances, got "
                    f"{type(observation).__name__!r}",
                )
            if observation.action.session_id != raw.session_id:
                raise HermesAdapterError(
                    "INVALID_HERMES_OBSERVATION",
                    f"resource observation {observation.action.action_id!r} "
                    f"belongs to session {observation.action.session_id!r}, not "
                    f"{raw.session_id!r}",
                )
        return ObservationBatch(
            adapter_key=self._key,
            ingress_kind=IngressKind.DIRECT,
            session_id=raw.session_id,
            graph=raw.graph,
            resource_observations=raw.resource_observations,
        )

    # -- Planning side ------------------------------------------------------

    def plan_selected(
        self, db: DBSession, request: HermesPlanRequest
    ) -> tuple[InterventionPlan, ...]:
        """One single-target plan per requested finding, in request order."""
        return self._plans_for_request(db, request)

    def _plans_for_request(
        self, db: DBSession, request: HermesPlanRequest
    ) -> tuple[InterventionPlan, ...]:
        """Validate the request, run the fixed preflight, then plan."""
        self._validate_plan_request(request)
        resolved = _resolve_hermes_locator_findings(db, request)
        plans: list[InterventionPlan] = []
        for finding in resolved:
            deny_kind = _deny_kind_for_category(finding.category, finding.kind)
            # The canonical id is fixed BEFORE the shared planner runs, so the
            # registry capability preflight always happens before any
            # deny-text rendering.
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
    def _validate_plan_request(request: HermesPlanRequest) -> None:
        """The request carrier shape: explicit ids, non-empty, no duplicates."""
        if not isinstance(request, HermesPlanRequest):
            raise HermesAdapterError(
                "INVALID_HERMES_PLAN_REQUEST",
                f"expected a HermesPlanRequest, got {type(request).__name__!r}",
            )
        if (
            _is_blank(request.session_id)
            or _is_blank(request.policy_revision)
            or not isinstance(request.capability, InterventionCapability)
        ):
            raise HermesAdapterError(
                "INVALID_HERMES_PLAN_REQUEST",
                "session_id/policy_revision must be non-blank strings and "
                "capability must be an InterventionCapability",
            )
        if not isinstance(request.finding_ids, tuple) or not request.finding_ids:
            raise HermesAdapterError(
                "INVALID_HERMES_PLAN_REQUEST",
                "finding_ids must be a non-empty tuple",
            )
        seen: set[object] = set()
        for finding_id in request.finding_ids:
            if _is_blank(finding_id):
                raise HermesAdapterError(
                    "INVALID_HERMES_PLAN_REQUEST",
                    f"finding_ids entries must be non-blank (got {finding_id!r})",
                )
            if finding_id in seen:
                raise HermesAdapterError(
                    "INVALID_HERMES_PLAN_REQUEST",
                    f"finding_ids entries must be unique "
                    f"({finding_id!r} appears twice)",
                )
            seen.add(finding_id)

    # -- Confirmation writes ------------------------------------------------

    def record_manual_selection(
        self, db: DBSession, session_id: str, finding_ids: tuple[str, ...]
    ) -> tuple[DeliveryReceipt, ...]:
        """Persist the selected findings as structured MANUAL targets.

        Only a real, already-located finding of a ``hermes``/``direct`` session
        may be selected.  Every plan goes through the shared store with
        ``source=MANUAL``; the receipt's external id is that row's record id.
        A content conflict, a corrupt row or a missing identity fails as it is
        — nothing writes an audit JSON and then claims success.
        """
        if _is_blank(session_id) or not isinstance(finding_ids, tuple) or not finding_ids:
            raise HermesAdapterError(
                "INVALID_HERMES_MANUAL_REQUEST",
                "session_id must be non-blank and finding_ids must be a "
                "non-empty tuple",
            )
        ready = _require_ready_analysis(db, session_id)
        request = HermesPlanRequest(
            session_id=session_id,
            finding_ids=finding_ids,
            policy_revision=ready.policy_revision,
            capability=InterventionCapability.PRE_TOOL_DENY,
        )
        plans = self._plans_for_request(db, request)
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

    def confirmed_targets(
        self, db: DBSession, session_id: str
    ) -> tuple[StoredInterventionTarget, ...]:
        """The session's structured confirmed targets, in Store order."""
        return self._target_store.list_confirmed(db, session_id)

    # -- Gate ---------------------------------------------------------------

    def gate(
        self, db: DBSession, session_id: str, action_identity: str
    ) -> HermesGateDecision:
        """Answer one ``pre_tool_call`` with the persisted structured target.

        Exactly one confirmed target whose action identity equals the query
        blocks, and its message **is** that row's deny text.  No match is a
        plain allow.  A duplicated or corrupt Store state raises instead of
        guessing, and the legacy ``Intervention.result`` JSON is never read.
        """
        if _is_blank(session_id) or _is_blank(action_identity):
            raise HermesAdapterError(
                "INVALID_HERMES_GATE_REQUEST",
                "session_id and action_identity must be non-blank strings",
            )
        matches = [
            record
            for record in self._target_store.list_confirmed(db, session_id)
            if record.target.action.action_id == action_identity
        ]
        if not matches:
            return HermesGateDecision(session_id=session_id, decision="allow")
        if len(matches) > 1:
            raise HermesAdapterError(
                "DUPLICATE_HERMES_CONFIRMED_TARGET",
                f"session {session_id!r} has {len(matches)} confirmed targets "
                f"for action identity {action_identity!r}",
            )
        return HermesGateDecision(
            session_id=session_id,
            decision="block",
            message=matches[0].target.deny_text,
        )

    # -- Context ------------------------------------------------------------

    def build_context(self, db: DBSession, session_id: str) -> HermesContextResult:
        """Build the L3 prompt from the session's located findings.

        Only a located analysis plans; a run that has not finished is
        ``not_ready``, a failed one reports ``error`` with its own code, and an
        unknown status is ``INVALID_ANALYSIS_STATUS``.  An error is never
        rewritten into an empty prompt.
        """
        if _is_blank(session_id):
            raise HermesAdapterError(
                "INVALID_HERMES_CONTEXT_REQUEST",
                "session_id must be a non-blank string",
            )
        try:
            ready = _require_ready_analysis(db, session_id)
        except HermesAdapterError as error:
            session = db.get(SessionModel, session_id)
            revision = int(getattr(session, "analysis_input_revision", 0) or 0)
            if error.code == "HERMES_ANALYSIS_NOT_READY":
                return HermesContextResult(
                    session_id=session_id,
                    analysis_revision=revision,
                    status="not_ready",
                )
            return HermesContextResult(
                session_id=session_id,
                analysis_revision=revision,
                status="error",
                error_code=error.code,
            )

        finding_ids = tuple(
            finding_id
            for (finding_id,) in db.query(RedundancyFindingRecord.id)
            .filter(RedundancyFindingRecord.session_id == session_id)
            .order_by(RedundancyFindingRecord.id.asc())
            .all()
        )
        if not finding_ids:
            return HermesContextResult(
                session_id=session_id,
                analysis_revision=ready.located_revision,
                status="empty",
            )
        plans = self._plans_for_request(
            db,
            HermesPlanRequest(
                session_id=session_id,
                finding_ids=finding_ids,
                policy_revision=ready.policy_revision,
                capability=InterventionCapability.PRE_TOOL_DENY,
            ),
        )
        prompt_text = "\n\n".join(
            target.deny_text for plan in plans for target in plan.targets
        )
        return HermesContextResult(
            session_id=session_id,
            analysis_revision=ready.located_revision,
            status="prompt",
            prompt_text=prompt_text,
            prompt_sha256=hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
        )

    # -- Delivery -----------------------------------------------------------

    def deliver(self, plan: InterventionPlan) -> DeliveryReceipt:
        """Hermes delivers in band: through the confirmed target and the gate.

        There is no out-of-band handoff to claim, so a valid plan is answered
        with an explicit REJECTED receipt carrying that reason instead of a
        DELIVERED one with an id nothing was sent to.  A plan bound to another
        route or a capability this profile does not declare is a hard error,
        never a fabricated receipt.
        """
        if (
            not isinstance(plan, InterventionPlan)
            or plan.adapter_key != self._key
            or plan.required_capability not in self._capabilities
        ):
            raise HermesAdapterError(
                "HERMES_DELIVERY_PLAN_MISMATCH",
                f"plan is not bound to {self._key!r} with a capability of "
                f"{sorted(cap.value for cap in self._capabilities)}",
            )
        return DeliveryReceipt(
            plan_id=plan.plan_id,
            adapter_key=self._key,
            status=DeliveryStatus.REJECTED,
            external_receipt_id=None,
            reason_code="HERMES_DELIVERY_NOT_SUPPORTED",
        )

    # -- Health -------------------------------------------------------------

    def health(self) -> AdapterHealth:
        """The current health: HEALTHY until the outer runtime degrades it."""
        return self._health

    @property
    def client_health(self) -> HermesClientHealthReport | None:
        """The last client health snapshot the plugin reported, if any."""
        return self._client_health

    def mark_backend_degraded(self, reason_code: str) -> AdapterHealth:
        """The ONLY health transition, reserved for the outer runtime.

        Called only when the outer host explicitly caught a temporary
        OSError/SQLAlchemyError; contract, mapping, Store-conflict and
        configuration errors fail directly and never land here.
        """
        if _is_blank(reason_code):
            raise HermesAdapterError(
                "INVALID_HERMES_HEALTH_REASON",
                "reason_code must be a non-blank string",
            )
        self._health = AdapterHealth(
            adapter_key=self._key,
            status=AdapterHealthStatus.DEGRADED,
            reason_code=reason_code,
        )
        return self._health

    def report_client_health(
        self, report: HermesClientHealthReport
    ) -> AdapterHealth:
        """Record the plugin's health snapshot and degrade on its report.

        A degraded or unavailable client degrades this adapter with the
        client's own reason code.  A healthy report never silently heals a
        degraded adapter: health only moves here in the degrading direction.
        """
        if not isinstance(report, HermesClientHealthReport):
            raise HermesAdapterError(
                "INVALID_HERMES_CLIENT_HEALTH",
                f"expected a HermesClientHealthReport, got {type(report).__name__!r}",
            )
        self._client_health = report
        if report.status != "healthy":
            self._health = AdapterHealth(
                adapter_key=self._key,
                status=AdapterHealthStatus.DEGRADED,
                reason_code=report.reason_code,
            )
        return self._health


def register_hermes_route(registry: AgentAdapterRegistry) -> HermesAdapter:
    """Construct the adapter and complete a real two-sided registration.

    The same object fills both the observation and the intervention slot so the
    shared planner finds it via ``require_capability``.  There is no
    module-global registry and no import-time registration: the caller owns
    *registry*.
    """
    adapter = HermesAdapter(registry=registry)
    registry.register(RegisteredAgentAdapter(adapter.key, adapter, adapter))
    return adapter


# ---------------------------------------------------------------------------
# Ingress coordinator
# ---------------------------------------------------------------------------


class _CmdlineMonitor(Protocol):
    """The only monitor surface the direct resource binder consumes."""

    def get_cmdline(self, pid: int) -> list[str]: ...


class HermesIngressCoordinator:
    """Advance one committed Hermes batch through the §1.3 watermark ladder.

    The coordinator works ONLY on the batch's ``dispatch_session_ids`` — the
    ledger's replay scope — never on ``inserted_event_ids``.  Fixed order, and
    no other consumer is involved:

      1. binding: when any ledger row's ``binding_generation`` lags its
         ``generation``, run the generic binder once; only then push each
         lagging ``binding_generation`` up to its target.  A still-``Pending``
         report is a normal terminal state and advances the watermark too.
      2. revision: per session a compare-and-set on ``revision_generation``;
         only the caller that wins a CAS runs ``advance_analysis_revisions``
         once, in the SAME database transaction as its watermark write.
      3. scheduler: an at-least-once offer — ``submit`` runs only for
         sessions whose revision watermark has reached the target while the
         scheduler watermark lags, and the scheduler watermark is written
         only after ``submit`` returns normally.

    A fully complete batch is a zero-side-effect duplicate: no binder, no
    revision advance, no scheduler offer.  Contract errors propagate; an
    ``OSError``/``SQLAlchemyError`` is left to the outer API layer to mark as
    degraded health.  ``recover_pending`` replays every incomplete
    hermes/direct ledger row — no TaoWork scan, no raw event creation, no
    forged action.
    """

    def __init__(
        self,
        *,
        session_factory: Callable[[], DBSession],
        advance_revisions: Callable[[DBSession, set[str]], None],
        scheduler_submit: Callable[[str], object],
        monitor: _CmdlineMonitor | None = None,
        cmdline_map: dict[int, list[str]] | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._advance_revisions = advance_revisions
        self._scheduler_submit = scheduler_submit
        self._monitor = monitor
        self._cmdline_map = cmdline_map

    def dispatch(self, batch: DirectCommittedBatch) -> DirectBindingBatchReport:
        """Consume one Hermes batch; return the resource binding report."""
        if batch.source_kind != HERMES_SOURCE_KIND:
            raise HermesAdapterError(
                "HERMES_COORDINATOR_SOURCE_MISMATCH",
                f"batch source_kind {batch.source_kind!r} is not "
                f"{HERMES_SOURCE_KIND!r}",
            )
        targets = self._read_targets(sorted(batch.dispatch_session_ids))

        report = DirectBindingBatchReport(
            bound_action_keys=frozenset(), pending_action_keys=frozenset()
        )
        lagging = {
            session_id: target
            for session_id, target in targets.items()
            if self._read_watermarks(session_id)["binding"] < target
        }
        if lagging:
            report = bind_direct_batch_resources(
                batch,
                session_factory=self._session_factory,
                protocol=HERMES_BINDING_PROTOCOL,
                monitor=self._monitor,
                cmdline_map=self._cmdline_map,
            )
            self._write_binding_watermarks(lagging)

        self._advance_revision_watermarks(targets)
        self._offer_scheduler(targets)
        return report

    def recover_pending(self) -> list[DirectBindingBatchReport]:
        """Replay every incomplete hermes/direct dispatch, in session order.

        Only ledger rows with ``scheduler_generation < generation`` are
        enumerated, ordered by ``session_id``.  Each becomes a restricted
        synthetic dispatch — no events, no inserted ids — that goes through
        the same coordinator ladder, where the binder reads the session's
        persisted direct records.  Errors propagate to the caller.
        """
        db = self._session_factory()
        try:
            rows = (
                db.query(DirectIngressDispatchRecord)
                .filter(
                    DirectIngressDispatchRecord.agent_kind
                    == AgentKind.HERMES.value,
                    DirectIngressDispatchRecord.ingress_kind
                    == IngressKind.DIRECT.value,
                    DirectIngressDispatchRecord.scheduler_generation
                    < DirectIngressDispatchRecord.generation,
                )
                .order_by(DirectIngressDispatchRecord.session_id)
                .all()
            )
            session_ids = [cast(str, row.session_id) for row in rows]
        finally:
            db.close()

        reports: list[DirectBindingBatchReport] = []
        for session_id in session_ids:
            reports.append(self.dispatch(self._synthetic_dispatch(session_id)))
        return reports

    @staticmethod
    def _synthetic_dispatch(session_id: str) -> DirectCommittedBatch:
        return DirectCommittedBatch(
            delivery_mode="api",
            events=(),
            inserted_event_ids=frozenset(),
            changed_session_ids=frozenset({session_id}),
            received_at=datetime.now(timezone.utc),
            source_kind=HERMES_SOURCE_KIND,
            dispatch_session_ids=frozenset({session_id}),
        )

    def _read_rows(self, session_ids: list[str]) -> dict[str, DirectIngressDispatchRecord]:
        """Read the ledger rows for *session_ids* (hermes/direct identity only).

        A dispatch session without its ledger row, or with negative or
        out-of-order watermarks, is a ``DIRECT_INGRESS_DISPATCH_STATE_CONFLICT``
        raised before any watermark is touched.
        """
        db = self._session_factory()
        try:
            rows = (
                db.query(DirectIngressDispatchRecord)
                .filter(
                    DirectIngressDispatchRecord.session_id.in_(session_ids),
                    DirectIngressDispatchRecord.agent_kind == AgentKind.HERMES.value,
                    DirectIngressDispatchRecord.ingress_kind
                    == IngressKind.DIRECT.value,
                )
                .all()
            )
            # Column-mapped attributes carry plain values at runtime.
            by_session = {cast(str, row.session_id): row for row in rows}
        finally:
            db.close()
        for session_id in session_ids:
            row = by_session.get(session_id)
            if row is None:
                raise DirectDispatchStateConflict(
                    f"dispatch session {session_id!r} has no hermes/direct "
                    "ledger row"
                )
            generations = (
                row.generation,
                row.binding_generation,
                row.revision_generation,
                row.scheduler_generation,
            )
            if any(value is None or value < 0 for value in generations) or not (
                0
                <= row.scheduler_generation
                <= row.revision_generation
                <= row.binding_generation
                <= row.generation
            ):
                raise DirectDispatchStateConflict(
                    f"ledger row for session {session_id!r} has negative or "
                    "out-of-order watermarks"
                )
        return by_session

    def _read_targets(self, session_ids: list[str]) -> dict[str, int]:
        if not session_ids:
            return {}
        return {
            session_id: cast(int, row.generation)
            for session_id, row in self._read_rows(session_ids).items()
        }

    def _read_watermarks(self, session_id: str) -> dict[str, int]:
        """The three settled watermarks for one session's ledger row."""
        row = self._read_rows([session_id])[session_id]
        return {
            "binding": cast(int, row.binding_generation),
            "revision": cast(int, row.revision_generation),
            "scheduler": cast(int, row.scheduler_generation),
        }

    def _write_binding_watermarks(self, targets: dict[str, int]) -> None:
        """Push each lagging binding_generation to its target; one transaction."""
        db = self._session_factory()
        try:
            for session_id, target in sorted(targets.items()):
                updated = (
                    db.query(DirectIngressDispatchRecord)
                    .filter(
                        DirectIngressDispatchRecord.session_id == session_id,
                        DirectIngressDispatchRecord.agent_kind
                        == AgentKind.HERMES.value,
                        DirectIngressDispatchRecord.ingress_kind
                        == IngressKind.DIRECT.value,
                        DirectIngressDispatchRecord.binding_generation < target,
                    )
                    .update(
                        {
                            "binding_generation": target,
                            "updated_at": datetime.now(timezone.utc).replace(
                                tzinfo=None
                            ),
                        }
                    )
                )
                if not updated:
                    raise DirectDispatchStateConflict(
                        f"binding watermark for session {session_id!r} moved "
                        "during the binding step"
                    )
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def _advance_revision_watermarks(self, targets: dict[str, int]) -> set[str]:
        """CAS every eligible revision watermark; winners advance revisions."""
        session_ids = sorted(targets)
        if not session_ids:
            return set()
        rows = self._read_rows(session_ids)
        candidates: dict[str, int] = {}
        for session_id in session_ids:
            row = rows[session_id]
            target = targets[session_id]
            if row.binding_generation < target:
                continue
            if row.revision_generation < target:
                candidates[session_id] = cast(int, row.revision_generation)
        if not candidates:
            return set()

        db = self._session_factory()
        try:
            won: set[str] = set()
            for session_id, current in sorted(candidates.items()):
                updated = (
                    db.query(DirectIngressDispatchRecord)
                    .filter(
                        DirectIngressDispatchRecord.session_id == session_id,
                        DirectIngressDispatchRecord.agent_kind
                        == AgentKind.HERMES.value,
                        DirectIngressDispatchRecord.ingress_kind
                        == IngressKind.DIRECT.value,
                        DirectIngressDispatchRecord.revision_generation == current,
                    )
                    .update(
                        {
                            "revision_generation": targets[session_id],
                            "updated_at": datetime.now(timezone.utc).replace(
                                tzinfo=None
                            ),
                        }
                    )
                )
                if updated:
                    won.add(session_id)
            if won:
                # One revision advance for exactly the CAS-winning sessions,
                # committed in the same transaction as their watermarks.
                self._advance_revisions(db, won)
            db.commit()
            return won
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def _offer_scheduler(self, targets: dict[str, int]) -> None:
        """At-least-once scheduler offer, in sorted session order.

        ``submit`` is called only when the revision watermark has reached the
        target while the scheduler watermark lags, and the watermark is
        written only after a normal return — a crash before that write makes
        the replay offer again.
        """
        for session_id in sorted(targets):
            target = targets[session_id]
            watermarks = self._read_watermarks(session_id)
            if (
                watermarks["revision"] < target
                or watermarks["scheduler"] >= target
            ):
                continue
            self._scheduler_submit(session_id)
            db = self._session_factory()
            try:
                updated = (
                    db.query(DirectIngressDispatchRecord)
                    .filter(
                        DirectIngressDispatchRecord.session_id == session_id,
                        DirectIngressDispatchRecord.agent_kind
                        == AgentKind.HERMES.value,
                        DirectIngressDispatchRecord.ingress_kind
                        == IngressKind.DIRECT.value,
                        DirectIngressDispatchRecord.scheduler_generation < target,
                    )
                    .update(
                        {
                            "scheduler_generation": target,
                            "updated_at": datetime.now(timezone.utc).replace(
                                tzinfo=None
                            ),
                        }
                    )
                )
                if not updated:
                    raise DirectDispatchStateConflict(
                        f"scheduler watermark for session {session_id!r} moved "
                        "during the offer"
                    )
                db.commit()
            except Exception:
                db.rollback()
                raise
            finally:
                db.close()
