"""The strict Claude adapter boundary (phase 6 plan §1.2–§1.3).

Only this module may contain Claude-specific enums, the finding→locator
resolver, carrier mapping and health payload.  The boundary is deliberately
narrow:

- One :class:`ClaudeCodeAdapter` instance is exactly one route: MODERN or
  LEGACY.  There is no DEFAULT Claude adapter and no kind-only fallback; every
  Claude-specific failure is a coded :class:`ClaudeAdapterError`.
- :meth:`ClaudeCodeAdapter.normalize` accepts ONLY a
  :class:`ClaudeGraphObservation`.  A plain dict, an OTel-looking dict or a
  database object is never parsed — there is no pretend OTLP ingestion here;
  OTel rows become graphs elsewhere and cross this boundary as graphs.
- An explicit Claude plan request over an ``otel`` session may claim a NULL
  ``agent_kind`` into ``claude_code``; a non-NULL hermes/openclaw value is a
  hard conflict and is never overwritten.
- The finding→plan mapping (plan §1.3) runs a fixed preflight and NEVER
  invents ``action_identity`` from file_path/semantic_target/node.what nor
  ``target_display`` from node.what, command hash, source_kind or PID.  Each
  finding becomes one single-target plan whose ``plan_id`` is the canonical
  SHA-256 of the fixed JSON, computed BEFORE the shared
  :class:`InterventionPlanner` runs — so the registry capability preflight
  always happens before any deny-text rendering.
- :meth:`ClaudeCodeAdapter.record_confirmed_action` rebuilds the plan with the
  forced ``confirmed_cancel``/``confirmed_kill`` deny kind, stores exactly the
  one matching finding through the shared
  :class:`InterventionTargetStore`, and answers with a DELIVERED receipt whose
  external id is the stored row's record id.  ``deliver`` instead fixes the
  external id to the plan id: the receipt claims "the full launch artifact
  contains this plan id", never that any user settings file was written.
- :meth:`ClaudeCodeAdapter.mark_backend_degraded` is the ONLY health state
  transition, reserved for the outer runtime's explicitly caught temporary
  OSError/SQLAlchemyError; contract, mapping, Store-conflict and configuration
  errors fail directly and are never recorded as health issues.

No legacy host artifacts (confirmed_targets JSON, session profiles, the
redundancy client service, the legacy Intervention ORM JSON) are imported, and
no module-global registry exists: registration happens only through
:func:`register_claude_route` on a caller-owned
:class:`AgentAdapterRegistry`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Literal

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
from src.engine.detection.redundancy.contracts import ALLOWED_REDUNDANCY_CATEGORIES
from src.engine.modeling.graph.edges import CausalGraph
from src.engine.platform.storage.models import (
    BehaviorNodeRecord,
    RedundancyFindingRecord,
)
from src.engine.platform.storage.models import (
    Session as SessionRecord,
)

__all__ = [
    "ClaudeAdapterError",
    "ClaudeCodeAdapter",
    "ClaudeConfirmedTarget",
    "ClaudeGraphObservation",
    "ClaudePlanRequest",
    "register_claude_route",
]


class ClaudeAdapterError(ValueError):
    """A Claude-specific boundary input or state was invalid."""

    code: str

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        message = code if not detail else f"{code}: {detail}"
        super().__init__(message)


def _is_blank(value: object) -> bool:
    """Return True when *value* is missing or whitespace-only."""
    return not isinstance(value, str) or not value.strip()


# The only two variants a Claude adapter may ever take; DEFAULT is not a
# Claude route and there is no kind-only fallback.
_VALID_CLAUDE_VARIANTS = frozenset({AdapterVariant.MODERN, AdapterVariant.LEGACY})

_CONFIRMED_DENY_KIND_BY_SOURCE: dict[InterventionTargetSource, DenyKind] = {
    InterventionTargetSource.CANCEL: "confirmed_cancel",
    InterventionTargetSource.KILL: "confirmed_kill",
}

# Confirmation source ↔ capability pairing: cancel is an in-flight cancel,
# kill is a process kill.  Every other combination is refused.
_CAPABILITY_BY_CONFIRMATION_SOURCE: dict[InterventionTargetSource, InterventionCapability] = {
    InterventionTargetSource.CANCEL: InterventionCapability.IN_FLIGHT_CANCEL,
    InterventionTargetSource.KILL: InterventionCapability.PROCESS_KILL,
}


def _deny_kind_for_category(category: str, kind: str | None = None) -> DenyKind:
    """The planning deny kind for one allowed category (plan §1.3).

    It comes from the shared ``fires_on_for`` table, so it is always the
    category's own mechanic; a redundancy *kind* is only checked against the
    category and never changes it.  Confirmation writes force
    ``confirmed_cancel``/``confirmed_kill`` instead and never get here.
    """
    try:
        return fires_on_for(category, kind)
    except DenyTextContractError as exc:
        if exc.code == "UNKNOWN_FIRES_ON_CATEGORY":
            raise ClaudeAdapterError(
                "CLAUDE_FINDING_CATEGORY_INVALID",
                f"category {category!r} not in "
                f"{sorted(ALLOWED_REDUNDANCY_CATEGORIES)}",
            ) from None
        raise ClaudeAdapterError("CLAUDE_FINDING_KIND_INVALID", str(exc)) from None


def _canonical_plan_id(
    *,
    variant: str,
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
    """SHA-256 of the complete canonical plan JSON, per plan §1.3.

    A redundancy kind joins the payload only when present, so a kind-less
    plan keeps its historical id and two kinds never share one.
    """
    payload = {
        "schema": "claude-intervention-plan-v1",
        "agent_kind": "claude_code",
        "variant": variant,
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


def _claim_claude_session(session: SessionRecord) -> None:
    """Write the honest ``claude_code`` claim over a NULL agent_kind.

    Only ever called for an explicit Claude request against an ``otel``
    session whose agent identity has no evidence yet; the caller owns the
    transaction.  A non-NULL value is never overwritten here — the conflict
    is rejected by the caller before this helper runs.
    """
    setattr(session, "agent_kind", AgentKind.CLAUDE_CODE.value)


@dataclass(frozen=True)
class ClaudeGraphObservation:
    """The only raw carrier ``normalize`` accepts.

    The causal graph and its resource attributions are built elsewhere (from
    OTel rows); they cross the Claude boundary as an already-typed graph, so
    this adapter never parses raw OTLP payloads.
    """

    session_id: str
    graph: CausalGraph
    resource_observations: tuple[ActionResourceObservation, ...]


@dataclass(frozen=True)
class ClaudePlanRequest:
    """One explicit Claude planning (or confirmation-rebuild) request.

    ``confirmation_source`` is ``None`` for ordinary planning; a CANCEL/KILL
    value rebuilds the plan with the forced ``confirmed_*`` deny kind and is
    the only path that may write confirmation rows.
    """

    session_id: str
    finding_ids: tuple[str, ...]
    policy_revision: str
    capability: InterventionCapability
    confirmation_source: InterventionTargetSource | None = None


@dataclass(frozen=True)
class ClaudeConfirmedTarget:
    """The narrow carrier the Claude hook route needs, and nothing more.

    ``target`` is the action identity; ``kind`` is only "cancel"/"kill";
    ``display_command`` and ``deny_reason`` come straight from validated
    structured Store rows (``deny_reason`` equals that row's deny_text).
    manual/unknown-source Store rows are never mapped into this object and it
    never wraps the legacy JSON ConfirmedTarget.
    """

    target: str
    kind: Literal["cancel", "kill"]
    display_command: str
    deny_reason: str


@dataclass(frozen=True)
class _ResolvedClaudeFinding:
    """The validated locator facts for one finding, ready for the planner."""

    finding_id: str
    node_id: str
    category: str
    action_identity: str
    action_command: str
    kind: str | None = None


def _resolve_claude_locator_findings(
    db: DBSession, request: ClaudePlanRequest
) -> tuple[_ResolvedClaudeFinding, ...]:
    """Run the fixed §1.3 preflight and return the validated locator facts.

    Fixed order, no fallback anywhere:

    1. session exists and ``ingress_kind`` is exactly ``"otel"``;
    2. ``agent_kind`` is claude_code — a NULL value is claimed, any other
       value is a conflict;
    3. the finding exists and belongs to the request's session;
    4. its category is in the shared allowed enum;
    5. exactly one behavior node exists for (session_id, node_id);
    6. the node's ``entity_keys`` carry a non-blank ``action_identity``;
    7. the node's ``entity_keys`` carry a non-blank ``action_command``;
    8. two findings in one request never share an action identity.

    Steps 6/7 are never filled from file_path, semantic_target, node.what,
    display text, command hash, source_kind or PID.
    """
    session = db.get(SessionRecord, request.session_id)
    if session is None or session.ingress_kind != IngressKind.OTEL.value:
        raise ClaudeAdapterError(
            "CLAUDE_SESSION_INGRESS_MISMATCH",
            f"session {request.session_id!r} does not exist or its ingress "
            f"{None if session is None else session.ingress_kind!r} is not 'otel'",
        )
    if session.agent_kind is None:
        _claim_claude_session(session)
    elif session.agent_kind != AgentKind.CLAUDE_CODE.value:
        raise ClaudeAdapterError(
            "CLAUDE_SESSION_AGENT_KIND_CONFLICT",
            f"session {request.session_id!r} already carries agent_kind "
            f"{session.agent_kind!r}; it is never overwritten",
        )

    resolved: list[_ResolvedClaudeFinding] = []
    seen_action_identities: set[str] = set()
    for finding_id in request.finding_ids:
        finding = db.get(RedundancyFindingRecord, finding_id)
        if finding is None:
            raise ClaudeAdapterError(
                "CLAUDE_FINDING_NOT_FOUND",
                f"finding {finding_id!r} does not exist",
            )
        if finding.session_id != request.session_id:
            raise ClaudeAdapterError(
                "CLAUDE_FINDING_SESSION_MISMATCH",
                f"finding {finding_id!r} belongs to session "
                f"{finding.session_id!r}, not {request.session_id!r}",
            )
        category = finding.category
        if not isinstance(category, str) or category not in ALLOWED_REDUNDANCY_CATEGORIES:
            raise ClaudeAdapterError(
                "CLAUDE_FINDING_CATEGORY_INVALID",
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
            raise ClaudeAdapterError(
                "CLAUDE_FINDING_NODE_NOT_FOUND",
                f"expected exactly one behavior node "
                f"({request.session_id!r}, {finding.node_id!r}), "
                f"found {len(nodes)}",
            )
        entity_keys = nodes[0].entity_keys
        action_identity = (
            entity_keys.get("action_identity") if isinstance(entity_keys, dict) else None
        )
        if not isinstance(action_identity, str) or not action_identity.strip():
            raise ClaudeAdapterError(
                "CLAUDE_ACTION_IDENTITY_REQUIRED",
                f"node {finding.node_id!r} carries no non-blank "
                f"entity_keys['action_identity']; file_path, semantic_target "
                "and node.what are never promoted into one",
            )
        action_command = (
            entity_keys.get("action_command") if isinstance(entity_keys, dict) else None
        )
        if not isinstance(action_command, str) or not action_command.strip():
            raise ClaudeAdapterError(
                "CLAUDE_TARGET_DISPLAY_REQUIRED",
                f"node {finding.node_id!r} carries no non-blank "
                f"entity_keys['action_command']; node.what and command hashes "
                "are never used as the display",
            )
        if action_identity in seen_action_identities:
            raise ClaudeAdapterError(
                "DUPLICATE_CLAUDE_ACTION_IDENTITY",
                f"action_identity {action_identity!r} appears twice in one "
                "Claude plan request",
            )
        seen_action_identities.add(action_identity)
        # The row's kind is identity only; an impossible one is a contract
        # error here, before any plan exists.
        _deny_kind_for_category(category, finding.kind)
        resolved.append(
            _ResolvedClaudeFinding(
                finding_id=finding_id,
                node_id=nodes[0].node_id,
                category=category,
                action_identity=action_identity,
                action_command=action_command,
                kind=finding.kind,
            )
        )
    return tuple(resolved)


class ClaudeCodeAdapter(ObservationAdapter, InterventionAdapter):
    """The strict Claude boundary: one instance is exactly one route.

    The same object is both the observation and the intervention side and is
    registered twice-sided via :func:`register_claude_route`, so the shared
    planner can find it through ``require_capability``.
    """

    def __init__(
        self,
        variant: AdapterVariant,
        *,
        registry: AgentAdapterRegistry,
        target_store: InterventionTargetStore | None = None,
    ) -> None:
        if not isinstance(variant, AdapterVariant) or variant not in _VALID_CLAUDE_VARIANTS:
            raise ClaudeAdapterError(
                "INVALID_CLAUDE_ADAPTER_KEY",
                f"variant {variant!r} is not a Claude route; Claude must name "
                "MODERN or LEGACY explicitly (never DEFAULT)",
            )
        if not isinstance(registry, AgentAdapterRegistry):
            raise ClaudeAdapterError(
                "INVALID_CLAUDE_REGISTRY",
                f"registry {registry!r} must be the caller-owned "
                "AgentAdapterRegistry",
            )
        self._key = AgentAdapterKey(AgentKind.CLAUDE_CODE, variant)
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

    def normalize(self, raw: object) -> ObservationBatch:
        """Normalize the one accepted carrier into an observation batch.

        Only a :class:`ClaudeGraphObservation` passes; anything else — plain
        dict, OTel-looking dict, database object, mistyped graph, list of
        observations, blank session or cross-session payload — is refused
        with ``INVALID_CLAUDE_OBSERVATION``.
        """
        if not isinstance(raw, ClaudeGraphObservation):
            raise ClaudeAdapterError(
                "INVALID_CLAUDE_OBSERVATION",
                f"expected a ClaudeGraphObservation, got "
                f"{type(raw).__name__!r}; raw OTLP/dicts never cross this "
                "boundary",
            )
        if _is_blank(raw.session_id):
            raise ClaudeAdapterError(
                "INVALID_CLAUDE_OBSERVATION",
                "session_id must be a non-blank string",
            )
        if not isinstance(raw.graph, CausalGraph):
            raise ClaudeAdapterError(
                "INVALID_CLAUDE_OBSERVATION",
                f"graph must be a CausalGraph, got {type(raw.graph).__name__!r}",
            )
        if not isinstance(raw.resource_observations, tuple):
            raise ClaudeAdapterError(
                "INVALID_CLAUDE_OBSERVATION",
                "resource_observations must be a tuple",
            )
        # Session consistency: every node and every resource observation must
        # belong to exactly this observation's session — cross-session input
        # is refused, never merged.
        for node in raw.graph.nodes.values():
            if getattr(node, "session_id", None) != raw.session_id:
                raise ClaudeAdapterError(
                    "INVALID_CLAUDE_OBSERVATION",
                    f"graph node {node.node_id!r} belongs to session "
                    f"{getattr(node, 'session_id', None)!r}, not "
                    f"{raw.session_id!r}",
                )
        for observation in raw.resource_observations:
            if not isinstance(observation, ActionResourceObservation):
                raise ClaudeAdapterError(
                    "INVALID_CLAUDE_OBSERVATION",
                    "resource_observations must contain "
                    f"ActionResourceObservation instances, got "
                    f"{type(observation).__name__!r}",
                )
            if observation.action.session_id != raw.session_id:
                raise ClaudeAdapterError(
                    "INVALID_CLAUDE_OBSERVATION",
                    f"resource observation "
                    f"{observation.action.action_id!r} belongs to session "
                    f"{observation.action.session_id!r}, not "
                    f"{raw.session_id!r}",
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
        self, db: DBSession, request: ClaudePlanRequest
    ) -> tuple[InterventionPlan, ...]:
        """One single-target plan per requested finding, in request order.

        ``confirmation_source is None`` plans with the per-category deny
        kinds; a CANCEL/KILL source rebuilds the plan with the forced
        ``confirmed_*`` deny kind (the confirmation-write path).
        """
        return self._plans_for_request(db, request)

    def _plans_for_request(
        self, db: DBSession, request: ClaudePlanRequest
    ) -> tuple[InterventionPlan, ...]:
        """Validate the request, run the fixed preflight, then plan."""
        self._validate_plan_request(request)
        source = request.confirmation_source
        if source is not None and source not in _CONFIRMED_DENY_KIND_BY_SOURCE:
            raise ClaudeAdapterError(
                "CLAUDE_CONFIRMATION_SOURCE_REQUIRED",
                f"confirmation_source {source!r} must be None, CANCEL or KILL "
                "(never MANUAL)",
            )
        resolved = _resolve_claude_locator_findings(db, request)
        plans: list[InterventionPlan] = []
        for finding in resolved:
            # The confirmation source outranks the kind: a cancel/kill always
            # speaks with its confirmed_* text.
            if source is None:
                deny_kind = _deny_kind_for_category(finding.category, finding.kind)
            else:
                deny_kind = _CONFIRMED_DENY_KIND_BY_SOURCE[source]
            # The canonical id is fixed BEFORE the shared planner runs, so the
            # registry capability preflight always happens before any
            # deny-text rendering.
            plan_id = _canonical_plan_id(
                variant=self._key.variant.value,
                session_id=request.session_id,
                capability=request.capability.value,
                policy_revision=request.policy_revision,
                finding_id=finding.finding_id,
                category=finding.category,
                action_identity=finding.action_identity,
                target_display=finding.action_command,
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
                            target_display=finding.action_command,
                            kind=finding.kind,
                        ),
                    ),
                )
            )
        return tuple(plans)

    @staticmethod
    def _validate_plan_request(request: ClaudePlanRequest) -> None:
        """The request carrier shape: explicit ids, non-empty, no duplicates."""
        if not isinstance(request, ClaudePlanRequest):
            raise ClaudeAdapterError(
                "INVALID_CLAUDE_PLAN_REQUEST",
                f"expected a ClaudePlanRequest, got {type(request).__name__!r}",
            )
        if (
            _is_blank(request.session_id)
            or _is_blank(request.policy_revision)
            or not isinstance(request.capability, InterventionCapability)
        ):
            raise ClaudeAdapterError(
                "INVALID_CLAUDE_PLAN_REQUEST",
                "session_id/policy_revision must be non-blank strings and "
                "capability must be an InterventionCapability",
            )
        if not isinstance(request.finding_ids, tuple) or not request.finding_ids:
            raise ClaudeAdapterError(
                "INVALID_CLAUDE_PLAN_REQUEST",
                "finding_ids must be a non-empty tuple",
            )
        seen: set[object] = set()
        for finding_id in request.finding_ids:
            if _is_blank(finding_id):
                raise ClaudeAdapterError(
                    "INVALID_CLAUDE_PLAN_REQUEST",
                    f"finding_ids entries must be non-blank (got {finding_id!r})",
                )
            if finding_id in seen:
                raise ClaudeAdapterError(
                    "INVALID_CLAUDE_PLAN_REQUEST",
                    f"finding_ids entries must be unique "
                    f"({finding_id!r} appears twice)",
                )
            seen.add(finding_id)

    # -- Confirmation writes -------------------------------------------------

    def record_confirmed_action(
        self,
        db: DBSession,
        request: ClaudePlanRequest,
        action_identity: str,
    ) -> DeliveryReceipt:
        """Store exactly the one finding matching *action_identity*.

        Fixed order: (1) the confirmation source must be CANCEL or KILL and
        pair with the request's capability; (2) the same single-target plan is
        rebuilt with the forced ``confirmed_*`` deny kind; (3) exactly one
        rebuilt plan matches the action identity; (4) only then does the
        shared store write; (5) the DELIVERED receipt's external id is that
        row's record id.
        """
        # Carrier hygiene first: a wrong request type must surface as a coded
        # boundary error, never as a bare AttributeError on its attributes.
        if not isinstance(request, ClaudePlanRequest):
            raise ClaudeAdapterError(
                "INVALID_CLAUDE_PLAN_REQUEST",
                f"expected a ClaudePlanRequest, got {type(request).__name__!r}",
            )
        source = request.confirmation_source
        expected_capability = (
            _CAPABILITY_BY_CONFIRMATION_SOURCE.get(source)
            if isinstance(source, InterventionTargetSource)
            else None
        )
        if expected_capability is None or not isinstance(
            source, InterventionTargetSource
        ):
            raise ClaudeAdapterError(
                "CLAUDE_CONFIRMATION_SOURCE_REQUIRED",
                f"confirmation_source {source!r} must be CANCEL or KILL "
                "(never None or MANUAL) for a confirmation write",
            )
        if request.capability != expected_capability:
            raise ClaudeAdapterError(
                "CLAUDE_CONFIRMATION_CAPABILITY_MISMATCH",
                f"confirmation_source {source.value!r} pairs with "
                f"{expected_capability.value!r}, not "
                f"{request.capability.value!r}",
            )
        if _is_blank(action_identity):
            raise ClaudeAdapterError(
                "INVALID_CLAUDE_PLAN_REQUEST",
                "action_identity must be a non-blank string",
            )
        plans = self._plans_for_request(db, request)
        matching = [
            plan
            for plan in plans
            if len(plan.targets) == 1
            and plan.targets[0].action.action_id == action_identity
        ]
        if not matching:
            # Spec-pinned code: named for the cancel route but shared by the
            # kill confirmation path BY DESIGN — both write through the same
            # rebuild-and-store pipeline.
            raise ClaudeAdapterError(
                "CLAUDE_CANCEL_ACTION_NOT_PLANNED",
                f"action_identity {action_identity!r} is not part of the "
                "rebuilt Claude plan for this request",
            )
        if len(matching) > 1:
            raise ClaudeAdapterError(
                "DUPLICATE_CLAUDE_ACTION_IDENTITY",
                f"action_identity {action_identity!r} matches more than one "
                "rebuilt plan",
            )
        plan = matching[0]
        stored = self._target_store.record_confirmed(db, plan, source=source)
        if len(stored) != 1:
            raise ClaudeAdapterError(
                "CLAUDE_CONFIRMATION_STORE_MISMATCH",
                f"expected exactly one stored target, got {len(stored)}",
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
    ) -> dict[str, ClaudeConfirmedTarget]:
        """Map the session's real cancel/kill rows for the Claude hook route.

        Only structured Store rows whose source is CANCEL or KILL are carried;
        manual (or unknown-source) rows are refused as hook carriers, never
        dressed up as a kill.  ``display_command`` is re-resolved through the
        row's own finding and node so it always comes from validated
        structured data.
        """
        stored_targets: tuple[StoredInterventionTarget, ...] = (
            self._target_store.list_confirmed(db, session_id)
        )
        mapping: dict[str, ClaudeConfirmedTarget] = {}
        for stored in stored_targets:
            # MANUAL is the only reconstructed source outside this mapping:
            # manual (or unknown-source) rows are refused as hook carriers,
            # never dressed up as a kill.
            if stored.source not in _CONFIRMED_DENY_KIND_BY_SOURCE:
                continue
            display_command = self._resolve_confirmed_display_command(db, stored)
            kind: Literal["cancel", "kill"] = (
                "cancel"
                if stored.source is InterventionTargetSource.CANCEL
                else "kill"
            )
            mapping[stored.target.action.action_id] = ClaudeConfirmedTarget(
                target=stored.target.action.action_id,
                kind=kind,
                display_command=display_command,
                deny_reason=stored.target.deny_text,
            )
        return mapping

    def _resolve_confirmed_display_command(
        self, db: DBSession, stored: StoredInterventionTarget
    ) -> str:
        """Re-resolve the row's display command from its own structured refs."""
        action = stored.target.action
        finding = db.get(RedundancyFindingRecord, stored.target.finding_id)
        if finding is None or finding.session_id != action.session_id:
            raise ClaudeAdapterError(
                "CLAUDE_CONFIRMED_TARGET_CORRUPT",
                f"stored target {stored.record_id!r} references finding "
                f"{stored.target.finding_id!r} outside session "
                f"{action.session_id!r}",
            )
        nodes = list(
            db.scalars(
                select(BehaviorNodeRecord).where(
                    BehaviorNodeRecord.session_id == action.session_id,
                    BehaviorNodeRecord.node_id == finding.node_id,
                )
            ).all()
        )
        if len(nodes) != 1:
            raise ClaudeAdapterError(
                "CLAUDE_CONFIRMED_TARGET_CORRUPT",
                f"stored target {stored.record_id!r} references "
                f"({action.session_id!r}, {finding.node_id!r}) which has "
                f"{len(nodes)} behavior nodes",
            )
        entity_keys = nodes[0].entity_keys
        action_identity = (
            entity_keys.get("action_identity") if isinstance(entity_keys, dict) else None
        )
        action_command = (
            entity_keys.get("action_command") if isinstance(entity_keys, dict) else None
        )
        if (
            not isinstance(action_identity, str)
            or not action_identity.strip()
            or action_identity != action.action_id
            or not isinstance(action_command, str)
            or not action_command.strip()
        ):
            raise ClaudeAdapterError(
                "CLAUDE_CONFIRMED_TARGET_CORRUPT",
                f"node {finding.node_id!r} no longer carries the structured "
                f"identity/display for stored target {stored.record_id!r}",
            )
        return action_command

    # -- Delivery -------------------------------------------------------------

    def deliver(self, plan: InterventionPlan) -> DeliveryReceipt:
        """Deliver a plan bound to exactly this route.

        A success receipt's external id is fixed to the plan id: the full
        launch artifact contains this plan id — this is never a claim that any
        user settings file was written.  A plan for another key or a
        capability this profile does not declare is a hard
        ``CLAUDE_DELIVERY_PLAN_MISMATCH`` error, never a fake REJECTED
        receipt.
        """
        if (
            not isinstance(plan, InterventionPlan)
            or plan.adapter_key != self._key
            or plan.required_capability not in self._capabilities
        ):
            raise ClaudeAdapterError(
                "CLAUDE_DELIVERY_PLAN_MISMATCH",
                f"plan is not bound to {self._key!r} with a capability of "
                f"{sorted(cap.value for cap in self._capabilities)}",
            )
        return DeliveryReceipt(
            plan_id=plan.plan_id,
            adapter_key=self._key,
            status=DeliveryStatus.DELIVERED,
            external_receipt_id=plan.plan_id,
            reason_code=None,
        )

    # -- Health -----------------------------------------------------------------

    def health(self) -> AdapterHealth:
        """The current health: HEALTHY until the outer runtime degrades it."""
        return self._health

    def mark_backend_degraded(self, reason_code: str) -> AdapterHealth:
        """The ONLY health transition, reserved for the outer runtime.

        Called only when the outer host explicitly caught a temporary
        OSError/SQLAlchemyError; contract, mapping, Store-conflict and
        configuration errors fail directly and never land here.
        """
        if _is_blank(reason_code):
            raise ClaudeAdapterError(
                "INVALID_CLAUDE_HEALTH_REASON",
                "reason_code must be a non-blank string",
            )
        self._health = AdapterHealth(
            adapter_key=self._key,
            status=AdapterHealthStatus.DEGRADED,
            reason_code=reason_code,
        )
        return self._health


def register_claude_route(
    registry: AgentAdapterRegistry,
    variant: AdapterVariant,
) -> ClaudeCodeAdapter:
    """Construct the adapter and complete a real two-sided registration.

    The same object fills both the observation and the intervention slot so
    the shared planner finds it via ``require_capability``.  There is no
    module-global registry and no import-time registration: the caller owns
    *registry*.
    """
    adapter = ClaudeCodeAdapter(variant, registry=registry)
    registry.register(RegisteredAgentAdapter(adapter.key, adapter, adapter))
    return adapter
