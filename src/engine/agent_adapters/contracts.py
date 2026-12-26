"""Agent adapter contract objects and phase 1 -> observation state mapping.

The agent adapter's failure semantics (phase 2 spec §2.1): an invalid
``AgentAdapterKey``, a fabricated resource state, a cross-session
intervention target or a half-formed delivery receipt aborts construction
with a coded :class:`AgentAdapterContractError` instead of being repaired
with defaults.  ``PENDING`` is only ever the DIRECT-correlation
not-yet-resolved signal; a resolved ``bound_action_keys`` entry is never
translated into a real PID ``BOUND`` without its actual
:class:`ResourceBindingOutcome`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Iterable, Protocol, runtime_checkable

from src.engine.detection.redundancy.contracts import ALLOWED_REDUNDANCY_CATEGORIES
from src.engine.modeling.graph.edges import CausalGraph
from src.engine.modeling.metrics.span_resource_binding import (
    ResourceBindingOutcome,
    ResourceBindingState,
)


class AgentAdapterContractError(ValueError):
    """An agent adapter input violated its structural contract."""

    code: str

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        message = code if not detail else f"{code}: {detail}"
        super().__init__(message)


# ---------------------------------------------------------------------------
# Canonical enums
# ---------------------------------------------------------------------------


class AgentKind(StrEnum):
    CLAUDE_CODE = "claude_code"
    HERMES = "hermes"
    OPENCLAW = "openclaw"
    CODEX = "codex"
    OPENCODE = "opencode"
    DSH = "dsh"


class IngressKind(StrEnum):
    OTEL = "otel"
    DIRECT = "direct"


class AdapterVariant(StrEnum):
    MODERN = "modern"
    LEGACY = "legacy"
    DEFAULT = "default"


class ObservationResourceState(StrEnum):
    BOUND = "bound"
    PENDING = "pending"
    NOT_APPLICABLE = "not_applicable"
    UNAVAILABLE = "unavailable"


class InterventionCapability(StrEnum):
    PRE_TOOL_DENY = "pre_tool_deny"
    IN_FLIGHT_CANCEL = "in_flight_cancel"
    PROMPT_CONTEXT = "prompt_context"
    PROCESS_KILL = "process_kill"


class DeliveryStatus(StrEnum):
    DELIVERED = "delivered"
    REJECTED = "rejected"


class AdapterHealthStatus(StrEnum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"


# The exact (agent_kind, variant) routes fixed by spec §1.2.  There is no
# kind-only default: DEFAULT is only legal for HERMES/OPENCLAW/CODEX/OPENCODE/
# DSH and Claude must always name MODERN or LEGACY explicitly.
_VALID_ADAPTER_KEYS = frozenset(
    {
        (AgentKind.CLAUDE_CODE, AdapterVariant.MODERN),
        (AgentKind.CLAUDE_CODE, AdapterVariant.LEGACY),
        (AgentKind.HERMES, AdapterVariant.DEFAULT),
        (AgentKind.OPENCLAW, AdapterVariant.DEFAULT),
        (AgentKind.CODEX, AdapterVariant.DEFAULT),
        (AgentKind.OPENCODE, AdapterVariant.DEFAULT),
        (AgentKind.DSH, AdapterVariant.DEFAULT),
    }
)


def _is_blank(value: object) -> bool:
    """Return True when *value* is missing or whitespace-only."""
    return not isinstance(value, str) or not value.strip()


# ---------------------------------------------------------------------------
# Immutable contract objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentAdapterKey:
    """Exact routing key: an agent product plus an explicit adapter variant."""

    agent_kind: AgentKind
    variant: AdapterVariant

    def __post_init__(self) -> None:
        if (self.agent_kind, self.variant) not in _VALID_ADAPTER_KEYS:
            raise AgentAdapterContractError(
                "INVALID_ADAPTER_KEY",
                f"{self.agent_kind!r}/{self.variant!r} is not a routable adapter key",
            )


@dataclass(frozen=True)
class ActionIdentity:
    """Identity of one action inside one session."""

    session_id: str
    action_id: str

    def __post_init__(self) -> None:
        if _is_blank(self.session_id) or _is_blank(self.action_id):
            raise AgentAdapterContractError(
                "INVALID_ACTION_IDENTITY",
                "session_id and action_id must be non-blank strings",
            )


@dataclass(frozen=True)
class ActionResourceObservation:
    """Resource attribution for one action, expressed as an explicit state.

    ``PENDING`` carries no outcome; the other three states must agree with the
    phase 1 ``ResourceBindingOutcome`` they wrap (state and reason code), so a
    resolved-but-unbound action can never be dressed up as a PID ``BOUND``.
    """

    action: ActionIdentity
    state: ObservationResourceState
    reason_code: str
    outcome: ResourceBindingOutcome | None

    def __post_init__(self) -> None:
        if (
            _is_blank(getattr(self.action, "session_id", None))
            or _is_blank(getattr(self.action, "action_id", None))
            or _is_blank(self.reason_code)
        ):
            raise AgentAdapterContractError(
                "INVALID_RESOURCE_OBSERVATION",
                "action and reason_code must be non-blank",
            )
        if self.state == ObservationResourceState.PENDING:
            if self.outcome is not None:
                raise AgentAdapterContractError(
                    "INVALID_RESOURCE_OBSERVATION",
                    "a PENDING observation cannot carry an outcome",
                )
            return
        if self.outcome is None:
            raise AgentAdapterContractError(
                "INVALID_RESOURCE_OBSERVATION",
                f"{self.state.value} requires the real ResourceBindingOutcome",
            )
        if self.outcome.state.value != self.state.value:
            raise AgentAdapterContractError(
                "INVALID_RESOURCE_OBSERVATION",
                f"state {self.state.value!r} does not match outcome state "
                f"{self.outcome.state.value!r}",
            )
        if self.outcome.reason_code != self.reason_code:
            raise AgentAdapterContractError(
                "INVALID_RESOURCE_OBSERVATION",
                "reason_code must equal the wrapped outcome's reason_code",
            )


@dataclass(frozen=True)
class ObservationBatch:
    """One adapter's normalized view of a session over the shared CausalGraph."""

    adapter_key: AgentAdapterKey
    ingress_kind: IngressKind
    session_id: str
    graph: CausalGraph
    resource_observations: tuple[ActionResourceObservation, ...]

    def __post_init__(self) -> None:
        if _is_blank(self.session_id):
            raise AgentAdapterContractError(
                "INVALID_OBSERVATION_BATCH", "session_id must be non-blank"
            )
        # resource_observations is a tuple field; a caller-supplied list is a
        # contract error, never silently coerced.
        if not isinstance(self.resource_observations, tuple):
            raise AgentAdapterContractError(
                "INVALID_OBSERVATION_BATCH",
                "resource_observations must be a tuple",
            )
        seen: set[ActionIdentity] = set()
        for observation in self.resource_observations:
            if observation.action.session_id != self.session_id:
                raise AgentAdapterContractError(
                    "INVALID_OBSERVATION_BATCH",
                    f"observation {observation.action.action_id!r} belongs to "
                    f"session {observation.action.session_id!r}, not "
                    f"{self.session_id!r}",
                )
            if observation.action in seen:
                raise AgentAdapterContractError(
                    "DUPLICATE_ACTION_OBSERVATION",
                    f"action {observation.action.action_id!r} observed twice",
                )
            seen.add(observation.action)
            if (
                observation.state == ObservationResourceState.PENDING
                and self.ingress_kind != IngressKind.DIRECT
            ):
                raise AgentAdapterContractError(
                    "INVALID_OBSERVATION_BATCH",
                    "PENDING observations are only valid for DIRECT ingress",
                )


@dataclass(frozen=True)
class InterventionTarget:
    """One redundant-action intervention inside a host-neutral plan."""

    finding_id: str
    category: str
    action: ActionIdentity
    deny_text: str
    # The finding's versioned redundancy kind, or None.  Identity only: it
    # never selects or changes the deny text.
    kind: str | None = None

    def __post_init__(self) -> None:
        if _is_blank(self.finding_id) or _is_blank(self.deny_text):
            raise AgentAdapterContractError(
                "INVALID_INTERVENTION_TARGET",
                "finding_id and deny_text must be non-blank",
            )
        if (
            _is_blank(getattr(self.action, "session_id", None))
            or _is_blank(getattr(self.action, "action_id", None))
        ):
            raise AgentAdapterContractError(
                "INVALID_INTERVENTION_TARGET", "action must be valid"
            )
        if self.category not in ALLOWED_REDUNDANCY_CATEGORIES:
            raise AgentAdapterContractError(
                "UNKNOWN_INTERVENTION_CATEGORY",
                f"category {self.category!r} not in "
                f"{sorted(ALLOWED_REDUNDANCY_CATEGORIES)}",
            )
        _validate_target_kind(self.kind, self.category)


def _validate_target_kind(kind: object, category: str) -> None:
    """A target kind is absent, or a known kind of the target's category."""
    from src.engine.detection.redundancy.kinds import (  # noqa: PLC0415
        RedundancyKindError,
        validate_kind,
    )

    try:
        validate_kind(kind, category)
    except RedundancyKindError as exc:
        raise AgentAdapterContractError(exc.code, str(exc)) from None


@dataclass(frozen=True)
class InterventionPlan:
    """A shared, host-independent plan to be delivered by one exact adapter."""

    plan_id: str
    adapter_key: AgentAdapterKey
    session_id: str
    required_capability: InterventionCapability
    policy_revision: str
    targets: tuple[InterventionTarget, ...]

    def __post_init__(self) -> None:
        if (
            _is_blank(self.plan_id)
            or _is_blank(self.session_id)
            or _is_blank(self.policy_revision)
        ):
            raise AgentAdapterContractError(
                "INVALID_INTERVENTION_PLAN",
                "plan_id, session_id and policy_revision must be non-blank",
            )
        if not self.targets:
            raise AgentAdapterContractError(
                "INVALID_INTERVENTION_PLAN", "a plan needs at least one target"
            )
        seen: set[ActionIdentity] = set()
        for target in self.targets:
            if target.action.session_id != self.session_id:
                raise AgentAdapterContractError(
                    "INVALID_INTERVENTION_PLAN",
                    f"target {target.finding_id!r} belongs to session "
                    f"{target.action.session_id!r}, not {self.session_id!r}",
                )
            if target.action in seen:
                raise AgentAdapterContractError(
                    "DUPLICATE_INTERVENTION_TARGET",
                    f"action {target.action.action_id!r} targeted twice",
                )
            seen.add(target.action)


@dataclass(frozen=True)
class DeliveryReceipt:
    """Result of handing one plan to an exact intervention adapter."""

    plan_id: str
    adapter_key: AgentAdapterKey
    status: DeliveryStatus
    external_receipt_id: str | None
    reason_code: str | None

    def __post_init__(self) -> None:
        if self.status == DeliveryStatus.DELIVERED:
            if _is_blank(self.external_receipt_id) or self.reason_code is not None:
                raise AgentAdapterContractError(
                    "INVALID_DELIVERY_RECEIPT",
                    "DELIVERED needs an external receipt and no reason_code",
                )
        elif self.status == DeliveryStatus.REJECTED:
            if self.external_receipt_id is not None or _is_blank(self.reason_code):
                raise AgentAdapterContractError(
                    "INVALID_DELIVERY_RECEIPT",
                    "REJECTED needs a reason_code and no external receipt",
                )
        else:
            raise AgentAdapterContractError(
                "INVALID_DELIVERY_RECEIPT",
                f"unknown delivery status {self.status!r}",
            )


@dataclass(frozen=True)
class AdapterHealth:
    """Health report for one registered adapter, written by the outer host."""

    adapter_key: AgentAdapterKey
    status: AdapterHealthStatus
    reason_code: str | None

    def __post_init__(self) -> None:
        if self.status == AdapterHealthStatus.HEALTHY:
            if self.reason_code is not None:
                raise AgentAdapterContractError(
                    "INVALID_ADAPTER_HEALTH",
                    "HEALTHY must not carry a reason_code",
                )
        elif self.status in (
            AdapterHealthStatus.DEGRADED,
            AdapterHealthStatus.UNAVAILABLE,
        ):
            if _is_blank(self.reason_code):
                raise AgentAdapterContractError(
                    "INVALID_ADAPTER_HEALTH",
                    f"{self.status.value} requires a non-blank reason_code",
                )
        else:
            raise AgentAdapterContractError(
                "INVALID_ADAPTER_HEALTH",
                f"unknown health status {self.status!r}",
            )


# ---------------------------------------------------------------------------
# Resource state mapping helpers
# ---------------------------------------------------------------------------


def resource_observation_from_outcome(
    action: ActionIdentity,
    outcome: ResourceBindingOutcome,
) -> ActionResourceObservation:
    """Map a strict phase 1 outcome to the same-named resource observation.

    ``BOUND``/``NOT_APPLICABLE``/``UNAVAILABLE`` are preserved verbatim along
    with the *same* outcome object; there is no default branch and no
    fabricated ``BOUND`` for an unresolved action.
    """
    if outcome.state == ResourceBindingState.BOUND:
        state = ObservationResourceState.BOUND
    elif outcome.state == ResourceBindingState.NOT_APPLICABLE:
        state = ObservationResourceState.NOT_APPLICABLE
    elif outcome.state == ResourceBindingState.UNAVAILABLE:
        state = ObservationResourceState.UNAVAILABLE
    return ActionResourceObservation(
        action=action,
        state=state,
        reason_code=outcome.reason_code,
        outcome=outcome,
    )


def pending_resource_observation(
    action: ActionIdentity,
) -> ActionResourceObservation:
    """Build the only PENDING observation: DIRECT correlation not yet paired."""
    return ActionResourceObservation(
        action=action,
        state=ObservationResourceState.PENDING,
        reason_code="DIRECT_CORRELATION_PENDING",
        outcome=None,
    )


def validate_resolved_resource_observations(
    resolved_actions: Iterable[ActionIdentity],
    observations: Iterable[ActionResourceObservation],
) -> None:
    """Ensure every resolved action has exactly one non-PENDING observation.

    Materializes both iterables once so a generator from a future Hermes
    adapter cannot be consumed twice and silently miss a violation.  A
    resolved action that is missing, duplicated or still only PENDING raises
    ``MISSING_RESOURCE_OUTCOME``; this helper never guesses an outcome.
    """
    resolved = list(resolved_actions)
    observations = list(observations)
    non_pending_by_action: dict[ActionIdentity, int] = {}
    for observation in observations:
        if observation.state != ObservationResourceState.PENDING:
            action = observation.action
            non_pending_by_action[action] = non_pending_by_action.get(action, 0) + 1
    for action in resolved:
        if non_pending_by_action.get(action, 0) != 1:
            raise AgentAdapterContractError(
                "MISSING_RESOURCE_OUTCOME",
                f"resolved action {action.session_id}/{action.action_id} must "
                "have exactly one non-PENDING resource observation",
            )


# ---------------------------------------------------------------------------
# Adapter protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class ObservationAdapter(Protocol):
    """Converts one agent's raw input into a normalized :class:`ObservationBatch`.

    ``raw: object`` is deliberate: each agent's wire payload only exists inside
    its own observation adapter and never crosses the ObservationBatch boundary.
    """

    @property
    def key(self) -> AgentAdapterKey: ...

    @property
    def ingress_kind(self) -> IngressKind: ...

    def normalize(self, raw: object) -> ObservationBatch: ...


@runtime_checkable
class InterventionAdapter(Protocol):
    """Delivers a shared :class:`InterventionPlan` through one exact route."""

    @property
    def key(self) -> AgentAdapterKey: ...

    @property
    def capabilities(self) -> frozenset[InterventionCapability]: ...

    def deliver(self, plan: InterventionPlan) -> DeliveryReceipt: ...

    def health(self) -> AdapterHealth: ...
