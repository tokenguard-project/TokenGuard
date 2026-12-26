"""Plan host-neutral interventions from locator findings (phase 5 §1.2).

The planner is the shared core that turns already-validated locator findings
into exactly one :class:`InterventionPlan` for one exact adapter route.  It
owns no delivery: handing the plan to an adapter is the caller's job.  Its
fixed order of work is:

1. Validate the request shape (identifiers, key, capability, findings tuple).
2. Reject ambiguous batches: mixed sessions or a repeated action identity are
   contract errors, never merged, deduped or kept-first.
3. Preflight the exact route once via
   :meth:`AgentAdapterRegistry.require_capability`; a coded
   :class:`AgentAdapterContractError` propagates as-is — no fallback to
   another key or capability.
4. Only then render each target's deny text through the shared
   :func:`render_deny_text` (the caller's ``deny_kind`` is passed through
   verbatim, never chosen by agent, source or capability) and assemble the
   single plan.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.engine.agent_adapters.contracts import (
    ActionIdentity,
    AgentAdapterKey,
    InterventionCapability,
    InterventionPlan,
    InterventionTarget,
)
from src.engine.agent_adapters.deny_text import DenyKind, render_deny_text
from src.engine.agent_adapters.registry import AgentAdapterRegistry
from src.engine.detection.redundancy.contracts import ALLOWED_REDUNDANCY_CATEGORIES


class InterventionPlanningError(ValueError):
    """An intervention planning request or locator finding was invalid."""

    code: str

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        message = code if not detail else f"{code}: {detail}"
        super().__init__(message)


def _is_blank(value: object) -> bool:
    """Return True when *value* is missing or whitespace-only."""
    return not isinstance(value, str) or not value.strip()


@dataclass(frozen=True)
class LocatorFindingForIntervention:
    """The locator facts the shared planner needs, and nothing more.

    This is a planning input, not an ORM row: no node id, span, prompt, PID,
    source kind or agent name crosses into the shared core.  A malformed
    field aborts construction with ``INVALID_LOCATOR_FINDING_FOR_PLAN``
    instead of being repaired with defaults.
    """

    finding_id: str
    session_id: str
    category: str
    action_identity: str
    target_display: str
    kind: str | None = None

    def __post_init__(self) -> None:
        for field in (
            "finding_id",
            "session_id",
            "action_identity",
            "target_display",
        ):
            if _is_blank(getattr(self, field)):
                raise InterventionPlanningError(
                    "INVALID_LOCATOR_FINDING_FOR_PLAN",
                    f"{field} must be a non-blank string",
                )
        if (
            not isinstance(self.category, str)
            or self.category not in ALLOWED_REDUNDANCY_CATEGORIES
        ):
            raise InterventionPlanningError(
                "INVALID_LOCATOR_FINDING_FOR_PLAN",
                f"category {self.category!r} not in "
                f"{sorted(ALLOWED_REDUNDANCY_CATEGORIES)}",
            )
        from src.engine.detection.redundancy.kinds import (  # noqa: PLC0415
            RedundancyKindError,
            validate_kind,
        )

        try:
            validate_kind(self.kind, self.category)
        except RedundancyKindError as exc:
            raise InterventionPlanningError(
                "INVALID_LOCATOR_FINDING_FOR_PLAN", str(exc)
            ) from None


class InterventionPlanner:
    """Build one :class:`InterventionPlan` for one exact adapter route."""

    def __init__(self, registry: AgentAdapterRegistry) -> None:
        self._registry = registry

    def plan(
        self,
        *,
        plan_id: str,
        adapter_key: AgentAdapterKey,
        required_capability: InterventionCapability,
        policy_revision: str,
        deny_kind: DenyKind,
        findings: tuple[LocatorFindingForIntervention, ...],
    ) -> InterventionPlan:
        # 1. Request shape: every identifier is explicit; there is no default
        #    plan_id, policy_revision or target display, no generated UUID,
        #    and never an empty plan.
        if (
            _is_blank(plan_id)
            or _is_blank(policy_revision)
            or not isinstance(adapter_key, AgentAdapterKey)
            or not isinstance(required_capability, InterventionCapability)
            or not isinstance(findings, tuple)
            or not findings
        ):
            raise InterventionPlanningError(
                "INVALID_INTERVENTION_PLANNING_REQUEST",
                "plan_id/policy_revision must be non-blank strings, "
                "adapter_key/required_capability must be contract instances "
                "and findings must be a non-empty tuple",
            )

        # 2. Batch ambiguity: one plan is one session, and the same action is
        #    never targeted twice under different findings.
        session_id = findings[0].session_id
        for finding in findings:
            if finding.session_id != session_id:
                raise InterventionPlanningError(
                    "CROSS_SESSION_LOCATOR_FINDINGS",
                    f"finding {finding.finding_id!r} belongs to session "
                    f"{finding.session_id!r}, not {session_id!r}",
                )
        seen_action_identities: set[str] = set()
        for finding in findings:
            if finding.action_identity in seen_action_identities:
                raise InterventionPlanningError(
                    "DUPLICATE_LOCATOR_ACTION_IDENTITY",
                    f"action_identity {finding.action_identity!r} appears "
                    "twice in the batch",
                )
            seen_action_identities.add(finding.action_identity)

        # 3. Preflight the exact route once, strictly before any deny text is
        #    rendered or any target is constructed.  ADAPTER_NOT_REGISTERED /
        #    UNSUPPORTED_INTERVENTION_CAPABILITY propagate as-is; there is no
        #    fallback to another key or capability.
        self._registry.require_capability(adapter_key, required_capability)

        # 4. Render and assemble in input order.
        targets = tuple(
            InterventionTarget(
                finding_id=finding.finding_id,
                category=finding.category,
                action=ActionIdentity(finding.session_id, finding.action_identity),
                deny_text=render_deny_text(
                    deny_kind, target_display=finding.target_display
                ),
                kind=finding.kind,
            )
            for finding in findings
        )
        plan = InterventionPlan(
            plan_id=plan_id,
            adapter_key=adapter_key,
            session_id=session_id,
            required_capability=required_capability,
            policy_revision=policy_revision,
            targets=targets,
        )

        # 5. Return the plan only: no deliver(), no store, no network.
        return plan
