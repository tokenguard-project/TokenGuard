"""Cleanup executor and intervention guard (CUR-EXEC).

Provides the safety guard and execution API that turns a :class:`CleanupPlan`
into real cleanup actions.  The guard enforces five conditions before any
target can be executed; the executor orchestrates execution through the
:class:`ProcessController`.

Architecture:
    evaluate_intervention_guard → InterventionGuardDecision
    execute_cleanup_plan → CleanupExecutionSummary
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from src.engine.diagnosis.policies import DEFAULT_POLICY_MATRIX, LevelStr, RuntimePolicy
from src.harness.process_controller import ProcessController
from src.harness.skills.cleanup_redundant_spans import (
    CleanupExecutionResult,
    CleanupExecutionTarget,
    CleanupPlan,
)
from src.harness.span_pid_resolver import SpanPidResolution


# ---------------------------------------------------------------------------
# Confirmation (user input)
# ---------------------------------------------------------------------------


@dataclass
class CleanupConfirmation:
    """User confirmation for executing a cleanup plan.

    ``secondary_confirmed`` is required for L4 terminate targets.
    """

    confirmed: bool
    """Whether the user confirmed the cleanup action."""

    secondary_confirmed: bool = False
    """For L4 terminate: whether the user provided secondary confirmation."""

    actor: str = "user"
    """Who confirmed (always ``"user"`` for current-state)."""


# ---------------------------------------------------------------------------
# Guard
# ---------------------------------------------------------------------------


@dataclass
class InterventionGuardDecision:
    """Result of evaluating the intervention guard for a single target.

    Attributes:
        allowed: Whether the target passed all guard conditions.
        reasons: Human-readable reasons (one per failed condition).
        required_secondary_confirmation: True if this target needs secondary
            confirmation before execution (L4 terminate).
    """

    allowed: bool
    reasons: list[str] = field(default_factory=list)
    required_secondary_confirmation: bool = False


# Thresholds
_NEGATIVE_VERDICT_CONFIDENCE = 0.2
"""Confidence below this is treated as a negative (not_redundant) verdict."""


def _get_min_confidence(level: LevelStr) -> float:
    """Get the minimum confidence threshold for a policy level.

    Uses the first policy entry's min_confidence as the baseline.
    """
    entries = DEFAULT_POLICY_MATRIX.get(level, [])
    if not entries:
        return 0.5
    return entries[0]["trigger"]["min_confidence"]


def evaluate_intervention_guard(
    target: CleanupExecutionTarget,
    *,
    runtime_policy: RuntimePolicy,
    confirmation: CleanupConfirmation,
) -> InterventionGuardDecision:
    """Evaluate the five-condition intervention guard for a single target.

    Guard conditions:
        1. Target is locatable (not a node_label, has span_id or pid_tree).
        2. Terminate mode requires a non-empty pid_tree.
        3. Verdict is not negative (confidence >= 0.2).
        4. Confidence meets the runtime policy threshold.
        5. User has confirmed the action.

    Additional rules:
        - L4 ``terminate`` requires secondary confirmation.
        - L5 confirmed can proceed with one confirmation.
        - L1 always allows (observe-only).

    Returns:
        :class:`InterventionGuardDecision` with ``allowed`` and detailed reasons.
    """
    reasons: list[str] = []

    # ── Condition 1: locatable ──────────────────────────────────────────
    if target.target_type == "node_label":
        reasons.append("Node label targets are not locatable and cannot be executed.")
        return InterventionGuardDecision(allowed=False, reasons=reasons)

    if not target.span_id and not target.pid_tree:
        reasons.append("Target has no span_id or pid_tree binding — not locatable.")
        return InterventionGuardDecision(allowed=False, reasons=reasons)

    # ── Condition 2: terminate requires pid_tree AND allowed level ──────
    if target.requested_mode == "terminate":
        if not target.pid_tree:
            reasons.append(
                "Terminate mode requires a non-empty pid_tree. "
                "No processes to control."
            )
        # L1/L2/L3 must never terminate (Plan 4: L3 executes skip/cancel only)
        if runtime_policy.level in ("L1", "L2", "L3"):
            reasons.append(
                f"Terminate mode is not allowed at level {runtime_policy.level}. "
                "Only L4 (with secondary confirmation) and L5 can terminate."
            )

    # ── Condition 3: not negative verdict ───────────────────────────────
    if target.confidence < _NEGATIVE_VERDICT_CONFIDENCE:
        reasons.append(
            f"Confidence ({target.confidence:.2f}) is below the negative-verdict "
            f"threshold ({_NEGATIVE_VERDICT_CONFIDENCE}). Target is considered "
            f"'not_redundant' — negative verdict denies cleanup."
        )

    # ── Condition 4: confidence meets policy threshold ──────────────────
    min_conf = _get_min_confidence(runtime_policy.level)
    if target.confidence < min_conf:
        reasons.append(
            f"Confidence ({target.confidence:.2f}) is below the policy-level "
            f"minimum ({min_conf}) for level {runtime_policy.level}."
        )

    # ── Condition 5: user confirmation ──────────────────────────────────
    if not confirmation.confirmed:
        reasons.append("User has not confirmed this cleanup action.")

    # ── Build decision ──────────────────────────────────────────────────
    allowed = len(reasons) == 0

    # L4 terminate: if all other conditions pass but no secondary
    # confirmation, require secondary confirmation before execution.
    if (
        allowed
        and target.requested_mode == "terminate"
        and runtime_policy.level == "L4"
        and not confirmation.secondary_confirmed
    ):
        return InterventionGuardDecision(
            allowed=False,
            reasons=["L4 terminate requires secondary confirmation."],
            required_secondary_confirmation=True,
        )

    return InterventionGuardDecision(allowed=allowed, reasons=reasons)


# ---------------------------------------------------------------------------
# Execution summary
# ---------------------------------------------------------------------------


@dataclass
class CleanupExecutionSummary:
    """Summary after executing a :class:`CleanupPlan`.

    Attributes:
        plan: The original cleanup plan.
        targets: All execution targets derived from the plan.
        results: Per-target execution results.
        denied_count: Number of targets denied by the guard.
        executed_count: Number of targets successfully executed.
        failed_count: Number of targets that failed during execution.
        not_executable_count: Number of targets that were not executable.
        requires_secondary_confirmation: Targets that need secondary confirmation.
    """

    plan: CleanupPlan
    targets: list[CleanupExecutionTarget] = field(default_factory=list)
    results: list[CleanupExecutionResult] = field(default_factory=list)

    @property
    def denied_count(self) -> int:
        return sum(1 for r in self.results if r.status == "denied")

    @property
    def executed_count(self) -> int:
        return sum(1 for r in self.results if r.status == "executed")

    @property
    def failed_count(self) -> int:
        return sum(1 for r in self.results if r.status == "failed")

    @property
    def not_executable_count(self) -> int:
        return sum(1 for r in self.results if r.status == "not_executable")

    @property
    def requires_secondary_confirmation(self) -> list[str]:
        """Target ids that require secondary confirmation (L4 terminate)."""
        return [
            r.target.target_id for r in self.results
            if r.status == "denied"
            and "secondary confirmation" in r.message.lower()
        ]


# ---------------------------------------------------------------------------
# Execution API
# ---------------------------------------------------------------------------


def _plan_to_targets(
    plan: CleanupPlan,
    *,
    runtime_policy: RuntimePolicy | None = None,
    span_pid_resolver: Callable[[str, str], SpanPidResolution] | None = None,
) -> list[CleanupExecutionTarget]:
    """Convert a :class:`CleanupPlan` into executable targets.

    Execution mode selection (per Plan 4):
        - Resolvable span with live PID tree → ``terminate``.
        - Unresolvable span (remote, in-process, low-confidence, missing cmdline)
          → ``not_executable``.
        - Hook-time pre-execution → ``skip`` (only when called from hook path).
        - Without a resolver, blocked-state span targets → ``cancel``.
        - Unresolved node labels → ``not_executable``.

    When *span_pid_resolver* is provided, each span action is resolved to a
    live PID tree.  Only ``command_match`` with medium/high confidence passes;
    everything else returns ``not_executable`` with a specific reason.
    """
    targets: list[CleanupExecutionTarget] = []

    for i, action in enumerate(plan.actions):
        if span_pid_resolver is not None:
            resolution = span_pid_resolver(plan.session_id, action.target)
            if resolution.executable:
                target = CleanupExecutionTarget(
                    target_id=f"target-{i}-{action.target[:16]}",
                    target_type="span",
                    requested_mode="terminate",
                    pattern_id=action.pattern_id,
                    reason=action.reason,
                    span_id=action.target,
                    pid_tree=list(resolution.pid_tree),
                    confidence=_severity_to_confidence(action.severity),
                )
            else:
                target = CleanupExecutionTarget(
                    target_id=f"target-{i}-{action.target[:16]}",
                    target_type="span",
                    requested_mode="not_executable",
                    pattern_id=action.pattern_id,
                    reason=action.reason,
                    span_id=action.target,
                    confidence=_severity_to_confidence(action.severity),
                    not_executable_reason=resolution.reason,
                )
        else:
            target = CleanupExecutionTarget(
                target_id=f"target-{i}-{action.target[:16]}",
                target_type="span",
                requested_mode="cancel",  # blocked-state default: cooperative cancel
                pattern_id=action.pattern_id,
                reason=action.reason,
                span_id=action.target,
                confidence=_severity_to_confidence(action.severity),
            )
        targets.append(target)

    for i, label in enumerate(plan.unresolved_node_labels):
        target = CleanupExecutionTarget(
            target_id=f"label-{i}-{label[:16]}",
            target_type="node_label",
            requested_mode="not_executable",
            pattern_id="",
            reason=f"Unresolved node label: {label}",
            not_executable_reason="node_label cannot be executed",
        )
        targets.append(target)

    return targets


def _severity_to_confidence(severity: str) -> float:
    """Map severity label to approximate confidence for guard checks."""
    return {"high": 0.85, "medium": 0.6, "low": 0.35}.get(severity, 0.5)


def execute_cleanup_plan(
    plan: CleanupPlan,
    *,
    confirmation: CleanupConfirmation,
    runtime_policy: RuntimePolicy,
    process_controller: ProcessController,
    span_pid_resolver: Callable[[str, str], SpanPidResolution] | None = None,
) -> CleanupExecutionSummary:
    """Execute a confirmed :class:`CleanupPlan`.

    Execution rules:
        - Every actionable target passes through the guard first.
        - Guard-denied targets produce ``"denied"`` results.
        - Node labels always produce ``"not_executable"``.
        - Propagated candidates retain ``propagated=True`` in results.
        - ``terminate`` targets go through :class:`ProcessController`.

    When *span_pid_resolver* is provided, span targets are resolved to live
    PID trees before execution.  Without it, targets default to ``cancel``
    mode (which returns ``not_executable`` for blocked-state cleanup — there
    is no real cancellation API yet).

    Returns:
        :class:`CleanupExecutionSummary` with per-target results.
    """
    targets = _plan_to_targets(
        plan,
        runtime_policy=runtime_policy,
        span_pid_resolver=span_pid_resolver,
    )
    results: list[CleanupExecutionResult] = []

    for target in targets:
        # Node labels are always not_executable
        if target.target_type == "node_label":
            results.append(
                CleanupExecutionResult(
                    target=target,
                    status="not_executable",
                    actual_mode="not_executable",
                    message=target.not_executable_reason or "Node label cannot be executed.",
                )
            )
            continue

        # P2a fix: not_executable targets skip the guard entirely.
        # The resolver has already determined they cannot be executed
        # (remote span, low confidence, missing cmdline, etc.).
        # Running them through the guard risks misclassifying them as
        # "denied" when the confidence falls below policy thresholds,
        # which loses the resolver's specific not_executable_reason.
        if target.requested_mode == "not_executable":
            results.append(
                CleanupExecutionResult(
                    target=target,
                    status="not_executable",
                    actual_mode="not_executable",
                    message=target.not_executable_reason or "Target is not executable.",
                )
            )
            continue

        # Guard check
        decision = evaluate_intervention_guard(
            target,
            runtime_policy=runtime_policy,
            confirmation=confirmation,
        )

        if not decision.allowed:
            if decision.required_secondary_confirmation:
                results.append(
                    CleanupExecutionResult(
                        target=target,
                        status="denied",
                        actual_mode=target.requested_mode,
                        message="L4 terminate requires secondary confirmation.",
                    )
                )
            else:
                results.append(
                    CleanupExecutionResult(
                        target=target,
                        status="denied",
                        actual_mode=target.requested_mode,
                        message="; ".join(decision.reasons),
                    )
                )
            continue

        # Execute based on requested mode
        if target.requested_mode == "skip":
            # skip is ONLY for hook-time pre-execution denial (Plan 4)
            results.append(
                CleanupExecutionResult(
                    target=target,
                    status="executed",
                    actual_mode="skip",
                    message=f"Skipped span {target.span_id} at hook time (pre-execution denial).",
                )
            )
        elif target.requested_mode == "cancel":
            # cancel is for blocked-state cooperative cancellation (Plan 4).
            # There is no real cancellation API yet — fail closed.
            results.append(
                CleanupExecutionResult(
                    target=target,
                    status="not_executable",
                    actual_mode="not_executable",
                    message=(
                        f"Cancel mode is not supported for blocked-state cleanup — "
                        f"no real cancellation API is available. "
                        f"Span {target.span_id} requires a pid_tree for terminate."
                    ),
                )
            )
        elif target.requested_mode == "terminate":
            ctrl_result = process_controller.terminate_tree(target.pid_tree)
            results.append(
                CleanupExecutionResult(
                    target=target,
                    status=ctrl_result.status,
                    actual_mode="terminate",
                    message=ctrl_result.message,
                    control={
                        "terminated_pids": list(ctrl_result.terminated_pids),
                        "killed_pids": list(ctrl_result.killed_pids),
                    },
                )
            )
        else:
            results.append(
                CleanupExecutionResult(
                    target=target,
                    status="not_executable",
                    actual_mode="not_executable",
                    message=f"Unknown requested_mode: {target.requested_mode}",
                )
            )

    return CleanupExecutionSummary(
        plan=plan,
        targets=targets,
        results=results,
    )
