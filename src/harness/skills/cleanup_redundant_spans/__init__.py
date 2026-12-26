"""One-click redundant span cleanup skill (CUR-SKILL).

Consumes a :class:`SessionProblemList` and produces a :class:`CleanupPlan`
listing what should be removed, why, and estimated savings.  This skill
**never** executes deletions — it only returns the plan for user confirmation.

Real termination is deferred to the future-state ProcessController.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from src.engine.diagnosis.problems import SessionProblemList

TargetType = Literal["span", "node_label"]

# ---------------------------------------------------------------------------
# Execution models (Task 1)
# ---------------------------------------------------------------------------

ExecutionMode = Literal["skip", "cancel", "terminate", "not_executable"]
"""Backend execution mode — internal, never shown to the user."""

ExecutionStatus = Literal["planned", "executed", "denied", "failed", "not_executable"]
"""Result status for a single cleanup target."""


@dataclass
class CleanupExecutionTarget:
    """An executable cleanup target derived from a :class:`CleanupPlan`.

    Each target maps to one intervention action the harness can execute.
    ``requested_mode`` is the desired execution mode; the actual mode is
    determined by the guard and executor at runtime.
    """

    target_id: str
    """Unique id for this target (stable across re-execution)."""

    target_type: Literal["span", "process_tree", "hook_call", "node_label"]
    """What kind of target this is — determines available execution modes."""

    requested_mode: ExecutionMode
    """Desired execution mode.  The guard may downgrade this."""

    pattern_id: str
    """KB pattern that triggered this target."""

    reason: str
    """Human-readable reason for this cleanup action."""

    span_id: str | None = None
    """The associated span id, if any."""

    pid_tree: list[int] = field(default_factory=list)
    """OS process ids forming the process tree to terminate."""

    confidence: float = 0.0
    """Confidence [0.0, 1.0] from the KB verdict."""

    propagated: bool = False
    """True if this target was propagated from an upstream causal match."""

    not_executable_reason: str | None = None
    """If not executable, explains why (e.g. 'node_label cannot be executed')."""


@dataclass
class CleanupExecutionResult:
    """The outcome of attempting to execute a single :class:`CleanupExecutionTarget`."""

    target: CleanupExecutionTarget
    """The target that was processed."""

    status: ExecutionStatus
    """What happened: planned, executed, denied, failed, or not_executable."""

    actual_mode: ExecutionMode
    """The execution mode that was actually used (may differ from requested)."""

    message: str
    """Human-readable result message (for logging / API response)."""

    control: dict[str, object] | None = None
    """Structured process-control details for terminate results, when available."""


# ---------------------------------------------------------------------------
# Output schemas
# ---------------------------------------------------------------------------


@dataclass
class CleanupAction:
    """A single cleanup action for a span.

    Only real span ids produce cleanup actions.  Pattern-level node labels
    (from ``nodes_to_clear``) that cannot be resolved to specific spans are
    listed in :attr:`CleanupPlan.unresolved_node_labels` instead.
    """

    target: str
    """The span_id to clean (actionable, traceable)."""

    pattern_id: str
    """KB pattern that triggered this action."""

    reason: str
    """Human-readable reason, e.g. "Matched confirmed_redundant pattern pat-001"."""

    target_type: TargetType = "span"
    """Always ``"span"`` for actionable targets.  ``"node_label"`` targets
    are handled via :attr:`CleanupPlan.unresolved_node_labels`."""

    action_type: str = "cleanup"
    """Fixed to ``"cleanup"`` for this skill."""

    estimated_saving_tokens: int = 0
    """Estimated token saving (rough heuristic from occurrence_count)."""

    severity: str = "medium"
    """``"high"`` | ``"medium"`` | ``"low"`` — based on verdict_confidence."""

    source_verdict: str = "likely_redundant"
    """The redundancy verdict from the KB pattern."""


@dataclass
class CleanupPlan:
    """A cleanup plan derived from a :class:`SessionProblemList`.

    This is a **read-only plan** — the caller must present it to the user
    for confirmation before any execution.  Real span termination is handled
    by the future-state :class:`ProcessController`.

    ``unresolved_node_labels`` lists pattern-level node kind labels
    (e.g. ``"[tool_decision:Grep]"``) that the KB recommends clearing but
    cannot be resolved to specific span ids in the current phase.  These
    are informational only — they MUST NOT be passed as ``span_ids`` to
    the intervention API.
    """

    session_id: str = ""
    actions: list[CleanupAction] = field(default_factory=list)
    """Actionable span-level cleanup targets (real span_ids only)."""

    unresolved_node_labels: list[str] = field(default_factory=list)
    """Node labels from KB patterns that cannot be resolved to span ids.
    Informational only — do not pass to intervention API as span_ids."""

    total_estimated_saving_tokens: int = 0
    total_actions: int = 0
    requires_confirmation: bool = True
    warnings: list[str] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        """True if no actions AND no unresolved labels."""
        return len(self.actions) == 0 and len(self.unresolved_node_labels) == 0

    @property
    def has_actions(self) -> bool:
        """True if there is at least one actionable span target."""
        return len(self.actions) > 0

    @property
    def high_severity_count(self) -> int:
        """Number of actions with severity ``"high"``."""
        return sum(1 for a in self.actions if a.severity == "high")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def build_cleanup_plan(problem_list: SessionProblemList) -> CleanupPlan:
    """Build a cleanup plan from a :class:`SessionProblemList`.

    **This function does NOT execute any deletions.**  It returns a
    :class:`CleanupPlan` that the caller must present for user confirmation.

    Rules (per CUR-SKILL, CUR-INTERVENE):

    1. Only **confirmed problems** (chain-level KB hits) produce actions.
       ``candidate_risks`` are **never** included.
    2. Each problem's ``matched_spans`` become :class:`CleanupAction`
       entries with ``target_type="span"``.  These are actionable.
    3. Each problem's ``nodes_to_clear`` labels are collected into
       ``unresolved_node_labels`` — they are **not** actionable targets.
       They describe what *kind* of node to clear, but cannot be resolved
       to specific span ids in the current phase without full causal graph
       integration.  They MUST NOT be passed as ``span_ids`` to the
       intervention API.
    4. Span-level actions are deduplicated by ``target`` across all
       problems (first match wins, highest confidence takes priority).
       Node labels are deduplicated separately.
    5. ``severity`` is derived from ``verdict_confidence``:
       ≥0.8 → ``"high"``, ≥0.5 → ``"medium"``, <0.5 → ``"low"``.
    6. ``estimated_saving_tokens`` is proportional to ``occurrence_count``
       divided among span actions (rough heuristic).  Node labels do not
       get individual saving estimates.

    Parameters:
        problem_list: The session problem list from :func:`build_problem_list`.

    Returns:
        A :class:`CleanupPlan` ready for user review.
    """
    if not problem_list.has_problems:
        return CleanupPlan(
            session_id=problem_list.session_id,
            requires_confirmation=True,
        )

    actions: list[CleanupAction] = []
    seen_spans: set[str] = set()
    seen_labels: set[str] = set()

    for problem in problem_list.problems:
        severity = _severity_from_confidence(problem.verdict_confidence)

        # Only span actions get a saving estimate
        num_span_actions = len(problem.matched_spans)
        saving_per_span = (
            problem.occurrence_count // max(num_span_actions, 1)
        )

        # ── Action for each matched SPAN (actionable) ──────────────
        for span_id in problem.matched_spans:
            if span_id not in seen_spans:
                seen_spans.add(span_id)
                actions.append(
                    CleanupAction(
                        target=span_id,
                        target_type="span",
                        pattern_id=problem.pattern_id,
                        reason=f"Matched {problem.verdict} pattern {problem.pattern_id[:12]} "
                        f"via {problem.match_type} match on chain",
                        estimated_saving_tokens=saving_per_span,
                        severity=severity,
                        source_verdict=problem.verdict,
                    )
                )

        # ── Node labels → unresolved (NOT actionable) ─────────────
        for label in problem.nodes_to_clear:
            if label not in seen_labels:
                seen_labels.add(label)

    unresolved = sorted(seen_labels)

    # Sort span actions: high severity first, then by estimated_saving desc
    actions.sort(
        key=lambda a: (_severity_rank(a.severity), a.estimated_saving_tokens),
        reverse=True,
    )

    # Build warnings
    warnings: list[str] = []
    if any(a.severity == "high" for a in actions):
        high_count = sum(1 for a in actions if a.severity == "high")
        warnings.append(
            f"{high_count} high-severity action(s) detected. "
            "Review carefully before confirming — these have high KB confidence."
        )
    if unresolved:
        warnings.append(
            f"{len(unresolved)} node label(s) from KB patterns could not be "
            "resolved to specific span ids in the current phase. "
            "Review manually before taking action."
        )
    if len(actions) > 10:
        warnings.append(
            f"Large cleanup plan ({len(actions)} span actions). "
            "Consider reviewing in batches to avoid unintended side effects."
        )

    total_saving = sum(a.estimated_saving_tokens for a in actions)

    return CleanupPlan(
        session_id=problem_list.session_id,
        actions=actions,
        unresolved_node_labels=unresolved,
        total_estimated_saving_tokens=total_saving,
        total_actions=len(actions),
        requires_confirmation=True,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _severity_from_confidence(confidence: float) -> str:
    """Map verdict_confidence to severity label."""
    if confidence >= 0.8:
        return "high"
    if confidence >= 0.5:
        return "medium"
    return "low"


def _severity_rank(severity: str) -> int:
    """Numeric rank for sorting (higher = more severe)."""
    return {"high": 3, "medium": 2, "low": 1}.get(severity, 0)
