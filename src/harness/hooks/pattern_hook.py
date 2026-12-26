"""Zero-threshold hook evaluator over a session's forbidden-behavior set
(FUT-HOOK-EVAL v3).

Design rationale
-----------------
The current-state guard (``src.engine.detection.redundancy.realtime.guard``)
already did the hard work: it froze, judged, and removed the redundant
behaviors that occurred DURING the session that just ran, and persisted the
result as ``RedundancyFindingRecord`` rows. By the time a session enters the
future state, that judgment is finished and final.

The future-state hook therefore does NOT re-run that judgment. It does not
build a causal graph, does not synthesize a hypothetical node for the
about-to-run tool call, and does not test graph reachability. Those are
current-state concepts (a live behavior graph with a real process to
freeze); none of them apply to a call that has not happened yet.

Instead, this module works off two much simpler pieces of state, both
already assembled once per session by
:mod:`src.harness.profile.session_profile`:

1. A :class:`ForbiddenSet` — a flat, read-only list of the concrete
   behaviors (specific file, specific command) that THIS session's own
   history already confirmed redundant. Built once when the session enters
   the future state (see ``deploy_l1_l5``), not recomputed per call.
2. A :class:`SessionLedger` — a small, mutable record of what has already
   happened SINCE entering the future state (which targets were read,
   which commands already completed). This is bookkeeping, not a causal
   graph: no nodes, no edges, no traversal.

Evaluating a prospective tool call is then a direct membership test: does
(tool call, ledger state) match an entry in the forbidden set? Every test
is a set-membership check — never a numeric comparison, never a graph
traversal.

Pattern-scoped, not tool-scoped: every entry in the forbidden set is keyed
by a concrete target (a file path or a command), never by a tool name
alone. A brand-new file, a first-time command, or a write that follows a
legitimate read are never in the forbidden set, so no future task that
legitimately needs any given tool is ever blocked by name.

Per-category, not per-bucket: the forbidden set is keyed directly by this
session's own redundancy categories (whatever categories its own history
actually produced -- ``irrelevant_read``, ``idle_loop``, ``goal_inflation``
today, and any category the current-state judge emits in the future),
never collapsed into a small fixed enum of generic mechanism names. See
``src.harness.profile.session_profile``'s module docstring for the
``fires_on`` classification (``"repeat"`` vs ``"first_touch"``) that lets
this module's decision loop stay generic over category -- adding a new
category never requires a new branch here, only a new row in that
classification table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from src.engine.balance.registry import (
    BalanceCandidate,
    PriorObservation,
    RuleDecision,
    evaluate_rule1,
)
from src.engine.balance.safety import (
    CandidateContract,
    SafetyDecision,
    SafetyState,
    evaluate_safety_rules,
)
from src.engine.diagnosis.policies import RuntimePolicy

if TYPE_CHECKING:
    from src.harness.hooks.confirmed_targets import ConfirmedTarget


class PatternHookContractError(ValueError):
    """A forbidden-set input violated the hook's structural contract."""

    code: str

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        message = code if not detail else f"{code}: {detail}"
        super().__init__(message)

FiresOn = Literal["repeat_read", "repeat_rerun", "first_touch"]
"""The mechanic by which a category's forbidden-set entries are triggered
-- three shapes, each a distinct, honest semantic fact about the category
(not an artificial bucket, and not a threshold):

- ``"repeat_read"``: a single read is not yet redundant -- only a SECOND
  read of the same target, with no intervening write, is (the earlier read
  might have been invalidated by the write, so it no longer counts as
  stale). Only matches when the prospective call is itself a read-family
  tool. Requires the session ledger's ``last_action`` to tell "already read,
  no write since" from "first touch" or "written since".
- ``"repeat_rerun"``: a single execution is not yet redundant -- only an
  IDENTICAL rerun of the same (tool, target) call already completed this
  session is. Applies to any tool, not just reads. Requires the session
  ledger's ``completed_calls`` to tell "already completed once" from
  "never run".
- ``"first_touch"``: the action itself, not its repetition, was already
  judged unnecessary (e.g. by a knowledge-base row written during the
  history phase, such as ``goal_inflation``) -- fires on the very first
  touch, no repeat needed.

A category's ``fires_on`` value is assigned once, by
``session_profile._FIRES_ON_BY_CATEGORY``, from what that category's own
detector actually proves. The dispatch below branches on this 3-valued
mechanic, never on the category's name string -- so a brand-new category
needs exactly one new row in that classification table and zero changes to
this module.
"""

HookDecision = Literal["allow", "deny", "ask", "annotate"]
"""Hook evaluation decision -- unchanged contract from the deleted
threshold-based evaluator."""

ReasonPath = str
"""The real category name that produced the decision (e.g.
``"irrelevant_read"``, ``"idle_loop"``, ``"goal_inflation"``), or
``"none"`` if no forbidden-set entry matched (verdict is categorically
``negative``). Unlike the deleted bucket model, this is never a generic
mechanism label -- it is always the session's own, actual category name,
so an audit log or a rendered warning can say precisely which redundant
behavior fired."""

Verdict = Literal["negative", "confirmed"]
"""Categorical redundancy verdict for the prospective call.

- ``negative``: the call matches no entry in the forbidden set. Always
  ``allow``, at every level.
- ``confirmed``: the call matches a forbidden-set entry. Every entry in
  the forbidden set was already required, at construction time (see
  ``session_profile.to_forbidden_set``), to have a nonzero recorded
  resource cost -- so a ``confirmed`` verdict always corresponds to a
  real, demonstrable saving if denied.
"""

_READ_TOOLS = {
    "Read",
    "Grep",
    "Glob",
    "NotebookRead",
    "mcp_web_fetch",
    "mcp_office_docx_read",
    "mcp_office_pptx_read",
    "mcp_office_xlsx_read",
}
_WRITE_TOOLS = {
    "Write",
    "Edit",
    "NotebookEdit",
    "mcp_office_docx_create",
    "mcp_office_docx_edit",
    "mcp_office_gongwen_create",
    "mcp_office_pptx_create",
    "mcp_office_pptx_edit",
    "mcp_office_xlsx_create",
    "mcp_office_xlsx_edit",
    "mcp_image_gen_image_gen_create",
    "mcp_video_gen_video_gen_create",
    "mcp_mini_mini_word_create",
    "mcp_mini_mini_excel_create",
}


def operation_family(tool_name: str) -> Literal["read", "write", "execute"] | None:
    """Return the broad operation family for a tool name."""
    if not tool_name:
        return None
    if tool_name in _READ_TOOLS:
        return "read"
    if tool_name in _WRITE_TOOLS:
        return "write"
    return "execute"


def _is_read_tool(tool_name: str) -> bool:
    return tool_name in _READ_TOOLS


def _is_write_tool(tool_name: str) -> bool:
    return tool_name in _WRITE_TOOLS


def call_signature(tool_name: str, target_path: str) -> str:
    """Stable, human-readable identifier for a (tool, target) pair, used
    both to key forbidden-set entries and to look up ledger state."""
    return f"{tool_name}:{target_path}" if target_path else tool_name


@dataclass
class HookInput:
    """A single prospective tool call about to be evaluated."""

    event: str = "PreToolUse"
    tool_name: str = ""
    target_path: str = ""
    session_id: str = ""


@dataclass
class HookOutput:
    """Hook evaluation result -- unchanged contract from the deleted
    threshold-based evaluator, plus ``reason_path`` for auditability."""

    decision: HookDecision
    reason: str = ""
    reason_path: ReasonPath = "none"
    annotations: list[str] = field(default_factory=list)
    balance_rule_decision: RuleDecision | None = None
    balance_safety_decision: SafetyDecision | None = None
    # The redundancy kind of the forbidden-set group that matched, for audit
    # only; None for category-only (kind-less) matches and non-matches.
    kind: str | None = None


@dataclass
class ForbiddenSet:
    """The concrete, session-specific behaviors this session's own history
    already confirmed redundant -- built once per session (see
    ``session_profile.to_forbidden_set``), never recomputed per call.

    Every entry is keyed by a concrete TARGET (a file path or a command
    string), never by a tool name -- this is what keeps enforcement
    pattern-scoped: the forbidden set never says "block tool X", only
    "target Y is known to cause redundant repeats/actions".

    Every entry is also keyed by its session's OWN category -- whatever
    categories that session's own history actually produced -- never
    collapsed into a small fixed set of generic mechanism buckets. This is
    what makes the constraint set a direct reflection of the session's
    profile: two sessions with different redundancy histories get
    genuinely different forbidden sets (different categories present, not
    just different targets inside the same 3 buckets).

    Attributes:
        by_category: Category name -> the set of concrete targets this
            session's history confirmed redundant under that category.
            A category absent from this dict simply never occurred in this
            session's history -- there is nothing to look up, no "empty
            bucket".
        fires_on: Category name -> its :data:`FiresOn` mechanic. Assigned
            once by the profile builder (``session_profile.
            _FIRES_ON_BY_CATEGORY``) from the category's own semantics,
            never guessed here.
        ceiling_by_target: Target -> the enforcement ceiling its profile
            entries carry (``"annotate"`` or ``"deny"``). ``"annotate"``
            clamps every level's confirmed verdict to an annotation: a
            first-touch/LLM-judged target may be named but never denied.
        confirmed: Target -> an intervention already confirmed by a
            terminal event (a cancelled or killed rerun, or an evaluation
            seed). The strongest evidence there is -- denied at every
            enforcing level before any category lookup runs.
        plan_deny_text_by_target: Target -> the deny text an agent adapter
            already rendered upstream into ``InterventionPlan.target.
            deny_text``. Only the modern route fills this map (the CLI does
            so in a later task); this module imports nothing to populate
            it -- it is a pure consumer of the finished copy.
        strict_plan_text: The modern-route marker (the ONLY marker -- a
            missing deny field never flips a set into it). True requires
            every matched target, category or confirmed, to carry a
            non-blank ``plan_deny_text_by_target`` entry: missing text is a
            :class:`PatternHookContractError`, never a fallback to the
            dynamic renderer. False (the default) keeps the historical
            behavior for existing legacy/balance callers: deny copy is
            rendered on demand via ``_render_deny``.
    """

    by_category: dict[str, set[str]] = field(default_factory=dict)
    fires_on: dict[str, FiresOn] = field(default_factory=dict)
    ceiling_by_target: dict[str, str] = field(default_factory=dict)
    confirmed: dict[str, ConfirmedTarget] = field(default_factory=dict)
    plan_deny_text_by_target: dict[str, str] = field(default_factory=dict)
    strict_plan_text: bool = False
    # Kind-tagged entries live here and only here; ``by_category``/``fires_on``
    # keep the kind-less (legacy) entries.  A kind group is matched and worded
    # exactly like its category -- the kind is carried for audit.
    by_kind: dict[str, set[str]] = field(default_factory=dict)
    category_by_kind: dict[str, str] = field(default_factory=dict)
    fires_on_by_kind: dict[str, FiresOn] = field(default_factory=dict)


@dataclass
class SessionLedger:
    """Mutable bookkeeping of what has already happened in the CURRENT
    (future-state) session -- not a causal graph, just enough state to
    tell "first touch" from "repeat touch".

    Attributes:
        last_action: For each target touched this session, whether the
            most recent action on it was a ``"read"`` or a ``"write"``.
            Used to detect a same-target read with no intervening write.
        completed_calls: Call signatures that have completed at least once
            this session. Used to detect an identical rerun.
        balance_observations: Terminal observations eligible to satisfy
            balance attribute A2.  Each entry retains the target's write
            epoch at the time of the observation so B1 can be evaluated
            without inferring it from a legacy verdict.
        target_write_epochs: Number of completed writes to each target.
            This is deliberately independent from ``last_action``: a
            subsequent read must not erase the fact that a write intervened
            between two observations.
        invalidation_events: Ordered record of the actions that could have
            invalidated an earlier observation, each entry naming the action
            identity responsible (the empty string for a write tool, which
            has no command identity). Commands need this because their
            "target" is a command identity, never a file path, so a write to
            a file could never move their entry in ``target_write_epochs``
            and B1 would be vacuously true. See :meth:`command_write_epoch`.
    """

    last_action: dict[str, Literal["read", "write"]] = field(default_factory=dict)
    completed_calls: set[str] = field(default_factory=set)
    balance_observations: list[PriorObservation] = field(default_factory=list)
    target_write_epochs: dict[str, int] = field(default_factory=dict)
    invalidation_events: list[str] = field(default_factory=list)

    def record_completed_call(self, tool_name: str, target_path: str) -> None:
        """Record that a tool call has finished executing. Callers invoke
        this AFTER the real tool call completes -- the hook itself only
        ever reads the ledger, it never mutates it (evaluation must stay a
        pure, side-effect-free membership test)."""
        if target_path:
            if _is_read_tool(tool_name):
                self.last_action[target_path] = "read"
            elif _is_write_tool(tool_name):
                self.last_action[target_path] = "write"
                self.target_write_epochs[target_path] = (
                    self.target_write_epochs.get(target_path, 0) + 1
                )
        if _is_write_tool(tool_name):
            self.invalidation_events.append("")
        self.completed_calls.add(call_signature(tool_name, target_path))

    def command_write_epoch(self, identity: str | None) -> int:
        """Write epoch as seen by one command identity.

        B1 asks whether a write invalidated the earlier observation.  An
        action cannot invalidate itself -- the per-path epoch already has
        that property, because a read never bumps its own path's write
        epoch -- so the command analogue counts only the invalidating events
        raised by some *other* action.  The comparison itself stays a plain
        integer equality inside ``evaluate_b1``.
        """
        return sum(1 for source in self.invalidation_events if source != identity)

    def record_command_completion(
        self,
        *,
        identity: str | None,
        mutating: bool | None,
    ) -> None:
        """Record how a finished command call affects the write epoch.

        *mutating* is the caller's static verdict: True when a write
        indicator is present, False when the command is provably read-only,
        None when the evidence does not settle it.  Only a proven False is
        treated as harmless; True and None both raise an invalidating event,
        because a missed candidate costs far less than a fabricated one.
        """
        if mutating is not False:
            self.invalidation_events.append(identity if identity is not None else "")

    def record_balance_observation(
        self,
        *,
        target_path: str,
        strict_identity: str | None,
        relaxed_identity: str | None,
        tool_use_id: str,
        terminal_event: str,
        observable: bool = True,
        outcome_masked: bool = False,
        has_output: bool = True,
        success_proven: bool = False,
        target_write_epoch: int | None = None,
    ) -> None:
        """Retain one terminal result for later A2/B1 evaluation.

        Callers invoke this only after a real terminal hook event.  The
        observation carries the write epoch current at that instant, which
        keeps the later B1 check a pure comparison rather than a conclusion
        copied from the legacy redundancy detector.

        File observations leave *target_write_epoch* unset and get the
        per-path epoch.  Command observations pass
        :meth:`command_write_epoch` explicitly, because a command's target is
        an identity rather than a path.  *outcome_masked*, *has_output* and
        *success_proven* carry the facts an execution-time S3 needs about this
        result; *success_proven* is set only when a caller-declared success
        marker was actually seen in the output.
        """
        if not target_path or not tool_use_id or not terminal_event:
            return
        observation_epoch = (
            self.target_write_epochs.get(target_path, 0)
            if target_write_epoch is None
            else target_write_epoch
        )
        self.balance_observations.append(
            PriorObservation(
                target=target_path,
                strict_identity=strict_identity,
                relaxed_identity=relaxed_identity,
                target_write_epoch=observation_epoch,
                tool_use_id=tool_use_id,
                observable=observable,
                terminal_event=terminal_event,
                outcome_masked=outcome_masked,
                has_output=has_output,
                success_proven=success_proven,
            )
        )


def _strict_plan_deny_text(forbidden_set: ForbiddenSet, target_path: str) -> str:
    """Return the modern Plan deny text for *target_path*, or raise.

    ``strict_plan_text=True`` (the modern Claude route) consumes only the
    deny text an adapter already rendered upstream into
    ``InterventionPlan.target.deny_text``. A missing or blank entry is a
    :class:`PatternHookContractError` -- never a fallback to the dynamic
    renderer or to any category-level copy.
    """
    text = forbidden_set.plan_deny_text_by_target.get(target_path)
    if not isinstance(text, str) or not text.strip():
        raise PatternHookContractError(
            "MISSING_FORBIDDEN_TARGET_DENY_TEXT",
            f"strict_plan_text ForbiddenSet has no Plan deny text for "
            f"target {target_path!r}",
        )
    return text


def _deny_text_for(
    forbidden_set: ForbiddenSet,
    mechanic: str,
    *,
    target_display: str,
) -> str:
    """Deny copy for a confirmed category match, per route.

    Strict modern sets return the upstream Plan text verbatim; legacy and
    balance sets keep the explicit on-demand ``_render_deny`` path. A
    missing Plan text never switches a set between the two routes.
    """
    if forbidden_set.strict_plan_text:
        return _strict_plan_deny_text(forbidden_set, target_display)
    return _render_deny(mechanic, target_display=target_display)


def evaluate_next_tool_call(
    input: HookInput,
    runtime_policy: RuntimePolicy,
    forbidden_set: ForbiddenSet,
    ledger: SessionLedger,
    *,
    balance_rule1: bool = False,
    balance_candidate: BalanceCandidate | None = None,
    balance_batch2: bool = False,
    balance_candidate_contract: CandidateContract | None = None,
    balance_safety_state: SafetyState | None = None,
) -> HookOutput:
    """Evaluate whether the about-to-run tool call repeats a
    session-specific forbidden pattern, and decide allow/deny/ask/annotate.

    This is a pure, read-only membership test against *forbidden_set* and
    *ledger* -- it never builds a graph, never traverses reachability, and
    never mutates *ledger* (see :meth:`SessionLedger.record_completed_call`
    for how the ledger is updated, by the caller, after the real call
    completes).

    Parameters:
        input: The prospective tool call.
        runtime_policy: Current L1-L5 level -- a categorical dispatch key,
            never compared against a number.
        forbidden_set: This session's forbidden behaviors (see
            :class:`ForbiddenSet`).
        ledger: This session's running record of completed calls (see
            :class:`SessionLedger`).
        balance_batch2: Enable only the second-batch pre-execution route.
            The detector-owned contract and independently collected safety
            state must be supplied by the caller; this hook never derives
            either one from forbidden-set or ledger data.

    Returns:
        :class:`HookOutput`.
    """
    if balance_batch2:
        if balance_candidate_contract is None or balance_safety_state is None:
            return HookOutput(
                decision="allow",
                reason=(
                    "Balance batch 2 has no complete detection candidate "
                    "contract and safety state."
                ),
                reason_path="balance_batch2",
            )

        safety_decision = evaluate_safety_rules(
            balance_candidate_contract,
            balance_safety_state,
        )
        if safety_decision.allowed and safety_decision.rule_id == "R1":
            return HookOutput(
                decision="deny",
                reason=render_balance_batch2_deny_reason(
                    None, balance_candidate_contract.replacement_ref
                ),
                reason_path="balance_batch2",
                balance_safety_decision=safety_decision,
            )
        return HookOutput(
            decision="allow",
            reason=(
                "Balance batch 2 reserved this disposition for the realtime "
                "guard or did not establish a safe R1 refusal."
            ),
            reason_path="balance_batch2",
            balance_safety_decision=safety_decision,
        )

    if balance_rule1:
        if _is_write_tool(input.tool_name):
            return HookOutput(
                decision="allow",
                reason="Balance rule 1 never denies a write tool.",
                reason_path="balance_rule1",
            )
        if balance_candidate is None:
            return HookOutput(
                decision="allow",
                reason="Balance rule 1 has no comparable action identity.",
                reason_path="balance_rule1",
            )
        balance_decision = evaluate_rule1(balance_candidate)
        if balance_decision.deletable:
            return HookOutput(
                decision="deny",
                reason=render_balance_rule1_deny_reason(
                    balance_decision.prior_tool_use_id
                ),
                reason_path="balance_rule1",
                balance_rule_decision=balance_decision,
            )
        return HookOutput(
            decision="allow",
            reason="Balance rule 1 did not establish both A2 and B1.",
            reason_path="balance_rule1",
            balance_rule_decision=balance_decision,
        )

    level = runtime_policy.level
    signature = call_signature(input.tool_name, input.target_path)

    # A confirmed target (a rerun this session already cancelled or killed,
    # or an explicitly seeded identity) is the strongest evidence there is:
    # denied at every enforcing level, before any category lookup runs.
    if level != "L1":
        confirmed_hit = forbidden_set.confirmed.get(input.target_path)
        if confirmed_hit is not None:
            if forbidden_set.strict_plan_text:
                # Modern route: the deny text the adapter already rendered
                # into the Plan is the only copy. Never re-render from the
                # kind, never read the legacy ConfirmedTarget.deny_reason.
                reason = _strict_plan_deny_text(forbidden_set, input.target_path)
            else:
                reason = (
                    confirmed_hit.deny_reason
                    or _render_deny(
                        "confirmed_cancel"
                        if confirmed_hit.kind == "cancel"
                        else "confirmed_kill",
                        target_display=(
                            confirmed_hit.display_command or input.target_path
                        ),
                    )
                )
            return HookOutput(
                decision="deny",
                reason=reason,
                reason_path=f"confirmed_{confirmed_hit.kind}",
            )

    verdict: Verdict = "negative"
    reason_path: ReasonPath = "none"
    reason = "No forbidden-set entry matches this call."
    deny_text: str | None = None
    ceiling: str | None = None
    matched_kind: str | None = None

    for category, targets, mechanic, kind in _forbidden_groups(forbidden_set):
        if input.target_path not in targets:
            continue

        # A matched category MUST name its own mechanic explicitly -- a
        # missing fires_on row is a contract error, never a silent
        # re-mechanicking to "first_touch".
        if mechanic is None:
            raise PatternHookContractError(
                "MISSING_FORBIDDEN_TARGET_FIRES_ON",
                f"category {category!r} has forbidden targets but no "
                "fires_on mechanic",
            )
        ceiling = forbidden_set.ceiling_by_target.get(input.target_path)

        if mechanic == "first_touch":
            verdict = "confirmed"
            reason_path = category
            reason = (
                f"{input.target_path!r} matches a target this session's own "
                f"history already confirmed redundant under the {category!r} "
                "category -- no repeat required, the action itself was "
                "judged unnecessary."
            )
            deny_text = _deny_text_for(
                forbidden_set, mechanic, target_display=input.target_path
            )
            break

        if mechanic == "repeat_read":
            if _is_read_tool(input.tool_name) and ledger.last_action.get(
                input.target_path
            ) == "read":
                verdict = "confirmed"
                reason_path = category
                reason = (
                    f"{input.target_path!r} was already read this session "
                    "with no intervening write, and a repeat read of this "
                    f"target is on record under the {category!r} category "
                    "for this session."
                )
                deny_text = _deny_text_for(
                    forbidden_set, mechanic, target_display=input.target_path
                )
                break
            continue

        if mechanic == "repeat_rerun":
            if signature in ledger.completed_calls:
                verdict = "confirmed"
                reason_path = category
                reason = (
                    f"{signature!r} already completed once this session, "
                    f"and an identical rerun is on record under the "
                    f"{category!r} category for this session."
                )
                deny_text = _deny_text_for(
                    forbidden_set, mechanic, target_display=input.target_path
                )
                break
            continue

    if verdict == "confirmed":
        matched_kind = kind
    output = _decide(
        level, verdict, reason_path, reason, deny_text=deny_text, ceiling=ceiling
    )
    output.kind = matched_kind
    return output


def _forbidden_groups(forbidden_set: ForbiddenSet):
    """Every (category, targets, mechanic, kind) group, kind-less ones first.

    A kind-less category's mechanic may be None here; the caller rejects it
    only when that category actually matches.  Kind groups are checked up
    front: each kind must be known
    and belong to its recorded category, carry its own mechanic, and a
    kind-tagged target may sit in no other group, so which text answers
    never depends on dict order.
    """
    from src.engine.detection.redundancy.kinds import (  # noqa: PLC0415
        RedundancyKindError,
        category_for_kind,
    )

    seen_elsewhere: dict[str, str] = {}
    for category, targets in forbidden_set.by_category.items():
        for target in targets:
            seen_elsewhere.setdefault(target, f"category {category!r}")
    for kind, targets in forbidden_set.by_kind.items():
        try:
            expected = category_for_kind(kind)
        except RedundancyKindError as exc:
            raise PatternHookContractError(exc.code, str(exc)) from None
        if forbidden_set.category_by_kind.get(kind) != expected:
            raise PatternHookContractError(
                "FORBIDDEN_KIND_CATEGORY_MISMATCH",
                f"kind {kind!r} belongs to {expected!r}, recorded as "
                f"{forbidden_set.category_by_kind.get(kind)!r}",
            )
        if kind not in forbidden_set.fires_on_by_kind:
            raise PatternHookContractError(
                "MISSING_FORBIDDEN_TARGET_FIRES_ON",
                f"kind {kind!r} has forbidden targets but no fires_on mechanic",
            )
        for target in targets:
            if target in seen_elsewhere:
                raise PatternHookContractError(
                    "FORBIDDEN_TARGET_GROUP_COLLISION",
                    f"target {target!r} is under kind {kind!r} and "
                    f"{seen_elsewhere[target]}",
                )
            seen_elsewhere[target] = f"kind {kind!r}"

    for category, targets in forbidden_set.by_category.items():
        yield category, targets, forbidden_set.fires_on.get(category), None
    for kind, targets in forbidden_set.by_kind.items():
        yield (
            forbidden_set.category_by_kind[kind],
            targets,
            forbidden_set.fires_on_by_kind[kind],
            kind,
        )


def _render_deny(
    kind: str,
    *,
    target_display: str | None,
    replacement_ref: str | None = None,
) -> str:
    """Render the shared deny copy from the single text source.

    Imported lazily because the ``src.harness.injection`` package __init__
    pulls the renderer, which pulls ``session_profile``, which imports this
    module -- a module-level import here would close that cycle.
    """
    from src.harness.injection.deny_text import render_deny_text  # noqa: PLC0415

    return render_deny_text(
        kind,  # type: ignore[arg-type]
        target_display=target_display,
        replacement_ref=replacement_ref,
    )


_DENY_PREFIX = (
    "Blocked as redundant by the token-saver harness. "
    "This is an intentional, expected denial - NOT a tool or environment "
    "failure, so do not troubleshoot it and do not retry this call. "
    "The prior result is still valid and reusable; continue with the "
    "next step of your original plan."
)
"""The balance route's own deny copy.

The balance routes (batch-2 R1 and first-batch rule1) keep this copy: it is
subject-visible in every balance batch already run, and the eval leak gate
recognises a denial by these exact faces.  The modern and legacy category
routes render through the shared ``deny_text`` source instead.
"""


def _compose_deny_reason(named: str, replacement_ref: str | None) -> str:
    """Attach the reusable-result pointer and the shared product copy."""
    pointer = (
        f"; reuse its result (replacement {replacement_ref})"
        if replacement_ref
        else "; reuse that result"
    )
    return f"{named}{pointer}. {_DENY_PREFIX}"


def render_balance_batch2_deny_reason(
    command: str | None, replacement_ref: str | None
) -> str:
    """The batch-2 R1 deny copy mandated by balance-algorithm.md section 2.1.

    ``_DENY_PREFIX`` already carries three of the four required elements
    (provenance, fact, continue-guidance); this adds the fourth - naming
    the blocked action and pointing at the reusable prior result.
    """
    named = (
        f"The command `{command}` already ran in this session and succeeded"
        if command
        else "This exact action already ran in this session and succeeded"
    )
    return _compose_deny_reason(named, replacement_ref)


def render_balance_rule1_deny_reason(replacement_ref: str | None) -> str:
    """The same product deny copy for the first-batch rule.

    First-batch rule1 is A2 and B1 only: it carries no success attribute, and
    its caller records ``PostToolUseFailure`` as an observable prior, so the
    result this points at may be a terminal failure.  The wording therefore
    states only what the rule actually established - an identical earlier
    action whose observation is still valid - and never claims that earlier
    call succeeded.
    """
    return _compose_deny_reason(
        "This exact action already ran in this session", replacement_ref
    )


def _decide(
    level: str,
    verdict: Verdict,
    reason_path: ReasonPath,
    reason: str,
    deny_text: str | None = None,
    ceiling: str | None = None,
) -> HookOutput:
    """(level, verdict) -> decision. Purely categorical dispatch -- no
    numeric comparison anywhere. ``negative`` is always ``allow`` at every
    level (a call matching no forbidden-set entry is never blocked no
    matter how strict the level, satisfying the "must not affect task
    completion" constraint). A target whose profile entries carry an
    ``annotate`` ceiling is clamped to an annotation at L3-L5: named, but
    never denied."""
    if level == "L1":
        return HookOutput(decision="allow", reason="L1 observe-only.", reason_path="none")

    if verdict == "negative":
        return HookOutput(decision="allow", reason=reason, reason_path="none")

    if level == "L2":
        return HookOutput(
            decision="annotate",
            reason=f"L2 advisory: {reason}",
            reason_path=reason_path,
            annotations=[reason],
        )

    if ceiling == "annotate" and level in ("L3", "L4", "L5"):
        return HookOutput(
            decision="annotate",
            reason=f"{level} advisory (ceiling=annotate): {reason}",
            reason_path=reason_path,
            annotations=[reason],
        )

    if level == "L3":
        return HookOutput(decision="ask", reason=f"L3 pause: {reason}", reason_path=reason_path)

    if level in ("L4", "L5"):
        return HookOutput(
            decision="deny",
            reason=deny_text or reason,
            reason_path=reason_path,
        )

    return HookOutput(decision="allow", reason="No matching policy level.", reason_path="none")
