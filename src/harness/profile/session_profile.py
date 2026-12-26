"""Session redundancy profile builder (FUT-PROFILE).

Summarizes the concrete redundant behaviors THIS session's own history
already confirmed, so the future state can name them specifically instead
of warning about them in the abstract. Two layers, cleanly separated:

- Structural layer (zero LLM, zero threshold): reads ``redundancy_findings``
  and ``causal_chain_patterns`` for this session, and resolves each finding
  to the CONCRETE target it was about (a file path or a command string) by
  looking up the finding's node in the session's own causal graph. This
  produces one entry per (category, target, cost) triple, keyed by the
  session's own REAL category name -- never squashed into a small fixed set
  of generic mechanism buckets. Entries whose target never recorded a
  nonzero resource cost are dropped here (see ``ForbiddenTarget.cost``): a
  target with no demonstrated cost has nothing to save if constrained, so
  there is no reason to warn about it or forbid it later.
- Wording layer (LLM, one-shot, decision-free): turns the resolved
  (category, target) pairs into natural-language warning sentences that
  name the target directly -- e.g. "config.yaml was already read once
  this session; reuse that result instead of reading it again." The LLM
  never decides WHICH targets are flagged, and never invents a target that
  was not already resolved by the structural layer -- it only phrases the
  warning for each entry it is given, in the same order.

This module IS the customization surface the future state is built around:
"combine the user's L1-5 level with the session's profile to personalize
the prompt injection and harness tooling" (see
``docs/specs/07-future-constraints-L1-L5.md`` Section 0) means
exactly this -- whatever categories and targets this session's own DB
history actually contains, resolved and worded as-is. There is no second,
generic abstraction layer in between: two sessions with different
redundancy histories produce genuinely different profiles (different
categories present, not just different targets filling in the same fixed
set of buckets).

No numeric thresholds appear anywhere in this module. Selection is by
presence (a target was flagged at least once, and recorded nonzero cost),
never by a count or magnitude cutoff.
"""

from __future__ import annotations

import re

from collections.abc import Collection
from dataclasses import dataclass, field, replace

from sqlalchemy.orm import Session

from src.common.llm_client import chat_completion
from src.engine.detection.redundancy.storage import node_resource_cost
from src.engine.modeling.graph.storage import load_graph
from src.engine.platform.storage.models import CausalChainPattern, RedundancyFindingRecord
from src.harness.hooks.pattern_hook import FiresOn, operation_family
from src.harness.profile.roi_gate import ambient_line, gate_all

# Category -> which of the three FiresOn mechanics (see pattern_hook.py's
# module docstring) that category's own detector proves. This is the ONLY
# per-category classification anywhere in the future-state pipeline -- it
# answers a single, honest, non-numeric question per category ("does a
# single occurrence already count, or only a repeat -- and if a repeat, of
# what kind"), never a threshold. A brand-new category the judge starts
# emitting in the future needs exactly one new row here; nothing else in
# this module or in ``pattern_hook.py`` changes.
#
# These are the only categories ``structural_facts``/``judge`` currently
# emit (see judge.py's ``RedundancyVerdict.category`` docstring):
#   - "irrelevant_read" <- repetition_read detector (structural, zero-LLM):
#     a single read is not yet redundant -- only a SECOND read of the same
#     file, with no intervening write, is.
#   - "idle_loop"       <- verification_gap / blind_retry / idle_loop
#     detectors (all structural, zero-LLM): a single execution is not yet
#     redundant -- only an IDENTICAL rerun of the same call is.
#   - "goal_inflation"  <- IntentJudge (LLM, history-phase only): the
#     action itself, not its repetition, was judged unnecessary, so it is
#     forbidden from its very FIRST touch. goal_inflation is semantically
#     irreducible to a graph fact (see the locator branch's finding that
#     this category needs LLM, not thresholds) -- the future state
#     consumes that prior judgment via the knowledge base, it never
#     re-derives it.
_FIRES_ON_BY_CATEGORY: dict[str, FiresOn] = {
    "irrelevant_read": "repeat_read",
    "idle_loop": "repeat_rerun",
    "goal_inflation": "first_touch",
}

_FAILED_ARTIFACT_RETRY_RATIONALE_PREFIX = (
    "structural: blind_retry — same failed artifact result"
)


@dataclass(frozen=True)
class ForbiddenTarget:
    """One concrete, session-specific redundant behavior.

    Attributes:
        category: The originating ``redundancy_findings.category`` /
            ``causal_chain_patterns.pattern_class`` -- the session's own
            real category name, kept everywhere (matching, wording, audit)
            rather than translated into a generic label.
        target: The concrete file path or command string this finding was
            about, resolved from the session's own causal graph.
        fires_on: This category's :data:`~src.harness.hooks.pattern_hook.
            FiresOn` mechanic (see :data:`_FIRES_ON_BY_CATEGORY`).
        cost: The nonzero resource cost (tokens, or another dimension)
            recorded for this target historically. Always > 0 -- targets
            with no recorded cost are dropped before this dataclass is
            constructed (see ``_structural_layer``).
        proven_failed_artifact_retry: Whether the structural locator proved
            this writer retried the same artifact and received the same
            failed result without consuming new failure information. This is
            required before a write operation may use F2 delivery.
        node_kind: The originating node's :data:`~src.engine.modeling.graph.
            nodes.NodeKind`. Only ``"llm_decision"`` (a model request, i.e.
            the step thinking happens in) is treated specially: it is worded
            but never enforced (see :meth:`SessionRedundancyProfile.
            to_forbidden_set`).
    """

    category: str
    target: str
    fires_on: FiresOn
    cost: int
    operation: str | None = None
    provenance: str = "structural"
    display: str | None = None
    proven_failed_artifact_retry: bool = False
    verdict: str | None = None
    ceiling: str | None = None
    node_kind: str | None = None
    # The finding's versioned redundancy kind (identity only; wording and
    # matching stay per category), or None when unknown or ambiguous.
    kind: str | None = None


@dataclass
class SessionRedundancyProfile:
    """The concrete redundant behaviors this session's own history already
    confirmed, ready to be named in a warning and enforced by the hook.

    Attributes:
        session_id: The profiled session.
        forbidden_targets: One entry per concrete redundant behavior this
            session exhibited (see :class:`ForbiddenTarget`). Presence-
            based -- every target flagged at least once (and carrying a
            nonzero recorded cost) appears here; there is no count cutoff.
        warning_lines: Natural-language warning text, one line per entry
            in ``forbidden_targets`` (LLM-worded, or template-worded on
            fallback), each naming its concrete target. Advisory only --
            never consulted by the hook decision kernel.
    """

    session_id: str
    forbidden_targets: list[ForbiddenTarget] = field(default_factory=list)
    warning_lines: list[str] = field(default_factory=list)
    selected_finding_ids: list[str] = field(default_factory=list)
    unresolved_finding_ids: list[str] = field(default_factory=list)
    # Plan 11 review: display_targets maps finding_id → human-readable text
    # (action_command or file_path), separate from the hash-based match target.
    display_targets: dict[str, str] = field(default_factory=dict)
    gate_dropped: list[dict[str, str | None]] = field(default_factory=list)

    def to_forbidden_set(self):
        """Build a :class:`~src.harness.hooks.pattern_hook.ForbiddenSet`
        from this profile's resolved targets, keyed by real category.

        Model request entries are skipped: a model request is not a tool
        call, so no ``PreToolUse`` target path can ever equal its handle.
        Naming it in the wording is the point; putting it in the enforcement
        set would only add a target that can never fire. The actions that
        request led to are constrained on their own entries.
        """
        from src.harness.hooks.pattern_hook import ForbiddenSet  # noqa: PLC0415

        forbidden_set = ForbiddenSet()
        enforced = [
            entry for entry in self.forbidden_targets if entry.node_kind != "llm_decision"
        ]
        entries_per_target: dict[str, int] = {}
        for entry in enforced:
            entries_per_target[entry.target] = entries_per_target.get(entry.target, 0) + 1
        for entry in enforced:
            # A kind-tagged target that no other entry names goes to its kind
            # group; anything shared stays in the category groups exactly as
            # before, so the hook never sees one target in two groups.
            if entry.kind is not None and entries_per_target[entry.target] == 1:
                forbidden_set.by_kind.setdefault(entry.kind, set()).add(entry.target)
                forbidden_set.category_by_kind[entry.kind] = entry.category
                forbidden_set.fires_on_by_kind[entry.kind] = entry.fires_on
            else:
                forbidden_set.by_category.setdefault(entry.category, set()).add(
                    entry.target
                )
                forbidden_set.fires_on[entry.category] = entry.fires_on
            # The stricter ceiling wins when one target has several entries:
            # once a target may only be annotated, no other entry re-arms a
            # denial for it.
            if forbidden_set.ceiling_by_target.get(entry.target) == "annotate":
                continue
            forbidden_set.ceiling_by_target[entry.target] = entry.ceiling or "deny"
        return forbidden_set


# A model request node ("thinking") carries none of the tool-side target
# keys -- ``builder.py`` only writes action_identity/file_path/action_command
# onto tool nodes -- so without its own shape every such finding is dropped
# unresolved. The prefix is deliberately one no tool call's target path can
# take, because this string is a naming handle for the wording layer only,
# never a key the hook may fire on (see
# :meth:`SessionRedundancyProfile.to_forbidden_set`).
_MODEL_REQUEST_TARGET_PREFIX = "llm_request:"


def _model_request_ordinal(graph, node_id: str) -> int | None:
    """Return this model request's 1-based position among the session's own.

    A request id means nothing to the model reading the warning; its
    position in the session does. Returns ``None`` when the node is missing
    or is not a model request.
    """
    node = graph.nodes.get(node_id)
    if node is None or node.kind != "llm_decision":
        return None
    ordered = sorted(
        (candidate for candidate in graph.nodes.values() if candidate.kind == "llm_decision"),
        key=lambda candidate: (candidate.when_start, candidate.node_id),
    )
    for index, candidate in enumerate(ordered, start=1):
        if candidate.node_id == node_id:
            return index
    return None


def _resolve_target(graph, node_id: str) -> str | None:
    """Resolve a finding's ``node_id`` to the match target for constraint.

    Priority: v2 action_identity (SHA-256 hash) for Bash tools, then
    file_path for in-process tools, generic semantic_target, and finally
    action_command as fallback. A model request node has none of these and
    resolves to its own ``llm_request:`` handle instead.
    Returns ``None`` when the node is missing or carries no target key.
    """
    node = graph.nodes.get(node_id)
    if node is None:
        return None
    if node.kind == "llm_decision":
        handle = node.entity_keys.get("request_id") or node.entity_keys.get("span_id")
        return f"{_MODEL_REQUEST_TARGET_PREFIX}{handle}" if handle else None
    return (
        node.entity_keys.get("action_identity")
        or node.entity_keys.get("file_path")
        or node.entity_keys.get("semantic_target")
        or node.entity_keys.get("action_command")
    )


_SEMANTIC_DISPLAY_RE = re.compile(
    r"^(?:command|file|web|artifact):(?P<payload>.+)#[0-9a-f]{12}$"
)


def _humanize_semantic_display(value: str) -> str:
    """Reduce a hermes semantic target to its human-readable payload.

    Hermes diagnostics identify a target as ``{type}:{payload}#{digest12}``
    (see ``marklong_bridge``); rendered verbatim in a named advisory line
    the trailing ``#hash`` reads as gibberish. Strip the type prefix and the
    12-hex digest, keeping the payload. Any string not matching this exact
    shape (every external command, MCP tool name, plain file path) is returned
    byte-for-byte unchanged.
    """
    if not value:
        return value
    match = _SEMANTIC_DISPLAY_RE.match(value)
    if match is None:
        return value
    payload = match.group("payload").strip()
    return payload or value


def _resolve_display_target(graph, node_id: str) -> str:
    """Resolve a finding's ``node_id`` to a human-readable display string.

    Uses action_command, file_path, or a bounded semantic_target, never the
    v2 hash. A hermes ``{type}:{payload}#{digest}`` identity is reduced to its
    human payload (see :func:`_humanize_semantic_display`). A model request is
    named by its position in the session, not by its opaque request id.
    """
    node = graph.nodes.get(node_id)
    if node is None:
        return ""
    if node.kind == "llm_decision":
        ordinal = _model_request_ordinal(graph, node_id)
        return f"第 {ordinal} 次模型请求" if ordinal else "该次模型请求"
    raw = (
        node.entity_keys.get("action_command")
        or node.entity_keys.get("file_path")
        or node.entity_keys.get("semantic_target")
        or ""
    )
    return _humanize_semantic_display(raw)


def _node_operation(node) -> str | None:
    if node is None:
        return None
    return operation_family(node.entity_keys.get("tool_name", ""))


def _proves_failed_artifact_retry(finding: object) -> bool:
    """Return whether a persisted structural finding proves no-progress IO.

    ``idle_loop`` also represents benign ``verification_gap`` facts, so the
    category alone cannot authorize an artifact writer constraint.  Only the
    exact structural rationale emitted after same-target, same-error retry
    detection carries this narrower proof.  LLM findings never qualify.
    """
    if getattr(finding, "decided_by", "") != "structural":
        return False
    rationale = str(getattr(finding, "rationale", "") or "")
    return rationale.startswith(_FAILED_ARTIFACT_RETRY_RATIONALE_PREFIX)


def _instruction_text(db: Session, session_id: str) -> str:
    """Concatenate the session's user-prompt instruction nodes."""
    graph = load_graph(db, session_id)
    prompts = []
    for node in graph.nodes.values():
        if node.kind != "prompt":
            continue
        source = node.entity_keys.get("intent_source")
        if source not in (None, "user_prompt"):
            continue
        text = str(node.what or "").strip()
        if text:
            prompts.append(text)
    return "\n".join(prompts)


def _kind_of(category: str, kind: object) -> str | None:
    """*kind* when it is a known kind of *category*, otherwise None.

    A profile never fails on a stored kind: an absent, unknown or
    mismatched one simply leaves the entry kind-less.
    """
    from src.engine.detection.redundancy.kinds import (  # noqa: PLC0415
        RedundancyKindError,
        validate_kind,
    )

    if not isinstance(kind, str) or not kind:
        return None
    try:
        validate_kind(kind, category)
    except RedundancyKindError:
        return None
    return kind


def _structural_layer(
    db: Session,
    session_id: str,
    selected_finding_ids: Collection[str] | None = None,
) -> tuple[list[ForbiddenTarget], list[str]]:
    graph = load_graph(db, session_id)

    selected_ids = (
        list(dict.fromkeys(selected_finding_ids))
        if selected_finding_ids is not None
        else None
    )
    selected_set = set(selected_ids) if selected_ids is not None else None

    findings_query = db.query(RedundancyFindingRecord).filter(
        RedundancyFindingRecord.session_id == session_id
    )
    if selected_set is not None:
        findings_query = findings_query.filter(RedundancyFindingRecord.id.in_(selected_set))
    findings = findings_query.all()
    unresolved = set(selected_set or ())
    selected_finding_by_node: dict[str, list[str]] = {}
    for finding in findings:
        selected_finding_by_node.setdefault(finding.node_id, []).append(finding.id)

    def mark_resolved(node_id: str) -> None:
        for finding_id in selected_finding_by_node.get(node_id, []):
            unresolved.discard(finding_id)

    resolved: dict[tuple[str, str], ForbiddenTarget] = {}

    def keep(candidate: ForbiddenTarget) -> None:
        key = (candidate.category, candidate.target)
        existing = resolved.get(key)
        if existing is not None and existing.kind != candidate.kind:
            # Two kinds on one (category, target): no single kind is proven,
            # so the entry falls back to its kind-less category.
            candidate = replace(candidate, kind=None)
            existing = replace(existing, kind=None)
            resolved[key] = existing
        if existing is None or candidate.cost > existing.cost:
            if existing is not None:
                if existing.provenance == "llm":
                    candidate = replace(candidate, provenance="llm")
                if existing.proven_failed_artifact_retry:
                    candidate = replace(candidate, proven_failed_artifact_retry=True)
            resolved[key] = candidate
        else:
            if candidate.provenance == "llm" and existing.provenance != "llm":
                existing = replace(existing, provenance="llm")
            if candidate.proven_failed_artifact_retry:
                existing = replace(existing, proven_failed_artifact_retry=True)
            resolved[key] = existing

    for finding in findings:
        category = finding.category or ""
        fires_on = _FIRES_ON_BY_CATEGORY.get(category)
        if fires_on is None or fires_on == "first_touch":
            continue  # goal_inflation-class findings are resolved from KB rows below.
        target = _resolve_target(graph, finding.node_id)
        if target is None:
            continue
        node = graph.nodes.get(finding.node_id)
        cost = node_resource_cost(node.resource_usage) if node is not None else 0
        if cost <= 0:
            continue  # No demonstrated cost -- nothing to save, drop.
        mark_resolved(finding.node_id)
        keep(
            ForbiddenTarget(
                category=category,
                target=target,
                fires_on=fires_on,
                cost=cost,
                operation=_node_operation(node),
                provenance=(
                    "llm" if getattr(finding, "decided_by", "") == "llm" else "structural"
                ),
                display=_resolve_display_target(graph, finding.node_id),
                proven_failed_artifact_retry=_proves_failed_artifact_retry(finding),
                node_kind=node.kind if node is not None else None,
                kind=_kind_of(category, finding.kind),
            )
        )

    patterns = (
        db.query(CausalChainPattern).filter(CausalChainPattern.enabled.is_(True)).all()
    )
    for pattern in patterns:
        observed = pattern.observed_sessions or []
        if session_id not in observed:
            continue
        category = pattern.pattern_class or ""
        fires_on = _FIRES_ON_BY_CATEGORY.get(category)
        if fires_on is None:
            continue
        for entry in pattern.nodes_to_clear or []:
            node_id = entry.get("node_id") if isinstance(entry, dict) else None
            if not node_id:
                continue
            if selected_set is not None and node_id not in selected_finding_by_node:
                continue
            target = _resolve_target(graph, node_id)
            if target is None:
                continue
            node = graph.nodes.get(node_id)
            cost = node_resource_cost(node.resource_usage) if node is not None else 0
            if cost <= 0:
                continue
            mark_resolved(node_id)
            keep(
                ForbiddenTarget(
                    category=category,
                    target=target,
                    fires_on=fires_on,
                    cost=cost,
                    operation=_node_operation(node),
                    provenance="llm" if fires_on == "first_touch" else "structural",
                    display=_resolve_display_target(graph, node_id),
                    node_kind=node.kind if node is not None else None,
                    kind=_kind_of(category, entry.get("kind")),
                )
            )

    # Plan 11 review: build display_targets for human-readable rendering
    display_targets: dict[str, str] = {}
    for finding in findings:
        display = _resolve_display_target(graph, finding.node_id)
        if display:
            display_targets[finding.id] = display

    # Presence-ranked: most historically-costly targets first. This is a
    # display/warning-order convenience, not a selection cutoff -- every
    # resolved target above is already included regardless of rank.
    return (
        sorted(resolved.values(), key=lambda t: (-t.cost, t.category, t.target)),
        sorted(unresolved),
        display_targets,
    )


_CATEGORY_TEMPLATES = {
    "irrelevant_read": "{target} 本 session 已经读取过，且期间未发生写入；请直接复用已读取的结果，不要再次读取。",
    "idle_loop": "{target} 本 session 已经执行过一次；请确认是否已获得新信息，不要在没有新信息的情况下重复执行。",
    "goal_inflation": "{target} 是本 session 历史上被判定为超出交付所需的操作；除非确有必要，请不要执行。",
}

# A model request cannot be worded like a tool call. Telling the model "do
# not run it again" is meaningless -- that request already finished, and the
# next one is how it reads this very warning. What can still be changed is
# the direction it takes from here, so these lines speak to the direction,
# not to re-execution.
_MODEL_REQUEST_TEMPLATES = {
    "idle_loop": "{target} 与此前一轮完全重复、没有带来新信息；请不要再沿同一条思路推进，直接基于已有结论继续。",
    "goal_inflation": "{target} 展开的是用户没有要求的方向；请回到用户明确提出的任务上，由它引出的后续动作已被拦下。",
}
_MODEL_REQUEST_FALLBACK = "{target} 被判定为没有对交付产生贡献；请不要沿同一条思路继续。"


def _template_warning_lines(forbidden_targets: list[ForbiddenTarget]) -> list[str]:
    lines = []
    for entry in forbidden_targets:
        if entry.node_kind == "llm_decision":
            template = _MODEL_REQUEST_TEMPLATES.get(entry.category, _MODEL_REQUEST_FALLBACK)
        else:
            template = _CATEGORY_TEMPLATES.get(
                entry.category, "{target} 被记录为本 session 的冗余行为，请避免再次发生。"
            )
        lines.append(template.format(target=entry.display or entry.target))
    return lines


def _llm_warning_lines(forbidden_targets: list[ForbiddenTarget]) -> list[str]:
    """Word the resolved (category, target) pairs as natural-language
    warnings that name each target directly.

    The LLM is given the resolved targets as FACTS (already decided by the
    structural layer) and asked only to phrase one warning sentence per
    target, naming it explicitly -- it never adds, drops, reorders, or
    invents a target. On any failure (no API key, network error,
    unparseable response, or a returned line count that does not match the
    number of targets given) falls back to the fixed per-category
    template, which names the same targets.
    """
    if not forbidden_targets:
        return []

    facts = "\n".join(
        f"- category={entry.category}, display={(entry.display or entry.target)!r}, "
        f"kind={'model_request' if entry.node_kind == 'llm_decision' else 'tool_call'}, "
        f"session already did this {entry.cost} resource-units ago"
        for entry in forbidden_targets
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You word short, direct warnings for an AI coding agent about "
                "its own past redundant behavior in this session. You are "
                "given a fixed list of (category, concrete target) pairs. "
                "Write exactly one warning sentence per pair, in the same "
                "order given, in Chinese, and EACH sentence MUST name the "
                "given target explicitly (e.g. the file path or command). "
                "Do not add pairs, do not drop pairs, do not invent a "
                "different target than the one given. Return one line per "
                "pair, no numbering, no extra commentary. "
                "A pair with kind=model_request is a finished model request, "
                "not a tool call: never tell the agent to avoid re-running "
                "it -- tell it not to continue in that same direction."
            ),
        },
        {"role": "user", "content": facts},
    ]
    content = chat_completion(messages, temperature=0.0)
    if not content:
        return _template_warning_lines(forbidden_targets)

    lines = [line.strip("- ").strip() for line in content.strip().splitlines() if line.strip()]
    if len(lines) != len(forbidden_targets):
        return _template_warning_lines(forbidden_targets)

    # The wording layer must still name the target it was given -- if the
    # model drops the target string from its own sentence, that sentence
    # is unusable as a specific warning, so fall back for that line only
    # would silently mix styles; instead fall back for the whole batch to
    # keep the injected text internally consistent.
    for entry, line in zip(forbidden_targets, lines):
        if (entry.display or entry.target) not in line:
            return _template_warning_lines(forbidden_targets)

    return lines


def build_session_redundancy_profile(
    db: Session,
    session_id: str,
    *,
    selected_finding_ids: Collection[str] | None = None,
    word_warnings: bool = True,
    allow_named_advisory: bool = False,
) -> SessionRedundancyProfile:
    """Build the redundancy profile for *session_id*.

    Target resolution and cost-presence filtering are fully reproducible
    (pure DB + graph lookups, no thresholds). Wording is LLM-assisted but
    decision-free: it cannot change which targets are reported, only how
    each one is phrased -- and every phrasing must still name its target.
    """
    structural_result = (
        _structural_layer(db, session_id)
        if selected_finding_ids is None
        else _structural_layer(db, session_id, selected_finding_ids)
    )
    if isinstance(structural_result, tuple):
        if len(structural_result) == 3:
            forbidden_targets, unresolved_finding_ids, display_targets = structural_result
        else:
            forbidden_targets, unresolved_finding_ids = structural_result
            display_targets = {}
    else:
        # Preserve the narrow monkeypatch seam used by older callers/tests.
        forbidden_targets = structural_result
        unresolved_finding_ids = []
        display_targets = {}
    gated_targets: list[ForbiddenTarget] = []
    dropped: list[dict[str, str | None]] = []
    for entry, gate_verdict in gate_all(
        forbidden_targets,
        instruction_text=_instruction_text(db, session_id),
        allow_named_advisory=allow_named_advisory,
    ):
        gated_entry = replace(
            entry,
            verdict=gate_verdict.verdict,
            ceiling=gate_verdict.ceiling,
        )
        if gate_verdict.verdict == "drop":
            dropped.append(
                {
                    "category": entry.category,
                    "target": entry.target,
                    "display": entry.display,
                    "operation": entry.operation,
                    "provenance": entry.provenance,
                    "reason": gate_verdict.reason,
                }
            )
        else:
            gated_targets.append(gated_entry)

    if word_warnings:
        named_targets = [entry for entry in gated_targets if entry.verdict == "named"]
        warning_lines = _llm_warning_lines(named_targets)
        ambient_count = sum(entry.verdict == "ambient" for entry in gated_targets)
        if ambient_count:
            warning_lines.append(ambient_line(ambient_count))
    else:
        warning_lines = []

    return SessionRedundancyProfile(
        session_id=session_id,
        forbidden_targets=gated_targets,
        warning_lines=warning_lines,
        selected_finding_ids=list(dict.fromkeys(selected_finding_ids or ())),
        unresolved_finding_ids=unresolved_finding_ids,
        display_targets=display_targets,
        gate_dropped=dropped,
    )
