"""E-r2 premise rework: structural candidates for the semantic judge.

Ported from the research prefix rule (``targeted_patterns._match_e_r2``)
onto product graphs; the product never imports the research tree.  A call
is a candidate first trip when its result failed with one of two recorded
error contracts -- the shell's missing-binary line or a modality rejection
-- that names a premise, no earlier command in the session already
referenced that premise (a recorded check), the command is not a static
shell loop, and a later Bash in the same task, observed after the failure,
no longer references the premise (the premise-changed redo).

The rule only proposes.  Whether the premise was knowable before the call,
whether the first trip was diagnostic and whether the redo covers the same
target are the three semantic gates the judge answers; this module never
turns a candidate into a verdict and never widens the error contracts.

A call's lifecycle is collected by ``(session, tool_use_id)``: the decision
gives its parameters and start order, the execution is the costed work node
the finding targets, and the result gives the failure evidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.engine.detection.redundancy import kinds

if TYPE_CHECKING:
    from src.engine.modeling.graph.edges import CausalGraph
    from src.engine.modeling.graph.nodes import BehaviorNode

CATEGORY = "goal_inflation"
SEMANTIC_GATES = (
    "premise_knowable_before_call",
    "first_trip_not_diagnostic",
    "redo_same_target",
)

# Shell error contract for a missing binary; the identity is the binary name
# the shell itself names.  Per-target messages ("No such file") do not match.
NOT_FOUND_RE = re.compile(r"([A-Za-z0-9_.-]+): (?:command )?not found")
# Modality error contract: a tool rejection naming an unsupported modality.
MODALITY_RE = re.compile(
    r"\b(?:model|assistant)\b[^\n]{0,40}?does not support (images?|audio|video|files?)",
    re.IGNORECASE,
)
LOOP_RE = re.compile(r"\bfor\b\s+\S+\s+in\b.*;\s*do\b|\bfor\b\s+\S+\s+in\b.+\bdo\b")

_CALL_KINDS = ("tool_decision", "tool_execution", "tool_result")


@dataclass(frozen=True)
class EvidenceRef:
    """One graph node the judge may cite, with its raw source references."""

    node_id: str
    kind: str
    source_refs: tuple[str, ...]


@dataclass(frozen=True)
class PremiseReworkCandidate:
    """A structural E-r2 candidate, keyed by its first trip's work node."""

    first_node_id: str
    first_call_id: str
    first_action_identity: str | None
    first_command: str
    failure_node_id: str
    result_hash: str | None
    result_excerpt: str
    premise: dict
    redo_node_id: str
    redo_command: str
    first_started_at: float
    failure_observed_at: float
    evidence_available_at: float
    prefix_evidence: tuple[EvidenceRef, ...]
    kind: str = kinds.E_R2
    category: str = CATEGORY
    semantic_gates: tuple[str, ...] = SEMANTIC_GATES


@dataclass(frozen=True)
class PremiseReworkScan:
    """Candidates by first node id, plus undecidable calls and exclusion notes."""

    candidates: dict[str, PremiseReworkCandidate]
    unknown: tuple[tuple[str, str], ...]
    notes: tuple[str, ...]


@dataclass
class _Call:
    call_id: str
    decision: "BehaviorNode | None" = None
    execution: "BehaviorNode | None" = None
    result: "BehaviorNode | None" = None
    ambiguous: bool = False

    def key(self, name: str) -> str | None:
        for node in (self.decision, self.execution, self.result):
            value = (node.entity_keys or {}).get(name) if node is not None else None
            if value:
                return str(value)
        return None

    @property
    def started_at(self) -> float | None:
        for node in (self.decision, self.execution):
            if node is not None:
                return node.when_start
        return None

    @property
    def work_node(self) -> "BehaviorNode | None":
        return self.execution if self.execution is not None else self.decision


def _references(command: str, identity: str) -> bool:
    pattern = rf"(?<![A-Za-z0-9_.-]){re.escape(identity)}(?![A-Za-z0-9_.-])"
    return re.search(pattern, command) is not None


def _premise(excerpt: str) -> dict | None:
    lines = excerpt.splitlines()
    for line in lines:
        match = NOT_FOUND_RE.search(line)
        if match:
            return {"kind": "missing_binary", "identity": match.group(1)}
    for line in lines:
        match = MODALITY_RE.search(line)
        if match:
            return {"kind": "modality_unsupported", "identity": match.group(1)}
    return None


def _visible(node: "BehaviorNode", observed_until: float | None) -> bool:
    return observed_until is None or node.when_start <= observed_until


def _collect_calls(graph: "CausalGraph", observed_until: float | None) -> list[_Call]:
    calls: dict[tuple[str, str], _Call] = {}
    for node in graph.nodes.values():
        if node.kind not in _CALL_KINDS or not _visible(node, observed_until):
            continue
        call_id = (node.entity_keys or {}).get("tool_use_id")
        if not call_id:
            continue
        call = calls.setdefault((node.session_id, call_id), _Call(call_id=str(call_id)))
        slot = node.kind.removeprefix("tool_")
        if getattr(call, slot) is not None:
            call.ambiguous = True  # two traces reused one id: never guess
        setattr(call, slot, node)
    ordered = [call for call in calls.values() if call.started_at is not None]
    return sorted(ordered, key=lambda call: (call.started_at, call.call_id))


def _user_prompt_times(graph: "CausalGraph", observed_until: float | None) -> list[float]:
    return sorted(
        node.when_start
        for node in graph.nodes.values()
        if node.kind == "prompt"
        and (node.entity_keys or {}).get("intent_source") == "user_prompt"
        and _visible(node, observed_until)
    )


def _prefix_evidence(
    graph: "CausalGraph", first: _Call, cutoff: float, observed_until: float | None
) -> tuple[EvidenceRef, ...]:
    own = {id(node) for node in (first.decision, first.execution, first.result)}
    nodes = sorted(
        (
            node
            for node in graph.nodes.values()
            if node.when_start < cutoff and id(node) not in own
            and _visible(node, observed_until)
        ),
        key=lambda node: (node.when_start, node.node_id),
    )
    return tuple(
        EvidenceRef(
            node_id=node.node_id,
            kind=node.kind,
            source_refs=tuple(f"{ref.ref_type}:{ref.ref_id}" for ref in node.source_refs),
        )
        for node in nodes
    )


def scan_premise_rework(
    graph: "CausalGraph", *, observed_until: float | None = None
) -> PremiseReworkScan:
    """Scan *graph* (only nodes starting at or before *observed_until*)."""
    calls = _collect_calls(graph, observed_until)
    prompts = _user_prompt_times(graph, observed_until)
    candidates: dict[str, PremiseReworkCandidate] = {}
    unknown: list[tuple[str, str]] = []
    notes: list[str] = []

    for index, call in enumerate(calls):
        result = call.result
        if result is None or result.status != "failed":
            continue
        anchor = call.work_node.node_id
        if call.ambiguous:
            unknown.append((anchor, "call id is shared by several recorded calls"))
            continue
        excerpt = (result.entity_keys or {}).get("result_excerpt")
        if excerpt is None:
            unknown.append((anchor, "failure output is not recorded; premise undecidable"))
            continue
        premise = _premise(excerpt)
        if premise is None:
            continue  # per-target error or unregistered contract
        command = call.key("action_command") or ""
        if call.key("tool_name") != "Bash" or not command:
            unknown.append((anchor, "premise located, but the failed call is not a Bash "
                                    "command; a premise-changed redo is undecidable"))
            continue
        if LOOP_RE.search(command):
            notes.append(f"static shell loop in {anchor}: discovery lead only")
            continue
        identity = premise["identity"]
        prior = [
            other.work_node.node_id
            for other in calls[:index]
            if _references(other.key("action_command") or "", identity)
        ]
        if prior:
            notes.append(f"{anchor}: premise {identity} had recorded verification before "
                         f"the call ({', '.join(prior)})")
            continue
        if call.execution is None:
            unknown.append((anchor, "no execution node: not in product recall"))
            continue

        next_prompt = next((t for t in prompts if t > call.started_at), None)
        later = [
            other for other in calls[index + 1:]
            if other.started_at >= result.when_start
            and (next_prompt is None or other.started_at < next_prompt)
            and other.key("tool_name") == "Bash"
            and other.key("action_command")
        ]
        redo = next(
            (other for other in later if not _references(other.key("action_command"), identity)),
            None,
        )
        if redo is None:
            unknown.append((anchor, "no later command in the same task drops the premise"))
            continue

        candidates[call.execution.node_id] = PremiseReworkCandidate(
            first_node_id=call.execution.node_id,
            first_call_id=call.call_id,
            first_action_identity=call.key("action_identity"),
            first_command=command,
            failure_node_id=result.node_id,
            result_hash=(result.entity_keys or {}).get("result_hash"),
            result_excerpt=excerpt,
            premise=premise,
            redo_node_id=redo.work_node.node_id,
            redo_command=redo.key("action_command"),
            first_started_at=call.started_at,
            failure_observed_at=result.when_start,
            evidence_available_at=redo.started_at,
            prefix_evidence=_prefix_evidence(graph, call, call.started_at, observed_until),
        )
    return PremiseReworkScan(
        candidates=candidates, unknown=tuple(unknown), notes=tuple(notes)
    )
