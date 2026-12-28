"""Persistence for redundancy findings and the chain-pattern knowledge base.

Two write paths:
- ``persist_findings``: upsert one row per (session_id, node_id) into
  ``redundancy_findings`` (evidence-level, session-scoped).
- ``upsert_chain_pattern``: abstract a redundant chain into a
  session-independent signature and upsert into ``CausalChainPattern`` (the
  future-kill knowledge base).

Verdicts are categorical throughout: a persisted finding always means the
node was confirmed redundant by one of the three decision tiers
(``decided_by`` records which one: ``"structural"``, ``"llm"``, or
``"agent"``). There is no numeric confidence anywhere in this module.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy.orm import Session

from src.engine.platform.storage.models import (
    CausalChainPattern,
    CausalChainPatternContributionRecord,
    RedundancyFindingContributionRecord,
    RedundancyFindingRecord,
)

if TYPE_CHECKING:
    from src.engine.detection.redundancy.chain import ChainSummary


@dataclass
class RedundancyFinding:
    """A single redundant-node finding, ready for persistence.

    Attributes:
        session_id: Owning session.
        node_id: The flagged node.
        span_id: OTel span id (from ``BehaviorNode.primary_span_id``), if any.
        pid: Process id, extracted from ``resource_usage`` if present.
        category: One of ``"goal_inflation"``, ``"idle_loop"``,
            ``"irrelevant_read"``.
        decided_by: Which tier decided this finding — ``"structural"``,
            ``"llm"``, or ``"agent"``.
        criteria: The candidate's rule/category + evidence.
        evidence: Additional judge-level evidence (rationale inputs, etc.).
        chain_signature: Session-independent signature of the chain this
            finding came from — links to ``CausalChainPattern``.
        wasted_tokens: Token cost attributable to this node, if resolvable
            from ``resource_usage``.
        rationale: Judge's human-readable explanation.
        kind: The verdict's versioned redundancy kind, or ``None`` when the
            verdict named none.
    """

    session_id: str
    node_id: str
    span_id: str | None
    pid: int | None
    category: str
    decided_by: str
    criteria: dict
    evidence: dict
    chain_signature: str
    wasted_tokens: int | None
    rationale: str
    kind: str | None = None


# ---------------------------------------------------------------------------
# resource_usage extraction helpers
# ---------------------------------------------------------------------------


def extract_pid(resource_usage: dict | None) -> int | None:
    """Best-effort ``pid`` extraction from a node's ``resource_usage``.

    The shape varies by node kind — LLM nodes carry token counts under
    ``resource_usage["token"]``, tool/exec nodes may carry an
    ``resource_usage["execution"]["pid"]`` (per span-resource binding) or a
    top-level ``pid``.  Returns ``None`` when absent rather than guessing.
    """
    if not resource_usage:
        return None
    if isinstance(resource_usage.get("pid"), int):
        return resource_usage["pid"]
    execution = resource_usage.get("execution")
    if isinstance(execution, dict) and isinstance(execution.get("pid"), int):
        return execution["pid"]
    return None


def extract_wasted_tokens(resource_usage: dict | None) -> int | None:
    """Best-effort total-token extraction from a node's ``resource_usage``.

    Reads ``resource_usage["token"]["input_tokens"/"output_tokens"]``
    (the shape produced by ``builder._extract_token_resource``) and sums
    them.  Returns ``None`` when no token data is present.
    """
    if not resource_usage:
        return None
    token = resource_usage.get("token")
    if not isinstance(token, dict):
        return None
    total = token.get("total_tokens")
    if isinstance(total, int):
        return total
    inp = token.get("input_tokens") or 0
    out = token.get("output_tokens") or 0
    if not inp and not out:
        return None
    return int(inp) + int(out)


def node_resource_cost(resource_usage: dict | None) -> int:
    """Generalized resource cost: the max across ANY available resource
    dimension found in *resource_usage* (tokens, duration_ms, memory, disk).

    Recall must not depend solely on token accounting — a ``tool_execution``
    with zero tokens but nonzero ``duration_ms`` still costs real wall-clock
    time and must be recallable. This is used both as the recall GATE
    (``> 0``) and the recall RANKING (desc) — never as a threshold on
    "how redundant" something is, only "did this cost anything at all".

    Recognized dimensions (best-effort, whichever are present):
    - ``token``: ``total_tokens`` or ``input_tokens + output_tokens``.
    - ``duration_ms`` / ``execution.duration_ms``: wall-clock cost.
    - ``memory_bytes`` / ``execution.memory_bytes``.
    - ``disk_bytes`` / ``execution.disk_bytes``.

    Returns ``0`` when no resource dimension is present (never ``None`` —
    callers gate on ``> 0`` directly).
    """
    if not resource_usage:
        return 0

    costs: list[int] = []

    tokens = extract_wasted_tokens(resource_usage)
    if tokens:
        costs.append(tokens)

    def _int_field(d: dict, key: str) -> int | None:
        val = d.get(key)
        if isinstance(val, (int, float)):
            return int(val)
        return None

    for dim in ("duration_ms", "memory_bytes", "disk_bytes"):
        val = _int_field(resource_usage, dim)
        if val:
            costs.append(val)

    execution = resource_usage.get("execution")
    if isinstance(execution, dict):
        for dim in ("duration_ms", "memory_bytes", "disk_bytes"):
            val = _int_field(execution, dim)
            if val:
                costs.append(val)

    if not costs:
        return 0
    return max(costs)


# ---------------------------------------------------------------------------
# Chain signature (session-independent)
# ---------------------------------------------------------------------------


def build_chain_signature(chain: "ChainSummary") -> str:
    """Abstract a chain into a stable, session-independent signature.

    Hash of the node-kind sequence (upstream -> target) plus salient entity
    features (file_path / tool name extracted from ``what``), with
    span/node/request ids excluded so the signature matches across
    sessions.
    """
    parts: list[str] = []
    target = chain.target
    target_tool_use_id = target.entity_keys.get("tool_use_id", "") if target else ""
    ordered_nodes = [
        node
        for node in chain.upstream
        if not (
            target_tool_use_id
            and node.kind in {"tool_decision", "tool_execution", "tool_result"}
            and node.entity_keys.get("tool_use_id") == target_tool_use_id
        )
    ]
    if target is not None:
        ordered_nodes.append(target)
    for node in ordered_nodes:
        kind = (
            "tool_action"
            if node.kind in {"tool_decision", "tool_execution", "tool_result"}
            else node.kind
        )
        salient = (
            node.entity_keys.get("action_identity")
            or node.entity_keys.get("action_command")
            or node.entity_keys.get("file_path")
            or node.entity_keys.get("path")
            or ""
        )
        tool_hint = node.what.split(":", 1)[0].strip() if ":" in node.what else node.what
        parts.append(f"{kind}:{tool_hint}:{salient}")

    raw = "|".join(parts) or chain.target_node_id
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


# ---------------------------------------------------------------------------
# Public API — findings
# ---------------------------------------------------------------------------


def persist_findings(db_session: Session, findings: list[RedundancyFinding]) -> None:
    """Upsert findings by (session_id, node_id)."""
    for finding in findings:
        existing = (
            db_session.query(RedundancyFindingRecord)
            .filter(
                RedundancyFindingRecord.session_id == finding.session_id,
                RedundancyFindingRecord.node_id == finding.node_id,
            )
            .first()
        )
        if existing is not None:
            existing.span_id = finding.span_id
            existing.pid = finding.pid
            existing.category = finding.category
            existing.decided_by = finding.decided_by
            existing.criteria = finding.criteria or None
            existing.evidence = finding.evidence or None
            existing.chain_signature = finding.chain_signature
            existing.wasted_tokens = finding.wasted_tokens
            existing.rationale = finding.rationale
            existing.kind = finding.kind
        else:
            db_session.add(
                RedundancyFindingRecord(
                    session_id=finding.session_id,
                    node_id=finding.node_id,
                    span_id=finding.span_id,
                    pid=finding.pid,
                    category=finding.category,
                    decided_by=finding.decided_by,
                    criteria=finding.criteria or None,
                    evidence=finding.evidence or None,
                    chain_signature=finding.chain_signature,
                    wasted_tokens=finding.wasted_tokens,
                    rationale=finding.rationale,
                    kind=finding.kind,
                )
            )

    db_session.flush()


def replace_session_findings(
    db_session: Session,
    session_id: str,
    findings: list[RedundancyFinding],
    *,
    preserve_node_ids: Collection[str] = (),
) -> list[RedundancyFindingRecord]:
    """Replace one session's current findings without touching other sessions.

    ``preserve_node_ids`` is used for partial analysis: explicitly undecidable
    nodes keep their last successful finding while stale findings outside that
    set are removed. The caller owns the transaction; this function only
    flushes the upserts and deletes.
    """
    persist_findings(db_session, findings)

    current_node_ids = {finding.node_id for finding in findings}
    preserved_node_ids = set(preserve_node_ids)
    existing_rows = (
        db_session.query(RedundancyFindingRecord)
        .filter(RedundancyFindingRecord.session_id == session_id)
        .all()
    )
    for row in existing_rows:
        if row.node_id not in current_node_ids and row.node_id not in preserved_node_ids:
            db_session.delete(row)

    db_session.flush()
    return (
        db_session.query(RedundancyFindingRecord)
        .filter(RedundancyFindingRecord.session_id == session_id)
        .all()
    )


def replace_source_finding_contributions(
    db_session: Session,
    session_id: str,
    source_candidate_node_id: str,
    verdict: str,
    target_findings: list[RedundancyFinding],
) -> None:
    """Atomically replace one candidate's contributions and projection."""
    if verdict == "CANNOT_DECIDE":
        return
    existing = (
        db_session.query(RedundancyFindingContributionRecord)
        .filter_by(
            session_id=session_id,
            source_candidate_node_id=source_candidate_node_id,
        )
        .all()
    )
    affected = {row.target_node_id for row in existing}
    existing_by_target = {row.target_node_id: row for row in existing}
    incoming_targets = (
        {finding.node_id for finding in target_findings}
        if verdict == "REDUNDANT"
        else set()
    )
    for target_node_id, row in existing_by_target.items():
        if target_node_id not in incoming_targets:
            db_session.delete(row)
    if verdict == "REDUNDANT":
        for finding in target_findings:
            affected.add(finding.node_id)
            contribution = existing_by_target.get(finding.node_id)
            if contribution is None:
                contribution = RedundancyFindingContributionRecord(
                    session_id=session_id,
                    source_candidate_node_id=source_candidate_node_id,
                    target_node_id=finding.node_id,
                )
                db_session.add(contribution)
            contribution.category = finding.category
            contribution.decided_by = finding.decided_by
            contribution.criteria_json = finding.criteria or None
            contribution.evidence_json = finding.evidence or None
            contribution.chain_signature = finding.chain_signature
            contribution.wasted_tokens = finding.wasted_tokens
            contribution.rationale = finding.rationale
            contribution.kind = finding.kind
    db_session.flush()
    current_findings = {finding.node_id: finding for finding in target_findings}
    for target_node_id in affected:
        supports = (
            db_session.query(RedundancyFindingContributionRecord)
            .filter_by(session_id=session_id, target_node_id=target_node_id)
            .all()
        )
        materialized = (
            db_session.query(RedundancyFindingRecord)
            .filter_by(session_id=session_id, node_id=target_node_id)
            .one_or_none()
        )
        if not supports:
            if materialized is not None:
                db_session.delete(materialized)
            continue
        support = supports[0]
        direct = current_findings.get(target_node_id)
        if materialized is None:
            materialized = RedundancyFindingRecord(
                session_id=session_id,
                node_id=target_node_id,
                span_id=direct.span_id if direct else None,
                pid=direct.pid if direct else None,
                category=support.category or "goal_inflation",
            )
            db_session.add(materialized)
        materialized.category = support.category or "goal_inflation"
        materialized.decided_by = support.decided_by
        materialized.criteria = support.criteria_json
        materialized.evidence = support.evidence_json
        materialized.chain_signature = support.chain_signature
        materialized.wasted_tokens = support.wasted_tokens
        materialized.rationale = support.rationale
        materialized.kind = support.kind
        if direct is not None:
            materialized.span_id = direct.span_id
            materialized.pid = direct.pid
    db_session.flush()


def sync_chain_pattern_contributions(
    db_session: Session,
    *,
    source_kind: str,
    session_id: str,
    source_key: str,
    grouped_findings: dict[str, list[RedundancyFinding]],
) -> None:
    """Replace one source's KB contributions and rebuild affected patterns."""
    existing = (
        db_session.query(CausalChainPatternContributionRecord)
        .filter_by(
            session_id=session_id,
            source_kind=source_kind,
            source_key=source_key,
        )
        .all()
    )
    affected = {row.chain_signature for row in existing} | set(grouped_findings)
    by_signature = {row.chain_signature: row for row in existing}
    for signature, row in by_signature.items():
        if signature not in grouped_findings:
            db_session.delete(row)
    for signature, findings in grouped_findings.items():
        row = by_signature.get(signature)
        if row is None:
            row = CausalChainPatternContributionRecord(
                chain_signature=signature,
                session_id=session_id,
                source_kind=source_kind,
                source_key=source_key,
            )
            db_session.add(row)
        row.payload_json = {
            "category": findings[0].category,
            "kind": _agreed_kind(finding.kind for finding in findings),
            "nodes_to_clear": [
                {
                    "node_id": finding.node_id,
                    "category": finding.category,
                    "kind": finding.kind,
                }
                for finding in findings
            ],
            "chain_summary": signature,
        }
    db_session.flush()
    for signature in affected:
        contributions = (
            db_session.query(CausalChainPatternContributionRecord)
            .filter_by(chain_signature=signature)
            .all()
        )
        pattern = (
            db_session.query(CausalChainPattern)
            .filter_by(chain_signature=signature)
            .one_or_none()
        )
        if not contributions:
            if pattern is not None:
                pattern.enabled = False
                pattern.observed_sessions = []
                pattern.occurrence_count = 0
            continue
        sessions = sorted({row.session_id for row in contributions})
        contributions.sort(
            key=lambda row: (row.session_id, row.source_kind, row.source_key)
        )
        payload = contributions[-1].payload_json or {}
        # The kind is part of the de-duplication key: one signature may
        # cover several kinds, and each entry keeps its own.
        nodes_to_clear = {
            (item.get("node_id"), item.get("category"), item.get("kind") or ""): item
            for contribution in contributions
            for item in (contribution.payload_json or {}).get("nodes_to_clear", [])
            if item.get("node_id")
        }
        if pattern is None:
            pattern = CausalChainPattern(
                chain_signature=signature,
                pattern_class=payload.get("category", "goal_inflation"),
                verdict="confirmed_redundant",
                first_seen_session_id=sessions[0],
            )
            db_session.add(pattern)
        pattern.pattern_class = payload.get("category", pattern.pattern_class)
        pattern.nodes_to_clear = [
            nodes_to_clear[key] for key in sorted(nodes_to_clear)
        ] or None
        # A pattern-level kind only when every contributed entry agrees; a
        # mixed or partly unknown signature stays NULL, never the last or the
        # costliest contributor's kind.
        pattern.kind = _agreed_kind(item.get("kind") for item in nodes_to_clear.values())
        pattern.chain_summary = payload.get("chain_summary", signature)
        pattern.observed_sessions = sessions
        pattern.occurrence_count = len(sessions)
        pattern.last_seen_session_id = sessions[-1]
        pattern.enabled = True
    db_session.flush()


# ---------------------------------------------------------------------------
# Public API — chain pattern knowledge base
# ---------------------------------------------------------------------------


def _agreed_kind(values) -> str | None:
    """The single kind every value names, or ``None`` if any differs or is missing."""
    seen = set(values)
    if len(seen) == 1:
        (only,) = seen
        return only if isinstance(only, str) and only else None
    return None


def upsert_chain_pattern(
    db_session: Session,
    *,
    chain_signature: str,
    category: str,
    verdict: str,
    nodes_to_clear: list[dict],
    root_prompt_summary: str,
    chain_summary: str,
    session_id: str,
    kind: str | None = None,
) -> None:
    """Upsert a redundant chain pattern into the knowledge base.

    Categorical: any persisted finding means the chain is a confirmed
    redundant pattern (``verdict`` is a categorical string, e.g.
    ``"confirmed_redundant"`` — there is no numeric confidence gate here).

    On first sight, inserts a new ``CausalChainPattern`` row with
    ``occurrence_count=1``. On later sightings, increments the occurrence
    count only when *session_id* has not been observed for this signature.
    """
    existing = (
        db_session.query(CausalChainPattern)
        .filter(CausalChainPattern.chain_signature == chain_signature)
        .first()
    )

    if existing is not None:
        existing.last_seen_session_id = session_id
        observed = list(existing.observed_sessions or [])
        if session_id not in observed:
            existing.occurrence_count = (existing.occurrence_count or 0) + 1
            observed.append(session_id)
        existing.observed_sessions = observed
        existing.verdict = verdict
        existing.nodes_to_clear = nodes_to_clear or None
        # Earlier sightings are not replayed here, so a kind survives only
        # while every sighting names the same one.
        existing.kind = kind if existing.kind == kind else None
    else:
        db_session.add(
            CausalChainPattern(
                chain_signature=chain_signature,
                pattern_class=category,
                verdict=verdict,
                nodes_to_clear=nodes_to_clear or None,
                root_prompt_summary=root_prompt_summary,
                chain_summary=chain_summary,
                occurrence_count=1,
                first_seen_session_id=session_id,
                last_seen_session_id=session_id,
                observed_sessions=[session_id],
                kind=kind,
            )
        )

    db_session.flush()
