"""Findings persistence for history-state causal chain analysis.

Saves high-resource findings with split evidence (redundant vs. necessary),
ensuring that non-redundant findings do NOT produce KB patterns.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.orm import Session as DBSession

from src.engine.mining.causal.history_analyzer import (
    AnalysisResult,
    HighResourceCandidate,
    RedundancyJudgement,
)
from src.engine.mining.causal.signature import build_chain_signature
from src.engine.platform.storage.models import Finding as FindingModel


@dataclass
class HistoryFinding:
    """A finding produced by history-state analysis.

    Attributes:
        session_id: Session identifier.
        symptom_node_id: The high-pressure node.
        title: Human-readable title.
        description: Detailed description.
        severity: ``"high"``, ``"medium"``, or ``"low"``.
        pressure: Total pressure ratio.
        dominant_dim: Dominant resource dimension.
        chain_signature: The causal chain signature.
        redundancy_verdict: Verdict from the judge.
        redundancy_confidence: Confidence from the judge.
        estimated_waste_tokens: Estimated wasted tokens.
        is_redundant: Whether the chain was judged redundant.
    """

    session_id: str
    symptom_node_id: str
    title: str
    description: str
    severity: str = "medium"
    pressure: float = 0.0
    dominant_dim: str = "unknown"
    chain_signature: str = ""
    redundancy_verdict: str = "not_redundant"
    redundancy_confidence: float = 0.0
    estimated_waste_tokens: int = 0
    is_redundant: bool = False


def build_history_findings(
    result: AnalysisResult,
    session_id: str,
) -> list[HistoryFinding]:
    """Build :class:`HistoryFinding` objects from an :class:`AnalysisResult`.

    All high-resource candidates produce a finding.  The finding's
    ``is_redundant`` flag and ``redundancy_verdict`` carry the split
    evidence — KB patterns are only created for redundant chains (handled
    by :func:`analyze_causal_graph`).
    """
    findings: list[HistoryFinding] = []

    for candidate in result.candidates:
        node_id = candidate.node.node_id
        judgement = result.judgements.get(node_id)
        subchain = result.subchains.get(node_id)

        is_redundant = (
            judgement.verdict in ("confirmed_redundant", "likely_redundant")
            if judgement
            else False
        )

        chain_sig = ""
        if subchain:
            chain_sig = build_chain_signature(subchain.upstream_chain)

        severity = "high" if is_redundant else "medium"

        token_usage = (candidate.node.resource_usage or {}).get("token", 0) or 0
        estimated_waste = int(token_usage) if is_redundant else 0

        findings.append(
            HistoryFinding(
                session_id=session_id,
                symptom_node_id=node_id,
                title=_make_finding_title(candidate, is_redundant),
                description=_make_finding_description(
                    candidate, judgement, chain_sig, is_redundant
                ),
                severity=severity,
                pressure=candidate.total_pressure,
                dominant_dim=candidate.dominant_dim,
                chain_signature=chain_sig,
                redundancy_verdict=judgement.verdict if judgement else "not_redundant",
                redundancy_confidence=judgement.confidence if judgement else 0.0,
                estimated_waste_tokens=estimated_waste,
                is_redundant=is_redundant,
            )
        )

    return findings


def save_history_findings(
    db: DBSession,
    findings: list[HistoryFinding],
) -> list[str]:
    """Persist :class:`HistoryFinding` objects to the ``findings`` table.

    Returns:
        List of persisted finding ids.
    """
    ids: list[str] = []
    for f in findings:
        orm = FindingModel(
            session_id=f.session_id,
            segment_id=None,
            action_id=f.symptom_node_id,
            finding_type=(
                "causal_redundant" if f.is_redundant else "causal_high_resource"
            ),
            severity=f.severity,
            confidence=(
                f.redundancy_confidence if f.is_redundant else 0.5
            ),
            title=f.title,
            description=f.description,
            estimated_waste_tokens=f.estimated_waste_tokens,
            evidence_json={
                "pressure": f.pressure,
                "dominant_dim": f.dominant_dim,
                "chain_signature": f.chain_signature,
                "redundancy_verdict": f.redundancy_verdict,
                "is_redundant": f.is_redundant,
                "symptom_node_id": f.symptom_node_id,
            },
            evidence_event_ids=[f.symptom_node_id],
        )
        db.add(orm)
        db.flush()
        ids.append(orm.id)
    db.commit()
    return ids


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _make_finding_title(
    candidate: HighResourceCandidate,
    is_redundant: bool,
) -> str:
    label = candidate.node.what or candidate.node.kind
    prefix = "冗余行为" if is_redundant else "高资源消耗"
    return f"{prefix}: {label[:60]}"


def _make_finding_description(
    candidate: HighResourceCandidate,
    judgement: RedundancyJudgement | None,
    chain_signature: str,
    is_redundant: bool,
) -> str:
    parts = [
        f"资源压力: {candidate.total_pressure:.1f}x (主导维度: {candidate.dominant_dim})",
    ]
    if chain_signature:
        parts.append(f"因果链: {chain_signature[:150]}")
    if judgement:
        parts.append(f"判定: {judgement.verdict} (置信度: {judgement.confidence:.2f})")
        if judgement.reason:
            parts.append(f"原因: {judgement.reason[:150]}")
    if is_redundant:
        parts.append("已写入因果链知识库")
    else:
        parts.append("未写入知识库（必要高资源）")
    return " | ".join(parts)
