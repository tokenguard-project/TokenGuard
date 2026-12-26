"""Repository for findings table — DB read/write operations.

Idempotent: save_findings() DELETEs existing findings by session_id before INSERT.
"""

from __future__ import annotations

from sqlalchemy.orm import Session as DBSession

from src.engine.platform.schemas.finding import FindingSummary
from src.engine.platform.schemas.findings import WasteFindingCreate
from src.engine.platform.storage.models import Finding as FindingModel


def save_findings(
    db: DBSession,
    session_id: str,
    findings: list[WasteFindingCreate],
) -> list[FindingSummary]:
    """Save findings for a session. Idempotent: deletes existing first."""
    # Delete existing findings for this session (idempotent)
    db.query(FindingModel).filter(FindingModel.session_id == session_id).delete()
    db.flush()

    saved: list[FindingSummary] = []
    for f in findings:
        orm = FindingModel(
            session_id=f.session_id,
            segment_id=f.segment_id,
            action_id=f.evidence_event_ids[0] if len(f.evidence_event_ids) == 1 else None,
            finding_type=f.finding_type,
            severity=f.severity,
            title=_make_title(f.finding_type, f.evidence_event_ids),
            description=f.description,
            estimated_waste_tokens=f.wasted_tokens_estimate,
            evidence_json={
                "event_ids": f.evidence_event_ids,
                "sequence_label": f.sequence_label,
            },
            evidence_event_ids=f.evidence_event_ids,
            sequence_label=f.sequence_label,
            confidence=0.8,
            risk_level=_severity_to_risk(f.severity),
            rule_version="1.0",
        )
        db.add(orm)
        db.flush()
        saved.append(_orm_to_finding_summary(orm))

    db.commit()
    return saved


def get_by_session(db: DBSession, session_id: str) -> list[FindingSummary]:
    """Get all findings for a session, most recent first."""
    rows = (
        db.query(FindingModel)
        .filter(FindingModel.session_id == session_id)
        .order_by(FindingModel.created_at.desc())
        .all()
    )
    return [_orm_to_finding_summary(r) for r in rows]


def count_by_session(db: DBSession, session_id: str) -> int:
    """Count findings for a session."""
    return (
        db.query(FindingModel)
        .filter(FindingModel.session_id == session_id)
        .count()
    )


# ── Helpers ───────────────────────────────────────────────────────────────────


def _make_title(finding_type: str, evidence_ids: list[str]) -> str:
    """Generate a short title from finding type and evidence count."""
    labels: dict[str, str] = {
        "repetition_read": "Repeated file read",
        "shell_loop": "Shell error loop",
        "blind_retry": "Blind retry without diagnosis",
        "verification_gap": "Verification gap (write without read)",
        "deadend_call": "Dead-end tool call",
    }
    base = labels.get(finding_type, finding_type)
    return f"{base} ({len(evidence_ids)} event(s))"


def _severity_to_risk(severity: str) -> str:
    return {"high": "high", "medium": "medium", "low": "low"}.get(severity, "low")


def _orm_to_finding_summary(orm: FindingModel) -> FindingSummary:
    return FindingSummary(
        id=orm.id,
        session_id=orm.session_id,
        segment_id=orm.segment_id,
        action_id=orm.action_id,
        finding_type=orm.finding_type,
        severity=orm.severity,
        confidence=orm.confidence or 0.0,
        title=orm.title,
        description=orm.description or "",
        wasted_tokens_estimate=orm.estimated_waste_tokens,
        evidence=orm.evidence_json,
        evidence_event_ids=orm.evidence_event_ids or [],
        sequence_label=orm.sequence_label or "",
        risk_level=orm.risk_level or "low",
        rule_version=orm.rule_version,
        created_at=orm.created_at,
    )
