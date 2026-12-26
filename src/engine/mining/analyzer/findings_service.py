from __future__ import annotations

from sqlalchemy.orm import Session as DBSession

from src.engine.mining.analyzer.findings_repository import get_by_session as repo_get_by_session
from src.engine.mining.analyzer.findings_repository import save_findings
from src.engine.mining.analyzer.waste_detector import WasteAnalyzer
from src.engine.platform.schemas.finding import FindingSummaryPage

_analyzer = WasteAnalyzer()


def ensure_findings(db: DBSession, session_id: str) -> None:
    existing = repo_get_by_session(db, session_id)
    if existing:
        return

    findings = _analyzer.analyze_session(db, session_id)
    if findings:
        save_findings(db, session_id, findings)


def list_findings_page(
    db: DBSession,
    session_id: str,
    severity: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> FindingSummaryPage:
    ensure_findings(db, session_id)

    findings = repo_get_by_session(db, session_id)
    if severity:
        findings = [finding for finding in findings if finding.severity == severity]

    total = len(findings)
    page = findings[offset:offset + limit]
    return FindingSummaryPage(items=page, total=total)
