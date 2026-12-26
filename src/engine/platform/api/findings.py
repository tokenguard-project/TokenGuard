from fastapi import APIRouter, Query

from src.engine.mining.analyzer.findings_service import list_findings_page
from src.engine.platform.api.deps import DbSession
from src.engine.platform.schemas.common import PaginatedResponse
from src.engine.platform.schemas.finding import FindingSummaryPage

router = APIRouter()


@router.get(
    "/{session_id}/findings",
    response_model=FindingSummaryPage,
    response_model_by_alias=False,
)
async def list_findings(
    session_id: str,
    db: DbSession,
    severity: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    return list_findings_page(
        db=db,
        session_id=session_id,
        severity=severity,
        limit=limit,
        offset=offset,
    )


@router.get("/{session_id}/suggestions", response_model=PaginatedResponse)
async def list_suggestions(
    session_id: str,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    return PaginatedResponse(items=[], total=0)
