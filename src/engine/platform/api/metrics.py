from fastapi import APIRouter

from src.engine.modeling.metrics.service import (
    get_live_metrics,
    get_live_snapshot,
    get_pressure_summary,
)
from src.engine.platform.api.deps import DbSession
from src.engine.platform.schemas.metrics import (
    LiveMetricsSummary,
    LiveSnapshot,
    PressureSummary,
)

router = APIRouter()


@router.get("/live", response_model=LiveMetricsSummary)
def live_metrics(db: DbSession):
    return get_live_metrics(db)


@router.get("/pressure", response_model=PressureSummary)
def pressure_metrics(db: DbSession, include_redundant: bool = False):
    return get_pressure_summary(db, include_redundant=include_redundant)


@router.get("/live-snapshot", response_model=LiveSnapshot)
def live_snapshot(db: DbSession):
    return get_live_snapshot(db)
