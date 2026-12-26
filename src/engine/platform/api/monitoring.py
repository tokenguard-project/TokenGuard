from fastapi import APIRouter, Request

from src.engine.platform.api.deps import DbSession
from src.engine.platform.schemas.monitoring import (
    MonitoringRefreshResponse,
    MonitoringStatusResponse,
)

router = APIRouter()


@router.get("/status", response_model=MonitoringStatusResponse)
async def get_monitoring_status(request: Request, db: DbSession):
    return request.app.state.monitoring_service.get_status(db)


@router.post("/refresh", response_model=MonitoringRefreshResponse)
async def refresh_monitoring(request: Request, db: DbSession):
    result = request.app.state.monitoring_service.refresh(db)
    db.commit()
    return result
