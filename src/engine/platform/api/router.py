from fastapi import APIRouter

from src.engine.platform.api import (
    findings,
    hermes_bridge,
    interventions,
    metrics,
    monitoring,
    openclaw_bridge,
    redundancy,
    sessions,
    settings,
    telemetry,
)

api_router = APIRouter(prefix="/api")

api_router.include_router(sessions.router, prefix="/sessions", tags=["sessions"])
api_router.include_router(findings.router, prefix="/sessions", tags=["findings"])
api_router.include_router(redundancy.router, prefix="/sessions", tags=["redundancy"])
api_router.include_router(interventions.router, prefix="/interventions", tags=["interventions"])
api_router.include_router(metrics.router, prefix="/metrics", tags=["metrics"])
api_router.include_router(settings.router, prefix="/settings", tags=["settings"])
api_router.include_router(monitoring.router, prefix="/monitoring", tags=["monitoring"])
api_router.include_router(telemetry.telemetry_router)
api_router.include_router(hermes_bridge.router)
api_router.include_router(openclaw_bridge.router)
