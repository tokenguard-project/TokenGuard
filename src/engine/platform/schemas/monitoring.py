from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from src.engine.platform.schemas.ingestion import IngestionStatus

ScanTrigger = Literal["startup", "manual", "interval", "watcher"]
ScanStatus = Literal["running", "completed", "failed"]


class MonitoringScanRunCreate(BaseModel):
    trigger: ScanTrigger
    status: ScanStatus = "running"
    root_path: str
    discovered_file_count: int = 0
    candidate_file_count: int = 0
    completed_count: int = 0
    replaced_count: int = 0
    skipped_count: int = 0
    failed_count: int = 0
    ignored_count: int = 0
    started_at: datetime


class MonitoringScanRunFinish(BaseModel):
    status: Literal["completed", "failed"]
    completed_count: int = 0
    replaced_count: int = 0
    skipped_count: int = 0
    failed_count: int = 0
    ignored_count: int = 0
    finished_at: datetime
    error_message: str | None = None


class MonitoringScanRunSummary(BaseModel):
    id: str
    trigger: ScanTrigger
    status: ScanStatus
    started_at: datetime
    finished_at: datetime | None = None
    discovered_file_count: int = 0
    candidate_file_count: int = 0
    completed_count: int = 0
    replaced_count: int = 0
    skipped_count: int = 0
    failed_count: int = 0
    ignored_count: int = 0
    error_message: str | None = None

    model_config = {"from_attributes": True}


class MonitoringStatusResponse(BaseModel):
    is_scanning: bool = False
    effective_sessions_dir: str | None = None
    refresh_interval_seconds: int = 300
    background_monitoring_enabled: bool = True
    file_watcher_enabled: bool = True
    watcher_available: bool = False
    watcher_status: Literal["running", "degraded", "disabled"] = "disabled"
    last_run: MonitoringScanRunSummary | None = None


class MonitoringRefreshItem(BaseModel):
    display_path: str
    status: IngestionStatus
    session_id: str | None = None
    error_message: str | None = None


class MonitoringRefreshResponse(BaseModel):
    run: MonitoringScanRunSummary
    items: list[MonitoringRefreshItem] = []
