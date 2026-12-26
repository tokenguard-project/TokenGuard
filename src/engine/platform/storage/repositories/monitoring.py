from sqlalchemy.orm import Session

from src.engine.platform.schemas.monitoring import MonitoringScanRunCreate, MonitoringScanRunFinish
from src.engine.platform.storage.models import MonitoringScanRun


def create_scan_run(
    db: Session,
    data: MonitoringScanRunCreate,
) -> MonitoringScanRun:
    run = MonitoringScanRun(**data.model_dump())
    db.add(run)
    db.flush()
    return run


def finish_scan_run(
    db: Session,
    run_id: str,
    data: MonitoringScanRunFinish,
) -> MonitoringScanRun:
    run = (
        db.query(MonitoringScanRun)
        .filter(MonitoringScanRun.id == run_id)
        .one()
    )
    run.status = data.status
    run.completed_count = data.completed_count
    run.replaced_count = data.replaced_count
    run.skipped_count = data.skipped_count
    run.failed_count = data.failed_count
    run.ignored_count = data.ignored_count
    run.finished_at = data.finished_at
    run.error_message = data.error_message
    db.flush()
    return run


def get_latest_scan_run(db: Session) -> MonitoringScanRun | None:
    return (
        db.query(MonitoringScanRun)
        .order_by(MonitoringScanRun.started_at.desc(), MonitoringScanRun.created_at.desc())
        .first()
    )
