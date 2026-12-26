from sqlalchemy.orm import Session

from src.engine.platform.storage.models import MonitoringSettings

# Fields that can be set via upsert (must match MonitoringSettings column names)
_SETTABLE_FIELDS = (
    "sessions_dir",
    "auto_import_on_startup",
    "redact_sensitive",
    "refresh_interval_seconds",
    "enable_background_monitoring",
    "enable_file_watcher",
    "otel_evidence_level",
    "intervention_level",
)


def get_monitoring_settings(db: Session) -> MonitoringSettings | None:
    return (
        db.query(MonitoringSettings)
        .filter(MonitoringSettings.id == "default")
        .one_or_none()
    )


def upsert_monitoring_settings(
    db: Session,
    data: dict,
) -> MonitoringSettings:
    """Create or partially update the monitoring settings row.

    Only fields present in *data* are applied; omitted fields keep their
    current value.  This prevents a ``PUT`` that only sets
    ``intervention_level`` from resetting unrelated settings to defaults.

    Accepts both plain dicts and Pydantic models (``model_dump()`` is
    called transparently on Pydantic instances).
    """
    # Normalise Pydantic models to plain dicts — Pydantic v2 BaseModel does
    # not support ``in`` / ``__getitem__``, so raw iteration silently sets
    # nothing (P1 regression: sessions_dir was always None, causing the
    # background worker / file watcher to fall back to the default sessions
    # directory).
    if hasattr(data, "model_dump"):
        data = data.model_dump()  # type: ignore[union-attr]

    settings = get_monitoring_settings(db)
    if settings is None:
        settings = MonitoringSettings(id="default")
        db.add(settings)

    for field in _SETTABLE_FIELDS:
        if field in data:
            setattr(settings, field, data[field])
    db.flush()
    return settings
