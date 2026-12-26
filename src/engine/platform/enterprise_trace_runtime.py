"""Safe opt-in construction for the enterprise Trace capture worker.

The product API is allowed to run without any enterprise deployment values.
Only a complete, explicitly enabled configuration starts background capture;
misconfiguration is fail-closed for Trace collection and never prevents
LongWork from serving a request.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from src.engine.platform.enterprise_capture import EnterpriseTraceCaptureService
from src.engine.platform.enterprise_outbox import TraceOutbox
from src.engine.platform.enterprise_uploader import TraceUploader
from src.engine.platform.foundation.config import Settings

logger = logging.getLogger(__name__)

_MAX_FULL_DIAGNOSTIC_WINDOW = timedelta(hours=2)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def create_enterprise_trace_capture_service(
    settings: Settings,
    *,
    uploader_factory: Callable[..., object] = TraceUploader,
    now_factory: Callable[[], datetime] = _utc_now,
) -> EnterpriseTraceCaptureService | None:
    """Return an inactive-safe service only for a complete deployment config."""
    if not settings.enterprise_trace_enabled:
        logger.info("enterprise_trace.capture_inactive reason=not_enabled")
        return None

    required_settings = {
        "endpoint": settings.enterprise_trace_endpoint,
        "tenant_id": settings.enterprise_trace_tenant_id,
        "device_id": settings.enterprise_trace_device_id,
        "device_credential": settings.enterprise_trace_device_credential,
        "outbox_dir": settings.enterprise_trace_outbox_dir,
    }
    missing_settings = sorted(
        name for name, value in required_settings.items() if not value.strip()
    )
    if missing_settings:
        logger.warning(
            "enterprise_trace.capture_inactive reason=incomplete_configuration missing=%s",
            ",".join(missing_settings),
        )
        return None

    try:
        full_diagnostic_next_session, full_diagnostic_until = _full_diagnostic_window(
            settings, now_factory()
        )
        outbox = TraceOutbox(
            Path(settings.enterprise_trace_outbox_dir),
            max_pending_bytes=settings.enterprise_trace_max_pending_bytes,
            max_batches=settings.enterprise_trace_max_pending_batches,
        )
        uploader = uploader_factory(
            settings.enterprise_trace_endpoint,
            device_credential=settings.enterprise_trace_device_credential,
        )
        return EnterpriseTraceCaptureService(
            outbox=outbox,
            uploader=uploader,
            tenant_id=settings.enterprise_trace_tenant_id,
            device_id=settings.enterprise_trace_device_id,
            full_diagnostic_next_session=full_diagnostic_next_session,
            full_diagnostic_until=full_diagnostic_until,
        )
    except (OSError, TypeError, ValueError):
        logger.warning(
            "enterprise_trace.capture_inactive reason=construction_failed",
            exc_info=True,
        )
        return None


def _full_diagnostic_window(
    settings: Settings, now: datetime
) -> tuple[bool, datetime | None]:
    """Return only an administrator-bounded full diagnostic window.

    A deployment must specify an explicit UTC expiry.  Invalid, expired, or
    overlong requests fall back to normal structured collection rather than
    disabling the entire Trace pipeline.
    """
    if not settings.enterprise_trace_full_next_session:
        return False, None
    requested_until = settings.enterprise_trace_full_until_utc
    if requested_until is None or requested_until.tzinfo is None:
        return False, None
    if now.tzinfo is None:
        raise ValueError("now_factory must return a timezone-aware datetime")
    until = requested_until.astimezone(UTC)
    current = now.astimezone(UTC)
    if until <= current or until - current > _MAX_FULL_DIAGNOSTIC_WINDOW:
        return False, None
    return True, until
