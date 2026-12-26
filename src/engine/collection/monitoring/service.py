from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from sqlalchemy.orm import Session

try:
    from watchdog.events import FileSystemEventHandler, FileSystemMovedEvent
    from watchdog.observers.polling import PollingObserver
except ImportError:  # pragma: no cover - exercised via runtime availability check
    FileSystemEventHandler = object  # type: ignore[assignment]
    FileSystemMovedEvent = None  # type: ignore[assignment]
    PollingObserver = None

from src.engine.collection.ingestion.service import discover_session_files, ingest_session_file
from src.engine.platform.foundation.config import settings as app_settings
from src.engine.platform.foundation.error_handlers import AppError
from src.engine.platform.schemas.monitoring import (
    MonitoringRefreshItem,
    MonitoringRefreshResponse,
    MonitoringScanRunCreate,
    MonitoringScanRunFinish,
    MonitoringScanRunSummary,
    MonitoringStatusResponse,
)
from src.engine.platform.schemas.settings import MonitoringSettingsResponse
from src.engine.platform.storage.repositories.monitoring import (
    create_scan_run,
    finish_scan_run,
    get_latest_scan_run,
)
from src.engine.platform.storage.repositories.settings import (
    get_monitoring_settings,
    upsert_monitoring_settings,
)

logger = logging.getLogger(__name__)

_WATCHDOG_AVAILABLE = PollingObserver is not None
_WATCHER_DEBOUNCE_SECONDS = 0.15
_EXCLUDED_SESSION_FILE_MARKERS = (".deleted.", ".trajectory.", ".checkpoint.")


def _is_supported_session_file(path: Path) -> bool:
    return (
        path.is_file()
        and path.suffix == ".jsonl"
        and not any(marker in path.name for marker in _EXCLUDED_SESSION_FILE_MARKERS)
    )


def _looks_like_session_file(path: Path) -> bool:
    return (
        path.suffix == ".jsonl"
        and not any(marker in path.name for marker in _EXCLUDED_SESSION_FILE_MARKERS)
    )


class _SessionFileWatcherHandler(FileSystemEventHandler):
    def __init__(self, on_path_changed) -> None:
        super().__init__()
        self._on_path_changed = on_path_changed

    def on_created(self, event) -> None:
        self._handle_path(getattr(event, "src_path", None))

    def on_modified(self, event) -> None:
        self._handle_path(getattr(event, "src_path", None))

    def on_moved(self, event) -> None:
        destination = getattr(event, "dest_path", None)
        self._handle_path(destination or getattr(event, "src_path", None))

    def _handle_path(self, raw_path: str | None) -> None:
        if not raw_path:
            return
        path = Path(raw_path)
        if _looks_like_session_file(path):
            self._on_path_changed(path)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _normalize_path(value: str | Path | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text.replace("\\", "/")


def get_default_sessions_dir() -> str:
    return _normalize_path(Path.home() / ".openclaw" / "agents" / "main" / "sessions") or ""


def format_display_path(path: str | None, *, redact_sensitive: bool) -> str | None:
    normalized = _normalize_path(path)
    if normalized is None:
        return None
    if not redact_sensitive:
        return normalized

    home = _normalize_path(Path.home())
    if home and (normalized == home or normalized.startswith(home + "/")):
        suffix = normalized[len(home):].lstrip("/")
        return "~" if not suffix else f"~/{suffix}"

    parts = [part for part in PurePosixPath(normalized).parts if part not in {"/", "\\"}]
    tail = "/".join(parts[-3:])
    return f".../{tail}" if tail else "..."


def resolve_effective_monitoring_settings(db: Session) -> MonitoringSettingsResponse:
    stored = get_monitoring_settings(db)
    stored_sessions_dir = _normalize_path(stored.sessions_dir if stored else None)
    default_sessions_dir = _normalize_path(app_settings.sessions_dir) or get_default_sessions_dir()
    resolved_sessions_dir = stored_sessions_dir or default_sessions_dir

    return MonitoringSettingsResponse(
        sessions_dir=stored_sessions_dir,
        resolved_sessions_dir=resolved_sessions_dir,
        uses_default_sessions_dir=stored_sessions_dir is None,
        auto_import_on_startup=(
            stored.auto_import_on_startup if stored is not None else True
        ),
        redact_sensitive=(
            stored.redact_sensitive if stored is not None else app_settings.redact_sensitive
        ),
        refresh_interval_seconds=(
            stored.refresh_interval_seconds
            if stored is not None else app_settings.refresh_interval_seconds
        ),
        enable_background_monitoring=(
            stored.enable_background_monitoring if stored is not None else True
        ),
        enable_file_watcher=(
            stored.enable_file_watcher if stored is not None else True
        ),
        otel_evidence_level=(
            stored.otel_evidence_level if stored is not None else "higher"
        ),
        intervention_level=(
            stored.intervention_level if stored is not None else "L1"
        ),
    )


class MonitoringService:
    def __init__(self, session_factory) -> None:
        self._session_factory = session_factory
        self._startup_thread: threading.Thread | None = None
        self._background_thread: threading.Thread | None = None
        self._background_stop_event = threading.Event()
        self._background_wake_event = threading.Event()
        self._watcher_lock = threading.Lock()
        self._watcher_observer = None
        self._watcher_root: str | None = None
        self._watcher_status = "disabled"
        self._dirty_paths_lock = threading.Lock()
        self._dirty_paths: set[str] = set()
        self._dirty_timer: threading.Timer | None = None
        self._scan_state_lock = threading.Lock()
        self._is_scanning = False

    @property
    def is_scanning(self) -> bool:
        with self._scan_state_lock:
            return self._is_scanning

    @is_scanning.setter
    def is_scanning(self, value: bool) -> None:
        with self._scan_state_lock:
            self._is_scanning = value

    def _begin_scan(self) -> None:
        with self._scan_state_lock:
            if self._is_scanning:
                raise AppError(
                    code="SCAN_ALREADY_RUNNING",
                    message="A monitoring scan is already in progress",
                    status_code=409,
                )
            self._is_scanning = True

    def _finish_scan(self) -> None:
        with self._scan_state_lock:
            self._is_scanning = False

    def get_settings(self, db: Session) -> MonitoringSettingsResponse:
        return resolve_effective_monitoring_settings(db)

    def update_settings(
        self,
        db: Session,
        payload: dict,
    ) -> MonitoringSettingsResponse:
        upsert_monitoring_settings(db, payload)
        return resolve_effective_monitoring_settings(db)

    def notify_settings_updated(self) -> None:
        self._background_wake_event.set()
        self.sync_file_watcher()

    def get_status(self, db: Session) -> MonitoringStatusResponse:
        effective = resolve_effective_monitoring_settings(db)
        latest = get_latest_scan_run(db)
        return MonitoringStatusResponse(
            is_scanning=self.is_scanning,
            effective_sessions_dir=format_display_path(
                effective.resolved_sessions_dir,
                redact_sensitive=effective.redact_sensitive,
            ),
            refresh_interval_seconds=effective.refresh_interval_seconds,
            background_monitoring_enabled=effective.enable_background_monitoring,
            file_watcher_enabled=effective.enable_file_watcher,
            watcher_available=_WATCHDOG_AVAILABLE,
            watcher_status=self._resolve_watcher_status(effective),
            last_run=self._to_run_summary(latest),
        )

    def refresh(self, db: Session) -> MonitoringRefreshResponse:
        return self._run_scan_transaction(db, trigger="manual")

    def _run_scan_transaction(
        self,
        db: Session,
        *,
        trigger: str,
        candidate_paths: list[Path] | None = None,
    ) -> MonitoringRefreshResponse:
        """Run one scan while holding the process lock through database commit."""
        self._begin_scan()
        try:
            result = self._scan_once(
                db,
                trigger=trigger,
                candidate_paths=candidate_paths,
            )
            db.commit()
            return result
        except Exception:
            db.rollback()
            raise
        finally:
            self._finish_scan()

    def schedule_startup_scan(self) -> None:
        if self._startup_thread is not None and self._startup_thread.is_alive():
            return
        self._startup_thread = threading.Thread(
            target=self._run_startup_scan,
            name="monitoring-startup-scan",
            daemon=True,
        )
        self._startup_thread.start()

    def start_background_monitoring(self) -> None:
        if self._background_thread is not None and self._background_thread.is_alive():
            return
        self._background_stop_event.clear()
        self._background_wake_event.clear()
        self._background_thread = threading.Thread(
            target=self._run_background_monitoring_loop,
            name="monitoring-interval-scan",
            daemon=True,
        )
        self._background_thread.start()

    def start_file_watcher(self) -> None:
        self.sync_file_watcher()

    def stop_background_monitoring(self, *, timeout: float = 2.0) -> None:
        if self._background_thread is None:
            return
        self._background_stop_event.set()
        self._background_wake_event.set()
        self._background_thread.join(timeout=timeout)
        self._background_thread = None

    def stop_file_watcher(self) -> None:
        with self._dirty_paths_lock:
            if self._dirty_timer is not None:
                self._dirty_timer.cancel()
                self._dirty_timer = None
            self._dirty_paths.clear()

        with self._watcher_lock:
            observer = self._watcher_observer
            self._watcher_observer = None
            self._watcher_root = None
            self._watcher_status = "disabled"

        if observer is not None:
            observer.stop()
            observer.join(timeout=2.0)

    def sync_file_watcher(self) -> None:
        effective = self._load_effective_settings()
        if effective is None:
            self._watcher_status = "degraded"
            return

        if not effective.enable_file_watcher:
            self.stop_file_watcher()
            return

        if not _WATCHDOG_AVAILABLE:
            self.stop_file_watcher()
            self._watcher_status = "degraded"
            return

        root_path = effective.resolved_sessions_dir or ""
        root = Path(root_path)
        if not root_path or not root.exists() or not root.is_dir():
            self.stop_file_watcher()
            self._watcher_status = "degraded"
            return

        normalized_root = _normalize_path(root)
        if normalized_root is None:
            self.stop_file_watcher()
            self._watcher_status = "degraded"
            return

        with self._watcher_lock:
            observer = self._watcher_observer
            if (
                observer is not None
                and observer.is_alive()
                and self._watcher_root == normalized_root
            ):
                self._watcher_status = "running"
                return

        self.stop_file_watcher()

        try:
            handler = _SessionFileWatcherHandler(self._queue_dirty_path)
            observer = PollingObserver(timeout=_WATCHER_DEBOUNCE_SECONDS)
            observer.schedule(handler, str(root), recursive=False)
            observer.start()
        except Exception:
            logger.exception("failed to start file watcher")
            self.stop_file_watcher()
            self._watcher_status = "degraded"
            return

        with self._watcher_lock:
            self._watcher_observer = observer
            self._watcher_root = normalized_root
            self._watcher_status = "running"

        self._schedule_watcher_warmup_scan(root)

    def _resolve_watcher_status(self, effective: MonitoringSettingsResponse) -> str:
        if not effective.enable_file_watcher:
            return "disabled"
        if not _WATCHDOG_AVAILABLE:
            return "degraded"

        with self._watcher_lock:
            observer = self._watcher_observer
            if observer is not None and observer.is_alive():
                return "running"
        return self._watcher_status if self._watcher_status != "disabled" else "degraded"

    def _queue_dirty_path(self, path: Path) -> None:
        normalized_path = _normalize_path(path)
        if normalized_path is None:
            return

        with self._dirty_paths_lock:
            self._dirty_paths.add(normalized_path)
            if self._dirty_timer is not None:
                self._dirty_timer.cancel()
            self._dirty_timer = threading.Timer(
                _WATCHER_DEBOUNCE_SECONDS,
                self._flush_dirty_paths,
            )
            self._dirty_timer.daemon = True
            self._dirty_timer.start()

    def _schedule_watcher_warmup_scan(self, root: Path) -> None:
        def warmup() -> None:
            if not root.exists() or not root.is_dir():
                return
            for path in discover_session_files(root):
                self._queue_dirty_path(path)

        timer = threading.Timer(_WATCHER_DEBOUNCE_SECONDS, warmup)
        timer.daemon = True
        timer.start()

    def _flush_dirty_paths(self) -> None:
        with self._dirty_paths_lock:
            normalized_paths = sorted(self._dirty_paths)
            self._dirty_paths.clear()
            self._dirty_timer = None

        if not normalized_paths:
            return

        candidate_paths = [
            Path(path)
            for path in normalized_paths
            if _is_supported_session_file(Path(path))
        ]
        if not candidate_paths:
            return

        self._scan_selected_paths(candidate_paths, trigger="watcher")

    def _scan_selected_paths(self, candidate_paths: list[Path], *, trigger: str) -> None:
        db = self._session_factory()
        try:
            self._run_scan_transaction(
                db,
                trigger=trigger,
                candidate_paths=candidate_paths,
            )
        except AppError as exc:
            db.rollback()
            if exc.code != "SCAN_ALREADY_RUNNING":
                raise
        except Exception:
            logger.exception("scan_selected_paths failed")
            db.rollback()
        finally:
            db.close()

    def _run_startup_scan(self) -> None:
        db = self._session_factory()
        try:
            effective = resolve_effective_monitoring_settings(db)
            if not effective.auto_import_on_startup:
                return
            self._run_scan_transaction(db, trigger="startup")
        except Exception:
            logger.exception("startup scan failed")
            db.rollback()
        finally:
            db.close()

    def _run_background_monitoring_loop(self) -> None:
        while not self._background_stop_event.is_set():
            interval_seconds = self._get_background_interval_seconds()
            self._background_wake_event.wait(timeout=interval_seconds)
            self._background_wake_event.clear()

            if self._background_stop_event.is_set():
                break

            effective = self._load_effective_settings()
            if effective is None or not effective.enable_background_monitoring:
                continue

            root_path = effective.resolved_sessions_dir or ""
            if not root_path:
                continue

            root = Path(root_path)
            if not root.exists() or not root.is_dir():
                continue

            self._scan_selected_paths(discover_session_files(root), trigger="interval")

    def _load_effective_settings(self) -> MonitoringSettingsResponse | None:
        db = self._session_factory()
        try:
            return resolve_effective_monitoring_settings(db)
        except Exception:
            logger.exception("failed to load effective monitoring settings")
            return None
        finally:
            db.close()

    def _get_background_interval_seconds(self) -> int:
        effective = self._load_effective_settings()
        if effective is None:
            return max(app_settings.refresh_interval_seconds, 1)
        return max(effective.refresh_interval_seconds, 1)

    def _scan_once(
        self,
        db: Session,
        *,
        trigger: str,
        candidate_paths: list[Path] | None = None,
    ) -> MonitoringRefreshResponse:
        effective = resolve_effective_monitoring_settings(db)
        root_path = effective.resolved_sessions_dir or ""
        started_at = _utcnow()
        run = None
        items: list[MonitoringRefreshItem] = []
        discovered_file_count = 0
        candidate_file_count = 0
        completed_count = 0
        replaced_count = 0
        skipped_count = 0
        failed_count = 0
        ignored_count = 0
        status = "completed"
        error_message: str | None = None
        first_item_error: str | None = None

        try:
            run = create_scan_run(
                db,
                MonitoringScanRunCreate(
                    trigger=trigger,
                    status="running",
                    root_path=root_path,
                    discovered_file_count=0,
                    candidate_file_count=0,
                    completed_count=0,
                    replaced_count=0,
                    skipped_count=0,
                    failed_count=0,
                    ignored_count=0,
                    started_at=started_at,
                ),
            )

            if not root_path:
                raise FileNotFoundError("Sessions directory is not configured")

            root = Path(root_path)
            if not root.exists() or not root.is_dir():
                raise FileNotFoundError(f"Sessions directory not found: {root_path}")

            if candidate_paths is None:
                discovered_paths = [path for path in root.iterdir() if path.is_file()]
                candidate_paths = discover_session_files(root)
                discovered_file_count = len(discovered_paths)
                candidate_file_count = len(candidate_paths)
                ignored_count = max(discovered_file_count - candidate_file_count, 0)
            else:
                candidate_paths = sorted(candidate_paths, key=lambda path: path.name)
                discovered_file_count = len(candidate_paths)
                candidate_file_count = len(candidate_paths)
                ignored_count = 0

            for path in candidate_paths:
                try:
                    result = ingest_session_file(db, path)
                except Exception as exc:
                    failed_count += 1
                    first_item_error = first_item_error or str(exc)
                    items.append(
                        MonitoringRefreshItem(
                            display_path=format_display_path(
                                str(path),
                                redact_sensitive=effective.redact_sensitive,
                            )
                            or path.name,
                            status="failed",
                            session_id=None,
                            error_message=str(exc),
                        )
                    )
                    continue

                if result.status == "completed":
                    completed_count += 1
                elif result.status == "replaced":
                    replaced_count += 1
                elif result.status == "skipped_existing":
                    skipped_count += 1
                else:
                    failed_count += 1
                    first_item_error = first_item_error or result.error_message
                items.append(
                    MonitoringRefreshItem(
                        display_path=format_display_path(
                            str(path),
                            redact_sensitive=effective.redact_sensitive,
                        )
                        or path.name,
                        status=result.status,
                        session_id=result.session_id,
                        error_message=result.error_message,
                    )
                )

            if failed_count > 0:
                status = "failed"
                error_message = first_item_error or f"{failed_count} file(s) failed during scan"
        except Exception as exc:
            status = "failed"
            error_message = str(exc)
        finally:
            if run is not None:
                finished = finish_scan_run(
                    db,
                    run.id,
                    MonitoringScanRunFinish(
                        status=status,
                        completed_count=completed_count,
                        replaced_count=replaced_count,
                        skipped_count=skipped_count,
                        failed_count=failed_count,
                        ignored_count=ignored_count,
                        finished_at=_utcnow(),
                        error_message=error_message,
                    ),
                )
                finished.discovered_file_count = discovered_file_count
                finished.candidate_file_count = candidate_file_count
                db.flush()
            else:
                finished = MonitoringScanRunSummary(
                    id="unknown",
                    trigger=trigger,
                    status="failed",
                    started_at=started_at,
                    finished_at=_utcnow(),
                    discovered_file_count=discovered_file_count,
                    candidate_file_count=candidate_file_count,
                    completed_count=completed_count,
                    replaced_count=replaced_count,
                    skipped_count=skipped_count,
                    failed_count=failed_count,
                    ignored_count=ignored_count,
                    error_message=error_message,
                )
        return MonitoringRefreshResponse(
            run=self._to_run_summary(finished) if run is not None else finished,
            items=items,
        )

    def _to_run_summary(self, run) -> MonitoringScanRunSummary | None:
        if run is None:
            return None
        return MonitoringScanRunSummary.model_validate(run)
