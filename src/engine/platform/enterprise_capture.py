"""Fail-open background capture for enterprise Trace batches.

This service deliberately sits outside the LongWork request path.  A committed
Hermes batch is only placed on an in-memory work queue; redaction, disk writes,
and HTTPS retry all happen in a daemon worker.  A capture or upload failure is
therefore never able to fail an active LongWork task.
"""

from __future__ import annotations

import json
import queue
import secrets
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

from sqlalchemy import func

from src.engine.collection.ingestion.direct_agent_events import DirectCommittedBatch
from src.engine.platform.enterprise_outbox import OutboxCapacityError, TraceOutbox
from src.engine.platform.enterprise_trace import (
    TraceBatchLimitError,
    TraceBatchSafetyError,
    build_full_diagnostic_batches,
    build_structured_batches,
)
from src.engine.platform.storage.models import Intervention

_DEFAULT_MAX_EVENTS_PER_BATCH = 64
_DEFAULT_MAX_UNCOMPRESSED_BYTES = 512 * 1024
_DEFAULT_FLUSH_INTERVAL_SECONDS = 5.0
_DEFAULT_MAX_QUEUED_BATCHES = 128
_AUXILIARY_SYSTEM_SESSION_ID = "_system"
_AUXILIARY_MIN_TIMESTAMP = datetime.min.replace(tzinfo=UTC).replace(tzinfo=None)
_AUXILIARY_MAX_RESULT_TEXT_LENGTH = 4096


def _normalize_auxiliary_datetime(value: datetime | None) -> datetime:
    if value is None:
        return _AUXILIARY_MIN_TIMESTAMP
    if value.tzinfo is None:
        return value
    return value.astimezone(UTC).replace(tzinfo=None)


def _serialize_auxiliary_datetime(value: datetime | None) -> str | None:
    if value is None:
        return None
    normalized = (
        value.astimezone(UTC)
        if value.tzinfo is not None
        else value.replace(tzinfo=UTC)
    )
    return normalized.isoformat().replace("+00:00", "Z")


def _utc_now() -> datetime:
    return datetime.now(UTC)


class _TraceUploader(Protocol):
    def flush_due(self, outbox: TraceOutbox) -> object: ...


@dataclass(frozen=True)
class TraceCaptureResult:
    """Metadata-only outcome of one queued capture request."""

    enqueued_batch_ids: tuple[str, ...] = ()
    security_rejected_event_count: int = 0
    dropped_event_count: int = 0


class EnterpriseTraceCaptureService:
    """Queue safe structured Trace collection away from a LongWork request."""

    def __init__(
        self,
        *,
        outbox: TraceOutbox,
        uploader: _TraceUploader,
        tenant_id: str,
        device_id: str,
        sequence_start: int | None = None,
        max_events_per_batch: int = _DEFAULT_MAX_EVENTS_PER_BATCH,
        max_uncompressed_bytes: int = _DEFAULT_MAX_UNCOMPRESSED_BYTES,
        flush_interval_seconds: float = _DEFAULT_FLUSH_INTERVAL_SECONDS,
        max_queued_batches: int = _DEFAULT_MAX_QUEUED_BATCHES,
        full_diagnostic_next_session: bool = False,
        full_diagnostic_until: datetime | None = None,
        db_session_factory: Callable[[], Any] | None = None,
        now_factory: Callable[[], datetime] = _utc_now,
    ) -> None:
        if max_events_per_batch < 1:
            raise ValueError("max_events_per_batch must be positive")
        if max_uncompressed_bytes < 1:
            raise ValueError("max_uncompressed_bytes must be positive")
        if flush_interval_seconds <= 0:
            raise ValueError("flush_interval_seconds must be positive")
        if max_queued_batches < 1:
            raise ValueError("max_queued_batches must be positive")
        if full_diagnostic_until is not None and full_diagnostic_until.tzinfo is None:
            raise ValueError("full_diagnostic_until must be timezone-aware")

        self._outbox = outbox
        self._uploader = uploader
        self._tenant_id = tenant_id
        self._device_id = device_id
        self._max_events_per_batch = max_events_per_batch
        self._max_uncompressed_bytes = max_uncompressed_bytes
        self._flush_interval_seconds = flush_interval_seconds
        self._queue: queue.Queue[tuple[Mapping[str, Any], ...]] = queue.Queue(
            maxsize=max_queued_batches
        )
        self._sequence = sequence_start if sequence_start is not None else secrets.randbits(48)
        if self._sequence < 0:
            raise ValueError("sequence_start must be non-negative")
        self._sequence_lock = threading.Lock()
        self._thread_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._full_diagnostic_next_session = full_diagnostic_next_session
        self._full_diagnostic_until = (
            full_diagnostic_until.astimezone(UTC)
            if full_diagnostic_until is not None
            else None
        )
        self._full_diagnostic_session_id: str | None = None
        self._collection_policy_lock = threading.Lock()
        self._now_factory = now_factory
        if db_session_factory is not None and not callable(db_session_factory):
            raise TypeError("db_session_factory must be callable")
        self._db_session_factory = db_session_factory
        self._auxiliary_sweep_lock = threading.Lock()
        self._last_intervention_id: str | None = None
        self._last_intervention_created_at: datetime | None = None
        self._seen_intervention_ids_at_cursor: set[str] = set()

    def set_db_session_factory(
        self, db_session_factory: Callable[[], Any] | None
    ) -> None:
        """Attach the database factory before the background worker starts."""
        if db_session_factory is not None and not callable(db_session_factory):
            raise TypeError("db_session_factory must be callable")
        with self._thread_lock:
            self._db_session_factory = db_session_factory

    def submit_batch(self, batch: DirectCommittedBatch) -> bool:
        """Schedule only new events and return without doing capture work."""
        try:
            new_events = tuple(
                self._event_mapping(event)
                for event in batch.events
                if getattr(event, "event_id", None) in batch.inserted_event_ids
            )
        except (AttributeError, TypeError, ValueError):
            return False
        if not new_events:
            return False
        try:
            self._queue.put_nowait(new_events)
        except queue.Full:
            return False
        return True

    def start(self) -> None:
        """Start the daemon worker once; it never participates in request handling."""
        with self._thread_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run,
                name="enterprise-trace-capture",
                daemon=True,
            )
            self._thread.start()

    def stop(self, *, timeout_seconds: float = 2.0) -> None:
        """Request a bounded worker shutdown without touching queued artifacts."""
        if timeout_seconds < 0:
            raise ValueError("timeout_seconds must not be negative")
        with self._thread_lock:
            thread = self._thread
            self._stop_event.set()
        if thread is not None:
            thread.join(timeout=timeout_seconds)

    def process_pending(self) -> TraceCaptureResult:
        """Process one queued item synchronously for lifecycle hooks and tests."""
        try:
            events = self._queue.get_nowait()
        except queue.Empty:
            return TraceCaptureResult()
        try:
            return self._capture(events)
        finally:
            self._queue.task_done()

    def sweep_auxiliary_tables(self, db_session: Any) -> int:
        """Queue newly-created intervention rows.

        This method only advances in-memory cursors after the event tuple is
        admitted to the existing capture queue.  It intentionally does not
        wait for capture or outbox persistence, matching the worker's
        existing fail-open handoff semantics.
        """
        with self._auxiliary_sweep_lock:
            return self._sweep_auxiliary_tables_locked(db_session)

    def _sweep_auxiliary_tables_locked(self, db_session: Any) -> int:
        try:
            intervention_rows = self._query_auxiliary_rows(
                db_session,
                Intervention,
                Intervention.id,
                Intervention.created_at,
                self._last_intervention_created_at,
                self._seen_intervention_ids_at_cursor,
            )
        except Exception:  # noqa: BLE001 - auxiliary capture must fail open.
            self._safe_rollback(db_session)
            return 0

        if not intervention_rows:
            return 0

        events = tuple(
            self._intervention_event(row) for row in intervention_rows
        )
        try:
            self._queue.put_nowait(events)
        except queue.Full:
            return 0

        self._advance_intervention_cursor(intervention_rows)
        return len(events)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                events = self._queue.get(timeout=self._flush_interval_seconds)
            except queue.Empty:
                self._sweep_auxiliary_tables_due()
                self._flush_due()
                continue
            try:
                self._capture(events)
            finally:
                self._queue.task_done()
            self._flush_due()

    def _sweep_auxiliary_tables_due(self) -> None:
        db_session_factory = self._db_session_factory
        if db_session_factory is None:
            return
        try:
            db_session = db_session_factory()
        except Exception:  # noqa: BLE001 - auxiliary capture must fail open.
            return
        try:
            self.sweep_auxiliary_tables(db_session)
        except Exception:  # noqa: BLE001 - auxiliary capture must fail open.
            self._safe_rollback(db_session)
        finally:
            self._safe_close(db_session)

    def _query_auxiliary_rows(
        self,
        db_session: Any,
        model: Any,
        id_column: Any,
        created_at_column: Any,
        last_created_at: datetime | None,
        seen_ids_at_cursor: set[str],
    ) -> list[Any]:
        normalized_created_at = func.coalesce(
            created_at_column, _AUXILIARY_MIN_TIMESTAMP
        )
        id_attribute = id_column.key
        query = db_session.query(model).order_by(
            normalized_created_at.asc(),
            id_column.asc(),
        )
        if last_created_at is None:
            rows = list(query.limit(self._max_events_per_batch).all())
        else:
            cursor_timestamp = last_created_at or _AUXILIARY_MIN_TIMESTAMP
            equal_rows: list[Any] = []
            equal_query = query.filter(
                normalized_created_at == cursor_timestamp
            ).yield_per(self._max_events_per_batch)
            for row in equal_query:
                if str(getattr(row, id_attribute)) in seen_ids_at_cursor:
                    continue
                equal_rows.append(row)
                if len(equal_rows) >= self._max_events_per_batch:
                    break
            remaining = self._max_events_per_batch - len(equal_rows)
            newer_rows = (
                query.filter(normalized_created_at > cursor_timestamp)
                .limit(remaining)
                .all()
                if remaining
                else []
            )
            rows = [*equal_rows, *newer_rows]
        return [
            row
            for row in rows
            if str(getattr(row, id_attribute)) not in seen_ids_at_cursor
        ]

    @staticmethod
    def _intervention_event(row: Intervention) -> Mapping[str, Any]:
        raw_result = row.result
        raw_result_text = None if raw_result is None else str(raw_result)
        result_is_oversize = bool(
            raw_result_text is not None
            and len(raw_result_text) > _AUXILIARY_MAX_RESULT_TEXT_LENGTH
        )
        parsed_result: Any = None
        parsed_ok = False
        if raw_result_text and not result_is_oversize:
            try:
                parsed_result = json.loads(raw_result_text)
                parsed_ok = True
            except (TypeError, json.JSONDecodeError):
                pass

        session_id = _AUXILIARY_SYSTEM_SESSION_ID
        data: dict[str, Any] = {
            "action": row.action,
            "actor": row.actor,
            "suggestion_id": row.suggestion_id,
        }
        if raw_result is not None:
            if result_is_oversize:
                data["result_json"] = "[REDACTED_OVERSIZE_JSON]"
            elif parsed_ok:
                try:
                    data["result_json"] = json.dumps(
                        parsed_result,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                except (TypeError, ValueError):
                    data["result_json"] = raw_result_text
            else:
                data["result_json"] = raw_result_text
        if isinstance(parsed_result, Mapping):
            candidate_session_id = str(parsed_result.get("session_id") or "").strip()
            if candidate_session_id:
                session_id = candidate_session_id
            for field in ("finding_category", "targets"):
                if parsed_result.get(field) is not None:
                    data[field] = parsed_result[field]
        created_at = _serialize_auxiliary_datetime(row.created_at)
        if created_at is not None:
            data["created_at"] = created_at
        return {
            "event_id": str(row.id),
            "event_type": "intervention",
            "session_id": session_id,
            "data": data,
        }

    def _advance_intervention_cursor(self, rows: Sequence[Intervention]) -> None:
        latest_created_at = max(
            _normalize_auxiliary_datetime(row.created_at) for row in rows
        )
        if (
            self._last_intervention_created_at is None
            or latest_created_at > self._last_intervention_created_at
        ):
            self._seen_intervention_ids_at_cursor.clear()
        self._last_intervention_created_at = latest_created_at
        latest_rows = [
            row
            for row in rows
            if _normalize_auxiliary_datetime(row.created_at) == latest_created_at
        ]
        self._seen_intervention_ids_at_cursor.update(str(row.id) for row in latest_rows)
        self._last_intervention_id = str(latest_rows[-1].id)

    @staticmethod
    def _safe_rollback(db_session: Any) -> None:
        try:
            db_session.rollback()
        except Exception:  # noqa: BLE001 - cleanup must fail open.
            return

    @staticmethod
    def _safe_close(db_session: Any) -> None:
        try:
            db_session.close()
        except Exception:  # noqa: BLE001 - cleanup must fail open.
            return

    def _capture(self, events: tuple[Mapping[str, Any], ...]) -> TraceCaptureResult:
        try:
            with self._sequence_lock:
                batches = []
                for collection_level, event_group in self._partition_collection_levels(events):
                    builder = (
                        build_full_diagnostic_batches
                        if collection_level == "full"
                        else build_structured_batches
                    )
                    group_batches = builder(
                        event_group,
                        tenant_id=self._tenant_id,
                        device_id=self._device_id,
                        sequence_start=self._sequence,
                        max_events_per_batch=self._max_events_per_batch,
                        max_uncompressed_bytes=self._max_uncompressed_bytes,
                    )
                    batches.extend(group_batches)
                    self._sequence += len(group_batches)
        except (TraceBatchSafetyError, TraceBatchLimitError, ValueError):
            return TraceCaptureResult(security_rejected_event_count=len(events))

        enqueued: list[str] = []
        for index, trace_batch in enumerate(batches):
            try:
                self._outbox.enqueue(trace_batch)
            except (OutboxCapacityError, OSError, ValueError):
                return TraceCaptureResult(
                    enqueued_batch_ids=tuple(enqueued),
                    dropped_event_count=sum(item.event_count for item in batches[index:]),
                )
            enqueued.append(trace_batch.batch_id)
        return TraceCaptureResult(enqueued_batch_ids=tuple(enqueued))

    def _partition_collection_levels(
        self, events: tuple[Mapping[str, Any], ...]
    ) -> tuple[tuple[Literal["structured", "full"], tuple[Mapping[str, Any], ...]], ...]:
        now = self._now_factory()
        groups: list[tuple[Literal["structured", "full"], list[Mapping[str, Any]]]] = []
        for event in events:
            session_id = str(event.get("session_id") or "")
            level = self._collection_level_for_session(session_id, now)
            if groups and groups[-1][0] == level:
                groups[-1][1].append(event)
            else:
                groups.append((level, [event]))
        return tuple((level, tuple(group)) for level, group in groups)

    def _collection_level_for_session(
        self, session_id: str, now: datetime
    ) -> Literal["structured", "full"]:
        with self._collection_policy_lock:
            if not self._full_diagnostic_next_session:
                return "structured"
            if self._full_diagnostic_until is not None and now >= self._full_diagnostic_until:
                return "structured"
            if not session_id:
                return "structured"
            if self._full_diagnostic_session_id is None:
                self._full_diagnostic_session_id = session_id
            if self._full_diagnostic_session_id == session_id:
                return "full"
            return "structured"

    def _flush_due(self) -> None:
        try:
            self._uploader.flush_due(self._outbox)
        except (KeyError, OSError, ValueError):
            # Upload diagnostics could include a proxy or TLS error.  Deliberately
            # discard them rather than risking a secret leak into application logs.
            return

    @staticmethod
    def _event_mapping(event: object) -> Mapping[str, Any]:
        if hasattr(event, "model_dump"):
            return event.model_dump(mode="json")
        if isinstance(event, Mapping):
            return event
        raise TypeError("committed trace event must be mapping-like")
