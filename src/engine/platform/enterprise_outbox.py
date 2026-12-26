"""Bounded local persistence for already-redacted enterprise Trace batches."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from src.engine.platform.enterprise_trace import TraceBatch

_SAFE_BATCH_ID = re.compile(r"^[A-Za-z0-9._-]{1,160}$")
_INITIAL_RETRY_SECONDS = 5
_MAX_RETRY_SECONDS = 60 * 60


class OutboxCapacityError(RuntimeError):
    """The local durable queue is full; callers must drop safely, not block work."""


@dataclass(frozen=True)
class OutboxEntry:
    batch_id: str
    tenant_id: str
    device_id: str
    collection_level: str
    sequence: int
    event_count: int
    sha256: str
    compressed_bytes: int
    created_at: datetime
    next_attempt_at: datetime
    attempt_count: int
    payload_path: Path


class TraceOutbox:
    """Filesystem-backed, idempotent queue with no raw errors or event bodies in metadata."""

    def __init__(self, root: Path, *, max_pending_bytes: int, max_batches: int) -> None:
        if max_pending_bytes < 1:
            raise ValueError("max_pending_bytes must be positive")
        if max_batches < 1:
            raise ValueError("max_batches must be positive")
        self._root = Path(root)
        self._pending_dir = self._root / "pending"
        self._rejected_dir = self._root / "rejected"
        self._max_pending_bytes = max_pending_bytes
        self._max_batches = max_batches

    def enqueue(self, batch: TraceBatch, *, now: datetime | None = None) -> OutboxEntry:
        self._validate_batch_id(batch.batch_id)
        self._pending_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = self._metadata_path(batch.batch_id)
        if metadata_path.exists():
            existing = self._read_entry(metadata_path)
            if existing.sha256 != batch.sha256:
                raise ValueError("batch_id already exists with a different payload")
            return existing

        pending = self.list_pending()
        pending_bytes = sum(entry.compressed_bytes for entry in pending)
        if len(pending) >= self._max_batches or (
            pending_bytes + len(batch.gzip_jsonl) > self._max_pending_bytes
        ):
            raise OutboxCapacityError("outbox capacity reached")

        created_at = _as_utc(now or datetime.now(UTC))
        entry = OutboxEntry(
            batch_id=batch.batch_id,
            tenant_id=batch.tenant_id,
            device_id=batch.device_id,
            collection_level=batch.collection_level,
            sequence=batch.sequence,
            event_count=batch.event_count,
            sha256=batch.sha256,
            compressed_bytes=len(batch.gzip_jsonl),
            created_at=created_at,
            next_attempt_at=created_at,
            attempt_count=0,
            payload_path=self._payload_path(batch.batch_id),
        )
        self._atomic_write_bytes(entry.payload_path, batch.gzip_jsonl)
        self._write_entry(entry)
        return entry

    def list_pending(self) -> tuple[OutboxEntry, ...]:
        if not self._pending_dir.exists():
            return ()
        entries = tuple(
            self._read_entry(path)
            for path in self._pending_dir.glob("*.json")
            if self._is_metadata_path(path)
        )
        return tuple(sorted(entries, key=lambda entry: (entry.next_attempt_at, entry.batch_id)))

    def due(self, *, now: datetime | None = None) -> tuple[OutboxEntry, ...]:
        current = _as_utc(now or datetime.now(UTC))
        return tuple(entry for entry in self.list_pending() if entry.next_attempt_at <= current)

    def mark_retry(
        self, batch_id: str, *, now: datetime | None = None, error: str | Exception | None = None
    ) -> OutboxEntry:
        del error  # Raw transport diagnostics could contain credentials and are never persisted.
        entry = self._load(batch_id)
        current = _as_utc(now or datetime.now(UTC))
        attempt_count = entry.attempt_count + 1
        delay = min(_INITIAL_RETRY_SECONDS * (2 ** (attempt_count - 1)), _MAX_RETRY_SECONDS)
        retry = OutboxEntry(
            batch_id=entry.batch_id,
            tenant_id=entry.tenant_id,
            device_id=entry.device_id,
            collection_level=entry.collection_level,
            sequence=entry.sequence,
            event_count=entry.event_count,
            sha256=entry.sha256,
            compressed_bytes=entry.compressed_bytes,
            created_at=entry.created_at,
            next_attempt_at=current + timedelta(seconds=delay),
            attempt_count=attempt_count,
            payload_path=entry.payload_path,
        )
        self._write_entry(retry)
        return retry

    def acknowledge(self, batch_id: str) -> None:
        entry = self._load(batch_id)
        self._metadata_path(entry.batch_id).unlink(missing_ok=True)
        entry.payload_path.unlink(missing_ok=True)

    def quarantine(self, batch_id: str, *, reason: str) -> None:
        """Remove an unsafe batch from retry circulation without retaining raw details."""
        del reason
        entry = self._load(batch_id)
        self._rejected_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = self._metadata_path(entry.batch_id)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["state"] = "security_rejected"
        metadata["security_error_code"] = "unsafe_trace_payload"
        self._atomic_write_bytes(
            metadata_path,
            json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8"),
        )
        entry.payload_path.unlink(missing_ok=True)
        os.replace(metadata_path, self._rejected_dir / metadata_path.name)

    def _load(self, batch_id: str) -> OutboxEntry:
        self._validate_batch_id(batch_id)
        metadata_path = self._metadata_path(batch_id)
        if not metadata_path.exists():
            raise KeyError(f"unknown outbox batch: {batch_id}")
        return self._read_entry(metadata_path)

    def _payload_path(self, batch_id: str) -> Path:
        return self._pending_dir / f"{batch_id}.jsonl.gz"

    def _metadata_path(self, batch_id: str) -> Path:
        return self._pending_dir / f"{batch_id}.json"

    @staticmethod
    def _validate_batch_id(batch_id: str) -> None:
        if not _SAFE_BATCH_ID.fullmatch(batch_id):
            raise ValueError("batch_id is not a safe filename")

    @staticmethod
    def _is_metadata_path(path: Path) -> bool:
        return _SAFE_BATCH_ID.fullmatch(path.stem) is not None

    def _write_entry(self, entry: OutboxEntry) -> None:
        data = {
            "batch_id": entry.batch_id,
            "tenant_id": entry.tenant_id,
            "device_id": entry.device_id,
            "collection_level": entry.collection_level,
            "sequence": entry.sequence,
            "event_count": entry.event_count,
            "sha256": entry.sha256,
            "compressed_bytes": entry.compressed_bytes,
            "created_at": _format_utc(entry.created_at),
            "next_attempt_at": _format_utc(entry.next_attempt_at),
            "attempt_count": entry.attempt_count,
        }
        self._atomic_write_bytes(
            self._metadata_path(entry.batch_id),
            json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8"),
        )

    def _read_entry(self, metadata_path: Path) -> OutboxEntry:
        try:
            data = json.loads(metadata_path.read_text(encoding="utf-8"))
            batch_id = str(data["batch_id"])
            self._validate_batch_id(batch_id)
            payload_path = self._payload_path(batch_id)
            if not payload_path.is_file():
                raise ValueError("missing outbox payload")
            return OutboxEntry(
                batch_id=batch_id,
                tenant_id=str(data["tenant_id"]),
                device_id=str(data["device_id"]),
                collection_level=str(data["collection_level"]),
                sequence=int(data["sequence"]),
                event_count=int(data["event_count"]),
                sha256=str(data["sha256"]),
                compressed_bytes=int(data["compressed_bytes"]),
                created_at=_parse_utc(str(data["created_at"])),
                next_attempt_at=_parse_utc(str(data["next_attempt_at"])),
                attempt_count=int(data["attempt_count"]),
                payload_path=payload_path,
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid outbox metadata: {metadata_path.name}") from exc

    @staticmethod
    def _atomic_write_bytes(path: Path, data: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        try:
            with temporary.open("wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _format_utc(value: datetime) -> str:
    return _as_utc(value).isoformat().replace("+00:00", "Z")


def _parse_utc(value: str) -> datetime:
    return _as_utc(datetime.fromisoformat(value.replace("Z", "+00:00")))
