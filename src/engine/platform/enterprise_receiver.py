"""Low-privilege storage core for the enterprise HTTPS Trace receiver.

This module has no SSH, database, UI, or client-side credential concerns.
It validates a redacted gzip JSONL batch before persistence, then derives the
archive path solely from server time and the peer address supplied by the HTTP
layer.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import ipaddress
import json
import os
import re
import tempfile
import time
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.engine.platform.enterprise_trace import (
    TRACE_SCHEMA_VERSION,
    TraceBatchSafetyError,
    prepare_trace_payload_for_upload,
)

_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_SAFE_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_COLLECTION_LEVELS = frozenset({"structured", "full"})
_LOCK_STALE_SECONDS = 30.0
_LOCK_WAIT_SECONDS = 5.0


class TraceReceiverAuthenticationError(PermissionError):
    """The device credential is not authorized for the claimed tenant/device."""


class TraceReceiverConflictError(RuntimeError):
    """A batch ID was already received with different immutable content."""


class TraceReceiverValidationError(ValueError):
    """The incoming body is invalid or exceeds a receiver safety boundary."""


@dataclass(frozen=True)
class TraceReceipt:
    """Metadata-only acknowledgement used by the HTTP adapter."""

    status: str
    batch_id: str
    data_path: Path
    manifest_path: Path


class TraceReceiver:
    """Persist an authenticated batch exactly once without trusting client facts."""

    def __init__(
        self,
        root: Path,
        *,
        credential_verifier: Callable[[str, str, str], bool],
        max_compressed_bytes: int,
        max_uncompressed_bytes: int,
    ) -> None:
        if max_compressed_bytes < 1 or max_uncompressed_bytes < 1:
            raise ValueError("trace receiver size limits must be positive")
        self._root = Path(root)
        self._credential_verifier = credential_verifier
        self._max_compressed_bytes = max_compressed_bytes
        self._max_uncompressed_bytes = max_uncompressed_bytes

    @property
    def max_compressed_bytes(self) -> int:
        """Maximum request bytes accepted before decompression or parsing."""
        return self._max_compressed_bytes

    def authenticate_identity(self, tenant_id: str, device_id: str, credential: str) -> None:
        """Authenticate header identity before an HTTP adapter reads the request body."""
        safe_tenant = _require_identifier("tenant_id", tenant_id)
        safe_device = _require_identifier("device_id", device_id)
        if not credential or not self._credential_verifier(safe_tenant, safe_device, credential):
            raise TraceReceiverAuthenticationError("trace device credential is not authorized")

    def accept(
        self,
        payload: bytes,
        *,
        credential: str,
        peer_ip: str,
        received_at: datetime | None = None,
        client_version: str | None = None,
        plugin_version: str | None = None,
    ) -> TraceReceipt:
        """Validate and archive one batch, using only server-derived archive facts."""
        if len(payload) > self._max_compressed_bytes:
            raise TraceReceiverValidationError("trace payload exceeds compressed size limit")
        header, event_count, session_short_id = self._validate_payload(payload)
        tenant_id = _require_identifier("tenant_id", header.get("tenant_id"))
        device_id = _require_identifier("device_id", header.get("device_id"))
        batch_id = _require_identifier("batch_id", header.get("batch_id"))
        collection_level = _require_collection_level(header.get("collection_level"))
        sequence = _require_sequence(header.get("sequence"))
        self.authenticate_identity(tenant_id, device_id, credential)

        source_ip = _normalize_ip(peer_ip)
        server_time = _as_utc(received_at or datetime.now(UTC))
        payload_sha256 = hashlib.sha256(payload).hexdigest()
        receipt_path = self._receipt_path(tenant_id, device_id, batch_id)
        lock_path = receipt_path.with_suffix(".lock")
        with _exclusive_path_lock(lock_path):
            existing = self._read_existing_receipt(receipt_path, payload_sha256)
            if existing is not None:
                return existing

            filename = _build_filename(
                tenant_id=tenant_id,
                device_id=device_id,
                source_ip=source_ip,
                server_time=server_time,
                session_short_id=session_short_id,
                sequence=sequence,
            )
            data_dir = (
                self._root
                / "data"
                / server_time.strftime("%Y")
                / server_time.strftime("%m")
                / server_time.strftime("%d")
            )
            data_path = data_dir / filename
            manifest_path = data_dir / f"{filename}.manifest"
            manifest = {
                "batch_id": batch_id,
                "client_version": _safe_version(client_version),
                "collection_level": collection_level,
                "compressed_bytes": len(payload),
                "device_id": device_id,
                "event_count": event_count,
                "plugin_version": _safe_version(plugin_version),
                "received_at": _format_utc(server_time),
                "schema_version": TRACE_SCHEMA_VERSION,
                "sha256": payload_sha256,
                "source_ip": source_ip,
                "tenant_id": tenant_id,
            }
            self._atomic_write(data_path, payload)
            self._atomic_write(
                manifest_path,
                json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode(
                    "utf-8"
                ),
            )
            receipt = {
                "data_relative_path": str(data_path.relative_to(self._root)),
                "manifest_relative_path": str(manifest_path.relative_to(self._root)),
                "sha256": payload_sha256,
            }
            self._atomic_write(
                receipt_path,
                json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode(
                    "utf-8"
                ),
            )
            return TraceReceipt("stored", batch_id, data_path, manifest_path)

    def _validate_payload(self, payload: bytes) -> tuple[Mapping[str, Any], int, str]:
        try:
            prepare_trace_payload_for_upload(
                payload,
                expected_sha256=None,
                max_uncompressed_bytes=self._max_uncompressed_bytes,
            )
            rows = _read_bounded_jsonl(payload, self._max_uncompressed_bytes)
        except TraceBatchSafetyError as exc:
            raise TraceReceiverValidationError("trace payload failed safety validation") from exc
        header = rows[0]
        if header.get("record_type") != "batch_header":
            raise TraceReceiverValidationError("trace payload has no batch header")
        if header.get("schema_version") != TRACE_SCHEMA_VERSION:
            raise TraceReceiverValidationError("trace payload has an unsupported schema")
        events = rows[1:]
        if not events or any(row.get("record_type") != "event" for row in events):
            raise TraceReceiverValidationError("trace payload has no valid event records")
        session_short_id = _safe_session_identifier(events[0].get("session_id"))
        if not session_short_id:
            raise TraceReceiverValidationError("trace payload has no usable session identifier")
        return header, len(events), session_short_id

    def _receipt_path(self, tenant_id: str, device_id: str, batch_id: str) -> Path:
        stable_key = f"{tenant_id}\x00{device_id}\x00{batch_id}".encode()
        return self._root / "receipts" / f"{hashlib.sha256(stable_key).hexdigest()}.json"

    def _read_existing_receipt(
        self, receipt_path: Path, payload_sha256: str
    ) -> TraceReceipt | None:
        if not receipt_path.exists():
            return None
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if receipt.get("sha256") != payload_sha256:
                raise TraceReceiverConflictError("trace batch ID was already received")
            data_path = _resolve_receipt_path(self._root, str(receipt["data_relative_path"]))
            manifest_path = _resolve_receipt_path(
                self._root, str(receipt["manifest_relative_path"])
            )
            if not data_path.is_file() or not manifest_path.is_file():
                raise TraceReceiverConflictError("trace receipt refers to incomplete storage")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            return TraceReceipt("duplicate", str(manifest["batch_id"]), data_path, manifest_path)
        except TraceReceiverConflictError:
            raise
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise TraceReceiverConflictError("trace receipt is invalid") from exc

    @staticmethod
    def _atomic_write(path: Path, contents: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(prefix=".trace-", dir=path.parent)
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(contents)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, path)
        finally:
            temporary_path.unlink(missing_ok=True)


@contextmanager
def _exclusive_path_lock(lock_path: Path):
    """Serialize one batch receipt across threads and receiver processes."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + _LOCK_WAIT_SECONDS
    descriptor: int | None = None
    while descriptor is None:
        try:
            descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                stale = time.time() - lock_path.stat().st_mtime > _LOCK_STALE_SECONDS
            except FileNotFoundError:
                continue
            if stale:
                lock_path.unlink(missing_ok=True)
                continue
            if time.monotonic() >= deadline:
                raise TraceReceiverConflictError("trace batch receipt is busy")
            time.sleep(0.01)
    try:
        os.write(descriptor, str(os.getpid()).encode("ascii"))
        os.close(descriptor)
        descriptor = None
        yield
    finally:
        if descriptor is not None:
            os.close(descriptor)
        lock_path.unlink(missing_ok=True)


def _read_bounded_jsonl(payload: bytes, limit: int) -> list[Mapping[str, Any]]:
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(payload), mode="rb") as archive:
            raw = archive.read(limit + 1)
        if len(raw) > limit:
            raise TraceReceiverValidationError("trace payload exceeds uncompressed size limit")
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TraceReceiverValidationError("trace payload is not valid gzip JSONL") from exc
    if len(rows) < 2 or any(not isinstance(row, Mapping) for row in rows):
        raise TraceReceiverValidationError("trace payload is not valid JSONL records")
    return rows


def _require_identifier(field: str, value: object) -> str:
    normalized = str(value or "")
    if not _SAFE_IDENTIFIER.fullmatch(normalized):
        raise TraceReceiverValidationError(f"trace {field} is invalid")
    return normalized


def _require_collection_level(value: object) -> str:
    normalized = str(value or "")
    if normalized not in _COLLECTION_LEVELS:
        raise TraceReceiverValidationError("trace collection level is invalid")
    return normalized


def _require_sequence(value: object) -> int:
    if isinstance(value, bool):
        raise TraceReceiverValidationError("trace sequence is invalid")
    try:
        sequence = int(value)
    except (TypeError, ValueError) as exc:
        raise TraceReceiverValidationError("trace sequence is invalid") from exc
    if sequence < 0:
        raise TraceReceiverValidationError("trace sequence is invalid")
    return sequence


def _normalize_ip(value: str) -> str:
    try:
        return str(ipaddress.ip_address(value))
    except ValueError as exc:
        raise TraceReceiverValidationError("trace source address is invalid") from exc


def _safe_session_identifier(value: object) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value or "").strip())
    return normalized.strip(".-")[:80]


def _build_filename(
    *,
    tenant_id: str,
    device_id: str,
    source_ip: str,
    server_time: datetime,
    session_short_id: str,
    sequence: int,
) -> str:
    source_component = source_ip.replace(":", "-")
    return (
        f"tokenreduce-trace-v1__tenant-{_archive_identifier(tenant_id)}"
        f"__device-{_archive_identifier(device_id)}"
        f"__src-{source_component}__utc-{server_time.strftime('%Y%m%dT%H%M%SZ')}"
        f"__session-{_archive_identifier(session_short_id)}__seq-{sequence:06d}.jsonl.gz"
    )


def _archive_identifier(value: str) -> str:
    """Keep filenames portable while the manifest retains the complete identifier."""
    if len(value) <= 12:
        return value
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def _safe_version(value: str | None) -> str:
    normalized = str(value or "unknown")
    return normalized if _SAFE_VERSION.fullmatch(normalized) else "unknown"


def _resolve_receipt_path(root: Path, relative_path: str) -> Path:
    candidate = (root / relative_path).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise TraceReceiverConflictError("trace receipt path escaped storage root") from exc
    return candidate


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _format_utc(value: datetime) -> str:
    return _as_utc(value).isoformat().replace("+00:00", "Z")
