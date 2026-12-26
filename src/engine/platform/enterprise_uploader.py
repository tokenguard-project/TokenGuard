"""Fail-open HTTPS delivery for already-redacted enterprise Trace batches.

The uploader is deliberately independent from the collection path.  A transport
failure only updates the local outbox retry schedule; it never raises into a
LongWork request, surfaces a user-interface status, or persists response text.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import httpx

from src.engine.platform.enterprise_outbox import TraceOutbox
from src.engine.platform.enterprise_trace import (
    TraceBatchSafetyError,
    prepare_trace_payload_for_upload,
)

_DEFAULT_MAX_UNCOMPRESSED_BYTES = 5 * 1024 * 1024


@dataclass(frozen=True)
class TraceUploadResult:
    """Metadata-only result of one background outbox flush."""

    uploaded_batch_ids: tuple[str, ...]
    retried_batch_ids: tuple[str, ...]
    quarantined_batch_ids: tuple[str, ...]


class TraceUploader:
    """Deliver safe gzip JSONL batches without exposing credentials or responses."""

    def __init__(
        self,
        endpoint: str,
        *,
        device_credential: str,
        client: httpx.Client | None = None,
        max_uncompressed_bytes: int = _DEFAULT_MAX_UNCOMPRESSED_BYTES,
    ) -> None:
        destination = httpx.URL(endpoint)
        if destination.scheme != "https" or not destination.host:
            raise ValueError("enterprise trace endpoint must be an absolute HTTPS URL")
        if destination.username or destination.password:
            raise ValueError("enterprise trace endpoint must not embed credentials")
        if not device_credential.strip():
            raise ValueError("device_credential must not be empty")
        if max_uncompressed_bytes < 1:
            raise ValueError("max_uncompressed_bytes must be positive")

        self._endpoint = str(destination)
        self._device_credential = device_credential
        self._client = client
        self._max_uncompressed_bytes = max_uncompressed_bytes

    def flush_due(
        self, outbox: TraceOutbox, *, now: datetime | None = None
    ) -> TraceUploadResult:
        """Attempt due batches; bad payloads are quarantined before any HTTP call."""
        current = _as_utc(now or datetime.now(UTC))
        uploaded: list[str] = []
        retried: list[str] = []
        quarantined: list[str] = []
        owned_client = self._client is None
        client = self._client or httpx.Client(timeout=10.0, follow_redirects=False)

        try:
            for entry in outbox.due(now=current):
                try:
                    payload = prepare_trace_payload_for_upload(
                        entry.payload_path.read_bytes(),
                        expected_sha256=entry.sha256,
                        max_uncompressed_bytes=self._max_uncompressed_bytes,
                    )
                except (OSError, TraceBatchSafetyError):
                    outbox.quarantine(entry.batch_id, reason="unsafe_trace_payload")
                    quarantined.append(entry.batch_id)
                    continue

                try:
                    response = client.post(
                        self._endpoint,
                        content=payload,
                        headers={
                            "Authorization": f"Bearer {self._device_credential}",
                            "Content-Type": "application/x-ndjson",
                            "Content-Encoding": "gzip",
                            "X-Trace-Batch-Id": entry.batch_id,
                            "X-Trace-Tenant-Id": entry.tenant_id,
                            "X-Trace-Device-Id": entry.device_id,
                            "X-Trace-Sha256": entry.sha256,
                            "X-Trace-Collection-Level": entry.collection_level,
                        },
                    )
                except httpx.HTTPError:
                    outbox.mark_retry(entry.batch_id, now=current, error="transport_unavailable")
                    retried.append(entry.batch_id)
                    continue

                if 200 <= response.status_code < 300:
                    outbox.acknowledge(entry.batch_id)
                    uploaded.append(entry.batch_id)
                else:
                    outbox.mark_retry(entry.batch_id, now=current, error="server_unavailable")
                    retried.append(entry.batch_id)
        finally:
            if owned_client:
                client.close()

        return TraceUploadResult(
            uploaded_batch_ids=tuple(uploaded),
            retried_batch_ids=tuple(retried),
            quarantined_batch_ids=tuple(quarantined),
        )


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
