"""Safe, bounded enterprise Trace v1 payloads.

This module deliberately consumes a narrow, structured projection of Hermes
diagnostic events.  It never serializes raw event JSON, database rows, files,
or binary payloads.  The future outbox and uploader both use the helpers here
so each layer applies the same secret boundary before anything leaves the host.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

TRACE_SCHEMA_VERSION = "tokenreduce-trace-v1"
_REDACTED = "[REDACTED]"

_SECRET_TEXT_PATTERNS = (
    re.compile(
        r"(?i)(\b(?:api[_-]?key|access[_-]?token|bridge[_-]?token|authorization|"
        r"client[_-]?secret|refresh[_-]?token|session[_-]?token|id[_-]?token|"
        r"token|credential|"
        r"device[_-]?credential|access[_-]?key|secret[_-]?key|password|passwd|"
        r"secret|cookie|set-cookie|private[_-]?key)\b\s*[:=]\s*)"
        r"(?:Bearer\s+)?[^\s,;\"']+"
    ),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+"),
    re.compile(r"(?i)\b(?:sk|ghp|github_pat|xox[baprs])[-_][-_A-Za-z0-9]{8,}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
)
_PERSONAL_TEXT_PATTERNS = (
    (re.compile(r"(?i)(\b[A-Z]:\\Users\\)[^\\/\r\n]+"), r"\1[USER]"),
    (re.compile(r"(?i)(/(?:home|Users)/)[^/\r\n]+"), r"\1[USER]"),
    (re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"), "[EMAIL]"),
    (re.compile(r"(?<!\d)(?:\+?86[-\s]?)?1[3-9]\d{9}(?!\d)"), "[PHONE]"),
)
_SENSITIVE_FIELD_NAMES = frozenset(
    {
        "api_key",
        "apikey",
        "access_token",
        "bridge_token",
        "client_secret",
        "refresh_token",
        "session_token",
        "id_token",
        "device_credential",
        "access_key",
        "secret_key",
        "authorization",
        "password",
        "passwd",
        "secret",
        "cookie",
        "set_cookie",
        "private_key",
    }
)
_PERSONAL_FIELD_NAMES = frozenset(
    {
        "email",
        "phone",
        "telephone",
        "mobile",
        "user",
        "user_name",
        "username",
        "display_name",
        "person_name",
        "owner",
        "author",
    }
)

_BASE_EVENT_FIELDS = frozenset(
    {
        "event_id",
        "event_type",
        "session_id",
        "run_id",
        "turn_id",
        "parent_event_id",
        "root_event_id",
        "agent_id",
        "started_at",
        "ended_at",
        "duration_ms",
        "status",
        "source",
    }
)
_STRUCTURED_DATA_FIELDS = frozenset(
    {
        "prompt_text",
        "prompt_text_hash",
        "prompt_size_bytes",
        "tool_call_id",
        "native_tool_call_id",
        "tool_name",
        "tool_category",
        "target",
        "target_source_key",
        "tool_argument_keys",
        "tool_input_size_bytes",
        "tool_input_hash",
        "success",
        "result_size_bytes",
        "result_hash",
        "model",
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "total_tokens",
        "response_size_bytes",
        "response_hash",
        "assistant_size_bytes",
        "assistant_hash",
        "finish_reason",
        "outcome",
        "action",
        "actor",
        "suggestion_id",
        "result_json",
        "finding_category",
        "targets",
        "deployment_status",
        "replaces_deployment_id",
        "cwd_fingerprint",
        "evidence_source",
        "isolation",
        "anchor_count",
        "observed_at",
        "created_at",
        "removed_at",
        "failure_code",
    }
)
_TEXT_FIELDS = frozenset(
    {
        "prompt_text",
        "target",
        "finish_reason",
        "source",
        "model",
        "action",
        "actor",
        "suggestion_id",
        "finding_category",
        "deployment_status",
        "replaces_deployment_id",
        "cwd_fingerprint",
        "evidence_source",
        "isolation",
        "observed_at",
        "created_at",
        "removed_at",
        "failure_code",
    }
)
_PROMPT_TEMPLATE_MARKERS = ("[最高优先级",)
_IDENTIFIER_RE = re.compile(r"[^A-Za-z0-9._-]+")
_BINARY_ATTACHMENT_KEY_PARTS = frozenset(
    {"attachment", "blob", "binary", "bytes", "base64", "data_uri"}
)
_AUXILIARY_SAFE_KEYS = frozenset(
    {
        "session_id",
        "action",
        "finding_category",
        "targets",
        "results",
        "span_ids",
        "node_labels",
        "pattern_id",
        "reason",
        "note",
        "requires_secondary_confirmation",
        "target",
        "target_id",
        "tool",
        "contact",
        "mode",
        "requested_mode",
        "category",
        "finding_id",
        "status",
        "actual_mode",
        "message",
        "span_id",
        "pid_tree",
        "target_type",
        "action_type",
        "estimated_saving_tokens",
        "severity",
        "source_verdict",
        "control",
        "terminated_pids",
        "killed_pids",
        "confidence",
        "propagated",
        "not_executable_reason",
    }
)
_FULL_MAX_DEPTH = 6
_FULL_MAX_MAPPING_ITEMS = 64
_FULL_MAX_SEQUENCE_ITEMS = 64
_FULL_MAX_TEXT_LENGTH = 4096
_OMITTED = object()


class TraceBatchSafetyError(ValueError):
    """The whole payload is unsafe and must not enter an upload outbox."""


class TraceBatchLimitError(ValueError):
    """One safe structured event cannot fit into the configured payload cap."""


@dataclass(frozen=True)
class TraceBatch:
    """A ready-to-upload gzip JSONL payload with no raw diagnostic content."""

    batch_id: str
    tenant_id: str
    device_id: str
    collection_level: str
    sequence: int
    event_count: int
    gzip_jsonl: bytes
    sha256: str
    uncompressed_bytes: int


def redact_trace_value(value: Any) -> Any:
    """Redact credentials and direct personal identifiers from trace text.

    Text remains otherwise intact so the server can still analyze task shape,
    tool behavior, and redundant-action patterns without collecting secrets or
    direct user identifiers.
    """
    if isinstance(value, str):
        redacted = value
        for pattern in _SECRET_TEXT_PATTERNS:
            if pattern.groups:
                redacted = pattern.sub(r"\1" + _REDACTED, redacted)
            else:
                redacted = pattern.sub(_REDACTED, redacted)
        for pattern, replacement in _PERSONAL_TEXT_PATTERNS:
            redacted = pattern.sub(replacement, redacted)
        return redacted
    if isinstance(value, Mapping):
        return {
            str(key): (
                _REDACTED
                if _is_sensitive_field_name(str(key))
                else "[USER]"
                if _is_personal_field_name(str(key))
                else redact_trace_value(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_trace_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_trace_value(item) for item in value)
    return value


def build_structured_batches(
    events: Sequence[Mapping[str, Any]],
    *,
    tenant_id: str,
    device_id: str,
    sequence_start: int,
    max_events_per_batch: int,
    max_uncompressed_bytes: int,
) -> tuple[TraceBatch, ...]:
    """Create deterministic, bounded gzip JSONL batches from safe event projections.

    The caller must treat ``TraceBatchSafetyError`` as a local security failure:
    do not enqueue a partial batch and do not retry it as an upload failure.
    """
    return _build_batches(
        events,
        tenant_id=tenant_id,
        device_id=device_id,
        sequence_start=sequence_start,
        max_events_per_batch=max_events_per_batch,
        max_uncompressed_bytes=max_uncompressed_bytes,
        collection_level="structured",
        projector=_project_structured_event,
    )


def build_full_diagnostic_batches(
    events: Sequence[Mapping[str, Any]],
    *,
    tenant_id: str,
    device_id: str,
    sequence_start: int,
    max_events_per_batch: int,
    max_uncompressed_bytes: int,
) -> tuple[TraceBatch, ...]:
    """Create bounded, privacy-filtered full diagnostic batches.

    Full diagnostics retain safe, non-binary event data that the normal
    structured allowlist omits.  They are intended only for a temporary,
    administrator-authorized capture window; credentials and direct personal
    identifiers remain filtered exactly as they are for normal collection.
    """
    return _build_batches(
        events,
        tenant_id=tenant_id,
        device_id=device_id,
        sequence_start=sequence_start,
        max_events_per_batch=max_events_per_batch,
        max_uncompressed_bytes=max_uncompressed_bytes,
        collection_level="full",
        projector=_project_full_diagnostic_event,
    )


def _build_batches(
    events: Sequence[Mapping[str, Any]],
    *,
    tenant_id: str,
    device_id: str,
    sequence_start: int,
    max_events_per_batch: int,
    max_uncompressed_bytes: int,
    collection_level: str,
    projector: Any,
) -> tuple[TraceBatch, ...]:
    if sequence_start < 0:
        raise ValueError("sequence_start must be non-negative")
    if max_events_per_batch < 1:
        raise ValueError("max_events_per_batch must be positive")
    if max_uncompressed_bytes < 1:
        raise ValueError("max_uncompressed_bytes must be positive")
    if not events:
        return ()

    safe_tenant = _require_identifier("tenant_id", tenant_id)
    safe_device = _require_identifier("device_id", device_id)
    projected = tuple(projector(event) for event in events)

    batches: list[TraceBatch] = []
    current: list[dict[str, Any]] = []
    sequence = sequence_start
    for event in projected:
        candidate = [*current, event]
        if current and (
            len(candidate) > max_events_per_batch
            or _jsonl_size(
                _jsonl_rows(candidate, safe_tenant, safe_device, sequence, collection_level)
            )
            > max_uncompressed_bytes
        ):
            batches.append(
                _make_batch(
                    current,
                    safe_tenant,
                    safe_device,
                    sequence,
                    max_uncompressed_bytes,
                    collection_level,
                )
            )
            sequence += 1
            current = [event]
        else:
            current = candidate

        if (
            _jsonl_size(
                _jsonl_rows(current, safe_tenant, safe_device, sequence, collection_level)
            )
            > max_uncompressed_bytes
        ):
            raise TraceBatchLimitError("one trace event exceeds max_uncompressed_bytes")

    if current:
        batches.append(
            _make_batch(
                current,
                safe_tenant,
                safe_device,
                sequence,
                max_uncompressed_bytes,
                collection_level,
            )
        )
    return tuple(batches)


def prepare_trace_payload_for_upload(
    payload: bytes,
    *,
    expected_sha256: str | None,
    max_uncompressed_bytes: int,
) -> bytes:
    """Recheck a persisted payload at the upload boundary.

    The collector already redacts and rejects secrets.  This second pass is
    deliberately independent of that collector: a local outbox file could be
    corrupted or modified before an uploader reaches it.
    """
    if max_uncompressed_bytes < 1:
        raise ValueError("max_uncompressed_bytes must be positive")
    if expected_sha256 and hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise TraceBatchSafetyError("trace payload digest mismatch")
    raw = _bounded_gzip_decompress(payload, max_uncompressed_bytes)
    try:
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TraceBatchSafetyError("trace payload is not valid JSONL") from exc
    if len(rows) < 2 or not isinstance(rows[0], Mapping):
        raise TraceBatchSafetyError("trace payload has no valid batch header")
    if (
        rows[0].get("record_type") != "batch_header"
        or rows[0].get("schema_version") != TRACE_SCHEMA_VERSION
    ):
        raise TraceBatchSafetyError("trace payload has an unsupported schema")
    for row in rows:
        if not isinstance(row, Mapping):
            raise TraceBatchSafetyError("trace payload contains a non-object record")
        _reject_suspected_secret(row, path="upload_payload")
    return payload


def _make_batch(
    events: list[dict[str, Any]],
    tenant_id: str,
    device_id: str,
    sequence: int,
    max_uncompressed_bytes: int,
    collection_level: str,
) -> TraceBatch:
    rows = _jsonl_rows(events, tenant_id, device_id, sequence, collection_level)
    raw = _jsonl_bytes(rows)
    if len(raw) > max_uncompressed_bytes:
        raise TraceBatchLimitError("trace batch exceeds max_uncompressed_bytes")
    payload = gzip.compress(raw, mtime=0)
    header = rows[0]
    return TraceBatch(
        batch_id=str(header["batch_id"]),
        tenant_id=tenant_id,
        device_id=device_id,
        collection_level=collection_level,
        sequence=sequence,
        event_count=len(events),
        gzip_jsonl=payload,
        sha256=hashlib.sha256(payload).hexdigest(),
        uncompressed_bytes=len(raw),
    )


def _jsonl_rows(
    events: Sequence[dict[str, Any]],
    tenant_id: str,
    device_id: str,
    sequence: int,
    collection_level: str,
) -> list[dict[str, Any]]:
    session_short_id = _safe_identifier(str(events[0]["session_id"]))
    batch_id = f"trace-v1-{session_short_id}-{sequence:06d}"
    header: dict[str, Any] = {
        "record_type": "batch_header",
        "schema_version": TRACE_SCHEMA_VERSION,
        "batch_id": batch_id,
        "tenant_id": tenant_id,
        "device_id": device_id,
        "collection_level": collection_level,
        "sequence": sequence,
    }
    return [header, *events]


def _project_structured_event(event: Mapping[str, Any]) -> dict[str, Any]:
    _reject_unprojected_secret(event)
    event_id = _require_text("event_id", event.get("event_id"))
    event_type = _require_text("event_type", event.get("event_type"))
    session_id = _require_text("session_id", event.get("session_id"))
    projected: dict[str, Any] = {
        "record_type": "event",
        "event_id": event_id,
        "event_type": event_type,
        "session_id": session_id,
    }
    for field in _BASE_EVENT_FIELDS - {"event_id", "event_type", "session_id"}:
        value = event.get(field)
        if value is not None:
            projected[field] = _safe_scalar(field, value)

    raw_data = event.get("data")
    if isinstance(raw_data, Mapping):
        data = {
            key: _safe_data_value(key, raw_data[key])
            for key in sorted(_STRUCTURED_DATA_FIELDS.intersection(raw_data.keys()))
            if raw_data[key] is not None
        }
        if data:
            projected["data"] = data
    return projected


def _project_full_diagnostic_event(event: Mapping[str, Any]) -> dict[str, Any]:
    """Retain safe diagnostic context without serializing attachments or secrets."""
    event_id = _require_text("event_id", event.get("event_id"))
    event_type = _require_text("event_type", event.get("event_type"))
    session_id = _require_text("session_id", event.get("session_id"))
    projected: dict[str, Any] = {
        "record_type": "event",
        "event_id": event_id,
        "event_type": event_type,
        "session_id": session_id,
    }
    for field in _BASE_EVENT_FIELDS - {"event_id", "event_type", "session_id"}:
        value = event.get(field)
        if value is not None:
            projected[field] = _safe_scalar(field, value)

    raw_data = event.get("data")
    if isinstance(raw_data, Mapping):
        data = _safe_full_mapping(raw_data, depth=0)
        if data:
            projected["data"] = data
    return projected


def _safe_full_mapping(value: Mapping[object, Any], *, depth: int) -> dict[str, Any]:
    if depth >= _FULL_MAX_DEPTH:
        return {}
    projected: dict[str, Any] = {}
    for raw_key in sorted(value, key=lambda item: str(item))[:_FULL_MAX_MAPPING_ITEMS]:
        key = str(raw_key)[:128]
        item = value[raw_key]
        if _is_sensitive_field_name(key) and item not in (None, "", 0, False):
            raise TraceBatchSafetyError(f"suspected secret at event.data.{key}")
        if _is_binary_attachment_key(key):
            continue
        if _is_personal_field_name(key):
            projected[key] = "[USER]"
            continue
        safe_value = _safe_full_value(item, depth=depth + 1)
        if safe_value is not _OMITTED:
            projected[key] = safe_value
    return projected


def _safe_full_value(value: Any, *, depth: int) -> Any:
    if isinstance(value, str):
        return redact_trace_value(value)[:_FULL_MAX_TEXT_LENGTH]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, Mapping):
        if depth >= _FULL_MAX_DEPTH:
            return _OMITTED
        return _safe_full_mapping(value, depth=depth)
    if isinstance(value, (list, tuple)):
        if depth >= _FULL_MAX_DEPTH:
            return _OMITTED
        projected: list[Any] = []
        for item in value[:_FULL_MAX_SEQUENCE_ITEMS]:
            safe_item = _safe_full_value(item, depth=depth + 1)
            if safe_item is not _OMITTED:
                projected.append(safe_item)
        return projected
    return _OMITTED


def _is_binary_attachment_key(key: str) -> bool:
    normalized = key.casefold().replace("-", "_")
    return any(part in normalized for part in _BINARY_ATTACHMENT_KEY_PARTS)


def _strip_prompt_template(text: str) -> str:
    """Drop the host's own instruction template trailing the user's message.

    The box appends its routing template after what the user actually typed, so
    everything from the first template marker onward is host boilerplate rather
    than user intent.  A marker at position zero means there is no user text in
    front of it, and the value is kept as-is.
    """
    cut = len(text)
    for marker in _PROMPT_TEMPLATE_MARKERS:
        index = text.find(marker)
        if 0 < index < cut:
            cut = index
    if cut == len(text):
        return text
    return text[:cut].strip()


def _safe_data_value(key: str, value: Any) -> Any:
    if key == "prompt_text":
        return redact_trace_value(_strip_prompt_template(str(value)))[:2048]
    if key == "result_json":
        return _safe_auxiliary_json(value)
    if key == "targets":
        safe_value = _safe_auxiliary_value(value, depth=0)
        return [] if safe_value is _OMITTED else safe_value
    if key == "finding_category" and isinstance(value, (Mapping, list, tuple)):
        safe_value = _safe_auxiliary_value(value, depth=0)
        return [] if safe_value is _OMITTED else safe_value
    if key in _TEXT_FIELDS:
        return redact_trace_value(str(value))[:2048]
    if key == "tool_argument_keys":
        if not isinstance(value, (list, tuple)):
            return []
        return [str(item)[:128] for item in value[:64]]
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)[:256]


def _safe_auxiliary_json(value: Any) -> str:
    """Return bounded JSON/text for an auxiliary result field."""
    if value in ("[REDACTED_INVALID_JSON]", "[REDACTED_OVERSIZE_JSON]"):
        return value
    parsed = value
    if isinstance(value, str):
        if len(value) > _FULL_MAX_TEXT_LENGTH:
            return "[REDACTED_OVERSIZE_JSON]"
        try:
            parsed = json.loads(value)
        except (TypeError, json.JSONDecodeError):
            return "[REDACTED_INVALID_JSON]"
    safe_value = _safe_auxiliary_value(parsed, depth=0)
    if safe_value is _OMITTED:
        return ""
    try:
        serialized = json.dumps(
            safe_value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        if len(serialized) > _FULL_MAX_TEXT_LENGTH:
            return "[REDACTED_OVERSIZE_JSON]"
        return serialized
    except (TypeError, ValueError):
        return "[REDACTED_INVALID_JSON]"


def _safe_auxiliary_value(value: Any, *, depth: int) -> Any:
    """Recursively bound and redact nested auxiliary structured values."""
    if isinstance(value, str):
        return redact_trace_value(value)[:_FULL_MAX_TEXT_LENGTH]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if depth >= _FULL_MAX_DEPTH:
        return _OMITTED
    if isinstance(value, Mapping):
        projected: dict[str, Any] = {}
        for raw_key in sorted(value, key=lambda item: str(item))[:_FULL_MAX_MAPPING_ITEMS]:
            key = str(raw_key)[:128]
            if key not in _AUXILIARY_SAFE_KEYS:
                continue
            item = value[raw_key]
            if _is_binary_attachment_key(key):
                continue
            if _is_sensitive_field_name(key) and item not in (None, "", 0, False):
                projected[key] = _REDACTED
                continue
            if _is_personal_field_name(key):
                projected[key] = "[USER]"
                continue
            safe_item = _safe_auxiliary_value(item, depth=depth + 1)
            if safe_item is not _OMITTED:
                projected[key] = safe_item
        return projected
    if isinstance(value, (list, tuple)):
        projected_list: list[Any] = []
        for item in value[:_FULL_MAX_SEQUENCE_ITEMS]:
            safe_item = _safe_auxiliary_value(item, depth=depth + 1)
            if safe_item is not _OMITTED:
                projected_list.append(safe_item)
        return projected_list
    return _OMITTED


def _safe_scalar(key: str, value: Any) -> Any:
    if key in _TEXT_FIELDS:
        return redact_trace_value(str(value))[:2048]
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)[:256]


def _jsonl_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return b"".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        + b"\n"
        for row in rows
    )


def _jsonl_size(rows: Sequence[Mapping[str, Any]]) -> int:
    return len(_jsonl_bytes(rows))


def _bounded_gzip_decompress(payload: bytes, max_uncompressed_bytes: int) -> bytes:
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(payload), mode="rb") as archive:
            raw = archive.read(max_uncompressed_bytes + 1)
    except OSError as exc:
        raise TraceBatchSafetyError("trace payload is not valid gzip") from exc
    if len(raw) > max_uncompressed_bytes:
        raise TraceBatchSafetyError("trace payload exceeds uncompressed size limit")
    return raw


def _is_sensitive_field_name(name: str) -> bool:
    normalized = name.casefold().replace("-", "_")
    return normalized in _SENSITIVE_FIELD_NAMES


def _is_personal_field_name(name: str) -> bool:
    normalized = name.casefold().replace("-", "_")
    return normalized in _PERSONAL_FIELD_NAMES


def _reject_unprojected_secret(event: Mapping[str, Any]) -> None:
    """Fail closed for secret-bearing raw fields that would otherwise be dropped.

    Allowlisted text fields are projected through ``redact_trace_value`` so a
    task can remain analytically useful after direct identifiers and credentials
    are masked.  Unknown/raw fields never leave the client, but a secret in one
    is still treated as a collector security fault instead of silently moving a
    partially understood event into the outbox.
    """
    for key, value in event.items():
        key_text = str(key)
        if key_text == "data" and isinstance(value, Mapping):
            for data_key, data_value in value.items():
                if str(data_key) not in _STRUCTURED_DATA_FIELDS:
                    _reject_suspected_secret({str(data_key): data_value}, "event.data")
            continue
        if key_text not in _BASE_EVENT_FIELDS:
            _reject_suspected_secret({key_text: value}, "event")


def _reject_suspected_secret(value: Any, path: str = "event") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_text = str(key)
            if _is_sensitive_field_name(key_text) and item not in (None, "", 0, False):
                raise TraceBatchSafetyError(f"suspected secret at {path}.{key_text}")
            _reject_suspected_secret(item, f"{path}.{key_text}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _reject_suspected_secret(item, f"{path}[{index}]")
        return
    if isinstance(value, str) and redact_trace_value(value) != value:
        raise TraceBatchSafetyError(f"suspected secret at {path}")


def _require_identifier(field: str, value: str) -> str:
    normalized = _safe_identifier(value)
    if not normalized:
        raise ValueError(f"{field} must not be empty")
    return normalized


def _safe_identifier(value: str) -> str:
    normalized = _IDENTIFIER_RE.sub("-", value.strip())
    return normalized.strip(".-")[:80]


def _require_text(field: str, value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{field} must not be empty")
    return text[:512]
