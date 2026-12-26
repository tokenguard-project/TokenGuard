"""OTel raw telemetry schemas — DTOs for raw span / log / metric ingestion.

Two layers:
- Decoded*: OTLP protobuf decoder output (in-memory, before persistence).
- RawOtel*: persisted DB models (already mapped + identity assigned).
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

# ── Span classification ──


class SpanClass(str, Enum):
    LLM = "llm"
    TOOL = "tool"
    EXEC = "exec"
    SESSION = "session"
    CONTEXT = "context"
    LIFECYCLE = "lifecycle"
    LOG = "log"
    UNKNOWN = "unknown"


class SpanClassification(BaseModel):
    span_id: str
    class_label: SpanClass = SpanClass.UNKNOWN
    confidence: float = 1.0
    reason: str = ""


# ── OTLP decoder output schemas (in-memory, pre-persistence) ──


class DecodedSpan(BaseModel):
    """A single decoded OTel span from protobuf, before DB persistence."""

    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    name: str
    kind: int = 1
    start_time_unix_nano: int = 0
    end_time_unix_nano: int = 0
    status_code: int = 0
    status_message: str = ""
    resource_attributes: dict[str, Any] = Field(default_factory=dict)
    scope_name: str = ""
    attributes: dict[str, Any] = Field(default_factory=dict)
    dropped_attributes_count: int = 0
    events: list[dict[str, Any]] = Field(default_factory=list)


class DecodedLogRecord(BaseModel):
    """A single decoded OTel log record from protobuf, before DB persistence."""

    trace_id: str | None = None
    span_id: str | None = None
    event_id: str | None = None
    event_sequence: int | None = None
    session_id: str | None = None
    body: str | None = None
    body_json: dict[str, Any] | None = None
    severity_text: str | None = None
    severity_number: int | None = None
    time_unix_nano: int = 0
    observed_time_unix_nano: int = 0
    resource_attributes: dict[str, Any] = Field(default_factory=dict)
    scope_name: str = ""
    attributes: dict[str, Any] = Field(default_factory=dict)


class DecodedMetricPoint(BaseModel):
    """A single decoded OTel metric data point from protobuf, before DB persistence."""

    metric_name: str
    metric_description: str = ""
    metric_unit: str = ""
    data_type: str = "gauge"
    value: int | float | None = None
    count: int | None = None
    sum: float | None = None
    start_time_unix_nano: int = 0
    time_unix_nano: int = 0
    resource_attributes: dict[str, Any] = Field(default_factory=dict)
    scope_name: str = ""
    attributes: dict[str, Any] = Field(default_factory=dict)
    session_id: str | None = None


# ── Raw telemetry DTOs (persisted) ──


# ── Raw telemetry DTOs ──

class OtelIngestionCheckpoint(BaseModel):
    id: str
    signal_type: str
    last_received_at: datetime | None = None
    last_processed_raw_id: str | None = None
    mapper_version: str | None = None
    processed_count: int = 0
    dropped_count: int = 0
    decode_error_count: int = 0
    status: str = "idle"
    error_message: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None

    model_config = {"from_attributes": True}


# ── Receiver health / status DTOs ──

class ReceiverHealth(BaseModel):
    status: Literal["disconnected", "connected", "error"] = "disconnected"
    last_received_at: datetime | None = None
    last_trace_received_at: datetime | None = None
    last_log_received_at: datetime | None = None
    last_metric_received_at: datetime | None = None
    ingested_span_count: int = 0
    ingested_log_count: int = 0
    ingested_metric_count: int = 0
    decode_error_count: int = 0
