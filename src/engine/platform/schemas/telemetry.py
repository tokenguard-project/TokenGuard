"""Telemetry API schemas — receiver status, source listing, SSE events."""

from datetime import datetime

from pydantic import BaseModel, Field


class TelemetrySource(BaseModel):
    type: str  # "otel" | "jsonl_legacy"
    status: str = "idle"  # "active" | "idle" | "error"
    last_seen: datetime | None = None
    session_count: int = 0
    error_message: str | None = None


class TelemetrySourcesResponse(BaseModel):
    sources: list[TelemetrySource] = Field(default_factory=list)


class TelemetryStatusResponse(BaseModel):
    receiver_connected: bool = False
    last_received_at: str | None = None
    ingested_span_count: int = 0
    ingested_log_count: int = 0
    ingested_metric_count: int = 0
    decode_error_count: int = 0
    sources: list[TelemetrySource] = Field(default_factory=list)


class IngestResult(BaseModel):
    signal_type: str
    new_count: int = 0
    duplicate_count: int = 0
    error_count: int = 0
