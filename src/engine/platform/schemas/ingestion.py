"""Ingestion schemas — SourceFingerprint, IngestionResult, ExecutionTreeCounts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from src.engine.modeling.normalizer.schemas import NormalizerResumeState


class SourceFingerprint(BaseModel):
    source_path: str
    source_size_bytes: int | None = None
    source_mtime_ns: int | None = None
    content_sha256: str
    normalizer_name: str
    normalizer_version: str


class ExecutionTreeCounts(BaseModel):
    sessions: int = 0
    turns: int = 0
    agent_runs: int = 0
    segments: int = 0
    api_calls: int = 0
    actions: int = 0
    responses: int = 0


class ExecutionTreePersistResult(BaseModel):
    session_id: str
    inserted: ExecutionTreeCounts = Field(default_factory=ExecutionTreeCounts)
    replaced: bool = False
    skipped: bool = False


IngestionStatus = Literal["completed", "skipped_existing", "replaced", "failed"]
CheckpointStatus = Literal["pending", "completed", "failed"]


class IngestionResult(BaseModel):
    status: IngestionStatus
    session_id: str | None = None
    checkpoint_id: str | None = None
    source_fingerprint: str = ""
    counts: ExecutionTreeCounts = Field(default_factory=ExecutionTreeCounts)
    diagnostic_count: int = 0
    unknown_event_count: int = 0
    error_message: str | None = None


class IngestionCheckpointCreate(BaseModel):
    source_path: str
    source_fingerprint: str
    normalizer_name: str
    normalizer_version: str
    session_id: str | None = None
    status: CheckpointStatus = "pending"
    last_source_line: int | None = None
    last_source_offset: int | None = None
    source_size_bytes: int | None = None
    source_mtime_ns: int | None = None
    event_count: int = 0
    diagnostic_count: int = 0
    unknown_event_count: int = 0
    resume_state_json: dict[str, Any] | None = None


class IngestionCompletion(BaseModel):
    session_id: str
    event_count: int = 0
    diagnostic_count: int = 0
    unknown_event_count: int = 0
    counts: ExecutionTreeCounts = Field(default_factory=ExecutionTreeCounts)
    last_source_line: int | None = None
    last_source_offset: int | None = None
    source_size_bytes: int | None = None
    source_mtime_ns: int | None = None
    resume_state: NormalizerResumeState | None = None
