from typing import Literal, Optional

from pydantic import BaseModel, Field


class NoProgressCandidate(BaseModel):
    candidate_id: str
    session_id: str
    trace_id: Optional[str] = None
    span_ids: list[str] = Field(default_factory=list)
    total_tokens: int = 0
    duration_ms: Optional[int] = None
    tool_call_count: int = 0
    error_count: int = 0
    progress_signal_count: int = 0
    reason_code: str
    evidence_level: Literal["high", "medium", "low"]
    detectability: Literal[
        "otel_only",
        "otel_plus_logs",
        "requires_content",
        "requires_memory_file",
        "human_only",
    ]
    token_attribution_method: Literal[
        "direct_span_usage",
        "proportional_parent_usage",
        "model_estimate",
        "unknown",
    ]
