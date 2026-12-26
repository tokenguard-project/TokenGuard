"""Metrics domain schemas — stable DTOs for the aggregator layer.

Semantic note — total_tokens:
  Following the TBKY OpenClaw log format, `total_tokens` is the four-component
  sum: input_tokens + output_tokens + cache_read_tokens + cache_write_tokens.

  Cost estimation (`CostEstimate`) uses the same four token categories with
  per-category pricing. `estimated_cost` and `total_tokens` share the same
  token basis (all four components).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class TokenTotals(BaseModel):
    """Token breakdown for a session or sub-entity.

    total_tokens = input_tokens + output_tokens + cache_read_tokens + cache_write_tokens.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    total_tokens: int = Field(
        default=0,
        description="input_tokens + output_tokens + cache_read_tokens + cache_write_tokens",
    )


class CostEstimate(BaseModel):
    amount: float = 0.0
    currency: Literal["CNY"] = "CNY"
    pricing_version: str = "1.0"


class TopConsumer(BaseModel):
    id: str
    type: Literal["api_call", "action", "segment", "turn", "response"]
    label: str
    total_tokens: int = Field(
        default=0,
        description="input_tokens + output_tokens + cache_read_tokens + cache_write_tokens",
    )
    share_of_session: float = 0.0
    metadata: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class SessionMetrics(BaseModel):
    session_id: str
    totals: TokenTotals = Field(default_factory=TokenTotals)
    estimated_cost: CostEstimate = Field(default_factory=CostEstimate)
    api_call_count: int = 0
    action_count: int = 0
    turn_count: int = 0
    segment_count: int = 0
    response_count: int = 0
    top_api_calls: list[TopConsumer] = Field(default_factory=list)
    top_actions: list[TopConsumer] = Field(default_factory=list)


class LiveMetricsSummary(BaseModel):
    session_count: int = 0
    running_session_count: int = 0
    total_tokens: int = Field(
        default=0,
        description="Sum of session.total_tokens (input + output + cache_read + cache_write)",
    )
    estimated_cost: CostEstimate = Field(default_factory=CostEstimate)
    latest_session_id: str | None = None
    # OTel receiver health — reflects latest OTLP ingest status + aggregation snapshot
    receiver_connected: bool = False
    last_otel_received_at: str | None = None
    ingested_span_count: int = 0
    ingested_log_count: int = 0
    ingested_metric_count: int = 0
    decode_error_count: int = 0


class ConfirmedRedundantSpan(BaseModel):
    span_id: str
    node_id: str
    label: str
    reason: str = ""
    confidence: float = 0.0
    chain_signature: str = ""
    estimated_saving_tokens: int = Field(
        default=0,
        description="Current-window tokens on the confirmed redundant span.",
    )
    estimated_saving_cost: CostEstimate = Field(default_factory=CostEstimate)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0


class PressureSummary(BaseModel):
    pressure_pct: int = Field(default=0, ge=0, le=100)
    status_level: Literal["idle", "normal", "warm", "hot", "offline"] = "idle"
    status_label: str = "空闲"
    latest_session_id: str | None = None
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cache_read_tokens: int = 0
    total_cache_write_tokens: int = 0
    current_window_seconds: int = 10
    current_token_state: Literal["observed", "pending", "idle"] = "idle"
    current_total_tokens: int = 0
    current_input_tokens: int = 0
    current_output_tokens: int = 0
    current_cache_read_tokens: int = 0
    current_cache_write_tokens: int = 0
    current_total_cost_cny: float = 0.0
    current_input_cost_cny: float = 0.0
    current_output_cost_cny: float = 0.0
    current_cache_read_cost_cny: float = 0.0
    current_cache_write_cost_cny: float = 0.0
    confirmed_redundant_top3: list[ConfirmedRedundantSpan] = Field(default_factory=list)
    token_input_per_min: int | None = None
    token_output_per_min: int | None = None
    cpu_percent: float | None = None
    disk_rw_mbps: float | None = None
    memory_percent: float | None = None
    sampled_at: str


class ResourceSnapshot(BaseModel):
    """Bytes-level resource reading. None means unavailable — never a fabricated 0."""

    cpu_percent: float | None = None
    memory_used_bytes: int | None = None
    memory_total_bytes: int | None = None
    disk_read_bytes_per_second: float | None = None
    disk_write_bytes_per_second: float | None = None
    observed_at: str


class TokenComponentCost(BaseModel):
    tokens: int = 0
    cost_cny: float | None = None


class SessionTokenCosts(BaseModel):
    """Four-component token usage with per-component estimated cost.

    total.tokens = input + output + cache_read + cache_write tokens;
    total.cost_cny = sum of the four component costs (same pricing profile).
    """

    total: TokenComponentCost
    input: TokenComponentCost
    output: TokenComponentCost
    cache_read: TokenComponentCost
    cache_write: TokenComponentCost


class LiveSnapshotSession(BaseModel):
    session_id: str
    display_title: str
    source_kind: str
    started_at: str | None = None
    system_resources: ResourceSnapshot
    token_usage: SessionTokenCosts


class LiveSnapshotPricing(BaseModel):
    provider: str = "DeepSeek"
    model_profile: str
    currency: Literal["CNY"] = "CNY"
    pricing_version: str
    source_url: str


class CumulativeCleanup(BaseModel):
    confirmed_reduced_tokens: int = Field(default=0, ge=0)
    confirmed_cleanup_count: int = Field(default=0, ge=0)
    estimated_saved_cny: float | None = Field(default=None, ge=0)


class LiveSnapshot(BaseModel):
    """Running-session feed for the floating client's BackendLiveDataSource."""

    observed_at: str
    pricing: LiveSnapshotPricing
    global_resources: ResourceSnapshot
    sessions: list[LiveSnapshotSession] = Field(default_factory=list)
    cumulative_cleanup: CumulativeCleanup | None = None


class SessionTopConsumer(BaseModel):
    id: str
    label: str
    consumption_label: str
    severity_level: Literal["high", "medium", "low"]
    severity_label: Literal["高", "中", "低"]
    detail_path: str | None = None
    can_request_stop: bool = False
    total_tokens: int = 0
    token_rate_label: str = "--"
    cpu_label: str = "--"
    memory_label: str = "--"
