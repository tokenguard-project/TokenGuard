"""Normalized domain schemas — in-memory models for the Execution Token Tree.

Field names align with Task 1 API schemas (backend/app/schemas/session.py)
and the ORM models (backend/app/storage/models.py). No SQLAlchemy dependency.
"""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

# ── Session ────────────────────────────────────────────────────────────────


class NormalizedSession(BaseModel):
    id: str
    source_path: str | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None
    status: str = "completed"
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cache_read_tokens: int = 0
    total_cache_write_tokens: int = 0
    total_tokens: int = 0
    estimated_cost: float = 0.0


# ── Turn ───────────────────────────────────────────────────────────────────


class NormalizedTurn(BaseModel):
    id: str
    session_id: str
    user_message_id: str | None = None
    index: int = 0
    prompt_summary: str | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None
    status: str = "completed"
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cache_read_tokens: int = 0
    total_cache_write_tokens: int = 0
    total_tokens: int = 0


# ── AgentRun ───────────────────────────────────────────────────────────────


class NormalizedAgentRun(BaseModel):
    id: str
    session_id: str
    turn_id: str
    started_at: datetime | None = None
    ended_at: datetime | None = None
    status: str = "completed"
    api_call_count: int = 0
    action_count: int = 0
    intermediate_response_count: int = 0
    final_response_id: str | None = None
    total_tokens: int = 0


# ── Multi-resource schemas ──────────────────────────────────────────────────

DataSource = Literal["otel_span", "os_process_sampler", "tool_wrapper", "estimated"]
Confidence = Literal["high", "medium", "low"]
BindingMethod = Literal["wrapper", "parent_child_scan", "command_match", "unavailable"]
Liveness = Literal["active", "sleep", "hung"]


class TokenResource(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    cost_weighted: float = 0.0


class MemoryResource(BaseModel):
    process_name: str | None = None
    rss_peak_bytes: int | None = None
    rss_avg_bytes: int | None = None
    thread_count: int | None = None


class CpuResource(BaseModel):
    system_percent: float | None = None
    session_span_percent: float | None = None
    cpu_time_ms: int | None = None


class EnergyResource(BaseModel):
    process_name: str | None = None
    run_duration_ms: int | None = None
    estimated_power_w: float | None = None
    estimated_joules: float | None = None
    liveness: Liveness | None = None


class DiskResource(BaseModel):
    process_name: str | None = None
    read_bytes: int | None = None
    write_bytes: int | None = None


class NetworkResource(BaseModel):
    process_name: str | None = None
    rx_packets: int | None = None
    tx_packets: int | None = None


class ResourceVector(BaseModel):
    """span 粒度完整资源向量，挂载到
    NormalizedSegment / NormalizedAPICall / NormalizedAgentAction。"""
    token: TokenResource = Field(default_factory=TokenResource)
    memory: MemoryResource = Field(default_factory=MemoryResource)
    cpu: CpuResource = Field(default_factory=CpuResource)
    energy: EnergyResource = Field(default_factory=EnergyResource)
    disk: DiskResource = Field(default_factory=DiskResource)
    network: NetworkResource = Field(default_factory=NetworkResource)
    data_source: DataSource = "estimated"
    confidence: Confidence = "low"
    missing_reason: str | None = None


class ProcessBinding(BaseModel):
    """span 与本地进程树的绑定关系。"""
    pid: int | None = None
    child_pids: list[int] = Field(default_factory=list)
    process_start_time: float | None = None
    process_exit_time: float | None = None
    binding_method: BindingMethod = "unavailable"
    confidence: Confidence = "low"


class ResourceSample(BaseModel):
    """ProcessSampler 每次采样的单条记录，对应 resource_samples 表一行。"""
    span_id: str
    ts: float
    pid: int
    cpu_percent: float | None = None
    rss_bytes: int | None = None
    thread_count: int | None = None
    liveness: Liveness | None = None
    read_bytes: int | None = None
    write_bytes: int | None = None
    rx_packets: int | None = None
    tx_packets: int | None = None


class DimPressure(BaseModel):
    value: float = 0.0
    baseline_p95: float = 0.0
    ratio: float = 0.0


class PressureScore(BaseModel):
    token_pressure: DimPressure | None = None
    memory_pressure: DimPressure | None = None
    cpu_pressure: DimPressure | None = None
    disk_pressure: DimPressure | None = None
    network_pressure: DimPressure | None = None
    energy_pressure: DimPressure | None = None
    total_pressure: float = 0.0
    dominant_dim: str | None = None


# ── Segment ────────────────────────────────────────────────────────────────


class NormalizedSegment(BaseModel):
    id: str
    session_id: str
    turn_id: str
    run_id: str
    parent_segment_id: str | None = None
    index: int = 0
    segment_type: str = "execution"
    title: str = ""
    summary: str | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None
    confidence: float = 0.0
    boundary_source: str = "parser_default"
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cache_read_tokens: int = 0
    total_cache_write_tokens: int = 0
    total_tokens: int = 0
    estimated_waste_tokens: int = 0
    api_call_count: int = 0
    action_count: int = 0
    resource_usage: ResourceVector | None = None
    process_binding: ProcessBinding | None = None


# ── APICall ────────────────────────────────────────────────────────────────


class NormalizedAPICall(BaseModel):
    id: str
    session_id: str
    turn_id: str
    run_id: str
    segment_id: str | None = None
    message_id: str | None = None
    parent_message_id: str | None = None
    provider: str | None = None
    model: str | None = None
    stop_reason: str | None = None
    started_at: datetime | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    total_tokens: int = 0
    thinking_summary: str | None = None
    text_summary: str | None = None
    resource_usage: ResourceVector | None = None
    process_binding: ProcessBinding | None = None


# ── AgentAction ────────────────────────────────────────────────────────────


class NormalizedAgentAction(BaseModel):
    id: str
    session_id: str
    turn_id: str | None = None
    run_id: str | None = None
    segment_id: str | None = None
    api_call_id: str | None = None
    parent_action_id: str | None = None
    tool_call_id: str | None = None
    result_message_id: str | None = None
    action_type: str = ""
    name: str = ""
    target: str | None = None
    arguments_json: dict[str, Any] | None = None
    result_summary: str | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None
    status: str | None = None
    error_message: str | None = None
    estimated_result_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    total_tokens: int = 0
    resource_usage: ResourceVector | None = None
    process_binding: ProcessBinding | None = None


# ── Response ───────────────────────────────────────────────────────────────


class NormalizedResponse(BaseModel):
    id: str
    session_id: str
    turn_id: str | None = None
    run_id: str | None = None
    segment_id: str | None = None
    api_call_id: str | None = None
    response_type: str = "text"
    content_summary: str | None = None
    output_tokens: int = 0
    is_user_visible: bool = False


class NormalizedActionPatch(BaseModel):
    tool_call_id: str
    result_message_id: str | None = None
    result_summary: str | None = None
    status: str | None = None
    error_message: str | None = None
    estimated_result_tokens: int = 0


class NormalizerResumeState(BaseModel):
    next_turn_index: int = 0
    next_run_index: int = 0
    next_api_call_index: int = 0
    next_action_index: int = 0
    next_response_index: int = 0
    current_turn_id: str | None = None
    current_run_id: str | None = None
    current_segment_id: str | None = None


# ── Unknown event ──────────────────────────────────────────────────────────


class NormalizedUnknownEvent(BaseModel):
    id: str
    source_path: str | None = None
    source_line: int = 0
    event_type: str | None = None
    reason: str = "unrecognised role or event_type"
    raw_summary: str | None = None


# ── Parser diagnostic ──────────────────────────────────────────────────────


class ParserDiagnostic(BaseModel):
    level: Literal["info", "warning", "error"] = "warning"
    code: str = ""
    message: str = ""
    source_line: int | None = None


# ── Top-level bundle ───────────────────────────────────────────────────────


class NormalizedSessionBundle(BaseModel):
    session: NormalizedSession
    turns: list[NormalizedTurn] = Field(default_factory=list)
    runs: list[NormalizedAgentRun] = Field(default_factory=list)
    segments: list[NormalizedSegment] = Field(default_factory=list)
    api_calls: list[NormalizedAPICall] = Field(default_factory=list)
    actions: list[NormalizedAgentAction] = Field(default_factory=list)
    responses: list[NormalizedResponse] = Field(default_factory=list)
    action_patches: list[NormalizedActionPatch] = Field(default_factory=list)
    unknown_events: list[NormalizedUnknownEvent] = Field(default_factory=list)
    lifecycle_events: list[str] = Field(default_factory=list)
    diagnostics: list[ParserDiagnostic] = Field(default_factory=list)
    resume_state: NormalizerResumeState | None = None
