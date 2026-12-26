from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from src.engine.platform.schemas.session_flag import SessionFlag


class SessionSummary(BaseModel):
    id: str
    source_kind: str = "jsonl_legacy"
    display_title: str
    source_label: str | None = None
    source_path: str | None = None
    trace_id: str | None = None
    span_id: str | None = None
    turn_count: int = 0
    started_at: datetime | None = None
    ended_at: datetime | None = None
    status: str | None = None
    total_tokens: int = 0
    estimated_cost: float = 0.0
    finding_count: int = 0
    estimated_saving_tokens: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cache_read_tokens: int = 0
    total_cache_write_tokens: int = 0
    outcome: str | None = None
    outcome_confidence: float | None = None
    flags: list["SessionFlag"] = []

    model_config = {"from_attributes": True}


class SessionDetail(SessionSummary):
    pass


class SessionSummaryPage(BaseModel):
    items: list[SessionSummary] = Field(default_factory=list)
    total: int = 0


class TreeNode(BaseModel):
    id: str
    type: Literal["session", "turn", "agent_run", "segment", "api_call", "action", "response"]
    label: str
    total_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    finding_count: int = 0
    # type-specific optional fields
    prompt_summary: str | None = None
    segment_type: str | None = None
    boundary_source: str | None = None
    api_call_count: int | None = None
    action_count: int | None = None
    # multi-resource: stored JSON from segment/api_call/action.resource_usage
    resource_usage: dict | None = None
    children: list["TreeNode"] = Field(default_factory=list)


class TaskBreakdown(BaseModel):
    total: int = 0
    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0


class UserTaskNode(BaseModel):
    id: str
    name: str
    status: Literal["completed", "failed", "in_progress"]
    description: str | None = None
    token_breakdown: TaskBreakdown = Field(default_factory=TaskBreakdown)
    estimated_cost_cny: float = 0.0
    key_actions: list[str] = Field(default_factory=list)
    execution_node_ids: list[str] = Field(default_factory=list)
    started_at: datetime | None = None
    ended_at: datetime | None = None


class TaskFlow(BaseModel):
    session_id: str
    tasks: list[UserTaskNode] = Field(default_factory=list)
