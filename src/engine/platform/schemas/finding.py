from datetime import datetime

from pydantic import BaseModel, Field


class FindingSummary(BaseModel):
    id: str
    session_id: str
    segment_id: str | None = None
    action_id: str | None = None
    finding_type: str
    severity: str
    confidence: float = 0.0
    title: str
    description: str = ""
    wasted_tokens_estimate: int = Field(default=0, alias="estimated_waste_tokens")
    evidence: dict | None = Field(default=None, alias="evidence_json")
    evidence_event_ids: list[str] | None = None
    sequence_label: str | None = None
    risk_level: str = "low"
    rule_version: str | None = None
    created_at: datetime | None = None

    model_config = {"from_attributes": True, "populate_by_name": True}


class FindingSummaryPage(BaseModel):
    items: list[FindingSummary] = Field(default_factory=list)
    total: int = 0
