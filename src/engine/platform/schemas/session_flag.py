from typing import Literal, Optional

from pydantic import BaseModel


class SessionFlag(BaseModel):
    code: str
    severity: Literal["info", "warning", "critical"]
    value: Optional[int | str | float | bool] = None
    threshold: Optional[int | str | float] = None
    evidence_span_ids: list[str] = []
    evidence_log_ids: list[str] = []
    reason: str

    model_config = {"from_attributes": True}
