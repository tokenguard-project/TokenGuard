from typing import Optional

from pydantic import BaseModel


class ToolProfile(BaseModel):
    session_id: str
    tool_name: str
    target: Optional[str] = None
    call_count: int = 0
    error_count: int = 0
    error_rate: float = 0.0
    avg_duration_ms: Optional[float] = None
    max_duration_ms: Optional[int] = None
    avg_result_size: Optional[float] = None
    empty_result_rate: Optional[float] = None
    empty_result_source: str = "unknown"
    retry_count: int = 0
    retry_count_by_target: int = 0
    same_error_repeat_count: int = 0

    model_config = {"from_attributes": True}
