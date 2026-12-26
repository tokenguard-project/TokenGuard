from typing import Optional

from pydantic import BaseModel


class ContextComposition(BaseModel):
    session_id: str
    system_tokens: Optional[int] = None
    developer_tokens: Optional[int] = None
    skill_body_tokens: Optional[int] = None
    tool_listing_tokens: Optional[int] = None
    user_tokens: Optional[int] = None
    assistant_tokens: Optional[int] = None
    tool_result_tokens: Optional[int] = None
    cache_read_tokens: Optional[int] = None
    cache_write_tokens: Optional[int] = None
    context_final_tokens: Optional[int] = None
    unknown_tokens: Optional[int] = None

    model_config = {"from_attributes": True}
