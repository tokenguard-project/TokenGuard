from typing import Optional

from pydantic import BaseModel


class WasteFindingCreate(BaseModel):
    session_id: str
    segment_id: Optional[str] = None
    # repetition_read | shell_loop | blind_retry | verification_gap | deadend_call
    finding_type: str
    severity: str  # high | medium | low
    evidence_event_ids: list[str]
    wasted_tokens_estimate: int
    description: str
    sequence_label: str  # e.g. "read(X) → [3 events] → read(X)"
