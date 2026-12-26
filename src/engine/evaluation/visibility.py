"""Source-specific proof of the text an Agent sent to the user."""

from src.engine.modeling.observation.visibility import (
    _SPECSTORY_CLIENT_NOTICE,
    _SPECSTORY_FENCE_LINE,
    _SPECSTORY_SEPARATOR,
    agent_visible_text,
)


def mark_visible_text(events, protocol: str):
    for event in events:
        event["visible_text"] = (
            agent_visible_text(event.get("content"), protocol)
            if event["kind"] == "message" and event.get("role") in {"assistant", "agent"}
            else None
        )
    return events
