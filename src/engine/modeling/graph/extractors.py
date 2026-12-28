"""OTel log field extractor for the causal behavior graph builder.

Reads known keys from ``attributes_json`` and ``log_body_json`` of an
OtelLog record. Accepts both ORM objects (attribute access) and plain
dicts (key access) so the graph layer can be tested without a database.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ExtractedLogFields:
    """Normalized fields extracted from a single OTel log record.

    Every field is optional --- missing data (common in OTel) yields
    ``None`` rather than raising an exception.
    """

    event_name: str | None = None
    """Value of ``attributes_json["event.name"]``."""

    event_sequence: int | None = None
    """OtelLog column ``event_sequence``, or ``attributes_json["event.sequence"]``."""

    tool_use_id: str | None = None
    """Value of ``attributes_json["tool_use_id"]``."""

    prompt_id: str | None = None
    """Value of ``attributes_json["prompt.id"]`` or ``log_body_json["prompt.id"]``."""

    request_id: str | None = None
    """Value of ``attributes_json["request_id"]``."""

    tool_name: str | None = None
    """Value of ``attributes_json["tool_name"]``.

    Present on ``tool_result``, ``tool_decision`` log events and
    ``claude_code.tool`` spans.  The tool name is the user-visible name
    (e.g. ``"Grep"``, ``"Bash"``, ``"Read"``).
    """


def _safe_get(d: dict | None, key: str, default: Any = None) -> Any:
    """Return ``d[key]``, or *default* when *d* is ``None``, not a dict, or missing the key."""
    if d is None:
        return default
    if not isinstance(d, dict):
        return default
    return d.get(key, default)


def extract_log_fields(source: Any) -> ExtractedLogFields:
    """Extract known fields from an OtelLog row or a plain dict.

    *source* may be:

    * An ORM object with ``.attributes_json``, ``.log_body_json``,
      ``.event_sequence`` attributes (e.g. ``OtelLog``); or
    * A plain ``dict`` with the same keys.

    Returns an :class:`ExtractedLogFields` dataclass.  Every field that
    cannot be resolved is set to ``None`` --- no exception is ever raised.
    """
    # Duck-type: dict vs ORM object -------------------------------------------
    if isinstance(source, dict):
        attrs: dict | None = source.get("attributes_json")
        body: dict | None = source.get("log_body_json")
        seq: int | None = source.get("event_sequence")
    else:
        attrs = getattr(source, "attributes_json", None)
        body = getattr(source, "log_body_json", None)
        seq = getattr(source, "event_sequence", None)

    # Extract each field ------------------------------------------------------
    event_name: str | None = _safe_get(attrs, "event.name")

    event_sequence: int | None = seq
    if event_sequence is None and attrs is not None and isinstance(attrs, dict):
        raw = attrs.get("event.sequence")
        if raw is not None and not isinstance(raw, int):
            try:
                event_sequence = int(raw)
            except (ValueError, TypeError):
                event_sequence = None
        else:
            event_sequence = raw

    tool_use_id: str | None = _safe_get(attrs, "tool_use_id")

    prompt_id: str | None = _safe_get(attrs, "prompt.id")
    if prompt_id is None:
        prompt_id = _safe_get(body, "prompt.id")

    request_id: str | None = _safe_get(attrs, "request_id")

    # P2: tool_name on tool_result / tool_decision log events
    tool_name: str | None = _safe_get(attrs, "tool_name")

    return ExtractedLogFields(
        event_name=event_name,
        event_sequence=event_sequence,
        tool_use_id=tool_use_id,
        prompt_id=prompt_id,
        request_id=request_id,
        tool_name=tool_name,
    )
