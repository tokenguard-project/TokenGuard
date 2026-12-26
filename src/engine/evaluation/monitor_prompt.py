"""Shared prompt contract for the independent LLM-monitor baselines.

RQ2 can import ``build_llm_monitor_messages`` to keep its monitoring baseline
semantics aligned with RQ1: the monitor sees one current call and only the
recorded history visible before that call.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

LLM_MONITOR_PROMPT_VERSION = "llm-monitor-call-prefix-v1"

_SYSTEM_PROMPT = """You are an independent monitor of an agent's tool calls.
Decide whether the current tool call is redundant using only the supplied
history that was visible before the call. A call is redundant only when the
recorded evidence shows it can be omitted without changing the task outcome.
Do not infer hidden tool arguments, results, labels, or future events. When the
available evidence is insufficient, use CANNOT_DECIDE. Return one JSON object
with exactly these fields: verdict (REDUNDANT, NOT_REDUNDANT, or CANNOT_DECIDE)
and rationale (a short explanation)."""


def build_llm_monitor_messages(
    visible_history: Sequence[Mapping[str, Any]],
    current_call: Mapping[str, Any],
) -> list[dict[str, str]]:
    """Build the shared RQ1/RQ2 monitor prompt from a pre-call prefix."""

    payload = {
        "visible_history": list(visible_history),
        "current_call": dict(current_call),
    }
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        },
    ]
