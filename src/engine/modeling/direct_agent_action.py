"""Neutral legacy direct action identity.

Computes the exact historic ``tw:action:v1:`` identity bytes that the retired
TaoWork action helper produced, so historic rows keep their original action
IDs without introducing a new protocol. No ORM, network, or active adapter
access.
"""

from __future__ import annotations

import hashlib
import json


def legacy_direct_action_identity(
    session_id: str,
    run_id: str,
    agent_id: str | None,
    raw_tool_call_id: str,
) -> str:
    """Return the historic scoped action identity for direct agent records.

    Encodes ``(session_id, run_id, agent_scope, raw_tool_call_id)`` so the
    same raw tool call id in different agent scopes yields distinct keys.
    The output must remain byte-identical to the retired helper.
    """
    if agent_id is None or agent_id == "main":
        scope = {"kind": "main", "id": "main"}
    else:
        scope = {"kind": "agent", "id": agent_id}
    payload = [session_id, run_id, scope, raw_tool_call_id]
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"tw:action:v1:{digest}"
