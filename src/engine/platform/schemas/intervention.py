"""Intervention API schemas (CUR-INTERVENE).

Minimal record schemas for the current-state Harness.  The ``result`` field
always carries a consistent JSON structure::

    {
      "span_ids": [...],        // real span ids only — actionable targets
      "node_labels": [...],     // unresolved KB pattern labels (informational)
      "pattern_id": "...",
      "action": "cleanup"
    }

With the Task 5 extension, new action types are supported for recording
execution results, prompt injection, and hook blocking.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

# Extended action types (Task 5) — backward-compatible with "cleanup"
InterventionAction = Literal[
    "cleanup",
    "cleanup_plan",
    "cleanup_execute",
    "terminate_process",
    "inject_prompt",
    "hook_block",
]
"""All supported intervention action types."""


# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------


class InterventionCreate(BaseModel):
    """Request to record a cleanup intervention.

    Supports recording cleanup plans, execution results, process termination,
    prompt injection, and hook blocking.  The ``action`` field determines
    how the result is structured.
    """

    action: InterventionAction = "cleanup"
    """Intervention action type.  See :data:`InterventionAction` for valid values."""

    span_ids: list[str] = Field(default_factory=list)
    """Real span ids targeted for cleanup.  Must be traceable to actual
    spans in the current session.  Pattern-level node labels (e.g.
    ``"[tool_decision:Grep]"``) go in ``node_labels`` instead."""

    pattern_id: str = ""
    """KB pattern id that triggered this cleanup."""

    node_labels: list[str] = Field(default_factory=list)
    """Unresolved node labels from KB patterns (informational only).
    These are pattern-kind descriptions like ``"[tool_decision:Grep]"``
    that cannot be resolved to specific span ids in the current phase."""

    note: str | None = None
    """Optional free-text note from the user."""

    # For cleanup_execute: real executor results (Task 5 extension)
    targets: list[dict] | None = None
    """Per-target execution targets (for cleanup_execute)."""

    results: list[dict] | None = None
    """Per-target execution results (for cleanup_execute)."""

    requires_secondary_confirmation: bool = False
    """Whether secondary confirmation was required (L4 terminate)."""

    session_id: str | None = None
    """Box session whose findings are hook-blocked (hook_block only)."""

    finding_ids: list[str] = Field(default_factory=list)
    """Redundancy finding ids to block; the server re-derives their targets
    (hook_block only).  The client never sends a target."""

    reason: str | None = None
    """Optional human reason for the block (hook_block only)."""


# ---------------------------------------------------------------------------
# Response
# ---------------------------------------------------------------------------


class InterventionSummary(BaseModel):
    """Minimal summary of a recorded intervention.

    The ``result`` field is the canonical source of what was done:
    it always contains ``span_ids``, ``node_labels``, ``pattern_id``,
    and ``action`` in a consistent JSON structure.
    """

    id: str
    action: str
    actor: str
    created_at: datetime | None = None
    result: dict | None = None
    """Consistent JSON with action-specific fields plus ``span_ids``,
    ``node_labels``, ``pattern_id``, and ``action``."""

    model_config = {"from_attributes": True}


class CleanupRecord(BaseModel):
    """One cleanup the user confirmed in a box session, and what it saved.

    ``blocked_count`` is how many times the gate has since turned a tool call
    on this target away — 0 means confirmed but not yet hit.
    """

    target: str
    tool: str
    category: str | None = None
    confirmed_at: datetime | None = None
    blocked_count: int = 0
