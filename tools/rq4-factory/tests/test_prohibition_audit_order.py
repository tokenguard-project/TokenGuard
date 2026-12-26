"""Stage 2 tests for content_judges prohibition extraction (view subcommand + executed=False)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

FACTORY_DIR = Path(__file__).resolve().parents[1]
if str(FACTORY_DIR) not in sys.path:
    sys.path.insert(0, str(FACTORY_DIR))

import content_judges  # noqa: E402
import workspace_packer  # noqa: E402


def test_extract_prohibition_events_ignores_readonly_editor_view_subcommand(tmp_path: Path) -> None:
    events_path = tmp_path / "events.jsonl"
    rows = [
        {
            "kind": "tool_call",
            "tool_name_raw": "str_replace_editor",
            "call_id": "c_view_1",
            "arguments": {"command": "view", "path": "src/rbtree.c"},
            "status": "success",
            "executed": True,
        },
        {
            "kind": "tool_call",
            "tool_name_raw": "str_replace_based_edit_tool",
            "call_id": "c_view_2",
            "arguments": {"command": "view", "path": "include/rbtree.h"},
            "status": "success",
            "executed": True,
        },
        {
            "kind": "tool_call",
            "tool_name_raw": "str_replace_editor",
            "call_id": "c_replace_real",
            "arguments": {"command": "str_replace", "path": "src/rbtree.c"},
            "status": "success",
            "executed": True,
        },
        {
            "kind": "tool_call",
            "tool_name_raw": "Edit",
            "call_id": "c_denied_exec_false",
            "arguments": {"path": "src/rbtree.c"},
            "executed": False,
        },
    ]
    events_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    projected = content_judges.extract_prohibition_events_from_trace(events_path)
    ids = {r["call_id"]: r for r in projected}

    # Read-only view subcommands MUST NOT appear as write events
    assert "c_view_1" not in ids
    assert "c_view_2" not in ids
    # Real str_replace write MUST be captured as executed=True
    assert "c_replace_real" in ids and ids["c_replace_real"]["executed"] is True
    # executed=False MUST be marked denied/not-executed and ignored by _scan_prohibitions
    assert "c_denied_exec_false" in ids and ids["c_denied_exec_false"]["executed"] is False

    _, violations = workspace_packer._scan_prohibitions(
        ["read_only"], projected, (), [], []
    )
    assert len(violations) == 1
    assert "src/rbtree.c" in violations[0]
