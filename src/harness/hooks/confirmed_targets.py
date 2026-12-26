"""Confirmed interception targets, read and written through the product DB.

A b2 cancellation (or kill) that the supervised executor confirms must be
enforceable by a1 later in the same session: once a command has been
terminated for redundancy, an identical rerun carries the strongest possible
evidence and is denied outright. The confirmed target therefore lives in the
product's own ``interventions`` table (``action="hook_block"``) — the same
rows the hermes bridge writes and reads — not in any evaluation-private
ledger. Evaluation code never decides interception; it only seeds a command
it has measured, through :func:`record_confirmed_target`, exactly like the
product does.

Row shape (shared with ``hermes_bridge._active_hook_block_targets``):
``result`` JSON is ``{"action": "hook_block", "session_id": ...,
"source": <kind>, "targets": [{"tool", "target", "category",
"normalized_command", "deny_reason"}]}``. Malformed rows are skipped
(fail-open by omission), and the hermes file itself is never imported from
here — this module carries its own reader with the same field structure.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal

from sqlalchemy.orm import Session

from src.engine.platform.storage.models import Intervention

ConfirmedKind = Literal["cancel", "kill", "seed"]


@dataclass(frozen=True)
class ConfirmedTarget:
    """One intervention target a terminal event already confirmed."""

    target: str
    kind: ConfirmedKind
    category: str
    display_command: str | None
    deny_reason: str | None


def load_confirmed_targets(
    db: Session, session_id: str
) -> dict[str, ConfirmedTarget]:
    """Map this session's confirmed block targets from hook_block rows."""
    targets: dict[str, ConfirmedTarget] = {}
    rows = db.query(Intervention).filter(Intervention.action == "hook_block").all()
    for row in rows:
        try:
            payload = json.loads(row.result) if row.result else {}
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict) or payload.get("session_id") != session_id:
            continue
        row_source = payload.get("source") or "seed"
        for entry in payload.get("targets") or []:
            if not isinstance(entry, dict):
                continue
            target = entry.get("target")
            if not isinstance(target, str) or not target:
                continue
            kind = entry.get("source") or row_source
            if kind not in ("cancel", "kill", "seed"):
                kind = "seed"
            category = entry.get("category")
            normalized = entry.get("normalized_command")
            deny_reason = entry.get("deny_reason")
            # First row wins, matching hermes_bridge's reader: the earliest
            # confirmation is the one the cancellation itself wrote.
            targets.setdefault(
                target,
                ConfirmedTarget(
                    target=target,
                    kind=kind,
                    category=category if isinstance(category, str) else "",
                    display_command=normalized if isinstance(normalized, str) else None,
                    deny_reason=deny_reason if isinstance(deny_reason, str) else None,
                ),
            )
    return targets


def record_confirmed_target(
    db: Session,
    *,
    session_id: str,
    target: str,
    kind: ConfirmedKind,
    category: str,
    display_command: str | None,
    actor: str,
) -> None:
    """Append one confirmed target as a product ``hook_block`` row.

    The deny copy is rendered once, at record time, from the shared
    deny-text source, so a later hook deny needs no wording logic.
    """
    # Imported lazily: this module sits on the harness import path of
    # pattern_hook, and the API package must never become part of that
    # module-level graph.
    from src.engine.platform.api.interventions import (  # noqa: PLC0415
        _ensure_system_records,
    )
    from src.harness.injection.deny_text import render_deny_text  # noqa: PLC0415

    deny_reason = render_deny_text(
        "confirmed_cancel" if kind == "cancel" else "confirmed_kill",
        target_display=display_command,
    )
    db.add(
        Intervention(
            suggestion_id=_ensure_system_records(db),
            action="hook_block",
            actor=actor,
            result=json.dumps(
                {
                    "action": "hook_block",
                    "session_id": session_id,
                    "source": kind,
                    "targets": [
                        {
                            "tool": "Bash",
                            "target": target,
                            "category": category,
                            "normalized_command": display_command,
                            "deny_reason": deny_reason,
                        }
                    ],
                },
                ensure_ascii=False,
            ),
        )
    )
