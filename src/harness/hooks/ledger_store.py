"""Session-scoped persistence for :class:`~.pattern_hook.SessionLedger`.

The hook CLI (``cli.py``) runs as a fresh subprocess for every single
``PreToolUse``/``PostToolUse`` event (this is how host hook systems, e.g.
Claude Code's ``settings.json`` hooks, invoke external commands). A
:class:`~.pattern_hook.SessionLedger` therefore cannot live in that
process's memory across calls -- it must be written to disk between one
invocation and the next.

This file is EPHEMERAL SESSION STATE, not configuration: it lives under the
OS temp directory, keyed by session id, and holds only "what has this
session already done" bookkeeping -- never a rule, a policy, or anything
that outlives the session. This is a different thing from the "no
persistent global writes" rule in ``injection/renderer.py`` and
``hooks/registration.py``, which is about not mutating shared configuration
files (``CLAUDE.md``, global ``settings.json``); a per-session scratch file
that disappears when the session ends does not violate that rule.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid

from src.engine.balance.registry import PriorObservation
from src.harness.hooks.pattern_hook import SessionLedger


def _ledger_path(session_id: str) -> str:
    safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in session_id)
    return os.path.join(tempfile.gettempdir(), f"constrainer_ledger_{safe_id}.json")


def load_ledger(session_id: str) -> SessionLedger:
    """Load this session's ledger from its scratch file, or return a fresh
    empty ledger if none exists yet (e.g. the session's first call)."""
    path = _ledger_path(session_id)
    if not os.path.isfile(path):
        return SessionLedger()
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        observations = [
            PriorObservation(
                target=entry["target"],
                strict_identity=entry.get("strict_identity"),
                relaxed_identity=entry.get("relaxed_identity"),
                target_write_epoch=entry["target_write_epoch"],
                tool_use_id=entry["tool_use_id"],
                observable=entry["observable"],
                terminal_event=entry.get("terminal_event", ""),
                outcome_masked=entry.get("outcome_masked", False),
                has_output=entry.get("has_output", True),
                success_proven=entry.get("success_proven", False),
            )
            for entry in data.get("balance_observations", [])
            if isinstance(entry, dict)
            and isinstance(entry.get("target"), str)
            and isinstance(entry.get("strict_identity"), (str, type(None)))
            and isinstance(entry.get("relaxed_identity"), (str, type(None)))
            and isinstance(entry.get("target_write_epoch"), int)
            and entry["target_write_epoch"] >= 0
            and isinstance(entry.get("tool_use_id"), str)
            and isinstance(entry.get("observable"), bool)
            and isinstance(entry.get("terminal_event", ""), str)
            and isinstance(entry.get("outcome_masked", False), bool)
            and isinstance(entry.get("has_output", True), (bool, type(None)))
            and isinstance(entry.get("success_proven", False), bool)
        ]
        raw_invalidation_events = data.get("invalidation_events", [])
        invalidation_events = (
            [source for source in raw_invalidation_events if isinstance(source, str)]
            if isinstance(raw_invalidation_events, list)
            else []
        )
        target_write_epochs = {
            target: epoch
            for target, epoch in data.get("target_write_epochs", {}).items()
            if isinstance(target, str) and isinstance(epoch, int) and epoch >= 0
        }
        return SessionLedger(
            last_action=dict(data.get("last_action", {})),
            completed_calls=set(data.get("completed_calls", [])),
            balance_observations=observations,
            target_write_epochs=target_write_epochs,
            invalidation_events=invalidation_events,
        )
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return SessionLedger()


def save_ledger(session_id: str, ledger: SessionLedger) -> None:
    """Persist this session's ledger to its scratch file."""
    path = _ledger_path(session_id)
    payload = {
        "last_action": ledger.last_action,
        "completed_calls": sorted(ledger.completed_calls),
        "balance_observations": [
            {
                "target": observation.target,
                "strict_identity": observation.strict_identity,
                "relaxed_identity": observation.relaxed_identity,
                "target_write_epoch": observation.target_write_epoch,
                "tool_use_id": observation.tool_use_id,
                "observable": observation.observable,
                "terminal_event": observation.terminal_event,
                "outcome_masked": observation.outcome_masked,
                "has_output": observation.has_output,
                "success_proven": observation.success_proven,
            }
            for observation in ledger.balance_observations
        ],
        "target_write_epochs": ledger.target_write_epochs,
        "invalidation_events": ledger.invalidation_events,
    }
    directory = os.path.dirname(path) or "."
    tmp_path = os.path.join(
        directory,
        f".{os.path.basename(path)}.{os.getpid()}.{uuid.uuid4().hex}.tmp",
    )
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def clear_ledger(session_id: str) -> None:
    """Remove this session's scratch ledger file, if any (e.g. when a
    session ends -- callers are not required to call this, since the OS
    temp directory is reclaimed independently, but tests use it to keep
    scenarios isolated)."""
    path = _ledger_path(session_id)
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
