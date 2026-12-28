"""Balance stage 2/3 coordination: one watched call, at most one original text.

Every carrier process -- the supervised MCP server and each hook process --
opens the same session-scoped SQLite file (one row, versioned JSON) and does
each step inside one ``BEGIN IMMEDIATE`` transaction, so "check, then take
the one quota" is atomic across processes.  The file is runtime state only:
no business table, no migration, no cleanup service, no cross-session
knowledge.  Only a ``SessionStart`` of a fresh session creates it; a missing,
busy, corrupt or foreign file makes this module abstain -- it never rebuilds
an empty quota set and re-sends.

Window life: ``pending`` (armed by a hook deny that was written, or by a
proven supervised cancel whose response was written) -> ``next_call`` (the
first tool call after it, from its Pre) -> closed (its result, or a new
user message, session rebuild, revision change, overlap or missing
identity).  The single next call is classified by
:func:`src.engine.balance.followup.classify_next_call`; only a verified
retry may claim the one supplement, anchored to the original target's
strict identity (a verified wrapper's strict identity becomes an alias of
that anchor, so a later deny of the wrapper never re-arms it).

Nothing here changes a carrier's decision or its original text: callers
keep their own deny/cancel output and only ever *append* the text a claim
returns.  Every public method swallows its own failures and returns the
abstaining value.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

from src.engine.balance.followup import (
    NEXT_TOOL_ERROR,
    RETRY_AFTER_INTERVENTION,
    CommandIdentity,
    InterventionFact,
    NextCall,
    classify_next_call,
    command_identity,
)

STATE_VERSION = 1
MCP_TOOL = "mcp__q_cleanup__supervised_execute"
FollowupMode = Literal["observe", "guide"]
FOLLOWUP_MODES = ("off", "observe", "guide")

_FACT_LIMIT = 200
_DEFAULT_BUSY_TIMEOUT = 2.0


@dataclass(frozen=True)
class PreTicket:
    """What the Pre bookkeeping learned about one call."""

    call_id: str | None
    tool_name: str
    next_call: bool = False
    retry: bool = False


@dataclass(frozen=True)
class Claim:
    """One taken quota; ``text`` is ``None`` in observe mode."""

    claim_id: str
    text: str | None


@dataclass(frozen=True)
class McpTicket:
    """What the MCP result step decided for one supervised call."""

    call_id: str | None = None
    append_text: str | None = None
    claim_id: str | None = None
    arm_id: str | None = None


class _Abstain(Exception):
    pass


def normalize_cwd(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return os.path.normcase(os.path.normpath(value.strip()))


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class FollowupCoordinator:
    """Session-scoped followup state shared by the MCP server and the hooks."""

    def __init__(
        self,
        state_path: str,
        *,
        product_session_id: str,
        policy_revision: str | None,
        mode: FollowupMode,
        busy_timeout: float = _DEFAULT_BUSY_TIMEOUT,
    ) -> None:
        if mode not in ("observe", "guide"):
            raise ValueError("followup mode must be observe or guide")
        if not Path(state_path).is_absolute():
            raise ValueError("followup state path must be absolute")
        if not isinstance(product_session_id, str) or not product_session_id.strip():
            raise ValueError("followup needs the product session id")
        self._path = str(state_path)
        self._product_session_id = product_session_id
        self._revision = policy_revision
        self.mode: FollowupMode = mode
        self._busy_timeout = busy_timeout
        self._instance = uuid.uuid4().hex

    # ------------------------------------------------------------------
    # Hook lifecycle events
    # ------------------------------------------------------------------

    def session_start(self, host_session_id: object, source: object = None) -> None:
        """Bind the host session (first start creates the file); close windows."""

        def step(state: dict) -> None:
            host = state.get("host_session_id")
            if not isinstance(host_session_id, str) or not host_session_id:
                _note(state, "missing_host_session")
                return
            if host is None:
                state["host_session_id"] = host_session_id
            elif host != host_session_id:
                state["disabled"] = "host_session_conflict"
                _note(state, "host_session_conflict")
                return
            _close(state, "session_rebuilt")
            state["epoch"] = int(state.get("epoch", 0)) + 1
            state["in_flight"] = {}

        self._transact(step, create=source == "startup")

    def user_prompt(self, host_session_id: object) -> None:
        """A new user message: next turn, close the window, drop in-flight calls."""

        def step(state: dict) -> None:
            if not _host_ok(state, host_session_id):
                return
            state["turn"] = int(state.get("turn", 0)) + 1
            _close(state, "new_user_message")
            state["in_flight"] = {}

        self._transact(step)

    def observe_pre(
        self,
        host_session_id: object,
        call_id: object,
        tool_name: str,
        command: object,
        cwd: object,
    ) -> PreTicket:
        """Record one call's start and bind it as the next call when it is one."""
        empty = PreTicket(call_id=None, tool_name=tool_name)

        def step(state: dict) -> PreTicket:
            if not _host_ok(state, host_session_id):
                return empty
            if not isinstance(call_id, str) or not call_id:
                _close(state, "missing_call_id")
                return empty
            in_flight = state.setdefault("in_flight", {})
            window = state.get("window")
            if call_id in in_flight:
                # A duplicate Pre is idempotent: same ticket, nothing new.
                return _ticket_for(window, call_id, tool_name)
            in_flight[call_id] = {
                "tool": tool_name,
                "command": command if isinstance(command, str) else None,
                "cwd": normalize_cwd(cwd),
                "turn": state.get("turn", 0),
            }
            if window is None:
                return PreTicket(call_id=call_id, tool_name=tool_name)
            if not self._window_current(state, window):
                return PreTicket(call_id=call_id, tool_name=tool_name)
            if window["state"] == "pending":
                others = [
                    key for key in in_flight if key not in (call_id, window["call_id"])
                ]
                if others:
                    _close(state, "ambiguous_overlap")
                    return PreTicket(call_id=call_id, tool_name=tool_name)
                window["state"] = "next_call"
                window["next"] = dict(in_flight[call_id], call_id=call_id)
                retry = self._classify(state, window, "pending") == (
                    RETRY_AFTER_INTERVENTION
                )
                if retry and not _record_alias(state, window):
                    _close(state, "alias_conflict")
                    return PreTicket(call_id=call_id, tool_name=tool_name)
                window["retry"] = retry
                return _ticket_for(window, call_id, tool_name)
            if window["next"]["call_id"] != call_id:
                _close(state, "ambiguous_overlap")
            return PreTicket(call_id=call_id, tool_name=tool_name)

        return self._transact(step, default=empty)

    def claim_fallback(self, ticket: PreTicket) -> Claim | None:
        """PreToolUse fallback: take the quota for a verified non-MCP retry."""
        if not (ticket.next_call and ticket.retry) or ticket.tool_name == MCP_TOOL:
            return None

        def step(state: dict) -> Claim | None:
            window = state.get("window")
            if (
                window is None
                or window["state"] != "next_call"
                or window["next"]["call_id"] != ticket.call_id
                or not window.get("retry")
                or not self._window_current(state, window)
            ):
                return None
            return self._claim(state, window)

        return self._transact(step)

    def record_emission(self, claim_id: str | None, written: bool) -> None:
        """Record whether the claimed text was written; never re-sends."""
        if claim_id is None:
            return

        def step(state: dict) -> None:
            for fact in state.get("facts", []):
                if fact.get("claim_id") == claim_id:
                    fact["emission"] = "written" if written else "write_failed"

        self._transact(step)

    def finish_denied_pre(
        self,
        ticket: PreTicket,
        *,
        command: object,
        cwd: object,
        deny_text: str,
        written: bool,
    ) -> bool:
        """The call was denied at Pre: close it, then arm on a written deny."""
        if ticket.call_id is None:
            return False

        def step(state: dict) -> bool:
            state.setdefault("in_flight", {}).pop(ticket.call_id, None)
            return self._denied(
                state, ticket.call_id, ticket.tool_name, command, cwd, deny_text, written
            )

        return bool(self._transact(step, default=False))

    def note_gate_deny(self, host_session_id: object, call_id: object, deny_text: str) -> None:
        """A deny answered for an in-flight call, kept until the host proves the block."""

        def step(state: dict) -> None:
            if not _host_ok(state, host_session_id):
                return
            record = state.get("in_flight", {}).get(call_id) if isinstance(call_id, str) else None
            if record is not None and isinstance(deny_text, str) and deny_text:
                record["deny_text"] = deny_text

        self._transact(step)

    def finish_gate_block(
        self, host_session_id: object, call_id: object, tool_name: str
    ) -> bool | None:
        """The host reports the call blocked: arm on the deny kept for it.

        ``None`` when no deny was kept for the call (another party blocked
        it, or a new user message dropped it); the call stays in flight for
        the caller's ordinary completion.
        """

        def step(state: dict) -> bool | None:
            if not _host_ok(state, host_session_id) or not isinstance(call_id, str):
                return None
            in_flight = state.setdefault("in_flight", {})
            record = in_flight.get(call_id)
            if record is None or "deny_text" not in record:
                return None
            del in_flight[call_id]
            return self._denied(
                state, call_id, tool_name, record["command"], record["cwd"],
                record["deny_text"], True,
            )

        return self._transact(step)

    def _denied(
        self,
        state: dict,
        call_id: str,
        tool_name: str,
        command: object,
        cwd: object,
        deny_text: str,
        written: bool,
    ) -> bool:
        window = state.get("window")
        if window is not None and window.get("next", {}).get("call_id") == call_id:
            self._close_with_verdict(state, window, "intervened")
        if not written:
            _note(state, "deny_write_failed")
            return False
        return self._arm(
            state,
            source="hook_deny",
            call_id=call_id,
            tool_name=tool_name,
            command=command,
            cwd=cwd,
            deny_text=deny_text,
            delivered=True,
        )

    def observe_post(
        self,
        host_session_id: object,
        call_id: object,
        tool_name: str,
        *,
        failed: bool,
        interrupted: bool = False,
    ) -> None:
        """A completion: close the window when this was its next call."""

        def step(state: dict) -> None:
            if not _host_ok(state, host_session_id):
                return
            if not isinstance(call_id, str) or not call_id:
                return
            state.setdefault("in_flight", {}).pop(call_id, None)
            window = state.get("window")
            if (
                window is None
                or window["state"] != "next_call"
                or window["next"]["call_id"] != call_id
            ):
                return
            if tool_name == MCP_TOOL:
                # The supervised server decodes its own result; a hook
                # completion it did not claim carries nothing decodable.
                outcome = "undecodable"
            elif interrupted:
                outcome = "host_cancelled"
            else:
                outcome = "error" if failed else "success"
            self._close_with_verdict(state, window, outcome, error_class="tool_failure")

        self._transact(step)

    # ------------------------------------------------------------------
    # Supervised MCP results
    # ------------------------------------------------------------------

    def mcp_result(
        self,
        *,
        command: str,
        cwd: str,
        status: str,
        is_error: bool,
        host_cancelled: bool,
        termination_proven: bool,
        cancel_guidance: str | None,
    ) -> McpTicket:
        """Classify a supervised result; claim or arm, never change the payload."""

        def step(state: dict) -> McpTicket:
            if state.get("host_session_id") is None:
                _note(state, "unbound")
                return McpTicket()
            registration = state.get("mcp_instance")
            epoch = state.get("epoch", 0)
            if registration is None or registration.get("epoch") != epoch:
                state["mcp_instance"] = {"epoch": epoch, "id": self._instance}
            elif registration.get("id") != self._instance:
                _note(state, "mcp_instance_conflict")
                return McpTicket()
            in_flight = state.setdefault("in_flight", {})
            candidates = [
                key
                for key, record in in_flight.items()
                if record.get("tool") == MCP_TOOL
                and record.get("turn") == state.get("turn", 0)
            ]
            if len(candidates) != 1:
                _note(state, "mcp_correlation_ambiguous")
                return McpTicket()
            call_id = candidates[0]
            record = in_flight[call_id]
            if record.get("command") != command or record.get("cwd") != normalize_cwd(cwd):
                _note(state, "mcp_correlation_mismatch")
                return McpTicket()
            # The server has the result: the call is no longer in flight, and
            # the hook's later completion for it becomes a no-op.
            in_flight.pop(call_id)
            if status == "cancelled_by_user_cleanup":
                outcome = "intervened"
            elif host_cancelled:
                outcome = "host_cancelled"
            elif status == "completed" and not is_error:
                outcome = "success"
            elif is_error and status in ("failed", "timed_out"):
                outcome = "error"
            else:
                outcome = "undecodable"
            append_text = None
            claim_id = None
            window = state.get("window")
            if (
                window is not None
                and window["state"] == "next_call"
                and window["next"]["call_id"] == call_id
                and self._window_current(state, window)
            ):
                signal = self._classify(state, window, outcome)
                if signal == RETRY_AFTER_INTERVENTION and outcome != "intervened":
                    claim = self._claim(state, window)
                    if claim is not None:
                        claim_id = claim.claim_id
                        append_text = claim.text
                self._close_with_verdict(
                    state,
                    window,
                    outcome,
                    error_class=status,
                    claim_id=claim_id,
                )
            arm_id = None
            if (
                status == "cancelled_by_user_cleanup"
                and termination_proven
                and isinstance(cancel_guidance, str)
                and cancel_guidance
            ):
                armed = self._arm(
                    state,
                    source="mcp_cancel",
                    call_id=call_id,
                    tool_name=MCP_TOOL,
                    command=command,
                    cwd=cwd,
                    deny_text=cancel_guidance,
                    delivered=False,
                )
                arm_id = call_id if armed else None
            return McpTicket(
                call_id=call_id,
                append_text=append_text,
                claim_id=claim_id,
                arm_id=arm_id,
            )

        return self._transact(step, default=McpTicket())

    def mcp_written(self, ticket: McpTicket, written: bool) -> None:
        """Settle the claim and the pending arm once the response went out."""
        if ticket.claim_id is None and ticket.arm_id is None:
            return

        def step(state: dict) -> None:
            if ticket.claim_id is not None:
                for fact in state.get("facts", []):
                    if fact.get("claim_id") == ticket.claim_id:
                        fact["emission"] = "written" if written else "write_failed"
            window = state.get("window")
            if (
                ticket.arm_id is not None
                and window is not None
                and window["call_id"] == ticket.arm_id
                and not window.get("delivered")
            ):
                if written:
                    window["delivered"] = True
                else:
                    _close(state, "cancel_write_failed")

        self._transact(step)

    def read_state(self) -> dict | None:
        """The current state, for tests and offline replay only."""
        return self._transact(lambda state: json.loads(json.dumps(state)))

    # ------------------------------------------------------------------
    # Internals (all run inside one transaction)
    # ------------------------------------------------------------------

    def _window_current(self, state: dict, window: dict) -> bool:
        if window.get("turn") != state.get("turn", 0):
            _close(state, "stale_turn")
            return False
        if window.get("revision") != self._revision:
            _close(state, "revision_changed")
            return False
        return True

    def _fact(self, state: dict, window: dict) -> InterventionFact:
        return InterventionFact(
            host_session_id=state["host_session_id"],
            turn=window["turn"],
            call_id=window["call_id"],
            source=window["source"],
            identity=CommandIdentity(**window["identity"]),
            cwd=window["cwd"],
            deny_text=window["deny_text"],
            revision=window["revision"],
        )

    def _classify(self, state: dict, window: dict, outcome: str) -> str:
        record = window["next"]
        call = NextCall(
            host_session_id=state["host_session_id"],
            turn=record["turn"],
            call_id=record["call_id"],
            identity=command_identity(record["tool"], record["command"]),
            cwd=record["cwd"],
            outcome=outcome,  # type: ignore[arg-type]
            single_next=True,
        )
        return classify_next_call(self._fact(state, window), call)

    def _close_with_verdict(
        self,
        state: dict,
        window: dict,
        outcome: str,
        *,
        error_class: str | None = None,
        claim_id: str | None = None,
    ) -> None:
        signal = self._classify(state, window, outcome)
        extra: dict = {"signal": signal, "next_call_id": window["next"]["call_id"]}
        if signal == NEXT_TOOL_ERROR:
            extra["error_class"] = error_class
        if claim_id is None:
            claim_id = window.get("claim_id")
        if claim_id is not None:
            extra["claim_id"] = claim_id
        _close(state, "next_call_closed", **extra)

    def _claim(self, state: dict, window: dict) -> Claim | None:
        if window.get("claim_id") is not None:
            return None
        if not window.get("delivered"):
            _note(state, "intervention_not_delivered")
            return None
        consumed = state.setdefault("consumed", [])
        anchor = window["anchor"]
        if anchor in consumed:
            _note(state, "quota_used")
            return None
        consumed.append(anchor)
        claim_id = uuid.uuid4().hex
        window["claim_id"] = claim_id
        _append_fact(
            state,
            {
                "kind": "claim",
                "claim_id": claim_id,
                "signal": RETRY_AFTER_INTERVENTION,
                "intervention_call_id": window["call_id"],
                "next_call_id": window["next"]["call_id"],
                "text_sha256": text_sha256(window["deny_text"]),
                "emission": "delivery_unknown" if self.mode == "guide" else "observed",
            },
        )
        return Claim(
            claim_id=claim_id,
            text=window["deny_text"] if self.mode == "guide" else None,
        )

    def _arm(
        self,
        state: dict,
        *,
        source: str,
        call_id: str,
        tool_name: str,
        command: object,
        cwd: object,
        deny_text: str,
        delivered: bool,
    ) -> bool:
        identity = command_identity(tool_name, command)
        if identity is None:
            _note(state, "no_command_identity")
            return False
        if state.get("window") is not None:
            _close(state, "ambiguous_overlap")
            return False
        others = [key for key in state.get("in_flight", {}) if key != call_id]
        if others:
            _note(state, "ambiguous_overlap")
            return False
        anchor = state.get("aliases", {}).get(identity.strict, identity.strict)
        if anchor in state.get("consumed", []):
            _note(state, "anchor_consumed")
            return False
        state["window"] = {
            "state": "pending",
            "turn": state.get("turn", 0),
            "revision": self._revision,
            "source": source,
            "call_id": call_id,
            "identity": {
                "strict": identity.strict,
                "effective": identity.effective,
                "directory_stable": identity.directory_stable,
            },
            "cwd": normalize_cwd(cwd),
            "deny_text": deny_text,
            "anchor": anchor,
            "delivered": delivered,
        }
        return True

    def _transact(
        self,
        step: Callable[[dict], object],
        *,
        create: bool = False,
        default: object = None,
    ):
        try:
            return self._run_transaction(step, create=create)
        except (_Abstain, sqlite3.Error, OSError, ValueError, KeyError, TypeError):
            return default

    def _run_transaction(self, step: Callable[[dict], object], *, create: bool):
        path = Path(self._path)
        if not create and not path.exists():
            raise _Abstain("state_missing")
        if create:
            path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(
            str(path), timeout=self._busy_timeout, isolation_level=None
        )
        try:
            connection.execute("BEGIN IMMEDIATE")
            try:
                if create:
                    connection.execute(
                        "CREATE TABLE IF NOT EXISTS followup_state ("
                        "id INTEGER PRIMARY KEY CHECK (id = 1), body TEXT NOT NULL)"
                    )
                row = connection.execute(
                    "SELECT body FROM followup_state WHERE id = 1"
                ).fetchone()
                if row is None:
                    if not create:
                        raise _Abstain("state_missing")
                    state = self._fresh_state()
                else:
                    state = json.loads(row[0])
                self._check_state(state)
                result = step(state)
                body = json.dumps(state, ensure_ascii=False, sort_keys=True)
                connection.execute(
                    "INSERT OR REPLACE INTO followup_state (id, body) VALUES (1, ?)",
                    (body,),
                )
                connection.execute("COMMIT")
                return result
            except BaseException:
                connection.execute("ROLLBACK")
                raise
        finally:
            connection.close()

    def _fresh_state(self) -> dict:
        return {
            "version": STATE_VERSION,
            "product_session_id": self._product_session_id,
            "host_session_id": None,
            "epoch": 0,
            "turn": 0,
            "disabled": None,
            "mcp_instance": None,
            "in_flight": {},
            "window": None,
            "consumed": [],
            "aliases": {},
            "facts": [],
            "reasons": [],
        }

    def _check_state(self, state: object) -> None:
        if (
            not isinstance(state, dict)
            or state.get("version") != STATE_VERSION
            or state.get("product_session_id") != self._product_session_id
        ):
            raise _Abstain("state_invalid")
        if state.get("disabled"):
            raise _Abstain(state["disabled"])


def _host_ok(state: dict, host_session_id: object) -> bool:
    host = state.get("host_session_id")
    if host is None:
        _note(state, "unbound")
        return False
    if host_session_id != host:
        state["disabled"] = "host_session_conflict"
        _note(state, "host_session_conflict")
        return False
    return True


def _ticket_for(window: dict | None, call_id: str, tool_name: str) -> PreTicket:
    if (
        window is not None
        and window.get("state") == "next_call"
        and window["next"]["call_id"] == call_id
    ):
        return PreTicket(
            call_id=call_id,
            tool_name=tool_name,
            next_call=True,
            retry=bool(window.get("retry")),
        )
    return PreTicket(call_id=call_id, tool_name=tool_name)


def _record_alias(state: dict, window: dict) -> bool:
    """Map a verified wrapper's strict identity to the window's anchor."""
    identity = command_identity(window["next"]["tool"], window["next"]["command"])
    if identity is None:
        return False
    aliases = state.setdefault("aliases", {})
    anchor = window["anchor"]
    if identity.strict == anchor:
        return True
    existing = aliases.get(identity.strict)
    if existing is not None and existing != anchor:
        return False
    aliases[identity.strict] = anchor
    return True


def _close(state: dict, reason: str, **extra) -> None:
    window = state.get("window")
    if window is None:
        return
    fact = {
        "kind": "window",
        "reason": reason,
        "source": window["source"],
        "intervention_call_id": window["call_id"],
        "text_sha256": text_sha256(window["deny_text"]),
    }
    fact.update(extra)
    _append_fact(state, fact)
    state["window"] = None


def _append_fact(state: dict, fact: dict) -> None:
    facts = state.setdefault("facts", [])
    facts.append(fact)
    del facts[:-_FACT_LIMIT]


def _note(state: dict, reason: str) -> None:
    reasons = state.setdefault("reasons", [])
    if reason not in reasons:
        reasons.append(reason)
