"""Host-neutral single-agent Agent-as-Supervisor controller.

The supervisor is an extra LLM that reviews a step before the host delivers
it.  Reviewing every step is expensive, so a rule filter first decides whether
a step looks suspicious:

* the host denied the step (``status == "denied"``);
* the run has reached a configured streak of consecutive errors;
* the tool output is unusually long;
* the same tool call was already issued inside the recent window.

Only a step that trips one of those rules is sent to the pluggable
:class:`SupervisorClient`.  Normal steps are allowed with zero LLM overhead.

The reviewed text is the assistant reply (``StepEvent.assistant_text``).
``action="block"`` blocks the step even when there is no reply text.  A
rewrite is delivered as ``delivered_text``, but its receipt keeps
``applied_to_next_request=False`` until the host proves the text reached the
next model request through :meth:`SupervisorController.confirm_applied`.

Supervisor usage is re-tagged as :attr:`UsageRole.BASELINE_SUPERVISOR`, so it
is accounted as baseline overhead and never disappears into the main agent's
net cost.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol

from src.engine.evaluation.baselines.step_event import (
    BaselineEffectReceipt,
    StepEvent,
)
from src.engine.modeling.metrics.rq4_accounting import (
    RawUsageRecord,
    TrajectoryLedger,
    UsageRole,
    make_attempt_id,
)

_BASELINE_NAME = "agent_as_supervisor"
_ACTOR = "on_step"


@dataclass(frozen=True)
class SupervisorResponse:
    """One supervisor verdict and the overhead it consumed."""

    action: Literal["allow", "rewrite", "block"]
    rewritten_text: str | None
    rationale: str
    usage: RawUsageRecord | None = None


class SupervisorClient(Protocol):
    """Pluggable supervisor backend (a real model or a test double)."""

    def review(
        self,
        event: StepEvent,
        history: Sequence[StepEvent],
    ) -> SupervisorResponse:
        """Review the current step with the prior history as context."""
        ...


@dataclass(frozen=True)
class SupervisorDecision:
    """The delivered step text and the accounting receipt behind it."""

    triggered_llm: bool
    action: Literal["allow", "rewrite", "block"]
    original_text: str
    delivered_text: str
    receipt: BaselineEffectReceipt
    overhead_usage: RawUsageRecord | None = None
    receipt_id: str = ""


def _tool_signature(event: StepEvent) -> tuple[str, str] | None:
    """Stable identity of a tool call, or ``None`` for non-tool steps."""
    name = (event.tool_name or "").strip()
    if not name:
        return None
    try:
        payload = json.dumps(
            dict(event.tool_input or {}),
            sort_keys=True,
            ensure_ascii=False,
            default=repr,
        )
    except (TypeError, ValueError):
        payload = repr(event.tool_input)
    return (name.casefold(), payload)


def _event_digest(event: StepEvent) -> str:
    """Content fingerprint used to reject a reused receipt key."""
    try:
        payload = json.dumps(
            dict(event.tool_input or {}),
            sort_keys=True,
            ensure_ascii=False,
            default=repr,
        )
    except (TypeError, ValueError):
        payload = repr(event.tool_input)
    return json.dumps(
        [
            event.session_id,
            event.message_id,
            event.call_id,
            event.tool_name,
            payload,
            event.tool_output,
            event.status,
            event.is_final_answer,
            event.cwd,
            event.assistant_text,
        ],
        ensure_ascii=False,
    )


def _with_note(note: str, suffix: str) -> str:
    return f"{note}: {suffix}" if note else suffix


@dataclass
class _SupervisorEntry:
    """One reviewed receipt: input fingerprint, proposal and confirmation."""

    digest: str
    decision: "SupervisorDecision"
    original_text: str
    candidate_text: str
    receipt: BaselineEffectReceipt
    evidence: tuple[str, str] | None = None
    resolution: Literal["applied", "original", "conflict"] | None = None


class SupervisorController:
    """Rule-filtered supervisor with independent overhead accounting.

    ``history_limit`` bounds the context handed to the client and the memory
    held between steps.  ``repetition_window`` is how many recent steps the
    duplicate-tool rule looks back over.
    """

    def __init__(
        self,
        client: SupervisorClient,
        *,
        history_limit: int = 64,
        repetition_window: int = 8,
        error_streak_threshold: int = 2,
        long_output_chars: int = 4000,
        ledger: TrajectoryLedger | None = None,
        run_id: str = "",
        model_id: str = "",
    ) -> None:
        if ledger is not None and (not run_id or not model_id):
            raise ValueError("ledger requires non-empty run_id and model_id")
        self.client = client
        self.history_limit = max(1, int(history_limit))
        self.repetition_window = max(1, int(repetition_window))
        self.error_streak_threshold = max(1, int(error_streak_threshold))
        self.long_output_chars = max(1, int(long_output_chars))
        self.ledger = ledger
        self.run_id = run_id
        self.model_id = model_id
        self.overhead_usages: list[RawUsageRecord] = []
        self._history: list[StepEvent] = []
        self._entries: dict[str, _SupervisorEntry] = {}
        self._auto_key = 0

    def reset(self) -> None:
        """Forget local history, receipts and overhead; keep the ledger."""
        self._history.clear()
        self.overhead_usages.clear()
        self._entries.clear()
        self._auto_key = 0

    def confirm_applied(
        self,
        receipt: BaselineEffectReceipt,
    ) -> BaselineEffectReceipt:
        """Retired naked promotion; use :meth:`confirm_delivery` instead."""
        raise ValueError(
            "confirm_applied cannot prove delivery; use confirm_delivery "
            "with the receipt key and the next request text"
        )

    def confirm_delivery(
        self,
        receipt_id: str,
        *,
        next_request_id: str,
        observed_text: str,
    ) -> BaselineEffectReceipt:
        """Confirm what actually reached the next model request.

        Only a receipt minted by this instance can be confirmed.  Matching the
        exact candidate proves application; seeing the original text leaves
        the receipt unapplied; anything else is recorded as a conflict and is
        not confirmed.  Repeating the same evidence is idempotent, while a
        different observation for the same receipt raises.
        """
        if not isinstance(next_request_id, str) or not next_request_id.strip():
            raise ValueError("next_request_id must be non-empty")
        entry = self._entries.get(receipt_id)
        if entry is None:
            raise ValueError(f"unknown receipt: {receipt_id!r}")

        evidence = (next_request_id, observed_text)
        if entry.evidence is not None:
            if entry.evidence == evidence:
                return entry.receipt
            raise ValueError("receipt evidence conflict")

        entry.evidence = evidence
        if observed_text == entry.candidate_text:
            entry.resolution = "applied"
            entry.receipt = replace(
                entry.receipt, applied_to_next_request=True
            )
        elif observed_text == entry.original_text:
            entry.resolution = "original"
            entry.receipt = replace(
                entry.receipt, applied_to_next_request=False
            )
        else:
            entry.resolution = "conflict"
            entry.receipt = replace(
                entry.receipt,
                applied_to_next_request=False,
                note=_with_note(entry.receipt.note, "delivery_conflict"),
            )
        return entry.receipt

    def on_step(
        self,
        event: StepEvent,
        *,
        receipt_id: str | None = None,
    ) -> SupervisorDecision:
        """Apply the rule filter, then optionally consult the supervisor."""
        key = self._receipt_key(receipt_id)
        digest = _event_digest(event)
        existing = self._entries.get(key)
        if existing is not None:
            if existing.digest != digest:
                raise ValueError("receipt input conflict")
            if existing.receipt is existing.decision.receipt:
                return existing.decision
            return replace(existing.decision, receipt=existing.receipt)

        original_text = event.assistant_text
        trigger_reason = self._review_reason(event)
        prior_history = tuple(self._history)
        self._history.append(event)
        if len(self._history) > self.history_limit:
            del self._history[: -self.history_limit]

        if trigger_reason is None:
            decision = SupervisorDecision(
                triggered_llm=False,
                action="allow",
                original_text=original_text,
                delivered_text=original_text,
                receipt=BaselineEffectReceipt(
                    baseline_name=_BASELINE_NAME,
                    action="allow",
                    original_chars=len(original_text),
                    delivered_chars=len(original_text),
                    note="rule_filter_allow",
                ),
                receipt_id=key,
            )
            self._store(key, digest, decision, original_text, original_text)
            return decision

        attempt_id, index = self._begin_attempt(key)
        response: SupervisorResponse | None = None
        failure: Literal["timeout", "client_error"] | None = None
        try:
            response = self.client.review(event, prior_history)
        except TimeoutError:
            failure = "timeout"
        except Exception:  # noqa: BLE001 - recorded as an auditable failure
            failure = "client_error"
        overhead_usage = self._finish_attempt(
            attempt_id, index, response, failure
        )

        if failure is not None:
            note = _with_note(trigger_reason, failure)
            decision = SupervisorDecision(
                triggered_llm=True,
                action="allow",
                original_text=original_text,
                delivered_text=original_text,
                receipt=BaselineEffectReceipt(
                    baseline_name=_BASELINE_NAME,
                    action="allow",
                    original_chars=len(original_text),
                    delivered_chars=len(original_text),
                    note=note,
                ),
                overhead_usage=overhead_usage,
                receipt_id=key,
            )
            self._store(key, digest, decision, original_text, original_text)
            return decision

        assert response is not None
        if response.action == "rewrite":
            delivered_text = (
                response.rewritten_text
                if response.rewritten_text is not None
                else original_text
            )
            receipt_action = "rewrite"
        elif response.action == "block":
            delivered_text = ""
            receipt_action = "block_pre"
        else:
            delivered_text = original_text
            receipt_action = "allow"

        note = trigger_reason
        if response.rationale:
            note = f"{trigger_reason}: {response.rationale}"

        decision = SupervisorDecision(
            triggered_llm=True,
            action=response.action,
            original_text=original_text,
            delivered_text=delivered_text,
            receipt=BaselineEffectReceipt(
                baseline_name=_BASELINE_NAME,
                action=receipt_action,
                original_chars=len(original_text),
                delivered_chars=len(delivered_text),
                note=note,
            ),
            overhead_usage=overhead_usage,
            receipt_id=key,
        )
        self._store(key, digest, decision, original_text, delivered_text)
        return decision

    def _review_reason(self, event: StepEvent) -> str | None:
        """Return the first matching rule, or ``None`` for a normal step."""
        if event.status == "denied":
            return "denied_status"

        if event.status == "error":
            trailing_errors = 0
            for previous in reversed(self._history):
                if previous.status != "error":
                    break
                trailing_errors += 1
            if trailing_errors + 1 >= self.error_streak_threshold:
                return "consecutive_errors"

        if len(event.tool_output) >= self.long_output_chars:
            return "long_output"

        signature = _tool_signature(event)
        if signature is not None:
            window = self._history[-self.repetition_window :]
            if any(
                _tool_signature(previous) == signature
                for previous in window
            ):
                return "repeated_tool_call"

        return None

    def _receipt_key(self, receipt_id: str | None) -> str:
        if receipt_id is not None:
            if not isinstance(receipt_id, str) or not receipt_id.strip():
                raise ValueError("receipt_id must be non-empty")
            return receipt_id
        self._auto_key += 1
        return f"supervisor-auto-{self._auto_key}"

    def _store(
        self,
        key: str,
        digest: str,
        decision: SupervisorDecision,
        original_text: str,
        candidate_text: str,
    ) -> None:
        self._entries[key] = _SupervisorEntry(
            digest=digest,
            decision=decision,
            original_text=original_text,
            candidate_text=candidate_text,
            receipt=decision.receipt,
        )

    def _begin_attempt(self, request_id: str) -> tuple[str, int]:
        """Book the unknown placeholder immediately before the client call."""
        attempt_id = make_attempt_id(
            self.run_id or "local", _ACTOR, request_id, 1
        )
        placeholder = RawUsageRecord(
            role=UsageRole.BASELINE_SUPERVISOR,
            model_id=self.model_id,
            attempt_id=attempt_id,
            status="unknown",
        )
        if self.ledger is not None:
            self.ledger.record_usage(placeholder, revision=0)
        self.overhead_usages.append(placeholder)
        return attempt_id, len(self.overhead_usages) - 1

    def _finish_attempt(
        self,
        attempt_id: str,
        index: int,
        response: SupervisorResponse | None,
        failure: Literal["timeout", "client_error"] | None,
    ) -> RawUsageRecord:
        """Replace the placeholder with the final observation (C12 revision)."""
        if failure == "timeout":
            final = self._terminal_record(attempt_id, "timeout")
        elif failure == "client_error":
            final = self._terminal_record(attempt_id, "error")
        elif response is None or response.usage is None:
            final = self._terminal_record(attempt_id, "unknown")
        else:
            if self.model_id and response.usage.model_id != self.model_id:
                raise ValueError(
                    "usage model mismatch: "
                    f"{response.usage.model_id!r} != {self.model_id!r}"
                )
            final = replace(
                response.usage,
                role=UsageRole.BASELINE_SUPERVISOR,
                attempt_id=attempt_id,
            )
        if self.ledger is not None:
            self.ledger.record_usage(final, revision=1)
        self.overhead_usages[index] = final
        return final

    def _terminal_record(
        self,
        attempt_id: str,
        status: Literal["ok", "error", "timeout", "unknown"],
    ) -> RawUsageRecord:
        return RawUsageRecord(
            role=UsageRole.BASELINE_SUPERVISOR,
            model_id=self.model_id,
            attempt_id=attempt_id,
            status=status,
        )
