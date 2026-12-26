"""Host-neutral CoACT tool-output compressor.

CoACT compresses a tool result against the current focus before the host puts
it back into the next model request.  Compression is not always worthwhile or
possible, so the controller bypasses it when:

* the tool call did not succeed (``non_ok_status``);
* the output is already shorter than ``CoactConfig.min_output_chars``
  (``short_output``);
* no focus query is available (``missing_focus``).

A bypass costs zero LLM calls but still counts in the evaluation denominator:
:meth:`CoactController.compression_stats` divides by every output the
controller saw, not only the compressed ones.

The returned receipt keeps ``applied_to_next_request=False``: compression is
only proven to save tokens once the host confirms the compressed text was
actually sent on the next model request.  Compressor usage is re-tagged as
:attr:`UsageRole.BASELINE_COACT` so it is counted as baseline overhead.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol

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

_BASELINE_NAME = "coact"
_ACTOR = "on_tool_output"

_BypassReason = Literal[
    "short_output",
    "missing_focus",
    "non_ok_status",
]

_FailureReason = Literal["timeout", "client_error", "invalid_output"]


@dataclass(frozen=True)
class CompressorResponse:
    """Compressed tool output and the overhead the compressor consumed."""

    compressed_text: str
    usage: RawUsageRecord | None = None


class CompressorClient(Protocol):
    """Pluggable compressor backend (a real model or a test double)."""

    def compress(
        self,
        tool_output: str,
        *,
        focus_query: str,
    ) -> CompressorResponse:
        """Compress ``tool_output`` while preserving ``focus_query``."""
        ...


@dataclass(frozen=True)
class CoactConfig:
    """Thresholds below which compression is not attempted."""

    min_output_chars: int = 800

    def __post_init__(self) -> None:
        if self.min_output_chars < 0:
            raise ValueError("min_output_chars must be non-negative")


@dataclass(frozen=True)
class CoactDecision:
    """Delivered tool output, bypass reason, and its accounting receipt."""

    bypassed: bool
    bypass_reason: Literal[
        "none",
        "short_output",
        "missing_focus",
        "non_ok_status",
        "timeout",
        "client_error",
        "invalid_output",
    ]
    original_text: str
    delivered_text: str
    receipt: BaselineEffectReceipt
    overhead_usage: RawUsageRecord | None = None
    receipt_id: str = ""


def _event_digest(event: StepEvent, focus_query: str | None) -> str:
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
            focus_query,
        ],
        ensure_ascii=False,
    )


def _with_note(note: str, suffix: str) -> str:
    return f"{note}: {suffix}" if note else suffix


@dataclass
class _OutputRecord:
    """Accounting row for one evaluated tool output."""

    digest: str
    decision: CoactDecision
    original_text: str
    candidate_text: str
    receipt: BaselineEffectReceipt
    kind: Literal["candidate", "bypass", "failure"]
    original_chars: int
    delivered_chars: int
    candidate_chars: int | None
    state: Literal["pending", "applied", "original", "conflict", "none"]
    evidence: tuple[str, str] | None = None


class CoactController:
    """Stateful compressor with bypass-aware accounting.

    Bypassed outputs add their full text to ``total_delivered_chars`` because
    the host still delivers them unchanged; this keeps the reported reduction
    ratio on the full evaluated denominator.
    """

    def __init__(
        self,
        client: CompressorClient,
        *,
        config: CoactConfig | None = None,
        ledger: TrajectoryLedger | None = None,
        run_id: str = "",
        model_id: str = "",
    ) -> None:
        if ledger is not None and (not run_id or not model_id):
            raise ValueError("ledger requires non-empty run_id and model_id")
        self.client = client
        self.config = config if config is not None else CoactConfig()
        self.ledger = ledger
        self.run_id = run_id
        self.model_id = model_id
        self.overhead_usages: list[RawUsageRecord] = []
        self._entries: dict[str, _OutputRecord] = {}
        self._outputs: list[_OutputRecord] = []
        self._auto_key = 0

    def reset(self) -> None:
        """Forget local counters, receipts and overhead; keep the ledger."""
        self.overhead_usages.clear()
        self._entries.clear()
        self._outputs.clear()
        self._auto_key = 0

    def on_tool_output(
        self,
        event: StepEvent,
        *,
        focus_query: str | None,
        receipt_id: str | None = None,
    ) -> CoactDecision:
        """Compress one tool output or explain why it was bypassed."""
        key = self._receipt_key(receipt_id)
        digest = _event_digest(event, focus_query)
        existing = self._entries.get(key)
        if existing is not None:
            if existing.digest != digest:
                raise ValueError("receipt input conflict")
            if existing.receipt is existing.decision.receipt:
                return existing.decision
            return replace(existing.decision, receipt=existing.receipt)

        original_text = event.tool_output
        bypass_reason = self._bypass_reason(event, focus_query)
        if bypass_reason is not None:
            # Rule bypasses are decided before any client call, so they never
            # book compressor overhead.
            return self._record_bypass(
                key, digest, bypass_reason, original_text
            )

        # ``_bypass_reason`` rejects both ``None`` and blank focus queries, so
        # this fallback can only turn a guarded value into ``str``.
        focus = focus_query or ""
        attempt_id, index = self._begin_attempt(key)
        response: CompressorResponse | None = None
        failure: Literal["timeout", "client_error"] | None = None
        try:
            response = self.client.compress(
                original_text,
                focus_query=focus,
            )
        except TimeoutError:
            failure = "timeout"
        except Exception:  # noqa: BLE001 - recorded as an auditable failure
            failure = "client_error"
        overhead_usage = self._finish_attempt(
            attempt_id, index, response, failure
        )

        if failure is not None:
            return self._record_failure(
                key, digest, original_text, failure, overhead_usage
            )

        assert response is not None
        candidate = response.compressed_text
        if (
            not isinstance(candidate, str)
            or candidate == ""
            or len(candidate) >= len(original_text)
        ):
            return self._record_failure(
                key, digest, original_text, "invalid_output", overhead_usage
            )

        decision = CoactDecision(
            bypassed=False,
            bypass_reason="none",
            original_text=original_text,
            delivered_text=candidate,
            receipt=BaselineEffectReceipt(
                baseline_name=_BASELINE_NAME,
                action="compress",
                original_chars=len(original_text),
                delivered_chars=len(candidate),
                note="",
            ),
            overhead_usage=overhead_usage,
            receipt_id=key,
        )
        self._store(
            key,
            _OutputRecord(
                digest=digest,
                decision=decision,
                original_text=original_text,
                candidate_text=candidate,
                receipt=decision.receipt,
                kind="candidate",
                original_chars=len(original_text),
                # A candidate is not booked as received until the host shows
                # it in the next request; fall back to the original length.
                delivered_chars=len(original_text),
                candidate_chars=len(candidate),
                state="pending",
            ),
        )
        return decision

    def confirm_delivery(
        self,
        receipt_id: str,
        *,
        next_request_id: str,
        observed_text: str,
    ) -> BaselineEffectReceipt:
        """Confirm what actually reached the next model request.

        Matching the exact candidate proves the compression and books its
        length.  Seeing the original means zero improvement; any other text
        is recorded as a conflict and is not confirmed.  Repeating the same
        evidence is idempotent, while a different observation raises.
        """
        if not isinstance(next_request_id, str) or not next_request_id.strip():
            raise ValueError("next_request_id must be non-empty")
        record = self._entries.get(receipt_id)
        if record is None:
            raise ValueError(f"unknown receipt: {receipt_id!r}")

        evidence = (next_request_id, observed_text)
        if record.evidence is not None:
            if record.evidence == evidence:
                return record.receipt
            raise ValueError("receipt evidence conflict")

        record.evidence = evidence
        if observed_text == record.candidate_text:
            record.state = "applied"
            record.delivered_chars = record.candidate_chars or 0
            record.receipt = replace(
                record.receipt, applied_to_next_request=True
            )
        elif observed_text == record.original_text:
            record.state = "original"
            record.delivered_chars = record.original_chars
            record.receipt = replace(
                record.receipt, applied_to_next_request=False
            )
        else:
            record.state = "conflict"
            record.delivered_chars = record.original_chars
            record.receipt = replace(
                record.receipt,
                applied_to_next_request=False,
                note=_with_note(record.receipt.note, "delivery_conflict"),
            )
        return record.receipt

    def compression_stats(self) -> dict[str, Any]:
        """Accounting split of every evaluated output.

        ``total = candidate + rule bypass + failure``.  Rule bypasses and
        failures fall back to the original text, so they join the original
        denominator with zero improvement.  While any candidate still lacks
        delivery evidence the whole ratio is ``None`` (NA), and
        ``confirmed_coverage_ratio`` reports how much of the candidate set has
        been checked instead.
        """
        candidates = [
            record for record in self._outputs if record.kind == "candidate"
        ]
        pending = sum(
            1 for record in candidates if record.state == "pending"
        )
        confirmed = sum(
            1 for record in candidates if record.state == "applied"
        )
        resolved = sum(
            1 for record in candidates if record.state != "pending"
        )
        total_original_chars = sum(
            record.original_chars for record in self._outputs
        )
        total_delivered_chars = sum(
            record.delivered_chars for record in self._outputs
        )
        if pending == 0 and total_original_chars > 0:
            reduction_ratio: float | None = (
                total_original_chars - total_delivered_chars
            ) / total_original_chars
        else:
            reduction_ratio = None
        coverage: float | None = (
            resolved / len(candidates) if candidates else None
        )
        return {
            "total_evaluated_outputs": len(self._outputs),
            "candidate_outputs": len(candidates),
            "compressed_outputs": len(candidates),
            "bypassed_outputs": sum(
                1 for record in self._outputs if record.kind == "bypass"
            ),
            "failed_outputs": sum(
                1 for record in self._outputs if record.kind == "failure"
            ),
            "pending_confirmations": pending,
            "confirmed_outputs": confirmed,
            "total_original_chars": total_original_chars,
            "total_delivered_chars": total_delivered_chars,
            "effective_char_reduction_ratio": reduction_ratio,
            "confirmed_coverage_ratio": coverage,
        }

    def _bypass_reason(
        self,
        event: StepEvent,
        focus_query: str | None,
    ) -> _BypassReason | None:
        if event.status != "ok":
            return "non_ok_status"
        if len(event.tool_output) < self.config.min_output_chars:
            return "short_output"
        if focus_query is None or not focus_query.strip():
            return "missing_focus"
        return None

    def _receipt_key(self, receipt_id: str | None) -> str:
        if receipt_id is not None:
            if not isinstance(receipt_id, str) or not receipt_id.strip():
                raise ValueError("receipt_id must be non-empty")
            return receipt_id
        self._auto_key += 1
        return f"coact-auto-{self._auto_key}"

    def _store(self, key: str, record: _OutputRecord) -> None:
        self._entries[key] = record
        self._outputs.append(record)

    def _record_bypass(
        self,
        key: str,
        digest: str,
        reason: _BypassReason,
        original_text: str,
    ) -> CoactDecision:
        decision = CoactDecision(
            bypassed=True,
            bypass_reason=reason,
            original_text=original_text,
            delivered_text=original_text,
            receipt=BaselineEffectReceipt(
                baseline_name=_BASELINE_NAME,
                action="bypass",
                original_chars=len(original_text),
                delivered_chars=len(original_text),
                note=reason,
            ),
            receipt_id=key,
        )
        self._store(
            key,
            _OutputRecord(
                digest=digest,
                decision=decision,
                original_text=original_text,
                candidate_text=original_text,
                receipt=decision.receipt,
                kind="bypass",
                original_chars=len(original_text),
                delivered_chars=len(original_text),
                candidate_chars=len(original_text),
                state="none",
            ),
        )
        return decision

    def _record_failure(
        self,
        key: str,
        digest: str,
        original_text: str,
        reason: _FailureReason,
        overhead_usage: RawUsageRecord,
    ) -> CoactDecision:
        decision = CoactDecision(
            bypassed=True,
            bypass_reason=reason,
            original_text=original_text,
            delivered_text=original_text,
            receipt=BaselineEffectReceipt(
                baseline_name=_BASELINE_NAME,
                action="bypass",
                original_chars=len(original_text),
                delivered_chars=len(original_text),
                note=reason,
            ),
            overhead_usage=overhead_usage,
            receipt_id=key,
        )
        self._store(
            key,
            _OutputRecord(
                digest=digest,
                decision=decision,
                original_text=original_text,
                candidate_text=original_text,
                receipt=decision.receipt,
                kind="failure",
                original_chars=len(original_text),
                delivered_chars=len(original_text),
                candidate_chars=len(original_text),
                state="none",
            ),
        )
        return decision

    def _begin_attempt(self, request_id: str) -> tuple[str, int]:
        """Book the unknown placeholder immediately before the client call."""
        attempt_id = make_attempt_id(
            self.run_id or "local", _ACTOR, request_id, 1
        )
        placeholder = RawUsageRecord(
            role=UsageRole.BASELINE_COACT,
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
        response: CompressorResponse | None,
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
                role=UsageRole.BASELINE_COACT,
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
            role=UsageRole.BASELINE_COACT,
            model_id=self.model_id,
            attempt_id=attempt_id,
            status=status,
        )
