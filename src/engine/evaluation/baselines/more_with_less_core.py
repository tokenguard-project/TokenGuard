"""Host-neutral More with Less turn-budget controller.

More with Less (ICSE 2026) caps a run with two turn budgets derived from the
turn distribution of successful trajectories: the Q50 budget asks the model to
wrap up, and the Q75 budget is a hard stop.

The controller counts *logical* assistant turns, not callbacks.  One assistant
message that emits several parallel ``tool_call`` blocks produces several
:class:`StepEvent` objects sharing one ``message_id``; only the first one
advances the counter.  Counting callbacks instead would stop a parallel run
several turns too early.

Normal completion is tracked separately from a budget stop: a final answer on
the step that also reaches the hard limit must be reported as
``normal_completion``, not ``budget_hard_stop``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from src.engine.evaluation.baselines.step_event import (
    BaselineEffectReceipt,
    StepEvent,
)

_BASELINE_NAME = "more_with_less"


def _linear_quantile(values: Sequence[int], quantile: float) -> float:
    """Linear-interpolation quantile over an unordered integer sequence."""
    if not values:
        raise ValueError("turn distribution must not be empty")
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    fraction = position - lower
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * fraction)


@dataclass(frozen=True)
class MwlConfig:
    """Q50 soft-warning and Q75 hard-stop turn budgets."""

    q50_turns: int = 8
    q75_turns: int = 12

    def __post_init__(self) -> None:
        if self.q50_turns < 1:
            raise ValueError("q50_turns must be at least 1")
        if self.q75_turns < self.q50_turns:
            raise ValueError("q75_turns must be >= q50_turns")

    @classmethod
    def from_turn_distribution(cls, turns: Sequence[int]) -> MwlConfig:
        """Derive both budgets from observed successful-run turn counts.

        The quantiles use linear interpolation, then round up to a whole
        turn.  The configured budget is therefore never tighter than the
        quantile observed in the corpus.
        """
        values = [int(turn) for turn in turns]
        if not values:
            raise ValueError("turn distribution must not be empty")
        if any(turn < 0 for turn in values):
            raise ValueError("turn counts must be non-negative")
        q50 = max(1, math.ceil(_linear_quantile(values, 0.50)))
        q75 = max(q50, math.ceil(_linear_quantile(values, 0.75)))
        return cls(q50_turns=q50, q75_turns=q75)


@dataclass(frozen=True)
class MwlDecision:
    """Budget phase for one logical reply and the receipt the host applies.

    ``allow_continue`` is ``False`` for both a normal completion and a budget
    hard stop; ``termination_reason`` keeps those two outcomes distinct.
    ``remaining_turns`` reports ``limit - count`` without writing new
    guidance; it is ``None`` for hard stops, completions and duplicate
    deliveries.
    """

    logical_turn_count: int
    phase: Literal[
        "normal",
        "soft_budget_warning",
        "hard_stop",
        "completed_normally",
    ]
    allow_continue: bool
    termination_reason: Literal[
        "none",
        "normal_completion",
        "budget_hard_stop",
    ]
    guidance_message: str | None
    receipt: BaselineEffectReceipt
    turn_limit: int = 0
    remaining_turns: int | None = None


class MoreWithLessController:
    """Stateful Q50/Q75 logical-reply budget controller.

    One controller serves exactly one session.  Call
    :meth:`on_reply_end` once per *closed* assistant reply; a reply that
    emitted several parallel tool calls is closed once, and duplicate
    deliveries of the same ``message_id`` are inert.  :meth:`on_step` remains
    a compatibility entry for callers that already collapsed a closed message
    into a :class:`StepEvent`.
    """

    def __init__(self, config: MwlConfig | None = None) -> None:
        self.config = config if config is not None else MwlConfig()
        self._session_id: str | None = None
        self._seen_replies: dict[str, bool] = {}
        self._logical_turn_count = 0
        self._turn_limit = self.config.q50_turns
        self._extended = False
        self._terminal_reason: (
            Literal["normal_completion", "budget_hard_stop"] | None
        ) = None

    @property
    def logical_turn_count(self) -> int:
        """Number of distinct logical assistant replies observed so far."""
        return self._logical_turn_count

    @property
    def turn_limit(self) -> int:
        """Current soft-warning limit, widened from Q50 to Q75 once."""
        return self._turn_limit

    @property
    def extended(self) -> bool:
        """Whether the one-time Q50 -> Q75 extension already happened."""
        return self._extended

    @property
    def termination_reason(self) -> str | None:
        """Terminal reason once the run stopped, otherwise ``None``."""
        return self._terminal_reason

    def reset(self) -> None:
        """Return to the initial budget state and unbind the session."""
        self._session_id = None
        self._seen_replies.clear()
        self._logical_turn_count = 0
        self._turn_limit = self.config.q50_turns
        self._extended = False
        self._terminal_reason = None

    def on_reply_end(
        self,
        session_id: str,
        message_id: str,
        *,
        final: bool,
    ) -> MwlDecision:
        """Settle one closed logical reply exactly once.

        The first delivery of a reply advances the logical turn count.  A
        duplicate delivery of the same reply is inert: it does not count,
        guide or extend the budget.  Once the run terminated, the stop reason
        is preserved and no new guidance is written.
        """
        self._bind_session(session_id)
        if not message_id:
            raise ValueError("message_id must not be empty")

        if message_id in self._seen_replies:
            if self._seen_replies[message_id] != final:
                raise ValueError(
                    f"conflict: reply {message_id!r} was already closed with "
                    f"final={self._seen_replies[message_id]!r}"
                )
            if self._terminal_reason is not None:
                return self._terminal_decision()
            return self._duplicate_decision()

        if self._terminal_reason is not None:
            return self._terminal_decision()

        self._seen_replies[message_id] = final
        self._logical_turn_count += 1
        count = self._logical_turn_count

        # A final answer wins over the budget: finishing on the reply that
        # reaches Q75 is a normal completion, not a forced stop.
        if final:
            self._terminal_reason = "normal_completion"
            return self._decision(
                count=count,
                phase="completed_normally",
                allow_continue=False,
                termination_reason="normal_completion",
                guidance_message=None,
                receipt_action="allow",
                receipt_note="normal_completion",
                remaining_turns=None,
            )

        if count >= self.config.q75_turns:
            self._terminal_reason = "budget_hard_stop"
            return self._decision(
                count=count,
                phase="hard_stop",
                allow_continue=False,
                termination_reason="budget_hard_stop",
                guidance_message=None,
                receipt_action="hard_stop",
                receipt_note=f"budget_hard_stop at turn {count}",
                remaining_turns=None,
            )

        if not self._extended and count >= self.config.q50_turns:
            # First crossing of Q50 while still unfinished: widen the soft
            # limit to Q75 exactly once and attach the extension note.
            self._extended = True
            self._turn_limit = self.config.q75_turns
            remaining = self._turn_limit - count
            guidance = (
                f"轮次预算：已用 {count}/{self._turn_limit} 个逻辑轮次，"
                f"触发 Q50 阈值 {self.config.q50_turns}，预算已扩展至 "
                f"{self.config.q75_turns}，剩余 {remaining} 轮。请收敛：完成"
                "当前验证后直接给出最终答案，不要开启新的探索。"
            )
            return self._decision(
                count=count,
                phase="soft_budget_warning",
                allow_continue=True,
                termination_reason="none",
                guidance_message=guidance,
                receipt_action="keep_and_guide",
                receipt_note="soft_budget_warning",
                remaining_turns=remaining,
            )

        if count >= self.config.q50_turns:
            remaining = self._turn_limit - count
            guidance = (
                f"轮次预算：已用 {count}/{self._turn_limit} 个逻辑轮次，"
                f"剩余 {remaining} 轮。请收敛：完成当前验证后直接给出最终"
                "答案，不要开启新的探索。"
            )
            return self._decision(
                count=count,
                phase="soft_budget_warning",
                allow_continue=True,
                termination_reason="none",
                guidance_message=guidance,
                receipt_action="keep_and_guide",
                receipt_note="soft_budget_warning",
                remaining_turns=remaining,
            )

        return self._decision(
            count=count,
            phase="normal",
            allow_continue=True,
            termination_reason="none",
            guidance_message=None,
            receipt_action="allow",
            receipt_note="",
            remaining_turns=self._turn_limit - count,
        )

    def on_step(self, event: StepEvent) -> MwlDecision:
        """Compatibility entry for an already-closed message."""
        return self.on_reply_end(
            event.session_id,
            event.message_id,
            final=event.is_final_answer,
        )

    def _bind_session(self, session_id: str) -> None:
        if not session_id:
            raise ValueError("session_id must not be empty")
        if self._session_id is None:
            self._session_id = session_id
        elif self._session_id != session_id:
            raise ValueError(
                f"session mismatch: controller is bound to "
                f"{self._session_id!r}, got {session_id!r}"
            )

    def _duplicate_decision(self) -> MwlDecision:
        count = self._logical_turn_count
        phase: Literal["normal", "soft_budget_warning"] = (
            "soft_budget_warning"
            if count >= self.config.q50_turns
            else "normal"
        )
        return self._decision(
            count=count,
            phase=phase,
            allow_continue=True,
            termination_reason="none",
            guidance_message=None,
            receipt_action="allow",
            receipt_note="duplicate_reply",
            remaining_turns=None,
        )

    def _terminal_decision(self) -> MwlDecision:
        reason = self._terminal_reason
        if reason == "normal_completion":
            phase: Literal["completed_normally", "hard_stop"] = (
                "completed_normally"
            )
            receipt_action = "allow"
        else:
            phase = "hard_stop"
            receipt_action = "hard_stop"
        assert reason is not None
        return self._decision(
            count=self._logical_turn_count,
            phase=phase,
            allow_continue=False,
            termination_reason=reason,
            guidance_message=None,
            receipt_action=receipt_action,
            receipt_note="already_terminated",
            remaining_turns=None,
        )

    def _decision(
        self,
        *,
        count: int,
        phase: Literal[
            "normal",
            "soft_budget_warning",
            "hard_stop",
            "completed_normally",
        ],
        allow_continue: bool,
        termination_reason: Literal[
            "none",
            "normal_completion",
            "budget_hard_stop",
        ],
        guidance_message: str | None,
        receipt_action: str,
        receipt_note: str,
        remaining_turns: int | None,
    ) -> MwlDecision:
        return MwlDecision(
            logical_turn_count=count,
            phase=phase,
            allow_continue=allow_continue,
            termination_reason=termination_reason,
            guidance_message=guidance_message,
            receipt=BaselineEffectReceipt(
                baseline_name=_BASELINE_NAME,
                action=receipt_action,
                note=receipt_note,
            ),
            turn_limit=self._turn_limit,
            remaining_turns=remaining_turns,
        )
