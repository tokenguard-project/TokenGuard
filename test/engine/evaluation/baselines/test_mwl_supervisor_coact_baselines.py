"""Unit tests for the More with Less, Agent-as-Supervisor and CoACT cores."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from src.engine.evaluation.baselines.coact_core import (
    CoactConfig,
    CoactController,
    CompressorResponse,
)
from src.engine.evaluation.baselines.more_with_less_core import (
    MoreWithLessController,
    MwlConfig,
)
from src.engine.evaluation.baselines.step_event import StepEvent
from src.engine.evaluation.baselines.supervisor_core import (
    SupervisorController,
    SupervisorResponse,
)
from src.engine.modeling.metrics.rq4_accounting import (
    RawUsageRecord,
    TrajectoryLedger,
    UsageRole,
    make_attempt_id,
)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _step(
    *,
    message_id: str = "msg-1",
    call_id: str | None = "call-1",
    tool_name: str | None = "Read",
    tool_input: dict[str, object] | None = None,
    tool_output: str = "",
    status: str = "ok",
    is_final_answer: bool = False,
    assistant_text: str = "",
) -> StepEvent:
    return StepEvent(
        session_id="session-1",
        message_id=message_id,
        call_id=call_id,
        tool_name=tool_name,
        tool_input=tool_input or {},
        tool_output=tool_output,
        status=status,  # type: ignore[arg-type]
        is_final_answer=is_final_answer,
        assistant_text=assistant_text,
    )


def _usage(
    *,
    role: UsageRole = UsageRole.MAIN_AGENT,
    input_tokens: int = 100,
    output_tokens: int = 20,
    model_id: str = "fake-model",
    price_version: str = "v1",
    hit_detected: bool = False,
) -> RawUsageRecord:
    # Explicit zero cache columns keep the fixture a *complete* provider
    # observation; C15 no longer folds a missing cache column to zero.
    return RawUsageRecord(
        role=role,
        model_id=model_id,
        attempt_id="attempt-1",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=0,
        cache_write_tokens=0,
        price_version=price_version,
        hit_detected=hit_detected,
    )


_DEFAULT_COMPRESSOR_USAGE = _usage(input_tokens=50, output_tokens=5)


# ---------------------------------------------------------------------------
# More with Less
# ---------------------------------------------------------------------------


def test_parallel_tool_calls_share_one_logical_turn() -> None:
    controller = MoreWithLessController()

    decisions = [
        controller.on_step(
            _step(
                message_id="assistant-reply-1",
                call_id=f"call-{index}",
                tool_name="Read",
                tool_input={"file_path": f"module_{index}.py"},
            )
        )
        for index in range(4)
    ]

    assert [decision.logical_turn_count for decision in decisions] == [1, 1, 1, 1]
    assert controller.logical_turn_count == 1
    assert all(decision.phase == "normal" for decision in decisions)


def test_q50_warns_and_q75_hard_stops() -> None:
    controller = MoreWithLessController(MwlConfig(q50_turns=2, q75_turns=4))

    first = controller.on_step(_step(message_id="turn-1"))
    soft = controller.on_step(_step(message_id="turn-2"))
    still_soft = controller.on_step(_step(message_id="turn-3"))
    hard = controller.on_step(_step(message_id="turn-4"))

    assert first.phase == "normal"
    assert soft.phase == "soft_budget_warning"
    assert soft.allow_continue is True
    assert soft.termination_reason == "none"
    assert soft.guidance_message
    assert still_soft.phase == "soft_budget_warning"
    assert hard.phase == "hard_stop"
    assert hard.allow_continue is False
    assert hard.termination_reason == "budget_hard_stop"
    assert hard.receipt.action == "hard_stop"


def test_final_answer_completes_normally_before_budget() -> None:
    controller = MoreWithLessController(MwlConfig(q50_turns=2, q75_turns=4))

    decision = controller.on_step(
        _step(message_id="turn-1", is_final_answer=True)
    )

    assert decision.phase == "completed_normally"
    assert decision.allow_continue is False
    assert decision.termination_reason == "normal_completion"
    assert decision.guidance_message is None


def test_final_answer_on_q75_turn_wins_over_budget_stop() -> None:
    controller = MoreWithLessController(MwlConfig(q50_turns=1, q75_turns=2))
    controller.on_step(_step(message_id="turn-1"))

    completed = controller.on_step(
        _step(message_id="turn-2", is_final_answer=True)
    )
    stopped = MoreWithLessController(
        MwlConfig(q50_turns=1, q75_turns=2)
    )
    stopped.on_step(_step(message_id="turn-1"))
    hard = stopped.on_step(_step(message_id="turn-2"))

    assert completed.logical_turn_count == hard.logical_turn_count == 2
    assert completed.phase == "completed_normally"
    assert completed.termination_reason == "normal_completion"
    assert hard.phase == "hard_stop"
    assert hard.termination_reason == "budget_hard_stop"
    assert completed.termination_reason != hard.termination_reason


def test_from_turn_distribution_rounds_quantiles_up() -> None:
    config = MwlConfig.from_turn_distribution([4, 6, 8, 10])

    # Q50 = 7.0, Q75 = 8.5 -> ceiling gives 7 and 9.
    assert config == MwlConfig(q50_turns=7, q75_turns=9)


def test_from_turn_distribution_degenerate_distribution() -> None:
    config = MwlConfig.from_turn_distribution([5, 5, 5, 5])

    assert config == MwlConfig(q50_turns=5, q75_turns=5)


def test_from_turn_distribution_rejects_empty_or_negative() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        MwlConfig.from_turn_distribution([])

    with pytest.raises(ValueError, match="non-negative"):
        MwlConfig.from_turn_distribution([3, -1])


def test_logical_reply_settles_budget_once_with_single_extension() -> None:
    controller = MoreWithLessController(MwlConfig(q50_turns=2, q75_turns=4))

    decisions = [
        controller.on_reply_end("session-1", "a", final=False),
        controller.on_reply_end("session-1", "b", final=False),
        controller.on_reply_end("session-1", "b", final=False),
        controller.on_reply_end("session-1", "c", final=False),
        controller.on_reply_end("session-1", "d", final=False),
    ]

    assert [decision.logical_turn_count for decision in decisions] == [1, 2, 2, 3, 4]
    assert [decision.remaining_turns for decision in decisions] == [
        1,
        2,
        None,
        1,
        None,
    ]

    first, extended, duplicate, after_extension, stopped = decisions
    assert first.phase == "normal"
    assert first.guidance_message is None
    assert extended.phase == "soft_budget_warning"
    assert extended.turn_limit == 4
    assert extended.remaining_turns == 2
    assert extended.guidance_message is not None
    assert "扩展" in extended.guidance_message

    # The second delivery of the same logical reply must not advance the
    # count, repeat the guidance or move the budget again.
    assert duplicate.phase == "soft_budget_warning"
    assert duplicate.guidance_message is None
    assert duplicate.receipt.action == "allow"
    assert duplicate.turn_limit == 4

    assert after_extension.phase == "soft_budget_warning"
    assert after_extension.guidance_message is not None
    assert "扩展" not in after_extension.guidance_message

    assert stopped.phase == "hard_stop"
    assert stopped.allow_continue is False
    assert stopped.termination_reason == "budget_hard_stop"

    assert sum("扩展" in (decision.guidance_message or "") for decision in decisions) == 1
    assert controller.logical_turn_count == 4
    assert controller.turn_limit == 4


def test_final_logical_reply_wins_over_hard_stop() -> None:
    controller = MoreWithLessController(MwlConfig(q50_turns=2, q75_turns=4))
    for message_id in ("a", "b", "c"):
        controller.on_reply_end("session-1", message_id, final=False)

    completed = controller.on_reply_end("session-1", "d", final=True)

    assert completed.logical_turn_count == 4
    assert completed.phase == "completed_normally"
    assert completed.allow_continue is False
    assert completed.termination_reason == "normal_completion"
    assert completed.guidance_message is None
    assert completed.remaining_turns is None
    assert controller.termination_reason == "normal_completion"


def test_parallel_reply_callbacks_close_one_logical_turn() -> None:
    controller = MoreWithLessController(MwlConfig(q50_turns=2, q75_turns=4))

    decisions = [
        controller.on_reply_end("session-1", "parallel-reply", final=False)
        for _ in range(4)
    ]

    assert [decision.logical_turn_count for decision in decisions] == [1, 1, 1, 1]
    assert decisions[0].phase == "normal"
    assert decisions[0].remaining_turns == 1
    for duplicate in decisions[1:]:
        assert duplicate.phase == "normal"
        assert duplicate.guidance_message is None
        assert duplicate.remaining_turns is None
    assert controller.logical_turn_count == 1
    assert controller.termination_reason is None


def test_conflicting_reply_end_flags_raise() -> None:
    controller = MoreWithLessController(MwlConfig(q50_turns=2, q75_turns=4))
    controller.on_reply_end("session-1", "reply-1", final=False)
    with pytest.raises(ValueError, match="conflict"):
        controller.on_reply_end("session-1", "reply-1", final=True)

    completed_first = MoreWithLessController(MwlConfig(q50_turns=2, q75_turns=4))
    completed_first.on_reply_end("session-1", "reply-1", final=True)
    with pytest.raises(ValueError, match="conflict"):
        completed_first.on_reply_end("session-1", "reply-1", final=False)


def test_q50_equal_q75_does_not_extend() -> None:
    controller = MoreWithLessController(MwlConfig(q50_turns=2, q75_turns=2))

    first = controller.on_reply_end("session-1", "a", final=False)
    stopped = controller.on_reply_end("session-1", "b", final=False)

    assert first.phase == "normal"
    assert first.remaining_turns == 1
    assert stopped.phase == "hard_stop"
    assert stopped.termination_reason == "budget_hard_stop"
    assert stopped.remaining_turns is None
    assert controller.extended is False
    assert controller.turn_limit == 2
    assert "扩展" not in (first.guidance_message or "")
    assert "扩展" not in (stopped.guidance_message or "")


def test_new_reply_after_terminal_preserves_stop_reason() -> None:
    controller = MoreWithLessController(MwlConfig(q50_turns=1, q75_turns=1))
    stopped = controller.on_reply_end("session-1", "a", final=False)
    assert stopped.phase == "hard_stop"

    late = controller.on_reply_end("session-1", "b", final=True)

    assert late.logical_turn_count == 1
    assert late.phase == "hard_stop"
    assert late.termination_reason == "budget_hard_stop"
    assert late.allow_continue is False
    assert late.guidance_message is None
    assert controller.logical_turn_count == 1
    assert controller.termination_reason == "budget_hard_stop"


def test_session_binding_and_empty_ids() -> None:
    controller = MoreWithLessController(MwlConfig(q50_turns=2, q75_turns=4))

    with pytest.raises(ValueError, match="session"):
        controller.on_reply_end("", "reply-1", final=False)

    controller.on_reply_end("session-1", "reply-1", final=False)
    with pytest.raises(ValueError, match="session"):
        controller.on_reply_end("session-2", "reply-2", final=False)
    with pytest.raises(ValueError, match="message"):
        controller.on_reply_end("session-1", "", final=False)


def test_reset_restores_initial_budget_state() -> None:
    controller = MoreWithLessController(MwlConfig(q50_turns=2, q75_turns=4))
    controller.on_reply_end("session-1", "a", final=False)
    controller.on_reply_end("session-1", "b", final=False)
    assert controller.logical_turn_count == 2
    assert controller.extended is True

    controller.reset()

    assert controller.logical_turn_count == 0
    assert controller.turn_limit == 2
    assert controller.extended is False
    assert controller.termination_reason is None

    reused = controller.on_reply_end("fresh-session", "x", final=False)
    assert reused.logical_turn_count == 1
    assert reused.phase == "normal"
    assert reused.remaining_turns == 1
    with pytest.raises(ValueError, match="must not be empty"):
        MwlConfig.from_turn_distribution([])


# ---------------------------------------------------------------------------
# Agent-as-Supervisor
# ---------------------------------------------------------------------------


class _FakeSupervisorClient:
    """Records every review call and replays scripted responses."""

    def __init__(
        self,
        responses: Sequence[SupervisorResponse] | None = None,
        *,
        error: BaseException | None = None,
    ) -> None:
        self._responses = list(responses or [])
        self.error = error
        self.calls: list[tuple[StepEvent, tuple[StepEvent, ...]]] = []

    def review(
        self,
        event: StepEvent,
        history: Sequence[StepEvent],
    ) -> SupervisorResponse:
        self.calls.append((event, tuple(history)))
        if self.error is not None:
            raise self.error
        if self._responses:
            return self._responses.pop(0)
        return SupervisorResponse(
            action="allow",
            rewritten_text=None,
            rationale="default allow",
        )


def test_normal_steps_never_call_the_supervisor_llm() -> None:
    client = _FakeSupervisorClient()
    controller = SupervisorController(client)

    first = controller.on_step(
        _step(
            call_id="c1",
            tool_name="Read",
            tool_input={"file_path": "a.py"},
            tool_output="short output",
        )
    )
    second = controller.on_step(
        _step(
            call_id="c2",
            tool_name="Bash",
            tool_input={"command": "ls"},
            tool_output="short output",
        )
    )

    assert client.calls == []
    assert controller.overhead_usages == []
    for decision in (first, second):
        assert decision.triggered_llm is False
        assert decision.action == "allow"
        assert decision.original_text == decision.delivered_text
        assert decision.receipt.action == "allow"
        assert decision.receipt.note == "rule_filter_allow"
        assert decision.overhead_usage is None


def test_repeated_tool_call_triggers_review_and_rewrite() -> None:
    original_text = "I will read the file again."
    rewritten_text = "I will summarize what I already learned."
    client = _FakeSupervisorClient(
        [
            SupervisorResponse(
                action="rewrite",
                rewritten_text=rewritten_text,
                rationale="redundant read",
            )
        ]
    )
    controller = SupervisorController(client)
    repeated = _step(
        message_id="msg-1",
        call_id="c1",
        tool_name="Read",
        tool_input={"file_path": "a.py"},
        assistant_text=original_text,
    )
    controller.on_step(repeated)

    decision = controller.on_step(
        _step(
            message_id="msg-2",
            call_id="c2",
            tool_name="Read",
            tool_input={"file_path": "a.py"},
            assistant_text=original_text,
        ),
        receipt_id="supervisor-rewrite-1",
    )

    assert len(client.calls) == 1
    reviewed_event, history = client.calls[0]
    assert reviewed_event.message_id == "msg-2"
    assert history == (repeated,)
    assert decision.triggered_llm is True
    assert decision.action == "rewrite"
    assert decision.original_text == original_text
    assert decision.delivered_text == rewritten_text
    assert decision.receipt.action == "rewrite"
    assert decision.receipt.original_chars == len(original_text)
    assert decision.receipt.delivered_chars == len(rewritten_text)
    assert "repeated_tool_call" in decision.receipt.note
    assert decision.receipt.applied_to_next_request is False

    # The old naked receipt promotion is gone: applying a receipt needs a
    # known key plus the text observed on the next request.
    with pytest.raises(ValueError):
        controller.confirm_applied(decision.receipt)

    confirmed = controller.confirm_delivery(
        "supervisor-rewrite-1",
        next_request_id="request-2",
        observed_text=rewritten_text,
    )

    assert confirmed.applied_to_next_request is True
    assert decision.receipt.applied_to_next_request is False


def test_consecutive_errors_trigger_review() -> None:
    client = _FakeSupervisorClient()
    controller = SupervisorController(client, error_streak_threshold=2)

    first = controller.on_step(
        _step(
            message_id="msg-1",
            call_id="c1",
            tool_name="Read",
            tool_input={"file_path": "a.py"},
            status="error",
        )
    )
    second = controller.on_step(
        _step(
            message_id="msg-2",
            call_id="c2",
            tool_name="Read",
            tool_input={"file_path": "b.py"},
            status="error",
        )
    )

    assert first.triggered_llm is False
    assert len(client.calls) == 1
    assert client.calls[0][0].message_id == "msg-2"
    assert second.triggered_llm is True
    assert "consecutive_errors" in second.receipt.note


def test_supervisor_overhead_is_accounted_as_baseline_role() -> None:
    client = _FakeSupervisorClient(
        [
            SupervisorResponse(
                action="allow",
                rewritten_text=None,
                rationale="fine",
                usage=_usage(input_tokens=100, output_tokens=20),
            )
        ]
    )
    controller = SupervisorController(client)
    controller.on_step(
        _step(call_id="c1", tool_name="Read", tool_input={"file_path": "a.py"})
    )
    controller.on_step(
        _step(call_id="c2", tool_name="Read", tool_input={"file_path": "a.py"})
    )

    assert len(controller.overhead_usages) == 1
    supervisor_usage = controller.overhead_usages[0]
    assert supervisor_usage.role is UsageRole.BASELINE_SUPERVISOR

    ledger = TrajectoryLedger(
        task_id="task-1",
        harness="fake-harness",
        model_id="fake-model",
    )
    ledger.raw_usages.append(_usage(input_tokens=1000, output_tokens=200))
    ledger.raw_usages.extend(controller.overhead_usages)

    summary = ledger.summarize()

    assert summary.main_usage.total_tokens == 1200
    assert summary.total_overhead_usage.total_tokens == 120
    role_usage = summary.overhead_usage_by_role[UsageRole.BASELINE_SUPERVISOR]
    assert role_usage.total_tokens == 120
    assert summary.main_usage.total_tokens + 120 == 1320


def _triggered_supervisor_event(
    assistant_text: str = "original reply",
) -> StepEvent:
    """A step that trips the long-output rule and therefore calls the LLM."""
    return _step(
        message_id="msg-long",
        call_id="call-long",
        tool_name="Read",
        tool_input={"file_path": "a.py"},
        tool_output="x" * 4000,
        assistant_text=assistant_text,
    )


def test_supervisor_timeout_books_one_unknown_attempt_and_falls_back() -> None:
    client = _FakeSupervisorClient(error=TimeoutError("slow supervisor"))
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="fake-model")
    controller = SupervisorController(
        client, ledger=ledger, run_id="run-1", model_id="fake-model"
    )

    decision = controller.on_step(
        _triggered_supervisor_event("please read it again"),
        receipt_id="supervisor-timeout-1",
    )

    assert len(client.calls) == 1
    assert decision.triggered_llm is True
    assert decision.action == "allow"
    assert decision.original_text == decision.delivered_text == "please read it again"
    assert "timeout" in decision.receipt.note

    assert len(controller.overhead_usages) == 1
    usage = controller.overhead_usages[0]
    assert usage.role is UsageRole.BASELINE_SUPERVISOR
    assert usage.status == "timeout"
    assert usage.input_tokens is None and usage.output_tokens is None
    assert usage.attempt_id == make_attempt_id(
        "run-1", "on_step", "supervisor-timeout-1", 1
    )
    assert decision.overhead_usage == usage

    # C12 revision merge: the ledger keeps one physical attempt, not an
    # unknown placeholder plus the final row.
    assert len(ledger.raw_usages) == 1
    assert ledger.raw_usages[0].status == "timeout"


def test_supervisor_client_error_falls_back_with_error_attempt() -> None:
    client = _FakeSupervisorClient(error=RuntimeError("boom"))
    controller = SupervisorController(client)

    decision = controller.on_step(
        _triggered_supervisor_event("reply"), receipt_id="supervisor-error-1"
    )

    assert decision.action == "allow"
    assert decision.delivered_text == "reply"
    assert "client_error" in decision.receipt.note
    assert len(controller.overhead_usages) == 1
    assert controller.overhead_usages[0].status == "error"


def test_supervisor_success_without_usage_books_unknown_usage() -> None:
    client = _FakeSupervisorClient(
        [SupervisorResponse(action="allow", rewritten_text=None, rationale="fine")]
    )
    controller = SupervisorController(client)

    decision = controller.on_step(
        _triggered_supervisor_event("reply"), receipt_id="supervisor-nousage-1"
    )

    assert decision.triggered_llm is True
    assert len(controller.overhead_usages) == 1
    usage = controller.overhead_usages[0]
    assert usage.status == "unknown"
    assert usage.input_tokens is None and usage.output_tokens is None
    assert decision.overhead_usage == usage


def test_supervisor_preserves_reported_model_price_and_hit_flag() -> None:
    reported = _usage(
        input_tokens=100,
        output_tokens=20,
        model_id="fake-model",
        price_version="v2",
        hit_detected=False,
    )
    client = _FakeSupervisorClient(
        [
            SupervisorResponse(
                action="allow",
                rewritten_text=None,
                rationale="fine",
                usage=reported,
            )
        ]
    )
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="fake-model")
    controller = SupervisorController(
        client, ledger=ledger, run_id="run-1", model_id="fake-model"
    )

    decision = controller.on_step(
        _triggered_supervisor_event("reply"), receipt_id="supervisor-usage-1"
    )

    assert decision.overhead_usage is not None
    booked = ledger.raw_usages[0]
    assert booked.role is UsageRole.BASELINE_SUPERVISOR
    assert booked.model_id == "fake-model"
    assert booked.price_version == "v2"
    assert booked.hit_detected is False
    assert booked.input_tokens == 100 and booked.output_tokens == 20


def test_supervisor_duplicate_callback_is_inert() -> None:
    client = _FakeSupervisorClient()
    controller = SupervisorController(client)
    event = _triggered_supervisor_event("reply")

    first = controller.on_step(event, receipt_id="supervisor-dup-1")
    second = controller.on_step(event, receipt_id="supervisor-dup-1")

    assert second is first
    assert len(client.calls) == 1
    assert len(controller.overhead_usages) == 1


def test_supervisor_receipt_key_rejects_different_input() -> None:
    controller = SupervisorController(_FakeSupervisorClient())

    controller.on_step(
        _triggered_supervisor_event("first"), receipt_id="supervisor-key-1"
    )
    with pytest.raises(ValueError, match="receipt"):
        controller.on_step(
            _triggered_supervisor_event("second"), receipt_id="supervisor-key-1"
        )


def _rewrite_supervisor() -> tuple[SupervisorController, str, str]:
    original = "a much longer original reply"
    rewritten = "short"
    client = _FakeSupervisorClient(
        [
            SupervisorResponse(
                action="rewrite", rewritten_text=rewritten, rationale="trim"
            )
        ]
    )
    controller = SupervisorController(client)
    decision = controller.on_step(
        _triggered_supervisor_event(original), receipt_id="supervisor-confirm-1"
    )
    assert decision.delivered_text == rewritten
    return controller, original, rewritten


def test_confirm_delivery_requires_matching_candidate() -> None:
    controller, original, rewritten = _rewrite_supervisor()

    confirmed = controller.confirm_delivery(
        "supervisor-confirm-1",
        next_request_id="request-2",
        observed_text=rewritten,
    )
    assert confirmed.applied_to_next_request is True

    # Same evidence is idempotent.
    again = controller.confirm_delivery(
        "supervisor-confirm-1",
        next_request_id="request-2",
        observed_text=rewritten,
    )
    assert again == confirmed

    # Different evidence for the same receipt is a conflict.
    with pytest.raises(ValueError, match="evidence"):
        controller.confirm_delivery(
            "supervisor-confirm-1",
            next_request_id="request-3",
            observed_text=original,
        )


def test_confirm_delivery_original_and_conflict_do_not_apply() -> None:
    original_controller, original, _ = _rewrite_supervisor()
    saw_original = original_controller.confirm_delivery(
        "supervisor-confirm-1",
        next_request_id="request-2",
        observed_text=original,
    )
    assert saw_original.applied_to_next_request is False

    conflict_controller, _, _ = _rewrite_supervisor()
    conflict = conflict_controller.confirm_delivery(
        "supervisor-confirm-1",
        next_request_id="request-2",
        observed_text="unrelated text",
    )
    assert conflict.applied_to_next_request is False
    assert "conflict" in conflict.note


def test_confirm_delivery_rejects_unknown_key_and_empty_request() -> None:
    controller, _, rewritten = _rewrite_supervisor()

    with pytest.raises(ValueError, match="unknown"):
        controller.confirm_delivery(
            "not-this-controller",
            next_request_id="request-2",
            observed_text=rewritten,
        )
    with pytest.raises(ValueError, match="request"):
        controller.confirm_delivery(
            "supervisor-confirm-1",
            next_request_id="",
            observed_text=rewritten,
        )


def test_supervisor_model_mismatch_is_rejected() -> None:
    client = _FakeSupervisorClient(
        [
            SupervisorResponse(
                action="allow",
                rewritten_text=None,
                rationale="fine",
                usage=_usage(model_id="other-model"),
            )
        ]
    )
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="fake-model")
    controller = SupervisorController(
        client, ledger=ledger, run_id="run-1", model_id="fake-model"
    )

    with pytest.raises(ValueError, match="model"):
        controller.on_step(
            _triggered_supervisor_event("reply"),
            receipt_id="supervisor-model-1",
        )


def test_supervisor_reset_clears_local_index_not_ledger() -> None:
    client = _FakeSupervisorClient()
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="fake-model")
    controller = SupervisorController(
        client, ledger=ledger, run_id="run-1", model_id="fake-model"
    )
    controller.on_step(
        _triggered_supervisor_event("reply"), receipt_id="supervisor-reset-1"
    )
    assert len(controller.overhead_usages) == 1
    assert len(ledger.raw_usages) == 1

    controller.reset()

    assert controller.overhead_usages == []
    assert len(ledger.raw_usages) == 1
    with pytest.raises(ValueError, match="unknown"):
        controller.confirm_delivery(
            "supervisor-reset-1",
            next_request_id="request-2",
            observed_text="reply",
        )


# ---------------------------------------------------------------------------
# CoACT
# ---------------------------------------------------------------------------


class _FakeCompressorClient:
    """Records compress calls and returns the scripted compression."""

    def __init__(
        self,
        compressed_text: str = "compressed",
        *,
        error: BaseException | None = None,
        usage: RawUsageRecord | None = _DEFAULT_COMPRESSOR_USAGE,
    ) -> None:
        self.compressed_text = compressed_text
        self.error = error
        self.calls: list[tuple[str, str]] = []
        if usage is _DEFAULT_COMPRESSOR_USAGE:
            self.usage: RawUsageRecord | None = _usage(
                input_tokens=50, output_tokens=5
            )
        else:
            self.usage = usage

    def compress(
        self,
        tool_output: str,
        *,
        focus_query: str,
    ) -> CompressorResponse:
        self.calls.append((tool_output, focus_query))
        if self.error is not None:
            raise self.error
        return CompressorResponse(
            compressed_text=self.compressed_text,
            usage=self.usage,
        )


@pytest.mark.parametrize(
    ("tool_output", "status", "focus_query", "expected_reason"),
    [
        ("too short", "ok", "what is the result?", "short_output"),
        ("x" * 1000, "ok", None, "missing_focus"),
        ("x" * 1000, "ok", "   ", "missing_focus"),
        ("x" * 1000, "ok", "", "missing_focus"),
        ("x" * 1000, "error", "what is the result?", "non_ok_status"),
    ],
)
def test_bypass_paths_never_call_the_compressor(
    tool_output: str,
    status: str,
    focus_query: str | None,
    expected_reason: str,
) -> None:
    client = _FakeCompressorClient()
    controller = CoactController(client, config=CoactConfig(min_output_chars=800))

    decision = controller.on_tool_output(
        _step(tool_output=tool_output, status=status),
        focus_query=focus_query,
    )

    assert client.calls == []
    assert decision.bypassed is True
    assert decision.bypass_reason == expected_reason
    assert decision.original_text == tool_output
    assert decision.delivered_text == tool_output
    assert decision.receipt.action == "bypass"
    assert decision.overhead_usage is None
    assert controller.overhead_usages == []


def test_long_output_with_focus_is_compressed_and_accounted() -> None:
    original_text = "x" * 1000
    client = _FakeCompressorClient(compressed_text="z" * 200)
    controller = CoactController(client, config=CoactConfig(min_output_chars=800))

    decision = controller.on_tool_output(
        _step(tool_output=original_text),
        focus_query="what changed?",
    )

    assert client.calls == [(original_text, "what changed?")]
    assert decision.bypassed is False
    assert decision.bypass_reason == "none"
    assert decision.original_text == original_text
    assert decision.delivered_text == "z" * 200
    assert decision.receipt.action == "compress"
    assert decision.receipt.original_chars == 1000
    assert decision.receipt.delivered_chars == 200
    assert decision.receipt.applied_to_next_request is False
    assert decision.overhead_usage is not None
    assert decision.overhead_usage.role is UsageRole.BASELINE_COACT
    assert controller.overhead_usages == [decision.overhead_usage]


def test_bypasses_stay_in_the_compression_denominator() -> None:
    short_output = "s" * 100
    long_bypass = "b" * 1000
    long_compressed = "c" * 1000
    delivered_compressed = "z" * 200
    client = _FakeCompressorClient(compressed_text=delivered_compressed)
    controller = CoactController(client, config=CoactConfig(min_output_chars=800))

    controller.on_tool_output(
        _step(message_id="msg-1", tool_output=short_output),
        focus_query="what changed?",
    )
    controller.on_tool_output(
        _step(message_id="msg-2", tool_output=long_bypass),
        focus_query=None,
    )
    controller.on_tool_output(
        _step(message_id="msg-3", tool_output=long_compressed),
        focus_query="what changed?",
        receipt_id="coact-3",
    )

    pending_stats = controller.compression_stats()
    assert pending_stats["effective_char_reduction_ratio"] is None
    assert pending_stats["pending_confirmations"] == 1

    # Only a proven delivery turns the candidate character count into real
    # savings.
    controller.confirm_delivery(
        "coact-3",
        next_request_id="request-2",
        observed_text=delivered_compressed,
    )

    stats = controller.compression_stats()

    assert len(client.calls) == 1
    assert stats["total_evaluated_outputs"] == 3
    assert stats["bypassed_outputs"] == 2
    assert stats["compressed_outputs"] == 1
    assert stats["candidate_outputs"] == 1
    assert stats["failed_outputs"] == 0
    assert stats["pending_confirmations"] == 0
    assert stats["confirmed_outputs"] == 1
    assert stats["total_original_chars"] == 2100
    assert stats["total_delivered_chars"] == 1300
    # Ratio uses the full denominator (2100 chars), not only the 1000 chars
    # that actually reached the compressor.
    assert stats["effective_char_reduction_ratio"] == pytest.approx(
        (2100 - 1300) / 2100
    )
    assert stats["effective_char_reduction_ratio"] != pytest.approx(0.8)
    assert stats["total_evaluated_outputs"] == (
        stats["compressed_outputs"]
        + stats["bypassed_outputs"]
        + stats["failed_outputs"]
    )


def _long_tool_event(
    tool_output: str = "x" * 4000,
    *,
    message_id: str = "msg-long",
    status: str = "ok",
) -> StepEvent:
    return _step(
        message_id=message_id,
        call_id="call-long",
        tool_name="Bash",
        tool_input={"command": "cat big.txt"},
        tool_output=tool_output,
        status=status,
    )


def test_coact_timeout_books_attempt_and_returns_original() -> None:
    client = _FakeCompressorClient(error=TimeoutError("slow compressor"))
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="fake-model")
    controller = CoactController(
        client,
        config=CoactConfig(min_output_chars=800),
        ledger=ledger,
        run_id="run-1",
        model_id="fake-model",
    )

    decision = controller.on_tool_output(
        _long_tool_event(),
        focus_query="what changed?",
        receipt_id="coact-timeout-1",
    )

    assert len(client.calls) == 1
    assert decision.bypassed is True
    assert decision.bypass_reason == "timeout"
    assert decision.delivered_text == "x" * 4000
    assert decision.receipt.action == "bypass"
    assert "timeout" in decision.receipt.note

    assert len(controller.overhead_usages) == 1
    usage = controller.overhead_usages[0]
    assert usage.role is UsageRole.BASELINE_COACT
    assert usage.status == "timeout"
    assert usage.input_tokens is None
    assert usage.attempt_id == make_attempt_id(
        "run-1", "on_tool_output", "coact-timeout-1", 1
    )

    stats = controller.compression_stats()
    assert stats["total_evaluated_outputs"] == 1
    assert stats["compressed_outputs"] == 0
    assert stats["bypassed_outputs"] == 0
    assert stats["failed_outputs"] == 1
    assert stats["effective_char_reduction_ratio"] == 0.0
    assert stats["total_evaluated_outputs"] == (
        stats["compressed_outputs"]
        + stats["bypassed_outputs"]
        + stats["failed_outputs"]
    )
    assert len(ledger.raw_usages) == 1


def test_coact_client_error_falls_back_with_error_attempt() -> None:
    client = _FakeCompressorClient(error=RuntimeError("boom"))
    controller = CoactController(client, config=CoactConfig(min_output_chars=800))

    decision = controller.on_tool_output(
        _long_tool_event(),
        focus_query="Q",
        receipt_id="coact-error-1",
    )

    assert decision.bypass_reason == "client_error"
    assert decision.delivered_text == "x" * 4000
    assert "client_error" in decision.receipt.note
    assert controller.overhead_usages[0].status == "error"
    assert controller.compression_stats()["failed_outputs"] == 1


def test_coact_success_without_usage_books_unknown_usage() -> None:
    client = _FakeCompressorClient(compressed_text="z" * 200, usage=None)
    controller = CoactController(client, config=CoactConfig(min_output_chars=800))

    decision = controller.on_tool_output(
        _long_tool_event(),
        focus_query="Q",
        receipt_id="coact-nousage-1",
    )

    assert decision.bypass_reason == "none"
    assert decision.delivered_text == "z" * 200
    assert len(controller.overhead_usages) == 1
    usage = controller.overhead_usages[0]
    assert usage.status == "unknown"
    assert usage.input_tokens is None


def test_coact_preserves_reported_model_price_and_hit_flag() -> None:
    reported = _usage(
        input_tokens=50,
        output_tokens=5,
        model_id="fake-model",
        price_version="v3",
        hit_detected=False,
    )
    client = _FakeCompressorClient(compressed_text="z" * 200, usage=reported)
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="fake-model")
    controller = CoactController(
        client,
        config=CoactConfig(min_output_chars=800),
        ledger=ledger,
        run_id="run-1",
        model_id="fake-model",
    )

    controller.on_tool_output(
        _long_tool_event(), focus_query="Q", receipt_id="coact-usage-1"
    )

    booked = ledger.raw_usages[0]
    assert booked.role is UsageRole.BASELINE_COACT
    assert booked.model_id == "fake-model"
    assert booked.price_version == "v3"
    assert booked.hit_detected is False
    assert booked.input_tokens == 50 and booked.output_tokens == 5


def test_coact_duplicate_callback_is_inert() -> None:
    client = _FakeCompressorClient(compressed_text="z" * 200)
    controller = CoactController(client, config=CoactConfig(min_output_chars=800))
    event = _long_tool_event()

    first = controller.on_tool_output(
        event, focus_query="Q", receipt_id="coact-dup-1"
    )
    second = controller.on_tool_output(
        event, focus_query="Q", receipt_id="coact-dup-1"
    )

    assert second is first
    assert len(client.calls) == 1
    assert len(controller.overhead_usages) == 1
    assert controller.compression_stats()["total_evaluated_outputs"] == 1


def test_coact_receipt_key_rejects_different_input() -> None:
    controller = CoactController(
        _FakeCompressorClient(compressed_text="z" * 200),
        config=CoactConfig(min_output_chars=800),
    )
    controller.on_tool_output(
        _long_tool_event(), focus_query="Q", receipt_id="coact-key-1"
    )
    with pytest.raises(ValueError, match="receipt"):
        controller.on_tool_output(
            _long_tool_event("y" * 4000),
            focus_query="Q",
            receipt_id="coact-key-1",
        )


@pytest.mark.parametrize(
    "compressed_text",
    ["", "x" * 4000, "y" * 5000, None],
    ids=["empty", "not-shorter", "longer", "not-a-string"],
)
def test_coact_invalid_compression_falls_back(
    compressed_text: object,
) -> None:
    client = _FakeCompressorClient(compressed_text=compressed_text)  # type: ignore[arg-type]
    controller = CoactController(client, config=CoactConfig(min_output_chars=800))

    decision = controller.on_tool_output(
        _long_tool_event(),
        focus_query="Q",
        receipt_id="coact-invalid-1",
    )

    assert decision.bypassed is True
    assert decision.bypass_reason == "invalid_output"
    assert decision.delivered_text == "x" * 4000
    assert "invalid_output" in decision.receipt.note

    stats = controller.compression_stats()
    assert stats["compressed_outputs"] == 0
    assert stats["failed_outputs"] == 1
    assert stats["effective_char_reduction_ratio"] == 0.0


@pytest.mark.parametrize(
    ("output_chars", "expected_reason", "expected_calls"),
    [(799, "short_output", 0), (800, "none", 1)],
)
def test_coact_min_output_boundary(
    output_chars: int,
    expected_reason: str,
    expected_calls: int,
) -> None:
    client = _FakeCompressorClient(compressed_text="z" * 100)
    controller = CoactController(client, config=CoactConfig(min_output_chars=800))

    decision = controller.on_tool_output(
        _long_tool_event("x" * output_chars),
        focus_query="Q",
    )

    assert decision.bypass_reason == expected_reason
    assert len(client.calls) == expected_calls


def test_coact_pending_candidate_is_not_a_proven_reduction() -> None:
    client = _FakeCompressorClient(compressed_text="z" * 200)
    controller = CoactController(client, config=CoactConfig(min_output_chars=800))

    decision = controller.on_tool_output(
        _long_tool_event(),
        focus_query="Q",
        receipt_id="coact-pending-1",
    )

    assert decision.receipt.applied_to_next_request is False
    stats = controller.compression_stats()
    assert stats["effective_char_reduction_ratio"] is None
    assert stats["pending_confirmations"] == 1
    assert stats["confirmed_outputs"] == 0
    assert stats["confirmed_coverage_ratio"] == 0.0
    # Unproven candidates never book the candidate length as received.
    assert stats["total_delivered_chars"] == 4000


def test_coact_original_in_next_request_is_zero_reduction() -> None:
    client = _FakeCompressorClient(compressed_text="z" * 200)
    controller = CoactController(client, config=CoactConfig(min_output_chars=800))
    controller.on_tool_output(
        _long_tool_event(), focus_query="Q", receipt_id="coact-original-1"
    )

    confirmed = controller.confirm_delivery(
        "coact-original-1",
        next_request_id="request-2",
        observed_text="x" * 4000,
    )

    assert confirmed.applied_to_next_request is False
    stats = controller.compression_stats()
    assert stats["effective_char_reduction_ratio"] == 0.0
    assert stats["total_delivered_chars"] == 4000
    assert stats["pending_confirmations"] == 0


def test_coact_exact_candidate_in_next_request_is_proven_reduction() -> None:
    client = _FakeCompressorClient(compressed_text="z" * 200)
    controller = CoactController(client, config=CoactConfig(min_output_chars=800))
    decision = controller.on_tool_output(
        _long_tool_event(), focus_query="Q", receipt_id="coact-applied-1"
    )
    assert decision.receipt.applied_to_next_request is False

    confirmed = controller.confirm_delivery(
        "coact-applied-1",
        next_request_id="request-2",
        observed_text="z" * 200,
    )

    assert confirmed.applied_to_next_request is True
    stats = controller.compression_stats()
    assert stats["effective_char_reduction_ratio"] == pytest.approx(0.95)
    assert stats["total_delivered_chars"] == 200
    assert stats["confirmed_outputs"] == 1
    assert stats["pending_confirmations"] == 0
    assert stats["confirmed_coverage_ratio"] == 1.0


def test_coact_conflicting_next_request_marks_conflict_without_applying() -> None:
    client = _FakeCompressorClient(compressed_text="z" * 200)
    controller = CoactController(client, config=CoactConfig(min_output_chars=800))
    controller.on_tool_output(
        _long_tool_event(), focus_query="Q", receipt_id="coact-conflict-1"
    )

    confirmed = controller.confirm_delivery(
        "coact-conflict-1",
        next_request_id="request-2",
        observed_text="neither candidate nor original",
    )

    assert confirmed.applied_to_next_request is False
    assert "conflict" in confirmed.note
    stats = controller.compression_stats()
    assert stats["effective_char_reduction_ratio"] == 0.0
    assert stats["total_delivered_chars"] == 4000


def test_coact_confirm_delivery_is_idempotent_and_rejects_new_evidence() -> None:
    client = _FakeCompressorClient(compressed_text="z" * 200)
    controller = CoactController(client, config=CoactConfig(min_output_chars=800))
    controller.on_tool_output(
        _long_tool_event(), focus_query="Q", receipt_id="coact-idem-1"
    )

    first = controller.confirm_delivery(
        "coact-idem-1",
        next_request_id="request-2",
        observed_text="z" * 200,
    )
    second = controller.confirm_delivery(
        "coact-idem-1",
        next_request_id="request-2",
        observed_text="z" * 200,
    )
    assert second == first

    with pytest.raises(ValueError, match="evidence"):
        controller.confirm_delivery(
            "coact-idem-1",
            next_request_id="request-3",
            observed_text="z" * 200,
        )


def test_coact_confirm_delivery_rejects_cross_arm_and_empty_request() -> None:
    supervisor = SupervisorController(_FakeSupervisorClient())
    supervisor.on_step(
        _triggered_supervisor_event("reply"), receipt_id="supervisor-cross-1"
    )
    coact = CoactController(
        _FakeCompressorClient(compressed_text="z" * 200),
        config=CoactConfig(min_output_chars=800),
    )
    coact.on_tool_output(
        _long_tool_event(), focus_query="Q", receipt_id="coact-cross-1"
    )

    # A key minted by another controller arm cannot confirm this one.
    with pytest.raises(ValueError, match="unknown"):
        coact.confirm_delivery(
            "supervisor-cross-1",
            next_request_id="request-2",
            observed_text="z" * 200,
        )
    with pytest.raises(ValueError, match="unknown"):
        supervisor.confirm_delivery(
            "coact-cross-1",
            next_request_id="request-2",
            observed_text="reply",
        )
    with pytest.raises(ValueError, match="request"):
        coact.confirm_delivery(
            "coact-cross-1",
            next_request_id="",
            observed_text="z" * 200,
        )


def test_coact_reset_clears_local_counters_not_ledger() -> None:
    client = _FakeCompressorClient(compressed_text="z" * 200)
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="fake-model")
    controller = CoactController(
        client,
        config=CoactConfig(min_output_chars=800),
        ledger=ledger,
        run_id="run-1",
        model_id="fake-model",
    )
    controller.on_tool_output(
        _long_tool_event(), focus_query="Q", receipt_id="coact-reset-1"
    )
    assert controller.compression_stats()["total_evaluated_outputs"] == 1
    assert len(ledger.raw_usages) == 1

    controller.reset()

    stats = controller.compression_stats()
    assert stats["total_evaluated_outputs"] == 0
    assert stats["total_original_chars"] == 0
    assert stats["effective_char_reduction_ratio"] is None
    assert controller.overhead_usages == []
    assert len(ledger.raw_usages) == 1
    with pytest.raises(ValueError, match="unknown"):
        controller.confirm_delivery(
            "coact-reset-1",
            next_request_id="request-2",
            observed_text="z" * 200,
        )
