"""Deterministic tests for the open-loop arrival replay tool.

Only synthetic events and the standard library are used.  No network, host,
production module, trajectory, or command from any input is touched; callbacks
are local functions only.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arrival_replay as replay  # noqa: E402


def test_same_session_keeps_order_and_records_backlog():
    n = 4
    arrived: list[int] = []
    release = threading.Event()
    seen: list[int] = []

    def on_arrival(event: replay.Event) -> None:
        arrived.append(event.payload)
        if len(arrived) == n:
            release.set()

    def handler(event: replay.Event) -> None:
        seen.append(event.payload)
        release.wait(2.0)  # first handler blocks until every event has arrived

    events = [replay.Event("s", 0.0, i) for i in range(n)]
    summary = replay.ArrivalReplay(
        events, handler, budget=0.0, on_arrival=on_arrival
    ).run()

    assert seen == list(range(n))            # FIFO per session, despite open loop
    # peak_outstanding counts every enqueued-but-not-completed request, so it
    # includes running and waiting requests; it is not the waiting-queue length.
    assert summary.peak_outstanding == n     # all n outstanding at once
    assert summary.backlog_events == n - 1   # later ones arrived while busy
    assert summary.completed == n
    assert summary.errors == 0
    assert summary.over_budget == n          # zero budget: every miss is counted
    assert summary.max_latency >= summary.median_latency


def test_cross_session_runs_in_parallel():
    barrier = threading.Barrier(2, timeout=1.0)

    def handler(event: replay.Event) -> None:
        barrier.wait()  # both sessions must be in flight together

    events = [replay.Event("a", 0.0, 1), replay.Event("b", 0.0, 2)]
    summary = replay.ArrivalReplay(events, handler, budget=1.0).run()

    assert summary.errors == 0
    assert summary.completed == 2
    assert {r.session for r in summary.results} == {"a", "b"}


def test_handler_exception_records_only_type_and_replay_continues():
    seen: list[int] = []
    leaked = "secret request body that must not reach the report"

    def handler(event: replay.Event) -> None:
        seen.append(event.payload)
        if event.payload == 1:
            raise RuntimeError(leaked)

    events = [replay.Event("s", 0.0, i) for i in range(3)]
    summary = replay.ArrivalReplay(events, handler, budget=1.0).run()

    assert seen == [0, 1, 2]
    assert summary.completed == 3
    assert summary.errors == 1
    assert summary.handler_errors == 1
    assert summary.dispatch_errors == 0
    assert summary.results[1].error == "RuntimeError"
    assert summary.results[1].error_phase == replay.ERROR_HANDLER
    assert leaked not in (summary.results[1].error or "")
    assert summary.results[0].error is None and summary.results[2].error is None


def test_arrival_callback_failure_is_recorded_and_later_requests_proceed():
    calls: list[int] = []

    def on_arrival(event: replay.Event) -> None:
        calls.append(event.payload)
        if event.payload == 0:
            raise RuntimeError("callback boom")

    def handler(event: replay.Event) -> None:
        return None

    events = [replay.Event("s", 0.0, i) for i in range(3)]
    summary = replay.ArrivalReplay(
        events, handler, budget=1.0, on_arrival=on_arrival
    ).run()

    assert calls == [0, 1, 2]           # dispatcher kept going after the failure
    assert len(summary.results) == 3    # later requests are still retained
    assert summary.completed == 3       # and actually served
    assert summary.dispatch_errors == 1
    assert summary.handler_errors == 0
    assert summary.errors == 1          # not silently counted as success
    assert summary.results[0].error == "RuntimeError"
    assert summary.results[0].error_phase == replay.ERROR_DISPATCH
    assert summary.results[1].error is None and summary.results[2].error is None


@pytest.mark.parametrize(
    "budget", [float("nan"), float("inf"), float("-inf"), -0.001]
)
def test_non_finite_or_negative_budget_is_rejected(budget):
    with pytest.raises(ValueError, match="budget"):
        replay.ArrivalReplay([], lambda event: None, budget=budget)


def test_zero_budget_is_allowed():
    summary = replay.ArrivalReplay([], lambda event: None, budget=0.0).run()
    assert summary.results == ()
    assert summary.peak_outstanding == 0


def test_out_of_order_offsets_in_one_session_are_rejected():
    events = [replay.Event("s", 0.0), replay.Event("s", 0.5), replay.Event("s", 0.2)]
    with pytest.raises(ValueError, match="causal order"):
        replay.ArrivalReplay(events, lambda event: None, budget=1.0).run()


def test_unknown_timestamp_source_is_rejected():
    with pytest.raises(ValueError):
        replay.Event("s", 0.0, timestamp_source="guess")


def test_scheduler_wait_is_not_charged_and_sources_stay_separate():
    offset = 0.05
    events = [
        replay.Event("s", offset, timestamp_source=replay.OBSERVED),
        replay.Event("t", offset, timestamp_source=replay.SYNTHETIC),
    ]
    summary = replay.ArrivalReplay(events, lambda event: None, budget=1.0).run()

    assert summary.by_source() == {replay.OBSERVED: 1, replay.SYNTHETIC: 1}
    for result in summary.results:
        assert result.actual_arrival >= result.planned_arrival
        # The 50 ms scheduler alignment is excluded from the event latency.
        assert result.latency is not None and result.latency < offset
