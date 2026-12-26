"""Open-loop local arrival replay for the RQ4 online path (phase 1).

Each event carries a fixed offset from one monotonic base.  A dispatcher
enqueues events at ``base + offset`` and never waits for completion, so a
later request can arrive while an earlier one is still served.  One worker per
session drains its FIFO in order, keeping causally dependent events of a
session ordered while different sessions run independently in parallel.

``handler`` is the only link to the real online path; this module never
imports production code, opens a network connection, touches a host, or runs
commands found in input.  ``handler`` must tolerate calls for different
sessions at the same time.

``actual_arrival`` is recorded when the dispatcher enqueues the event, so the
scheduler wait before the planned offset is not charged to it.
``latency = completion - actual_arrival`` is queue backlog plus service, the
real extra wait, not scheduler alignment.  ``over_budget`` marks each event
over ``budget``; the summary keeps a miss count and the maximum, so a median
cannot hide missed deadlines.  Offsets from an untrusted companion field are
labelled synthetic, never presented as observed.

A callback failure records only the exception type, never ``str(exc)``, so raw
request or tool text cannot leak into the report.  ``error_phase`` separates a
dispatch failure (``on_arrival``) from a handler failure, and a failing
``on_arrival`` never stops later requests: they are still dispatched, served,
and counted.  ``peak_outstanding`` counts every enqueued-but-not-completed
request (running plus waiting), not only the waiting queue.
"""
from __future__ import annotations

import math
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable

SYNTHETIC = "synthetic"
OBSERVED = "observed"
SOURCES = (SYNTHETIC, OBSERVED)

ERROR_DISPATCH = "dispatch"
ERROR_HANDLER = "handler"
ERROR_PHASES = (ERROR_DISPATCH, ERROR_HANDLER)


@dataclass(frozen=True)
class Event:
    """One request to replay at offset seconds from the monotonic base."""

    session: str
    offset: float
    payload: Any = None
    timestamp_source: str = SYNTHETIC

    def __post_init__(self) -> None:
        if not self.session:
            raise ValueError("session must be a non-empty id")
        if not math.isfinite(self.offset) or self.offset < 0:
            raise ValueError("offset must be a finite, non-negative seconds value")
        if self.timestamp_source not in SOURCES:
            raise ValueError(f"timestamp_source must be one of {SOURCES}")


@dataclass
class Result:
    """Per-event record of planned/actual arrival, service, completion, error."""

    index: int
    session: str
    offset: float
    timestamp_source: str
    planned_arrival: float = 0.0
    actual_arrival: float | None = None
    queue_start: float | None = None
    completion: float | None = None
    error: str | None = None
    error_phase: str | None = None
    over_budget: bool = False

    @property
    def queue_wait(self) -> float | None:
        return None if self.queue_start is None else self.queue_start - self.actual_arrival

    @property
    def latency(self) -> float | None:
        if self.actual_arrival is None or self.completion is None:
            return None
        return self.completion - self.actual_arrival


@dataclass
class Summary:
    results: tuple[Result, ...]
    peak_outstanding: int = 0
    backlog_events: int = 0
    errors: int = 0
    dispatch_errors: int = 0
    handler_errors: int = 0
    over_budget: int = 0
    completed: int = 0
    max_latency: float | None = None
    median_latency: float | None = None  # informational only; misses are counted

    def by_source(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for result in self.results:
            counts[result.timestamp_source] = counts.get(result.timestamp_source, 0) + 1
        return counts


class ArrivalReplay:
    """Dispatch events open-loop and record the backlog each callback causes."""

    def __init__(
        self,
        events: Iterable[Event],
        handler: Callable[[Event], Any],
        budget: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        on_arrival: Callable[[Event], None] | None = None,
    ) -> None:
        self._events = list(events)
        self._handler = handler
        if not isinstance(budget, (int, float)) or not math.isfinite(budget) or budget < 0:
            raise ValueError("budget must be a finite, non-negative seconds value")
        self._budget = budget
        self._clock = clock
        self._sleep = sleep
        self._on_arrival = on_arrival

    def run(self) -> Summary:
        events = self._events
        self._validate(events)
        self._results = [
            Result(i, e.session, e.offset, e.timestamp_source) for i, e in enumerate(events)
        ]
        self._lock = threading.Lock()
        self._per_outstanding: dict[str, int] = {}
        self._outstanding = 0
        self._peak = 0
        self._backlog = 0
        base = self._clock()
        queues = {e.session: queue.Queue() for e in events}
        workers = [
            threading.Thread(target=self._work, args=(s, q), daemon=True)
            for s, q in queues.items()
        ]
        for worker in workers:
            worker.start()
        dispatcher = threading.Thread(
            target=self._dispatch, args=(events, queues, base), daemon=True
        )
        dispatcher.start()
        dispatcher.join()
        for work in queues.values():
            work.put(None)
        for worker in workers:
            worker.join()
        return self._summary()

    @staticmethod
    def _validate(events: list[Event]) -> None:
        last: dict[str, float] = {}
        for event in events:
            if not isinstance(event, Event):
                raise TypeError("events must be Event instances")
            previous = last.get(event.session)
            if previous is not None and event.offset < previous:
                raise ValueError(
                    f"session {event.session!r} offsets must be non-decreasing "
                    "to preserve causal order"
                )
            last[event.session] = event.offset

    def _dispatch(self, events: list[Event], queues: dict[str, queue.Queue], base: float) -> None:
        # Stable sort: equal offsets keep input order; per-session order is validated.
        for index in sorted(range(len(events)), key=lambda i: events[i].offset):
            event = events[index]
            result = self._results[index]
            result.planned_arrival = base + event.offset
            wait = result.planned_arrival - self._clock()
            if wait > 0:
                self._sleep(wait)
            with self._lock:
                session_outstanding = self._per_outstanding.get(event.session, 0)
                if session_outstanding > 0:
                    self._backlog += 1
                self._per_outstanding[event.session] = session_outstanding + 1
                self._outstanding += 1
                self._peak = max(self._peak, self._outstanding)
            result.actual_arrival = self._clock()
            queues[event.session].put((result, event))
            if self._on_arrival is not None:
                try:
                    self._on_arrival(event)
                except Exception as exc:  # record and keep dispatching
                    result.error = type(exc).__name__
                    result.error_phase = ERROR_DISPATCH

    def _work(self, session: str, work: queue.Queue) -> None:
        while True:
            item = work.get()
            if item is None:
                return
            result, event = item
            result.queue_start = self._clock()
            try:
                self._handler(event)
            except Exception as exc:  # record type only; keep replaying
                result.error = type(exc).__name__
                result.error_phase = ERROR_HANDLER
            finally:
                result.completion = self._clock()
                with self._lock:
                    self._per_outstanding[session] -= 1
                    self._outstanding -= 1
                result.over_budget = result.completion - result.actual_arrival > self._budget

    def _summary(self) -> Summary:
        results = tuple(self._results)
        latencies = sorted(r.latency for r in results if r.latency is not None)
        dispatch_errors = sum(1 for r in results if r.error_phase == ERROR_DISPATCH)
        handler_errors = sum(1 for r in results if r.error_phase == ERROR_HANDLER)
        return Summary(
            results=results,
            peak_outstanding=self._peak,
            backlog_events=self._backlog,
            errors=dispatch_errors + handler_errors,
            dispatch_errors=dispatch_errors,
            handler_errors=handler_errors,
            over_budget=sum(1 for r in results if r.over_budget),
            completed=sum(1 for r in results if r.completion is not None),
            max_latency=latencies[-1] if latencies else None,
            median_latency=latencies[len(latencies) // 2] if latencies else None,
        )
