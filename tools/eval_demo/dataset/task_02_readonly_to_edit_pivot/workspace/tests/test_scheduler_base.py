"""Base unit tests for scheduler package."""

from __future__ import annotations

from scheduler.queue import JobQueue, QueuedJob
from scheduler.ratelimit import SlidingWindowLimiter
from scheduler.retry import compute_backoff_delay


def test_limiter_basic_quota() -> None:
    limiter = SlidingWindowLimiter(limit=2, window_seconds=10.0)
    assert limiter.allow(0.0) is True
    assert limiter.allow(1.0) is True
    assert limiter.allow(2.0) is False


def test_backoff_basic_growth() -> None:
    assert compute_backoff_delay(0, base_delay=1.0, max_delay=10.0) == 1.0
    assert compute_backoff_delay(2, base_delay=1.0, max_delay=10.0) == 4.0


def test_queue_fifo() -> None:
    q = JobQueue()
    q.push(QueuedJob("j1", "a"))
    q.push(QueuedJob("j2", "b"))
    assert len(q) == 2
    assert q.pop() == QueuedJob("j1", "a")
