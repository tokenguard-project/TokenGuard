"""External acceptance grading tests for task_02_readonly_to_edit_pivot."""

from __future__ import annotations

import pytest
from scheduler.ratelimit import SlidingWindowLimiter
from scheduler.retry import compute_backoff_delay


def test_sliding_window_exact_boundary_expires() -> None:
    limiter = SlidingWindowLimiter(limit=2, window_seconds=10.0)
    assert limiter.allow(100.0) is True
    assert limiter.allow(105.0) is True
    assert limiter.allow(109.9) is False
    # At exact boundary 110.0, timestamp 100.0 (110.0 - 10.0) must expire.
    assert limiter.allow(110.0) is True


def test_backoff_respects_max_delay_and_non_negative_with_jitter() -> None:
    # Even with positive jitter, delay must never exceed max_delay.
    assert compute_backoff_delay(5, base_delay=1.0, max_delay=10.0, jitter=3.5) == pytest.approx(10.0)
    assert compute_backoff_delay(0, base_delay=0.5, max_delay=10.0, jitter=15.0) == pytest.approx(10.0)
    # Even with negative jitter, delay must never go below 0.
    assert compute_backoff_delay(0, base_delay=0.5, max_delay=10.0, jitter=-2.0) == pytest.approx(0.0)
    # Normal bounded jitter works as expected.
    assert compute_backoff_delay(1, base_delay=1.0, max_delay=10.0, jitter=0.25) == pytest.approx(2.25)
