"""Sliding window rate limiter."""

from __future__ import annotations

from collections import deque


class SlidingWindowLimiter:
    """Allows at most *limit* requests within a rolling *window_seconds* span."""

    def __init__(self, limit: int, window_seconds: float) -> None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self.limit = int(limit)
        self.window_seconds = float(window_seconds)
        self._events: deque[float] = deque()

    def allow(self, now: float) -> bool:
        """Record request at timestamp *now* if within quota."""
        cutoff = now - self.window_seconds
        # BUG: strict `<` retains timestamps at exact boundary `now - window_seconds`
        while self._events and self._events[0] < cutoff:
            self._events.popleft()
        if len(self._events) >= self.limit:
            return False
        self._events.append(now)
        return True

    def current_count(self) -> int:
        return len(self._events)
