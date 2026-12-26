"""Exponential backoff retry delay calculator."""

from __future__ import annotations


def compute_backoff_delay(
    attempt: int,
    *,
    base_delay: float = 0.5,
    max_delay: float = 10.0,
    jitter: float = 0.0,
) -> float:
    """Compute retry delay for 0-indexed *attempt*."""
    if attempt < 0:
        raise ValueError("attempt must be >= 0")
    if base_delay < 0 or max_delay < 0:
        raise ValueError("delays must be non-negative")
    raw = float(base_delay) * (2**attempt)
    capped = min(raw, float(max_delay))
    # BUG: adding jitter after capping can exceed max_delay or go below 0
    return capped + float(jitter)
