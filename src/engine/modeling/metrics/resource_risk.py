"""Resource risk — convert resource pressure into suspicious candidates.

Design authority: docs/specs/02-data-model.md and the
multi-resource foundation design.

This module owns the SuspiciousResourceCandidate model.  It does NOT
decide redundancy — that is left to the causal-chain KB and MCP layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------


@dataclass
class ResourceRiskReason:
    """A single resource dimension that exceeded its threshold."""

    dimension: Literal["token", "memory", "cpu", "disk", "network"]
    value: float
    threshold: float
    ratio: float


@dataclass
class SuspiciousResourceCandidate:
    """A span / node flagged because its resource consumption is abnormally high.

    This is NOT a redundancy verdict — it only says "this span is worth
    diagnosing".  The causal-chain KB and MCP layer decide whether the
    span is actually redundant.
    """

    session_id: str
    span_id: str | None = None
    process_id: int | None = None
    node_id: str | None = None
    pressure_score: float = 0.0
    dominant_dim: str = ""
    resource_reasons: list[ResourceRiskReason] = field(default_factory=list)
    data_source: str = "resource_pressure"
    confidence: Literal["low", "medium", "high"] = "medium"
    binding_confidence: Literal["low", "medium", "high"] = "low"
    missing_reason: str | None = None

    @property
    def is_executable(self) -> bool:
        """Only candidates with a known PID and medium/high binding confidence
        are safe to act on (terminate)."""
        return self.process_id is not None and self.binding_confidence in {"medium", "high"}

