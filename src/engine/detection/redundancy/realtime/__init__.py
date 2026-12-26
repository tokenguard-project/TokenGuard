"""Current-state redundancy detection + disposition (real-time package).

Public surface: :class:`CurrentStateGuard`, :class:`Disposition`,
:class:`FrozenState`, :class:`InFlightBehavior`, :class:`KbIndex`.
"""

from __future__ import annotations

from src.engine.detection.redundancy.realtime.dispositions import (
    Disposition,
    FrozenState,
    InFlightBehavior,
)
from src.engine.detection.redundancy.realtime.guard import CurrentStateGuard
from src.engine.detection.redundancy.realtime.kb_index import KbIndex

__all__ = [
    "CurrentStateGuard",
    "Disposition",
    "FrozenState",
    "InFlightBehavior",
    "KbIndex",
]
