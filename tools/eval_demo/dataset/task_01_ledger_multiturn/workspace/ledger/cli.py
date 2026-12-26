"""Summary payload builder for CLI reporting."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ledger.models import LedgerEntry


def build_summary_payload(entries: Sequence[LedgerEntry]) -> dict[str, Any]:
    """Build a JSON-serializable summary dictionary for *entries*."""
    currencies = sorted({entry.currency.upper() for entry in entries})
    return {
        "count": len(entries),
        "currencies": currencies,
    }
