"""Ledger reconciliation helpers."""

from __future__ import annotations

from collections.abc import Sequence

from ledger.models import LedgerEntry


def sum_same_currency(entries: Sequence[LedgerEntry], currency: str) -> float:
    """Sum entries matching *currency* rounded to 2 decimals."""
    target = currency.upper()
    total = sum(
        float(entry.amount)
        for entry in entries
        if entry.currency.upper() == target
    )
    return round(total, 2)
