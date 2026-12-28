"""Ledger domain models."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LedgerEntry:
    entry_id: str
    date: str  # ISO YYYY-MM-DD
    category: str
    amount: float
    currency: str = "USD"
    memo: str = ""
