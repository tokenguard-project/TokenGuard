"""Base unit tests for ledger package."""

from __future__ import annotations

from ledger import LedgerEntry, apply_discount, convert, sum_same_currency
from ledger.cli import build_summary_payload


def test_direct_conversion() -> None:
    assert convert(100.0, "USD", "EUR", {("USD", "EUR"): 0.9}) == 90.0


def test_apply_discount() -> None:
    assert apply_discount(200.0, 15.0) == 170.0


def test_sum_same_currency_and_summary() -> None:
    entries = [
        LedgerEntry("e1", "2026-01-01", "travel", 12.5, "USD"),
        LedgerEntry("e2", "2026-01-02", "meals", 7.5, "USD"),
    ]
    assert sum_same_currency(entries, "USD") == 20.0
    payload = build_summary_payload(entries)
    assert payload["count"] == 2
    assert payload["currencies"] == ["USD"]
