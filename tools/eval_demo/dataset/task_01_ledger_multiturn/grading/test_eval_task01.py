"""External acceptance grading tests for task_01_ledger_multiturn."""

from __future__ import annotations

import ledger
import pytest
from ledger.cli import build_summary_payload
from ledger.currency import convert
from ledger.invoicing import compute_invoice_total
from ledger.models import LedgerEntry
from ledger.reconcile import aggregate_by_currency, filter_entries_by_date


def test_triangulated_currency_conversion() -> None:
    rates = {
        ("USD", "EUR"): 0.8,
        ("USD", "JPY"): 150.0,
    }
    assert convert(100.0, "USD", "EUR", rates) == pytest.approx(80.0, rel=1e-4)
    # Reverse pair EUR -> USD
    assert convert(80.0, "EUR", "USD", rates) == pytest.approx(100.0, rel=1e-4)
    # 2-hop triangulation EUR -> USD -> JPY
    assert convert(80.0, "EUR", "JPY", rates) == pytest.approx(15000.0, rel=1e-4)
    with pytest.raises(ValueError):
        convert(10.0, "EUR", "GBP", rates)


def test_aggregate_by_currency() -> None:
    rates = {("USD", "EUR"): 0.8, ("USD", "GBP"): 0.75}
    entries = [
        LedgerEntry("e1", "2026-01-10", "ops", 100.0, "USD"),
        LedgerEntry("e2", "2026-01-11", "ops", 80.0, "EUR"),
        LedgerEntry("e3", "2026-01-12", "ops", 75.0, "GBP"),
    ]
    assert aggregate_by_currency(entries, "USD", rates) == pytest.approx(300.0, abs=0.01)


def test_ide_edit_export_and_summary_tags() -> None:
    assert hasattr(ledger, "format_entry_tag")
    entries = [
        LedgerEntry("e1", "2026-02-01", "cloud", 50.0, "USD"),
        LedgerEntry("e2", "2026-02-02", "travel", 40.0, "EUR"),
    ]
    assert ledger.format_entry_tag(entries[0]) == "cloud:USD"
    payload = build_summary_payload(entries)
    assert payload["tags"] == ["cloud:USD", "travel:EUR"]


def test_compound_tax_invoice_total() -> None:
    # 200 * (1 - 0.10) = 180; 180 * 1.10 * 1.05 = 207.90
    assert compute_invoice_total(200.0, discount_pct=10.0, tax_rates=(0.10, 0.05)) == pytest.approx(207.90, abs=0.01)
    assert compute_invoice_total(100.0, discount_pct=0.0, tax_rates=()) == pytest.approx(100.0, abs=0.01)
    with pytest.raises(ValueError):
        compute_invoice_total(100.0, discount_pct=-1.0)
    with pytest.raises(ValueError):
        compute_invoice_total(100.0, discount_pct=101.0)


def test_filter_entries_by_date() -> None:
    entries = [
        LedgerEntry("e1", "2026-01-01", "a", 10.0, "USD"),
        LedgerEntry("e2", "2026-01-15", "b", 20.0, "USD"),
        LedgerEntry("e3", "2026-02-01", "c", 30.0, "USD"),
    ]
    filtered = filter_entries_by_date(entries, start_date="2026-01-10", end_date="2026-02-01")
    assert [e.entry_id for e in filtered] == ["e2", "e3"]
    assert [e.entry_id for e in filter_entries_by_date(entries, end_date="2026-01-15")] == ["e1", "e2"]
