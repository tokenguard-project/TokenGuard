"""Invoice calculation helpers."""

from __future__ import annotations


def apply_discount(subtotal: float, discount_pct: float) -> float:
    """Apply a percentage discount to *subtotal*."""
    if discount_pct < 0.0 or discount_pct > 100.0:
        raise ValueError("discount_pct must be between 0 and 100")
    return round(float(subtotal) * (1.0 - float(discount_pct) / 100.0), 2)
