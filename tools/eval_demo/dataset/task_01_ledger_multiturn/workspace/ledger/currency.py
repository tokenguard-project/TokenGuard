"""Currency conversion utilities."""

from __future__ import annotations

from collections.abc import Mapping


def convert(
    amount: float,
    src: str,
    dst: str,
    rates: Mapping[tuple[str, str], float],
) -> float:
    """Convert *amount* from *src* to *dst* using *rates*.

    Currently only supports identity and direct lookup.
    """
    src_code = src.upper()
    dst_code = dst.upper()
    if src_code == dst_code:
        return round(float(amount), 6)
    direct = rates.get((src_code, dst_code))
    if direct is not None:
        return round(float(amount) * float(direct), 6)
    raise ValueError(f"Unsupported currency pair: {src_code}->{dst_code}")
