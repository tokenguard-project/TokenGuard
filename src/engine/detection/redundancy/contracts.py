"""Locator contract errors and verdict validation.

The locator's failure semantics (phase 1 spec): a judge output that is
missing, malformed, or points at an impossible target aborts the pass with a
coded :class:`LocatorContractError` instead of being repaired with defaults.
A real judge ``CANNOT_DECIDE`` is a business conclusion, never an error and
never something the pipeline may fabricate.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.engine.detection.redundancy.judge import RedundancyVerdict

VALID_VERDICTS = frozenset({"REDUNDANT", "NOT_REDUNDANT", "CANNOT_DECIDE"})

ALLOWED_REDUNDANCY_CATEGORIES = frozenset(
    {"irrelevant_read", "idle_loop", "goal_inflation"}
)


class LocatorContractError(ValueError):
    """A locator input/output violated its structural contract."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        message = code if not detail else f"{code}: {detail}"
        super().__init__(message)


def validate_locator_verdict(
    verdict: object, *, context: str = ""
) -> "RedundancyVerdict":
    """Validate one judge output in place; return it unchanged when valid.

    Raises :class:`LocatorContractError` with a precise code on any violation.
    ``NOT_REDUNDANT``/``CANNOT_DECIDE`` outputs are never mutated and never
    given a default category.
    """
    from src.engine.detection.redundancy.judge import RedundancyVerdict

    where = f" ({context})" if context else ""
    if not isinstance(verdict, RedundancyVerdict):
        raise LocatorContractError(
            "INVALID_VERDICT_TYPE", f"expected RedundancyVerdict{where}"
        )
    if verdict.verdict not in VALID_VERDICTS:
        raise LocatorContractError(
            "INVALID_VERDICT_VALUE",
            f"unexpected verdict {verdict.verdict!r}{where}",
        )
    if verdict.verdict == "REDUNDANT":
        if not verdict.category:
            raise LocatorContractError(
                "MISSING_REDUNDANCY_CATEGORY", f"REDUNDANT without category{where}"
            )
        if verdict.category not in ALLOWED_REDUNDANCY_CATEGORIES:
            raise LocatorContractError(
                "UNKNOWN_REDUNDANCY_CATEGORY",
                f"category {verdict.category!r} not in "
                f"{sorted(ALLOWED_REDUNDANCY_CATEGORIES)}{where}",
            )
        if not verdict.redundant_node_ids:
            raise LocatorContractError(
                "EMPTY_REDUNDANT_TARGETS", f"REDUNDANT without targets{where}"
            )
    _validate_verdict_kind(verdict, where)
    return verdict


def _validate_verdict_kind(verdict: "RedundancyVerdict", where: str) -> None:
    """A verdict's kind is absent, or a known kind of its REDUNDANT category.

    A non-REDUNDANT verdict may name the kind it was judged under (an E-r2
    ``NOT_REDUNDANT``), but that kind must still be known.  Nothing is ever
    inferred from the rationale and nothing is downgraded.
    """
    from src.engine.detection.redundancy.kinds import (
        RedundancyKindError,
        category_for_kind,
        validate_kind,
    )

    kind = getattr(verdict, "kind", None)
    if kind is None:
        return
    try:
        if verdict.verdict == "REDUNDANT":
            validate_kind(kind, verdict.category)
        else:
            category_for_kind(kind)
    except RedundancyKindError as exc:
        raise LocatorContractError(exc.code, f"{exc}{where}") from None
