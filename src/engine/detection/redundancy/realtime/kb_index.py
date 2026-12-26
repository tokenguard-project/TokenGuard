"""In-memory index over the ``CausalChainPattern`` knowledge base.

Loaded once per :class:`~.guard.CurrentStateGuard` inspection cycle (or
reused across cycles by the caller) so chain-signature lookups during
real-time disposition are O(1) dict lookups, not a DB round-trip per
candidate. Zero-LLM, zero-threshold: a signature either matches an
``enabled`` pattern row or it does not.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy.orm import Session

from src.engine.platform.storage.models import CausalChainPattern

if TYPE_CHECKING:
    pass


@dataclass
class KbIndex:
    """Signature -> enabled ``CausalChainPattern`` lookup.

    When multiple enabled rows share the same ``chain_signature`` (should
    be rare — ``storage.upsert_chain_pattern`` upserts by signature — but
    defensively handled here), the row with the highest
    ``occurrence_count`` wins; ties broken by the most recently
    ``updated_at``.
    """

    _by_signature: dict[str, CausalChainPattern]

    @classmethod
    def load(cls, db: Session) -> "KbIndex":
        rows = (
            db.query(CausalChainPattern)
            .filter(CausalChainPattern.enabled.is_(True))
            .all()
        )

        by_signature: dict[str, CausalChainPattern] = {}
        for row in rows:
            sig = row.chain_signature
            if sig is None:
                continue
            existing = by_signature.get(sig)
            if existing is None or _is_more_authoritative(row, existing):
                by_signature[sig] = row

        return cls(_by_signature=by_signature)

    def match(self, signature: str) -> CausalChainPattern | None:
        """Return the enabled pattern for *signature*, or ``None``."""
        return self._by_signature.get(signature)

    def pattern_id(self, signature: str) -> str | None:
        """Return the matched pattern's ``id``, or ``None`` if unmatched."""
        pattern = self.match(signature)
        return pattern.id if pattern is not None else None


def _is_more_authoritative(candidate: CausalChainPattern, existing: CausalChainPattern) -> bool:
    candidate_count = candidate.occurrence_count or 0
    existing_count = existing.occurrence_count or 0
    if candidate_count != existing_count:
        return candidate_count > existing_count

    candidate_updated = candidate.updated_at
    existing_updated = existing.updated_at
    if candidate_updated is None or existing_updated is None:
        return False
    return candidate_updated > existing_updated
