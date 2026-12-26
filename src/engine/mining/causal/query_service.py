"""Causal chain KB query service (T12) with optional semantic fallback (T15).

Wraps the storage repository's :func:`query_chain_pattern` and adds
:class:`SemanticPatternMatcher` as a secondary match layer.
"""

from __future__ import annotations

from typing import Protocol

from sqlalchemy.orm import Session as DBSession

from src.engine.mining.causal.analysis_provider import DeepSeekProvider
from src.engine.mining.causal.schemas import ChainPatternMatch
from src.engine.platform.storage.repositories.causal_chain_patterns import (
    query_chain_pattern as _repo_query,
)

# ---------------------------------------------------------------------------
# T15: Semantic pattern matcher interface
# ---------------------------------------------------------------------------


class SemanticPatternMatcher(Protocol):
    """Secondary semantic match for KB queries.

    Only invoked when structural matching (exact/prefix/structural) returns
    no results.  Input: a signature fragment and relevant context.
    Output: a list of matches, typically with ``match_type="semantic"``
    and lower confidence.
    """

    def __call__(
        self,
        signature_fragment: str,
        context: str,
    ) -> list[ChainPatternMatch]:
        ...


class FakeSemanticPatternMatcher:
    """Fake semantic matcher — returns an empty list by default.

    No network calls.  Can be configured with fixed results for testing.
    """

    def __init__(self, fixed_results: list[ChainPatternMatch] | None = None) -> None:
        self._results = fixed_results or []

    def __call__(
        self,
        signature_fragment: str,
        context: str,
    ) -> list[ChainPatternMatch]:
        return list(self._results)


class ProviderSemanticMatcher:
    """Adapts :class:`AnalysisProvider` to the :class:`SemanticPatternMatcher`
    protocol.

    Uses ``provider.match_pattern_semantically()`` for semantic matching.
    """

    def __init__(self, provider) -> None:
        self._provider = provider

    def __call__(
        self,
        signature_fragment: str,
        context: str,
    ) -> list[ChainPatternMatch]:
        return self._provider.match_pattern_semantically(
            signature_fragment, context
        )


def _resolve_default_semantic_matcher() -> SemanticPatternMatcher | None:
    """Resolve the default semantic matcher for production.

    Wraps a configured :class:`DeepSeekProvider` in
    :class:`ProviderSemanticMatcher`.  Otherwise returns ``None`` (no
    semantic fallback).
    """
    provider = DeepSeekProvider()
    if provider.is_available:
        return ProviderSemanticMatcher(provider)
    return None


# ---------------------------------------------------------------------------
# T12: Query service
# ---------------------------------------------------------------------------


def query_chain_pattern_service(
    db: DBSession,
    signature_fragment: str,
    *,
    match_type: str = "prefix",
    min_confidence: float = 0.0,
    limit: int = 50,
    semantic_matcher: SemanticPatternMatcher | None = None,
    semantic_context: str = "",
) -> list[ChainPatternMatch]:
    """Query KB patterns by signature fragment, with optional semantic fallback.

    Parameters:
        db: Active DB session.
        signature_fragment: Signature or partial signature.
        match_type: ``"exact"``, ``"prefix"``, or ``"structural"``.
        min_confidence: Minimum ``verdict_confidence`` filter.
        limit: Maximum results.
        semantic_matcher: If provided and structural match returns 0 results,
            falls back to semantic matching.
        semantic_context: Additional context for the semantic matcher
            (e.g. tool name, prompt snippet).

    Returns:
        Matched patterns sorted by confidence × occurrence count.
    """
    results = _repo_query(
        db,
        signature_fragment,
        match_type=match_type,
        min_confidence=min_confidence,
        limit=limit,
    )

    # Resolve default semantic matcher when none is explicitly provided.
    # In production with a configured provider, this activates the semantic
    # matcher automatically.
    if semantic_matcher is None:
        semantic_matcher = _resolve_default_semantic_matcher()

    if not results and semantic_matcher is not None:
        results = semantic_matcher(signature_fragment, semantic_context)
        # Cap confidence for semantic matches
        for r in results:
            r.match_confidence = min(r.match_confidence, 0.5)
        results.sort(
            key=lambda m: m.verdict_confidence * m.occurrence_count, reverse=True
        )

    return results
