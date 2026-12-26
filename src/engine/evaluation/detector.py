"""Call-time RQ1 verdicts built from the existing detector stack."""

from __future__ import annotations

import time
from collections import Counter
from typing import Any

from src.engine.detection.redundancy.provider_runtime import (
    DetectorPrediction,
    ProviderErrorRecord,
    ProviderUnavailableError,
    _INCOMPLETE_PROVIDER_ERRORS,
    _RecordingProvider,
    _prediction,
)
from src.engine.detection.redundancy.request_detection import (
    DetectionMode,
    RQ1Detector,
    RQ1_POST_DETECTORS,
    RQ1_PRE_DETECTORS,
    _RULE1_OBSERVATIONS,
    _node_by_tool_use_id,
    _rule1_decision,
    _rule1_from_evidence,
)


class RequestCounter:
    """Count and time every HTTP request the analysis provider actually sends.

    Wraps the provider's single request entry point; request content is not
    touched. Candidates, cache hits and batch sizes are counted elsewhere.
    """

    def __init__(self, provider: Any) -> None:
        self.count = 0
        self.seconds = 0.0
        self.errors: Counter[str] = Counter()
        # Count single attempts, so a resend after a rate limit is a request.
        entry = "_post_once" if callable(getattr(provider, "_post_once", None)) else "_post"
        original = getattr(provider, entry, None)
        if not callable(original):
            return

        def counted(*args: Any, **kwargs: Any) -> Any:
            started = time.monotonic()
            try:
                result = original(*args, **kwargs)
            finally:
                self.count += 1
                self.seconds += time.monotonic() - started
            error_kind = getattr(result, "error_kind", None)
            if error_kind:
                self.errors[str(error_kind)] += 1
            return result

        setattr(provider, entry, counted)

    def snapshot(self) -> tuple[int, float]:
        return self.count, self.seconds
