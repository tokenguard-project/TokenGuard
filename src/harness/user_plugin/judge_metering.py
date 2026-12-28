"""Auxiliary token and cost accounting for semantic judge attempts."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from threading import Lock
from types import MappingProxyType
from typing import Any, ClassVar

from .judge_contracts import ROLE_SEMANTIC_JUDGE, JudgeResult, JudgeUsage
from .usage import resolve_model_price

__all__ = ["JudgeMeter", "JudgeUsageSummary", "NetSavingsReport", "compute_net_savings"]

# USD per million uncached input, output, cached input, and cache-write tokens.
# Other known models, including Haiku, Luna and DeepSeek, use the shared table.
_EXTRA_RATES = {
    "gpt-5.4-mini": (0.75, 4.50, 0.075, 0.0),
    "gemini-2.5-flash": (0.30, 2.50, 0.03, 0.0),
    "gemini-2.0-flash": (0.10, 0.40, 0.025, 0.0),
}
_VERSION_SUFFIX = re.compile(r"-(?:\d{4}-\d{2}-\d{2}|\d{3}|latest)$")


@dataclass(frozen=True)
class JudgeUsageSummary:
    calls_total: int = 0
    calls_ok: int = 0
    calls_failed: int = 0
    stale_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float | None = 0.0
    cost_known: bool = True
    per_backend: Mapping[str, JudgeUsageSummary] = field(
        default_factory=lambda: MappingProxyType({})
    )
    per_model: Mapping[str, JudgeUsageSummary] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True)
class NetSavingsReport:
    gross_saved_tokens: int
    gross_saved_usd: float | None
    net_saved_tokens: int
    net_saved_usd: float | None
    judge_overhead_ratio: float | None


@dataclass(frozen=True)
class _Attempt:
    host: str
    scope_id: str
    purpose: str
    backend_id: str
    model: str
    ok: bool
    stale: bool
    usage: JudgeUsage
    cost_usd: float | None


def _price(result: JudgeResult, model: str, usage: JudgeUsage) -> float | None:
    if usage.cost_usd is not None and math.isfinite(usage.cost_usd) and usage.cost_usd >= 0:
        return usage.cost_usd
    if result.backend_id in {"ollama", "custom_api:ollama", "host_api:ollama"}:
        return 0.0
    if usage.measurement_kind == "unavailable":
        return None
    price, _ = resolve_model_price(model, allow_cache=False, allow_family_fallback=False)
    rates: tuple[float, float, float, float] | None
    if price is not None:
        rates = (
            price.input_per_1m,
            price.output_per_1m,
            price.cache_read_per_1m,
            price.cache_write_per_1m,
        )
    else:
        bare_model = model.strip().lower().rsplit("/", 1)[-1]
        rates = _EXTRA_RATES.get(_VERSION_SUFFIX.sub("", bare_model))
    if rates is None:
        return None
    # Both cache buckets are subsets of normalized input. Reasoning is already
    # included in normalized output and uses the same output rate.
    cache_read = min(usage.cache_read_tokens, usage.input_tokens)
    cache_write = min(usage.cache_write_tokens, usage.input_tokens - cache_read)
    uncached = usage.input_tokens - cache_read - cache_write
    return (
        uncached * rates[0]
        + usage.output_tokens * rates[1]
        + cache_read * rates[2]
        + cache_write * rates[3]
    ) / 1_000_000


def _summarize(
    attempts: Sequence[_Attempt],
    *,
    breakdowns: bool = False,
) -> JudgeUsageSummary:
    calls_ok = stale_calls = input_tokens = output_tokens = 0
    cache_read = cache_write = reasoning = 0
    costs: list[float] = []
    backends: dict[str, list[_Attempt]] = defaultdict(list)
    models: dict[str, list[_Attempt]] = defaultdict(list)
    for attempt in attempts:
        calls_ok += attempt.ok
        stale_calls += attempt.stale
        usage = attempt.usage
        input_tokens += usage.input_tokens
        output_tokens += usage.output_tokens
        cache_read += usage.cache_read_tokens
        cache_write += usage.cache_write_tokens
        reasoning += usage.reasoning_tokens
        if attempt.cost_usd is not None:
            costs.append(attempt.cost_usd)
        if breakdowns:
            backends[attempt.backend_id].append(attempt)
            models[attempt.model].append(attempt)
    cost_known = len(costs) == len(attempts)
    return JudgeUsageSummary(
        calls_total=len(attempts),
        calls_ok=calls_ok,
        calls_failed=len(attempts) - calls_ok,
        stale_calls=stale_calls,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        reasoning_tokens=reasoning,
        total_tokens=input_tokens + output_tokens,
        cost_usd=math.fsum(costs) if cost_known else None,
        cost_known=cost_known,
        per_backend=MappingProxyType({key: _summarize(group) for key, group in backends.items()}),
        per_model=MappingProxyType({key: _summarize(group) for key, group in models.items()}),
    )


def _summary_dict(summary: JudgeUsageSummary) -> dict[str, Any]:
    payload = {item.name: getattr(summary, item.name) for item in fields(summary)}
    payload["per_backend"] = {
        key: _summary_dict(value) for key, value in summary.per_backend.items()
    }
    payload["per_model"] = {key: _summary_dict(value) for key, value in summary.per_model.items()}
    return payload


class JudgeMeter:
    """Record independently billed judge attempts, including late results."""

    usage_role: ClassVar[str] = ROLE_SEMANTIC_JUDGE

    def __init__(self) -> None:
        self._lock = Lock()
        self._attempt_ids: set[str] = set()
        self._roots: dict[str, list[_Attempt]] = defaultdict(list)

    def record_attempt(
        self,
        result: JudgeResult,
        *,
        host: str,
        root_session_id: str,
        scope_id: str = "main",
        purpose: str = "request_kind",
        stale: bool = False,
    ) -> bool:
        with self._lock:
            if result.attempt_id in self._attempt_ids:
                return False
            model = result.actual_model or result.requested_model or "unknown"
            usage = result.usage or JudgeUsage(measurement_kind="unavailable")
            attempt = _Attempt(
                host=host,
                scope_id=scope_id,
                purpose=purpose,
                backend_id=result.backend_id,
                model=model,
                ok=result.ok,
                stale=stale,
                usage=usage,
                cost_usd=_price(result, model, usage),
            )
            self._roots[root_session_id].append(attempt)
            self._attempt_ids.add(result.attempt_id)
        return True

    def snapshot_for_root(self, root_session_id: str) -> JudgeUsageSummary:
        with self._lock:
            attempts = tuple(self._roots.get(root_session_id, ()))
        return _summarize(attempts, breakdowns=True)

    def to_aux_usage_dict(self, root_session_id: str) -> dict[str, Any]:
        """Export normalized counters with the session ledger's calls and model keys."""
        summary = self.snapshot_for_root(root_session_id)
        payload = _summary_dict(summary)
        model = next(iter(summary.per_model)) if len(summary.per_model) == 1 else None
        payload.update(
            usage_role=self.usage_role,
            calls=summary.calls_total,
            model=model if model != "unknown" else None,
        )
        return payload


def compute_net_savings(
    *,
    gross_saved_tokens: int,
    gross_saved_usd: float | None,
    judge_summary: JudgeUsageSummary,
) -> NetSavingsReport:
    judge_tokens = judge_summary.total_tokens
    judge_cost = judge_summary.cost_usd if judge_summary.cost_known else None
    return NetSavingsReport(
        gross_saved_tokens=gross_saved_tokens,
        gross_saved_usd=gross_saved_usd,
        net_saved_tokens=gross_saved_tokens - judge_tokens,
        net_saved_usd=(
            gross_saved_usd - judge_cost
            if gross_saved_usd is not None and judge_cost is not None
            else None
        ),
        judge_overhead_ratio=judge_tokens / gross_saved_tokens if gross_saved_tokens > 0 else None,
    )
