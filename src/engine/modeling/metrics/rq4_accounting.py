"""RQ4 unified token accounting, pricing, and paired comparison metrics.

Design rules:

* **Every request attempt is recorded.**  Misses, errors, timeouts, and retries
  all consume tokens and therefore must appear in the ledger.
* **Cache columns are mutually exclusive.**  Some providers report
  ``input_tokens`` inclusive of cache reads/writes (3-column shape, e.g.
  OpenAI/DeepSeek); others report cache columns separately (4-column shape,
  e.g. Anthropic).  Normalization removes cache components from the
  non-cached input column so that no token is counted twice.
* **Cost has two views.**  Gross cost covers the main agent only; net cost adds
  the accounting overhead of tool-intent / F.6 helper requests.
* **Unknown usage stays visible.**  A request without token counts is marked
  ``usage_known=False`` and its cost is ``None`` instead of silently becoming 0.

The module is pure standard library and has no external dependencies.
"""

from __future__ import annotations

import copy
import json
import math
import statistics
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Literal, TypeVar

__all__ = [
    "BehaviorEventRecord",
    "CorpusIncidence",
    "LatencyStats",
    "ModelPrice",
    "NormalizedUsage",
    "PairOutcome",
    "PairedSavingsReport",
    "PricingTable",
    "RawUsageRecord",
    "StepTimingRecord",
    "TrajectoryLedger",
    "TrajectorySummary",
    "UsageRole",
    "UsageSummary",
    "compare_paired_runs",
    "compute_corpus_incidence",
    "make_attempt_id",
    "normalize_usage",
    "sum_normalized_usages",
    "summarize_latencies",
    "summarize_usage_records",
]


class UsageRole(str, Enum):
    """Actor that emitted an LLM request.

    ``SUBAGENT`` / ``TITLE`` / ``COMPACTION`` are native auxiliary-model
    attempts (sub-agent, conversation title, natural compaction).  They are
    independent non-main sub-items: they join the total overhead cost but stay
    separate from tool-intent / F.6 / baseline accounting, and a native
    sub-agent attempt never masquerades as intent verification.
    """

    MAIN_AGENT = "main_agent"
    TOOL_INTENT = "tool_intent"
    TOOL_F6 = "tool_f6"
    BASELINE_SUPERVISOR = "baseline_supervisor"
    BASELINE_COACT = "baseline_coact"
    BASELINE_MWL = "baseline_mwl"
    BASELINE_GRAPHECTORY = "baseline_graphectory"
    SUBAGENT = "subagent"
    TITLE = "title"
    COMPACTION = "compaction"

    @property
    def is_host_task_role(self) -> bool:
        """``True`` for evaluated host-agent task roles in bucket ``M``."""
        return self in _HOST_TASK_ROLES

    @property
    def is_tool_overhead(self) -> bool:
        """``True`` for tool/intervention/baseline overhead roles in bucket ``S``."""
        return self not in _HOST_TASK_ROLES


_HOST_TASK_ROLES = frozenset(
    {
        UsageRole.MAIN_AGENT,
        UsageRole.SUBAGENT,
        UsageRole.TITLE,
        UsageRole.COMPACTION,
    }
)


@dataclass(frozen=True)
class RawUsageRecord:
    """One raw provider response for one request attempt.

    ``input_includes_cache`` marks the provider shape:

    * ``True``  - ``input_tokens`` already contains cache reads/writes
      (3-column OpenAI/DeepSeek-style usage).
    * ``False`` - cache reads/writes are reported independently
      (4-column Anthropic-style usage).

    ``read_applicable`` / ``write_applicable`` may only be set to ``False``
    when the provider's locked-version contract proves that cache reporting
    does not apply to the request.  In that case a missing cache value is
    folded to a structural zero; a non-zero value is a contradiction and is
    rejected.  With the flags left ``True`` (the default), a missing cache
    value is an unknown observation, not zero.
    """

    role: UsageRole
    model_id: str
    attempt_id: str
    status: Literal["ok", "error", "timeout", "unknown"] = "ok"
    hit_detected: bool = False
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    input_includes_cache: bool = False
    latency_ms: float | None = None
    price_version: str = "v1"
    read_applicable: bool = True
    write_applicable: bool = True


@dataclass(frozen=True)
class NormalizedUsage:
    """Mutually exclusive token columns.

    ``total_input_tokens`` is the sum of non-cached input, cache reads, and
    cache writes; each token appears in exactly one column.

    ``read_known`` / ``write_known`` record whether the corresponding cache
    column was actually observed (a cache column may be structurally zero
    when the provider contract proves it does not apply).  The
    ``cache_observed_*`` counters are additive statistics: a single record
    contributes to them only when input, output, cache read, and cache write
    are all complete and cache reads are applicable.  ``attempt_count``
    counts every physical request attempt, including unknown ones.
    """

    non_cached_input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    usage_known: bool = True
    has_cache_write: bool = False
    read_known: bool = True
    write_known: bool = True
    cache_observed_input: int = 0
    cache_observed_read: int = 0
    cache_observed_count: int = 0
    attempt_count: int = 0

    @property
    def total_input_tokens(self) -> int:
        """All input tokens across the three exclusive input columns."""
        return (
            self.non_cached_input_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
        )

    @property
    def total_tokens(self) -> int:
        """Total input plus output tokens."""
        return self.total_input_tokens + self.output_tokens

    @property
    def cache_hit_rate(self) -> float | None:
        """Whole-group ``ΣR / Σ(U+R+W)``, or ``None`` if not fully observable.

        Every entry in the group must be known and cache-read applicable with
        a positive denominator.  A missing report therefore makes the group
        rate undefined instead of masquerading as a zero hit.
        """
        if not self.usage_known or not self.read_known:
            return None
        total_input = self.total_input_tokens
        if total_input == 0:
            return None
        return self.cache_read_tokens / total_input

    @property
    def observed_cache_hit_rate(self) -> float | None:
        """Hit rate over observable entries only, or ``None`` for zero denominator."""
        if self.cache_observed_input == 0:
            return None
        return self.cache_observed_read / self.cache_observed_input

    def format_cache_summary(self) -> str:
        """Compact human-readable cache line, e.g. ``cache_read=400 (hit=40.0%)``."""
        if not self.usage_known or not self.read_known:
            return "cache_read=unknown"
        rate = self.cache_hit_rate
        if rate is None:
            return f"cache_read={self.cache_read_tokens} (hit=unknown)"
        return f"cache_read={self.cache_read_tokens} (hit={rate:.1%})"


_COUNT_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
)


def _validate_token_counts(record: RawUsageRecord) -> None:
    """Reject booleans, floats, strings, and negatives before any missing check."""
    for name in _COUNT_FIELDS:
        value = getattr(record, name)
        if value is None:
            continue
        if type(value) is not int:
            raise ValueError(f"{name}_not_integer")
        if value < 0:
            raise ValueError(f"{name}_negative")


def make_attempt_id(
    run_id: str,
    actor_id: str,
    request_id: str,
    attempt_no: int,
) -> str:
    """Build the compact UTF-8 JSON attempt key ``[run,actor,request,no]``.

    Every physical request attempt gets one key.  Callers must not mutate a
    key component to hide a retry: a real retry increments ``attempt_no`` and
    therefore receives a new key and a new billable row.
    """
    return json.dumps(
        [run_id, actor_id, request_id, attempt_no],
        separators=(",", ":"),
        ensure_ascii=False,
    )


def _parse_attempt_id(attempt_id: str) -> tuple[str, str, str, int]:
    """Validate the attempt key shape used by :meth:`TrajectoryLedger.record_usage`."""
    if not isinstance(attempt_id, str) or attempt_id == "":
        raise ValueError("attempt_id_empty")
    try:
        parts = json.loads(attempt_id)
    except (TypeError, ValueError) as exc:
        raise ValueError("attempt_id_not_json") from exc
    if not isinstance(parts, list) or len(parts) != 4:
        raise ValueError("attempt_id_not_json")
    run_id, actor_id, request_id, attempt_no = parts
    if not (
        isinstance(run_id, str)
        and run_id
        and isinstance(actor_id, str)
        and actor_id
        and isinstance(request_id, str)
        and request_id
    ):
        raise ValueError("attempt_id_component")
    if type(attempt_no) is not int or attempt_no < 1:
        raise ValueError("attempt_no_invalid")
    return run_id, actor_id, request_id, attempt_no


def _is_complete_record(record: RawUsageRecord) -> bool:
    """All four source columns were value-carrying in this snapshot."""
    return (
        record.input_tokens is not None
        and record.output_tokens is not None
        and record.cache_read_tokens is not None
        and record.cache_write_tokens is not None
    )


def _attempt_merge_key(record: RawUsageRecord) -> str | tuple[str, str]:
    """Canonical keys merge by physical attempt; legacy keys add the role.

    New callers must use :func:`make_attempt_id`, whose ``[run, actor,
    request, attempt_no]`` array identifies the physical attempt on its own,
    so reusing it under another role/model/value is a conflict.  Pre-existing
    hand-built entries may carry an opaque placeholder id (for example
    ``"attempt-1"``); those keep the historical ``(role, attempt_id)`` key so
    role-separated helper usages still account independently.
    """
    try:
        _parse_attempt_id(record.attempt_id)
    except ValueError:
        return (UsageRole(record.role).value, record.attempt_id)
    return record.attempt_id


def _unique_attempts(
    records: Iterable[RawUsageRecord],
) -> list[RawUsageRecord]:
    """Fold byte-identical attempts by physical key and reject conflicts.

    A canonical attempt id is the physical attempt identity; a reused id with
    a different role, model, or value is a conflict, not a new attempt.
    Duplicate provider projections of the very same attempt therefore count
    once, while a genuine retry (a new attempt id) still counts separately.
    """
    unique: dict[str | tuple[str, str], RawUsageRecord] = {}
    order: list[str | tuple[str, str]] = []
    for record in records:
        key = _attempt_merge_key(record)
        existing = unique.get(key)
        if existing is None:
            unique[key] = record
            order.append(key)
            continue
        if existing == record:
            continue
        if isinstance(key, str):
            if UsageRole(existing.role) is not UsageRole(record.role):
                raise ValueError("attempt_role_conflict")
            if existing.model_id != record.model_id:
                raise ValueError("attempt_model_conflict")
        raise ValueError("attempt_conflict")
    return [unique[key] for key in order]


def normalize_usage(record: RawUsageRecord) -> NormalizedUsage:
    """Convert a raw provider record into mutually exclusive token columns.

    Every provided token count must be a non-negative strict integer.  A
    cache value may be folded to a structural zero only when the provider
    contract marks that cache direction as not applicable; a conflicting
    non-zero value raises ``ValueError``.  For inclusive (3-column) input, a
    known cache-read plus cache-write sum above ``input_tokens`` raises
    ``ValueError("cache_exceeds_input")``.

    Unknown usage keeps all four additive pricing columns at zero and is
    marked ``usage_known=False``; the raw values remain in ``raw_usages`` for
    audit.  Explicit input and output tokens are never used to guess a cache
    breakdown, so a record missing an applicable cache column is unknown.
    """
    _validate_token_counts(record)

    if not record.read_applicable and record.cache_read_tokens not in (None, 0):
        raise ValueError("cache_read_not_applicable")
    if not record.write_applicable and record.cache_write_tokens not in (None, 0):
        raise ValueError("cache_write_not_applicable")

    cache_read = record.cache_read_tokens
    if cache_read is None and not record.read_applicable:
        cache_read = 0
    cache_write = record.cache_write_tokens
    if cache_write is None and not record.write_applicable:
        cache_write = 0

    known_cache_sum = sum(
        value for value in (cache_read, cache_write) if value is not None
    )
    if (
        record.input_includes_cache
        and record.input_tokens is not None
        and known_cache_sum > record.input_tokens
    ):
        raise ValueError("cache_exceeds_input")

    complete = (
        record.input_tokens is not None
        and record.output_tokens is not None
        and cache_read is not None
        and cache_write is not None
    )
    if not complete:
        return NormalizedUsage(
            non_cached_input_tokens=0,
            output_tokens=0,
            cache_read_tokens=0,
            cache_write_tokens=0,
            usage_known=False,
            has_cache_write=False,
            read_known=False,
            write_known=False,
            cache_observed_input=0,
            cache_observed_read=0,
            cache_observed_count=0,
            attempt_count=1,
        )

    if record.input_includes_cache:
        non_cached_input = record.input_tokens - cache_read - cache_write
    else:
        non_cached_input = record.input_tokens

    total_input = non_cached_input + cache_read + cache_write
    read_observed = record.read_applicable

    return NormalizedUsage(
        non_cached_input_tokens=non_cached_input,
        output_tokens=record.output_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        usage_known=True,
        has_cache_write=cache_write > 0,
        read_known=record.read_applicable,
        write_known=record.write_applicable,
        cache_observed_input=total_input if read_observed else 0,
        cache_observed_read=cache_read if read_observed else 0,
        cache_observed_count=1 if read_observed else 0,
        attempt_count=1,
    )


def sum_normalized_usages(usages: Iterable[NormalizedUsage]) -> NormalizedUsage:
    """Sum exclusive columns and cache-observability counters across usages.

    Counts of known usages are preserved numerically; the result is marked
    ``usage_known=False`` if any input usage is unknown, and ``read_known`` /
    ``write_known`` are ``True`` only when every entry was observed.  A
    hand-built :class:`NormalizedUsage` without ``attempt_count`` is treated
    as one physical attempt judged by its legacy four columns and known
    flags.  Use :func:`summarize_usage_records` when the known/unknown
    attempt counts are also needed.
    """
    items = list(usages)
    observed_input = 0
    observed_read = 0
    observed_count = 0
    attempt_count = 0
    for usage in items:
        if usage.attempt_count == 0:
            attempt_count += 1
            if usage.usage_known and usage.read_known:
                observed_input += usage.total_input_tokens
                observed_read += usage.cache_read_tokens
                observed_count += 1
        else:
            attempt_count += usage.attempt_count
            observed_input += usage.cache_observed_input
            observed_read += usage.cache_observed_read
            observed_count += usage.cache_observed_count
    return NormalizedUsage(
        non_cached_input_tokens=sum(u.non_cached_input_tokens for u in items),
        output_tokens=sum(u.output_tokens for u in items),
        cache_read_tokens=sum(u.cache_read_tokens for u in items),
        cache_write_tokens=sum(u.cache_write_tokens for u in items),
        usage_known=all(u.usage_known for u in items),
        has_cache_write=any(u.has_cache_write for u in items),
        read_known=all(u.read_known for u in items),
        write_known=all(u.write_known for u in items),
        cache_observed_input=observed_input,
        cache_observed_read=observed_read,
        cache_observed_count=observed_count,
        attempt_count=attempt_count,
    )


@dataclass(frozen=True)
class UsageSummary:
    """Aggregated usage plus the known/unknown attempt counts behind it."""

    usage: NormalizedUsage
    known_count: int
    unknown_count: int


def summarize_usage_records(records: Iterable[RawUsageRecord]) -> UsageSummary:
    """Fold duplicate attempts, then normalize and sum, tracking unknowns.

    Exactly identical duplicate projections of one physical attempt count
    once; a real retry has a different attempt id and counts again.
    """
    unique_records = _unique_attempts(records)
    usages = [normalize_usage(record) for record in unique_records]
    known_count = sum(1 for usage in usages if usage.usage_known)
    return UsageSummary(
        usage=sum_normalized_usages(usages),
        known_count=known_count,
        unknown_count=len(usages) - known_count,
    )


@dataclass(frozen=True)
class ModelPrice:
    """USD price per 1M tokens for one model and price version."""

    model_id: str
    input_per_1m: float
    output_per_1m: float
    cache_read_per_1m: float
    cache_write_per_1m: float = 0.0
    price_version: str = "v1"


_PRICE_FIELDS = (
    "input_per_1m",
    "output_per_1m",
    "cache_read_per_1m",
    "cache_write_per_1m",
)


def _price_is_usable(price: ModelPrice) -> bool:
    """A strict experiment price must be finite and non-negative per rate."""
    for name in _PRICE_FIELDS:
        value = getattr(price, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if not math.isfinite(value) or value < 0:
            return False
    return True


class PricingTable:
    """Mutable catalog of :class:`ModelPrice` entries.

    Lookup order is exact ``(model_id, price_version)``, then the model's
    ``v1`` price, then the most recently registered price for that model.
    """

    def __init__(self, prices: Iterable[ModelPrice] = ()) -> None:
        self._by_key: dict[tuple[str, str], ModelPrice] = {}
        self._by_model: dict[str, ModelPrice] = {}
        for price in prices:
            self.add(price)

    def add(self, price: ModelPrice) -> None:
        """Register a price; a later registration replaces an earlier one."""
        self._by_key[(price.model_id, price.price_version)] = price
        self._by_model[price.model_id] = price

    def get(self, model_id: str, price_version: str = "v1") -> ModelPrice | None:
        """Resolve a price with the documented fallback order."""
        exact = self._by_key.get((model_id, price_version))
        if exact is not None:
            return exact
        v1 = self._by_key.get((model_id, "v1"))
        if v1 is not None:
            return v1
        return self._by_model.get(model_id)

    def cost_usd(
        self,
        usage: NormalizedUsage,
        model_id: str,
        price_version: str = "v1",
        *,
        strict: bool = False,
    ) -> float | None:
        """Estimated USD cost, or ``None`` when it cannot be priced.

        ``strict=False`` keeps the interactive lookup order (exact version,
        then v1, then the latest registered price).  ``strict=True`` is for
        the experiment ledger: only an exact ``(model_id, price_version)``
        key counts, and a missing, non-finite, or negative price yields
        ``None`` instead of an approximated bill.
        """
        if not usage.usage_known:
            return None
        if strict:
            price = self._by_key.get((model_id, price_version))
            if price is None or not _price_is_usable(price):
                return None
        else:
            price = self.get(model_id, price_version)
            if price is None:
                return None
        return (
            usage.non_cached_input_tokens * price.input_per_1m
            + usage.output_tokens * price.output_per_1m
            + usage.cache_read_tokens * price.cache_read_per_1m
            + usage.cache_write_tokens * price.cache_write_per_1m
        ) / 1_000_000.0

    def __len__(self) -> int:
        return len(self._by_key)


@dataclass(frozen=True)
class StepTimingRecord:
    """Wall-clock latency for one pipeline step."""

    step_id: str
    stage: Literal["pre", "post", "reply", "turn_end", "finalize"]
    latency_ms: float
    hit_detected: bool


@dataclass(frozen=True)
class LatencyStats:
    """Descriptive latency statistics; ``None`` when there are no samples."""

    count: int
    mean_ms: float | None
    p50_ms: float | None
    p95_ms: float | None


def _percentile(sorted_values: Sequence[float], quantile: float) -> float:
    """Linear-interpolation percentile over an already sorted sequence."""
    count = len(sorted_values)
    if count == 1:
        return float(sorted_values[0])
    position = (count - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    fraction = position - lower
    return float(
        sorted_values[lower]
        + (sorted_values[upper] - sorted_values[lower]) * fraction
    )


def _latency_stats(values: Sequence[float]) -> LatencyStats:
    if not values:
        return LatencyStats(count=0, mean_ms=None, p50_ms=None, p95_ms=None)
    ordered = sorted(values)
    return LatencyStats(
        count=len(ordered),
        mean_ms=statistics.fmean(ordered),
        p50_ms=_percentile(ordered, 0.5),
        p95_ms=_percentile(ordered, 0.95),
    )


def summarize_latencies(
    records: Sequence[StepTimingRecord],
) -> dict[str, LatencyStats]:
    """Latency stats for ``"all"`` steps (misses included) and each stage."""
    grouped: dict[str, list[float]] = {"all": []}
    for record in records:
        grouped["all"].append(record.latency_ms)
        grouped.setdefault(record.stage, []).append(record.latency_ms)
    return {group: _latency_stats(values) for group, values in grouped.items()}


@dataclass(frozen=True)
class BehaviorEventRecord:
    """One observable agent behavior (tool call or assistant reply)."""

    subtype: str
    unit_kind: Literal["tool_call", "assistant_reply"]
    stage: str
    delivered: bool
    enforced: bool
    delivery_id: str | None = None
    scope_key: tuple[Any, ...] | None = None
    revision: int = 0


@dataclass(frozen=True)
class TrajectorySummary:
    """Trajectory-level accounting result."""

    task_id: str = ""
    harness: str = ""
    model_id: str = ""
    repeat_idx: int = 0
    completed: bool = True
    passed: bool | None = None
    main_usage: NormalizedUsage = field(default_factory=NormalizedUsage)
    host_usage_by_role: dict[UsageRole, NormalizedUsage] = field(
        default_factory=dict
    )
    overhead_usage_by_role: dict[UsageRole, NormalizedUsage] = field(
        default_factory=dict
    )
    total_overhead_usage: NormalizedUsage = field(
        default_factory=NormalizedUsage
    )
    unknown_usage_attempts: int = 0
    main_cost_usd: float | None = None
    overhead_cost_usd: float | None = None
    net_total_cost_usd: float | None = None
    latencies: dict[str, LatencyStats] = field(default_factory=dict)
    tool_call_event_count: int = 0
    assistant_reply_event_count: int = 0
    subtype_counts: dict[str, int] = field(default_factory=dict)
    has_any_hit: bool = False
    peak_rss_mb: float | None = None
    main_attempt_count: int = 0
    has_primary_attempt: bool = False
    main_issue_count: int = 0
    usage_issues_count: int = 0


def _cost_for_records(
    records: Sequence[RawUsageRecord],
    pricing: PricingTable | None,
) -> float | None:
    """Per-attempt cost using each attempt's own model and price version.

    Experiment accounting is strict: every attempt must have an exact
    ``(model, price_version)`` price.  Returns ``None`` when pricing is absent
    or any attempt is unknown/unpriced.  Zero records cost ``0.0`` when a
    pricing table is supplied.
    """
    if pricing is None:
        return None
    total = 0.0
    for record in records:
        cost = pricing.cost_usd(
            normalize_usage(record),
            record.model_id,
            record.price_version,
            strict=True,
        )
        if cost is None:
            return None
        total += cost
    return total


def _ttl_tiers_for_group(
    records: Sequence[RawUsageRecord],
    attempt_details: dict[str, dict[str, object]],
) -> set[float]:
    """Distinct cache-TTL tiers that the side ledger observed for a group."""
    tiers: set[float] = set()
    for record in records:
        details = attempt_details.get(record.attempt_id)
        if not details:
            continue
        ttl = details.get("ttl_seconds")
        if isinstance(ttl, (int, float)) and not isinstance(ttl, bool):
            tiers.add(float(ttl))
    return tiers


def _group_cost(
    records: Sequence[RawUsageRecord],
    pricing: PricingTable | None,
    attempt_details: dict[str, dict[str, object]],
) -> float | None:
    """Strict group cost; mixed TTL tiers cannot be collapsed to one rate."""
    if pricing is None:
        return None
    if len(_ttl_tiers_for_group(records, attempt_details)) > 1:
        return None
    return _cost_for_records(records, pricing)


@dataclass
class TrajectoryLedger:
    """Mutable collection point for one trajectory's raw observations.

    ``attempt_details`` keeps non-sensitive evidence per physical attempt
    (source, presence bits, parent/child relation, TTL, reasoning tokens and
    real latency).  Raw conversation content is never stored.  ``usage_issues``
    holds ``(request_key, reason)`` pairs for isolated inputs; an unresolved
    issue keeps the books visibly incomplete instead of fabricating a
    billable attempt.
    """

    task_id: str
    harness: str
    model_id: str
    repeat_idx: int = 0
    completed: bool = True
    passed: bool | None = None
    raw_usages: list[RawUsageRecord] = field(default_factory=list)
    step_timings: list[StepTimingRecord] = field(default_factory=list)
    behavior_events: list[BehaviorEventRecord] = field(default_factory=list)
    peak_rss_mb: float | None = None
    _usage_revisions: dict[str, int] = field(
        default_factory=dict, repr=False, compare=False
    )
    _behavior_event_index: dict[tuple[tuple[Any, ...], str], BehaviorEventRecord] = field(
        default_factory=dict, repr=False, compare=False
    )
    _behavior_revisions: dict[tuple[tuple[Any, ...], str], int] = field(
        default_factory=dict, repr=False, compare=False
    )
    _behavior_lock: threading.RLock = field(
        default_factory=threading.RLock, repr=False, compare=False
    )
    attempt_details: dict[str, dict[str, object]] = field(default_factory=dict)
    usage_issues: list[tuple[str, str]] = field(default_factory=list)

    def __deepcopy__(self, memo: dict[int, Any]) -> "TrajectoryLedger":
        copied = TrajectoryLedger(
            task_id=copy.deepcopy(self.task_id, memo),
            harness=copy.deepcopy(self.harness, memo),
            model_id=copy.deepcopy(self.model_id, memo),
            repeat_idx=copy.deepcopy(self.repeat_idx, memo),
            completed=copy.deepcopy(self.completed, memo),
            passed=copy.deepcopy(self.passed, memo),
            raw_usages=copy.deepcopy(self.raw_usages, memo),
            step_timings=copy.deepcopy(self.step_timings, memo),
            behavior_events=copy.deepcopy(self.behavior_events, memo),
            peak_rss_mb=copy.deepcopy(self.peak_rss_mb, memo),
            _usage_revisions=copy.deepcopy(self._usage_revisions, memo),
            _behavior_event_index=copy.deepcopy(self._behavior_event_index, memo),
            _behavior_revisions=copy.deepcopy(self._behavior_revisions, memo),
            attempt_details=copy.deepcopy(self.attempt_details, memo),
            usage_issues=copy.deepcopy(self.usage_issues, memo),
        )
        return copied

    def _rebuild_behavior_events_locked(self) -> None:
        unkeyed = [
            event
            for event in self.behavior_events
            if event.delivery_id is None or event.scope_key is None
        ]
        self.behavior_events[:] = unkeyed + list(
            self._behavior_event_index.values()
        )

    def upsert_behavior_event(
        self,
        scope_key: tuple[Any, ...],
        delivery_id: str,
        record: BehaviorEventRecord,
        *,
        revision: int = 0,
    ) -> bool:
        """Incrementally upsert one actor's delivery event under monotonic revision."""

        canonical_scope = tuple(scope_key)
        key = (canonical_scope, delivery_id)
        with self._behavior_lock:
            current_rev = self._behavior_revisions.get(key, -1)
            if revision < current_rev:
                return False
            self._behavior_revisions[key] = revision
            stored = replace(
                record,
                delivery_id=delivery_id,
                scope_key=canonical_scope,
                revision=revision,
            )
            self._behavior_event_index[key] = stored
            self._rebuild_behavior_events_locked()
            return True

    def remove_behavior_event(
        self,
        scope_key: tuple[Any, ...],
        delivery_id: str,
        *,
        revision: int | None = None,
    ) -> bool:
        """Remove one actor's delivery event without disturbing other scopes."""

        canonical_scope = tuple(scope_key)
        key = (canonical_scope, delivery_id)
        with self._behavior_lock:
            current_rev = self._behavior_revisions.get(key, -1)
            next_rev = (
                max(current_rev + 1, 0) if revision is None else int(revision)
            )
            if next_rev < current_rev:
                return False
            self._behavior_revisions[key] = next_rev
            removed = self._behavior_event_index.pop(key, None) is not None
            if removed:
                self._rebuild_behavior_events_locked()
            return removed

    def _record_for_attempt(self, attempt_id: str) -> RawUsageRecord | None:
        for record in self.raw_usages:
            if record.attempt_id == attempt_id:
                return record
        return None

    def _index_existing_usages(self) -> None:
        """Treat pre-existing ``raw_usages`` entries as revision 0.

        This also folds byte-identical duplicates and rejects conflicting
        appends, so direct construction or ``append`` cannot bypass attempt
        merging.  It runs on every ``record_usage`` call, not only the first
        one, because ``raw_usages`` remains a public list.
        """
        unique = _unique_attempts(self.raw_usages)
        if len(unique) != len(self.raw_usages):
            self.raw_usages[:] = unique
        for record in unique:
            self._usage_revisions.setdefault(record.attempt_id, 0)

    def record_usage(
        self,
        record: RawUsageRecord,
        *,
        revision: int,
    ) -> Literal["inserted", "updated", "duplicate", "stale"]:
        """Merge one physical attempt observation into the ledger.

        * a new attempt key is inserted;
        * a lower revision is stale and leaves the value untouched;
        * the same revision with an identical value is a duplicate;
        * the same revision with a different value, or the same physical key
          with another role/model, raises ``ValueError``;
        * a higher revision replaces the value in place, but a complete final
          value is never overwritten by a valueless snapshot.
        """
        if type(revision) is not int or revision < 0:
            raise ValueError("attempt_revision_invalid")
        _parse_attempt_id(record.attempt_id)
        self._index_existing_usages()

        existing = self._record_for_attempt(record.attempt_id)
        if existing is None:
            self.raw_usages.append(record)
            self._usage_revisions[record.attempt_id] = revision
            return "inserted"

        if UsageRole(existing.role) is not UsageRole(record.role):
            raise ValueError("attempt_role_conflict")
        if existing.model_id != record.model_id:
            raise ValueError("attempt_model_conflict")

        current_revision = self._usage_revisions.get(record.attempt_id, 0)
        if revision < current_revision:
            return "stale"
        if revision == current_revision:
            if existing == record:
                return "duplicate"
            raise ValueError("attempt_revision_conflict")
        if _is_complete_record(existing) and not _is_complete_record(record):
            raise ValueError("attempt_downgrade")

        index = self.raw_usages.index(existing)
        self.raw_usages[index] = record
        self._usage_revisions[record.attempt_id] = revision
        return "updated"

    def _roles_by_request(
        self, records: Sequence[RawUsageRecord]
    ) -> dict[str, set[UsageRole]]:
        """Map request ids to the roles that produced or claimed an attempt.

        The mapping lets :meth:`summarize` attribute isolated ``usage_issues``
        to the main ledger.  Attempts whose key cannot be parsed are left out,
        so a conflict without a knowable role is treated as unallocatable.
        """
        grouped: dict[str, set[UsageRole]] = {}

        def add(attempt_id: str, role: object) -> None:
            try:
                _, _, request_id, _ = _parse_attempt_id(attempt_id)
                parsed = role if isinstance(role, UsageRole) else UsageRole(role)
            except (ValueError, TypeError):
                return
            grouped.setdefault(request_id, set()).add(parsed)

        for record in records:
            add(record.attempt_id, record.role)
        for attempt_id, details in self.attempt_details.items():
            role = details.get("role")
            if role is not None:
                add(attempt_id, role)
        return grouped

    def summarize(self, pricing: PricingTable | None = None) -> TrajectorySummary:
        """Aggregate raw records into a :class:`TrajectorySummary`.

        Records are first folded by physical attempt key, then grouped by
        role.  Costs are computed per attempt with strict experiment pricing
        (each attempt must carry an exact model/price-version key) and become
        ``None`` if any relevant attempt is unknown, unpriced, or belongs to a
        group mixing cache-TTL tiers whose exact price cannot be locked.

        Without a main attempt the main usage stays unknown and both the main
        and net totals are ``None``: an empty main ledger must never look like
        a zero-cost trajectory.
        """
        records = _unique_attempts(self.raw_usages)
        primary_records = [
            record
            for record in records
            if UsageRole(record.role) is UsageRole.MAIN_AGENT
        ]
        main_records = [
            record
            for record in records
            if UsageRole(record.role).is_host_task_role
        ]
        overhead_records = [
            record
            for record in records
            if UsageRole(record.role).is_tool_overhead
        ]

        host_usage_by_role: dict[UsageRole, NormalizedUsage] = {}
        overhead_usage_by_role: dict[UsageRole, NormalizedUsage] = {}
        for role in UsageRole:
            bucket = (
                host_usage_by_role
                if role.is_host_task_role
                else overhead_usage_by_role
            )
            source = (
                main_records if role.is_host_task_role else overhead_records
            )
            role_records = [
                record for record in source if UsageRole(record.role) is role
            ]
            if role_records:
                bucket[role] = summarize_usage_records(role_records).usage

        main_summary = summarize_usage_records(main_records)
        overhead_summary = summarize_usage_records(overhead_records)
        has_primary_attempt = bool(primary_records)

        overhead_cost = _group_cost(
            overhead_records, pricing, self.attempt_details
        )
        if main_summary.usage.attempt_count == 0:
            main_usage = NormalizedUsage(
                usage_known=False, read_known=False, write_known=False
            )
            main_cost: float | None = None
            net_cost: float | None = None
        elif not has_primary_attempt:
            main_usage = main_summary.usage
            main_cost = None
            net_cost = None
        else:
            main_usage = main_summary.usage
            main_cost = _group_cost(
                main_records, pricing, self.attempt_details
            )
            if main_cost is None or overhead_cost is None:
                net_cost = None
            else:
                net_cost = main_cost + overhead_cost

        roles_by_request = self._roles_by_request(records)
        main_issue_count = 0
        for request_key, _reason in self.usage_issues:
            roles = roles_by_request.get(request_key)
            if not roles or any(role.is_host_task_role for role in roles):
                main_issue_count += 1

        with self._behavior_lock:
            behavior_snapshot = list(self.behavior_events)
        subtype_counts: dict[str, int] = {}
        tool_call_events = 0
        assistant_reply_events = 0
        for event in behavior_snapshot:
            subtype_counts[event.subtype] = (
                subtype_counts.get(event.subtype, 0) + 1
            )
            if event.unit_kind == "tool_call":
                tool_call_events += 1
            elif event.unit_kind == "assistant_reply":
                assistant_reply_events += 1

        has_any_hit = (
            bool(behavior_snapshot)
            or any(record.hit_detected for record in records)
            or any(record.hit_detected for record in self.step_timings)
        )

        return TrajectorySummary(
            task_id=self.task_id,
            harness=self.harness,
            model_id=self.model_id,
            repeat_idx=self.repeat_idx,
            completed=self.completed,
            passed=self.passed,
            main_usage=main_usage,
            host_usage_by_role=host_usage_by_role,
            overhead_usage_by_role=overhead_usage_by_role,
            total_overhead_usage=overhead_summary.usage,
            unknown_usage_attempts=overhead_summary.unknown_count
            + main_summary.unknown_count,
            main_cost_usd=main_cost,
            overhead_cost_usd=overhead_cost,
            net_total_cost_usd=net_cost,
            latencies=summarize_latencies(self.step_timings),
            tool_call_event_count=tool_call_events,
            assistant_reply_event_count=assistant_reply_events,
            subtype_counts=subtype_counts,
            has_any_hit=has_any_hit,
            peak_rss_mb=self.peak_rss_mb,
            main_attempt_count=len(primary_records),
            has_primary_attempt=has_primary_attempt,
            main_issue_count=main_issue_count,
            usage_issues_count=len(self.usage_issues),
        )


@dataclass(frozen=True)
class CorpusIncidence:
    """Corpus-level hit incidence; zero-hit trajectories stay in the denominator."""

    total_trajectories: int
    hit_trajectories: int
    trajectory_incidence_rate: float
    subtype_trajectory_incidence: dict[str, float]
    subtype_event_counts: dict[str, int]


def compute_corpus_incidence(
    summaries: Sequence[TrajectorySummary],
) -> CorpusIncidence:
    """Compute trajectory incidence and per-subtype event statistics.

    The denominator is always the full trajectory count, including
    trajectories with no hits and no behavior events.
    """
    items = list(summaries)
    total = len(items)
    hit_trajectories = sum(1 for summary in items if summary.has_any_hit)

    subtype_event_counts: dict[str, int] = {}
    subtype_trajectory_counts: dict[str, int] = {}
    for summary in items:
        for subtype, count in summary.subtype_counts.items():
            subtype_event_counts[subtype] = (
                subtype_event_counts.get(subtype, 0) + count
            )
            if count > 0:
                subtype_trajectory_counts[subtype] = (
                    subtype_trajectory_counts.get(subtype, 0) + 1
                )

    subtype_incidence = {
        subtype: (
            subtype_trajectory_counts[subtype] / total if total else 0.0
        )
        for subtype in subtype_event_counts
    }

    return CorpusIncidence(
        total_trajectories=total,
        hit_trajectories=hit_trajectories,
        trajectory_incidence_rate=(
            hit_trajectories / total if total else 0.0
        ),
        subtype_trajectory_incidence=subtype_incidence,
        subtype_event_counts=subtype_event_counts,
    )


class PairOutcome(str, Enum):
    """Outcome of one baseline/treatment pair."""

    BOTH_PASS = "both_pass"
    BOTH_FAIL = "both_fail"
    PASS_TO_FAIL = "pass_to_fail"
    FAIL_TO_PASS = "fail_to_pass"
    MISSING_PAIR = "missing_pair"
    INCOMPLETE = "incomplete"
    QUALITY_UNSCORED = "quality_unscored"


_SAVINGS_KEYS = ("gross_token", "net_token", "gross_usd", "net_usd")


@dataclass(frozen=True)
class PairedSavingsReport:
    """Paired savings under both gross (main-only) and net (main+overhead) views.

    A metric is only reported when every allocated pair could be measured.  A
    metric known for some but not all pairs is ``None`` in the aggregate, with
    the known denominator and partial sum preserved in ``known_pair_counts``
    and ``known_subset_savings``.  A complete metric whose sum is zero keeps
    the zero instead of becoming unknown.
    """

    outcome_counts: dict[PairOutcome, int]
    valid_pair_count: int
    missing_pair_count: int
    incomplete_pair_count: int
    gross_token_savings: int | None
    net_token_savings: int | None
    gross_cost_usd_savings: float | None
    net_cost_usd_savings: float | None
    known_pair_counts: dict[str, int] = field(default_factory=dict)
    known_subset_savings: dict[str, int | float | None] = field(
        default_factory=dict
    )
    objective_quality_pair_count: int = 0
    allocated_pair_count: int = 0
    quality_unscored_pair_count: int = 0


PairKey = tuple[str, str, str, int]


def _pair_key(summary: TrajectorySummary) -> PairKey:
    return (
        summary.task_id,
        summary.harness,
        summary.model_id,
        summary.repeat_idx,
    )


def _unique_pairs(
    runs: Sequence[TrajectorySummary],
    *,
    arm: str,
) -> dict[PairKey, TrajectorySummary]:
    """Index one arm by pair key, rejecting any repeated four-tuple.

    Each arm is indexed independently.  A duplicate is a data error: silently
    keeping the first or last row would make the savings depend on input
    order, so the message names the arm, the key, and the offending row.
    """
    indexed: dict[PairKey, TrajectorySummary] = {}
    for row, summary in enumerate(runs):
        key = _pair_key(summary)
        if key in indexed:
            raise ValueError(
                f"duplicate {arm} pair {key!r} at row {row}"
            )
        indexed[key] = summary
    return indexed


def _has_main_attempt(summary: TrajectorySummary) -> bool:
    return summary.has_primary_attempt and summary.main_attempt_count > 0


def _gross_token_known(
    baseline: TrajectorySummary, treatment: TrajectorySummary
) -> bool:
    return (
        _has_main_attempt(baseline)
        and _has_main_attempt(treatment)
        and baseline.main_issue_count == 0
        and treatment.main_issue_count == 0
        and baseline.main_usage.usage_known
        and treatment.main_usage.usage_known
    )


def _net_token_known(
    baseline: TrajectorySummary, treatment: TrajectorySummary
) -> bool:
    return (
        _has_main_attempt(baseline)
        and _has_main_attempt(treatment)
        and baseline.usage_issues_count == 0
        and treatment.usage_issues_count == 0
        and baseline.main_usage.usage_known
        and treatment.main_usage.usage_known
        and baseline.total_overhead_usage.usage_known
        and treatment.total_overhead_usage.usage_known
    )


def _gross_usd_known(
    baseline: TrajectorySummary, treatment: TrajectorySummary
) -> bool:
    return (
        _has_main_attempt(baseline)
        and _has_main_attempt(treatment)
        and baseline.main_issue_count == 0
        and treatment.main_issue_count == 0
        and baseline.main_cost_usd is not None
        and treatment.main_cost_usd is not None
    )


def _net_usd_known(
    baseline: TrajectorySummary, treatment: TrajectorySummary
) -> bool:
    return (
        _has_main_attempt(baseline)
        and _has_main_attempt(treatment)
        and baseline.usage_issues_count == 0
        and treatment.usage_issues_count == 0
        and baseline.net_total_cost_usd is not None
        and treatment.net_total_cost_usd is not None
    )


_NumberT = TypeVar("_NumberT", int, float)


def _finalize_savings(
    total: _NumberT,
    known_count: int,
    valid_pair_count: int,
) -> tuple[_NumberT | None, _NumberT | None]:
    """Return ``(aggregate, known_subset)`` for one savings metric."""
    subset: _NumberT | None = None if known_count == 0 else total
    if valid_pair_count == 0 or known_count < valid_pair_count:
        return None, subset
    return total, subset


def _validate_allocations(
    allocations: Sequence[PairKey],
    baseline_by_key: Mapping[PairKey, TrajectorySummary],
    treatment_by_key: Mapping[PairKey, TrajectorySummary],
) -> list[PairKey]:
    ordered: list[PairKey] = []
    seen: set[PairKey] = set()
    for index, raw_key in enumerate(allocations):
        if (
            not isinstance(raw_key, tuple)
            or len(raw_key) != 4
            or not all(
                isinstance(part, str) and bool(part) for part in raw_key[:3]
            )
            or not isinstance(raw_key[3], int)
            or isinstance(raw_key[3], bool)
            or raw_key[3] < 0
        ):
            raise ValueError(
                f"invalid allocation pair key {raw_key!r} at index {index}"
            )
        if raw_key in seen:
            raise ValueError(
                f"duplicate allocation pair {raw_key!r} at index {index}"
            )
        seen.add(raw_key)
        ordered.append(raw_key)
    for key in baseline_by_key:
        if key not in seen:
            raise ValueError(f"unallocated baseline pair {key!r}")
    for key in treatment_by_key:
        if key not in seen:
            raise ValueError(f"unallocated treatment pair {key!r}")
    return ordered


def compare_paired_runs(
    baseline_runs: Sequence[TrajectorySummary],
    treatment_runs: Sequence[TrajectorySummary],
    *,
    allocations: Sequence[PairKey] | None = None,
) -> PairedSavingsReport:
    """Pair runs by ``(task_id, harness, model_id, repeat_idx)`` and compare.

    Quality classification separates missing pairs, infra faults
    (``completed=False`` -> ``INCOMPLETE``), unscored completed tasks
    (``passed is None`` -> ``QUALITY_UNSCORED``), and the 4 objective
    pass/fail cells (``valid_pair_count``).  Resource accounting never skips
    matched incomplete/unscored pairs and evaluates aggregates across all
    ``allocated_pair_count`` pairs (or all matched pairs when ``allocations``
    is ``None``).
    """
    baseline_by_key = _unique_pairs(baseline_runs, arm="baseline")
    treatment_by_key = _unique_pairs(treatment_runs, arm="treatment")

    outcome_counts: dict[PairOutcome, int] = {
        outcome: 0 for outcome in PairOutcome
    }
    token_totals: dict[str, int] = {"gross_token": 0, "net_token": 0}
    usd_totals: dict[str, float] = {"gross_usd": 0.0, "net_usd": 0.0}
    known_counts: dict[str, int] = {key: 0 for key in _SAVINGS_KEYS}
    valid_pair_count = 0

    if allocations is not None:
        ordered_keys = _validate_allocations(
            allocations, baseline_by_key, treatment_by_key
        )
        allocated_pair_count = len(ordered_keys)
    else:
        ordered_keys = list(baseline_by_key)
        ordered_keys.extend(
            key for key in treatment_by_key if key not in baseline_by_key
        )
        allocated_pair_count = 0

    for key in ordered_keys:
        baseline = baseline_by_key.get(key)
        treatment = treatment_by_key.get(key)
        if baseline is None or treatment is None:
            outcome_counts[PairOutcome.MISSING_PAIR] += 1
            continue

        if allocations is None:
            allocated_pair_count += 1

        if not baseline.completed or not treatment.completed:
            outcome_counts[PairOutcome.INCOMPLETE] += 1
        elif baseline.passed is None or treatment.passed is None:
            outcome_counts[PairOutcome.QUALITY_UNSCORED] += 1
        else:
            valid_pair_count += 1
            if baseline.passed and treatment.passed:
                outcome_counts[PairOutcome.BOTH_PASS] += 1
            elif not baseline.passed and not treatment.passed:
                outcome_counts[PairOutcome.BOTH_FAIL] += 1
            elif baseline.passed and not treatment.passed:
                outcome_counts[PairOutcome.PASS_TO_FAIL] += 1
            else:
                outcome_counts[PairOutcome.FAIL_TO_PASS] += 1

        if _gross_token_known(baseline, treatment):
            token_totals["gross_token"] += (
                baseline.main_usage.total_tokens
                - treatment.main_usage.total_tokens
            )
            known_counts["gross_token"] += 1

        if _net_token_known(baseline, treatment):
            token_totals["net_token"] += (
                baseline.main_usage.total_tokens
                + baseline.total_overhead_usage.total_tokens
                - treatment.main_usage.total_tokens
                - treatment.total_overhead_usage.total_tokens
            )
            known_counts["net_token"] += 1

        if _gross_usd_known(baseline, treatment):
            assert (
                baseline.main_cost_usd is not None
                and treatment.main_cost_usd is not None
            )
            usd_totals["gross_usd"] += (
                baseline.main_cost_usd - treatment.main_cost_usd
            )
            known_counts["gross_usd"] += 1

        if _net_usd_known(baseline, treatment):
            assert (
                baseline.net_total_cost_usd is not None
                and treatment.net_total_cost_usd is not None
            )
            usd_totals["net_usd"] += (
                baseline.net_total_cost_usd
                - treatment.net_total_cost_usd
            )
            known_counts["net_usd"] += 1

    gross_token, gross_token_subset = _finalize_savings(
        token_totals["gross_token"],
        known_counts["gross_token"],
        allocated_pair_count,
    )
    net_token, net_token_subset = _finalize_savings(
        token_totals["net_token"],
        known_counts["net_token"],
        allocated_pair_count,
    )
    gross_usd, gross_usd_subset = _finalize_savings(
        usd_totals["gross_usd"],
        known_counts["gross_usd"],
        allocated_pair_count,
    )
    net_usd, net_usd_subset = _finalize_savings(
        usd_totals["net_usd"],
        known_counts["net_usd"],
        allocated_pair_count,
    )

    return PairedSavingsReport(
        outcome_counts=outcome_counts,
        valid_pair_count=valid_pair_count,
        missing_pair_count=outcome_counts[PairOutcome.MISSING_PAIR],
        incomplete_pair_count=outcome_counts[PairOutcome.INCOMPLETE],
        gross_token_savings=gross_token,
        net_token_savings=net_token,
        gross_cost_usd_savings=gross_usd,
        net_cost_usd_savings=net_usd,
        known_pair_counts=known_counts,
        known_subset_savings={
            "gross_token": gross_token_subset,
            "net_token": net_token_subset,
            "gross_usd": gross_usd_subset,
            "net_usd": net_usd_subset,
        },
        objective_quality_pair_count=valid_pair_count,
        allocated_pair_count=allocated_pair_count,
        quality_unscored_pair_count=outcome_counts[
            PairOutcome.QUALITY_UNSCORED
        ],
    )
