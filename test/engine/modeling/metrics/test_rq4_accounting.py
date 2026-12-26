"""Tests for RQ4 unified accounting, pricing, incidence, and paired savings."""

from __future__ import annotations

import statistics
from dataclasses import replace

import pytest

from src.engine.agent_adapters.harness_identity import (
    canonical_harness_name,
    supports_harness_version,
)
from src.engine.modeling.metrics.provider_usage import (
    AttemptMeta,
    UsageInputError,
    ingest_attempt,
    parse_attempt,
)
from src.engine.modeling.metrics.rq4_accounting import (
    BehaviorEventRecord,
    LatencyStats,
    ModelPrice,
    NormalizedUsage,
    PairOutcome,
    PricingTable,
    RawUsageRecord,
    StepTimingRecord,
    TrajectoryLedger,
    TrajectorySummary,
    UsageRole,
    compare_paired_runs,
    compute_corpus_incidence,
    make_attempt_id,
    normalize_usage,
    sum_normalized_usages,
    summarize_latencies,
    summarize_usage_records,
)


def _record(**overrides: object) -> RawUsageRecord:
    values: dict[str, object] = {
        "role": UsageRole.TOOL_INTENT,
        "model_id": "model-a",
        "attempt_id": "attempt-1",
    }
    values.update(overrides)
    return RawUsageRecord(**values)  # type: ignore[arg-type]


def _event(
    subtype: str,
    unit_kind: str,
    *,
    delivered: bool = True,
    enforced: bool = True,
    stage: str = "pre",
) -> BehaviorEventRecord:
    return BehaviorEventRecord(
        subtype=subtype,
        unit_kind=unit_kind,  # type: ignore[arg-type]
        stage=stage,
        delivered=delivered,
        enforced=enforced,
    )


def _summary(
    task_id: str,
    *,
    passed: bool | None,
    main_tokens: int,
    overhead_tokens: int = 0,
    main_cost: float | None = None,
    overhead_cost: float | None = 0.0,
    completed: bool = True,
    harness: str = "harness-a",
    model_id: str = "model-a",
    repeat_idx: int = 0,
    main_attempt_count: int = 1,
    main_issue_count: int = 0,
    usage_issues_count: int = 0,
    main_unknown: bool = False,
    overhead_unknown: bool = False,
    has_primary_attempt: bool | None = None,
) -> TrajectorySummary:
    """Build a paired-comparison fixture.

    Absent auxiliary usage is an explicit ``overhead_cost=0.0`` rather than a
    missing value that silently implies zero.  ``main_attempt_count`` defaults
    to one so a fixture with a main request never looks like an empty ledger.
    """
    net_cost: float | None = None
    if main_cost is not None and overhead_cost is not None:
        net_cost = main_cost + overhead_cost
    return TrajectorySummary(
        task_id=task_id,
        harness=harness,
        model_id=model_id,
        repeat_idx=repeat_idx,
        completed=completed,
        passed=passed,
        main_usage=NormalizedUsage(
            non_cached_input_tokens=main_tokens,
            usage_known=not main_unknown,
            read_known=not main_unknown,
            write_known=not main_unknown,
        ),
        total_overhead_usage=NormalizedUsage(
            non_cached_input_tokens=overhead_tokens,
            usage_known=not overhead_unknown,
            read_known=not overhead_unknown,
            write_known=not overhead_unknown,
        ),
        main_cost_usd=main_cost,
        overhead_cost_usd=overhead_cost,
        net_total_cost_usd=net_cost,
        main_attempt_count=main_attempt_count,
        main_issue_count=main_issue_count,
        usage_issues_count=usage_issues_count,
        has_primary_attempt=(
            main_attempt_count > 0
            if has_primary_attempt is None
            else has_primary_attempt
        ),
    )


# ---------------------------------------------------------------------------
# 1. Mutually exclusive normalization: 3-column vs 4-column providers
# ---------------------------------------------------------------------------


def test_usage_roles_mark_every_non_main_role_as_overhead() -> None:
    for role in (
        UsageRole.MAIN_AGENT,
        UsageRole.SUBAGENT,
        UsageRole.TITLE,
        UsageRole.COMPACTION,
    ):
        assert role.is_host_task_role is True
        assert role.is_tool_overhead is False
    for role in (
        UsageRole.TOOL_INTENT,
        UsageRole.TOOL_F6,
        UsageRole.BASELINE_SUPERVISOR,
        UsageRole.BASELINE_COACT,
        UsageRole.BASELINE_MWL,
        UsageRole.BASELINE_GRAPHECTORY,
    ):
        assert role.is_host_task_role is False
        assert role.is_tool_overhead is True


def test_three_column_usage_deducts_cache_to_avoid_double_counting() -> None:
    usage = normalize_usage(
        _record(
            input_tokens=1000,
            output_tokens=100,
            cache_read_tokens=400,
            cache_write_tokens=0,
            input_includes_cache=True,
        )
    )

    assert usage.usage_known is True
    assert usage.non_cached_input_tokens == 600
    assert usage.cache_read_tokens == 400
    assert usage.total_input_tokens == 1000
    assert usage.total_tokens == 1100
    assert usage.cache_hit_rate == pytest.approx(0.4)
    assert usage.has_cache_write is False
    assert usage.format_cache_summary() == "cache_read=400 (hit=40.0%)"


def test_three_column_cache_overdraw_is_rejected() -> None:
    with pytest.raises(ValueError, match="cache_exceeds_input"):
        normalize_usage(
            _record(
                input_tokens=100,
                output_tokens=10,
                cache_read_tokens=150,
                cache_write_tokens=0,
                input_includes_cache=True,
            )
        )


def test_four_column_usage_keeps_every_column_mutually_exclusive() -> None:
    usage = normalize_usage(
        _record(
            input_tokens=600,
            output_tokens=100,
            cache_read_tokens=400,
            cache_write_tokens=200,
            input_includes_cache=False,
        )
    )

    assert usage.non_cached_input_tokens == 600
    assert usage.total_input_tokens == 1200
    assert usage.total_tokens == 1300
    assert usage.cache_hit_rate == pytest.approx(400 / 1200)
    assert usage.has_cache_write is True
    assert usage.format_cache_summary() == "cache_read=400 (hit=33.3%)"


def test_zero_cache_and_zero_denominator_formatting() -> None:
    no_cache = normalize_usage(
        _record(
            input_tokens=100,
            output_tokens=10,
            cache_read_tokens=0,
            cache_write_tokens=0,
        )
    )
    assert no_cache.cache_hit_rate == 0.0
    assert no_cache.format_cache_summary() == "cache_read=0 (hit=0.0%)"

    empty = normalize_usage(
        _record(
            input_tokens=0,
            output_tokens=0,
            cache_read_tokens=0,
            cache_write_tokens=0,
        )
    )
    assert empty.cache_hit_rate is None
    assert empty.format_cache_summary() == "cache_read=0 (hit=unknown)"


@pytest.mark.parametrize(
    "overrides",
    [
        {
            "input_tokens": None,
            "output_tokens": 10,
            "cache_read_tokens": None,
            "cache_write_tokens": None,
        },
        {
            "input_tokens": 10,
            "output_tokens": None,
            "cache_read_tokens": None,
            "cache_write_tokens": None,
        },
    ],
)
def test_missing_input_or_output_marks_usage_unknown(
    overrides: dict[str, object],
) -> None:
    usage = normalize_usage(_record(**overrides))

    assert usage.usage_known is False
    assert usage.total_input_tokens == 0
    assert usage.total_tokens == 0
    assert usage.cache_hit_rate is None
    assert usage.format_cache_summary() == "cache_read=unknown"


@pytest.mark.parametrize(
    "overrides",
    [
        {"input_tokens": -1, "output_tokens": 10},
        {"input_tokens": 10, "output_tokens": -1},
        {"input_tokens": 10, "output_tokens": 1, "cache_read_tokens": -1},
        {"input_tokens": 10, "output_tokens": 1, "cache_write_tokens": -1},
    ],
)
def test_negative_token_counts_raise(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        normalize_usage(_record(**overrides))


def test_sum_normalized_usages_sums_columns_and_propagates_unknown() -> None:
    three_column = normalize_usage(
        _record(
            attempt_id="three-column",
            input_tokens=1000,
            output_tokens=100,
            cache_read_tokens=400,
            cache_write_tokens=0,
            input_includes_cache=True,
        )
    )
    four_column = normalize_usage(
        _record(
            attempt_id="four-column",
            input_tokens=600,
            output_tokens=200,
            cache_read_tokens=100,
            cache_write_tokens=50,
            input_includes_cache=False,
        )
    )
    unknown = normalize_usage(
        _record(
            attempt_id="unknown-attempt",
            input_tokens=None,
            output_tokens=None,
            cache_read_tokens=None,
            cache_write_tokens=None,
        )
    )

    combined = sum_normalized_usages([three_column, four_column, unknown])

    assert combined.non_cached_input_tokens == 600 + 600
    assert combined.output_tokens == 300
    assert combined.cache_read_tokens == 500
    assert combined.cache_write_tokens == 50
    assert combined.usage_known is False
    assert combined.has_cache_write is True


def test_sum_normalized_usages_of_nothing_is_known_zero() -> None:
    combined = sum_normalized_usages([])
    assert combined == NormalizedUsage()
    assert combined.usage_known is True


def test_summarize_usage_records_counts_known_and_unknown_attempts() -> None:
    summary = summarize_usage_records(
        [
            _record(
                attempt_id="known-1",
                input_tokens=100,
                output_tokens=10,
                cache_read_tokens=0,
                cache_write_tokens=0,
            ),
            _record(
                attempt_id="known-2",
                input_tokens=200,
                output_tokens=20,
                cache_read_tokens=0,
                cache_write_tokens=0,
            ),
            _record(
                attempt_id="timeout-1",
                input_tokens=None,
                output_tokens=30,
                cache_read_tokens=None,
                cache_write_tokens=None,
                status="timeout",
            ),
        ]
    )

    assert summary.known_count == 2
    assert summary.unknown_count == 1
    assert summary.usage.usage_known is False
    assert summary.usage.total_tokens == 330


# ---------------------------------------------------------------------------
# 2. Overhead accounting, failures/timeouts, and per-model pricing
# ---------------------------------------------------------------------------


def _pricing() -> PricingTable:
    return PricingTable(
        [
            ModelPrice(
                model_id="model-main",
                input_per_1m=3.0,
                output_per_1m=15.0,
                cache_read_per_1m=0.3,
                cache_write_per_1m=3.75,
            ),
            ModelPrice(
                model_id="model-tool",
                input_per_1m=1.0,
                output_per_1m=2.0,
                cache_read_per_1m=0.1,
            ),
        ]
    )


def _overhead_ledger() -> TrajectoryLedger:
    ledger = TrajectoryLedger(
        task_id="task-1",
        harness="harness-a",
        model_id="model-main",
        peak_rss_mb=512.0,
    )
    ledger.raw_usages.extend(
        [
            # Main agent, 4-column Anthropic-style usage.
            _record(
                role=UsageRole.MAIN_AGENT,
                model_id="model-main",
                attempt_id="main-1",
                input_tokens=600,
                output_tokens=100,
                cache_read_tokens=400,
                cache_write_tokens=0,
            ),
            # Tool-intent hit, 3-column provider shape.
            _record(
                role=UsageRole.TOOL_INTENT,
                model_id="model-tool",
                attempt_id="intent-hit",
                hit_detected=True,
                input_tokens=1000,
                output_tokens=100,
                cache_read_tokens=400,
                cache_write_tokens=0,
                input_includes_cache=True,
            ),
            # Tool-intent miss: still consumes tokens.
            _record(
                role=UsageRole.TOOL_INTENT,
                model_id="model-tool",
                attempt_id="intent-miss",
                hit_detected=False,
                input_tokens=500,
                output_tokens=50,
                cache_read_tokens=0,
                cache_write_tokens=0,
            ),
            # Failed request: still consumes tokens.
            _record(
                role=UsageRole.TOOL_INTENT,
                model_id="model-tool",
                attempt_id="intent-error",
                status="error",
                input_tokens=200,
                output_tokens=20,
                cache_read_tokens=0,
                cache_write_tokens=0,
            ),
            # Timed-out request with provider-reported tokens.
            _record(
                role=UsageRole.TOOL_F6,
                model_id="model-tool",
                attempt_id="f6-timeout",
                status="timeout",
                input_tokens=100,
                output_tokens=10,
                cache_read_tokens=0,
                cache_write_tokens=0,
            ),
        ]
    )
    ledger.step_timings.extend(
        [
            StepTimingRecord("step-1", "pre", 12.0, False),
            StepTimingRecord("step-2", "reply", 30.0, True),
        ]
    )
    ledger.behavior_events.extend(
        [
            _event("intent_hit", "tool_call"),
            _event("intent_hit", "tool_call"),
            _event("reply_pruned", "assistant_reply", stage="reply"),
        ]
    )
    return ledger


def test_overhead_includes_misses_errors_and_timeouts() -> None:
    summary = _overhead_ledger().summarize(_pricing())

    assert summary.main_usage.total_tokens == 1100
    assert summary.total_overhead_usage.total_tokens == 1980
    assert summary.total_overhead_usage.usage_known is True
    assert summary.total_overhead_usage.cache_read_tokens == 400
    assert summary.unknown_usage_attempts == 0

    assert set(summary.overhead_usage_by_role) == {
        UsageRole.TOOL_INTENT,
        UsageRole.TOOL_F6,
    }
    assert (
        summary.overhead_usage_by_role[UsageRole.TOOL_INTENT].total_tokens
        == 1870
    )
    assert (
        summary.overhead_usage_by_role[UsageRole.TOOL_F6].total_tokens == 110
    )


def test_costs_cover_main_and_overhead_with_per_attempt_models() -> None:
    summary = _overhead_ledger().summarize(_pricing())

    # main: (600*3 + 100*15 + 400*0.3) / 1e6
    assert summary.main_cost_usd == pytest.approx(0.00342)
    # overhead: 0.00084 + 0.00060 + 0.00024 + 0.00012
    assert summary.overhead_cost_usd == pytest.approx(0.0018)
    assert summary.net_total_cost_usd == pytest.approx(0.00522)


def test_missing_price_makes_every_cost_none_but_keeps_tokens() -> None:
    summary = _overhead_ledger().summarize(PricingTable())

    assert summary.total_overhead_usage.total_tokens == 1980
    assert summary.main_cost_usd is None
    assert summary.overhead_cost_usd is None
    assert summary.net_total_cost_usd is None


def test_unknown_overhead_usage_contributes_no_cost() -> None:
    ledger = TrajectoryLedger(
        task_id="task-2", harness="harness-a", model_id="model-main"
    )
    ledger.raw_usages.extend(
        [
            _record(
                role=UsageRole.MAIN_AGENT,
                model_id="model-main",
                attempt_id="main-attempt",
                input_tokens=100,
                output_tokens=10,
                cache_read_tokens=0,
                cache_write_tokens=0,
            ),
            _record(
                role=UsageRole.TOOL_INTENT,
                model_id="model-tool",
                attempt_id="intent-timeout",
                status="timeout",
                input_tokens=None,
                output_tokens=None,
                cache_read_tokens=None,
                cache_write_tokens=None,
            ),
        ]
    )

    summary = ledger.summarize(_pricing())

    assert summary.unknown_usage_attempts == 1
    assert summary.total_overhead_usage.usage_known is False
    assert summary.main_cost_usd == pytest.approx(450 / 1_000_000)
    assert summary.overhead_cost_usd is None
    assert summary.net_total_cost_usd is None


def test_summary_without_main_records_keeps_main_unknown() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    ledger.raw_usages.append(
        _record(
            role=UsageRole.TOOL_INTENT,
            model_id="model-a",
            attempt_id="aux-1",
            input_tokens=100,
            output_tokens=0,
            cache_read_tokens=0,
            cache_write_tokens=0,
        )
    )

    summary = ledger.summarize(_flat_price())

    assert summary.main_attempt_count == 0
    assert summary.main_usage.usage_known is False
    assert summary.total_overhead_usage.total_tokens == 100
    assert summary.overhead_cost_usd == pytest.approx(100 / 1_000_000)
    assert summary.main_cost_usd is None
    assert summary.net_total_cost_usd is None


def test_empty_ledger_is_not_a_zero_cost_trajectory() -> None:
    summary = TrajectoryLedger(
        task_id="t", harness="h", model_id="model-a"
    ).summarize(_flat_price())

    assert summary.main_attempt_count == 0
    assert summary.main_usage.usage_known is False
    assert summary.main_cost_usd is None
    assert summary.net_total_cost_usd is None


def test_all_zero_main_request_is_known_and_priced_at_zero() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    ledger.raw_usages.append(
        _record(
            role=UsageRole.MAIN_AGENT,
            model_id="model-a",
            attempt_id="main-1",
            input_tokens=0,
            output_tokens=0,
            cache_read_tokens=0,
            cache_write_tokens=0,
        )
    )

    summary = ledger.summarize(_flat_price())

    assert summary.main_attempt_count == 1
    assert summary.main_usage.usage_known is True
    assert summary.main_usage.total_tokens == 0
    assert summary.main_cost_usd == 0.0
    assert summary.net_total_cost_usd == 0.0


def test_summarize_rejects_multi_ttl_group_as_unpriced() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    for attempt_id, ttl in (("main-1", 300), ("main-2", 3600)):
        ledger.raw_usages.append(
            _record(
                role=UsageRole.MAIN_AGENT,
                model_id="model-a",
                attempt_id=attempt_id,
                input_tokens=100,
                output_tokens=0,
                cache_read_tokens=0,
                cache_write_tokens=0,
            )
        )
        ledger.attempt_details[attempt_id] = {"ttl_seconds": ttl}

    summary = ledger.summarize(_flat_price())

    assert summary.main_usage.total_tokens == 200
    assert summary.main_attempt_count == 2
    assert summary.main_cost_usd is None
    assert summary.net_total_cost_usd is None

    # A single TTL tier can still use the locked per-model price.
    ledger.attempt_details["main-2"]["ttl_seconds"] = 300
    locked = ledger.summarize(_flat_price())
    assert locked.main_cost_usd == pytest.approx(200 / 1_000_000)


def test_summarize_counts_main_and_unallocatable_issues() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    main_id = make_attempt_id("run-1", "actor-main", "req-main", 1)
    aux_id = make_attempt_id("run-1", "actor-aux", "req-aux", 1)
    ledger.raw_usages.extend(
        [
            _record(
                role=UsageRole.MAIN_AGENT,
                model_id="model-a",
                attempt_id=main_id,
                input_tokens=10,
                output_tokens=0,
                cache_read_tokens=0,
                cache_write_tokens=0,
            ),
            _record(
                role=UsageRole.TOOL_INTENT,
                model_id="model-a",
                attempt_id=aux_id,
                input_tokens=5,
                output_tokens=0,
                cache_read_tokens=0,
                cache_write_tokens=0,
            ),
        ]
    )
    ledger.attempt_details[main_id] = {"role": UsageRole.MAIN_AGENT.value}
    ledger.attempt_details[aux_id] = {"role": UsageRole.TOOL_INTENT.value}
    ledger.usage_issues.extend(
        [
            ("req-main", "unknown_host_version"),
            ("req-aux", "latency_invalid"),
            ("req-orphan", "missing_association_id"),
        ]
    )

    summary = ledger.summarize(_flat_price())

    assert summary.usage_issues_count == 3
    # Main issue plus the unallocatable orphan; the aux-only issue is not main.
    assert summary.main_issue_count == 2


def test_summary_counts_behavior_events_and_hits() -> None:
    summary = _overhead_ledger().summarize(_pricing())

    assert summary.tool_call_event_count == 2
    assert summary.assistant_reply_event_count == 1
    assert summary.subtype_counts == {"intent_hit": 2, "reply_pruned": 1}
    assert summary.has_any_hit is True
    assert summary.peak_rss_mb == 512.0
    assert summary.latencies["all"].count == 2


def test_step_timing_hit_alone_marks_trajectory_hit() -> None:
    ledger = TrajectoryLedger(
        task_id="task-3", harness="harness-a", model_id="model-main"
    )
    ledger.step_timings.append(
        StepTimingRecord("step-1", "pre", 5.0, hit_detected=True)
    )

    assert ledger.summarize().has_any_hit is True


def test_pricing_table_falls_back_from_exact_version_to_v1() -> None:
    table = PricingTable(
        [
            ModelPrice("model-x", 1.0, 2.0, 0.5, price_version="v1"),
            ModelPrice("model-x", 9.0, 9.0, 9.0, price_version="v2"),
        ]
    )

    assert table.get("model-x", "v2").input_per_1m == 9.0  # type: ignore[union-attr]
    assert table.get("model-x", "v3").input_per_1m == 1.0  # type: ignore[union-attr]
    assert table.get("model-missing") is None

    usage = NormalizedUsage(
        non_cached_input_tokens=1_000_000,
        output_tokens=1_000_000,
    )
    assert table.cost_usd(usage, "model-x") == pytest.approx(3.0)
    assert table.cost_usd(usage, "model-missing") is None
    assert table.cost_usd(NormalizedUsage(usage_known=False), "model-x") is None


def test_strict_cost_usd_requires_exact_key_and_sane_price() -> None:
    table = PricingTable(
        [ModelPrice("model-x", 1.0, 2.0, 0.5, price_version="v1")]
    )
    usage = NormalizedUsage(non_cached_input_tokens=1_000_000)

    assert table.cost_usd(
        usage, "model-x", "v1", strict=True
    ) == pytest.approx(1.0)
    # Strict mode never falls back to v1 for a missing exact version.
    assert table.cost_usd(usage, "model-x", "v2", strict=True) is None
    assert table.cost_usd(usage, "model-x", "v2") == pytest.approx(1.0)
    assert (
        table.cost_usd(
            NormalizedUsage(usage_known=False), "model-x", "v1", strict=True
        )
        is None
    )

    for bad in (float("nan"), float("inf"), -1.0):
        broken = PricingTable(
            [ModelPrice("model-bad", bad, 2.0, 0.5, price_version="v1")]
        )
        assert (
            broken.cost_usd(usage, "model-bad", "v1", strict=True) is None
        )


def test_experiment_cost_rejects_mismatched_price_version_but_keeps_tokens() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="m")
    ledger.raw_usages.append(
        _record(
            role=UsageRole.MAIN_AGENT,
            model_id="m",
            attempt_id="main-1",
            input_tokens=100,
            output_tokens=0,
            cache_read_tokens=0,
            cache_write_tokens=0,
            price_version="v2",
        )
    )
    table = PricingTable(
        [ModelPrice("m", 1.0, 1.0, 1.0, price_version="v1")]
    )

    summary = ledger.summarize(table)

    assert summary.main_usage.total_tokens == 100
    assert summary.main_attempt_count == 1
    assert summary.main_cost_usd is None
    assert summary.net_total_cost_usd is None
    # Interactive lookup still falls back, but the experiment ledger does not.
    assert table.cost_usd(
        NormalizedUsage(non_cached_input_tokens=100), "m", "v2"
    ) == pytest.approx(0.0001)


# ---------------------------------------------------------------------------
# 3. Latency statistics: all steps including misses, plus stage groups
# ---------------------------------------------------------------------------


def test_latency_stats_include_fast_misses_and_slow_hits() -> None:
    records = [
        StepTimingRecord("s1", "pre", 10.0, False),
        StepTimingRecord("s2", "post", 20.0, False),
        StepTimingRecord("s3", "pre", 30.0, False),
        StepTimingRecord("s4", "post", 40.0, False),
        StepTimingRecord("s5", "reply", 50.0, False),
        StepTimingRecord("s6", "reply", 100.0, True),
        StepTimingRecord("s7", "turn_end", 200.0, True),
    ]

    stats = summarize_latencies(records)

    assert set(stats) == {"all", "pre", "post", "reply", "turn_end"}
    assert stats["all"] == LatencyStats(
        count=7,
        mean_ms=statistics.fmean([10.0, 20.0, 30.0, 40.0, 50.0, 100.0, 200.0]),
        p50_ms=40.0,
        p95_ms=pytest.approx(170.0),
    )
    # p50 below the slow-hit cluster proves misses are in the "all" group.
    assert stats["all"].p50_ms == 40.0

    assert stats["pre"].count == 2
    assert stats["pre"].mean_ms == 20.0
    assert stats["pre"].p50_ms == 20.0
    assert stats["pre"].p95_ms == pytest.approx(29.0)

    assert stats["post"].p50_ms == 30.0
    assert stats["post"].p95_ms == pytest.approx(39.0)

    assert stats["reply"].p50_ms == 75.0
    assert stats["reply"].p95_ms == pytest.approx(97.5)

    assert stats["turn_end"].p50_ms == 200.0
    assert stats["turn_end"].p95_ms == 200.0


def test_latency_stats_for_empty_and_single_samples() -> None:
    empty = summarize_latencies([])
    assert empty == {"all": LatencyStats(0, None, None, None)}

    single = summarize_latencies(
        [StepTimingRecord("s1", "finalize", 123.5, True)]
    )
    assert single["all"].count == 1
    assert single["all"].mean_ms == 123.5
    assert single["all"].p50_ms == 123.5
    assert single["all"].p95_ms == 123.5


# ---------------------------------------------------------------------------
# 4. Corpus incidence: zero-hit trajectories remain in the denominator
# ---------------------------------------------------------------------------


def _incidence_ledger(
    task_id: str,
    *,
    hit: bool,
    step_hit: bool = False,
    events: list[BehaviorEventRecord] | None = None,
) -> TrajectoryLedger:
    ledger = TrajectoryLedger(
        task_id=task_id, harness="harness-a", model_id="model-a"
    )
    ledger.raw_usages.append(
        _record(
            role=UsageRole.TOOL_INTENT,
            attempt_id=f"{task_id}-attempt",
            hit_detected=hit,
            input_tokens=100,
            output_tokens=10,
            cache_read_tokens=0,
            cache_write_tokens=0,
        )
    )
    if step_hit:
        ledger.step_timings.append(
            StepTimingRecord(
                step_id=f"{task_id}-step",
                stage="pre",
                latency_ms=5.0,
                hit_detected=True,
            )
        )
    if events:
        ledger.behavior_events.extend(events)
    return ledger


def test_corpus_incidence_counts_zero_hit_trajectories_in_denominator() -> None:
    summaries = [
        _incidence_ledger(
            "a",
            hit=True,
            events=[_event("intent_hit", "tool_call")],
        ).summarize(),
        _incidence_ledger(
            "b",
            hit=False,
            step_hit=True,
            events=[_event("reply_pruned", "assistant_reply")],
        ).summarize(),
        _incidence_ledger(
            "c",
            hit=True,
            events=[_event("intent_hit", "tool_call")],
        ).summarize(),
        _incidence_ledger("d", hit=False).summarize(),
    ]

    incidence = compute_corpus_incidence(summaries)

    assert incidence.total_trajectories == 4
    assert incidence.hit_trajectories == 3
    assert incidence.trajectory_incidence_rate == pytest.approx(0.75)

    assert incidence.subtype_event_counts == {
        "intent_hit": 2,
        "reply_pruned": 1,
    }
    assert incidence.subtype_trajectory_incidence["intent_hit"] == pytest.approx(
        0.5
    )
    assert incidence.subtype_trajectory_incidence[
        "reply_pruned"
    ] == pytest.approx(0.25)

    assert summaries[0].tool_call_event_count == 1
    assert summaries[0].assistant_reply_event_count == 0
    assert summaries[1].tool_call_event_count == 0
    assert summaries[1].assistant_reply_event_count == 1
    assert summaries[3].tool_call_event_count == 0
    assert summaries[3].assistant_reply_event_count == 0


def test_corpus_incidence_for_empty_corpus() -> None:
    incidence = compute_corpus_incidence([])
    assert incidence.total_trajectories == 0
    assert incidence.hit_trajectories == 0
    assert incidence.trajectory_incidence_rate == 0.0
    assert incidence.subtype_event_counts == {}
    assert incidence.subtype_trajectory_incidence == {}


# ---------------------------------------------------------------------------
# 5. Paired runs: all outcomes, gross vs net, tokens and USD
# ---------------------------------------------------------------------------


def test_compare_paired_runs_covers_all_outcomes() -> None:
    baseline = [
        _summary("a", passed=True, main_tokens=1000, main_cost=0.010),
        _summary("b", passed=True, main_tokens=800, main_cost=0.008),
        _summary("c", passed=False, main_tokens=500, main_cost=0.005),
        _summary("d", passed=False, main_tokens=200, main_cost=0.002),
        _summary("e", passed=True, main_tokens=900, main_cost=0.009),  # no pair
        _summary("f", passed=True, main_tokens=300, main_cost=0.003),
        _summary("g", passed=None, main_tokens=300, main_cost=0.003),
    ]
    treatment = [
        _summary(
            "a",
            passed=True,
            main_tokens=400,
            overhead_tokens=100,
            main_cost=0.004,
            overhead_cost=0.001,
        ),
        _summary(
            "b",
            passed=False,
            main_tokens=300,
            overhead_tokens=50,
            main_cost=0.003,
            overhead_cost=0.0005,
        ),
        _summary(
            "c",
            passed=True,
            main_tokens=500,
            overhead_tokens=0,
            main_cost=0.005,
            overhead_cost=0.0,
        ),
        _summary(
            "d",
            passed=False,
            main_tokens=100,
            overhead_tokens=20,
            main_cost=0.001,
            overhead_cost=0.0002,
        ),
        _summary(
            "f",
            passed=True,
            main_tokens=100,
            completed=False,
            main_cost=0.001,
            overhead_cost=0.0,
        ),
        _summary(
            "g",
            passed=True,
            main_tokens=100,
            main_cost=0.001,
            overhead_cost=0.0,
        ),
        _summary(  # treatment-only -> missing pair
            "h",
            passed=True,
            main_tokens=100,
            main_cost=0.001,
            overhead_cost=0.0,
        ),
    ]

    report = compare_paired_runs(baseline, treatment)

    # P0-05/P0-06/Opus P-1: completed=False is INCOMPLETE; completed=True &
    # passed=None is QUALITY_UNSCORED; valid_pair_count counts the 4 objective
    # quality cells only, while resource accounting covers all matched pairs.
    assert set(report.outcome_counts) == set(PairOutcome)
    assert report.outcome_counts[PairOutcome.BOTH_PASS] == 1
    assert report.outcome_counts[PairOutcome.BOTH_FAIL] == 1
    assert report.outcome_counts[PairOutcome.PASS_TO_FAIL] == 1
    assert report.outcome_counts[PairOutcome.FAIL_TO_PASS] == 1
    assert report.outcome_counts[PairOutcome.MISSING_PAIR] == 2
    assert report.outcome_counts[PairOutcome.INCOMPLETE] == 1
    assert report.outcome_counts[PairOutcome.QUALITY_UNSCORED] == 1
    assert report.valid_pair_count == 4
    assert report.objective_quality_pair_count == 4
    assert report.allocated_pair_count == 6
    assert report.missing_pair_count == 2
    assert report.incomplete_pair_count == 1
    assert report.quality_unscored_pair_count == 1

    # gross tokens: 600 + 500 + 0 + 100 + 200 (f) + 200 (g)
    assert report.gross_token_savings == 1600
    # net tokens: 500 + 450 + 0 + 80 + 200 (f) + 200 (g)
    assert report.net_token_savings == 1430

    # gross USD: 0.006 + 0.005 + 0 + 0.001 + 0.002 + 0.002
    assert report.gross_cost_usd_savings == pytest.approx(0.016)
    # net USD: 0.005 + 0.0045 + 0 + 0.0008 + 0.002 + 0.002
    assert report.net_cost_usd_savings == pytest.approx(0.0143)


def test_compare_paired_runs_requires_exact_harness_model_repeat_key() -> None:
    baseline = [
        _summary(
            "a", passed=True, main_tokens=10, harness="h1", repeat_idx=0
        ),
        _summary(
            "b",
            passed=True,
            main_tokens=10,
            harness="h2",
            model_id="m1",
            repeat_idx=0,
        ),
        _summary(
            "c",
            passed=True,
            main_tokens=10,
            harness="h1",
            model_id="m2",
            repeat_idx=0,
        ),
    ]
    treatment = [
        _summary(
            "a", passed=True, main_tokens=5, harness="h1", repeat_idx=1
        ),
        _summary(
            "b",
            passed=True,
            main_tokens=5,
            harness="h2",
            model_id="m9",
            repeat_idx=0,
        ),
        _summary(
            "c",
            passed=True,
            main_tokens=5,
            harness="h1",
            model_id="m2",
            repeat_idx=0,
        ),
    ]

    report = compare_paired_runs(baseline, treatment)

    assert report.valid_pair_count == 1
    assert report.outcome_counts[PairOutcome.BOTH_PASS] == 1
    assert report.outcome_counts[PairOutcome.MISSING_PAIR] == 4
    assert report.gross_token_savings == 5


def test_compare_paired_runs_reports_none_when_costs_missing() -> None:
    baseline = [
        _summary("a", passed=True, main_tokens=1000, main_cost=None),
        _summary("b", passed=True, main_tokens=500, main_cost=0.005),
    ]
    treatment = [
        _summary(
            "a",
            passed=True,
            main_tokens=400,
            overhead_tokens=100,
            main_cost=0.004,
            overhead_cost=0.001,
        ),
        _summary(
            "b",
            passed=True,
            main_tokens=300,
            main_cost=None,
            overhead_cost=None,
        ),
    ]

    report = compare_paired_runs(baseline, treatment)

    assert report.valid_pair_count == 2
    assert report.gross_token_savings == 800
    assert report.net_token_savings == 700
    assert report.gross_cost_usd_savings is None
    assert report.net_cost_usd_savings is None


def test_compare_paired_runs_with_no_valid_pairs_reports_unknown() -> None:
    baseline = [_summary("a", passed=True, main_tokens=100, main_cost=0.001)]
    treatment = [
        _summary(
            "a",
            passed=True,
            main_tokens=50,
            completed=False,
            main_cost=0.0005,
        )
    ]

    # P0-05/Opus P-1: a matched INCOMPLETE pair still reports full-allocation
    # resource savings (zero survivorship bias) even when quality pairs == 0.
    report = compare_paired_runs(baseline, treatment)
    assert report.valid_pair_count == 0
    assert report.objective_quality_pair_count == 0
    assert report.allocated_pair_count == 1
    assert report.outcome_counts[PairOutcome.INCOMPLETE] == 1
    assert report.gross_token_savings == 50
    assert report.net_token_savings == 50
    assert report.gross_cost_usd_savings == pytest.approx(0.0005)
    assert report.net_cost_usd_savings == pytest.approx(0.0005)

    # With zero matched/allocated pairs, every savings metric is None (never 0).
    unmatched_report = compare_paired_runs(
        [_summary("a", passed=True, main_tokens=100, main_cost=0.001)],
        [_summary("b", passed=True, main_tokens=50, main_cost=0.0005)],
    )
    assert unmatched_report.valid_pair_count == 0
    assert unmatched_report.allocated_pair_count == 0
    assert unmatched_report.outcome_counts[PairOutcome.MISSING_PAIR] == 2
    assert unmatched_report.gross_token_savings is None
    assert unmatched_report.net_token_savings is None
    assert unmatched_report.gross_cost_usd_savings is None
    assert unmatched_report.net_cost_usd_savings is None
    assert unmatched_report.known_pair_counts == {
        "gross_token": 0,
        "net_token": 0,
        "gross_usd": 0,
        "net_usd": 0,
    }
    assert unmatched_report.known_subset_savings == {
        "gross_token": None,
        "net_token": None,
        "gross_usd": None,
        "net_usd": None,
    }


def test_paired_savings_subtract_main_and_overhead_on_both_arms() -> None:
    baseline = [
        _summary(
            "t",
            passed=True,
            main_tokens=100,
            overhead_tokens=30,
            main_cost=0.0001,
            overhead_cost=0.00003,
        )
    ]
    treatment = [
        _summary(
            "t",
            passed=True,
            main_tokens=90,
            overhead_tokens=5,
            main_cost=0.00009,
            overhead_cost=0.000005,
        )
    ]

    report = compare_paired_runs(baseline, treatment)

    assert report.gross_token_savings == 10
    assert report.net_token_savings == 35
    assert report.gross_cost_usd_savings == pytest.approx(0.00001)
    assert report.net_cost_usd_savings == pytest.approx(0.000035)

    swapped = compare_paired_runs(treatment, baseline)
    assert swapped.gross_token_savings == -10
    assert swapped.net_token_savings == -35
    assert swapped.gross_cost_usd_savings == pytest.approx(-0.00001)
    assert swapped.net_cost_usd_savings == pytest.approx(-0.000035)

    same = compare_paired_runs(baseline, baseline)
    assert same.gross_token_savings == 0
    assert same.net_token_savings == 0
    assert same.gross_cost_usd_savings == 0.0
    assert same.net_cost_usd_savings == 0.0
    assert same.known_pair_counts == {
        "gross_token": 1,
        "net_token": 1,
        "gross_usd": 1,
        "net_usd": 1,
    }


@pytest.mark.parametrize("arm", ["baseline", "treatment"])
def test_compare_paired_runs_rejects_duplicate_four_tuple(arm: str) -> None:
    duplicate = [
        _summary("t", passed=True, main_tokens=100, main_cost=0.0001),
        _summary("t", passed=True, main_tokens=70, main_cost=0.00007),
    ]
    single = [_summary("t", passed=True, main_tokens=90, main_cost=0.00009)]
    baseline, treatment = (
        (duplicate, single) if arm == "baseline" else (single, duplicate)
    )

    with pytest.raises(ValueError) as excinfo:
        compare_paired_runs(baseline, treatment)

    message = str(excinfo.value)
    assert arm in message
    assert "('t', 'harness-a', 'model-a', 0)" in message
    assert "row" in message


def test_unknown_main_usage_makes_every_savings_unknown() -> None:
    baseline = [
        _summary("a", passed=True, main_tokens=100, main_cost=0.0001)
    ]
    treatment = [
        _summary(
            "a",
            passed=True,
            main_tokens=0,
            main_unknown=True,
            main_cost=None,
            overhead_cost=None,
        )
    ]

    report = compare_paired_runs(baseline, treatment)

    assert report.valid_pair_count == 1
    assert report.gross_token_savings is None
    assert report.net_token_savings is None
    assert report.gross_cost_usd_savings is None
    assert report.net_cost_usd_savings is None
    assert report.known_pair_counts == {
        "gross_token": 0,
        "net_token": 0,
        "gross_usd": 0,
        "net_usd": 0,
    }


def test_unknown_auxiliary_usage_keeps_gross_but_blocks_net() -> None:
    baseline = [
        _summary("a", passed=True, main_tokens=100, main_cost=0.0001)
    ]
    treatment = [
        _summary(
            "a",
            passed=True,
            main_tokens=90,
            main_cost=0.00009,
            overhead_unknown=True,
            overhead_cost=None,
        )
    ]

    report = compare_paired_runs(baseline, treatment)

    assert report.gross_token_savings == 10
    assert report.gross_cost_usd_savings == pytest.approx(0.00001)
    assert report.net_token_savings is None
    assert report.net_cost_usd_savings is None
    assert report.known_pair_counts["gross_token"] == 1
    assert report.known_pair_counts["gross_usd"] == 1
    assert report.known_pair_counts["net_token"] == 0
    assert report.known_pair_counts["net_usd"] == 0
    assert report.known_subset_savings["net_token"] is None
    assert report.known_subset_savings["net_usd"] is None


def test_one_unknown_of_two_pairs_blocks_full_value_but_keeps_subset() -> None:
    baseline = [
        _summary("a", passed=True, main_tokens=100, main_cost=0.0001),
        _summary("b", passed=True, main_tokens=200, main_cost=0.0002),
    ]
    treatment = [
        _summary("a", passed=True, main_tokens=90, main_cost=0.00009),
        _summary(
            "b",
            passed=True,
            main_tokens=0,
            main_unknown=True,
            main_cost=None,
            overhead_cost=None,
        ),
    ]

    report = compare_paired_runs(baseline, treatment)

    assert report.valid_pair_count == 2
    assert report.gross_token_savings is None
    assert report.net_token_savings is None
    assert report.gross_cost_usd_savings is None
    assert report.net_cost_usd_savings is None
    assert report.known_pair_counts == {
        "gross_token": 1,
        "net_token": 1,
        "gross_usd": 1,
        "net_usd": 1,
    }
    assert report.known_subset_savings["gross_token"] == 10
    assert report.known_subset_savings["net_token"] == 10
    assert report.known_subset_savings["gross_usd"] == pytest.approx(0.00001)
    assert report.known_subset_savings["net_usd"] == pytest.approx(0.00001)


def test_main_issue_count_gates_gross_savings() -> None:
    baseline = [
        _summary(
            "a",
            passed=True,
            main_tokens=100,
            main_cost=0.0001,
            main_issue_count=1,
            usage_issues_count=1,
        )
    ]
    treatment = [
        _summary("a", passed=True, main_tokens=90, main_cost=0.00009)
    ]

    report = compare_paired_runs(baseline, treatment)

    assert report.valid_pair_count == 1
    assert report.gross_token_savings is None
    assert report.gross_cost_usd_savings is None
    assert report.net_token_savings is None
    assert report.net_cost_usd_savings is None


def test_zero_hit_trajectory_still_contributes_to_pairing() -> None:
    baseline = [_summary("a", passed=False, main_tokens=50, main_cost=0.00005)]
    treatment = [_summary("a", passed=False, main_tokens=40, main_cost=0.00004)]

    report = compare_paired_runs(baseline, treatment)

    assert report.outcome_counts[PairOutcome.BOTH_FAIL] == 1
    assert report.gross_token_savings == 10


# ---------------------------------------------------------------------------
# 6. Cache observability, applicability, and mutual exclusion (AC01/AC02)
# ---------------------------------------------------------------------------


def _complete_record(
    *,
    attempt_id: str = "attempt-1",
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    **overrides: object,
) -> RawUsageRecord:
    return _record(
        attempt_id=attempt_id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_write_tokens=cache_write_tokens,
        **overrides,
    )


def test_missing_cache_read_is_not_observable_and_not_faked_as_zero() -> None:
    missing_read = normalize_usage(
        _record(
            attempt_id="missing-read",
            input_tokens=60,
            output_tokens=15,
            cache_read_tokens=None,
            cache_write_tokens=0,
        )
    )
    observed = normalize_usage(
        _complete_record(
            attempt_id="observed",
            input_tokens=30,
            output_tokens=15,
            cache_read_tokens=30,
        )
    )

    # A missing cache-read report is unknown usage, not a zero-hit attempt.
    assert missing_read.usage_known is False
    assert missing_read.read_known is False
    assert missing_read.cache_read_tokens == 0
    assert missing_read.cache_observed_count == 0
    assert missing_read.attempt_count == 1

    combined = sum_normalized_usages([missing_read, observed])

    # The missing report keeps the whole group rate undefined...
    assert combined.cache_hit_rate is None
    assert combined.format_cache_summary() == "cache_read=unknown"
    # ...but the known subset still reports its own rate and coverage.
    assert combined.observed_cache_hit_rate == pytest.approx(0.5)
    assert combined.cache_observed_input == 60
    assert combined.cache_observed_read == 30
    assert combined.cache_observed_count == 1
    assert combined.attempt_count == 2


def test_explicit_zero_read_is_observable_after_missing_report() -> None:
    explicit_zero = normalize_usage(
        _record(
            attempt_id="explicit-zero",
            input_tokens=60,
            output_tokens=15,
            cache_read_tokens=0,
            cache_write_tokens=0,
        )
    )
    observed = normalize_usage(
        _complete_record(
            attempt_id="observed",
            input_tokens=30,
            output_tokens=15,
            cache_read_tokens=30,
        )
    )

    combined = sum_normalized_usages([explicit_zero, observed])

    assert combined.cache_hit_rate == pytest.approx(0.25)
    assert combined.observed_cache_hit_rate == pytest.approx(0.25)
    assert combined.cache_observed_count == 2
    assert combined.attempt_count == 2
    assert combined.format_cache_summary() == "cache_read=30 (hit=25.0%)"


def test_missing_write_is_unknown_but_not_applicable_write_folds_to_zero() -> None:
    missing_write = normalize_usage(
        _record(
            input_tokens=60,
            output_tokens=15,
            cache_read_tokens=0,
            cache_write_tokens=None,
        )
    )
    assert missing_write.usage_known is False
    assert missing_write.write_known is False
    assert missing_write.cache_observed_count == 0
    assert missing_write.attempt_count == 1

    structural_zero = normalize_usage(
        _record(
            input_tokens=60,
            output_tokens=15,
            cache_read_tokens=0,
            cache_write_tokens=None,
            write_applicable=False,
        )
    )
    assert structural_zero.usage_known is True
    assert structural_zero.write_known is False
    assert structural_zero.cache_write_tokens == 0
    assert structural_zero.has_cache_write is False
    assert structural_zero.cache_hit_rate == 0.0
    assert structural_zero.cache_observed_count == 1
    assert structural_zero.attempt_count == 1


def test_not_applicable_read_structural_zero_reports_no_hit_rate() -> None:
    usage = normalize_usage(
        _record(
            input_tokens=60,
            output_tokens=15,
            cache_read_tokens=None,
            cache_write_tokens=0,
            read_applicable=False,
        )
    )

    assert usage.usage_known is True
    assert usage.read_known is False
    assert usage.cache_read_tokens == 0
    assert usage.cache_hit_rate is None
    assert usage.observed_cache_hit_rate is None
    assert usage.cache_observed_count == 0
    assert usage.format_cache_summary() == "cache_read=unknown"
    assert usage.attempt_count == 1


@pytest.mark.parametrize(
    "overrides,code",
    [
        (
            {
                "input_tokens": 10,
                "output_tokens": 1,
                "cache_read_tokens": 1,
                "read_applicable": False,
            },
            "cache_read_not_applicable",
        ),
        (
            {
                "input_tokens": 10,
                "output_tokens": 1,
                "cache_write_tokens": 1,
                "write_applicable": False,
            },
            "cache_write_not_applicable",
        ),
    ],
)
def test_not_applicable_cache_with_nonzero_value_is_rejected(
    overrides: dict[str, object], code: str
) -> None:
    with pytest.raises(ValueError, match=code):
        normalize_usage(_record(**overrides))


def test_inclusive_input_rejects_cache_sum_above_input_but_allows_equality() -> None:
    with pytest.raises(ValueError, match="cache_exceeds_input"):
        normalize_usage(
            _record(
                input_tokens=10,
                output_tokens=2,
                cache_read_tokens=8,
                cache_write_tokens=4,
                input_includes_cache=True,
            )
        )

    equality = normalize_usage(
        _record(
            input_tokens=10,
            output_tokens=2,
            cache_read_tokens=6,
            cache_write_tokens=4,
            input_includes_cache=True,
        )
    )
    assert equality.usage_known is True
    assert equality.non_cached_input_tokens == 0
    assert equality.total_input_tokens == 10


def test_split_shape_allows_cache_read_above_non_cached_input() -> None:
    usage = normalize_usage(
        _record(
            input_tokens=10,
            output_tokens=2,
            cache_read_tokens=13,
            cache_write_tokens=0,
            input_includes_cache=False,
        )
    )

    assert usage.usage_known is True
    assert usage.non_cached_input_tokens == 10
    assert usage.total_input_tokens == 23
    assert usage.cache_hit_rate == pytest.approx(13 / 23)


@pytest.mark.parametrize(
    "overrides,code",
    [
        (
            {
                "input_tokens": None,
                "output_tokens": 10,
                "cache_read_tokens": -1,
                "cache_write_tokens": 0,
            },
            "cache_read_tokens_negative",
        ),
        (
            {
                "input_tokens": 10,
                "output_tokens": None,
                "cache_read_tokens": 0,
                "cache_write_tokens": -1,
            },
            "cache_write_tokens_negative",
        ),
        (
            {
                "input_tokens": True,
                "output_tokens": 10,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
            },
            "input_tokens_not_integer",
        ),
        (
            {
                "input_tokens": 10,
                "output_tokens": 10.0,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
            },
            "output_tokens_not_integer",
        ),
        (
            {
                "input_tokens": 10,
                "output_tokens": 10,
                "cache_read_tokens": "0",
                "cache_write_tokens": 0,
            },
            "cache_read_tokens_not_integer",
        ),
    ],
)
def test_invalid_token_values_are_rejected_before_missing_checks(
    overrides: dict[str, object], code: str
) -> None:
    with pytest.raises(ValueError, match=code):
        normalize_usage(_record(**overrides))


def test_inclusive_input_without_cache_columns_is_not_split_by_guessing() -> None:
    record = _record(
        input_tokens=100,
        output_tokens=10,
        cache_read_tokens=None,
        cache_write_tokens=None,
        input_includes_cache=True,
    )

    usage = normalize_usage(record)

    assert usage.usage_known is False
    assert usage.non_cached_input_tokens == 0
    assert usage.output_tokens == 0
    assert usage.cache_read_tokens == 0
    assert usage.cache_write_tokens == 0
    assert usage.attempt_count == 1
    # Source counts stay on the raw record for audit; they are not guessed.
    assert record.input_tokens == 100
    assert record.output_tokens == 10


def test_summarize_usage_records_of_nothing_keeps_zero_counts() -> None:
    summary = summarize_usage_records([])

    assert summary.known_count == 0
    assert summary.unknown_count == 0
    assert summary.usage == NormalizedUsage()
    assert summary.usage.attempt_count == 0


def test_missing_output_is_unknown_and_contributes_no_cache_stats() -> None:
    usage = normalize_usage(
        _record(
            input_tokens=60,
            output_tokens=None,
            cache_read_tokens=0,
            cache_write_tokens=0,
        )
    )

    assert usage.usage_known is False
    assert usage.total_tokens == 0
    assert usage.cache_observed_count == 0
    assert usage.attempt_count == 1


def test_all_zero_complete_record_is_known_with_unknown_rate() -> None:
    usage = normalize_usage(
        _complete_record(input_tokens=0, output_tokens=0)
    )

    assert usage.usage_known is True
    assert usage.cache_hit_rate is None
    assert usage.observed_cache_hit_rate is None
    # A zero-denominator attempt is still an observation.
    assert usage.cache_observed_count == 1
    assert usage.format_cache_summary() == "cache_read=0 (hit=unknown)"


def test_nested_aggregation_matches_flat_aggregation() -> None:
    first = normalize_usage(
        _complete_record(
            attempt_id="a",
            input_tokens=30,
            output_tokens=5,
            cache_read_tokens=10,
        )
    )
    second = normalize_usage(
        _complete_record(
            attempt_id="b",
            input_tokens=20,
            output_tokens=5,
            cache_write_tokens=2,
        )
    )
    third = normalize_usage(
        _complete_record(
            attempt_id="c",
            input_tokens=10,
            output_tokens=1,
            cache_read_tokens=4,
        )
    )

    flat = sum_normalized_usages([first, second, third])
    nested = sum_normalized_usages(
        [sum_normalized_usages([first, second]), third]
    )

    assert nested == flat
    assert flat.attempt_count == 3
    assert flat.cache_observed_count == 3
    assert flat.cache_hit_rate == pytest.approx(14 / 76)


def test_legacy_hand_built_usage_is_one_attempt_for_aggregation() -> None:
    legacy = NormalizedUsage(
        non_cached_input_tokens=30,
        cache_read_tokens=30,
    )

    combined = sum_normalized_usages([legacy])

    assert combined.attempt_count == 1
    assert combined.cache_observed_count == 1
    assert combined.cache_observed_input == 60
    assert combined.cache_observed_read == 30
    assert combined.observed_cache_hit_rate == pytest.approx(0.5)


def test_role_subsets_report_observation_and_attempt_counts() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="m")
    ledger.raw_usages.extend(
        [
            _complete_record(
                attempt_id="main-1",
                input_tokens=30,
                output_tokens=15,
                cache_read_tokens=30,
                role=UsageRole.MAIN_AGENT,
            ),
            _record(
                role=UsageRole.MAIN_AGENT,
                attempt_id="main-2",
                input_tokens=40,
                output_tokens=5,
                cache_read_tokens=None,
                cache_write_tokens=0,
            ),
            _complete_record(
                attempt_id="intent-1",
                input_tokens=20,
                output_tokens=2,
                role=UsageRole.TOOL_INTENT,
            ),
            _complete_record(
                attempt_id="f6-1",
                input_tokens=10,
                output_tokens=1,
                cache_read_tokens=5,
                role=UsageRole.TOOL_F6,
            ),
        ]
    )

    summary = ledger.summarize()

    main = summary.main_usage
    assert main.attempt_count == 2
    assert main.cache_observed_count == 1
    assert main.observed_cache_hit_rate == pytest.approx(0.5)
    assert main.cache_hit_rate is None

    intent = summary.overhead_usage_by_role[UsageRole.TOOL_INTENT]
    assert intent.attempt_count == 1
    assert intent.cache_observed_count == 1
    assert intent.observed_cache_hit_rate == 0.0

    f6 = summary.overhead_usage_by_role[UsageRole.TOOL_F6]
    assert f6.attempt_count == 1
    assert f6.cache_observed_count == 1
    assert f6.observed_cache_hit_rate == pytest.approx(5 / 15)


def test_summarize_is_idempotent_for_counts_events_and_costs() -> None:
    ledger = _overhead_ledger()

    first = ledger.summarize(_pricing())
    second = ledger.summarize(_pricing())

    assert first == second
    assert first.main_usage.attempt_count == 1
    assert first.total_overhead_usage.attempt_count == 4
    assert first.main_cost_usd == pytest.approx(0.00342)
    assert first.net_total_cost_usd == pytest.approx(0.00522)


# ---------------------------------------------------------------------------
# 7. C12 physical attempt merging (red regression for AC03)
# ---------------------------------------------------------------------------


def _flat_price() -> PricingTable:
    return PricingTable(
        [
            ModelPrice(
                model_id="model-a",
                input_per_1m=1.0,
                output_per_1m=1.0,
                cache_read_per_1m=1.0,
                cache_write_per_1m=1.0,
            )
        ]
    )


def test_duplicate_physical_attempt_is_counted_once() -> None:
    record = _record(
        role=UsageRole.MAIN_AGENT,
        attempt_id='["run-1","actor-main","req-1",1]',
        input_tokens=100,
        output_tokens=0,
        cache_read_tokens=0,
        cache_write_tokens=0,
    )
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    ledger.raw_usages.extend([record, record])

    summary = ledger.summarize(_flat_price())

    assert summary.main_usage.total_tokens == 100
    assert summary.main_usage.attempt_count == 1
    assert summary.main_cost_usd == pytest.approx(0.0001)


# ---------------------------------------------------------------------------
# 8. C12 auxiliary roles and four-host field projection (AC02/AC08)
# ---------------------------------------------------------------------------


def _meta(**overrides: object) -> AttemptMeta:
    values: dict[str, object] = {
        "run_id": "run-1",
        "actor_id": "actor-main",
        "request_id": "req-1",
        "attempt_no": 1,
        "role": UsageRole.MAIN_AGENT,
        "model_id": "model-a",
        "price_version": "v1",
        "revision": 1,
        "status": "ok",
        "source": "synthetic",
        "present": frozenset({"I", "R", "W", "O"}),
        "not_applicable": frozenset(),
        "latency_ms": None,
    }
    values.update(overrides)
    return AttemptMeta(**values)  # type: ignore[arg-type]


def _claude_payload(
    *,
    i: int = 60,
    r: int = 30,
    w: int = 10,
    o: int = 15,
    thinking: int | None = None,
) -> dict[str, object]:
    usage: dict[str, object] = {
        "input_tokens": i,
        "cache_read_input_tokens": r,
        "cache_creation_input_tokens": w,
        "output_tokens": o,
    }
    if thinking is not None:
        usage["thinking_tokens"] = thinking
    return {"message": {"usage": usage}}


def _codex_payload(
    *,
    i: int,
    r: int,
    w: int | None,
    o: int,
    reasoning: int | None = None,
    total: int | None = None,
) -> dict[str, object]:
    usage: dict[str, object] = {
        "input_tokens": i,
        "cached_input_tokens": r,
        "output_tokens": o,
    }
    if w is not None:
        usage["cache_write_input_tokens"] = w
    if reasoning is not None:
        usage["reasoning_output_tokens"] = reasoning
    if total is not None:
        usage["total_tokens"] = total
    return {"usage": usage}


def _opencode_payload(
    *,
    i: int = 60,
    r: int = 30,
    w: int | None = 10,
    o: int = 9,
    reasoning: int | None = 6,
) -> dict[str, object]:
    cache: dict[str, object] = {"read": r}
    if w is not None:
        cache["write"] = w
    tokens: dict[str, object] = {
        "input": i,
        "cache": cache,
        "output": o,
    }
    if reasoning is not None:
        tokens["reasoning"] = reasoning
    return {"data": {"tokens": tokens}}


def _dsh_payload(
    *,
    i: int = 60,
    r: int = 30,
    w: int = 10,
    o: int = 15,
    reasoning: int | None = None,
    total: int | None = None,
    origin: str | None = None,
) -> dict[str, object]:
    usage: dict[str, object] = {
        "inputTokens": i,
        "cacheReadTokens": r,
        "cacheWriteTokens": w,
        "outputTokens": o,
    }
    if reasoning is not None:
        usage["reasoningTokens"] = reasoning
    if total is not None:
        usage["totalTokens"] = total
    payload: dict[str, object] = {"data": {"usage": usage}}
    if origin is not None:
        payload["origin"] = origin
    return payload


def test_auxiliary_roles_are_independent_non_main_items() -> None:
    assert UsageRole.SUBAGENT.value == "subagent"
    assert UsageRole.TITLE.value == "title"
    assert UsageRole.COMPACTION.value == "compaction"
    for role in (
        UsageRole.SUBAGENT,
        UsageRole.TITLE,
        UsageRole.COMPACTION,
    ):
        assert role.is_host_task_role is True
        assert role.is_tool_overhead is False

    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    for role in (UsageRole.SUBAGENT, UsageRole.TITLE, UsageRole.COMPACTION):
        meta = _meta(
            role=role,
            actor_id=f"actor-{role.value}",
            request_id=f"req-{role.value}",
        )
        assert (
            ingest_attempt(
                ledger,
                host="dsh",
                version="0.2.3-alpha.3",
                payload=_dsh_payload(origin=role.value),
                meta=meta,
            )
            == "inserted"
        )

    summary = ledger.summarize(_flat_price())
    # Host auxiliary roles fold into M and host_usage_by_role, never overhead S,
    # while has_primary_attempt stays False without MAIN_AGENT.
    assert summary.has_primary_attempt is False
    assert summary.main_attempt_count == 0
    assert summary.main_usage.total_tokens == 3 * 115
    assert summary.main_usage.usage_known is True
    assert set(summary.host_usage_by_role) == {
        UsageRole.SUBAGENT,
        UsageRole.TITLE,
        UsageRole.COMPACTION,
    }
    assert summary.overhead_usage_by_role == {}
    assert summary.total_overhead_usage.total_tokens == 0
    assert summary.main_cost_usd is None
    assert summary.net_total_cost_usd is None


@pytest.mark.parametrize(
    ("host", "version", "payload", "present"),
    [
        (
            "claude",
            "2.1.335.0",
            _claude_payload(thinking=6),
            frozenset({"I", "R", "W", "O"}),
        ),
        (
            "codex",
            "0.160.0",
            _codex_payload(i=100, r=30, w=10, o=15),
            frozenset({"I", "R", "W", "O"}),
        ),
        (
            "opencode",
            "2.1.2",
            _opencode_payload(),
            frozenset({"I", "R", "W", "O", "T"}),
        ),
        (
            "dsh",
            "0.2.3-alpha.3",
            _dsh_payload(reasoning=6),
            frozenset({"I", "R", "W", "O", "T"}),
        ),
    ],
)
def test_four_hosts_project_sixty_thirty_ten_fifteen(
    host: str,
    version: str,
    payload: dict[str, object],
    present: frozenset[str],
) -> None:
    meta = _meta(request_id=f"{host}-req", present=present)
    record = parse_attempt(
        host=host, version=version, payload=payload, meta=meta
    )
    usage = normalize_usage(record)

    assert usage.usage_known is True
    assert usage.non_cached_input_tokens == 60
    assert usage.cache_read_tokens == 30
    assert usage.cache_write_tokens == 10
    assert usage.output_tokens == 15
    assert usage.total_tokens == 115
    assert usage.cache_hit_rate == pytest.approx(0.30)
    assert record.attempt_id == make_attempt_id(
        "run-1", "actor-main", f"{host}-req", 1
    )


def test_opencode_folds_reasoning_into_output_once() -> None:
    record = parse_attempt(
        host="opencode",
        version="2.1.2",
        payload=_opencode_payload(o=9, reasoning=6),
        meta=_meta(present=frozenset({"I", "R", "W", "O", "T"})),
    )
    usage = normalize_usage(record)

    assert record.output_tokens == 15
    assert usage.output_tokens == 15
    assert usage.total_tokens == 115


def test_codex_inclusive_input_and_reasoning_do_not_double_count() -> None:
    record = parse_attempt(
        host="codex",
        version="0.171.0",
        payload=_codex_payload(
            i=100, r=40, w=60, o=10, reasoning=5, total=110
        ),
        meta=_meta(present=frozenset({"I", "R", "W", "O", "T"})),
    )
    usage = normalize_usage(record)

    assert record.input_includes_cache is True
    assert usage.non_cached_input_tokens == 0
    assert usage.cache_read_tokens == 40
    assert usage.cache_write_tokens == 60
    assert usage.output_tokens == 10
    assert usage.total_tokens == 110


def test_claude_cache_creation_breakdown_checks_write_total() -> None:
    payload = _claude_payload(w=10)
    usage = payload["message"]  # type: ignore[assignment]
    usage_columns = usage["usage"]  # type: ignore[index]
    usage_columns["cache_creation"] = {
        "ephemeral_5m_input_tokens": 4,
        "ephemeral_1h_input_tokens": 6,
    }
    record = parse_attempt(
        host="claude",
        version="2.1.335.0",
        payload=payload,
        meta=_meta(),
    )
    assert record.cache_write_tokens == 10

    usage_columns["cache_creation"] = {
        "ephemeral_5m_input_tokens": 4,
        "ephemeral_1h_input_tokens": 7,
    }
    with pytest.raises(ValueError, match="cache_write_detail_mismatch"):
        parse_attempt(
            host="claude",
            version="2.1.335.0",
            payload=payload,
            meta=_meta(),
        )


def test_host_totals_and_reasoning_cannot_exceed_components() -> None:
    with pytest.raises(ValueError, match="reasoning_exceeds_output"):
        parse_attempt(
            host="codex",
            version="0.171.0",
            payload=_codex_payload(
                i=100, r=0, w=0, o=10, reasoning=11
            ),
            meta=_meta(present=frozenset({"I", "R", "W", "O", "T"})),
        )
    with pytest.raises(ValueError, match="total_tokens_mismatch"):
        parse_attempt(
            host="codex",
            version="0.171.0",
            payload=_codex_payload(
                i=100, r=0, w=0, o=10, total=120
            ),
            meta=_meta(),
        )
    with pytest.raises(ValueError, match="total_tokens_mismatch"):
        parse_attempt(
            host="dsh",
            version="0.2.3-alpha.3",
            payload=_dsh_payload(total=999),
            meta=_meta(),
        )


# ---------------------------------------------------------------------------
# 9. C12 physical attempt merge and revision ordering (AC03)
# ---------------------------------------------------------------------------


def _complete_attempt(
    *,
    attempt_id: str | None = None,
    run_id: str = "run-1",
    actor_id: str = "actor-main",
    request_id: str = "req-1",
    attempt_no: int = 1,
    role: UsageRole = UsageRole.MAIN_AGENT,
    model_id: str = "model-a",
    input_tokens: int = 100,
    output_tokens: int = 0,
) -> RawUsageRecord:
    return _record(
        role=role,
        model_id=model_id,
        attempt_id=(
            attempt_id
            if attempt_id is not None
            else make_attempt_id(run_id, actor_id, request_id, attempt_no)
        ),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_tokens=0,
        cache_write_tokens=0,
    )


def test_record_usage_revision_order_conflicts_and_retries() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    attempt_id = make_attempt_id("run-x", "actor-x", "req-x", 1)
    first = _complete_attempt(attempt_id=attempt_id, input_tokens=100)

    assert ledger.record_usage(first, revision=2) == "inserted"
    earlier = replace(first, input_tokens=200)
    assert ledger.record_usage(earlier, revision=1) == "stale"
    assert ledger.summarize(_flat_price()).main_usage.total_tokens == 100

    with pytest.raises(ValueError, match="attempt_revision_conflict"):
        ledger.record_usage(earlier, revision=2)

    newer = replace(first, input_tokens=150)
    assert ledger.record_usage(newer, revision=3) == "updated"
    assert ledger.record_usage(newer, revision=3) == "duplicate"
    summary = ledger.summarize(_flat_price())
    assert summary.main_usage.total_tokens == 150
    assert summary.main_usage.attempt_count == 1


def test_true_retry_counts_even_with_equal_usage() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    first = _complete_attempt(request_id="req-retry", attempt_no=1)
    retry = _complete_attempt(request_id="req-retry", attempt_no=2)

    assert ledger.record_usage(first, revision=1) == "inserted"
    assert ledger.record_usage(retry, revision=1) == "inserted"

    summary = ledger.summarize(_flat_price())
    assert summary.main_usage.total_tokens == 200
    assert summary.main_usage.attempt_count == 2
    assert summary.main_cost_usd == pytest.approx(0.0002)


def test_record_usage_rejects_valueless_downgrade() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    complete = _complete_attempt()
    assert ledger.record_usage(complete, revision=0) == "inserted"

    valueless = replace(
        complete,
        input_tokens=None,
        output_tokens=None,
        cache_read_tokens=None,
        cache_write_tokens=None,
    )
    with pytest.raises(ValueError, match="attempt_downgrade"):
        ledger.record_usage(valueless, revision=1)


def test_record_usage_rejects_role_and_model_reuse_of_one_attempt() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    complete = _complete_attempt()
    assert ledger.record_usage(complete, revision=1) == "inserted"

    with pytest.raises(ValueError, match="attempt_role_conflict"):
        ledger.record_usage(
            replace(complete, role=UsageRole.TOOL_INTENT), revision=2
        )
    with pytest.raises(ValueError, match="attempt_model_conflict"):
        ledger.record_usage(
            replace(complete, model_id="model-other"), revision=2
        )


@pytest.mark.parametrize(
    ("attempt_id", "code"),
    [
        ("", "attempt_id_empty"),
        ('"not-a-list"', "attempt_id_not_json"),
        ('["run","actor","req"]', "attempt_id_not_json"),
        ('["run","","req",1]', "attempt_id_component"),
        ('["run","actor","req",0]', "attempt_no_invalid"),
    ],
)
def test_record_usage_validates_attempt_key(
    attempt_id: str, code: str
) -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    with pytest.raises(ValueError, match=code):
        ledger.record_usage(
            _complete_attempt(attempt_id=attempt_id), revision=1
        )


def test_record_usage_rejects_negative_revision() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    with pytest.raises(ValueError, match="attempt_revision_invalid"):
        ledger.record_usage(_complete_attempt(), revision=-1)


def test_legacy_entries_are_revision_zero_and_append_cannot_bypass() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    legacy = _complete_attempt()
    ledger.raw_usages.append(legacy)

    assert ledger.record_usage(legacy, revision=0) == "duplicate"
    updated = replace(legacy, input_tokens=150)
    assert ledger.record_usage(updated, revision=1) == "updated"
    assert len(ledger.raw_usages) == 1
    assert ledger.summarize(_flat_price()).main_usage.total_tokens == 150

    conflicting = TrajectoryLedger(
        task_id="t2", harness="h", model_id="model-a"
    )
    conflicting.raw_usages.extend([legacy, replace(legacy, input_tokens=200)])
    with pytest.raises(ValueError, match="attempt_conflict"):
        conflicting.summarize(_flat_price())


def test_identical_appended_attempts_fold() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    record = _complete_attempt()
    ledger.raw_usages.extend([record, record])

    summary = ledger.summarize(_flat_price())
    assert summary.main_usage.total_tokens == 100
    assert summary.main_usage.attempt_count == 1


# ---------------------------------------------------------------------------
# 10. C12 ingest: duplicates, cumulative snapshots, isolation, evidence
# ---------------------------------------------------------------------------


def test_ingest_duplicate_projection_crosschecks_and_retry_counts() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    payload = _codex_payload(i=100, r=0, w=0, o=0)
    meta = _meta(request_id="req-retry")

    assert (
        ingest_attempt(
            ledger,
            host="codex",
            version="0.171.0",
            payload=payload,
            meta=meta,
        )
        == "inserted"
    )
    assert (
        ingest_attempt(
            ledger,
            host="codex",
            version="0.171.0",
            payload=payload,
            meta=meta,
        )
        == "crosscheck"
    )
    retry = replace(meta, attempt_no=2)
    assert (
        ingest_attempt(
            ledger,
            host="codex",
            version="0.171.0",
            payload=payload,
            meta=retry,
        )
        == "inserted"
    )

    summary = ledger.summarize(_flat_price())
    assert summary.main_usage.total_tokens == 200
    assert summary.main_usage.attempt_count == 2
    assert summary.main_cost_usd == pytest.approx(0.0002)
    assert ledger.usage_issues == []


def test_repeated_ingest_of_same_fact_does_not_repeat_facts_or_cost() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    payload = _claude_payload()
    meta = _meta()

    ingest_attempt(
        ledger, host="claude", version="2.1.335.0", payload=payload, meta=meta
    )
    ingest_attempt(
        ledger, host="claude", version="2.1.335.0", payload=payload, meta=meta
    )

    first = ledger.summarize(_flat_price())
    second = ledger.summarize(_flat_price())
    assert first == second
    assert len(ledger.raw_usages) == 1
    assert first.main_usage.attempt_count == 1
    assert first.main_cost_usd == pytest.approx(115 / 1_000_000)


def test_cumulative_snapshot_does_not_double_count_and_marks_reset() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    meta = _meta(request_id="req-snap")

    assert (
        ingest_attempt(
            ledger,
            host="dsh",
            version="0.2.3-alpha.3",
            payload=_dsh_payload(),
            meta=meta,
        )
        == "inserted"
    )

    reset_payload = _dsh_payload(i=20, r=10, w=0, o=5)
    reset_payload["cumulative"] = True
    assert (
        ingest_attempt(
            ledger,
            host="dsh",
            version="0.2.3-alpha.3",
            payload=reset_payload,
            meta=replace(meta, revision=2),
        )
        == "crosscheck"
    )
    assert ("req-snap", "snapshot_reset") in ledger.usage_issues
    attempt_id = make_attempt_id("run-1", "actor-main", "req-snap", 1)
    assert ledger.attempt_details[attempt_id]["snapshot_reset"] is True

    growth_payload = _dsh_payload(i=70, r=30, w=10, o=20)
    growth_payload["cumulative"] = True
    assert (
        ingest_attempt(
            ledger,
            host="dsh",
            version="0.2.3-alpha.3",
            payload=growth_payload,
            meta=replace(meta, revision=3),
        )
        == "crosscheck"
    )
    assert (
        ledger.attempt_details[attempt_id]["cumulative_delta_tokens"] == 15
    )

    summary = ledger.summarize(_flat_price())
    assert summary.main_usage.total_tokens == 115
    assert summary.main_usage.attempt_count == 1


def test_ingest_isolates_unknown_version_without_billable_attempt() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    status = ingest_attempt(
        ledger,
        host="codex",
        version="9.9.9",
        payload=_codex_payload(i=100, r=0, w=0, o=10),
        meta=_meta(),
    )

    assert status == "invalid"
    assert ledger.raw_usages == []
    assert ledger.usage_issues == [("req-1", "unknown_host_version")]


def test_ingest_uses_source_sequence_when_request_id_is_missing() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    status = ingest_attempt(
        ledger,
        host="claude",
        version="2.1.335.0",
        payload=_claude_payload(),
        meta=_meta(request_id="", source="record-7"),
    )

    assert status == "invalid"
    assert ledger.raw_usages == []
    assert ledger.usage_issues == [("record-7", "missing_association_id")]


def test_ingest_rejects_capability_value_contradiction() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    status = ingest_attempt(
        ledger,
        host="codex",
        version="0.171.0",
        payload=_codex_payload(i=100, r=0, w=4, o=10),
        meta=_meta(
            present=frozenset({"I", "R", "O"}),
            not_applicable=frozenset({"W"}),
        ),
    )

    assert status == "invalid"
    assert ledger.raw_usages == []
    assert ledger.usage_issues == [("req-1", "capability_value_conflict")]


def test_ingest_rejects_presence_conflict_and_bad_latency() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    assert (
        ingest_attempt(
            ledger,
            host="claude",
            version="2.1.335.0",
            payload=_claude_payload(),
            meta=_meta(
                present=frozenset({"I", "R", "W", "O"}),
                not_applicable=frozenset({"W"}),
            ),
        )
        == "invalid"
    )
    assert ledger.usage_issues[-1] == ("req-1", "presence_conflict")

    assert (
        ingest_attempt(
            ledger,
            host="claude",
            version="2.1.335.0",
            payload=_claude_payload(),
            meta=_meta(latency_ms=float("nan")),
        )
        == "invalid"
    )
    assert ledger.usage_issues[-1] == ("req-1", "latency_invalid")
    assert ledger.raw_usages == []


def test_ingest_isolates_same_revision_conflict() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    meta = _meta()
    ingest_attempt(
        ledger,
        host="claude",
        version="2.1.335.0",
        payload=_claude_payload(),
        meta=meta,
    )
    status = ingest_attempt(
        ledger,
        host="claude",
        version="2.1.335.0",
        payload=_claude_payload(i=61),
        meta=meta,
    )

    assert status == "invalid"
    assert ledger.usage_issues == [("req-1", "attempt_revision_conflict")]
    assert ledger.summarize(_flat_price()).main_usage.total_tokens == 115


def test_ingest_keeps_evidence_without_raw_conversation() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    payload = _dsh_payload(origin="subagent", reasoning=6)
    payload["parent_id"] = "parent-actor"
    payload["cache_ttl_seconds"] = 300
    meta = _meta(
        actor_id="child-actor",
        request_id="req-child",
        role=UsageRole.SUBAGENT,
        present=frozenset({"I", "R", "W", "O", "T"}),
        latency_ms=12.5,
    )

    assert (
        ingest_attempt(
            ledger,
            host="dsh",
            version="0.2.3-alpha.3",
            payload=payload,
            meta=meta,
        )
        == "inserted"
    )
    details = ledger.attempt_details[
        make_attempt_id("run-1", "child-actor", "req-child", 1)
    ]
    assert details["reasoning_tokens"] == 6
    assert details["parent_id"] == "parent-actor"
    assert details["ttl_seconds"] == 300
    assert details["latency_ms"] == 12.5
    assert details["origin"] == "subagent"
    assert details["source"] == "synthetic"
    assert "messages" not in details
    assert "payload" not in details


def test_step_timings_do_not_fabricate_model_latency() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    ledger.step_timings.append(
        StepTimingRecord("step-1", "reply", 500.0, False)
    )
    ingest_attempt(
        ledger,
        host="claude",
        version="2.1.335.0",
        payload=_claude_payload(),
        meta=_meta(),
    )

    details = ledger.attempt_details[
        make_attempt_id("run-1", "actor-main", "req-1", 1)
    ]
    assert "latency_ms" not in details


def test_parent_and_child_with_same_model_stay_separate() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    parent_meta = _meta(actor_id="parent-actor", request_id="req-shared")
    child_meta = _meta(
        actor_id="child-actor",
        request_id="req-shared",
        role=UsageRole.SUBAGENT,
        present=frozenset({"I", "R", "W", "O", "T"}),
    )
    assert (
        ingest_attempt(
            ledger,
            host="claude",
            version="2.1.335.0",
            payload=_claude_payload(),
            meta=parent_meta,
        )
        == "inserted"
    )
    assert (
        ingest_attempt(
            ledger,
            host="claude",
            version="2.1.335.0",
            payload=_claude_payload(),
            meta=child_meta,
        )
        == "inserted"
    )

    summary = ledger.summarize(_flat_price())
    assert summary.has_primary_attempt is True
    assert summary.main_usage.total_tokens == 230
    assert summary.host_usage_by_role[UsageRole.MAIN_AGENT].total_tokens == 115
    assert summary.host_usage_by_role[UsageRole.SUBAGENT].total_tokens == 115
    assert UsageRole.SUBAGENT not in summary.overhead_usage_by_role
    assert UsageRole.TOOL_INTENT not in summary.overhead_usage_by_role
    assert summary.net_total_cost_usd == pytest.approx(230 / 1_000_000)


def test_new_auxiliary_usage_without_price_keeps_tokens_but_no_cost() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    meta = _meta(
        actor_id="child-actor",
        request_id="req-child",
        role=UsageRole.SUBAGENT,
    )
    ingest_attempt(
        ledger,
        host="dsh",
        version="0.2.3-alpha.3",
        payload=_dsh_payload(),
        meta=meta,
    )

    summary = ledger.summarize(PricingTable())
    assert summary.host_usage_by_role[UsageRole.SUBAGENT].total_tokens == 115
    assert summary.main_cost_usd is None
    assert summary.net_total_cost_usd is None


def test_opencode_missing_write_is_unknown_not_reported_zero() -> None:
    payload = _opencode_payload(w=None)
    record = parse_attempt(
        host="opencode",
        version="2.1.2",
        payload=payload,
        meta=_meta(present=frozenset({"I", "R", "O", "T"})),
    )
    usage = normalize_usage(record)

    assert record.cache_write_tokens is None
    assert usage.usage_known is False
    assert usage.attempt_count == 1

    payload["data"]["tokens"]["cache"]["write"] = 0  # type: ignore[index]
    explicit_zero = parse_attempt(
        host="opencode",
        version="2.1.2",
        payload=payload,
        meta=_meta(present=frozenset({"I", "R", "W", "O", "T"})),
    )
    zero_usage = normalize_usage(explicit_zero)
    assert zero_usage.usage_known is True
    assert zero_usage.cache_write_tokens == 0
    assert zero_usage.total_tokens == 105


def test_empty_response_keeps_unknown_physical_attempt() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    meta = _meta(
        request_id="req-empty",
        status="timeout",
        present=frozenset(),
    )

    assert (
        ingest_attempt(
            ledger,
            host="claude",
            version="2.1.335.0",
            payload={},
            meta=meta,
        )
        == "inserted"
    )
    summary = ledger.summarize(_flat_price())
    assert summary.main_usage.attempt_count == 1
    assert summary.main_usage.usage_known is False
    assert summary.main_usage.total_tokens == 0
    assert summary.unknown_usage_attempts == 1


def test_four_auxiliary_roles_keep_unknown_timeouts_separately() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    roles = (
        UsageRole.SUBAGENT,
        UsageRole.TITLE,
        UsageRole.COMPACTION,
        UsageRole.TOOL_F6,
    )
    for role in roles:
        attempt_id = make_attempt_id(
            "run-1", f"actor-{role.value}", f"req-{role.value}", 1
        )
        record = RawUsageRecord(
            role=role,
            model_id="model-a",
            attempt_id=attempt_id,
            status="timeout",
        )
        assert ledger.record_usage(record, revision=1) == "inserted"

    summary = ledger.summarize(_flat_price())
    assert set(summary.host_usage_by_role) == {
        UsageRole.SUBAGENT,
        UsageRole.TITLE,
        UsageRole.COMPACTION,
    }
    assert set(summary.overhead_usage_by_role) == {UsageRole.TOOL_F6}
    assert summary.unknown_usage_attempts == 4
    assert summary.main_usage.attempt_count == 3
    assert summary.main_usage.usage_known is False
    assert summary.total_overhead_usage.attempt_count == 1
    assert summary.total_overhead_usage.usage_known is False
    assert summary.total_overhead_usage.total_tokens == 0
    for role in (UsageRole.SUBAGENT, UsageRole.TITLE, UsageRole.COMPACTION):
        assert summary.host_usage_by_role[role].attempt_count == 1
        assert summary.host_usage_by_role[role].usage_known is False
    assert summary.overhead_usage_by_role[UsageRole.TOOL_F6].attempt_count == 1
    assert summary.overhead_usage_by_role[UsageRole.TOOL_F6].usage_known is False


def test_dsh_subagent_origin_cannot_impersonate_intent_verification() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    status = ingest_attempt(
        ledger,
        host="dsh",
        version="0.2.3-alpha.3",
        payload=_dsh_payload(origin="subagent"),
        meta=_meta(role=UsageRole.TOOL_INTENT),
    )

    assert status == "invalid"
    assert ledger.usage_issues == [("req-1", "role_origin_conflict")]
    assert ledger.raw_usages == []


def test_ledger_tail_fields_default_to_fresh_empty_containers() -> None:
    first = TrajectoryLedger(task_id="a", harness="h", model_id="m")
    second = TrajectoryLedger(task_id="b", harness="h", model_id="m")

    assert first.attempt_details == {}
    assert first.usage_issues == []
    first.attempt_details["key"] = {"source": "synthetic"}
    first.usage_issues.append(("req", "reason"))
    assert second.attempt_details == {}
    assert second.usage_issues == []


def test_isolated_input_and_unknown_attempt_are_distinguishable() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    assert (
        ingest_attempt(
            ledger,
            host="claude",
            version="0.0.0",
            payload={},
            meta=_meta(request_id="req-invalid"),
        )
        == "invalid"
    )
    assert (
        ingest_attempt(
            ledger,
            host="claude",
            version="2.1.335.0",
            payload={},
            meta=_meta(
                request_id="req-unknown",
                status="timeout",
                present=frozenset(),
            ),
        )
        == "inserted"
    )

    summary = ledger.summarize(_flat_price())
    assert ledger.usage_issues == [("req-invalid", "unknown_host_version")]
    assert summary.unknown_usage_attempts == 1
    assert summary.main_usage.attempt_count == 1
    assert len(ledger.raw_usages) == 1


def test_make_attempt_id_is_compact_utf8_json() -> None:
    assert (
        make_attempt_id("运行-1", "actor", "req-1", 1)
        == '["运行-1","actor","req-1",1]'
    )


def test_pending_attempt_is_updated_by_final_evidence() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    pending = _meta(
        request_id="req-semantic",
        status="unknown",
        present=frozenset(),
        revision=0,
    )
    assert (
        ingest_attempt(
            ledger,
            host="claude",
            version="2.1.335.0",
            payload={},
            meta=pending,
        )
        == "inserted"
    )
    assert ledger.summarize(_flat_price()).unknown_usage_attempts == 1

    final = replace(
        pending,
        role=UsageRole.MAIN_AGENT,
        status="ok",
        present=frozenset({"I", "R", "W", "O"}),
        revision=1,
        latency_ms=8.0,
    )
    assert (
        ingest_attempt(
            ledger,
            host="claude",
            version="2.1.335.0",
            payload=_claude_payload(),
            meta=final,
        )
        == "updated"
    )

    summary = ledger.summarize(_flat_price())
    assert len(ledger.raw_usages) == 1
    assert summary.main_usage.total_tokens == 115
    assert summary.main_usage.attempt_count == 1
    assert summary.unknown_usage_attempts == 0
    details = ledger.attempt_details[
        make_attempt_id("run-1", "actor-main", "req-semantic", 1)
    ]
    assert details["status"] == "ok"
    assert details["latency_ms"] == 8.0


def test_ingest_isolates_payload_exceeding_its_total() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    status = ingest_attempt(
        ledger,
        host="codex",
        version="0.171.0",
        payload=_codex_payload(i=100, r=0, w=0, o=10, total=999),
        meta=_meta(),
    )

    assert status == "invalid"
    assert ledger.usage_issues == [("req-1", "total_tokens_mismatch")]
    assert ledger.raw_usages == []


def test_canonical_append_with_another_role_model_or_value_is_rejected() -> None:
    record = _complete_attempt()
    cases = [
        (
            replace(record, role=UsageRole.TOOL_INTENT),
            "attempt_role_conflict",
        ),
        (
            replace(record, model_id="model-b"),
            "attempt_model_conflict",
        ),
        (
            replace(record, input_tokens=150),
            "attempt_conflict",
        ),
    ]
    for changed, code in cases:
        ledger = TrajectoryLedger(
            task_id="t", harness="h", model_id="model-a"
        )
        ledger.raw_usages.extend([record, changed])
        with pytest.raises(ValueError, match=code):
            ledger.summarize(_flat_price())


# ---------------------------------------------------------------------------
# T8-01: one canonical harness identity across metering entries
# ---------------------------------------------------------------------------

_ATTEMPT_ID = make_attempt_id("run-1", "actor-main", "req-1", 1)


def test_claude_code_alias_and_canonical_share_one_attempt() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    payload = _claude_payload()
    meta = _meta()

    assert (
        ingest_attempt(
            ledger,
            host="claude_code",
            version="2.1.335.0",
            payload=payload,
            meta=meta,
        )
        == "inserted"
    )
    assert (
        ingest_attempt(
            ledger,
            host="claude",
            version="2.1.335.0",
            payload=payload,
            meta=meta,
        )
        == "crosscheck"
    )

    assert ledger.usage_issues == []
    assert len(ledger.raw_usages) == 1
    assert ledger.raw_usages[0].attempt_id == _ATTEMPT_ID
    assert ledger.attempt_details[_ATTEMPT_ID]["host"] == "claude"
    summary = ledger.summarize(_flat_price())
    assert summary.main_usage.total_tokens == 115
    assert summary.main_usage.attempt_count == 1


def test_parse_attempt_accepts_confirmed_claude_code_alias() -> None:
    record = parse_attempt(
        host="claude_code",
        version="2.1.335.0",
        payload=_claude_payload(),
        meta=_meta(),
    )

    assert record.attempt_id == _ATTEMPT_ID
    assert normalize_usage(record).total_tokens == 115


def test_alias_never_relaxes_version_or_guesses_unknown_host() -> None:
    for host, version in (
        ("claude_code", "2.1.335"),
        ("claude_code", "2.1.335.1"),
        ("claude-code", "2.1.335.0"),
        ("Claude_Code", "2.1.335.0"),
    ):
        with pytest.raises(UsageInputError, match="unknown_host_version"):
            parse_attempt(
                host=host,
                version=version,
                payload=_claude_payload(),
                meta=_meta(),
            )


def test_aliased_wrong_version_is_isolated_without_a_billable_attempt() -> None:
    ledger = TrajectoryLedger(task_id="t", harness="h", model_id="model-a")
    status = ingest_attempt(
        ledger,
        host="claude_code",
        version="2.1.335.1",
        payload=_claude_payload(),
        meta=_meta(),
    )

    assert status == "invalid"
    assert ledger.usage_issues == [("req-1", "unknown_host_version")]
    assert ledger.raw_usages == []
    assert ledger.attempt_details == {}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("claude", "claude"),
        ("claude_code", "claude"),
        ("codex", "codex"),
        ("opencode", "opencode"),
        ("dsh", "dsh"),
        ("claude-code", None),
        ("Claude_Code", None),
        (" claude", None),
        ("", None),
        (None, None),
        (1, None),
    ],
)
def test_canonical_harness_name_maps_only_confirmed_identities(
    value: object, expected: str | None
) -> None:
    assert canonical_harness_name(value) == expected


@pytest.mark.parametrize(
    ("host", "version"),
    [
        ("claude", "2.1.335.0"),
        ("claude_code", "2.1.335.0"),
        ("codex", "0.160.0"),
        ("codex", "0.171.0"),
        ("opencode", "2.1.2"),
        ("dsh", "0.2.3-alpha.3"),
    ],
)
def test_supports_exact_locked_harness_versions(
    host: str, version: str
) -> None:
    assert supports_harness_version(host, version) is True


@pytest.mark.parametrize(
    ("host", "version"),
    [
        ("claude", "2.1.335"),
        ("claude_code", "2.1.335.1"),
        ("codex", "0.1600"),
        ("opencode", "2.1.20"),
        ("dsh", "0.2.3-alpha.30"),
        ("unknown", "2.1.335.0"),
        (None, "2.1.335.0"),
        ("claude", None),
        ("claude", 2.1),
    ],
)
def test_unsupported_hosts_and_versions_are_never_guessed(
    host: object, version: object
) -> None:
    assert supports_harness_version(host, version) is False


def test_treatment_timeout_falls_into_pass_to_fail_when_baseline_passes() -> None:
    # Robin Q3: experiment timeout / budget exhaustion / abandonment /
    # no-artifact is completed=True, passed=False and MUST enter PASS_TO_FAIL.
    baseline = [_summary("t1", passed=True, completed=True, main_tokens=500, main_cost=0.005)]
    treatment = [_summary("t1", passed=False, completed=True, main_tokens=600, main_cost=0.006)]
    report = compare_paired_runs(baseline, treatment)
    assert report.outcome_counts[PairOutcome.PASS_TO_FAIL] == 1
    assert report.outcome_counts[PairOutcome.INCOMPLETE] == 0
    assert report.valid_pair_count == 1
    assert report.objective_quality_pair_count == 1
    assert report.allocated_pair_count == 1
    assert report.gross_token_savings == -100

    # Infra fault (network outage / 429 / SIGKILL) stays completed=False -> INCOMPLETE.
    infra = [_summary("t1", passed=False, completed=False, main_tokens=50, main_cost=0.0005)]
    infra_report = compare_paired_runs(baseline, infra)
    assert infra_report.outcome_counts[PairOutcome.INCOMPLETE] == 1
    assert infra_report.outcome_counts[PairOutcome.PASS_TO_FAIL] == 0
    assert infra_report.valid_pair_count == 0
    assert infra_report.allocated_pair_count == 1
    assert infra_report.gross_token_savings == 450


def test_checklist_rubric_task_with_binary_completed_enters_four_cell() -> None:
    baseline = [
        _summary("r1", passed=False, completed=True, main_tokens=400, main_cost=0.004),
        _summary("r2", passed=True, completed=True, main_tokens=400, main_cost=0.004),
    ]
    treatment = [
        _summary("r1", passed=True, completed=True, main_tokens=300, main_cost=0.003),
        _summary("r2", passed=None, completed=True, main_tokens=200, main_cost=0.002),
    ]
    report = compare_paired_runs(baseline, treatment)
    assert report.outcome_counts[PairOutcome.FAIL_TO_PASS] == 1
    assert report.outcome_counts[PairOutcome.QUALITY_UNSCORED] == 1
    assert report.valid_pair_count == 1
    assert report.allocated_pair_count == 2
    assert report.gross_token_savings == 300


def test_compare_paired_runs_allocations_validation_and_missing_pairs() -> None:
    k1 = ("t1", "harness-a", "model-a", 0)
    k2 = ("t2", "harness-a", "model-a", 0)
    k3 = ("t3", "harness-a", "model-a", 0)
    baseline = [_summary("t1", passed=True, main_tokens=200, main_cost=0.002)]
    treatment = [
        _summary("t1", passed=True, main_tokens=150, main_cost=0.0015),
        _summary("t2", passed=True, main_tokens=100, main_cost=0.001),
    ]

    report = compare_paired_runs(
        baseline, treatment, allocations=[k1, k2, k3]
    )
    assert report.allocated_pair_count == 3
    assert report.valid_pair_count == 1
    assert report.outcome_counts[PairOutcome.BOTH_PASS] == 1
    assert report.outcome_counts[PairOutcome.MISSING_PAIR] == 2
    assert report.gross_token_savings is None
    assert report.known_pair_counts["gross_token"] == 1
    assert report.known_subset_savings["gross_token"] == 50

    with pytest.raises(ValueError, match="duplicate"):
        compare_paired_runs(baseline, treatment, allocations=[k1, k1])

    with pytest.raises(ValueError, match="unallocated"):
        compare_paired_runs(baseline, treatment, allocations=[k1])

    with pytest.raises(ValueError, match="allocation"):
        compare_paired_runs(
            baseline, treatment, allocations=[("bad-key",)]  # type: ignore[list-item]
        )


def test_title_only_trajectory_keeps_has_primary_attempt_false() -> None:
    ledger = TrajectoryLedger(task_id="t1", harness="dsh", model_id="model-a")
    assert (
        ingest_attempt(
            ledger,
            host="dsh",
            version="0.2.3-alpha.3",
            payload=_dsh_payload(origin="title"),
            meta=_meta(role=UsageRole.TITLE, actor_id="actor-title"),
        )
        == "inserted"
    )
    summary = ledger.summarize(_flat_price())
    assert summary.has_primary_attempt is False
    assert summary.main_attempt_count == 0
    assert summary.main_cost_usd is None
    assert summary.net_total_cost_usd is None
    assert summary.host_usage_by_role[UsageRole.TITLE].total_tokens == 115

    baseline = [_summary("t1", passed=True, main_tokens=200, main_cost=0.002)]
    report = compare_paired_runs(baseline, [summary])
    assert report.gross_token_savings is None
    assert report.known_pair_counts["gross_token"] == 0


def test_register_pending_attempt_tracks_lifecycle_and_dynamically_settles() -> None:
    from src.engine.modeling.metrics.provider_usage import (
        open_pending_attempts,
        register_pending_attempt,
    )

    ledger = TrajectoryLedger(task_id="t", harness="claude", model_id="model-a")
    pending_meta = _meta(
        request_id="req-m15",
        status="unknown",
        present=frozenset(),
        revision=0,
        lifecycle="pending",
        ttl_bucket="5m",
        prefix_hash="abc123",
        provider_request_id="prov-req-1",
        retry_of="prior-attempt",
        model_revision="model-a-202612",
        route="direct",
        started_at=100.0,
    )
    assert (
        register_pending_attempt(
            ledger,
            host="claude",
            version="2.1.335.0",
            meta=pending_meta,
        )
        == "inserted"
    )
    attempt_id = make_attempt_id("run-1", "actor-main", "req-m15", 1)
    assert ledger.usage_issues == []
    assert open_pending_attempts(ledger) == (attempt_id,)

    pending_summary = ledger.summarize(_flat_price())
    assert pending_summary.unknown_usage_attempts == 1
    assert pending_summary.main_usage.usage_known is False
    assert pending_summary.main_cost_usd is None
    assert pending_summary.net_total_cost_usd is None
    assert ledger.attempt_details[attempt_id]["lifecycle"] == "pending"
    assert ledger.attempt_details[attempt_id]["ttl_bucket"] == "5m"
    assert ledger.attempt_details[attempt_id]["prefix_hash"] == "abc123"

    terminal_meta = _meta(
        request_id="req-m15",
        status="ok",
        present=frozenset({"I", "R", "W", "O"}),
        revision=1,
        lifecycle="terminal",
        ended_at=105.0,
        latency_ms=8.0,
    )
    assert (
        ingest_attempt(
            ledger,
            host="claude",
            version="2.1.335.0",
            payload=_claude_payload(),
            meta=terminal_meta,
        )
        == "updated"
    )
    assert ledger.usage_issues == []
    assert open_pending_attempts(ledger) == ()

    settled_summary = ledger.summarize(_flat_price())
    assert settled_summary.unknown_usage_attempts == 0
    assert settled_summary.main_usage.usage_known is True
    assert settled_summary.main_usage.total_tokens == 115
    assert settled_summary.main_cost_usd is not None
    details = ledger.attempt_details[attempt_id]
    assert details["lifecycle"] == "terminal"
    assert details["terminal_status"] == "ok"
    assert details["ttl_bucket"] == "5m"
    assert details["prefix_hash"] == "abc123"
    assert details["provider_request_id"] == "prov-req-1"
    assert details["retry_of"] == "prior-attempt"
    assert details["model_revision"] == "model-a-202612"
    assert details["route"] == "direct"
    assert details["started_at"] == 100.0
    assert details["ended_at"] == 105.0


def test_pending_attempt_terminal_timeout_clears_open_pending_keeps_gap_visible() -> None:
    from src.engine.modeling.metrics.provider_usage import (
        open_pending_attempts,
        register_pending_attempt,
    )

    ledger = TrajectoryLedger(task_id="t", harness="claude", model_id="model-a")
    pending = _meta(
        request_id="req-timeout",
        status="unknown",
        present=frozenset(),
        revision=0,
        lifecycle="pending",
        ttl_bucket="1h",
        started_at=10.0,
    )
    assert (
        register_pending_attempt(
            ledger, host="claude", version="2.1.335.0", meta=pending
        )
        == "inserted"
    )
    attempt_id = make_attempt_id("run-1", "actor-main", "req-timeout", 1)
    assert open_pending_attempts(ledger) == (attempt_id,)

    terminal = _meta(
        request_id="req-timeout",
        status="timeout",
        present=frozenset(),
        revision=1,
        lifecycle="terminal",
        ended_at=20.0,
    )
    assert (
        ingest_attempt(
            ledger,
            host="claude",
            version="2.1.335.0",
            payload={},
            meta=terminal,
        )
        == "updated"
    )
    assert open_pending_attempts(ledger) == ()
    assert ledger.usage_issues == []
    summary = ledger.summarize(_flat_price())
    assert summary.unknown_usage_attempts == 1
    assert summary.main_cost_usd is None
    assert ledger.attempt_details[attempt_id]["lifecycle"] == "terminal"
    assert ledger.attempt_details[attempt_id]["terminal_status"] == "timeout"
    assert ledger.attempt_details[attempt_id]["ttl_bucket"] == "1h"


def test_attempt_meta_and_pending_registration_validation() -> None:
    from src.engine.modeling.metrics.provider_usage import (
        register_pending_attempt,
    )

    ledger = TrajectoryLedger(task_id="t", harness="claude", model_id="model-a")
    bad_cases = [
        ("lifecycle_invalid", _meta(present=frozenset(), status="unknown", lifecycle="bogus")),  # type: ignore[arg-type]
        ("lifecycle_status_conflict", _meta(status="ok", lifecycle="pending")),
        ("metadata_invalid", _meta(ttl_bucket="")),
        ("timestamp_invalid", _meta(started_at=-1.0)),
        ("timestamp_invalid", _meta(started_at=10.0, ended_at=5.0)),
    ]
    for code, bad_meta in bad_cases:
        with pytest.raises(UsageInputError, match=code):
            parse_attempt(
                host="claude",
                version="2.1.335.0",
                payload=_claude_payload(),
                meta=bad_meta,
            )

    bad_reg = _meta(
        request_id="req-bad-reg",
        status="ok",
        present=frozenset({"I", "R", "W", "O"}),
        revision=1,
        lifecycle="terminal",
    )
    assert (
        register_pending_attempt(
            ledger, host="claude", version="2.1.335.0", meta=bad_reg
        )
        == "invalid"
    )
    assert ledger.usage_issues


def test_attempt_sink_preserves_status_and_forwards_m15_fields() -> None:
    from src.engine.detection.redundancy.online_runtime import _AttemptSink

    emitted: list[dict[str, object]] = []
    sink = _AttemptSink(
        run_id="run-1", actor_id="actor-main", emit=lambda row: emitted.append(dict(row))
    )
    sink.begin_request("req-sink")
    aid = sink.next_id()
    sink(
        {
            "attempt_id": aid,
            "role": "provider",
            "status": "unknown",
            "revision": 0,
            "lifecycle": "pending",
            "ttl_bucket": "5m",
            "prefix_hash": "ph-1",
            "provider_request_id": "preq-1",
            "retry_of": "prev-1",
            "model_revision": "mrev-1",
            "route": "route-a",
            "started_at": 1.5,
        }
    )
    sink(
        {
            "attempt_id": aid,
            "role": "provider",
            "status": "ok",
            "revision": 1,
            "lifecycle": "terminal",
            "ended_at": 2.5,
            "input_tokens": 10,
            "output_tokens": 5,
        }
    )

    assert [row["status"] for row in emitted] == ["unknown", "ok"]
    assert emitted[0]["lifecycle"] == "pending"
    assert emitted[0]["ttl_bucket"] == "5m"
    assert emitted[0]["prefix_hash"] == "ph-1"
    assert emitted[0]["provider_request_id"] == "preq-1"
    assert emitted[0]["retry_of"] == "prev-1"
    assert emitted[0]["model_revision"] == "mrev-1"
    assert emitted[0]["route"] == "route-a"
    assert emitted[0]["started_at"] == 1.5
    assert emitted[1]["lifecycle"] == "terminal"
    assert emitted[1]["ended_at"] == 2.5


