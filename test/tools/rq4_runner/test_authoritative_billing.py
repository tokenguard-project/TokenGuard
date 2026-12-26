"""Unit tests for tools/rq4-runner/authoritative_billing.py."""

from __future__ import annotations

import atexit
import copy
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

from src.engine.modeling.metrics.rq4_accounting import ModelPrice, PricingTable

ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = ROOT / "tools" / "rq4-runner" / "authoritative_billing.py"
_EXTERNAL_REGISTRY_PRICING_DIR = ROOT.parents[1] / "registry" / "pricing"
_REQUIRED_PRICING_FILES = (
    "pricing_v1.json",
    "pricing_v2_ds_public_peak.json",
    "pricing_v2_ds_public_offpeak.json",
)


def _ensure_pricing_dir() -> Path:
    """Use external frozen registry pricing dir if present, else a local fixture."""
    if all(
        (_EXTERNAL_REGISTRY_PRICING_DIR / name).is_file()
        for name in _REQUIRED_PRICING_FILES
    ):
        return _EXTERNAL_REGISTRY_PRICING_DIR

    fixture_dir = Path(tempfile.mkdtemp(prefix="rq4_pricing_fixture_"))
    atexit.register(shutil.rmtree, fixture_dir, True)
    shared_non_ds = {
        "Kndy666/CoACT": {
            "input_per_1m": 0.05,
            "cache_read_per_1m": 0.025,
            "cache_write_per_1m": 0.0,
            "output_per_1m": 0.15,
        },
        "gpt-6.3-astra": {
            "input_per_1m": 2.0,
            "cache_read_per_1m": 0.5,
            "cache_write_per_1m": 0.0,
            "output_per_1m": 8.0,
        },
    }
    fixtures = {
        "pricing_v1.json": {
            "price_version": "v1",
            "models": {
                "deepseek-chat": {
                    "input_per_1m": 0.28,
                    "cache_read_per_1m": 0.028,
                    "cache_write_per_1m": 0.0,
                    "output_per_1m": 0.42,
                },
                "deepseek-flash": {
                    "input_per_1m": 0.28,
                    "cache_read_per_1m": 0.028,
                    "cache_write_per_1m": 0.0,
                    "output_per_1m": 0.42,
                },
                **shared_non_ds,
            },
        },
        "pricing_v2_ds_public_peak.json": {
            "price_version": "v2_ds_public_peak",
            "models": {
                "deepseek-chat": {
                    "input_per_1m": 0.30,
                    "cache_read_per_1m": 0.006,
                    "cache_write_per_1m": 0.0,
                    "output_per_1m": 1.20,
                },
                "deepseek-flash": {
                    "input_per_1m": 0.30,
                    "cache_read_per_1m": 0.006,
                    "cache_write_per_1m": 0.0,
                    "output_per_1m": 1.20,
                },
                **shared_non_ds,
            },
        },
        "pricing_v2_ds_public_offpeak.json": {
            "price_version": "v2_ds_public_offpeak",
            "models": {
                "deepseek-chat": {
                    "input_per_1m": 0.15,
                    "cache_read_per_1m": 0.003,
                    "cache_write_per_1m": 0.0,
                    "output_per_1m": 0.60,
                },
                "deepseek-flash": {
                    "input_per_1m": 0.15,
                    "cache_read_per_1m": 0.003,
                    "cache_write_per_1m": 0.0,
                    "output_per_1m": 0.60,
                },
                **shared_non_ds,
            },
        },
    }
    for filename, payload in fixtures.items():
        (fixture_dir / filename).write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    return fixture_dir


REGISTRY_PRICING_DIR = _ensure_pricing_dir()


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "rq4_authoritative_billing", MODULE_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rq4_authoritative_billing"] = mod
    spec.loader.exec_module(mod)
    return mod


_MOD = _load_module()
_TABLES = _MOD.load_authoritative_pricing(REGISTRY_PRICING_DIR)


def _usage(**overrides: object) -> dict[str, object]:
    usage: dict[str, object] = {
        "input_tokens": 100,
        "output_tokens": 10,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "input_includes_cache": False,
        "read_applicable": True,
        "write_applicable": True,
    }
    usage.update(overrides)
    return usage


def _row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "attempt_id": ["run-1", "main", "req-1", 1],
        "role": "main_agent",
        "model_id": "deepseek-chat",
        "price_version": "v1",
        "revision": 1,
        "lifecycle": "terminal",
        "status": "ok",
        "usage": _usage(),
    }
    row.update(overrides)
    return row


def _proxy_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "attempt_id": "att_proxy_1",
        "usage_role": "main_agent",
        "model_id": "deepseek-chat",
        "revision": 1,
        "lifecycle": "terminal",
        "status": "completed",
        "billing_available": True,
        "input_includes_cache": False,
        "cache_miss_tokens": 100,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "completion_tokens": 10,
        "prompt_tokens": 100,
    }
    row.update(overrides)
    return row


def _compute(
    physical_rows: list[dict[str, object]],
    proxy_rows: list[dict[str, object]] | None = None,
    *,
    tables: dict[str, PricingTable] | None = None,
    host: str = "codex",
    require_gateway: bool = False,
) -> dict:
    return _MOD.compute_authoritative_billing_rows(
        physical_rows=physical_rows,
        proxy_rows=[] if proxy_rows is None else proxy_rows,
        pricing_tables=_TABLES if tables is None else tables,
        host=host,
        require_gateway=require_gateway,
    )


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_authoritative_billing_prices_same_usage_under_three_frozen_tables() -> None:
    assert set(_TABLES) == {"pricing_v1", "ds_peak", "ds_offpeak"}

    vector_row = _row(
        attempt_id=["run-1", "main", "req-vector", 1],
        model_id="deepseek-flash",
        usage=_usage(
            input_tokens=4073 + 108032,
            cache_read_tokens=108032,
            cache_write_tokens=0,
            output_tokens=14404,
            input_includes_cache=True,
        ),
    )
    result = _compute([vector_row])

    assert result["billing_complete"] is True
    assert result["usage_complete"] is True
    assert result["role_attribution_complete"] is True
    assert result["billing_source"] == "native_physical"
    assert result["physical_attempt_count"] == 1
    assert result["known_usage_attempt_count"] == 1
    assert result["unknown_usage_attempt_count"] == 0
    assert result["usage"] == {
        "non_cached_input_tokens": 4073,
        "cache_read_tokens": 108032,
        "cache_write_tokens": 0,
        "output_tokens": 14404,
        "total_tokens": 126509,
    }

    expected = {
        "pricing_v1": (0.010215016, "v1"),
        "ds_peak": (0.019154892, "v2_ds_public_peak"),
        "ds_offpeak": (0.009577446, "v2_ds_public_offpeak"),
    }
    for scenario, (expected_cost, expected_version) in expected.items():
        scenario_cost = result["costs"][scenario]
        assert scenario_cost["price_version"] == expected_version
        assert scenario_cost["pricing_complete"] is True
        assert scenario_cost["known_cost_usd"] == pytest.approx(expected_cost)
        assert scenario_cost["total_cost_usd"] == pytest.approx(expected_cost)
        assert scenario_cost["main_cost_usd"] == pytest.approx(expected_cost)
        assert scenario_cost["semantic_cost_usd"] == 0.0
        assert scenario_cost["external_aux_cost_usd"] == 0.0

    # Models whose rates are identical across all three frozen tables must
    # never be shifted by a global peak/off-peak multiplier.
    for model_id in ("Kndy666/CoACT", "gpt-6.3-astra"):
        model_row = _row(
            attempt_id=["run-1", "main", f"req-{model_id}", 1],
            model_id=model_id,
            usage=_usage(
                input_tokens=1000,
                cache_read_tokens=500,
                cache_write_tokens=0,
                output_tokens=100,
                input_includes_cache=False,
            ),
        )
        model_result = _compute([model_row])
        scenario_costs = {
            scenario: model_result["costs"][scenario]["known_cost_usd"]
            for scenario in ("pricing_v1", "ds_peak", "ds_offpeak")
        }
        assert all(
            model_result["costs"][scenario]["pricing_complete"] is True
            for scenario in ("pricing_v1", "ds_peak", "ds_offpeak")
        )
        assert scenario_costs["pricing_v1"] > 0.0
        assert scenario_costs["ds_peak"] == pytest.approx(
            scenario_costs["pricing_v1"]
        )
        assert scenario_costs["ds_offpeak"] == pytest.approx(
            scenario_costs["pricing_v1"]
        )
        for scenario in ("pricing_v1", "ds_peak", "ds_offpeak"):
            scenario_cost = model_result["costs"][scenario]
            assert scenario_cost["total_cost_usd"] == pytest.approx(
                scenario_cost["known_cost_usd"]
            )
            assert scenario_cost["main_cost_usd"] == pytest.approx(
                scenario_cost["known_cost_usd"]
            )


def test_authoritative_billing_preserves_four_mutually_exclusive_columns() -> None:
    inclusive_row = _row(
        attempt_id=["run-1", "main", "req-inclusive", 1],
        usage=_usage(
            input_tokens=1000,
            cache_read_tokens=400,
            cache_write_tokens=0,
            output_tokens=100,
            input_includes_cache=True,
        ),
    )
    split_row = _row(
        attempt_id=["run-1", "main", "req-split", 1],
        usage=_usage(
            input_tokens=600,
            cache_read_tokens=400,
            cache_write_tokens=200,
            output_tokens=100,
            input_includes_cache=False,
            write_applicable=True,
        ),
    )

    result = _compute([inclusive_row, split_row])

    assert result["usage"] == {
        "non_cached_input_tokens": 1200,
        "cache_read_tokens": 800,
        "cache_write_tokens": 200,
        "output_tokens": 200,
        "total_tokens": 2400,
    }
    assert sum(
        result["usage"][column]
        for column in (
            "non_cached_input_tokens",
            "cache_read_tokens",
            "cache_write_tokens",
            "output_tokens",
        )
    ) == result["usage"]["total_tokens"]
    assert result["main_bucket_M"]["total_tokens"] == 2400
    assert result["by_role"]["main_agent"]["total_tokens"] == 2400
    assert result["billing_complete"] is True
    assert result["usage_complete"] is True


def test_authoritative_billing_deduplicates_structured_and_json_attempt_ids() -> None:
    structured = _row(
        attempt_id=("run-1", "main", "req-dup", 1),
        usage=_usage(input_tokens=100, output_tokens=10),
    )
    json_string = _row(
        attempt_id='["run-1","main","req-dup",1]',
        usage=_usage(input_tokens=100, output_tokens=10),
    )

    result = _compute([structured, json_string])

    assert result["physical_attempt_count"] == 1
    assert result["known_usage_attempt_count"] == 1
    assert result["unknown_usage_attempt_count"] == 0
    assert result["open_pending_count"] == 0
    assert result["duplicate_count"] == 1
    assert result["conflicts"] == []
    assert result["billing_complete"] is True
    assert result["usage_complete"] is True
    assert result["usage"] == {
        "non_cached_input_tokens": 100,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "output_tokens": 10,
        "total_tokens": 110,
    }
    assert result["costs"]["pricing_v1"]["known_cost_usd"] == pytest.approx(
        0.0000322
    )


def test_authoritative_billing_rejects_same_revision_conflicts() -> None:
    base = _row(
        attempt_id=["run-1", "main", "req-conflict", 1],
        usage=_usage(input_tokens=100, output_tokens=10),
    )
    variants = [
        _row(
            attempt_id=["run-1", "main", "req-conflict", 1],
            usage=_usage(input_tokens=200, output_tokens=20),
        ),
        _row(
            attempt_id=["run-1", "main", "req-conflict", 1],
            model_id="deepseek-flash",
            usage=_usage(input_tokens=100, output_tokens=10),
        ),
        _row(
            attempt_id=["run-1", "main", "req-conflict", 1],
            role="subagent",
            usage=_usage(input_tokens=100, output_tokens=10),
        ),
    ]
    for conflicting in variants:
        result = _compute([copy.deepcopy(base), copy.deepcopy(conflicting)])

        assert len(result["conflicts"]) == 1
        conflict = result["conflicts"][0]
        assert conflict["attempt_id"] == '["run-1","main","req-conflict",1]'
        assert conflict["revision"] == 1
        assert conflict["reason"] == "same_revision_conflict"
        assert result["billing_complete"] is False
        assert result["usage_complete"] is False
        assert result["physical_attempt_count"] == 1
        assert result["known_usage_attempt_count"] == 0
        assert result["unknown_usage_attempt_count"] == 1
        assert result["duplicate_count"] == 0
        assert result["usage"]["total_tokens"] == 0
        for scenario_cost in result["costs"].values():
            assert scenario_cost["known_cost_usd"] == 0.0
            assert scenario_cost["total_cost_usd"] is None


def test_authoritative_billing_selects_highest_terminal_revision() -> None:
    revision_two = _row(
        attempt_id=["run-1", "main", "req-rev", 1],
        revision=2,
        usage=_usage(input_tokens=200, output_tokens=20),
    )
    revision_one = _row(
        attempt_id=["run-1", "main", "req-rev", 1],
        revision=1,
        usage=_usage(input_tokens=100, output_tokens=10),
    )

    result = _compute([revision_two, revision_one])

    assert result["physical_attempt_count"] == 1
    assert result["known_usage_attempt_count"] == 1
    assert result["duplicate_count"] == 0
    assert result["conflicts"] == []
    assert result["billing_complete"] is True
    assert result["usage_complete"] is True
    assert result["usage"] == {
        "non_cached_input_tokens": 200,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "output_tokens": 20,
        "total_tokens": 220,
    }
    assert result["costs"]["pricing_v1"]["known_cost_usd"] == pytest.approx(
        0.0000644
    )
    assert result["costs"]["pricing_v1"]["total_cost_usd"] == pytest.approx(
        0.0000644
    )


def test_authoritative_billing_preserves_distinct_retries() -> None:
    first = _row(
        attempt_id=["run-1", "main", "req-retry", 1],
        usage=_usage(input_tokens=100, output_tokens=10),
    )
    second = _row(
        attempt_id=["run-1", "main", "req-retry", 2],
        usage=_usage(input_tokens=100, output_tokens=10),
    )

    result = _compute([first, second])

    assert result["physical_attempt_count"] == 2
    assert result["known_usage_attempt_count"] == 2
    assert result["unknown_usage_attempt_count"] == 0
    assert result["duplicate_count"] == 0
    assert result["conflicts"] == []
    assert result["billing_complete"] is True
    assert result["usage"] == {
        "non_cached_input_tokens": 200,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "output_tokens": 20,
        "total_tokens": 220,
    }
    assert result["costs"]["pricing_v1"]["known_cost_usd"] == pytest.approx(
        0.0000644
    )


def test_authoritative_billing_missing_cache_is_unknown() -> None:
    missing_nested = _compute(
        [
            _row(
                attempt_id=["run-1", "main", "req-missing-cache", 1],
                usage=_usage(
                    input_tokens=100,
                    output_tokens=10,
                    cache_read_tokens=None,
                    cache_write_tokens=0,
                ),
            )
        ]
    )
    assert missing_nested["unknown_usage_attempt_count"] == 1
    assert missing_nested["known_usage_attempt_count"] == 0
    assert missing_nested["usage_complete"] is False
    assert missing_nested["billing_complete"] is False
    assert missing_nested["usage"]["total_tokens"] == 0
    assert any("missing_cache" in issue for issue in missing_nested["issues"])
    for scenario_cost in missing_nested["costs"].values():
        assert scenario_cost["total_cost_usd"] is None

    flat_missing = _compute(
        [
            {
                "attempt_id": "req-flat-missing",
                "usage_role": "main_agent",
                "model_id": "deepseek-chat",
                "revision": 1,
                "lifecycle": "terminal",
                "status": "completed",
                "input_includes_cache": False,
                "cache_miss_tokens": 100,
                "completion_tokens": 10,
                "cache_read_tokens": None,
                "cache_write_tokens": None,
            }
        ]
    )
    assert flat_missing["unknown_usage_attempt_count"] == 1
    assert flat_missing["usage_complete"] is False
    assert flat_missing["billing_complete"] is False
    assert any("missing_cache" in issue for issue in flat_missing["issues"])

    # raw_usage explicitly reporting 0 is a genuine observed zero.
    flat_genuine_zero = _compute(
        [
            {
                "attempt_id": "req-flat-zero",
                "usage_role": "main_agent",
                "model_id": "deepseek-chat",
                "revision": 1,
                "lifecycle": "terminal",
                "status": "completed",
                "input_includes_cache": False,
                "cache_miss_tokens": 100,
                "completion_tokens": 10,
                "cache_read_tokens": None,
                "cache_write_tokens": None,
                "raw_usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 10,
                    "prompt_cache_hit_tokens": 0,
                    "cache_creation_input_tokens": 0,
                },
            }
        ]
    )
    assert flat_genuine_zero["unknown_usage_attempt_count"] == 0
    assert flat_genuine_zero["known_usage_attempt_count"] == 1
    assert flat_genuine_zero["usage_complete"] is True
    assert flat_genuine_zero["billing_complete"] is True
    assert flat_genuine_zero["usage"] == {
        "non_cached_input_tokens": 100,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "output_tokens": 10,
        "total_tokens": 110,
    }


def test_authoritative_billing_rejects_boolean_and_negative_tokens() -> None:
    boolean_row = _row(
        attempt_id=["run-1", "main", "req-bool", 1],
        usage=_usage(input_tokens=True, output_tokens=10),
    )
    negative_row = _row(
        attempt_id=["run-1", "main", "req-negative", 1],
        usage=_usage(input_tokens=100, output_tokens=-1),
    )

    result = _compute([boolean_row, negative_row])

    assert result["physical_attempt_count"] == 2
    assert result["known_usage_attempt_count"] == 0
    assert result["unknown_usage_attempt_count"] == 2
    assert result["usage_complete"] is False
    assert result["billing_complete"] is False
    assert result["usage"]["total_tokens"] == 0
    assert any("input_tokens_not_integer" in issue for issue in result["issues"])
    assert any("output_tokens_negative" in issue for issue in result["issues"])
    for scenario_cost in result["costs"].values():
        assert scenario_cost["known_cost_usd"] == 0.0
        assert scenario_cost["total_cost_usd"] is None


def test_authoritative_billing_cache_exceeding_input_fails() -> None:
    result = _compute(
        [
            _row(
                attempt_id=["run-1", "main", "req-overdraw", 1],
                usage=_usage(
                    input_tokens=100,
                    cache_read_tokens=150,
                    cache_write_tokens=0,
                    output_tokens=10,
                    input_includes_cache=True,
                ),
            )
        ]
    )

    assert result["unknown_usage_attempt_count"] == 1
    assert result["known_usage_attempt_count"] == 0
    assert result["usage_complete"] is False
    assert result["billing_complete"] is False
    assert result["usage"]["total_tokens"] == 0
    assert any("cache_exceeds_input" in issue for issue in result["issues"])
    for scenario_cost in result["costs"].values():
        assert scenario_cost["known_cost_usd"] == 0.0
        assert scenario_cost["total_cost_usd"] is None


def test_authoritative_billing_keeps_billable_error_usage() -> None:
    error_row = _row(
        attempt_id=["run-1", "main", "req-error", 1],
        status="error",
        usage=_usage(input_tokens=100, output_tokens=10),
    )
    timeout_row = _row(
        attempt_id=["run-1", "main", "req-timeout", 1],
        status="timeout",
        usage=_usage(input_tokens=50, output_tokens=5),
    )

    result = _compute([error_row, timeout_row])

    assert result["known_usage_attempt_count"] == 2
    assert result["unknown_usage_attempt_count"] == 0
    assert result["billing_complete"] is True
    assert result["usage_complete"] is True
    assert result["usage"] == {
        "non_cached_input_tokens": 150,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "output_tokens": 15,
        "total_tokens": 165,
    }
    assert result["costs"]["pricing_v1"]["known_cost_usd"] == pytest.approx(
        0.0000483
    )
    assert result["costs"]["pricing_v1"]["main_cost_usd"] == pytest.approx(
        0.0000483
    )
    assert result["costs"]["pricing_v1"]["total_cost_usd"] == pytest.approx(
        0.0000483
    )


def test_authoritative_billing_open_pending_is_not_zero_cost() -> None:
    pending_only = _compute(
        [
            _row(
                attempt_id=["run-1", "main", "req-pending", 1],
                revision=0,
                lifecycle="pending",
                status="pending",
                usage=_usage(input_tokens=999, output_tokens=99),
            )
        ]
    )

    assert pending_only["physical_attempt_count"] == 1
    assert pending_only["open_pending_count"] == 1
    assert pending_only["known_usage_attempt_count"] == 0
    assert pending_only["unknown_usage_attempt_count"] == 0
    assert pending_only["billing_complete"] is False
    assert pending_only["usage_complete"] is False
    assert pending_only["usage"]["total_tokens"] == 0
    for scenario_cost in pending_only["costs"].values():
        assert scenario_cost["known_cost_usd"] == 0.0
        assert scenario_cost["total_cost_usd"] is None

    closed = _compute(
        [
            _row(
                attempt_id=["run-1", "main", "req-closed", 1],
                revision=0,
                lifecycle="pending",
                status="pending",
                usage=_usage(input_tokens=999, output_tokens=99),
            ),
            _row(
                attempt_id=["run-1", "main", "req-closed", 1],
                revision=1,
                lifecycle="terminal",
                status="ok",
                usage=_usage(input_tokens=100, output_tokens=10),
            ),
        ]
    )

    assert closed["open_pending_count"] == 0
    assert closed["physical_attempt_count"] == 1
    assert closed["known_usage_attempt_count"] == 1
    assert closed["billing_complete"] is True
    assert closed["usage_complete"] is True
    assert closed["usage"] == {
        "non_cached_input_tokens": 100,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "output_tokens": 10,
        "total_tokens": 110,
    }
    assert closed["costs"]["pricing_v1"]["total_cost_usd"] == pytest.approx(
        0.0000322
    )


def test_authoritative_billing_subagent_not_semantic() -> None:
    rows = [
        _row(
            attempt_id=["run-1", "subagent", "req-sub", 1],
            role="subagent",
            usage=_usage(input_tokens=10, output_tokens=1),
        ),
        _row(
            attempt_id=["run-1", "title", "req-title", 1],
            role="title",
            usage=_usage(input_tokens=20, output_tokens=2),
        ),
        _row(
            attempt_id=["run-1", "compaction", "req-comp", 1],
            role="compaction",
            usage=_usage(input_tokens=30, output_tokens=3),
        ),
        _row(
            attempt_id=["run-1", "tools", "req-intent", 1],
            role="tool_intent",
            usage=_usage(input_tokens=40, output_tokens=4),
        ),
    ]

    result = _compute(rows)

    assert result["billing_source"] == "native_physical"
    assert result["billing_complete"] is True
    assert result["role_attribution_complete"] is True
    assert result["main_bucket_M"]["attempt_count"] == 3
    assert result["main_bucket_M"]["non_cached_input_tokens"] == 60
    assert result["main_bucket_M"]["output_tokens"] == 6
    assert result["main_bucket_M"]["total_tokens"] == 66
    assert result["semantic_bucket"]["attempt_count"] == 1
    assert result["semantic_bucket"]["non_cached_input_tokens"] == 40
    assert result["semantic_bucket"]["output_tokens"] == 4
    assert result["semantic_bucket"]["total_tokens"] == 44
    assert result["aux_bucket_X"]["attempt_count"] == 0
    assert result["aux_bucket_X"]["total_tokens"] == 0
    assert result["by_role"]["subagent"]["total_tokens"] == 11
    assert result["by_role"]["title"]["total_tokens"] == 22
    assert result["by_role"]["compaction"]["total_tokens"] == 33
    assert "tool_intent" in result["by_role"]
    assert result["usage"]["total_tokens"] == 110


def test_authoritative_billing_proxy_cannot_discard_uncovered_native_usage() -> None:
    proxy_rows = [
        _proxy_row(
            attempt_id="att_covered",
            cache_miss_tokens=100,
            completion_tokens=10,
        )
    ]
    physical_rows = [
        _row(
            attempt_id=["run-1", "main", "native-uncovered", 1],
            usage=_usage(input_tokens=50, output_tokens=5),
        )
    ]

    result = _compute(
        physical_rows,
        proxy_rows,
        require_gateway=True,
    )

    assert result["billing_source"] == "gateway_proxy"
    assert result["billing_complete"] is False
    assert result["role_attribution_complete"] is False
    assert result["usage_complete"] is True
    assert result["physical_attempt_count"] == 2
    assert result["known_usage_attempt_count"] == 2
    assert result["unknown_usage_attempt_count"] == 0
    assert result["usage"] == {
        "non_cached_input_tokens": 150,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "output_tokens": 15,
        "total_tokens": 165,
    }
    assert result["main_bucket_M"]["attempt_count"] == 2
    assert any(
        "uncovered_native_host_usage" in issue
        for issue in result["issues"]
    )
    assert result["costs"]["pricing_v1"]["pricing_complete"] is True
    assert result["costs"]["pricing_v1"]["known_cost_usd"] == pytest.approx(
        0.0000483
    )
    for scenario_cost in result["costs"].values():
        assert scenario_cost["total_cost_usd"] is None


def test_authoritative_billing_proxy_and_native_aux_not_double_counted() -> None:
    physical_rows = [
        _row(
            attempt_id=["run-1", "main", "proxy:att_main", 1],
            provider_request_id="proxy:att_main",
            role="main_agent",
            model_id="deepseek-chat",
            usage=_usage(
                input_tokens=1100,
                cache_read_tokens=100,
                cache_write_tokens=0,
                output_tokens=10,
                input_includes_cache=True,
            ),
        ),
        _row(
            attempt_id=["run-1", "tools", "sem-1", 1],
            role="tool_intent",
            model_id="deepseek-chat",
            usage=_usage(
                input_tokens=50,
                cache_read_tokens=0,
                cache_write_tokens=0,
                output_tokens=5,
                input_includes_cache=False,
            ),
        ),
        _row(
            attempt_id=["run-1", "baseline", "coact-1", 1],
            role="baseline_coact",
            model_id="Kndy666/CoACT",
            usage=_usage(
                input_tokens=20,
                cache_read_tokens=10,
                cache_write_tokens=0,
                output_tokens=2,
                input_includes_cache=False,
            ),
        ),
    ]
    proxy_rows = [
        {
            "attempt_id": "att_main",
            "usage_role": "main_agent",
            "model_id": "deepseek-chat",
            "revision": 0,
            "lifecycle": "pending",
            "status": "pending",
        },
        {
            "attempt_id": "att_main",
            "usage_role": "main_agent",
            "model_id": "deepseek-chat",
            "revision": 1,
            "lifecycle": "terminal",
            "status": "completed",
            "billing_available": True,
            "input_includes_cache": True,
            "cache_miss_tokens": 1000,
            "cache_read_tokens": 100,
            "cache_write_tokens": 0,
            "completion_tokens": 10,
            "prompt_tokens": 1100,
        },
    ]

    result = _compute(
        physical_rows,
        proxy_rows,
        require_gateway=False,
    )

    assert result["billing_complete"] is True
    assert result["usage_complete"] is True
    assert result["role_attribution_complete"] is True
    assert result["billing_source"] == "gateway_proxy"
    assert result["physical_attempt_count"] == 3
    assert result["known_usage_attempt_count"] == 3
    assert result["unknown_usage_attempt_count"] == 0
    assert result["open_pending_count"] == 0
    assert result["duplicate_count"] == 1
    assert result["conflicts"] == []
    assert result["issues"] == []

    assert result["main_bucket_M"]["attempt_count"] == 1
    assert result["main_bucket_M"]["total_tokens"] == 1110
    assert result["semantic_bucket"]["attempt_count"] == 1
    assert result["semantic_bucket"]["total_tokens"] == 55
    assert result["aux_bucket_X"]["attempt_count"] == 1
    assert result["aux_bucket_X"]["total_tokens"] == 32
    assert result["usage"] == {
        "non_cached_input_tokens": 1070,
        "cache_read_tokens": 110,
        "cache_write_tokens": 0,
        "output_tokens": 17,
        "total_tokens": 1197,
    }

    v1 = result["costs"]["pricing_v1"]
    assert v1["pricing_complete"] is True
    assert v1["main_cost_usd"] == pytest.approx(0.000287)
    assert v1["semantic_cost_usd"] == pytest.approx(0.0000161)
    assert v1["external_aux_cost_usd"] == pytest.approx(0.00000155)
    assert v1["known_cost_usd"] == pytest.approx(0.00030465)
    assert v1["total_cost_usd"] == pytest.approx(0.00030465)
    for scenario_cost in result["costs"].values():
        assert scenario_cost["pricing_complete"] is True
        assert scenario_cost["known_cost_usd"] == pytest.approx(
            scenario_cost["main_cost_usd"]
            + scenario_cost["semantic_cost_usd"]
            + scenario_cost["external_aux_cost_usd"]
        )
        assert scenario_cost["total_cost_usd"] == pytest.approx(
            scenario_cost["known_cost_usd"]
        )


def test_authoritative_billing_never_falls_back_to_wrong_price_version() -> None:
    row = _row(
        attempt_id=["run-1", "main", "req-version", 1],
        model_id="deepseek-flash",
        price_version="v1",
        usage=_usage(
            input_tokens=1000,
            cache_read_tokens=500,
            cache_write_tokens=0,
            output_tokens=100,
            input_includes_cache=False,
        ),
    )
    v1_only = PricingTable(
        [
            ModelPrice(
                "deepseek-flash",
                0.28,
                0.42,
                0.028,
                0.0,
                price_version="v1",
            )
        ]
    )
    missing_exact_tables = {
        "pricing_v1": v1_only,
        "ds_peak": v1_only,
        "ds_offpeak": v1_only,
    }

    result = _compute([copy.deepcopy(row)], tables=missing_exact_tables)

    assert result["billing_complete"] is True
    assert result["costs"]["pricing_v1"]["pricing_complete"] is True
    assert result["costs"]["pricing_v1"]["known_cost_usd"] == pytest.approx(
        0.000336
    )
    assert result["costs"]["pricing_v1"]["total_cost_usd"] == pytest.approx(
        0.000336
    )
    for scenario in ("ds_peak", "ds_offpeak"):
        scenario_cost = result["costs"][scenario]
        assert scenario_cost["pricing_complete"] is False
        assert scenario_cost["known_cost_usd"] == 0.0
        assert scenario_cost["main_cost_usd"] == 0.0
        assert scenario_cost["total_cost_usd"] is None
        assert any(
            f"unpriced_attempt:{scenario}:" in issue
            for issue in result["issues"]
        )

    dual_tables = {
        "pricing_v1": PricingTable(
            [
                ModelPrice(
                    "deepseek-flash", 1.0, 2.0, 0.5, 0.0, price_version="v1"
                )
            ]
        ),
        "ds_peak": PricingTable(
            [
                ModelPrice(
                    "deepseek-flash", 1.0, 2.0, 0.5, 0.0, price_version="v1"
                ),
                ModelPrice(
                    "deepseek-flash",
                    10.0,
                    20.0,
                    5.0,
                    0.0,
                    price_version="v2_ds_public_peak",
                ),
            ]
        ),
        "ds_offpeak": PricingTable(
            [
                ModelPrice(
                    "deepseek-flash",
                    0.5,
                    1.0,
                    0.25,
                    0.0,
                    price_version="v2_ds_public_offpeak",
                )
            ]
        ),
    }
    exact_result = _compute([copy.deepcopy(row)], tables=dual_tables)
    peak = exact_result["costs"]["ds_peak"]
    assert peak["pricing_complete"] is True
    # Exact v2_ds_public_peak rates, never the row's declared v1 version.
    assert peak["known_cost_usd"] == pytest.approx(0.0145)
    assert peak["total_cost_usd"] == pytest.approx(0.0145)
    assert exact_result["costs"]["pricing_v1"]["known_cost_usd"] == pytest.approx(
        0.00145
    )


def test_authoritative_billing_is_read_only_and_deterministic(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "codex_full_r0_run-1"
    telemetry_dir = run_dir / "telemetry"
    telemetry_dir.mkdir(parents=True)
    metadata_path = telemetry_dir / "run_metadata.json"
    metadata_path.write_text(
        json.dumps({"host": "codex", "run_id": "run-1"}),
        encoding="utf-8",
    )
    physical_rows: list[dict[str, object]] = [
        _row(
            attempt_id=["run-1", "main", "proxy:att_run", 1],
            provider_request_id="proxy:att_run",
            model_id="deepseek-chat",
            usage=_usage(
                input_tokens=1100,
                cache_read_tokens=100,
                cache_write_tokens=0,
                output_tokens=10,
                input_includes_cache=True,
            ),
        ),
        _row(
            attempt_id=["run-1", "tools", "sem-run", 1],
            role="tool_intent",
            model_id="deepseek-chat",
            usage=_usage(
                input_tokens=50,
                cache_read_tokens=0,
                cache_write_tokens=0,
                output_tokens=5,
                input_includes_cache=False,
            ),
        ),
    ]
    proxy_rows: list[dict[str, object]] = [
        {
            "attempt_id": "att_run",
            "usage_role": "main_agent",
            "model_id": "deepseek-chat",
            "revision": 0,
            "lifecycle": "pending",
            "status": "pending",
        },
        {
            "attempt_id": "att_run",
            "usage_role": "main_agent",
            "model_id": "deepseek-chat",
            "revision": 1,
            "lifecycle": "terminal",
            "status": "completed",
            "billing_available": True,
            "input_includes_cache": True,
            "cache_miss_tokens": 1000,
            "cache_read_tokens": 100,
            "cache_write_tokens": 0,
            "completion_tokens": 10,
            "prompt_tokens": 1100,
        },
    ]
    physical_path = telemetry_dir / "physical_requests.jsonl"
    proxy_path = telemetry_dir / "proxy_physical_requests.jsonl"
    _write_jsonl(physical_path, physical_rows)
    _write_jsonl(proxy_path, proxy_rows)

    physical_snapshot = copy.deepcopy(physical_rows)
    proxy_snapshot = copy.deepcopy(proxy_rows)
    files_before = {
        path.relative_to(tmp_path).as_posix(): (
            path.read_bytes(),
            path.stat().st_mtime_ns,
        )
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    directories_before = sorted(
        path.relative_to(tmp_path).as_posix()
        for path in tmp_path.rglob("*")
        if path.is_dir()
    )

    first = _MOD.compute_authoritative_run_billing(
        run_dir,
        pricing_dir=REGISTRY_PRICING_DIR,
        require_gateway=False,
    )
    second = _MOD.compute_authoritative_run_billing(
        run_dir,
        pricing_dir=REGISTRY_PRICING_DIR,
        require_gateway=False,
    )

    assert first == second
    assert json.dumps(first, sort_keys=True) == json.dumps(
        second, sort_keys=True
    )
    assert first["billing_complete"] is True
    assert first["usage_complete"] is True
    assert first["role_attribution_complete"] is True
    assert first["billing_source"] == "gateway_proxy"
    assert first["duplicate_count"] == 1
    assert first["usage"] == {
        "non_cached_input_tokens": 1050,
        "cache_read_tokens": 100,
        "cache_write_tokens": 0,
        "output_tokens": 15,
        "total_tokens": 1165,
    }

    rows_first = _MOD.compute_authoritative_billing_rows(
        physical_rows=physical_rows,
        proxy_rows=proxy_rows,
        pricing_tables=_TABLES,
        host="codex",
        require_gateway=False,
    )
    rows_second = _MOD.compute_authoritative_billing_rows(
        physical_rows=physical_rows,
        proxy_rows=proxy_rows,
        pricing_tables=_TABLES,
        host="codex",
        require_gateway=False,
    )
    assert rows_first == rows_second
    assert rows_first == first

    assert physical_rows == physical_snapshot
    assert proxy_rows == proxy_snapshot
    files_after = {
        path.relative_to(tmp_path).as_posix(): (
            path.read_bytes(),
            path.stat().st_mtime_ns,
        )
        for path in tmp_path.rglob("*")
        if path.is_file()
    }
    directories_after = sorted(
        path.relative_to(tmp_path).as_posix()
        for path in tmp_path.rglob("*")
        if path.is_dir()
    )
    assert files_after == files_before
    assert directories_after == directories_before


def test_authoritative_billing_missing_attempt_identity_marks_incomplete() -> None:
    row = {
        "role": "main_agent",
        "model_id": "deepseek-chat",
        "price_version": "v1",
        "revision": 1,
        "lifecycle": "terminal",
        "status": "ok",
        "usage": _usage(),
    }

    result = _compute([row])

    assert result["physical_attempt_count"] == 0
    assert result["known_usage_attempt_count"] == 0
    assert result["unknown_usage_attempt_count"] == 0
    assert result["by_role"] == {}
    assert result["billing_complete"] is False
    assert result["usage_complete"] is False
    assert any(
        "missing_attempt_identity" in issue for issue in result["issues"]
    )
    for scenario_cost in result["costs"].values():
        assert scenario_cost["total_cost_usd"] is None


def test_authoritative_billing_excludes_blocked_provider_rows() -> None:
    physical_rows = [_row(usage=_usage(input_tokens=100, output_tokens=10))]
    proxy_rows = [
        {
            "attempt_id": "att_blocked",
            "usage_role": "main_agent",
            "model_id": None,
            "revision": 1,
            "lifecycle": "terminal",
            "status": "blocked_provider",
            "billing_available": False,
            "http_status": 403,
        }
    ]

    result = _compute(physical_rows, proxy_rows)

    assert result["billing_source"] == "native_physical"
    assert result["blocked_provider_count"] == 1
    assert result["physical_attempt_count"] == 1
    assert result["known_usage_attempt_count"] == 1
    assert result["unknown_usage_attempt_count"] == 0
    assert result["billing_complete"] is True
    assert result["usage_complete"] is True
    assert result["usage"]["total_tokens"] == 110
    assert result["costs"]["pricing_v1"]["total_cost_usd"] == pytest.approx(
        0.0000322
    )


def test_authoritative_billing_proxy_error_without_usage_is_incomplete() -> None:
    proxy_rows = [
        {
            "attempt_id": "att_error",
            "usage_role": "main_agent",
            "model_id": "deepseek-chat",
            "revision": 1,
            "lifecycle": "terminal",
            "status": "error",
            "billing_available": False,
            "input_includes_cache": True,
            "cache_miss_tokens": None,
            "cache_read_tokens": None,
            "cache_write_tokens": None,
            "completion_tokens": None,
            "prompt_tokens": None,
        }
    ]

    result = _compute([], proxy_rows, require_gateway=True)

    assert result["billing_source"] == "gateway_proxy"
    assert result["physical_attempt_count"] == 1
    assert result["known_usage_attempt_count"] == 0
    assert result["unknown_usage_attempt_count"] == 1
    assert result["usage_complete"] is False
    assert result["billing_complete"] is False
    assert result["usage"]["total_tokens"] == 0
    assert any("billing_unavailable" in issue for issue in result["issues"])
    for scenario_cost in result["costs"].values():
        assert scenario_cost["known_cost_usd"] == 0.0
        assert scenario_cost["total_cost_usd"] is None


def test_authoritative_billing_load_pricing_requires_all_files(
    tmp_path: Path,
) -> None:
    pricing_dir = tmp_path / "pricing"
    pricing_dir.mkdir()
    for filename in (
        "pricing_v1.json",
        "pricing_v2_ds_public_peak.json",
        "pricing_v2_ds_public_offpeak.json",
    ):
        shutil.copyfile(
            REGISTRY_PRICING_DIR / filename, pricing_dir / filename
        )

    loaded = _MOD.load_authoritative_pricing(pricing_dir)
    assert set(loaded) == {"pricing_v1", "ds_peak", "ds_offpeak"}

    (pricing_dir / "pricing_v2_ds_public_peak.json").unlink()
    with pytest.raises(FileNotFoundError):
        _MOD.load_authoritative_pricing(pricing_dir)
