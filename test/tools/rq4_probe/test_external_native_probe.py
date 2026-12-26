"""Unit tests for Stage 1 native external harness probe and CoACT 4B check (1B-2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
PROBE_DIR = REPO_ROOT / "tools" / "rq4-probe"
if str(PROBE_DIR) not in sys.path:
    sys.path.insert(0, str(PROBE_DIR))

import coact_4b_server_check  # noqa: E402
import external_native_harness_probe  # noqa: E402
import telemetry_proxy  # noqa: E402


def test_four_external_harnesses_and_primary_smoke_task_lock() -> None:
    specs = external_native_harness_probe.EXTERNAL_HARNESS_SPECS
    assert [s.baseline_id for s in specs] == [
        "more_with_less",
        "graphectory",
        "coact",
        "supervisor_agent",
    ]
    assert [s.native_harness for s in specs] == [
        "TRAE Agent",
        "SWE-agent",
        "mini-swe-agent",
        "Smolagents",
    ]
    # Primary smoke task must be #294 (never read-only #226!)
    assert external_native_harness_probe.PRIMARY_SMOKE_TASK_ID == "T0294_invertix-take-home"
    assert "226" not in external_native_harness_probe.PRIMARY_SMOKE_TASK_ID
    # Zero Claude models in any external harness config
    for s in specs:
        telemetry_proxy.assert_non_claude_target(s.default_model)
        if s.aux_model:
            telemetry_proxy.assert_non_claude_target(s.aux_model)


def test_coact_three_sample_quality_check_accepts_good_and_rejects_collapsed_or_lossy() -> None:
    def good_compressor(raw: str) -> str:
        kept = [
            ln
            for ln in raw.splitlines()
            if any(
                k in ln
                for k in (
                    "FAILED",
                    "File ",
                    "AssertionError",
                    "diff --git",
                    "@@",
                    "skip_events",
                    "src/rbtree.c:",
                )
            )
        ]
        return "\n".join(kept)

    ok = coact_4b_server_check.run_three_sample_quality_check(good_compressor)
    assert ok["passed"] is True
    assert ok["sample_count"] == 3

    # Repetition collapse (classic 4-bit quantization failure) must be rejected
    bad_repeat = coact_4b_server_check.run_three_sample_quality_check(
        lambda _raw: "error line 221 " * 20
    )
    assert bad_repeat["passed"] is False
    assert any(
        "repetition_or_gibberish_collapse" in r["errors"]
        for r in bad_repeat["results"]
    )

    # Dropping file paths / line numbers must be rejected
    bad_lossy = coact_4b_server_check.run_three_sample_quality_check(
        lambda _raw: "Some test failed somewhere in the repo."
    )
    assert bad_lossy["passed"] is False
    assert all(not r["passed"] for r in bad_lossy["results"])


def test_pricing_loader_rejects_zero_dollar_coact_4b(tmp_path: Path) -> None:
    bad_pricing = tmp_path / "pricing_bad.json"
    bad_pricing.write_text(
        json.dumps(
            {
                "models": {
                    "Kndy666/CoACT": {
                        "input_per_1m": 0.0,
                        "output_per_1m": 0.0,
                        "cache_read_per_1m": 0.0,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="strictly non-zero"):
        telemetry_proxy.load_pricing_table(bad_pricing)


def test_e_drive_cache_env_layout() -> None:
    env = external_native_harness_probe.build_e_drive_cache_env(Path(r"E:\rq4-experiments"))
    assert env["HF_HOME"] == r"E:\rq4-experiments\caches\huggingface"
    assert env["PIP_CACHE_DIR"] == r"E:\rq4-experiments\caches\pip"
    assert env["UV_CACHE_DIR"] == r"E:\rq4-experiments\caches\uv"
    assert env["npm_config_cache"] == r"E:\rq4-experiments\caches\npm"
    assert str(external_native_harness_probe.DEFAULT_PROBE_OUT_DIR) == (
        r"E:\rq4-experiments\probe\external_baselines"
    )
