import json
from pathlib import Path

import pytest

from src.harness.user_plugin.savings import (
    format_savings_report,
    record_savings_event,
    record_session_summary,
    summarize_savings,
    write_status_snapshot,
)
from src.harness.user_plugin.telemetry import SessionLedgerStore
from src.harness.user_plugin.usage import (
    diff_usage,
    estimate_cost_usd,
    extract_session_usage,
    resolve_model_price,
)


def _write_jsonl(path: Path, *rows: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _cursor_text_log(home: Path) -> Path:
    return _write_jsonl(
        home / ".cursor/projects/project/agent-transcripts/cursor-text/cursor-text.jsonl",
        {
            "role": "user",
            "message": {"content": [
                {"type": "text", "text": "你好abcde"},
                {"type": "tool_result", "text": "excluded from visible text"},
            ]},
        },
        {"role": "assistant", "message": {"content": [{"type": "text", "text": "漢字abcd"}]}},
    )


def test_antigravity_native_usage_and_price(tmp_path: Path) -> None:
    planner = {
        "type": "PLANNER_RESPONSE", "source": "MODEL", "status": "DONE", "step_index": 1,
        "model": "gemini-2.5-flash", "input_tokens": 100, "output_tokens": 30,
        "cache_read_tokens": 200,
    }
    path = _write_jsonl(
        tmp_path / ".gemini/antigravity-cli/brain/agy/.system_generated/logs/transcript.jsonl",
        {**planner, "input_tokens": 99},
        {"type": "USER_INPUT", "step_index": 0, "input_tokens": 1000},
        planner,
    )
    usage = extract_session_usage("Antigravity", "agy", search_root=tmp_path)
    assert usage.source_path == str(path)
    assert (usage.input_tokens, usage.cache_read_tokens, usage.output_tokens) == (100, 200, 30)
    assert usage.total_tokens == 330
    assert (usage.usage_coverage, usage.measurement_kind, usage.pricing_confidence) == (
        "full", "measured", "exact",
    )
    assert usage.to_dict()["per_model_usage"] == {
        "gemini-2.5-flash": {
            "input_tokens": 100, "cache_read_tokens": 200, "output_tokens": 30,
            "cache_write_tokens": 0, "reasoning_tokens": 0,
        },
    }
    usd, _ = estimate_cost_usd(
        usage.model, input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cache_read_tokens,
    )
    assert usd == pytest.approx((100 * 0.30 + 200 * 0.03 + 30 * 2.50) / 1_000_000)


def test_cursor_preserves_native_model_buckets(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "measured.jsonl",
        {"model": "gpt-5-mini", "usage": {"input_tokens": 20, "output_tokens": 3}},
        {"message": {"model_id": "claude-haiku-4-5", "usage": {"input_tokens": 5, "output_tokens": 2}}},
    )
    usage = extract_session_usage("cursor", "cursor-measured", log_path=path)
    assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (25, 5, 30)
    assert (usage.usage_coverage, usage.measurement_kind, usage.pricing_confidence) == (
        "full", "measured", "exact",
    )
    assert usage.model is None
    assert usage.per_model_usage == {
        "gpt-5-mini": {"input_tokens": 20, "output_tokens": 3},
        "claude-haiku-4-5": {"input_tokens": 5, "output_tokens": 2},
    }
    delta = diff_usage(usage, {"input_tokens": 20, "output_tokens": 3, "per_model_usage": {
        "gpt-5-mini": {"input_tokens": 20, "output_tokens": 3},
    }})
    assert delta.total_tokens == 7
    assert delta.per_model_usage == {"claude-haiku-4-5": {"input_tokens": 5, "output_tokens": 2}}


def test_cursor_text_usage_is_estimated_and_survives_differencing(tmp_path: Path) -> None:
    _cursor_text_log(tmp_path)
    usage = extract_session_usage("cursor", "cursor-text", search_root=tmp_path)
    assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (4, 3, 7)
    delta = diff_usage(usage, {"input_tokens": 1, "output_tokens": 1})
    payload = delta.to_dict()
    assert delta.total_tokens == 5
    assert payload["estimation_method"] == "transcript_text_conservative"
    assert payload["usage_coverage"] == "partial"
    assert payload["measurement_kind"] == payload["pricing_confidence"] == "estimated"


@pytest.mark.parametrize("host", ["antigravity", "cursor"])
def test_missing_native_usage_stays_unavailable(tmp_path: Path, host: str) -> None:
    snapshot = extract_session_usage(host, "absent", search_root=tmp_path)
    assert snapshot.usage_coverage == "missing"
    assert snapshot.measurement_kind == "unavailable"
    assert snapshot.total_tokens is None


@pytest.mark.parametrize("model", [
    "gemini-2.0-flash", "gemini-2.5-pro", "gemini/gemini-3-flash-preview",
    "models/gemini-3.1-pro-preview", "gemini-3.5-flash", "claude-haiku-4-5",
    "deepseek-flash", "gpt-4o-mini", "gpt-5-mini", "gpt-6-luna",
])
def test_gemini_and_cheap_judge_models_have_builtin_prices(model: str) -> None:
    price, source = resolve_model_price(model, allow_family_fallback=False)
    assert price is not None and source == "builtin"


@pytest.mark.parametrize(("aux_usage", "aux_tokens", "cost"), [
    ({"calls": 1, "total_tokens": 125, "cost_usd": 0.0005}, 125, 0.0005),
    ({"calls": 1, "total_tokens": 125, "cost_usd": None}, 125, None),
    ({"calls": 1, "total_tokens": 125, "cost_usd": 0.0, "cost_known": False}, 125, None),
    ({"calls": 1, "cost_usd": None}, 0, None),
    ({"calls": 0, "cost_usd": None}, 0, 0.0),
    ({"calls": 1, "total_tokens": 125, "model": "ollama", "cost_usd": 0.0}, 125, 0.0),
])
def test_judge_cost_coverage_preserves_net_tokens(
    tmp_path: Path, aux_usage: dict, aux_tokens: int, cost: float | None,
) -> None:
    gross = record_savings_event(
        tmp_path, host="antigravity", session_id="agy", tool_name="run_command",
        decision="BLOCK_PRE", est_saved_input_tokens=10000, main_model="gemini-2.5-flash",
    )
    SessionLedgerStore(tmp_path).upsert_session("agy", host="antigravity", aux_usage=aux_usage)
    summary = summarize_savings(tmp_path, session_id="agy")
    assert summary["aux_tokens"] == aux_tokens
    assert summary["net_saved_tokens"] == 10000 - aux_tokens
    assert summary["aux_cost_known"] is (cost is not None)
    assert summary["aux_cost_usd"] == cost
    if cost is None:
        assert summary["net_saved_usd"] is summary["net_saved_cny"] is None
        assert summary["by_session"]["agy"]["net_saved_usd"] is None
        assert "N/A" in record_session_summary(tmp_path, host="antigravity", session_id="agy")
        assert write_status_snapshot(tmp_path)["net_saved_usd"] is None
        assert "N/A" in format_savings_report(summary)
    else:
        assert summary["net_saved_usd"] == pytest.approx(gross["est_saved_usd"] - cost)


def test_unknown_judge_event_keeps_its_cost_unavailable(tmp_path: Path) -> None:
    record = record_savings_event(
        tmp_path, host="cursor", session_id="cursor", tool_name="judge", decision="NEUTRAL",
        reason_code="aux_usage_flush", aux_input_tokens=20, aux_output_tokens=3,
        aux_model="unpriced-cloud-judge",
    )
    assert record["aux_cost_known"] is False
    assert record["aux_cost_usd"] is record["net_saved_usd"] is None
    assert record["net_saved_tokens"] == -23
    report = format_savings_report(summarize_savings(tmp_path))
    assert "aux=23 tok (N/A)" in report


def test_savings_report_lists_all_hosts_and_labels_cursor_estimates(tmp_path: Path) -> None:
    log = _cursor_text_log(tmp_path)
    usage = extract_session_usage("cursor", "cursor-text", log_path=log)
    SessionLedgerStore(tmp_path).upsert_session(
        "cursor-text", host="cursor", baseline_usage=usage.to_dict(),
    )
    for host, session, model in (
        ("claude", "claude-run", "claude-sonnet-4-6"),
        ("codex", "codex-run", "gpt-5-mini"),
        ("dsh", "dsh-run", "deepseek-flash"),
        ("antigravity", "agy-run", "gemini-2.5-flash"),
        ("cursor", "cursor-text", None),
    ):
        record_savings_event(
            tmp_path, host=host, session_id=session, tool_name="read", decision="BLOCK_PRE",
            est_saved_input_tokens=100, main_model=model,
        )
    summary = summarize_savings(tmp_path)
    assert set(summary["by_host"]) == {"claude", "codex", "dsh", "antigravity", "cursor"}
    assert summary["net_saved_tokens"] == 500
    assert summary["aux_cost_known"] is True and summary["aux_cost_usd"] == 0.0
    assert summary["by_session"]["cursor-text"]["measurement_kind"] == "estimated"
    report = format_savings_report(summary)
    for host in summary["by_host"]:
        assert f"[{host}]" in report
    assert any("cursor-text [cursor]" in line and "estimated" in line for line in report.splitlines())


def test_antigravity_extract_session_usage_accepts_str_log_path(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "transcript.jsonl",
        {
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "status": "DONE",
            "step_index": 1,
            "model": "gemini-4-carbon",
            "input_tokens": 50,
            "output_tokens": 25,
            "cache_read_tokens": 10,
        },
    )
    usage = extract_session_usage("antigravity", "agy-str", log_path=str(path))
    assert usage.source_path == str(path)
    assert (usage.input_tokens, usage.output_tokens, usage.cache_read_tokens) == (50, 25, 10)
    assert usage.model == "gemini-4-carbon"


@pytest.mark.parametrize(
    ("model", "expected_source"),
    [
        ("gemini-4-neon", "builtin"),
        ("gemini-4-carbon", "builtin"),
        ("gemini-4-hydrogen", "builtin"),
        ("gpt-5.6-luna", "builtin"),
        ("gemini-4.1-neon-preview", "family_fallback"),
        ("gemini-4.2-carbon-exp", "family_fallback"),
        ("gemini-4.0-hydrogen-fast", "family_fallback"),
        ("gpt-6.5-preview", "family_fallback"),
    ],
)
def test_gemini4_and_gpt6_pricing_resolution(model: str, expected_source: str) -> None:
    price, source = resolve_model_price(model)
    assert price is not None
    assert source == expected_source
