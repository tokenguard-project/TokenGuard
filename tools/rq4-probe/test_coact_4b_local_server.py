"""Unit tests for tools/rq4-probe/coact_4b_local_server.py (P0-17/20, P1-11/12)."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

import pytest

PROBE_DIR = Path(__file__).resolve().parent
if str(PROBE_DIR) not in sys.path:
    sys.path.insert(0, str(PROBE_DIR))

import coact_4b_local_server  # noqa: E402


class _FakeCoactBackend:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        max_new_tokens: int = 1024,
        temperature: float = 0.0,
        enable_thinking: bool = False,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "messages": messages,
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "enable_thinking": enable_thinking,
            }
        )
        user_txt = str(messages[-1].get("content", "")) if messages else ""
        compressed = user_txt[: max(20, len(user_txt) // 4)] + "\n[kept key failure lines]"
        return {
            "text": compressed,
            "prompt_tokens": max(10, len(user_txt) // 4),
            "completion_tokens": max(5, len(compressed) // 4),
            "peak_vram_gib": 3.2,
        }

    def peak_vram_gib(self) -> float:
        return 3.2


def test_detect_repetition_or_gibberish() -> None:
    ok, reason = coact_4b_local_server.detect_repetition_or_gibberish(
        "FAILED tests/test_math.py::test_add - AssertionError: 2 != 3\nKeep line 42."
    )
    assert ok is False and reason is None

    bad_rep, r1 = coact_4b_local_server.detect_repetition_or_gibberish("repeat me! " * 60)
    assert bad_rep is True and r1 is not None

    bad_gib, r2 = coact_4b_local_server.detect_repetition_or_gibberish("\ufffd" * 20)
    assert bad_gib is True and r2 is not None


def test_http_server_chat_completions_and_thinking_disabled() -> None:
    backend = _FakeCoactBackend()
    srv = coact_4b_local_server.start_coact_server(
        backend=backend,
        model_name="Kndy666/CoACT",
        port=0,
    )
    try:
        with urllib.request.urlopen(f"{srv.base_url}/health", timeout=5) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"

        body = {
            "model": "openai/Qwen3.5-4B-sft-merged-dsv4pro",
            "messages": [{"role": "user", "content": "A" * 800}],
            "max_tokens": 81920,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            f"{srv.base_url}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
        assert backend.calls[0]["enable_thinking"] is False
        assert backend.calls[0]["max_new_tokens"] <= 2048
        assert data["usage"]["prompt_tokens"] > 0
        assert data["usage"]["completion_tokens"] > 0
        assert data["choices"][0]["message"]["content"]
    finally:
        srv.close()


def test_quality_gate_pass_and_fail_thresholds(tmp_path: Path) -> None:
    backend = _FakeCoactBackend()
    out_json = tmp_path / "gate.json"
    report = coact_4b_local_server.run_3_sample_quality_gate(
        backend=backend,
        output_path=out_json,
        max_compression_ratio=0.75,
        max_latency_s=30.0,
        max_peak_vram_gib=4.5,
    )
    assert report["passed"] is True
    assert len(report["samples"]) == 3
    assert out_json.is_file()

    # Over-budget VRAM must fail the gate.
    bad_report = coact_4b_local_server.evaluate_quality_gate(
        report["samples"],
        peak_vram_gib=5.2,
        max_compression_ratio=0.75,
        max_latency_s=30.0,
        max_peak_vram_gib=4.5,
    )
    assert bad_report["passed"] is False
    assert any("vram" in r for r in bad_report["failure_reasons"])
