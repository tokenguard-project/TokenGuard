"""Tests for S1-07 AnthropicSseMockServer and strict localhost-only Claude env guard."""

from __future__ import annotations

import importlib.util
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
MOCK_PATH = ROOT / "tools" / "rq4-runner" / "anthropic_sse_mock.py"


def _load_mock():
    spec = importlib.util.spec_from_file_location("rq4_anthropic_sse_mock", MOCK_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rq4_anthropic_sse_mock"] = mod
    spec.loader.exec_module(mod)
    return mod


_MOD = _load_mock()
AnthropicSseMockServer = _MOD.AnthropicSseMockServer
assert_claude_mock_only_env = _MOD.assert_claude_mock_only_env
build_claude_mock_env = _MOD.build_claude_mock_env


def _post_json(url: str, payload: dict) -> tuple[int, str]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "x-api-key": "rq4-local-mock-test",
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, resp.read().decode("utf-8")


def _parse_sse(raw: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw.strip().split("\n\n"):
        lines = [line for line in block.splitlines() if line.strip()]
        event_name = ""
        data_obj: dict = {}
        for line in lines:
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_obj = json.loads(line.split(":", 1)[1].strip())
        if event_name:
            events.append((event_name, data_obj))
    return events


def test_sse_mock_verifies_tool_result_in_next_request_before_visibility(
    tmp_path: Path,
) -> None:
    target_file = str(tmp_path / "notes.txt")
    observed: list[tuple[str, bool]] = []

    with AnthropicSseMockServer(
        target_file=target_file,
        on_tool_result_observed=lambda tid, rec: observed.append(
            (tid, not rec.is_error)
        ),
    ) as server:
        # Turn 1: initial user prompt -> 1st Read tool_use; not visible yet.
        status1, raw1 = _post_json(
            f"{server.base_url}/v1/messages?beta=true",
            {
                "model": "claude-sonnet-4-5-mock",
                "stream": True,
                "messages": [{"role": "user", "content": "Read notes.txt"}],
            },
        )
        assert status1 == 200
        events1 = _parse_sse(raw1)
        assert events1[0][0] == "message_start"
        assert events1[-1][0] == "message_stop"
        assert server.is_tool_result_visible("toolu_mock_read_1") is False

        # Turn 2: next request MUST carry tool_result for toolu_mock_read_1
        # before server marks it visible; server then requests duplicate Read.
        status2, raw2 = _post_json(
            f"{server.base_url}/v1/messages",
            {
                "model": "claude-sonnet-4-5-mock",
                "stream": True,
                "messages": [
                    {"role": "user", "content": "Read notes.txt"},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "toolu_mock_read_1",
                                "name": "Read",
                                "input": {"file_path": target_file},
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_mock_read_1",
                                "content": "line 1\nline 2\n",
                            }
                        ],
                    },
                ],
            },
        )
        assert status2 == 200
        assert server.is_tool_result_visible("toolu_mock_read_1") is True
        assert ("toolu_mock_read_1", True) in observed
        events2 = _parse_sse(raw2)
        tool_deltas = [
            d.get("delta", {}).get("partial_json", "")
            for name, d in events2
            if name == "content_block_delta"
            and d.get("delta", {}).get("type") == "input_json_delta"
        ]
        assert json.loads("".join(tool_deltas)) == {"file_path": target_file}

        # Turn 3: denied duplicate Read tool_result -> final assistant text.
        status3, raw3 = _post_json(
            f"{server.base_url}/v1/messages",
            {
                "model": "claude-sonnet-4-5-mock",
                "stream": False,
                "messages": [
                    {"role": "user", "content": "Read notes.txt"},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "toolu_mock_read_1",
                                "name": "Read",
                                "input": {"file_path": target_file},
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_mock_read_1",
                                "content": "line 1\nline 2\n",
                            }
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "toolu_mock_read_2",
                                "name": "Read",
                                "input": {"file_path": target_file},
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_mock_read_2",
                                "is_error": True,
                                "content": "PreToolUse denied duplicate read",
                            }
                        ],
                    },
                ],
            },
        )
        assert status3 == 200
        body3 = json.loads(raw3)
        assert body3["stop_reason"] == "end_turn"
        assert server.denied_tool_use_ids == ["toolu_mock_read_2"]
        assert server.is_tool_result_visible("toolu_mock_read_2") is False


def test_assert_claude_mock_only_env_strict_url_and_proxy_guards(
    tmp_path: Path,
) -> None:
    built = build_claude_mock_env(
        {
            "PATH": "C:\\Windows\\System32",
            "HTTP_PROXY": "http://corp-proxy:8080",
            "https_proxy": "http://corp-proxy:8443",
            "ALL_PROXY": "socks5://127.0.0.1:1080",
            "ANTHROPIC_API_KEY": "sk-ant-real-forbidden",
        },
        base_url="http://127.0.0.1:41234",
        claude_config_dir=tmp_path / "claude-cfg",
        home_dir=tmp_path / "home",
    )
    assert_claude_mock_only_env(built, expected_port=41234)
    for proxy_var in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        assert proxy_var not in built

    # Spoofed external hosts or URL trickery MUST fail closed.
    bad_urls = [
        "https://api.anthropic.com",
        "http://127.0.0.1.evil.com:41234",
        "http://user:127.0.0.1@evil.com:41234",
        "http://localhost:41234",
        "https://127.0.0.1:41234",
        "http://127.0.0.1:41234/v1",
    ]
    for bad_url in bad_urls:
        bad_env = dict(built)
        bad_env["ANTHROPIC_BASE_URL"] = bad_url
        with pytest.raises(ValueError):
            assert_claude_mock_only_env(bad_env, expected_port=41234)

    # Proxy leakage MUST fail closed.
    proxy_env = dict(built)
    proxy_env["HTTPS_PROXY"] = "http://127.0.0.1:8888"
    with pytest.raises(ValueError, match="proxy"):
        assert_claude_mock_only_env(proxy_env, expected_port=41234)

    # Non-mock API key MUST fail closed.
    key_env = dict(built)
    key_env["ANTHROPIC_API_KEY"] = "sk-ant-live-key"
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        assert_claude_mock_only_env(key_env, expected_port=41234)
