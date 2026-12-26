"""Offline tests for V30-3 usage & subagent accounting."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from src.harness.user_plugin import usage as usage_mod
from src.harness.user_plugin.usage import (
    PRICE_VERSION,
    UsageSnapshot,
    _lookup_model_price,
    diff_usage,
    estimate_cost_usd,
    extract_session_usage,
    find_claude_session_log,
    find_claude_session_logs,
    find_dsh_child_session_logs,
)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def _claude_usage(
    *,
    input_tokens: int,
    output_tokens: int,
    cache_read: int = 0,
    cache_write: int = 0,
) -> dict[str, int]:
    return {
        "input_tokens": input_tokens,
        "cache_read_input_tokens": cache_read,
        "cache_creation_input_tokens": cache_write,
        "output_tokens": output_tokens,
    }


def _claude_row(
    session_id: str,
    *,
    request_id: str | None,
    msg_id: str | None,
    usage: dict[str, int],
    model: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {
        "role": "assistant",
        "stop_reason": "end_turn",
        "content": [{"type": "text", "text": "ok"}],
        "usage": usage,
    }
    if msg_id is not None:
        message["id"] = msg_id
    if model is not None:
        message["model"] = model
    row: dict[str, Any] = {
        "type": "assistant",
        "session_id": session_id,
        "message": message,
    }
    if request_id is not None:
        row["requestId"] = request_id
    if extra:
        row.update(extra)
    return row


def _full_claude_fixture(tmp_path: Path) -> tuple[Path, Path, str]:
    session_id = "sess-full"
    claude_dir = tmp_path / "claude-config"
    projects_root = claude_dir / "projects"
    project_dir = projects_root / "-tmp-project"
    session_dir = project_dir / session_id
    main_path = _write_jsonl(
        project_dir / f"{session_id}.jsonl",
        [
            _claude_row(
                session_id,
                request_id="req-main-1",
                msg_id="msg-main-1",
                model="claude-sonnet-4-5",
                usage=_claude_usage(
                    input_tokens=100,
                    output_tokens=30,
                    cache_read=20,
                    cache_write=10,
                ),
            ),
            _claude_row(
                session_id,
                request_id="req-main-2",
                msg_id="msg-main-2",
                usage=_claude_usage(
                    input_tokens=200,
                    output_tokens=40,
                    cache_read=50,
                    cache_write=0,
                ),
            ),
        ],
    )
    _write_jsonl(
        session_dir / "subagents" / "agent-1.jsonl",
        [
            _claude_row(
                session_id,
                request_id="req-sub-1",
                msg_id="msg-sub-1",
                usage=_claude_usage(
                    input_tokens=40,
                    output_tokens=10,
                    cache_read=5,
                    cache_write=0,
                ),
                extra={"isSidechain": True, "agentId": "sub-1"},
            )
        ],
    )
    _write_jsonl(
        session_dir / "subagents" / "agent-2.jsonl",
        [
            _claude_row(
                session_id,
                request_id="req-sub-2",
                msg_id="msg-sub-2",
                usage=_claude_usage(
                    input_tokens=60,
                    output_tokens=12,
                    cache_read=0,
                    cache_write=0,
                ),
                extra={"isSidechain": True, "agentId": "sub-2"},
            )
        ],
    )
    teammate_via_config = _write_jsonl(
        session_dir / "subagents" / "agent-team-agent-1.jsonl",
        [
            _claude_row(
                session_id,
                request_id="req-team-1",
                msg_id="msg-team-1",
                usage=_claude_usage(
                    input_tokens=70,
                    output_tokens=14,
                    cache_read=7,
                    cache_write=0,
                ),
                extra={"isSidechain": True, "agentId": "team-agent-1"},
            )
        ],
    )
    team_config_path = claude_dir / "teams" / "alpha" / "config.json"
    team_config_path.parent.mkdir(parents=True, exist_ok=True)
    team_config_path.write_text(
        json.dumps(
            {
                "leadSessionId": session_id,
                "members": [
                    {
                        "agentId": "team-agent-1",
                        "sessionId": "team-session-1",
                        "transcriptPath": str(teammate_via_config),
                    }
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _write_jsonl(
        project_dir / "team-sibling-parent.jsonl",
        [
            _claude_row(
                session_id,
                request_id="req-team-2",
                msg_id="msg-team-2",
                usage=_claude_usage(
                    input_tokens=80,
                    output_tokens=16,
                    cache_read=8,
                    cache_write=0,
                ),
                extra={"parentSessionId": session_id},
            )
        ],
    )
    _write_jsonl(
        project_dir / "team-sibling-named.jsonl",
        [
            _claude_row(
                session_id,
                request_id="req-team-3",
                msg_id="msg-team-3",
                usage=_claude_usage(
                    input_tokens=90,
                    output_tokens=18,
                    cache_read=9,
                    cache_write=0,
                ),
                extra={"teamName": "alpha"},
            )
        ],
    )
    # Unrelated sibling sessions MUST NOT leak into this session's totals.
    _write_jsonl(
        project_dir / "unrelated-other-team.jsonl",
        [
            _claude_row(
                "sess-other",
                request_id="req-other-team",
                msg_id="msg-other-team",
                usage=_claude_usage(
                    input_tokens=500,
                    output_tokens=200,
                ),
                extra={"teamName": "beta"},
            )
        ],
    )
    _write_jsonl(
        project_dir / "unrelated-teammate-flag.jsonl",
        [
            _claude_row(
                "sess-other-2",
                request_id="req-other-tm",
                msg_id="msg-other-tm",
                usage=_claude_usage(
                    input_tokens=600,
                    output_tokens=300,
                ),
                extra={"isTeammate": True},
            )
        ],
    )
    return main_path, claude_dir, session_id


def test_claude_full_accounting_includes_subagents_and_teammates(
    tmp_path: Path,
) -> None:
    main_path, _claude_dir, session_id = _full_claude_fixture(tmp_path)
    snap = extract_session_usage(
        "claude", session_id, log_path=main_path
    )

    assert snap.usage_coverage == "full"
    assert snap.missing_reason is None
    assert snap.model == "claude-sonnet-4-5"
    assert snap.input_tokens == 640
    assert snap.output_tokens == 140
    assert snap.cache_read_tokens == 99
    assert snap.cache_write_tokens == 10
    assert snap.total_tokens == 889
    assert snap.reasoning_tokens is None
    assert Path(snap.source_path or "") == main_path.resolve()

    breakdown = snap.scope_breakdown
    assert breakdown is not None
    assert breakdown["main"] == {
        "input_tokens": 300,
        "output_tokens": 70,
        "cache_read_tokens": 70,
        "cache_write_tokens": 10,
        "total_tokens": 450,
        "request_count": 2,
    }
    assert breakdown["subagents"] == {
        "input_tokens": 100,
        "output_tokens": 22,
        "cache_read_tokens": 5,
        "cache_write_tokens": 0,
        "total_tokens": 127,
        "request_count": 2,
    }
    assert breakdown["teammates"] == {
        "input_tokens": 240,
        "output_tokens": 48,
        "cache_read_tokens": 24,
        "cache_write_tokens": 0,
        "total_tokens": 312,
        "request_count": 3,
    }
    assert breakdown["subagent_file_count"] == 2
    assert breakdown["teammate_file_count"] == 3
    assert breakdown["deduped_request_count"] == 0


def test_claude_cross_file_dedup_by_request_and_message_ids(
    tmp_path: Path,
) -> None:
    session_id = "sess-dedup"
    project_dir = tmp_path / "projects" / "-proj"
    session_dir = project_dir / session_id
    main_path = _write_jsonl(
        project_dir / f"{session_id}.jsonl",
        [
            _claude_row(
                session_id,
                request_id="req-shared",
                msg_id="msg-shared",
                usage=_claude_usage(
                    input_tokens=100, output_tokens=20
                ),
            )
        ],
    )
    _write_jsonl(
        session_dir / "subagents" / "agent-1.jsonl",
        [
            _claude_row(
                session_id,
                request_id="req-shared",
                msg_id="msg-other",
                usage=_claude_usage(
                    input_tokens=100, output_tokens=20
                ),
                extra={"isSidechain": True, "agentId": "sub-1"},
            )
        ],
    )
    # Same message id as main, but no requestId in this file.
    _write_jsonl(
        session_dir / "subagents" / "agent-2.jsonl",
        [
            _claude_row(
                session_id,
                request_id=None,
                msg_id="msg-shared",
                usage=_claude_usage(
                    input_tokens=100, output_tokens=20
                ),
                extra={"isSidechain": True, "agentId": "sub-2"},
            )
        ],
    )
    _write_jsonl(
        session_dir / "subagents" / "agent-3.jsonl",
        [
            _claude_row(
                session_id,
                request_id="req-unique",
                msg_id="msg-unique",
                usage=_claude_usage(
                    input_tokens=50, output_tokens=10
                ),
                extra={"isSidechain": True, "agentId": "sub-3"},
            )
        ],
    )

    snap = extract_session_usage("claude", session_id, log_path=main_path)
    assert snap.usage_coverage == "full"
    assert snap.input_tokens == 150
    assert snap.output_tokens == 30
    assert snap.total_tokens == 180
    breakdown = snap.scope_breakdown
    assert breakdown is not None
    assert breakdown["main"]["request_count"] == 1
    assert breakdown["subagents"]["request_count"] == 1
    assert breakdown["subagents"]["input_tokens"] == 50
    assert breakdown["deduped_request_count"] == 2
    assert breakdown["subagent_file_count"] == 3


def test_claude_config_dir_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = "sess-env"
    claude_dir = tmp_path / "custom-claude"
    projects_root = claude_dir / "projects"
    main_path = _write_jsonl(
        projects_root / "-proj-env" / f"{session_id}.jsonl",
        [
            _claude_row(
                session_id,
                request_id="req-env-1",
                msg_id="msg-env-1",
                model="claude-opus-4-6",
                usage=_claude_usage(
                    input_tokens=42, output_tokens=8
                ),
            )
        ],
    )
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_dir))

    found = find_claude_session_log(session_id)
    assert found is not None
    assert found.resolve() == main_path.resolve()
    logs = find_claude_session_logs(session_id)
    assert logs["main"] == [main_path.resolve()]

    snap = extract_session_usage("claude", session_id)
    assert snap.usage_coverage == "full"
    assert snap.input_tokens == 42
    assert snap.output_tokens == 8
    assert snap.model == "claude-opus-4-6"
    assert Path(snap.source_path or "") == main_path.resolve()


def test_claude_corrupt_subagent_is_partial_but_preserves_main(
    tmp_path: Path,
) -> None:
    session_id = "sess-corrupt"
    project_dir = tmp_path / "projects" / "-proj"
    main_path = _write_jsonl(
        project_dir / f"{session_id}.jsonl",
        [
            _claude_row(
                session_id,
                request_id="req-main",
                msg_id="msg-main",
                usage=_claude_usage(
                    input_tokens=120, output_tokens=40
                ),
            )
        ],
    )
    corrupt = project_dir / session_id / "subagents" / "agent-bad.jsonl"
    corrupt.parent.mkdir(parents=True, exist_ok=True)
    corrupt.write_text("{not valid json at all\n", encoding="utf-8")

    snap = extract_session_usage("claude", session_id, log_path=main_path)
    assert snap.usage_coverage == "partial"
    assert snap.input_tokens == 120
    assert snap.output_tokens == 40
    assert snap.total_tokens == 160
    assert snap.missing_reason is not None
    assert "subagents_corrupt_log" in snap.missing_reason
    breakdown = snap.scope_breakdown
    assert breakdown is not None
    assert breakdown["main"]["input_tokens"] == 120
    assert breakdown["subagent_file_count"] == 1


def test_usage_snapshot_to_dict_and_diff_usage_scope_breakdown(
    tmp_path: Path,
) -> None:
    main_path, _claude_dir, session_id = _full_claude_fixture(tmp_path)
    current = extract_session_usage(
        "claude", session_id, log_path=main_path
    )
    as_dict = current.to_dict()
    assert "scope_breakdown" in as_dict
    for key in (
        "host",
        "session_id",
        "source_path",
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "reasoning_tokens",
        "total_tokens",
        "model",
        "usage_coverage",
        "missing_reason",
    ):
        assert key in as_dict

    plain = UsageSnapshot(
        host="codex",
        session_id="cx",
        source_path=None,
        input_tokens=10,
        output_tokens=5,
        cache_read_tokens=0,
        cache_write_tokens=None,
        reasoning_tokens=None,
        total_tokens=15,
        model="gpt-5",
        usage_coverage="full",
        missing_reason=None,
    )
    plain_dict = plain.to_dict()
    assert "scope_breakdown" not in plain_dict
    assert len(plain_dict) == 12

    baseline = UsageSnapshot(
        host="claude",
        session_id=session_id,
        source_path=str(main_path),
        input_tokens=100,
        output_tokens=20,
        cache_read_tokens=10,
        cache_write_tokens=5,
        reasoning_tokens=None,
        total_tokens=135,
        model="claude-sonnet-4-5",
        usage_coverage="full",
        missing_reason=None,
        scope_breakdown={
            "main": {
                "input_tokens": 50,
                "output_tokens": 10,
                "cache_read_tokens": 5,
                "cache_write_tokens": 5,
                "total_tokens": 70,
                "request_count": 1,
            },
            "subagents": {
                "input_tokens": 10,
                "output_tokens": 2,
                "cache_read_tokens": 1,
                "cache_write_tokens": 0,
                "total_tokens": 13,
                "request_count": 1,
            },
            "teammates": {
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "total_tokens": 0,
                "request_count": 0,
            },
            "subagent_file_count": 1,
            "teammate_file_count": 0,
            "deduped_request_count": 0,
        },
    )
    delta = diff_usage(current, baseline)
    assert delta.input_tokens == 540
    assert delta.output_tokens == 120
    assert delta.cache_read_tokens == 89
    assert delta.cache_write_tokens == 5
    assert delta.total_tokens == 754
    assert delta.scope_breakdown is not None
    assert delta.scope_breakdown["main"] == {
        "input_tokens": 250,
        "output_tokens": 60,
        "cache_read_tokens": 65,
        "cache_write_tokens": 5,
        "total_tokens": 380,
        "request_count": 1,
    }
    assert delta.scope_breakdown["subagents"] == {
        "input_tokens": 90,
        "output_tokens": 20,
        "cache_read_tokens": 4,
        "cache_write_tokens": 0,
        "total_tokens": 114,
        "request_count": 1,
    }
    assert delta.scope_breakdown["teammates"] == {
        "input_tokens": 240,
        "output_tokens": 48,
        "cache_read_tokens": 24,
        "cache_write_tokens": 0,
        "total_tokens": 312,
        "request_count": 3,
    }
    assert delta.scope_breakdown["subagent_file_count"] == 2
    assert delta.scope_breakdown["teammate_file_count"] == 3
    assert delta.scope_breakdown["deduped_request_count"] == 0

    # Baseline as a plain mapping is also supported.
    mapping_delta = diff_usage(current, baseline.to_dict())
    assert mapping_delta.scope_breakdown == delta.scope_breakdown

    no_scope = diff_usage(plain, plain.to_dict())
    assert no_scope.scope_breakdown is None


def test_codex_rollout_cumulative_usage(tmp_path: Path) -> None:
    rollout = _write_jsonl(
        tmp_path / "rollout.jsonl",
        [
            {
                "type": "session_meta",
                "payload": {"id": "cx-sess-1", "cwd": "E:/repo"},
            },
            {
                "type": "turn_context",
                "payload": {"model": "gpt-5-codex"},
            },
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 1000,
                            "cached_input_tokens": 200,
                            "output_tokens": 100,
                            "reasoning_output_tokens": 20,
                            "total_tokens": 1100,
                        }
                    },
                },
            },
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 1500,
                            "cached_input_tokens": 300,
                            "output_tokens": 160,
                            "reasoning_output_tokens": 35,
                            "total_tokens": 1660,
                        }
                    },
                },
            },
        ],
    )
    snap = extract_session_usage("codex", "cx-sess-1", log_path=rollout)
    assert snap.usage_coverage == "full"
    assert snap.model == "gpt-5-codex"
    assert snap.input_tokens == 1200
    assert snap.output_tokens == 160
    assert snap.cache_read_tokens == 300
    assert snap.cache_write_tokens is None
    assert snap.reasoning_tokens == 35
    assert snap.total_tokens == 1660
    assert "scope_breakdown" not in snap.to_dict()


def _dsh_fixture_rows(session_id: str, model: str) -> list[dict[str, Any]]:
    return [
        {
            "type": "header",
            "id": session_id,
            "cwd": "E:/repo/dsh",
        },
        {
            "seq": 1,
            "type": "assistant/message",
            "model": model,
            "data": {
                "turn": 0,
                "step": 0,
                "message": {"content": [{"type": "text", "text": "done"}]},
                "usage": {
                    "inputTokens": 150,
                    "outputTokens": 30,
                    "cacheReadTokens": 100,
                    "reasoningTokens": 10,
                },
            },
        },
    ]


def test_dsh_plain_jsonl_extraction(tmp_path: Path) -> None:
    path = _write_jsonl(
        tmp_path / "dsh-plain.jsonl",
        _dsh_fixture_rows("dsh-plain", "deepseek-chat"),
    )
    snap = extract_session_usage("dsh", "dsh-plain", log_path=path)
    assert snap.usage_coverage == "full"
    assert snap.model == "deepseek-chat"
    assert snap.input_tokens == 150
    assert snap.output_tokens == 30
    assert snap.cache_read_tokens == 100
    assert snap.reasoning_tokens == 10
    assert snap.total_tokens == 280


def _install_fake_zstandard(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    calls: dict[str, Any] = {"zstandard": 0, "pyzstd": 0}

    class _Reader:
        def __init__(self, raw: bytes) -> None:
            self._raw = raw

        def read(self) -> bytes:
            return self._raw

    class _Decompressor:
        def stream_reader(
            self, bio: Any, read_across_frames: bool = False
        ) -> _Reader:
            calls["zstandard"] += 1
            calls["read_across_frames"] = read_across_frames
            return _Reader(bio.read())

    module = types.ModuleType("zstandard")
    module.ZstdDecompressor = _Decompressor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "zstandard", module)
    return calls


def _install_fake_pyzstd(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    calls: dict[str, Any] = {"pyzstd": 0}

    def decompress(raw: bytes) -> bytes:
        calls["pyzstd"] += 1
        return raw

    module = types.ModuleType("pyzstd")
    module.decompress = decompress  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pyzstd", module)
    return calls


def test_dsh_zstd_uses_zstandard_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "dsh-mocked.jsonl.zstd"
    rows = _dsh_fixture_rows("dsh-zs", "deepseek-v3")
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    calls = _install_fake_zstandard(monkeypatch)
    pyzstd_calls = _install_fake_pyzstd(monkeypatch)

    snap = extract_session_usage("dsh", "dsh-zs", log_path=path)
    assert snap.usage_coverage == "full"
    assert snap.model == "deepseek-v3"
    assert snap.input_tokens == 150
    assert snap.output_tokens == 30
    assert snap.cache_read_tokens == 100
    assert snap.reasoning_tokens == 10
    assert snap.total_tokens == 280
    assert Path(snap.source_path or "") == path
    assert calls["zstandard"] == 1
    assert calls["read_across_frames"] is True
    assert pyzstd_calls["pyzstd"] == 0


def test_dsh_zstd_falls_back_to_pyzstd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "dsh-pyzstd.jsonl.zstd"
    rows = _dsh_fixture_rows("dsh-pz", "deepseek-r1")
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setitem(sys.modules, "zstandard", None)
    calls = _install_fake_pyzstd(monkeypatch)

    snap = extract_session_usage("dsh", "dsh-pz", log_path=path)
    assert snap.usage_coverage == "full"
    assert snap.model == "deepseek-r1"
    assert snap.input_tokens == 150
    assert snap.output_tokens == 30
    assert snap.cache_read_tokens == 100
    assert snap.reasoning_tokens == 10
    assert Path(snap.source_path or "") == path
    assert calls["pyzstd"] == 1


def test_dsh_zstd_unavailable_when_no_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "dsh-unavailable.jsonl.zstd"
    path.write_bytes(b"not-empty-content")
    monkeypatch.setitem(sys.modules, "zstandard", None)
    monkeypatch.setitem(sys.modules, "pyzstd", None)
    monkeypatch.setattr(usage_mod.shutil, "which", lambda _name: None)

    snap = extract_session_usage("dsh", "dsh-unavail", log_path=path)
    assert snap.usage_coverage == "missing"
    assert snap.missing_reason == "zstd_decompressor_unavailable"
    assert snap.input_tokens is None
    assert snap.output_tokens is None
    assert snap.total_tokens is None
    assert Path(snap.source_path or "") == path


def test_dsh_zstd_corrupt_archive_reports_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "dsh-corrupt.jsonl.zstd"
    path.write_bytes(b"\x00\x01not a zstd archive")

    class _BadDecompressor:
        def stream_reader(
            self, bio: Any, read_across_frames: bool = False
        ) -> Any:
            raise ValueError("corrupt zstd frame")

    module = types.ModuleType("zstandard")
    module.ZstdDecompressor = _BadDecompressor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "zstandard", module)

    snap = extract_session_usage("dsh", "dsh-corrupt", log_path=path)
    assert snap.usage_coverage == "missing"
    assert snap.missing_reason is not None
    assert snap.missing_reason.startswith("zstd_decompress_error:")
    assert snap.input_tokens is None
    assert snap.total_tokens is None


def test_dsh_zstd_node_end_to_end_if_supported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    node_exe = shutil.which("node")
    if not node_exe:
        pytest.skip("node not available")
    path = tmp_path / "dsh-node.jsonl.zstd"
    rows = _dsh_fixture_rows("dsh-node", "deepseek-chat")
    raw = ("\n".join(json.dumps(row) for row in rows) + "\n").encode(
        "utf-8"
    )
    compressed = subprocess.run(
        [
            node_exe,
            "-e",
            (
                "const z=require('zlib');"
                "const b=require('fs').readFileSync(0);"
                "process.stdout.write(z.zstdCompressSync(b));"
            ),
        ],
        input=raw,
        capture_output=True,
        check=False,
    )
    if compressed.returncode != 0 or not compressed.stdout:
        pytest.skip("node lacks zlib.zstdCompressSync support")
    path.write_bytes(compressed.stdout)
    monkeypatch.setitem(sys.modules, "zstandard", None)
    monkeypatch.setitem(sys.modules, "pyzstd", None)

    snap = extract_session_usage("dsh", "dsh-node", log_path=path)
    assert snap.usage_coverage == "full"
    assert snap.input_tokens == 150
    assert snap.output_tokens == 30
    assert snap.cache_read_tokens == 100
    assert snap.reasoning_tokens == 10
    assert snap.model == "deepseek-chat"
    assert Path(snap.source_path or "") == path


@pytest.mark.parametrize(
    ("model", "expected_id"),
    [
        ("anthropic/claude-3-7-sonnet", "claude-3-7-sonnet"),
        ("deepseek/deepseek-flash", "deepseek-flash"),
        ("openrouter/openai/gpt-4.1", "gpt-4.1"),
        ("openai/gpt-4o", "gpt-4o"),
        ("anthropic/claude-3-5-sonnet", "claude-3-5-sonnet"),
        ("anthropic/claude-3-5-haiku", "claude-3-5-haiku"),
        ("deepseek/deepseek-v3", "deepseek-v3"),
        ("deepseek/deepseek-r1", "deepseek-r1"),
        ("deepseek/deepseek-v4-pro", "deepseek-v4-pro"),
        ("claude-3-7-sonnet-20250219", "claude-3-7-sonnet"),
        ("gpt-4.1-2025-04-14", "gpt-4.1"),
        ("gpt-4o-2024-08-06", "gpt-4o"),
        ("deepseek-v3.2", "deepseek-v3"),
        ("deepseek-v3-0324", "deepseek-v3"),
        ("deepseek-r1-0528", "deepseek-r1"),
        ("claude-sonnet-4-5-20250929", "claude-sonnet-4-5"),
        ("deepseek-flash-latest", "deepseek-flash"),
    ],
)
def test_lookup_model_price_prefix_and_suffix(
    model: str, expected_id: str
) -> None:
    price = _lookup_model_price(model, PRICE_VERSION)
    assert price is not None
    assert price.model_id == expected_id


@pytest.mark.parametrize(
    "model",
    [
        "gpt-4o-mini",
        "gpt-4.1-mini",
        "gpt-4.1-nano",
        "gpt-4o-turbo",
        "o3-mini",
        "deepseek-v3-pro",
        "gpt-4.10",
        "customvendor/gpt-4.1",
        "totally-unknown-model",
    ],
)
def test_lookup_model_price_rejects_unknown_and_near_matches(
    model: str,
) -> None:
    assert _lookup_model_price(model, PRICE_VERSION) is None
    cost, version = estimate_cost_usd(
        model,
        input_tokens=1000,
        output_tokens=500,
        pricing_version=PRICE_VERSION,
    )
    assert cost is None
    assert version == PRICE_VERSION


@pytest.mark.parametrize(
    ("model", "expected_id"),
    [
        ("claude-opus-4-6", "claude-opus-4-6"),
        ("claude-sonnet-4-6", "claude-sonnet-4-6"),
        ("gpt-5-codex", "gpt-5-codex"),
        ("o3", "o3"),
        ("astra", "astra"),
        ("deepseek-flash", "deepseek-flash"),
        ("deepseek-v3", "deepseek-v3"),
        ("deepseek-r1", "deepseek-r1"),
        ("claude-3-7-sonnet", "claude-3-7-sonnet"),
        ("claude-3-5-sonnet", "claude-3-5-sonnet"),
        ("claude-3-5-haiku", "claude-3-5-haiku"),
        ("gpt-4.1", "gpt-4.1"),
        ("gpt-4o", "gpt-4o"),
    ],
)
def test_lookup_model_price_existing_and_new_entries(
    model: str, expected_id: str
) -> None:
    price = _lookup_model_price(model, PRICE_VERSION)
    assert price is not None
    assert price.model_id == expected_id
    cost, version = estimate_cost_usd(
        model,
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cache_read_tokens=0,
        cache_write_tokens=0,
        pricing_version=PRICE_VERSION,
    )
    assert cost is not None
    assert version == PRICE_VERSION
    assert cost == round(
        price.input_per_1m + price.output_per_1m, 8
    )


def test_lookup_model_price_deepseek_official_flash() -> None:
    price = _lookup_model_price("deepseek-official/deepseek-flash", PRICE_VERSION)
    assert price is not None
    assert price.model_id == "deepseek-flash"
    assert price.input_per_1m == 0.14
    assert price.output_per_1m == 0.28
    assert price.cache_read_per_1m == 0.014
    assert price.cache_write_per_1m == 0.14
    assert price.price_version == PRICE_VERSION
    cost, version = estimate_cost_usd(
        "deepseek-official/deepseek-flash",
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        cache_read_tokens=0,
        cache_write_tokens=0,
        pricing_version=PRICE_VERSION,
    )
    assert version == PRICE_VERSION
    assert cost == round(0.14 + 0.28, 8)


def _dsh_session_rows(
    session_id: str,
    *,
    model: str = "deepseek-chat",
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    reasoning_tokens: int | None = None,
    parent_session: str | None = None,
    parent_key: str = "parentSession",
) -> list[dict[str, Any]]:
    header: dict[str, Any] = {
        "type": "session",
        "version": 4,
        "id": session_id,
        "createdAt": 1798225152154,
        "cwd": "E:/repo/dsh",
        "isSeeded": False,
    }
    if parent_session is not None:
        header[parent_key] = parent_session
        header["origin"] = "subagent"
    usage: dict[str, Any] = {
        "inputTokens": input_tokens,
        "outputTokens": output_tokens,
        "cacheReadTokens": cache_read_tokens,
        "cacheWriteTokens": cache_write_tokens,
    }
    if reasoning_tokens is not None:
        usage["reasoningTokens"] = reasoning_tokens
    return [
        header,
        {
            "seq": 1,
            "type": "assistant/message",
            "model": model,
            "data": {
                "turn": 0,
                "step": 0,
                "message": {
                    "content": [{"type": "text", "text": "done"}]
                },
                "usage": usage,
            },
        },
    ]


def _write_dsh_rows(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )
    return path


def _workspace_dsh_fixture(
    tmp_path: Path, *, filename: str
) -> tuple[Path, Path]:
    workspace = tmp_path / "dsh-sessions" / "workspace-slug"
    main_id = "main-1"
    main_path = _write_dsh_rows(
        workspace / main_id / filename,
        _dsh_session_rows(
            main_id,
            input_tokens=100,
            output_tokens=20,
            cache_read_tokens=10,
            cache_write_tokens=5,
            reasoning_tokens=2,
        ),
    )
    _write_dsh_rows(
        workspace / "child-1" / filename,
        _dsh_session_rows(
            "child-1",
            input_tokens=200,
            output_tokens=40,
            cache_read_tokens=20,
            cache_write_tokens=10,
            reasoning_tokens=3,
            parent_session=main_id,
        ),
    )
    _write_dsh_rows(
        workspace / "child-2" / filename,
        _dsh_session_rows(
            "child-2",
            input_tokens=300,
            output_tokens=60,
            cache_read_tokens=30,
            cache_write_tokens=15,
            reasoning_tokens=4,
            parent_session=main_id,
            parent_key="parent_session",
        ),
    )
    _write_dsh_rows(
        workspace / "grandchild" / filename,
        _dsh_session_rows(
            "grandchild",
            input_tokens=400,
            output_tokens=80,
            cache_read_tokens=40,
            cache_write_tokens=20,
            reasoning_tokens=5,
            parent_session="child-1",
            parent_key="parentSessionId",
        ),
    )
    _write_dsh_rows(
        workspace / "unrelated" / filename,
        _dsh_session_rows(
            "unrelated",
            input_tokens=900,
            output_tokens=90,
            cache_read_tokens=90,
            cache_write_tokens=9,
            reasoning_tokens=9,
        ),
    )
    _write_dsh_rows(
        workspace / "other-child" / filename,
        _dsh_session_rows(
            "other-child",
            input_tokens=800,
            output_tokens=80,
            cache_read_tokens=80,
            cache_write_tokens=8,
            reasoning_tokens=8,
            parent_session="other-root",
        ),
    )
    return main_path, workspace


def _assert_workspace_dsh_totals(snap: UsageSnapshot) -> None:
    assert snap.usage_coverage == "full"
    assert snap.missing_reason is None
    assert snap.model == "deepseek-chat"
    assert snap.input_tokens == 1000
    assert snap.output_tokens == 200
    assert snap.cache_read_tokens == 100
    assert snap.cache_write_tokens == 50
    assert snap.reasoning_tokens == 14
    assert snap.total_tokens == 1350
    assert snap.scope_breakdown == {
        "main": {
            "input_tokens": 100,
            "output_tokens": 20,
            "cache_read_tokens": 10,
            "cache_write_tokens": 5,
            "total_tokens": 135,
            "request_count": 1,
        },
        "subagents": {
            "input_tokens": 900,
            "output_tokens": 180,
            "cache_read_tokens": 90,
            "cache_write_tokens": 45,
            "total_tokens": 1215,
            "request_count": 3,
        },
        "teammates": {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "total_tokens": 0,
            "request_count": 0,
        },
        "subagent_file_count": 3,
        "teammate_file_count": 0,
        "deduped_request_count": 0,
    }


def test_dsh_workspace_aggregates_children_and_grandchild_jsonl(
    tmp_path: Path,
) -> None:
    main_path, workspace = _workspace_dsh_fixture(
        tmp_path, filename="session.jsonl"
    )
    children = find_dsh_child_session_logs(main_path, "main-1")
    assert {path.parent.name for path in children} == {
        "child-1",
        "child-2",
        "grandchild",
    }
    assert len(children) == 3
    assert {
        workspace / "child-1" / "session.jsonl",
        workspace / "child-2" / "session.jsonl",
        workspace / "grandchild" / "session.jsonl",
    } == set(children)

    snap = extract_session_usage("dsh", "main-1", log_path=main_path)
    _assert_workspace_dsh_totals(snap)


def test_dsh_workspace_aggregates_children_and_grandchild_zstd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_zstandard(monkeypatch)
    main_path, workspace = _workspace_dsh_fixture(
        tmp_path, filename="session.v4.jsonl.zstd"
    )
    children = find_dsh_child_session_logs(main_path, "main-1")
    assert {
        workspace / "child-1" / "session.v4.jsonl.zstd",
        workspace / "child-2" / "session.v4.jsonl.zstd",
        workspace / "grandchild" / "session.v4.jsonl.zstd",
    } == set(children)

    snap = extract_session_usage("dsh", "main-1", log_path=main_path)
    _assert_workspace_dsh_totals(snap)


def test_dsh_flat_layout_and_cycle_safety(tmp_path: Path) -> None:
    flat = tmp_path / "flat"
    main_path = _write_dsh_rows(
        flat / "main.jsonl",
        _dsh_session_rows(
            "main",
            input_tokens=100,
            output_tokens=10,
            cache_read_tokens=1,
            reasoning_tokens=1,
            parent_session="cycle-b",
        ),
    )
    _write_dsh_rows(
        flat / "cycle-a.jsonl",
        _dsh_session_rows(
            "cycle-a",
            input_tokens=200,
            output_tokens=20,
            cache_read_tokens=2,
            parent_session="main",
        ),
    )
    _write_dsh_rows(
        flat / "cycle-b.jsonl",
        _dsh_session_rows(
            "cycle-b",
            input_tokens=300,
            output_tokens=30,
            cache_read_tokens=3,
            parent_session="cycle-a",
        ),
    )
    _write_dsh_rows(
        flat / "iso-1.jsonl",
        _dsh_session_rows(
            "iso-1",
            input_tokens=700,
            output_tokens=70,
            cache_read_tokens=7,
            parent_session="iso-2",
        ),
    )
    _write_dsh_rows(
        flat / "iso-2.jsonl",
        _dsh_session_rows(
            "iso-2",
            input_tokens=800,
            output_tokens=80,
            cache_read_tokens=8,
            parent_session="iso-1",
        ),
    )

    children = find_dsh_child_session_logs(main_path, "main")
    assert children == [flat / "cycle-a.jsonl", flat / "cycle-b.jsonl"]

    snap = extract_session_usage("dsh", "main", log_path=main_path)
    assert snap.usage_coverage == "full"
    assert snap.missing_reason is None
    assert snap.input_tokens == 600
    assert snap.output_tokens == 60
    assert snap.cache_read_tokens == 6
    assert snap.cache_write_tokens == 0
    assert snap.reasoning_tokens == 1
    assert snap.total_tokens == 666
    assert snap.scope_breakdown is not None
    assert snap.scope_breakdown["main"]["input_tokens"] == 100
    assert snap.scope_breakdown["subagents"]["input_tokens"] == 500
    assert snap.scope_breakdown["subagents"]["request_count"] == 2
    assert snap.scope_breakdown["subagent_file_count"] == 2


def test_dsh_corrupt_child_zstd_degrades_to_partial_preserves_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "dsh-sessions" / "workspace-slug"
    main_path = _write_dsh_rows(
        workspace / "main-1" / "session.v4.jsonl.zstd",
        _dsh_session_rows(
            "main-1",
            input_tokens=100,
            output_tokens=20,
            cache_read_tokens=10,
            cache_write_tokens=5,
            reasoning_tokens=2,
        ),
    )
    _write_dsh_rows(
        workspace / "child-ok" / "session.v4.jsonl.zstd",
        _dsh_session_rows(
            "child-ok",
            input_tokens=200,
            output_tokens=40,
            cache_read_tokens=20,
            cache_write_tokens=10,
            reasoning_tokens=3,
            parent_session="main-1",
        ),
    )
    bad_path = workspace / "child-bad" / "session.v4.jsonl.zstd"
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    bad_path.write_bytes(b"CORRUPT-ZSTD-BYTES")

    class _Reader:
        def __init__(self, raw: bytes) -> None:
            self._raw = raw

        def read(self) -> bytes:
            return self._raw

    class _Decompressor:
        def stream_reader(
            self, bio: Any, read_across_frames: bool = False
        ) -> _Reader:
            raw = bio.read()
            if b"CORRUPT" in raw:
                raise ValueError("corrupt zstd frame")
            return _Reader(raw)

    module = types.ModuleType("zstandard")
    module.ZstdDecompressor = _Decompressor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "zstandard", module)

    snap = extract_session_usage("dsh", "main-1", log_path=main_path)
    assert snap.usage_coverage == "partial"
    assert snap.missing_reason is not None
    assert "dsh_child_scan_error" in snap.missing_reason
    assert snap.input_tokens == 300
    assert snap.output_tokens == 60
    assert snap.cache_read_tokens == 30
    assert snap.cache_write_tokens == 15
    assert snap.reasoning_tokens == 5
    assert snap.total_tokens == 405
    assert snap.scope_breakdown is not None
    assert snap.scope_breakdown["main"]["input_tokens"] == 100
    assert snap.scope_breakdown["subagents"]["input_tokens"] == 200
    assert snap.scope_breakdown["subagent_file_count"] == 1


def test_dsh_prefers_jsonl_over_zstd_in_same_child_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_zstandard(monkeypatch)
    workspace = tmp_path / "dsh-sessions" / "workspace-slug"
    main_id = "main-1"
    main_path = _write_dsh_rows(
        workspace / main_id / "session.jsonl",
        _dsh_session_rows(
            main_id,
            input_tokens=100,
            output_tokens=10,
        ),
    )
    child_jsonl = _write_dsh_rows(
        workspace / "child" / "session.jsonl",
        _dsh_session_rows(
            "child",
            input_tokens=20,
            output_tokens=2,
            cache_read_tokens=1,
            reasoning_tokens=2,
            parent_session=main_id,
        ),
    )
    _write_dsh_rows(
        workspace / "child" / "session.v4.jsonl.zstd",
        _dsh_session_rows(
            "child",
            input_tokens=500,
            output_tokens=50,
            cache_read_tokens=50,
            reasoning_tokens=50,
            parent_session=main_id,
        ),
    )

    children = find_dsh_child_session_logs(main_path, main_id)
    assert children == [child_jsonl]

    snap = extract_session_usage("dsh", main_id, log_path=main_path)
    assert snap.usage_coverage == "full"
    assert snap.input_tokens == 120
    assert snap.output_tokens == 12
    assert snap.cache_read_tokens == 1
    assert snap.reasoning_tokens == 2
    assert snap.total_tokens == 133
    assert snap.scope_breakdown is not None
    assert snap.scope_breakdown["subagent_file_count"] == 1


def test_dsh_single_session_keeps_scope_breakdown_none(
    tmp_path: Path,
) -> None:
    path = _write_dsh_rows(
        tmp_path / "single.jsonl",
        _dsh_session_rows(
            "single",
            input_tokens=150,
            output_tokens=30,
            cache_read_tokens=100,
            reasoning_tokens=10,
        ),
    )
    snap = extract_session_usage("dsh", "single", log_path=path)
    assert snap.usage_coverage == "full"
    assert snap.scope_breakdown is None
    assert "scope_breakdown" not in snap.to_dict()
    assert snap.input_tokens == 150
    assert snap.output_tokens == 30
    assert snap.total_tokens == 280


def test_dsh_reasoning_tokens_none_when_all_none(tmp_path: Path) -> None:
    workspace = tmp_path / "dsh-sessions" / "workspace-slug"
    main_id = "main-1"
    main_path = _write_dsh_rows(
        workspace / main_id / "session.jsonl",
        _dsh_session_rows(
            main_id,
            input_tokens=100,
            output_tokens=20,
        ),
    )
    _write_dsh_rows(
        workspace / "child" / "session.jsonl",
        _dsh_session_rows(
            "child",
            input_tokens=50,
            output_tokens=10,
            parent_session=main_id,
        ),
    )

    snap = extract_session_usage("dsh", main_id, log_path=main_path)
    assert snap.usage_coverage == "full"
    assert snap.reasoning_tokens is None
    assert snap.input_tokens == 150
    assert snap.output_tokens == 30
    assert snap.total_tokens == 180
    assert snap.scope_breakdown is not None
    assert snap.scope_breakdown["subagent_file_count"] == 1


# ---------------------------------------------------------------------------
# 3-host 2026 pricing catalog, LiteLLM cache sync, family fallback & USD/CNY
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "expected_id"),
    [
        ("claude-opus-5-6", "claude-opus-5-6"),
        ("claude-opus-5-5", "claude-opus-5-5"),
        ("claude-sonnet-5-6", "claude-sonnet-5-6"),
        ("claude-sonnet-5-5", "claude-sonnet-5-5"),
        ("claude-haiku-5-5", "claude-haiku-5-5"),
        ("claude-fable-5-2", "claude-fable-5-2"),
        ("claude-opus-4-6[1m]", "claude-opus-4-6"),
        ("gpt-6.3-astra", "gpt-6.3-astra"),
        ("gpt-6.2-astra", "gpt-6.2-astra"),
        ("gpt-6.2-sol", "gpt-6.2-sol"),
        ("gpt-6.1-sol", "gpt-6.1-sol"),
        ("gpt-6-luna", "gpt-6-luna"),
        ("gpt-5.4", "gpt-5.4"),
        ("gpt-5.3-codex", "gpt-5.3-codex"),
        ("gpt-5.2-codex", "gpt-5.2-codex"),
        ("gpt-5.1-codex-mini", "gpt-5.1-codex-mini"),
        ("deepseek-v4.1-flash", "deepseek-v4.1-flash"),
        ("deepseek-flash[1m]", "deepseek-flash"),
    ],
)
def test_three_host_2026_models_and_context_suffix_pricing(
    model: str, expected_id: str
) -> None:
    price, source = usage_mod.resolve_model_price(model)
    assert price is not None
    assert source == "builtin"
    assert price.model_id == expected_id
    est = usage_mod.estimate_cost_dual(
        model,
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        usd_to_cny_rate=6.68,
    )
    assert est.usd == round(price.input_per_1m + price.output_per_1m, 8)
    assert est.cny == round(est.usd * 6.68, 8)
    assert est.price_source == "builtin"


def test_pricing_three_tier_resolution_litellm_cache_and_family_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "state"
    fake_catalog = {
        "claude-opus-6-0": {
            "input_cost_per_token": 6e-6,
            "output_cost_per_token": 30e-6,
            "cache_read_input_token_cost": 0.3e-6,
            "cache_creation_input_token_cost": 7.5e-6,
        },
        "openai/gpt-6.4-astra": {
            "input_cost_per_token": 9e-6,
            "output_cost_per_token": 45e-6,
            "cache_read_input_token_cost": 0.45e-6,
        },
        "unrelated-vendor/foo-1": {
            "input_cost_per_token": 1e-6,
            "output_cost_per_token": 2e-6,
        },
    }

    class _FakeResp:
        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *_exc: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(fake_catalog).encode("utf-8")

    monkeypatch.setattr(
        usage_mod.urllib.request, "urlopen", lambda req, timeout=5.0: _FakeResp()
    )

    assert usage_mod.refresh_litellm_pricing_cache(state_dir) is True
    cache_file = usage_mod.pricing_cache_path(state_dir)
    assert cache_file.is_file()
    cached_payload = json.loads(cache_file.read_text(encoding="utf-8"))
    assert "claude-opus-6-0" in cached_payload["models"]
    assert "gpt-6.4-astra" in cached_payload["models"]
    assert "foo-1" not in cached_payload["models"]

    # Tier 1: LiteLLM local cache hit
    est_cached = usage_mod.estimate_cost_dual(
        "claude-opus-6-0",
        input_tokens=500_000,
        output_tokens=100_000,
        state_dir=state_dir,
        usd_to_cny_rate=7.0,
    )
    assert est_cached.price_source == "litellm_cache"
    assert est_cached.usd == pytest.approx(6.0)
    assert est_cached.cny == pytest.approx(42.0)

    # Tier 3: Future version not in cache falls back to family rate
    est_family = usage_mod.estimate_cost_dual(
        "claude-sonnet-7-0",
        input_tokens=1_000_000,
        output_tokens=0,
        state_dir=state_dir,
        usd_to_cny_rate=6.68,
    )
    assert est_family.price_source == "family_fallback"
    assert est_family.matched_model == "claude-sonnet-5-6"
    assert est_family.usd == pytest.approx(2.0)
    assert est_family.cny == pytest.approx(13.36)

    # Unknown model NEVER silently falls back to DeepSeek
    est_unknown = usage_mod.estimate_cost_dual(
        "totally-unknown-xyz-99",
        input_tokens=10_000,
        output_tokens=1_000,
        state_dir=state_dir,
    )
    assert est_unknown.usd is None
    assert est_unknown.cny is None
    assert est_unknown.price_source == "unknown"


def test_pricing_sync_network_failure_fails_open_and_env_fx_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("offline")

    monkeypatch.setattr(usage_mod.urllib.request, "urlopen", _boom)
    assert usage_mod.refresh_litellm_pricing_cache(tmp_path / "offline") is False

    monkeypatch.setenv("TOKENGUARD_USD_TO_CNY", "7.25")
    assert usage_mod.get_usd_to_cny_rate() == pytest.approx(7.25)
    assert usage_mod.usd_to_cny(2.0) == pytest.approx(14.5)
