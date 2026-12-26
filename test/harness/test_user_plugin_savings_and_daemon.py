"""Tests for real-time honest savings logs, CLI savings/lifecycle, daemon hardening, and export rollup."""

from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path, PureWindowsPath
from typing import Any

import pytest

from src.engine.modeling.metrics.rq4_accounting import (
    RawUsageRecord,
    UsageRole,
    make_attempt_id,
)
from src.harness.user_plugin import (
    cli,
    hook_client,
    installer,
)
from src.harness.user_plugin import (
    savings as savings_mod,
)
from src.harness.user_plugin import (
    telemetry as telemetry_mod,
)
from src.harness.user_plugin.config import (
    REDACTED_VALUE,
    PluginConfig,
    daemon_info_path,
    effective_pipe_address,
    rotate_file_if_oversized,
    save_config,
)
from src.harness.user_plugin.daemon import UserPluginDaemon, send_control_request
from src.harness.user_plugin.export import (
    EXPORT_JSONL_FILENAME,
    EXPORT_SUMMARY_FILENAME,
    export_rq5_dataset,
)
from src.harness.user_plugin.savings import (
    SAVINGS_JSONL_FILENAME,
    SAVINGS_LOG_FILENAME,
    format_savings_report,
    record_savings_event,
    record_session_summary,
    savings_jsonl_path,
    savings_log_path,
    status_snapshot_path,
    summarize_savings,
    write_status_snapshot,
)
from src.harness.user_plugin.sessions import SessionManager
from src.harness.user_plugin.telemetry import (
    ALLOWED_TELEMETRY_KEYS,
    SessionLedgerStore,
    TelemetryLogger,
    sanitize_telemetry_record,
)
from tools import build_binary_release


def _cfg(tmp_path: Path, **overrides: Any) -> PluginConfig:
    base: dict[str, Any] = {
        "state_dir": str(tmp_path / "state"),
        "api_key": None,
        "api_key_env": "TOKENGUARD_TEST_MISSING_KEY",
        "semantic_mode_preference": "local_only",
        "mode": "active",
    }
    base.update(overrides)
    return PluginConfig(**base)


# ---------------------------------------------------------------------------
# 1. savings.py: JSONL + human log + honest net accounting + redaction + perms
# ---------------------------------------------------------------------------


def test_record_savings_event_writes_jsonl_log_and_net_accounting(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    rec = record_savings_event(
        state_dir,
        host="codex",
        session_id="s1",
        tool_name="exec_command",
        decision="BLOCK_PRE",
        lever_ids=["A.1"],
        subtype="repeat_read",
        est_saved_input_tokens=1800,
        est_saved_output_tokens=40,
        aux_input_tokens=100,
        aux_output_tokens=20,
        aux_cost_usd=0.0001,
        model="gpt-5-codex",
        reason_code="duplicate_file_read",
    )

    expected_keys = {
        "ts",
        "host",
        "session_id",
        "tool_name",
        "decision",
        "lever_ids",
        "subtype",
        "est_saved_input_tokens",
        "est_saved_output_tokens",
        "est_saved_total_tokens",
        "est_saved_usd",
        "aux_input_tokens",
        "aux_output_tokens",
        "aux_total_tokens",
        "aux_cost_usd",
        "net_saved_tokens",
        "net_saved_usd",
        "model",
        "reason_code",
    }
    assert expected_keys <= set(rec)
    assert rec["est_saved_total_tokens"] == 1840
    assert rec["aux_total_tokens"] == 120
    assert rec["net_saved_tokens"] == 1720
    assert rec["est_saved_usd"] > 0.0
    assert rec["est_saved_cny"] is not None
    assert rec["est_saved_cny"] > 0.0
    assert rec["cost_known"] is True
    assert rec["action_label"] == "prevented"
    assert rec["scenario"] == "redundant-retry"
    assert rec["net_saved_usd"] == round(
        rec["est_saved_usd"] - rec["aux_cost_usd"], 8
    )

    jsonl_file = savings_jsonl_path(state_dir)
    log_file = savings_log_path(state_dir)
    assert jsonl_file.name == SAVINGS_JSONL_FILENAME
    assert log_file.name == SAVINGS_LOG_FILENAME
    assert jsonl_file.is_file()
    assert log_file.is_file()

    jsonl_lines = jsonl_file.read_text(encoding="utf-8").splitlines()
    assert len(jsonl_lines) == 1
    assert json.loads(jsonl_lines[0]) == rec

    log_lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(log_lines) == 1
    line = log_lines[0]
    assert "[codex]" in line
    assert "prevented redundant-retry" in line
    assert "(tool=exec_command)" in line
    assert "saved ~1,840 tok (in=1,800 out=40)" in line
    assert "cost ~$" in line
    assert "/ ¥" in line
    assert "model=gpt-5-codex" in line
    assert "session=s1" in line
    assert "aux=" not in line

    if os.name != "nt":
        assert stat.S_IMODE(jsonl_file.stat().st_mode) == 0o600
        assert stat.S_IMODE(log_file.stat().st_mode) == 0o600
        assert stat.S_IMODE(state_dir.stat().st_mode) == 0o700


def test_record_savings_event_unknown_model_and_redaction(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    rec = record_savings_event(
        state_dir,
        host="Claude",
        session_id="sess-sk-live1234567890",
        tool_name="Bash\nmultiline_injection",
        decision="WARN",
        lever_ids=["E.2"],
        est_saved_input_tokens=50,
        est_saved_output_tokens=0,
        aux_input_tokens=300,
        aux_output_tokens=50,
        aux_cost_usd=0.002,
        model="totally-unknown-vendor-model",
        reason_code="Bearer secret_token_xyz api_key=my_secret_value",
    )

    assert rec["host"] == "claude"
    assert rec["net_saved_tokens"] == -300
    assert rec["cost_known"] is False
    assert rec["est_saved_usd"] == 0.0
    assert rec["est_saved_cny"] is None
    assert rec["price_source"] == "unknown"

    raw_jsonl = savings_jsonl_path(state_dir).read_text(encoding="utf-8")
    raw_log = savings_log_path(state_dir).read_text(encoding="utf-8")
    for text in (raw_jsonl, raw_log):
        assert "sk-live1234567890" not in text
        assert "secret_token_xyz" not in text
        assert "my_secret_value" not in text
        assert REDACTED_VALUE in raw_jsonl
    # Single-line log invariant holds even when inputs contain newlines.
    assert len(raw_log.splitlines()) == 1
    assert "cost N/A (unknown model)" in raw_log
    assert "nudge instruction-drift" in raw_log


def test_record_savings_event_thread_safety_and_summarize_filters(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    errors: list[BaseException] = []

    def _worker(idx: int) -> None:
        try:
            host = "codex" if idx % 2 == 0 else "claude"
            session_id = f"s-{idx % 3}"
            decision = "BLOCK_PRE" if idx % 2 == 0 else "INJECT"
            record_savings_event(
                state_dir,
                host=host,
                session_id=session_id,
                tool_name="read_file",
                decision=decision,
                lever_ids=["C.1" if idx % 2 == 0 else "F.3"],
                est_saved_input_tokens=200,
                aux_input_tokens=20,
                aux_cost_usd=0.00001,
                model="gpt-6.2-sol" if host == "codex" else "claude-sonnet-5-5",
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert not errors

    # Inject a corrupt line to verify resilient reader.
    with savings_jsonl_path(state_dir).open("a", encoding="utf-8") as handle:
        handle.write("{corrupt-json-line\n\n")

    summary = summarize_savings(state_dir, tail=5)
    assert summary["interventions"] == 12
    assert summary["blocks"] == 6
    assert summary["est_saved_tokens"] == 2400
    assert summary["aux_tokens"] == 240
    assert summary["net_saved_tokens"] == 2160
    assert len(summary["recent_events"]) == 5
    assert set(summary["by_host"]) == {"claude", "codex"}
    assert summary["by_host"]["codex"]["blocks"] == 6
    assert summary["by_host"]["claude"]["blocks"] == 0
    assert set(summary["by_session"]) == {"s-0", "s-1", "s-2"}

    filtered = summarize_savings(state_dir, host="codex", session_id="s-0")
    assert filtered["interventions"] == 2
    assert all(ev["host"] == "codex" for ev in filtered["recent_events"])
    assert all(ev["session_id"] == "s-0" for ev in filtered["recent_events"])

    report = format_savings_report(summary)
    assert "TokenGuard Savings Summary" in report
    assert "By Scenario:" in report
    assert "By Host & Model:" in report
    assert "By Session:" in report
    assert "Recent Events (5):" in report
    assert "¥" in report
    assert "$" in report

    empty_report = format_savings_report(summarize_savings(tmp_path / "empty"))
    assert "Interventions : 0 (prevented: 0, nudges: 0)" in empty_report
    assert "(none recorded yet)" in empty_report


def test_savings_family_fallback_and_session_manager_uses_host_model(
    tmp_path: Path,
) -> None:
    from src.harness.user_plugin.sessions import SessionManager, _extract_event_info

    # 1. Family fallback tags [family rate] in human log and computes USD + CNY.
    state_dir = tmp_path / "state"
    rec = record_savings_event(
        state_dir,
        host="claude",
        session_id="s-fam",
        tool_name="Edit",
        decision="BLOCK_PRE",
        lever_ids=["B.1"],
        est_saved_input_tokens=10_000,
        est_saved_output_tokens=1_000,
        model="claude-opus-7-0",
        usd_to_cny_rate=6.68,
    )
    assert rec["price_source"] == "family_fallback"
    assert rec["matched_model"] == "claude-opus-5-6"
    assert rec["cost_known"] is True
    assert rec["est_saved_usd"] == pytest.approx(0.06)
    assert rec["est_saved_cny"] == pytest.approx(0.4008)
    log_text = savings_log_path(state_dir).read_text(encoding="utf-8")
    assert "[family rate]" in log_text
    assert "no-op-edit" in log_text
    assert "$0.0600 / ¥0.4008" in log_text

    # 2. _extract_event_info extracts real host model from hook payloads.
    info = _extract_event_info(
        "claude",
        {
            "hook_event_name": "PreToolUse",
            "session_id": "s-model",
            "payload": {"model": "claude-sonnet-5-5", "tool_name": "Edit"},
        },
    )
    assert info.model == "claude-sonnet-5-5"

    # 3. SessionManager stores host_model on root and prices interventions with it.
    mgr_cfg = _cfg(tmp_path / "mgr", preset="W1-MATURE-V30")
    mgr = SessionManager(mgr_cfg)
    try:
        mgr.handle_wire_request(
            "claude",
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": "s-real-model",
                "payload": {
                    "cwd": str(tmp_path),
                    "prompt": "Do not modify demo.py. Analyze only.",
                    "model": "claude-opus-5-5",
                },
            },
        )
        # Clean prompt turn (no intervention) must NOT spam savings.log.
        assert not savings_jsonl_path(Path(mgr_cfg.state_dir)).exists()

        mgr.handle_wire_request(
            "claude",
            {
                "hook_event_name": "PreToolUse",
                "session_id": "s-real-model",
                "payload": {
                    "cwd": str(tmp_path),
                    "tool_name": "Edit",
                    "tool_use_id": "tu-1",
                    "tool_input": {
                        "file_path": str(tmp_path / "demo.py"),
                        "old_string": "a",
                        "new_string": "b",
                    },
                    "model": "claude-opus-5-5",
                },
            },
        )
        jsonl_file = savings_jsonl_path(Path(mgr_cfg.state_dir))
        assert jsonl_file.is_file()
        rows = [
            json.loads(line)
            for line in jsonl_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(rows) == 1
        assert rows[0]["model"] == "claude-opus-5-5"
        assert rows[0]["cost_known"] is True
        assert rows[0]["est_saved_usd"] > 0.0
        assert rows[0]["est_saved_cny"] > 0.0
        assert rows[0]["scenario"] == "instruction-drift"
    finally:
        mgr.close_all()


@pytest.mark.parametrize(
    ("mode", "cleanup"),
    [("active", None), ("observe", "daemon_stop"), ("observe", "idle_evict")],
)
def test_neutral_hook_keeps_aux_usage_internal(
    tmp_path: Path, mode: str, cleanup: str | None
) -> None:
    cfg = _cfg(tmp_path, mode=mode)
    state_dir = Path(cfg.state_dir)
    mgr = SessionManager(cfg, environ={})
    sid = "neutral-aux"
    try:
        mgr.handle_wire_request(
            "claude",
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": sid,
                "payload": {"cwd": str(tmp_path), "prompt": "Inspect the repo"},
            },
        )
        root = mgr._roots[("claude", sid)]
        root.ledger.record_usage(
            RawUsageRecord(
                role=UsageRole.TOOL_INTENT,
                model_id="deepseek-chat",
                attempt_id=make_attempt_id("user-plugin", "main", "reqkind-t1", 1),
                status="ok",
                input_tokens=320,
                output_tokens=45,
                cache_read_tokens=0,
                cache_write_tokens=0,
                input_includes_cache=True,
            ),
            revision=0,
        )
        status_snapshot_path(state_dir).write_text(
            json.dumps({"running": True, "pid": os.getpid(), "updated_at": "stale"}),
            encoding="utf-8",
        )
        mgr.handle_wire_request(
            "claude",
            {
                "hook_event_name": "PreToolUse",
                "session_id": sid,
                "payload": {
                    "cwd": str(tmp_path),
                    "tool_name": "Read",
                    "tool_use_id": "read-1",
                    "tool_input": {"file_path": str(tmp_path / "a.txt")},
                },
            },
        )
        events = TelemetryLogger(state_dir).read_events(root_session_id=sid)
        hook = next(event for event in events if event.get("aux_input_tokens") == 320)
        assert hook["written_count"] == 0
        assert hook["aux_output_tokens"] == 45
        assert hook["aux_cost_usd"] > 0
        totals = root.aux_usage_totals
        assert totals["input_tokens"] == 320
        assert totals["output_tokens"] == 45
        assert totals["cost_usd"] == hook["aux_cost_usd"]
        session = SessionLedgerStore(state_dir).get_session(sid)
        assert session is not None
        assert session["aux_usage"] == totals

        assert not savings_log_path(state_dir).exists()
        assert not savings_jsonl_path(state_dir).exists()
        snap = json.loads(status_snapshot_path(state_dir).read_text(encoding="utf-8"))
        assert snap["running"] is True
        assert snap["pid"] == os.getpid()
        assert snap["mode"] == mode
        assert snap["interventions"] == snap["blocks"] == 0
        assert snap["updated_at"] != "stale"
        assert snap["est_saved_tokens"] == 0
        assert snap["est_saved_usd"] == snap["est_saved_cny"] == 0
        assert snap["aux_tokens"] == 365
        assert snap["net_saved_tokens"] == -365

        if cleanup == "daemon_stop":
            assert mgr.record_active_session_summaries() == 0
        elif cleanup == "idle_evict":
            assert mgr.evict_idle_scopes(0.0) == 1
        assert not savings_log_path(state_dir).exists()
    finally:
        mgr.close_all()


# ---------------------------------------------------------------------------
# 2. telemetry.py & export.py: allowed keys + savings_summary rollup
# ---------------------------------------------------------------------------


def test_telemetry_allows_savings_keys_and_export_includes_savings_summary(
    tmp_path: Path,
) -> None:
    assert {"est_saved_tokens", "net_saved_tokens", "subtype"} <= ALLOWED_TELEMETRY_KEYS
    sanitized = sanitize_telemetry_record(
        {
            "event_type": "hook_event",
            "est_saved_tokens": 1500,
            "net_saved_tokens": 1400,
            "subtype": "repeat_read",
            "secret_prompt": "must-be-dropped",
        }
    )
    assert sanitized["est_saved_tokens"] == 1500
    assert sanitized["net_saved_tokens"] == 1400
    assert sanitized["subtype"] == "repeat_read"
    assert "secret_prompt" not in sanitized

    state_dir = tmp_path / "state"
    TelemetryLogger(state_dir).log_event(
        {
            "event_type": "hook_event",
            "root_session_id": "s1",
            "est_saved_tokens": 1500,
            "net_saved_tokens": 1400,
            "subtype": "repeat_read",
        }
    )
    record_savings_event(
        state_dir,
        host="codex",
        session_id="s1",
        tool_name="read_file",
        decision="BLOCK_PRE",
        lever_ids=["A.1"],
        est_saved_input_tokens=1500,
        aux_input_tokens=100,
    )

    out_dir = tmp_path / "export"
    summary = export_rq5_dataset(state_dir, out_dir)
    assert "savings_summary" in summary
    assert summary["savings_summary"]["interventions"] == 1
    assert summary["savings_summary"]["blocks"] == 1
    assert summary["savings_summary"]["net_saved_tokens"] == 1400
    # Existing top-level keys remain intact.
    for key in (
        "schema_version",
        "generated_at",
        "price_version",
        "total_sessions",
        "by_host",
        "by_condition",
        "by_semantic_mode",
        "truncated_sessions",
        "usage_coverage",
        "fail_open",
        "files",
    ):
        assert key in summary

    written_summary = json.loads(
        (out_dir / EXPORT_SUMMARY_FILENAME).read_text(encoding="utf-8")
    )
    assert written_summary["savings_summary"]["net_saved_tokens"] == 1400


# ---------------------------------------------------------------------------
# 3. cli.py: savings subcommand, status rollup, start/stop/install --start
# ---------------------------------------------------------------------------


def test_cli_savings_and_status_surface_savings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    state_dir = tmp_path / "state"
    record_savings_event(
        state_dir,
        host="codex",
        session_id="cli-s1",
        tool_name="exec_command",
        decision="BLOCK_PRE",
        lever_ids=["A.1"],
        est_saved_input_tokens=1000,
        aux_input_tokens=50,
    )
    record_savings_event(
        state_dir,
        host="claude",
        session_id="cli-s2",
        tool_name="Read",
        decision="INJECT",
        lever_ids=["A.2"],
        est_saved_input_tokens=400,
        aux_input_tokens=40,
    )

    rc_text = cli.main(["savings", "--state-dir", str(state_dir)])
    assert rc_text == 0
    text_out = capsys.readouterr().out
    assert "TokenGuard Savings Summary" in text_out
    assert "codex" in text_out
    assert "claude" in text_out

    rc_json = cli.main(
        [
            "savings",
            "--state-dir",
            str(state_dir),
            "--host",
            "codex",
            "--session",
            "cli-s1",
            "--tail",
            "5",
            "--json",
        ]
    )
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["interventions"] == 1
    assert payload["blocks"] == 1
    assert payload["net_saved_tokens"] == 950

    rc_status = cli.main(["status", "--state-dir", str(state_dir), "--json"])
    assert rc_status == 0
    status_payload = json.loads(capsys.readouterr().out)
    # Preserve existing keys and include compact savings summary.
    for key in (
        "ok",
        "config",
        "effective_semantic_mode",
        "key_configured",
        "fail_open_summary",
        "daemon",
        "active_root_sessions",
        "active_scopes",
        "savings",
    ):
        assert key in status_payload
    assert status_payload["savings"]["interventions"] == 2
    assert status_payload["savings"]["blocks"] == 1
    assert status_payload["savings"]["net_saved_tokens"] == 1310


def test_cli_start_daemon_kwargs_and_log_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "state"
    cfg = _cfg(tmp_path)
    save_config(cfg)

    captured: dict[str, Any] = {}
    ping_calls = {"count": 0}

    def _fake_ping(_state: Path, timeout_ms: int = 500) -> dict[str, Any] | None:
        ping_calls["count"] += 1
        if ping_calls["count"] == 1:
            return None
        return {
            "ok": True,
            "pid": 42424,
            "mode": "active",
            "semantic_mode": "local_only",
        }

    class _DummyProc:
        pass

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _DummyProc:
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        # Verify stdout/stderr point to an open daemon.log file handle, not DEVNULL.
        assert kwargs["stdout"] is not subprocess.DEVNULL
        assert kwargs["stderr"] is kwargs["stdout"]
        assert Path(kwargs["stdout"].name) == state_dir / "daemon.log"
        return _DummyProc()

    monkeypatch.setattr(cli, "_ping_body", _fake_ping)
    monkeypatch.setattr(cli.subprocess, "Popen", _fake_popen)

    code, payload = cli._cmd_start(cli._build_parser().parse_args(["start"]), state_dir)
    assert code == 0
    assert payload["started"] is True
    assert payload["log_path"] == str(state_dir / "daemon.log")
    assert (state_dir / "daemon.log").is_file()
    if os.name != "nt":
        assert captured["kwargs"].get("start_new_session") is True
        assert stat.S_IMODE((state_dir / "daemon.log").stat().st_mode) == 0o600

    # Verify Windows creation flags fallback drops DETACHED_PROCESS.
    monkeypatch.setattr(cli.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(
        cli.subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200, raising=False
    )
    monkeypatch.setattr(cli.subprocess, "DETACHED_PROCESS", 0x00000008, raising=False)
    flags = cli._windows_daemon_creationflags()
    assert flags & 0x08000000
    assert flags & 0x00000200
    assert not (flags & 0x00000008)


def test_cli_stop_cleans_stale_runtime_files_when_dead(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    state_dir = tmp_path / "state"
    cfg = _cfg(tmp_path)
    save_config(cfg)

    info_file = daemon_info_path(state_dir)
    sock_file = Path(effective_pipe_address(cfg))
    sock_file.parent.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        sock_file.write_text("stale", encoding="utf-8")
    info_file.write_text(
        json.dumps({"pid": 99999999, "address": str(sock_file)}),
        encoding="utf-8",
    )

    rc = cli.main(["stop", "--state-dir", str(state_dir), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["already_stopped"] is True
    assert payload["cleaned_stale"] is True
    assert not info_file.exists()
    if os.name != "nt":
        assert not sock_file.exists()


def test_cli_install_start_and_no_start_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    started_dirs: list[Path] = []

    def _fake_cmd_start(_args: Any, state_dir: Path) -> tuple[int, dict[str, Any]]:
        started_dirs.append(state_dir)
        return 0, {"ok": True, "started": True, "pid": 12345}

    monkeypatch.setattr(cli, "_cmd_start", _fake_cmd_start)

    state1 = tmp_path / "state1"
    rc1 = cli.main(
        [
            "install",
            "--state-dir",
            str(state1),
            "--local-only",
            "--no-start",
            "--claude-settings",
            str(tmp_path / "c1" / "settings.json"),
            "--codex-home",
            str(tmp_path / "co1"),
            "--dsh-home",
            str(tmp_path / "d1"),
            "--json",
        ]
    )
    payload1 = json.loads(capsys.readouterr().out)
    assert rc1 == 0
    assert "daemon" not in payload1
    assert started_dirs == []

    state2 = tmp_path / "state2"
    rc2 = cli.main(
        [
            "install",
            "--state-dir",
            str(state2),
            "--local-only",
            "--start",
            "--claude-settings",
            str(tmp_path / "c2" / "settings.json"),
            "--codex-home",
            str(tmp_path / "co2"),
            "--dsh-home",
            str(tmp_path / "d2"),
            "--json",
        ]
    )
    payload2 = json.loads(capsys.readouterr().out)
    assert rc2 == 0
    assert payload2["daemon"]["started"] is True
    assert started_dirs == [state2.resolve(strict=False)]


# ---------------------------------------------------------------------------
# 4. daemon.py: timeout ceiling, PID-alive socket lock, periodic idle eviction
# ---------------------------------------------------------------------------


def test_daemon_request_timeout_ceiling(tmp_path: Path) -> None:
    cfg_default = _cfg(tmp_path, semantic_timeout_ms=6000)
    daemon_default = UserPluginDaemon(cfg_default)
    assert daemon_default._request_timeout_s >= 7.5

    cfg_large = _cfg(tmp_path, semantic_timeout_ms=9000)
    daemon_large = UserPluginDaemon(cfg_large)
    assert daemon_large._request_timeout_s >= 10.5

    daemon_explicit = UserPluginDaemon(cfg_default, request_timeout_s=0.25)
    assert daemon_explicit._request_timeout_s == pytest.approx(0.25)


@pytest.mark.skipif(os.name == "nt", reason="POSIX socket PID-lock test")
def test_daemon_pid_alive_lock_protects_live_socket_and_recovers_stale(
    tmp_path: Path,
) -> None:
    cfg = _cfg(tmp_path)
    save_config(cfg)

    # 1) Live daemon cannot be hijacked by a second daemon on the same state_dir.
    daemon1 = UserPluginDaemon(cfg, max_workers=2)
    daemon1.start_background()
    try:
        sock_path = Path(daemon1.address)
        info_path = daemon_info_path(cfg.state_dir)
        assert sock_path.exists()
        assert info_path.is_file()

        daemon2 = UserPluginDaemon(cfg, max_workers=2)
        with pytest.raises(RuntimeError, match="daemon_already_running"):
            daemon2.start_background()
        # Stopping the failed second daemon must not delete the live daemon's files.
        daemon2.stop()
        assert sock_path.exists()
        assert info_path.is_file()
        assert daemon1.is_running
    finally:
        daemon1.stop()

    # 2) Separate live PID recorded in daemon_info.json also blocks hijacking.
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"])
    try:
        sock_path = Path(effective_pipe_address(cfg))
        sock_path.parent.mkdir(parents=True, exist_ok=True)
        sock_path.write_text("live-owner-placeholder", encoding="utf-8")
        daemon_info_path(cfg.state_dir).write_text(
            json.dumps({"pid": sleeper.pid, "address": str(sock_path)}),
            encoding="utf-8",
        )
        daemon3 = UserPluginDaemon(cfg, max_workers=2)
        with pytest.raises(
            RuntimeError, match=f"daemon_already_running:pid={sleeper.pid}"
        ):
            daemon3.start_background()
        assert sock_path.exists()
    finally:
        sleeper.terminate()
        sleeper.wait(timeout=5)

    # 3) Dead PID + stale socket file is cleanly recovered.
    daemon_info_path(cfg.state_dir).write_text(
        json.dumps({"pid": 99999999, "address": str(sock_path)}),
        encoding="utf-8",
    )
    daemon4 = UserPluginDaemon(cfg, max_workers=2)
    daemon4.start_background()
    try:
        assert daemon4.is_running
        info = json.loads(
            daemon_info_path(cfg.state_dir).read_text(encoding="utf-8")
        )
        assert info["pid"] == os.getpid()
    finally:
        daemon4.stop()


def test_daemon_periodic_idle_eviction_thread(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    evict_called = threading.Event()
    seen_ttls: list[float] = []

    class _FakeSessionManager:
        def status_snapshot(self) -> dict[str, Any]:
            return {
                "mode": "active",
                "semantic_mode": "local_only",
                "effective_preset": "W1-MATURE-V29",
                "active_root_sessions": 0,
                "active_scopes": 0,
                "totals": {},
            }

        def evict_idle_scopes(self, max_idle_s: float) -> int:
            seen_ttls.append(max_idle_s)
            evict_called.set()
            return 1

        def close_all(self) -> None:
            return None

    daemon = UserPluginDaemon(
        cfg,
        max_workers=2,
        evict_interval_s=0.05,
        idle_scope_ttl_s=12.5,
        session_manager=_FakeSessionManager(),  # type: ignore[arg-type]
    )
    daemon.start_background()
    try:
        assert evict_called.wait(timeout=2.0)
        assert seen_ttls and seen_ttls[0] == pytest.approx(12.5)
    finally:
        daemon.stop()
    assert daemon._evict_thread is None


# ---------------------------------------------------------------------------
# 5. Main-model vs aux-model pricing separation & export aux_usage fallback
# ---------------------------------------------------------------------------


def test_pricing_separation_main_vs_aux_and_never_deepseek_fallback(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"

    # 1) Separate main_model (claude-sonnet-4-6) and aux_model (deepseek-chat)
    rec_known = record_savings_event(
        state_dir,
        host="claude",
        session_id="p-1",
        tool_name="Read",
        decision="BLOCK_PRE",
        lever_ids=["A.1"],
        est_saved_input_tokens=100_000,
        est_saved_output_tokens=10_000,
        aux_input_tokens=10_000,
        aux_output_tokens=1_000,
        main_model="claude-sonnet-4-6",
        aux_model="deepseek-chat",
    )
    assert rec_known["accounting_kind"] == "heuristic_estimate"
    assert rec_known["main_model"] == "claude-sonnet-4-6"
    assert rec_known["aux_model"] == "deepseek-chat"
    assert rec_known["est_saved_usd_known"] is True
    # Claude Sonnet 4.6: $3/1M in + $15/1M out => 0.3 + 0.15 = $0.45
    assert rec_known["est_saved_usd"] == pytest.approx(0.45, abs=1e-6)
    # DeepSeek chat: $0.14/1M in + $0.28/1M out => 0.0014 + 0.00028 = $0.00168
    assert rec_known["aux_cost_usd"] == pytest.approx(0.00168, abs=1e-6)
    assert rec_known["net_saved_usd"] == pytest.approx(0.45 - 0.00168, abs=1e-6)

    # 2) Unknown/None main_model must set est_saved_usd=0.0, known=False (NO DeepSeek fallback!)
    rec_none = record_savings_event(
        state_dir,
        host="codex",
        session_id="p-2",
        tool_name="read_file",
        decision="BLOCK_PRE",
        est_saved_input_tokens=100_000,
        est_saved_output_tokens=10_000,
        aux_input_tokens=10_000,
        aux_output_tokens=1_000,
        main_model=None,
        aux_model="deepseek-chat",
    )
    assert rec_none["est_saved_usd"] == 0.0
    assert rec_none["est_saved_usd_known"] is False
    assert rec_none["main_model"] is None
    assert rec_none["aux_model"] == "deepseek-chat"
    assert rec_none["aux_cost_usd"] == pytest.approx(0.00168, abs=1e-6)
    assert rec_none["net_saved_usd"] == pytest.approx(-0.00168, abs=1e-6)

    rec_unpriced = record_savings_event(
        state_dir,
        host="dsh",
        session_id="p-3",
        tool_name="read",
        decision="BLOCK_PRE",
        est_saved_input_tokens=50_000,
        main_model="local-custom-unpriced-7b",
        aux_model="deepseek-chat",
        aux_cost_usd=0.0005,
    )
    assert rec_unpriced["est_saved_usd"] == 0.0
    assert rec_unpriced["est_saved_usd_known"] is False
    assert rec_unpriced["aux_cost_usd"] == pytest.approx(0.0005, abs=1e-8)

    # 3) Legacy model= parameter remains backwards-compatible
    rec_legacy = record_savings_event(
        state_dir,
        host="codex",
        session_id="p-4",
        tool_name="read_file",
        decision="BLOCK_PRE",
        est_saved_input_tokens=100_000,
        model="gpt-5-codex",
    )
    assert rec_legacy["main_model"] == "gpt-5-codex"
    assert rec_legacy["model"] == "gpt-5-codex"
    assert rec_legacy["est_saved_usd_known"] is True
    assert rec_legacy["est_saved_usd"] == pytest.approx(0.125, abs=1e-6)


def test_export_aux_usage_fallback_accepts_short_and_prefixed_keys(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    ledger = SessionLedgerStore(state_dir)
    # Short keys as written by sessions.py:_flush_aux_usage
    ledger.upsert_session(
        "sess-short",
        host="codex",
        condition="active",
        aux_usage={"input_tokens": 1200, "output_tokens": 300, "cost_usd": 0.00025},
    )
    # Prefixed keys
    ledger.upsert_session(
        "sess-prefixed",
        host="claude",
        condition="active",
        aux_usage={
            "aux_input_tokens": 2400,
            "aux_output_tokens": 600,
            "aux_cost_usd": 0.00055,
        },
    )

    out_dir = tmp_path / "export"
    export_rq5_dataset(state_dir, out_dir)
    rows = {
        row["root_session_id"]: row
        for row in (
            json.loads(line)
            for line in (out_dir / EXPORT_JSONL_FILENAME)
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        )
    }
    assert rows["sess-short"]["aux_input_tokens"] == 1200
    assert rows["sess-short"]["aux_output_tokens"] == 300
    assert rows["sess-short"]["aux_cost_usd"] == pytest.approx(0.00025, abs=1e-8)

    assert rows["sess-prefixed"]["aux_input_tokens"] == 2400
    assert rows["sess-prefixed"]["aux_output_tokens"] == 600
    assert rows["sess-prefixed"]["aux_cost_usd"] == pytest.approx(0.00055, abs=1e-8)


# ---------------------------------------------------------------------------
# 6. Bounded size rotation across config, savings, telemetry, cli, hook_client
# ---------------------------------------------------------------------------


def test_rotate_file_if_oversized_bounds_backups_and_permissions(
    tmp_path: Path,
) -> None:
    log = tmp_path / "sample.log"
    # Missing file -> False, no exception
    assert rotate_file_if_oversized(log, max_bytes=10, backups=2) is False
    # Undersized -> False
    log.write_text("short", encoding="utf-8")
    assert rotate_file_if_oversized(log, max_bytes=100, backups=2) is False

    # Trigger 3 rotations with backups=2; .3 must never exist
    for idx in range(1, 4):
        log.write_text(f"payload-{idx}-" + ("x" * 20), encoding="utf-8")
        assert rotate_file_if_oversized(log, max_bytes=10, backups=2) is True
        assert not log.exists()

    b1 = tmp_path / "sample.log.1"
    b2 = tmp_path / "sample.log.2"
    b3 = tmp_path / "sample.log.3"
    assert b1.is_file() and b1.read_text(encoding="utf-8").startswith("payload-3-")
    assert b2.is_file() and b2.read_text(encoding="utf-8").startswith("payload-2-")
    assert not b3.exists()
    if os.name != "nt":
        assert stat.S_IMODE(b1.stat().st_mode) == 0o600
        assert stat.S_IMODE(b2.stat().st_mode) == 0o600


def test_log_rotation_wired_into_savings_telemetry_cli_and_hook_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "state"

    # savings.py rotation
    monkeypatch.setattr(savings_mod, "SAVINGS_JSONL_MAX_BYTES", 100)
    monkeypatch.setattr(savings_mod, "SAVINGS_LOG_MAX_BYTES", 100)
    for idx in range(3):
        record_savings_event(
            state_dir,
            host="codex",
            session_id=f"rot-{idx}",
            tool_name="read_file",
            decision="BLOCK_PRE",
            est_saved_input_tokens=500,
            main_model="gpt-5-codex",
        )
    assert (state_dir / "savings.jsonl.1").is_file()
    assert (state_dir / "savings.log.1").is_file()

    # telemetry.py rotation
    monkeypatch.setattr(telemetry_mod, "TELEMETRY_MAX_BYTES", 80)
    logger = TelemetryLogger(state_dir)
    for idx in range(3):
        logger.log_event({"event_type": "hook_event", "root_session_id": f"t-{idx}"})
    assert (state_dir / "telemetry.jsonl.1").is_file()

    # cli.py daemon.log rotation on start
    save_config(_cfg(tmp_path))
    daemon_log = state_dir / "daemon.log"
    daemon_log.write_text("z" * 200, encoding="utf-8")
    monkeypatch.setattr(cli, "DAEMON_LOG_MAX_BYTES", 100)
    ping_seq = {"n": 0}

    def _fake_ping(_sd: Path, timeout_ms: int = 500) -> dict[str, Any] | None:
        ping_seq["n"] += 1
        return None if ping_seq["n"] == 1 else {"ok": True, "pid": 111, "mode": "active", "semantic_mode": "local_only"}

    with monkeypatch.context() as mp:
        mp.setattr(cli, "_ping_body", _fake_ping)
        mp.setattr(cli.subprocess, "Popen", lambda *a, **kw: object())
        rc, _payload = cli._cmd_start(
            cli._build_parser().parse_args(["start"]), state_dir
        )
    assert rc == 0
    assert (state_dir / "daemon.log.1").is_file()

    # hook_client.py fail_open.log inline rotation + standalone -S -I check
    monkeypatch.setattr(hook_client, "FAIL_OPEN_LOG_MAX_BYTES", 80)
    for idx in range(3):
        hook_client._record_fail_open(
            state_dir, host="codex", reason=f"daemon_offline_{idx}", latency_ms=1.5
        )
    assert (state_dir / "fail_open.log.1").is_file()

    # Standalone python -S -I check: hook_client must run with zero src.* imports
    client_file = Path(hook_client.__file__).resolve()
    proc = subprocess.run(
        [
            sys.executable,
            "-S",
            "-I",
            "-X",
            "utf8",
            str(client_file),
            "--host",
            "codex",
            "--state-dir",
            str(tmp_path / "isolated_state"),
        ],
        input=b'{"hook_event_name":"PreToolUse","session_id":"s1"}\n',
        capture_output=True,
        timeout=10.0,
    )
    assert proc.returncode == 0
    assert json.loads(proc.stdout.decode("utf-8").strip()) == {}


# ---------------------------------------------------------------------------
# 7. savings --watch & report --session
# ---------------------------------------------------------------------------


def test_watch_savings_log_banner_before_first_intervention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = savings_log_path(tmp_path)
    banner = f"Watching {log} (press Ctrl+C to stop)...\n"

    class WatchStream(io.StringIO):
        def flush(self) -> None:
            self.flushed = self.getvalue()
            super().flush()

    stream = WatchStream()
    monkeypatch.setattr(sys, "stdout", stream)

    def _fake_sleep(_dt: float) -> None:
        if log.exists():
            assert stream.flushed == banner + log.read_text(encoding="utf-8")
            raise KeyboardInterrupt
        assert stream.getvalue() == banner
        assert stream.flushed == banner
        record_savings_event(
            tmp_path,
            host="claude",
            session_id="first",
            tool_name="Read",
            decision="BLOCK_PRE",
            est_saved_input_tokens=1000,
        )

    monkeypatch.setattr(cli.time, "sleep", _fake_sleep)
    assert cli.main(["savings", "--watch", "--state-dir", str(tmp_path)]) == 0
    assert "session=first" in stream.getvalue()


def test_watch_savings_log_tail_append_rotation_and_keyboard_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = tmp_path / "savings.log"
    log.write_text(
        "[t1] [codex] session=s1 line1\n"
        "[t2] [codex] session=s1 line2\n"
        "[t3] [codex] session=s1 line3\n",
        encoding="utf-8",
    )

    step = {"i": 0}

    def _fake_sleep(_dt: float) -> None:
        step["i"] += 1
        if step["i"] == 1:
            # Append a new line
            with log.open("a", encoding="utf-8") as fh:
                fh.write("[t4] [codex] session=s1 line4\n")
        elif step["i"] == 2:
            # Rotate file (new inode)
            os.replace(log, tmp_path / "savings.log.1")
            log.write_text("[t5] [codex] session=s1 after_rotate\n", encoding="utf-8")
        elif step["i"] == 3:
            # Truncate in place
            log.write_text("[t6] [codex] session=s1 trunc\n", encoding="utf-8")
        else:
            raise KeyboardInterrupt

    monkeypatch.setattr(cli.time, "sleep", _fake_sleep)
    buf = io.StringIO()
    rc = cli._watch_savings_log(log, tail=2, interval=0.01, out=buf)
    assert rc == 0
    lines = buf.getvalue().splitlines()
    assert lines == [
        f"Watching {log} (press Ctrl+C to stop)...",
        "[t2] [codex] session=s1 line2",
        "[t3] [codex] session=s1 line3",
        "[t4] [codex] session=s1 line4",
        "[t5] [codex] session=s1 after_rotate",
        "[t6] [codex] session=s1 trunc",
    ]


@pytest.mark.parametrize("replacement", [b"new\n", b"new extended\n"])
def test_watch_savings_log_replays_same_file_after_rewrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replacement: bytes
) -> None:
    log = savings_log_path(tmp_path)
    log.write_bytes(b"old\n")
    original = log.stat()

    def rewrite(_interval: float) -> None:
        log.write_bytes(replacement)
        current = log.stat()
        assert (current.st_dev, current.st_ino) == (original.st_dev, original.st_ino)

    monkeypatch.setattr(cli.time, "sleep", rewrite)
    stream = io.StringIO()
    assert cli._watch_savings_log(log, out=stream, max_iterations=1) == 0
    assert stream.getvalue().splitlines() == [
        f"Watching {log} (press Ctrl+C to stop)...",
        "old",
        replacement.decode().rstrip("\n"),
    ]


@pytest.mark.parametrize(
    ("extra_line", "suffix_size"),
    [(b"", 80), (b"extra trailing line\n", 80), (b"", 64 * 1024 + 80)],
    ids=["same-size", "larger", "multiple-hash-chunks"],
)
def test_watch_savings_log_replays_rewrite_with_unchanged_suffix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra_line: bytes, suffix_size: int
) -> None:
    log = savings_log_path(tmp_path)
    suffix = b"B" * suffix_size + b"\n"
    initial = b"AAAA\n" + suffix
    rewritten = b"CCCC\n" + suffix + extra_line
    log.write_bytes(initial)
    original = log.stat()

    def rewrite(_interval: float) -> None:
        log.write_bytes(rewritten)
        current = log.stat()
        assert (current.st_dev, current.st_ino) == (original.st_dev, original.st_ino)

    monkeypatch.setattr(cli.time, "sleep", rewrite)
    stream = io.StringIO()
    assert cli._watch_savings_log(log, out=stream, max_iterations=1) == 0
    assert stream.getvalue() == (
        f"Watching {log} (press Ctrl+C to stop)...\n"
        + (initial + rewritten).decode("utf-8")
    )


@pytest.mark.parametrize("prefix", [b"", b"old\n"])
def test_watch_savings_log_waits_for_complete_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: bytes
) -> None:
    log = savings_log_path(tmp_path)
    log.write_bytes(prefix + b"part")
    writes = iter([b"ial\nnext \xe2", b"\x82", b"\xac\n"])

    def append(_interval: float) -> None:
        with log.open("ab") as handle:
            handle.write(next(writes))

    monkeypatch.setattr(cli.time, "sleep", append)
    stream = io.StringIO()
    assert cli._watch_savings_log(log, out=stream, max_iterations=3) == 0
    assert stream.getvalue().splitlines() == [
        f"Watching {log} (press Ctrl+C to stop)...",
        *prefix.decode().splitlines(),
        "partial",
        "next €",
    ]


@pytest.mark.parametrize(
    ("host", "command"),
    [
        (
            "claude",
            "'E:/Program Files (x86)/tokenguard.exe' _hook --host claude --state-dir 'E:/my state'",
        ),
        (
            "codex",
            '("E:/Program Files (x86)/tokenguard.exe" _hook --state-dir "E:/my state" --host codex)',
        ),
        (
            "codex",
            "& 'E:/Program Files (x86)/tokenguard.exe' _hook --state-dir 'E:/my state' --host codex",
        ),
    ],
    ids=["git-bash", "grouped-cmd", "powershell"],
)
def test_binary_release_validates_windows_hook_command(host: str, command: str) -> None:
    exe = PureWindowsPath("E:/Program Files (x86)/tokenguard.exe")
    state = PureWindowsPath("E:/my state")
    assert build_binary_release._matches_windows_hook_command(command, exe, host, state)
    assert not build_binary_release._matches_windows_hook_command(
        command, exe, host, state / "other"
    )
    assert not build_binary_release._matches_windows_hook_command(command + ")", exe, host, state)


@pytest.mark.parametrize("shell_exe", ["powershell", "powershell.exe", "pwsh", "pwsh.exe"])
@pytest.mark.parametrize(
    "switches",
    [
        "-NoProfile -NonInteractive -EncodedCommand",
        "-NonInteractive -NoProfile -EncodedCommand",
        "-NoLogo -ExecutionPolicy Bypass -noprofile -enc",
        "-E",
    ],
)
def test_binary_release_validates_encoded_windows_codex_hook_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shell_exe: str, switches: str
) -> None:
    monkeypatch.setattr(installer, "_is_windows", lambda: True)
    exe = tmp_path / "tokenguard.exe"
    (tmp_path / "_internal").mkdir()
    state = tmp_path / "%TEMP% & O'Brien’s state"
    command = installer.build_codex_hook_command(exe, tmp_path / "hook_client.py", state)
    assert command.startswith("powershell.exe -NoProfile -NonInteractive -EncodedCommand ")
    payload = command.rsplit(" ", 1)[1]
    command = f"{shell_exe} {switches} {payload}"
    assert build_binary_release._matches_windows_hook_command(command, exe, "codex", state)
    assert not build_binary_release._matches_windows_hook_command(command, exe, "claude", state)
    for invalid_command in (
        f"{shell_exe} {switches}",
        f"{shell_exe} {switches} invalid-base64!",
        f"{shell_exe} {switches} /w==",
        f"{command} -NoLogo",
        f"{shell_exe} -Command {switches} {payload}",
        f"{shell_exe} -ExecutionPolicy {switches} {payload}",
        f"{shell_exe} {switches}\n{payload}",
    ):
        assert not build_binary_release._matches_windows_hook_command(
            invalid_command, exe, "codex", state
        )


def test_ledger_only_aux_usage_reaches_savings_report_and_status(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sid = "aux-only"
    SessionLedgerStore(tmp_path).upsert_session(
        sid,
        host="claude",
        aux_usage={"input_tokens": 320, "output_tokens": 45, "cost_usd": 0.001},
    )
    expected = {
        "interventions": 0,
        "aux_input_tokens": 320,
        "aux_output_tokens": 45,
        "aux_tokens": 365,
        "aux_cost_usd": 0.001,
        "net_saved_tokens": -365,
        "net_saved_usd": -0.001,
    }

    summary = summarize_savings(tmp_path, session_id=sid, host="claude")
    assert {key: summary[key] for key in expected} == expected
    expected_cny = -0.001 * summary["usd_to_cny_rate"]
    assert summary["net_saved_cny"] == pytest.approx(expected_cny, abs=1e-8)
    assert summary["by_session"][sid]["net_saved_tokens"] == -365
    assert summarize_savings(tmp_path, host="codex")["aux_tokens"] == 0

    assert cli.main(
        ["report", "--session", sid, "--state-dir", str(tmp_path), "--json"]
    ) == 0
    report = json.loads(capsys.readouterr().out)["heuristic_savings"]
    assert {key: report[key] for key in expected} == expected
    assert report["aux_cost_cny"] == pytest.approx(-expected_cny, abs=1e-8)
    assert report["net_saved_cny"] == pytest.approx(expected_cny, abs=1e-8)

    write_status_snapshot(tmp_path, running=True, pid=os.getpid())
    snap = json.loads(status_snapshot_path(tmp_path).read_text(encoding="utf-8"))
    for key in ("aux_tokens", "net_saved_tokens", "net_saved_usd"):
        assert snap[key] == expected[key]
    assert snap["net_saved_cny"] == pytest.approx(expected_cny, abs=1e-6)
    assert cli.main(["status", "--pill", "--state-dir", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == "TG:active | 0 blk | +0 tok ($0.00/¥0.00)"
    assert not savings_log_path(tmp_path).exists()
    assert not savings_jsonl_path(tmp_path).exists()


def test_savings_reconciles_aux_usage_per_session_without_double_counting(
    tmp_path: Path,
) -> None:
    ledger = SessionLedgerStore(tmp_path)
    for sid, ledger_in, ledger_out, ledger_cost in (
        ("equal", 100, 20, 0.001),
        ("extra-in-ledger", 320, 45, 0.003),
        ("extra-in-events", 10, 2, 0.0001),
    ):
        ledger.upsert_session(
            sid,
            host="claude",
            aux_usage={
                "aux_input_tokens": ledger_in,
                "aux_output_tokens": ledger_out,
                "aux_cost_usd": ledger_cost,
            },
        )
        record_savings_event(
            tmp_path,
            host="claude",
            session_id=sid,
            tool_name="Read",
            decision="BLOCK_PRE",
            est_saved_input_tokens=1_000,
            main_model="claude-sonnet-4-6",
            aux_input_tokens=100,
            aux_output_tokens=20,
            aux_cost_usd=0.001,
        )

    summary = summarize_savings(tmp_path)
    assert summary["interventions"] == 3
    assert summary["aux_tokens"] == 120 + 365 + 120
    assert summary["aux_cost_usd"] == pytest.approx(0.005)
    assert summary["net_saved_tokens"] == 3_000 - summary["aux_tokens"]
    assert summary["net_saved_usd"] == pytest.approx(summary["est_saved_usd"] - 0.005)
    assert summary["net_saved_cny"] == pytest.approx(
        summary["est_saved_cny"] - 0.005 * summary["usd_to_cny_rate"], abs=1e-8
    )
    assert summary["by_session"]["equal"]["aux_tokens"] == 120
    assert summary["by_session"]["extra-in-ledger"]["aux_tokens"] == 365
    assert summary["by_session"]["extra-in-events"]["aux_tokens"] == 120
    for path in (savings_log_path(tmp_path), savings_jsonl_path(tmp_path)):
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 3
        assert all("aux_usage" not in line for line in lines)


def test_cli_report_session_side_by_side_heuristic_and_ground_truth(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    state_dir = tmp_path / "state"
    sid = "rep-sess-1"

    # Synthetic Claude native session log
    native_log = tmp_path / f"{sid}.jsonl"
    native_log.write_text(
        json.dumps(
            {
                "type": "assistant",
                "message": {
                    "id": "msg-1",
                    "model": "claude-sonnet-4-6",
                    "usage": {
                        "input_tokens": 10_000,
                        "output_tokens": 2_000,
                        "cache_read_input_tokens": 1_000,
                        "cache_creation_input_tokens": 0,
                    },
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    SessionLedgerStore(state_dir).upsert_session(
        sid,
        host="claude",
        condition="active",
        native_log_path=str(native_log),
        baseline_usage={
            "input_tokens": 2_000,
            "output_tokens": 500,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "model": "claude-sonnet-4-6",
        },
        aux_usage={"input_tokens": 500, "output_tokens": 100, "cost_usd": 0.0001},
    )
    tlog = TelemetryLogger(state_dir)
    tlog.log_event(
        {
            "event_type": "hook_event",
            "host": "claude",
            "root_session_id": sid,
            "proposed_count": 2,
            "written_count": 2,
            "acked_count": 0,
        }
    )
    tlog.log_event(
        {
            "event_type": "ack",
            "host": "claude",
            "root_session_id": sid,
            "acked_count": 1,
        }
    )
    tlog.log_event(
        {
            "event_type": "fail_open",
            "host": "claude",
            "root_session_id": sid,
            "fail_open_reason": "request_timeout",
        }
    )
    record_savings_event(
        state_dir,
        host="claude",
        session_id=sid,
        tool_name="Read",
        decision="BLOCK_PRE",
        lever_ids=["A.1"],
        est_saved_input_tokens=4_000,
        est_saved_output_tokens=200,
        aux_input_tokens=500,
        aux_output_tokens=100,
        main_model="claude-sonnet-4-6",
        aux_model="deepseek-chat",
    )

    rc_json = cli.main(
        ["report", "--session", sid, "--state-dir", str(state_dir), "--json"]
    )
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    hs = payload["heuristic_savings"]
    assert hs["accounting_kind"] == "heuristic_estimate"
    assert hs["interventions"] == 1
    assert hs["blocks"] == 1
    assert hs["est_saved_cny"] > 0.0
    assert hs["net_saved_cny"] is not None
    assert hs["aux_cost_cny"] >= 0.0
    assert hs["usd_to_cny_rate"] > 0.0
    gt = payload["ground_truth"]
    assert gt["usage_coverage"] == "full"
    assert gt["input_tokens"] == 8_000
    assert gt["output_tokens"] == 1_500
    assert gt["main_cost_usd"] is not None and gt["main_cost_usd"] > 0.0
    assert gt["main_cost_cny"] is not None and gt["main_cost_cny"] > 0.0
    assert gt["aux_cost_usd"] == pytest.approx(0.0001, abs=1e-8)
    assert gt["aux_cost_cny"] is not None and gt["aux_cost_cny"] > 0.0
    assert gt["total_cost_usd"] == pytest.approx(
        gt["main_cost_usd"] + gt["aux_cost_usd"], abs=1e-8
    )
    assert gt["total_cost_cny"] is not None and gt["total_cost_cny"] > 0.0
    assert gt["price_source"] in {"builtin", "litellm_cache", "family_fallback"}
    assert gt["proposed_count"] == 2
    assert gt["written_count"] == 2
    assert gt["acked_count"] == 1
    assert gt["fail_open_count"] == 1

    rc_text = cli.main(["report", "--session", sid, "--state-dir", str(state_dir)])
    assert rc_text == 0
    text = capsys.readouterr().out
    assert "Real-Time Heuristic Savings" in text
    assert "Native-Log Ground Truth" in text
    assert "usage_coverage=full" in text
    assert "Cost (USD/CNY):" in text
    assert "$" in text
    assert "¥" in text
    assert "proposed=2 / written=2 / acked=1 | fail_open=1" in text


# ---------------------------------------------------------------------------
# 8. Atomic status.json, status --pill (no IPC), and [SESSION-SUMMARY]
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("estimate", [0, -1])
def test_status_pill_clamps_estimates_with_internal_aux_usage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], estimate: int
) -> None:
    snap = write_status_snapshot(
        tmp_path,
        running=True,
        pid=os.getpid(),
        mode="active",
        interventions=0,
        blocks=0,
        aux_tokens=3600,
        net_saved_tokens=-3600,
        net_saved_usd=-0.0001,
    )
    snap.update(est_saved_tokens=estimate, est_saved_usd=estimate, est_saved_cny=estimate)
    status_snapshot_path(tmp_path).write_text(json.dumps(snap), encoding="utf-8")
    assert cli.main(["status", "--pill", "--state-dir", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == "TG:active | 0 blk | +0 tok ($0.00/¥0.00)"


def test_status_snapshot_size_perms_and_cli_pill_no_ipc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    state_dir = tmp_path / "state"

    # Must NEVER attempt IPC in --pill mode
    def _forbid_ipc(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("status --pill must not perform IPC")

    monkeypatch.setattr(cli, "send_control_request", _forbid_ipc)
    monkeypatch.setattr(cli, "_control_request", _forbid_ipc)

    # 1) Missing status.json -> TG:down
    assert cli.main(["status", "--pill", "--state-dir", str(state_dir)]) == 0
    assert capsys.readouterr().out.strip() == "TG:down"

    # 2) Live running snapshot (<350B, 0600) with dual-currency USD + CNY
    snap = write_status_snapshot(
        state_dir,
        running=True,
        pid=os.getpid(),
        mode="active",
        semantic_mode="full",
        interventions=15,
        blocks=12,
        est_saved_tokens=19_000,
        est_saved_usd=0.052,
        aux_tokens=600,
        net_saved_tokens=18_400,
        net_saved_usd=0.05,
        fail_open_total=0,
        usd_to_cny_rate=6.68,
    )
    snap_file = status_snapshot_path(state_dir)
    assert snap_file.is_file()
    raw_bytes = snap_file.read_bytes()
    assert len(raw_bytes) < 350
    if os.name != "nt":
        assert stat.S_IMODE(snap_file.stat().st_mode) == 0o600
    assert set(snap) == {
        "running",
        "pid",
        "mode",
        "semantic_mode",
        "interventions",
        "blocks",
        "est_saved_tokens",
        "est_saved_usd",
        "est_saved_cny",
        "aux_tokens",
        "net_saved_tokens",
        "net_saved_usd",
        "net_saved_cny",
        "fail_open_total",
        "updated_at",
    }
    assert snap["est_saved_cny"] == pytest.approx(0.052 * 6.68, abs=1e-6)
    assert snap["net_saved_cny"] == pytest.approx(0.05 * 6.68, abs=1e-6)

    assert cli.main(["status", "--pill", "--state-dir", str(state_dir)]) == 0
    assert (
        capsys.readouterr().out.strip()
        == "TG:active | 12 blk | +19.0k tok ($0.05/¥0.35)"
    )

    # Legacy snapshots without CNY estimates use the configured exchange rate.
    legacy_snap = dict(snap)
    legacy_snap.pop("est_saved_cny")
    monkeypatch.setenv("TOKENGUARD_USD_TO_CNY", "7.0")
    snap_file.write_text(json.dumps(legacy_snap), encoding="utf-8")
    assert cli.main(["status", "--pill", "--state-dir", str(state_dir)]) == 0
    assert (
        capsys.readouterr().out.strip()
        == "TG:active | 12 blk | +19.0k tok ($0.05/¥0.36)"
    )

    # 3) Dead PID -> TG:down
    write_status_snapshot(
        state_dir,
        running=True,
        pid=99999999,
        mode="active",
        semantic_mode="local_only",
    )
    assert cli.main(["status", "--pill", "--state-dir", str(state_dir)]) == 0
    assert capsys.readouterr().out.strip() == "TG:down"

    # 4) Off mode -> TG:off
    write_status_snapshot(
        state_dir,
        running=False,
        pid=None,
        mode="off",
        semantic_mode="local_only",
    )
    assert cli.main(["status", "--pill", "--state-dir", str(state_dir)]) == 0
    assert capsys.readouterr().out.strip() == "TG:off"


def test_session_summary_on_idle_eviction_and_daemon_lifecycle_status_json(
    tmp_path: Path,
) -> None:
    cfg = _cfg(tmp_path)
    save_config(cfg)
    state_dir = Path(cfg.state_dir)

    # Direct record_session_summary writes single-line [SESSION-SUMMARY] with 0600
    record_savings_event(
        state_dir,
        host="codex",
        session_id="sum-1",
        tool_name="read_file",
        decision="BLOCK_PRE",
        est_saved_input_tokens=1000,
        main_model="gpt-5-codex",
    )
    line = record_session_summary(
        state_dir, host="codex", session_id="sum-1", reason="manual"
    )
    assert "[SESSION-SUMMARY]" in line
    assert "session=sum-1" in line
    assert "reason=manual" in line
    assert "$" in line
    assert "/ ¥" in line

    # Daemon lifecycle updates status.json on start, set_mode, and stop + writes summaries
    daemon = UserPluginDaemon(cfg, max_workers=2, evict_interval_s=0)
    daemon.start_background()
    try:
        snap_start = json.loads(status_snapshot_path(state_dir).read_text(encoding="utf-8"))
        assert snap_start["running"] is True
        assert snap_start["pid"] == os.getpid()
        assert snap_start["mode"] == "active"

        # Enroll a session so daemon stop triggers [SESSION-SUMMARY]
        daemon.session_manager.handle_wire_request(
            "claude",
            {
                "kind": "hook",
                "event_id": "ev-sum-stop",
                "session_id": "stop-sess-1",
                "hook_event_name": "PreToolUse",
                "payload": {
                    "hook_event_name": "PreToolUse",
                    "session_id": "stop-sess-1",
                    "tool_name": "Read",
                    "tool_input": {"file_path": str(tmp_path / "a.txt")},
                    "tool_use_id": "call-1",
                    "cwd": str(tmp_path),
                },
            },
        )

        # set_mode refreshes status.json
        resp = send_control_request(
            state_dir, "set_mode", payload={"mode": "observe"}
        )
        assert resp["body"]["ok"] is True
        snap_mode = json.loads(status_snapshot_path(state_dir).read_text(encoding="utf-8"))
        assert snap_mode["mode"] == "observe"
        assert snap_mode["running"] is True
    finally:
        daemon.stop()

    snap_stop = json.loads(status_snapshot_path(state_dir).read_text(encoding="utf-8"))
    assert snap_stop["running"] is False
    assert snap_stop["pid"] is None

    log_text = savings_log_path(state_dir).read_text(encoding="utf-8")
    assert "[SESSION-SUMMARY]" in log_text
    assert "session=stop-sess-1" in log_text
    assert "reason=daemon_stop" in log_text

    # Idle eviction also writes [SESSION-SUMMARY]
    mgr = SessionManager(cfg, environ={})
    mgr.handle_wire_request(
        "claude",
        {
            "kind": "hook",
            "event_id": "ev-idle-1",
            "session_id": "idle-sess-1",
            "hook_event_name": "PreToolUse",
            "payload": {
                "hook_event_name": "PreToolUse",
                "session_id": "idle-sess-1",
                "tool_name": "Read",
                "tool_input": {"file_path": str(tmp_path / "b.txt")},
                "tool_use_id": "call-2",
                "cwd": str(tmp_path),
            },
        },
    )
    assert mgr.evict_idle_scopes(0.0) == 1
    log_text2 = savings_log_path(state_dir).read_text(encoding="utf-8")
    assert "session=idle-sess-1" in log_text2
    assert "reason=idle_evict" in log_text2


# ---------------------------------------------------------------------------
# 9. Opt-in debug audit (0600) + spills relocation & pruning
# ---------------------------------------------------------------------------


def test_opt_in_debug_audit_and_spills_relocation_and_pruning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1) Default: audit_path is None
    cfg_default = _cfg(tmp_path)
    mgr_default = SessionManager(cfg_default, environ={})
    mgr_default.handle_wire_request(
        "claude",
        {
            "kind": "hook",
            "event_id": "ev-no-audit",
            "session_id": "no-audit-s1",
            "hook_event_name": "PreToolUse",
            "payload": {
                "hook_event_name": "PreToolUse",
                "session_id": "no-audit-s1",
                "tool_name": "Read",
                "tool_input": {"file_path": str(tmp_path / "f1.txt")},
                "tool_use_id": "c1",
                "cwd": str(tmp_path),
            },
        },
    )
    default_scope = next(iter(mgr_default._scopes.values()))
    # Without opt-in, sessions.py passes audit_path=None so policy.py uses hashed default,
    # NOT the opt-in human-named audit/<session_id>.jsonl.
    assert (
        default_scope.session.governor._audit_path
        != Path(cfg_default.state_dir) / "audit" / "no-audit-s1.jsonl"
    )

    # 2) Opt-in via TOKENGUARD_DEBUG_AUDIT=1
    cfg_env = _cfg(tmp_path, state_dir=str(tmp_path / "state_env"))
    mgr_env = SessionManager(cfg_env, environ={"TOKENGUARD_DEBUG_AUDIT": "1"})
    mgr_env.handle_wire_request(
        "claude",
        {
            "kind": "hook",
            "event_id": "ev-env-audit",
            "session_id": "env-audit-s1",
            "hook_event_name": "PreToolUse",
            "payload": {
                "hook_event_name": "PreToolUse",
                "session_id": "env-audit-s1",
                "tool_name": "Read",
                "tool_input": {"file_path": str(tmp_path / "f2.txt")},
                "tool_use_id": "c2",
                "cwd": str(tmp_path),
            },
        },
    )
    env_scope = next(iter(mgr_env._scopes.values()))
    expected_audit = Path(cfg_env.state_dir) / "audit" / "env-audit-s1.jsonl"
    assert env_scope.session.governor._audit_path == expected_audit
    # Verify _append_audit enforces 0600 permissions
    class _DummyAuditRecord:
        def to_dict(self) -> dict[str, Any]:
            return {"delivery_id": "d-1", "decision": "allow"}

    env_scope.session.governor._append_audit(_DummyAuditRecord())  # type: ignore[arg-type]
    assert expected_audit.is_file()
    if os.name != "nt":
        assert stat.S_IMODE(expected_audit.stat().st_mode) == 0o600

    # 3) Opt-in via cfg.rq5["debug_audit"] = True
    cfg_rq5 = _cfg(
        tmp_path,
        state_dir=str(tmp_path / "state_rq5"),
        rq5={"debug_audit": True},
    )
    mgr_rq5 = SessionManager(cfg_rq5, environ={})
    mgr_rq5.handle_wire_request(
        "claude",
        {
            "kind": "hook",
            "event_id": "ev-rq5-audit",
            "session_id": "rq5-audit-s1",
            "hook_event_name": "PreToolUse",
            "payload": {
                "hook_event_name": "PreToolUse",
                "session_id": "rq5-audit-s1",
                "tool_name": "Read",
                "tool_input": {"file_path": str(tmp_path / "f3.txt")},
                "tool_use_id": "c3",
                "cwd": str(tmp_path),
            },
        },
    )
    rq5_scope = next(iter(mgr_rq5._scopes.values()))
    assert (
        rq5_scope.session.governor._audit_path
        == Path(cfg_rq5.state_dir) / "audit" / "rq5-audit-s1.jsonl"
    )

    # 4) Daemon sets TOKENGUARD_SPILL_ROOT, spill files get 0600, and stale spills/audits are pruned
    prev_spill = os.environ.get("TOKENGUARD_SPILL_ROOT")
    monkeypatch.delenv("RQ4_NATIVE_ROOT", raising=False)
    monkeypatch.delenv("RQ4_STATE_DIR", raising=False)
    cfg_spill = _cfg(tmp_path, state_dir=str(tmp_path / "state_spill"))
    save_config(cfg_spill)
    daemon = UserPluginDaemon(
        cfg_spill, max_workers=2, evict_interval_s=0, idle_scope_ttl_s=60.0
    )
    daemon.start_background()
    try:
        expected_spill_root = Path(cfg_spill.state_dir) / "spills"
        assert os.environ.get("TOKENGUARD_SPILL_ROOT") == str(expected_spill_root)

        # Write a real spill via governor._v3_write_spill into state_dir/spills with 0600
        spill_path = rq5_scope.session.governor._v3_write_spill(
            "large output text",
            call_id="spill-call-1",
            cwd=str(tmp_path / "unrelated_workspace"),
        )
        assert spill_path.parent == expected_spill_root
        assert spill_path.is_file()
        if os.name != "nt":
            assert stat.S_IMODE(spill_path.stat().st_mode) == 0o600

        # Create one stale spill (>60s) and one fresh spill, plus one stale audit (>7d) and one fresh audit
        now = time.time()
        stale_spill = expected_spill_root / "stale.txt"
        stale_spill.write_text("old", encoding="utf-8")
        os.utime(stale_spill, (now - 300, now - 300))

        audit_dir = Path(cfg_spill.state_dir) / "audit"
        audit_dir.mkdir(parents=True, exist_ok=True)
        stale_audit = audit_dir / "old_sess.jsonl"
        stale_audit.write_text("{}\n", encoding="utf-8")
        os.utime(stale_audit, (now - 8 * 86400, now - 8 * 86400))
        fresh_audit = audit_dir / "fresh_sess.jsonl"
        fresh_audit.write_text("{}\n", encoding="utf-8")

        spills_removed, audits_removed = daemon._prune_stale_artifacts(now=now)
        assert spills_removed == 1
        assert audits_removed == 1
        assert not stale_spill.exists()
        assert spill_path.exists()
        assert not stale_audit.exists()
        assert fresh_audit.exists()
    finally:
        daemon.stop()
        if prev_spill is None:
            os.environ.pop("TOKENGUARD_SPILL_ROOT", None)
        else:
            os.environ["TOKENGUARD_SPILL_ROOT"] = prev_spill


def test_codex_payload_main_model_fallback_and_no_deepseek_pricing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex interventions use payload model when baseline_usage lacks one, else None."""
    from src.harness.user_plugin import sessions as sessions_mod
    from src.harness.user_plugin.usage import UsageSnapshot

    def _empty_usage(host: str, session_id: str, **_kwargs: Any) -> UsageSnapshot:
        return UsageSnapshot(
            host=host,
            session_id=session_id,
            source_path=None,
            input_tokens=0,
            output_tokens=0,
            cache_read_tokens=0,
            cache_write_tokens=0,
            reasoning_tokens=0,
            total_tokens=0,
            model=None,
            usage_coverage="missing",
            missing_reason="not_found",
        )

    monkeypatch.setattr(sessions_mod, "extract_session_usage", _empty_usage)
    cfg = _cfg(tmp_path, mode="active", state_dir=str(tmp_path / "state_codex"))
    mgr = SessionManager(cfg, environ={})

    # 1) Codex payload carries explicit model="gpt-5-codex" -> priced with gpt-5-codex
    mgr.handle_wire_request(
        "codex",
        {
            "kind": "hook",
            "event_id": "cx-m1",
            "session_id": "codex-with-model",
            "hook_event_name": "PreToolUse",
            "model": "gpt-5-codex",
            "payload": {
                "hook_event_name": "PreToolUse",
                "session_id": "codex-with-model",
                "turn_id": "turn-m1",
                "tool_name": "exec_command",
                "tool_input": {"cmd": "git diff"},
                "tool_use_id": "call-m1",
                "cwd": str(tmp_path),
            },
        },
    )

    # 2) Codex payload omits model -> main_model=None, est_saved_usd_known=False (NEVER DeepSeek)
    mgr.handle_wire_request(
        "codex",
        {
            "kind": "hook",
            "event_id": "cx-m2",
            "session_id": "codex-no-model",
            "hook_event_name": "PreToolUse",
            "payload": {
                "hook_event_name": "PreToolUse",
                "session_id": "codex-no-model",
                "turn_id": "turn-m2",
                "tool_name": "exec_command",
                "tool_input": {"cmd": "git diff"},
                "tool_use_id": "call-m2",
                "cwd": str(tmp_path),
            },
        },
    )

    rows = [
        json.loads(line)
        for line in savings_jsonl_path(cfg.state_dir)
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    by_sid = {row["session_id"]: row for row in rows}
    with_model = by_sid["codex-with-model"]
    assert with_model["main_model"] == "gpt-5-codex"
    assert with_model["est_saved_total_tokens"] > 0
    assert with_model["est_saved_usd_known"] is True
    assert with_model["est_saved_usd"] > 0.0

    no_model = by_sid["codex-no-model"]
    assert no_model["main_model"] is None
    assert no_model["est_saved_total_tokens"] > 0
    assert no_model["est_saved_usd_known"] is False
    assert no_model["est_saved_usd"] == 0.0


def test_litellm_cache_dual_currency_install_v30_and_zero_savings_steering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from src.harness.user_plugin.policy import FULL_PRESET
    from src.harness.user_plugin.usage import pricing_cache_path

    # 1) LiteLLM pricing cache is honored by record_savings_event and report --session.
    state_dir = tmp_path / "cache_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    pricing_cache_path(state_dir).write_text(
        json.dumps(
            {
                "updated_at": time.time(),
                "price_version": "litellm-cache-test",
                "models": {
                    "custom-frontier-9": {
                        "input_per_1m": 4.0,
                        "output_per_1m": 20.0,
                        "cache_read_per_1m": 0.4,
                        "cache_write_per_1m": 0.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    rec = record_savings_event(
        state_dir,
        host="codex",
        session_id="cache-s1",
        tool_name="exec_command",
        decision="BLOCK_PRE",
        lever_ids=["A.1"],
        est_saved_input_tokens=100_000,
        est_saved_output_tokens=10_000,
        main_model="custom-frontier-9",
        usd_to_cny_rate=7.0,
    )
    assert rec["price_source"] == "litellm_cache"
    assert rec["est_saved_usd"] == pytest.approx(0.6, abs=1e-6)
    assert rec["est_saved_cny"] == pytest.approx(4.2, abs=1e-6)

    # report --session also resolves LiteLLM cache pricing with dual currency.
    native_log = tmp_path / "cache-s1.jsonl"
    native_log.write_text(
        json.dumps(
            {
                "type": "assistant",
                "message": {
                    "id": "m-cache-1",
                    "model": "custom-frontier-9",
                    "usage": {
                        "input_tokens": 50_000,
                        "output_tokens": 5_000,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                    },
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    SessionLedgerStore(state_dir).upsert_session(
        "cache-s1",
        host="claude",
        condition="active",
        native_log_path=str(native_log),
    )
    rc_rep = cli.main(
        ["report", "--session", "cache-s1", "--state-dir", str(state_dir), "--json"]
    )
    assert rc_rep == 0
    rep_payload = json.loads(capsys.readouterr().out)
    assert rep_payload["ground_truth"]["price_source"] == "litellm_cache"
    assert rep_payload["ground_truth"]["main_cost_usd"] == pytest.approx(0.3, abs=1e-6)
    assert rep_payload["ground_truth"]["main_cost_cny"] is not None
    assert rep_payload["ground_truth"]["main_cost_cny"] > 0.0

    # --watch --session filter matches session=cache-s1 lines cleanly.
    record_savings_event(
        state_dir,
        host="codex",
        session_id="other-s2",
        tool_name="exec_command",
        decision="BLOCK_PRE",
        lever_ids=["A.1"],
        est_saved_input_tokens=1000,
        main_model="custom-frontier-9",
    )
    buf = io.StringIO()
    monkeypatch.setattr(cli.time, "sleep", lambda _dt: None)
    assert (
        cli._watch_savings_log(
            savings_log_path(state_dir),
            tail=10,
            interval=0.01,
            session_id="cache-s1",
            out=buf,
            max_iterations=0,
        )
        == 0
    )
    watched_lines = buf.getvalue().splitlines()
    assert len(watched_lines) == 2
    assert watched_lines[0] == f"Watching {savings_log_path(state_dir)} (press Ctrl+C to stop)..."
    assert "session=cache-s1" in watched_lines[1]
    assert "aux=" not in watched_lines[1]

    # 2) tokenguard install defaults to W1-MATURE-V30 (via FULL_PRESET).
    install_state = tmp_path / "install_v30"
    rc = cli.main(
        [
            "install",
            "--state-dir",
            str(install_state),
            "--local-only",
            "--claude-settings",
            str(tmp_path / "cl" / "settings.json"),
            "--codex-home",
            str(tmp_path / "co"),
            "--dsh-home",
            str(tmp_path / "dsh"),
            "--json",
        ]
    )
    assert rc == 0
    install_payload = json.loads(capsys.readouterr().out)
    assert install_payload["config"]["preset"] == FULL_PRESET
    assert install_payload["config"]["preset"] == "W1-MATURE-V30"

    # 3) Zero-savings steering (turn1, turn_delta, post_compact_reanchor) must NOT
    #    pollute savings.jsonl / savings.log, while still logging telemetry with est_saved=0.
    steer_state = tmp_path / "steer_state"
    mgr = SessionManager(_cfg(tmp_path, state_dir=str(steer_state)), environ={})
    try:
        mgr.handle_wire_request(
            "codex",
            {
                "kind": "hook",
                "event_id": "st-1",
                "session_id": "steer-s1",
                "hook_event_name": "UserPromptSubmit",
                "payload": {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": "steer-s1",
                    "turn_id": "t1",
                    "prompt": "Inspect main.py",
                    "cwd": str(tmp_path),
                },
            },
        )
        mgr.handle_wire_request(
            "codex",
            {
                "kind": "hook",
                "event_id": "st-2",
                "session_id": "steer-s1",
                "hook_event_name": "UserPromptSubmit",
                "payload": {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": "steer-s1",
                    "turn_id": "t2",
                    "prompt": "Check tests too",
                    "cwd": str(tmp_path),
                },
            },
        )
        mgr.handle_wire_request(
            "codex",
            {
                "kind": "hook",
                "event_id": "st-pc",
                "session_id": "steer-s1",
                "hook_event_name": "PostCompact",
                "payload": {
                    "hook_event_name": "PostCompact",
                    "session_id": "steer-s1",
                    "turn_id": "t2",
                    "trigger": "auto",
                    "model": "gpt-5.3-codex",
                    "transcript_path": None,
                    "cwd": str(tmp_path),
                },
            },
        )
        mgr.handle_wire_request(
            "codex",
            {
                "kind": "hook",
                "event_id": "st-3",
                "session_id": "steer-s1",
                "hook_event_name": "UserPromptSubmit",
                "payload": {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": "steer-s1",
                    "turn_id": "t3",
                    "prompt": "Continue after compact",
                    "cwd": str(tmp_path),
                },
            },
        )
    finally:
        mgr.close_all()

    assert not savings_jsonl_path(steer_state).exists()
    assert not savings_log_path(steer_state).exists()
    telem_events = TelemetryLogger(steer_state).read_events(
        root_session_id="steer-s1"
    )
    telem_levers = {
        lever
        for ev in telem_events
        for lever in (ev.get("lever_ids") or [])
    }
    assert {
        "turn1_concise_steering",
        "turn_delta_steering",
        "post_compact_reanchor",
    } <= telem_levers
    for ev in telem_events:
        if set(ev.get("lever_ids") or ()) & {
            "turn1_concise_steering",
            "turn_delta_steering",
            "post_compact_reanchor",
        }:
            assert ev["est_saved_tokens"] == 0
