"""Cold-start lazy-import and zero-lingering-thread tests for Hook CLIs (P1-06/P1-07)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from src.engine.agent_adapters.native_session import Binding
from src.engine.detection.redundancy.online_policy import AblationArm
from src.engine.detection.redundancy.online_runtime import POLICY_REVISION
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
from src.harness.native_session import serve_run, stop_run
from src.harness.receipt_store import Receipt, SessionKey

ROOT = Path(__file__).resolve().parents[2]

_FORBIDDEN_COLD_MODULES = (
    "sqlalchemy",
    "src.engine.detection.redundancy.online_engine",
    "src.engine.agent_adapters.codex",
    "src.engine.agent_adapters.claude",
    "src.harness.profile.session_profile",
)


def _run_probe(code: str, *, env_extra: dict[str, str] | None = None, stdin_text: str = "") -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        input=stdin_text,
        capture_output=True,
        text=True,
        env=env,
        cwd=str(ROOT),
        timeout=30,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_claude_hook_cli_online_route_skips_heavy_imports_and_leaves_no_threads(
    tmp_path: Path,
) -> None:
    """P1-06/P1-07: RQ4_ONLINE_ENGINE=1 must not import sqlalchemy or engine modules."""

    probe = (
        "import io, json, sys, threading\n"
        "from src.harness.hooks import cli\n"
        "buf_out = io.StringIO()\n"
        "rc = cli.main(io.StringIO('{\"hook_event_name\":\"PreToolUse\",\"session_id\":\"s1\",\"tool_name\":\"Read\"}'), buf_out)\n"
        "loaded = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in %r)]\n"
        "non_main = [t.name for t in threading.enumerate() if t is not threading.main_thread() and t.is_alive()]\n"
        "print(json.dumps({'rc': rc, 'out': buf_out.getvalue().strip(), 'loaded': loaded, 'threads': non_main}))\n"
    ) % (_FORBIDDEN_COLD_MODULES,)

    result = _run_probe(
        probe,
        env_extra={
            "RQ4_ONLINE_ENGINE": "1",
            "RQ4_STATE_DIR": str(tmp_path / "missing_pipe"),
        },
    )
    assert result["rc"] == 0
    assert result["out"] == "{}"
    assert result["loaded"] == [], f"Heavy modules loaded on cold start: {result['loaded']}"
    assert result["threads"] == [], f"Lingering threads on exit: {result['threads']}"


def test_codex_hook_cli_runner_route_skips_heavy_imports_and_talks_to_live_serve_run(
    tmp_path: Path,
) -> None:
    """P1-06/P1-07: codex_hook_cli with RQ4_STATE_DIR speaks pure-stdlib wire protocol
    to live serve_run without importing CodexOnlineHookBridge or engine modules."""

    state_dir = tmp_path / "codex_state"
    state_dir.mkdir(parents=True, exist_ok=True)
    scope = ("codex", "run-cold", "sess-cold", "main", 0)
    key = SessionKey(
        host="codex",
        run_id="run-cold",
        session_id="sess-cold",
        actor="main",
        generation=0,
        arm="empty_plugin",
        revision=POLICY_REVISION,
        version="0.160.0",
    )
    binding = Binding(
        scope=scope,
        version="0.160.0",
        arm=AblationArm.EMPTY_PLUGIN,
        revision=POLICY_REVISION,
        ledger=TrajectoryLedger(task_id="t", harness="codex", model_id="m"),
        audit_path=tmp_path / "audit.jsonl",
        semantic=None,
        capabilities=frozenset({"pre_tool_deny"}),
        path_platform="windows" if os.name == "nt" else "posix",
    )
    seen_events: list[dict] = []

    def dispatch(_binding, event):
        seen_events.append(dict(event))
        return Receipt(seq=len(seen_events), body={"hookSpecificOutput": {"hookEventName": "PreToolUse"}}, delivery_ids=())

    serve_run(state_dir, {key: binding}, dispatch)
    try:
        payload = json.dumps(
            {
                "hook_event_name": "PreToolUse",
                "session_id": "sess-cold",
                "turn_id": "t1",
                "tool_use_id": "call-1",
                "tool_name": "read_file",
                "tool_input": {"path": "README.md"},
            }
        )
        probe = (
            "import io, json, sys, threading\n"
            "from src.harness.hooks import codex_hook_cli\n"
            "buf_out = io.StringIO()\n"
            "rc = codex_hook_cli.run_codex_hook(io.StringIO(sys.stdin.read()), buf_out, state_dir=%r)\n"
            "loaded = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in %r)]\n"
            "non_main = [t.name for t in threading.enumerate() if t is not threading.main_thread() and t.is_alive()]\n"
            "print(json.dumps({'rc': rc, 'out': json.loads(buf_out.getvalue()), 'loaded': loaded, 'threads': non_main}))\n"
        ) % (str(state_dir), _FORBIDDEN_COLD_MODULES)
        result = _run_probe(probe, stdin_text=payload)
    finally:
        stop_run(state_dir)

    assert result["rc"] == 0
    assert result["out"] == {"hookSpecificOutput": {"hookEventName": "PreToolUse"}}
    assert len(seen_events) == 1
    assert result["loaded"] == [], f"Heavy modules loaded on cold start: {result['loaded']}"
    assert result["threads"] == [], f"Lingering threads on exit: {result['threads']}"
