from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from threading import Timer
from types import SimpleNamespace

import psutil
import pytest

from src.harness.user_plugin import judge_native
from src.harness.user_plugin.judge_contracts import (
    CancellationToken,
    HostContext,
    JudgeBudget,
    JudgeRequest,
    SemanticJudgeBackend,
)
from src.harness.user_plugin.judge_native import (
    ALL_NATIVE_CLI_HOSTS,
    AntigravityNativeBackend,
    ClaudeNativeBackend,
    CodexNativeBackend,
    CursorNativeBackend,
    DshNativeBackend,
    create_native_cli_backend,
    format_judge_prompt,
)
from src.harness.user_plugin.judge_process import (
    IsolatedProcessResult,
    build_isolated_env,
    resolve_cli_executable,
    run_isolated_cli,
)

_SETTINGS = '{"disableAllHooks":true}'
_CODEX_ARGS = [
    "-a", "never", "exec", "--ephemeral", "--json", "--skip-git-repo-check",
    "--sandbox", "read-only", "-c", "features.hooks=false", "-c", "features.shell_tool=false",
    "-c", "features.apps=false", "-c", "features.plugins=false",
    "-c", "features.multi_agent=false", "-c", "mcp_servers={}",
    "-c", 'history.persistence="none"', "-c", 'web_search="disabled"',
    "-c", 'model_reasoning_effort="low"',
]
_SCHEMA = {"type": "object", "properties": {"bans": {"type": "array"}}}
_ANSWER = '{"bans":["test"]}'


def _request(host, **kwargs):
    return JudgeRequest(
        host=host,
        purpose="request_kind",
        messages=({"role": "system", "content": "Classifier."}, {"role": "user", "content": "Example."}),
        attempt_id="example-attempt",
        **kwargs,
    )


def _infer(backend, request=None, *, cancel=None):
    return backend.infer(
        request or _request(backend.host), deadline=time.monotonic() + 15, cancel=cancel,
    )


def _fake_process(stdout="", stderr="", exit_code=0, **kwargs):
    return IsolatedProcessResult(exit_code, stdout, stderr, latency_ms=4, run_id="run", **{
        "timed_out": False, "cancelled": False, **kwargs,
    })


def _jsonl(*events):
    return "\n".join(json.dumps(event) for event in events)


def test_isolated_env_whitelists_os_settings_and_forces_bypass():
    env = build_isolated_env(
        {
            "PATH": "test-path", "HOME": "test-home", "XDG_CONFIG_HOME": "xdg",
            "LC_ALL": "locale", "https_proxy": "http://proxy.invalid",
            "SSL_CERT_FILE": "cert", "CLAUDE_CONFIG_DIR": "claude",
            "CODEX_HOME": "codex", "DSH_HOME": "dsh", "GEMINI_CONFIG_DIR": "gemini",
            "ANTHROPIC_API_KEY": "test-fake-key-000", "OPENAI_API_KEY": "test-fake-key-000",
            "TOKENGUARD_JUDGE_DEPTH": "999",
        },
        run_id="example-id",
        extra_env={"TOKENGUARD_BYPASS": "0", "TOKENGUARD_ROLE": "wrong"},
    )
    assert {name.upper(): value for name, value in env.items()} == {
        "PATH": "test-path", "HOME": "test-home", "XDG_CONFIG_HOME": "xdg",
        "LC_ALL": "locale", "HTTPS_PROXY": "http://proxy.invalid",
        "SSL_CERT_FILE": "cert", "CLAUDE_CONFIG_DIR": "claude",
        "CODEX_HOME": "codex", "DSH_HOME": "dsh", "GEMINI_CONFIG_DIR": "gemini",
        "TOKENGUARD_BYPASS": "1", "TOKENGUARD_ROLE": "semantic_judge",
        "TOKENGUARD_JUDGE_DEPTH": "1", "TOKENGUARD_JUDGE_RUN_ID": "example-id",
    }


def test_runner_uses_fresh_cwd_and_stdin(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".claude").mkdir()
    script = tmp_path / "judge fake.py"
    script.write_text(
        "import json, os, sys\n"
        "print(json.dumps(dict(cwd=os.getcwd(), files=os.listdir(),\n"
        "    markers={k: v for k, v in os.environ.items() if k.startswith('TOKENGUARD_')},\n"
        "    unrelated='OPENAI_API_KEY' in os.environ,\n"
        "    prompt=sys.stdin.buffer.read().decode('utf-8'))))\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("OPENAI_API_KEY", "test-fake-key-000")
    result = run_isolated_cli(
        [sys.executable, str(script)], stdin_text="prompt 文\n", timeout_s=5, run_id="judge-123",
    )
    assert result.exit_code == 0, result
    assert result.error is None
    payload = json.loads(result.stdout)
    assert payload["prompt"] == "prompt 文\n"
    assert payload["markers"] == {
        "TOKENGUARD_BYPASS": "1", "TOKENGUARD_ROLE": "semantic_judge",
        "TOKENGUARD_JUDGE_DEPTH": "1", "TOKENGUARD_JUDGE_RUN_ID": "judge-123",
    }
    assert payload["files"] == [] and not payload["unrelated"]
    cwd = Path(payload["cwd"])
    assert cwd != tmp_path and cwd.name.startswith("tg_judge_")
    assert not cwd.exists()


@pytest.mark.parametrize("termination", ["timeout", "cancel"])
def test_runner_kills_descendants_even_after_parent_exits(tmp_path, termination):
    pid_path = tmp_path / "child.pid"
    script = tmp_path / "launcher.py"
    script.write_text(
        "import pathlib, subprocess, sys\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "pathlib.Path(sys.argv[1]).write_text(str(child.pid), encoding='ascii')\n",
        encoding="utf-8",
    )
    cancel = CancellationToken()
    timer = Timer(1.5, cancel.cancel)
    if termination == "cancel":
        timer.start()
    try:
        result = run_isolated_cli(
            [sys.executable, str(script), str(pid_path)],
            stdin_text="", timeout_s=1.5 if termination == "timeout" else 8,
            cancel=cancel,
        )
        assert result.timed_out == (termination == "timeout"), result
        assert result.cancelled == (termination == "cancel"), result
        assert result.error is None
        pid = int(pid_path.read_text(encoding="ascii"))
        try:
            child = psutil.Process(pid)
            assert child.status() == psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            pass
    finally:
        timer.cancel()
        if pid_path.exists():
            try:
                child = psutil.Process(int(pid_path.read_text(encoding="ascii")))
                if child.status() != psutil.STATUS_ZOMBIE:
                    child.kill()
            except psutil.NoSuchProcess:
                pass


def test_timeout_with_stdin_larger_than_pipe_buffer():
    result = run_isolated_cli(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin_text="x" * 1024 * 1024, timeout_s=0.3,
    )
    assert result.timed_out and result.error is None
    assert result.latency_ms < 3000


def test_runner_missing_binary_and_pre_cancel(tmp_path):
    argv = [str(tmp_path / "missing.exe")]
    result = run_isolated_cli(argv, stdin_text="", timeout_s=1)
    assert result.exit_code == -1 and result.error == "FileNotFoundError"
    token = CancellationToken()
    token.cancel()
    result = run_isolated_cli(argv, stdin_text="", timeout_s=1, cancel=token)
    assert result.cancelled and not result.timed_out and result.error is None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows CLI shims")
def test_windows_prefers_exe_and_preserves_batch_arguments(tmp_path):
    shared = tmp_path / "path with space 文"
    shared.mkdir()
    script = shared / "echo args.py"
    script.write_text("import json, sys\nprint(json.dumps(sys.argv[1:]))\n", encoding="utf-8")
    cmd = shared / "agent.cmd"
    cmd.write_bytes(b'@echo off\r\n"%TG_TEST_PYTHON%" "%TG_TEST_SCRIPT%" %*\r\n')
    exe = tmp_path / "agent.exe"
    exe.touch()
    env = {"Path": os.pathsep.join((str(shared), str(tmp_path)))}
    assert resolve_cli_executable(("agent",), env) == exe
    assert resolve_cli_executable(("agent.cmd",), env) == cmd
    args = ["--settings", _SETTINGS, "--tools", "", "two words 文"]
    result = run_isolated_cli(
        [str(cmd), *args], stdin_text="", timeout_s=5,
        extra_env={"TG_TEST_PYTHON": sys.executable, "TG_TEST_SCRIPT": str(script)},
    )
    assert result.exit_code == 0, result
    assert json.loads(result.stdout) == args
    rejected = run_isolated_cli([str(cmd), '"& dir'], stdin_text="", timeout_s=5)
    assert rejected.error == "ValueError"


@pytest.mark.parametrize(("host", "backend_type"), [
    ("claude", ClaudeNativeBackend), ("codex", CodexNativeBackend), ("dsh", DshNativeBackend),
    ("antigravity", AntigravityNativeBackend), ("cursor", CursorNativeBackend),
])
def test_native_backend_protocol_and_probe(host, backend_type, tmp_path):
    backend = create_native_cli_backend(host, executable_override=sys.executable)
    assert isinstance(backend, backend_type)
    assert isinstance(backend, SemanticJudgeBackend)
    assert backend.backend_id == f"native_cli:{host}" and backend.backend_kind == "host_cli"
    available = backend.probe(HostContext(host))
    assert available.available and available.hooks_disabled and available.workspace_isolated
    if host == "codex":
        assert available.mcp_disabled is True
    assert Path(available.executable_path) == Path(sys.executable)
    missing_backend = create_native_cli_backend(host, executable_override=tmp_path / "missing")
    missing = missing_backend.probe(HostContext(host))
    assert not missing.available and missing.reason == "cli_not_found"
    assert _infer(missing_backend).status == "unavailable"
    backend.close()


def test_factory_and_cursor_editor_only(tmp_path):
    assert ALL_NATIVE_CLI_HOSTS == ("claude", "codex", "dsh", "antigravity", "cursor")
    assert create_native_cli_backend("unknown") is None
    editor = tmp_path / "cursor.cmd"
    editor.touch()
    ctx = HostContext("cursor", environ={"PATH": str(tmp_path)})
    assert not CursorNativeBackend().probe(ctx).available
    assert not CursorNativeBackend(executable_override=editor).probe(ctx).available


@pytest.mark.parametrize(("host", "argv", "stdout", "usage", "actual_model"), [
    (
        "claude",
        ["-p", "--model", "haiku", "--output-format", "json", "--no-session-persistence",
         "--disable-slash-commands", "--tools", "", "--strict-mcp-config", "--max-turns",
         "1", "--settings", _SETTINGS],
        _jsonl({"result": "fallback", "structured_output": json.loads(_ANSWER),
                "usage": {"input_tokens": 12, "output_tokens": 11, "cache_read_input_tokens": 3,
                          "cache_creation_input_tokens": 5},
                "total_cost_usd": 0.002, "modelUsage": {"claude-haiku": {"outputTokens": 11}}}),
        (20, 11, 3, 5, 0.002), "claude-haiku",
    ),
    (
        "codex", [*_CODEX_ARGS, "-"],
        _jsonl({"type": "thread.started"},
               {"type": "item.completed", "item": {"type": "reasoning", "text": "skip"}},
               {"type": "item.completed", "item": {"type": "agent_message", "text": _ANSWER}},
               {"type": "turn.completed", "usage": {"input_tokens": 20, "output_tokens": 11,
                                                    "cached_input_tokens": 3}}),
        (20, 11, 3, 0, None), None,
    ),
    (
        "dsh", ["--profile", "headless", "--json", "-"],
        _jsonl({"type": "session"}, {"type": "text", "text": "stream fragment"},
               {"type": "status", "phase": "step_end", "usage": {"inputTokens": 10, "outputTokens": 6}},
               {"type": "status", "phase": "step_end", "usage": {
                   "inputTokens": 10, "outputTokens": 5, "cacheReadTokens": 3}},
               {"type": "final", "text": _ANSWER, "model": "deepseek-flash"}),
        (20, 11, 3, 0, None), "deepseek-flash",
    ),
    (
        "antigravity",
        ["--no-server", "--effort", "low", "--output-format", "json",
         "--disable-slash-commands", "--print-timeout", "9s"],
        _jsonl({"status": "SUCCESS", "response": _ANSWER,
                "usage": {"input_tokens": 20, "output_tokens": 11, "cache_read_tokens": 3},
                "model": "gemini-flash"}),
        (20, 11, 3, 0, None), "gemini-flash",
    ),
    (
        "cursor", ["-p", "--mode", "ask", "--trust", "--output-format", "json"],
        _jsonl({"type": "result", "result": _ANSWER,
                "usage": {"inputTokens": 12, "outputTokens": 11, "cacheReadTokens": 5, "cacheWriteTokens": 3},
                "model": "cursor-test"}),
        (20, 11, 5, 3, None), "cursor-test",
    ),
])
def test_native_argv_output_parser_and_usage(
    monkeypatch, tmp_path, host, argv, stdout, usage, actual_model,
):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "missing-codex"))
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "GEMINI_API_KEY", "CURSOR_API_KEY"):
        monkeypatch.setenv(key, "test-fake-key-000")
    observed = {}

    def run(command, **kwargs):
        observed.update(argv=command, **kwargs)
        if host == "dsh":
            dsh_home = Path(kwargs["extra_env"]["DSH_HOME"])
            observed["patch"] = json.loads((dsh_home / "cordis.patch.yml").read_text(encoding="utf-8"))
        return _fake_process(stdout=stdout)

    monkeypatch.setattr(judge_native, "run_isolated_cli", run)
    backend = create_native_cli_backend(host, model_override="auto-cheap", executable_override=sys.executable)
    request = _request(host, json_schema=_SCHEMA, budget=JudgeBudget(timeout_ms=9750))
    result = _infer(backend, request)
    if host == "antigravity":
        assert observed["argv"] == [sys.executable, *argv, f"-p={format_judge_prompt(request)}"]
        assert observed["stdin_text"] == ""
    else:
        assert observed["argv"] == [sys.executable, *argv]
        assert observed["stdin_text"] == format_judge_prompt(request)
    assert "auto-cheap" not in observed["argv"]
    assert observed["run_id"] == result.attempt_id == request.attempt_id
    expected_key = {
        "claude": "ANTHROPIC_API_KEY", "codex": "OPENAI_API_KEY", "dsh": "DEEPSEEK_API_KEY",
        "antigravity": "GEMINI_API_KEY", "cursor": "CURSOR_API_KEY",
    }[host]
    assert {key for key in observed["extra_env"] if key.endswith("_API_KEY")} == {expected_key}
    if host == "dsh":
        assert observed["patch"][0]["config"] == {"provider": "deepseek-official", "model": "deepseek-flash"}
        assert not Path(observed["extra_env"]["DSH_HOME"]).exists()
    assert result.status == "ok" and result.parsed == json.loads(_ANSWER)
    assert result.actual_model == actual_model
    assert (
        result.usage.input_tokens, result.usage.output_tokens, result.usage.cache_read_tokens,
        result.usage.cache_write_tokens, result.usage.cost_usd,
    ) == usage


@pytest.mark.parametrize(("host", "model_args"), [
    ("claude", ("--model", "provider/custom-model")),
    ("codex", ("-m", "provider/custom-model")),
    ("dsh", ()),
    ("antigravity", ("--model", "provider/custom-model")),
    ("cursor", ("--model", "provider/custom-model")),
])
def test_native_explicit_model(monkeypatch, host, model_args):
    def run(argv, *, extra_env, **kwargs):
        if model_args:
            flag, value = model_args
            assert argv[argv.index(flag) + 1] == value
        else:
            patch = Path(extra_env["DSH_HOME"]) / "cordis.patch.yml"
            assert json.loads(patch.read_text(encoding="utf-8"))[0]["config"] == {
                "provider": "provider", "model": "custom-model",
            }
        return _fake_process(exit_code=1)

    monkeypatch.setattr(judge_native, "run_isolated_cli", run)
    backend = create_native_cli_backend(host, model_override="provider/custom-model", executable_override=sys.executable)
    assert _infer(backend).requested_model == "provider/custom-model"


def test_codex_cache_uses_only_eligible_structural_slugs(monkeypatch, tmp_path):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    cache = tmp_path / "models_cache.json"
    cache.write_text(
        json.dumps({"models": [
            {"slug": "standard", "display_name": "cheap"},
            {"slug": "gpt-hidden-luna", "visibility": "hide"},
            {"slug": "gpt-6-luna", "visibility": "list"},
            {"slug": "gpt-5-mini", "visibility": "list"},
        ]}),
        encoding="utf-8",
    )
    seen = []

    def run(argv, **kwargs):
        seen.append(argv)
        return _fake_process()

    monkeypatch.setattr(judge_native, "run_isolated_cli", run)
    backend = CodexNativeBackend(executable_override=sys.executable)
    # Known accessible low-tier model (gpt-5-mini) is preferred over gpt-6-luna.
    assert backend.resolve_model(HostContext("codex")).resolved_model == "gpt-5-mini"
    assert _infer(backend).requested_model == "gpt-5-mini"
    assert seen[-1] == [sys.executable, *_CODEX_ARGS, "-m", "gpt-5-mini", "-"]
    cache.write_text("broken", encoding="utf-8")
    assert backend.resolve_model(HostContext("codex")) is None
    _infer(backend)
    assert seen[-1] == [sys.executable, *_CODEX_ARGS, "-"]


def test_codex_recovers_from_http_400_model_rejected_and_caches_working_model(monkeypatch, tmp_path):
    cache = tmp_path / "models_cache.json"
    cache.write_text(
        json.dumps({"models": [
            {"slug": "gpt-6-luna", "visibility": "list", "priority": 9},
        ]}),
        encoding="utf-8",
    )
    tried = []

    def run(argv, **kwargs):
        model = argv[argv.index("-m") + 1] if "-m" in argv else None
        tried.append(model)
        if model in {"gpt-6-luna", "gpt-5.6-luna"}:
            return _fake_process(
                exit_code=1,
                stdout=_jsonl(
                    {"type": "thread.started"},
                    {
                        "type": "error",
                        "message": json.dumps({
                            "type": "error",
                            "status": 400,
                            "error": {
                                "code": "model_not_found",
                                "subreason": "model_not_in_accessible_catalog",
                            },
                        }),
                    },
                ),
                stderr="ERROR codex_models_manager::manager: failed to refresh available models: timeout waiting for child process to exit",
            )
        return _fake_process(
            stdout=_jsonl(
                {"type": "thread.started"},
                {"type": "item.completed", "item": {"type": "agent_message", "text": _ANSWER}},
                {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}},
            )
        )

    monkeypatch.setattr(judge_native, "run_isolated_cli", run)
    backend = CodexNativeBackend(executable_override=sys.executable, environ={"CODEX_HOME": str(tmp_path)})
    res1 = _infer(backend)
    assert res1.ok and res1.requested_model == "gpt-5-mini"
    assert tried == ["gpt-6-luna", "gpt-5.6-luna", "gpt-5-mini"]
    # Second call uses cached verified model immediately without retrying rejected slugs.
    tried.clear()
    res2 = _infer(backend)
    assert res2.ok and res2.requested_model == "gpt-5-mini"
    assert tried == ["gpt-5-mini"]


def test_codex_omits_model_flag_as_final_fallback(monkeypatch, tmp_path):
    (tmp_path / "models_cache.json").write_text(
        json.dumps({"models": [{"slug": "gpt-6-luna", "visibility": "list"}]}),
        encoding="utf-8",
    )
    tried = []

    def run(argv, **kwargs):
        model = argv[argv.index("-m") + 1] if "-m" in argv else None
        tried.append(model)
        if model is not None:
            return _fake_process(exit_code=1, stderr="model_not_found")
        return _fake_process(
            stdout=_jsonl(
                {"type": "item.completed", "item": {"type": "agent_message", "text": _ANSWER}},
            )
        )

    monkeypatch.setattr(judge_native, "run_isolated_cli", run)
    backend = CodexNativeBackend(executable_override=sys.executable, environ={"CODEX_HOME": str(tmp_path)})
    res = _infer(backend)
    assert res.ok and res.requested_model is None
    assert tried[-1] is None


def test_native_env_propagation_auth_vars_tier_dsh_home_and_jsonl_banners(monkeypatch, tmp_path):
    # 1. Claude preserves ANTHROPIC_AUTH_TOKEN & ANTHROPIC_DEFAULT_HAIKU_MODEL and honors tier="default".
    observed = {}

    def run_claude(argv, **kwargs):
        observed.update(argv=argv, **kwargs)
        return _fake_process(
            stdout="WARNING: experimental banner\n" + _jsonl({"type": "result", "result": _ANSWER})
        )

    monkeypatch.setattr(judge_native, "run_isolated_cli", run_claude)
    claude_env = {
        "PATH": os.environ.get("PATH", ""),
        "ANTHROPIC_AUTH_TOKEN": "test-auth-tok",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": "claude-haiku-custom",
    }
    claude = ClaudeNativeBackend(executable_override=sys.executable)
    req = replace(_request("claude", model_tier="default"), metadata={"_host_environ": claude_env})
    res = _infer(claude, req)
    assert res.ok and "--model" not in observed["argv"]
    assert observed["extra_env"]["ANTHROPIC_AUTH_TOKEN"] == "test-auth-tok"
    assert observed["extra_env"]["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "claude-haiku-custom"

    # 2. DshNativeBackend preserves existing DSH_HOME config/credentials without touching real home.
    real_dsh = tmp_path / "real_dsh"
    real_dsh.mkdir()
    (real_dsh / "auth.json").write_text('{"token":"keep"}', encoding="utf-8")
    (real_dsh / "cordis.patch.yml").write_text("user-hooks", encoding="utf-8")
    copied_auth = {}

    def run_dsh(argv, **kwargs):
        dsh_home = Path(kwargs["extra_env"]["DSH_HOME"])
        copied_auth["exists"] = (dsh_home / "auth.json").is_file()
        copied_auth["patch"] = json.loads((dsh_home / "cordis.patch.yml").read_text(encoding="utf-8"))
        return _fake_process(stdout="Banner line\n" + _jsonl({"type": "final", "text": _ANSWER}))

    monkeypatch.setattr(judge_native, "run_isolated_cli", run_dsh)
    dsh = DshNativeBackend(executable_override=sys.executable, environ={"DSH_HOME": str(real_dsh)})
    assert _infer(dsh).ok
    assert copied_auth["exists"] is True
    assert (real_dsh / "cordis.patch.yml").read_text(encoding="utf-8") == "user-hooks"


def test_antigravity_argv_omits_json_schema_and_bare_print_flag(tmp_path):
    agy = AntigravityNativeBackend(executable_override=tmp_path / "agy.cmd")
    schema = {"type": "object", "description": "no (parens) or %var%"}
    for executable in (tmp_path / "agy.cmd", tmp_path / "agy"):
        argv = agy._argv(executable, None, _request("antigravity", json_schema=schema), 5)
        assert "--json-schema" not in argv
        assert "-p" not in argv


def test_antigravity_infer_passes_prompt_as_print_flag(monkeypatch):
    observed = {}

    def run(argv, **kwargs):
        observed.update(argv=argv, **kwargs)
        return _fake_process(stdout=_jsonl({"response": _ANSWER}))

    monkeypatch.setattr(judge_native, "run_isolated_cli", run)
    backend = AntigravityNativeBackend(executable_override=sys.executable)
    request = _request("antigravity", json_schema=_SCHEMA)
    result = _infer(backend, request)
    assert result.status == "ok"
    assert observed["argv"][-1] == f"-p={format_judge_prompt(request)}"
    assert "-p" not in observed["argv"]
    assert "--json-schema" not in observed["argv"]
    assert observed["stdin_text"] == ""


def test_antigravity_windows_truncates_oversized_prompt_arg(monkeypatch):
    observed = {}

    def run(argv, **kwargs):
        observed.update(argv=argv, **kwargs)
        return _fake_process(stdout=_jsonl({"response": _ANSWER}))

    monkeypatch.setattr(judge_native, "run_isolated_cli", run)
    backend = AntigravityNativeBackend(executable_override=sys.executable)
    max_chars = judge_native._ANTIGRAVITY_MAX_ARG_CHARS
    long_text = "x" * (max_chars + 500)
    request = replace(
        _request("antigravity"),
        messages=({"role": "user", "content": long_text},),
        budget=JudgeBudget(max_input_tokens=20000),
    )
    monkeypatch.setattr(judge_native, "os", SimpleNamespace(name="nt", environ=os.environ))
    result = _infer(backend, request)
    assert result.status == "ok"
    arg = observed["argv"][-1]
    assert arg.startswith("-p=")
    assert len(arg[len("-p="):]) == max_chars
    assert observed["stdin_text"] == ""


@pytest.mark.parametrize("host", ALL_NATIVE_CLI_HOSTS)
@pytest.mark.parametrize(("process", "status"), [
    (_fake_process(stdout="{} broken"), "invalid_schema"),
    (_fake_process(stdout=_jsonl({"type": "result", "result": "[{}]"})), "invalid_schema"),
    (_fake_process(stdout='{"bans":["log in"'), "invalid_schema"),
    (_fake_process(timed_out=True), "timeout"),
    (_fake_process(cancelled=True), "cancelled"),
    (_fake_process(exit_code=1, stderr="HTTP 429: too many requests"), "rate_limited"),
    (_fake_process(exit_code=1, stderr="Authentication required. Please sign in."), "auth_required"),
    (_fake_process(exit_code=1), "error"),
    (_fake_process(exit_code=-1, error="FileNotFoundError"), "unavailable"),
])
def test_native_failure_status_has_no_parsed_result(monkeypatch, host, process, status):
    monkeypatch.setattr(judge_native, "run_isolated_cli", lambda *args, **kwargs: process)
    backend = create_native_cli_backend(host, executable_override=sys.executable)
    result = _infer(backend)
    assert result.status == status
    assert result.parsed is None and result.failure_reason


def test_failures_from_structured_cli_events(monkeypatch):
    process = _fake_process(stdout=_jsonl(
        {"type": "thread.started"},
        {"type": "turn.failed", "error": {"message": "401 Unauthorized"}},
    ))
    monkeypatch.setattr(judge_native, "run_isolated_cli", lambda *args, **kwargs: process)
    result = _infer(CodexNativeBackend(executable_override=sys.executable))
    assert result.status == "auth_required" and result.parsed is None


def test_json_cli_diagnostic_with_status_code(monkeypatch):
    process = _fake_process(stdout=_jsonl({"status": 429, "message": "Try again"}), exit_code=1)
    monkeypatch.setattr(judge_native, "run_isolated_cli", lambda *args, **kwargs: process)
    result = _infer(AntigravityNativeBackend(executable_override=sys.executable))
    assert result.status == "rate_limited" and result.parsed is None


def test_dsh_usage_before_final_and_answer_with_diagnostic_phrases(monkeypatch):
    answer = {"bans": ["HTTP 429", "log in"]}
    process = _fake_process(stdout=_jsonl(
        {"type": "usage", "usage": {"inputTokens": 18, "outputTokens": 11}},
        {"type": "final", "text": json.dumps(answer)},
    ))
    monkeypatch.setattr(judge_native, "run_isolated_cli", lambda *args, **kwargs: process)
    result = _infer(DshNativeBackend(executable_override=sys.executable))
    assert result.status == "ok" and result.parsed == answer
    assert result.usage.input_tokens == 18


def test_format_prompt_and_preflight_checks(monkeypatch):
    request = replace(_request("claude"), messages=(
        {"role": "system", "content": "Classifier."},
        {"role": "user", "content": "文" * 500},
    ), budget=JudgeBudget(max_input_tokens=40))
    prompt = format_judge_prompt(request)
    assert "valid JSON object" in prompt and "System:\nClassifier." in prompt and "User:\n文" in prompt
    assert len(prompt.encode("utf-8")) <= 160
    monkeypatch.setattr(judge_native, "run_isolated_cli", lambda *a, **kw: pytest.fail("spawned CLI"))
    backend = ClaudeNativeBackend(executable_override=sys.executable)
    assert backend.infer(request, deadline=time.monotonic() - 1).status == "timeout"
    assert _infer(backend, replace(request, budget=JudgeBudget(max_input_tokens=1))).status == "budget_exhausted"
    assert _infer(backend, replace(request, host="codex")).status == "unavailable"
    cancel = CancellationToken()
    cancel.cancel()
    assert _infer(backend, request, cancel=cancel).status == "cancelled"
