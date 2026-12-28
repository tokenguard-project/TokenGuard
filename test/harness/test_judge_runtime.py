from __future__ import annotations

import json
import os
from dataclasses import replace
from threading import Event

import pytest

from src.engine.agent_adapters.native_session import open_session
from src.engine.detection.redundancy.online_governor import OnlineGovernor
from src.harness.user_plugin import judge_native, judge_runtime
from src.harness.user_plugin.config import PluginConfig, SemanticConfig
from src.harness.user_plugin.host_metadata import HOST_METADATA_TABLE, PRODUCT_HOSTS
from src.harness.user_plugin.judge_contracts import (
    BackendCapabilities,
    HostContext,
    JudgeRequest,
    JudgeResult,
    JudgeUsage,
    ModelResolution,
)
from src.harness.user_plugin.judge_runtime import JudgeRuntimeBundle, build_judge_router
from src.harness.user_plugin.policy import (
    LOCAL_ONLY_V30_PRESET,
    build_user_plugin_binding,
    graph_context_for,
    resolve_policy,
)


class _Backend:
    def __init__(self, host, *, kind="host_cli", infer=None):
        self.host = host
        self.backend_kind = kind
        self.backend_id = f"test:{kind}:{host}"
        self.requests = []
        self.closed = False
        self._infer = infer

    def probe(self, context):
        return BackendCapabilities(self.backend_id, self.backend_kind, self.host, True)

    def resolve_model(self, context, tier):
        return ModelResolution("cheap", f"test-model-{self.host}", tier)

    def infer(self, request, *, deadline, cancel):
        self.requests.append(request)
        if self._infer is not None:
            return self._infer(request, deadline, cancel)
        return JudgeResult(
            "ok",
            parsed={"verdict": "NO", "reason": "Checked"},
            usage=JudgeUsage(input_tokens=30, output_tokens=10, cache_read_tokens=5),
        )

    def close(self):
        self.closed = True


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(judge_native, "resolve_cli_executable", lambda *_: None)
    return PluginConfig(state_dir=str(tmp_path / "state"))


@pytest.mark.parametrize("host", PRODUCT_HOSTS)
def test_router_and_bundle_use_only_the_target_host(cfg, host):
    cli = {name: _Backend(name) for name in PRODUCT_HOSTS}
    api = {name: _Backend(name, kind="host_api") for name in PRODUCT_HOSTS if name != host}
    env = {"PATH": ""}
    router = build_judge_router(cfg, environ=env, host_cli_overrides=cli, host_api_overrides=api)
    context = HostContext(host, root_session_id="root", scope_id="main", environ=env)
    bundle = JudgeRuntimeBundle(cfg, context=context, router=router)
    try:
        assert bundle.host == host
        assert bundle.diagnostics().active_backend_id == cli[host].backend_id
        handle = bundle.submit_prefetch(
            JudgeRequest(
                host,
                "request_kind",
                ({"role": "user", "content": "Check this request"},),
                root_session_id="root",
            )
        )
        assert handle.wait(2000).parsed == {"verdict": "NO", "reason": "Checked"}
        assert len(cli[host].requests) == 1
        assert all(not backend.requests for name, backend in cli.items() if name != host)
        assert all(not backend.requests for backend in api.values())
    finally:
        bundle.close()
    assert bundle.meter.snapshot_for_root("root").total_tokens == 40
    assert all(backend.closed for backend in (*api.values(), *cli.values()))


def test_factory_assembles_all_product_hosts_with_their_model_overrides(cfg, monkeypatch):
    env = {"PATH": ""}
    semantic = replace(cfg.semantic, hosts={"cursor": {"model": "test-cursor-model"}})
    api_calls = []
    cli_calls = []

    def api_factory(host, *, environ, model_override):
        assert environ is env
        api_calls.append((host, model_override))
        return _Backend(host, kind="host_api")

    def cli_factory(host, *, model_override):
        cli_calls.append((host, model_override))
        return _Backend(host)

    monkeypatch.setattr(judge_runtime, "create_host_env_api_backend", api_factory)
    monkeypatch.setattr(judge_runtime, "create_native_cli_backend", cli_factory)
    router = build_judge_router(replace(cfg, semantic=semantic), environ=env)
    try:
        expected = [(host, semantic.hosts[host]["model"]) for host in PRODUCT_HOSTS]
        assert api_calls == cli_calls == expected
        for host in PRODUCT_HOSTS:
            plan = router.resolve(HostContext(host, environ=env))
            assert [step.backend_kind for step in plan.steps] == [
                "host_api",
                "host_cli",
                "deterministic",
            ]
    finally:
        router.close()


@pytest.mark.parametrize(
    ("host", "native_class"),
    [
        ("codex", judge_native.CodexNativeBackend),
        ("antigravity", judge_native.AntigravityNativeBackend),
    ],
)
def test_native_policy_without_api_key(cfg, monkeypatch, host, native_class):
    monkeypatch.setattr(
        native_class,
        "probe",
        lambda self, context: BackendCapabilities(
            self.backend_id,
            self.backend_kind,
            host,
            True,
        ),
    )
    resolution = resolve_policy(cfg, host=host, environ={})
    assert resolution.semantic_mode == "full"
    assert not resolution.key_configured
    bundle = resolution.judge_runtime
    try:
        assert bundle.diagnostics().active_backend_id == f"native_cli:{host}"
        # Slow host_cli backends never synchronously block hooks (0ms wait) and
        # get a realistic 25s background job timeout.
        assert bundle.is_slow_cli is True
        assert bundle.first_write_ban_wait_ms == 0
        assert bundle.budget.timeout_ms == judge_runtime.HOST_CLI_JOB_TIMEOUT_MS
        assert OnlineGovernor._ban_wait_timeout(resolution.semantic_runtime) == 0.0
    finally:
        bundle.close()


def test_claude_prefers_haiku_api(cfg, monkeypatch):
    monkeypatch.setattr(
        judge_native.ClaudeNativeBackend,
        "probe",
        lambda self, context: BackendCapabilities(
            self.backend_id, self.backend_kind, "claude", True
        ),
    )
    resolution = resolve_policy(cfg, host="claude", environ={"ANTHROPIC_API_KEY": "test-fake-key"})
    assert resolution.semantic_mode == "full"
    assert resolution.key_configured
    bundle = resolution.judge_runtime
    try:
        diagnostics = bundle.diagnostics()
        assert diagnostics.active_backend_id == "host_api:claude"
        assert diagnostics.resolved_model.startswith("claude-haiku-")
        assert resolution.semantic_runtime.f6_model == diagnostics.resolved_model
    finally:
        bundle.close()


def test_no_backend_and_implicit_other_host_key_stay_local(cfg):
    empty = resolve_policy(cfg, host="antigravity", environ={})
    unrelated = resolve_policy(cfg, host="cursor", environ={"DEEPSEEK_API_KEY": "test-fake-key"})
    for resolution in (empty, unrelated):
        assert resolution.semantic_mode == "local_only"
        assert resolution.effective_preset == LOCAL_ONLY_V30_PRESET
        assert resolution.judge_runtime is None
        assert resolution.semantic_runtime.f6_client is None


@pytest.mark.parametrize(
    "cfg_overrides,env,backend_id",
    [
        ({"api_key": "test-fake-inline"}, {}, "custom_api:openai_compatible"),
        (
            {"api_key_env": "TEST_JUDGE_KEY"},
            {"TEST_JUDGE_KEY": "test-fake-env"},
            "custom_api:openai_compatible",
        ),
        (
            {
                "semantic": SemanticConfig(
                    backend="custom",
                    api_fallback={
                        "provider": "ollama",
                        "model": "test-local-model",
                        "base_url": "http://localhost:11434",
                    },
                )
            },
            {},
            "custom_api:ollama",
        ),
    ],
)
def test_explicit_fallbacks(cfg, cfg_overrides, env, backend_id):
    cfg = replace(cfg, **cfg_overrides)
    resolution = resolve_policy(cfg, host="cursor", environ=env)
    assert resolution.semantic_mode == "full"
    bundle = resolution.judge_runtime
    try:
        assert bundle.diagnostics().active_backend_id == backend_id
    finally:
        bundle.close()


@pytest.mark.parametrize(
    "overrides",
    [
        {"semantic_mode_preference": "local_only"},
        {"semantic": SemanticConfig(backend="local_only")},
    ],
)
def test_local_only_skips_router_construction(cfg, monkeypatch, overrides):
    def unexpected(*args, **kwargs):
        pytest.fail("local-only policy should skip router construction")

    monkeypatch.setattr("src.harness.user_plugin.policy.build_judge_router", unexpected)
    resolution = resolve_policy(replace(cfg, **overrides), host="claude")
    assert resolution.semantic_mode == "local_only"
    assert resolution.judge_runtime is None


@pytest.mark.parametrize(("wait_ms", "expected"), [(0, 0), (125, 0.125), (900, 0.3)])
def test_first_write_wait_is_bounded_separately_from_job_timeout(cfg, wait_ms, expected):
    cfg = replace(
        cfg, semantic=replace(cfg.semantic, first_write_ban_wait_ms=wait_ms, job_timeout_ms=300)
    )
    backend = _Backend("codex", kind="host_api")
    env = {"PATH": ""}
    router = build_judge_router(cfg, environ=env, host_api_overrides={"codex": backend})
    try:
        resolution = resolve_policy(cfg, host="codex", environ={}, router=router)
        try:
            wait = OnlineGovernor._ban_wait_timeout(resolution.semantic_runtime)
            assert wait == pytest.approx(expected, abs=1e-8)
            client = resolution.semantic_runtime.f6_client
            assert client.verify_json("Check it")["verdict"] == "NO"
            assert backend.requests[-1].budget.timeout_ms == 300
        finally:
            resolution.judge_runtime.close()
        assert not backend.closed
    finally:
        router.close()


def test_host_api_default_wait_and_request_epoch_and_effective_semantic_mode(cfg, tmp_path):
    from src.harness.user_plugin.config import effective_semantic_mode

    # Fast host_api gets snappy 500ms default wait; host_cli gets 0ms sync wait.
    api_backend = _Backend("claude", kind="host_api")
    router = build_judge_router(cfg, environ={"PATH": ""}, host_api_overrides={"claude": api_backend})
    try:
        res = resolve_policy(cfg, host="claude", environ={}, router=router)
        try:
            assert OnlineGovernor._ban_wait_timeout(res.semantic_runtime) == pytest.approx(0.5)
            client = res.semantic_runtime.f6_client
            assert client.verify_json("Turn 1 prompt")["verdict"] == "NO"
            assert api_backend.requests[-1].request_epoch == 1
            client.set_request_epoch(2)
            assert client.verify_json("Turn 2 prompt")["verdict"] == "NO"
            assert api_backend.requests[-1].request_epoch == 2
            client.advance_request_epoch()
            assert client.verify_json("Turn 3 prompt")["verdict"] == "NO"
            assert api_backend.requests[-1].request_epoch == 3
        finally:
            res.judge_runtime.close()
    finally:
        router.close()

    # effective_semantic_mode detects keyless native CLI on PATH and host env credentials.
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    if os.name == "nt":
        codex_bin = fake_bin / "codex.cmd"
        codex_bin.write_text("@echo off\r\nexit /b 0\r\n", encoding="utf-8")
    else:
        codex_bin = fake_bin / "codex"
        codex_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        codex_bin.chmod(0o755)
    assert effective_semantic_mode(cfg, {"PATH": str(fake_bin)}) == "full"
    assert effective_semantic_mode(cfg, {"OPENAI_API_KEY": "test-fake-key"}) == "full"
    assert effective_semantic_mode(replace(cfg, semantic=SemanticConfig(backend="native")), {}) == "full"
    assert effective_semantic_mode(cfg, {}) == "local_only"


@pytest.mark.parametrize("host", ["antigravity", "cursor"])
@pytest.mark.parametrize("full", [False, True])
def test_new_host_opens_a_native_session(cfg, host, full):
    router = (
        build_judge_router(cfg, environ={}, host_cli_overrides={host: _Backend(host)})
        if full
        else None
    )
    binding, resolution = build_user_plugin_binding(
        cfg,
        host=host,
        run_id="run",
        session_id="session",
        actor_id="actor",
        generation=2,
        harness_version="2.0.0",
        audit_path=None,
        path_platform="posix",
        environ={},
        router=router,
    )
    session = open_session(binding, graph_context_for(host, binding.path_platform))
    try:
        assert session.scope == (host, "run", "session", "actor", 2)
        expected = HOST_METADATA_TABLE[host].capabilities.to_native_binding_dict()
        assert binding.capabilities == frozenset(
            name for name, enabled in expected.items() if enabled
        )
        assert resolution.semantic_mode == ("full" if full else "local_only")
        if full:
            answer, outcome, _ = session._governor._staged_verify_json(
                "Check it", json.loads, scope_key="test-verifier"
            )
            assert outcome == "answered"
            assert answer == {"verdict": "NO", "reason": "Checked"}
    finally:
        session.finish()
        if resolution.judge_runtime is not None:
            resolution.judge_runtime.close()
        if router is not None:
            router.close()
    if full:
        from src.engine.modeling.metrics.rq4_accounting import normalize_usage

        usages = binding.ledger.raw_usages
        assert len(usages) == 1
        assert usages[0].input_tokens == 30
        assert usages[0].output_tokens == 10
        assert usages[0].role.is_tool_overhead
        assert normalize_usage(usages[0]).usage_known is True


def _bundle(cfg, backend):
    env = {"PATH": ""}
    router = build_judge_router(cfg, environ=env, host_cli_overrides={backend.host: backend})
    context = HostContext(backend.host, root_session_id="root", environ=env)
    return JudgeRuntimeBundle(cfg, context=context, router=router)


def test_f6_parse_cache_and_accounting(cfg):
    backend = _Backend("codex")
    bundle = _bundle(cfg, backend)
    client = bundle.create_f6_client()
    rows = []
    attempt_ids = iter(("ledger-1", "ledger-2", "ledger-3", "ledger-4"))
    client.bind_attempt_sink(
        emit=rows.append, next_id=attempt_ids.__next__, deadline=lambda: float("inf")
    )

    def invalid_schema(_):
        raise ValueError("invalid schema")

    try:
        for _ in range(2):
            assert client.verify_json("Check it", json.loads, reasoning=False)["verdict"] == "NO"
        assert len(backend.requests) == 1
        assert client.total_usage["calls"] == 1
        assert client.total_usage["total_tokens"] == 40
        assert client.total_usage["usage_role"] == "semantic_judge"
        assert client.verify_json("Check it", invalid_schema, reasoning=False) is None
        assert (
            client.verify_json(system_prompt="Return JSON", user_prompt="Check it")["verdict"]
            == "NO"
        )
        assert backend.requests[-1].messages[0]["content"] == "Return JSON"
    finally:
        client.close()
    assert len(rows) == 2
    assert len({row["attempt_id"] for row in rows}) == 2
    assert bundle.meter.snapshot_for_root("root").calls_total == 2
    assert client.verify_json("After close") is None


def test_f6_backend_failure_returns_none(cfg):
    def raise_error(*args):
        raise RuntimeError("backend failed")

    bundle = _bundle(cfg, _Backend("codex", infer=raise_error))
    try:
        assert bundle.create_f6_client().verify_json("Check it") is None
    finally:
        bundle.close()
    assert bundle.meter.snapshot_for_root("root").calls_failed == 1


def test_expired_attempt_sink_deadline_skips_backend(cfg):
    backend = _Backend("codex")
    bundle = _bundle(cfg, backend)
    client = bundle.create_f6_client()

    def unexpected(*args):
        pytest.fail("expired deadline should skip the attempt sink")

    client.bind_attempt_sink(emit=unexpected, next_id=unexpected, deadline=lambda: 0)
    try:
        assert client.verify_json("Check it") is None
        assert not backend.requests
        assert client.total_usage["calls"] == 0
    finally:
        client.close()


def test_intent_records_use_the_same_host_judge(cfg):
    answer = {"new": [], "ended": [], "open_authorization": False}
    backend = _Backend("codex", infer=lambda *_: JudgeResult("ok", parsed=answer))
    bundle = _bundle(cfg, backend)
    try:
        client = bundle.create_f6_client()
        provider = bundle.create_intent_provider(client)
        result = provider.derive_intent_records({"entry": {"text": "Check this"}})
        assert json.loads(result.content) == answer
        assert len(backend.requests) == 1
        assert backend.requests[0].purpose == "legacy_intent"
        assert client.total_usage["calls"] == 1
    finally:
        bundle.close()


def test_f6_timeout_records_late_usage_once(cfg):
    started = Event()
    release = Event()

    def slow_backend(*args):
        started.set()
        assert release.wait(3)
        return JudgeResult(
            "ok",
            parsed={"verdict": "NO", "reason": "Late"},
            usage=JudgeUsage(input_tokens=30, output_tokens=10),
        )

    cfg = replace(cfg, semantic_timeout_ms=100)
    bundle = _bundle(cfg, _Backend("codex", infer=slow_backend))
    client = bundle.create_f6_client()
    try:
        assert client.verify_json("Check it") is None
        assert started.is_set()
        assert client.total_usage["calls"] == 0
    finally:
        release.set()
        bundle.close()
    result = bundle.meter.snapshot_for_root("root")
    assert result.calls_total == result.stale_calls == 1
    assert result.total_tokens == 40
