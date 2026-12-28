from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier, Event
from time import monotonic, sleep

import pytest

from src.harness.user_plugin import judge_router, judge_scheduler
from src.harness.user_plugin.config import SemanticConfig
from src.harness.user_plugin.judge_contracts import (
    BackendCapabilities,
    HostContext,
    JudgeRequest,
    JudgeResult,
    JudgeUsage,
    ModelResolution,
)
from src.harness.user_plugin.judge_router import JudgeRouter
from src.harness.user_plugin.judge_scheduler import JudgeScheduler


class FakeBackend:
    def __init__(self, backend_id, kind="host_api", *, host="claude", available=True, infer=None):
        self.backend_id = backend_id
        self.backend_kind = kind
        self.host = host
        self.available = available
        self.probes = []
        self.calls = []
        self.closed = 0
        self.respond = infer or (lambda request, cancel: ok(request))

    def probe(self, context):
        self.probes.append(context.host)
        return BackendCapabilities(self.backend_id, self.backend_kind, self.host, self.available)

    def resolve_model(self, context, tier="cheap"):
        return ModelResolution(tier, f"{self.backend_id}-{tier}", tier)

    def infer(self, request, *, deadline, cancel=None):
        self.calls.append((request, deadline, cancel))
        return self.respond(request, cancel)

    def close(self):
        self.closed += 1


def ok(request):
    return JudgeResult(status="ok", parsed={"epoch": request.request_epoch})


def request_for(*, host="claude", root="root", scope="main", epoch=1, text="Check the request"):
    return JudgeRequest(
        host=host,
        purpose="request_kind",
        root_session_id=root,
        scope_id=scope,
        request_epoch=epoch,
        messages=({"role": "user", "content": text},),
    )


def context_for(request):
    return HostContext(
        request.host, root_session_id=request.root_session_id, scope_id=request.scope_id
    )


def run(router, request=None):
    request = request or request_for()
    return router.execute(request, context=context_for(request), deadline=monotonic() + 5)


@pytest.fixture
def scheduler_for():
    resources = []

    def create(backend, *, on_result=None, **config_options):
        config = SemanticConfig(**config_options)
        router = JudgeRouter(semantic_config=config, host_api_backends={backend.host: backend})
        scheduler = JudgeScheduler(router, semantic_config=config, on_result=on_result)
        resources.append((scheduler, router))
        return scheduler

    yield create
    for scheduler, router in resources:
        scheduler.shutdown()
        router.close()


def submit(scheduler, request=None):
    request = request or request_for()
    return scheduler.submit(request, context=context_for(request))


def test_router_default_priority_and_strict_host_routing():
    api = FakeBackend("claude-api")
    claude_cli = FakeBackend("claude-cli", "host_cli")
    cursor_cli = FakeBackend("cursor-cli", "host_cli", host="cursor")
    fallback = FakeBackend("fallback", "custom_api", host=None)
    config = SemanticConfig(
        api_fallback={
            "provider": "ollama",
            "protocol": "openai_chat",
            "base_url": "http://127.0.0.1:11434/v1",
            "model": "user-selected",
        },
    )
    router = JudgeRouter(
        semantic_config=config,
        host_api_backends={"claude": api},
        host_cli_backends={"claude": claude_cli, "cursor": cursor_cli},
        fallback_backend=fallback,
    )
    cursor = request_for(host="cursor")
    assert [step.backend_id for step in router.resolve(context_for(cursor)).steps] == [
        "cursor-cli",
        "fallback",
        "deterministic",
    ]
    assert run(router, cursor).backend_id == "cursor-cli"
    assert not api.calls and not api.probes and not claude_cli.calls and not claude_cli.probes
    claude = request_for()
    assert [step.backend_id for step in router.resolve(context_for(claude)).steps] == [
        "claude-api",
        "claude-cli",
        "fallback",
        "deterministic",
    ]
    assert run(router, claude).backend_id == "claude-api"
    assert fallback.probes == ["cursor", "claude"]


@pytest.mark.parametrize(
    ("mode", "host_api", "host_cli", "expected"),
    [
        ("local_only", True, True, ["deterministic"]),
        ("custom", True, True, ["custom", "deterministic"]),
        ("native", False, True, ["cli", "deterministic"]),
        ("native", True, False, ["api", "deterministic"]),
        ("auto", False, False, ["deterministic"]),
    ],
)
def test_router_respects_mode_permissions_and_explicit_fallback(mode, host_api, host_cli, expected):
    api = FakeBackend("api")
    cli = FakeBackend("cli", "host_cli")
    custom = FakeBackend("custom", "custom_api", host=None)
    fallback = FakeBackend("fallback", "custom_api", host=None)
    router = JudgeRouter(
        semantic_config=SemanticConfig(
            backend=mode,
            allow_host_env_credentials=host_api,
            allow_host_native=host_cli,
        ),
        host_api_backends={"claude": api},
        host_cli_backends={"claude": cli},
        custom_backend=custom,
        fallback_backend=fallback,
    )
    assert [step.backend_id for step in router.resolve(HostContext("claude")).steps] == expected
    result = run(router)
    assert result.backend_id == expected[0]
    if expected == ["deterministic"]:
        assert result.status == "unavailable"
        assert result.failure_reason == "local_only_mode"
    for backend in (api, cli, custom, fallback):
        if backend.backend_id not in expected:
            assert not backend.probes and not backend.calls


def test_router_rejects_mismatched_context_and_backend_host():
    api = FakeBackend("claude-api")
    router = JudgeRouter(semantic_config=SemanticConfig(), host_api_backends={"cursor": api})
    cursor = HostContext("cursor")
    result = router.execute(request_for(), context=cursor, deadline=monotonic() + 5)
    assert result.failure_reason == "host_mismatch"
    assert not api.probes
    assert run(router, request_for(host="cursor")).backend_id == "deterministic"
    assert not api.calls


@pytest.mark.parametrize(
    ("status", "falls_through"),
    [
        ("timeout", False),
        ("unavailable", True),
        ("auth_required", True),
        ("unsafe_isolation", True),
        ("error", True),
        ("rate_limited", True),
        ("invalid_schema", False),
    ],
)
def test_router_fallthrough_keeps_deadline_and_never_retries_timeout(status, falls_through):
    api = FakeBackend("api", infer=lambda request, cancel: JudgeResult(status=status))
    cli = FakeBackend("cli", "host_cli")
    router = JudgeRouter(
        semantic_config=SemanticConfig(),
        host_api_backends={"claude": api},
        host_cli_backends={"claude": cli},
    )
    request = replace(request_for(), attempt_id="first-attempt")
    result = run(router, request)
    if falls_through:
        assert result.ok and result.backend_id == "cli"
        assert api.calls[0][1] == cli.calls[0][1]
        assert cli.calls[0][0].attempt_id == result.attempt_id != request.attempt_id
    else:
        assert result.status == status and result.backend_id == "api"
        assert result.attempt_id == request.attempt_id
        assert not cli.calls


def test_router_preserves_reported_usage_on_a_fallthrough_status():
    usage = JudgeUsage(input_tokens=10)
    api = FakeBackend(
        "api", infer=lambda request, cancel: JudgeResult(status="unavailable", usage=usage)
    )
    cli = FakeBackend("cli", "host_cli")
    router = JudgeRouter(
        semantic_config=SemanticConfig(),
        host_api_backends={"claude": api},
        host_cli_backends={"claude": cli},
    )
    result = run(router)
    assert result.status == "unavailable" and result.usage == usage
    assert not cli.calls


def test_probe_ttl_invalidation_and_idempotent_close(monkeypatch):
    now = 100.0
    monkeypatch.setattr(judge_router, "monotonic", lambda: now)
    api = FakeBackend("api", available=False)
    router = JudgeRouter(
        semantic_config=SemanticConfig(),
        host_api_backends={"claude": api},
        custom_backend=api,
        probe_cache_ttl_s=10,
    )
    context = HostContext("claude")
    assert router.resolve(context).steps[0].backend_id == "deterministic"
    api.available = True
    assert router.resolve(context).steps[0].backend_id == "deterministic"
    now += 10
    assert router.resolve(context).steps[0].backend_id == "api"
    router.invalidate_probe_cache()
    assert router.resolve(context).steps[0].backend_id == "api"
    assert api.probes == ["claude"] * 3
    router.close()
    router.close()
    assert api.closed == 1


def test_circuit_opens_after_three_failures_and_recovers(monkeypatch):
    now = 100.0
    monkeypatch.setattr(judge_router, "monotonic", lambda: now)
    api = FakeBackend("api", infer=lambda request, cancel: JudgeResult(status="timeout"))
    cli = FakeBackend("cli", "host_cli")
    router = JudgeRouter(
        semantic_config=SemanticConfig(),
        host_api_backends={"claude": api},
        host_cli_backends={"claude": cli},
    )
    for count in range(1, 4):
        result = router.execute(request_for(), context=HostContext("claude"), deadline=now + 1)
        assert result.status == "timeout"
        diagnostics = router.diagnostics("claude")
        assert diagnostics.calls_total == diagnostics.calls_failed == count
        assert diagnostics.circuit_open == (count == 3)
    assert diagnostics.active_backend_id == "cli"
    now += 59
    assert router.execute(request_for(), context=HostContext("claude"), deadline=now + 1).ok
    assert len(api.calls) == 3 and len(cli.calls) == 1
    now += 1
    api.respond = lambda request, cancel: ok(request)
    assert (
        router.execute(request_for(), context=HostContext("claude"), deadline=now + 1).backend_id
        == "api"
    )
    diagnostics = router.diagnostics("claude")
    assert (diagnostics.calls_total, diagnostics.calls_ok, diagnostics.calls_failed) == (5, 2, 3)
    assert not diagnostics.circuit_open


def test_circuit_honors_rate_limit_retry_after(monkeypatch):
    now = 100.0
    monkeypatch.setattr(judge_router, "monotonic", lambda: now)
    api = FakeBackend(
        "api", infer=lambda request, cancel: JudgeResult(status="rate_limited", retry_after_s=80)
    )
    cli = FakeBackend("cli", "host_cli")
    router = JudgeRouter(
        semantic_config=SemanticConfig(),
        host_api_backends={"claude": api},
        host_cli_backends={"claude": cli},
    )
    # First rate-limited attempt opens api's circuit for retry_after_s and falls through to cli.
    first = router.execute(request_for(), context=HostContext("claude"), deadline=now + 1)
    assert first.ok and first.backend_id == "cli"
    assert len(api.calls) == 1 and len(cli.calls) == 1
    now += 79
    assert (
        router.execute(request_for(), context=HostContext("claude"), deadline=now + 1).backend_id
        == "cli"
    )
    assert len(api.calls) == 1 and len(cli.calls) == 2
    now += 1
    # Once retry_after_s expires, api is retried again (and still falls through if still 429).
    api.respond = lambda request, cancel: ok(request)
    assert (
        router.execute(request_for(), context=HostContext("claude"), deadline=now + 1).backend_id
        == "api"
    )
    assert len(api.calls) == 2


def test_submit_and_peek_are_nonblocking_and_bounded_wait_keeps_result(scheduler_for):
    started = Event()
    metered = Event()
    observations = []

    def infer(request, cancel):
        started.set()
        sleep(2)
        return ok(request)

    def on_result(request, result, is_stale):
        observations.append((request, result, is_stale))
        metered.set()

    backend = FakeBackend("api", infer=infer)
    scheduler = scheduler_for(backend, on_result=on_result)
    start = monotonic()
    handle = submit(scheduler)
    assert monotonic() - start < 0.05
    assert started.wait(1)
    assert handle.result_now() is None and scheduler.lookup(handle.cache_key) is None
    start = monotonic()
    assert handle.wait(timeout_ms=100) is None
    assert 0.08 <= monotonic() - start < 0.5
    assert handle.wait(timeout_ms=3000).ok
    assert metered.wait(1)
    assert scheduler.lookup(handle.cache_key) is handle.result_now()
    model_key = request_for().cache_key(backend_id="api", model_id="api-cheap")
    assert scheduler.lookup(model_key) is handle.result_now()
    assert observations == [(backend.calls[0][0], handle.result_now(), False)]
    assert submit(scheduler).result_now() is handle.result_now()
    assert len(backend.calls) == 1


def test_probes_run_in_the_background_and_count_against_global_limit(scheduler_for):
    started = Event()
    release = Event()

    class SlowProbe(FakeBackend):
        def probe(self, context):
            started.set()
            release.wait(5)
            return super().probe(context)

    backend = SlowProbe("api")
    scheduler = scheduler_for(backend, max_global_inflight=1)
    try:
        start = monotonic()
        first = submit(scheduler)
        assert monotonic() - start < 0.05
        assert started.wait(1)
        second = submit(scheduler, request_for(root="other"))
        assert second.wait(50) is None
        assert not backend.calls
    finally:
        release.set()
    assert first.wait(1000).ok and second.wait(1000).ok


def test_single_flight_returns_exact_same_handle_to_five_submitters(scheduler_for):
    ready = Barrier(5)
    release = Event()

    def infer(request, cancel):
        release.wait(5)
        return ok(request)

    backend = FakeBackend("api", infer=infer)
    scheduler = scheduler_for(backend)

    def concurrent_submit(_):
        ready.wait(timeout=3)
        return submit(scheduler)

    try:
        with ThreadPoolExecutor(max_workers=5) as pool:
            handles = list(pool.map(concurrent_submit, range(5)))
        handle = handles[0]
        assert all(other is handle for other in handles)
        assert (
            scheduler.lookup_inflight(
                host="claude",
                root_session_id="root",
                scope_id="main",
                purpose="request_kind",
                request_epoch=1,
            )
            is handle
        )
    finally:
        release.set()
    assert handle.wait(1000).ok
    assert len(backend.calls) == 1


def test_stale_epoch_is_cancelled_and_late_usage_is_metered(scheduler_for):
    old_started = Event()
    release_old = Event()
    metered_old = Event()
    observations = {}

    def infer(request, cancel):
        if request.request_epoch == 1:
            old_started.set()
            if release_old.wait(5) and cancel.is_cancelled:
                return replace(ok(request), usage=JudgeUsage(input_tokens=17))
            return JudgeResult(status="error")
        return ok(request)

    def on_result(request, result, is_stale):
        observations[request.request_epoch] = (result, is_stale)
        if request.request_epoch == 1:
            metered_old.set()

    backend = FakeBackend("api", infer=infer)
    scheduler = scheduler_for(backend, max_root_inflight=2, on_result=on_result)
    old = submit(scheduler)
    try:
        assert old_started.wait(1)
        new = submit(scheduler, request_for(epoch=2))
        assert new.wait(1000).parsed == {"epoch": 2}
        assert scheduler.lookup_latest(host="claude", root_session_id="root") is new.result_now()
    finally:
        release_old.set()
    assert old.wait(1000).status == "cancelled"
    assert metered_old.wait(1)
    assert observations[1][0].usage == JudgeUsage(input_tokens=17)
    assert observations[1][1] is True
    assert scheduler.lookup(old.cache_key) is None
    assert scheduler.lookup_latest(host="claude", root_session_id="root") is new.result_now()
    assert submit(scheduler).result_now().status == "expired"


def test_queue_is_bounded_and_busy_roots_do_not_block_other_roots(scheduler_for):
    started = Event()
    release = Event()

    def infer(request, cancel):
        if request.root_session_id == "root":
            started.set()
            release.wait(5)
        return ok(request)

    backend = FakeBackend("api", infer=infer)
    scheduler = scheduler_for(backend, max_queue_size=4)
    active = submit(scheduler)
    try:
        assert started.wait(1)
        first_queued = submit(scheduler, request_for(text="first queued"))
        other = submit(scheduler, request_for(root="other"))
        assert other.wait(1000).ok
        assert not first_queued.done()
        first_queued.cancel()
        start = monotonic()
        handles = [submit(scheduler, request_for(text=str(index))) for index in range(50)]
        assert monotonic() - start < 0.5
        assert len(backend.calls) == 2
        assert all(not handle.done() for handle in handles[:4])
        assert all(handle.result_now().status == "budget_exhausted" for handle in handles[4:])
        assert all(handle.result_now().failure_reason == "queue_full" for handle in handles[4:])
        handles[0].cancel()
        assert handles[0].wait(100).status == "cancelled"
        assert not submit(scheduler, request_for(text="replacement")).done()
    finally:
        release.set()
    assert active.wait(1000).ok


@pytest.mark.parametrize(
    ("limits", "reason"),
    [
        (dict(max_calls_per_root=1), "root_call_limit"),
        (dict(max_calls_per_minute=1), "root_rate_limit"),
    ],
)
def test_scheduler_enforces_root_call_cap_and_sliding_minute(
    scheduler_for, monkeypatch, limits, reason
):
    offset = 0
    monkeypatch.setattr(judge_scheduler, "monotonic", lambda: monotonic() + offset)
    backend = FakeBackend("api")
    scheduler = scheduler_for(backend, **limits)
    assert submit(scheduler).wait(1000).ok
    blocked = request_for(text="unique")
    result = submit(scheduler, blocked).result_now()
    assert result.status == "budget_exhausted" and result.failure_reason == reason
    assert submit(scheduler, request_for(root="other")).wait(1000).ok
    offset = 60
    if reason == "root_rate_limit":
        assert submit(scheduler, blocked).wait(1000).ok
    else:
        assert submit(scheduler, blocked).wait(1000).status == "budget_exhausted"


@pytest.mark.parametrize(("status", "ttl"), [("ok", 3), ("auth_required", 15), ("unavailable", 15)])
def test_scheduler_positive_and_negative_cache_ttl(scheduler_for, monkeypatch, status, ttl):
    offset = 0
    monkeypatch.setattr(judge_scheduler, "monotonic", lambda: monotonic() + offset)
    backend = FakeBackend(
        "api",
        infer=lambda request, cancel: ok(request) if status == "ok" else JudgeResult(status=status),
    )
    scheduler = scheduler_for(backend, cache_ttl_seconds=3)
    original = submit(scheduler)
    assert original.wait(1000) is not None
    offset = ttl - 1
    assert submit(scheduler).result_now() is original.result_now()
    assert len(backend.calls) == 1
    offset = ttl + 1
    assert scheduler.lookup(original.cache_key) is None
    assert submit(scheduler).wait(1000) is not None
    assert len(backend.calls) == 2


def test_scope_cancellation_and_shutdown_are_bounded(scheduler_for):
    release = Event()
    started = Event()

    def infer(request, cancel):
        started.set()
        release.wait(5)
        return ok(request)

    backend = FakeBackend("api", infer=infer)
    scheduler = scheduler_for(backend, max_global_inflight=1)
    active = submit(scheduler)
    try:
        assert started.wait(1)
        same_scope = submit(scheduler, request_for(text="queued"))
        other_scope = submit(scheduler, request_for(scope="child"))
        assert scheduler.cancel_scope(host="claude", root_session_id="root", scope_id="main") == 2
        assert scheduler.cancel_scope(host="claude", root_session_id="root", scope_id="main") == 0
        assert same_scope.result_now().status == "cancelled"
        assert not other_scope.done()
        assert backend.calls[0][2].is_cancelled
        start = monotonic()
        scheduler.shutdown(wait_s=0.03)
        assert monotonic() - start < 0.3
        assert other_scope.result_now().status == "cancelled"
        assert submit(scheduler).result_now().status == "cancelled"
    finally:
        release.set()
    assert active.wait(1000).status == "cancelled"
    scheduler.shutdown()
    assert len(backend.calls) == 1


def test_expired_queued_work_does_not_call_the_backend(scheduler_for):
    started = Event()
    release = Event()

    def infer(request, cancel):
        started.set()
        release.wait(5)
        return ok(request)

    backend = FakeBackend("api", infer=infer)
    scheduler = scheduler_for(backend)
    active = submit(scheduler)
    try:
        assert started.wait(1)
        request = request_for(text="deadline in queue")
        request = replace(request, budget=replace(request.budget, timeout_ms=50))
        queued = submit(scheduler, request)
        assert queued.wait(1000).status == "expired"
        assert len(backend.calls) == 1
    finally:
        release.set()
    assert active.wait(1000).ok
