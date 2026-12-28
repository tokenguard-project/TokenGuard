"""Assemble deterministic and semantic policies for TokenGuard user sessions."""

from __future__ import annotations

import contextvars
import dataclasses
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

from src.engine.agent_adapters.claude_online import (
    CLAUDE_NATIVE_CAPABILITIES,
)
from src.engine.agent_adapters.claude_online import (
    _graph_context as _claude_graph_context,
)
from src.engine.agent_adapters.codex import (
    CODEX_NATIVE_CAPABILITIES,
)
from src.engine.agent_adapters.codex import (
    _graph_context as _codex_graph_context,
)
from src.engine.agent_adapters.dsh import (
    DshOnlineBridge,
)
from src.engine.agent_adapters.dsh import (
    _graph_context as _dsh_graph_context,
)
from src.engine.agent_adapters.harness_identity import (
    canonical_user_plugin_host,
    supports_user_plugin_version,
)
from src.engine.agent_adapters.native_session import (
    Binding,
    NativeSession,
    open_session,
)
from src.engine.agent_adapters.normalized_bridge import normalized_graph_context
from src.engine.detection.redundancy.online_policy import (
    AblationArm,
    InterventionAction,
    OnlinePolicyConfig,
)
from src.engine.detection.redundancy.online_runtime import (
    F6_MODEL_ID,
    INTENT_MODEL_ID,
    POLICY_REVISION,
    SemanticRuntime,
    build_stage25_policy,
    policy_digest,
)
from src.engine.modeling.graph.direct_agent import DirectGraphContext
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
from src.harness.user_plugin.config import (
    PluginConfig,
    resolve_api_key,
)
from src.harness.user_plugin.host_metadata import HOST_METADATA_TABLE
from src.harness.user_plugin.judge_contracts import HostContext
from src.harness.user_plugin.judge_router import JudgeRouter
from src.harness.user_plugin.judge_runtime import JudgeRuntimeBundle, build_judge_router

V29_PRESET: str = "W1-MATURE-V29"
V30_PRESET: str = "W1-MATURE-V30"
FULL_PRESET: str = V30_PRESET
LOCAL_ONLY_V29_PRESET: str = "RQ5-V29-LOCAL"
LOCAL_ONLY_V30_PRESET: str = "RQ5-V30-LOCAL"
LOCAL_ONLY_PRESET: str = LOCAL_ONLY_V30_PRESET
DEFAULT_RUN_TIMEOUT_S: float = 3600.0

_LIVE_PROVIDER_INIT_LOCK = threading.Lock()
_UNWRAPPED_PROVIDER_METHODS = frozenset(
    {"close", "bind_attempt_sink", "enable_online_compat"}
)


@dataclass(frozen=True)
class PolicyResolution:
    semantic_mode: Literal["full", "local_only"]
    effective_preset: str
    policy_digest: str
    arm: AblationArm
    policy_config: OnlinePolicyConfig
    semantic_runtime: SemanticRuntime
    key_configured: bool
    requested_preset: str = ""
    resolved_base_preset: str = ""
    judge_runtime: JudgeRuntimeBundle | None = None


# ---------------------------------------------------------------------------
# Bounded-timeout fail-open wrappers (keyed full mode)
# ---------------------------------------------------------------------------


def _run_bounded(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    *,
    timeout_s: float,
    on_finish: Callable[[], None] | None = None,
) -> tuple[str, Any, float]:
    """Run *fn* in a daemon thread and wait at most *timeout_s*.

    A daemon thread (not a ``ThreadPoolExecutor`` context) is used on purpose:
    the executor's ``__exit__`` would call ``shutdown(wait=True)`` and block
    for the full slow call even after ``TimeoutError``. The worker runs
    ``on_finish`` after the call settles, including after a caller timeout.
    """

    holder: dict[str, Any] = {}
    ctx = contextvars.copy_context()

    def _target() -> None:
        try:
            holder["value"] = ctx.run(fn, *args, **kwargs)
        except BaseException as exc:  # noqa: BLE001 - fail open on any error
            holder["error"] = exc
        finally:
            if on_finish is not None:
                on_finish()

    thread = threading.Thread(target=_target, daemon=True)
    started = time.monotonic()
    thread.start()
    thread.join(timeout=timeout_s)
    elapsed_ms = round((time.monotonic() - started) * 1000.0, 3)
    if thread.is_alive():
        return "timeout", None, elapsed_ms
    if "error" in holder:
        return "error", holder["error"], elapsed_ms
    return "ok", holder.get("value"), elapsed_ms


def _fail_open_response(kind: str) -> SimpleNamespace:
    return SimpleNamespace(
        content=None,
        error_kind=kind,
        http_status=None,
        initial_request_count=0,
        format_retry_count=0,
        format_retry_recovered=0,
    )


class _BoundedIntentProvider:
    """Bound every semantic intent provider call with a daemon-thread timeout."""

    def __init__(self, provider: Any, *, timeout_s: float, model: str) -> None:
        self._provider = provider
        self._timeout_s = float(timeout_s)
        self._model = model
        self.model_id = model
        self.errors: list[dict[str, Any]] = []
        self._errors_lock = threading.Lock()
        self.transport = getattr(provider, "transport", provider)

    @property
    def is_available(self) -> bool:
        return bool(getattr(self._provider, "is_available", False))

    def _record_error(self, entry: dict[str, Any]) -> None:
        with self._errors_lock:
            self.errors.append(entry)

    def __getattr__(self, name: str) -> Any:
        provider = self.__dict__.get("_provider")
        if provider is None:
            raise AttributeError(name)
        attr = getattr(provider, name)
        if not callable(attr):
            return attr
        if name.startswith("_") or name in _UNWRAPPED_PROVIDER_METHODS:
            return attr

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            status, payload, elapsed_ms = _run_bounded(
                attr,
                args,
                kwargs,
                timeout_s=self._timeout_s,
            )
            if status == "timeout":
                self._record_error(
                    {
                        "kind": "timeout",
                        "method": name,
                        "timeout_s": self._timeout_s,
                        "elapsed_ms": elapsed_ms,
                    }
                )
                return _fail_open_response("timeout")
            if status == "error":
                self._record_error(
                    {
                        "kind": "error",
                        "method": name,
                        "exc_type": type(payload).__name__,
                        "elapsed_ms": elapsed_ms,
                    }
                )
                return _fail_open_response("error")
            return payload

        return _wrapped


class _BoundedF6Client:
    """Bound every F.6 verifier call with a daemon-thread timeout."""

    def __init__(self, client: Any, *, timeout_s: float, model: str) -> None:
        self._client = client
        self._timeout_s = float(timeout_s)
        self._model = model
        self.model_id = model
        self.errors: list[dict[str, Any]] = []
        self._errors_lock = threading.Lock()
        self.transport = getattr(client, "transport", client)

    def _record_error(self, entry: dict[str, Any]) -> None:
        with self._errors_lock:
            self.errors.append(entry)

    def __getattr__(self, name: str) -> Any:
        client = self.__dict__.get("_client")
        if client is None:
            raise AttributeError(name)
        return getattr(client, name)

    def _fail_open(self, method: str, status: str, payload: Any, elapsed_ms: float) -> Any:
        if status == "timeout":
            self._record_error(
                {
                    "kind": "timeout",
                    "method": method,
                    "timeout_s": self._timeout_s,
                    "elapsed_ms": elapsed_ms,
                }
            )
        elif status == "error":
            self._record_error(
                {
                    "kind": "error",
                    "method": method,
                    "exc_type": type(payload).__name__,
                    "elapsed_ms": elapsed_ms,
                }
            )
        else:
            return payload
        return None

    def verify_json(
        self,
        prompt: str,
        parse: Any = None,
        *,
        reasoning: bool = True,
        **kwargs: Any,
    ) -> Any:
        target = getattr(self._client, "verify_json", None)
        if callable(target):
            call_kwargs = dict(kwargs)
            call_kwargs["reasoning"] = reasoning
            if parse is not None:
                call_kwargs["parse"] = parse
            status, payload, elapsed_ms = _run_bounded(
                target,
                (prompt,),
                call_kwargs,
                timeout_s=self._timeout_s,
            )
        else:
            fallback = getattr(self._client, "verify", None)
            fallback_target = fallback if callable(fallback) else self._client
            status, payload, elapsed_ms = _run_bounded(
                fallback_target,
                (prompt,),
                kwargs,
                timeout_s=self._timeout_s,
            )
        return self._fail_open("verify_json", status, payload, elapsed_ms)

    def verify(self, *args: Any, **kwargs: Any) -> Any:
        target = getattr(self._client, "verify", None)
        if not callable(target):
            if callable(getattr(self._client, "verify_json", None)):
                return self.verify_json(*args, **kwargs)
            target = self._client
        status, payload, elapsed_ms = _run_bounded(
            target,
            args,
            kwargs,
            timeout_s=self._timeout_s,
        )
        return self._fail_open("verify", status, payload, elapsed_ms)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if callable(self._client):
            status, payload, elapsed_ms = _run_bounded(
                self._client,
                args,
                kwargs,
                timeout_s=self._timeout_s,
            )
            return self._fail_open("__call__", status, payload, elapsed_ms)
        if callable(getattr(self._client, "verify", None)):
            return self.verify(*args, **kwargs)
        return self.verify_json(*args, **kwargs)


# ---------------------------------------------------------------------------
# Live semantic client builder (keyed full mode default)
# ---------------------------------------------------------------------------


def _chat_completions_url(api_base_url: str) -> str:
    base = str(api_base_url).rstrip("/")
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _make_openai_chat_transport(
    api_base_url: str,
    model: str,
    *,
    api_key: str | None = None,
) -> Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]]:
    url = _chat_completions_url(api_base_url)

    def _transport(
        _url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout: float,
    ) -> dict[str, Any]:
        body = dict(payload)
        if model:
            body["model"] = model
        req_headers = dict(headers)
        if api_key and not any(
            key.lower() == "authorization" for key in req_headers
        ):
            req_headers["Authorization"] = f"Bearer {api_key}"
        if not any(key.lower() == "content-type" for key in req_headers):
            req_headers["Content-Type"] = "application/json"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            url, data=data, headers=req_headers, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Semantic HTTP {exc.code}") from exc

    return _transport


def _build_default_full_semantic_runtime(
    cfg: PluginConfig, *, api_key: str, timeout_s: float
) -> SemanticRuntime:
    from src.engine.detection.redundancy.ineff_semantic_verifier import (  # noqa: PLC0415
        DeepSeekClient,
    )
    from src.engine.mining.causal import analysis_provider  # noqa: PLC0415

    intent_model = cfg.semantic_model or INTENT_MODEL_ID
    f6_model = cfg.semantic_model or F6_MODEL_ID
    clean_base = cfg.api_base_url.rstrip("/")

    # R5 strict: bypass config.py and ds-key.txt; never pollute os.environ.
    with _LIVE_PROVIDER_INIT_LOCK:
        orig = analysis_provider._resolve_llm_config
        analysis_provider._resolve_llm_config = lambda: {
            "api_key": api_key,
            "base_url": clean_base,
            "model": intent_model,
            "timeout_ms": int(cfg.semantic_timeout_ms),
        }
        try:
            raw_provider = analysis_provider.DeepSeekProvider()
        finally:
            analysis_provider._resolve_llm_config = orig

    raw_provider._api_key = api_key
    raw_provider._api_base = clean_base
    raw_provider._model = intent_model
    raw_provider._timeout_ms = int(cfg.semantic_timeout_ms)
    raw_provider.enable_online_compat(min_records_output_tokens=1200)

    bounded_intent = _BoundedIntentProvider(
        raw_provider, timeout_s=timeout_s, model=intent_model
    )

    transport = _make_openai_chat_transport(
        cfg.api_base_url, f6_model, api_key=api_key
    )
    raw_f6 = DeepSeekClient(
        api_key=api_key,
        transport=transport,
        max_retries=1,
        backoff_seconds=0.0,
        timeout=timeout_s,
    )
    bounded_f6 = _BoundedF6Client(raw_f6, timeout_s=timeout_s, model=f6_model)

    return SemanticRuntime(
        intent_provider=bounded_intent,
        f6_client=bounded_f6,
        intent_model=intent_model,
        f6_model=f6_model,
        revision=POLICY_REVISION,
        # Interactive scopes have no fixed lifespan; each semantic step is bounded.
        deadline=lambda: float("inf"),
        emit=lambda _row: None,
        next_id=lambda: f"up_{uuid.uuid4().hex[:12]}",
        test_only=False,
        step_timeout_s=timeout_s,
    )


def _wrap_semantic_runtime(
    raw_rt: SemanticRuntime,
    *,
    timeout_s: float,
    fallback_intent_model: str,
    fallback_f6_model: str,
) -> SemanticRuntime:
    intent_provider = raw_rt.intent_provider
    if intent_provider is not None and not isinstance(
        intent_provider, _BoundedIntentProvider
    ):
        intent_provider = _BoundedIntentProvider(
            intent_provider,
            timeout_s=timeout_s,
            model=raw_rt.intent_model or fallback_intent_model,
        )
    f6_client = raw_rt.f6_client
    if f6_client is not None and not isinstance(f6_client, _BoundedF6Client):
        f6_client = _BoundedF6Client(
            f6_client,
            timeout_s=timeout_s,
            model=raw_rt.f6_model or fallback_f6_model,
        )
    return dataclasses.replace(
        raw_rt,
        intent_provider=intent_provider,
        f6_client=f6_client,
        step_timeout_s=timeout_s,
    )


# ---------------------------------------------------------------------------
# Host routing
# ---------------------------------------------------------------------------


def host_capabilities_for(host: str) -> frozenset[str]:
    canonical = canonical_user_plugin_host(host)
    if canonical == "claude":
        return CLAUDE_NATIVE_CAPABILITIES
    if canonical == "codex":
        return CODEX_NATIVE_CAPABILITIES
    if canonical == "dsh":
        return DshOnlineBridge().runtime_capabilities
    if canonical in ("antigravity", "cursor"):
        capabilities = HOST_METADATA_TABLE[canonical].capabilities.to_native_binding_dict()
        return frozenset(name for name, enabled in capabilities.items() if enabled)
    raise ValueError(f"unsupported_host: {host!r}")


def graph_context_for(
    host: str, path_platform: str | None = None
) -> DirectGraphContext:
    canonical = canonical_user_plugin_host(host)
    if canonical == "claude":
        return _claude_graph_context(path_platform)
    if canonical == "codex":
        return _codex_graph_context(path_platform)
    if canonical == "dsh":
        return _dsh_graph_context(path_platform)
    if canonical in ("antigravity", "cursor"):
        platform = path_platform if path_platform is not None else os.name
        return normalized_graph_context(canonical, platform=platform)
    raise ValueError(f"unsupported_host: {host!r}")


# ---------------------------------------------------------------------------
# Policy resolution and session assembly
# ---------------------------------------------------------------------------


def _is_v30_unavailable_error(exc: Exception) -> bool:
    """Return True only when *exc* indicates that V30 is not registered."""

    if len(exc.args) != 1 or not isinstance(exc.args[0], str):
        return False
    detail = exc.args[0].strip().lower()
    if isinstance(exc, ValueError) and detail == "invalid_stage25_variant":
        return True
    if not isinstance(exc, (KeyError, ValueError)):
        return False
    name = V30_PRESET.lower()
    if isinstance(exc, KeyError) and detail in {name, name.replace("-", "_")}:
        return True
    return detail in {
        f"unknown preset: {name}",
        f"unregistered preset: {name}",
        f"unknown_stage25_variant: {name}",
    }


def _resolve_base_policy(preset: str) -> tuple[str, OnlinePolicyConfig]:
    if preset == FULL_PRESET:
        try:
            return V30_PRESET, build_stage25_policy(V30_PRESET)
        except (ValueError, KeyError) as exc:
            if not _is_v30_unavailable_error(exc):
                raise
            base = build_stage25_policy(V29_PRESET)
            return base.stage25_variant or V29_PRESET, base
    base = build_stage25_policy(preset)
    return base.stage25_variant or preset, base


def apply_active_policy_overrides(
    cfg: PluginConfig, base: OnlinePolicyConfig
) -> OnlinePolicyConfig:
    """Apply non-destructive active-mode coaching and guard overrides.

    ``W1-MATURE-V30`` locks its own subtype action table (``A.1=OBSERVE_ONLY``,
    ``B.1/C.1/C.2/E.2=BLOCK_PRE``, zero output folding) and is returned
    unchanged; historical presets (such as explicit ``W1-MATURE-V29``) receive
    the active-mode coaching and guard overrides.
    """

    if (
        cfg.mode != "active"
        or base.detect_only
        or base.stage25_variant == V30_PRESET
    ):
        return base
    effective_actions = dict(base.subtype_actions)
    effective_actions["A.1"] = InterventionAction.BLOCK_PRE
    effective_actions["B.1"] = InterventionAction.BLOCK_PRE
    for subtype in ("F.1", "F.2", "F.4"):
        if effective_actions.get(subtype) == InterventionAction.OBSERVE_ONLY:
            effective_actions[subtype] = InterventionAction.REMIND_POST
    return dataclasses.replace(
        base,
        subtype_actions=effective_actions,
        enable_stagnation_breaker=True,
        stagnation_repeat_threshold=3,
        enable_f2_chunk_merge_guide=True,
        enable_full_write_patch_guide=True,
        f4_guidance_mode=(
            "v3_anchored"
            if base.f4_guidance_mode == "silent"
            else base.f4_guidance_mode
        ),
        f4_session_cap=max(2, int(base.f4_session_cap)),
    )


def resolve_policy(
    cfg: PluginConfig,
    *,
    environ: Mapping[str, str] | None = None,
    host: str | None = None,
    router: JudgeRouter | None = None,
    semantic_factory: Callable[[PluginConfig, str, float], SemanticRuntime] | None = None,
    root_session_id: str = "",
    scope_id: str = "main",
    generation: int = 1,
) -> PolicyResolution:
    resolved_preset, base = _resolve_base_policy(cfg.preset)
    is_v30 = base.stage25_variant == V30_PRESET
    base = apply_active_policy_overrides(cfg, base)
    judge_runtime = None
    api_key = None
    key_configured = False
    semantic_mode: Literal["full", "local_only"] = "local_only"
    if host is None or (
        router is None
        and (
            semantic_factory is not None
            or (
                cfg.semantic_mode_preference == "full"
                and bool(cfg.api_key)
                and cfg.semantic.backend == "auto"
            )
        )
    ):
        api_key = resolve_api_key(cfg, environ)
        key_configured = api_key is not None
        semantic_mode = (
            "full"
            if (
                cfg.semantic_mode_preference != "local_only"
                and cfg.semantic.backend == "auto"
                and key_configured
            )
            else "local_only"
        )
    elif cfg.semantic_mode_preference != "local_only" and cfg.semantic.backend != "local_only":
        canonical = canonical_user_plugin_host(host)
        if canonical is not None and canonical in HOST_METADATA_TABLE:
            env = dict(os.environ if environ is None else environ)
            # The native probe treats an empty mapping as the process environment.
            env.setdefault("PATH", "")
            context = HostContext(
                host=canonical, environ=env, root_session_id=root_session_id, scope_id=scope_id
            )
            judge_router = router if router is not None else build_judge_router(cfg, environ=env)
            route = judge_router.resolve(context).steps[0]
            if route.backend_kind in ("host_api", "host_cli", "custom_api"):
                judge_runtime = JudgeRuntimeBundle(
                    cfg, context=context, router=judge_router, generation=generation,
                    owns_router=router is None,
                )
                semantic_mode = "full"
                key_configured = (
                    route.backend_kind in ("host_api", "custom_api")
                    and route.backend_id != "custom_api:ollama"
                )
            elif router is None:
                judge_router.close()

    if semantic_mode == "local_only":
        effective_preset = (
            LOCAL_ONLY_V30_PRESET if is_v30 else LOCAL_ONLY_V29_PRESET
        )
        policy_config = dataclasses.replace(
            base,
            ablation_arm=AblationArm.NO_INTENT,
            enable_f6_online=False,
            enable_f6_online_llm=False,
            enable_exploration_drift_semantic=False,
            staged_enable_semantic=False,
            max_intent_llm_calls_per_run=0,
            stage25_variant=effective_preset,
        )
        semantic_runtime = SemanticRuntime(
            intent_provider=None,
            f6_client=None,
            intent_model=None,
            f6_model=None,
            revision=POLICY_REVISION,
            deadline=lambda: float("inf"),
            emit=lambda _row: None,
            next_id=lambda: f"up_local_{uuid.uuid4().hex[:12]}",
            test_only=False,
        )
        arm = AblationArm.NO_INTENT
    else:
        timeout_s = max(0.001, float(cfg.semantic_timeout_ms) / 1000.0)
        if judge_runtime is not None:
            f6_client = judge_runtime.create_f6_client()
            intent_provider = judge_runtime.create_intent_provider(f6_client)
            first_write_wait_s = (
                0.0
                if judge_runtime.is_slow_cli
                else min(
                    judge_runtime.first_write_ban_wait_ms,
                    judge_runtime.budget.timeout_ms,
                )
                / 1000
            )
            semantic_runtime = SemanticRuntime(
                intent_provider=intent_provider,
                f6_client=f6_client,
                intent_model=f6_client.model_id,
                f6_model=f6_client.model_id,
                revision=POLICY_REVISION,
                deadline=lambda: float("inf"),
                emit=lambda _row: None,
                next_id=lambda: f"up_{uuid.uuid4().hex[:12]}",
                # The existing governor treats a literal zero as its legacy
                # default wait. A negligible positive value disables waiting.
                step_timeout_s=max(1e-9, first_write_wait_s),
            )
        elif semantic_factory is not None:
            assert api_key is not None
            raw_rt = semantic_factory(cfg, api_key, timeout_s)
            semantic_runtime = _wrap_semantic_runtime(
                raw_rt,
                timeout_s=timeout_s,
                fallback_intent_model=cfg.semantic_model or INTENT_MODEL_ID,
                fallback_f6_model=cfg.semantic_model or F6_MODEL_ID,
            )
        else:
            assert api_key is not None
            semantic_runtime = _build_default_full_semantic_runtime(
                cfg, api_key=api_key, timeout_s=timeout_s
            )
        effective_intent_model = (
            semantic_runtime.intent_model or cfg.semantic_model or INTENT_MODEL_ID
        )
        effective_f6_model = (
            semantic_runtime.f6_model or cfg.semantic_model or F6_MODEL_ID
        )
        policy_config = dataclasses.replace(
            base,
            intent_model=str(effective_intent_model),
            f6_semantic_model=str(effective_f6_model),
        )
        effective_preset = resolved_preset
        arm = AblationArm.FULL

    digest = policy_digest(policy_config)
    return PolicyResolution(
        semantic_mode=semantic_mode,
        effective_preset=effective_preset,
        policy_digest=digest,
        arm=arm,
        policy_config=policy_config,
        semantic_runtime=semantic_runtime,
        key_configured=key_configured,
        requested_preset=cfg.preset,
        resolved_base_preset=resolved_preset,
        judge_runtime=judge_runtime,
    )


def build_user_plugin_binding(
    cfg: PluginConfig,
    *,
    host: str,
    run_id: str,
    session_id: str,
    actor_id: str,
    generation: int,
    harness_version: str,
    audit_path: Path | str | None,
    ledger: TrajectoryLedger | None = None,
    path_platform: Literal["windows", "posix"] | None = None,
    environ: Mapping[str, str] | None = None,
    semantic_factory: Callable[[PluginConfig, str, float], SemanticRuntime] | None = None,
    router: JudgeRouter | None = None,
) -> tuple[Binding, PolicyResolution]:
    canonical = canonical_user_plugin_host(host)
    if (
        canonical is None
        or canonical not in HOST_METADATA_TABLE
        or not supports_user_plugin_version(canonical, harness_version)
    ):
        raise ValueError(
            f"unknown_host_version: host={host!r} version={harness_version!r}"
        )

    capabilities = host_capabilities_for(canonical)
    if audit_path is not None:
        resolved_audit = Path(audit_path)
        if not resolved_audit.name:
            raise ValueError("invalid_audit_path")
    else:
        digest = hashlib.sha256(
            f"{canonical}:{run_id}:{session_id}:{actor_id}:{generation}".encode(
                "utf-8"
            )
        ).hexdigest()[:16]
        resolved_audit = Path(cfg.state_dir) / "audit" / f"{digest}.jsonl"

    resolution = resolve_policy(
        cfg, environ=environ, semantic_factory=semantic_factory, router=router,
        host=canonical if semantic_factory is None else None,
        root_session_id=session_id, scope_id=actor_id, generation=generation,
    )

    if ledger is None:
        model_id = (
            resolution.policy_config.intent_model
            if resolution.semantic_mode == "full"
            else "local-only"
        )
        task_id = str(cfg.rq5.get("task_id") or session_id)
        ledger = TrajectoryLedger(
            task_id=task_id, harness=canonical, model_id=model_id
        )

    effective_platform = (
        path_platform
        if path_platform is not None
        else ("windows" if os.name == "nt" else "posix")
    )

    binding = Binding(
        scope=(canonical, run_id, session_id, actor_id, generation),
        version=harness_version,
        arm=resolution.arm,
        revision=POLICY_REVISION,
        ledger=ledger,
        audit_path=resolved_audit,
        semantic=resolution.semantic_runtime,
        capabilities=capabilities,
        path_platform=effective_platform,
        policy_config=resolution.policy_config,
        user_plugin_mode=True,
    )
    return binding, resolution


def build_user_plugin_session(
    cfg: PluginConfig,
    *,
    host: str,
    run_id: str,
    session_id: str,
    actor_id: str,
    generation: int,
    harness_version: str,
    audit_path: Path | str | None,
    ledger: TrajectoryLedger | None = None,
    path_platform: Literal["windows", "posix"] | None = None,
    environ: Mapping[str, str] | None = None,
    semantic_factory: Callable[[PluginConfig, str, float], SemanticRuntime] | None = None,
    context: DirectGraphContext | None = None,
    router: JudgeRouter | None = None,
) -> tuple[NativeSession, PolicyResolution]:
    binding, resolution = build_user_plugin_binding(
        cfg,
        host=host,
        run_id=run_id,
        session_id=session_id,
        actor_id=actor_id,
        generation=generation,
        harness_version=harness_version,
        audit_path=audit_path,
        ledger=ledger,
        path_platform=path_platform,
        environ=environ,
        semantic_factory=semantic_factory,
        router=router,
    )
    graph_ctx = (
        context
        if context is not None
        else graph_context_for(binding.scope[0], binding.path_platform)
    )
    session = open_session(binding, graph_ctx)
    return session, resolution


__all__ = [
    "DEFAULT_RUN_TIMEOUT_S",
    "FULL_PRESET",
    "LOCAL_ONLY_PRESET",
    "LOCAL_ONLY_V29_PRESET",
    "LOCAL_ONLY_V30_PRESET",
    "V29_PRESET",
    "V30_PRESET",
    "PolicyResolution",
    "apply_active_policy_overrides",
    "build_user_plugin_binding",
    "build_user_plugin_session",
    "graph_context_for",
    "host_capabilities_for",
    "resolve_policy",
]
