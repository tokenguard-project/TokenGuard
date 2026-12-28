"""Shared semantic judge contracts for backends, scheduling, and hook entry points."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from threading import Event
from typing import Any, Literal, Protocol, runtime_checkable

__all__ = [
    "ENV_BYPASS",
    "ENV_ROLE",
    "ENV_JUDGE_DEPTH",
    "ENV_JUDGE_RUN_ID",
    "ROLE_SEMANTIC_JUDGE",
    "BackendKind",
    "JudgePurpose",
    "JudgeStatus",
    "ModelTier",
    "HostContext",
    "BackendCapabilities",
    "ModelResolution",
    "JudgeUsage",
    "JudgeBudget",
    "JudgeCacheKey",
    "JudgeRequest",
    "JudgeResult",
    "RouteStep",
    "RoutePlan",
    "JudgeDiagnostics",
    "CancellationToken",
    "SemanticJudgeBackend",
    "build_judge_bypass_env",
    "extract_json_object",
    "is_internal_judge_env",
]

ENV_BYPASS = "TOKENGUARD_BYPASS"
ENV_ROLE = "TOKENGUARD_ROLE"
ENV_JUDGE_DEPTH = "TOKENGUARD_JUDGE_DEPTH"
ENV_JUDGE_RUN_ID = "TOKENGUARD_JUDGE_RUN_ID"
ROLE_SEMANTIC_JUDGE = "semantic_judge"


def is_internal_judge_env(environ: Mapping[str, str] | None = None) -> bool:
    """Check the bypass flag, judge role, or a positive judge depth."""
    env = os.environ if environ is None else environ
    if env.get(ENV_BYPASS, "").strip().lower() in {"1", "true", "yes", "on"}:
        return True
    if env.get(ENV_ROLE) == ROLE_SEMANTIC_JUDGE:
        return True
    try:
        return int(env.get(ENV_JUDGE_DEPTH, "0")) >= 1
    except ValueError:
        return False


def build_judge_bypass_env(run_id: str, depth: int = 1) -> dict[str, str]:
    """Build the environment entries for a semantic judge process."""
    return {
        ENV_BYPASS: "1",
        ENV_ROLE: ROLE_SEMANTIC_JUDGE,
        ENV_JUDGE_DEPTH: str(depth),
        ENV_JUDGE_RUN_ID: run_id,
    }


ModelTier = Literal["cheap", "default"]
JudgePurpose = Literal[
    "request_kind",
    "finish",
    "dispatch_drift",
    "exploration_drift",
    "staged_v2",
    "legacy_intent",
]
JudgeStatus = Literal[
    "ok",
    "unavailable",
    "timeout",
    "rate_limited",
    "invalid_schema",
    "auth_required",
    "unsafe_isolation",
    "budget_exhausted",
    "cancelled",
    "expired",
    "error",
]
BackendKind = Literal["host_api", "host_cli", "custom_api", "deterministic"]


@dataclass(frozen=True)
class HostContext:
    host: str
    surface: str = "cli"
    root_session_id: str = ""
    scope_id: str = "main"
    cwd: str | None = None
    host_model_id: str | None = None
    environ: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class BackendCapabilities:
    backend_id: str
    backend_kind: BackendKind
    host: str | None
    available: bool
    hooks_disabled: bool = True
    session_persistence_disabled: bool = True
    history_disabled: bool = True
    tools_disabled: bool = True
    mcp_disabled: bool = True
    workspace_isolated: bool = True
    usage_observable: bool = True
    executable_path: str | None = None
    version: str | None = None
    reason: str | None = None


@dataclass(frozen=True)
class ModelResolution:
    requested_alias: str
    resolved_model: str
    tier: ModelTier = "cheap"
    provider: str = ""


@dataclass(frozen=True)
class JudgeUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float | None = None
    measurement_kind: Literal["measured", "estimated", "unavailable"] = "measured"

    def total_tokens(self) -> int:
        """Sum input and output totals after provider-side normalization."""
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class JudgeBudget:
    max_input_tokens: int = 2400
    max_output_tokens: int = 512
    timeout_ms: int = 4500


def _sha256_json(value: Any) -> str:
    import hashlib
    import json

    data = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class JudgeCacheKey:
    host: str
    root_session_id: str
    actor_id: str
    generation: int
    request_epoch: int
    purpose: JudgePurpose
    prompt_version: str
    schema_version: str
    prior_digest: str
    input_digest: str
    backend_id: str
    model_id: str

    def digest(self) -> str:
        return _sha256_json(asdict(self))


@dataclass(frozen=True)
class JudgeRequest:
    host: str
    purpose: JudgePurpose
    messages: tuple[Mapping[str, str], ...]
    root_session_id: str = ""
    scope_id: str = "main"
    actor_id: str = "main"
    surface: str = "cli"
    generation: int = 1
    request_epoch: int = 1
    prompt_version: str = "v30"
    schema_version: str = "v1"
    prior_digest: str = ""
    json_schema: Mapping[str, Any] | None = None
    budget: JudgeBudget = field(default_factory=JudgeBudget)
    model_tier: ModelTier = "cheap"
    attempt_id: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def input_digest(self) -> str:
        """Hash the ordered messages with a canonical key order per message."""
        return _sha256_json(tuple(dict(message) for message in self.messages))

    def cache_key(self, *, backend_id: str, model_id: str) -> JudgeCacheKey:
        return JudgeCacheKey(
            host=self.host,
            root_session_id=self.root_session_id,
            actor_id=self.actor_id,
            generation=self.generation,
            request_epoch=self.request_epoch,
            purpose=self.purpose,
            prompt_version=self.prompt_version,
            schema_version=self.schema_version,
            prior_digest=self.prior_digest,
            input_digest=self.input_digest(),
            backend_id=backend_id,
            model_id=model_id,
        )


@dataclass(frozen=True)
class JudgeResult:
    status: JudgeStatus
    parsed: Mapping[str, Any] | None = None
    raw_text: str | None = None
    backend_id: str = ""
    backend_kind: BackendKind = "deterministic"
    requested_model: str | None = None
    actual_model: str | None = None
    usage: JudgeUsage | None = None
    latency_ms: int = 0
    attempt_id: str = ""
    failure_reason: str | None = None
    retry_after_s: float | None = None

    @property
    def ok(self) -> bool:
        return self.status == "ok" and self.parsed is not None


@dataclass(frozen=True)
class RouteStep:
    backend_id: str
    backend_kind: BackendKind
    model: ModelResolution | None = None
    reason: str = ""


@dataclass(frozen=True)
class RoutePlan:
    host: str
    mode: str
    steps: tuple[RouteStep, ...]
    fallback_reason: str | None = None


@dataclass(frozen=True)
class JudgeDiagnostics:
    host: str
    active_backend_id: str
    active_backend_kind: BackendKind
    resolved_model: str | None
    available_backends: tuple[BackendCapabilities, ...]
    circuit_open: bool = False
    calls_total: int = 0
    calls_ok: int = 0
    calls_failed: int = 0
    cache_hits: int = 0
    fallback_reason: str | None = None


class CancellationToken:
    """Cancellation signal that can be shared by multiple threads."""

    def __init__(self) -> None:
        self._event = Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout)


@runtime_checkable
class SemanticJudgeBackend(Protocol):
    backend_id: str
    backend_kind: BackendKind

    def probe(self, context: HostContext) -> BackendCapabilities: ...

    def resolve_model(
        self, context: HostContext, tier: ModelTier = "cheap"
    ) -> ModelResolution | None: ...

    def infer(
        self,
        request: JudgeRequest,
        *,
        deadline: float,
        cancel: CancellationToken | None = None,
    ) -> JudgeResult: ...

    def close(self) -> None: ...


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant {value}")


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Read one complete JSON object, tolerating surrounding prose or fences."""
    import json
    import re

    if not raw_text or not raw_text.strip():
        return None

    # Handle fenced blocks first; ignore trailing prose after the closing fence
    # while still rejecting unclosed fences or non-object fenced payloads.
    if "```" in raw_text:
        fence = re.search(
            r"```(?:json)?\s*(.*?)```", raw_text, re.IGNORECASE | re.DOTALL
        )
        if fence is None:
            return None
        candidate = fence.group(1).strip()
        try:
            parsed = json.loads(candidate, parse_constant=_reject_json_constant)
        except (ValueError, RecursionError):
            return None
        return parsed if isinstance(parsed, dict) else None

    decoder = json.JSONDecoder(parse_constant=_reject_json_constant)
    pos = 0
    length = len(raw_text)
    while pos < length:
        match = re.search(r"\[|\{", raw_text[pos:])
        if match is None:
            return None
        idx = pos + match.start()
        token = match.group()
        if token == "[":
            # Reject actual JSON arrays, but skip bracketed prose prefixes
            # such as "[Note] {...}" or "[INFO] {...}".
            try:
                value, _ = decoder.raw_decode(raw_text, idx)
            except RecursionError:
                return None
            except ValueError:
                pos = idx + 1
                continue
            if isinstance(value, list):
                return None
            pos = idx + 1
            continue
        try:
            value, end = decoder.raw_decode(raw_text, idx)
        except (ValueError, RecursionError):
            return None
        if not isinstance(value, dict):
            return None
        tail = raw_text[end:].lstrip()
        # Reject concatenated JSON objects like "{}{}", while allowing trailing prose.
        if tail.startswith("{"):
            return None
        return value
    return None
