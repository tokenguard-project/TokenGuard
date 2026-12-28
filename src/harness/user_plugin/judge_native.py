"""Host-native one-shot CLI implementations of the semantic judge contract."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

from .host_metadata import PRODUCT_HOSTS, get_host_metadata
from .judge_contracts import (
    BackendCapabilities,
    BackendKind,
    CancellationToken,
    HostContext,
    JudgeRequest,
    JudgeResult,
    JudgeStatus,
    JudgeUsage,
    ModelResolution,
    ModelTier,
    SemanticJudgeBackend,
    extract_json_object,
)
from .judge_process import IsolatedProcessResult, resolve_cli_executable, run_isolated_cli

__all__ = [
    "ALL_NATIVE_CLI_HOSTS",
    "ClaudeNativeBackend",
    "CodexNativeBackend",
    "DshNativeBackend",
    "AntigravityNativeBackend",
    "CursorNativeBackend",
    "create_native_cli_backend",
    "format_judge_prompt",
]

ALL_NATIVE_CLI_HOSTS = PRODUCT_HOSTS
_JSON_INSTRUCTION = "Return exactly one valid JSON object. Do not use Markdown or call tools."
_RATE_LIMIT = re.compile(
    r"\b429\b|rate[\s_-]*limit|too many requests|resource_exhausted|"
    r"(?:usage|quota) limit|quota (?:exceeded|exhausted)", re.I,
)
_AUTH = re.compile(
    r"\b(?:401|403|unauthenticated|unauthorized)\b|"
    r"auth(?:entication)?[\s_-]+(?:required|failed|fails|error)|"
    r"(?:not logged in|log[\s-]*in|sign[\s-]*in|missing credentials)|"
    r"(?:invalid|missing|expired|no)[\s_-]+(?:api[\s_-]*key|credentials|token)|"
    r"api[\s_-]*key.{0,25}(?:required|invalid|missing|not set|not found)", re.I,
)
_TIMEOUT = re.compile(r"\b(?:408|504|timeout)\b|\btimed out\b|deadline[_ ]exceeded", re.I)
_CANCELLED = re.compile(r"\bcancell?ed\b|\binterrupted\b", re.I)
_CODEX_CHEAP_TIERS = ("luna", "sol-mini", "spark", "mini", "cheap")
_CODEX_KNOWN_ACCESSIBLE_CHEAP = ("gpt-5.6-luna", "gpt-5-mini", "gpt-4.1-mini", "o4-mini")
_MODEL_REJECTED = re.compile(
    r"model_not_in_accessible_catalog|model_not_found|unsupported[\s_-]+model|"
    r"does not exist|not supported when using|invalid[\s_-]+model|unknown[\s_-]+model|"
    r"\b400\b.*(?:model|catalog|bad request)|(?:model|catalog).*\b400\b",
    re.I,
)
_ANTIGRAVITY_MAX_ARG_CHARS = 24000
_DSH_COPY_SUFFIXES = frozenset({".json", ".yml", ".yaml", ".toml", ".cfg", ".conf", ".ini"})
_MODEL_SLUG = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.:/-]{0,127}")
_FAILURE_CODES = {"401", "403", "429", "408", "504"}
_FAILURE_STATES = {
    "ERROR", "FAILED", "CANCELED", "CANCELLED", "INTERRUPTED", "INVALID", "TIMEOUT",
    "AUTH_REQUIRED", "RATE_LIMITED", "DEADLINE_EXCEEDED", "UNAUTHENTICATED",
}
_USAGE_FIELDS = {
    "input_tokens": ("input_tokens", "inputTokens"),
    "output_tokens": ("output_tokens", "outputTokens"),
    "cache_read_tokens": (
        "cache_read_tokens", "cached_input_tokens", "cache_read_input_tokens",
        "cacheReadTokens", "cacheReadInputTokens",
    ),
    "cache_write_tokens": (
        "cache_write_tokens", "cache_creation_input_tokens",
        "cacheWriteTokens", "cacheCreationInputTokens",
    ),
    "reasoning_tokens": ("reasoning_tokens", "thinking_tokens", "reasoningTokens"),
}


def format_judge_prompt(request: JudgeRequest) -> str:
    """Format ordered messages with a conservative four UTF-8 bytes/token cap."""
    limit = request.budget.max_input_tokens * 4
    if limit < len(_JSON_INSTRUCTION):
        return ""
    sections = [_JSON_INSTRUCTION]
    remaining = limit - len(_JSON_INSTRUCTION)
    for message in request.messages:
        label = "\n\n" + message.get("role", "user").capitalize() + ":\n"
        available = remaining - len(label.encode("utf-8"))
        if available <= 0:
            break
        content = message.get("content", "").encode("utf-8")[:available]
        sections.append(label + content.decode("utf-8", errors="ignore"))
        remaining = available - len(content)
    return "".join(sections)


def _strict_json_object(text: str) -> dict[str, Any] | None:
    def _reject(value: str) -> None:
        raise ValueError(f"Invalid JSON constant {value}")

    try:
        parsed = json.loads(text, parse_constant=_reject)
    except (ValueError, RecursionError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _records(stdout: str) -> list[dict[str, Any]]:
    """Accept one JSON envelope or a JSONL stream, tolerating non-JSON banners."""
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if not lines:
        return []
    jsonl_records: list[dict[str, Any]] = []
    saw_broken_json_line = False
    for line in lines:
        if line.startswith("{"):
            entry = _strict_json_object(line)
            if entry is None:
                saw_broken_json_line = True
            else:
                jsonl_records.append(entry)
    if jsonl_records and not saw_broken_json_line:
        return jsonl_records
    if saw_broken_json_line and len(lines) == 1:
        return []
    whole = extract_json_object(stdout)
    if whole is not None:
        return [whole]
    return jsonl_records if jsonl_records else []


def _usage(data: Any, cost: Any = None, *, separate_cache: bool = False) -> JudgeUsage | None:
    counts: dict[str, int] = {}
    if isinstance(data, Mapping):
        for field, names in _USAGE_FIELDS.items():
            for name in names:
                value = data.get(name)
                if type(value) is int and value >= 0:
                    counts[field] = value
                    break
        if cost is None:
            cost = data.get("cost_usd", data.get("costUSD"))
    cost_usd = cost if type(cost) in (int, float) and 0 <= cost < math.inf else None
    if not counts and cost_usd is None:
        return None
    if separate_cache:
        counts["input_tokens"] = (
            counts.get("input_tokens", 0)
            + counts.get("cache_read_tokens", 0)
            + counts.get("cache_write_tokens", 0)
        )
    return JudgeUsage(**counts, cost_usd=cost_usd)


def _model_name(data: Mapping[str, Any]) -> str | None:
    model = data.get("model")
    return model if isinstance(model, str) and model else None


def _payload(data: Mapping[str, Any], fields: Sequence[str]) -> str | None:
    for field in fields:
        value = data.get(field)
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, dict):
            return json.dumps(value, ensure_ascii=False)
    return None


def _diagnostic_status(text: str) -> tuple[JudgeStatus, str] | None:
    if _RATE_LIMIT.search(text):
        return "rate_limited", "cli_rate_limited"
    if _AUTH.search(text):
        return "auth_required", "cli_auth_required"
    if _TIMEOUT.search(text):
        return "timeout", "cli_timeout"
    if _CANCELLED.search(text):
        return "cancelled", "cli_cancelled"
    return None


def _plain_diagnostic(text: str) -> str:
    return "" if text.lstrip().startswith(("{", "[", "```")) else text


def _cli_failure(
    process: IsolatedProcessResult, records: Sequence[Mapping[str, Any]]
) -> tuple[JudgeStatus, str] | None:
    if process.cancelled:
        return "cancelled", "cancelled"
    if process.timed_out:
        return "timeout", "deadline_exceeded"
    if process.error:
        if process.error in {"FileNotFoundError", "PermissionError", "OSError", "ValueError"}:
            return "unavailable", "cli_launch_failed"
        return "error", "cli_io_failed"

    errors = []
    for record in records:
        kind = record.get("type")
        status = str(record.get("status", "")).upper()
        code = str(record.get("code", ""))
        if kind == "tool_result":
            continue
        if (
            kind in ("error", "turn.failed")
            or status in _FAILURE_STATES or status in _FAILURE_CODES or code in _FAILURE_CODES
            or record.get("is_error")
            or (
                kind in (None, "result", "final")
                and (record.get("error") or process.exit_code)
            )
        ):
            diagnostic = {
                key: record[key]
                for key in ("error", "errors", "message", "result", "response", "text", "code", "status")
                if key in record
            }
            errors.append(json.dumps(diagnostic) if diagnostic else "cli_error")

    # A valid answer can contain phrases such as "401" or "log in". Search
    # stdout only when it is a plain diagnostic or the CLI reported failure.
    # Structured JSON error records take precedence over noisy stderr warnings
    # (for example, Codex printing a background model-refresh timeout on stderr
    # while returning a structured HTTP 400 model_not_found error on stdout).
    if process.exit_code or errors or not records:
        if errors:
            error_text = "\n".join(errors)
            if _MODEL_REJECTED.search(error_text):
                return "error", f"cli_exit_{process.exit_code}" if process.exit_code else "cli_error"
            if failure := _diagnostic_status(error_text):
                return failure
        stdout_error = _plain_diagnostic(process.stdout) if not records else ""
        stderr_and_plain = "\n".join([process.stderr, stdout_error])
        if not (errors and _MODEL_REJECTED.search("\n".join(errors))):
            if failure := _diagnostic_status(stderr_and_plain):
                return failure
    if process.exit_code or errors:
        return "error", f"cli_exit_{process.exit_code}" if process.exit_code else "cli_error"
    return None


class _BaseNativeCliBackend:
    host: str
    backend_id: str
    backend_kind: BackendKind = "host_cli"
    _auth_env: tuple[str, ...] = ()
    _history_disabled = False
    _tools_disabled = False
    _mcp_disabled = False
    _persistence_disabled = False

    def __init__(
        self,
        *,
        model_override: str | None = None,
        executable_override: str | Path | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self._metadata = get_host_metadata(self.host)
        self._model_override = (model_override or "").strip() or None
        self._executable_override = executable_override
        self._environ = dict(environ) if environ is not None else None

    def _effective_environ(self, request: JudgeRequest | None = None) -> dict[str, str]:
        if request is not None:
            meta_env = request.metadata.get("_host_environ") or request.metadata.get("environ")
            if isinstance(meta_env, Mapping) and meta_env:
                return dict(meta_env)
        if self._environ is not None:
            return dict(self._environ)
        return os.environ.copy()

    def _executable(self, environ: Mapping[str, str]) -> Path | None:
        candidates = self._metadata.native_cli_candidates
        if self._executable_override is not None:
            candidates = (str(self._executable_override),)
        return resolve_cli_executable(candidates, environ)

    def probe(self, context: HostContext) -> BackendCapabilities:
        environ = context.environ or (
            self._environ if self._environ is not None else os.environ
        )
        executable = self._executable(environ)
        # hooks_disabled covers the TokenGuard hooks, which honor the bypass
        # even on hosts that lack a global hook-disable switch.
        return BackendCapabilities(
            backend_id=self.backend_id, backend_kind=self.backend_kind, host=self.host,
            available=executable is not None, hooks_disabled=executable is not None,
            session_persistence_disabled=self._persistence_disabled,
            history_disabled=self._history_disabled, tools_disabled=self._tools_disabled,
            mcp_disabled=self._mcp_disabled,
            executable_path=str(executable) if executable else None,
            reason=None if executable else "cli_not_found",
        )

    def _cheap_model(self, environ: Mapping[str, str]) -> str | None:
        default = self._metadata.default_cheap_model
        return default if default != "auto-cheap" else None

    def resolve_model(
        self, context: HostContext, tier: ModelTier = "cheap"
    ) -> ModelResolution | None:
        if self._model_override and self._model_override != "auto-cheap":
            return ModelResolution(
                requested_alias=self._model_override,
                resolved_model=self._model_override,
                tier=tier,
                provider=self.host,
            )
        if tier == "default":
            host_model = (context.host_model_id or "").strip() or None
            if host_model is None:
                return None
            return ModelResolution(
                requested_alias="default",
                resolved_model=host_model,
                tier=tier,
                provider=self.host,
            )
        alias = self._model_override or self._metadata.default_cheap_model
        environ = context.environ or (
            self._environ if self._environ is not None else os.environ
        )
        model = self._cheap_model(environ) if alias == "auto-cheap" else alias
        if model is None:
            return None
        return ModelResolution(
            requested_alias=alias, resolved_model=model, tier=tier, provider=self.host
        )

    def _extra_auth_env(self, environ: Mapping[str, str]) -> dict[str, str]:
        auth_names = self._metadata.env_api_key_candidates + self._auth_env
        return {name: environ[name] for name in auth_names if name in environ}

    def _candidate_models(
        self, environ: Mapping[str, str], request: JudgeRequest
    ) -> list[str | None]:
        resolution = self.resolve_model(
            HostContext(self.host, environ=environ), request.model_tier
        )
        return [resolution.resolved_model if resolution else None]

    def _on_model_rejected(self, model: str | None) -> None:
        """Record a rejected model slug for backends supporting automatic retry."""

    def _on_model_verified(self, model: str | None) -> None:
        """Cache a verified working model for subsequent calls."""

    def _supports_model_retry(self, request: JudgeRequest) -> bool:
        return False

    def _argv(
        self, executable: Path, model: str | None, request: JudgeRequest, timeout_s: float
    ) -> list[str]:
        raise NotImplementedError

    def _output(
        self, records: list[dict[str, Any]]
    ) -> tuple[str | None, JudgeUsage | None, str | None]:
        raise NotImplementedError

    def _run(
        self,
        argv: Sequence[str],
        *,
        model: str | None,
        prompt: str,
        deadline: float,
        environ: Mapping[str, str],
        extra_env: Mapping[str, str],
        cancel: CancellationToken | None,
        attempt_id: str,
    ) -> IsolatedProcessResult:
        return run_isolated_cli(
            argv, stdin_text=prompt, timeout_s=deadline - time.monotonic(),
            environ=environ, cancel=cancel, extra_env=extra_env, run_id=attempt_id,
        )

    @staticmethod
    def _is_model_rejected(
        process: IsolatedProcessResult, records: Sequence[Mapping[str, Any]]
    ) -> bool:
        parts = [process.stderr, process.stdout]
        for record in records:
            if record.get("type") in ("error", "turn.failed") or record.get("error"):
                parts.append(json.dumps(record, ensure_ascii=False))
        return bool(_MODEL_REJECTED.search("\n".join(parts)))

    def infer(
        self,
        request: JudgeRequest,
        *,
        deadline: float,
        cancel: CancellationToken | None = None,
    ) -> JudgeResult:
        started = time.monotonic()
        deadline = min(deadline, started + request.budget.timeout_ms / 1000)
        attempt_id = request.attempt_id or uuid4().hex
        model: str | None = None

        def result(status: JudgeStatus, reason: str | None = None, **kwargs: Any) -> JudgeResult:
            return JudgeResult(
                status=status, backend_id=self.backend_id, backend_kind=self.backend_kind,
                requested_model=model, attempt_id=attempt_id, failure_reason=reason,
                latency_ms=round((time.monotonic() - started) * 1000), **kwargs,
            )

        if request.host != self.host:
            return result("unavailable", "host_mismatch")
        if cancel is not None and cancel.is_cancelled:
            return result("cancelled", "cancelled")
        if deadline <= started:
            return result("timeout", "deadline_exceeded")
        environ = self._effective_environ(request)
        executable = self._executable(environ)
        if executable is None:
            return result("unavailable", "cli_not_found")
        prompt = format_judge_prompt(request)
        if not prompt:
            return result("budget_exhausted", "input_budget_exhausted")
        auth = self._extra_auth_env(environ)
        candidates = self._candidate_models(environ, request)
        can_retry = self._supports_model_retry(request)

        last_failure: tuple[JudgeStatus, str] = ("error", "cli_error")
        for idx, candidate in enumerate(candidates):
            if cancel is not None and cancel.is_cancelled:
                return result("cancelled", "cancelled")
            remaining_s = deadline - time.monotonic()
            if remaining_s <= 0:
                return result("timeout", "deadline_exceeded")
            model = candidate
            try:
                argv = self._argv(executable, model, request, remaining_s)
                process = self._run(
                    argv, model=model, prompt=prompt, deadline=deadline, environ=environ,
                    extra_env=auth, cancel=cancel, attempt_id=attempt_id,
                )
            except (OSError, ValueError, TypeError):
                return result("unavailable", "cli_setup_failed")

            records = _records(process.stdout)
            if failure := _cli_failure(process, records):
                last_failure = failure
                if (
                    can_retry
                    and model is not None
                    and not process.cancelled
                    and (failure[0] == "error" or (failure[0] == "timeout" and not process.timed_out))
                    and idx + 1 < len(candidates)
                    and self._is_model_rejected(process, records)
                ):
                    self._on_model_rejected(model)
                    continue
                return result(*failure)
            raw, usage, actual_model = self._output(records)
            parsed = extract_json_object(raw) if raw is not None else None
            if parsed is None:
                diagnostic = "\n".join([process.stderr, _plain_diagnostic(raw or "")])
                if failure := _diagnostic_status(diagnostic):
                    return result(*failure, usage=usage, actual_model=actual_model)
                return result(
                    "invalid_schema", "invalid_json_object", usage=usage, actual_model=actual_model
                )
            if can_retry:
                self._on_model_verified(model)
            return result("ok", parsed=parsed, raw_text=raw, usage=usage, actual_model=actual_model)
        return result(*last_failure)

    def close(self) -> None:
        """Each call owns its process and disposable state."""


class ClaudeNativeBackend(_BaseNativeCliBackend):
    host = "claude"
    backend_id = "native_cli:claude"
    _auth_env = ("ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_DEFAULT_HAIKU_MODEL")
    _history_disabled = _tools_disabled = _mcp_disabled = _persistence_disabled = True

    def _argv(self, executable, model, request, timeout_s):
        argv = [str(executable), "-p"]
        if model:
            argv.extend(["--model", model])
        argv.extend([
            "--output-format", "json", "--no-session-persistence", "--disable-slash-commands",
            "--tools", "", "--strict-mcp-config", "--max-turns", "1",
            "--settings", '{"disableAllHooks":true}',
        ])
        return argv

    def _output(self, records):
        envelope = records[-1] if records else {}
        models = envelope.get("modelUsage")
        model = _model_name(envelope)
        if model is None and isinstance(models, dict):
            reported = [
                (name, usage) for name, data in models.items()
                if (usage := _usage(data, separate_cache=True)) is not None
            ]
            if reported:
                model, _ = max(reported, key=lambda item: item[1].total_tokens())
        usage = _usage(envelope.get("usage"), envelope.get("total_cost_usd"), separate_cache=True)
        if "usage" not in envelope and isinstance(models, dict) and len(models) == 1:
            usage = _usage(next(iter(models.values())), envelope.get("total_cost_usd"), separate_cache=True)
        return _payload(envelope, ("structured_output", "result")), usage, model


class CodexNativeBackend(_BaseNativeCliBackend):
    host = "codex"
    backend_id = "native_cli:codex"
    _auth_env = ("OPENAI_BASE_URL",)
    _history_disabled = _mcp_disabled = _persistence_disabled = True

    def __init__(
        self,
        *,
        model_override: str | None = None,
        executable_override: str | Path | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(
            model_override=model_override,
            executable_override=executable_override,
            environ=environ,
        )
        self._model_lock = threading.Lock()
        self._rejected_models: set[str] = set()
        self._has_verified_model = False
        self._verified_model: str | None = None

    @staticmethod
    def _codex_home(environ: Mapping[str, str]) -> Path:
        home = environ.get("CODEX_HOME")
        if home:
            return Path(home).expanduser()
        return Path(environ.get("HOME") or environ.get("USERPROFILE") or Path.home()) / ".codex"

    def _extra_auth_env(self, environ: Mapping[str, str]) -> dict[str, str]:
        auth = super()._extra_auth_env(environ)
        try:
            config_path = self._codex_home(environ) / "config.toml"
            with config_path.open("rb") as stream:
                cfg = tomllib.load(stream)
        except (OSError, ValueError, RuntimeError):
            return auth
        provider = cfg.get("model_provider")
        if isinstance(provider, str) and provider and provider != "openai":
            providers = cfg.get("model_providers")
            spec = providers.get(provider) if isinstance(providers, Mapping) else None
            env_key = spec.get("env_key") if isinstance(spec, Mapping) else None
            if (
                isinstance(env_key, str)
                and env_key.strip()
                and env_key in environ
                and env_key.upper()
                not in {
                    "ANTHROPIC_API_KEY",
                    "DEEPSEEK_API_KEY",
                    "GEMINI_API_KEY",
                    "GOOGLE_API_KEY",
                    "CURSOR_API_KEY",
                }
            ):
                auth[env_key] = environ[env_key]
        return auth

    def _cache_cheap_slugs(self, environ: Mapping[str, str]) -> list[str]:
        try:
            directory = self._codex_home(environ)
            cached = json.loads((directory / "models_cache.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, RuntimeError):
            return []
        models = cached.get("models") if isinstance(cached, dict) else None
        if not isinstance(models, list):
            return []
        slugs = [
            entry["slug"] for entry in models
            if isinstance(entry, dict) and isinstance(entry.get("slug"), str)
            and entry.get("visibility") != "hide" and _MODEL_SLUG.fullmatch(entry["slug"])
        ]
        cheap_in_cache: list[str] = []
        seen: set[str] = set()
        # Prefer known accessible lowest-tier models present in cache first.
        slug_set = set(slugs)
        for preferred in _CODEX_KNOWN_ACCESSIBLE_CHEAP:
            if preferred in slug_set and preferred not in seen:
                seen.add(preferred)
                cheap_in_cache.append(preferred)
        for marker in _CODEX_CHEAP_TIERS:
            for slug in slugs:
                if slug not in seen and f"-{marker}-" in f"-{slug.lower()}-":
                    seen.add(slug)
                    cheap_in_cache.append(slug)
        return cheap_in_cache

    def _cheap_model(self, environ: Mapping[str, str]) -> str | None:
        with self._model_lock:
            has_verified = self._has_verified_model
            verified = self._verified_model
            rejected = frozenset(self._rejected_models)
        if has_verified and (verified is None or verified not in rejected):
            return verified
        for slug in self._cache_cheap_slugs(environ):
            if slug not in rejected:
                return slug
        return None

    def _supports_model_retry(self, request: JudgeRequest) -> bool:
        return (
            request.model_tier == "cheap"
            and (self._model_override is None or self._model_override == "auto-cheap")
        )

    def _candidate_models(
        self, environ: Mapping[str, str], request: JudgeRequest
    ) -> list[str | None]:
        if not self._supports_model_retry(request):
            return super()._candidate_models(environ, request)
        with self._model_lock:
            has_verified = self._has_verified_model
            verified = self._verified_model
            rejected = set(self._rejected_models)
        ordered: list[str | None] = []
        if has_verified and (verified is None or verified not in rejected):
            ordered.append(verified)
        cache_slugs = self._cache_cheap_slugs(environ)
        for slug in cache_slugs:
            if slug not in rejected and slug not in ordered:
                ordered.append(slug)
        if cache_slugs:
            for fallback in _CODEX_KNOWN_ACCESSIBLE_CHEAP:
                if fallback not in rejected and fallback not in ordered:
                    ordered.append(fallback)
        # Final fallback: omit -m so Codex uses its own default accessible model.
        if None not in ordered:
            ordered.append(None)
        return ordered

    def _on_model_rejected(self, model: str | None) -> None:
        if model is None:
            return
        with self._model_lock:
            self._rejected_models.add(model)
            if self._has_verified_model and self._verified_model == model:
                self._has_verified_model = False
                self._verified_model = None

    def _on_model_verified(self, model: str | None) -> None:
        with self._model_lock:
            self._has_verified_model = True
            self._verified_model = model

    def _argv(self, executable, model, request, timeout_s):
        argv = [
            str(executable), "-a", "never", "exec", "--ephemeral", "--json",
            "--skip-git-repo-check", "--sandbox", "read-only", "-c", "features.hooks=false",
            "-c", "features.shell_tool=false", "-c", "features.apps=false",
            "-c", "features.plugins=false", "-c", "features.multi_agent=false",
            "-c", "mcp_servers={}", "-c", 'history.persistence="none"',
            "-c", 'web_search="disabled"', "-c", 'model_reasoning_effort="low"',
        ]
        if model:
            argv.extend(["-m", model])
        return [*argv, "-"]

    def _output(self, records):
        raw = usage = model = None
        for event in records:
            model = _model_name(event) or model
            if event.get("type") == "item.completed":
                item = event.get("item")
                if isinstance(item, dict) and item.get("type") == "agent_message":
                    raw = _payload(item, ("text",))
            elif event.get("type") == "turn.completed":
                usage = _usage(event.get("usage"))
        return raw, usage, model


class DshNativeBackend(_BaseNativeCliBackend):
    host = "dsh"
    backend_id = "native_cli:dsh"
    _auth_env = ("DEEPSEEK_BASE_URL",)

    def _argv(self, executable, model, request, timeout_s):
        return [str(executable), "--profile", "headless", "--json", "-"]

    @staticmethod
    def _copy_dsh_config(environ: Mapping[str, str], dst: Path) -> None:
        raw_home = environ.get("DSH_HOME")
        src = (
            Path(raw_home).expanduser()
            if raw_home
            else Path(environ.get("HOME") or environ.get("USERPROFILE") or Path.home()) / ".dsh"
        )
        if not src.is_dir():
            return
        try:
            entries = list(src.iterdir())
        except OSError:
            return
        for entry in entries:
            if entry.name == "cordis.patch.yml" or not entry.is_file():
                continue
            if entry.suffix.lower() not in _DSH_COPY_SUFFIXES:
                continue
            try:
                shutil.copy2(entry, dst / entry.name)
            except OSError:
                continue

    def _run(self, argv, *, model, extra_env, environ, **kwargs):
        patch: list[dict[str, Any]] = []
        if model:
            provider, _, name = model.rpartition("/")
            patch.append({
                "id": "agent-default-model",
                "config": {"provider": provider or "deepseek-official", "model": name},
            })
        patch.append({"id": "session-title-llm", "disabled": True})
        with tempfile.TemporaryDirectory(prefix="tg_judge_dsh_") as home:
            home_path = Path(home)
            self._copy_dsh_config(environ, home_path)
            (home_path / "cordis.patch.yml").write_text(json.dumps(patch), encoding="utf-8")
            return super()._run(
                argv, model=model, environ=environ, extra_env={
                    **extra_env, "DSH_HOME": home, "DSH_AGENTS_HOME": home,
                    "DSH_TELEMETRY_DISABLED": "1",
                }, **kwargs,
            )

    def _output(self, records):
        raw = usage = model = None
        steps = []
        for event in records:
            model = _model_name(event) or model
            if event.get("type") in (None, "final", "result"):
                raw = _payload(event, ("result", "response", "text"))
                usage = _usage(event.get("usage")) or usage
            elif event.get("type") == "status" and event.get("phase") == "step_end":
                steps.append(_usage(event.get("usage")))
            elif event.get("type") == "usage":
                usage = _usage(event.get("usage", event))
        if usage is None and steps and all(step is not None for step in steps):
            usage = JudgeUsage(**{
                field: sum(getattr(step, field) for step in steps)
                for field in _USAGE_FIELDS
            })
        return raw, usage, model


class AntigravityNativeBackend(_BaseNativeCliBackend):
    host = "antigravity"
    backend_id = "native_cli:antigravity"
    _auth_env = ("GEMINI_BASE_URL", "GOOGLE_GEMINI_BASE_URL")

    def _argv(self, executable, model, request, timeout_s):
        argv = [
            str(executable), "--no-server", "--effort", "low",
            "--output-format", "json", "--disable-slash-commands",
            "--print-timeout", f"{max(1, int(timeout_s))}s",
        ]
        if model:
            argv.extend(["--model", model])
        return argv

    def _run(self, argv, *, model, prompt, deadline, environ, extra_env, cancel, attempt_id):
        arg_prompt = (
            prompt[:_ANTIGRAVITY_MAX_ARG_CHARS]
            if os.name == "nt" and len(prompt) > _ANTIGRAVITY_MAX_ARG_CHARS
            else prompt
        )
        return super()._run(
            [*argv, f"-p={arg_prompt}"],
            model=model,
            prompt="",
            deadline=deadline,
            environ=environ,
            extra_env=extra_env,
            cancel=cancel,
            attempt_id=attempt_id,
        )

    def _output(self, records):
        envelope = records[-1] if records else {}
        return (
            _payload(envelope, ("structured_output", "response", "result", "text")),
            _usage(envelope.get("usage", envelope)),
            _model_name(envelope),
        )


class CursorNativeBackend(_BaseNativeCliBackend):
    host = "cursor"
    backend_id = "native_cli:cursor"
    _auth_env = ("CURSOR_API_KEY",)

    def _executable(self, environ):
        executable = super()._executable(environ)
        if executable and executable.stem.lower() == "cursor":
            return None
        return executable

    def _argv(self, executable, model, request, timeout_s):
        argv = [str(executable), "-p", "--mode", "ask", "--trust", "--output-format", "json"]
        if model:
            argv.extend(["--model", model])
        return argv

    def _output(self, records):
        envelope = records[-1] if records else {}
        return (
            _payload(envelope, ("result", "text")),
            _usage(envelope.get("usage"), separate_cache=True),
            _model_name(envelope),
        )


_BACKENDS = {
    backend.host: backend for backend in (
        ClaudeNativeBackend, CodexNativeBackend, DshNativeBackend,
        AntigravityNativeBackend, CursorNativeBackend,
    )
}


def create_native_cli_backend(
    host: str,
    *,
    model_override: str | None = None,
    executable_override: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> SemanticJudgeBackend | None:
    """Create a backend for a canonical host; availability is checked by probe."""
    backend = _BACKENDS.get(host)
    if backend is None:
        return None
    return backend(
        model_override=model_override,
        executable_override=executable_override,
        environ=environ,
    )
