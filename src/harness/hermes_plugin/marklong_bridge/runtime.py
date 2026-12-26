"""Bounded, redacted Hermes bridge runtime: state, payloads and transport.

This module owns everything the plugin does away from the host: the bounded
event queue, session/run/turn state, artifact tracking, tool-call pairing,
event identity, wire payload construction, the flush/probe/context/gate
transport and the background worker.  It deliberately knows nothing about the
host's hook ABI — ``hooks`` translates host callbacks into the typed
operations below.  The plugin uses only the Python standard library because
the box may not have the backend's dependencies.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import queue
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Callable

LOGGER = logging.getLogger(__name__)
BRIDGE_SCHEMA = "hermes-bridge-v1"
EVENT_SCHEMA = "1"
# 动作身份：同一 (tool, category, target) 在两次 callback 里必须得到同一个值。
ACTION_IDENTITY_SCHEMA = "hermes-tool-action-v1"
ACTION_IDENTITY_PREFIX = "hermes:action:v1:"
_STATUS_HEALTH = frozenset({"healthy", "degraded", "unavailable"})
DEFAULT_URL = "http://127.0.0.1:18000"
DEFAULT_TIMEOUT_SECONDS = 0.8
MIN_TIMEOUT_SECONDS = 0.05
MAX_TIMEOUT_SECONDS = 5.0
DEFAULT_QUEUE_SIZE = 128
MAX_BATCH_SIZE = 64
MAX_PROMPT_TEXT = 2048
ROUTING_PREAMBLE_PREFIX = "[内部路由规则"
USER_INPUT_MARKER = "[用户输入]"
MAX_TARGET_TEXT = 512
MAX_HTTP_RESPONSE_BYTES = 64 * 1024
WEB_TARGET_DIGEST_LENGTH = 12
MAX_TOOL_ARGUMENT_KEYS = 32
MAX_TOOL_ARGUMENT_KEY_LENGTH = 64
# 后端说「拦」但没给出文案时的本地兜底，只在 wire 异常时出现。
DEFAULT_BLOCK_MESSAGE = "该动作重复了你已确认要省下的动作，已跳过。"

# 配置错误：一律在创建 worker 之前抛出，绝不降级成默认值。
HERMES_BRIDGE_TOKEN_REQUIRED = "HERMES_BRIDGE_TOKEN_REQUIRED"
HERMES_BRIDGE_URL_INVALID = "HERMES_BRIDGE_URL_INVALID"
HERMES_BRIDGE_TIMEOUT_INVALID = "HERMES_BRIDGE_TIMEOUT_INVALID"
HERMES_BRIDGE_QUEUE_SIZE_INVALID = "HERMES_BRIDGE_QUEUE_SIZE_INVALID"
# 协议错误：认证被拒、契约被拒、回包读不懂。一律上抛，绝不放行。
HERMES_BRIDGE_AUTH_REJECTED = "HERMES_BRIDGE_AUTH_REJECTED"
HERMES_BRIDGE_RESPONSE_INVALID = "HERMES_BRIDGE_RESPONSE_INVALID"
# 健康原因码：只有临时故障会写进 health，且写后不清除。
HERMES_EVENT_QUEUE_FULL = "HERMES_EVENT_QUEUE_FULL"
HERMES_EVENT_DELIVERY_FAILED = "HERMES_EVENT_DELIVERY_FAILED"
HERMES_BACKEND_UNAVAILABLE = "HERMES_BACKEND_UNAVAILABLE"

_CONTEXT_STATUSES = frozenset({"not_ready", "empty", "prompt", "error"})
_GATE_DECISIONS = frozenset({"allow", "block"})
# 唯一一个「临时故障」的内部信号：调用方看到它就把答案降级成放行。
_ISOLATED = object()

# 命令文本里要出现多长的文件名才算「碰到了它」。太短的名字（"a.docx"、"表"）
# 在一段 Python 脚本里撞上纯属巧合，宁可漏认也不要错认。
MIN_ARTIFACT_NAME_MATCH_LENGTH = 4
# 一个会话最多记住多少个交付物名字，防止长会话把字典撑大。
MAX_TRACKED_ARTIFACTS_PER_SESSION = 64
# 单次命令最多上报多少个被碰到的交付物，给事件体积封顶。
MAX_TOUCHED_ARTIFACT_TARGETS = 8

_EXPLICIT_TOOL_CATEGORIES = {
    "mcp_mini_mini_word_create": "write",
    "mcp_mini_mini_excel_create": "write",
    "mcp_office_docx_create": "write",
    "mcp_office_docx_edit": "write",
    "mcp_office_docx_read": "read",
    "mcp_office_gongwen_create": "write",
    "mcp_office_pptx_create": "write",
    "mcp_office_pptx_edit": "write",
    "mcp_office_pptx_read": "read",
    "mcp_office_xlsx_create": "write",
    "mcp_office_xlsx_edit": "write",
    "mcp_office_xlsx_read": "read",
    "mcp_image_gen_image_gen_create": "write",
    "mcp_video_gen_video_gen_create": "write",
}
_ARTIFACT_KIND_BY_TOOL = {
    "mcp_office_docx_create": "docx",
    "mcp_office_docx_edit": "docx",
    "mcp_office_docx_read": "docx",
    "mcp_office_gongwen_create": "docx",
    "mcp_office_pptx_create": "pptx",
    "mcp_office_pptx_edit": "pptx",
    "mcp_office_pptx_read": "pptx",
    "mcp_office_xlsx_create": "xlsx",
    "mcp_office_xlsx_edit": "xlsx",
    "mcp_office_xlsx_read": "xlsx",
    "mcp_mini_mini_word_create": "docx",
    "mcp_mini_mini_excel_create": "xlsx",
    "mcp_image_gen_image_gen_create": "image",
    "mcp_video_gen_video_gen_create": "video",
}
_ARTIFACT_EXTENSIONS = {
    "docx": frozenset({".docx"}),
    "pptx": frozenset({".pptx", ".ppt"}),
    "xlsx": frozenset({".xlsx", ".xls"}),
    "image": frozenset({".png", ".jpg", ".jpeg", ".webp"}),
    "video": frozenset({".mp4", ".mov", ".webm"}),
}
_SECRET_PATTERNS = (
    re.compile(
        r"(?i)(\b(?:api[_-]?key|access[_-]?token|auth(?:orization)?|password|passwd|secret|token)\b\s*[:=]\s*)([\"']?)[^\s,;\"']+",
    ),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+"),
    re.compile(r"\b(?:sk|ghp|github_pat|xox[baprs])-[-_A-Za-z0-9]{8,}\b"),
)


class BridgeHealthStatus(StrEnum):
    """How well the plugin can currently reach the bridge."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class BridgeHealth:
    """An immutable, non-sensitive snapshot of the plugin's local health."""

    status: BridgeHealthStatus
    reason_code: str | None
    queued_event_count: int
    dropped_event_count: int


class HermesBridgeConfigurationError(ValueError):
    """The plugin cannot run with the configuration it was given."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code


class HermesBridgeProtocolError(ValueError):
    """The bridge answered in a way the plugin must not interpret as an allow."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code


@dataclass(frozen=True)
class BridgeCallContext:
    """Correlation names for one host call, exactly as the host supplied them.

    The values are passed through unvalidated; deciding what an unusable
    session id means (and what a missing run/turn/agent becomes) is the
    runtime's job, because that answer comes from remembered session state.
    """

    session_id: Any = None
    run_id: Any = None
    turn_id: Any = None
    agent_id: Any = None


@dataclass(frozen=True)
class ModelCallInputs:
    """Host-supplied model-call inputs, before the wire payload is built."""

    model: Any = None
    usage: Any = None
    response: Any = None
    assistant: Any = None
    assistant_chars: Any = None
    api_request_id: Any = None
    api_call_count: Any = None


def _redact_text(value: str) -> str:
    result = value
    for pattern in _SECRET_PATTERNS:
        if pattern.groups >= 2:
            result = pattern.sub(r"\1\2[REDACTED]", result)
        else:
            result = pattern.sub("[REDACTED]", result)
    return result


def extract_user_message(text: str) -> str | None:
    if not text.startswith(ROUTING_PREAMBLE_PREFIX):
        return text
    marker_index = text.find(USER_INPUT_MARKER)
    if marker_index > 0:
        return text[marker_index + len(USER_INPUT_MARKER) :].strip()
    return None


def _json_bytes(value: Any) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        return value.encode("utf-8", errors="replace")
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    except (TypeError, ValueError):
        return repr(value).encode("utf-8", errors="replace")


def _size_hash(value: Any) -> tuple[int, str | None]:
    if value is None:
        return 0, None
    raw = _json_bytes(value)
    return len(raw), hashlib.sha256(raw).hexdigest()


def _coerce_success(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
    return None


def _result_declares_failure(result: Any) -> bool:
    """Recognize the box registry's structured error contract without retaining it."""
    payload = result
    if isinstance(result, (str, bytes, bytearray)):
        try:
            payload = json.loads(result)
        except (TypeError, ValueError):
            return False
    if not isinstance(payload, dict):
        return False
    return bool(payload.get("error")) or _coerce_success(payload.get("success")) is False


def _tool_result_outcome(
    result: Any, status: Any, success: Any
) -> tuple[str, bool]:
    """Return an event status and success bit from explicit or registry signals."""
    result_failed = _result_declares_failure(result)
    if result_failed:
        return "error", False

    if status is not None:
        normalized_status = str(status).strip().casefold()
        explicit_success = _coerce_success(success)
        if normalized_status in {"error", "failed", "failure", "cancelled", "canceled"}:
            return str(status), False
        if explicit_success is False:
            return ("error" if normalized_status in {"ok", "success", "complete"} else str(status)), False
        if explicit_success is not None:
            return str(status), explicit_success
        return str(status), normalized_status in {"ok", "success", "complete"}

    explicit_success = _coerce_success(success)
    if explicit_success is not None:
        return ("ok" if explicit_success else "error"), explicit_success
    return "ok", True


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_action_identity(tool_name: str, tool_category: str, target: str) -> str:
    """The one action identity: SHA-256 of the fixed canonical JSON, prefixed.

    Only the plugin computes this — the server never re-hashes it.  The
    payload carries exactly (schema, tool_name, tool_category, target); no
    session, raw args, command text, token or native tool-call id ever
    enters it, so the same action seen twice hashes identically.
    """
    payload = {
        "schema": ACTION_IDENTITY_SCHEMA,
        "tool_name": tool_name,
        "tool_category": tool_category,
        "target": target,
    }
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"{ACTION_IDENTITY_PREFIX}{digest}"


def _safe_int(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


def _lookup(mapping: Any, *keys: str) -> Any:
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        value = mapping.get(key)
        if value is not None:
            return value
    return None


def _response_value(response: Any, *keys: str) -> Any:
    if isinstance(response, dict):
        return _lookup(response, *keys)
    for key in keys:
        value = getattr(response, key, None)
        if value is not None:
            return value
    return None


def _usage_data(raw_usage: Any) -> dict[str, int]:
    usage = raw_usage if isinstance(raw_usage, dict) else {}
    prompt_details = usage.get("prompt_tokens_details") or usage.get(
        "input_token_details"
    ) or {}
    completion_details = usage.get("completion_tokens_details") or usage.get(
        "output_token_details"
    ) or {}
    input_tokens = _safe_int(
        _lookup(usage, "input_tokens", "prompt_tokens", "inputTokens", "promptTokens", "input")
    )
    output_tokens = _safe_int(
        _lookup(
            usage,
            "output_tokens",
            "completion_tokens",
            "outputTokens",
            "completionTokens",
            "output",
        )
    )
    cache_read = _safe_int(
        _lookup(
            usage,
            "cache_read_tokens",
            "cacheReadTokens",
            "cache_read_input_tokens",
            "cacheReadInputTokens",
        )
        or _lookup(
            prompt_details,
            "cached_tokens",
            "cache_read_tokens",
            "cache_read_input_tokens",
        )
    )
    cache_write = _safe_int(
        _lookup(
            usage,
            "cache_write_tokens",
            "cacheWriteTokens",
            "cache_creation_input_tokens",
            "cacheCreationInputTokens",
            "cache_creation_tokens",
        )
        or _lookup(
            completion_details,
            "cache_creation_input_tokens",
            "cache_write_tokens",
        )
    )
    total = _safe_int(_lookup(usage, "total_tokens", "totalTokens", "tokens"))
    if total == 0:
        total = input_tokens + output_tokens + cache_read + cache_write
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_tokens": cache_read,
        "cache_write_tokens": cache_write,
        "total_tokens": total,
    }


def _tool_category(tool_name: str) -> str:
    name = tool_name.casefold()
    explicit_category = _EXPLICIT_TOOL_CATEGORIES.get(name)
    if explicit_category is not None:
        return explicit_category
    if name == "mcp_web_fetch":
        return "read"
    if name == "mcp_mini_mini_run_task":
        return "subagent"
    if any(part in name for part in ("read", "search", "list", "glob", "find")):
        return "read"
    if any(part in name for part in ("write", "edit", "patch", "delete", "move")):
        return "write"
    if any(part in name for part in ("terminal", "bash", "shell", "exec", "command")):
        return "execute"
    if any(part in name for part in ("subagent", "delegate")):
        return "subagent"
    return "other"


def _safe_web_target(value: str) -> str:
    """Return a bounded web identity without persisting URL secrets."""
    digest = hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()[
        :WEB_TARGET_DIGEST_LENGTH
    ]
    try:
        parsed = urllib.parse.urlsplit(value)
        host = parsed.hostname
    except ValueError:
        host = None
        parsed = None
    if not host or parsed is None:
        return f"web:request#{digest}"

    path = _redact_text(parsed.path or "/")
    path = re.sub(r"[\x00-\x1f\x7f]+", "", path)
    if not path.startswith("/"):
        path = f"/{path}"
    prefix = f"web:{host.casefold()}{path}"
    max_prefix_length = MAX_TARGET_TEXT - len(digest) - 1
    return f"{prefix[:max_prefix_length]}#{digest}"


def _safe_file_target(value: str) -> str:
    """Keep a file identity without retaining its enclosing workspace path."""
    digest = hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()[
        :WEB_TARGET_DIGEST_LENGTH
    ]
    basename = value.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    basename = basename.split("?", 1)[0].split("#", 1)[0]
    basename = _redact_text(basename)
    basename = re.sub(r"[\x00-\x1f\x7f]+", "", basename).strip() or "resource"
    max_basename_length = MAX_TARGET_TEXT - len("file:#") - len(digest)
    return f"file:{basename[:max_basename_length]}#{digest}"


def _artifact_basename(kind: str, value: str) -> str:
    basename = value.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    basename = _redact_text(basename)
    basename = re.sub(r"[\x00-\x1f\x7f]+", "", basename).strip() or "unnamed"
    stem, separator, suffix = basename.rpartition(".")
    if not separator:
        stem, suffix = basename, ""
    stem = re.sub(r"^\d{4}-\d{2}-\d{2}_", "", stem)
    stem = re.sub(r"_[0-9a-f]{6,}$", "", stem, flags=re.IGNORECASE)
    if suffix and f".{suffix}".casefold() in _ARTIFACT_EXTENSIONS.get(kind, frozenset()):
        suffix = ""
    return f"{stem}.{suffix}" if suffix else stem


def _safe_artifact_target_from_basename(kind: str, basename: str) -> str:
    input_digest = hashlib.sha256(
        f"artifact-v1\x00{kind}\x00{basename}".encode("utf-8")
    ).hexdigest()
    prefix = f"artifact:{kind}:{basename}"
    max_prefix_length = MAX_TARGET_TEXT - len(input_digest[:WEB_TARGET_DIGEST_LENGTH]) - 1
    return f"{prefix[:max_prefix_length]}#{input_digest[:WEB_TARGET_DIGEST_LENGTH]}"


def _safe_artifact_target(kind: str, args: dict[str, Any]) -> str:
    """Identify a generated artifact without retaining its specification."""
    name = args.get("name")
    if not isinstance(name, str) or not name.strip():
        basename = "unnamed"
        input_digest = _size_hash(args)[1] or hashlib.sha256(b"empty").hexdigest()
        prefix = f"artifact:{kind}:{basename}"
        max_prefix_length = MAX_TARGET_TEXT - len(input_digest[:WEB_TARGET_DIGEST_LENGTH]) - 1
        return f"{prefix[:max_prefix_length]}#{input_digest[:WEB_TARGET_DIGEST_LENGTH]}"
    return _safe_artifact_target_from_basename(kind, _artifact_basename(kind, name))


def _safe_command_target(value: str) -> str:
    """Keep a bounded command identity without storing command arguments."""
    digest = hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()[
        :WEB_TARGET_DIGEST_LENGTH
    ]
    match = re.match(
        r"\s*(?:[A-Za-z_][A-Za-z0-9_]*=[^\s]+\s+)*([^\s;&|]+)",
        value,
    )
    command = match.group(1) if match else "command"
    command = command.replace("\\", "/").rsplit("/", 1)[-1]
    command = re.sub(r"[^A-Za-z0-9_.+-]+", "", command) or "command"
    max_command_length = MAX_TARGET_TEXT - len("command:#") - len(digest)
    return f"command:{command[:max_command_length]}#{digest}"


def _artifact_basename_from_target(target: str) -> str | None:
    """Recover the basename embedded in an ``artifact:kind:basename#digest``
    identity, or None for any other target shape.

    The basename may have been truncated when the identity was built, so the
    result is treated as a prefix, never as an exact file name.
    """
    if not isinstance(target, str) or not target.startswith("artifact:"):
        return None
    remainder, separator, _digest = target.rpartition("#")
    if not separator or not remainder:
        return None
    remainder = remainder[len("artifact:"):]
    _kind, kind_separator, basename = remainder.partition(":")
    if not kind_separator or not basename:
        return None
    return basename


def _artifact_targets_touched_by_command(
    command: str, known: dict[str, str]
) -> list[str]:
    """Report which already-known artifact identities the command text names.

    ``known`` maps a basename to the artifact identity this session already
    stored for it. Nothing new is derived from *command*: the returned values
    are identities that are already in the database, and the command text
    itself is never returned, logged or stored.
    """
    if not isinstance(command, str) or not command:
        return []
    casefolded_command = command.casefold()
    hits: list[str] = []
    for basename, target in known.items():
        if len(basename) < MIN_ARTIFACT_NAME_MATCH_LENGTH:
            continue
        if basename.casefold() in casefolded_command:
            hits.append(target)
            if len(hits) >= MAX_TOUCHED_ARTIFACT_TARGETS:
                break
    return sorted(set(hits))


def _safe_argument_keys(args: Any) -> list[str]:
    if not isinstance(args, dict):
        return []
    keys = {
        re.sub(r"[\x00-\x1f\x7f]+", "", key)[:MAX_TOOL_ARGUMENT_KEY_LENGTH]
        for key in args
        if isinstance(key, str)
    }
    return sorted(key for key in keys if key)[:MAX_TOOL_ARGUMENT_KEYS]


def _safe_target_details(tool_name: str, args: Any) -> tuple[str, str]:
    if isinstance(args, dict):
        artifact_kind = _ARTIFACT_KIND_BY_TOOL.get(tool_name.casefold())
        if artifact_kind is not None and (
            isinstance(args.get("name"), str) and args["name"].strip()
        ):
            return _safe_artifact_target(artifact_kind, args), "name"
        if artifact_kind is not None:
            for key in (
                "path",
                "file_path",
                "filepath",
                "filename",
                "target",
                "source_path",
                "sourcePath",
                "input_path",
                "inputPath",
                "output_path",
                "outputPath",
                "destination_path",
                "destinationPath",
            ):
                value = args.get(key)
                if isinstance(value, str) and value.strip():
                    return _safe_artifact_target_from_basename(
                        artifact_kind, _artifact_basename(artifact_kind, value.strip())
                    ), key
        if tool_name.casefold() == "mcp_web_fetch":
            url = args.get("url")
            if isinstance(url, str) and url.strip():
                return _safe_web_target(url.strip()), "url"
        for key in (
            "path",
            "file_path",
            "filepath",
            "filename",
            "target",
            "source_path",
            "sourcePath",
            "input_path",
            "inputPath",
            "output_path",
            "outputPath",
            "destination_path",
            "destinationPath",
        ):
            value = args.get(key)
            if isinstance(value, str) and value.strip():
                return _safe_file_target(value.strip()), key
        if _tool_category(tool_name) == "execute":
            for key in ("command", "cmd", "script", "code"):
                value = args.get(key)
                if isinstance(value, str) and value.strip():
                    return _safe_command_target(value.strip()), key
    return tool_name[:MAX_TARGET_TEXT], "tool_name"


def _safe_target(tool_name: str, args: Any) -> str:
    return _safe_target_details(tool_name, args)[0]


def _required_token(configured: str | None) -> str:
    token = configured if configured is not None else os.getenv(
        "TOKEN_TOOL_HERMES_BRIDGE_TOKEN", ""
    )
    if not isinstance(token, str) or not token.strip():
        raise HermesBridgeConfigurationError(
            HERMES_BRIDGE_TOKEN_REQUIRED, "TOKEN_TOOL_HERMES_BRIDGE_TOKEN is empty"
        )
    return token


def _validated_base_url(configured: str | None) -> str:
    candidate = (configured or os.getenv("TOKEN_TOOL_HERMES_BRIDGE_URL", DEFAULT_URL)).rstrip("/")
    try:
        parsed = urllib.parse.urlsplit(candidate)
        host = parsed.hostname
    except ValueError as exc:
        raise HermesBridgeConfigurationError(
            HERMES_BRIDGE_URL_INVALID, candidate
        ) from exc
    if parsed.scheme not in {"http", "https"} or not host:
        raise HermesBridgeConfigurationError(HERMES_BRIDGE_URL_INVALID, candidate)
    return candidate


def _validated_timeout(configured: float | None) -> float:
    raw: Any = configured
    if raw is None:
        raw = os.getenv(
            "TOKEN_TOOL_HERMES_BRIDGE_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS)
        )
    try:
        seconds = float(raw)
    except (TypeError, ValueError) as exc:
        raise HermesBridgeConfigurationError(
            HERMES_BRIDGE_TIMEOUT_INVALID, repr(raw)
        ) from exc
    if not seconds > 0:
        raise HermesBridgeConfigurationError(HERMES_BRIDGE_TIMEOUT_INVALID, repr(raw))
    return max(MIN_TIMEOUT_SECONDS, min(seconds, MAX_TIMEOUT_SECONDS))


def _validated_queue_size(configured: int) -> int:
    try:
        capacity = int(configured)
    except (TypeError, ValueError) as exc:
        raise HermesBridgeConfigurationError(
            HERMES_BRIDGE_QUEUE_SIZE_INVALID, repr(configured)
        ) from exc
    if capacity < 1:
        raise HermesBridgeConfigurationError(
            HERMES_BRIDGE_QUEUE_SIZE_INVALID, repr(configured)
        )
    return capacity


def _server_error_code(exc: urllib.error.HTTPError) -> str | None:
    """Read the bridge's own ``code`` from a rejected response, if it sent one."""
    try:
        raw = exc.read(MAX_HTTP_RESPONSE_BYTES)
    except (AttributeError, OSError, ValueError):
        return None
    if not raw:
        return None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    code = payload.get("code")
    return code if isinstance(code, str) and code.strip() else None


def _http_error_code(exc: urllib.error.HTTPError) -> str:
    if exc.code in (401, 403):
        return HERMES_BRIDGE_AUTH_REJECTED
    return _server_error_code(exc) or HERMES_BRIDGE_RESPONSE_INVALID


def _bridge_response(response: Any, *, operation: str) -> dict[str, Any]:
    """Return the response object, refusing anything the plugin must not read."""
    if not isinstance(response, dict):
        raise HermesBridgeProtocolError(
            HERMES_BRIDGE_RESPONSE_INVALID, f"{operation} response is not an object"
        )
    schema_version = response.get("schema_version")
    if schema_version is not None and schema_version != BRIDGE_SCHEMA:
        raise HermesBridgeProtocolError(
            HERMES_BRIDGE_RESPONSE_INVALID,
            f"{operation} schema_version is {schema_version!r}",
        )
    return response


class BridgeClient:
    """Bounded queue client: owns plugin state and the bridge wire.

    Host callbacks do not call this class directly — ``hooks.HermesHookAdapter``
    translates a host callback into one of the ``record_*`` operations below,
    which own the event payloads, the wire order and the transport.
    """

    def __init__(
        self,
        *,
        token: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float | None = None,
        queue_size: int = DEFAULT_QUEUE_SIZE,
        transport: Callable[[str, str, dict[str, Any] | None, float], Any] | None = None,
        start_worker: bool = True,
    ) -> None:
        # Every configuration error is raised here, before the worker exists —
        # a rejected configuration must not leave a live background thread.
        self.token = _required_token(token)
        self.base_url = _validated_base_url(base_url)
        self.timeout_seconds = _validated_timeout(timeout_seconds)
        capacity = _validated_queue_size(queue_size)
        self._transport = transport
        self._events: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=capacity)
        self._seen: set[str] = set()
        self._seen_order: deque[str] = deque()
        self._state: dict[str, tuple[str, str, str]] = {}
        self._run_session_ids: dict[str, str] = {}
        self._turn_counters: dict[str, int] = {}
        # session_id -> {basename: artifact identity}，只装本会话真出现过的交付物。
        self._session_artifacts: dict[str, dict[str, str]] = {}
        self._pending_tool_call_ids: dict[
            tuple[str, str, str, str, str, str], deque[str]
        ] = {}
        self._tool_call_counter = 0
        self._model_turns: set[str] = set()
        self._lock = threading.RLock()
        self._flush_lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._dropped_count = 0
        self._health_status = BridgeHealthStatus.HEALTHY
        self._health_reason: str | None = None
        # 每个客户端实例一个不透明 id，随每个 events POST 上报，供后端区分实例。
        self._client_instance_id = uuid.uuid4().hex
        self._worker: threading.Thread | None = None
        if start_worker:
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="marklong-bridge-events",
                daemon=True,
            )
            self._worker.start()

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    def health(self) -> BridgeHealth:
        """Return a fresh snapshot; it stays readable after ``close()``."""
        with self._lock:
            return BridgeHealth(
                status=self._health_status,
                reason_code=self._health_reason,
                queued_event_count=self._events.qsize(),
                dropped_event_count=self._dropped_count,
            )

    def _set_health(self, status: BridgeHealthStatus, reason_code: str | None) -> None:
        with self._lock:
            self._health_status = status
            self._health_reason = reason_code

    def _isolate_transient(self, reason_code: str, exc: BaseException) -> object:
        """Record a temporary failure, then hand back the host-allow signal.

        The order is fixed: the health snapshot goes red first, then a warning
        that carries no payload and no token is logged, and only then does the
        caller continue.  This is the one place where a failure may let the
        agent keep going, and it is never used for a configuration, auth or
        response-contract failure.
        """
        self._set_health(BridgeHealthStatus.DEGRADED, reason_code)
        LOGGER.warning(
            "hermes_bridge_transport_degraded reason_code=%s failure_type=%s",
            reason_code,
            type(exc).__name__,
        )
        return _ISOLATED

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._worker is not None:
            self._worker.join(timeout=0.2)

    def _worker_loop(self) -> None:
        while not self._stop.wait(0.2):
            self._wake.wait(0.2)
            self._wake.clear()
            try:
                self.flush()
            except HermesBridgeProtocolError as exc:
                # The worker has no host to raise to, and stopping would strand
                # every later event, so the rejection stays visible in health.
                self._set_health(BridgeHealthStatus.DEGRADED, exc.code)
                LOGGER.warning("hermes_bridge_worker_rejected reason_code=%s", exc.code)

    def _raw_request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> Any:
        if self._transport is not None:
            return self._transport(method, path, payload, self.timeout_seconds)
        url = f"{self.base_url}{path}"
        body = None
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.token}",
        }
        if payload is not None:
            body = _json_bytes(payload)
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            url,
            data=body,
            headers=headers,
            method=method,
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            raw = response.read(MAX_HTTP_RESPONSE_BYTES)
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))

    def _bridge_request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        transient_reason: str,
    ) -> Any:
        """Make one bridge call, sorting failures into exactly two outcomes.

        A temporary failure (timeout, connection error, 5xx) returns
        ``_ISOLATED`` after the health snapshot went red, and the caller must
        turn that into "let the agent continue".  Everything else — rejected
        auth, another 4xx, an unreadable body — raises, because the plugin must
        never read a failure as permission.
        """
        try:
            return self._raw_request_json(method, path, payload)
        except urllib.error.HTTPError as exc:
            if exc.code >= 500:
                return self._isolate_transient(transient_reason, exc)
            raise HermesBridgeProtocolError(
                _http_error_code(exc), f"{method} {path} rejected with {exc.code}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return self._isolate_transient(transient_reason, exc)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HermesBridgeProtocolError(
                HERMES_BRIDGE_RESPONSE_INVALID, f"{method} {path} was not readable JSON"
            ) from exc

    def _remember(self, event_id: str) -> bool:
        with self._lock:
            if event_id in self._seen:
                return False
            self._seen.add(event_id)
            self._seen_order.append(event_id)
            while len(self._seen_order) > 4096:
                self._seen.discard(self._seen_order.popleft())
            return True

    def _forget(self, event_id: str) -> None:
        with self._lock:
            self._seen.discard(event_id)

    def _enqueue(self, event: dict[str, Any]) -> None:
        event_id = event["event_id"]
        if not self._remember(event_id):
            return
        try:
            self._events.put_nowait(event)
        except queue.Full:
            self._forget(event_id)
            self._dropped_count += 1
            self._set_health(BridgeHealthStatus.DEGRADED, HERMES_EVENT_QUEUE_FULL)
            return
        self._wake.set()

    @staticmethod
    def _event_id(
        event_type: str,
        session_id: str,
        run_id: str,
        turn_id: str,
        correlation: str,
    ) -> str:
        raw = "|".join((event_type, session_id, run_id, turn_id, correlation))
        return f"hermes-{hashlib.sha256(raw.encode()).hexdigest()[:32]}"

    def _touched_artifact_targets(
        self,
        session_id: str,
        tool_name: str,
        target: str,
        args: dict[str, Any],
    ) -> list[str]:
        """Remember the artifact identities this session produced, and for
        shell/code tools report which of them the command text names.

        The command string is read here and dropped; only identities already
        recorded for this session can come back out.
        """
        with self._lock:
            known = self._session_artifacts.setdefault(session_id, {})
            basename = _artifact_basename_from_target(target)
            if basename and len(known) < MAX_TRACKED_ARTIFACTS_PER_SESSION:
                known.setdefault(basename, target)
            if _tool_category(tool_name) != "execute":
                return []
            snapshot = dict(known)
        command = ""
        for key in ("command", "cmd", "script", "code"):
            value = args.get(key)
            if isinstance(value, str) and value.strip():
                command = value
                break
        return _artifact_targets_touched_by_command(command, snapshot)

    def _ids(
        self,
        context: BridgeCallContext,
        *,
        new_turn: bool = False,
    ) -> tuple[str, str, str, str] | None:
        session_id = context.session_id
        if not isinstance(session_id, str) or not session_id.strip():
            return None
        session_id = session_id.strip()
        with self._lock:
            raw_previous = self._state.get(session_id)
            run_id = str(
                context.run_id
                or (
                    raw_previous[0]
                    if raw_previous
                    else session_id
                )
            )
            # 会话首次出现就登记 run_id -> session_id，不管这个 run_id 是盒子显式
            # 给的、还是从 session_id 回退推出来的。盒子中途换 session_id 但仍带着
            # 原 run_id 时，setdefault 会返回**首次**登记的那个 session_id，
            # 后半段事件因此回绑原会话，一次任务不再裂成多个。
            session_id = self._run_session_ids.setdefault(run_id, session_id)
            previous = self._state.get(session_id)
            explicit_turn_id = context.turn_id
            turn_id = explicit_turn_id or (previous[1] if previous else None)
            if new_turn and not explicit_turn_id:
                if previous is None or previous[0] != run_id:
                    turn_number = 1
                else:
                    turn_number = self._turn_counters.get(session_id, 0) + 1
                self._turn_counters[session_id] = turn_number
                turn_id = f"{run_id}:run:turn{turn_number}"
            elif isinstance(turn_id, str):
                match = re.search(r":turn(\d+)$", turn_id)
                if match:
                    self._turn_counters[session_id] = max(
                        self._turn_counters.get(session_id, 0),
                        int(match.group(1)),
                    )
            if not isinstance(turn_id, str) or not turn_id:
                turn_id = f"{run_id}:run:turn1"
            agent_id = str(context.agent_id or (previous[2] if previous else "main"))
            self._state[session_id] = (run_id, turn_id, agent_id)
        return session_id, run_id, turn_id, agent_id

    def _make_event(
        self,
        event_type: str,
        ids: tuple[str, str, str, str],
        *,
        correlation: str,
        data: dict[str, Any],
        status: str = "complete",
    ) -> dict[str, Any]:
        session_id, run_id, turn_id, agent_id = ids
        now = _now_iso()
        return {
            "schema_version": EVENT_SCHEMA,
            "event_id": self._event_id(
                event_type, session_id, run_id, turn_id, correlation
            ),
            "event_type": event_type,
            "session_id": session_id,
            "run_id": run_id,
            "turn_id": turn_id,
            "agent_id": agent_id,
            "started_at": now,
            "ended_at": now,
            "status": status,
            "source": "hermes",
            "data": data,
        }

    @staticmethod
    def _tool_call_key(
        ids: tuple[str, str, str, str],
        tool_name: str,
        input_hash: str | None,
    ) -> tuple[str, str, str, str, str, str]:
        return (*ids, tool_name, input_hash or "")

    def _new_bridge_tool_call_id(
        self,
        ids: tuple[str, str, str, str],
        tool_name: str,
        input_hash: str | None,
    ) -> str:
        with self._lock:
            self._tool_call_counter += 1
            counter = self._tool_call_counter
        raw = "|".join((*ids, tool_name, input_hash or "", str(counter)))
        return f"hermes-tool-{hashlib.sha256(raw.encode()).hexdigest()[:32]}"

    def _start_tool_call(
        self,
        ids: tuple[str, str, str, str],
        tool_name: str,
        input_hash: str | None,
        native_tool_call_id: str,
    ) -> str:
        tool_call_id = native_tool_call_id or self._new_bridge_tool_call_id(
            ids, tool_name, input_hash
        )
        key = self._tool_call_key(ids, tool_name, input_hash)
        with self._lock:
            self._pending_tool_call_ids.setdefault(key, deque()).append(tool_call_id)
        return tool_call_id

    def _finish_tool_call(
        self,
        ids: tuple[str, str, str, str],
        tool_name: str,
        input_hash: str | None,
        native_tool_call_id: str,
    ) -> str:
        key = self._tool_call_key(ids, tool_name, input_hash)
        with self._lock:
            pending = self._pending_tool_call_ids.get(key)
            if pending:
                tool_call_id = pending.popleft()
                if not pending:
                    del self._pending_tool_call_ids[key]
                return tool_call_id
        return native_tool_call_id or self._new_bridge_tool_call_id(
            ids, tool_name, input_hash
        )

    def flush(self) -> bool:
        """Deliver one bounded batch.

        A batch that cannot be delivered is dropped and counted; it is never
        retried and never reported as delivered.  A temporary failure returns
        False with health already red, a rejection raises.  Every POST carries
        the current strict health snapshot — drops stay visible until the
        process restarts; a successful POST never clears them.
        """
        with self._flush_lock:
            batch: list[dict[str, Any]] = []
            while len(batch) < MAX_BATCH_SIZE:
                try:
                    batch.append(self._events.get_nowait())
                except queue.Empty:
                    break
            if not batch:
                return True
            health = self.health()
            payload: dict[str, Any] = {
                "schema_version": BRIDGE_SCHEMA,
                "events": batch,
                "client_health": {
                    "client_instance_id": self._client_instance_id,
                    "status": health.status.value,
                    "reason_code": health.reason_code,
                    "queued_event_count": health.queued_event_count,
                    "dropped_event_count": health.dropped_event_count,
                },
            }
            try:
                delivered = self._bridge_request(
                    "POST",
                    "/api/hermes-bridge/events",
                    payload,
                    transient_reason=HERMES_EVENT_DELIVERY_FAILED,
                )
            except HermesBridgeProtocolError:
                self._dropped_count += len(batch)
                raise
            if delivered is _ISOLATED:
                self._dropped_count += len(batch)
                return False
            return True

    def _validated_status_body(self, response: Any) -> dict[str, Any]:
        """Refuse a /status body whose health fields contradict each other."""
        body = _bridge_response(response, operation="status")
        ready = body.get("ready")
        if not isinstance(ready, bool):
            raise HermesBridgeProtocolError(
                HERMES_BRIDGE_RESPONSE_INVALID, "status ready is not a boolean"
            )
        health_status = body.get("adapter_health_status")
        if health_status is not None:
            if health_status not in _STATUS_HEALTH:
                raise HermesBridgeProtocolError(
                    HERMES_BRIDGE_RESPONSE_INVALID,
                    f"status adapter_health_status is {health_status!r}",
                )
            reason = body.get("adapter_health_reason_code")
            if health_status == "healthy" and reason is not None:
                raise HermesBridgeProtocolError(
                    HERMES_BRIDGE_RESPONSE_INVALID,
                    "a healthy server report must not carry a reason code",
                )
            if health_status in {"degraded", "unavailable"} and (
                not isinstance(reason, str) or not reason.strip()
            ):
                raise HermesBridgeProtocolError(
                    HERMES_BRIDGE_RESPONSE_INVALID,
                    f"{health_status} requires a non-blank reason code",
                )
        dropped = body.get("client_dropped_event_count")
        if dropped is not None and (
            isinstance(dropped, bool) or not isinstance(dropped, int) or dropped < 0
        ):
            raise HermesBridgeProtocolError(
                HERMES_BRIDGE_RESPONSE_INVALID,
                f"status client_dropped_event_count is {dropped!r}",
            )
        return body

    def probe(self) -> bool:
        response = self._bridge_request(
            "GET",
            "/api/hermes-bridge/status",
            transient_reason=HERMES_BACKEND_UNAVAILABLE,
        )
        if response is _ISOLATED:
            return False
        return bool(self._validated_status_body(response).get("ready"))

    def _get_context(self, session_id: str) -> dict[str, Any] | None:
        path = "/api/hermes-bridge/sessions/" + urllib.parse.quote(
            session_id, safe=""
        ) + "/context"
        response = self._bridge_request(
            "GET", path, transient_reason=HERMES_BACKEND_UNAVAILABLE
        )
        if response is _ISOLATED:
            return None
        return _bridge_response(response, operation="context")

    def _get_tool_gate(
        self, session_id: str, tool_name: str, action_identity: str
    ) -> dict[str, Any] | None:
        """Ask the gate with the canonical action identity — never the target."""
        path = (
            "/api/hermes-bridge/sessions/"
            + urllib.parse.quote(session_id, safe="")
            + "/tool-gate?tool="
            + urllib.parse.quote(tool_name, safe="")
            + "&action_identity="
            + urllib.parse.quote(action_identity, safe="")
        )
        response = self._bridge_request(
            "GET", path, transient_reason=HERMES_BACKEND_UNAVAILABLE
        )
        if response is _ISOLATED:
            return None
        return _bridge_response(response, operation="tool-gate")

    def record_run_end(
        self,
        *,
        context: BridgeCallContext,
        completed: bool,
        interrupted: bool,
    ) -> None:
        ids = self._ids(context)
        if ids is None:
            return
        outcome = "interrupted" if interrupted else "completed" if completed else "failed"
        with self._lock:
            for key in [key for key in self._pending_tool_call_ids if key[0] == ids[0]]:
                del self._pending_tool_call_ids[key]
        self._enqueue(
            self._make_event(
                "agent_run",
                ids,
                correlation="agent-run-end",
                data={"run_id": ids[1], "outcome": outcome},
                status="complete" if outcome == "completed" else "error",
            )
        )

    def record_user_prompt(
        self,
        *,
        context: BridgeCallContext,
        user_message: str,
    ) -> str | None:
        """Record the next turn's prompt, flush it, then ask for L3 context.

        Returns the context prompt to hand the host, or None when there is
        none — the flush must happen before the context request so the
        backend has already seen this turn's events.
        """
        ids = self._ids(context, new_turn=True)
        if ids is None:
            return None
        extracted_prompt = extract_user_message(user_message)
        prompt_size, prompt_hash = _size_hash(extracted_prompt or "")
        data: dict[str, Any] = {
            "prompt_text_hash": prompt_hash,
            "prompt_size_bytes": prompt_size,
        }
        if extracted_prompt is not None:
            safe_prompt = _redact_text(extracted_prompt).strip()
            if safe_prompt:
                data["prompt_text"] = safe_prompt[:MAX_PROMPT_TEXT]
        self._enqueue(
            self._make_event(
                "user_prompt",
                ids,
                correlation=prompt_hash or "empty",
                data=data,
            )
        )
        self.flush()
        return self._usable_context_prompt(ids[0])

    def _usable_context_prompt(self, session_id: str) -> str | None:
        context = self._get_context(session_id)
        if context is None:
            return None
        status = context.get("status")
        if status not in _CONTEXT_STATUSES:
            raise HermesBridgeProtocolError(
                HERMES_BRIDGE_RESPONSE_INVALID, f"context status is {status!r}"
            )
        if status != "prompt":
            return None
        prompt_text = context.get("prompt_text")
        if isinstance(prompt_text, str) and prompt_text.strip():
            return prompt_text
        return None

    def record_tool_call(
        self,
        *,
        context: BridgeCallContext,
        tool_name: str,
        args: dict[str, Any],
        native_tool_call_id: str,
    ) -> str | None:
        """Record a tool call and ask the gate about it.

        Returns the block message to hand the host, or None to let the call
        through.
        """
        ids = self._ids(context)
        if ids is None:
            return None
        input_size, input_hash = _size_hash(args)
        target, target_source_key = _safe_target_details(tool_name, args)
        tool_category = _tool_category(tool_name)
        touched = self._touched_artifact_targets(ids[0], tool_name, target, args)
        # 同一次 (tool, category, target) 在事件与 gate 查询里必须是同一个
        # 身份：这里算一次，两处共用，服务器绝不重算。
        action_identity = canonical_action_identity(
            tool_name, tool_category, target
        )
        tool_call_id = self._start_tool_call(
            ids, tool_name, input_hash, native_tool_call_id
        )
        self._enqueue(
            self._make_event(
                "tool_call",
                ids,
                correlation=tool_call_id,
                data={
                    "tool_call_id": tool_call_id,
                    "native_tool_call_id": native_tool_call_id or None,
                    "tool_name": tool_name,
                    "tool_category": tool_category,
                    "target": target,
                    "target_source_key": target_source_key,
                    "tool_argument_keys": _safe_argument_keys(args),
                    "tool_input_size_bytes": input_size,
                    "tool_input_hash": input_hash,
                    "touched_artifact_targets": touched or None,
                    "action_identity": action_identity,
                    "action_display": target,
                },
                status="running",
            )
        )
        gate = self._get_tool_gate(ids[0], tool_name, action_identity)
        if gate is None:
            return None
        decision = gate.get("decision")
        if decision not in _GATE_DECISIONS:
            raise HermesBridgeProtocolError(
                HERMES_BRIDGE_RESPONSE_INVALID, f"tool-gate decision is {decision!r}"
            )
        if decision == "allow":
            return None
        message = gate.get("message")
        if isinstance(message, str) and message.strip():
            return message
        return DEFAULT_BLOCK_MESSAGE

    def record_tool_result(
        self,
        *,
        context: BridgeCallContext,
        tool_name: str,
        args: dict[str, Any],
        native_tool_call_id: str,
        result: Any,
        status: Any,
        success: Any,
    ) -> None:
        ids = self._ids(context)
        if ids is None:
            return
        result_size, result_hash = _size_hash(result)
        _, input_hash = _size_hash(args)
        tool_call_id = self._finish_tool_call(
            ids, tool_name, input_hash, native_tool_call_id
        )
        event_status, event_success = _tool_result_outcome(result, status, success)
        self._enqueue(
            self._make_event(
                "tool_result",
                ids,
                correlation=tool_call_id,
                data={
                    "tool_call_id": tool_call_id,
                    "native_tool_call_id": native_tool_call_id or None,
                    "tool_name": tool_name,
                    "success": event_success,
                    "result_size_bytes": result_size,
                    "result_hash": result_hash,
                    "tool_input_size_bytes": _size_hash(args)[0],
                    "tool_input_hash": _size_hash(args)[1],
                },
                status=event_status,
            )
        )

    def record_model_call(
        self,
        *,
        context: BridgeCallContext,
        inputs: ModelCallInputs,
    ) -> None:
        ids = self._ids(context)
        if ids is None:
            return
        self._record_model_call(ids, inputs)

    def _record_model_call(
        self,
        ids: tuple[str, str, str, str],
        inputs: ModelCallInputs,
    ) -> None:
        raw_usage = inputs.usage
        if raw_usage is None:
            raw_usage = _response_value(inputs.response, "usage")
        usage = _usage_data(raw_usage)
        response_size, response_hash = _size_hash(inputs.assistant)
        if inputs.assistant is None:
            response_size = _safe_int(inputs.assistant_chars)
        data = {
            "model": str(inputs.model or "unknown"),
            **usage,
            "response_size_bytes": response_size,
            "response_hash": response_hash,
        }
        api_request_id = str(inputs.api_request_id or "")
        correlation = api_request_id or hashlib.sha256(
            _json_bytes((ids[2], inputs.api_call_count, data))
        ).hexdigest()[:24]
        self._model_turns.add(ids[2])
        self._enqueue(
            self._make_event(
                "model_call",
                ids,
                correlation=correlation,
                data=data,
            )
        )

    def record_turn_end(
        self,
        *,
        context: BridgeCallContext,
        inputs: ModelCallInputs,
        finish_reason: Any,
    ) -> None:
        ids = self._ids(context)
        if ids is None:
            return
        if ids[2] not in self._model_turns:
            self._record_model_call(ids, inputs)
        response_size, response_hash = _size_hash(inputs.assistant)
        self._enqueue(
            self._make_event(
                "turn_end",
                ids,
                correlation="turn-end",
                data={
                    "assistant_size_bytes": response_size,
                    "assistant_hash": response_hash,
                    "finish_reason": finish_reason,
                },
            )
        )


__all__ = [
    "BridgeCallContext",
    "BridgeClient",
    "BridgeHealth",
    "BridgeHealthStatus",
    "HermesBridgeConfigurationError",
    "HermesBridgeProtocolError",
    "ModelCallInputs",
]
