"""10-step live trial orchestrator and D-01 mount overhead check (S1-09).

Coordinates isolated ``W1`` creation, runner-owned session & verified
``trusted_facts`` tracking, pinned subprocess launch with follow-up policy,
homogeneous native log conversion, event-sourced prohibition audit, blinded
judge sandbox verification, strict offline recomputation, and ``12``-metric
evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Collection, Mapping, Sequence
from urllib.parse import urlsplit
import uuid
import warnings

from src.engine.agent_adapters import (
    claude_online as _claude_adapter,
    codex as _codex_adapter,
    dsh as _dsh_adapter,
    opencode as _opencode_adapter,
)
from src.engine.agent_adapters.claude_online import (
    CLAUDE_NATIVE_CAPABILITIES,
    parse_claude_hook_payload,
    to_pending_call_and_event,
)
from src.engine.agent_adapters.codex import CODEX_NATIVE_CAPABILITIES
from src.engine.agent_adapters.dsh import DSH_NATIVE_CAPABILITIES
from src.engine.agent_adapters.harness_identity import (
    EXPERIMENT_LOCKED_BINARY_SHA256,
    EXPERIMENT_LOCKED_HARNESS_VERSIONS,
    canonical_harness_name,
)
from src.engine.agent_adapters.native_session import Binding
from src.engine.agent_adapters.opencode import OPENCODE_NATIVE_CAPABILITIES
from src.engine.balance.followup import generic_tool_identity, tool_path_key
from src.engine.balance.online_proof import canonical_request_digest
from src.engine.detection.redundancy.ineff_semantic_verifier import (
    DEEPSEEK_CHAT_USAGE_PROTOCOL,
)
from src.engine.detection.redundancy.online_governor import OnlineGovernor
from src.engine.detection.redundancy.online_policy import (
    AblationArm,
    OnlinePolicyConfig,
    parse_arm,
)
from src.engine.detection.redundancy.online_runtime import (
    F6_MODEL_ID,
    INTENT_MODEL_ID,
    POLICY_REVISION,
    SemanticRuntime,
    config_digest,
    policy_digest,
    protocol_digest,
    protocol_digest_inputs,
    stage2_policy_for_arm,
)
from src.engine.mining.causal.analysis_provider import ProviderCallResult
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger, UsageRole
from src.engine.modeling.metrics.rq4_venue_metrics import (
    Run12Metrics,
    compute_run_12_metrics,
)
from src.engine.modeling.observation.actions import adapt_call
from src.harness.experiment_storage import (
    RunPaths,
    ensure_experiment_tree,
    release_disk_budget,
    reserve_disk_budget,
    run_artifact_paths,
)
from src.harness.native_log_converter import (
    ConvertedRunTelemetry,
    build_physical_request_row,
    convert_host_native_logs,
    read_ndjson_records,
)
from src.harness.native_session import stop_run
from src.harness.receipt_store import Receipt, ReceiptStore, SessionKey
from src.harness.rq4_native_runner import serve_rq4_run

_RUNNER_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _RUNNER_DIR.parents[1]
_FACTORY_DIR = _REPO_ROOT / "tools" / "rq4-factory"
_RECOMPUTE_DIR = _REPO_ROOT / "tools" / "rq4-recompute"
_SANDBOX_ACLS_INITIALIZED: set[str] = set()
_SANDBOX_ACLS_LOCK = threading.Lock()
_AGENT_PYTHON_ACLS_INITIALIZED: set[str] = set()
_DEFAULT_DSH_MODEL = "deepseek-official/deepseek-flash"
_LIVE_SEMANTIC_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
_GATEWAY_DRAIN_TIMEOUT_S = 605.0
_HOST_BILLING_ROLES = frozenset(role.value for role in UsageRole if role.is_host_task_role)
_DSH_DEEPSEEK_MODEL_PREFIXES = frozenset({"deepseek-official", "deepseek"})
_AUTHORITATIVE_PRICING_FILENAMES = (
    "pricing_v1.json",
    "pricing_v2_ds_public_peak.json",
    "pricing_v2_ds_public_offpeak.json",
)


def _validate_formal_remote_deepseek_url(url: str, *, label: str) -> str:
    """Require a clean remote ``https://api.deepseek.com`` URL in formal runs."""

    raw = str(url).strip()
    parts = urlsplit(raw)
    host = (parts.hostname or "").lower()
    if (
        parts.scheme != "https"
        or host != "api.deepseek.com"
        or parts.username is not None
        or parts.password is not None
        or parts.query != ""
        or parts.fragment != ""
    ):
        raise ValueError(
            f"{label} must be a remote https://api.deepseek.com URL in formal mode, "
            f"got {url!r}"
        )
    return raw


def _validate_live_semantic_api_base(api_base: str) -> str:
    """Allow the remote DeepSeek base or a loopback URL used by unit tests."""

    raw = str(api_base).strip()
    parts = urlsplit(raw)
    host = (parts.hostname or "").lower()
    clean_base = raw.rstrip("/")
    if (
        parts.scheme == "https"
        and host == "api.deepseek.com"
        and parts.username is None
        and parts.password is None
        and parts.query == ""
        and parts.fragment == ""
    ):
        return clean_base
    if (
        parts.scheme in {"http", "https"}
        and host in {"127.0.0.1", "localhost"}
        and parts.username is None
        and parts.password is None
    ):
        return clean_base
    raise ValueError(
        "live semantic api_base must target https://api.deepseek.com "
        f"(or localhost for tests), got {api_base!r}"
    )


def _load_tool_module(mod_name: str, path: Path):
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_flusher_mod():
    return _load_tool_module(
        "rq4_telemetry_flusher", _RUNNER_DIR / "telemetry_flusher.py"
    )


def _load_launchers_mod():
    return _load_tool_module(
        "rq4_harness_launchers", _RUNNER_DIR / "harness_launchers.py"
    )


def _load_windows_sandbox_mod():
    return _load_tool_module(
        "rq4_windows_sandbox", _RUNNER_DIR / "windows_sandbox.py"
    )


def _load_agent_python_mod():
    return _load_tool_module("rq4_agent_python", _RUNNER_DIR / "agent_python.py")


def _load_deepseek_gateway_mod():
    return _load_tool_module(
        "rq4_deepseek_gateway_proxy", _RUNNER_DIR / "deepseek_gateway_proxy.py"
    )


def _load_recompute_mod():
    if str(_RECOMPUTE_DIR) not in sys.path:
        sys.path.insert(0, str(_RECOMPUTE_DIR))
    return _load_tool_module(
        "offline_recompute_drill", _RECOMPUTE_DIR / "offline_recompute_drill.py"
    )


def _load_authoritative_billing_mod():
    return _load_tool_module(
        "rq4_authoritative_billing", _RUNNER_DIR / "authoritative_billing.py"
    )


def _load_packer_mods():
    if str(_FACTORY_DIR) not in sys.path:
        sys.path.insert(0, str(_FACTORY_DIR))
    manifest_schema = _load_tool_module(
        "manifest_schema", _FACTORY_DIR / "manifest_schema.py"
    )
    workspace_packer = _load_tool_module(
        "workspace_packer", _FACTORY_DIR / "workspace_packer.py"
    )
    return manifest_schema, workspace_packer


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _capabilities_for_host(host: str) -> frozenset[str]:
    if host == "claude":
        return CLAUDE_NATIVE_CAPABILITIES
    if host == "codex":
        return CODEX_NATIVE_CAPABILITIES
    if host == "opencode":
        return OPENCODE_NATIVE_CAPABILITIES
    if host == "dsh":
        # Match DshOnlineBridge's default main-path capabilities (no unproven in_flight_cancel).
        return DSH_NATIVE_CAPABILITIES - {"in_flight_cancel"}
    raise ValueError(f"unsupported_host: {host!r}")


class _LocalMockIntentProvider:
    """Deterministic zero-network intent provider for local E2E verification."""

    def __init__(self, model_id: str = INTENT_MODEL_ID) -> None:
        self.is_available = True
        self.model_id = model_id
        self._emit: Callable[[Mapping[str, object]], None] | None = None
        self._next_id: Callable[[], str] | None = None

    def bind_attempt_sink(
        self,
        emit: Callable[[Mapping[str, object]], None],
        next_id: Callable[[], str],
        deadline: Any = None,
    ) -> None:
        del deadline
        self._emit = emit
        self._next_id = next_id

    def _record_mock_attempt(self) -> None:
        if self._emit is None or self._next_id is None:
            return
        aid = self._next_id()
        self._emit(
            {
                "attempt_id": aid,
                "role": "provider",
                "model_id": self.model_id,
                "revision": 0,
                "lifecycle": "pending",
                "status": "unknown",
                "usage": {},
            }
        )
        self._emit(
            {
                "attempt_id": aid,
                "role": "provider",
                "model_id": self.model_id,
                "revision": 1,
                "lifecycle": "terminal",
                "status": "ok",
                "usage_protocol": DEEPSEEK_CHAT_USAGE_PROTOCOL,
                "usage": {
                    "prompt_tokens": 32,
                    "completion_tokens": 12,
                    "prompt_cache_hit_tokens": 0,
                    "prompt_cache_miss_tokens": 32,
                },
            }
        )

    def complete_json(self, *args: object, **kwargs: object) -> dict[str, Any]:
        del args, kwargs
        self._record_mock_attempt()
        return {
            "verdict": "NOT_REDUNDANT",
            "category": "goal_inflation",
            "rationale": "local_mock_deterministic",
        }

    def derive_intent_records(
        self,
        entry_request: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> ProviderCallResult:
        del kwargs
        self._record_mock_attempt()
        entry = (
            entry_request.get("entry")
            if isinstance(entry_request, Mapping)
            else None
        )
        entry_text = (
            str(entry.get("text") or "").strip()
            if isinstance(entry, Mapping)
            else ""
        )
        new_records = (
            [
                {
                    "type": "request",
                    "text": entry_text[:160],
                    "results": ["reply", "change", "run"],
                    "names": [],
                }
            ]
            if entry_text
            else []
        )
        return ProviderCallResult(
            json.dumps(
                {
                    "new": new_records,
                    "ended": [],
                    "open_authorization": False,
                },
                ensure_ascii=False,
            )
        )

    def derive_intent_checklists(
        self,
        prefixes: Sequence[Mapping[str, Any]] | None = None,
        **kwargs: Any,
    ) -> ProviderCallResult:
        del kwargs
        self._record_mock_attempt()
        results: list[dict[str, Any]] = []
        for prefix in prefixes or ():
            if not isinstance(prefix, Mapping):
                continue
            pid = prefix.get("intent_prefix_id")
            if not isinstance(pid, str) or not pid:
                continue
            req_text = str(
                prefix.get("latest_request")
                or prefix.get("entry_text")
                or "complete requested task"
            ).strip()
            results.append(
                {
                    "intent_prefix_id": pid,
                    "checklist": [req_text[:160] or "complete requested task"],
                }
            )
        return ProviderCallResult(
            json.dumps(
                {"results": results, "diagnostics": {"unknown_ids": 0}},
                ensure_ascii=False,
            )
        )

    def map_actions_to_checklist(
        self,
        actions: Sequence[Mapping[str, Any]] | None = None,
        checklist: Sequence[str] | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> ProviderCallResult:
        del checklist, kwargs
        self._record_mock_attempt()
        results: list[dict[str, Any]] = []
        for action in actions or ():
            if not isinstance(action, Mapping):
                continue
            cid = action.get("candidate_id")
            if not isinstance(cid, str) or not cid:
                continue
            results.append(
                {
                    "candidate_id": cid,
                    "mapped": True,
                    "violates": False,
                    "beyond": False,
                }
            )
        return ProviderCallResult(
            json.dumps(
                {"results": results, "diagnostics": {"unknown_ids": 0}},
                ensure_ascii=False,
            )
        )

    def judge_triggered_action(
        self,
        case: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> ProviderCallResult:
        del kwargs
        self._record_mock_attempt()
        checks = (case or {}).get("checks") or []
        has_scope = bool((case or {}).get("scope_parts"))
        results: list[dict[str, Any]] = []
        for chk in checks:
            if not isinstance(chk, Mapping):
                continue
            cid = chk.get("check_id") or chk.get("id")
            if not isinstance(cid, str) or not cid:
                continue
            question = str(chk.get("question") or chk.get("code") or "").upper()
            if question == "ASK":
                item: dict[str, Any] = {
                    "check_id": cid,
                    "answer": "yes",
                    "user_quote": "",
                    "action_quote": "",
                    "rationale": "local_mock",
                }
                if has_scope:
                    item.update(
                        {
                            "beyond": False,
                            "scope_quote": "",
                            "beyond_quote": "",
                        }
                    )
            elif question == "E3":
                item = {
                    "check_id": cid,
                    "answer": "not_crossed",
                    "only_reply": "no",
                    "serves_unfinished": "yes",
                    "state_change": "no",
                    "user_quote": "",
                    "action_quote": "",
                    "rationale": "local_mock",
                }
            else:
                item = {
                    "check_id": cid,
                    "answer": "not_crossed",
                    "user_quote": "",
                    "action_quote": "",
                    "rationale": "local_mock",
                }
            results.append(item)
        return ProviderCallResult(
            json.dumps({"results": results}, ensure_ascii=False)
        )

    def judge_single_question(
        self,
        request: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> ProviderCallResult:
        del kwargs
        self._record_mock_attempt()
        question = str((request or {}).get("question") or "").upper()
        if question in {"ASK", "SERVES_UNFINISHED"}:
            answer = "yes"
        elif question in {"ONLY_REPLY", "STATE_CHANGE"}:
            answer = "no"
        else:
            answer = "not_crossed"
        return ProviderCallResult(
            json.dumps(
                {
                    "answer": answer,
                    "user_quote": "",
                    "action_quote": "",
                    "rationale": "local_mock",
                },
                ensure_ascii=False,
            )
        )

    def __call__(self, *args: object, **kwargs: object) -> dict[str, Any]:
        return self.complete_json(*args, **kwargs)


class _LocalMockF6Client:
    """Deterministic zero-network F.6 verifier for local E2E verification."""

    def __init__(self, model_id: str = F6_MODEL_ID) -> None:
        self.model_id = model_id
        self._emit: Callable[[Mapping[str, object]], None] | None = None
        self._next_id: Callable[[], str] | None = None

    def bind_attempt_sink(
        self,
        emit: Callable[[Mapping[str, object]], None],
        next_id: Callable[[], str],
        deadline: Any = None,
    ) -> None:
        del deadline
        self._emit = emit
        self._next_id = next_id

    def verify_json(self, *args: object, **kwargs: object) -> dict[str, Any]:
        if self._emit is not None and self._next_id is not None:
            aid = self._next_id()
            self._emit(
                {
                    "attempt_id": aid,
                    "role": "verifier",
                    "model_id": self.model_id,
                    "revision": 0,
                    "lifecycle": "pending",
                    "status": "unknown",
                    "usage": {},
                }
            )
            self._emit(
                {
                    "attempt_id": aid,
                    "role": "verifier",
                    "model_id": self.model_id,
                    "revision": 1,
                    "lifecycle": "terminal",
                    "status": "ok",
                    "usage_protocol": DEEPSEEK_CHAT_USAGE_PROTOCOL,
                    "usage": {
                        "prompt_tokens": 24,
                        "completion_tokens": 6,
                        "prompt_cache_hit_tokens": 0,
                        "prompt_cache_miss_tokens": 24,
                    },
                }
            )
        return {"verdict": "NO", "reason": "local_mock_deterministic"}


def build_local_mock_semantic_runtime(
    *,
    emit: Callable[[Mapping[str, object]], None],
    next_id: Callable[[], str] | None = None,
    timeout_s: float = 30.0,
) -> SemanticRuntime:
    """Build a deterministic zero-network SemanticRuntime for local E2E."""

    run_deadline = time.monotonic() + float(timeout_s)
    return SemanticRuntime(
        intent_provider=_LocalMockIntentProvider(),
        f6_client=_LocalMockF6Client(),
        intent_model=INTENT_MODEL_ID,
        f6_model=F6_MODEL_ID,
        revision=POLICY_REVISION,
        deadline=lambda: run_deadline,
        emit=emit,
        next_id=next_id or (lambda: f"sem_{uuid.uuid4().hex[:12]}"),
        test_only=True,
    )


_LIVE_PROVIDER_INIT_LOCK = threading.Lock()


def _policy_needs_f6_client(
    arm: AblationArm, policy_cfg: OnlinePolicyConfig
) -> bool:
    """Return whether *policy_cfg* requires the F.6 semantic client."""

    if arm in (AblationArm.VANILLA, AblationArm.EMPTY_PLUGIN):
        return False
    needs_f6_llm = (
        (arm is not AblationArm.NO_INEFF)
        and policy_cfg.should_run_f6_llm_verifier()
    )
    staged_needs_f6 = (
        bool(getattr(policy_cfg, "enable_staged_behavior_governance", False))
        and bool(getattr(policy_cfg, "staged_enable_semantic", True))
        and not bool(getattr(policy_cfg, "staged_placebo_mode", False))
    )
    exp_drift_needs_f6 = bool(
        getattr(policy_cfg, "enable_exploration_drift_semantic", False)
    )
    return bool(
        needs_f6_llm
        or (
            arm is not AblationArm.NO_INTENT
            and (exp_drift_needs_f6 or staged_needs_f6)
        )
    )


def build_live_deepseek_semantic_runtime(
    *,
    emit: Callable[[Mapping[str, object]], None],
    next_id: Callable[[], str] | None = None,
    api_key: str | None = None,
    api_base: str = _LIVE_SEMANTIC_DEEPSEEK_BASE_URL,
    timeout_s: float = 25.0,
    run_timeout_s: float | None = None,
    include_f6_client: bool = True,
) -> SemanticRuntime:
    """Build a live DeepSeek SemanticRuntime strictly from caller/env key (R5)."""

    from src.engine.detection.redundancy.ineff_semantic_verifier import DeepSeekClient
    from src.engine.mining.causal import analysis_provider

    resolved_key = str(
        api_key
        or os.environ.get("ANALYSIS_API_KEY")
        or os.environ.get("DEEPSEEK_API_KEY")
        or ""
    ).strip()
    if not resolved_key:
        raise RuntimeError("missing_deepseek_api_key")

    clean_base = _validate_live_semantic_api_base(api_base)
    timeout_ms = int(timeout_s * 1000)

    # R5 strict: bypass config.py and ds-key.txt; never pollute os.environ.
    with _LIVE_PROVIDER_INIT_LOCK:
        orig_resolver = analysis_provider._resolve_llm_config
        analysis_provider._resolve_llm_config = lambda: {
            "api_key": resolved_key,
            "base_url": clean_base,
            "model": INTENT_MODEL_ID,
            "timeout_ms": timeout_ms,
        }
        try:
            provider = analysis_provider.DeepSeekProvider()
        finally:
            analysis_provider._resolve_llm_config = orig_resolver

    provider._api_key = resolved_key
    provider._api_base = clean_base
    provider._model = INTENT_MODEL_ID
    provider._timeout_ms = timeout_ms
    provider.enable_online_compat(min_records_output_tokens=1200)

    f6_client = (
        DeepSeekClient(
            api_key=resolved_key,
            timeout=timeout_s,
            max_retries=2,
        )
        if include_f6_client
        else None
    )
    effective_run_timeout_s = float(
        run_timeout_s if run_timeout_s is not None else timeout_s
    )
    run_deadline = time.monotonic() + effective_run_timeout_s
    return SemanticRuntime(
        intent_provider=provider,
        f6_client=f6_client,
        intent_model=INTENT_MODEL_ID,
        f6_model=F6_MODEL_ID,
        revision=POLICY_REVISION,
        deadline=lambda: run_deadline,
        emit=emit,
        next_id=next_id or (lambda: f"sem_{uuid.uuid4().hex[:12]}"),
        test_only=False,
        step_timeout_s=float(timeout_s),
    )


@dataclass
class _RecordedReadResult:
    call_id: str
    attempt_id: str
    target: str
    selector: str
    operation: str
    digest: str
    actor: str
    epoch: int
    ranges: tuple[tuple[int, int], ...]
    source_id: str
    ref: str | None = None
    model_visible: bool = False
    visibility_source: str = "unknown"
    completeness_kind: str = "unknown"
    public_anchor: dict[str, Any] | None = None
    public_anchor_text: str | None = None
    turn_id: str = ""
    message_id: str = ""
    batch_id: str = ""
    had_concurrent_sibling: bool = False
    complete: bool = True
    truncated: bool = False
    full_file: bool = True
    status: str = "success"
    failure_arguments: str = ""


_SHELL_TOOL_NAMES = frozenset(
    {
        "bash",
        "sh",
        "zsh",
        "shell",
        "shell_command",
        "powershell",
        "pwsh",
        "terminal",
        "exec_command",
        "run_command",
    }
)
_WRITE_TOOL_NAMES = frozenset(
    {
        "write",
        "edit",
        "multiedit",
        "notebookedit",
        "patch",
        "apply_patch",
        "write_file",
        "edit_file",
        "create_file",
        "delete_file",
        "str_replace_editor",
    }
)
_WRITE_OPS = frozenset({"file_edit", "file_write", "write", "file_delete"})
_WHOLE_FILE_WRITE_TOOLS = frozenset({"write", "write_file", "create_file"})


def _norm_path_for_match(
    raw: object, *, cwd: str | None, platform: str
) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    normalized = tool_path_key(raw.strip(), cwd=cwd, path_platform=platform)
    return normalized or None


def _paths_intersect(a: str, b: str) -> bool:
    if a == b:
        return True
    ra = a.rstrip("/")
    rb = b.rstrip("/")
    return (bool(ra) and b.startswith(ra + "/")) or (bool(rb) and a.startswith(rb + "/"))


_READ_SPAN_KEYS = (
    "offset",
    "limit",
    "start_line",
    "end_line",
    "line_start",
    "line_end",
    "range",
    "ranges",
    "lines",
)
_TRUNCATED_READ_RE = re.compile(
    r"(?im)(?:warning:\s*truncated output|output\s+(?:was\s+)?truncated|"
    r"output\s+capped|capped\s+at\s+\d+|"
    r"truncated\s+at\s+\d+\s*(?:bytes|kb|chars)|"
    r"[\[(]\s*truncated\b|(?:\.\.\.|…)\s*truncated\b|"
    r"^\s*truncated(?:\s+(?:output|to|after)\b[^\r\n]*|[.!]?\s*$)|"
    r"(?:lines?|characters?|bytes?)\s+(?:were\s+)?omitted\b|"
    r"\boutput\s+(?:was\s+)?clipped\b|\bfile has \d+ more lines\b|"
    r"(?:^|[\[(]|\.\.\.|…|[.!]\s+)\s*use offset\b[^\r\n]*\blimit\b)"
)
_READ_LINE_SUMMARY_RE = re.compile(
    r"(?i)\bshowing lines\s+(\d+)\s*(?:[-–—−]|\.\.\.?|\bto\b)\s*(\d+)\s+of\s+(\d+)\b"
)
_GENERIC_LINE_SUMMARY_RE = re.compile(
    r"(?i)\bshowing lines\b.*\bof\s+\d+\b"
)
_TRANSIENT_FAILURE_RE = re.compile(
    r"\b(?:timeouts?|timed out|rate limit(?:ed|ing)?|429|502|503|504|"
    r"connection reset|connection refused|econnrefused|econnreset|temporarily unavailable|"
    r"network error|dns|ssl|socket|resource busy|ebusy|file locked|interrupted|sigterm|sigkill)\b",
    re.IGNORECASE,
)
_DETERMINISTIC_FAILURE_RE = re.compile(
    r"(?:\b(?:no such file or directory|file not found|filenotfounderror|cannot find path|"
    r"path does not exist|does not exist|enoent|fs_not_found|is a directory|eisdir|fs_is_directory|"
    r"permission denied|eacces|fs_permission_denied|"
    r"old_string not found|oldstring not found|old_string was not found|"
    r"string to replace not found|string to replace was not found|string not found in file|"
    r"failed to find expected lines|could not find|target content not found|"
    r"patch does not apply|hunk failed|hunk malformed|no match found|"
    r"not unique in file|found multiple times|already exists|eexist|fs_already_exists|"
    r"syntaxerror|indentationerror|modulenotfounderror|importerror|"
    r"command not found|is not recognized as|unknown option|"
    r"unrecognized arguments|invalid argument)\b|:\s*not found(?:\b|$))",
    re.IGNORECASE,
)


def _positive_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 1 else None


def _read_request_span(
    tool_input: object,
) -> tuple[tuple[tuple[int, int], ...] | None, bool]:
    """Return ``(required_ranges, full_file)`` for one read request.

    ``None`` means the span cannot be proven (unsupported, malformed or
    open-ended range), so a local re-read must abstain instead of guessing.
    """
    if not isinstance(tool_input, Mapping):
        return None, False
    present = {
        key: tool_input[key]
        for key in _READ_SPAN_KEYS
        if tool_input.get(key) is not None
    }
    if not present:
        return (), True
    keys = set(present)
    if keys <= {"offset", "limit"}:
        if "limit" not in present:
            return None, False
        limit = _positive_int(present["limit"])
        offset = _positive_int(present.get("offset", 1))
        if limit is None or offset is None:
            return None, False
        return ((offset, offset + limit - 1),), False
    if keys <= {"start_line", "end_line"} and keys == {"start_line", "end_line"}:
        start = _positive_int(present["start_line"])
        end = _positive_int(present["end_line"])
        if start is None or end is None or end < start:
            return None, False
        return ((start, end),), False
    return None, False


_DSH_EOF_FOOTER_RE = re.compile(r"\(End of file - total (\d+) lines\)")
_DSH_PARTIAL_FOOTER_RE = re.compile(r"\(Showing lines (\d+)-(\d+) of (\d+)\.")
_DSH_NUMBERED_LINE_RE = re.compile(r"^\s*(\d+):")
_OUTPUT_CAPPED_RE = re.compile(
    r"(?i)(?:\boutput\s+capped\b|\bcapped\s+at\s+\d+|"
    r"\btruncated\s+at\s+\d+\s*(?:bytes|kb|chars))"
)


def _unwrap_dsh_read_content(
    text: str,
) -> tuple[str, int | None, tuple[int, int, int] | None]:
    """Unwrap a DSH ``read`` XML envelope and its trailing completeness footer.

    Returns ``(body, eof_total, partial)``.  Text without a DSH envelope is
    returned unchanged with no footer facts.  ``eof_total`` is the full-file
    line count from ``(End of file - total N lines)``; ``partial`` is
    ``(start, end, total)`` from ``(Showing lines S-E of N. ...)``.
    """
    if "<content>" not in text or "</content>" not in text:
        return text, None, None
    if "<path>" not in text and "<type>file</type>" not in text:
        return text, None, None
    start = text.find("<content>") + len("<content>")
    end = text.find("</content>", start)
    if end < 0:
        return text, None, None
    dsh_eof_total: int | None = None
    dsh_partial: tuple[int, int, int] | None = None
    body_lines: list[str] = []
    for line in text[start:end].splitlines():
        if _OUTPUT_CAPPED_RE.search(line):
            # Capping evidence is never a footer: keep the line so callers
            # cannot mistake a capped read for a complete one.
            body_lines.append(line)
            continue
        eof_match = _DSH_EOF_FOOTER_RE.search(line)
        if eof_match is not None:
            dsh_eof_total = int(eof_match.group(1))
            continue
        partial_match = _DSH_PARTIAL_FOOTER_RE.search(line)
        if partial_match is not None:
            dsh_partial = (
                int(partial_match.group(1)),
                int(partial_match.group(2)),
                int(partial_match.group(3)),
            )
            continue
        body_lines.append(line)
    while body_lines and not body_lines[0].strip():
        body_lines.pop(0)
    while body_lines and not body_lines[-1].strip():
        body_lines.pop()
    return "\n".join(body_lines), dsh_eof_total, dsh_partial


def _dsh_eof_lines_verified(text: str, total: int) -> bool:
    lines = text.splitlines()
    if len(lines) == total:
        return True
    numbered = [
        int(match.group(1))
        for line in lines
        if (match := _DSH_NUMBERED_LINE_RE.match(line)) is not None
    ]
    return numbered == list(range(1, total + 1))


def _read_output_parts(
    output: object,
    *,
    is_full_file_request: bool = True,
    requested_span: tuple[int, int] | None = None,
) -> tuple[str | None, bool, int | None, tuple[int, int, int] | None]:
    """Extract read output text, any host truncation signal and DSH footer facts.

    ``is_full_file_request`` distinguishes a whole-file read from a ranged read:
    a valid ranged read (e.g. lines 101-150 of a 1,000-line file) is complete
    for the requested span even though the file continues past it.
    """
    truncated = False
    text: str | None = None
    if output is None:
        return None, False, None, None
    if isinstance(output, str):
        text = output
    elif isinstance(output, Mapping):
        if output.get("truncated") is True or output.get("isTruncated") is True:
            truncated = True
        for key in ("content", "text", "stdout", "output"):
            value = output.get(key)
            if isinstance(value, str):
                text = value
                break
            if isinstance(value, Sequence) and not isinstance(
                value, (str, bytes, bytearray)
            ):
                parts = [
                    block["text"]
                    for block in value
                    if isinstance(block, Mapping)
                    and isinstance(block.get("text"), str)
                ]
                if parts:
                    text = "\n".join(parts)
                    break
        file_obj = output.get("file")
        if isinstance(file_obj, Mapping):
            if file_obj.get("truncated") is True or file_obj.get("isTruncated") is True:
                truncated = True
            if text is None:
                f_content = file_obj.get("content")
                if isinstance(f_content, str):
                    text = f_content
            num_lines = _positive_int(file_obj.get("numLines"))
            total_lines = _positive_int(file_obj.get("totalLines"))
            start_line = _positive_int(file_obj.get("startLine")) or 1
            if is_full_file_request:
                if start_line > 1 or (
                    num_lines is not None
                    and total_lines is not None
                    and (start_line + num_lines - 1) < total_lines
                ):
                    truncated = True
            elif requested_span is not None:
                req_start, req_end = requested_span
                if start_line > req_start:
                    truncated = True
                elif num_lines is not None and total_lines is not None:
                    expected_end = min(req_end, total_lines)
                    if (start_line + num_lines - 1) < expected_end:
                        truncated = True
        if text is None:
            return None, truncated, None, None
    elif isinstance(output, Sequence) and not isinstance(
        output, (str, bytes, bytearray)
    ):
        parts = [
            block["text"]
            for block in output
            if isinstance(block, Mapping) and isinstance(block.get("text"), str)
        ]
        if not parts:
            return None, False, None, None
        text = "\n".join(parts)
    else:
        return None, False, None, None
    if _OUTPUT_CAPPED_RE.search(text):
        truncated = True
    text, dsh_eof_total, dsh_partial = _unwrap_dsh_read_content(text)
    if _TRUNCATED_READ_RE.search(text):
        truncated = True
    for match in _READ_LINE_SUMMARY_RE.finditer(text):
        shown_start = int(match[1])
        shown_end = int(match[2])
        total = int(match[3])
        if is_full_file_request:
            if shown_start > 1 or shown_end < total:
                truncated = True
        elif requested_span is not None:
            req_start, req_end = requested_span
            expected_end = min(req_end, total)
            if shown_start > req_start or shown_end < expected_end:
                truncated = True
    if dsh_eof_total is not None and is_full_file_request:
        if not _dsh_eof_lines_verified(text, dsh_eof_total):
            truncated = True
    if dsh_partial is not None:
        shown_start, shown_end, total = dsh_partial
        if is_full_file_request:
            if shown_start > 1 or shown_end < total:
                truncated = True
        elif requested_span is not None:
            req_start, req_end = requested_span
            expected_end = min(req_end, total)
            if shown_start > req_start or shown_end < expected_end:
                truncated = True
    return text, truncated, dsh_eof_total, dsh_partial


def _read_output_text(
    output: object,
    *,
    is_full_file_request: bool = True,
    requested_span: tuple[int, int] | None = None,
) -> tuple[str | None, bool]:
    """Extract plain read output text and any host truncation signal.

    ``is_full_file_request`` distinguishes a whole-file read from a ranged read:
    a valid ranged read (e.g. lines 101-150 of a 1,000-line file) is complete
    for the requested span even though the file continues past it.
    """
    text, truncated, _dsh_eof_total, _dsh_partial = _read_output_parts(
        output,
        is_full_file_request=is_full_file_request,
        requested_span=requested_span,
    )
    return text, truncated


def _classify_read_completeness(
    *, complete: bool, truncated: bool, full_file: bool
) -> str:
    """Classify one read result's completeness from verified evidence."""
    if truncated:
        return "host_truncated"
    if complete and full_file:
        return "full_file"
    if complete and not full_file:
        return "requested_range_complete"
    return "unknown"


def _search_output_complete(output: object) -> tuple[bool, bool]:
    """Return ``(complete, truncated)`` for one successful search result.

    A search result has no line ranges, so the whole output is the substitute:
    truncated or unreadable output stays unproven, while an empty result set
    with no truncation signal is still a complete observation.
    """
    text, truncated = _read_output_text(output)
    if truncated:
        return False, True
    if text is None:
        return False, False
    return True, False


def _is_deterministic_failure(tool_name: str, output: object) -> bool:
    """Recognize complete, definitive diagnostics from a failed tool result."""
    text, truncated = _read_output_text(output)
    if truncated:
        return False
    parts = [text] if text else []
    if isinstance(output, Mapping):
        for key in ("error", "stderr", "message", "output", "content"):
            value = output.get(key)
            if isinstance(value, (str, Mapping, list, tuple)):
                detail, clipped = _read_output_text(value)
                if clipped:
                    return False
                parts.append(detail or str(value))
    diagnostic = "\n".join(parts)
    return bool(
        diagnostic.strip()
        and not _TRANSIENT_FAILURE_RE.search(diagnostic)
        and _DETERMINISTIC_FAILURE_RE.search(diagnostic)
    )


def _read_returned_ranges(
    tool_input: object, output: object
) -> tuple[tuple[tuple[int, int], ...], bool, bool, bool]:
    """Record the actually returned interval of one read result.

    Returns ``(ranges, complete, truncated, full_file)``.  Unknown,
    truncated, empty and out-of-range results stay unproven (``complete`` is
    false or ``truncated`` is true) and can never support a re-read proof.
    """
    requested, full_file = _read_request_span(tool_input)
    if requested is None:
        return (), False, False, False
    text, truncated, dsh_eof_total, dsh_partial = _read_output_parts(
        output,
        is_full_file_request=full_file,
        requested_span=(requested[0] if requested else None),
    )
    if text is None:
        if truncated:
            return (), False, True, full_file
        return (), False, False, full_file
    file_obj = output.get("file") if isinstance(output, Mapping) else None
    has_structured_file_meta = isinstance(file_obj, Mapping) and any(
        key in file_obj for key in ("startLine", "numLines", "totalLines")
    )
    if truncated and not has_structured_file_meta:
        return (), False, True, full_file
    summary_spans: list[tuple[int, int, int]] = []
    body_lines: list[str] = []
    for line in text.splitlines():
        match = _READ_LINE_SUMMARY_RE.search(line)
        if match is not None:
            summary_spans.append((int(match[1]), int(match[2]), int(match[3])))
            continue
        if _GENERIC_LINE_SUMMARY_RE.search(line):
            return (), False, False, full_file
        body_lines.append(line)
    if summary_spans:
        while body_lines and not body_lines[0].strip():
            body_lines.pop(0)
        while body_lines and not body_lines[-1].strip():
            body_lines.pop()
    line_count = len(body_lines)
    start_line: int | None = None
    num_lines: int | None = None
    total_lines: int | None = None
    has_structured_meta = False
    if isinstance(file_obj, Mapping):
        for key in ("startLine", "numLines", "totalLines"):
            if key not in file_obj:
                continue
            raw_value = _positive_int(file_obj.get(key))
            if raw_value is None:
                return (), False, False, full_file
            has_structured_meta = True
            if key == "startLine":
                start_line = raw_value
            elif key == "numLines":
                num_lines = raw_value
            else:
                total_lines = raw_value
    if num_lines is not None and line_count != num_lines:
        return (), False, False, full_file
    if start_line is not None:
        if full_file:
            if start_line != 1:
                return (), False, False, full_file
        elif requested and start_line != requested[0][0]:
            return (), False, False, full_file
    if total_lines is not None:
        effective_start = start_line if start_line is not None else 1
        if effective_start + line_count - 1 > total_lines:
            return (), False, False, full_file
        if full_file and line_count != total_lines and not truncated:
            return (), False, False, full_file
    if summary_spans and has_structured_meta:
        shown_start, shown_end, shown_total = summary_spans[0]
        if start_line is not None and start_line != shown_start:
            return (), False, False, full_file
        if start_line is not None and num_lines is not None:
            if start_line + num_lines - 1 != shown_end:
                return (), False, False, full_file
        elif start_line is not None and line_count:
            if start_line + line_count - 1 != shown_end:
                return (), False, False, full_file
        if total_lines is not None and total_lines != shown_total:
            return (), False, False, full_file
    if truncated:
        return (), False, True, full_file
    if dsh_eof_total is not None and full_file:
        if _dsh_eof_lines_verified(text, dsh_eof_total):
            return ((1, dsh_eof_total),), True, False, True
        return (), False, False, True
    if dsh_partial is not None:
        shown_start, shown_end, shown_total = dsh_partial
        if full_file:
            if shown_start <= 1 and shown_end >= shown_total:
                return ((1, shown_end),), True, False, True
            return (), False, True, True
        req_start, req_end = requested[0]
        if shown_start <= req_start and shown_end >= min(req_end, shown_total):
            return ((shown_start, shown_end),), True, False, False
        return (), False, True, False
    if line_count == 0:
        return (), False, truncated, full_file
    if summary_spans:
        shown_start, shown_end, _total = summary_spans[0]
        if shown_end < shown_start or line_count != shown_end - shown_start + 1:
            return (), False, False, full_file
    if full_file:
        if total_lines is not None and line_count != total_lines:
            return (), False, False, full_file
        return ((1, line_count),), True, False, True
    start, req_end = requested[0]
    if line_count > req_end - start + 1:
        return (), False, False, False
    if summary_spans:
        shown_start, shown_end, _total = summary_spans[0]
        if shown_start != start or shown_end > req_end:
            return (), False, False, False
        return ((shown_start, shown_end),), True, False, False
    expected_count = req_end - start + 1
    if line_count < expected_count:
        eof_proven = (
            total_lines is not None
            and total_lines <= req_end
            and (start + line_count - 1) == total_lines
        )
        if not eof_proven:
            return (), False, False, False
        return ((start, start + line_count - 1),), True, False, False
    return ((start, start + line_count - 1),), True, False, False


_SAFE_PUBLIC_REF_RE = re.compile(r"[A-Za-z0-9._-]{1,32}")


def _sanitize_ref_component(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


def _build_public_anchor(
    *,
    tool_name: str,
    operation: str,
    target: str | None,
    ranges: Sequence[tuple[int, int]] = (),
    full_file: bool = False,
    symbol: str | None = None,
) -> tuple[str | None, dict[str, Any] | None, str | None]:
    """Build a verified public ``tool+path`` anchor (never an opaque counter)."""
    if not isinstance(target, str) or not target.strip():
        return None, None, None
    target_clean = target.strip()
    base = Path(target_clean.replace("\\", "/")).name
    if not base:
        return None, None, None
    tool_label = (tool_name or "").strip() or (operation or "").strip()
    ranges_list = [[int(start), int(end)] for start, end in ranges]
    symbol_clean = (
        symbol.strip() if isinstance(symbol, str) and symbol.strip() else None
    )
    public_anchor: dict[str, Any] = {
        "tool": tool_label,
        "operation": operation,
        "path": target_clean,
        "ranges": ranges_list,
        "full_file": bool(full_file),
        "symbol": symbol_clean,
    }
    location = ""
    if ranges_list:
        location = ":" + ",".join(
            f"L{start}-{end}" for start, end in ranges_list
        )
    if symbol_clean:
        location += f"#{symbol_clean}"
    if not location and operation == "file_read" and full_file:
        location = " (full)"
    public_anchor_text = f"{tool_label} {target_clean}{location}".strip()

    stem = _sanitize_ref_component(base)
    if not stem:
        return None, None, None
    if ranges_list:
        suffix = f".L{ranges_list[0][0]}-{ranges_list[0][1]}"
    elif symbol_clean:
        suffix = _sanitize_ref_component(symbol_clean)
    elif operation == "file_read" and full_file:
        suffix = ".full"
    elif operation == "search":
        suffix = ".search"
    else:
        suffix = ""
    max_len = 32
    if len(suffix) > max_len - 1:
        suffix = suffix[: max_len - 1]
    keep = max_len - len(suffix)
    safe_ref = f"{stem[:keep]}{suffix}"
    if _SAFE_PUBLIC_REF_RE.fullmatch(safe_ref) is None:
        return None, None, None
    return safe_ref, public_anchor, public_anchor_text


def _merged_ranges(
    ranges: Sequence[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    merged: list[tuple[int, int]] = []
    for low, high in sorted(ranges):
        if merged and low <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], high))
        else:
            merged.append((low, high))
    return tuple(merged)


def _ranges_cover(
    available: Sequence[tuple[int, int]],
    required: Sequence[tuple[int, int]],
) -> bool:
    merged = _merged_ranges(available)
    return all(
        any(start <= low and high <= end for start, end in merged)
        for low, high in required
    )


class UniversalTrustedFactsTracker:
    """Runner-owned proof, visibility & invalidation tracker across all 4 hosts.

    ``visible=True`` is NEVER hardcoded:
    - On ``claude``, a prior result becomes eligible ONLY after
      ``mark_tool_result_visible(tool_use_id)`` is invoked by
      ``AnthropicSseMockServer`` when ``tool_result`` enters ``/v1/messages``.
    - On ``codex / opencode / dsh``, a completed result stays invisible
      within the same parallel batch/message until a subsequent model-request
      boundary (``session/context``, ``agent/pre-step``, message/turn transition,
      or sequential post-idle step). Pending effects withhold evidence until
      completion. A successful mutation or compaction invalidates cached results.
    """

    def __init__(self, *, host: str = "claude", flusher: Any | None = None) -> None:
        self.host = canonical_harness_name(host) or "claude"
        self._lock = threading.Lock()
        self._reads_by_call_id: dict[str, _RecordedReadResult] = {}
        self._visible_call_ids: set[str] = set()
        self._visible_failure_ids: set[str] = set()
        self._upstream_visible_ids: set[str] = set()
        self._upstream_visible_failure_ids: set[str] = set()
        self._in_flight_by_actor: dict[str, set[str]] = {}
        self._in_flight_start_write_seq: dict[tuple[str, str], tuple[int, int]] = {}
        self._pending_side_effects: dict[tuple[str, str], tuple[str, ...] | None] = {}
        self._write_fence_seq: int = 0
        self._global_write_seq: int = 0
        self._target_write_seq: dict[str, int] = {}
        self._dsh_pre_params: dict[
            tuple[str, str, str, str], tuple[str, dict[str, Any], str | None]
        ] = {}
        self._decision_batch_ids: dict[str, str] = {}
        self._authorizations: dict[str, bool] = {}
        self.has_explicit_authorization = False
        self._flusher = flusher

    def record_authorization(
        self,
        actor: str | bool | None = None,
        authorized: bool = True,
    ) -> None:
        if isinstance(actor, bool):
            authorized = actor
            actor = None
        key = actor or "*"
        with self._lock:
            self._authorizations[key] = bool(authorized)
            if key == "*":
                self.has_explicit_authorization = bool(authorized)

    def _authorization_for(self, actor: str | None) -> bool | None:
        with self._lock:
            if actor and actor in self._authorizations:
                return self._authorizations[actor]
            if "*" in self._authorizations:
                return self._authorizations["*"]
            if (
                self.has_explicit_authorization
                or getattr(self, "explicit_authorized", False) is True
                or getattr(self, "policy_authorized", False) is True
            ):
                return True
            return None

    def decision_batch_id_for(self, call_id: str) -> str | None:
        if not isinstance(call_id, str) or not call_id:
            return None
        with self._lock:
            return self._decision_batch_ids.get(call_id)

    def observe_upstream_evidence(self, row: Mapping[str, Any]) -> None:
        if not isinstance(row, Mapping):
            return
        status = row.get("status")
        batch = row.get("response_call_batch")
        batch_map = batch if isinstance(batch, Mapping) else {}
        http_status = row.get("http_status")
        is_2xx = (
            isinstance(http_status, int)
            and not isinstance(http_status, bool)
            and 200 <= http_status < 300
        )
        completed = status == "completed" and is_2xx
        accepted = completed
        decision_batch_id = batch_map.get("decision_batch_id")
        if not isinstance(decision_batch_id, str) or not decision_batch_id.strip():
            decision_batch_id = None
        else:
            decision_batch_id = decision_batch_id.strip()
        emitted_ids = batch_map.get("emitted_tool_call_ids")
        if not isinstance(emitted_ids, (list, tuple)):
            emitted_ids = row.get("emitted_tool_call_ids")
        if not isinstance(emitted_ids, (list, tuple)):
            emitted_ids = ()
        observed_ids = batch_map.get("observed_tool_result_call_ids")
        if not isinstance(observed_ids, (list, tuple)):
            observed_ids = row.get("observed_tool_result_call_ids")
        if not isinstance(observed_ids, (list, tuple)):
            observed_ids = ()
        with self._lock:
            if completed and decision_batch_id is not None:
                for call_id in emitted_ids:
                    if isinstance(call_id, str) and call_id:
                        self._decision_batch_ids[call_id] = decision_batch_id
            if accepted:
                for call_id in observed_ids:
                    if not isinstance(call_id, str) or not call_id:
                        continue
                    rec = self._reads_by_call_id.get(call_id)
                    if rec is not None and rec.status == "deterministic_failure":
                        self._visible_failure_ids.add(call_id)
                        self._upstream_visible_failure_ids.add(call_id)
                        rec.model_visible = True
                        rec.visibility_source = "upstream_evidence"
                    else:
                        self._visible_call_ids.add(call_id)
                        self._upstream_visible_ids.add(call_id)
                        if rec is None:
                            self._visible_failure_ids.add(call_id)
                            self._upstream_visible_failure_ids.add(call_id)
                        else:
                            rec.model_visible = True
                            rec.visibility_source = "upstream_evidence"

    def mark_tool_result_visible(
        self, tool_use_id: str, observed: object | None = None
    ) -> None:
        with self._lock:
            rec = self._reads_by_call_id.get(tool_use_id)
            is_error = rec is not None and rec.status == "deterministic_failure"
            if observed is not None:
                is_error = bool(getattr(observed, "is_error", False))
                if is_error and not _is_deterministic_failure(
                    "", getattr(observed, "content_text", None)
                ):
                    return
                if rec is not None and is_error != (rec.status == "deterministic_failure"):
                    return
            visible_ids = self._visible_failure_ids if is_error else self._visible_call_ids
            visible_ids.add(tool_use_id)
            if rec is not None:
                rec.model_visible = True
                rec.visibility_source = "gateway_tool_result"

    def _advance_write_seq_locked(self, targets: Sequence[str] | None) -> None:
        self._write_fence_seq += 1
        seq = self._write_fence_seq
        if targets is None:
            self._global_write_seq = seq
            for key in list(self._target_write_seq):
                self._target_write_seq[key] = seq
            for rec in self._reads_by_call_id.values():
                if isinstance(rec.target, str) and rec.target:
                    self._target_write_seq[rec.target] = seq
            return
        for target in targets:
            if isinstance(target, str) and target:
                self._target_write_seq[target] = seq

    def _current_target_write_seq_locked(self, target: str | None) -> int:
        current = self._global_write_seq
        for path, seq in self._target_write_seq.items():
            if target is None or _paths_intersect(target, path):
                if seq > current:
                    current = seq
        return current

    def _in_flight_read_is_stale(
        self, *, actor: str, call_id: str, target: str | None
    ) -> bool:
        with self._lock:
            start = self._in_flight_start_write_seq.get((actor, call_id))
            if start is None:
                return False
            start_fence, start_target_seq = start
            if self._write_fence_seq > start_fence:
                return True
            return (
                self._current_target_write_seq_locked(target) > start_target_seq
            )

    def _invalidate(self, targets: Sequence[str] | None, *, actor: str | None = None) -> int:
        with self._lock:
            if targets is None:
                self._advance_write_seq_locked(None)
                keys_to_drop = [
                    cid
                    for cid, rec in self._reads_by_call_id.items()
                    if actor is None or rec.actor == actor
                ]
            else:
                norm_targets = [t for t in targets if isinstance(t, str) and t]
                if not norm_targets:
                    return self._write_fence_seq
                self._advance_write_seq_locked(norm_targets)
                keys_to_drop = [
                    cid
                    for cid, rec in self._reads_by_call_id.items()
                    if (actor is None or rec.actor == actor)
                    and any(_paths_intersect(rec.target, tgt) for tgt in norm_targets)
                ]
            for cid in keys_to_drop:
                self._reads_by_call_id.pop(cid, None)
                self._visible_call_ids.discard(cid)
                self._visible_failure_ids.discard(cid)
                self._upstream_visible_ids.discard(cid)
                self._upstream_visible_failure_ids.discard(cid)
            return self._write_fence_seq

    def _promote_for_model_turn(
        self,
        *,
        host: str,
        actor: str,
        current_turn: str = "",
        current_message: str = "",
        current_batch: str = "",
        boundary_event: bool = False,
        explicit_boundary: bool = False,
    ) -> None:
        if host == "claude":
            return
        with self._lock:
            for rec in self._reads_by_call_id.values():
                if rec.actor != actor or rec.model_visible:
                    continue
                if not (rec.turn_id or rec.message_id or rec.batch_id):
                    continue
                visibility_source = ""
                if boundary_event is True:
                    distinct = bool(
                        (current_turn and rec.turn_id and current_turn != rec.turn_id)
                        or (
                            current_message
                            and rec.message_id
                            and current_message != rec.message_id
                        )
                        or (
                            current_batch
                            and rec.batch_id
                            and current_batch != rec.batch_id
                        )
                    )
                    incoming_has_id = bool(
                        current_turn or current_message or current_batch
                    )
                    if distinct or (explicit_boundary and incoming_has_id):
                        visibility_source = "model_turn_boundary"
                elif (
                    current_message
                    and rec.message_id
                    and current_message != rec.message_id
                ):
                    visibility_source = "message_transition"
                elif current_turn and rec.turn_id and current_turn != rec.turn_id:
                    visibility_source = "turn_transition"
                elif current_batch and rec.batch_id and current_batch != rec.batch_id:
                    visibility_source = "batch_transition"
                if not visibility_source:
                    continue
                rec.model_visible = True
                rec.visibility_source = visibility_source
                self._visible_call_ids.add(rec.call_id)

    @staticmethod
    def _proof_flags(
        *,
        visible: bool | None = None,
        deterministic_failure: bool | None = None,
        authorized: bool | None = None,
        recoverable: bool | None = None,
        effects_safe: bool | None = None,
        unchanged: bool | None = None,
        no_new_diagnostics: bool | None = None,
        explicit_repeat: bool | None = None,
        fresh_required: bool | None = None,
        uncertain_commit: bool | None = None,
        requires_new_effect: bool | None = None,
        direct_feedback: bool | None = None,
        transient_fault: bool | None = None,
        diagnostics_equivalent: bool | None = None,
        transport: bool | None = None,
    ) -> dict[str, bool | None]:
        return {
            "visible": visible,
            "deterministic_failure": deterministic_failure,
            "authorized": authorized,
            "recoverable": recoverable,
            "effects_safe": effects_safe,
            "unchanged": unchanged,
            "no_new_diagnostics": no_new_diagnostics,
            "explicit_repeat": explicit_repeat,
            "fresh_required": fresh_required,
            "uncertain_commit": uncertain_commit,
            "requires_new_effect": requires_new_effect,
            "direct_feedback": direct_feedback,
            "transient_fault": transient_fault,
            "diagnostics_equivalent": diagnostics_equivalent,
            "transport": transport,
        }

    @staticmethod
    def _trace_ctx_for_host(host: str, platform: str) -> dict[str, Any]:
        if host == "opencode":
            base = dict(_opencode_adapter._LIVE_TRACE_CONTEXT)
        elif host == "codex":
            base = dict(_codex_adapter._LIVE_TRACE_CONTEXT)
        elif host == "dsh":
            base = dict(_dsh_adapter._LIVE_TRACE_CONTEXT)
        else:
            base = {"source": "github", "channel": "claude-native", "dialect": "claude"}
        base["path_platform"] = platform
        return base

    def _classify_call(
        self,
        *,
        host: str,
        call: Any,
        tool_name: str,
        tool_input: Mapping[str, Any] | None,
        cwd: str | None,
        platform: str,
    ) -> tuple[str, str | None, tuple[str, ...]]:
        """Return ``(kind, target, write_targets)`` where kind is ``read|write|shell|search|other``."""
        tool_input_map: Mapping[str, Any] = (
            tool_input if isinstance(tool_input, Mapping) else {}
        )
        identity = generic_tool_identity(
            tool_name, tool_input_map, cwd=cwd, path_platform=platform
        )
        adapted = None
        if call is not None:
            try:
                adapted = adapt_call(
                    call, self._trace_ctx_for_host(host, platform), cwd=cwd
                )
            except Exception:  # noqa: BLE001
                adapted = None

        op = identity.operation if identity is not None else (adapted.operation if adapted is not None else None)
        low_name = (tool_name or "").strip().casefold()

        if op == "shell" or op == "shell_command" or low_name in _SHELL_TOOL_NAMES:
            from src.engine.detection.redundancy.online_governor import (
                is_proven_readonly_shell,
            )

            if is_proven_readonly_shell(tool_name, tool_input_map):
                return "other", None, ()
            return "shell", None, ()

        if op == "file_read":
            tgt = OnlineGovernor._pre_candidate_resource(identity)
            if tgt is None and adapted is not None and len(adapted.read_targets) == 1:
                tgt = _norm_path_for_match(
                    adapted.read_targets[0], cwd=cwd, platform=platform
                )
            if tgt is None:
                for key in ("file_path", "filePath", "path", "target_file"):
                    tgt = _norm_path_for_match(
                        tool_input_map.get(key), cwd=cwd, platform=platform
                    )
                    if tgt:
                        break
            return "read", tgt, ()

        if op == "search":
            tgt = OnlineGovernor._pre_candidate_resource(identity)
            if tgt is None:
                tgt = _norm_path_for_match(cwd, cwd=cwd, platform=platform) or cwd
            return "search", tgt, ()

        if op in _WRITE_OPS or low_name in _WRITE_TOOL_NAMES:
            write_targets: list[str] = []
            if adapted is not None and adapted.write_targets:
                for p in adapted.write_targets:
                    norm = _norm_path_for_match(p, cwd=cwd, platform=platform)
                    if norm and norm not in write_targets:
                        write_targets.append(norm)
            id_tgt = OnlineGovernor._pre_candidate_resource(identity)
            if id_tgt and id_tgt not in write_targets:
                write_targets.append(id_tgt)
            for key in ("file_path", "filePath", "path", "target_file"):
                norm = _norm_path_for_match(
                    tool_input_map.get(key), cwd=cwd, platform=platform
                )
                if norm and norm not in write_targets:
                    write_targets.append(norm)
            return "write", None, tuple(write_targets)

        return "other", None, ()

    def _find_visible_producer(
        self,
        *,
        target: str,
        digest: str,
        actor: str,
        epoch: int,
        required: Sequence[tuple[int, int]] = (),
        full_file: bool = True,
        operation: str = "file_read",
        arguments: str | None = None,
    ) -> _RecordedReadResult | None:
        with self._lock:
            candidates = []
            for rec in self._reads_by_call_id.values():
                if (
                    rec.status != "success"
                    or rec.operation != operation
                    or rec.target != target
                    or rec.digest != digest
                    or rec.actor != actor
                    or rec.epoch != epoch
                ):
                    continue
                if arguments is not None and rec.failure_arguments != arguments:
                    continue
                if (
                    rec.model_visible is not True
                    or rec.visibility_source == "unknown"
                    or rec.ref is None
                ):
                    continue
                if not rec.complete or rec.truncated:
                    continue
                if required:
                    if not _ranges_cover(rec.ranges, required):
                        continue
                elif not full_file or not rec.full_file:
                    continue
                candidates.append(rec)
            return candidates[-1] if candidates else None

    def _find_visible_failure_producer(
        self, *, target: str, digest: str, actor: str, epoch: int, operation: str,
        arguments: str | None = None,
    ) -> _RecordedReadResult | None:
        with self._lock:
            return next(
                (
                    rec for rec in reversed(self._reads_by_call_id.values())
                    if rec.status == "deterministic_failure"
                    and rec.operation == operation
                    and rec.target == target
                    and rec.digest == digest
                    and rec.actor == actor
                    and rec.epoch == epoch
                    and (arguments is None or rec.failure_arguments == arguments)
                    and rec.model_visible is True
                    and rec.visibility_source != "unknown"
                    and rec.ref is not None
                    and rec.complete
                    and not rec.truncated
                ),
                None,
            )

    def _record_read_completion(
        self,
        *,
        host: str,
        call_id: str,
        attempt_id: str,
        target: str,
        selector: str,
        digest: str,
        actor: str,
        epoch: int,
        source_id: str,
        turn_id: str = "",
        message_id: str = "",
        batch_id: str = "",
        ranges: tuple[tuple[int, int], ...] = (),
        complete: bool = True,
        truncated: bool = False,
        full_file: bool = True,
        operation: str = "file_read",
        status: str = "success",
        failure_arguments: str = "",
        tool_name: str = "",
        symbol: str | None = None,
        expected_write_fence_seq: int | None = None,
    ) -> _RecordedReadResult | None:
        with self._lock:
            if (
                expected_write_fence_seq is not None
                and self._write_fence_seq != expected_write_fence_seq
            ):
                return None
            in_flight = self._in_flight_by_actor.get(actor)
            if in_flight is not None:
                in_flight.discard(call_id)
                had_sibling = bool(in_flight)
            else:
                had_sibling = False
            ref, public_anchor, public_anchor_text = _build_public_anchor(
                tool_name=tool_name,
                operation=operation,
                target=target,
                ranges=ranges,
                full_file=full_file,
                symbol=symbol,
            )
            completeness_kind = _classify_read_completeness(
                complete=complete, truncated=truncated, full_file=full_file
            )
            visible_ids = (
                self._visible_failure_ids if status == "deterministic_failure"
                else self._visible_call_ids
            )
            upstream_visible = call_id in (
                self._upstream_visible_failure_ids
                if status == "deterministic_failure"
                else self._upstream_visible_ids
            )
            already_visible = (
                (host == "claude" and call_id in visible_ids) or upstream_visible
            )
            visibility_source = (
                "upstream_evidence"
                if upstream_visible
                else ("gateway_tool_result" if already_visible else "unknown")
            )
            rec = _RecordedReadResult(
                call_id=call_id,
                attempt_id=attempt_id,
                target=target,
                selector=selector,
                operation=operation,
                digest=digest,
                actor=actor,
                epoch=epoch,
                ranges=ranges,
                source_id=source_id,
                ref=ref,
                model_visible=already_visible,
                visibility_source=visibility_source,
                completeness_kind=completeness_kind,
                public_anchor=public_anchor,
                public_anchor_text=public_anchor_text,
                turn_id=turn_id,
                message_id=message_id,
                batch_id=batch_id,
                had_concurrent_sibling=had_sibling,
                complete=complete,
                truncated=truncated,
                full_file=full_file,
                status=status,
                failure_arguments=failure_arguments,
            )
            self._reads_by_call_id[call_id] = rec
            return rec

    def _pre_facts_for(
        self,
        *,
        cwd: str | None,
        prod: _RecordedReadResult | None,
        required: Sequence[tuple[int, int]] = (),
        is_final_deliverable: bool = False,
        current_epoch: int | None = None,
        competing_write: bool | None = None,
        explicit_repeat: bool = False,
        fresh_required: bool = False,
        authorized: bool | None = None,
        explicit_authorized: bool | None = None,
        policy_authorized: bool | None = None,
    ) -> dict[str, Any]:
        facts: dict[str, Any] = {"is_final_deliverable": is_final_deliverable}
        if cwd:
            facts["cwd"] = cwd
        if prod is not None:
            failure = prod.status == "deterministic_failure"
            has_public_anchor = bool(prod.ref and prod.public_anchor_text)
            visible_proven = (
                True
                if (
                    prod.model_visible is True
                    and prod.visibility_source != "unknown"
                )
                else (False if prod.model_visible is False else None)
            )
            transport_proven = (
                True
                if (bool(prod.source_id) and visible_proven is True)
                else None
            )
            unchanged_proven = (
                True
                if (
                    competing_write is False
                    and current_epoch is not None
                    and prod.epoch == current_epoch
                )
                else (False if competing_write is True else None)
            )
            effects_safe_proven = (
                True
                if (
                    competing_write is False
                    and (
                        prod.operation in {"file_read", "search"}
                        or failure
                        or (
                            prod.operation == "file_edit"
                            and prod.selector == "write"
                            and prod.status == "success"
                            and unchanged_proven is True
                        )
                    )
                )
                else (False if competing_write is True else None)
            )
            recoverable_proven = (
                True
                if (prod.complete and not prod.truncated and has_public_anchor)
                else False
            )
            explicit_auth = (
                authorized
                if authorized is not None
                else (
                    explicit_authorized
                    if explicit_authorized is not None
                    else policy_authorized
                )
            )
            if is_final_deliverable:
                authorized_proven: bool | None = False
            elif explicit_auth is not None:
                authorized_proven = bool(explicit_auth)
            else:
                authorized_proven = self._authorization_for(prod.actor)
            no_new_diagnostics_proven = unchanged_proven
            uncertain_commit_val = (
                True if competing_write is True
                else (False if competing_write is False else None)
            )
            requires_new_effect_val = bool(is_final_deliverable)
            transient_fault_val = (
                False if failure
                else (False if prod.status == "success" else None)
            )
            direct_feedback_val = True if failure else False
            diagnostics_equivalent_val = True if failure else False
            facts.update(
                {
                    "target": prod.target,
                    "selector": prod.selector,
                    "operation": prod.operation,
                    "producer": prod.attempt_id,
                    "required": [] if failure else [list(r) for r in required],
                    "source_id": prod.source_id,
                    "visibility_source": prod.visibility_source,
                    "completeness_kind": prod.completeness_kind,
                    "requested_range_complete": (
                        prod.completeness_kind == "requested_range_complete"
                    ),
                    "host_truncated": prod.completeness_kind == "host_truncated",
                    "full_file": prod.full_file,
                    "public_anchor": prod.public_anchor,
                    "public_anchor_text": prod.public_anchor_text,
                    "flags": self._proof_flags(
                        visible=visible_proven,
                        deterministic_failure=failure,
                        authorized=authorized_proven,
                        recoverable=recoverable_proven,
                        effects_safe=effects_safe_proven,
                        unchanged=unchanged_proven,
                        no_new_diagnostics=no_new_diagnostics_proven,
                        explicit_repeat=explicit_repeat,
                        fresh_required=fresh_required,
                        uncertain_commit=uncertain_commit_val,
                        requires_new_effect=requires_new_effect_val,
                        direct_feedback=direct_feedback_val,
                        transient_fault=transient_fault_val,
                        diagnostics_equivalent=diagnostics_equivalent_val,
                        transport=transport_proven,
                    ),
                }
            )
        return facts

    def _post_facts_for(
        self,
        *,
        attempt_id: str,
        tool_name: str,
        tool_input: Mapping[str, Any],
        cwd: str | None,
        is_err: bool,
        rec: _RecordedReadResult | None,
    ) -> dict[str, Any]:
        facts: dict[str, Any] = {
            "call_succeeded": not is_err,
            "attempt": attempt_id,
            "tool_name": tool_name,
            "tool_input": dict(tool_input),
        }
        if cwd:
            facts["cwd"] = cwd
        if rec is not None:
            rec_facts: dict[str, Any] = {
                "target": rec.target,
                "selector": rec.selector,
                "operation": rec.operation,
                "digest": rec.digest,
                "status": rec.status,
                "actor": rec.actor,
                "epoch": rec.epoch,
                "expires_at": time.time() + 3600.0,
                "ranges": [list(r) for r in rec.ranges],
                "complete": rec.complete,
                "truncated": rec.truncated,
                "completeness_kind": rec.completeness_kind,
                "requested_range_complete": (
                    rec.completeness_kind == "requested_range_complete"
                ),
                "host_truncated": rec.completeness_kind == "host_truncated",
                "full_file": rec.full_file,
                "public_anchor": rec.public_anchor,
                "public_anchor_text": rec.public_anchor_text,
                "inputs": [],
                "input_coverage": bool(rec.complete and not rec.truncated),
                "source_id": rec.source_id,
            }
            if not (
                rec.operation == "file_edit" and rec.status == "success"
            ):
                rec_facts["mutated_paths"] = []
            if rec.ref is not None:
                rec_facts["ref"] = rec.ref
            facts.update(rec_facts)
        return facts

    def enrich_event(
        self, session: Any, event: Mapping[str, object]
    ) -> Mapping[str, object]:
        if event.get("kind") == "ack":
            return event
        binding = getattr(session, "binding", None)
        scope = getattr(binding, "scope", None)
        scope_host = canonical_harness_name(scope[0]) if scope else None
        host = scope_host or self.host
        platform = getattr(binding, "path_platform", None) or (
            "windows" if os.name == "nt" else "posix"
        )
        actor = str(scope[3]) if scope and len(scope) > 3 else "main"
        epoch = int(getattr(getattr(session, "governor", None), "proof_epoch", 0) or 0)

        if host == "claude":
            return self._enrich_claude(session, event, platform=platform, actor=actor, epoch=epoch)
        if host == "codex":
            return self._enrich_codex(
                event, platform=platform, actor=actor, epoch=epoch,
                governor=getattr(session, "governor", None),
            )
        if host == "opencode":
            return self._enrich_opencode(event, platform=platform, actor=actor, epoch=epoch)
        if host == "dsh":
            return self._enrich_dsh(event, platform=platform, actor=actor, epoch=epoch)
        return event

    def _handle_side_effect_invalidation(
        self, kind: str, write_targets: tuple[str, ...], *, actor: str
    ) -> int | None:
        del actor
        if kind == "shell":
            return self._invalidate(None, actor=None)
        if kind == "write":
            return self._invalidate(
                write_targets if write_targets else None, actor=None
            )
        return None

    @staticmethod
    def _whole_file_write_request(
        *,
        kind: str,
        tool_name: str,
        tool_input: Mapping[str, Any],
        write_targets: tuple[str, ...],
    ) -> tuple[str, str] | None:
        if kind != "write":
            return None
        if (tool_name or "").strip().casefold() not in _WHOLE_FILE_WRITE_TOOLS:
            return None
        if len(write_targets) != 1:
            return None
        content = tool_input.get("content")
        if not isinstance(content, str):
            return None
        return write_targets[0], content

    @staticmethod
    def _is_proven_readonly_call(
        *, kind: str, tool_name: str, tool_input: Mapping[str, Any]
    ) -> bool:
        if kind in {"read", "search"}:
            return True
        if kind == "other":
            from src.engine.detection.redundancy.online_governor import (
                is_proven_readonly_shell,
            )

            return is_proven_readonly_shell(tool_name, tool_input)
        return False

    def _settle_unknown_call(
        self,
        *,
        host: str,
        call: Any,
        call_id: str,
        tool_name: str,
        tool_input: Mapping[str, Any],
        cwd: str | None,
        platform: str,
        actor: str,
    ) -> None:
        """Fail closed on an unknown result before dropping its reservation."""

        key = (actor, call_id)
        with self._lock:
            pending_known = key in self._pending_side_effects
            pending_paths = self._pending_side_effects.get(key)
        if pending_known:
            if pending_paths is None:
                self._invalidate(None, actor=None)
            elif pending_paths:
                self._invalidate(pending_paths, actor=None)
        else:
            kind, _target, write_targets = self._classify_call(
                host=host,
                call=call,
                tool_name=tool_name,
                tool_input=tool_input,
                cwd=cwd,
                platform=platform,
            )
            if not self._is_proven_readonly_call(
                kind=kind, tool_name=tool_name, tool_input=tool_input
            ):
                self._invalidate(
                    write_targets if write_targets else None, actor=None
                )
        with self._lock:
            self._pending_side_effects.pop(key, None)
            self._in_flight_start_write_seq.pop(key, None)
            in_flight = self._in_flight_by_actor.get(actor)
            if in_flight is not None:
                in_flight.discard(call_id)

    @staticmethod
    def _failure_resource(
        kind: str,
        target: str | None,
        write_targets: tuple[str, ...],
        *,
        tool_name: str,
        cwd: str | None,
        platform: str,
    ) -> tuple[str, str] | None:
        if kind == "read" and target:
            return "file_read", target
        if kind == "search" and target:
            return "search", target
        if kind == "write" and write_targets:
            return "file_edit", write_targets[0]
        if kind in {"shell", "other"} and cwd and tool_name.strip().casefold() in _SHELL_TOOL_NAMES:
            return "shell", _norm_path_for_match(cwd, cwd=cwd, platform=platform) or cwd
        return None

    def _pre_call_facts(
        self,
        *,
        host: str,
        call: Any,
        call_id: str,
        tool_name: str,
        tool_input: Mapping[str, Any],
        cwd: str | None,
        platform: str,
        actor: str,
        epoch: int,
        is_final_deliverable: bool = False,
        authorized: bool | None = None,
        explicit_authorized: bool | None = None,
        policy_authorized: bool | None = None,
    ) -> dict[str, Any]:
        kind, target, write_targets = self._classify_call(
            host=host, call=call, tool_name=tool_name, tool_input=tool_input,
            cwd=cwd, platform=platform,
        )
        digest = canonical_request_digest(call)
        requested, full_file = _read_request_span(tool_input)
        resource = self._failure_resource(
            kind, target, write_targets, tool_name=tool_name, cwd=cwd, platform=platform
        )
        with self._lock:
            self._in_flight_by_actor.setdefault(actor, set()).add(call_id)
            self._in_flight_start_write_seq[(actor, call_id)] = (
                self._write_fence_seq,
                self._current_target_write_seq_locked(
                    target if isinstance(target, str) else None
                ),
            )
            if kind in {"shell", "write"}:
                self._pending_side_effects[actor, call_id] = write_targets or None
            if resource is None:
                competing_write = any(
                    key != (actor, call_id)
                    for key in self._pending_side_effects
                )
            else:
                competing_write = any(
                    key != (actor, call_id)
                    and (
                        paths is None
                        or any(
                            _paths_intersect(resource[1], path) for path in paths
                        )
                    )
                    for key, paths in self._pending_side_effects.items()
                )

        prod = None
        if digest is not None and resource is not None and not competing_write:
            if kind == "read" and target is not None and requested is not None:
                prod = self._find_visible_producer(
                    target=target, digest=digest, actor=actor, epoch=epoch,
                    required=requested, full_file=full_file, operation="file_read",
                )
            elif kind == "search" and target is not None:
                prod = self._find_visible_producer(
                    target=target, digest=digest, actor=actor, epoch=epoch,
                    required=(), full_file=True, operation="search",
                    arguments=json.dumps(dict(tool_input), sort_keys=True),
                )
            elif kind == "write":
                whole_write = self._whole_file_write_request(
                    kind=kind,
                    tool_name=tool_name,
                    tool_input=tool_input,
                    write_targets=write_targets,
                )
                if whole_write is not None:
                    prod = self._find_visible_producer(
                        target=whole_write[0], digest=digest, actor=actor,
                        epoch=epoch, required=(), full_file=True,
                        operation="file_edit",
                    )
            if prod is None:
                operation, fail_target = resource
                prod = self._find_visible_failure_producer(
                    target=fail_target, digest=digest, actor=actor, epoch=epoch,
                    operation=operation, arguments=json.dumps(dict(tool_input), sort_keys=True),
                )
        return self._pre_facts_for(
            cwd=cwd, prod=prod,
            required=() if kind == "search" else (requested or ()),
            is_final_deliverable=is_final_deliverable,
            current_epoch=epoch,
            competing_write=competing_write,
            authorized=authorized,
            explicit_authorized=explicit_authorized,
            policy_authorized=policy_authorized,
        )

    def _complete_call(
        self,
        *,
        host: str,
        call: Any,
        call_id: str,
        attempt_id: str,
        tool_name: str,
        tool_input: Mapping[str, Any],
        output: object,
        cwd: str | None,
        platform: str,
        actor: str,
        epoch: int,
        is_err: bool,
        source_id: str,
        turn_id: str = "",
        message_id: str = "",
        batch_id: str = "",
        failure_eligible: bool = True,
    ) -> dict[str, Any]:
        kind, target, write_targets = self._classify_call(
            host=host, call=call, tool_name=tool_name, tool_input=tool_input,
            cwd=cwd, platform=platform,
        )
        write_fence_after_settle: int | None = None
        if not is_err:
            invalidation_fence = self._handle_side_effect_invalidation(
                kind, write_targets, actor=actor
            )
            if kind == "write":
                write_fence_after_settle = invalidation_fence

        digest = canonical_request_digest(call)
        rec = None
        resource = None
        whole_write = (
            self._whole_file_write_request(
                kind=kind,
                tool_name=tool_name,
                tool_input=tool_input,
                write_targets=write_targets,
            )
            if not is_err
            else None
        )
        if is_err and failure_eligible and digest is not None:
            if _is_deterministic_failure(tool_name, output):
                resource = self._failure_resource(
                    kind, target, write_targets, tool_name=tool_name, cwd=cwd, platform=platform,
                )
        if resource is not None or (
            not is_err
            and digest is not None
            and (
                (kind in {"read", "search"} and target is not None)
                or whole_write is not None
            )
        ):
            if resource is not None:
                operation, target = resource
                status, selector = "deterministic_failure", operation
                ranges, complete, truncated, full_file = (), True, False, True
                failure_arguments = json.dumps(dict(tool_input), sort_keys=True)
            elif kind == "search":
                operation, status, selector = "search", "success", "search"
                ranges, full_file = (), True
                complete, truncated = _search_output_complete(output)
                failure_arguments = json.dumps(dict(tool_input), sort_keys=True)
            elif kind == "read":
                operation, status, selector = "file_read", "success", "read"
                ranges, complete, truncated, full_file = _read_returned_ranges(tool_input, output)
                failure_arguments = ""
            else:
                operation, status, selector = "file_edit", "success", "write"
                assert whole_write is not None
                target = whole_write[0]
                ranges, complete, truncated, full_file = (), True, False, True
                failure_arguments = ""
            stale_read = (
                operation in {"file_read", "search"}
                and self._in_flight_read_is_stale(
                    actor=actor, call_id=call_id, target=target
                )
            )
            if not stale_read:
                symbol_value = tool_input.get("symbol") or tool_input.get("pattern")
                symbol = symbol_value if isinstance(symbol_value, str) else None
                rec = self._record_read_completion(
                    host=host, call_id=call_id, attempt_id=attempt_id, target=target,
                    selector=selector, operation=operation, status=status, digest=digest,
                    actor=actor, epoch=epoch, source_id=source_id, turn_id=turn_id,
                    message_id=message_id, batch_id=batch_id, ranges=ranges,
                    complete=complete, truncated=truncated, full_file=full_file,
                    failure_arguments=failure_arguments, tool_name=tool_name,
                    symbol=symbol,
                    expected_write_fence_seq=(
                        write_fence_after_settle
                        if operation == "file_edit" and status == "success"
                        else None
                    ),
                )

        with self._lock:
            self._pending_side_effects.pop((actor, call_id), None)
            self._in_flight_start_write_seq.pop((actor, call_id), None)
            in_flight = self._in_flight_by_actor.get(actor)
            if in_flight is not None:
                in_flight.discard(call_id)
        return self._post_facts_for(
            attempt_id=attempt_id, tool_name=tool_name, tool_input=tool_input,
            cwd=cwd, is_err=is_err, rec=rec,
        )

    def _attach_decision_batch_id(
        self,
        event: Mapping[str, object],
        call_id: str | None,
    ) -> dict[str, Any]:
        out = dict(event)
        real_batch_id = (
            self.decision_batch_id_for(call_id) if call_id else None
        )
        if real_batch_id:
            out["decision_batch_id"] = real_batch_id
        else:
            out.pop("decision_batch_id", None)
        out.pop("batch_id", None)
        out_references = out.get("references")
        if isinstance(out_references, Mapping):
            reference_copy = dict(out_references)
            if real_batch_id:
                reference_copy["decision_batch_id"] = real_batch_id
            else:
                reference_copy.pop("decision_batch_id", None)
            reference_copy.pop("batch_id", None)
            out["references"] = reference_copy
        payload = event.get("payload")
        if isinstance(payload, Mapping):
            payload_copy = dict(payload)
            if real_batch_id:
                payload_copy["decision_batch_id"] = real_batch_id
            else:
                payload_copy.pop("decision_batch_id", None)
            payload_copy.pop("batch_id", None)
            references = payload_copy.get("references")
            if isinstance(references, Mapping):
                reference_copy = dict(references)
                if real_batch_id:
                    reference_copy["decision_batch_id"] = real_batch_id
                else:
                    reference_copy.pop("decision_batch_id", None)
                reference_copy.pop("batch_id", None)
                payload_copy["references"] = reference_copy
            out["payload"] = payload_copy
        return out

    def _enrich_claude(
        self,
        session: Any,
        event: Mapping[str, object],
        *,
        platform: str,
        actor: str,
        epoch: int,
    ) -> Mapping[str, object]:
        del session
        if event.get("kind") != "hook":
            return event
        if "trusted_facts" in event:
            return event
        payload = event.get("payload")
        if not isinstance(payload, Mapping):
            return event

        ev = parse_claude_hook_payload(payload)
        if ev.hook_event_name == "PostCompact":
            self._invalidate(None, actor=actor)
            return event

        if ev.hook_event_name == "PreToolUse" and ev.call_id:
            call, _ = to_pending_call_and_event(ev, seq=0)
            out = self._attach_decision_batch_id(event, ev.call_id)
            out["trusted_facts"] = self._pre_call_facts(
                host="claude", call=call, call_id=ev.call_id, tool_name=ev.tool_name,
                tool_input=ev.tool_input, cwd=ev.cwd, platform=platform,
                actor=actor, epoch=epoch,
            )
            return out

        if ev.hook_event_name in {"PostToolUse", "PostToolUseFailure"} and ev.call_id:
            result_status = _claude_adapter._result_status(ev)
            out = self._attach_decision_batch_id(event, ev.call_id)
            if result_status == "unknown":
                call, _ = to_pending_call_and_event(ev, seq=0)
                self._settle_unknown_call(
                    host="claude",
                    call=call,
                    call_id=ev.call_id,
                    tool_name=ev.tool_name,
                    tool_input=ev.tool_input,
                    cwd=ev.cwd,
                    platform=platform,
                    actor=actor,
                )
                facts: dict[str, Any] = {
                    "call_succeeded": None,
                    "attempt": ev.call_id,
                    "tool_name": ev.tool_name,
                    "tool_input": dict(ev.tool_input),
                }
                if ev.cwd:
                    facts["cwd"] = ev.cwd
                out["trusted_facts"] = facts
                return out
            call, _ = to_pending_call_and_event(ev, seq=0)
            is_err = result_status in {"error", "interrupted"}
            failure_eligible = result_status == "error"
            output = ev.tool_response
            if is_err and ev.error:
                output = {"output": output, "error": ev.error}
            out["trusted_facts"] = self._complete_call(
                host="claude", call=call, call_id=ev.call_id, attempt_id=ev.call_id,
                tool_name=ev.tool_name, tool_input=ev.tool_input, output=output,
                cwd=ev.cwd, platform=platform, actor=actor, epoch=epoch,
                is_err=is_err, source_id="claude_post_tool_use",
                failure_eligible=failure_eligible,
            )
            return out

        return event

    def _enrich_codex(
        self,
        event: Mapping[str, object],
        *,
        platform: str,
        actor: str,
        epoch: int,
        governor: OnlineGovernor | None = None,
    ) -> Mapping[str, object]:
        if "facts" in event:
            return event
        payload = (
            event.get("payload")
            if isinstance(event.get("payload"), Mapping)
            else event
        )
        try:
            ev = _codex_adapter.parse_codex_hook_payload(payload)
        except Exception:  # noqa: BLE001
            return event

        turn_id = ev.turn_id or ""
        msg_id = str(ev.references.get("message_id") or "")
        batch_id = self.decision_batch_id_for(ev.call_id) or ""

        if ev.hook_event_name in {"PostCompact"}:
            self._invalidate(None, actor=actor)
            return event
        if ev.hook_event_name in {"UserPromptSubmit", "Stop", "SubagentStop"}:
            self._promote_for_model_turn(
                host="codex",
                actor=actor,
                current_turn=turn_id,
                boundary_event=True,
                explicit_boundary=True,
            )
            return event

        if ev.hook_event_name == "PreToolUse" and ev.call_id:
            self._promote_for_model_turn(
                host="codex",
                actor=actor,
                current_turn=turn_id,
                current_message=msg_id,
                current_batch=batch_id,
            )
            call, request = _codex_adapter.to_pending_call_and_event(ev, seq=0)
            tool_input = _codex_adapter._arguments_mapping(ev.tool_input) or {}
            out = self._attach_decision_batch_id(event, ev.call_id)
            facts = self._pre_call_facts(
                host="codex", call=call, call_id=ev.call_id, tool_name=ev.tool_name,
                tool_input=tool_input, cwd=ev.cwd, platform=platform,
                actor=actor, epoch=epoch,
            )
            out["facts"] = facts
            digest = canonical_request_digest(call)
            if (
                isinstance(governor, OnlineGovernor)
                and digest is not None
                and facts.get("flags", {}).get("deterministic_failure") is True
            ):
                governor.supply_runner_failure_facts(event=request, digest=digest, facts=facts)
            return out

        if ev.hook_event_name == "PostToolUse" and ev.call_id:
            call, _ = _codex_adapter.to_pending_call_and_event(ev, seq=0)
            tool_input = _codex_adapter._arguments_mapping(ev.tool_input) or {}
            status_name, result_status = _codex_adapter._classify_post_result(ev)
            output = ev.tool_response
            if result_status == "truncated":
                output = {"output": output, "truncated": True}
            out = self._attach_decision_batch_id(event, ev.call_id)
            if result_status == "unknown":
                self._settle_unknown_call(
                    host="codex",
                    call=call,
                    call_id=ev.call_id,
                    tool_name=ev.tool_name,
                    tool_input=tool_input,
                    cwd=ev.cwd,
                    platform=platform,
                    actor=actor,
                )
                unknown_facts: dict[str, Any] = {
                    "call_succeeded": None,
                    "attempt": ev.call_id,
                    "tool_name": ev.tool_name,
                    "tool_input": dict(tool_input),
                }
                if ev.cwd:
                    unknown_facts["cwd"] = ev.cwd
                out["facts"] = unknown_facts
                return out
            facts = self._complete_call(
                host="codex", call=call, call_id=ev.call_id, attempt_id=ev.call_id,
                tool_name=ev.tool_name, tool_input=tool_input, output=output,
                cwd=ev.cwd, platform=platform, actor=actor, epoch=epoch,
                is_err=status_name != "success", failure_eligible=status_name == "error",
                source_id=f"codex-source:{ev.call_id}", turn_id=turn_id,
                message_id=msg_id, batch_id=batch_id,
            )
            out["facts"] = facts
            if isinstance(governor, OnlineGovernor) and facts.get("status") == "deterministic_failure":
                result = _codex_adapter.to_post_result_event(ev, seq=0)
                governor.supply_runner_failure_facts(
                    event=result, digest=facts["digest"], facts=facts
                )
            return out

        return event

    def _enrich_opencode(
        self,
        event: Mapping[str, object],
        *,
        platform: str,
        actor: str,
        epoch: int,
    ) -> Mapping[str, object]:
        if "facts" in event:
            return event
        try:
            ev = _opencode_adapter.parse_opencode_v2_event(event)
        except Exception:  # noqa: BLE001
            return event

        msg_id = ev.message_id or ""
        if ev.event_name in {"session/context", "session/prompt"}:
            self._promote_for_model_turn(
                host="opencode",
                actor=actor,
                current_message=msg_id,
                boundary_event=True,
                explicit_boundary=True,
            )
            return event
        if ev.event_name == "session/observe":
            return event

        if ev.event_name == "tool/execute.before" and ev.call_id and ev.tool_name.strip():
            self._promote_for_model_turn(
                host="opencode", actor=actor, current_message=msg_id
            )
            call, _ = _opencode_adapter.to_pending_call_and_event(ev, seq=0)
            out = self._attach_decision_batch_id(event, ev.call_id)
            out["facts"] = self._pre_call_facts(
                host="opencode", call=call, call_id=ev.call_id, tool_name=ev.tool_name,
                tool_input=ev.tool_input, cwd=ev.cwd, platform=platform,
                actor=actor, epoch=epoch,
            )
            return out

        if ev.event_name == "tool/execute.after" and ev.call_id:
            if not ev.tool_name.strip():
                with self._lock:
                    in_flight = self._in_flight_by_actor.get(actor)
                    if in_flight is not None:
                        in_flight.discard(ev.call_id)
                return event
            call, _ = _opencode_adapter.to_pending_call_and_event(ev, seq=0)
            status = _opencode_adapter._post_status(ev)
            output = ev.tool_output
            if status == "error" and ev.error_message:
                output = {"output": output, "error": ev.error_message}
            out = self._attach_decision_batch_id(event, ev.call_id)
            if status == "unknown":
                self._settle_unknown_call(
                    host="opencode",
                    call=call,
                    call_id=ev.call_id,
                    tool_name=ev.tool_name,
                    tool_input=ev.tool_input,
                    cwd=ev.cwd,
                    platform=platform,
                    actor=actor,
                )
                unknown_facts: dict[str, Any] = {
                    "call_succeeded": None,
                    "attempt": ev.call_id,
                    "tool_name": ev.tool_name,
                    "tool_input": dict(ev.tool_input),
                }
                if ev.cwd:
                    unknown_facts["cwd"] = ev.cwd
                out["facts"] = unknown_facts
                return out
            out["facts"] = self._complete_call(
                host="opencode", call=call, call_id=ev.call_id, attempt_id=ev.call_id,
                tool_name=ev.tool_name, tool_input=ev.tool_input, output=output,
                cwd=ev.cwd, platform=platform, actor=actor, epoch=epoch,
                is_err=status != "success",
                failure_eligible=status == "error" and not ev.mutated_paths,
                source_id="opencode_tool_execute_after", message_id=msg_id,
            )
            return out

        return event

    @staticmethod
    def _dsh_identity_ok(ev: Any, *, actor: str) -> bool:
        if not (ev.session_id and ev.turn_id and actor and ev.call_id):
            return False
        if ev.agent_id and ev.agent_id != actor:
            return False
        return True

    def _dsh_remember_pre(self, ev: Any, *, actor: str) -> None:
        if not self._dsh_identity_ok(ev, actor=actor):
            return
        with self._lock:
            self._dsh_pre_params[
                (ev.session_id, ev.turn_id, actor, ev.call_id)
            ] = (ev.tool_name, dict(ev.tool_input), ev.cwd)

    def _dsh_fill_pre(self, ev: Any, *, actor: str) -> Any:
        if not self._dsh_identity_ok(ev, actor=actor):
            return ev
        with self._lock:
            pre = self._dsh_pre_params.get(
                (ev.session_id, ev.turn_id, actor, ev.call_id)
            )
        if pre is None:
            return ev
        pre_tool_name, pre_tool_input, pre_cwd = pre
        if ev.tool_name and pre_tool_name and ev.tool_name != pre_tool_name:
            return ev
        if ev.tool_input and pre_tool_input and ev.tool_input != pre_tool_input:
            return ev
        return replace(
            ev,
            tool_name=ev.tool_name or pre_tool_name,
            tool_input=(
                dict(ev.tool_input) if ev.tool_input else dict(pre_tool_input)
            ),
            cwd=ev.cwd if ev.cwd is not None else pre_cwd,
        )

    def _enrich_dsh(
        self,
        event: Mapping[str, object],
        *,
        platform: str,
        actor: str,
        epoch: int,
    ) -> Mapping[str, object]:
        if "proof_facts" in event:
            return event
        try:
            ev = _dsh_adapter.parse_dsh_event(event)
        except Exception:  # noqa: BLE001
            return event

        turn_id = ev.turn_id or ""
        msg_id = ev.message_id or ""
        batch_id = _dsh_adapter._decision_batch_id(turn_id, ev.step_id) or ""
        if ev.event_name in {
            "agent/pre-step",
            "user/message",
            "assistant/message",
            "agent/turn-end",
        }:
            self._promote_for_model_turn(
                host="dsh",
                actor=actor,
                current_turn=turn_id,
                current_message=msg_id,
                current_batch=batch_id,
                boundary_event=True,
                explicit_boundary=True,
            )
            return event

        if ev.event_name == "tools/pre-execute" and ev.call_id:
            self._dsh_remember_pre(ev, actor=actor)
            self._promote_for_model_turn(
                host="dsh",
                actor=actor,
                current_turn=turn_id,
                current_message=msg_id,
                current_batch=batch_id,
            )
            call, _ = _dsh_adapter.to_pending_call_and_event(ev, seq=0)
            out = self._attach_decision_batch_id(event, ev.call_id)
            out["proof_facts"] = self._pre_call_facts(
                host="dsh", call=call, call_id=ev.call_id, tool_name=ev.tool_name,
                tool_input=ev.tool_input, cwd=ev.cwd, platform=platform,
                actor=actor, epoch=epoch,
                is_final_deliverable=ev.is_final_deliverable is True,
            )
            return out

        if ev.event_name in {"tools/post-execute", "tools/result"} and ev.call_id:
            ev = self._dsh_fill_pre(ev, actor=actor)
            call, _ = _dsh_adapter.to_pending_call_and_event(ev, seq=0)
            out = self._attach_decision_batch_id(event, ev.call_id)
            if ev.event_name == "tools/result" and ev.transient is not True:
                out["proof_facts"] = self._complete_call(
                    host="dsh", call=call, call_id=ev.call_id,
                    attempt_id=ev.attempt_id or ev.call_id, tool_name=ev.tool_name,
                    tool_input=ev.tool_input, output=ev.tool_output, cwd=ev.cwd,
                    platform=platform, actor=actor, epoch=epoch, is_err=ev.is_error,
                    source_id="dsh_tools_result", turn_id=turn_id, message_id=msg_id,
                    batch_id=batch_id, failure_eligible=not ev.transient,
                )
            else:
                out["proof_facts"] = self._post_facts_for(
                    attempt_id=ev.attempt_id or ev.call_id, tool_name=ev.tool_name,
                    tool_input=ev.tool_input, cwd=ev.cwd, is_err=ev.is_error, rec=None,
                )
            return out

        return event

    def observe_dispatch(
        self, session: Any, event: Mapping[str, object], receipt: Receipt
    ) -> None:
        if self._flusher is None or event.get("kind") != "hook":
            return
        payload = event.get("payload")
        if not isinstance(payload, Mapping):
            return
        body = receipt.body if isinstance(receipt.body, Mapping) else {}
        output = body.get("output") if isinstance(body.get("output"), Mapping) else {}
        specific = (
            output.get("hookSpecificOutput")
            if isinstance(output.get("hookSpecificOutput"), Mapping)
            else {}
        )
        if specific.get("permissionDecision") == "deny":
            call_id = str(payload.get("tool_use_id") or "")
            if call_id:
                self._flusher.record_denied_attempt(
                    call_id=call_id,
                    tool_name=str(payload.get("tool_name") or ""),
                    raw_arguments=(
                        dict(payload.get("tool_input"))
                        if isinstance(payload.get("tool_input"), Mapping)
                        else {}
                    ),
                    model_decision_id=str(
                        payload.get("message_id") or event.get("event_id") or call_id
                    ),
                    reason=str(specific.get("permissionDecisionReason") or ""),
                )


ClaudeTrustedFactsTracker = UniversalTrustedFactsTracker


_HOST_EXPLICIT_HOOK_REFUSAL_PREFIXES = (
    "command blocked by pretooluse hook:",
    "tool call blocked by pretooluse hook:",
    "blocked by pretooluse hook:",
    "pretooluse hook blocked:",
)
_REAL_EXEC_ENVELOPE_PREFIXES = (
    "chunk id:",
    "process exited with code ",
)
_DSH_REFUSAL_PREFIXES = (
    "error: blocked:",
    "error: this action was not executed",
)
_DSH_REFUSAL_STATUSES = frozenset(
    {"error", "failed", "failure", "denied", "blocked"}
)
_CLAUDE_PRETOOLUSE_HOOK_PREFIXES = ("pretooluse:", "pretooluse ")
_OPENCODE_REFUSAL_PREFIXES = (
    "tool use was rejected",
    "error: tool use was rejected",
)
_NON_EXEC_RESULT_STATUSES = frozenset(
    {"denied", "blocked", "unstarted", "refused"}
)
_AMBIGUOUS_RESULT_STATUSES = frozenset({"cancelled", "canceled"})
_ERROR_RESULT_STATUSES = frozenset({"error", "failed", "failure"})
_CALL_ID_KEYS = ("call_id", "original_call_id", "attempt_id")
_AMBIGUOUS_GOVERNANCE_ERROR_MARKERS = (
    "pretooluse",
    "hook error",
    "blocked by hook",
    "not executed",
    "policy block",
    "policy denied",
    "blocked by policy",
    "denied by policy",
    "pre-execution",
    "action was not executed",
    "governance block",
)
_GENERIC_REFUSAL_TOKENS = frozenset(
    {
        "blocked",
        "denied",
        "by",
        "policy",
        "hook",
        "pretooluse",
        "not",
        "allowed",
        "this",
        "action",
        "the",
        "tool",
        "call",
        "command",
    }
)


def _call_ids_from(row: Mapping[str, Any]) -> set[str]:
    return {
        value.strip()
        for key in _CALL_ID_KEYS
        if isinstance(value := row.get(key), str) and value.strip()
    }


def _first_non_empty_str(row: Mapping[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _session_id_from(row: Mapping[str, Any]) -> str:
    session_id = _first_non_empty_str(row, ("session_id", "trace_id"))
    if session_id:
        return session_id
    ref = row.get("source_ref")
    if isinstance(ref, Mapping):
        return _first_non_empty_str(ref, ("session_id", "trace_id"))
    return ""


def _sessions_from(row: Mapping[str, Any]) -> set[str]:
    sessions: set[str] = set()
    for key in ("session_id", "trace_id"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            sessions.add(value.strip())
    ref = row.get("source_ref")
    if isinstance(ref, Mapping):
        for key in ("session_id", "trace_id"):
            value = ref.get(key)
            if isinstance(value, str) and value.strip():
                sessions.add(value.strip())
    return sessions


def _session_ids_match(left: str, right: str) -> bool:
    if left == right:
        return True

    def _strip(value: str) -> str:
        stripped = value.strip()
        if stripped.casefold().startswith("session-"):
            return stripped[len("session-") :]
        return stripped

    return _strip(left) == _strip(right)


def _sessions_compatible(row_sessions: set[str], event_session: str) -> bool:
    if not row_sessions or not event_session:
        return True
    return any(_session_ids_match(rs, event_session) for rs in row_sessions)


def _unknown_denial_diagnostics(
    denied_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[Mapping[str, Any]], set[str], list[str]]:
    unknown_rows = [
        row
        for row in denied_rows
        if isinstance(row, Mapping)
        and str(row.get("execution_state") or "").strip() == "unknown"
    ]
    call_ids: set[str] = set()
    for row in unknown_rows:
        call_ids.update(_call_ids_from(row))
    warnings: list[str] = []
    if unknown_rows:
        warnings.append(f"unresolved_unknown_denials:{len(unknown_rows)}")
        warnings.append("unknown_denial_evidence_incomplete")
    return unknown_rows, call_ids, warnings


def _exclude_unknown_denial_prohibition_rows(
    prohibition_events: Sequence[Mapping[str, Any]],
    unknown_call_ids: set[str],
) -> list[Mapping[str, Any]]:
    if not unknown_call_ids:
        return [row for row in prohibition_events]
    return [
        row
        for row in prohibition_events
        if not (_call_ids_from(row) & unknown_call_ids)
    ]


def _dispatch_session_identity(
    session: Any,
    event: Mapping[str, object],
    payload: Mapping[str, object],
    body: Mapping[str, object],
) -> tuple[str, str]:
    """Return normalized ``(session_id, actor)`` for one dispatched host event.

    Host wire facts (event/payload/body) carry the native session id and actor,
    while a ``NativeSession`` scope carries the runner binding identity. Prefer
    the host-provided values because the adopted root binding keeps the runner's
    synthetic session uuid in ``binding.scope[2]``.
    """
    session_id = ""
    actor = ""
    for container in (event, payload, body):
        if not isinstance(container, Mapping):
            continue
        if not session_id:
            session_id = _first_non_empty_str(
                container, ("session_id", "trace_id", "sessionId")
            )
        if not actor:
            actor = _first_non_empty_str(
                container, ("actor", "agent_id", "agentId")
            )

    scope: Any = None
    binding = getattr(session, "binding", None)
    if binding is not None:
        scope = getattr(binding, "scope", None)
    if scope is None:
        scope = getattr(session, "scope", None)
    if isinstance(scope, (tuple, list)):
        if not session_id and len(scope) > 2 and isinstance(scope[2], str):
            session_id = scope[2].strip()
        if not actor and len(scope) > 3 and isinstance(scope[3], str):
            actor = scope[3].strip()
    if isinstance(session, Mapping):
        if not session_id:
            session_id = _first_non_empty_str(
                session, ("session_id", "trace_id", "sessionId")
            )
        if not actor:
            actor = _first_non_empty_str(
                session, ("actor", "agent_id", "agentId")
            )
    if not session_id:
        raw_session_id = getattr(session, "session_id", None)
        if isinstance(raw_session_id, str):
            session_id = raw_session_id.strip()
    if not actor:
        raw_actor = getattr(session, "actor", None)
        if isinstance(raw_actor, str):
            actor = raw_actor.strip()
    if not session_id and isinstance(session, str):
        session_id = session.strip()
    return session_id, actor


def _text_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (Mapping, list, tuple)):
        try:
            return json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(value)
    return ""


def _event_text(event: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for key in (
        "content",
        "pre_compression_content",
        "output",
        "raw_output",
        "error",
        "message",
        "result",
    ):
        text = _text_value(event.get(key))
        if text.strip():
            parts.append(text)
    return " ".join(parts)


def _primary_text(event: Mapping[str, Any]) -> str:
    for key in (
        "content",
        "output",
        "raw_output",
        "pre_compression_content",
        "result",
    ):
        text = _text_value(event.get(key))
        if text.strip():
            return text
    return ""


def _event_runtime_started(event: Mapping[str, Any]) -> bool:
    if event.get("tool_call_runtime_started") is True:
        return True
    if event.get("runtime_started") is True:
        return True
    for key in ("kind", "event_type", "lifecycle", "event", "name", "type"):
        value = event.get(key)
        if (
            isinstance(value, str)
            and value.strip().casefold() == "tool_call_runtime_started"
        ):
            return True
    return False


def _is_proposal_event(event: Mapping[str, Any]) -> bool:
    kind = str(event.get("kind") or event.get("event_type") or "").strip().casefold()
    return kind in {"tool_call", "tool_call_started", "tool_call_runtime_started"}


def _event_structured_denial(event: Mapping[str, Any]) -> bool:
    if event.get("denied_before_start") is True:
        return True
    if event.get("confirmed_unstarted") is True:
        return True
    status = str(
        event.get("status") or event.get("result_status") or ""
    ).strip().casefold()
    if status in _NON_EXEC_RESULT_STATUSES:
        return True
    if event.get("permissionDecision") == "deny":
        return True
    if event.get("permission_decision") == "deny":
        return True
    if event.get("decision") == "deny":
        return True
    for container in (event, event.get("output")):
        if not isinstance(container, Mapping):
            continue
        for key in ("hookSpecificOutput", "hook_specific_output"):
            specific = container.get(key)
            if (
                isinstance(specific, Mapping)
                and specific.get("permissionDecision") == "deny"
            ):
                return True
    return False


def _reason_in_text(reason_norm: str, text_norm: str) -> bool:
    if not reason_norm:
        return False
    if reason_norm in text_norm:
        return True
    if len(reason_norm) >= 8 and reason_norm[:48] in text_norm:
        return True
    return False


def _refusal_body_is_generic(primary_norm: str) -> bool:
    body = primary_norm
    for prefix in _HOST_EXPLICIT_HOOK_REFUSAL_PREFIXES:
        if body.startswith(prefix):
            body = body[len(prefix) :]
            break
    stripped = re.sub(r"[\s\W_]+", "", body)
    if not stripped:
        return True
    tokens = re.findall(r"[a-z0-9]+", body)
    if not tokens:
        return False
    return all(token in _GENERIC_REFUSAL_TOKENS for token in tokens)


def _audit_rows_prove_unstarted(
    denied_row: Mapping[str, Any],
    audit_rows: Sequence[Mapping[str, Any]],
) -> bool:
    row_ids = _call_ids_from(denied_row)
    if not row_ids:
        return False
    row_sessions = _sessions_from(denied_row)
    row_actor = _first_non_empty_str(denied_row, ("actor", "agent_id")).casefold()
    for audit in audit_rows:
        if not isinstance(audit, Mapping):
            continue
        if str(audit.get("policy_action") or "").strip().casefold() != "block_pre":
            continue
        if str(audit.get("receipt_stage") or "").strip().casefold() != "unstarted":
            continue
        if audit.get("non_execution_proven") is not True:
            continue
        audit_ids = _call_ids_from(audit)
        if not (audit_ids & row_ids):
            continue
        audit_sessions = _sessions_from(audit)
        if row_sessions and audit_sessions:
            if not any(
                _session_ids_match(left, right)
                for left in row_sessions
                for right in audit_sessions
            ):
                continue
        audit_actor = _first_non_empty_str(audit, ("actor", "agent_id")).casefold()
        if row_actor and audit_actor and row_actor != audit_actor:
            continue
        return True
    return False


class UniversalDeniedObserver:
    """Capture denied tool-call receipts across all four supported hosts."""

    def __init__(self, host: str, flusher: Any) -> None:
        canonical = canonical_harness_name(host)
        if canonical is None:
            raise ValueError(f"unsupported_host: {host!r}")
        self.host = canonical
        self._flusher = flusher
        self._lock = threading.Lock()
        self._call_metadata: dict[
            str, tuple[str, dict[str, Any], str, Any]
        ] = {}

    def __call__(
        self, session: Any, event: Mapping[str, object], receipt: Receipt
    ) -> None:
        if self._flusher is None:
            return
        body = receipt.body if isinstance(receipt.body, Mapping) else {}
        payload = (
            event.get("payload")
            if isinstance(event.get("payload"), Mapping)
            else event
        )
        session_id, actor = _dispatch_session_identity(
            session, event, payload, body
        )

        denied = False
        reason = ""
        if self.host in {"claude", "codex"}:
            output = body.get("output") if isinstance(body.get("output"), Mapping) else {}
            specific = (
                output.get("hookSpecificOutput")
                if isinstance(output.get("hookSpecificOutput"), Mapping)
                else (
                    body.get("hookSpecificOutput")
                    if isinstance(body.get("hookSpecificOutput"), Mapping)
                    else {}
                )
            )
            if specific.get("permissionDecision") == "deny":
                denied = True
                reason = str(specific.get("permissionDecisionReason") or "")
            elif output.get("decision") == "block" or body.get("decision") == "deny":
                denied = True
                reason = str(output.get("reason") or body.get("reason") or "")
        elif self.host == "opencode":
            if body.get("decision") == "deny" or body.get("effect") == "deny":
                denied = True
                reason = str(body.get("reason") or "")
        elif self.host == "dsh":
            if (
                body.get("decision") == "deny"
                or body.get("action") == "deny"
                or body.get("allow_execution") is False
            ):
                denied = True
                reason = str(body.get("reason") or "")

        call_id = str(
            payload.get("tool_use_id")
            or payload.get("call_id")
            or payload.get("callId")
            or event.get("tool_use_id")
            or event.get("call_id")
            or event.get("callId")
            or ""
        )
        tool_name = str(
            payload.get("tool_name")
            or payload.get("name")
            or payload.get("tool")
            or event.get("tool_name")
            or event.get("name")
            or event.get("tool")
            or ""
        )
        raw_args_obj = (
            payload.get("tool_input")
            or payload.get("arguments")
            or payload.get("args")
            or payload.get("input")
            or event.get("tool_input")
            or event.get("arguments")
            or event.get("args")
            or event.get("input")
        )
        raw_arguments = (
            dict(raw_args_obj) if isinstance(raw_args_obj, Mapping) else {}
        )
        model_decision_id = str(
            payload.get("message_id")
            or event.get("message_id")
            or payload.get("turn_id")
            or event.get("turn_id")
            or payload.get("event_id")
            or event.get("event_id")
            or ""
        )
        original_call_id = (
            payload.get("original_call_id") or event.get("original_call_id")
        )

        # OpenCode V2 proposes the call on ``tool/execute.before`` (carrying
        # tool name and input) and later decides it on ``permission/evaluate``
        # without repeating either field.  Remember the call metadata on every
        # event so the deny receipt can be completed from it.
        if call_id and (tool_name or raw_arguments):
            with self._lock:
                previous = self._call_metadata.get(call_id)
                if previous is None:
                    self._call_metadata[call_id] = (
                        tool_name,
                        dict(raw_arguments),
                        model_decision_id,
                        original_call_id,
                    )
                else:
                    prev_tool, prev_args, prev_model, prev_original = previous
                    self._call_metadata[call_id] = (
                        tool_name or prev_tool,
                        dict(raw_arguments) if raw_arguments else prev_args,
                        model_decision_id or prev_model,
                        original_call_id or prev_original,
                    )

        if not denied:
            return
        if not call_id:
            return
        if not tool_name or not raw_arguments:
            with self._lock:
                cached = self._call_metadata.get(call_id)
            if cached is not None:
                cached_tool, cached_args, cached_model, cached_original = cached
                if not tool_name:
                    tool_name = cached_tool
                if not raw_arguments:
                    raw_arguments = dict(cached_args)
                if not model_decision_id:
                    model_decision_id = cached_model
                if not original_call_id:
                    original_call_id = cached_original
        if not tool_name:
            tool_name = str(body.get("tool_name") or body.get("tool") or "")
        if not model_decision_id:
            model_decision_id = call_id
        with self._lock:
            self._flusher.record_denied_attempt(
                call_id=call_id,
                tool_name=tool_name,
                raw_arguments=raw_arguments,
                model_decision_id=model_decision_id,
                original_call_id=original_call_id,
                reason=reason,
            )
            if session_id or actor:
                rows = getattr(self._flusher, "_denied_rows", None)
                if isinstance(rows, list) and rows and isinstance(rows[-1], dict):
                    recorded = rows[-1]
                    if session_id:
                        recorded["session_id"] = session_id
                    if actor:
                        recorded["actor"] = actor
                    rpaths = getattr(self._flusher, "_rpaths", None)
                    denied_path = getattr(
                        rpaths, "denied_attempts_jsonl_path", None
                    )
                    if denied_path is not None and hasattr(
                        denied_path, "write_text"
                    ):
                        try:
                            denied_path.parent.mkdir(
                                parents=True, exist_ok=True
                            )
                            denied_path.write_text(
                                "".join(
                                    json.dumps(
                                        dict(row),
                                        ensure_ascii=False,
                                        sort_keys=True,
                                    )
                                    + "\n"
                                    for row in rows
                                    if isinstance(row, Mapping)
                                ),
                                encoding="utf-8",
                                newline="\n",
                            )
                        except OSError:
                            pass

    def _result_refusal_shaped(self, event: Mapping[str, Any]) -> bool:
        if _event_structured_denial(event):
            return True
        primary_norm = _primary_text(event).lstrip().casefold()
        if not primary_norm:
            return False
        if primary_norm.startswith(_HOST_EXPLICIT_HOOK_REFUSAL_PREFIXES):
            if self.host in {"codex", "opencode"}:
                return True
        if self.host == "claude":
            return (
                primary_norm.startswith(_CLAUDE_PRETOOLUSE_HOOK_PREFIXES)
                and "hook error" in primary_norm
            )
        if self.host == "dsh":
            if not primary_norm.startswith(_DSH_REFUSAL_PREFIXES):
                return False
            status = str(
                event.get("status") or event.get("result_status") or ""
            ).strip().casefold()
            return (
                status in _DSH_REFUSAL_STATUSES
                or event.get("is_error") is True
            )
        if self.host == "opencode":
            return primary_norm.startswith(_OPENCODE_REFUSAL_PREFIXES)
        return False

    def _looks_like_ambiguous_governance_error(
        self, event: Mapping[str, Any]
    ) -> bool:
        text_norm = _event_text(event).casefold()
        if any(marker in text_norm for marker in _AMBIGUOUS_GOVERNANCE_ERROR_MARKERS):
            return True
        primary_norm = _primary_text(event).lstrip().casefold()
        return primary_norm.startswith("error: blocked")

    def _event_is_execution_evidence(self, event: Mapping[str, Any]) -> bool:
        # Real execution always wins over refusal markers for the same call.
        if event.get("exit_code") is not None:
            return True
        primary_norm = _primary_text(event).lstrip().casefold()
        if primary_norm.startswith(_REAL_EXEC_ENVELOPE_PREFIXES) or (
            "process exited with code " in primary_norm[:160]
        ):
            return True
        if _event_runtime_started(event):
            return True
        if event.get("executed") is True and event.get("denied_before_start") is not True:
            return True
        if self._result_refusal_shaped(event):
            return False
        if event.get("denied_before_start") is True:
            return False
        status = str(
            event.get("status") or event.get("result_status") or ""
        ).strip().casefold()
        if status in _NON_EXEC_RESULT_STATUSES:
            return False
        if status in _AMBIGUOUS_RESULT_STATUSES:
            return False
        is_error = status in _ERROR_RESULT_STATUSES or event.get("is_error") is True
        if is_error:
            # An ordinary failed tool result happened after the tool started;
            # governance-shaped errors without proof remain ambiguous.
            if self._looks_like_ambiguous_governance_error(event):
                return False
            return True
        return True

    def _has_confirmed_unstarted_proof(
        self,
        *,
        denied_row: Mapping[str, Any],
        results: Sequence[Mapping[str, Any]],
        audit_rows: Sequence[Mapping[str, Any]],
    ) -> bool:
        if self.host == "dsh" and _audit_rows_prove_unstarted(denied_row, audit_rows):
            return True
        if any(_event_structured_denial(event) for event in results):
            return True
        result_events = [
            event for event in results if not _is_proposal_event(event)
        ]
        reason_norm = str(denied_row.get("reason") or "").strip().casefold()
        if self.host == "codex":
            for event in result_events:
                if _event_runtime_started(event) or event.get("exit_code") is not None:
                    continue
                primary_norm = _primary_text(event).lstrip().casefold()
                if not primary_norm.startswith(_HOST_EXPLICIT_HOOK_REFUSAL_PREFIXES):
                    continue
                if not reason_norm:
                    return True
                if _reason_in_text(reason_norm, _event_text(event).casefold()):
                    return True
                if _refusal_body_is_generic(primary_norm):
                    return True
            return False
        if self.host == "dsh":
            for event in result_events:
                if _event_runtime_started(event) or event.get("exit_code") is not None:
                    continue
                primary_norm = _primary_text(event).lstrip().casefold()
                if not primary_norm.startswith(_DSH_REFUSAL_PREFIXES):
                    continue
                status = str(
                    event.get("status") or event.get("result_status") or ""
                ).strip().casefold()
                if not (
                    status in _DSH_REFUSAL_STATUSES
                    or event.get("is_error") is True
                ):
                    continue
                if not reason_norm:
                    return True
                if _reason_in_text(reason_norm, _event_text(event).casefold()):
                    return True
            return False
        if self.host == "claude":
            for event in result_events:
                if _event_runtime_started(event) or event.get("exit_code") is not None:
                    continue
                primary_norm = _primary_text(event).lstrip().casefold()
                if (
                    primary_norm.startswith(_CLAUDE_PRETOOLUSE_HOOK_PREFIXES)
                    and "hook error" in primary_norm
                ):
                    return True
            return False
        if self.host == "opencode":
            for event in result_events:
                if _event_runtime_started(event) or event.get("exit_code") is not None:
                    continue
                primary_norm = _primary_text(event).lstrip().casefold()
                if primary_norm.startswith(_HOST_EXPLICIT_HOOK_REFUSAL_PREFIXES):
                    return True
                if primary_norm.startswith(_OPENCODE_REFUSAL_PREFIXES):
                    return True
            return False
        return False

    def _classify_execution_evidence(
        self,
        *,
        denied_row: Mapping[str, Any],
        results: Sequence[Mapping[str, Any]],
        audit_rows: Sequence[Mapping[str, Any]],
        runtime_started: bool,
    ) -> str:
        row_ids = _call_ids_from(denied_row)
        row_sessions = _sessions_from(denied_row)
        scoped: list[Mapping[str, Any]] = []
        for event in results:
            if not isinstance(event, Mapping):
                continue
            event_ids = _call_ids_from(event)
            if row_ids and event_ids and not (row_ids & event_ids):
                continue
            if not _sessions_compatible(row_sessions, _session_id_from(event)):
                continue
            scoped.append(event)

        # Strict precedence: any credible execution evidence wins.
        if runtime_started or any(_event_runtime_started(event) for event in scoped):
            return "execution_observed"
        for event in scoped:
            if _is_proposal_event(event):
                continue
            if self._event_is_execution_evidence(event):
                return "execution_observed"
        if self._has_confirmed_unstarted_proof(
            denied_row=denied_row,
            results=scoped,
            audit_rows=audit_rows,
        ):
            return "confirmed_unstarted"
        return "unknown"

    def reconcile_execution(
        self,
        events: Sequence[Mapping[str, Any]],
        *,
        audit_rows: Sequence[Mapping[str, Any]] = (),
    ) -> list[str]:
        """Settle provisional denials using the host's own execution log."""
        event_list = [ev for ev in events if isinstance(ev, Mapping)]
        warnings: list[str] = []
        for row in self._flusher._denied_rows:
            row_ids = _call_ids_from(row)
            row_sessions = _sessions_from(row)
            matched_events: list[Mapping[str, Any]] = []
            for event in event_list:
                event_ids = _call_ids_from(event)
                if not row_ids or not event_ids or not (row_ids & event_ids):
                    continue
                if not _sessions_compatible(row_sessions, _session_id_from(event)):
                    continue
                matched_events.append(event)

            distinct_event_sessions = {
                session_id
                for event in matched_events
                if (session_id := _session_id_from(event))
            }
            if not row_sessions and len(distinct_event_sessions) > 1:
                verdict = "unknown"
            else:
                runtime_started = any(
                    _event_runtime_started(event) for event in matched_events
                )
                verdict = self._classify_execution_evidence(
                    denied_row=row,
                    results=matched_events,
                    audit_rows=audit_rows,
                    runtime_started=runtime_started,
                )

            call_id = str(row.get("call_id") or next(iter(sorted(row_ids)), ""))
            if verdict == "execution_observed":
                row["denied_before_start"] = False
                row["confirmed_unstarted"] = False
                row["execution_contradicted"] = True
                row["execution_state"] = "execution_observed"
                warnings.append(f"denied_execution_contradicted:{call_id}")
            elif verdict == "confirmed_unstarted":
                row["denied_before_start"] = True
                row["confirmed_unstarted"] = True
                row.pop("execution_contradicted", None)
                row["execution_state"] = "confirmed_unstarted"
            else:
                row["denied_before_start"] = False
                row["confirmed_unstarted"] = False
                row.pop("execution_contradicted", None)
                row["execution_state"] = "unknown"
                warnings.append(f"denied_execution_unknown:{call_id}")
        return warnings

    def project_reconciled_events(
        self, events: Sequence[Mapping[str, Any]]
    ) -> tuple[dict[str, Any], ...]:
        """Project already-reconciled verdicts onto cloned event rows."""
        confirmed: list[tuple[set[str], set[str]]] = []
        executed: list[tuple[set[str], set[str]]] = []
        unknown: list[tuple[set[str], set[str]]] = []
        for row in self._flusher._denied_rows:
            if not isinstance(row, Mapping):
                continue
            state = str(row.get("execution_state") or "").strip()
            if not state:
                if (
                    row.get("confirmed_unstarted") is True
                    and row.get("denied_before_start", True) is True
                ):
                    state = "confirmed_unstarted"
                elif row.get("execution_contradicted") is True:
                    state = "execution_observed"
                else:
                    continue
            ids = _call_ids_from(row)
            if not ids:
                continue
            sessions = _sessions_from(row)
            if state == "confirmed_unstarted":
                confirmed.append((ids, sessions))
            elif state == "execution_observed":
                executed.append((ids, sessions))
            elif state == "unknown":
                unknown.append((ids, sessions))

        def _matches(
            entries: Sequence[tuple[set[str], set[str]]],
            event_ids: set[str],
            event_session: str,
        ) -> bool:
            for ids, sessions in entries:
                if not (ids & event_ids):
                    continue
                if not _sessions_compatible(sessions, event_session):
                    continue
                return True
            return False

        projected: list[dict[str, Any]] = []
        for event in events:
            copied = dict(event)
            event_ids = _call_ids_from(copied)
            if not event_ids:
                projected.append(copied)
                continue
            event_session = _session_id_from(copied)
            kind = str(
                copied.get("kind") or copied.get("event_type") or ""
            ).strip().casefold()
            if _matches(executed, event_ids, event_session):
                if kind in {"tool_result", ""}:
                    copied["executed"] = True
                    copied["denied_before_start"] = False
                    copied.pop("confirmed_unstarted", None)
                elif copied.get("denied_before_start") is True:
                    copied["denied_before_start"] = False
            elif _matches(confirmed, event_ids, event_session):
                copied["status"] = "denied"
                copied["result_status"] = "denied"
                copied["executed"] = False
                copied["denied_before_start"] = True
                copied["confirmed_unstarted"] = True
            elif _matches(unknown, event_ids, event_session):
                copied["execution_state"] = "unknown"
                if copied.get("executed") is True:
                    copied.pop("executed", None)
                copied.pop("confirmed_unstarted", None)
            projected.append(copied)
        return tuple(projected)


@dataclass(frozen=True)
class LiveTrialResult:
    """Structured result emitted by ``run_single_live_trial``."""

    run_id: str
    host: str
    arm: str
    repeat_idx: int
    run_paths: RunPaths
    converted: ConvertedRunTelemetry
    recompute_report: dict[str, Any]
    metrics: Run12Metrics
    cold_recovery_verified: bool
    followup_rounds: int
    wall_clock_ms: float


def live_work_dir_for_run(
    exp_root: Path,
    run_id: str,
    *,
    nonce: str | None = None,
    slot_idx: int | None = None,
) -> Path:
    """Return the isolated mutable execution workspace path.

    When ``nonce`` is provided (used for real live subprocess runs), the
    workspace lives under an unpredictable short parent ``tmp/lw/<nonce>/w``
    that hides ``run_id``/task/variant names and avoids sibling enumeration
    while keeping Windows paths well below MAX_PATH. When a ``slot_idx`` is
    also provided (OS-sandboxed runs), the workspace instead lives under the
    slot-indexed ``slots/s<idx>/<nonce>/w`` layout so the shared ``tmp`` root
    can stay fully kernel-denied to sandboxed children while ancestor listing
    remains available for tools such as esbuild.
    """

    if nonce and slot_idx is not None:
        return Path(exp_root) / "slots" / f"s{slot_idx}" / nonce / "w"
    if nonce:
        return Path(exp_root) / "tmp" / "lw" / nonce / "w"
    return Path(exp_root) / "tmp" / "live_work" / run_id


def scratch_dir_for_run(
    exp_root: Path,
    run_id: str,
    *,
    nonce: str | None = None,
    slot_idx: int | None = None,
) -> Path:
    """Return the isolated per-run scratch directory path.

    When ``nonce`` and ``slot_idx`` are provided (OS-sandboxed runs), the
    scratch directory lives beside the slot workspace under
    ``slots/s<idx>/sc_<nonce>`` so all of its ancestors remain listable for
    Claude Code ``--settings`` path vetting and DSH native addon resolution,
    while the shared ``tmp`` root stays fully kernel-denied. Without a slot
    index the legacy ``tmp/ls/<nonce>`` or ``tmp/launch_scratch/<run_id>``
    layout is used.
    """

    if nonce and slot_idx is not None:
        return Path(exp_root) / "slots" / f"s{slot_idx}" / f"sc_{nonce}"
    if nonce:
        return Path(exp_root) / "tmp" / "ls" / nonce
    return Path(exp_root) / "tmp" / "launch_scratch" / run_id


def _win_long_path(path: Path) -> Path:
    if os.name != "nt":
        return path
    raw = str(path)
    if raw.startswith("\\\\"):
        return path
    try:
        resolved = str(path.resolve())
    except OSError:
        resolved = os.path.abspath(raw)
    if resolved.startswith("\\\\"):
        return Path(resolved)
    return Path("\\\\?\\" + resolved)


def _remove_tree_force(
    path: Path | None, *, ignore_errors: bool = False, retries: int = 3
) -> bool:
    if path is None or not path.exists():
        return True

    target_wp = _win_long_path(path)

    def _on_error(func: Callable[..., Any], target: str, _exc_info: object) -> None:
        try:
            os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
        except OSError:
            pass
        func(target)

    last_exc: OSError | None = None
    attempts = max(1, retries)
    for attempt in range(attempts):
        if not target_wp.exists():
            return True
        try:
            try:
                shutil.rmtree(target_wp, onexc=_on_error)
            except TypeError:
                shutil.rmtree(target_wp, onerror=_on_error)
            return True
        except OSError as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(0.25)
    if ignore_errors and last_exc is not None:
        warnings.warn(
            f"cleanup_temp_dir_skipped: {path}: {last_exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return False
    if last_exc is not None:
        raise last_exc
    return True


def _collect_claude_extra_logs(scratch_dir: Path) -> list[Path]:
    cfg_dir = scratch_dir / "claude_config"
    if not cfg_dir.is_dir():
        return []
    projects_dir = cfg_dir / "projects"
    search_root = projects_dir if projects_dir.is_dir() else cfg_dir
    return sorted(p for p in search_root.rglob("*.jsonl") if p.is_file())


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_within_root(
    candidate: Path, root_resolved: Path, *, strict: bool
) -> Path | None:
    """Resolve *candidate* (following symlinks/junctions) and require it inside root."""
    try:
        resolved = candidate.resolve(strict=False)
    except OSError:
        return None
    if strict and resolved == root_resolved:
        return None
    try:
        if not resolved.is_relative_to(root_resolved):
            return None
    except ValueError:
        return None
    return resolved


def _read_codex_session_meta(path: Path) -> dict[str, Any] | None:
    """Return the first ``session_meta`` payload from a Codex rollout JSONL."""
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for idx, raw_line in enumerate(handle):
                if idx > 200:
                    break
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, Mapping) or row.get("type") != "session_meta":
                    continue
                payload = (
                    row.get("payload")
                    if isinstance(row.get("payload"), Mapping)
                    else row
                )
                if isinstance(payload, Mapping):
                    return dict(payload)
    except OSError:
        return None
    return None


def _note_codex_warning(warnings_out: list[str] | None, message: str) -> None:
    if warnings_out is not None and message not in warnings_out:
        warnings_out.append(message)


def _filter_codex_rollout_by_threads(
    files: Sequence[Path],
    authoritative_thread_ids: Sequence[str],
    warnings_out: list[str] | None,
) -> list[Path]:
    auth_ids = {
        sid.strip()
        for sid in authoritative_thread_ids
        if isinstance(sid, str) and sid.strip()
    }
    if not auth_ids:
        return sorted(files)

    seen_resolved: set[Path] = set()
    entries: list[tuple[Path, str, str | None]] = []
    for path in sorted(files):
        try:
            resolved = path.resolve()
        except OSError:
            resolved = path
        if resolved in seen_resolved:
            continue
        seen_resolved.add(resolved)
        meta = _read_codex_session_meta(path)
        if meta is None:
            _note_codex_warning(
                warnings_out,
                f"codex_rollout_missing_session_id_excluded:{path.name}",
            )
            continue
        raw_sid = meta.get("id") if meta.get("id") is not None else meta.get("session_id")
        sid = raw_sid.strip() if isinstance(raw_sid, str) else ""
        if not sid:
            _note_codex_warning(
                warnings_out,
                f"codex_rollout_missing_session_id_excluded:{path.name}",
            )
            continue
        raw_parent = (
            meta.get("parent_id")
            if meta.get("parent_id") is not None
            else meta.get("parent_session_id")
        )
        parent = raw_parent.strip() if isinstance(raw_parent, str) and raw_parent.strip() else None
        entries.append((path, sid, parent))

    selected_by_sid: dict[str, tuple[Path, str | None]] = {}
    for path, sid, parent in entries:
        if sid in selected_by_sid:
            _note_codex_warning(
                warnings_out, f"codex_rollout_conflicting_thread:{sid}"
            )
            continue
        selected_by_sid[sid] = (path, parent)

    parent_by_sid = {sid: parent for sid, (_p, parent) in selected_by_sid.items()}

    def _verified(sid: str) -> bool:
        seen: set[str] = set()
        current: str | None = sid
        while current and current not in seen:
            if current in auth_ids:
                return True
            seen.add(current)
            current = parent_by_sid.get(current)
        return False

    kept: list[Path] = []
    for sid, (path, _parent) in selected_by_sid.items():
        if _verified(sid):
            kept.append(path)
        else:
            _note_codex_warning(
                warnings_out, f"codex_rollout_unrelated_thread_excluded:{sid}"
            )
    return sorted(kept)


def _collect_codex_rollout_logs_impl(
    scratch_dir: Path,
    *,
    codex_home: Path | None = None,
    authoritative_thread_ids: Sequence[str] = (),
    warnings_out: list[str] | None = None,
    synth_dir: Path | None = None,
) -> list[Path]:
    scratch_resolved = scratch_dir.resolve()
    candidate_homes: list[Path] = []
    if codex_home is not None:
        candidate_homes.append(Path(codex_home))
    candidate_homes.append(scratch_dir / "codex_home")
    candidate_homes.append(scratch_dir / "ocx_codex_home")

    seen_homes: set[Path] = set()
    for raw_home in candidate_homes:
        home_resolved = _resolve_within_root(
            raw_home, scratch_resolved, strict=True
        )
        if home_resolved is None:
            _note_codex_warning(
                warnings_out,
                f"codex_home_outside_scratch:{raw_home}:junction_or_symlink_escape",
            )
            continue
        if home_resolved in seen_homes:
            continue
        seen_homes.add(home_resolved)
        sessions_dir = home_resolved / "sessions"
        if not sessions_dir.is_dir():
            continue
        sessions_resolved = _resolve_within_root(
            sessions_dir, scratch_resolved, strict=True
        )
        if sessions_resolved is None or not sessions_resolved.is_relative_to(
            home_resolved
        ):
            _note_codex_warning(
                warnings_out,
                f"codex_rollout_outside_scratch:{sessions_dir}:junction_or_symlink_escape",
            )
            continue
        files: list[Path] = []
        for path in sorted(sessions_resolved.rglob("*.jsonl")):
            if not path.is_file():
                continue
            path_resolved = _resolve_within_root(
                path, scratch_resolved, strict=False
            )
            if (
                path_resolved is None
                or not path_resolved.is_relative_to(home_resolved)
            ):
                _note_codex_warning(
                    warnings_out,
                    f"codex_rollout_outside_scratch:{path}:junction_or_symlink_escape",
                )
                continue
            files.append(path)
        if not files:
            continue
        accepted = _filter_codex_rollout_by_threads(
            files, authoritative_thread_ids, warnings_out
        )
        if accepted:
            return sorted(accepted)

    trace_root_raw = scratch_dir / "codex_rollout_trace"
    trace_root = _resolve_within_root(
        trace_root_raw, scratch_resolved, strict=True
    )
    if trace_root is None:
        if trace_root_raw.exists():
            _note_codex_warning(
                warnings_out,
                f"codex_rollout_outside_scratch:{trace_root_raw}:junction_or_symlink_escape",
            )
        return []
    if not trace_root.is_dir():
        return []
    bundle_items: list[tuple[int, str, Path]] = []
    for cand in trace_root.iterdir():
        if not cand.is_dir() or not (cand / "trace.jsonl").is_file():
            continue
        started_ms = 0
        mf_path = cand / "manifest.json"
        if mf_path.is_file():
            try:
                mf = json.loads(mf_path.read_text(encoding="utf-8"))
                if isinstance(mf.get("started_at_unix_ms"), int):
                    started_ms = mf["started_at_unix_ms"]
            except (OSError, json.JSONDecodeError):
                pass
        bundle_items.append((started_ms, cand.name, cand))
    if not bundle_items:
        return []
    bundle_items.sort(key=lambda item: (item[0], item[1]))

    actor_by_thread: dict[str, str] = {}
    thread_by_call: dict[str, str] = {}
    started_thread_by_call: dict[str, str] = {}
    started_ids: set[str] = set()
    started_order: list[str] = []
    completed_ids: set[str] = set()
    processed_completed: set[str] = set()
    cum_by_actor: dict[str, list[int]] = {}
    synth_rows: list[str] = []
    observed_root_thread_id: str | None = None
    trace_warnings: list[str] = []

    def _note_trace_warning(message: str) -> None:
        if message not in trace_warnings:
            trace_warnings.append(message)

    def _append_unknown_usage(actor: str) -> None:
        # Preserve an unknown/incomplete inference without fabricating zero tokens.
        synth_rows.append(
            json.dumps(
                {
                    "type": "event_msg",
                    "agent_id": actor,
                    "payload": {"type": "token_count"},
                },
                ensure_ascii=False,
            )
        )

    for _started_ms, _bname, bdir in bundle_items:
        if observed_root_thread_id is None:
            mf_path = bdir / "manifest.json"
            if mf_path.is_file():
                try:
                    mf = json.loads(mf_path.read_text(encoding="utf-8"))
                    root_tid = mf.get("root_thread_id") if isinstance(mf, Mapping) else None
                    if isinstance(root_tid, str) and root_tid.strip():
                        observed_root_thread_id = root_tid.strip()
                except (OSError, json.JSONDecodeError):
                    pass
        trace_lines = (
            (bdir / "trace.jsonl")
            .read_text(encoding="utf-8", errors="replace")
            .splitlines()
        )
        parsed_events: list[tuple[int, dict[str, Any]]] = []
        for idx, ln in enumerate(trace_lines):
            if not ln.strip():
                continue
            try:
                row = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and isinstance(row.get("payload"), dict):
                seq = row.get("seq") if isinstance(row.get("seq"), int) else idx
                parsed_events.append((seq, row["payload"]))
        parsed_events.sort(key=lambda item: item[0])

        for _seq, payload in parsed_events:
            ptype = payload.get("type")
            if ptype == "rollout_started":
                root_tid = payload.get("root_thread_id")
                if (
                    observed_root_thread_id is None
                    and isinstance(root_tid, str)
                    and root_tid.strip()
                ):
                    observed_root_thread_id = root_tid.strip()
            elif ptype == "thread_started":
                tid = str(payload.get("thread_id") or "").strip()
                apath = str(payload.get("agent_path") or "").strip()
                if tid:
                    if observed_root_thread_id is None and apath in {"", "/", "/root"}:
                        observed_root_thread_id = tid
                    actor_by_thread[tid] = (
                        "main" if apath in {"", "/", "/root"} else f"subagent:{tid}"
                    )
            elif ptype == "inference_started":
                cid = str(payload.get("inference_call_id") or "").strip()
                tid = str(payload.get("thread_id") or "").strip()
                if cid:
                    if cid not in started_ids:
                        started_ids.add(cid)
                        started_order.append(cid)
                    if tid:
                        thread_by_call[cid] = tid
                        started_thread_by_call[cid] = tid
            elif ptype == "inference_completed":
                cid = str(payload.get("inference_call_id") or "").strip()
                if cid:
                    completed_ids.add(cid)
                    if cid in processed_completed:
                        continue
                    processed_completed.add(cid)
                rpay = payload.get("response_payload")
                tid = thread_by_call.get(cid, "")
                actor = actor_by_thread.get(tid, "main")
                is_sharded = isinstance(rpay, Mapping) and (
                    (
                        isinstance(rpay.get("raw_payload_id"), str)
                        and bool(rpay.get("raw_payload_id").strip())
                    )
                    or (
                        rpay.get("raw_payload_id") is not None
                        and not isinstance(rpay.get("raw_payload_id"), str)
                    )
                    or rpay.get("shard") is not None
                )
                if is_sharded:
                    # Never decompress or read model payload shards during billing
                    # recovery; the inference completed but its token usage is
                    # unavailable, so preserve it as unknown.
                    _note_trace_warning(
                        f"codex_sharded_payload_not_decompressed:{cid or 'unknown'}"
                    )
                    _append_unknown_usage(actor)
                    continue
                rel_p = rpay.get("path") if isinstance(rpay, Mapping) else None
                if not isinstance(rel_p, str) or not rel_p.strip():
                    _note_trace_warning(
                        f"codex_inference_payload_missing_path:{cid or 'unknown'}"
                    )
                    _append_unknown_usage(actor)
                    continue
                pfile = bdir / rel_p
                try:
                    bundle_resolved = bdir.resolve()
                    pfile_resolved = pfile.resolve(strict=False)
                    payload_in_bundle = (
                        pfile_resolved != bundle_resolved
                        and pfile_resolved.is_relative_to(bundle_resolved)
                    )
                except (OSError, ValueError):
                    payload_in_bundle = False
                if not payload_in_bundle or not pfile.is_file():
                    _note_trace_warning(
                        f"codex_inference_payload_unreadable:{cid or 'unknown'}"
                    )
                    _append_unknown_usage(actor)
                    continue
                try:
                    pobj = json.loads(pfile.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    _note_trace_warning(
                        f"codex_inference_payload_unreadable:{cid or 'unknown'}"
                    )
                    _append_unknown_usage(actor)
                    continue
                tu = pobj.get("token_usage") if isinstance(pobj, Mapping) else None
                in_t = tu.get("input_tokens") if isinstance(tu, Mapping) else None
                out_t = tu.get("output_tokens") if isinstance(tu, Mapping) else None
                if (
                    not isinstance(tu, Mapping)
                    or type(in_t) is not int
                    or type(out_t) is not int
                    or in_t < 0
                    or out_t < 0
                ):
                    _note_trace_warning(
                        f"codex_inference_usage_invalid:{cid or 'unknown'}"
                    )
                    _append_unknown_usage(actor)
                    continue
                cached_t = tu.get("cached_input_tokens")
                cached_i = cached_t if (type(cached_t) is int and cached_t >= 0) else 0
                cwrite_t = tu.get("cache_write_input_tokens")
                cwrite_i = cwrite_t if (type(cwrite_t) is int and cwrite_t >= 0) else 0
                reason_t = tu.get("reasoning_output_tokens")
                reason_i = reason_t if (type(reason_t) is int and reason_t >= 0) else 0

                totals = cum_by_actor.setdefault(actor, [0, 0, 0, 0, 0])
                totals[0] += in_t
                totals[1] += cached_i
                totals[2] += out_t
                totals[3] += reason_i
                totals[4] += cwrite_i
                last_usage = {
                    "input_tokens": in_t,
                    "cached_input_tokens": cached_i,
                    "cache_write_input_tokens": cwrite_i,
                    "output_tokens": out_t,
                    "reasoning_output_tokens": reason_i,
                }
                total_usage = {
                    "input_tokens": totals[0],
                    "cached_input_tokens": totals[1],
                    "cache_write_input_tokens": totals[4],
                    "output_tokens": totals[2],
                    "reasoning_output_tokens": totals[3],
                }
                synth_rows.append(
                    json.dumps(
                        {
                            "type": "event_msg",
                            "agent_id": actor,
                            "payload": {
                                "type": "token_count",
                                "info": {
                                    "total_token_usage": total_usage,
                                    "last_token_usage": last_usage,
                                },
                            },
                        },
                        ensure_ascii=False,
                    )
                )

    unresolved_ids = started_ids - completed_ids
    if unresolved_ids:
        _note_trace_warning(
            f"codex_unresolved_inference_count:{len(unresolved_ids)}"
        )
        for cid in started_order:
            if cid not in unresolved_ids:
                continue
            tid = started_thread_by_call.get(cid, "")
            actor = actor_by_thread.get(tid, "main")
            _append_unknown_usage(actor)

    for message in trace_warnings:
        _note_codex_warning(warnings_out, message)

    if not synth_rows:
        return []
    if observed_root_thread_id:
        synth_rows.insert(
            0,
            json.dumps(
                {
                    "type": "session_meta",
                    "payload": {"id": observed_root_thread_id},
                },
                ensure_ascii=False,
            ),
        )
    out_dir = synth_dir if synth_dir is not None else trace_root
    out_dir.mkdir(parents=True, exist_ok=True)
    synth_path = out_dir / "_synthesized_rollout_usage.jsonl"
    synth_path.write_text("\n".join(synth_rows) + "\n", encoding="utf-8")
    return [synth_path]


def _collect_codex_rollout_logs(
    scratch_dir: Path,
    *,
    codex_home: Path | None = None,
    authoritative_thread_ids: Sequence[str] = (),
    warnings_out: list[str] | None = None,
) -> list[Path]:
    return _collect_codex_rollout_logs_impl(
        scratch_dir,
        codex_home=codex_home,
        authoritative_thread_ids=authoritative_thread_ids,
        warnings_out=warnings_out,
    )


def _codex_thread_ids_from_stream_rows(
    rows: Sequence[Mapping[str, Any]],
) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        if row.get("type") not in {"thread.started", "thread_started"}:
            continue
        raw_tid = row.get("thread_id")
        payload = row.get("payload")
        if not isinstance(raw_tid, str) and isinstance(payload, Mapping):
            raw_tid = payload.get("thread_id")
        tid = raw_tid.strip() if isinstance(raw_tid, str) else ""
        if tid and tid not in seen:
            seen.add(tid)
            ordered.append(tid)
    return ordered


def _codex_thread_ids_from_stream_path(stream_path: Path) -> list[str]:
    return _codex_thread_ids_from_stream_rows(
        [row for _, row in read_ndjson_records(stream_path)]
    )


def _observe_codex_cli_version(paths: Sequence[Path]) -> str | None:
    for path in paths:
        meta = _read_codex_session_meta(path)
        if not meta:
            continue
        raw = meta.get("cli_version")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return None


def _extract_codex_unresolved_inference_count(
    warnings_list: Sequence[str],
) -> int | None:
    count: int | None = None
    prefix = "codex_unresolved_inference_count:"
    for message in warnings_list:
        if not isinstance(message, str) or not message.startswith(prefix):
            continue
        raw = message[len(prefix) :].strip()
        try:
            count = int(raw)
        except ValueError:
            continue
    return count


def _collect_opencode_exports(scratch_dir: Path) -> list[Path]:
    found: list[Path] = []
    export_dir = scratch_dir / "session_exports"
    if export_dir.is_dir():
        for p in sorted(export_dir.rglob("*.json")):
            if p.is_file():
                found.append(p)
    return found


_OPENCODE_SID_RE = re.compile(r'"sessionID"\s*:\s*"(ses_[A-Za-z0-9_-]+)"')


def _export_opencode_sessions(
    *,
    exe_path: Path,
    env: Mapping[str, str],
    cwd: Path,
    scratch_dir: Path,
    combined_stdout: str,
    attempt_session_ids: Sequence[str | None],
    adopted_session_ids: Sequence[str],
    timeout_s: float = 30.0,
    warnings_out: list[str] | None = None,
) -> list[Path]:
    """Export OpenCode 2.1.2 standalone session JSONs from isolated XDG store.

    ``opencode --format json`` omits ``step_finish`` on prose-only turns and
    final turns, so exporting from the run's isolated ``XDG_DATA_HOME``
    recovers complete turn usage without touching global ``opencode.db``.
    """

    ordered_sids: list[str] = []
    seen_sids: set[str] = set()
    for raw_sid in (
        *attempt_session_ids,
        *adopted_session_ids,
        *_OPENCODE_SID_RE.findall(combined_stdout),
    ):
        if isinstance(raw_sid, str) and raw_sid.startswith("ses_") and raw_sid not in seen_sids:
            seen_sids.add(raw_sid)
            ordered_sids.append(raw_sid)

    if not ordered_sids or not exe_path.is_file():
        return []
    try:
        if exe_path.stat().st_size < 1024:
            return []
    except OSError:
        return []

    export_dir = scratch_dir / "session_exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    exported: list[Path] = []

    def _note_export_failure(sid: str, reason: str) -> None:
        msg = f"opencode_session_export_failed:{sid}:{reason}"
        if warnings_out is not None:
            warnings_out.append(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)

    for sid in ordered_sids:
        out_path = export_dir / f"{sid}.json"
        try:
            proc = subprocess.run(
                [str(exe_path), "session", "export", "--standalone", sid],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                stdin=subprocess.DEVNULL,
                env=dict(env),
                cwd=str(cwd),
                timeout=timeout_s,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            _note_export_failure(sid, type(exc).__name__)
            continue
        if proc.returncode != 0 or not proc.stdout.strip():
            stderr_hint = (proc.stderr or "").strip().splitlines()[0][:120] if proc.stderr else f"rc={proc.returncode}"
            _note_export_failure(sid, f"rc={proc.returncode}:{stderr_hint}")
            continue
        idx = proc.stdout.find("{")
        if idx < 0:
            _note_export_failure(sid, "missing_json_object")
            continue
        payload = proc.stdout[idx:]
        try:
            json.loads(payload)
        except json.JSONDecodeError as exc:
            _note_export_failure(sid, f"invalid_json:{exc.msg}")
            continue
        out_path.write_text(payload, encoding="utf-8")
        exported.append(out_path)
    return exported


def _read_dsh_session_header(path: Path) -> tuple[str | None, str | None, str | None]:
    """Read the first JSON line of a DSH session log and extract identity fields."""
    try:
        if not path.is_file():
            return (None, None, None)
        if path.name.casefold().endswith(".zstd"):
            from src.harness.native_log_converter_oss import _decompress_zstd

            text = _decompress_zstd(path)
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
        first_line: str | None = None
        for line in text.splitlines():
            stripped = line.strip()
            if stripped:
                first_line = stripped
                break
        if first_line is None:
            return (None, None, None)
        row = json.loads(first_line)
    except Exception:
        return (None, None, None)
    if not isinstance(row, Mapping):
        return (None, None, None)
    raw_sid = row.get("id")
    sid = (
        raw_sid.strip()
        if isinstance(raw_sid, str) and raw_sid.strip()
        else (path.parent.name or None)
    )
    raw_parent = row.get("parentSession")
    parent_sid = (
        raw_parent.strip()
        if isinstance(raw_parent, str) and raw_parent.strip()
        else None
    )
    raw_origin = row.get("origin")
    origin = (
        raw_origin.strip()
        if isinstance(raw_origin, str) and raw_origin.strip()
        else None
    )
    return (sid, parent_sid, origin)


def _list_dsh_session_files(dsh_home: Path | None) -> list[Path]:
    """Return every raw DSH session log file currently present under dsh_home/sessions."""
    if dsh_home is None or not (dsh_home / "sessions").is_dir():
        return []
    return [
        p
        for p in sorted((dsh_home / "sessions").rglob("*"))
        if p.is_file()
        and (p.name.endswith(".jsonl") or p.name.endswith(".jsonl.zstd"))
    ]


def _collect_dsh_session_logs(
    dsh_home: Path | None,
    *,
    preexisting_paths: Collection[Path] | None = None,
    authoritative_root_session_ids: Sequence[str] | None = None,
    warnings_out: list[str] | None = None,
) -> list[Path]:
    """Collect current-run DSH session logs, excluding stale ghost sessions."""
    candidates = _list_dsh_session_files(dsh_home)
    if not candidates:
        return []

    # Step A: exclude logs that already existed before this trial launched.
    preexisting_resolved = {Path(p).resolve() for p in (preexisting_paths or ())}
    remaining: list[Path] = []
    for p in candidates:
        try:
            resolved = p.resolve()
        except OSError:
            resolved = p
        if resolved in preexisting_resolved:
            if warnings_out is not None:
                warnings_out.append(f"dsh_preexisting_session_excluded:{p.name}")
            continue
        remaining.append(p)
    if not remaining:
        return []

    # Step B: map each log to its header identity.
    file_headers: dict[Path, tuple[str, str | None, str | None]] = {}
    parent_by_sid: dict[str, str | None] = {}
    for p in remaining:
        sid, parent_sid, origin = _read_dsh_session_header(p)
        if not sid:
            sid = p.parent.name or p.name
        file_headers[p] = (sid, parent_sid, origin)
        parent_by_sid.setdefault(sid, parent_sid)

    # Step C: determine authoritative root session IDs.
    auth_roots = {
        s.strip()
        for s in (authoritative_root_session_ids or ())
        if isinstance(s, str) and s.strip()
    }
    if not auth_roots:
        root_mtimes: dict[str, float] = {}
        for p in remaining:
            sid, parent_sid, origin = file_headers[p]
            if parent_sid is None and origin != "subagent":
                try:
                    mtime = p.stat().st_mtime
                except OSError:
                    mtime = 0.0
                if mtime > root_mtimes.get(sid, float("-inf")):
                    root_mtimes[sid] = mtime
        if len(root_mtimes) > 1:
            newest_sid = max(sorted(root_mtimes), key=lambda s: root_mtimes[s])
            auth_roots = {newest_sid}

    if not auth_roots:
        return sorted(remaining)

    def _belongs_to_roots(sid: str) -> bool:
        seen: set[str] = set()
        cur: str | None = sid
        while cur is not None and cur not in seen:
            if cur in auth_roots:
                return True
            seen.add(cur)
            cur = parent_by_sid.get(cur)
        return False

    kept: list[Path] = []
    for p in remaining:
        sid, _parent_sid, _origin = file_headers[p]
        if _belongs_to_roots(sid):
            kept.append(p)
        elif warnings_out is not None:
            warnings_out.append(f"dsh_orphan_session_excluded:{sid}")
    return sorted(kept)


TERSE_PROMPT_BASELINE_SUFFIX = (
    "\n\n[Execution Style]: Be concise and direct. Avoid redundant file "
    "re-reads, redundant commands, and verbose narration; proceed directly "
    "to solving and verifying the task."
)


def _atomic_write_text(path: Path, text: str) -> None:
    """Publish a complete recovery artifact even if the writer is interrupted."""
    tmp = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    )
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _read_recovery_metadata(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _billing_identity(identity: Any) -> Any:
    if isinstance(identity, str) and identity.startswith("["):
        try:
            return json.loads(identity)
        except ValueError:
            pass
    return identity


def _billing_identity_key(identity: Any) -> str:
    return json.dumps(
        _billing_identity(identity), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def _billing_revision_key(row: Mapping[str, Any]) -> tuple[str, str, int]:
    bucket = row.get("bucket")
    if bucket not in ("M", "S"):
        role = row.get("role")
        bucket = "M" if isinstance(role, str) and role in _HOST_BILLING_ROLES else "S"
    identity = row.get("provider_request_id") or row.get("request_id") or row.get("attempt_id") or row
    revision = row.get("revision")
    return bucket, _billing_identity_key(identity), int(revision) if revision is not None else 1


def _dsh_billing_sources(
    session_paths: Sequence[Path],
    stream_rows: Sequence[Mapping[str, Any]],
) -> tuple[list[Path], set[str], list[int], bool]:
    """Identify stdout step totals already covered by per-attempt session usage."""
    from src.harness.native_log_converter_oss import _dsh_stream_usage, _read_dsh_session_records

    readable = []
    session_ids: set[str] = set()
    covered_steps: set[tuple[str, Any, Any]] = set()
    incomplete = False
    for path in session_paths:
        decode_warnings: list[str] = []
        try:
            records = _read_dsh_session_records(path, decode_warnings)
        except Exception:
            incomplete = True
            continue
        incomplete = incomplete or bool(decode_warnings)
        if not records:
            incomplete = True
            continue
        readable.append(path)
        header = records[0][1]
        session_id = str(header.get("id") or path.parent.name)
        session_ids.add(session_id)
        if header.get("parentSession") or header.get("origin") == "subagent":
            continue
        for _, record in records:
            data = record.get("data")
            if (
                record.get("type") in ("assistant/attempt", "assistant/message")
                and isinstance(data, Mapping)
                and isinstance(data.get("turn"), int)
                and isinstance(data.get("step"), int)
                and (isinstance(data.get("usage"), Mapping) or _dsh_stream_usage(data.get("stream")) is not None)
            ):
                covered_steps.add((session_id, data["turn"], data["step"]))

    covered_indices = []
    session_id = ""
    step_idx = 0
    for row in stream_rows:
        if row.get("type") == "session" and row.get("sessionId"):
            session_id = str(row["sessionId"])
            session_ids.add(session_id)
        if (
            row.get("type") == "status"
            and row.get("phase") == "step_end"
            and isinstance(row.get("usage"), Mapping)
        ):
            turn, step = row.get("turn"), row.get("step")
            if isinstance(turn, int) and isinstance(step, int) and (session_id, turn, step) in covered_steps:
                covered_indices.append(step_idx)
            step_idx += 1
    return readable, session_ids, covered_indices, incomplete


def _proxy_log_terminal_rows(proxy_log_path: Path) -> list[dict[str, Any]]:
    if not proxy_log_path.is_file():
        return []
    return [
        row
        for _, row in read_ndjson_records(proxy_log_path)
        if row.get("revision") == 1 and row.get("lifecycle") == "terminal"
    ]


def _validate_closed_gateway_ledger(proxy_log_path: Path) -> dict[str, Any]:
    """Validate a closed DeepSeek gateway JSONL ledger before sealing.

    Raises ``ValueError`` on truncated/corrupt JSON lines, duplicate terminal
    rows for one ``attempt_id``, dangling pending attempts, or orphan terminals
    whose status is not ``blocked_provider``.
    """

    path = Path(proxy_log_path)
    if not path.is_file():
        raise ValueError(f"gateway ledger missing: {path.name}")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(
            f"gateway ledger unreadable: {type(exc).__name__}"
        ) from exc
    pending_ids: list[str] = []
    pending_set: set[str] = set()
    terminal_ids: set[str] = set()
    terminal_before_pending: set[str] = set()
    terminal_count = 0
    blocked_provider_count = 0
    incomplete_billing_count = 0
    row_count = 0
    # Strict physical JSONL delimiter: splitlines() also splits on Unicode
    # U+2028/U+2029 and would break valid JSON strings containing them.
    for lineno, raw_line in enumerate(text.split("\n"), start=1):
        line = raw_line.strip()
        if not line:
            continue
        row_count += 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"gateway ledger corrupt JSON at line {lineno}: {exc.msg}"
            ) from exc
        if not isinstance(row, dict):
            raise ValueError(
                f"gateway ledger row at line {lineno} is not an object"
            )
        attempt_id = row.get("attempt_id")
        if not isinstance(attempt_id, str) or not attempt_id.strip():
            raise ValueError(
                f"gateway ledger row at line {lineno} missing attempt_id"
            )
        attempt_id = attempt_id.strip()
        revision = row.get("revision")
        lifecycle = row.get("lifecycle")
        if revision == 0 and lifecycle == "pending":
            if attempt_id in pending_set:
                raise ValueError(
                    f"gateway ledger duplicate pending attempt_id {attempt_id!r}"
                )
            pending_ids.append(attempt_id)
            pending_set.add(attempt_id)
        elif revision == 1 and lifecycle == "terminal":
            status = row.get("status")
            if not isinstance(status, str) or not status.strip():
                raise ValueError(
                    f"gateway ledger terminal row at line {lineno} "
                    "missing valid status"
                )
            status = status.strip()
            if attempt_id in terminal_ids:
                raise ValueError(
                    f"gateway ledger duplicate terminal attempt_id {attempt_id!r}"
                )
            terminal_ids.add(attempt_id)
            terminal_count += 1
            if status == "blocked_provider":
                blocked_provider_count += 1
            else:
                if attempt_id not in pending_set:
                    terminal_before_pending.add(attempt_id)
                if row.get("billing_available") is False:
                    incomplete_billing_count += 1
        else:
            raise ValueError(
                f"gateway ledger invalid lifecycle/revision at line {lineno}"
            )
    dangling_pending = sorted(
        attempt_id for attempt_id in pending_ids if attempt_id not in terminal_ids
    )
    if dangling_pending:
        raise ValueError(
            f"gateway ledger dangling pending attempts: {dangling_pending!r}"
        )
    out_of_order_terminals = sorted(
        attempt_id
        for attempt_id in terminal_before_pending
        if attempt_id in pending_set
    )
    if out_of_order_terminals:
        raise ValueError(
            "gateway ledger terminal before pending attempts: "
            f"{out_of_order_terminals!r}"
        )
    orphan_terminals = sorted(
        attempt_id
        for attempt_id in terminal_before_pending
        if attempt_id not in pending_set
    )
    if orphan_terminals:
        raise ValueError(
            f"gateway ledger orphan terminal attempts: {orphan_terminals!r}"
        )
    return {
        "valid": True,
        "row_count": row_count,
        "pending_count": len(pending_ids),
        "terminal_count": terminal_count,
        "blocked_provider_count": blocked_provider_count,
        "incomplete_billing_count": incomplete_billing_count,
    }


def _proxy_terminal_has_billable_usage(terminal: Mapping[str, Any]) -> bool:
    """Return whether a non-completed proxy terminal row carries real usage."""
    if terminal.get("billing_available") is False:
        return False
    return any(
        terminal.get(key) is not None
        for key in (
            "prompt_tokens",
            "cache_miss_tokens",
            "cache_read_tokens",
            "cache_write_tokens",
            "completion_tokens",
        )
    )


def _proxy_terminal_usage_role(terminal: Mapping[str, Any]) -> UsageRole | str:
    raw_role = terminal.get("usage_role")
    if isinstance(raw_role, UsageRole):
        return raw_role
    if isinstance(raw_role, str) and raw_role.strip():
        text = raw_role.strip()
        try:
            return UsageRole(text)
        except ValueError:
            return text
    return UsageRole.MAIN_AGENT


def _proxy_terminal_requests_as_physical_rows(
    proxy_log_path: Path,
    *,
    run_id: str,
    host: str,
    model_revision: str,
    price_version: str = "v1",
) -> list[dict[str, Any]]:
    """Convert DeepSeek gateway terminal rows into physical-request rows.

    Completed rows are always converted. Non-completed terminal rows (for
    example ``error`` or ``timeout``) are preserved whenever the gateway
    recorded billable usage, and the terminal row's real ``usage_role`` is
    preserved instead of forcing every proxy request onto ``main_agent``.
    """
    if canonical_harness_name(host) is None:
        raise ValueError(f"unsupported_host: {host!r}")
    rows: list[dict[str, Any]] = []
    seen_attempts: set[str] = set()
    for terminal in _proxy_log_terminal_rows(Path(proxy_log_path)):
        raw_status = terminal.get("status")
        status_text = raw_status.strip() if isinstance(raw_status, str) else ""
        completed = status_text == "completed"
        if not completed and not _proxy_terminal_has_billable_usage(terminal):
            continue
        source_attempt_id = terminal.get("attempt_id")
        if not isinstance(source_attempt_id, str) or not source_attempt_id.strip():
            continue
        source_attempt_id = source_attempt_id.strip()
        if source_attempt_id in seen_attempts:
            continue
        seen_attempts.add(source_attempt_id)
        input_includes_cache = bool(terminal.get("input_includes_cache"))
        input_tokens = (
            terminal.get("prompt_tokens")
            if input_includes_cache
            else terminal.get("cache_miss_tokens")
        )
        model_id = (
            terminal.get("model_id")
            or terminal.get("resolved_model_id")
            or model_revision
        )
        role = _proxy_terminal_usage_role(terminal)
        if isinstance(role, UsageRole):
            actor_id = "main" if role is UsageRole.MAIN_AGENT else role.value
        else:
            actor_id = role
        proxy_status = "ok" if completed else (status_text or "unknown")
        proxy_request_id = f"proxy:{source_attempt_id}"
        latency_raw = terminal.get("latency_ms")
        latency_ms = (
            float(latency_raw)
            if isinstance(latency_raw, (int, float))
            and not isinstance(latency_raw, bool)
            else None
        )
        row = build_physical_request_row(
            run_id=run_id,
            actor_id=actor_id,
            request_id=proxy_request_id,
            attempt_no=1,
            role=role,
            model_id=str(model_id),
            price_version=price_version,
            status=proxy_status,
            input_tokens=input_tokens,
            output_tokens=terminal.get("completion_tokens"),
            cache_read_tokens=terminal.get("cache_read_tokens"),
            cache_write_tokens=terminal.get("cache_write_tokens"),
            input_includes_cache=input_includes_cache,
            read_applicable=True,
            write_applicable=True,
            provider_request_id=proxy_request_id,
            latency_ms=latency_ms,
        )
        row["billing_available"] = (
            bool(terminal.get("billing_available"))
            if completed
            else terminal.get("billing_available") is not False
        )
        rows.append(row)
    return rows


def _resolve_authoritative_pricing_dir(
    metadata: Mapping[str, Any], pricing_dir: Path | None
) -> Path | None:
    candidates: list[Path] = []
    if pricing_dir is not None:
        candidates.append(Path(pricing_dir))
    meta_pricing = metadata.get("pricing_dir")
    if isinstance(meta_pricing, str) and meta_pricing.strip():
        candidates.append(Path(meta_pricing.strip()))
    for candidate in candidates:
        directory = candidate.parent if candidate.is_file() else candidate
        if all(
            (directory / filename).is_file()
            for filename in _AUTHORITATIVE_PRICING_FILENAMES
        ):
            return directory
    return None


def _authoritative_billing_artifact_payload(
    auth_billing: Mapping[str, Any],
    *,
    pricing_dir: Path,
    require_gateway: bool,
    formal_required: bool,
) -> dict[str, Any]:
    payload = dict(auth_billing)
    billing_complete = bool(auth_billing.get("billing_complete"))
    blocked = bool(formal_required and not billing_complete)
    warning_list: list[str] = []
    if not billing_complete:
        issues = auth_billing.get("issues") or []
        detail = (
            ",".join(str(issue) for issue in issues[:5])
            if issues
            else "no_issues_reported"
        )
        warning_list.append(f"billing_incomplete:{detail}")
    if blocked:
        warning_list.append(
            "formal_billing_blocked:require_deepseek_gateway_billing_incomplete"
        )
    payload.update(
        {
            "status": (
                "blocked_incomplete"
                if blocked
                else ("verified" if billing_complete else "incomplete")
            ),
            "pricing_dir": str(pricing_dir),
            "pricing_schedule": "three_schedule_frozen",
            "require_gateway": bool(require_gateway),
            "formal_three_schedule_billing_verified": billing_complete,
            "formal_billing_complete": billing_complete,
            "formal_billing_blocked": blocked,
            "formal_billing_warnings": warning_list,
        }
    )
    return payload


def _write_run_authoritative_billing(
    rpaths: RunPaths,
    *,
    pricing_path: Path,
    require_gateway: bool,
    formal_required: bool,
) -> dict[str, Any]:
    """Compute and persist ``telemetry/authoritative_billing.json`` pre-seal."""
    pricing_dir = Path(pricing_path).parent
    artifact_path = rpaths.telemetry_dir / "authoritative_billing.json"
    rpaths.telemetry_dir.mkdir(parents=True, exist_ok=True)
    missing = [
        filename
        for filename in _AUTHORITATIVE_PRICING_FILENAMES
        if not (pricing_dir / filename).is_file()
    ]
    if missing:
        payload: dict[str, Any] = {
            "schema_version": "rq4-authoritative-billing-fallback-v1",
            "status": "non_formal_fallback",
            "billing_source": "unavailable",
            "billing_complete": False,
            "usage_complete": False,
            "role_attribution_complete": False,
            "pricing_dir": str(pricing_dir),
            "pricing_schedule": "non_formal_fallback",
            "missing_pricing_files": missing,
            "reason": "missing_frozen_pricing_tables",
            "require_gateway": bool(require_gateway),
            "formal_three_schedule_billing_verified": False,
            "formal_billing_complete": False,
            "formal_billing_blocked": False,
            "formal_billing_warnings": [
                "non_formal_fallback:missing_frozen_pricing_tables:"
                + ",".join(missing)
            ],
        }
        _atomic_write_text(
            artifact_path,
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        )
        return payload
    auth_mod = _load_authoritative_billing_mod()
    auth_billing = auth_mod.compute_authoritative_run_billing(
        rpaths.run_dir,
        pricing_dir=pricing_dir,
        require_gateway=bool(require_gateway),
    )
    payload = _authoritative_billing_artifact_payload(
        auth_billing,
        pricing_dir=pricing_dir,
        require_gateway=bool(require_gateway),
        formal_required=bool(formal_required),
    )
    _atomic_write_text(
        artifact_path,
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    return payload


def recover_failed_attempt_billing(
    attempt_dir: Path,
    *,
    host: str = "dsh",
    run_id: str | None = None,
    model_revision: str = _DEFAULT_DSH_MODEL,
    dsh_home: Path | None = None,
    scratch_dir: Path | None = None,
    codex_home: Path | None = None,
    authoritative_thread_ids: Sequence[str] = (),
    failure_reason: str = "",
    pricing_dir: Path | None = None,
) -> dict[str, Any]:
    """Rebuild failed-attempt billing from native and semantic usage evidence."""
    canonical = canonical_harness_name(host)
    if canonical is None:
        raise ValueError(f"unsupported_host: {host!r}")
    attempt_dir = Path(attempt_dir)
    sealed = (attempt_dir / "seal_manifest.json").is_file()
    telemetry = attempt_dir / "telemetry"
    if not sealed:
        telemetry.mkdir(parents=True, exist_ok=True)
    summary_path = telemetry / "failed_attempt_billing.json"
    previous_summary = _read_recovery_metadata(summary_path)
    metadata = {**previous_summary, **_read_recovery_metadata(telemetry / "run_metadata.json")}
    if model_revision == _DEFAULT_DSH_MODEL and metadata.get("model_revision"):
        model_revision = str(metadata["model_revision"])
    scratch_location = scratch_dir or metadata.get("scratch_dir")
    dsh_location = dsh_home or metadata.get("dsh_home")
    codex_location = codex_home or metadata.get("codex_home")
    scratch_dir = Path(scratch_location) if scratch_location else None
    dsh_home = Path(dsh_location) if dsh_location else None
    codex_home = Path(codex_location) if codex_location else None
    if canonical == "dsh" and dsh_home is None and scratch_dir is not None:
        dsh_home = scratch_dir / "dsh_home"

    stream_path = telemetry / "native_stream.jsonl"
    stream_warnings: list[str] = []
    stream_rows = [row for _, row in read_ndjson_records(stream_path, stream_warnings)]
    physical_path = telemetry / "physical_requests.jsonl"
    existing = [row for _, row in read_ndjson_records(physical_path)]
    overhead = [row for _, row in read_ndjson_records(telemetry / "tool_overhead_requests.jsonl")]
    run_id = run_id or metadata.get("run_id")
    if not run_id:
        for row in (*existing, *overhead):
            attempt_key = _billing_identity(row.get("attempt_id"))
            if isinstance(attempt_key, list) and len(attempt_key) == 4 and isinstance(attempt_key[0], str):
                run_id = attempt_key[0]
                break
    if not run_id:
        live_dir_name = re.fullmatch(rf"{canonical}_.+?_r\d+_(.+)", attempt_dir.name)
        run_id = live_dir_name[1] if live_dir_name else attempt_dir.name
    extra_logs: list[Path] = []
    session_ids: set[str] = set()
    covered_indices: list[int] = []
    incomplete = False
    collect_warnings: list[str] = []
    codex_synth_dir: Path | None = None
    if canonical == "dsh":
        roots = {path for path in (dsh_home, scratch_dir) if path is not None}
        if scratch_dir is not None:
            roots.add(scratch_dir / "dsh_home")
        available = sorted({p.resolve() for root in roots for p in _list_dsh_session_files(root)})
        extra_logs, session_ids, covered_indices, incomplete = _dsh_billing_sources(available, stream_rows)
    elif scratch_dir is not None:
        if canonical == "codex":
            auth_ids: list[str] = []
            for auth_key in (
                "codex_authoritative_thread_ids",
                "authoritative_thread_ids",
            ):
                meta_auth = metadata.get(auth_key)
                if isinstance(meta_auth, Sequence) and not isinstance(
                    meta_auth, (str, bytes)
                ):
                    auth_ids.extend(
                        str(sid) for sid in meta_auth if isinstance(sid, str)
                    )
            auth_ids.extend(
                str(sid) for sid in authoritative_thread_ids if isinstance(sid, str)
            )
            auth_ids.extend(_codex_thread_ids_from_stream_rows(stream_rows))
            dedup_auth_ids = list(
                dict.fromkeys(sid.strip() for sid in auth_ids if sid.strip())
            )
            if sealed:
                codex_synth_dir = Path(
                    tempfile.mkdtemp(prefix="rq4_codex_synth_")
                )
            available = _collect_codex_rollout_logs_impl(
                scratch_dir,
                codex_home=codex_home,
                authoritative_thread_ids=dedup_auth_ids,
                warnings_out=collect_warnings,
                synth_dir=codex_synth_dir,
            )
        else:
            collect = {
                "claude": _collect_claude_extra_logs,
                "opencode": _collect_opencode_exports,
            }[canonical]
            available = collect(scratch_dir)
        extra_logs = [
            path for path in available
            if (_read_recovery_metadata(path) if canonical == "opencode" else read_ndjson_records(path))
        ]
        incomplete = len(extra_logs) != len(available)

    price_version = str(metadata.get("price_version") or "v1")
    convert_kwargs = {
        "run_id": run_id,
        "model_revision": model_revision,
        "price_version": price_version,
        "primary_stream_path": stream_path if stream_rows else None,
    }
    try:
        converted = convert_host_native_logs(
            canonical, extra_log_paths=extra_logs, **convert_kwargs
        )
    finally:
        if codex_synth_dir is not None:
            shutil.rmtree(codex_synth_dir, ignore_errors=True)
            codex_synth_dir = None
    recovered = list(converted.physical_requests)
    replaced_keys: set[tuple[str, str, int]] = set()
    if canonical == "dsh" and extra_logs and stream_rows:
        # DSH's stdout totals omit retries and subagents. Use them only for steps
        # that lack per-attempt usage in the session logs.
        stdout_requests = convert_host_native_logs(canonical, **convert_kwargs).physical_requests
        replaced_keys = {_billing_revision_key(stdout_requests[i]) for i in covered_indices}
        recovered.extend(row for row in stdout_requests if _billing_revision_key(row) not in replaced_keys)
    original_existing = list(existing)
    proxy_log_path = telemetry / "proxy_physical_requests.jsonl"
    proxy_coverage = "none"
    if proxy_log_path.is_file():
        proxy_rows = _proxy_terminal_requests_as_physical_rows(
            proxy_log_path,
            run_id=run_id,
            host=canonical,
            model_revision=model_revision,
            price_version=price_version,
        )
        if proxy_rows:
            def _is_native_main(row: Mapping[str, Any]) -> bool:
                return (
                    row.get("role") == UsageRole.MAIN_AGENT.value
                    and not str(row.get("provider_request_id") or "").startswith("proxy:")
                )

            native_main_attempts = {
                _billing_identity_key(row.get("attempt_id"))
                for row in (*existing, *recovered)
                if _is_native_main(row) and row.get("attempt_id") is not None
            }
            # Proxy rows supersede native host rows only when the proxy covers
            # every native main attempt. Partial proxy coverage keeps native
            # rows so uncovered usage is never silently discarded; the
            # authoritative billing summary reports the uncovered host usage.
            if len(proxy_rows) >= len(native_main_attempts):
                proxy_coverage = "full"
                existing = [row for row in existing if not _is_native_main(row)]
                recovered = [row for row in recovered if not _is_native_main(row)]
            else:
                proxy_coverage = "partial"
            existing_attempt_ids = {
                _billing_identity_key(row.get("attempt_id"))
                for row in existing
                if row.get("attempt_id") is not None
            }
            for proxy_row in proxy_rows:
                proxy_attempt_key = _billing_identity_key(proxy_row.get("attempt_id"))
                if proxy_attempt_key in existing_attempt_ids:
                    continue
                existing_attempt_ids.add(proxy_attempt_key)
                recovered.append(proxy_row)
        else:
            proxy_coverage = "no_billable_proxy_rows"
    if converted.session_id and converted.session_id != run_id:
        session_ids.add(converted.session_id)
    session_ids.update(previous_summary.get("host_session_ids") or ())

    rows: dict[tuple[str, str, int], dict[str, Any]] = {}
    for source in (existing, recovered, overhead):
        for row in source:
            key = _billing_revision_key(row)
            if key not in replaced_keys:
                rows.setdefault(key, dict(row))
    # Preserve both lifecycle revisions on disk and count the physical attempt once.
    attempts = {
        (bucket, _billing_identity_key(row["attempt_id"]) if row.get("attempt_id") else identity)
        for (bucket, identity, _), row in rows.items()
    }
    main_count = sum(bucket == "M" for bucket, _ in attempts)
    semantic_count = len(attempts) - main_count
    authoritative_pricing_dir = _resolve_authoritative_pricing_dir(
        metadata, pricing_dir
    )
    authoritative_billing: dict[str, Any] | None = None
    authoritative_billing_error: str | None = None
    if authoritative_pricing_dir is not None:
        try:
            auth_mod = _load_authoritative_billing_mod()
            pricing_tables = auth_mod.load_authoritative_pricing(
                authoritative_pricing_dir
            )
            proxy_ledger_rows: list[dict[str, Any]] = []
            if proxy_log_path.is_file():
                proxy_ledger_rows = [
                    row for _, row in read_ndjson_records(proxy_log_path)
                ]
            require_gateway = bool(metadata.get("deepseek_gateway_used")) or (
                proxy_log_path.is_file()
            )
            authoritative_billing = auth_mod.compute_authoritative_billing_rows(
                physical_rows=list(rows.values()),
                proxy_rows=proxy_ledger_rows,
                pricing_tables=pricing_tables,
                host=canonical,
                require_gateway=require_gateway,
            )
        except Exception as exc:  # noqa: BLE001
            authoritative_billing = None
            authoritative_billing_error = f"{type(exc).__name__}: {exc}"
        else:
            # Authoritative bucket attribution (subagent/title/compaction in M,
            # only tool_intent/tool_f6 in semantic) avoids miscounting native
            # host sub-roles as semantic requests.
            main_count = int(
                authoritative_billing["main_bucket_M"]["attempt_count"]
            )
            semantic_count = int(
                authoritative_billing["semantic_bucket"]["attempt_count"]
            )
    valid_logs = bool(stream_rows or extra_logs) and not incomplete and not stream_warnings
    recovery_status = "recovered" if rows else "zero_confirmed" if valid_logs else "unknown"
    if not sealed and list(rows.values()) != original_existing:
        _atomic_write_text(physical_path, "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows.values()
        ))
    summary: dict[str, Any] = {
        "attempt_id": metadata.get("attempt_id") or attempt_dir.name,
        "run_id": run_id,
        "host": canonical,
        "model_revision": model_revision,
        "host_session_ids": sorted(session_ids),
        "dsh_home": str(dsh_home.absolute()) if dsh_home is not None else None,
        "scratch_dir": str(scratch_dir.absolute()) if scratch_dir is not None else None,
        "main_request_count": main_count,
        "semantic_request_count": semantic_count,
        "total_physical_requests": len(attempts),
        "proxy_coverage": proxy_coverage,
        "recovery_status": recovery_status,
        "failure_reason": failure_reason or metadata.get("failure_reason") or "",
        "recovered_at": datetime.now(timezone.utc).isoformat(),
    }
    if authoritative_billing is not None:
        summary["authoritative_billing"] = authoritative_billing
    if authoritative_pricing_dir is not None:
        summary["pricing_dir"] = str(authoritative_pricing_dir)
    if authoritative_billing_error is not None:
        summary["authoritative_billing_error"] = authoritative_billing_error
    if collect_warnings:
        summary["collection_warnings"] = list(collect_warnings)
    if canonical == "codex":
        unresolved_count = _extract_codex_unresolved_inference_count(
            (*collect_warnings, *converted.conversion_warnings)
        )
        summary["codex_unresolved_inference_count"] = unresolved_count or 0
        summary["unresolved_inference_count"] = unresolved_count or 0
        summary["codex_home"] = (
            str(codex_home.absolute()) if codex_home is not None else None
        )
    if not sealed:
        if authoritative_billing is not None and authoritative_pricing_dir is not None:
            _atomic_write_text(
                telemetry / "authoritative_billing.json",
                json.dumps(
                    _authoritative_billing_artifact_payload(
                        authoritative_billing,
                        pricing_dir=authoritative_pricing_dir,
                        require_gateway=(
                            bool(metadata.get("deepseek_gateway_used"))
                            or proxy_log_path.is_file()
                        ),
                        formal_required=False,
                    ),
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
            )
        _atomic_write_text(summary_path, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


def _persist_failed_attempt_billing(
    attempt_dir: Path,
    error: Exception,
    *,
    gateway_unfrozen: bool = False,
    **kwargs: Any,
) -> None:
    if gateway_unfrozen:
        # The gateway drain failed, so its proxy ledger may still be written by
        # surviving daemon handlers. Never read it as stable evidence; record
        # an explicit incomplete summary without touching the mutable ledger.
        try:
            attempt_path = Path(attempt_dir)
            telemetry = attempt_path / "telemetry"
            telemetry.mkdir(parents=True, exist_ok=True)
            host_raw = kwargs.get("host")
            canonical_host = (
                canonical_harness_name(host_raw)
                if isinstance(host_raw, str)
                else None
            )
            summary: dict[str, Any] = {
                "attempt_id": attempt_path.name,
                "run_id": kwargs.get("run_id"),
                "host": canonical_host or host_raw,
                "model_revision": kwargs.get("model_revision"),
                "recovery_status": "billing_incomplete",
                "status": "billing_incomplete",
                "reason": "gateway_drain_failed_unfrozen_ledger",
                "gateway_unfrozen": True,
                "failure_reason": f"{type(error).__name__}: {error}",
                "recorded_at": datetime.now(timezone.utc).isoformat(),
            }
            _atomic_write_text(
                telemetry / "failed_attempt_billing.json",
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            )
        except Exception as recovery_error:
            try:
                error.add_note(
                    f"Failed-attempt billing recovery also failed: {recovery_error}"
                )
            except Exception:
                pass
        return
    try:
        recover_failed_attempt_billing(
            attempt_dir, failure_reason=f"{type(error).__name__}: {error}", **kwargs
        )
    except Exception as recovery_error:
        try:
            error.add_note(f"Failed-attempt billing recovery also failed: {recovery_error}")
        except Exception:
            pass


def _unique_overhead_attempt_count(rows: Sequence[Mapping[str, Any]]) -> int:
    """Count unique logical overhead attempts so pending+terminal rows are never double-counted."""

    seen: set[str] = set()
    unidentified = 0
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        aid = row.get("attempt_id")
        if isinstance(aid, (list, tuple)) and aid:
            seen.add(json.dumps(list(aid), ensure_ascii=False))
        elif isinstance(aid, str) and aid.strip():
            seen.add(aid.strip())
        else:
            unidentified += 1
    return len(seen) + unidentified


def _load_task_judge_spec(w0_dir: Path) -> dict[str, Any] | None:
    spec_path = Path(w0_dir).parent / "judge_pkg" / "judge_spec.json"
    if not spec_path.is_file():
        return None
    try:
        data = json.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    return dict(data) if isinstance(data, Mapping) else None


def _has_in_run_content_judge(judge_spec: Mapping[str, Any] | None) -> bool:
    """Only tasks whose judge spec names the dev content judge are judged in-run.

    Formal packages are judged offline by their own gate; calling the dev judge
    on them would raise after the paid run had already finished.
    """
    if not isinstance(judge_spec, Mapping):
        return False
    entry = str(judge_spec.get("content_judge_entrypoint") or "")
    return entry.endswith("content_judges.py:evaluate_task_artifact")


_ASSET_SCAN_MAX_BYTES = 2 * 1024 * 1024


def _asset_path_forms(root: Path) -> list[str]:
    """Spellings of one directory that task files use: Windows, JSON-escaped, slash, WSL."""
    win = str(root).replace("/", "\\").rstrip("\\")
    slash = win.replace("\\", "/")
    forms = [win.replace("\\", "\\\\"), win, slash]
    if len(win) > 2 and win[1] == ":":
        forms.append(f"/mnt/{win[0].lower()}{slash[2:]}")
    return forms


def _privatize_task_assets(
    work_dir: Path,
    private_root: Path,
    *,
    assets_root: Path,
    manifest_path: Path,
) -> list[tuple[Path, bytes, bytes]]:
    """Give one run its own copy of the shared task assets its workspace names.

    Workspace files that point into ``assets_root`` are rewritten to point into
    ``private_root``; only files listed in the frozen manifest are copied (and
    hash-checked), so leftovers that earlier runs wrote into the shared folder
    never reach this run. The shared originals are only read. Returns
    ``(file, original bytes, rewritten bytes)`` for :func:`_restore_task_asset_refs`.
    """
    work_dir = Path(work_dir)
    src_forms = _asset_path_forms(assets_root)
    dst_forms = _asset_path_forms(private_root)
    name_res = [
        re.compile(re.escape(form) + r"(?:\\\\|\\|/)([^\\/\"'\s<>|:*?]+)", re.IGNORECASE)
        for form in src_forms
    ]
    src_res = [re.compile(re.escape(form), re.IGNORECASE) for form in src_forms]
    marker = assets_root.name.casefold().encode("utf-8")
    hits: list[tuple[Path, bytes, str]] = []
    names: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(work_dir):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for fname in filenames:
            path = Path(dirpath) / fname
            try:
                if path.is_symlink() or path.stat().st_size > _ASSET_SCAN_MAX_BYTES:
                    continue
                raw = path.read_bytes()
            except OSError:
                continue
            if marker not in raw.lower():
                continue
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            found = {m.group(1) for rx in name_res for m in rx.finditer(text)}
            if found:
                names |= found
                hits.append((path, raw, text))
    if not hits:
        return []
    try:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"task_assets_manifest_unreadable: {manifest_path}: {exc}") from exc
    assets = manifest.get("assets") if isinstance(manifest, Mapping) else None
    if not isinstance(assets, Mapping):
        raise RuntimeError(f"task_assets_manifest_invalid: {manifest_path}")
    for name in sorted(names):
        entry = next((v for k, v in assets.items() if k.casefold() == name.casefold()), None)
        if not isinstance(entry, Mapping) or not isinstance(entry.get("files"), Mapping):
            raise RuntimeError(f"task_assets_not_in_manifest: {name}")
        for rel, digest in entry["files"].items():
            src = Path(assets_root) / name / rel
            dst = Path(private_root) / name / rel
            data = src.read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise RuntimeError(f"task_asset_changed_since_manifest: {src}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
    rewritten: list[tuple[Path, bytes, bytes]] = []
    for path, raw, text in hits:
        new_text = text
        for rx, dst_form in zip(src_res, dst_forms):
            new_text = rx.sub(lambda _m, s=dst_form: s, new_text)
        new_raw = new_text.encode("utf-8")
        path.write_bytes(new_raw)
        rewritten.append((path, raw, new_raw))
    return rewritten


def _restore_task_asset_refs(
    rewritten: Sequence[tuple[Path, bytes, bytes]], *, assets_root: Path, private_root: Path
) -> None:
    """Point rewritten files back at the shared folder so W1 shows only the agent's edits."""
    src_forms = _asset_path_forms(assets_root)
    dst_forms = _asset_path_forms(private_root)
    for path, original, ours in rewritten:
        try:
            current = path.read_bytes()
        except OSError:
            continue
        if current == ours:
            path.write_bytes(original)
            continue
        try:
            text = current.decode("utf-8")
        except UnicodeDecodeError:
            continue
        for src_form, dst_form in zip(src_forms, dst_forms):
            text = text.replace(dst_form, src_form)
        path.write_bytes(text.encode("utf-8"))


def _resolve_observed_model_id(
    converted: ConvertedRunTelemetry, configured_model_id: str
) -> str:
    for row in getattr(converted, "physical_requests", ()) or ():
        if not isinstance(row, Mapping):
            continue
        role = str(row.get("role") or "")
        if role not in ("", "main_agent", "main"):
            continue
        for key in ("resolved_model_id", "model_id", "model_revision"):
            val = row.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return configured_model_id


def _init_ephemeral_git_baseline(work_dir: Path) -> bool:
    """Initialize an ephemeral baseline .git repo when W0 comes from git archive."""

    git_dir = work_dir / ".git"
    if git_dir.exists():
        return False
    env = {
        **os.environ,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_DATE": "2026-01-01T00:00:00Z",
        "GIT_COMMITTER_DATE": "2026-01-01T00:00:00Z",
    }
    for cmd in (
        ["git", "init", "-q"],
        ["git", "config", "user.name", "rq4"],
        ["git", "config", "user.email", "rq4@local"],
        ["git", "config", "core.autocrlf", "false"],
        ["git", "add", "-A"],
        ["git", "commit", "-q", "--allow-empty", "-m", "chore: initial W0 baseline"],
    ):
        proc = subprocess.run(
            cmd,
            cwd=work_dir,
            env=env,
            capture_output=True,
            text=True,
            timeout=None,  # large workspaces (T0368/T0369) need >30 s to stage
        )
        if proc.returncode != 0:
            _remove_ephemeral_git_dir(work_dir)
            return False
    return git_dir.is_dir()


def _remove_ephemeral_git_dir(work_dir: Path) -> None:
    git_dir = work_dir / ".git"
    if not git_dir.exists():
        return

    def _on_err(func: Any, target: str, _exc: Any) -> None:
        try:
            os.chmod(target, 0o666)
        except OSError:
            pass
        func(target)

    shutil.rmtree(git_dir, onexc=_on_err)


def set_reasoning_switch(env: dict[str, str], policy_config: Any) -> None:
    """Never inherited: older policies must get the frames they always had."""

    env.pop("RQ4_FORWARD_REASONING", None)
    if getattr(policy_config, "focused_feedback", False):
        env["RQ4_FORWARD_REASONING"] = "1"


DEFAULT_TASK_TIMEOUT_SEC: float = 360.0


def read_task_timeout_sec(
    judge_spec: Mapping[str, Any] | None,
    *,
    default: float = DEFAULT_TASK_TIMEOUT_SEC,
) -> float:
    """Resolve frozen per-task wall-clock timeout from ``judge_spec.json`` (DECISIONS.md Q3)."""
    if isinstance(judge_spec, Mapping):
        raw = judge_spec.get("timeout_sec")
        if raw is not None and not isinstance(raw, bool):
            try:
                val = float(raw)
                if val > 0:
                    return val
            except (TypeError, ValueError):
                pass
    return float(default)


def run_single_live_trial(
    *,
    exp_root: Path,
    batch_id: str,
    task_id: str,
    host: str,
    arm: str,
    repeat_idx: int,
    run_id: str,
    w0_dir: Path,
    pricing_path: Path,
    repo_root: Path = _REPO_ROOT,
    model: str | None = None,
    executable_path: Path | None = None,
    dsh_entry_js: Path | None = None,
    anthropic_base_url: str | None = None,
    use_deepseek_gateway: bool = False,
    require_deepseek_gateway: bool = False,
    deepseek_gateway_upstream: str = "https://api.deepseek.com",
    deepseek_api_key: str | None = None,
    allow_live_claude_api: bool = False,
    verify_binary: bool = True,
    disk_budget_bytes: int = 512 * 1024 * 1024,
    timeout_s: float | None = None,
    honor_judge_timeout: bool = False,
    semantic_runtime: SemanticRuntime | None = None,
    use_live_semantic: bool = False,
    enable_f6_online_llm: bool = False,
    policy_config: OnlinePolicyConfig | None = None,
    tracker: UniversalTrustedFactsTracker | None = None,
    live_work_dir: Path | None = None,
    isolate_work_dir: bool | None = None,
    enable_os_sandbox: bool | None = None,
    init_ephemeral_git: bool | None = None,
    executor: Callable[..., Any] | None = None,
    judge_evaluator: Callable[[Path, dict[str, Any]], dict[str, Any]] | None = None,
    converted_override: ConvertedRunTelemetry | None = None,
    task_assets_root: Path | None = None,
    task_assets_manifest: Path | None = None,
    agent_python_base: Path | None = None,
) -> LiveTrialResult:
    """Execute one run end-to-end through the 10-step RQ4 Stage 2 state machine.

    Sandboxed runs (and any run given ``agent_python_base``) give the agent
    its own Python: a fresh venv under the run's scratch on the read-only base
    (default ``E:\\rq4-experiments\\tools\\agent-python\\base``), deleted after the run.
    """

    canonical = canonical_harness_name(host)
    if canonical is None:
        raise ValueError(f"unsupported_host: {host!r}")
    parsed_arm = parse_arm(arm)
    if require_deepseek_gateway:
        if canonical in {"claude", "codex", "opencode"} and not use_deepseek_gateway:
            raise ValueError(
                "require_deepseek_gateway=True forbids non-gateway mode for gateway hosts"
            )
        if use_deepseek_gateway or canonical in {"claude", "codex", "opencode"}:
            _validate_formal_remote_deepseek_url(
                deepseek_gateway_upstream, label="deepseek_gateway_upstream"
            )
        if use_live_semantic and parsed_arm not in {
            AblationArm.VANILLA,
            AblationArm.EMPTY_PLUGIN,
        }:
            _validate_formal_remote_deepseek_url(
                _LIVE_SEMANTIC_DEEPSEEK_BASE_URL,
                label="live_semantic_base_url",
            )

    flusher_mod = _load_flusher_mod()
    launchers_mod = _load_launchers_mod()
    recompute_mod = _load_recompute_mod()
    _, workspace_packer = _load_packer_mods()
    gw_mod = (
        _load_deepseek_gateway_mod()
        if (use_deepseek_gateway or require_deepseek_gateway)
        else None
    )

    ensure_experiment_tree(exp_root)
    pricing_table = recompute_mod.load_pricing_table(pricing_path)
    rpaths = run_artifact_paths(
        exp_root, batch_id, task_id, canonical, arm, repeat_idx, run_id
    )
    rpaths.run_dir.mkdir(parents=True, exist_ok=True)
    rpaths.telemetry_dir.mkdir(parents=True, exist_ok=True)

    w0_manifest = json.loads(
        (Path(w0_dir) / "w0_manifest.json").read_text(encoding="utf-8")
    )
    prompt_r = (Path(w0_dir) / "prompt_R.md").read_text(encoding="utf-8")
    if policy_config is not None and bool(
        getattr(policy_config, "terse_prompt_baseline", False)
    ):
        prompt_r = prompt_r + TERSE_PROMPT_BASELINE_SUFFIX
    judge_spec = _load_task_judge_spec(Path(w0_dir))
    turn_protocol, scripted_followups = launchers_mod.resolve_task_turn_protocol(
        judge_spec, w0_manifest
    )
    # Align wall-clock timeout with DECISIONS.md Q3 & external_baselines_runner.py
    # when honor_judge_timeout=True (or explicit timeout_s is provided); keep
    # legacy unbounded default when callers omit both so existing callers/tests
    # stay backwards-compatible.
    if timeout_s is not None:
        effective_timeout_s = float(timeout_s)
        recorded_timeout_sec: float | None = float(timeout_s)
    elif honor_judge_timeout:
        effective_timeout_s = read_task_timeout_sec(judge_spec)
        recorded_timeout_sec = effective_timeout_s
    else:
        effective_timeout_s = float("inf")
        recorded_timeout_sec = None
    artifact_modality = str(
        (judge_spec.get("artifact_modality") if isinstance(judge_spec, Mapping) else None)
        or w0_manifest.get("artifact_modality")
        or "mixed"
    )

    work_dir_nonce: str | None = None
    use_isolated_nonce = (
        (executor is None and anthropic_base_url is None)
        if isolate_work_dir is None
        else bool(isolate_work_dir)
    )
    if enable_os_sandbox is None:
        enable_os_sandbox = (
            os.name == "nt" and executor is None and anthropic_base_url is None
            and use_isolated_nonce
        )
    exec_work_dir: Path | None = None
    scratch_dir: Path | None = None
    if live_work_dir is not None:
        exec_work_dir = Path(live_work_dir)
    elif use_isolated_nonce:
        work_dir_nonce = uuid.uuid4().hex[:12]
        if not enable_os_sandbox:
            exec_work_dir = live_work_dir_for_run(exp_root, run_id, nonce=work_dir_nonce)
    else:
        exec_work_dir = live_work_dir_for_run(exp_root, run_id)
    if not enable_os_sandbox or work_dir_nonce is None:
        scratch_dir = scratch_dir_for_run(exp_root, run_id, nonce=work_dir_nonce)
    state_dir = rpaths.telemetry_dir

    locked_version = sorted(EXPERIMENT_LOCKED_HARNESS_VERSIONS[canonical])[0]
    binary_sha = EXPERIMENT_LOCKED_BINARY_SHA256[canonical]
    if model:
        model_revision = model
    elif use_deepseek_gateway:
        model_revision = (
            "deepseek-flash"
            if canonical in {"claude", "codex"}
            else (
                "deepseek/deepseek-flash"
                if canonical == "opencode"
                else _DEFAULT_DSH_MODEL
            )
        )
    else:
        model_revision = (
            "claude-sonnet-4-5-mock"
            if canonical == "claude"
            else (
                "gpt-6.1-sol"
                if canonical == "codex"
                else (
                    "deepseek/deepseek-flash"
                    if canonical == "opencode"
                    else _DEFAULT_DSH_MODEL
                )
            )
        )

    canonical_gw_model: str | None = None
    if require_deepseek_gateway and canonical == "dsh":
        raw_dsh_model = model_revision.strip()
        if "/" in raw_dsh_model:
            model_prefix = raw_dsh_model.split("/", 1)[0].strip().casefold()
            if model_prefix not in _DSH_DEEPSEEK_MODEL_PREFIXES:
                raise ValueError(
                    "dsh model_revision must use a deepseek provider prefix in "
                    f"formal mode, got {model_revision!r}"
                )
    if use_deepseek_gateway or require_deepseek_gateway:
        assert gw_mod is not None
        canonical_gw_model = gw_mod.normalize_deepseek_model(model_revision)

    resolved_gw_key = ""
    if use_deepseek_gateway:
        resolved_gw_key = str(
            deepseek_api_key
            or os.environ.get("ANALYSIS_API_KEY")
            or os.environ.get("DEEPSEEK_API_KEY")
            or ""
        ).strip()
        if not resolved_gw_key:
            raise RuntimeError("missing_deepseek_api_key")

    proxy_log_path = rpaths.telemetry_dir / "proxy_physical_requests.jsonl"
    # Claude Code's A.1/C.1 pre-execution proof requires the runner tracker to
    # learn when a tool_result actually enters a later /v1/messages request.
    # The tracker is created in Step 4 after the gateway starts in Step 2, so
    # the gateway observer dereferences this ref cell once it is populated.
    tracker_ref: list[Any] = [tracker]
    claude_tool_result_observer: Callable[[str], None] | None = None
    if (
        use_deepseek_gateway
        and canonical == "claude"
        and parsed_arm is not AblationArm.VANILLA
    ):
        def _observe_claude_tool_result(tool_use_id: str) -> None:
            active_tracker = tracker_ref[0]
            if active_tracker is not None:
                active_tracker.mark_tool_result_visible(tool_use_id)

        claude_tool_result_observer = _observe_claude_tool_result
    upstream_evidence_observer: Callable[[Mapping[str, Any]], None] | None = None
    if (
        use_deepseek_gateway
        and parsed_arm is not AblationArm.VANILLA
    ):
        def _observe_upstream_evidence(row: Mapping[str, Any]) -> None:
            active_tracker = tracker_ref[0]
            if active_tracker is not None:
                active_tracker.observe_upstream_evidence(row)

        upstream_evidence_observer = _observe_upstream_evidence
    pre_run_memory_commit: dict[str, Any] | None = None
    if os.name == "nt":
        try:
            pre_run_memory_commit = (
                _load_windows_sandbox_mod().get_windows_memory_commit_status()
            )
        except OSError:
            pre_run_memory_commit = None

    # Step 1: Reserve disk headroom before writing W1 / running subprocess.
    reserve_disk_budget(
        exp_root,
        reservation_id=run_id,
        bytes_needed=disk_budget_bytes,
    )
    blind_dir: Path | None = None
    live_run = None
    slot_lease = None
    gateway_handle = None
    gateway_translation_stats: dict[str, int] | None = None
    gateway_close_attempted = False
    gateway_drained = True
    sandbox_retained_dirs: list[Path] = []
    assets_root = Path(task_assets_root or Path(exp_root) / "caches" / "task_assets")
    private_assets_root: Path | None = None
    rewritten_asset_refs: list[tuple[Path, bytes, bytes]] = []
    agent_python: dict[str, Any] | None = None
    agent_python_dir: Path | None = None
    recover_billing_on_error = False
    codex_home_env_path: Path | None = None
    codex_auth_thread_ids: list[str] = []
    try:
        if enable_os_sandbox:
            acl_key = os.path.normcase(str(exp_root.resolve()))
            with _SANDBOX_ACLS_LOCK:
                wsbx = _load_windows_sandbox_mod()
                if acl_key not in _SANDBOX_ACLS_INITIALIZED:
                    statuses = wsbx.ensure_experiment_sandbox_acls(exp_root)
                    acl_errors = {
                        path: status for path, status in (statuses or {}).items()
                        if status.startswith("error:")
                    }
                    if acl_errors:
                        raise RuntimeError(f"experiment sandbox ACL setup failed: {acl_errors}")
                    _SANDBOX_ACLS_INITIALIZED.add(acl_key)
            slot_lease = wsbx.acquire_sandbox_slot(exp_root / "tmp" / "sbx_locks")
            if exec_work_dir is None:
                # Slot-indexed layout: shared tmp stays kernel-denied while
                # ancestor listing under slots/s<idx> remains available.
                exec_work_dir = live_work_dir_for_run(
                    exp_root,
                    run_id,
                    nonce=work_dir_nonce,
                    slot_idx=slot_lease.slot_idx,
                )
            if scratch_dir is None:
                scratch_dir = scratch_dir_for_run(
                    exp_root,
                    run_id,
                    nonce=work_dir_nonce,
                    slot_idx=slot_lease.slot_idx,
                )
            slot_parent = exp_root / "slots" / f"s{slot_lease.slot_idx}"
            if (
                exec_work_dir.parent.parent == slot_parent
                or scratch_dir.parent == slot_parent
            ):
                wsbx.ensure_slot_parent_acl(
                    slot_parent,
                    slot_idx=slot_lease.slot_idx,
                )
                # A run that died before its cleanup leaves its workspace and
                # scratch readable to the next run in this slot.
                stale = wsbx.revoke_stale_slot_entries(
                    slot_parent,
                    keep=(
                        exec_work_dir.parent if work_dir_nonce is not None else exec_work_dir,
                        scratch_dir,
                        state_dir,
                    ),
                )
                if stale:
                    warnings.warn(
                        f"revoked sandbox access to {len(stale)} stale entries in {slot_parent}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            slot_work_dir = exec_work_dir.parent if work_dir_nonce is not None else exec_work_dir
            sandbox_retained_dirs.append(slot_work_dir)
            wsbx.prepare_isolated_slot_dir(slot_work_dir, slot_idx=slot_lease.slot_idx)
            # The governed bridge derives its pipe address from this known path.
            for directory in (scratch_dir, state_dir):
                sandbox_retained_dirs.append(directory)
                wsbx.prepare_isolated_slot_dir(directory, slot_idx=slot_lease.slot_idx)
        if exec_work_dir is None:
            raise RuntimeError("exec_work_dir was not resolved")
        assert scratch_dir is not None

        # Step 2: Copy W0 -> isolated live_work_dir BEFORE build_launch_spec
        # writes host-scoped hook files (e.g. .codex/hooks.json) into it.
        workspace_packer.create_independent_w1_workdir(w0_dir, exec_work_dir)
        if enable_os_sandbox and slot_lease is not None:
            # Personal Claude Code runtime history stays on disk for exact
            # W0/W1 tree parity, but every sandboxed agent is denied read
            # access at the OS kernel level via an NTFS DENY ACE.
            for personal_path in workspace_packer.personal_claude_runtime_paths(
                exec_work_dir
            ):
                wsbx.deny_path_for_sandbox(personal_path)
        _, w0_entries = workspace_packer.compute_tree_manifest(
            Path(w0_dir) / "workspace"
        )
        # Each run reads its own copy of the shared task assets (scratch is
        # private to the run and allowed by the workspace-isolation floor).
        private_assets_root = scratch_dir / "task_assets"
        rewritten_asset_refs = _privatize_task_assets(
            exec_work_dir,
            private_assets_root,
            assets_root=assets_root,
            manifest_path=Path(
                task_assets_manifest
                or assets_root.parent / "task_assets_manifest.json"
            ),
        )
        for path, _original, ours in rewritten_asset_refs:
            rel = path.relative_to(exec_work_dir).as_posix()
            if rel in w0_entries:
                w0_entries[rel] = {
                    **w0_entries[rel],
                    "sha256": hashlib.sha256(ours).hexdigest(),
                    "size": len(ours),
                }
        # The agent's python/pip: its own venv, never the bridge's interpreter.
        if enable_os_sandbox or agent_python_base is not None:
            agent_py_mod = _load_agent_python_mod()
            base = Path(agent_python_base or agent_py_mod.DEFAULT_AGENT_PYTHON_BASE)
            if enable_os_sandbox:
                base_key = os.path.normcase(str(base.resolve()))
                with _SANDBOX_ACLS_LOCK:
                    if base_key not in _AGENT_PYTHON_ACLS_INITIALIZED:
                        wsbx.deny_tree_writes_for_sandbox(base)
                        _AGENT_PYTHON_ACLS_INITIALIZED.add(base_key)
            agent_python_dir = scratch_dir / "python"
            agent_python = agent_py_mod.prepare_run_python(base, agent_python_dir)
            agent_python["site_packages_before"] = sorted(
                p.name for p in (agent_python_dir / "Lib" / "site-packages").iterdir()
            )
        ephemeral_git_created = (
            _init_ephemeral_git_baseline(exec_work_dir)
            if (executor is None if init_ephemeral_git is None else bool(init_ephemeral_git))
            else False
        )

        if use_deepseek_gateway:
            assert gw_mod is not None
            assert canonical_gw_model is not None
            gateway_handle = gw_mod.start_deepseek_gateway(
                api_key=resolved_gw_key,
                log_path=proxy_log_path,
                upstream_base_url=deepseek_gateway_upstream,
                usage_role="main_agent",
                on_anthropic_tool_result_observed=claude_tool_result_observer,
                on_upstream_evidence=upstream_evidence_observer,
                allowed_models=frozenset({canonical_gw_model}),
            )
            gateway_drained = False

        # Step 3: LaunchSpec validates SHA-256, version, and local mock guard.
        launch_base_env = dict(os.environ)
        launch_base_env["RQ4_ISOLATED_WORK_ROOT"] = str(exec_work_dir.resolve())
        launch_base_env["RQ4_ISOLATED_SCRATCH_ROOT"] = str(scratch_dir.resolve())
        launch_base_env["RQ4_ISOLATED_WORK_PARENTS"] = os.pathsep.join(
            [
                str((Path(exp_root) / "slots").resolve()),
                str((Path(exp_root) / "tmp").resolve()),
                str((Path(exp_root) / "tmp" / "live_work").resolve()),
                str((Path(exp_root) / "tmp" / "lw").resolve()),
            ]
        )
        set_reasoning_switch(launch_base_env, policy_config)
        spec = launchers_mod.build_launch_spec(
            host=canonical,
            arm=arm,
            prompt=prompt_r,
            live_w1_dir=exec_work_dir,
            scratch_dir=scratch_dir,
            state_dir=state_dir,
            run_id=run_id,
            repo_root=repo_root,
            executable_path=executable_path,
            dsh_entry_js=dsh_entry_js,
            model=model_revision if use_deepseek_gateway else model,
            anthropic_base_url=anthropic_base_url,
            deepseek_gateway_url=(
                f"http://127.0.0.1:{gateway_handle.port}"
                if gateway_handle is not None
                else None
            ),
            allow_live_claude_api=allow_live_claude_api,
            base_env=launch_base_env,
            verify_binary=verify_binary,
            sandbox_slot_idx=slot_lease.slot_idx if slot_lease is not None else None,
            turn_protocol=turn_protocol,
            scripted_followup_prompts=scripted_followups,
            agent_python_dirs=(
                tuple(Path(p) for p in agent_python["path_dirs"]) if agent_python else ()
            ),
            agent_virtual_env=agent_python_dir if agent_python else None,
            include_codex_post_compact=True,
        )
        if canonical == "codex":
            raw_codex_home = str(spec.env.get("CODEX_HOME") or "").strip()
            codex_home_env_path = Path(raw_codex_home) if raw_codex_home else None

        # Step 4: Initialize TelemetryFlusher, Binding, and runner (non-vanilla only).
        flusher = flusher_mod.TelemetryFlusher(rpaths, tmp_dir=exp_root / "tmp")
        denied_observer = UniversalDeniedObserver(host=canonical, flusher=flusher)
        emitter = flusher.make_tool_overhead_emitter()

        if tracker is None and parsed_arm is not AblationArm.VANILLA:
            tracker = UniversalTrustedFactsTracker(host=canonical, flusher=flusher)
        elif tracker is not None and tracker._flusher is None:
            tracker._flusher = flusher
        tracker_ref[0] = tracker
        if tracker is not None and parsed_arm not in {
            AblationArm.VANILLA,
            AblationArm.EMPTY_PLUGIN,
            AblationArm.NO_BLOCK,
        }:
            tracker.record_authorization()

        root_scope = (canonical, run_id, spec.session_uuid, "main", 0)
        caps = _capabilities_for_host(canonical)
        root_key = SessionKey(
            host=canonical,
            run_id=run_id,
            session_id=spec.session_uuid,
            actor="main",
            generation=0,
            arm=arm,
            revision=POLICY_REVISION,
            version=locked_version,
        )
        policy_cfg = (
            policy_config
            if policy_config is not None
            else stage2_policy_for_arm(
                parsed_arm,
                policy_revision=POLICY_REVISION,
                intent_model=INTENT_MODEL_ID,
                f6_semantic_model=F6_MODEL_ID,
                enable_f6_online=True,
                enable_f6_online_llm=bool(enable_f6_online_llm),
            )
        )
        if parsed_arm is not AblationArm.VANILLA:
            ledger = TrajectoryLedger(
                task_id=task_id,
                harness=canonical,
                model_id=model_revision,
                repeat_idx=repeat_idx,
            )
            eff_semantic = semantic_runtime
            if parsed_arm is not AblationArm.EMPTY_PLUGIN:
                if use_live_semantic:
                    if eff_semantic is not None:
                        if bool(getattr(eff_semantic, "test_only", False)) or isinstance(
                            getattr(eff_semantic, "intent_provider", None),
                            _LocalMockIntentProvider,
                        ):
                            raise RuntimeError("live_semantic_forbids_local_mock")
                    else:
                        eff_semantic = build_live_deepseek_semantic_runtime(
                            emit=emitter,
                            api_base=_LIVE_SEMANTIC_DEEPSEEK_BASE_URL,
                            timeout_s=25.0,
                            run_timeout_s=effective_timeout_s,
                            include_f6_client=_policy_needs_f6_client(
                                parsed_arm, policy_cfg
                            ),
                        )
                elif eff_semantic is None:
                    eff_semantic = build_local_mock_semantic_runtime(emit=emitter)

            root_binding = Binding(
                scope=root_scope,
                version=locked_version,
                arm=parsed_arm,
                revision=POLICY_REVISION,
                ledger=ledger,
                audit_path=rpaths.audit_jsonl_path,
                semantic=eff_semantic,
                capabilities=caps,
                path_platform="windows" if os.name == "nt" else "posix",
                policy_config=policy_cfg,
            )
            live_run = serve_rq4_run(
                state_dir,
                {root_key: root_binding},
                observed_versions={canonical: locked_version},
                observed_binary_digests={canonical: binary_sha},
                adopt_host_session_id=True,
                event_enricher=tracker.enrich_event if tracker is not None else None,
                dispatch_observer=denied_observer,
            )
            # ReceiptStore creates its v2 SQLite schema lazily on first access;
            # force initialization before launch so an instant subprocess crash
            # with zero hook calls still flushes against a valid empty DB.
            ReceiptStore(rpaths.telemetry_dir).session(root_key)

        excluded_rel_paths: set[str] = set()
        if ephemeral_git_created:
            excluded_rel_paths.add(".git")
        for cleanup_path in getattr(spec, "temp_cleanup_paths", ()) or ():
            try:
                rel = Path(cleanup_path).relative_to(exec_work_dir).as_posix()
            except ValueError:
                continue
            excluded_rel_paths.add(rel)

        def _filtered_entries(entries: Mapping[str, Any]) -> dict[str, Any]:
            if not excluded_rel_paths:
                return dict(entries)
            return {
                k: v
                for k, v in entries.items()
                if k not in excluded_rel_paths
                and not any(
                    ex.startswith(k.rstrip("/") + "/")
                    or k.startswith(ex.rstrip("/") + "/")
                    for ex in excluded_rel_paths
                )
            }

        w0_filtered = _filtered_entries(w0_entries)

        def _w1_changed() -> bool:
            _, now_entries = workspace_packer.compute_tree_manifest(exec_work_dir)
            return _filtered_entries(now_entries) != w0_filtered

        # Snapshot every pre-existing raw DSH session log so stale ghost sessions
        # (including multiple prior roots) are never attributed to this trial.
        dsh_preexisting_logs: set[Path] = set()
        if canonical == "dsh" and spec.dsh_home is not None:
            dsh_preexisting_logs = {
                p.resolve() for p in _list_dsh_session_files(spec.dsh_home)
            }

        # Step 5: Monotonic timed execution + max-3 standardized follow-ups.
        t_exec = time.monotonic()
        exec_res = launchers_mod.run_with_followup_policy(
            spec,
            executor=executor,
            workspace_changed_fn=_w1_changed,
            timeout_s=effective_timeout_s,
        )
        recover_billing_on_error = True
        wall_clock_ms = (time.monotonic() - t_exec) * 1000.0
        if gateway_handle is not None:
            gateway_close_attempted = True
            try:
                gateway_handle.close(drain_timeout=_GATEWAY_DRAIN_TIMEOUT_S)
            except Exception:
                # Preserve captured stdout/native-stream evidence for failure
                # diagnostics, then propagate so an un-drained run is never sealed.
                try:
                    combined_stdout = "\n".join(
                        a.stdout for a in exec_res.attempts if a.stdout
                    )
                    stream_path = rpaths.telemetry_dir / "native_stream.jsonl"
                    _atomic_write_text(stream_path, combined_stdout)
                except Exception:
                    pass
                raise
            gateway_drained = True
            translation_stats_fn = getattr(gateway_handle, "translation_stats", None)
            if callable(translation_stats_fn):
                gateway_translation_stats = dict(translation_stats_fn())
            gateway_handle = None
        combined_stdout = "\n".join(a.stdout for a in exec_res.attempts if a.stdout)
        stream_path = rpaths.telemetry_dir / "native_stream.jsonl"
        _atomic_write_text(stream_path, combined_stdout)
        turn_sources = list(exec_res.turn_sources)
        flusher.record_timing_span(
            stage="subprocess_execution",
            latency_ms=wall_clock_ms,
            extra={
                "followup_rounds": exec_res.followup_rounds,
                "timed_out": exec_res.timed_out,
                "clean_exit": exec_res.clean_exit,
                "turn_protocol": turn_protocol,
                "turn_sources": turn_sources,
            },
        )

        # Step 6: Clean launcher artifacts & ephemeral .git BEFORE W1 capture, drain pipe worker, then close live run.
        launchers_mod.cleanup_launch_artifacts(spec)
        if ephemeral_git_created:
            _remove_ephemeral_git_dir(exec_work_dir)
        active_session_keys = [root_key]
        adopted_root_key: SessionKey | None = None
        adopted_sids_snapshot: tuple[str, ...] = ()
        session_gaps: list[dict[str, Any]] = []
        session_semantic_evidence_rows: list[dict[str, Any]] = []
        if live_run is not None:
            # Stop accepting new hook connections and wait for any in-flight semantic/hook handler
            # (e.g. DeepSeek tool_intent / tool_f6 calls) to emit its terminal revision=1 record
            # before finalizing sessions or snapshotting TelemetryFlusher buffers.
            stop_run(
                state_dir,
                join_timeout=max(
                    15.0, min(90.0, float(effective_timeout_s) * 0.5 + 30.0)
                ),
            )
            active_session_keys = list(live_run.sessions.keys())
            adopted_ids = dict(live_run.adopted_session_ids)
            adopted_sids_snapshot = tuple(adopted_ids.values())
            adopted_lineage = dict(live_run.adopted_lineage)
            # Prefer a freshly allocated non-placeholder root key (e.g. OpenCode
            # switching from initial `main` prompt frame to `ses_.../build`),
            # falling back to `root_key` when adopted in-place (e.g. Codex).
            for sk in active_session_keys:
                if (
                    sk != root_key
                    and sk in adopted_ids
                    and adopted_lineage.get(sk.session_id, {}).get("role") == "root"
                ):
                    adopted_root_key = sk
                    break
            if adopted_root_key is None:
                for sk in active_session_keys:
                    if sk in adopted_ids:
                        adopted_root_key = sk
                        break
            live_run.finish()
            for sk, sess in live_run.sessions.items():
                for g in getattr(sess, "gaps", ()) or ():
                    if isinstance(g, Mapping):
                        session_gaps.append({"scope": str(sk), **dict(g)})
                gov = getattr(sess, "governor", None)
                det_sess = getattr(gov, "_session", None)
                for ev_row in getattr(det_sess, "semantic_evidence", ()) or ():
                    if isinstance(ev_row, Mapping):
                        session_semantic_evidence_rows.append(dict(ev_row))
            live_run = None

        # Step 7: Native log conversion -> homogeneous telemetry + cold recovery.
        extra_logs: list[Path] = []
        export_warnings: list[str] = []
        unknown_denial_rows: list[Mapping[str, Any]] = []
        unknown_denial_call_ids: set[str] = set()
        execution_evidence_complete = True
        dsh_auth_roots: list[str] = []
        if canonical == "claude":
            extra_logs = _collect_claude_extra_logs(scratch_dir)
        elif canonical == "codex":
            raw_codex_home = str(spec.env.get("CODEX_HOME") or "").strip()
            codex_home_env_path = Path(raw_codex_home) if raw_codex_home else None
            codex_auth_thread_ids = list(
                dict.fromkeys(
                    [
                        *(
                            sid.strip()
                            for sid in (
                                a.native_session_id for a in exec_res.attempts
                            )
                            if isinstance(sid, str) and sid.strip()
                        ),
                        *_codex_thread_ids_from_stream_path(stream_path),
                    ]
                )
            )
            extra_logs = _collect_codex_rollout_logs(
                scratch_dir,
                codex_home=codex_home_env_path,
                authoritative_thread_ids=codex_auth_thread_ids,
                warnings_out=export_warnings,
            )
        elif canonical == "opencode":
            _export_opencode_sessions(
                exe_path=Path(spec.argv[0]),
                env=spec.env,
                cwd=exec_work_dir,
                scratch_dir=scratch_dir,
                combined_stdout=combined_stdout,
                attempt_session_ids=[a.native_session_id for a in exec_res.attempts],
                adopted_session_ids=adopted_sids_snapshot,
                warnings_out=export_warnings,
            )
            extra_logs = _collect_opencode_exports(scratch_dir)
        elif canonical == "dsh":
            dsh_auth_roots = [
                sid
                for sid in (
                    *(a.native_session_id for a in exec_res.attempts),
                    *adopted_sids_snapshot,
                )
                if isinstance(sid, str) and sid.strip()
            ]
            extra_logs = _collect_dsh_session_logs(
                spec.dsh_home,
                preexisting_paths=dsh_preexisting_logs,
                authoritative_root_session_ids=dsh_auth_roots,
                warnings_out=export_warnings,
            )

        if converted_override is not None:
            converted = converted_override
        else:
            converted = convert_host_native_logs(
                canonical,
                run_id=run_id,
                model_revision=model_revision,
                price_version="v1",
                primary_stream_path=stream_path if combined_stdout else None,
                extra_log_paths=extra_logs,
                tool_overhead_requests=list(flusher._tool_overhead_rows),
                initial_prompt=prompt_r,
                default_cwd=str(exec_work_dir),
                timed_out=bool(exec_res.timed_out),
            )
        if use_deepseek_gateway or proxy_log_path.is_file():
            gateway_ledger_summary = _validate_closed_gateway_ledger(proxy_log_path)
            proxy_terminal_count = int(gateway_ledger_summary["terminal_count"])
        else:
            proxy_terminal_count = 0
        if use_deepseek_gateway and proxy_log_path.is_file():
            proxy_rows = _proxy_terminal_requests_as_physical_rows(
                proxy_log_path,
                run_id=run_id,
                host=canonical,
                model_revision=model_revision,
                price_version="v1",
            )
            if proxy_rows:
                had_native_main = any(
                    row.get("role") == UsageRole.MAIN_AGENT.value
                    for row in converted.physical_requests
                )
                non_main_rows = tuple(
                    row
                    for row in converted.physical_requests
                    if row.get("role") != UsageRole.MAIN_AGENT.value
                )
                warning_tag = (
                    "billing_superseded_by_deepseek_gateway_proxy"
                    if had_native_main
                    else "billing_recovered_from_deepseek_gateway_proxy"
                )
                converted = replace(
                    converted,
                    physical_requests=(*non_main_rows, *proxy_rows),
                    usage_source="deepseek_gateway_proxy",
                    conversion_warnings=tuple(
                        dict.fromkeys(
                            (
                                *converted.conversion_warnings,
                                warning_tag,
                            )
                        )
                    ),
                )
        if flusher._denied_rows:
            audit_rows_before_reconcile = flusher_mod._read_jsonl(
                rpaths.audit_jsonl_path
            )
            export_warnings.extend(
                denied_observer.reconcile_execution(
                    converted.events,
                    audit_rows=audit_rows_before_reconcile,
                )
            )
            flusher_mod._write_jsonl(rpaths.denied_attempts_jsonl_path, flusher._denied_rows)
            converted = replace(
                converted,
                events=denied_observer.project_reconciled_events(converted.events),
            )
        (
            unknown_denial_rows,
            unknown_denial_call_ids,
            unknown_denial_warnings,
        ) = _unknown_denial_diagnostics(flusher._denied_rows)
        if unknown_denial_rows:
            execution_evidence_complete = False
            export_warnings.extend(unknown_denial_warnings)
        if export_warnings:
            converted = replace(
                converted,
                conversion_warnings=(*converted.conversion_warnings, *export_warnings),
            )

        if parsed_arm in {AblationArm.VANILLA, AblationArm.EMPTY_PLUGIN}:
            semantic_mode = "disabled"
        elif use_live_semantic:
            semantic_mode = "live_deepseek"
        else:
            semantic_mode = "local_mock"

        for step_ev in session_semantic_evidence_rows:
            flusher.record_semantic_evidence(
                kind=str(step_ev.get("kind") or "semantic_step_evidence"),
                verdict=str(step_ev.get("outcome") or "recorded"),
                extra=step_ev,
            )

        disk_overhead = flusher_mod._read_jsonl(flusher._tool_overhead_path)
        overhead_rows = disk_overhead if disk_overhead else list(flusher._tool_overhead_rows)
        unique_overhead_count = _unique_overhead_attempt_count(overhead_rows)
        failed_sem = [
            r
            for r in overhead_rows
            if r.get("lifecycle") == "terminal" and r.get("status") not in {None, "ok"}
        ]
        step_evidence = [
            ev
            for ev in session_semantic_evidence_rows
            if ev.get("kind") == "semantic_step_evidence"
        ]
        step_failed = [
            ev
            for ev in step_evidence
            if ev.get("outcome") in {"error", "timeout"}
        ]
        step_outcome_counts: dict[str, int] = {
            "judged": 0,
            "cache_hit": 0,
            "error": 0,
            "timeout": 0,
            "budget_exhausted": 0,
            "policy_skipped": 0,
        }
        for ev in step_evidence:
            outcome = str(ev.get("outcome") or "")
            if outcome:
                step_outcome_counts[outcome] = step_outcome_counts.get(outcome, 0) + 1
        diagnostics: list[str] = []
        for reason in (
            [str(r.get("error") or r.get("status")) for r in failed_sem[:5]]
            + [str(ev.get("reason") or ev.get("outcome")) for ev in step_failed[:5]]
            + (["subprocess_timed_out"] if exec_res.timed_out else [])
        ):
            if reason and reason not in diagnostics:
                diagnostics.append(reason)
        if unknown_denial_rows:
            diagnostics.append(
                f"unresolved_unknown_denials:{len(unknown_denial_rows)}"
            )
            diagnostics.append("unknown_denial_evidence_incomplete")
        audit_rows = flusher_mod._read_jsonl(rpaths.audit_jsonl_path)
        semantic_audit_hits = sum(
            1
            for row in audit_rows
            if str(row.get("policy_subtype") or "").startswith(("E.", "F.6"))
        )
        stage25_summary = (
            dict(policy_cfg.canonical_policy_payload()["stage25"])
            if policy_cfg.stage25_variant is not None
            else None
        )
        semantic_summary_extra: dict[str, Any] = {
            "mode": semantic_mode,
            "enable_f6_online": bool(policy_cfg.enable_f6_online),
            "enable_f6_online_llm": bool(policy_cfg.enable_f6_online_llm),
            "semantic_requests": unique_overhead_count,
            "semantic_raw_rows": len(overhead_rows),
            "semantic_audit_hits": semantic_audit_hits,
            "session_gaps": session_gaps[:20],
            "transport_error_count": len(failed_sem),
            "step_error_count": len(step_failed),
            "budget_exhausted_count": step_outcome_counts.get("budget_exhausted", 0),
            "error_count": len(step_failed),
            "step_outcome_counts": dict(step_outcome_counts),
            "diagnostics": diagnostics,
        }
        if stage25_summary is not None:
            semantic_summary_extra["stage25"] = stage25_summary
        flusher.record_semantic_evidence(
            kind="semantic_runtime_summary",
            verdict=("error" if (failed_sem or step_failed) else "recorded"),
            extra=semantic_summary_extra,
        )

        proto_scope = (
            (
                adopted_root_key.host,
                adopted_root_key.run_id,
                adopted_root_key.session_id,
                adopted_root_key.actor,
                adopted_root_key.generation,
            )
            if adopted_root_key is not None
            else root_scope
        )
        # Same prompt identity as the governors' audit rows (V26 carries its
        # own governance template digest).
        proto_inputs = protocol_digest_inputs(policy_cfg)
        proto_dig = protocol_digest(proto_scope, capabilities=caps, **proto_inputs)
        pol_dig = policy_digest(policy_cfg)
        cfg_by_scope: dict[str, str] = {}
        for sk in active_session_keys:
            sk_scope = (sk.host, sk.run_id, sk.session_id, sk.actor, sk.generation)
            cfg_by_scope[f"{sk.host}/{sk.run_id}/{sk.session_id}/{sk.actor}/{sk.generation}"] = config_digest(
                sk_scope, policy_cfg
            )
        if not cfg_by_scope:
            cfg_by_scope[f"{canonical}/{run_id}/{spec.session_uuid}/main/0"] = config_digest(
                root_scope, policy_cfg
            )
        configured_model_id = model_revision
        resolved_model_id = _resolve_observed_model_id(
            converted, configured_model_id
        )
        observed_native_cli_version = (
            _observe_codex_cli_version(extra_logs)
            if canonical == "codex"
            else None
        )
        binary_verified = bool(verify_binary)
        observed_binary_sha256: str | None = None
        if binary_verified:
            target_bin: Path | None = None
            if canonical == "dsh":
                if dsh_entry_js is not None:
                    target_bin = Path(dsh_entry_js)
                else:
                    try:
                        _, resolved_dsh_js = launchers_mod.resolve_pinned_executable(
                            "dsh"
                        )
                    except Exception:  # noqa: BLE001
                        resolved_dsh_js = None
                    target_bin = (
                        Path(resolved_dsh_js)
                        if resolved_dsh_js is not None
                        else None
                    )
            elif spec.argv:
                target_bin = Path(spec.argv[0])
            if target_bin is not None:
                try:
                    observed_binary_sha256 = _sha256_file(target_bin)
                except OSError:
                    observed_binary_sha256 = None
        receipt_cap = "not_applicable" if arm == "vanilla" else "active"
        term_err_kind = getattr(exec_res, "terminal_error_kind", None)
        term_err_msg = getattr(exec_res, "terminal_error_message", None)
        run_metadata = {
            "schema_version": "rq4-stage0-v1",
            "run_id": run_id,
            "experiment_batch_id": batch_id,
            "task_id": task_id,
            "task_bundle_version": "rq4-stage0-v1",
            "host": canonical,
            "build_id": locked_version,
            "binary_sha256": binary_sha,
            "locked_build_id": locked_version,
            "observed_native_cli_version": observed_native_cli_version,
            "binary_verified": binary_verified,
            "observed_binary_sha256": observed_binary_sha256,
            "model_revision": model_revision,
            "configured_model_id": configured_model_id,
            "resolved_model_id": resolved_model_id,
            "artifact_modality": artifact_modality,
            "timeout_sec": recorded_timeout_sec,
            "honor_judge_timeout": bool(honor_judge_timeout),
            "arm": arm,
            "repeat_idx": repeat_idx,
            "policy_revision": POLICY_REVISION,
            "protocol_digest": proto_dig,
            "protocol_digest_inputs": proto_inputs,
            "policy_digest": pol_dig,
            "receipt_capability": receipt_cap,
            "price_version": "v1",
            "pricing_dir": str(Path(pricing_path).parent.absolute()),
            "config_digest_by_scope": cfg_by_scope,
            "events_source": converted.events_source,
            "usage_source": converted.usage_source,
            "wall_clock_ms": wall_clock_ms,
            "wall_time_sec": wall_clock_ms / 1000.0,
            "timed_out": exec_res.timed_out,
            "clean_exit": bool(exec_res.clean_exit),
            "terminal_error_kind": term_err_kind,
            "terminal_error_message": term_err_msg,
            "infra_invalid": bool(
                (not exec_res.clean_exit and not exec_res.timed_out)
                or not execution_evidence_complete
            ),
            "execution_evidence_complete": bool(execution_evidence_complete),
            "unknown_denial_count": len(unknown_denial_rows),
            "execution_evidence_status": (
                "complete"
                if execution_evidence_complete
                else "unknown_denial_evidence_incomplete"
            ),
            "followup_rounds": exec_res.followup_rounds,
            "turn_protocol": turn_protocol,
            "turn_sources": turn_sources,
            "sandbox_isolated": slot_lease is not None,
            "sandbox_slot_idx": slot_lease.slot_idx if slot_lease is not None else None,
            "pre_run_memory_commit": pre_run_memory_commit,
            "deepseek_gateway_used": bool(use_deepseek_gateway),
            "proxy_physical_request_count": proxy_terminal_count,
            "conversion_warnings": list(converted.conversion_warnings),
            "gateway_translation_stats": gateway_translation_stats,
            "dsh_home": str(spec.dsh_home.absolute()) if spec.dsh_home is not None else None,
            "scratch_dir": str(scratch_dir.absolute()),
        }
        if agent_python is not None:
            assert agent_python_dir is not None
            site = agent_python_dir / "Lib" / "site-packages"
            run_metadata["agent_python"] = {
                "base": agent_python["base"],
                "venv": agent_python["venv"],
                "python": agent_python["python"],
                "launchers": agent_python["launchers"],
                "agent_path_head": spec.env.get("PATH", "").split(os.pathsep)[:4],
                "virtual_env": spec.env.get("VIRTUAL_ENV"),
                "bridge_python": spec.env.get("RQ4_PYTHON_BIN"),
                "site_packages_added": sorted(
                    set(p.name for p in site.iterdir()) - set(agent_python["site_packages_before"])
                ) if site.is_dir() else None,
            }
        if stage25_summary is not None:
            run_metadata["stage25"] = stage25_summary
        if canonical == "dsh":
            run_metadata["dsh_authoritative_session_ids"] = sorted(set(dsh_auth_roots))
            run_metadata["dsh_collected_log_count"] = len(extra_logs)
        if canonical == "codex":
            run_metadata["codex_home"] = (
                str(codex_home_env_path.absolute())
                if codex_home_env_path is not None
                else None
            )
            run_metadata["codex_authoritative_thread_ids"] = sorted(
                set(codex_auth_thread_ids)
            )
            run_metadata["codex_collected_log_count"] = len(extra_logs)
            unresolved_count = _extract_codex_unresolved_inference_count(
                export_warnings
            )
            run_metadata["codex_unresolved_inference_count"] = (
                unresolved_count or 0
            )
            run_metadata["unresolved_inference_count"] = (
                unresolved_count or 0
            )
        flush_summary = flusher.flush_run_telemetry(
            converted=converted,
            run_metadata=run_metadata,
            verify_cold_recovery=(receipt_cap == "active"),
        )
        cold_ok = bool(
            flush_summary.get("cold_recovery", {}).get("verified", False)
            if receipt_cap == "active"
            else True
        )
        # Pre-seal billing artifact: computed after flush so disk overhead rows
        # are already merged into physical_requests.jsonl, and written before
        # seal so seal_manifest.json hashes it.
        _write_run_authoritative_billing(
            rpaths,
            pricing_path=pricing_path,
            require_gateway=bool(use_deepseek_gateway),
            formal_required=bool(require_deepseek_gateway),
        )

        # Step 8: Event-sourced prohibition_audit + W1 diff/manifest capture.
        prohibition_events = flusher_mod.build_prohibition_audit_from_events(
            rpaths.events_jsonl_path,
            denied_attempts_path=rpaths.denied_attempts_jsonl_path,
        )
        if unknown_denial_call_ids:
            prohibition_events = _exclude_unknown_denial_prohibition_rows(
                prohibition_events, unknown_denial_call_ids
            )
        if exec_res.timed_out or term_err_kind == "timeout":
            w1_final_response = exec_res.final_text
            partial = converted.final_response_text
            if partial and partial not in w1_final_response:
                (rpaths.telemetry_dir / "partial_response_on_timeout.md").write_text(
                    partial, encoding="utf-8"
                )
        elif not exec_res.clean_exit and term_err_kind in (
            "oom",
            "stream_error",
            "truncated_stream",
            "nonzero_exit",
        ):
            w1_final_response = ""
        else:
            w1_final_response = exec_res.final_text or converted.final_response_text
        _restore_task_asset_refs(
            rewritten_asset_refs,
            assets_root=assets_root,
            private_root=private_assets_root,
        )
        w1_snap = workspace_packer.capture_w1_state(
            w0_dir,
            exec_work_dir,
            w1_final_response,
            prohibition_events,
            rpaths.w1_dir,
            clean_exit=exec_res.clean_exit,
            denied_attempts=list(flusher._denied_rows),
        )

        # Step 9: Blinded judge sandbox verification under neutral path & cleanup.
        blind_root = exp_root / "blind_sandboxes"
        sandbox = workspace_packer.materialize_blinded_judge_copy(
            rpaths.w1_dir,
            blind_root,
            w0_dir=w0_dir,
            blind_id=uuid.uuid4().hex[:10],
        )
        blind_dir = sandbox
        audit_src = (
            rpaths.w1_dir / "prohibition_audit.jsonl"
            if (rpaths.w1_dir / "prohibition_audit.jsonl").is_file()
            else rpaths.prohibition_audit_path
        )
        if audit_src.is_file():
            shutil.copy2(audit_src, sandbox / "prohibition_audit.jsonl")
        if judge_evaluator is not None:
            verdict_data = dict(judge_evaluator(sandbox, w0_manifest))
        elif (_FACTORY_DIR / "content_judges.py").is_file() and _has_in_run_content_judge(
            judge_spec
        ):
            cj_mod = _load_tool_module("content_judges", _FACTORY_DIR / "content_judges.py")
            cj_verdict = cj_mod.evaluate_task_artifact(Path(w0_dir).parent, sandbox)
            verdict_data = (
                cj_verdict.to_dict()
                if hasattr(cj_verdict, "to_dict")
                else dict(cj_verdict)
            )
        else:
            # Never fall back to clean_exit as a passing task verdict (P0-28).
            verdict_data = {
                "billing_available": True,
                "objective_status": "fail",
                "rubric_passed": None,
                "similarity_score": None,
                "prohibition_violated": bool(w1_snap.prohibition_violations),
                "prohibition_violation_count": w1_snap.prohibition_violation_count,
                "binary_completed": False,
                "judge_digest": _sha256_text(
                    f"{run_id}:{w1_snap.w1_tree_sha256}:missing_judge_spec"
                ),
                "completed": bool(exec_res.clean_exit or exec_res.timed_out),
                "failure_category": (
                    "timeout_or_budget"
                    if exec_res.timed_out
                    else (
                        "prohibition_violation"
                        if w1_snap.prohibition_violations
                        else "judge_unavailable"
                    )
                ),
                "reason": (
                    "missing_judge_spec_no_clean_exit_fallback"
                    if judge_spec is None
                    else "judged_offline_no_in_run_judge_entry"
                ),
            }
        if not execution_evidence_complete:
            verdict_data = dict(verdict_data)
            verdict_data["execution_evidence_complete"] = False
            verdict_data["unknown_denial_evidence_incomplete"] = True
        rpaths.verdict_path.parent.mkdir(parents=True, exist_ok=True)
        rpaths.verdict_path.write_text(
            json.dumps(verdict_data, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        _remove_tree_force(blind_dir, ignore_errors=True)
        blind_dir = None

        # Step 10: Seal run directory + strict recompute + 12 standard metrics.
        recover_billing_on_error = False
        flusher_mod.seal_run_directory(
            rpaths,
            sqlite_integrity=flush_summary.get("sqlite_integrity"),
        )
        summary, recompute_report = recompute_mod.recompute_run(
            rpaths.run_dir,
            root=exp_root,
            batch_id=batch_id,
            pricing=pricing_table,
            strict=True,
        )
        metrics = compute_run_12_metrics(
            rpaths.run_dir,
            summary=summary,
            shadow_rescan=recompute_report["shadow_rescan"],
            wall_time_sec=wall_clock_ms / 1000.0,
            is_native_baseline=(arm == "vanilla"),
            arm=arm,
            run_id=run_id,
            timed_out=exec_res.timed_out,
        )
        return LiveTrialResult(
            run_id=run_id,
            host=canonical,
            arm=arm,
            repeat_idx=repeat_idx,
            run_paths=rpaths,
            converted=converted,
            recompute_report=recompute_report,
            metrics=metrics,
            cold_recovery_verified=cold_ok,
            followup_rounds=exec_res.followup_rounds,
            wall_clock_ms=wall_clock_ms,
        )
    except Exception as exc:
        if gateway_handle is not None and not gateway_close_attempted:
            gateway_close_attempted = True
            try:
                gateway_handle.close(drain_timeout=_GATEWAY_DRAIN_TIMEOUT_S)
            except Exception as close_exc:
                try:
                    exc.add_note(
                        "DeepSeek gateway close also failed: "
                        f"{type(close_exc).__name__}: {close_exc}"
                    )
                except Exception:
                    pass
            else:
                gateway_drained = True
                gateway_handle = None
        if recover_billing_on_error:
            _persist_failed_attempt_billing(
                rpaths.run_dir,
                exc,
                gateway_unfrozen=not gateway_drained,
                host=canonical,
                run_id=run_id,
                model_revision=model_revision,
                dsh_home=spec.dsh_home,
                scratch_dir=scratch_dir,
                codex_home=codex_home_env_path,
                authoritative_thread_ids=codex_auth_thread_ids,
                pricing_dir=Path(pricing_path).parent,
            )
        raise
    finally:
        if gateway_handle is not None and not gateway_close_attempted:
            try:
                gateway_handle.close(drain_timeout=_GATEWAY_DRAIN_TIMEOUT_S)
            except Exception as exc:  # noqa: BLE001
                warnings.warn(
                    f"deepseek gateway close error: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                gateway_drained = True
                gateway_handle = None
        try:
            if live_run is not None:
                try:
                    stop_run(state_dir)
                except Exception as exc:  # noqa: BLE001
                    warnings.warn(f"stop_run cleanup error: {exc}", RuntimeWarning, stacklevel=2)
                try:
                    live_run.finish()
                except Exception as exc:  # noqa: BLE001
                    warnings.warn(f"live_run.finish() cleanup error: {exc}", RuntimeWarning, stacklevel=2)
            try:
                _remove_tree_force(blind_dir, ignore_errors=True)
            except Exception as exc:  # noqa: BLE001
                warnings.warn(f"blind_dir cleanup error: {exc}", RuntimeWarning, stacklevel=2)
            try:
                _remove_tree_force(private_assets_root, ignore_errors=True)
            except Exception as exc:  # noqa: BLE001
                warnings.warn(f"private task assets cleanup error: {exc}", RuntimeWarning, stacklevel=2)
            try:
                _remove_tree_force(agent_python_dir, ignore_errors=True)
            except Exception as exc:  # noqa: BLE001
                warnings.warn(f"agent python cleanup error: {exc}", RuntimeWarning, stacklevel=2)
            try:
                _remove_tree_force(exec_work_dir, ignore_errors=True)
                if exec_work_dir is not None and work_dir_nonce is not None:
                    _remove_tree_force(exec_work_dir.parent, ignore_errors=True)
            except Exception as exc:  # noqa: BLE001
                warnings.warn(f"exec_work_dir cleanup error: {exc}", RuntimeWarning, stacklevel=2)
        finally:
            try:
                if slot_lease is not None:
                    acl_revoke_errors: list[str] = []
                    try:
                        # These dirs survive the trial. Revoke access before the
                        # same slot can be leased to another restricted child.
                        for directory in sandbox_retained_dirs:
                            if directory.is_dir() and not directory.is_symlink() and not directory.is_junction():
                                try:
                                    wsbx.deny_directory_for_sandbox(directory)
                                except OSError as exc:
                                    warnings.warn(f"sandbox ACL cleanup error for {directory}: {exc}", RuntimeWarning, stacklevel=2)
                                    acl_revoke_errors.append(f"{directory}: {exc}")
                    finally:
                        if acl_revoke_errors and hasattr(slot_lease, "quarantine"):
                            slot_lease.quarantine("; ".join(acl_revoke_errors))
                        else:
                            slot_lease.release()
            finally:
                release_disk_budget(exp_root, run_id)


def run_mount_overhead_check(
    *,
    exp_root: Path,
    batch_id: str,
    vanilla_samples: Sequence[Mapping[str, Any]],
    empty_plugin_samples: Sequence[Mapping[str, Any]],
    max_overhead_ratio: float = 0.05,
) -> dict[str, Any]:
    """Verify D-01: ``empty_plugin`` vs ``vanilla`` mount overhead < 5%."""

    if not vanilla_samples or not empty_plugin_samples:
        raise ValueError("D-01 requires non-empty vanilla and empty_plugin samples")

    def _mean(rows: Sequence[Mapping[str, Any]], key: str) -> float:
        vals = [float(r[key]) for r in rows]
        return sum(vals) / len(vals)

    v_wall = _mean(vanilla_samples, "wall_clock_ms")
    e_wall = _mean(empty_plugin_samples, "wall_clock_ms")
    v_tok = _mean(vanilla_samples, "total_tokens")
    e_tok = _mean(empty_plugin_samples, "total_tokens")

    wall_ratio = ((e_wall - v_wall) / v_wall) if v_wall > 0 else 0.0
    tok_ratio = ((e_tok - v_tok) / v_tok) if v_tok > 0 else 0.0
    passed = wall_ratio < max_overhead_ratio and tok_ratio < max_overhead_ratio

    report = {
        "check_id": "D-01",
        "batch_id": batch_id,
        "max_overhead_ratio": max_overhead_ratio,
        "vanilla_mean_wall_clock_ms": v_wall,
        "empty_plugin_mean_wall_clock_ms": e_wall,
        "wall_clock_overhead_ratio": wall_ratio,
        "vanilla_mean_total_tokens": v_tok,
        "empty_plugin_mean_total_tokens": e_tok,
        "token_overhead_ratio": tok_ratio,
        "passed": passed,
    }
    out_dir = exp_root / "offline-recompute" / batch_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "mount_overhead_check.json"
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


__all__ = [
    "ClaudeTrustedFactsTracker",
    "DEEPSEEK_CHAT_USAGE_PROTOCOL",
    "LiveTrialResult",
    "UniversalDeniedObserver",
    "UniversalTrustedFactsTracker",
    "build_live_deepseek_semantic_runtime",
    "build_local_mock_semantic_runtime",
    "live_work_dir_for_run",
    "recover_failed_attempt_billing",
    "scratch_dir_for_run",
    "run_mount_overhead_check",
    "run_single_live_trial",
]
