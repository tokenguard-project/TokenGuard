"""Two-tier root-session and full 5-tuple scope registry for the user plugin.

A *root session* (``(host, root_session_id)``) is the experimental unit: it
locks its condition at first enrollment and owns the shared
:class:`TrajectoryLedger` and RQ5 metadata.  A *scope* is the exact 5-tuple
``(host, run_id, session_id, actor_id, generation)`` and owns one dedicated
:class:`NativeSession`, one dedicated host bridge and one per-scope lock so
different actors/subagents run concurrently while the same scope is strictly
serialized.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import inspect
import json
import os
import re
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from src.engine.agent_adapters.claude_online import ClaudeOnlineHookBridge
from src.engine.agent_adapters.codex import CodexOnlineHookBridge
from src.engine.agent_adapters.dsh import (
    DshOnlineBridge,
    has_dsh_delegation_marker,
    is_dsh_synthetic_message,
)
from src.engine.agent_adapters.harness_identity import (
    canonical_user_plugin_host,
    supports_user_plugin_version,
)
from src.engine.agent_adapters.native_session import NativeSession, open_session
from src.engine.agent_adapters.normalized_bridge import NormalizedBridge
from src.engine.agent_adapters.normalized_event import NormalizedEvent
from src.engine.balance.followup import generic_tool_identity
from src.engine.detection.redundancy import online_runtime
from src.engine.detection.redundancy.online_governor import (
    _SHELL_TOOL_NAMES as _GOVERNED_SHELL_TOOLS,
)
from src.engine.detection.redundancy.online_governor import _WRITE_TOOL_NAMES
from src.engine.detection.redundancy.online_policy import AblationArm
from src.engine.detection.redundancy.online_runtime import (
    F6_MODEL_ID,
    INTENT_MODEL_ID,
    SemanticRuntime,
    policy_digest,
)
from src.engine.detection.redundancy.user_bans import Ban
from src.engine.modeling.metrics.rq4_accounting import (
    TrajectoryLedger,
    normalize_usage,
)
from src.harness.user_plugin import telemetry as session_telemetry
from src.harness.user_plugin.config import (
    PluginConfig,
    apply_restrictive_permissions,
    effective_semantic_mode,
    save_config,
)
from src.harness.user_plugin.facts import (
    _SHELL_TOOL_NAMES,
    UserTrustedFactsEnricher,
    _extract_pipeline_file_reads,
    _normalize_shell_command_for_retry,
    _shell_command_text,
    _split_compound_shell,
    _split_shell_pipeline,
    _unwrap_shell_launcher,
)
from src.harness.user_plugin.host_contracts import HookResponse
from src.harness.user_plugin.host_metadata import PRODUCT_HOSTS
from src.harness.user_plugin.host_registry import get_host_adapter
from src.harness.user_plugin.judge_contracts import is_internal_judge_env
from src.harness.user_plugin.judge_runtime import JudgeRuntimeBundle
from src.harness.user_plugin.observation import (
    ObserveModeAdapter,
    neutral_wire_envelope,
)
from src.harness.user_plugin.policy import (
    LOCAL_ONLY_V29_PRESET,
    LOCAL_ONLY_V30_PRESET,
    V30_PRESET,
    _resolve_base_policy,
    apply_active_policy_overrides,
    build_user_plugin_binding,
    graph_context_for,
)
from src.harness.user_plugin.telemetry import (
    SessionLedgerStore,
    TelemetryLogger,
)
from src.harness.user_plugin.usage import (
    estimate_cost_usd,
    extract_session_usage,
    maybe_refresh_litellm_pricing_async,
)

# Register the policy metadata with both whitelisted, redacting writers.
session_telemetry.ALLOWED_TELEMETRY_KEYS |= {"resolved_base_preset"}
session_telemetry._ALLOWED_SESSION_KEYS |= {"resolved_base_preset"}

try:
    from .savings import (
        record_savings_event,
        record_session_summary,
        write_status_snapshot,
    )
except ImportError:
    record_savings_event = None
    record_session_summary = None
    write_status_snapshot = None

ScopeKey = tuple[str, str, str, str, int]
ParentKey = tuple[str, str, str, str, str, int]
PendingSubagentKey = tuple[str, str, str, str, str, int, str]
ParentConstraints = tuple[tuple[Ban, ...], tuple[str, ...]]
ConfirmedAgentKey = tuple[str, str, str, str]

DEFAULT_HARNESS_VERSIONS: dict[str, str] = dict.fromkeys(PRODUCT_HOSTS, "user-plugin")
DEFAULT_RUN_ID = "user-plugin"
DEFAULT_ACTOR_ID = "main"
DEFAULT_DEDUP_MAX = 512
DEFAULT_PENDING_SUBAGENT_MAX = 128
DEFAULT_PENDING_SUBAGENT_TTL_S = 600.0
SUPPORTED_HOSTS = frozenset(PRODUCT_HOSTS)
_NORMALIZED_HOSTS = frozenset({"antigravity", "cursor"})

_VALID_MODES = frozenset({"active", "observe", "off"})
_INTERRUPT_EXCLUDED_EVENTS = frozenset(
    {"PostToolUse", "PostToolUseFailure", "tools/result", "tools/post-execute"}
)
_USER_PROMPT_EVENTS = frozenset({"UserPromptSubmit", "user/message"})
_NON_HUMAN_ORIGINS = frozenset(
    {"agent", "assistant", "model", "synthetic", "tool", "system"}
)
_DELEGATED_ORIGINS = frozenset(
    {"delegated", "delegated_prompt", "subagent", "sub-agent", "parent", "task"}
)
_DSH_GUIDANCE_MESSAGE_PREFIX = "rq4-guidance:"
_CLAUDE_DISPATCH_TOOLS = frozenset({"agent", "task"})
_CODEX_DISPATCH_TOOLS = frozenset({"agent", "task", "spawn_agent", "subagent"})
_TURN1_CONCISE_STEERING_MESSAGE = (
    "Work token-efficiently with minimal tool round-trips (target 1 inspect "
    "call, then 1 patch+verify call when edits are requested): for read-only "
    "or explanation prompts, inspect only the named target files in 1 compact "
    "call (`sed -n` slices or `rg -n`) and answer concisely without extra "
    "repo-wide searches; when edits are requested, locate and inspect all "
    "target source, imported model/type, and test files you will touch in 1 "
    "combined call (compact `sed -n` / `rg -n`, avoiding 3+ large full-file "
    "or unbounded `git diff` dumps; use `git diff --stat`), verify edge cases "
    "before editing, batch all patches and a single targeted test run (e.g. "
    "`python -m pytest <file> -q --tb=short`) in 1 step when supported (or "
    "minimal steps), then stop immediately once tests pass (no post-pass diff "
    "dumps or redundant re-runs); never rerun an identical failing command "
    "unchanged, and keep thinking and replies brief."
)
_TURN_DELTA_STEERING_MESSAGE = (
    "Prior unmodified files remain in context: skip re-reads/rescans; "
    "locate+read unseen/changed files in 1 call, batch all patches+1 "
    "`python -m pytest <file> -q --tb=short` in 1 call, stop green."
)
_ZERO_SAVINGS_REASON_CODES = frozenset(
    {
        "turn1_concise_steering",
        "turn_delta_steering",
        "post_compact_reanchor",
    }
)
_MAX_MEGA_NUDGES_PER_TURN = 2
_STOP_AUX_WAIT_SECONDS = 0.2
_PYTEST_VALUE_FLAGS = frozenset(
    {
        "-o",
        "-c",
        "-n",
        "-m",
        "-p",
        "-W",
        "--basetemp",
        "--rootdir",
        "--confcutdir",
        "--maxfail",
        "--durations",
        "--durations-min",
        "--junitxml",
        "--cov",
        "--cov-report",
        "--ignore",
        "--ignore-glob",
        "--deselect",
        "--log-level",
        "--capture",
        "--color",
        "--timeout",
        "--override-ini",
    }
)
_RG_VALUE_FLAGS = frozenset(
    {
        "-g",
        "--glob",
        "--iglob",
        "-t",
        "--type",
        "-T",
        "--type-not",
        "-d",
        "--max-depth",
        "--ignore-file",
        "--color",
        "--sort",
        "--sortr",
    }
)
_CONTEXT_BUDGET_NUDGE_MESSAGE = (
    "Context budget checkpoint: rely on files and outputs already in context, "
    "avoid re-dumping large outputs, and converge to final edits plus a single "
    "targeted verification run."
)
_CONTEXT_BUDGET_CHARS_THRESHOLD = 28_000
_CONTEXT_BUDGET_STEP_THRESHOLD = 8
_CONTEXT_BUDGET_STEP_CHARS_THRESHOLD = 20_000
_CONTEXT_BUDGET_COOLDOWN_STEPS = 8
_GIT_DIFF_BOUNDING_FLAGS = frozenset(
    {
        "--stat",
        "--numstat",
        "--shortstat",
        "--summary",
        "--name-only",
        "--name-status",
        "--check",
        "--quiet",
        "--exit-code",
        "-U0",
        "-U1",
        "--unified=0",
        "--unified=1",
    }
)
_GIT_DIFF_BOUNDING_PIPES = frozenset(
    {"head", "tail", "sed", "grep", "rg", "wc"}
)
_MEGA_DUMP_LARGE_SLICE_LINES = 200
_MEGA_DUMP_MIN_FILES = 3
_MEGA_DUMP_MIN_BYTES = 3_000

_TOTALS_KEYS = (
    "requests",
    "deliveries_proposed",
    "deliveries_written",
    "acks",
    "suppressed_stop_blocks",
    "fail_opens",
    "evicted_scopes",
    "truncated_sessions",
    "interrupts",
    "user_permission_denials",
    "clears",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _non_blank_str(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _first_non_blank(mappings: tuple[tuple[Mapping[str, Any], str], ...]) -> str | None:
    for mapping, key in mappings:
        found = _non_blank_str(mapping.get(key))
        if found is not None:
            return found
    return None


def _initial_policy_metadata(
    cfg: PluginConfig, environ: Mapping[str, str] | None
) -> tuple[str, str, str, str]:
    """Lightweight policy metadata aligned with ``policy.resolve_policy``."""

    semantic_mode = effective_semantic_mode(cfg, environ)
    resolved_preset, base = _resolve_base_policy(cfg.preset)
    is_v30 = base.stage25_variant == V30_PRESET
    base = apply_active_policy_overrides(cfg, base)
    if semantic_mode == "local_only":
        effective_preset = (
            LOCAL_ONLY_V30_PRESET if is_v30 else LOCAL_ONLY_V29_PRESET
        )
        local_policy = dataclasses.replace(
            base,
            ablation_arm=AblationArm.NO_INTENT,
            enable_f6_online=False,
            enable_f6_online_llm=False,
            enable_exploration_drift_semantic=False,
            staged_enable_semantic=False,
            max_intent_llm_calls_per_run=0,
            stage25_variant=effective_preset,
        )
        return (
            semantic_mode,
            effective_preset,
            policy_digest(local_policy),
            resolved_preset,
        )
    full_policy = dataclasses.replace(
        base,
        intent_model=str(cfg.semantic_model or INTENT_MODEL_ID),
        f6_semantic_model=str(cfg.semantic_model or F6_MODEL_ID),
    )
    return semantic_mode, resolved_preset, policy_digest(full_policy), resolved_preset


def _extract_clean_text(value: Any) -> str:
    """Extract plain text from a string, text block, or text-block list.

    Never stringifies raw lists or mappings via ``str()``.
    """

    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, Mapping):
        block_type = value.get("type")
        if block_type is not None and block_type != "text":
            return ""
        text = value.get("text")
        return text.strip() if isinstance(text, str) else ""
    if isinstance(value, (list, tuple)):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                cleaned = item.strip()
                if cleaned:
                    parts.append(cleaned)
            elif isinstance(item, Mapping):
                block_type = item.get("type")
                if block_type is not None and block_type != "text":
                    continue
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        return "\n".join(parts)
    return ""


@dataclass
class _PendingSubagentPrompt:
    key: PendingSubagentKey
    delegated_prompt: str
    inherited_constraints: tuple[str, ...]
    subagent_type: str | None
    created_ts: float
    parent_scope_key: ScopeKey
    parent_scope_ref: weakref.ReferenceType[ScopeRuntime]
    parent_epoch: int
    parent_cwd: str | None
    agent_id: str | None = None
    consumed: bool = False
    claimed_agent_id: str | None = None
    inherited_bans: tuple[Ban, ...] = ()


@dataclass
class RootSessionRecord:
    host: str
    root_session_id: str
    condition: Literal["active", "observe"]
    participant_id: str | None
    period: str | None
    sequence: str | None
    task_id: str | None
    semantic_mode: str
    effective_preset: str
    policy_digest: str
    harness_version: str
    ledger: TrajectoryLedger
    enrolled_at: str
    resolved_base_preset: str = ""
    baseline_usage: dict[str, Any] | None = None
    native_log_path: str | None = None
    host_model: str | None = None
    host_model_probe_ts: float = 0.0
    emergency_stopped: bool = False
    truncated: bool = False
    truncated_reason: str | None = None
    run_generations: dict[tuple[str, str, str], int] = field(default_factory=dict)
    subagent_semantic_budget: Any = None
    turn_count: int = 0
    aux_usage_lock: threading.Lock = field(default_factory=threading.Lock)
    flushed_aux_attempts: set[str] = field(default_factory=set)
    aux_usage_totals: dict[str, Any] = field(
        default_factory=lambda: {
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
            "calls": 0,
            "model": None,
        }
    )
    summary_recorded: bool = False
    ended_sessions: set[str] = field(default_factory=set)
    observed_main_model: str | None = None
    has_judge_runtime: bool = False

    def session_ended(self, session_id: str) -> bool:
        return (
            self.root_session_id in self.ended_sessions
            or session_id in self.ended_sessions
        )

    @property
    def next_generation(self) -> dict[tuple[str, str], int]:
        """Expose the legacy session/actor view for status consumers."""
        return {
            (session, actor): generation
            for (_, session, actor), generation in self.run_generations.items()
        }


@dataclass
class ScopeRuntime:
    scope_key: ScopeKey
    root_key: tuple[str, str]
    lock: threading.Lock
    session: NativeSession
    adapter: ClaudeOnlineHookBridge | CodexOnlineHookBridge | DshOnlineBridge | NormalizedBridge
    observe_adapter: ObserveModeAdapter
    judge_runtime: JudgeRuntimeBundle | None = None
    judge_usage: dict[str, Any] = field(default_factory=dict)
    seq: int = 0
    last_active_ts: float = field(default_factory=time.monotonic)
    delivery_ids_owned: set[str] = field(default_factory=set)
    pending_delivery_ids: set[str] = field(default_factory=set)
    dedup_cache: OrderedDict[str, dict[str, Any]] = field(
        default_factory=OrderedDict
    )
    dedup_digests: dict[str, str] = field(default_factory=dict)
    turn_index: int = 0
    prompt_seq: int = 0
    facts: dict[str, Any] = field(default_factory=dict)
    recent_output_chars: OrderedDict[str, int] = field(
        default_factory=OrderedDict
    )
    synthetic_delivery_ids: set[str] = field(default_factory=set)
    turn1_steering_emitted: bool = False
    post_compact_reanchor_pending: bool = False
    large_output_last_seq: int = 0
    cumulative_shell_output_chars: int = 0
    tool_step_count: int = 0
    context_budget_nudge_last_step: int = 0
    context_budget_nudge_count: int = 0
    mega_dump_nudged_cmds: set[str] = field(default_factory=set)
    turn_mega_nudge_count: int = 0
    repo_scanned_turn: int = 0
    repo_scanned_in_earlier_turn: bool = False
    seen_prompt_turn_ids: set[str] = field(default_factory=set)
    cursor_transcript_prompt_count: int = 0
    cursor_last_prompt_text: str | None = None
    resolved_base_preset: str = ""
    parent_dispatch: _PendingSubagentPrompt | None = None
    closed: bool = False


@dataclass(frozen=True)
class _EventInfo:
    payload: Mapping[str, Any]
    hook_event_name: str
    kind: str
    session_id: str
    run_id: str
    run_id_explicit: bool
    actor_id: str
    parent_session_id: str | None
    explicit_root_session_id: str | None
    harness_version: str
    explicit_generation: int | None
    event_id: str
    explicit_prompt_identity: bool
    transcript_path: str | None = None
    model: str | None = None
    normalized: NormalizedEvent | None = None


def _hook_envelope(response: HookResponse, seq: int = 0) -> dict[str, Any]:
    payload = dict(response.payload)
    return {
        "ok": True,
        "response": payload,
        "body": payload,
        "delivery_ids": list(response.delivery_ids),
        "seq": seq,
    }


def _neutral_envelope(host: str, event: Mapping[str, Any], seq: int = 0) -> dict[str, Any]:
    if host in _NORMALIZED_HOSTS:
        return _hook_envelope(HookResponse(), seq)
    return neutral_wire_envelope(host, event, seq=seq)


def _extract_event_info(host: str, event: Mapping[str, Any]) -> _EventInfo:
    raw_payload = event.get("payload")
    payload: Mapping[str, Any] = (
        raw_payload if isinstance(raw_payload, Mapping) else {}
    )

    hook_event_name = _first_non_blank(
        (
            (event, "hook_event_name"),
            (event, "event_name"),
            (event, "event"),
            (event, "type"),
            (payload, "hook_event_name"),
            (payload, "event_name"),
            (payload, "event"),
            (payload, "type"),
        )
    ) or ""

    kind_raw = _first_non_blank(((event, "kind"), (payload, "kind"))) or ""
    kind = kind_raw.lower()

    session_id = _first_non_blank(
        (
            (event, "session_id"),
            (payload, "session_id"),
            (event, "sessionId"),
            (payload, "sessionId"),
        )
    ) or ""

    run_id = _first_non_blank(
        (
            (event, "run_id"),
            (payload, "run_id"),
            (event, "run"),
            (payload, "run"),
        )
    )
    run_id_explicit = run_id is not None
    if run_id is None:
        run_id = DEFAULT_RUN_ID

    actor_candidates: list[tuple[Mapping[str, Any], str]] = [
        (event, "actor_id"),
        (event, "actor"),
        (event, "agent_id"),
        (event, "agent"),
        (payload, "actor_id"),
        (payload, "actor"),
        (payload, "agent_id"),
        (payload, "agent"),
    ]
    actor_id = _first_non_blank(tuple(actor_candidates)) or DEFAULT_ACTOR_ID

    parent_session_id = _first_non_blank(
        (
            (event, "parent_session_id"),
            (event, "parentSession"),
            (event, "parent_session"),
            (payload, "parent_session_id"),
            (payload, "parentSession"),
            (payload, "parent_session"),
        )
    )

    explicit_root_session_id = _first_non_blank(
        (
            (event, "root_session_id"),
            (payload, "root_session_id"),
        )
    )

    harness_version = _first_non_blank(
        (
            (event, "harness_version"),
            (event, "version"),
            (payload, "harness_version"),
            (payload, "version"),
        )
    ) or DEFAULT_HARNESS_VERSIONS[host]

    raw_generation = event.get("generation")
    if (
        isinstance(raw_generation, int)
        and not isinstance(raw_generation, bool)
        and raw_generation >= 0
    ):
        explicit_generation: int | None = raw_generation
    else:
        explicit_generation = None

    event_id = _first_non_blank(
        ((event, "event_id"), (payload, "event_id"))
    ) or ""

    explicit_prompt_identity = any(
        _non_blank_str(mapping.get(key)) is not None
        for mapping in (event, payload)
        for key in ("prompt_id", "turn_id")
    )

    transcript_path = _first_non_blank(
        (
            (event, "transcript_path"),
            (payload, "transcript_path"),
        )
    )

    nested_message = (
        payload.get("message")
        if isinstance(payload.get("message"), Mapping)
        else {}
    )
    nested_session = (
        payload.get("session")
        if isinstance(payload.get("session"), Mapping)
        else {}
    )
    model = _first_non_blank(
        (
            (event, "model"),
            (event, "model_id"),
            (event, "model_name"),
            (payload, "model"),
            (payload, "model_id"),
            (payload, "model_name"),
            (nested_message, "model"),
            (nested_session, "model"),
        )
    )

    return _EventInfo(
        payload=payload,
        hook_event_name=hook_event_name,
        kind=kind,
        session_id=session_id,
        run_id=run_id,
        run_id_explicit=run_id_explicit,
        actor_id=actor_id,
        parent_session_id=parent_session_id,
        explicit_root_session_id=explicit_root_session_id,
        harness_version=harness_version,
        explicit_generation=explicit_generation,
        event_id=event_id,
        explicit_prompt_identity=explicit_prompt_identity,
        transcript_path=transcript_path,
        model=model,
    )


def _is_ack_event(
    kind: str, hook_event_name: str, event: Mapping[str, Any]
) -> bool:
    return kind == "ack" or hook_event_name.lower() == "ack"


def _is_clear_event(
    kind: str,
    hook_event_name: str,
    event: Mapping[str, Any],
    payload: Mapping[str, Any],
) -> bool:
    if kind in {"clear", "reset"}:
        return True
    if hook_event_name in {"Clear", "SessionClear", "SessionReset"}:
        return True
    if hook_event_name == "SessionStart":
        source = event.get("source")
        if not _non_blank_str(source):
            source = payload.get("source")
        if isinstance(source, str) and source.strip().lower() == "clear":
            return True
    return False


def _is_interrupt_event(
    kind: str,
    hook_event_name: str,
    event: Mapping[str, Any],
    payload: Mapping[str, Any],
) -> bool:
    if kind in {"interrupt", "cancel"}:
        return True
    if hook_event_name in {"Interrupt", "Cancel", "UserInterrupt"}:
        return True
    if bool(event.get("is_interrupt") or payload.get("is_interrupt")):
        if hook_event_name not in _INTERRUPT_EXCLUDED_EVENTS:
            return True
    return False


def _is_permission_denied_event(
    kind: str,
    hook_event_name: str,
    event: Mapping[str, Any],
    payload: Mapping[str, Any],
) -> bool:
    if kind in {"permission_denied", "user_permission_denied"}:
        return True
    if hook_event_name in {"PermissionDenied", "UserPermissionDenied"}:
        return True
    if payload.get("user_denied") is True or event.get("user_denied") is True:
        return True
    return False


def _is_user_prompt_event(hook_event_name: str) -> bool:
    return hook_event_name in _USER_PROMPT_EVENTS


def _extract_human_user_prompt(
    canonical: str,
    event: Mapping[str, Any],
    info: _EventInfo,
) -> tuple[bool, str]:
    """Return ``(is_human_prompt, prompt_text)`` without mutating state.

    Excludes synthetic DSH guidance echoes, delegated prompts, and non-human
    origins so only genuine human submissions advance turns or prefetch.
    """

    if info.normalized is not None:
        if info.normalized.is_trusted_human_input and info.normalized.user_prompt:
            cleaned = info.normalized.user_prompt.strip()
            if cleaned:
                return True, cleaned
        return False, ""

    if not _is_user_prompt_event(info.hook_event_name):
        return False, ""

    sources = (event, info.payload)
    if canonical == "dsh" and any(is_dsh_synthetic_message(src) for src in sources):
        return False, ""

    for src in sources:
        if any(
            (str(src.get(key) or "")).startswith(_DSH_GUIDANCE_MESSAGE_PREFIX)
            for key in ("message_id", "messageId", "id")
        ):
            return False, ""
        if (
            bool(src.get("is_delegated"))
            or bool(src.get("isDelegated"))
            or bool(src.get("delegated"))
            or _non_blank_str(src.get("delegated_prompt")) is not None
            or _non_blank_str(src.get("delegatedPrompt")) is not None
        ):
            return False, ""
        for key in ("origin", "message_origin", "messageOrigin", "source", "role"):
            origin = _non_blank_str(src.get(key))
            if origin and origin.casefold() in (
                _NON_HUMAN_ORIGINS | _DELEGATED_ORIGINS
            ):
                return False, ""

    field_order = (
        ("visible_text", "content", "prompt", "text", "message")
        if info.hook_event_name == "user/message"
        else ("prompt", "visible_text", "text", "content")
    )
    for key in field_order:
        for src in sources:
            if key not in src:
                continue
            extracted = _extract_clean_text(src.get(key))
            if extracted:
                return True, extracted
    return True, ""


def _is_v30_scope(scope: ScopeRuntime, root: RootSessionRecord) -> bool:
    if (
        scope.resolved_base_preset == V30_PRESET
        or root.resolved_base_preset == V30_PRESET
        or root.effective_preset == V30_PRESET
    ):
        return True
    policy = getattr(scope.session.governor, "_policy", None)
    if policy is None:
        return False
    if getattr(policy, "stage25_variant", None) == V30_PRESET:
        return True
    return bool(getattr(policy, "v30_specific_block_wording", False))


def _is_probe_request(event: Mapping[str, Any], info: _EventInfo) -> bool:
    return bool(event.get("is_probe") or info.payload.get("is_probe")) or (
        info.session_id.startswith("tokenguard-doctor-")
        or (info.explicit_root_session_id or "").startswith(
            "tokenguard-doctor-"
        )
    )


class SessionManager:
    """Thread-safe root-session + 5-tuple scope registry."""

    def __init__(
        self,
        cfg: PluginConfig,
        *,
        telemetry: TelemetryLogger | None = None,
        ledger_store: SessionLedgerStore | None = None,
        environ: Mapping[str, str] | None = None,
        semantic_factory: Callable[
            [PluginConfig, str, float], SemanticRuntime
        ]
        | None = None,
        event_enricher: Callable[
            [str, Mapping[str, Any], ScopeRuntime], Mapping[str, Any] | None
        ]
        | None = None,
        dedup_max: int = DEFAULT_DEDUP_MAX,
        persist_config: bool = True,
        enable_facts_enricher: bool = True,
    ) -> None:
        self._cfg = cfg
        self._mode = cfg.mode
        self._registry_lock = threading.RLock()
        self._stats_lock = threading.Lock()
        self._closed = False
        self._roots: dict[tuple[str, str], RootSessionRecord] = {}
        self._scopes: dict[ScopeKey, ScopeRuntime] = {}
        self._session_to_root: dict[tuple[str, str], str] = {}
        self._delivery_owners: dict[str, ScopeKey] = {}
        self._telemetry = (
            telemetry
            if telemetry is not None
            else TelemetryLogger(
                cfg.state_dir,
                redact=bool(cfg.rq5.get("redact_logs", True)),
            )
        )
        self._ledger_store = (
            ledger_store
            if ledger_store is not None
            else SessionLedgerStore(cfg.state_dir)
        )
        self._environ = environ
        self._semantic_factory = semantic_factory
        self._facts_enricher: UserTrustedFactsEnricher | None = None
        if event_enricher is not None:
            self._event_enricher = event_enricher
        elif enable_facts_enricher:
            self._facts_enricher = UserTrustedFactsEnricher()
            self._event_enricher = self._facts_enricher
        else:
            self._event_enricher = None
        self._dedup_max = max(1, int(dedup_max))
        self._persist_config = bool(persist_config)
        self._totals: dict[str, int] = {key: 0 for key in _TOTALS_KEYS}
        self._pending_subagent_prompts: OrderedDict[
            PendingSubagentKey, _PendingSubagentPrompt
        ] = OrderedDict()
        self._confirmed_subagent_by_agent_id: OrderedDict[
            ConfirmedAgentKey, _PendingSubagentPrompt
        ] = OrderedDict()
        self._parent_constraints_cache: OrderedDict[
            ParentKey, ParentConstraints
        ] = OrderedDict()
        self._pending_subagent_max = DEFAULT_PENDING_SUBAGENT_MAX
        self._pending_subagent_ttl_s = DEFAULT_PENDING_SUBAGENT_TTL_S
        (
            _semantic_mode,
            effective_preset,
            digest,
            resolved_base_preset,
        ) = _initial_policy_metadata(cfg, environ)
        self._effective_preset = effective_preset
        self._policy_digest = digest
        self._resolved_base_preset = resolved_base_preset
        maybe_refresh_litellm_pricing_async(self._cfg.state_dir)

    @property
    def pending_subagent_prompts(
        self,
    ) -> OrderedDict[PendingSubagentKey, _PendingSubagentPrompt]:
        return self._pending_subagent_prompts

    # -- public API --------------------------------------------------------

    def handle_wire_request(
        self, host: str, event: Mapping[str, Any]
    ) -> dict[str, Any]:
        canonical = canonical_user_plugin_host(host)
        if canonical not in SUPPORTED_HOSTS or not isinstance(event, Mapping):
            with self._stats_lock:
                self._totals["fail_opens"] += 1
            try:
                self._telemetry.log_event(
                    {
                        "event_type": "fail_open",
                        "fail_open_reason": "invalid_request",
                        "host": host if isinstance(host, str) else None,
                    }
                )
            except Exception:  # noqa: BLE001 - telemetry is best effort
                pass
            return self._neutral_fallback(
                canonical, event if isinstance(event, Mapping) else {}
            )

        with self._stats_lock:
            self._totals["requests"] += 1

        info = _extract_event_info(canonical, event)

        if self._closed or (canonical in _NORMALIZED_HOSTS and is_internal_judge_env(self._environ)):
            return _neutral_envelope(canonical, event)
        if _is_ack_event(info.kind, info.hook_event_name, event):
            return self._handle_ack_request(canonical, event, info)

        if not info.session_id:
            return _neutral_envelope(canonical, event)

        if _is_probe_request(event, info):
            return _neutral_envelope(canonical, event)

        if _is_clear_event(
            info.kind, info.hook_event_name, event, info.payload
        ):
            return self._handle_clear_request(canonical, event, info)

        # Even a future/unseen non-empty version is accepted by the user
        # plugin contract, but an empty/unsupported host cannot bind.
        if not supports_user_plugin_version(canonical, info.harness_version):
            return _neutral_envelope(canonical, event)

        if canonical in _NORMALIZED_HOSTS:
            if self._mode == "off":
                return _neutral_envelope(canonical, event)
            normalized = get_host_adapter(canonical).normalize(info.payload)
            if normalized is None or normalized.conversation_id != info.session_id:
                return _neutral_envelope(canonical, event)
            info = dataclasses.replace(
                info,
                normalized=normalized,
                event_id=info.event_id or normalized.event_id or "",
                actor_id=normalized.actor_id,
                explicit_generation=normalized.generation,
                model=normalized.model_id or info.model,
            )

        root_session_id = self._resolve_root_session_id(
            canonical,
            info.session_id,
            info.parent_session_id,
            info.explicit_root_session_id,
        )
        root = self._get_root(canonical, root_session_id)
        if root is None:
            root = self._enroll_root(
                canonical,
                info.session_id,
                root_session_id,
                info.harness_version,
                transcript_path=info.transcript_path,
            )
            if root is None:
                return _neutral_envelope(canonical, event)
        elif info.transcript_path:
            self._maybe_attach_transcript_path(
                canonical, root_session_id, root, info.transcript_path
            )
        if info.model:
            with self._registry_lock:
                root.observed_main_model = info.model
                root.host_model = info.model

        next_generation = root.run_generations.get(
            (info.run_id, info.session_id, info.actor_id), 0
        )
        if info.explicit_generation is not None:
            generation = max(info.explicit_generation, next_generation)
        else:
            generation = next_generation
        scope_key: ScopeKey = (
            canonical,
            info.run_id,
            info.session_id,
            info.actor_id,
            generation,
        )

        if (
            canonical in _NORMALIZED_HOSTS
            and info.normalized is not None
            and info.normalized.event_type in {"session_start", "user_prompt", "tool_pre"}
        ):
            with self._registry_lock:
                if root.session_ended(info.session_id):
                    root.ended_sessions.discard(info.session_id)
                    if info.session_id == root_session_id:
                        root.ended_sessions.discard(root_session_id)
                    root.summary_recorded = False

        scope: ScopeRuntime | None = None
        for _attempt in range(4):
            candidate = self._get_or_create_scope(
                canonical,
                root_session_id,
                root,
                info,
                scope_key,
            )
            if candidate is None:
                return _neutral_envelope(canonical, event)
            candidate.lock.acquire()
            with self._registry_lock:
                current = self._scopes.get(scope_key)
                ended = root.session_ended(info.session_id)
            if not ended and not candidate.closed and current is candidate:
                scope = candidate
                break
            candidate.lock.release()
        if scope is None:
            return _neutral_envelope(canonical, event)

        try:
            envelope = self._process_scope_event(
                canonical, event, info, root, root_session_id, scope
            )
        finally:
            scope.lock.release()
        if (
            canonical in _NORMALIZED_HOSTS
            and info.hook_event_name.casefold() == "sessionend"
        ):
            self._finish_hook_session(root, info.session_id)
        return envelope

    def set_mode(self, new_mode: Literal["active", "observe", "off"]) -> dict[str, Any]:
        if not isinstance(new_mode, str) or new_mode not in _VALID_MODES:
            raise ValueError(f"invalid_mode: {new_mode!r}")
        with self._registry_lock:
            self._mode = new_mode
            self._cfg = dataclasses.replace(self._cfg, mode=new_mode)
            if self._persist_config:
                save_config(self._cfg)
            if new_mode == "off":
                for root in self._roots.values():
                    root.emergency_stopped = True
                    if not root.truncated:
                        root.truncated = True
                        root.truncated_reason = "mode_off"
                        try:
                            self._ledger_store.mark_truncated(
                                root.root_session_id, "mode_off"
                            )
                        except Exception:  # noqa: BLE001 - best effort
                            pass
                        with self._stats_lock:
                            self._totals["truncated_sessions"] += 1
                for scope in self._scopes.values():
                    scope.observe_adapter.condition = "off"
        self._telemetry.log_event(
            {"event_type": "mode_change", "condition": new_mode}
        )
        return self.status_snapshot()

    def status_snapshot(self) -> dict[str, Any]:
        with self._registry_lock:
            with self._stats_lock:
                totals = dict(self._totals)
            active_semantic_full = any(
                root.semantic_mode == "full" for root in self._roots.values()
            )
            semantic_mode = (
                "full"
                if active_semantic_full
                else effective_semantic_mode(self._cfg, self._environ)
            )
            return {
                "mode": self._mode,
                "semantic_mode": semantic_mode,
                "effective_preset": self._effective_preset,
                "resolved_base_preset": self._resolved_base_preset,
                "policy_digest": self._policy_digest,
                "active_root_sessions": len(self._roots),
                "active_scopes": len(self._scopes),
                "totals": totals,
            }

    def evict_idle_scopes(self, max_idle_s: float) -> int:
        if (
            isinstance(max_idle_s, bool)
            or not isinstance(max_idle_s, (int, float))
            or max_idle_s < 0
        ):
            raise ValueError("max_idle_s must be a non-negative number")
        cutoff = time.monotonic() - float(max_idle_s)
        with self._registry_lock:
            candidates = [
                scope
                for scope in self._scopes.values()
                if not scope.closed and scope.last_active_ts <= cutoff
            ]
        evicted = 0
        summary_targets: list[tuple[str, str]] = []
        for scope in candidates:
            if not scope.lock.acquire(blocking=False):
                continue
            try:
                with self._registry_lock:
                    root = self._roots.get(scope.root_key)
                    if (
                        self._scopes.get(scope.scope_key) is not scope
                        or scope.closed
                        or scope.last_active_ts > cutoff
                        or (
                            root is not None and root.session_ended(scope.scope_key[2])
                        )
                    ):
                        continue
                    root = self._roots.get(scope.root_key)
                staged = getattr(
                    scope.session.governor, "_staged_levers", None
                )
                if staged is not None:
                    try:
                        staged.reset_request_state("")
                    except Exception:  # noqa: BLE001 - best effort
                        pass
                try:
                    scope.session.finish(summarize_usage=False)
                except Exception:  # noqa: BLE001 - best effort
                    pass
                self._close_judge(scope)
                if root is not None:
                    self._flush_aux_usage(root, root.root_session_id)
                if scope.scope_key[0] == "antigravity":
                    try:
                        get_host_adapter("antigravity").clear_conversation(
                            scope.scope_key[2], clear_turns=True
                        )
                    except Exception:  # noqa: BLE001 - best effort
                        pass
                with self._registry_lock:
                    self._scopes.pop(scope.scope_key, None)
                    for did in list(scope.delivery_ids_owned):
                        if self._delivery_owners.get(did) == scope.scope_key:
                            self._delivery_owners.pop(did, None)
                    scope.delivery_ids_owned.clear()
                    self._clear_pending_subagent_prompts_for_scope_locked(
                        scope.scope_key
                    )
                    scope.closed = True
                    scope.pending_delivery_ids.clear()
                    has_siblings = any(
                        not other.closed and other.root_key == scope.root_key
                        for other in self._scopes.values()
                    )
                    if (
                        not has_siblings
                        and root is not None
                        and not root.summary_recorded
                    ):
                        root.summary_recorded = True
                        if self._should_record_session_summary(root):
                            summary_targets.append(scope.root_key)
                evicted += 1
            finally:
                scope.lock.release()
        if record_session_summary is not None:
            for host_name, root_sid in summary_targets:
                try:
                    record_session_summary(
                        self._cfg.state_dir,
                        host=host_name,
                        session_id=root_sid,
                        reason="idle_evict",
                    )
                except Exception:  # noqa: BLE001 - summary is best effort
                    pass
        if evicted:
            with self._stats_lock:
                self._totals["evicted_scopes"] += evicted
        return evicted

    @staticmethod
    def _should_record_session_summary(root: RootSessionRecord) -> bool:
        # Observe sessions cannot produce active interventions.
        return root.condition != "observe"

    def record_active_session_summaries(
        self, reason: str = "daemon_stop"
    ) -> int:
        if record_session_summary is None:
            return 0
        targets: list[tuple[str, str]] = []
        with self._registry_lock:
            for root_key, root in self._roots.items():
                if not root.summary_recorded and not root.session_ended(root_key[1]):
                    root.summary_recorded = True
                    if self._should_record_session_summary(root):
                        targets.append(root_key)
        written = 0
        for host_name, root_sid in targets:
            try:
                record_session_summary(
                    self._cfg.state_dir,
                    host=host_name,
                    session_id=root_sid,
                    reason=reason,
                )
                written += 1
            except Exception:  # noqa: BLE001 - summary is best effort
                pass
        return written

    @staticmethod
    def _close_judge(scope: ScopeRuntime) -> None:
        runtime = scope.judge_runtime
        if runtime is None:
            return
        try:
            runtime.close()
        except Exception:  # noqa: BLE001 - best effort
            pass

    def _finish_hook_session(self, root: RootSessionRecord, session_id: str) -> None:
        root_key = (root.host, root.root_session_id)
        ending_root = session_id == root.root_session_id
        with self._registry_lock:
            if root.session_ended(session_id):
                return
            root.ended_sessions.add(session_id)
            scopes = [
                scope
                for scope in self._scopes.values()
                if scope.root_key == root_key
                and (ending_root or scope.scope_key[2] == session_id)
            ]
        for scope in scopes:
            with scope.lock:
                if scope.closed:
                    continue
                scope.closed = True
                scope.pending_delivery_ids.clear()
                try:
                    scope.session.finish(summarize_usage=False)
                except Exception:  # noqa: BLE001 - best effort
                    pass
                self._close_judge(scope)

        # Keep the closed scopes registered until their final judge usage is read.
        self._flush_aux_usage(root, root.root_session_id)
        with self._registry_lock:
            for scope in scopes:
                for did in scope.delivery_ids_owned:
                    if self._delivery_owners.get(did) == scope.scope_key:
                        self._delivery_owners.pop(did, None)
                scope.delivery_ids_owned.clear()
                self._clear_pending_subagent_prompts_for_scope_locked(scope.scope_key)
                self._scopes.pop(scope.scope_key, None)
            if ending_root:
                root.summary_recorded = True
        if (
            ending_root
            and record_session_summary is not None
            and self._should_record_session_summary(root)
        ):
            try:
                record_session_summary(
                    self._cfg.state_dir, host=root.host, session_id=session_id
                )
            except Exception:  # noqa: BLE001 - summary is best effort
                pass

    def close(self) -> None:
        """Finish all scopes and shut down their semantic judge schedulers."""
        self.close_all()

    def close_all(self) -> None:
        with self._registry_lock:
            self._closed = True
            scopes = list(self._scopes.values())
            roots = list(self._roots.values())
        for scope in scopes:
            try:
                with scope.lock:
                    scope.closed = True
                    scope.pending_delivery_ids.clear()
                    staged = getattr(
                        scope.session.governor, "_staged_levers", None
                    )
                    if staged is not None:
                        try:
                            staged.reset_request_state("")
                        except Exception:  # noqa: BLE001 - best effort
                            pass
                    try:
                        scope.session.finish(summarize_usage=False)
                    except Exception:  # noqa: BLE001 - best effort
                        pass
                    self._close_judge(scope)
                    if scope.scope_key[0] == "antigravity":
                        try:
                            get_host_adapter("antigravity").clear_conversation(
                                scope.scope_key[2], clear_turns=True
                            )
                        except Exception:  # noqa: BLE001 - best effort
                            pass
            except Exception:  # noqa: BLE001 - best effort
                pass
        for root in roots:
            self._flush_aux_usage(root, root.root_session_id)
        with self._registry_lock:
            self._scopes.clear()
            self._delivery_owners.clear()
            self._pending_subagent_prompts.clear()
            self._confirmed_subagent_by_agent_id.clear()
            self._parent_constraints_cache.clear()

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _neutral_fallback(
        canonical: str | None, event: Mapping[str, Any]
    ) -> dict[str, Any]:
        if canonical in SUPPORTED_HOSTS:
            try:
                return _neutral_envelope(canonical, event)
            except Exception:  # noqa: BLE001 - fail open
                pass
        return {"seq": 0, "body": {}, "delivery_ids": []}

    def _get_root(
        self, canonical: str, root_session_id: str
    ) -> RootSessionRecord | None:
        with self._registry_lock:
            return self._roots.get((canonical, root_session_id))

    def _resolve_root_session_id(
        self,
        canonical: str,
        session_id: str,
        parent_session_id: str | None,
        explicit_root_session_id: str | None,
    ) -> str:
        with self._registry_lock:
            if explicit_root_session_id:
                if session_id:
                    self._session_to_root[
                        (canonical, session_id)
                    ] = explicit_root_session_id
                self._session_to_root.setdefault(
                    (canonical, explicit_root_session_id),
                    explicit_root_session_id,
                )
                return explicit_root_session_id
            if session_id:
                mapped = self._session_to_root.get((canonical, session_id))
                if mapped is not None:
                    return mapped
            if parent_session_id:
                root = parent_session_id
                current = parent_session_id
                seen = {parent_session_id}
                while True:
                    mapped = self._session_to_root.get((canonical, current))
                    if mapped is None:
                        break
                    if mapped in seen:
                        root = mapped
                        break
                    seen.add(mapped)
                    root = mapped
                    current = mapped
                if session_id:
                    self._session_to_root[(canonical, session_id)] = root
                return root
            root = session_id
            if session_id:
                self._session_to_root.setdefault((canonical, session_id), root)
            return root

    def _enroll_root(
        self,
        canonical: str,
        session_id: str,
        root_session_id: str,
        harness_version: str,
        *,
        transcript_path: str | None = None,
    ) -> RootSessionRecord | None:
        with self._registry_lock:
            existing = self._roots.get((canonical, root_session_id))
            if existing is not None:
                return existing
            mode = self._mode
            rq5 = dict(self._cfg.rq5)
            semantic_mode = effective_semantic_mode(
                self._cfg, self._environ, host=canonical
            )
            effective_preset = self._effective_preset
            digest = self._policy_digest
            resolved_base_preset = self._resolved_base_preset
            semantic_model = str(self._cfg.semantic_model or "unknown")
        if mode == "off":
            return None

        task_id = rq5.get("task_id")
        ledger = TrajectoryLedger(
            task_id=str(task_id or root_session_id),
            harness=canonical,
            model_id=(
                "local-only"
                if semantic_mode == "local_only"
                else semantic_model
            ),
        )
        record = RootSessionRecord(
            host=canonical,
            root_session_id=root_session_id,
            condition="observe" if mode == "observe" else "active",
            participant_id=rq5.get("participant_id"),
            period=rq5.get("period"),
            sequence=rq5.get("sequence"),
            task_id=task_id,
            semantic_mode=semantic_mode,
            effective_preset=effective_preset,
            policy_digest=digest,
            harness_version=harness_version,
            ledger=ledger,
            enrolled_at=_utc_now_iso(),
            resolved_base_preset=resolved_base_preset,
            baseline_usage=None,
            native_log_path=None,
        )

        try:
            persisted = self._ledger_store.get_session(root_session_id)
        except (OSError, ValueError):
            persisted = None
        usage = persisted.get("aux_usage") if persisted is not None else None
        if isinstance(usage, Mapping):
            for key in ("input_tokens", "output_tokens", "calls"):
                value = usage.get(key)
                if isinstance(value, int) and value >= 0:
                    record.aux_usage_totals[key] = value
            cost = usage.get("cost_usd")
            if usage.get("cost_known") is False or (
                record.aux_usage_totals.get("calls", 0) > 0 and cost is None
            ):
                record.aux_usage_totals["cost_usd"] = None
                record.aux_usage_totals["cost_known"] = False
            elif isinstance(cost, (int, float)) and 0 <= cost < float("inf"):
                record.aux_usage_totals["cost_usd"] = cost
            model = usage.get("model")
            if isinstance(model, str):
                record.aux_usage_totals["model"] = model

        with self._registry_lock:
            existing = self._roots.get((canonical, root_session_id))
            if existing is not None:
                return existing
            if self._mode == "off":
                return None
            if self._mode != record.condition:
                record.condition = (
                    "observe" if self._mode == "observe" else "active"
                )
            budget_type = getattr(online_runtime, "SubagentSemanticBudget", None)
            if callable(budget_type):
                record.subagent_semantic_budget = budget_type()
            self._roots[(canonical, root_session_id)] = record
            self._session_to_root.setdefault(
                (canonical, session_id), root_session_id
            )

        try:
            self._ledger_store.upsert_session(
                root_session_id,
                host=canonical,
                condition=record.condition,
                participant_id=record.participant_id,
                period=record.period,
                sequence=record.sequence,
                task_id=record.task_id,
                semantic_mode=record.semantic_mode,
                effective_preset=record.effective_preset,
                resolved_base_preset=record.resolved_base_preset,
                policy_digest=record.policy_digest,
                harness_version=record.harness_version,
                enrolled_at=record.enrolled_at,
                truncated=False,
                truncated_reason=None,
                baseline_usage=record.baseline_usage,
                native_log_path=record.native_log_path,
            )
        except Exception:  # noqa: BLE001 - ledger persistence is best effort
            pass
        try:
            self._telemetry.log_event(
                {
                    "event_type": "session_enrolled",
                    "host": canonical,
                    "root_session_id": root_session_id,
                    "session_id": session_id,
                    "condition": record.condition,
                    "participant_id": record.participant_id,
                    "period": record.period,
                    "sequence": record.sequence,
                    "task_id": record.task_id,
                    "semantic_mode": record.semantic_mode,
                    "effective_preset": record.effective_preset,
                    "resolved_base_preset": record.resolved_base_preset,
                    "policy_digest": record.policy_digest,
                    "harness_version": record.harness_version,
                }
            )
        except Exception:  # noqa: BLE001 - telemetry is best effort
            pass
        if transcript_path is not None:
            self._schedule_baseline_usage_discovery(
                canonical,
                root_session_id,
                record,
                transcript_path=transcript_path,
            )
        else:
            self._schedule_baseline_usage_discovery(
                canonical,
                root_session_id,
                record,
            )
        return record

    def _maybe_attach_transcript_path(
        self,
        canonical: str,
        root_session_id: str,
        record: RootSessionRecord,
        transcript_path: str,
    ) -> None:
        candidate = Path(transcript_path.strip()).expanduser()
        if not candidate.is_file():
            return
        resolved_str = str(candidate)
        should_discover = False
        with self._registry_lock:
            if (
                not self._closed
                and self._roots.get((canonical, root_session_id)) is record
                and record.native_log_path is None
            ):
                record.native_log_path = resolved_str
                should_discover = True
        if should_discover:
            self._schedule_baseline_usage_discovery(
                canonical,
                root_session_id,
                record,
                transcript_path=resolved_str,
            )

    def _schedule_baseline_usage_discovery(
        self,
        canonical: str,
        root_session_id: str,
        record: RootSessionRecord,
        *,
        transcript_path: str | None = None,
    ) -> threading.Thread:
        def _discover() -> None:
            try:
                explicit_log: Path | None = None
                if isinstance(transcript_path, str) and transcript_path.strip():
                    candidate = Path(transcript_path.strip()).expanduser()
                    if candidate.is_file():
                        explicit_log = candidate
                if explicit_log is not None:
                    snapshot = extract_session_usage(
                        canonical,
                        root_session_id,
                        log_path=explicit_log,
                    )
                else:
                    snapshot = extract_session_usage(
                        canonical,
                        root_session_id,
                    )
                baseline_usage = snapshot.to_dict()
                native_log_path = (
                    str(snapshot.source_path) if snapshot.source_path else None
                )
                with self._registry_lock:
                    if (
                        self._closed
                        or self._roots.get((canonical, root_session_id))
                        is not record
                    ):
                        return
                    record.baseline_usage = baseline_usage
                    record.native_log_path = native_log_path
                    if snapshot.model and not record.host_model:
                        record.host_model = snapshot.model
                self._ledger_store.upsert_session(
                    root_session_id,
                    baseline_usage=baseline_usage,
                    native_log_path=native_log_path,
                )
            except Exception:  # noqa: BLE001 - discovery is best effort
                pass

        thread = threading.Thread(
            target=_discover,
            name="tokenguard-baseline-usage",
            daemon=True,
        )
        thread.start()
        return thread

    def _get_or_create_scope(
        self,
        canonical: str,
        root_session_id: str,
        root: RootSessionRecord,
        info: _EventInfo,
        scope_key: ScopeKey,
    ) -> ScopeRuntime | None:
        if canonical not in SUPPORTED_HOSTS:
            raise ValueError(f"unsupported_host: {canonical!r}")
        with self._registry_lock:
            if self._closed or root.session_ended(info.session_id):
                return None
            existing = self._scopes.get(scope_key)
            if existing is not None and not existing.closed:
                return existing
            if existing is not None:
                self._scopes.pop(scope_key, None)

        env_map = self._environ if self._environ is not None else os.environ
        debug_audit = bool(self._cfg.rq5.get("debug_audit")) or (
            str(env_map.get("TOKENGUARD_DEBUG_AUDIT") or "").strip() == "1"
        )
        audit_path: Path | None = None
        if debug_audit:
            safe_sid = (
                re.sub(r"[^A-Za-z0-9_.-]+", "_", root_session_id).strip("._")
                or "session"
            )
            audit_dir = Path(self._cfg.state_dir) / "audit"
            audit_path = audit_dir / f"{safe_sid}.jsonl"
            try:
                audit_dir.mkdir(parents=True, exist_ok=True)
                apply_restrictive_permissions(audit_dir)
            except OSError:
                pass

        binding, resolution = build_user_plugin_binding(
            self._cfg,
            host=canonical,
            run_id=scope_key[1],
            session_id=scope_key[2],
            actor_id=scope_key[3],
            generation=scope_key[4],
            harness_version=info.harness_version,
            audit_path=audit_path,
            ledger=root.ledger,
            environ=self._environ,
            semantic_factory=None if canonical in _NORMALIZED_HOSTS else self._semantic_factory,
        )
        runtime = resolution.judge_runtime
        if runtime is not None and root_session_id != runtime.context.root_session_id:
            runtime.context = dataclasses.replace(runtime.context, root_session_id=root_session_id)
        if root.subagent_semantic_budget is not None and hasattr(
            binding.semantic, "subagent_semantic_budget"
        ):
            semantic = dataclasses.replace(
                binding.semantic,
                subagent_semantic_budget=root.subagent_semantic_budget,
            )
            binding = dataclasses.replace(binding, semantic=semantic)
        try:
            session = open_session(
                binding, graph_context_for(canonical, binding.path_platform)
            )
            if canonical == "claude":
                adapter = ClaudeOnlineHookBridge()
            elif canonical == "codex":
                adapter = CodexOnlineHookBridge()
            elif canonical == "dsh":
                adapter = DshOnlineBridge()
            elif canonical in _NORMALIZED_HOSTS:
                adapter = get_host_adapter(canonical).create_bridge()
            else:
                raise ValueError(f"unsupported_host: {canonical!r}")
        except Exception:
            if runtime is not None:
                runtime.close()
            raise

        changed_policy: tuple[str, str, str, str] | None = None
        with self._registry_lock:
            existing = self._scopes.get(scope_key)
            unavailable = self._closed or root.session_ended(info.session_id)
            if unavailable or (existing is not None and not existing.closed):
                if runtime is not None:
                    runtime.close()
                return None if unavailable else existing
            if existing is not None:
                self._scopes.pop(scope_key, None)
            condition: Literal["active", "observe", "off"] = (
                "off" if root.emergency_stopped else root.condition
            )
            scope = ScopeRuntime(
                scope_key=scope_key,
                root_key=(canonical, root_session_id),
                lock=threading.Lock(),
                session=session,
                adapter=adapter,
                judge_runtime=runtime,
                observe_adapter=ObserveModeAdapter(condition=condition),
                resolved_base_preset=(
                    resolution.resolved_base_preset
                    or getattr(resolution.policy_config, "stage25_variant", "")
                    or resolution.effective_preset
                ),
            )
            if condition != "active" and runtime is not None and runtime.is_slow_cli:
                # Passive observe/off mode must not spawn heavy host CLI judge
                # subprocesses (e.g. `codex exec`) and burn user quota.
                session.governor._suppress_slow_cli_prefetch = True
            self._scopes[scope_key] = scope
            if runtime is not None:
                root.has_judge_runtime = True
            old_policy = (
                root.semantic_mode,
                root.effective_preset,
                root.policy_digest,
                root.resolved_base_preset,
            )
            new_policy = (
                resolution.semantic_mode,
                resolution.effective_preset,
                resolution.policy_digest,
                scope.resolved_base_preset,
            )
            root.semantic_mode = new_policy[0]
            root.effective_preset = new_policy[1]
            root.policy_digest = new_policy[2]
            root.resolved_base_preset = new_policy[3]
            self._effective_preset = resolution.effective_preset
            self._policy_digest = resolution.policy_digest
            self._resolved_base_preset = new_policy[3]
            if old_policy != new_policy:
                changed_policy = new_policy

        if changed_policy is not None:
            try:
                self._ledger_store.upsert_session(
                    root_session_id,
                    semantic_mode=changed_policy[0],
                    effective_preset=changed_policy[1],
                    policy_digest=changed_policy[2],
                    resolved_base_preset=changed_policy[3],
                )
            except Exception:  # noqa: BLE001 - ledger persistence is best effort
                pass
        return scope

    @staticmethod
    def _tool_output_text(value: Any) -> str:
        if isinstance(value, str):
            return value
        if isinstance(value, (bytes, bytearray)):
            return bytes(value).decode("utf-8", errors="replace")
        if isinstance(value, Mapping):
            parts: list[str] = []
            for key in (
                "content",
                "stdout",
                "output",
                "text",
                "result",
                "message",
            ):
                if key not in value:
                    continue
                text = SessionManager._tool_output_text(value.get(key))
                if text and text not in parts:
                    parts.append(text)
            return "\n".join(parts)
        if isinstance(value, (list, tuple)):
            return "\n".join(
                text
                for item in value
                if (text := SessionManager._tool_output_text(item))
            )
        return ""

    @staticmethod
    def _tool_event_details(
        event: Mapping[str, Any],
        *,
        normalized: NormalizedEvent | None = None,
    ) -> tuple[str | None, str, str]:
        raw_payload = event.get("payload")
        payload = raw_payload if isinstance(raw_payload, Mapping) else {}
        tool_call = (
            payload.get("toolCall")
            if isinstance(payload.get("toolCall"), Mapping)
            else {}
        )
        tool_name = _first_non_blank(
            (
                (event, "tool_name"),
                (payload, "tool_name"),
                (tool_call, "name"),
            )
        )
        if tool_name is None and normalized is not None:
            tool_name = _non_blank_str(normalized.native_tool_name)
        tool_input: Mapping[str, Any] = {}
        for source in (event, payload):
            for key in ("tool_input", "arguments", "input"):
                candidate = source.get(key)
                if isinstance(candidate, Mapping):
                    tool_input = candidate
                    break
            if tool_input:
                break
        if not tool_input and isinstance(tool_call.get("args"), Mapping):
            tool_input = tool_call["args"]
        if not tool_input and normalized is not None:
            tool_input = normalized.arguments or normalized.raw_arguments or {}
        target = _first_non_blank(
            tuple(
                (tool_input, key)
                for key in (
                    "file_path",
                    "path",
                    "target_path",
                    "target",
                    "command",
                    "cmd",
                    "Path",
                    "AbsolutePath",
                    "TargetFile",
                    "SearchPath",
                    "SearchDirectory",
                    "DirectoryPath",
                    "CommandLine",
                )
            )
        )
        cache_key = target or tool_name or "tool"
        output: Any = None
        found = False
        for source in (event, payload):
            for key in (
                "tool_response",
                "tool_output",
                "output",
                "result",
                "content",
            ):
                if key in source:
                    output = source.get(key)
                    found = True
                    break
            if found:
                break
        return tool_name, cache_key, SessionManager._tool_output_text(output)

    @staticmethod
    def _remember_output_chars(
        scope: ScopeRuntime, cache_key: str, output_chars: int
    ) -> None:
        if output_chars <= 0:
            return
        scope.recent_output_chars[cache_key] = output_chars
        scope.recent_output_chars.move_to_end(cache_key)
        while len(scope.recent_output_chars) > 256:
            scope.recent_output_chars.popitem(last=False)

    def _delivery_metadata(
        self,
        scope: ScopeRuntime,
        proposed_ids: tuple[str, ...],
        written_ids: list[str],
    ) -> tuple[list[str], str | None, str | None]:
        governor = scope.session.governor
        deliveries = getattr(governor, "_deliveries", {})
        staged = getattr(governor, "_staged_levers", None)
        emitted = getattr(staged, "_emitted", {}) if staged is not None else {}
        lever_ids: list[str] = []
        primary_subtype: str | None = None
        primary_reason_code: str | None = None
        for delivery_id in (*proposed_ids, *written_ids):
            state = deliveries.get(delivery_id)
            emitted_record = emitted.get(delivery_id)
            subtype = getattr(state, "subtype", None)
            audit = getattr(state, "audit", None)
            reason_code = getattr(audit, "reason_code", None)
            if primary_subtype is None and subtype:
                primary_subtype = str(subtype)
            if primary_reason_code is None and reason_code:
                primary_reason_code = str(reason_code)
            lever = getattr(emitted_record, "lever", None)
            candidate = lever or subtype or reason_code
            if candidate and str(candidate) not in lever_ids:
                lever_ids.append(str(candidate))
        return lever_ids, primary_subtype, primary_reason_code

    def _flush_aux_usage(
        self, root: RootSessionRecord, root_session_id: str
    ) -> tuple[int, int, float | None, str | None]:
        with root.aux_usage_lock:
            aux_input_tokens = 0
            aux_output_tokens = 0
            aux_cost_usd = 0.0
            batch_cost_known = True
            last_model: str | None = None
            calls = 0

            with self._registry_lock:
                root_scopes = [
                    sc
                    for sc in self._scopes.values()
                    if sc.root_key == (root.host, root_session_id)
                ]
            has_judge_runtime = root.has_judge_runtime or any(
                sc.judge_runtime is not None for sc in root_scopes
            )

            if has_judge_runtime:
                # JudgeRuntimeBundle mirrors attempts into root.ledger.raw_usages
                # while also recording them in runtime.meter. Mark mirror records
                # flushed so each physical judge call is counted exactly once.
                for record in list(root.ledger.raw_usages):
                    if record.role.is_tool_overhead:
                        root.flushed_aux_attempts.add(record.attempt_id)
            else:
                for record in list(root.ledger.raw_usages):
                    if (
                        record.attempt_id in root.flushed_aux_attempts
                        or not record.role.is_tool_overhead
                        or (
                            record.input_tokens is None
                            and record.output_tokens is None
                        )
                    ):
                        continue
                    try:
                        normalized = normalize_usage(record)
                        non_cached_input = normalized.non_cached_input_tokens
                        total_input = normalized.total_input_tokens
                        output_tokens = normalized.output_tokens
                        cache_read_tokens = normalized.cache_read_tokens
                        cache_write_tokens = normalized.cache_write_tokens
                    except Exception:  # noqa: BLE001 - preserve raw known counts
                        non_cached_input = int(record.input_tokens or 0)
                        cache_read_tokens = int(record.cache_read_tokens or 0)
                        cache_write_tokens = int(record.cache_write_tokens or 0)
                        total_input = (
                            non_cached_input
                            if record.input_includes_cache
                            else non_cached_input
                            + cache_read_tokens
                            + cache_write_tokens
                        )
                        output_tokens = int(record.output_tokens or 0)
                    try:
                        cost, _price_version = estimate_cost_usd(
                            record.model_id,
                            input_tokens=non_cached_input,
                            output_tokens=output_tokens,
                            cache_read_tokens=cache_read_tokens,
                            cache_write_tokens=cache_write_tokens,
                        )
                    except Exception:  # noqa: BLE001 - pricing is best effort
                        cost = None
                    aux_input_tokens += total_input
                    aux_output_tokens += output_tokens
                    if cost is None:
                        if (
                            (total_input + output_tokens) > 0
                            and record.model_id != "ollama"
                        ):
                            batch_cost_known = False
                    else:
                        aux_cost_usd += float(cost)
                    last_model = record.model_id or last_model
                    calls += 1
                    root.flushed_aux_attempts.add(record.attempt_id)

            for sc in root_scopes:
                runtime = sc.judge_runtime
                if runtime is None:
                    continue
                try:
                    jdict = runtime.meter.to_aux_usage_dict(root_session_id)
                except Exception:  # noqa: BLE001 - best effort
                    continue
                prev_calls = int(sc.judge_usage.get("calls", 0) or 0)
                cur_calls = int(jdict.get("calls", 0) or 0)
                d_calls = max(0, cur_calls - prev_calls)
                if d_calls <= 0:
                    continue
                d_in = max(
                    0,
                    int(jdict.get("input_tokens", 0) or 0)
                    - int(sc.judge_usage.get("input_tokens", 0) or 0),
                )
                d_out = max(
                    0,
                    int(jdict.get("output_tokens", 0) or 0)
                    - int(sc.judge_usage.get("output_tokens", 0) or 0),
                )
                cur_cost = jdict.get("cost_usd")
                prev_cost = sc.judge_usage.get("cost_usd")
                j_cost_known = (
                    jdict.get("cost_known") is not False
                    and isinstance(cur_cost, (int, float))
                    and not isinstance(cur_cost, bool)
                )
                if j_cost_known:
                    d_cost = max(
                        0.0, float(cur_cost) - float(prev_cost or 0.0)
                    )
                    aux_cost_usd += d_cost
                else:
                    batch_cost_known = False
                sc.judge_usage = dict(jdict)
                aux_input_tokens += d_in
                aux_output_tokens += d_out
                calls += d_calls
                jmodel = jdict.get("model")
                if isinstance(jmodel, str) and jmodel.strip():
                    last_model = jmodel.strip()

            if calls:
                totals = root.aux_usage_totals
                totals["input_tokens"] += aux_input_tokens
                totals["output_tokens"] += aux_output_tokens
                if (
                    not batch_cost_known
                    or totals.get("cost_known") is False
                    or totals.get("cost_usd") is None
                ):
                    totals["cost_usd"] = None
                    totals["cost_known"] = False
                else:
                    totals["cost_usd"] = round(
                        float(totals["cost_usd"]) + aux_cost_usd, 8
                    )
                totals["calls"] += calls
                totals["model"] = last_model or totals.get("model")
                try:
                    self._ledger_store.upsert_session(root_session_id, aux_usage=totals)
                except Exception:  # noqa: BLE001 - persistence is best effort
                    pass
        return (
            aux_input_tokens,
            aux_output_tokens,
            (round(aux_cost_usd, 8) if batch_cost_known else None),
            last_model,
        )

    @staticmethod
    def _inject_synthetic_context(
        canonical: str,
        envelope: dict[str, Any],
        *,
        hook_event_name: str,
        message: str,
        delivery_id: str,
    ) -> None:
        if canonical == "antigravity":
            output = {
                "injectSteps": [{"systemMessage": {"systemMessage": message}}]
            }
            envelope["body"] = output
            envelope["response"] = output
            envelope["delivery_ids"] = [delivery_id]
            envelope["written_delivery_ids"] = [delivery_id]
            envelope["delivery_texts"] = {delivery_id: message}
            return
        specific = {
            "hookEventName": hook_event_name,
            "additionalContext": message,
        }
        envelope["body"] = (
            {"output": {"hookSpecificOutput": specific}}
            if canonical == "claude"
            else {"hookSpecificOutput": specific}
        )
        envelope["delivery_ids"] = [delivery_id]
        envelope["written_delivery_ids"] = [delivery_id]
        envelope["delivery_texts"] = {delivery_id: message}

    @staticmethod
    def _inject_synthetic_deny(
        canonical: str,
        envelope: dict[str, Any],
        *,
        message: str,
        delivery_id: str,
    ) -> None:
        if canonical == "antigravity":
            output = {"decision": "deny", "reason": message}
            envelope["body"] = output
            envelope["response"] = output
            envelope["delivery_ids"] = [delivery_id]
            envelope["written_delivery_ids"] = [delivery_id]
            envelope["delivery_texts"] = {delivery_id: message}
            return
        specific = {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": message,
        }
        envelope["body"] = (
            {"output": {"hookSpecificOutput": specific}}
            if canonical == "claude"
            else {"hookSpecificOutput": specific}
        )
        envelope["delivery_ids"] = [delivery_id]
        envelope["written_delivery_ids"] = [delivery_id]
        envelope["delivery_texts"] = {delivery_id: message}

    @staticmethod
    def _is_unbounded_git_diff_subcmd(subcmd: str) -> bool:
        stages = _split_shell_pipeline(subcmd)
        if not stages:
            return False
        first = stages[0]
        if not first:
            return False
        head = first[0].replace("\\", "/").rsplit("/", 1)[-1].casefold()
        if head.endswith(".exe"):
            head = head[:-4]
        if head != "git":
            return False
        args = first[1:]
        index = 0
        while index < len(args):
            token = args[index]
            if token in {"-C", "--git-dir", "--work-tree"}:
                index += 2
                continue
            if token.startswith("-"):
                index += 1
                continue
            break
        if index >= len(args) or args[index].casefold() != "diff":
            return False
        # Piped to a bounding filter (head/tail/sed/grep/rg/wc) -> bounded.
        for later in stages[1:]:
            if not later:
                continue
            p_head = later[0].replace("\\", "/").rsplit("/", 1)[-1].casefold()
            if p_head.endswith(".exe"):
                p_head = p_head[:-4]
            if p_head in _GIT_DIFF_BOUNDING_PIPES:
                return False
        diff_args = args[index + 1 :]
        for pos, token in enumerate(diff_args):
            if token in _GIT_DIFF_BOUNDING_FLAGS:
                return False
            if token.startswith(("--stat=", "--unified=0", "--unified=1")):
                return False
            if token == "-U" and pos + 1 < len(diff_args):
                if diff_args[pos + 1] in {"0", "1"}:
                    return False
            if token == "--" and pos + 1 < len(diff_args):
                return False
        return True

    @staticmethod
    def _is_broad_repo_scan_subcmd(subcmd: str) -> bool:
        stages = _split_shell_pipeline(subcmd)
        if not stages:
            return False
        first = stages[0]
        if not first:
            return False
        head = first[0].replace("\\", "/").rsplit("/", 1)[-1].casefold()
        if head.endswith(".exe"):
            head = head[:-4]
        args = first[1:]

        if head == "rg":
            if "--files" not in args:
                return False
            paths: list[str] = []
            index = 0
            end_of_opts = False
            while index < len(args):
                token = args[index]
                if end_of_opts:
                    paths.append(token)
                    index += 1
                    continue
                if token == "--":
                    end_of_opts = True
                    index += 1
                    continue
                if token in _RG_VALUE_FLAGS:
                    index += 2
                    continue
                if token.startswith("-"):
                    index += 1
                    continue
                paths.append(token)
                index += 1
            return not paths or all(p in {".", "./"} for p in paths)

        if head == "find":
            paths = []
            index = 0
            while index < len(args):
                token = args[index]
                if token.startswith("-") or token in {"(", "!", ","}:
                    break
                paths.append(token)
                index += 1
            # Single-directory listing (`-maxdepth 1` or `0`) is narrow.
            rest = args[index:]
            for pos, token in enumerate(rest):
                if token == "-maxdepth" and pos + 1 < len(rest):
                    if rest[pos + 1] in {"0", "1"}:
                        return False
            return not paths or all(p in {".", "./"} for p in paths)

        if head == "ls":
            has_recursive = False
            paths = []
            end_of_opts = False
            for token in args:
                if end_of_opts:
                    paths.append(token)
                    continue
                if token == "--":
                    end_of_opts = True
                    continue
                if token == "--recursive":
                    has_recursive = True
                    continue
                if token.startswith("-") and not token.startswith("--"):
                    if "R" in token[1:]:
                        has_recursive = True
                    continue
                if token.startswith("-"):
                    continue
                paths.append(token)
            if not has_recursive:
                return False
            return not paths or all(p in {".", "./"} for p in paths)

        return False

    @classmethod
    def _command_has_broad_repo_scan(
        cls,
        tool_name: str | None,
        tool_input: Mapping[str, Any],
    ) -> bool:
        if not tool_name or tool_name.strip().casefold() not in _SHELL_TOOL_NAMES:
            return False
        raw_cmd = _shell_command_text(tool_input)
        if not raw_cmd:
            return False
        unwrapped = _unwrap_shell_launcher(raw_cmd)
        subcmds = _split_compound_shell(unwrapped)
        if not subcmds:
            return False
        return any(cls._is_broad_repo_scan_subcmd(sub) for sub in subcmds)

    @staticmethod
    def _is_bare_unbounded_pytest_subcmd(subcmd: str) -> bool:
        stages = _split_shell_pipeline(subcmd)
        if not stages:
            return False
        first = stages[0]
        if not first:
            return False
        head = first[0].replace("\\", "/").rsplit("/", 1)[-1].casefold()
        if head.endswith(".exe"):
            head = head[:-4]
        args = first[1:]
        pytest_args: list[str] | None = None
        if head == "pytest":
            pytest_args = list(args)
        elif head in {"python", "python3"} or head.startswith("python3."):
            index = 0
            while index < len(args) and args[index] in {"-B", "-u", "-s", "-E"}:
                index += 1
            if (
                index + 1 < len(args)
                and args[index] == "-m"
                and args[index + 1] == "pytest"
            ):
                pytest_args = list(args[index + 2 :])
        if pytest_args is None:
            return False

        index = 0
        end_of_opts = False
        while index < len(pytest_args):
            token = pytest_args[index]
            if end_of_opts:
                if token not in {".", "./"}:
                    return False
                index += 1
                continue
            if token == "--":
                end_of_opts = True
                index += 1
                continue
            if token in {"-q", "--quiet"}:
                return False
            if token.startswith("-") and not token.startswith("--"):
                if "q" in token[1:] or token.startswith("-k"):
                    return False
                if token in _PYTEST_VALUE_FLAGS:
                    index += 2
                    continue
                index += 1
                continue
            if token == "--tb" or token.startswith("--tb="):
                return False
            if token == "--keyword" or token.startswith("--keyword="):
                return False
            if token in _PYTEST_VALUE_FLAGS:
                index += 2
                continue
            if token.startswith("--"):
                index += 1
                continue
            if token not in {".", "./"}:
                return False
            index += 1
        return True

    @classmethod
    def _detect_codex_mega_dump(
        cls,
        tool_name: str | None,
        tool_input: Mapping[str, Any],
        cwd: str | None,
        *,
        turn_index: int = 1,
        repo_scanned_earlier: bool = False,
    ) -> tuple[str, str, str, int] | None:
        """Detect 1-shot high-bloat shell anti-patterns on Codex PreToolUse."""
        if not tool_name or tool_name.strip().casefold() not in _SHELL_TOOL_NAMES:
            return None
        raw_cmd = _shell_command_text(tool_input)
        if not raw_cmd:
            return None
        unwrapped = _unwrap_shell_launcher(raw_cmd)
        subcmds = _split_compound_shell(unwrapped)
        if not subcmds:
            return None
        norm_cmd = _normalize_shell_command_for_retry(raw_cmd)

        # (a) Unbounded git diff.
        for subcmd in subcmds:
            if cls._is_unbounded_git_diff_subcmd(subcmd):
                return (
                    norm_cmd,
                    "codex_unbounded_git_diff_guard",
                    (
                        "F.4: Unbounded `git diff` can flood context. Use "
                        "`git diff --stat`, `git diff -- <path>`, `-U1`, or "
                        "`| head -n 120` (retry the same command if you need "
                        "the full diff)."
                    ),
                    10_000,
                )

        # (b) Turn 2+ broad repo rescan after earlier turn already scanned repo.
        if turn_index >= 2 and repo_scanned_earlier:
            for subcmd in subcmds:
                if cls._is_broad_repo_scan_subcmd(subcmd):
                    return (
                        norm_cmd,
                        "codex_turn2_repo_rescan_guard",
                        (
                            "F.4: Repo paths were already scanned in an earlier "
                            "turn. Use `rg -n <symbol> <subdir>` or known paths "
                            "from Turn 1 instead of re-scanning the repo root "
                            "(retry the same command if you need a full rescan)."
                        ),
                        6_000,
                    )

        # (c) Turn 2+ bare unbounded full-suite pytest.
        if turn_index >= 2:
            for subcmd in subcmds:
                if cls._is_bare_unbounded_pytest_subcmd(subcmd):
                    return (
                        norm_cmd,
                        "codex_turn2_bare_pytest_guard",
                        (
                            "F.4: Run targeted tests first "
                            "(`python -m pytest <target_test.py> -q --tb=short`) "
                            "to avoid verbose full-suite output (retry the same "
                            "command if you need the full suite)."
                        ),
                        8_000,
                    )

        # (d) >= 3 chained full-file / large-slice dumps without rg/grep.
        for subcmd in subcmds:
            stages = _split_shell_pipeline(subcmd) or []
            for words in stages:
                if not words:
                    continue
                head = words[0].replace("\\", "/").rsplit("/", 1)[-1].casefold()
                if head in {"rg", "grep"}:
                    return None

        dump_paths: list[str] = []
        dump_count = 0
        path_platform = "windows" if os.name == "nt" else "posix"
        for subcmd in subcmds:
            specs, _pure = _extract_pipeline_file_reads(
                subcmd, cwd=cwd, platform=path_platform
            )
            for spec in specs:
                is_large = spec.full_file or any(
                    (end - start + 1) >= _MEGA_DUMP_LARGE_SLICE_LINES
                    for start, end in spec.ranges
                )
                if is_large:
                    dump_count += 1
                    if spec.path not in dump_paths:
                        dump_paths.append(spec.path)
        if dump_count >= _MEGA_DUMP_MIN_FILES:
            total_bytes = 0
            existing_count = 0
            for path in dump_paths:
                try:
                    if os.path.isfile(path):
                        existing_count += 1
                        total_bytes += min(os.path.getsize(path), 64_000)
                except OSError:
                    continue
            if (
                dump_paths
                and existing_count == len(dump_paths)
                and total_bytes < _MEGA_DUMP_MIN_BYTES
            ):
                return None
            est_chars = max(total_bytes, dump_count * 3200)
            return (
                norm_cmd,
                "codex_chained_file_dump_guard",
                (
                    "F.4: Avoid dumping 3+ full files in one command. Read "
                    "1-2 targeted slices with `rg -n` + `sed -n` instead "
                    "(retry the same command if you need all files at once)."
                ),
                est_chars,
            )
        return None

    @staticmethod
    def _snapshot_parent_constraints(scope: ScopeRuntime) -> ParentConstraints:
        """Collect active user constraints from the currently locked scope."""

        constraints: list[str] = []
        seen: set[str] = set()

        def _add(raw: Any) -> None:
            text = " ".join(str(raw or "").split()).strip()
            if not text:
                return
            key = text.casefold()
            if key not in seen:
                seen.add(key)
                constraints.append(text[:120])

        governor = scope.session.governor
        governor._apply_published_intent_snapshot()
        staged = getattr(governor, "_staged_levers", None)
        if staged is not None:
            for item in getattr(staged, "constraints", ()) or ():
                _add(item)
        intent_snapshot = getattr(governor, "_intent_snapshot", None)
        if intent_snapshot is not None:
            snap_constraints = (
                intent_snapshot.get("constraints")
                if isinstance(intent_snapshot, Mapping)
                else getattr(intent_snapshot, "constraints", ())
            )
            for item in snap_constraints or ():
                _add(item)
        read_bans = getattr(governor, "active_standing_bans", None)
        bans = tuple(read_bans()) if callable(read_bans) else ()
        for ban in bans:
            _add(ban.quote)
        return bans, tuple(constraints)

    def _refresh_claude_parent_constraints(self, child: ScopeRuntime) -> None:
        dispatch = child.parent_dispatch
        if dispatch is None:
            return
        with self._registry_lock:
            parent = self._scopes.get(dispatch.parent_scope_key)
        if (
            parent is None or parent is child or parent.closed
            or parent is not dispatch.parent_scope_ref()
        ):
            return

        governor = parent.session.governor
        origin = (dispatch.parent_scope_key[4], dispatch.parent_epoch)
        # The parent sets this deadline when it launches the turn's prefetch.
        with governor._request_kind_cache_lock:
            publication_key = next(
                (
                    key for key in governor._request_kind_inflight
                    if isinstance(key, tuple) and key[:2] == origin
                ),
                None,
            )
            publication = governor._request_kind_inflight.get(publication_key)
            deadline = governor._ban_publication_deadlines.get(publication_key)
        if publication is not None and deadline is not None and not parent.closed:
            remaining = deadline - time.monotonic()
            if remaining > 0:
                publication.wait(timeout=remaining)

        if parent.lock.acquire(blocking=False):
            try:
                if parent.closed:
                    return
                bans, constraints = self._snapshot_parent_constraints(parent)
            finally:
                parent.lock.release()
        else:
            # A busy parent owns its mutable governor state. The worker and the
            # parent exchange immutable snapshots under the publication lock.
            with governor._request_kind_cache_lock:
                epoch = governor._current_user_prompt_epoch()
                published = governor._published_intent_snapshot
                snapshot = (
                    published[2]
                    if published is not None and published[:2] == (origin[0], epoch)
                    else governor._intent_snapshot
                )
                if parent.closed or snapshot.request_epoch != epoch:
                    return
                bans, constraints = snapshot.structured_bans, snapshot.constraints

        if bans or constraints:
            child.session.governor.inherit_parent_bans(
                bans, parent_constraints=constraints
            )

    def _sync_cursor_transcript_prompts(
        self,
        root: RootSessionRecord,
        scope: ScopeRuntime,
        info: _EventInfo,
    ) -> None:
        """Recover unseen user prompts from Cursor's transcript when headless CLI skips beforeSubmitPrompt."""
        norm = info.normalized
        if norm is None or not isinstance(scope.adapter, NormalizedBridge):
            return
        candidate = info.transcript_path or root.native_log_path
        transcript_file: Path | None = None
        if candidate:
            path_obj = Path(candidate)
            if path_obj.is_file():
                transcript_file = path_obj
        if transcript_file is None:
            try:
                from src.harness.user_plugin.usage_cursor import CursorUsageReader

                logs = CursorUsageReader().discover_logs(
                    conversation_id=info.session_id,
                    transcript_path=candidate,
                )
                if logs:
                    transcript_file = logs[0]
                    if not root.native_log_path:
                        root.native_log_path = str(transcript_file)
            except Exception:  # noqa: BLE001 - best effort
                return
        if transcript_file is None:
            return
        prompts: list[str] = []
        try:
            with transcript_file.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if not isinstance(row, Mapping) or row.get("role") != "user":
                        continue
                    msg = row.get("message")
                    content = msg.get("content") if isinstance(msg, Mapping) else None
                    if not isinstance(content, list):
                        continue
                    parts = [
                        block["text"]
                        for block in content
                        if isinstance(block, Mapping)
                        and block.get("type") == "text"
                        and isinstance(block.get("text"), str)
                    ]
                    if not parts:
                        continue
                    combined = "\n".join(parts)
                    match = re.search(
                        r"<user_query>\s*(.*?)\s*</user_query>",
                        combined,
                        re.DOTALL,
                    )
                    prompt_text = (match.group(1) if match else combined).strip()
                    if prompt_text:
                        prompts.append(prompt_text)
        except OSError:
            return
        if len(prompts) <= scope.cursor_transcript_prompt_count:
            return
        new_prompts = prompts[scope.cursor_transcript_prompt_count :]
        scope.cursor_transcript_prompt_count = len(prompts)
        for p_text in new_prompts:
            if scope.cursor_last_prompt_text == p_text and scope.turn_index > 0:
                continue
            scope.prompt_seq += 1
            scope.turn_index += 1
            root.turn_count += 1
            scope.cursor_last_prompt_text = p_text
            scope.mega_dump_nudged_cmds.clear()
            scope.turn_mega_nudge_count = 0
            synthetic = NormalizedEvent(
                host="cursor",
                surface=norm.surface,
                event_type="user_prompt",
                event_id=f"cursor-transcript-prompt:{info.session_id}:{scope.prompt_seq}",
                conversation_id=norm.conversation_id,
                root_session_id=norm.root_session_id,
                actor_id=scope.scope_key[3],
                generation=scope.scope_key[4],
                turn_id=f"cursor-transcript-turn-{scope.prompt_seq}",
                user_prompt=p_text,
                is_trusted_human_input=True,
                cwd=norm.cwd,
                workspace_roots=norm.workspace_roots,
                model_id=norm.model_id,
                transcript_path=str(transcript_file),
                native_event_name="beforeSubmitPrompt",
            )
            try:
                scope.adapter.handle_bound(scope.session, synthetic)
            except Exception:  # noqa: BLE001 - best effort
                pass

    def _refresh_claude_parent_before_tool(
        self, scope: ScopeRuntime, dispatched: dict[str, Any]
    ) -> None:
        dispatch = scope.parent_dispatch
        if dispatch is None:
            return
        payload = dispatched.get("payload", dispatched)
        if not isinstance(payload, Mapping):
            payload = dispatched
        tool = (_non_blank_str(payload.get("tool_name")) or "").casefold()
        args = payload.get("tool_input")
        args = args if isinstance(args, Mapping) else {}
        if (
            tool in _WRITE_TOOL_NAMES
            and str(args.get("command") or "").strip().casefold() == "view"
        ):
            return
        cwd = _non_blank_str(payload.get("cwd"))
        if tool not in _WRITE_TOOL_NAMES and tool not in _GOVERNED_SHELL_TOOLS:
            identity = generic_tool_identity(tool, args, cwd=cwd or dispatch.parent_cwd)
            if identity is None or identity.operation not in {"file_edit", "shell"}:
                return
        if cwd is None and dispatch.parent_cwd is not None:
            if payload is dispatched:
                dispatched["cwd"] = dispatch.parent_cwd
            else:
                dispatched["payload"] = {**payload, "cwd": dispatch.parent_cwd}
        self._refresh_claude_parent_constraints(scope)

    def _cache_parent_constraints_locked(
        self, key: ParentKey, snapshot: ParentConstraints
    ) -> None:
        if any(snapshot):
            self._parent_constraints_cache[key] = snapshot
            self._parent_constraints_cache.move_to_end(key)
        else:
            self._parent_constraints_cache.pop(key, None)

    def _remove_dispatch_locked(self, key: PendingSubagentKey) -> None:
        self._pending_subagent_prompts.pop(key, None)
        for agent_key, entry in list(self._confirmed_subagent_by_agent_id.items()):
            if entry.key == key:
                self._confirmed_subagent_by_agent_id.pop(agent_key, None)

    def _prune_pending_subagent_prompts_locked(
        self, now: float | None = None
    ) -> None:
        ts = time.monotonic() if now is None else now
        cutoff = ts - self._pending_subagent_ttl_s
        for key in [
            k
            for k, entry in self._pending_subagent_prompts.items()
            if entry.created_ts < cutoff
        ]:
            self._remove_dispatch_locked(key)
        while len(self._pending_subagent_prompts) > self._pending_subagent_max:
            self._remove_dispatch_locked(next(iter(self._pending_subagent_prompts)))

        for akey in [
            k
            for k, entry in self._confirmed_subagent_by_agent_id.items()
            if entry.created_ts < cutoff
        ]:
            self._confirmed_subagent_by_agent_id.pop(akey, None)
        while (
            len(self._confirmed_subagent_by_agent_id)
            > self._pending_subagent_max
        ):
            self._confirmed_subagent_by_agent_id.popitem(last=False)

        while (
            len(self._parent_constraints_cache) > self._pending_subagent_max
        ):
            self._parent_constraints_cache.popitem(last=False)

    def _clear_pending_subagent_prompts_for_scope_locked(
        self, scope_key: ScopeKey
    ) -> None:
        host, run_id, session_id, actor_id, generation = scope_key
        for key in [
            k
            for k, entry in self._pending_subagent_prompts.items()
            if entry.parent_scope_key == scope_key
            or (
                k[0] == host
                and k[1] == run_id
                and k[3] == session_id
                and k[4] == actor_id
                and k[5] <= generation
            )
        ]:
            self._remove_dispatch_locked(key)
        for akey in [
            k
            for k, entry in self._confirmed_subagent_by_agent_id.items()
            if entry.parent_scope_key == scope_key
            or (
                k[0] == host
                and k[1] == run_id
                and k[3] == actor_id
                and entry.key[3] == session_id
            )
        ]:
            self._confirmed_subagent_by_agent_id.pop(akey, None)
        for key in list(self._parent_constraints_cache):
            if (
                key[:2] == (host, run_id)
                and key[3:5] == (session_id, actor_id)
                and key[5] <= generation
            ):
                self._parent_constraints_cache.pop(key, None)

    def _record_parent_subagent_dispatch(
        self,
        canonical: str,
        root_session_id: str,
        scope: ScopeRuntime,
        event: Mapping[str, Any],
        info: _EventInfo,
        *,
        stage: str,
        denied: bool = False,
    ) -> None:
        if canonical not in {"claude", "codex"}:
            return
        dispatch_tools = (
            _CLAUDE_DISPATCH_TOOLS
            if canonical == "claude"
            else _CODEX_DISPATCH_TOOLS
        )
        sources = (event, info.payload)
        tool_name = _first_non_blank(
            tuple((src, "tool_name") for src in sources)
        )
        if stage != "post_failure" and (
            not tool_name or tool_name.casefold() not in dispatch_tools
        ):
            return
        call_id = _first_non_blank(
            tuple((src, "tool_use_id") for src in sources)
        )
        tool_input: Mapping[str, Any] = {}
        for src in sources:
            candidate = src.get("tool_input")
            if isinstance(candidate, Mapping):
                tool_input = candidate
                break
        prompt_text = (
            _non_blank_str(tool_input.get("prompt"))
            or _non_blank_str(tool_input.get("description"))
        )
        subagent_type = (
            _non_blank_str(tool_input.get("subagent_type"))
            or _non_blank_str(tool_input.get("agent_type"))
            or _non_blank_str(tool_input.get("type"))
        )
        run_id = scope.scope_key[1]
        parent_key: ParentKey = (
            canonical, run_id, root_session_id, *scope.scope_key[2:]
        )
        if stage == "post_failure":
            if call_id:
                with self._registry_lock:
                    self._remove_dispatch_locked((*parent_key, call_id))
            return

        def make_entry(
            key: PendingSubagentKey, prompt: str
        ) -> _PendingSubagentPrompt:
            bans, constraints = self._snapshot_parent_constraints(scope)
            return _PendingSubagentPrompt(
                key=key,
                delegated_prompt=prompt,
                inherited_constraints=constraints,
                inherited_bans=bans,
                subagent_type=subagent_type,
                created_ts=time.monotonic(),
                parent_scope_key=scope.scope_key,
                parent_scope_ref=weakref.ref(scope),
                parent_epoch=scope.session.governor._current_user_prompt_epoch(),
                parent_cwd=_first_non_blank(((info.payload, "cwd"), (event, "cwd"))),
            )

        if stage == "pre":
            if denied or not call_id or not prompt_text:
                return
            key = (*parent_key, call_id)
            entry = make_entry(key, prompt_text)
            with self._registry_lock:
                self._prune_pending_subagent_prompts_locked()
                self._pending_subagent_prompts.setdefault(key, entry)
                self._cache_parent_constraints_locked(
                    parent_key, (entry.inherited_bans, entry.inherited_constraints)
                )
                self._prune_pending_subagent_prompts_locked()
            return

        if stage == "post":
            response: Mapping[str, Any] = {}
            for src in sources:
                cand = src.get("tool_response")
                if isinstance(cand, Mapping):
                    response = cand
                    break
            agent_id = _non_blank_str(
                response.get("agentId")
            ) or _non_blank_str(response.get("agent_id"))
            if not agent_id:
                return
            key = (*parent_key, call_id or f"post:{agent_id}")
            with self._registry_lock:
                self._prune_pending_subagent_prompts_locked()
                has_entry = key in self._pending_subagent_prompts
            fallback = (
                make_entry(key, prompt_text) if not has_entry and prompt_text else None
            )
            with self._registry_lock:
                entry = self._pending_subagent_prompts.get(key)
                if entry is None and fallback is not None:
                    entry = fallback
                    self._pending_subagent_prompts[key] = entry
                if entry is not None and entry.agent_id in (None, agent_id):
                    entry.agent_id = agent_id
                    akey: ConfirmedAgentKey = (
                        canonical,
                        run_id,
                        root_session_id,
                        agent_id,
                    )
                    self._confirmed_subagent_by_agent_id[akey] = entry
                    self._confirmed_subagent_by_agent_id.move_to_end(akey)
                self._prune_pending_subagent_prompts_locked()

    def _correlate_and_bind_child_scope(
        self,
        canonical: str,
        root: RootSessionRecord,
        root_session_id: str,
        scope: ScopeRuntime,
        dispatched: dict[str, Any],
        event: Mapping[str, Any],
        info: _EventInfo,
        *,
        trusted_dsh_delegation: bool,
    ) -> None:
        """Reliably correlate a child scope with its parent dispatch (ZERO guessing)."""

        sources = (event, info.payload)
        explicit_agent_id = _first_non_blank(
            tuple(
                (src, key)
                for src in sources
                for key in ("agent_id", "agent", "actor_id", "actor")
            )
        )
        has_distinct_parent = (
            info.parent_session_id is not None
            and info.parent_session_id != info.session_id
        )
        dsh_parent_id = (
            info.parent_session_id
            if canonical == "dsh" and has_distinct_parent
            else None
        )
        child_agent_id = scope.scope_key[3]
        is_named_child = child_agent_id.casefold() != DEFAULT_ACTOR_ID and (
            canonical == "dsh" or explicit_agent_id == child_agent_id
        )
        if not is_named_child and (dsh_parent_id is None or scope.turn_index):
            return
        is_subagent_start = (
            canonical in {"claude", "codex"}
            and info.hook_event_name == "SubagentStart"
        )
        explicit_delegated = _first_non_blank(
            tuple(
                (src, key)
                for src in sources
                for key in ("delegated_prompt", "delegatedPrompt")
            )
        )
        if canonical == "dsh":
            if not trusted_dsh_delegation:
                explicit_delegated = None
            elif explicit_delegated is None:
                explicit_delegated = next(
                    (
                        text
                        for key in ("visible_text", "text", "prompt", "content", "message")
                        if (text := _extract_clean_text(dispatched.get(key)))
                    ),
                    None,
                )
        parent_tool_use_id = _first_non_blank(
            tuple(
                (src, key)
                for src in sources
                for key in (
                    "parent_tool_use_id",
                    "parentToolUseId",
                    "dispatch_call_id",
                )
            )
        )
        parent_agent_id = _first_non_blank(
            tuple(
                (src, key)
                for src in sources
                for key in ("parent_actor_id", "parent_agent_id", "parent_id")
            )
        )

        correlated_prompt = explicit_delegated
        parent_bans: tuple[Ban, ...] = ()
        inherited_constraints: tuple[str, ...] = ()
        parent_scope: ScopeRuntime | None = None
        run_id = scope.scope_key[1]
        parent_generation = next(
            (
                src["parent_generation"]
                for src in sources
                if "parent_generation" in src
            ),
            None,
        )

        def matches_parent(key: ParentKey) -> bool:
            return (
                key[:3] == (canonical, run_id, root_session_id)
                and (
                    info.parent_session_id is None or key[3] == info.parent_session_id
                )
                and (parent_agent_id is None or key[4] == parent_agent_id)
                and (parent_generation is None or key[5] == parent_generation)
                and key[5] >= root.run_generations.get((run_id, key[3], key[4]), 0)
            )

        def matches_dispatch(entry: _PendingSubagentPrompt) -> bool:
            return (
                matches_parent(entry.key[:6])
                and (
                    parent_tool_use_id is None or entry.key[6] == parent_tool_use_id
                )
                and entry.agent_id in (None, child_agent_id)
                and (not entry.consumed or entry.claimed_agent_id == child_agent_id)
            )

        ev_agent_type = _first_non_blank(
            tuple(
                (src, key)
                for src in sources
                for key in ("agent_type", "subagent_type")
            )
        )

        with self._registry_lock:
            self._prune_pending_subagent_prompts_locked()
            akey = (canonical, run_id, root_session_id, child_agent_id)
            matched_entry = self._confirmed_subagent_by_agent_id.get(akey)
            if matched_entry is not None and not matches_dispatch(matched_entry):
                matched_entry = None
            if matched_entry is None and parent_tool_use_id is not None:
                candidates = [
                    entry
                    for entry in self._pending_subagent_prompts.values()
                    if matches_dispatch(entry)
                ]
                if len(candidates) == 1:
                    matched_entry = candidates[0]
            unconsumed_for_session: list[_PendingSubagentPrompt] = []
            if (
                matched_entry is None
                and parent_tool_use_id is None
                and correlated_prompt is None
                and is_subagent_start
                and is_named_child
            ):
                effective_parent_session = info.parent_session_id or info.session_id
                unconsumed_for_session = [
                    entry
                    for entry in self._pending_subagent_prompts.values()
                    if matches_dispatch(entry)
                    and entry.key[3] == effective_parent_session
                    and entry.parent_scope_key != scope.scope_key
                ]
                if ev_agent_type is not None:
                    typed_candidates = [
                        entry
                        for entry in unconsumed_for_session
                        if entry.subagent_type is not None
                        and entry.subagent_type.casefold()
                        == ev_agent_type.casefold()
                    ]
                    if len(typed_candidates) == 1:
                        matched_entry = typed_candidates[0]
                if matched_entry is None and len(unconsumed_for_session) == 1:
                    matched_entry = unconsumed_for_session[0]

            if matched_entry is not None:
                matched_entry.consumed = True
                matched_entry.claimed_agent_id = child_agent_id
                matched_entry.agent_id = child_agent_id
                self._confirmed_subagent_by_agent_id[akey] = matched_entry
                self._confirmed_subagent_by_agent_id.move_to_end(akey)
                self._prune_pending_subagent_prompts_locked()
                correlated_prompt = correlated_prompt or matched_entry.delegated_prompt
                parent_bans = matched_entry.inherited_bans
                inherited_constraints = matched_entry.inherited_constraints
                if (
                    canonical in {"claude", "codex"}
                    and scope.parent_dispatch is None
                ):
                    scope.parent_dispatch = matched_entry
            elif (
                is_subagent_start
                and is_named_child
                and info.parent_session_id is None
                and parent_tool_use_id is None
                and correlated_prompt is None
            ):
                # Real Claude Code / Codex subagents share the parent's
                # session_id with no parent_session_id or parent_tool_use_id.
                # Even when multiple concurrent dispatches make the delegated
                # prompt ambiguous, still inherit standing bans/constraints
                # from the unique parent scope in this session.
                parent_scope_keys = {
                    entry.parent_scope_key for entry in unconsumed_for_session
                }
                if len(parent_scope_keys) == 1:
                    cand = self._scopes.get(next(iter(parent_scope_keys)))
                    if cand is not None and not cand.closed and cand is not scope:
                        parent_scope = cand
                if parent_scope is None:
                    same_session_mains = [
                        candidate
                        for key, candidate in self._scopes.items()
                        if key[:3] == (canonical, run_id, info.session_id)
                        and key[3].casefold() == DEFAULT_ACTOR_ID
                        and candidate is not scope
                        and not candidate.closed
                        and key[4] >= root.run_generations.get((run_id, key[2], key[3]), 0)
                    ]
                    if len(same_session_mains) == 1:
                        parent_scope = same_session_mains[0]
                if parent_scope is not None:
                    cache_key = (
                        canonical,
                        run_id,
                        parent_scope.root_key[1],
                        *parent_scope.scope_key[2:],
                    )
                    parent_bans, inherited_constraints = (
                        self._parent_constraints_cache.get(cache_key, ((), ()))
                    )
            elif dsh_parent_id is not None:
                parents = [
                    candidate
                    for key, candidate in self._scopes.items()
                    if key[:3] == (canonical, run_id, dsh_parent_id)
                    and not candidate.closed
                    and (parent_agent_id is None or key[3] == parent_agent_id)
                    and (parent_generation is None or key[4] == parent_generation)
                    and key[4] >= root.run_generations.get((run_id, key[2], key[3]), 0)
                ]
                main_parents = [
                    candidate for candidate in parents
                    if candidate.scope_key[3].casefold() == DEFAULT_ACTOR_ID
                ]
                candidates = main_parents or parents
                if len(candidates) == 1:
                    parent_scope = candidates[0]
                    cache_key = (
                        canonical, run_id, parent_scope.root_key[1],
                        *parent_scope.scope_key[2:],
                    )
                    parent_bans, inherited_constraints = (
                        self._parent_constraints_cache.get(cache_key, ((), ()))
                    )
            elif (
                canonical != "dsh"
                and correlated_prompt is not None
                and info.parent_session_id is not None
            ):
                snapshots = [
                    snapshot
                    for key, snapshot in self._parent_constraints_cache.items()
                    if matches_parent(key)
                ]
                if len(snapshots) == 1:
                    parent_bans, inherited_constraints = snapshots[0]

        # Use the published snapshot if the parent is busy. A blocking
        # acquisition here would nest two scope locks in request order.
        if parent_scope is not None and parent_scope.lock.acquire(blocking=False):
            try:
                if not parent_scope.closed:
                    parent_bans, inherited_constraints = self._snapshot_parent_constraints(
                        parent_scope
                    )
            finally:
                parent_scope.lock.release()

        child_governor = scope.session.governor
        inherit = getattr(child_governor, "inherit_parent_bans", None)
        if callable(inherit) and (parent_bans or inherited_constraints):
            inherit(parent_bans, parent_constraints=inherited_constraints)
        if is_subagent_start:
            self._refresh_claude_parent_constraints(scope)
        if correlated_prompt is None:
            return

        # Propagate into both outer event and nested payload cleanly.
        if is_subagent_start or canonical == "dsh":
            dispatched["delegated_prompt"] = correlated_prompt
            if isinstance(dispatched.get("payload"), dict):
                dispatched["payload"]["delegated_prompt"] = correlated_prompt
            if canonical == "dsh" and inherited_constraints:
                dispatched["inherited_constraints"] = list(
                    inherited_constraints
                )

        staged = getattr(child_governor, "_staged_levers", None)
        binder = getattr(staged, "bind_delegated_prompt", None)
        if callable(binder):
            try:
                binder(
                    correlated_prompt,
                    inherited_constraints=inherited_constraints,
                )
            except Exception:  # noqa: BLE001 - best effort
                pass

    @staticmethod
    def _invoke_prefetch_request_kind(
        governor: Any,
        *,
        latest_prompt: str,
        event_id: str | None,
    ) -> None:
        prefetch = getattr(governor, "prefetch_request_kind_async", None)
        if not callable(prefetch) or not latest_prompt.strip():
            return
        kwargs: dict[str, Any] = {"event_id": event_id}
        staged = getattr(governor, "_staged_levers", None)
        try:
            params = inspect.signature(prefetch).parameters
        except (TypeError, ValueError):
            params = {}
        effective_request = latest_prompt
        if "latest_message" in params:
            kwargs["latest_message"] = latest_prompt
            staged_req = (
                getattr(staged, "_request", None)
                if staged is not None
                else None
            )
            if isinstance(staged_req, str) and staged_req.strip():
                effective_request = staged_req.strip()
        if staged is not None:
            if "prior_goal" in params:
                kwargs["prior_goal"] = (
                    getattr(staged, "active_goal", None)
                    or getattr(staged, "_goal", "")
                    or ""
                )
            if "prior_items" in params:
                kwargs["prior_items"] = tuple(
                    getattr(staged, "_checklist_items", ()) or ()
                )
            if "prior_constraints" in params:
                kwargs["prior_constraints"] = tuple(
                    getattr(staged, "constraints", ()) or ()
                )
        prefetch(effective_request, **kwargs)

    def _process_scope_event(
        self,
        canonical: str,
        event: Mapping[str, Any],
        info: _EventInfo,
        root: RootSessionRecord,
        root_session_id: str,
        scope: ScopeRuntime,
    ) -> dict[str, Any]:
        scope.last_active_ts = time.monotonic()

        if root.emergency_stopped or scope.observe_adapter.condition == "off":
            return _neutral_envelope(canonical, event, seq=scope.seq)

        if _is_interrupt_event(
            info.kind, info.hook_event_name, event, info.payload
        ):
            self._drop_pending_deliveries(scope)
            if self._facts_enricher is not None:
                self._facts_enricher.reset_scope(scope)
            if canonical == "antigravity":
                try:
                    get_host_adapter("antigravity").clear_pending(info.session_id)
                except Exception:  # noqa: BLE001 - best effort
                    pass
            with self._registry_lock:
                self._clear_pending_subagent_prompts_for_scope_locked(
                    scope.scope_key
                )
            with self._stats_lock:
                self._totals["interrupts"] += 1
            self._log_scope_event(
                "interrupt",
                canonical,
                root,
                root_session_id,
                scope,
                decision="interrupt",
            )
            return _neutral_envelope(canonical, event, seq=scope.seq)

        if _is_permission_denied_event(
            info.kind, info.hook_event_name, event, info.payload
        ):
            self._drop_pending_deliveries(scope)
            with self._registry_lock:
                self._clear_pending_subagent_prompts_for_scope_locked(
                    scope.scope_key
                )
            with self._stats_lock:
                self._totals["user_permission_denials"] += 1
            self._log_scope_event(
                "permission_denied",
                canonical,
                root,
                root_session_id,
                scope,
                decision="user_permission_denied",
            )
            return _neutral_envelope(canonical, event, seq=scope.seq)

        is_prompt, prompt_text = _extract_human_user_prompt(
            canonical, event, info
        )

        prompt_sources = (event, info.payload)
        has_distinct_parent = (
            info.parent_session_id is not None
            and info.parent_session_id != info.session_id
        )
        trusted_dsh_delegation = (
            canonical == "dsh"
            and info.hook_event_name in {"user/message", "agent/pre-step"}
            and (has_distinct_parent or info.actor_id.casefold() != DEFAULT_ACTOR_ID)
            and any(has_dsh_delegation_marker(src) for src in prompt_sources)
            and not any(is_dsh_synthetic_message(src) for src in prompt_sources)
        )
        if (
            _is_user_prompt_event(info.hook_event_name)
            and not is_prompt
            and not trusted_dsh_delegation
        ):
            return neutral_wire_envelope(canonical, event, seq=scope.seq)

        # Reliable dedup check runs BEFORE mutating prompt_seq, turn_index,
        # root.turn_count, or staged request state.
        prompt_id_val = _first_non_blank(
            ((event, "prompt_id"), (info.payload, "prompt_id"))
        )
        turn_id_val = _first_non_blank(
            ((event, "turn_id"), (info.payload, "turn_id"))
        )
        reused_turn_id = bool(
            is_prompt
            and turn_id_val
            and prompt_id_val is None
            and turn_id_val in scope.seen_prompt_turn_ids
        )
        next_turn_unidentified_repeat = is_prompt and (
            (
                not info.explicit_prompt_identity
                and (not info.event_id or scope.turn_index >= 1)
            )
            or (
                reused_turn_id
                and not info.event_id
                and scope.turn_index >= 1
            )
        )
        dedup_key: str | None = (
            None
            if next_turn_unidentified_repeat
            else (info.event_id or None)
        )

        # Hash the entire wire request, including nested tool arguments,
        # cwd and paths, since hosts can reuse a tool ID for changed inputs.
        request_digest = ""
        if dedup_key or next_turn_unidentified_repeat:
            canonical_request = json.dumps(
                event, sort_keys=True, separators=(",", ":"), default=str
            )
            request_digest = hashlib.sha256(canonical_request.encode()).hexdigest()
        if dedup_key:
            cached = scope.dedup_cache.get(dedup_key)
            if (
                cached is not None
                and scope.dedup_digests.get(dedup_key) == request_digest
            ):
                scope.dedup_cache.move_to_end(dedup_key)
                return copy.deepcopy(cached)

        generated_event_id: str | None = None
        if is_prompt:
            scope.prompt_seq += 1
            scope.turn_index += 1
            root.turn_count += 1
            if canonical == "cursor":
                scope.cursor_transcript_prompt_count += 1
                scope.cursor_last_prompt_text = prompt_text.strip()
            scope.mega_dump_nudged_cmds.clear()
            scope.turn_mega_nudge_count = 0
            if (
                scope.repo_scanned_turn > 0
                and scope.turn_index > scope.repo_scanned_turn
            ):
                scope.repo_scanned_in_earlier_turn = True
            if turn_id_val:
                scope.seen_prompt_turn_ids.add(turn_id_val)
            if next_turn_unidentified_repeat:
                generated_event_id = (
                    f"{canonical}:{info.session_id}:"
                    f"turn-{scope.prompt_seq}"
                )
                dedup_key = generated_event_id
            staged = getattr(scope.session.governor, "_staged_levers", None)
            policy = getattr(scope.session.governor, "_policy", None)
            if (
                staged is not None
                and not bool(getattr(policy, "focused_feedback", False))
                and (
                    scope.turn_index > 1
                    or getattr(staged, "_total_calls", 0)
                    or getattr(staged, "_batch_order", ())
                )
            ):
                try:
                    staged.begin_request(prompt_text)
                except Exception:  # noqa: BLE001 - best effort
                    pass

        dispatched = self._align_dispatched_event(
            canonical,
            event,
            info,
            scope.scope_key,
            generated_event_id,
        )
        self._correlate_and_bind_child_scope(
            canonical,
            root,
            root_session_id,
            scope,
            dispatched,
            event,
            info,
            trusted_dsh_delegation=trusted_dsh_delegation,
        )
        if self._event_enricher is not None:
            if (
                isinstance(self._event_enricher, UserTrustedFactsEnricher)
                and info.normalized is not None
            ):
                enriched = self._event_enricher.enrich(
                    canonical, dispatched, scope, normalized=info.normalized
                )
            else:
                enrichment_event = (
                    {**dispatched, "_normalized_event": info.normalized}
                    if info.normalized is not None
                    else dispatched
                )
                enriched = self._event_enricher(canonical, enrichment_event, scope)
            if isinstance(enriched, Mapping):
                dispatched = dict(enriched)
            dispatched.pop("_normalized_event", None)
        if canonical in {"claude", "codex"} and info.hook_event_name == "PreToolUse":
            self._refresh_claude_parent_before_tool(scope, dispatched)
        elif (
            canonical == "cursor"
            and info.normalized is not None
            and info.normalized.event_type == "tool_pre"
            and isinstance(scope.adapter, NormalizedBridge)
        ):
            self._sync_cursor_transcript_prompts(root, scope, info)
        t0 = time.monotonic()
        scope.seq += 1
        raw_response = None

        def invoke_adapter() -> Any:
            nonlocal raw_response
            if (
                isinstance(scope.adapter, NormalizedBridge)
                and info.normalized is not None
            ):
                norm_event = dataclasses.replace(
                    info.normalized,
                    actor_id=scope.scope_key[3],
                    generation=scope.scope_key[4],
                )
                raw_facts = dispatched.get("facts")
                facts_arg = (
                    dict(raw_facts) if isinstance(raw_facts, Mapping) else None
                )
                decision = scope.adapter.handle_bound(
                    scope.session, norm_event, facts=facts_arg
                )
                host_adapter = get_host_adapter(canonical)
                if canonical == "antigravity":
                    hook_resp = host_adapter.render(
                        norm_event,
                        decision,
                        allow_queue=(
                            scope.observe_adapter.condition == "active"
                        ),
                    )
                else:
                    hook_resp = host_adapter.render(norm_event, decision)
                raw_response = _hook_envelope(hook_resp, seq=scope.seq)
                return raw_response
            raw_response = scope.adapter.handle_bound(scope.session, dispatched)
            return raw_response

        envelope, obs = scope.observe_adapter.process(
            canonical,
            dispatched,
            invoke_adapter,
            seq=scope.seq,
        )
        latency_ms = round((time.monotonic() - t0) * 1000.0, 3)
        envelope = dict(envelope)
        envelope["seq"] = int(scope.seq)
        if canonical in _NORMALIZED_HOSTS:
            envelope["response"] = envelope.get("body", {})

        if canonical in {"claude", "codex"}:
            if info.hook_event_name in {
                "PostCompact", "ContextCompacted", "CompactCompleted"
            }:
                with self._registry_lock:
                    for key, entry in list(self._pending_subagent_prompts.items()):
                        if entry.parent_scope_key == scope.scope_key:
                            self._remove_dispatch_locked(key)
            elif info.hook_event_name == "PreToolUse":
                self._record_parent_subagent_dispatch(
                    canonical,
                    root_session_id,
                    scope,
                    event,
                    info,
                    stage="pre",
                    denied=(obs.decision == "deny"),
                )
            elif info.hook_event_name == "PostToolUse":
                self._record_parent_subagent_dispatch(
                    canonical,
                    root_session_id,
                    scope,
                    event,
                    info,
                    stage="post",
                )
            elif info.hook_event_name == "PostToolUseFailure":
                self._record_parent_subagent_dispatch(
                    canonical,
                    root_session_id,
                    scope,
                    event,
                    info,
                    stage="post_failure",
                )

        if info.hook_event_name == "PostCompact":
            scope.cumulative_shell_output_chars = 0
            scope.tool_step_count = 0
            scope.context_budget_nudge_count = 0
            scope.context_budget_nudge_last_step = 0
            scope.large_output_last_seq = 0
            scope.mega_dump_nudged_cmds.clear()
            scope.turn_mega_nudge_count = 0
            scope.repo_scanned_in_earlier_turn = False
            scope.repo_scanned_turn = 0
            scope.post_compact_reanchor_pending = True

        if is_prompt:
            parent_constraints = self._snapshot_parent_constraints(scope)
            with self._registry_lock:
                cache_key = (
                    canonical, info.run_id, root_session_id, *scope.scope_key[2:]
                )
                self._cache_parent_constraints_locked(cache_key, parent_constraints)
                self._prune_pending_subagent_prompts_locked()
            try:
                staged = getattr(
                    scope.session.governor, "_staged_levers", None
                )
                latest_prompt = (
                    prompt_text.strip()
                    or getattr(staged, "latest_user_message", None)
                    or getattr(staged, "_request", None)
                    or ""
                )
                if latest_prompt and not (
                    scope.observe_adapter.condition != "active"
                    and scope.judge_runtime is not None
                    and scope.judge_runtime.is_slow_cli
                ):
                    self._invoke_prefetch_request_kind(
                        scope.session.governor,
                        latest_prompt=latest_prompt,
                        event_id=(
                            generated_event_id or info.event_id or None
                        ),
                    )
            except Exception:  # noqa: BLE001 - prefetch must fail open
                pass

        tool_name, output_cache_key, output_text = self._tool_event_details(
            dispatched, normalized=info.normalized
        )
        raw_dispatched_payload = dispatched.get("payload")
        dispatched_payload: Mapping[str, Any] = (
            raw_dispatched_payload
            if isinstance(raw_dispatched_payload, Mapping)
            else {}
        )
        dispatched_tool_call = (
            dispatched_payload.get("toolCall")
            if isinstance(dispatched_payload.get("toolCall"), Mapping)
            else {}
        )
        dispatched_call_id = _first_non_blank(
            (
                (dispatched, "tool_use_id"),
                (dispatched_payload, "tool_use_id"),
                (dispatched, "call_id"),
                (dispatched_payload, "call_id"),
                (dispatched_tool_call, "id"),
            )
        )
        if dispatched_call_id is None and info.normalized is not None:
            dispatched_call_id = (
                info.normalized.tool_call_id or info.normalized.event_id
            )
        dispatched_cwd = _first_non_blank(
            ((dispatched, "cwd"), (dispatched_payload, "cwd"))
        )
        if dispatched_cwd is None and info.normalized is not None:
            dispatched_cwd = info.normalized.cwd
        dispatched_tool_input: Mapping[str, Any] = {}
        for source in (dispatched, dispatched_payload):
            for key in ("tool_input", "arguments", "input"):
                candidate = source.get(key)
                if isinstance(candidate, Mapping):
                    dispatched_tool_input = candidate
                    break
            if dispatched_tool_input:
                break
        if not dispatched_tool_input and info.normalized is not None:
            dispatched_tool_input = (
                info.normalized.arguments or info.normalized.raw_arguments or {}
            )
        if not dispatched_tool_input and isinstance(
            dispatched_tool_call.get("args"), Mapping
        ):
            dispatched_tool_input = dispatched_tool_call["args"]

        if self._facts_enricher is not None and info.hook_event_name == "Stop":
            try:
                self._facts_enricher.refresh_context_files_on_stop(
                    scope, cwd=dispatched_cwd
                )
            except Exception:  # noqa: BLE001 - best effort
                pass

        if canonical == "antigravity" and info.hook_event_name == "Stop":
            try:
                get_host_adapter("antigravity").clear_pending(info.session_id)
            except Exception:  # noqa: BLE001 - best effort
                pass

        if info.hook_event_name in {
            "PostToolUse",
            "tools/result",
            "tools/post-execute",
        } or (
            info.normalized is not None and info.normalized.event_type == "tool_post"
        ):
            self._remember_output_chars(
                scope, output_cache_key, len(output_text)
            )
            scope.tool_step_count += 1
            if (
                tool_name
                and tool_name.strip().casefold() in _SHELL_TOOL_NAMES
            ):
                scope.cumulative_shell_output_chars += len(output_text)
                if (
                    scope.repo_scanned_turn == 0
                    and self._command_has_broad_repo_scan(
                        tool_name, dispatched_tool_input
                    )
                ):
                    scope.repo_scanned_turn = max(1, scope.turn_index)

        if scope.observe_adapter.condition == "active":
            raw_ids = envelope.get("delivery_ids")
            delivery_ids = (
                list(raw_ids) if isinstance(raw_ids, (list, tuple)) else []
            )
            envelope["delivery_ids"] = delivery_ids
            if delivery_ids:
                with self._registry_lock:
                    for did in delivery_ids:
                        if isinstance(did, str) and did:
                            self._delivery_owners[did] = scope.scope_key
                            scope.delivery_ids_owned.add(did)
                            scope.pending_delivery_ids.add(did)
        else:
            envelope["delivery_ids"] = []
            envelope.pop("written_delivery_ids", None)
            envelope.pop("delivery_texts", None)

        written_ids = list(envelope.get("delivery_ids") or [])
        lever_ids, primary_subtype, primary_reason_code = (
            self._delivery_metadata(
                scope, obs.proposed_delivery_ids, written_ids
            )
        )
        if scope.observe_adapter.condition == "observe" and obs.decision == "deny":
            # Preserve only the mandatory host refusal, without delivery IDs.
            body = (
                raw_response.get("body", raw_response)
                if isinstance(raw_response, Mapping)
                else raw_response.body
            )
            output = body.get("output", body)
            specific = output.get("hookSpecificOutput", output)
            reason = specific.get("permissionDecisionReason") or specific.get("reason")
            if (
                primary_reason_code == "cross_run_workspace_isolation"
                or specific.get("reason_code") == "cross_run_workspace_isolation"
                or "cross_run_workspace_isolation" in str(reason)
                or str(reason).startswith("Blocked: access outside your isolated workspace")
            ):
                envelope["body"] = copy.deepcopy(body)
        effective_decision = obs.decision
        written_count = len(written_ids)
        proposed_count = obs.proposed_count
        synthetic_est_saved_chars = 0

        if (
            self._facts_enricher is not None
            and info.hook_event_name == "PreToolUse"
        ):
            facts_guard = self._facts_enricher.consume_pre_guard(
                scope, dispatched_call_id
            )
        else:
            facts_guard = None

        is_pre_tool_event = (
            info.hook_event_name in {"PreToolUse", "preToolUse"}
            or (
                info.normalized is not None
                and info.normalized.event_type == "tool_pre"
            )
        )
        if (
            self._facts_enricher is not None
            and is_pre_tool_event
            and effective_decision in {"deny", "block"}
        ):
            self._facts_enricher.discard_in_flight(scope, dispatched_call_id)

        is_v30 = _is_v30_scope(scope, root)
        if (
            scope.observe_adapter.condition == "active"
            and canonical in {"claude", "codex", "antigravity"}
            and written_count == 0
            and obs.decision == "neutral"
        ):
            synthetic_id: str | None = None
            synthetic_message: str | None = None
            synthetic_is_deny = False
            synthetic_queue_antigravity = False
            if info.hook_event_name == "PreToolUse":
                guard_subtype = (
                    str(facts_guard.get("subtype") or "A.1")
                    if facts_guard is not None
                    else ""
                )
                allow_facts_guard = (
                    facts_guard is not None
                    and (
                        (
                            canonical == "antigravity"
                            and guard_subtype in {"A.1", "B.1", "C.1"}
                        )
                        or (not is_v30 and guard_subtype == "A.1")
                    )
                )
                if allow_facts_guard and facts_guard is not None:
                    guard_reason = str(
                        facts_guard.get("reason_code") or "facts_pre_guard"
                    )
                    synthetic_id = (
                        f"tg-{guard_subtype.lower().replace('.', '')}:"
                        f"{info.session_id}:{scope.seq}"
                    )
                    synthetic_message = str(facts_guard.get("message") or "")
                    synthetic_is_deny = True
                    synthetic_est_saved_chars = int(
                        facts_guard.get("est_saved_chars") or 1200
                    )
                    effective_decision = "deny"
                    lever_ids = [guard_subtype]
                    primary_subtype = guard_subtype
                    primary_reason_code = guard_reason
                elif canonical in {"codex", "antigravity"}:
                    repo_scanned_earlier = bool(
                        scope.repo_scanned_in_earlier_turn
                        or (
                            scope.repo_scanned_turn > 0
                            and scope.turn_index > scope.repo_scanned_turn
                        )
                    )
                    mega = self._detect_codex_mega_dump(
                        tool_name,
                        dispatched_tool_input,
                        dispatched_cwd,
                        turn_index=scope.turn_index,
                        repo_scanned_earlier=repo_scanned_earlier,
                    )
                    if (
                        mega is not None
                        and mega[0] not in scope.mega_dump_nudged_cmds
                        and scope.turn_mega_nudge_count
                        < _MAX_MEGA_NUDGES_PER_TURN
                    ):
                        norm_cmd, mega_reason, mega_msg, mega_chars = mega
                        scope.mega_dump_nudged_cmds.add(norm_cmd)
                        scope.turn_mega_nudge_count += 1
                        synthetic_id = (
                            f"tg-mega-guard:{info.session_id}:{scope.seq}"
                        )
                        synthetic_message = mega_msg
                        synthetic_is_deny = True
                        synthetic_est_saved_chars = mega_chars
                        effective_decision = "deny"
                        lever_ids = ["F.4"]
                        primary_subtype = "F.4"
                        primary_reason_code = mega_reason
                    elif (
                        scope.repo_scanned_turn == 0
                        and self._command_has_broad_repo_scan(
                            tool_name, dispatched_tool_input
                        )
                    ):
                        scope.repo_scanned_turn = max(1, scope.turn_index)
            elif (
                not is_v30
                and info.hook_event_name == "PostToolUse"
                and len(output_text) > 12_000
                and (
                    scope.large_output_last_seq == 0
                    or scope.seq - scope.large_output_last_seq >= 4
                )
            ):
                synthetic_id = (
                    f"tg-f4-narrow:{info.session_id}:{scope.seq}"
                )
                synthetic_message = (
                    "F.4: Narrow the next inspection to the specific relevant "
                    "range or match; do not repeat this large output."
                )
                scope.large_output_last_seq = scope.seq
                effective_decision = "remind"
                lever_ids = ["F.4"]
                primary_subtype = "F.4"
                primary_reason_code = "large_output_narrowing"
                synthetic_queue_antigravity = canonical == "antigravity"
            elif (
                info.hook_event_name == "PostToolUse"
                and (
                    scope.cumulative_shell_output_chars
                    > _CONTEXT_BUDGET_CHARS_THRESHOLD
                    or (
                        scope.tool_step_count >= _CONTEXT_BUDGET_STEP_THRESHOLD
                        and (
                            scope.cumulative_shell_output_chars
                            > _CONTEXT_BUDGET_STEP_CHARS_THRESHOLD
                            or canonical == "antigravity"
                        )
                    )
                )
                and (
                    scope.context_budget_nudge_count == 0
                    or (
                        scope.tool_step_count
                        - scope.context_budget_nudge_last_step
                    )
                    >= _CONTEXT_BUDGET_COOLDOWN_STEPS
                )
            ):
                synthetic_id = (
                    f"tg-ctx-budget:{info.session_id}:{scope.seq}"
                )
                synthetic_message = _CONTEXT_BUDGET_NUDGE_MESSAGE
                scope.context_budget_nudge_last_step = scope.tool_step_count
                scope.context_budget_nudge_count += 1
                effective_decision = "remind"
                lever_ids = ["context_budget_nudge"]
                primary_subtype = "F.4"
                primary_reason_code = "context_budget_nudge"
                synthetic_queue_antigravity = canonical == "antigravity"
            elif (
                (
                    info.hook_event_name == "UserPromptSubmit"
                    or (
                        canonical == "antigravity"
                        and info.hook_event_name == "PreInvocation"
                        and is_prompt
                    )
                )
                and prompt_text.strip()
            ):
                if scope.post_compact_reanchor_pending:
                    synthetic_id = (
                        f"tg-post-compact-reanchor:{info.session_id}:{scope.seq}"
                    )
                    synthetic_message = _TURN1_CONCISE_STEERING_MESSAGE
                    scope.post_compact_reanchor_pending = False
                    scope.turn1_steering_emitted = True
                    effective_decision = "remind"
                    lever_ids = ["post_compact_reanchor"]
                    primary_subtype = "E.1"
                    primary_reason_code = "post_compact_reanchor"
                elif (
                    scope.turn_index == 1
                    and not scope.turn1_steering_emitted
                ):
                    synthetic_id = (
                        f"tg-turn1-steer:{info.session_id}:{scope.seq}"
                    )
                    synthetic_message = _TURN1_CONCISE_STEERING_MESSAGE
                    scope.turn1_steering_emitted = True
                    effective_decision = "remind"
                    lever_ids = ["turn1_concise_steering"]
                    primary_subtype = "E.1"
                    primary_reason_code = "turn1_concise_steering"
                elif scope.turn_index >= 2:
                    synthetic_id = (
                        f"tg-turn-delta-steer:{info.session_id}:{scope.seq}"
                    )
                    delta_msg = _TURN_DELTA_STEERING_MESSAGE
                    if self._facts_enricher is not None:
                        try:
                            unmodified_files, changed_files = (
                                self._facts_enricher.summarize_context_files(
                                    scope, cwd=dispatched_cwd
                                )
                            )
                        except Exception:  # noqa: BLE001 - best effort
                            unmodified_files, changed_files = [], []
                        if unmodified_files:
                            delta_msg += (
                                " Unmodified: "
                                + ",".join(unmodified_files)
                                + "."
                            )
                        if changed_files:
                            delta_msg += (
                                " Changed: "
                                + ",".join(changed_files)
                                + "."
                            )
                    synthetic_message = delta_msg
                    effective_decision = "remind"
                    lever_ids = ["turn_delta_steering"]
                    primary_subtype = "E.1"
                    primary_reason_code = "turn_delta_steering"
            if synthetic_id is not None and synthetic_message:
                if synthetic_is_deny:
                    self._inject_synthetic_deny(
                        canonical,
                        envelope,
                        message=synthetic_message,
                        delivery_id=synthetic_id,
                    )
                    if self._facts_enricher is not None:
                        self._facts_enricher.discard_in_flight(
                            scope, dispatched_call_id
                        )
                elif synthetic_queue_antigravity:
                    get_host_adapter("antigravity").queue_injection(
                        info.session_id,
                        synthetic_message,
                        (synthetic_id,),
                    )
                else:
                    self._inject_synthetic_context(
                        canonical,
                        envelope,
                        hook_event_name=info.hook_event_name,
                        message=synthetic_message,
                        delivery_id=synthetic_id,
                    )
                with self._registry_lock:
                    scope.synthetic_delivery_ids.add(synthetic_id)
                    scope.delivery_ids_owned.add(synthetic_id)
                    scope.pending_delivery_ids.add(synthetic_id)
                    self._delivery_owners[synthetic_id] = scope.scope_key
                if not synthetic_queue_antigravity:
                    written_ids = [synthetic_id]
                    written_count = 1
                proposed_count += 1

        if dedup_key:
            scope.dedup_cache[dedup_key] = copy.deepcopy(envelope)
            scope.dedup_digests[dedup_key] = request_digest
            scope.dedup_cache.move_to_end(dedup_key)
            while len(scope.dedup_cache) > self._dedup_max:
                evicted, _ = scope.dedup_cache.popitem(last=False)
                scope.dedup_digests.pop(evicted, None)

        event_name = info.hook_event_name.casefold()
        if event_name in {"stop", "sessionend"}:
            with self._registry_lock:
                sibling_scopes = tuple(
                    other for other in self._scopes.values()
                    if other.root_key == scope.root_key and other is not scope
                )
            self._wait_for_inflight_request_kind(scope, *sibling_scopes)
        elif event_name == "subagentstop":
            self._wait_for_inflight_request_kind(scope)
        aux_in, aux_out, aux_cost, aux_model = self._flush_aux_usage(
            root, root_session_id
        )
        est_saved_in = 0
        est_saved_out = 0
        if (
            scope.observe_adapter.condition == "active"
            and effective_decision in {"deny", "block", "remind", "shape"}
            and primary_reason_code not in _ZERO_SAVINGS_REASON_CODES
        ):
            orig_chars = (
                synthetic_est_saved_chars
                or len(output_text)
                or int(scope.recent_output_chars.get(output_cache_key, 0))
            )
            if effective_decision == "deny":
                if orig_chars <= 0 and tool_name and tool_name.casefold() in {
                    "read",
                    "read_file",
                    "file_read",
                    "view_file",
                }:
                    try:
                        if os.path.isfile(output_cache_key):
                            orig_chars = min(
                                os.path.getsize(output_cache_key), 64_000
                            )
                    except OSError:
                        pass
                if orig_chars <= 0:
                    orig_chars = 1200
                est_saved_in = max(1, orig_chars // 4) + 250
                est_saved_out = 60
            elif effective_decision == "shape":
                body = envelope.get("body")
                replacement = (
                    body.get("replacement_content")
                    if isinstance(body, Mapping)
                    else None
                )
                replacement_chars = (
                    len(replacement) if isinstance(replacement, str) else 0
                )
                est_saved_in = max(0, orig_chars - replacement_chars) // 4
            elif "F.4" in lever_ids:
                est_saved_in = max(400, min(orig_chars // 8, 2000))
                est_saved_out = 80
            else:
                est_saved_in = 400
                est_saved_out = 100

        with self._stats_lock:
            self._totals["deliveries_proposed"] += proposed_count
            self._totals["deliveries_written"] += written_count
            self._totals["suppressed_stop_blocks"] += int(
                obs.suppressed_stop_block
            )
        est_saved_total = est_saved_in + est_saved_out
        net_saved_total = est_saved_total - (aux_in + aux_out)
        try:
            self._telemetry.log_event(
                {
                    "event_type": "hook_event",
                    "host": canonical,
                    "root_session_id": root_session_id,
                    "session_id": info.session_id,
                    "scope": str(scope.scope_key),
                    "actor_id": info.actor_id,
                    "generation": scope.scope_key[4],
                    "participant_id": root.participant_id,
                    "period": root.period,
                    "sequence": root.sequence,
                    "task_id": root.task_id,
                    "condition": root.condition,
                    "semantic_mode": root.semantic_mode,
                    "effective_preset": root.effective_preset,
                    "resolved_base_preset": root.resolved_base_preset,
                    "policy_digest": root.policy_digest,
                    "harness_version": root.harness_version,
                    "hook_event_name": info.hook_event_name,
                    "decision": effective_decision,
                    "subtype": primary_subtype,
                    "lever_ids": list(lever_ids),
                    "model": aux_model,
                    "aux_input_tokens": aux_in,
                    "aux_output_tokens": aux_out,
                    "aux_cost_usd": (
                        round(aux_cost, 8) if aux_cost is not None else None
                    ),
                    "est_saved_tokens": est_saved_total,
                    "net_saved_tokens": net_saved_total,
                    "proposed_count": proposed_count,
                    "written_count": written_count,
                    "suppressed_stop_block": obs.suppressed_stop_block,
                    "latency_ms": latency_ms,
                    "truncated": root.truncated,
                    "turn_index": scope.turn_index,
                }
            )
        except Exception:  # noqa: BLE001 - telemetry is best effort
            pass
        if info.model:
            root.host_model = info.model
            root.observed_main_model = info.model
        elif root.host_model is None and isinstance(root.baseline_usage, Mapping):
            baseline_model = _non_blank_str(root.baseline_usage.get("model"))
            if baseline_model:
                root.host_model = baseline_model

        aux_total = aux_in + aux_out
        zero_savings_steering = (
            primary_reason_code in _ZERO_SAVINGS_REASON_CODES
            and est_saved_total == 0
        )
        active_intervention = (
            scope.observe_adapter.condition == "active"
            and root.condition != "observe"
            and written_count > 0
            and not zero_savings_steering
        )
        aux_flush = aux_total > 0 or (aux_cost is not None and aux_cost > 0)
        host_model = (
            (
                _non_blank_str(root.baseline_usage.get("model"))
                if isinstance(root.baseline_usage, Mapping)
                else None
            )
            or root.host_model
            or root.observed_main_model
        )
        if active_intervention and not host_model:
            now_mono = time.monotonic()
            if now_mono - root.host_model_probe_ts >= 10.0:
                root.host_model_probe_ts = now_mono
                try:
                    snap = extract_session_usage(
                        canonical,
                        root_session_id,
                        log_path=root.native_log_path,
                    )
                    if snap.model:
                        root.host_model = snap.model
                        host_model = snap.model
                    if snap.source_path and not root.native_log_path:
                        root.native_log_path = snap.source_path
                except Exception:  # noqa: BLE001 - best effort model probe
                    pass

        if active_intervention and record_savings_event is not None:
            root.summary_recorded = False
            try:
                record_savings_event(
                    self._cfg.state_dir,
                    host=canonical,
                    session_id=info.session_id,
                    root_session_id=root_session_id,
                    tool_name=tool_name,
                    decision=effective_decision,
                    lever_ids=tuple(lever_ids) if lever_ids else (),
                    subtype=primary_subtype,
                    est_saved_input_tokens=est_saved_in,
                    est_saved_output_tokens=est_saved_out,
                    aux_input_tokens=aux_in,
                    aux_output_tokens=aux_out,
                    aux_cost_usd=(
                        round(aux_cost, 8) if aux_cost is not None else None
                    ),
                    aux_cost_known=(aux_cost is not None),
                    main_model=host_model,
                    aux_model=aux_model,
                    reason_code=primary_reason_code or None,
                )
            except Exception:  # noqa: BLE001 - savings is best effort
                pass
        if write_status_snapshot is not None and (active_intervention or aux_flush):
            try:
                write_status_snapshot(
                    self._cfg.state_dir,
                    mode=self._mode,
                    semantic_mode=root.semantic_mode,
                )
            except Exception:  # noqa: BLE001 - snapshot is best effort
                pass
        return envelope

    @staticmethod
    def _wait_for_inflight_request_kind(
        *scopes: ScopeRuntime, timeout_s: float = _STOP_AUX_WAIT_SECONDS
    ) -> None:
        """Give all pending publications one shared wait budget before flushing usage."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        events = []
        for scope in scopes:
            governor = scope.session.governor
            with governor._request_kind_cache_lock:
                events.extend(governor._request_kind_inflight.values())
        for done in events:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            wait_fn = getattr(done, "wait", None)
            if callable(wait_fn):
                try:
                    wait_fn(timeout=remaining)
                except Exception:  # noqa: BLE001 - best effort
                    continue

    def _drop_pending_deliveries(self, scope: ScopeRuntime) -> None:
        staged = getattr(scope.session.governor, "_staged_levers", None)
        if staged is not None:
            for did in list(scope.pending_delivery_ids):
                try:
                    staged.drop(did)
                except Exception:  # noqa: BLE001 - best effort
                    pass
        scope.pending_delivery_ids.clear()

    def _log_scope_event(
        self,
        event_type: str,
        canonical: str,
        root: RootSessionRecord,
        root_session_id: str,
        scope: ScopeRuntime,
        *,
        decision: str,
    ) -> None:
        try:
            self._telemetry.log_event(
                {
                    "event_type": event_type,
                    "host": canonical,
                    "root_session_id": root_session_id,
                    "session_id": scope.scope_key[2],
                    "scope": str(scope.scope_key),
                    "actor_id": scope.scope_key[3],
                    "generation": scope.scope_key[4],
                    "participant_id": root.participant_id,
                    "period": root.period,
                    "sequence": root.sequence,
                    "task_id": root.task_id,
                    "condition": root.condition,
                    "semantic_mode": root.semantic_mode,
                    "effective_preset": root.effective_preset,
                    "resolved_base_preset": root.resolved_base_preset,
                    "policy_digest": root.policy_digest,
                    "harness_version": root.harness_version,
                    "decision": decision,
                    "truncated": root.truncated,
                    "turn_index": scope.turn_index,
                }
            )
        except Exception:  # noqa: BLE001 - telemetry is best effort
            pass

    @staticmethod
    def _align_dispatched_event(
        canonical: str,
        event: Mapping[str, Any],
        info: _EventInfo,
        scope_key: ScopeKey,
        generated_event_id: str | None,
    ) -> dict[str, Any]:
        dispatched = copy.deepcopy(dict(event))
        if generated_event_id is not None:
            dispatched["event_id"] = generated_event_id

        raw_payload = dispatched.get("payload")
        payload_dict: dict[str, Any]
        if isinstance(raw_payload, Mapping):
            payload_dict = copy.deepcopy(dict(raw_payload))
        else:
            payload_dict = {
                key: copy.deepcopy(value)
                for key, value in dispatched.items()
                if key != "payload"
            }

        if canonical == "claude":
            payload_dict["session_id"] = info.session_id
            if info.hook_event_name and not _non_blank_str(
                payload_dict.get("hook_event_name")
            ):
                payload_dict["hook_event_name"] = info.hook_event_name
            had_agent_id = (
                _non_blank_str(event.get("agent_id")) is not None
                or _non_blank_str(info.payload.get("agent_id")) is not None
            )
            if info.actor_id != DEFAULT_ACTOR_ID and had_agent_id:
                payload_dict["agent_id"] = info.actor_id
            dispatched["payload"] = payload_dict
            if not _non_blank_str(dispatched.get("session_id")):
                dispatched["session_id"] = info.session_id
            if info.hook_event_name and not _non_blank_str(
                dispatched.get("hook_event_name")
            ):
                dispatched["hook_event_name"] = info.hook_event_name
            return dispatched

        if canonical == "codex":
            payload_dict["session_id"] = info.session_id
            if generated_event_id is not None:
                payload_dict["event_id"] = generated_event_id
            if info.hook_event_name and not _non_blank_str(
                payload_dict.get("hook_event_name")
            ):
                payload_dict["hook_event_name"] = info.hook_event_name
            dispatched["payload"] = payload_dict
            if not _non_blank_str(dispatched.get("session_id")):
                dispatched["session_id"] = info.session_id
            if info.hook_event_name and not _non_blank_str(
                dispatched.get("hook_event_name")
            ):
                dispatched["hook_event_name"] = info.hook_event_name
            return dispatched

        # DSH: the native payload is flat.  Merge a wrapped payload when one
        # is present and align every binding coordinate to the 5-tuple.
        if isinstance(raw_payload, Mapping):
            merged = copy.deepcopy(dict(raw_payload))
            for key, value in dispatched.items():
                if key == "payload" or value is None:
                    continue
                if key not in merged:
                    merged[key] = copy.deepcopy(value)
        else:
            merged = payload_dict
        merged.pop("payload", None)
        merged["session_id"] = scope_key[2]
        merged["run_id"] = scope_key[1]
        merged["generation"] = int(scope_key[4])
        has_event_name = any(
            _non_blank_str(merged.get(name))
            for name in ("event", "event_name", "type")
        )
        if not has_event_name and info.hook_event_name:
            merged["event"] = info.hook_event_name
        has_agent = any(
            _non_blank_str(merged.get(name))
            for name in ("agent_id", "agent", "actor")
        )
        if info.actor_id != DEFAULT_ACTOR_ID or has_agent:
            merged["agent_id"] = scope_key[3]
        return merged

    def _ack_payload(
        self,
        event: Mapping[str, Any],
        info: _EventInfo,
        scope_key: ScopeKey,
        delivery_id: str | None,
    ) -> dict[str, Any]:
        base = copy.deepcopy(dict(event))
        for key, value in info.payload.items():
            base.setdefault(key, copy.deepcopy(value))
        base["kind"] = "ack"
        if delivery_id is not None:
            base["delivery_id"] = delivery_id
            base["delivery_ids"] = [delivery_id]
        if not _non_blank_str(base.get("session_id")) and scope_key[2]:
            base["session_id"] = scope_key[2]
        return base

    @staticmethod
    def _collect_ack_delivery_ids(
        event: Mapping[str, Any], payload: Mapping[str, Any]
    ) -> list[str]:
        for source in (event, payload):
            raw_ids = source.get("delivery_ids")
            if isinstance(raw_ids, (list, tuple)) and all(
                isinstance(item, str) and item for item in raw_ids
            ):
                deduped: list[str] = []
                for item in raw_ids:
                    if item not in deduped:
                        deduped.append(item)
                return deduped
        for source in (event, payload):
            single = _non_blank_str(source.get("delivery_id"))
            if single is not None:
                return [single]
        return []

    def _handle_ack_request(
        self,
        canonical: str,
        event: Mapping[str, Any],
        info: _EventInfo,
    ) -> dict[str, Any]:
        delivery_ids = self._collect_ack_delivery_ids(event, info.payload)
        with self._registry_lock:
            scope: ScopeRuntime | None = None
            for did in delivery_ids:
                owner_key = self._delivery_owners.get(did)
                if owner_key is None or owner_key[0] != canonical:
                    continue
                if canonical in _NORMALIZED_HOSTS and owner_key[2] != info.session_id:
                    continue
                candidate = self._scopes.get(owner_key)
                if candidate is not None and not candidate.closed:
                    scope = candidate
                    break
            if scope is None:
                candidates: list[ScopeRuntime] = []
                for key, candidate in self._scopes.items():
                    if candidate.closed or key[0] != canonical:
                        continue
                    if key[2] != info.session_id or key[3] != info.actor_id:
                        continue
                    if info.run_id_explicit and key[1] != info.run_id:
                        continue
                    if (
                        info.explicit_generation is not None
                        and key[4] != info.explicit_generation
                    ):
                        continue
                    candidates.append(candidate)
                if candidates:
                    scope = max(
                        candidates, key=lambda item: item.scope_key[4]
                    )
            if scope is None:
                return neutral_wire_envelope(canonical, event, seq=0)
            scope_key = scope.scope_key

        with scope.lock:
            root = self._roots.get(scope.root_key)
            if (
                scope.closed
                or root is None
                or root.emergency_stopped
                or root.condition == "off"
                or scope.observe_adapter.condition == "off"
            ):
                return neutral_wire_envelope(
                    canonical, event, seq=scope.seq
                )
            if delivery_ids and all(
                did in scope.synthetic_delivery_ids for did in delivery_ids
            ):
                acked_count = sum(
                    did in scope.pending_delivery_ids for did in delivery_ids
                )
                scope.pending_delivery_ids.difference_update(delivery_ids)
                with self._stats_lock:
                    self._totals["acks"] += acked_count
                try:
                    self._telemetry.log_event(
                        {
                            "event_type": "ack",
                            "host": canonical,
                            "root_session_id": scope.root_key[1],
                            "session_id": scope_key[2],
                            "scope": str(scope_key),
                            "actor_id": scope_key[3],
                            "generation": scope_key[4],
                            "condition": root.condition,
                            "decision": "ack",
                            "acked_count": acked_count,
                            "turn_index": scope.turn_index,
                        }
                    )
                except Exception:  # noqa: BLE001 - telemetry is best effort
                    pass
                return {
                    "seq": int(scope.seq),
                    "body": {"acked": True},
                    "delivery_ids": [],
                }
            if (
                root.condition == "observe"
                or scope.observe_adapter.condition == "observe"
            ):
                ack_view = dict(event)
                ack_view["kind"] = "ack"
                envelope, record = scope.observe_adapter.process(
                    canonical, ack_view, None, seq=scope.seq
                )
                try:
                    self._telemetry.log_event(
                        {
                            "event_type": "ack",
                            "host": canonical,
                            "root_session_id": scope.root_key[1],
                            "session_id": scope_key[2],
                            "scope": str(scope_key),
                            "actor_id": scope_key[3],
                            "generation": scope_key[4],
                            "condition": root.condition,
                            "decision": record.decision,
                            "acked_count": 0,
                            "turn_index": scope.turn_index,
                        }
                    )
                except Exception:  # noqa: BLE001 - telemetry is best effort
                    pass
                return envelope

            t0 = time.monotonic()
            call_ids: list[str | None] = (
                list(delivery_ids) if delivery_ids else [None]
            )
            receipts: list[Any] = []
            acked_count = 0
            for did in call_ids:
                was_pending = did in scope.pending_delivery_ids
                if isinstance(scope.adapter, NormalizedBridge):
                    if did is not None and was_pending:
                        try:
                            accepted = scope.session.ack(
                                did,
                                stage="written",
                                evidence_id=f"hook_written:{canonical}:{info.event_id}:{did}",
                            )
                        except Exception:  # noqa: BLE001 - best effort
                            continue
                        if accepted:
                            scope.pending_delivery_ids.discard(did)
                            acked_count += 1
                    continue
                payload = self._ack_payload(
                    event, info, scope_key, did
                )
                receipt = scope.adapter.handle_bound(
                    scope.session, payload
                )
                receipts.append(receipt)
                if did is not None:
                    scope.pending_delivery_ids.discard(did)
                    acked_count += int(was_pending)
            latency_ms = round((time.monotonic() - t0) * 1000.0, 3)
            body: dict[str, Any] = {}
            if receipts:
                last_body = getattr(receipts[-1], "body", None)
                if isinstance(last_body, Mapping):
                    body = copy.deepcopy(dict(last_body))
            if acked_count:
                with self._stats_lock:
                    self._totals["acks"] += acked_count
            try:
                self._telemetry.log_event(
                    {
                        "event_type": "ack",
                        "host": canonical,
                        "root_session_id": scope.root_key[1],
                        "session_id": scope_key[2],
                        "scope": str(scope_key),
                        "actor_id": scope_key[3],
                        "generation": scope_key[4],
                        "condition": root.condition,
                        "decision": "ack",
                        "acked_count": acked_count,
                        "latency_ms": latency_ms,
                        "turn_index": scope.turn_index,
                    }
                )
            except Exception:  # noqa: BLE001 - telemetry is best effort
                pass
            return {
                "seq": int(scope.seq),
                "body": body,
                "delivery_ids": [],
            }

    def _handle_clear_request(
        self,
        canonical: str,
        event: Mapping[str, Any],
        info: _EventInfo,
    ) -> dict[str, Any]:
        with self._registry_lock:
            root_session_id = self._resolve_root_session_id(
                canonical,
                info.session_id,
                info.parent_session_id,
                info.explicit_root_session_id,
            )
            root = self._roots.get((canonical, root_session_id))
            if root is None:
                return _neutral_envelope(canonical, event, seq=0)
            matched = [
                scope
                for scope in self._scopes.values()
                if scope.root_key == (canonical, root_session_id)
                and scope.scope_key[1] == info.run_id
                and scope.scope_key[2] == info.session_id
                and scope.scope_key[3] == info.actor_id
            ]
            if not matched:
                matched = [
                    scope
                    for scope in self._scopes.values()
                    if scope.root_key == (canonical, root_session_id)
                    and scope.scope_key[1] == info.run_id
                    and scope.scope_key[2] == info.session_id
                ]
            bump_actor = info.actor_id
            if matched and all(
                scope.scope_key[3] != bump_actor for scope in matched
            ):
                bump_actor = matched[0].scope_key[3]
            current_gen = root.run_generations.get(
                (info.run_id, info.session_id, bump_actor), 0
            )
            if matched:
                current_gen = max(
                    current_gen, max(scope.scope_key[4] for scope in matched)
                )
            if info.explicit_generation is not None:
                current_gen = max(current_gen, info.explicit_generation)

        for scope in matched:
            with scope.lock:
                if isinstance(scope.adapter, ClaudeOnlineHookBridge):
                    scope.adapter.clear_dispatches(scope.session)
                if self._facts_enricher is not None:
                    self._facts_enricher.reset_scope(scope)
                staged = getattr(
                    scope.session.governor, "_staged_levers", None
                )
                if staged is not None:
                    try:
                        staged.reset_request_state("")
                    except Exception:  # noqa: BLE001 - best effort
                        pass
                try:
                    scope.session.finish(summarize_usage=False)
                except Exception:  # noqa: BLE001 - best effort
                    pass
                self._close_judge(scope)
                self._flush_aux_usage(root, root_session_id)
                if canonical == "antigravity":
                    try:
                        get_host_adapter("antigravity").clear_conversation(
                            info.session_id, clear_turns=True
                        )
                    except Exception:  # noqa: BLE001 - best effort
                        pass
                scope.closed = True
                scope.pending_delivery_ids.clear()
                with self._registry_lock:
                    for did in list(scope.delivery_ids_owned):
                        if (
                            self._delivery_owners.get(did)
                            == scope.scope_key
                        ):
                            self._delivery_owners.pop(did, None)
                    scope.delivery_ids_owned.clear()
                    self._clear_pending_subagent_prompts_for_scope_locked(
                        scope.scope_key
                    )
                    if self._scopes.get(scope.scope_key) is scope:
                        self._scopes.pop(scope.scope_key, None)

        new_generation = current_gen + 1
        with self._registry_lock:
            root.run_generations[
                (info.run_id, info.session_id, bump_actor)
            ] = new_generation
            for key in [
                k
                for k in self._pending_subagent_prompts
                if k[0] == canonical
                and k[1] == info.run_id
                and k[2] == root_session_id
                and k[3] == info.session_id
                and k[4] == bump_actor
                and k[5] < new_generation
            ]:
                self._remove_dispatch_locked(key)
            for akey in [
                k
                for k, entry in self._confirmed_subagent_by_agent_id.items()
                if k[0] == canonical
                and k[1] == info.run_id
                and k[2] == root_session_id
                and entry.key[3] == info.session_id
                and entry.key[4] == bump_actor
                and entry.key[5] < new_generation
            ]:
                self._confirmed_subagent_by_agent_id.pop(akey, None)
        with self._stats_lock:
            self._totals["clears"] += 1
        try:
            self._telemetry.log_event(
                {
                    "event_type": "clear",
                    "host": canonical,
                    "root_session_id": root_session_id,
                    "session_id": info.session_id,
                    "actor_id": bump_actor,
                    "generation": new_generation,
                    "condition": root.condition,
                    "hook_event_name": info.hook_event_name,
                }
            )
        except Exception:  # noqa: BLE001 - telemetry is best effort
            pass
        return _neutral_envelope(canonical, event, seq=0)


__all__ = [
    "DEFAULT_ACTOR_ID",
    "DEFAULT_DEDUP_MAX",
    "DEFAULT_HARNESS_VERSIONS",
    "DEFAULT_RUN_ID",
    "RootSessionRecord",
    "SUPPORTED_HOSTS",
    "ScopeKey",
    "ScopeRuntime",
    "SessionManager",
]
