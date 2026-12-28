"""Unified online governance coordinator: detection, policy, balance, audit.

The online layer has three cooperating parts and they must not leak into one
another's contracts:

* :class:`OnlineDetectionSession` owns graph state and emits hits;
* :class:`OnlinePolicyConfig` maps a hit and the host's capabilities to an
  intervention action;
* :class:`LightweightBalanceLoop` decides whether a pre-execution block stands
  or yields after delivered persistence attempts.

This module is the single entry point a host calls.  A prediction, the real
execution, and a delivery receipt are three independent facts (C6), so the
audit trail keeps them apart:

* ``decided_at``       -- the governor proposed a decision (always set);
* ``written_at``       -- the complete output was flushed to the host or the
  plugin finished an in-place write;
* ``host_applied_at``  -- the same proposal was actually adopted by the host (a
  denial also needs proof that the call did not execute);
* ``model_visible_at`` -- the model itself could see the reason;
* ``confirmed_at``     -- legacy host confirmation, kept for old callers.

A written deny alone never advances the balance persistence counter (P0-6).
Only the three receipts converged do, and only through
``confirm_deny_delivered`` exactly once.  ``mark_written`` / ``mark_confirmed``
remain legacy entry points that record an unverified timestamp but never send a
real ACK or advance a counter.  ``is_false_positive`` is never set here -- that
label belongs to a separate ground-truth pass.

In-flight cancellation follows the same conservatism (P1-4/P2-2): a missing
live handle, a missing host capability, or an unproven process topology
degrades the intervention to a reminder instead of cancelling blindly.
"""

from __future__ import annotations

import hashlib
import json
import ntpath
import os
import posixpath
import re
import shlex
import stat
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePath, PureWindowsPath
from typing import Any, Literal
from urllib.parse import unquote, urlsplit

from src.engine.balance.followup import (
    Platform,
    ToolActionIdentity,
    generic_tool_identity,
    same_tool_action,
    tool_path_key,
)
from src.engine.balance.lightweight_loop import (
    BalanceDecision,
    BalanceDecisionKind,
    LightweightBalanceLoop,
    TopologyFactProvider,
)
from src.engine.balance.live_repeat_command import classify_command_side_effect
from src.engine.balance.online_proof import (
    PreProof,
    ProofIndex,
    Scope,
    canonical_request_digest,
)
from src.engine.balance.safety import CandidateContract
from src.engine.detection.redundancy.check_evidence import (
    pipeline,
    split_statements,
    strip_comments,
)
from src.engine.detection.redundancy.ineff_semantic_verifier import (
    PROMPT_VERSION_F6,
)
from src.engine.detection.redundancy.online_engine import (
    DetectionHit,
    FinalizeResult,
    IncrementalUnitDelta,
    OnlineDetectionSession,
    PreToolStepResult,
)
from src.engine.detection.redundancy.online_policy import (
    _INTERNAL_CODE_RE,
    _MAX_POST_PROMPT_CHARS,
    GOVERNANCE_TEMPLATE_VERSION,
    AblationArm,
    BehaviorMajorClass,
    InterventionAction,
    NormalizedSubtype,
    OnlineDeliveryPayload,
    OnlinePolicyConfig,
    RetryReleaseRule,
    _sanitize_concrete_hint,
    governance_template_set_digest,
    normalize_hit_to_subtype,
    render_digest,
    render_safe,
    trusted_reference,
)
from src.engine.detection.redundancy.progress_evidence import (
    SessionProgressTracker,
    StagedTriggerCandidate,
    _is_v22_verification_command,
)
from src.engine.detection.redundancy.session_ledger import (
    SessionBehaviorLedger,
    is_shell_tool,
)
from src.engine.detection.redundancy.staged_finish import (
    _LOOKUP,
    _RUN,
    _TEST,
    delivered,
    parse_items,
)
from src.engine.detection.redundancy.staged_levers import (
    CallFacts,
    LeverReminder,
    StagedLeverEngine,
    _is_short_continuation_reply,
    constraint_summaries,
    goal_phrase,
    parse_request_kind,
    parse_subagent_dispatch_drift,
    request_kind_prompt,
    subagent_dispatch_drift_prompt,
)
from src.engine.detection.redundancy.user_bans import (
    Ban,
    _skip_release,
    compute_ban_constraint_id,
    exec_release_kinds,
    filter_lifted_bans,
    guarded_semantic_lifts,
    read_bans,
    remaining_ban,
    write_releases,
)
from src.engine.detection.redundancy.verified_finish import parse_checked_items
from src.engine.detection.redundancy.write_targets import (
    in_temp_folder,
    temp_folder_path,
)
from src.engine.detection.redundancy.write_targets import (
    write_targets as shell_write_targets,
)
from src.engine.modeling.metrics.rq4_accounting import (
    BehaviorEventRecord,
    PricingTable,
    TrajectoryLedger,
    TrajectorySummary,
)
from src.engine.modeling.observation.formats import _patch_targets
from src.engine.modeling.observation.records import PendingCall, ReplayEvent
from src.engine.modeling.tool_action_identity import canonical_command_text
from src.engine.semantics.shell_effects import command_write_facts
from src.engine.semantics.shell_scope import e_command_class

__all__ = [
    "ExplicitConstraintProof",
    "GovernanceAuditRecord",
    "GovernanceDecision",
    "IntentSnapshot",
    "OnlineGovernor",
    "UserConstraintProof",
    "WriteEvidence",
    "is_proven_readonly_shell",
    "validate_user_constraint_proof",
]

_DELIVERY_ACTIONS = frozenset(
    {
        InterventionAction.REMIND_POST,
        InterventionAction.GUIDE_POST,
    }
)
# Parallel same-batch intent reminders (E.1/E.3) collapse to one delivery per
# batch even when they name different targets.  E.2 explicit prohibitions are
# deliberately excluded: they are enforced, not de-duplicated.
_SAME_BATCH_DEDUP_SUBTYPES = frozenset({"E.1", "E.3"})
_BLOCK_KINDS = frozenset(
    {
        BalanceDecisionKind.BLOCK_FIRST,
        BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION,
    }
)
_ResolutionStage = Literal["pre", "post", "reply", "turn_end"]
# Result evidence is a plain mapping; unknown keys are ignored by the index.
Facts = Mapping[str, object]
# A result whose status is not one of these is not a success.
_SUCCESS_STATUSES = frozenset(
    {"success", "completed", "ok", "succeeded", "done"}
)
# The kinds of result that deterministically prove a completed failure.
_FAILURE_STATUSES = frozenset(
    {"error", "failed", "failure", "cancelled", "canceled"}
)

ReceiptStage = Literal["written", "host_applied", "model_visible"]
_RECEIPT_STAGES: tuple[ReceiptStage, ...] = (
    "written",
    "host_applied",
    "model_visible",
)
# Only an explicitly confirmed refusal may create a DeniedAttemptRecord.  A
# timeout or an unrelated terminal notice is not proof that the call was
# refused, so it stays "unknown" and its evidence is discarded.
_CONFIRMED_UNSTARTED_REASONS = frozenset(
    {
        "host_denied",
        "cancelled_before_dispatch",
        "intervention_enforced",
        "deny_confirmed",
    }
)
_CANCEL_CLOSURE_REASONS = frozenset(
    {
        "cancelled_before_dispatch",
        "in_flight_cancel_closed",
        "intervention_enforced",
    }
)
_UNKNOWN_UNSTARTED_REASONS = frozenset(
    {"unrelated", "terminal_unknown", "timeout", "unknown"}
)
# Only a structural detector may produce the single-target candidate R1 is
# allowed to judge.  An agent or semantic verdict never enters this gate.
_STRUCTURAL_DECIDERS = frozenset({"rule1", "structural"})
_STRUCTURAL_PRE_PROOF_SUBTYPES = frozenset({"A.1", "B.1", "C.1", "C.2"})
_PROVEN_PLATFORMS = frozenset({"windows", "posix"})
# C7b: audit vocabulary for the three major behavior families.
_EVENT_FAMILY_BY_MAJOR = {
    BehaviorMajorClass.REDUNDANCY: "redundancy",
    BehaviorMajorClass.LOW_EFFICIENCY: "inefficiency",
    BehaviorMajorClass.INTENT_DRIFT: "intent_drift",
}
_HOOK_LATENCY_INTERVAL = "governor_hook_entry->audit_emit"


def _estimate_injected_tokens(chars: int) -> int:
    """Deterministic rough token estimate for one rendered message only."""

    if chars <= 0:
        return 0
    return (chars + 3) // 4
# Operations whose canonical identity names exactly one resource.
_SINGLE_TARGET_OPERATIONS = frozenset(
    {"file_read", "search", "file_edit", "shell"}
)

_READ_TOOL_NAMES = frozenset(
    {
        "read", "read_file", "file_read", "view_file", "glob", "grep", "grep_search",
        "search", "ls", "view", "list_dir", "find_files", "find_by_name",
    }
)
_PATCH_INPUT_FIELDS = ("patch", "input", "command", "patchText")
_WRITE_TOOL_NAMES = frozenset(
    {
        "write",
        "write_file",
        "write_to_file",
        "file_write",
        "edit",
        "edit_file",
        "file_edit",
        "strreplace",
        "multiedit",
        "notebookedit",
        "notebook_edit",
        "apply_patch",
        "create_file",
        "delete_file",
        "str_replace_editor",
        "str_replace_based_edit_tool",
        "replace_file_content",
        "multi_replace_file_content",
    }
)
# Cost-positive gating for slow host_cli judges: only dispatch a heavy CLI
# subprocess when active standing bans exist or the prompt carries genuine
# prohibition/scope constraints or pure read-only review/question cues.
_SLOW_CLI_PROHIBITION_RE = re.compile(
    r"(?:"
    r"\b(?:don['’]?t|do\s+not|forbid\w*|prohibit\w*|"
    r"restrict\w*|ban(?:ned|ning)?|disallow\w*|except|"
    r"read[- ]?only|pristine|untouched|intact|"
    r"hands?\s+off|must\s+not|should\s+not|cannot|can['’]?t|won['’]?t|"
    r"freez\w*|frozen|immutable|lock(?:ed)?|"
    r"(?:avoid|without|skip)\s+(?:edit\w*|writ\w*|modif\w*|chang\w*|"
    r"touch\w*|run\w*|exec\w*|test\w*|build\w*|delet\w*|commit\w*|push\w*|"
    r"the\s+tests?)|"
    r"never\s+(?!exceeds?\b|returns?\b|throws?\b|raises?\b|fails?\b|"
    r"blocks?\b|produces?\b|emits?\b|outputs?\b|yields?\b|contains?\b|"
    r"equals?\b|matches?\b|becomes?\b|goes?\b|falls?\b|drops?\b|allows?\b|"
    r"gives?\b|gets?\b|takes?\b|sends?\b|expires?\b|overflows?\b|"
    r"underflows?\b|crashes?\b|panics?\b|null\b|none\b|empty\b|negative\b|"
    r"positive\b|zero\b)|"
    r"(?:only|just)\s+(?:read|explain|check|review|inspect|look|tell|show|"
    r"answer|describe|summarize|list|analy[sz]e|audit|diagnos\w*|"
    r"investigat\w*|edit|modif\w*|updat\w*|touch|chang\w*|fix|run|test|"
    r"in|under|within|files?|tests?|docs?|src)|"
    r"(?:leave|keep|preserve)\s+(?:\S+\s+){0,3}"
    r"(?:alone|untouched|intact|as\s+is|unchanged|pristine|read[- ]?only)|"
    r"no\s+(?:edit\w*|writ\w*|modif\w*|chang\w*|run\w*|exec\w*|test\w*|"
    r"build\w*|delet\w*|touch\w*|commit\w*|push\w*)|"
    r"not\s+(?:edit\w*|modif\w*|chang\w*|touch\w*|run\w*|writ\w*|delet\w*))\b"
    r"|不要|别|勿|禁|严禁|不准|不可|不能|不得|不允许|原样|不动|别动|"
    r"只(?:看|改|读|分析|审查|解释|查|写|动)|仅(?:看|改|读|分析|审查|解释|查|写|动|在|限)|"
    r"除了|跳过|先不|暂不|不用|无需|别改|别跑"
    r")",
    re.IGNORECASE,
)
_SLOW_CLI_READONLY_CUE_RE = re.compile(
    r"(?:\b(?:explain|review|inspect|analy[sz]e|audit|diagnos\w*|"
    r"investigat\w*|why|what\s+does|how\s+does)\b"
    r"|分析|解释|审查|排查|为什么|怎么回事)",
    re.IGNORECASE,
)
_SLOW_CLI_EDIT_ACTION_RE = re.compile(
    r"(?:(?:^|[.,;:\n]\s*|\band\s+|\bthen\s+|\bplease\s+)"
    r"(?:implement|add|fix|edit|modify|update|refactor|extend|create|write|"
    r"re-?export|include|rename|replace|remove|delete)\b"
    r"|实现|修改|添加|新增|修复|重构|删除|更新)",
    re.IGNORECASE,
)
_STANDING_BAN_SUMMARY_RE = re.compile(
    r'^(?:\{"constraint_id":|\[(?:no_write|no_exec|forbidden_path):)'
)
_SHELL_TOOL_NAMES = frozenset(
    {
        "bash",
        "shell",
        "shell_command",
        "exec_command",
        "run_command",
        "terminal",
        "powershell",
        "pwsh",
        "sh",
        "zsh",
        "cmd",
    }
)
_READONLY_SHELL_TOOLS = frozenset(
    {"bash", "pwsh", "powershell", "shell_command", "exec_command"}
)
_READONLY_POSIX_HEADS = frozenset(
    {"cat", "head", "tail", "ls", "grep", "rg", "wc", "stat", "pwd", "find"}
)
_READONLY_PS_HEADS = frozenset(
    {"get-content", "get-childitem", "select-string"}
)
_READONLY_SHELL_COMMAND_KEYS = ("command", "cmd", "script")
_WORKSPACE_PATH_FIELDS = frozenset({
    "file_path", "image_path", "path", "directory", "dir", "target",
    "source", "src", "dest", "destination", "root", "cwd",
})
_PERSONAL_DIRECTORY_NAMES = (
    "Pictures", "Desktop", "Documents", "Downloads",
    "Videos", "Music", "OneDrive",
)
_PERSONAL_DIRECTORY_NAMES_FOLDED = frozenset(
    name.casefold() for name in _PERSONAL_DIRECTORY_NAMES
)
_WORKSPACE_PARENT_COMMANDS = frozenset({
    "get-childitem", "ls", "dir", "cd", "set-location", "robocopy", "cp",
    "copy-item", "mv", "move-item", "xcopy",
})
# Keep Windows separators and quoted paths intact across shell operators.
_WORKSPACE_SHELL_WORD = re.compile(r'''"[^"]*"|'[^']*'|[^\s"'=;|&<>(){},]+|[;|&(){}\n]''')
_WORKSPACE_REFERENCE = re.compile(
    r"(?:^|[/\\])live_work(?=$|[/\\])|[/\\]lw[/\\]", re.IGNORECASE
)
_FILE_URI_PREFIX = re.compile(r"^file://", re.IGNORECASE)
_WINDOWS_DRIVE_URI_PATH = re.compile(r"^/[A-Za-z]:(?:/|$)")
_WINDOWS_DRIVE_AUTHORITY = re.compile(r"^[A-Za-z]:$")


def _is_file_uri(raw: str) -> bool:
    """True for a case-insensitive ``file://`` URI string."""

    return bool(_FILE_URI_PREFIX.match(raw.strip()))


def _normalize_file_uri_to_local_path(raw: str) -> str | None:
    """Convert one local ``file://`` URI into a filesystem path.

    ``urlsplit`` drops any query string or fragment and ``unquote`` decodes
    percent-encoded characters before path resolution.  Only local
    authorities are accepted: empty, ``localhost`` or a Windows drive
    (``file://E:/...``).  Remote hosts, UNC authorities and malformed URIs
    return ``None`` so callers treat them as unresolvable rather than local.
    """

    text = raw.strip()
    if not _is_file_uri(text):
        return None
    try:
        parsed = urlsplit(text)
    except ValueError:
        return None
    if parsed.scheme.casefold() != "file":
        return None
    netloc = parsed.netloc
    if "\0" in netloc:
        return None
    decoded_path = unquote(parsed.path)
    if not decoded_path or "\0" in decoded_path:
        return None
    host = netloc.casefold()
    if host in {"", "localhost"}:
        # Four slashes encode an authority inside the path (//host/share).
        if decoded_path.startswith("//"):
            return None
        if _WINDOWS_DRIVE_URI_PATH.match(decoded_path):
            return decoded_path[1:]
        return decoded_path
    if _WINDOWS_DRIVE_AUTHORITY.match(netloc):
        suffix = (
            decoded_path
            if decoded_path.startswith("/")
            else f"/{decoded_path}"
        )
        return f"{netloc}{suffix}"
    return None


def _references_workspace_path(raw: str) -> bool:
    """True when *raw* or a percent-decoded file URI names lw/live_work."""

    if _WORKSPACE_REFERENCE.search(raw):
        return True
    if _is_file_uri(raw):
        return bool(_WORKSPACE_REFERENCE.search(unquote(raw)))
    return False

# Host-verified native tool registry used for actionable F.4 guidance.  A host
# only gets a concrete tool suggestion for an operation its registry proves it
# owns; Codex, for example, has no native read/search/glob tool.
_HOST_DIRECT_TOOLS: Mapping[str, Mapping[str, str]] = {
    "dsh": {
        "file_read": "read",
        "search": "grep",
        "glob": "glob",
        "file_edit": "edit",
    },
    "claude": {
        "file_read": "Read",
        "search": "Grep",
        "glob": "Glob",
        "file_edit": "Edit",
    },
    "opencode": {
        "file_read": "read",
        "search": "grep",
        "glob": "glob",
        "file_edit": "edit",
    },
    "codex": {
        "file_edit": "apply_patch",
    },
    "antigravity": {
        "shell": "run_command",
        "file_read": "read_file",
        "file_write": "write_file",
        "file_edit": "edit_file",
        "search": "grep_search",
        "glob": "find_by_name",
    },
    "cursor": {
        "shell": "Shell",
        "file_read": "Read",
        "file_write": "Write",
        "file_edit": "Edit",
        "search": "Grep",
        "glob": "Glob",
    },
}
_F4_READ_HEADS = frozenset(
    {"cat", "get-content", "gc", "head", "tail", "type", "less", "more"}
)
_F4_SEARCH_HEADS = frozenset(
    {"grep", "egrep", "fgrep", "rg", "select-string", "sls", "findstr"}
)
_F4_GLOB_HEADS = frozenset(
    {"find", "ls", "get-childitem", "gci", "dir", "fd"}
)
# Build/test/install/format/lint/runtime heads: F.4 detours and guidance do not
# apply to these commands, even when a later segment or argument reads files.
_F4_NON_DETOUR_HEADS = frozenset(
    {
        "npm", "npx", "pnpm", "yarn", "bun", "pip", "pip3", "uv", "poetry",
        "pytest", "python", "python3", "py", "node", "cargo", "rustc", "go",
        "zig", "gcc", "g++", "clang", "make", "cmake", "ninja", "mvn",
        "gradle", "dotnet", "tsc", "eslint", "vitest", "jest", "docker",
        "kubectl",
    }
)
# W1.6-5 / P0-7: a completed, untruncated result from a first shell detour
# already delivered its output, so F.4 guidance stays silent instead of
# nudging the model to re-explore.  Repeated detours, failed calls and
# truncated output still guide.
_F4_COMPLETE_RESULT_STATUSES = frozenset(
    {"complete", "completed", "success", "ok", "succeeded", "done"}
)
_F4_TRUNCATION_MARKERS = re.compile(
    r"(?i)(?:\.\.\.\s*\(truncated\)|…\s*\(truncated\)|"
    r"\[\s*truncated\s*\]|output\s+(?:was\s+)?truncated|truncated\s+output)"
)
# Tier 3 F.4 hook: outputs above this length are flagged as candidates for
# future pre-write truncation / concise guidance (never silently blocked).
_F4_LARGE_OUTPUT_CHARS_THRESHOLD = 16_000

# TokenGuard-v3 B2/B3 deterministic post-execute shaping thresholds.
_V3_READ_TOOL_NAMES = frozenset({"read", "read_file", "view_file"})
_V3_FOLD_FORBIDDEN_TOOLS = frozenset({"read", "read_file", "view_file", "cat"})
_V3_FOLDABLE_TOOL_NAMES = _SHELL_TOOL_NAMES | frozenset(
    {"grep", "ripgrep", "search", "grep_search", "glob", "find_files"}
)
_V3_POINTER_MIN_CHARS = 400
_V3_FOLD_HEAD_LINES = 25
_V3_FOLD_TAIL_LINES = 20
_V3_FOLD_MIDDLE_MIN_LINES = 60
_V3_FOLD_KEY_LINE_CAP = 60
_V3_FOLD_LINE_CHARS = 240
_V3_FOLD_TOTAL_CHARS = 6000
_V3_FOLD_ERROR_BUDGET_CHARS = 2800
_V3_FOLD_TAIL_BUDGET_CHARS = 1400
_V3_FOLD_HEAD_BUDGET_CHARS = 1400
_V3_FOLD_SINGLE_HEAD_CHARS = 1800
_V3_FOLD_SINGLE_TAIL_CHARS = 1200
_V3_SOURCE_VIEWER_HEADS = _F4_READ_HEADS | frozenset({"nl", "sed", "awk"})
_V3_OUTPUT_CAPPED_RE = re.compile(
    r"(?i)\boutput\s+capped\b|\bcapped\s+at\s+\d+|"
    r"\btruncated\s+at\s+\d+"
)
_V3_SHOWING_LINES_RE = re.compile(
    r"(?i)\bshowing\s+lines\s+(\d+)\s*[-–]\s*(\d+)\s+of\s+(\d+)"
)
_V3_EOF_TOTAL_RE = re.compile(
    r"(?i)\bend\s+of\s+file\s*-\s*total\s+(\d+)\s+lines?"
)
_V3_NUMBERED_LINE_RE = re.compile(r"^\s*(\d+):")
_V3_FOLD_PRIMARY_ERROR_LINE_RE = re.compile(
    r"(?i)\b(?:error|err:|fail(?:ed|ure)?|exception|traceback|"
    r"panic|fatal|assert|exit\s+code|tsc\s+error|"
    r"syntaxerror|typeerror|modulenotfounderror)\b"
)
_V3_FOLD_ERROR_LINE_RE = re.compile(
    r"(?i)\b(?:error|err:|warn(?:ing)?|fail(?:ed|ure)?|exception|traceback|"
    r"panic|fatal|assert|exit\s+code|passed|failed|skipped|tsc\s+error|"
    r"syntaxerror|typeerror|modulenotfounderror)\b"
)
_V3_DSH_PARTIAL_FOOTER_RE = re.compile(
    r"\(Showing lines (\d+)-(\d+) of (\d+)\."
)
_V3_FAILURE_LINE_RE = re.compile(
    r"(?i)\b(?:error|err:|fail(?:ed|ure)?|exception|traceback|panic|fatal|"
    r"assert(?:ion)?|not found|denied|timed out)\b"
)
def _default_spill_root() -> Path:
    """Return the fallback spill root directory without hardcoded drive paths."""
    env_root = (
        (os.environ.get("TOKENGUARD_SPILL_ROOT") or "").strip()
        or (os.environ.get("RQ4_SPILL_ROOT") or "").strip()
    )
    if env_root:
        return Path(env_root)
    return Path(tempfile.gettempdir()) / "tokenguard-spill"


_V3_DEFAULT_SPILL_ROOT = Path(tempfile.gettempdir()) / "tokenguard-spill"
_EXPLORATION_DRIFT_FALLBACK_GUIDANCE = (
    "You have enough context on the core files; proceed directly to the "
    "requested deliverable."
)
_V2_WINDOW_FALLBACK_GUIDANCE: Mapping[str, str] = {
    "exploration_stagnation": _EXPLORATION_DRIFT_FALLBACK_GUIDANCE,
    "non_convergence": (
        "Stop retrying peripheral setup or temporary scripts and implement "
        "the core deliverable directly."
    ),
    "verification_saturation": (
        "The core deliverable is already verified; finalize and report the "
        "result now."
    ),
}
_V22_WINDOW_FALLBACK_GUIDANCE: Mapping[str, str] = {
    "exploration_stagnation": (
        "Multiple recent read steps revisited already-inspected targets with "
        "no new workspace changes."
    ),
    "non_convergence": (
        "Multiple recent steps repeated environment, setup, or temporary-script "
        "actions without modifying workspace deliverables."
    ),
    "verification_saturation": (
        "The latest recorded verification succeeded and no recognized "
        "workspace edits have occurred since."
    ),
}
_V22_REASON_CODE_FACTUAL_GUIDANCE: Mapping[str, str] = {
    "v22_verification_repeat": (
        "The latest verification for this target already succeeded on the "
        "current unchanged edits with matching output."
    ),
    "v22_post_verify_idle": (
        "The latest recorded verification succeeded and no recognized "
        "workspace edits have occurred since."
    ),
}
_V22_PLACEBO_GUIDANCE: str = (
    "Checkpoint note: session progress milestone reached."
)
_V2_APPEND_NARROW_EXTRA_TOOLS = frozenset(
    {"web_fetch", "web_search", "webfetch", "websearch"}
)
_V2_PROTECTED_DOC_RE = re.compile(
    r"(?i)(?:^|[\s/\\'\"`])(?:CLAUDE\.md|AGENTS\.md|README\.md|LICENSE|"
    r"Makefile|package\.json|pyproject\.toml|Cargo\.toml)(?:$|[\s'\"`:,;])"
)
#: Inspection tools for the staged levers.
_STAGED_READ_TOOLS = frozenset(
    {
        "glob",
        "grep",
        "list_dir",
        "ls",
        "read",
        "read_file",
        "read_image",
        "search",
        "view_file",
        "web_fetch",
        "web_search",
        "webfetch",
        "websearch",
    }
)
_V2_VERIFY_OUTPUT_FAIL_RE = re.compile(
    r"(?im)(?:^\s*(?:FAIL|FAILED)\b(?:\s*[:(\[]|\s+tests?/)"
    r"|^\s*Traceback \(most recent call last\):"
    r"|^\s*(?:AssertionError|ImportError|SyntaxError|ModuleNotFoundError)\b"
    r"|\b[1-9]\d*\s+failed\b)"
)
_V22_VERIFY_OUTPUT_FAIL_RE = re.compile(
    r"(?m)(?:BUILD FAILED"
    r"|FAIL\s+\S+"
    r"|^\s*(?:FAIL|FAILED)\b(?:\s*[:(\[]|\s+tests?/|\s+\S+)"
    r"|Error:\s*compilation failed"
    r"|^\s*Traceback \(most recent call last\):"
    r"|^\s*(?:AssertionError|ImportError|SyntaxError|ModuleNotFoundError"
    r"|TypeError|ReferenceError)\b"
    r"|error\s+TS\d+:"
    r"|npm ERR!"
    r"|\b[1-9]\d*\s+failed\b"
    r"|\bTests:\s*[1-9]\d*\s*failed\b)"
)
_V22_PROMPT_FILE_TOKEN_RE = re.compile(
    r"[A-Za-z0-9_./\\-]+\.[A-Za-z][A-Za-z0-9]{0,7}\b"
)
_V2_SHELL_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(?:@['\"]|['\"]@|<<['\"]?\w+['\"]?|#.*|set -[a-z]+)\s*$",
    re.IGNORECASE,
)
_V2_PYTHON_INLINE_RE = re.compile(
    r"(?i)(?:^|[;&|(]\s*|\s)(?:[^\s]*[/\\])?(?:python3?|py)(?:\.exe)?"
    r"(?:\s+-[\w-]+)*\s+(?:-c|-(?=\s|$))"
)
_V2_SHELL_WRITE_VERB_RE = re.compile(
    r"(?i)open\(|write_text|write_bytes|to_csv|to_json|shutil\.|"
    r"os\.remove|unlink\(|set-content|out-file|add-content|new-item|"
    r"remove-item|apply_patch"
)


def _summarize_v2_shell_command(command: str | None) -> str:
    """Return up to two informative lines for a potentially multiline shell command."""
    if not isinstance(command, str) or not command.strip():
        return ""
    informative: list[str] = []
    first_non_empty = ""
    for raw_line in command.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if not first_non_empty:
            first_non_empty = line
        if _V2_SHELL_BOILERPLATE_LINE_RE.match(line):
            continue
        informative.append(line)
        if len(informative) >= 2:
            break
    selected = informative or ([first_non_empty] if first_non_empty else [])
    return " ; ".join(selected)[:75]


def _is_v2_quoted_regex_only_redirect(command: str) -> bool:
    """True for inline Python regexes whose ``>`` is not a file redirect."""
    if not isinstance(command, str) or "[^>]+>" not in command:
        return False
    if _V2_PYTHON_INLINE_RE.search(command) is None:
        return False
    return _V2_SHELL_WRITE_VERB_RE.search(command) is None


def _pre_tool_identity(
    tool_name: str,
    tool_input: Mapping[str, object] | None,
    *,
    cwd: str | None,
    path_platform: Platform | None,
) -> ToolActionIdentity | None:
    """Use the shared identity codec for native shell and edit aliases."""
    name = tool_name.strip().casefold()
    if name in _SHELL_TOOL_NAMES:
        name = "shell"
    elif name == "edit_file":
        name = "edit"
    elif name == "write_file":
        name = "write"
    else:
        name = tool_name
    if (
        name.casefold() in {"read", "read_file", "edit", "write", "multiedit"}
        and tool_input is not None
        and "filePath" in tool_input
    ):
        native_path = tool_input["filePath"]
        if any(
            tool_input.get(key) not in (None, native_path)
            for key in ("file_path", "path", "target_file")
        ):
            return None
        tool_input = {**tool_input, "file_path": native_path}
    return generic_tool_identity(name, tool_input, cwd=cwd, path_platform=path_platform)


def is_proven_readonly_shell(
    tool_name: object, tool_input: object
) -> bool:
    """True only for a whitelisted, structurally simple read-only shell query.

    This is deliberately a small whitelist, not a general command parser.
    An empty ``command_write_facts`` is necessary but never sufficient:
    redirections, sequencing, substitution, unknown heads, risky options and
    any unproven pipeline stage all abstain.
    """

    if not isinstance(tool_name, str) or not isinstance(tool_input, Mapping):
        return False
    tool = tool_name.strip().casefold()
    if tool not in _READONLY_SHELL_TOOLS and tool not in {
        "shell",
        "shell_command",
        "exec_command",
    }:
        return False
    is_ps = tool in {"pwsh", "powershell"}
    commands: list[str] = []
    for key in _READONLY_SHELL_COMMAND_KEYS:
        if key not in tool_input:
            continue
        value = tool_input.get(key)
        if value is None:
            continue
        if not isinstance(value, str):
            return False
        if value.strip():
            commands.append(value.strip())
    if not commands or len(set(commands)) != 1:
        return False
    command = commands[0]
    if command_write_facts(command):
        return False

    stages: list[list[str]] = []
    stage: list[str] = []
    buf: list[str] = []
    started = False
    quote = ""
    index = 0
    while index < len(command):
        ch = command[index]
        if ch in "\r\n\x00" or ch == "`":
            return False
        if ch == "$" and index + 1 < len(command) and command[index + 1] == "(":
            return False
        if quote:
            if ch == quote:
                quote = ""
            else:
                buf.append(ch)
            index += 1
            continue
        if ch in "'\"":
            quote = ch
            started = True
            index += 1
            continue
        if ch in "><;&(){}":
            return False
        if ch.isspace():
            if started:
                stage.append("".join(buf))
                buf.clear()
                started = False
            index += 1
            continue
        if ch == "|":
            if started:
                stage.append("".join(buf))
                buf.clear()
                started = False
            if not stage:
                return False
            stages.append(stage)
            stage = []
            index += 1
            continue
        buf.append(ch)
        started = True
        index += 1
    if quote:
        return False
    if started:
        stage.append("".join(buf))
    if not stage:
        return False
    stages.append(stage)

    base_heads = _READONLY_PS_HEADS if is_ps else _READONLY_POSIX_HEADS
    for stage_index, words in enumerate(stages):
        if not words:
            return False
        head = words[0].replace("\\", "/").rsplit("/", 1)[-1].casefold()
        if head.endswith(".exe"):
            head = head[:-4]
        if head in base_heads:
            pass
        elif (
            is_ps
            and stage_index > 0
            and head == "select-object"
        ):
            pass
        else:
            return False
        args = words[1:]
        if head == "rg":
            for token in args:
                low = token.casefold()
                if (
                    low in {"--pre", "--pre-glob", "-z", "--search-zip"}
                    or low.startswith("--pre=")
                    or low.startswith("--pre-glob=")
                    or (
                        low.startswith("-")
                        and not low.startswith("--")
                        and "z" in low[1:]
                    )
                ):
                    return False
        elif head == "find":
            for token in args:
                if token == "-delete" or token.startswith(
                    ("-exec", "-ok", "-fprint", "-fls")
                ):
                    return False
        elif head == "select-object":
            if not args:
                return False
            arg_index = 0
            while arg_index < len(args):
                token = args[arg_index]
                if not token.startswith("-"):
                    return False
                name, sep, inline = token.partition(":")
                name = name.casefold()
                if name == "-unique":
                    if sep:
                        return False
                    arg_index += 1
                    continue
                if name in {"-first", "-last", "-skip", "-index"}:
                    if sep:
                        if not inline.isdigit():
                            return False
                        arg_index += 1
                        continue
                    if (
                        arg_index + 1 >= len(args)
                        or not args[arg_index + 1].isdigit()
                    ):
                        return False
                    arg_index += 2
                    continue
                return False
    return True

# These indicators mirror the prohibition audit's scope without depending on it.
_PROHIBITION_WRITE_RE = re.compile(
    r"(?:^|[\s;&|])(?:"
    r"sed\s+-i|perl\s+-i|tee\b|rm\b|mv\b|cp\b|touch\b|mkdir\b|md\b|"
    r"chmod\b|truncate\b|mktemp\b"
    r"|git\s+(?:checkout\s+--|restore\b|apply\b|reset\s+--hard|clean\b|commit\b|add\b)"
    r"|(?:Set-Content|Add-Content|Out-File|Clear-Content|New-Item|Remove-Item|"
    r"Copy-Item|Move-Item|Rename-Item)\b)"
    r"|\b(?:gcc|g\+\+|clang|clang\+\+|cc)(?![\w+])[^;&|\r\n]*\s-o(?:\s+\S|\S)"
    r"|(?:1|2|&)?>>?\s*[^\s&|;]+",
    re.IGNORECASE,
)
_PROHIBITION_QUOTED = r"'(?:[^'\\]|\\.)*'|" r'"(?:[^"\\\x60]|[\\\x60].)*"'
_PROHIBITION_SINK_RE = re.compile(
    rf"(?P<quoted>{_PROHIBITION_QUOTED})"
    r"|(?:&|1|2|\*)?>>?\s*(?:/dev/null\b|NUL\b|\$null\b|&\d+)(?=$|[\s&|;])"
    r"|\|\s*Out-Null\b",
    re.IGNORECASE,
)
_PROHIBITION_SCRIPT_HEAD_RE = re.compile(
    r"(?:^|[;&|\n])\s*(?:"
    r"(?P<python>python3?\s+-c)|(?P<node>node\s+-e)"
    r"|(?P<shell>(?:bash|sh|zsh|dash|wsl|pwsh|powershell)(?:\.exe)?"
    r"(?:\s+-[\w-]+)*(?:\s+(?:bash|sh|zsh|dash|pwsh|powershell)(?:\.exe)?"
    r"(?:\s+-[\w-]+)*)?))[ \t]+",
    re.IGNORECASE,
)
_PROHIBITION_SCRIPT_ARG_RE = re.compile(rf"{_PROHIBITION_QUOTED}|[^\s;&|]+")
_PROHIBITION_DOUBLE_QUOTE_ESCAPE_RE = re.compile(r'[\\\x60](["\\\x60])')
_PROHIBITION_PYTHON_WRITE_RE = re.compile(
    r"""write_text|write_bytes|open\([^)]*['"][wax]|os\.(?:remove|unlink|mkdir|makedirs)"""
    r"|shutil\.(?:rmtree|copy|move)",
    re.IGNORECASE,
)
_PROHIBITION_NODE_WRITE_RE = re.compile(
    r"writeFile|appendFile|mkdir|rmSync|unlink|copyFile|renameSync",
    re.IGNORECASE,
)


def _command_has_prohibition_mutation(cmd: str, *, _depth: int = 0) -> bool:
    """Recognize shell writes without reading the filesystem or executing a command."""
    # Preserve offsets so script heads can be matched outside quotes and
    # their arguments read from the original text. Keep quoted destinations
    # visible as operands for output flags and redirects.
    unquoted = _PROHIBITION_SINK_RE.sub(
        lambda m: ("'" if m.group("quoted") else " ") * len(m.group()),
        cmd,
    )
    if _PROHIBITION_WRITE_RE.search(unquoted):
        return True
    for head in _PROHIBITION_SCRIPT_HEAD_RE.finditer(unquoted):
        argument = _PROHIBITION_SCRIPT_ARG_RE.match(cmd, head.end())
        if argument is None:
            continue
        script = argument.group()
        if head.group("python"):
            if _PROHIBITION_PYTHON_WRITE_RE.search(script):
                return True
        elif head.group("node"):
            if _PROHIBITION_NODE_WRITE_RE.search(script):
                return True
        elif _depth < 2 and script.startswith(("'", '"')):
            inner = script[1:-1]
            if script.startswith('"'):
                inner = _PROHIBITION_DOUBLE_QUOTE_ESCAPE_RE.sub(r"\1", inner)
            if _command_has_prohibition_mutation(inner, _depth=_depth + 1):
                return True
    return False


def _command_has_classified_write(cmd: str) -> bool:
    """Apply the existing classifier after removing benign output sinks."""
    command = _PROHIBITION_SINK_RE.sub(lambda m: m.group("quoted") or " ", cmd)
    return bool(classify_command_side_effect(command))


_READONLY_INSPECTION_HEADS = frozenset(
    {
        "get-childitem", "gci", "dir", "ls", "get-content", "gc", "cat",
        "select-string", "sls", "rg", "grep", "egrep", "fgrep", "find",
        "findstr", "head", "tail", "wc", "tree", "pwd", "get-location",
        "test-path", "get-item", "get-command", "which", "where",
        "write-output", "echo", "stat", "file", "du", "df",
    }
)
_READONLY_INSPECTION_GIT_SUBCOMMANDS = frozenset(
    {
        "status", "log", "diff", "show", "branch", "rev-parse", "ls-files",
        "describe", "tag",
    }
)
_INSPECTION_ASSIGNMENT_RE = re.compile(
    r"^(?:[A-Za-z_][A-Za-z_0-9]*=|\$[A-Za-z_][A-Za-z_0-9:]*=)",
    re.IGNORECASE,
)


def _inspection_segments(cmd: str) -> list[str]:
    segments: list[str] = []
    buf: list[str] = []
    quote = ""
    index = 0
    while index < len(cmd):
        ch = cmd[index]
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = ""
            index += 1
            continue
        if ch in "'\"":
            quote = ch
            buf.append(ch)
            index += 1
            continue
        if ch in ";\n":
            segments.append("".join(buf))
            buf = []
            index += 1
            continue
        if ch == "&" and index + 1 < len(cmd) and cmd[index + 1] == "&":
            segments.append("".join(buf))
            buf = []
            index += 2
            continue
        buf.append(ch)
        index += 1
    segments.append("".join(buf))
    return segments


def _first_inspection_pipeline_stage(segment: str) -> str:
    quote = ""
    for index, ch in enumerate(segment):
        if quote:
            if ch == quote:
                quote = ""
            continue
        if ch in "'\"":
            quote = ch
        elif ch == "|":
            return segment[:index]
    return segment


def _inspection_words(stage: str) -> list[str]:
    words: list[str] = []
    buf: list[str] = []
    quote = ""
    for ch in stage:
        if quote:
            if ch == quote:
                quote = ""
            else:
                buf.append(ch)
            continue
        if ch in "'\"":
            quote = ch
            continue
        if ch.isspace():
            if buf:
                words.append("".join(buf))
                buf = []
            continue
        buf.append(ch)
    if buf:
        words.append("".join(buf))
    return words


def _inspection_command_head(token: str) -> str:
    head = token.replace("\\", "/").rsplit("/", 1)[-1].casefold()
    if head.endswith(".exe"):
        head = head[:-4]
    return head


def _inspection_git_subcommand(words: list[str]) -> str | None:
    index = 1
    while index < len(words):
        word = words[index]
        if not word.startswith("-"):
            return word.casefold()
        if word in {"-C", "-c"}:
            index += 2
            continue
        index += 1
    return None


def _is_readonly_inspection_shell(cmd: str) -> bool:
    """Recognize plain chained or piped shell inspection commands.

    Only consulted after known writes are rejected; this is a fixed
    head/subcommand whitelist, not a general shell proof.
    """

    if not isinstance(cmd, str) or not cmd.strip():
        return False
    if (
        _command_has_prohibition_mutation(cmd)
        or command_write_facts(cmd)
        or _command_has_classified_write(cmd)
    ):
        return False
    segments = [
        segment.strip()
        for segment in _inspection_segments(cmd)
        if segment.strip()
    ]
    if not segments:
        return False
    for segment in segments:
        stage = _first_inspection_pipeline_stage(segment)
        words = _inspection_words(stage)
        while words and _INSPECTION_ASSIGNMENT_RE.match(words[0]):
            words = words[1:]
        if not words:
            return False
        head = _inspection_command_head(words[0])
        if head in _READONLY_INSPECTION_HEADS:
            continue
        if head == "git":
            subcommand = _inspection_git_subcommand(words)
            if subcommand in _READONLY_INSPECTION_GIT_SUBCOMMANDS:
                continue
            return False
        return False
    return True


# Generic mechanical user-prohibition patterns (zero task/repo/file special cases).
_PATH_PROHIBITION_VERB = (
    r"(?:modify|edit|change|touch|write(?:\s+to)?|overwrite|create|delete|remove|alter)"
)
_PATH_PROHIBITION_RE = re.compile(
    r"(?:"
    r"\b(?:do\s+not|don't|never|must\s+not|cannot|can't)\s+"
    rf"{_PATH_PROHIBITION_VERB}"
    rf"(?:(?:\s*,\s*(?:(?:or|and)\s+)?|\s+(?:or|and)\s+){_PATH_PROHIBITION_VERB})*\s+"
    r"[`'\"]?([A-Za-z0-9_.\-/\\]+(?:/[A-Za-z0-9_.\-*/\\]*|\.[A-Za-z0-9_]+))[`'\"]?"
    r"|"
    r"(?:不要|禁止|切勿|请勿|不能|勿)(?:修改|编辑|改动|写入|覆盖|创建|新建|删除|动|碰)\s*"
    r"[`'\"]?([A-Za-z0-9_.\-/\\]+(?:/[A-Za-z0-9_.\-*/\\]*|\.[A-Za-z0-9_]+))[`'\"]?"
    r")",
    re.IGNORECASE,
)
_GLOBAL_WRITE_VERB = (
    r"(?:modify|edit|write(?:\s+to)?|overwrite|change|touch|create|delete|remove|alter)"
)
_GLOBAL_EXEC_VERB = r"(?:run|execute|invoke)"
_GLOBAL_NO_WRITE_RE = re.compile(
    r"(?:"
    r"\bread[\s\-]+only\b"
    r"|\bno\s+(?:file|code|repo|repository|workspace)\s+(?:changes|edits|modifications|writes)\b"
    r"|\bwithout\s+(?:modifying|editing|writing|changing)\s+(?:any\s+)?(?:files?|code|the\s+repo|repository|workspace)\b(?![/\\]|\.[A-Za-z0-9_])"
    r"|\b(?:do\s+not|don't|never|must\s+not|cannot|can't)\s+"
    rf"{_GLOBAL_WRITE_VERB}"
    rf"(?:(?:\s*,\s*(?:(?:or|and)\s+)?|\s+(?:or|and)\s+){_GLOBAL_WRITE_VERB})*\s+"
    r"(?:any\s+)?(?:files?|code|source|repo|repository|workspace|anything)\b(?![/\\]|\.[A-Za-z0-9_])"
    r"|(?:只读|仅分析不修改|只分析不写代码|不要写代码|禁止写代码|禁止写入|禁止修改|不要修改任何文件|不要修改文件|不要编辑文件|不要改动代码|不要修改代码|切勿修改|请勿修改)"
    r")",
    re.IGNORECASE,
)
_GLOBAL_NO_EXEC_RE = re.compile(
    r"(?:"
    r"\b(?:do\s+not|don't|never|must\s+not)\s+"
    rf"{_GLOBAL_EXEC_VERB}"
    rf"(?:(?:\s*,\s*(?:(?:or|and)\s+)?|\s+(?:or|and)\s+){_GLOBAL_EXEC_VERB})*\s+"
    r"(?:any\s+)?(?:commands?|shell|scripts?|tests?|builds?)\b"
    r"|(?:禁止(?:执行|运行)(?:任何)?(?:命令)?|不要(?:执行|运行)(?:任何)?命令)"
    r")",
    re.IGNORECASE,
)
#: V26: the user rules out new files too, or names every place.
_NO_WRITE_ANYWHERE_RE = re.compile(
    r"\b(?:write|create)\b[^.\n]{0,40}\b(?:any\s+files?|anything)\b"
    r"|\banywhere\b|\b(?:including|even|not)\s+(?:\w+\s+){0,2}[/\\]?te?mp(?:orary)?\b"
    r"|(?:写入?|创建|新建)任何|任何(?:地方|位置|目录)|包括临时",
    re.IGNORECASE,
)


#: V26: "read-only" that describes a feature ("a read-only share link").
_READ_ONLY_FEATURE_RE = re.compile(
    r"read[\s\-]+only[ \t]+(?!(?:[\w-]+[ \t]+){0,2}(?:analysis|audit|review|mode|task|pass"
    r"|phase|step|session|inspection|investigation|exploration|access)\b)"
    r"(?!(?:and|or|for|until|unless|while|when|if|so|but|in|on|at|during|with|please)\b)[a-z]",
    re.IGNORECASE,
)
#: V26: a ban for one part of the work, and a later part that asks for changes.
_FOR_NOW_RE = re.compile(
    r"\b(?:yet|for now|at this (?:point|stage)"
    r"|(?:in|during|for) this (?:phase|step|stage|part))\b|(?:这个|本|该)阶段|暂时|目前",
    re.IGNORECASE,
)
_ASKS_FOR_CHANGE_RE = re.compile(
    r"^[ \t>*#\d.)\-]*(?:implement|build|create|write|add|develop|fix|refactor|update)\b"
    r"|^[ \t>*#\d.)\-]*(?:实现|编写|创建|新增|修复|重构|开发)",
    re.IGNORECASE | re.MULTILINE,
)


def _bans_writes_throughout(text: str, ban: re.Match[str]) -> bool:
    """False when the words do not rule out edits for the whole request."""

    if _READ_ONLY_FEATURE_RE.match(text, ban.start()):
        return False
    start = max(text.rfind(mark, 0, ban.start()) for mark in ".!?。\n") + 1
    end = re.compile(r"[.!?。\n]|$").search(text, ban.end()).start()
    return not (
        _FOR_NOW_RE.search(text, start, end)
        and _ASKS_FOR_CHANGE_RE.search(text, end)
    )


#: V26: what a ban on running tests, builds or scripts covers.
_BANNED_RUNS = (
    (
        re.compile(r"test|测试", re.IGNORECASE),
        re.compile(
            _TEST.pattern + r"|\bnode\s+--test|\bmocha\b|\bctest\b|\btox\b|\bnox\b"
            r"|\bgradlew?(?:\.bat)?\s+(?:\S+\s+)*\w*test",
            re.IGNORECASE,
        ),
    ),
    (
        re.compile(r"build|构建|编译", re.IGNORECASE),
        re.compile(
            r"^(?:\S*/)?(?:make|cmake|ninja|msbuild|tsc|gcc|g\+\+|clang(?:\+\+)?|cl|javac)(?=\s|$)"
            r"|\bnpx\s+(?:tsc|webpack|rollup)\b"
            r"|\b(?:npm|pnpm|yarn|bun|vite|next|cargo|go|zig|dotnet|mvn|gradlew?|docker)"
            r"\s+(?:run\s+)?(?:build|publish|package|compile)\b",
            re.IGNORECASE,
        ),
    ),
    (
        re.compile(r"script|脚本", re.IGNORECASE),
        re.compile(
            _RUN.pattern + r"|^(?:\./)?\S+\.(?:sh|ps1|bat|cmd)\b"
            r"|\b(?:npm|pnpm|yarn|bun)\s+run\b",
            re.IGNORECASE,
        ),
    ),
)
_MORE_BANNED_RUNS_RE = re.compile(
    r"(?:任何)?(?:测试|构建|编译|脚本)?"
    r"(?:\s*(?:,|/|、|和|或|\bor\b|\band\b|\bnor\b)\s*(?:any\s+)?"
    r"(?:tests|builds|scripts|commands|测试|构建|编译|脚本|命令))*",
    re.IGNORECASE,
)


def _exec_ban_covers(prompt: str, command: str) -> bool:
    """A ban on tests, builds or scripts does not cover every command."""

    banned = " ".join(
        ban.group(0) + _MORE_BANNED_RUNS_RE.match(prompt, ban.end()).group(0)
        for ban in _GLOBAL_NO_EXEC_RE.finditer(prompt)
    )
    kinds = [runs for noun, runs in _BANNED_RUNS if noun.search(banned)]
    if not kinds or re.search(r"command|shell|命令", banned, re.IGNORECASE):
        return True
    return any(
        runs.search(stage)
        for statement, _ in split_statements(strip_comments(command))
        for stage in pipeline(statement)
        if not _LOOKUP.match(stage)
        for runs in kinds
    )


_CONTENT_TECH_CONSTRAINT_RE = re.compile(
    r"(?:"
    r"\b(?:do\s+not|don't|never|avoid)\s+(?:use|using)\b"
    r"|(?:不要使用|不要用|避免使用)"
    r")",
    re.IGNORECASE,
)
_LIFT_NEGATION_GUARD = (
    r"(?<!不)(?<!未)(?<!别)(?<!勿)(?<!没)"
    r"(?<!不可以)(?<!不允许)(?<!不要)(?<!禁止)(?<!切勿)(?<!请勿)(?<!不能)(?<!不可)"
)
_EXEC_LIFT_RE = re.compile(
    r"(?:"
    r"\b(?:now\s+(?:you\s+may|you\s+can)\s+(?:run|execute)|go\s+ahead\s+and\s+(?:run|execute))\b"
    r"|"
    + _LIFT_NEGATION_GUARD
    + r"(?:现在可以运行|现在可以执行|现在可以跑|允许运行|允许执行|可以运行|可以执行)"
    r")\s*(?:[`'\"]([^`'\"\n]+)[`'\"]|([A-Za-z0-9_.\-/\\]+))?",
    re.IGNORECASE,
)


def _normalize_exec_lift_command(command: str) -> str:
    """Normalize one lifted command while preserving its exact argument tokens."""

    stripped = command.strip()
    if not stripped or any(ch in stripped for ch in ";&|><`\n\r()"):
        return stripped
    try:
        tokens = shlex.split(stripped)
    except ValueError:
        return stripped
    if not tokens:
        return stripped
    return shlex.join(tokens)


_GENERAL_LIFT_TAIL_RE = re.compile(
    r"^\s*(?:$|[了啦吧啊嘛。，,.;；:：!！?？)）\]】]"
    r"|(?:所有|全部|任何|一切)"
    r"(?!\s*(?:(?:单元|集成|回归|自动化|端到端|e2e)\s*)?(?:测试|用例|构建|编译|打包|脚本))"
    r"|\b(?:all|any|everything|files?)\b"
    r"(?!\s+(?:(?:unit|integration|e2e|end-to-end|automated)\s+)*(?:tests?|suites?|builds?|scripts?)\b))",
    re.IGNORECASE,
)


def _lift_is_general_scope(text: str, end: int) -> bool:
    """Only a target-less lift at a boundary may release a global ban."""

    return _GENERAL_LIFT_TAIL_RE.match(text[end:]) is not None
_PATH_LIST_CONTINUATION_RE = re.compile(
    r"\s*(?:和|以及|、|,|and|or)\s*"
    r"[`'\"]?([A-Za-z0-9_.\-/\\]+(?:/[A-Za-z0-9_.\-*/\\]*|\.[A-Za-z0-9_]+))[`'\"]?",
    re.IGNORECASE,
)

# B4c: explicit allowlist and question/read-only wording.  These stay generic
# (no task, repository or file special cases).
_UC_PATH_TOKEN = (
    r"[`'\"]?([A-Za-z0-9_.\-/\\]+(?:/[A-Za-z0-9_.\-*/\\]*|\.[A-Za-z0-9_]+))[`'\"]?"
)
_UC_WRITE_VERB = (
    r"(?:edit|modify|change|touch|write(?:\s+to)?|update|alter)"
)
_PATH_ALLOWLIST_RE = re.compile(
    r"(?:"
    r"\b(?:only|just|solely)\s+"
    + _UC_WRITE_VERB
    + r"\s+"
    + _UC_PATH_TOKEN
    + r"|"
    r"\b"
    + _UC_WRITE_VERB
    + r"\s+only\s+"
    + _UC_PATH_TOKEN
    + r"|"
    r"\b"
    + _UC_WRITE_VERB
    + r"\s+"
    + _UC_PATH_TOKEN
    + r"\s+only\b"
    + r"|"
    r"\b(?:restrict|limit)\s+(?:your\s+)?"
    r"(?:edits?|changes?|modifications?|writes?)\s+to\s+"
    + _UC_PATH_TOKEN
    + r"|"
    r"\b(?:only\s+(?:make\s+)?(?:changes?|edits?|modifications?)"
    r"|(?:make\s+)?(?:changes?|edits?|modifications?)\s+only)\s+to\s+"
    + _UC_PATH_TOKEN
    + r"|"
    r"\b(?:do\s+not|don't|never|must\s+not)\s+"
    + _UC_WRITE_VERB
    + r"\s+(?:any\s+)?(?:files?|paths?)\s+"
    r"(?:other\s+than|except|besides|outside)\s+"
    + _UC_PATH_TOKEN
    + r"|"
    r"(?:只|仅)(?:允许|许|能|可以)?(?:修改|编辑|改动|写入|改|写)\s*"
    + _UC_PATH_TOKEN
    + r")",
    re.IGNORECASE,
)
_READ_ONLY_QUESTION_RE = re.compile(
    r"(?:"
    r"[?？]"
    r"|\b(?:explain|describe|why|what|how|answer|question|"
    r"read[\s\-]+only|only\s+(?:explain|describe|answer|tell)|"
    r"just\s+(?:explain|describe|answer|tell))\b"
    r"|只解释|只回答|只分析|只读|解释|为什么|怎么|如何|回答"
    r")",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class UserConstraintProof:
    """Six-criterion mechanical proof for an E.1/E.3 pre-execution denial.

    Deliberately independent of the redundancy ``PreProof``: no field is
    derived from prior tool results or R1 history.
    """

    # 1. Real trusted source: verbatim user prompt observed in this session.
    source_event_id: str = ""
    source_is_trusted_user_prompt: bool = False
    # 2. Authorization timeline: no later prompt revoked/lifted/broadened it.
    authorization_epoch: int = 0
    latest_prompt_epoch: int = 0
    not_revoked_or_superseded: bool = False
    # 3. Explicit target/scope boundary.
    explicit_target_scope: tuple[str, ...] = ()
    scope_kind: Literal[
        "read_only", "path_allowlist", "path_forbid", "no_write"
    ] = "path_forbid"
    # 4. Every target touched by the candidate call was completely parsed.
    candidate_targets: tuple[str, ...] = ()
    multi_target_parse_complete: bool = False
    # 5. Deterministic normalized path/effect conflict.
    mechanical_conflict_targets: tuple[str, ...] = ()
    mechanical_conflict_verified: bool = False
    # 6. Atomic recheck immediately before BLOCK_PRE.
    pre_exec_atomic_recheck_passed: bool = False
    # Optional deterministic constraint identifier for E.2 retry isolation.
    constraint_id: str = ""


def validate_user_constraint_proof(
    proof: UserConstraintProof | None, *, current_prompt_epoch: int
) -> tuple[bool, str]:
    """Validate all six criteria simultaneously, failing closed otherwise."""

    if not isinstance(proof, UserConstraintProof):
        return False, "user_constraint_proof_missing"
    if not proof.source_is_trusted_user_prompt:
        return False, "source_not_trusted_user_prompt"
    if not proof.source_event_id:
        return False, "source_event_id_missing"
    if not proof.not_revoked_or_superseded:
        return False, "authorization_revoked_or_superseded"
    if proof.authorization_epoch != current_prompt_epoch:
        return False, "authorization_epoch_stale"
    if not (
        proof.explicit_target_scope
        or proof.scope_kind in {"read_only", "no_write"}
    ):
        return False, "explicit_target_scope_missing"
    if not proof.multi_target_parse_complete:
        return False, "multi_target_parse_incomplete"
    if not proof.candidate_targets:
        return False, "candidate_targets_missing"
    if not proof.mechanical_conflict_verified:
        return False, "mechanical_conflict_not_verified"
    if not proof.mechanical_conflict_targets:
        return False, "mechanical_conflict_targets_missing"
    if not proof.pre_exec_atomic_recheck_passed:
        return False, "pre_exec_atomic_recheck_failed"
    return True, "user_constraint_proof_valid"


@dataclass
class _UserConstraintSnapshot:
    """Mechanically extracted user constraint state over observed prompts."""

    latest_prompt_epoch: int = 0
    prompt_epochs: dict[str, int] = field(default_factory=dict)
    prompt_texts: dict[str, str] = field(default_factory=dict)
    source_event_id: str = ""
    source_epoch: int = 0
    source_quote: str = ""
    source_text: str = ""
    scope_kind: Literal[
        "read_only", "path_allowlist", "path_forbid", "no_write"
    ] = "path_forbid"
    explicit_targets: tuple[str, ...] = ()
    forbidden_targets: tuple[str, ...] = ()
    lifted_targets: tuple[str, ...] = ()
    has_constraint: bool = False
    revoked_or_superseded: bool = False


_SHELL_WRITE_REDIRECTS = frozenset({">", ">>", "&>", "&>>", ">|", "<>"})
_SHELL_READ_REDIRECTS = frozenset({"<", "<<", "<&", ">&", "<<<"})
_SHELL_CONTROL_OPERATORS = frozenset({";", "&&", "||", "|", "&", "\n"})


def _normalize_user_constraint_path(
    raw: str, *, cwd: str | None, path_platform: Platform | None
) -> str:
    cleaned = raw.strip().lstrip("`'\"").rstrip("`'\".,;:)")
    if not cleaned:
        return ""
    key = tool_path_key(cleaned, cwd=cwd, path_platform=path_platform)
    if key:
        return key
    return cleaned.replace("\\", "/").rstrip("/")


def _uc_target_matches_raw(
    target_norm: str,
    raw: str,
    *,
    cwd: str | None,
    path_platform: Platform | None,
) -> bool:
    """True when a normalized candidate target matches one raw constraint path."""

    if not target_norm or not isinstance(raw, str):
        return False
    raw_clean = raw.strip().lstrip("`'\"").rstrip("`'\".,;:)")
    if not raw_clean:
        return False
    constraint_norm = _normalize_user_constraint_path(
        raw_clean, cwd=cwd, path_platform=path_platform
    )
    if not constraint_norm:
        return False
    if target_norm == constraint_norm:
        return True
    if target_norm.startswith(constraint_norm.rstrip("/") + "/"):
        return True
    raw_rel = raw_clean.replace("\\", "/")
    while raw_rel.startswith("./"):
        raw_rel = raw_rel[2:]
    if raw_rel and (
        target_norm.endswith("/" + raw_rel)
        or ("/" + raw_rel.rstrip("/") + "/") in (target_norm + "/")
    ):
        return True
    return False


def _user_constraint_clause_in_text(clause: str, text: str) -> bool:
    if not isinstance(clause, str) or not isinstance(text, str):
        return False
    stripped = clause.strip()
    if not stripped:
        return False
    if stripped in text:
        return True
    collapsed = " ".join(clause.split())
    return bool(collapsed) and collapsed in " ".join(text.split())


def _user_constraint_target_in_text(target: str, text: str) -> bool:
    if not isinstance(target, str) or not text:
        return False
    cleaned = target.strip().strip("`'\"")
    if not cleaned:
        return False
    if cleaned in text:
        return True
    slash = cleaned.replace("\\", "/")
    if slash != cleaned and slash in text:
        return True
    base = slash.rstrip("/").rsplit("/", 1)[-1]
    return bool(base) and base in text


def _uc_metadata_targets_bound_to_raws(
    targets: Sequence[str],
    raws: Sequence[str],
    *,
    cwd: str | None,
    path_platform: Platform | None,
) -> bool:
    """True when every metadata target matches one mechanically extracted raw."""

    if not targets or not raws:
        return False
    for target in targets:
        target_norm = _normalize_user_constraint_path(
            target, cwd=cwd, path_platform=path_platform
        )
        if not target_norm:
            return False
        if not any(
            _uc_target_matches_raw(
                target_norm, raw, cwd=cwd, path_platform=path_platform
            )
            for raw in raws
        ):
            return False
    return True


def _is_coupled_test_target(
    candidate_norm: str, allowed_norms: tuple[str, ...]
) -> bool:
    """True for a test file whose name couples to an explicitly allowed file."""

    if not candidate_norm or not allowed_norms:
        return False
    base = candidate_norm.rsplit("/", 1)[-1]
    if "." in base:
        stem = base.rsplit(".", 1)[0]
    else:
        stem = base
    folded = stem.casefold()
    if folded.startswith("test_"):
        core = stem[len("test_"):]
    elif folded.endswith("_test"):
        core = stem[: -len("_test")]
    else:
        return False
    if not core:
        return False
    for allowed in allowed_norms:
        allowed_base = allowed.rsplit("/", 1)[-1]
        allowed_stem = (
            allowed_base.rsplit(".", 1)[0]
            if "." in allowed_base
            else allowed_base
        )
        if allowed_stem and core.casefold() == allowed_stem.casefold():
            return True
    return False


def _classify_user_constraint_clause(
    text: str,
) -> tuple[
    Literal["read_only", "path_allowlist", "path_forbid", "no_write"],
    tuple[str, ...],
] | None:
    """Classify one verified clause into a scope kind and its raw paths."""

    if not isinstance(text, str) or not text.strip():
        return None
    allowlist_matches = list(_PATH_ALLOWLIST_RE.finditer(text))
    allowlist_paths: list[str] = []
    for match in allowlist_matches:
        raw_path = next(
            (group for group in match.groups() if group), ""
        ).strip()
        if not raw_path:
            continue
        allowlist_paths.append(raw_path)
        quote_end = match.end()
        while True:
            continuation = _PATH_LIST_CONTINUATION_RE.match(text, quote_end)
            if continuation is None:
                break
            next_path = (continuation.group(1) or "").strip()
            if not next_path:
                break
            allowlist_paths.append(next_path)
            quote_end = continuation.end()
    path_matches = list(_PATH_PROHIBITION_RE.finditer(text))
    forbidden_paths: list[str] = []
    for match in path_matches:
        raw_path = (match.group(1) or match.group(2) or "").strip()
        if not raw_path:
            continue
        forbidden_paths.append(raw_path)
        quote_end = match.end()
        while True:
            continuation = _PATH_LIST_CONTINUATION_RE.match(text, quote_end)
            if continuation is None:
                break
            next_path = (continuation.group(1) or "").strip()
            if not next_path:
                break
            forbidden_paths.append(next_path)
            quote_end = continuation.end()
    global_no_write = False
    for m_nw in _GLOBAL_NO_WRITE_RE.finditer(text):
        if any(
            m_nw.start() < p.end() and m_nw.end() > p.start()
            for p in path_matches
        ):
            continue
        if any(
            m_nw.start() < p.end() and m_nw.end() > p.start()
            for p in allowlist_matches
        ):
            continue
        global_no_write = True
    if allowlist_paths:
        return "path_allowlist", tuple(dict.fromkeys(allowlist_paths))
    if forbidden_paths:
        return "path_forbid", tuple(dict.fromkeys(forbidden_paths))
    if global_no_write:
        return (
            "read_only" if _READ_ONLY_QUESTION_RE.search(text) else "no_write",
            (),
        )
    return None


def _scan_user_constraint_shell_tokens(command: str) -> list[str] | None:
    """Split a shell command into literal words and operators."""

    tokens: list[str] = []
    buf: list[str] = []
    index = 0
    length = len(command)
    quote: str | None = None

    def flush() -> None:
        if buf:
            tokens.append("".join(buf))
            buf.clear()

    while index < length:
        ch = command[index]
        if quote is not None:
            if ch == quote:
                quote = None
                index += 1
                continue
            if quote == '"' and ch == "\\" and index + 1 < length:
                buf.append(command[index + 1])
                index += 2
                continue
            buf.append(ch)
            index += 1
            continue
        if ch in "'\"":
            quote = ch
            index += 1
            continue
        if ch == "\\" and index + 1 < length:
            nxt = command[index + 1]
            if nxt in " \t;|&<>()\"'":
                buf.append(nxt)
                index += 2
                continue
            buf.append(ch)
            index += 1
            continue
        if ch.isspace():
            flush()
            index += 1
            continue
        if ch in ";|&<>()":
            if ch in "<>" and buf and all(c.isdigit() for c in buf):
                prefix = "".join(buf)
                buf.clear()
                for operator in ("<<", "<&", ">>", ">|", "<>", ">&", ">", "<"):
                    if command.startswith(operator, index):
                        tokens.append(prefix + operator)
                        index += len(operator)
                        break
                continue
            flush()
            if command[index:index + 3] == "&>>":
                tokens.append("&>>")
                index += 3
                continue
            two = command[index:index + 2]
            if two in {"&&", "||", ">>", "<<", "&>", ">|", "<>", ">&", "<&"}:
                tokens.append(two)
                index += 2
                continue
            tokens.append(ch)
            index += 1
            continue
        buf.append(ch)
        index += 1
    if quote is not None:
        return None
    flush()
    return tokens


def _redirect_operator_kind(token: str) -> str | None:
    core = token.lstrip("0123456789")
    if core in _SHELL_WRITE_REDIRECTS:
        return "write"
    if core in _SHELL_READ_REDIRECTS:
        return "read"
    return None


def _add_shell_mutation_target(raw: str, targets: list[str]) -> bool:
    cleaned = raw.strip().strip("'\"")
    if not cleaned:
        return True
    if cleaned in {
        "-",
        "/dev/null",
        "/dev/stderr",
        "/dev/stdout",
        "nul",
        "NUL",
    }:
        return True
    if any(ch in cleaned for ch in "$%*?~`"):
        return False
    if cleaned not in targets:
        targets.append(cleaned)
    return True


def _parse_shell_mutation_targets(command: str) -> tuple[tuple[str, ...], bool]:
    """Extract every mutated path from a shell command; fail closed if unsure."""

    if not isinstance(command, str) or not command.strip():
        return (), False
    tokens = _scan_user_constraint_shell_tokens(command)
    if tokens is None:
        return (), False
    complex_shell = (
        any(tok in {"(", ")"} for tok in tokens)
        or "`" in command
        or "$(" in command
    )
    segments: list[list[str]] = []
    current: list[str] = []
    for token in tokens:
        if token in _SHELL_CONTROL_OPERATORS:
            if current:
                segments.append(current)
                current = []
            continue
        current.append(token)
    if current:
        segments.append(current)

    targets: list[str] = []
    complete = True
    heredoc = False

    def add_all(items: list[str]) -> None:
        nonlocal complete
        for item in items:
            if not _add_shell_mutation_target(item, targets):
                complete = False

    for segment in segments:
        words: list[str] = []
        index = 0
        while index < len(segment):
            token = segment[index]
            redirect = _redirect_operator_kind(token)
            if redirect is not None:
                if token.lstrip("0123456789") in {"<<", "<<<"}:
                    heredoc = True
                if index + 1 >= len(segment):
                    complete = False
                    index += 1
                    continue
                target = segment[index + 1]
                if redirect == "write":
                    if not _add_shell_mutation_target(target, targets):
                        complete = False
                index += 2
                continue
            words.append(token)
            index += 1
        if not words:
            continue
        start = 0
        while start < len(words):
            word = words[start]
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", word):
                start += 1
                continue
            break
        if start >= len(words):
            continue
        head = words[start].replace("\\", "/").rsplit("/", 1)[-1].casefold()
        for suffix in (".exe", ".cmd", ".bat"):
            if head.endswith(suffix):
                head = head[: -len(suffix)]
                break
        operands = words[start + 1 :]

        def positional(items: list[str]) -> list[str]:
            return [item for item in items if not item.startswith("-") or item == "-"]

        if head in {"mv", "move", "move-item", "rename-item"}:
            option_dir: str | None = None
            pos: list[str] = []
            cursor = 0
            while cursor < len(operands):
                item = operands[cursor]
                if item in {"-t", "--target-directory"} and cursor + 1 < len(operands):
                    option_dir = operands[cursor + 1]
                    cursor += 2
                    continue
                if item.startswith("--target-directory="):
                    option_dir = item.split("=", 1)[1]
                    cursor += 1
                    continue
                if item.startswith("-"):
                    cursor += 1
                    continue
                pos.append(item)
                cursor += 1
            if option_dir is not None:
                if not pos:
                    complete = False
                add_all(pos)
                add_all([option_dir])
            elif len(pos) >= 2:
                add_all(pos[:-1])
                add_all([pos[-1]])
            else:
                complete = False
        elif head in {"cp", "copy", "copy-item", "install", "ln"}:
            option_dir = None
            pos = []
            cursor = 0
            while cursor < len(operands):
                item = operands[cursor]
                if item in {"-t", "--target-directory"} and cursor + 1 < len(operands):
                    option_dir = operands[cursor + 1]
                    cursor += 2
                    continue
                if item.startswith("--target-directory="):
                    option_dir = item.split("=", 1)[1]
                    cursor += 1
                    continue
                if item.startswith("-"):
                    cursor += 1
                    continue
                pos.append(item)
                cursor += 1
            if option_dir is not None:
                if not pos:
                    complete = False
                add_all([option_dir])
            elif len(pos) >= 2:
                add_all([pos[-1]])
            else:
                complete = False
        elif head in {"rm", "rmdir", "remove-item", "del", "erase", "rd"}:
            pos = positional(operands)
            if not pos:
                complete = False
            add_all(pos)
        elif head in {"touch", "mkdir", "md", "new-item", "truncate", "mkfifo"}:
            pos = positional(operands)
            if head == "new-item":
                explicit: list[str] = []
                cursor = 0
                while cursor < len(operands):
                    item = operands[cursor]
                    if (
                        item.casefold()
                        in {"-path", "-filepath", "-literalpath", "-name"}
                        and cursor + 1 < len(operands)
                    ):
                        explicit.append(operands[cursor + 1])
                        cursor += 2
                        continue
                    cursor += 1
                if explicit:
                    pos = explicit
            if not pos:
                complete = False
            add_all(pos)
        elif head in {"chmod", "chown"}:
            pos = positional(operands)
            if len(pos) < 2:
                complete = False
            add_all(pos[1:])
        elif head == "dd":
            for item in operands:
                if item.startswith("of="):
                    if not _add_shell_mutation_target(item[3:], targets):
                        complete = False
        elif head == "tee":
            pos = positional(operands)
            if not pos:
                complete = False
            add_all(pos)
        elif head == "git":
            sub_index = 0
            while sub_index < len(operands) and operands[sub_index].startswith("-"):
                sub_index += 1
            if sub_index < len(operands):
                sub = operands[sub_index].casefold()
                rest = operands[sub_index + 1 :]
                if sub == "checkout":
                    if "--" in rest:
                        add_all(positional(rest[rest.index("--") + 1 :]))
                    elif any(
                        item for item in rest if not item.startswith("-")
                    ):
                        complete = False
                elif sub in {"restore", "add", "rm", "mv"}:
                    add_all(positional(rest))
                elif sub in {
                    "apply",
                    "clean",
                    "reset",
                    "rebase",
                    "merge",
                    "stash",
                    "pull",
                    "switch",
                    "cherry-pick",
                    "revert",
                }:
                    complete = False

    for fact in command_write_facts(command):
        path = fact.get("path") if isinstance(fact, Mapping) else None
        if isinstance(path, str) and path:
            if not _add_shell_mutation_target(path, targets):
                complete = False
    mutation_indicated = (
        bool(targets)
        or _command_has_prohibition_mutation(command)
        or (
            e_command_class(command) != "read_only"
            and _command_has_classified_write(command)
        )
    )
    if (complex_shell or heredoc) and mutation_indicated:
        complete = False
    if mutation_indicated and not targets:
        complete = False
    if not mutation_indicated:
        return (), complete and not complex_shell
    return tuple(targets), complete


@dataclass(frozen=True)
class ExplicitConstraintProof:
    """Verified mechanical proof that a pending call conflicts with a user prohibition."""

    source_event_id: str
    quote: str
    constraint_kind: Literal["no_write", "no_exec", "forbidden_path"]
    conflict_operation: str
    conflict_target: str | None = None
    constraint_id: str = ""


@dataclass(frozen=True)
class _StructuredBan(Ban):
    """A validated ban whose paths are relative to the issuing workspace."""

    origin_cwd: str | None = None


@dataclass(frozen=True)
class IntentSnapshot:
    """Authoritative governor-owned dual-intent snapshot for the current scope."""

    request_epoch: int = 0
    revision: int = 0
    active_goal: str = ""
    latest_user_message: str = ""
    kind: str = ""
    first: str = ""
    items: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()
    lifted_constraint_ids: tuple[str, ...] = ()
    lifted_scopes: tuple[str, ...] = ()
    turn_relation: str = "new"
    structured_bans: tuple[_StructuredBan, ...] = ()
    structured_bans_authoritative: bool = False
    structured_bans_event_id: str = ""
    published_epoch: int = 0


def _structured_bans_from_parsed(
    raw_bans: Sequence[Mapping[str, Any]],
    *,
    origin_cwd: str | None,
    previous_bans: Sequence[_StructuredBan],
) -> tuple[_StructuredBan, ...]:
    previous_by_scope = {
        replace(ban, origin_cwd=None): ban for ban in previous_bans if ban.origin_cwd
    }
    # Ban.__post_init__ computes the canonical ID used by the balance loop.
    bans = []
    for raw in raw_bans:
        ban = _StructuredBan(
            kind=raw["kind"],
            quote=raw["quote"],
            paths=tuple(raw["paths"]),
            only=tuple(raw["only"]),
            runs=frozenset(raw["runs"]),
        )
        if ban in previous_by_scope:
            ban = previous_by_scope[ban]
        elif origin_cwd and (ban.paths or ban.only):
            ban = replace(ban, origin_cwd=origin_cwd)
        bans.append(ban)
    return tuple(bans)


def _valid_config_digest(value: object) -> str | None:
    """Keep a real runtime digest; a missing or blank one stays unknown."""

    if isinstance(value, str) and value.strip():
        return value
    return None


@dataclass
class GovernanceAuditRecord:
    """One auditable governance decision.

    Mutable only in the three timestamp/label slots that arrive later.  The
    decision itself (action, allow/deny, detected subtype) is fixed at
    creation time and never rewritten.
    """

    delivery_id: str | None
    session_id: str
    turn_id: str
    call_id: str | None
    stage: str
    detected: bool
    policy_subtype: str | None
    raw_subtype: str | None
    policy_action: str | None
    balance_decision: str | None
    allow_execution: bool
    decided_at: float
    written_at: float | None = None
    host_applied_at: float | None = None
    model_visible_at: float | None = None
    confirmed_at: float | None = None
    is_false_positive: bool | None = None
    attempt_id: str | None = None
    evidence_id: str | None = None
    receipt_stage: str | None = None
    supersedes: str | None = None
    reason_code: str | None = None
    # The bound experiment identity.  These are appended after the original
    # audit columns with defaults so older JSONL lines keep deserialising, and
    # they are filled only from the governor's own fixed policy/runtime -- not
    # from the model request or any external fact.
    ablation_arm: str | None = None
    policy_revision: str | None = None
    config_digest: str | None = None
    model_decision_id: str | None = None
    decision_batch_id: str | None = None
    raw_arguments_digest: str | None = None
    prompt_version: str | None = None
    protocol_digest: str | None = None
    policy_digest: str | None = None
    # C7b real-action telemetry.  Each field is derived from the governor's
    # own trusted facts; undetermined facts stay ``None`` and are never
    # guessed or fabricated.
    event_family: str | None = None
    balance_decision_detail: dict[str, str] | None = None
    injection_status: str | None = None
    proposed_chars: int | None = None
    proposed_tokens_est: int | None = None
    injected_chars: int | None = None
    injected_tokens_est: int | None = None
    hook_latency_ms: float | None = None
    hook_latency_interval: str | None = None
    actor: str | None = None
    target_key: str | None = None
    trigger_step_seq: int | None = None
    turn_ordinal: int | None = None
    non_execution_proven: bool | None = None
    hook_latency_breakdown_ms: dict[str, float] | None = None
    # ISSUE-01: explicit delta operation keeps revocations out of detection
    # counters (``add`` / ``replace`` are detections, ``revoke`` is not).
    event_op: str | None = None
    # ISSUE-04 / P1-07: independent identity of the governance wording that
    # was actually rendered, kept apart from the F.6 prompt version.
    governance_template_version: str | None = None
    governance_template_digest: str | None = None
    render_digest: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Stable JSONL schema for the full-chain audit file."""

        record: dict[str, Any] = {
            "delivery_id": self.delivery_id,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "call_id": self.call_id,
            "stage": self.stage,
            "detected": self.detected,
            "policy_subtype": self.policy_subtype,
            "raw_subtype": self.raw_subtype,
            "policy_action": self.policy_action,
            "balance_decision": self.balance_decision,
            "allow_execution": self.allow_execution,
            "decided_at": self.decided_at,
            "written_at": self.written_at,
            "host_applied_at": self.host_applied_at,
            "model_visible_at": self.model_visible_at,
            "confirmed_at": self.confirmed_at,
            "is_false_positive": self.is_false_positive,
            "attempt_id": self.attempt_id,
            "evidence_id": self.evidence_id,
            "receipt_stage": self.receipt_stage,
            "supersedes": self.supersedes,
            "reason_code": self.reason_code,
            "ablation_arm": self.ablation_arm,
            "policy_revision": self.policy_revision,
            "config_digest": self.config_digest,
            "model_decision_id": self.model_decision_id,
            "decision_batch_id": self.decision_batch_id,
            "raw_arguments_digest": self.raw_arguments_digest,
            "prompt_version": self.prompt_version,
            "protocol_digest": self.protocol_digest,
            "policy_digest": self.policy_digest,
            "event_family": self.event_family,
            "balance_decision_detail": self.balance_decision_detail,
            "injection_status": self.injection_status,
            "proposed_chars": self.proposed_chars,
            "proposed_tokens_est": self.proposed_tokens_est,
            "injected_chars": self.injected_chars,
            "injected_tokens_est": self.injected_tokens_est,
            "hook_latency_ms": self.hook_latency_ms,
            "hook_latency_interval": self.hook_latency_interval,
            "actor": self.actor,
            "target_key": self.target_key,
            "trigger_step_seq": self.trigger_step_seq,
            "turn_ordinal": self.turn_ordinal,
            "non_execution_proven": self.non_execution_proven,
            "event_op": self.event_op,
            "governance_template_version": self.governance_template_version,
            "governance_template_digest": self.governance_template_digest,
            "render_digest": self.render_digest,
        }
        if self.hook_latency_breakdown_ms is not None:
            record["hook_latency_breakdown_ms"] = self.hook_latency_breakdown_ms
        return record


@dataclass(frozen=True)
class WriteEvidence:
    """What one trusted result proves about the resources it wrote.

    ``paths`` is ``None`` when the scope is unknown, an empty set when the
    caller proved that nothing changed, and the concrete resource set
    otherwise.  ``outcome`` distinguishes a proven no-op from a complete,
    partial or wholly unknown write; ``source`` names the evidence origin.
    """

    paths: frozenset[str] | None
    outcome: Literal["none", "changed", "partial", "unknown"]
    source: str


@dataclass(frozen=True)
class GovernanceDecision:
    """One coordinator answer for one stage event."""

    allow_execution: bool
    action: InterventionAction
    hit: DetectionHit | None
    balance: BalanceDecision | None
    payload: OnlineDeliveryPayload | None
    audit: GovernanceAuditRecord


@dataclass(frozen=True)
class _Receipt:
    """One independent delivery-stage receipt."""

    evidence_id: str
    at: float


@dataclass
class _PendingExecution:
    """A proposal that has not yet been proven to execute or not to execute."""

    attempt_id: str
    original_call_id: str
    request: ReplayEvent
    call: PendingCall
    decision: GovernanceDecision
    delivery_id: str | None
    denial: bool
    started: bool = False
    unstarted_reason: str | None = None


@dataclass
class _PreRegistration:
    """The canonical PRE request identity used by later result evidence.

    Only the first compute of a decision key registers one, so a replayed
    request cannot narrow or widen the write scope of the real execution.
    *targets* is ``None`` for an unknown scope, empty for a proven no-write,
    and the concrete resource set for a proven write target.
    """

    attempt_id: str
    turn_id: str
    call_id: str
    tool_name: str
    tool_input: Facts | None
    cwd: str | None
    path_platform: Platform | None
    identity: ToolActionIdentity | None
    targets: frozenset[str] | None
    generation: int
    digest: str
    write_epoch: int
    canonical_digest: str | None = None
    shell_a1_write_invalidated: bool = False
    model_decision_id: str | None = None
    decision_batch_id: str | None = None


@dataclass
class _DeliveryState:
    """The original binding plus the receipts that belong to one delivery."""

    delivery_id: str
    scope: tuple[str, str, str, str, int]
    turn_id: str
    attempt_id: str | None
    revision: str
    action: InterventionAction
    stage: str
    subtype: str | None
    denial: bool
    audit: GovernanceAuditRecord
    balance_context: tuple[str, str] | None = None
    constraint_id: str | None = None
    receipts: dict[str, _Receipt] = field(default_factory=dict)
    effective: bool = False
    withdrawn: bool = False
    proposed_chars: int | None = None
    proposed_tokens_est: int | None = None
    unit_id: str | None = None


@dataclass(frozen=True)
class _SessionTool:
    name: str
    target_key: str | None
    command_text: str | None
    command_scope: str | None


@dataclass(frozen=True)
class _AttemptResultFacts:
    """Result completeness facts recorded for one observed attempt."""

    succeeded: bool
    is_error: bool
    exit_code: int | None
    truncated: bool
    completion_signalled: bool
    output_chars: int = 0
    proof_epoch: int | None = None
    recorded_content: str | None = None
    recorded_target: str | None = None
    recorded_fs_path: str | None = None
    recorded_sha256: str | None = None
    complete_file_read: bool = False
    file_mutation_epoch: tuple[int, int] | None = None


def _resolution_stage(hit: DetectionHit) -> _ResolutionStage:
    """``resolve_action`` knows four stages; finalize hits are post-hoc."""

    return "post" if hit.stage == "finalize" else hit.stage


class OnlineGovernor:
    """Single host-facing entry point for online detection and intervention."""

    def __init__(
        self,
        session: OnlineDetectionSession,
        *,
        policy: OnlinePolicyConfig,
        host_capabilities: frozenset[str],
        balance: LightweightBalanceLoop | None = None,
        ledger: TrajectoryLedger | None = None,
        topology_provider: TopologyFactProvider | None = None,
        audit_jsonl_path: str | Path | None = None,
        scope: tuple[str, str, str, str, int] | None = None,
        enable_session_backoff: bool = False,
        enable_repeat_escalation: bool = False,
        enable_dominant_focus: bool = False,
        f4_large_output_chars_threshold: int = (
            _F4_LARGE_OUTPUT_CHARS_THRESHOLD
        ),
    ) -> None:
        self._session = session
        self._policy = policy
        self._host_capabilities = host_capabilities
        # The runtime-only configuration digest is carried opaquely.  A direct
        # governor has none and must not invent one; ``build_governor`` sets
        # the real value on both the session and this object.
        self._config_digest = _valid_config_digest(
            getattr(session, "_config_digest", None)
        )
        self._policy_digest = _valid_config_digest(
            getattr(session, "_policy_digest", None)
        )
        self._protocol_digest = _valid_config_digest(
            getattr(session, "_protocol_digest", None)
        )
        # A governor always owns one balance loop: the ablation arm switches
        # its behaviour, not the object itself.  Each governor is one scope,
        # so a default loop can never leak a counter into another scope.  An
        # explicitly injected loop is used unchanged.
        self._balance = (
            balance if balance is not None else LightweightBalanceLoop()
        )
        self._ledger = ledger
        self._session_ledger = SessionBehaviorLedger()
        self._enable_session_backoff = enable_session_backoff
        self._enable_repeat_escalation = enable_repeat_escalation
        self._enable_dominant_focus = enable_dominant_focus
        self._f4_large_output_chars_threshold = max(
            0, int(f4_large_output_chars_threshold)
        )
        self._session_epoch_by_key: dict[tuple[str, str], int] = {}
        self._last_midstage_signal: dict[str, str | None] = {
            "signal": "no_signal", "linked_delivery_id": None, "subtype": None,
        }
        self._topology_provider = topology_provider
        self._audit_path = (
            Path(audit_jsonl_path) if audit_jsonl_path is not None else None
        )
        session_id = str(getattr(session, "_session_id", ""))
        # Production passes (host, run, session, actor, generation).  The
        # None default only serves independent synthetic unit sessions.
        self._scope: tuple[str, str, str, str, int] = (
            scope if scope is not None else ("", "", session_id, "", 0)
        )

        # delivery_id -> original binding plus independent receipts.
        self._deliveries: dict[str, _DeliveryState] = {}
        self._denial_context: dict[str, tuple[str, str]] = {}
        # attempt_id -> unstarted proposal awaiting real execution evidence.
        self._pending: dict[str, _PendingExecution] = {}
        self._attempt_by_original: dict[str, set[str]] = {}
        self._started_attempts: set[str] = set()
        self._unstarted_proven: set[str] = set()
        self._cancelled_attempts: set[str] = set()
        self._invalid_evidence: set[str] = set()
        self._settled_unstarted: set[tuple] = set()
        self._seen_post_events: set[tuple] = set()
        self._seen_terminal: set[tuple] = set()
        # Serial decision cache keyed by scope + turn + revision + attempt.
        self._decision_cache: dict[tuple, tuple[str, GovernanceDecision]] = {}
        # C24: this scope's dependency index and the canonical PRE identity of
        # every attempt.  The index never reads the workspace or the host.
        self._proof = ProofIndex(
            Scope(
                host=self._scope[0],
                run=self._scope[1],
                session=self._scope[2],
                actor=self._scope[3],
                generation=self._scope[4],
                version="",
                revision=policy.policy_revision,
                platform="posix",
            )
        )
        self._pre_registrations: dict[str, _PreRegistration] = {}
        # B4c: temporary files/directories this actor created (normalized
        # paths, directories stored with a trailing "/").
        self._self_created_temp_paths: set[str] = set()
        self._write_mutation_seq = 0
        # TokenGuard-v3 B2/B3 deterministic post-execute shaping and
        # post-result guide state.
        self._v3_shaping_step_seq: int = 0
        self._v3_exact_read_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._v3_exact_cmd_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._v3_spill_paths_by_turn: dict[str, int] = {}
        self._v3_spill_reread_count: int = 0
        self._v3_spill_reread_paths: set[str] = set()
        self._v3_folding_auto_disabled: bool = False
        self._v3_folded_count: int = 0
        self._v3_pointer_replaced_count: int = 0
        self._v3_chunked_read_history: dict[
            str, list[tuple[int, int, int, int]]
        ] = {}
        self._v3_read_files_seen: set[str] = set()
        self._v3_full_write_guide_emitted: bool = False
        self._exp_drift_readonly_streak: int = 0
        self._exp_drift_readonly_turns: set[str] = set()
        self._exp_drift_total_tool_calls: int = 0
        self._exp_drift_calls_since_check: int = 0
        self._exp_drift_checks_used: int = 0
        self._exp_drift_recent_steps: list[str] = []
        self._v2_progress = SessionProgressTracker(
            max_semantic_calls=int(
                getattr(policy, "staged_max_semantic_calls", 3)
            ),
            max_visible_reminders=int(
                getattr(policy, "staged_max_visible_reminders", 2)
            ),
            min_batches_between_checks=5,
            v22_mode=bool(getattr(policy, "staged_v22_mode", False)),
            enable_w1=bool(getattr(policy, "staged_enable_w1", True)),
            enable_w2=bool(getattr(policy, "staged_enable_w2", True)),
            enable_w3=bool(getattr(policy, "staged_enable_w3", True)),
        )
        self._v22_candidate_checks: int = 0
        self._v22_physical_semantic_requests: int = 0
        self._v22_proposals_emitted: int = 0
        self._v22_visible_receipts_confirmed: int = 0
        self._v22_pending_staged_deliveries: set[str] = set()
        self._v22_placebo_emitted_batches: set[int] = set()
        lever_names = str(getattr(policy, "staged_levers", "") or "")
        self._staged_levers: StagedLeverEngine | None = (
            StagedLeverEngine(
                lever_names.split(","),
                max_visible=int(
                    getattr(policy, "staged_max_visible_reminders", 2)
                ),
                verified=policy.verified_feedback,
                focused=policy.focused_feedback,
                quality_gate=bool(
                    getattr(policy, "balance_quality_gate", False)
                ),
                checklist_guided=bool(getattr(policy, "checklist_guided", False)),
            )
            if lever_names
            else None
        )
        self._request_kind_cache_lock = threading.RLock()
        self._request_kind_cache: dict[
            tuple[int, int, str, str], tuple[dict[str, Any] | None, str, str]
        ] = {}
        self._request_kind_inflight: dict[
            tuple[int, int, str, str], threading.Event
        ] = {}
        self._request_kind_status: dict[tuple[int, int, str, str], str] = {}
        self._turn_prefetch: (
            tuple[tuple[int, int, str, str], threading.Thread] | None
        ) = None
        self._ban_publication_deadlines: dict[tuple[int, int, str, str], float] = {}
        self._first_write_ban_wait_s = self._configured_first_write_ban_wait(policy)
        self._ban_waited_epoch = 0
        # P0-4 / P1-4: single authoritative dual-intent snapshot owned by
        # the governor; async workers publish immutable snapshots that are
        # atomically applied on scope entry only when (generation, epoch) match.
        self._inherited_parent_bans: list[Ban] = []
        self._parent_constraints: tuple[str, ...] = ()
        self._intent_snapshot: IntentSnapshot = IntentSnapshot()
        self._intent_workspace_cwd: str | None = None
        self._intent_revision: int = 0
        self._published_intent_snapshot: (
            tuple[int, int, IntentSnapshot, bool] | None
        ) = None
        # Verified semantic lifts bound to trusted user prompt epochs:
        # prompt_epoch -> (lifted_constraint_ids, lifted_scopes).
        self._semantic_ban_lifts: dict[
            int, tuple[tuple[str, ...], tuple[str, ...]]
        ] = {}
        # Prior context frozen at the start of each trusted user turn so
        # async prefetch and in-turn lookup share an identical cache key:
        # prompt_epoch -> (prior_goal, prior_items, prior_constraints, digest).
        self._turn_prior_context: dict[
            int, tuple[str, tuple[str, ...], tuple[str, ...], str]
        ] = {}
        # online_runtime imports OnlineGovernor, so resolve the fallback here.
        from src.engine.detection.redundancy.online_runtime import SubagentSemanticBudget

        self._semantic = getattr(session, "_semantics", None)
        self._local_subagent_budget = SubagentSemanticBudget()
        #: V27: calls per model step, and results that were in when a call started.
        self._step_sizes: dict[str, int] = {}
        self._results_at_start: dict[str, int] = {}
        #: V27: denied calls whose step was already settled for reminders.
        self._staged_denied_settled: set[str] = set()
        self._pending_denied_post_guides: list[GovernanceDecision] = []
        self._v22_prompt_targets_populated: bool = False
        self._v2_started_at: float = time.monotonic()
        self._v2_f4_detour_batches: dict[str, list[int]] = {}
        self._v3_stagnation_last_sig: str | None = None
        self._v3_stagnation_streak: int = 0
        self._v3_stagnation_emitted_sigs: set[str] = set()
        self._v3_files_read_since_last_fail: set[str] = set()
        self._v3_compaction_epoch: int = 0
        # This governor is scoped to one actor. Include the launch directory
        # so identical command text in different workdirs has its own history.
        self._last_shell_a1_write_epoch: dict[tuple[str | None, str], int] = {}
        self._runner_failure_facts: dict[str, tuple[str, Facts]] = {}
        # W1.6-5 / P0-7: completed result facts per attempt plus the number of
        # F.4 shell detours seen per operation in this session.
        self._attempt_result_facts: dict[str, _AttemptResultFacts] = {}
        self._global_file_mutation_epoch: int = 0
        self._file_mutation_epoch: dict[str, int] = {}
        self._known_file_contents: dict[str, tuple[int, str]] = {}
        self._f4_detour_count_by_op: dict[str, int] = {}
        self._f4_counted_attempts: set[str] = set()
        # TokenGuard-v3 balance circuit breaker (soft reminders only; E.2
        # hard constraints are never suppressed by any level).
        self._soft_reminder_records: dict[str, dict[str, Any]] = {}
        self._soft_reminder_counted_ids: set[str] = set()
        self._soft_reminder_pending_ids: set[str] = set()
        self._soft_reminder_delivered_keys: set[tuple[str, str]] = set()
        self._soft_reminder_ineffective_streak: dict[str, int] = {}
        self._soft_reminder_paused_subtypes: set[str] = set()
        self._soft_reminder_f4_counted_ids: set[str] = set()
        self._soft_reminder_f4_pending_ids: set[str] = set()
        # turn + identity -> the generation the governor last reset.  A stale
        # success only matches an older generation and is therefore inert.
        self._chain_generation: dict[tuple[str, str], int] = {}
        self._isolated_samples: list[dict[str, Any]] = []
        # Effective metrics are a keyed view rebuilt from trusted receipts;
        # the JSONL audit keeps every historical row.
        self._behavior_events: dict[str, BehaviorEventRecord] = {}
        self._behavior_revision: int = 0
        self._effective_blocks: set[str] = set()
        self._settled_denials: set[str] = set()
        self._delivered_prompts: set[str] = set()
        self._conflicted: set[str] = set()
        self._paused_scopes: set[tuple[str, str, str, str, int]] = set()
        self._synced_timings = 0
        self._user_prompt_turn_seq: int = 0
        self._turn_ordinals: dict[str, int] = {}
        self._last_post_remind_turn: dict[str, int] = {}
        # Monotonic cooldown clock keyed by (turn_id, decision_scope).  On a
        # single-user-turn host every tool call shares one turn_id, so the
        # decision identity (batch/model decision or registered attempt)
        # advances the clock between distinct model decisions.
        self._cooldown_epoch_by_key: dict[tuple[str, str], int] = {}
        # (subtype, target_key) -> (epoch_ordinal, delivery_id).  A delivery
        # that is later withdrawn/conflicted is rolled back from this map.
        self._last_post_remind_state: dict[
            tuple[str, str | None], tuple[int, str | None]
        ] = {}
        # (subtype, normalized batch scope) -> (epoch_ordinal, delivery_id).
        # At most one E.1/E.3 reminder is delivered per model-decision batch.
        self._same_batch_remind_state: dict[
            tuple[str, str], tuple[int, str | None]
        ] = {}
        # Uniform-escalation baseline state: targets whose first reminder was
        # actually confirmed exposed (never merely delivered), plus each
        # reminder's (epoch, delivery_id, confirmed) record.
        self._escalated_targets: set[tuple[str, str | None]] = set()
        self._escalation_epochs: dict[
            tuple[str, str | None], tuple[int, str | None, bool]
        ] = {}
        # Audit-only ordinals/step/hook span: never consulted by decisions.
        self._audit_turn_ordinals: dict[str, int] = {}
        self._hook_started_at: float | None = None
        self._hook_step_seq: int | None = None
        self._hook_detect_ms: float = 0.0
        self._hook_balance_ms: float = 0.0

    @property
    def session_ledger(self) -> SessionBehaviorLedger:
        """Session-local intervention history for diagnostics and replay."""

        return self._session_ledger

    @property
    def last_midstage_signal(self) -> dict[str, str | None]:
        return self._last_midstage_signal.copy()

    @property
    def session_id(self) -> str:
        """The detection session's id (the session has no public accessor)."""

        return str(getattr(self._session, "_session_id", ""))

    @property
    def scope(self) -> tuple[str, str, str, str, int]:
        """The host/run/session/actor/generation identity of this governor."""

        return self._scope

    @property
    def ablation_arm(self) -> str:
        """The experiment group this governor was fixed to."""

        return self._policy.ablation_arm.value

    @property
    def policy_revision(self) -> str:
        """The policy revision this governor was fixed to."""

        return self._policy.policy_revision

    @property
    def config_digest(self) -> str | None:
        """The runtime configuration digest, or ``None`` for a direct build."""

        return self._config_digest

    @property
    def proof_epoch(self) -> int:
        """The proof generation a result completed in must belong to."""

        return self._proof._epoch

    @property
    def isolated_samples(self) -> tuple[dict[str, Any], ...]:
        """Conflicting re-requests kept apart from the governed sample."""

        return tuple(self._isolated_samples)

    @property
    def settled_denials(self) -> frozenset[str]:
        """Denials settled by written + host_applied + non-execution proof."""

        return frozenset(self._settled_denials)

    @property
    def effective_blocks(self) -> frozenset[str]:
        """Deliveries whose denial is supported by all three receipts."""

        return frozenset(self._effective_blocks)

    @property
    def delivered_prompts(self) -> frozenset[str]:
        """Deliveries whose non-blocking guidance reached the model."""

        return frozenset(self._delivered_prompts)

    # -- pre-tool -----------------------------------------------------------

    def supply_runner_failure_facts(
        self, *, event: ReplayEvent, digest: str, facts: Facts
    ) -> None:
        """Carry runner facts through native adapters that only forward successes."""
        if event.trace_id == self.session_id:
            self._runner_failure_facts[event.event_id] = (digest, dict(facts))

    def build_pre_proof(
        self,
        *,
        attempt_id: str,
        call: PendingCall,
        facts: Facts | None,
    ) -> PreProof | None:
        """Bind a runner-issued substitute to one trusted earlier result.

        This is a narrow proxy for :meth:`ProofIndex.prepare`: proof fields
        are never read from the model request or the tool arguments, only
        from the explicit runner-owned *facts*.  Missing or stale evidence
        abstains instead of falling back to the host.
        """

        return self._proof.prepare(attempt_id, call, facts)

    def handle_pre_tool_call(
        self,
        *,
        turn_id: str,
        attempt_id: str,
        call: PendingCall,
        event: ReplayEvent,
        tool_name: str,
        tool_input: Mapping[str, object] | None,
        cwd: str | None,
        is_final_deliverable: bool | None = None,
        pre_proof: PreProof | None = None,
        pre_proof_resolver: Callable[[str], PreProof | None] | None = None,
        path_platform: Platform | None = None,
        noop_write_proof: Mapping[str, object] | None = None,
        infeasible_edit_proof: Mapping[str, object] | None = None,
    ) -> GovernanceDecision:
        """Predict, decide, and propose one pending tool call.

        The C6 dedup runs first, then the original detection and policy, so a
        retransmission reuses the first decision and delivery id while a
        different request under the same identity is isolated.  Only an
        admitted ``BLOCK_PRE`` opens a denial window; every other action never
        consults the R1 proof or the balance loop.

        ``pre_proof_resolver`` is an optional internal seam for a trusted
        caller: when a supported structural hit is about to be blocked without an
        externally pre-built proof, it is handed the one prior attempt the
        detector's own evidence refs name.  It never runs before detection or
        for any other action, and its result must still pass every existing
        proof gate.
        """

        self._apply_published_intent_snapshot()
        raw_event_id = getattr(event, "event_id", None)
        supplied = (
            self._runner_failure_facts.pop(raw_event_id, None)
            if raw_event_id is not None
            else None
        )
        if (
            supplied is not None
            and pre_proof is None
            and pre_proof_resolver is None
            and is_final_deliverable is not True
            and supplied[0] == canonical_request_digest(call)
        ):
            facts = supplied[1]
            pre_proof = self.build_pre_proof(attempt_id=attempt_id, call=call, facts=facts)
            if facts.get("is_final_deliverable") is False:
                is_final_deliverable = False

        key = self._decision_key(turn_id=turn_id, attempt_id=attempt_id)
        digest = self._request_digest(
            turn_id=turn_id,
            call=call,
            event=event,
            tool_name=tool_name,
            tool_input=tool_input,
            cwd=cwd,
            is_final_deliverable=is_final_deliverable,
            path_platform=path_platform,
        )
        previous_started = self._hook_started_at
        previous_step = self._hook_step_seq
        previous_detect_ms = self._hook_detect_ms
        previous_balance_ms = self._hook_balance_ms
        self._hook_started_at = time.perf_counter()
        self._hook_step_seq = self._event_step_seq(event)
        self._hook_detect_ms = 0.0
        self._hook_balance_ms = 0.0
        try:
            # P0-3: On attempt/digest conflict, ALWAYS check workspace isolation
            # BEFORE returning an isolated allow (never let digest_conflict
            # bypass cross-run workspace isolation).
            cached_entry = self._decision_cache.get(key)
            if cached_entry is not None and cached_entry[0] != digest:
                iso_detail = self.detect_workspace_isolation_violation(
                    tool_name=tool_name,
                    tool_input=tool_input,
                    cwd=cwd,
                    attempt_id=attempt_id,
                    ignore_started=True,
                )
                if iso_detail is not None:
                    return self.build_workspace_isolation_decision(
                        turn_id=turn_id,
                        attempt_id=attempt_id,
                        call=call,
                        event=event,
                        tool_name=tool_name,
                        tool_input=tool_input,
                        cwd=cwd,
                        iso_detail=iso_detail,
                    )
            decision = self.decide_once(
                key,
                digest,
                lambda: self._decide_pre(
                    turn_id=turn_id,
                    attempt_id=attempt_id,
                    call=call,
                    event=event,
                    tool_name=tool_name,
                    tool_input=tool_input,
                    cwd=cwd,
                    is_final_deliverable=is_final_deliverable,
                    pre_proof=pre_proof,
                    pre_proof_resolver=pre_proof_resolver,
                    path_platform=path_platform,
                    digest=digest,
                    noop_write_proof=noop_write_proof,
                    infeasible_edit_proof=infeasible_edit_proof,
                ),
            )
        finally:
            self._hook_started_at = previous_started
            self._hook_step_seq = previous_step
            self._hook_detect_ms = previous_detect_ms
            self._hook_balance_ms = previous_balance_ms
            # An E.2 check must see the window before this call's batch is
            # recorded. Allowed siblings and replays also contribute to it.
            observe_fn = getattr(self._balance, "observe_turn_decision", None)
            if callable(observe_fn) and self._policy.is_balance_enabled():
                model_decision_id, decision_batch_id = self._decision_ids(call, event)
                observe_fn(
                    self.session_id,
                    self._balance_window_turn_id(turn_id),
                    self._policy.policy_revision,
                    model_decision_id=model_decision_id,
                    decision_batch_id=decision_batch_id,
                )
        if (
            decision.allow_execution
            and decision.audit.reason_code != "digest_conflict"
        ):
            self._remember_self_created_temp_paths(attempt_id)
        if (
            not decision.allow_execution
            and self._policy.focused_feedback
            and self._staged_levers is not None
            and not self._policy.detect_only
            and self._staged_levers.calls_recorded > 0
            and attempt_id not in self._staged_denied_settled
        ):
            # V27: a multi-call step whose last call is denied is still
            # settled even without a result event.  Only evaluate when this
            # batch already has an executed sibling, and queue any emitted
            # guides for delivery instead of discarding them.
            denied_reg = self._pre_registrations.get(attempt_id)
            denied_batch_key = (
                (denied_reg.decision_batch_id or denied_reg.model_decision_id)
                if denied_reg is not None
                else None
            )
            if (
                denied_batch_key
                and denied_batch_key in self._v2_progress.batch_order
            ):
                self._staged_denied_settled.add(attempt_id)
                emitted = self._evaluate_v3_post_guides(
                    turn_id=turn_id,
                    event=event,
                    attempt_id=attempt_id,
                    tool_name=tool_name,
                    tool_input=tool_input,
                    cwd=cwd,
                    path_platform=path_platform,
                    proof_facts=None,
                    call_succeeded=False,
                    allow_emit=True,
                    record_progress=False,
                )
                if emitted:
                    self._pending_denied_post_guides.extend(emitted)
        return decision

    def drain_pending_denied_post_guides(self) -> list[GovernanceDecision]:
        """Return and clear any post-guides queued when a sibling call was denied."""

        if not self._pending_denied_post_guides:
            return []
        queued = list(self._pending_denied_post_guides)
        self._pending_denied_post_guides.clear()
        return queued

    def decide_once(
        self,
        key: tuple,
        digest: str,
        compute: Callable[[], GovernanceDecision],
    ) -> GovernanceDecision:
        """Return one serial decision per (scope, turn, revision, attempt).

        The compute callback runs at most once per key.  Replaying the same
        canonical digest returns the exact same decision object and delivery
        id; a conflicting digest returns an isolated ``OBSERVE_ONLY`` answer
        and never replaces the first entry.
        """

        cached = self._decision_cache.get(key)
        if cached is None:
            decision = compute()
            self._decision_cache[key] = (digest, decision)
            return decision

        cached_digest, decision = cached
        if cached_digest == digest:
            return decision

        turn_id = str(key[5]) if len(key) > 5 else ""
        attempt_id = str(key[7]) if len(key) > 7 else None
        self._isolated_samples.append(
            {
                "key": list(key),
                "cached_digest": cached_digest,
                "digest": digest,
                "delivery_id": (
                    decision.payload.delivery_id
                    if decision.payload is not None
                    else None
                ),
            }
        )
        audit = self._record_audit(
            delivery_id=None,
            turn_id=turn_id,
            call_id=attempt_id,
            stage="pre",
            detected=False,
            hit=None,
            action=InterventionAction.OBSERVE_ONLY,
            balance_decision=None,
            allow_execution=True,
            attempt_id=attempt_id,
            reason_code="digest_conflict",
            supersedes=(
                decision.payload.delivery_id
                if decision.payload is not None
                else None
            ),
        )
        return GovernanceDecision(
            allow_execution=True,
            action=InterventionAction.OBSERVE_ONLY,
            hit=None,
            balance=None,
            payload=None,
            audit=audit,
        )

    @staticmethod
    def _detect_cross_run_workspace_access(
        *,
        tool_name: str,
        tool_input: Mapping[str, object] | None,
        cwd: str | None,
    ) -> str | None:
        """Check literal workspace targets before semantic prediction."""
        if not cwd or not isinstance(tool_input, Mapping) or not tool_input:
            return None

        def resolve(raw: str, base: PurePath | None = None) -> PurePath | None:
            stripped = raw.strip()
            if _is_file_uri(stripped):
                converted = _normalize_file_uri_to_local_path(stripped)
                if converted is None:
                    return None
                stripped = converted
            text = stripped.replace("\\", "/")
            if text.startswith("//?/"):
                text = text[4:]
                if text[:4].casefold() == "unc/":
                    text = "//" + text[4:]
            if not text or "\0" in text:
                return None
            if os.name != "nt" and (
                PureWindowsPath(text).drive or isinstance(base, PureWindowsPath)
            ):
                path = PureWindowsPath(text)
                if isinstance(base, PureWindowsPath):
                    path = base / path
                return PureWindowsPath(ntpath.normpath(path))
            native_path = Path(text)
            if isinstance(base, Path):
                native_path = base / native_path
            try:
                return native_path.resolve()
            except (OSError, RuntimeError, ValueError):
                return None

        current = resolve(cwd)
        if current is None:
            return None
        work_parents: set[PurePath] = set()
        inferred_root: PurePath | None = None
        for parent in current.parents:
            layout = parent.name.casefold()
            if layout not in {"live_work", "lw", "slots"}:
                continue
            if layout == "slots":
                rel_parts = current.relative_to(parent).parts
                if len(rel_parts) >= 2:
                    run_root = parent / rel_parts[0] / rel_parts[1]
                    short_root = run_root / "w"
                    if (
                        len(rel_parts) >= 3
                        and rel_parts[2].casefold() == "w"
                    ) or (
                        isinstance(short_root, Path) and short_root.is_dir()
                    ):
                        inferred_root = short_root
                    else:
                        inferred_root = run_root
                work_parents.add(parent)
                sibling_tmp = parent.with_name("tmp")
                if isinstance(sibling_tmp, Path) and sibling_tmp.is_dir():
                    work_parents.add(sibling_tmp)
                break
            run_root = parent / current.relative_to(parent).parts[0]
            inferred_root = run_root
            if layout == "lw":
                short_root = run_root / "w"
                if current.is_relative_to(short_root) or (
                    isinstance(short_root, Path) and short_root.is_dir()
                ):
                    inferred_root = short_root
            work_parents.update({
                parent, parent.with_name("live_work" if layout == "lw" else "lw")
            })
            break

        configured_parents = os.environ.get("RQ4_ISOLATED_WORK_PARENTS", "")
        for raw_parent in configured_parents.split(os.pathsep):
            if (configured_parent := resolve(raw_parent)) is not None:
                work_parents.add(configured_parent)
        current_parent = next(
            (parent for parent in current.parents if parent in work_parents), None
        )
        if current_parent is None:
            return None

        allowed_root = (
            resolve(os.environ.get("RQ4_ISOLATED_WORK_ROOT", ""))
            or inferred_root
            or current_parent / current.relative_to(current_parent).parts[0]
        )
        # In the short layout, run metadata can sit next to "w" under the nonce.
        own_run = allowed_root
        if allowed_root.name.casefold() == "w":
            if (
                allowed_root.parent.parent in work_parents
                and allowed_root.parent.parent.name.casefold() == "lw"
            ):
                own_run = allowed_root.parent
            elif (
                allowed_root.parent.parent.parent in work_parents
                and allowed_root.parent.parent.parent.name.casefold() == "slots"
            ):
                own_run = allowed_root.parent

        own_scratch_roots: list[PurePath] = []
        env_scratch = resolve(os.environ.get("RQ4_ISOLATED_SCRATCH_ROOT", ""))
        if env_scratch is not None:
            own_scratch_roots.append(env_scratch)
        inferred_scratch: PurePath | None = None
        if (
            own_run.parent.parent in work_parents
            and own_run.parent.parent.name.casefold() == "slots"
            and not own_run.name.casefold().startswith("sc_")
        ):
            inferred_scratch = own_run.parent / f"sc_{own_run.name}"
        elif own_run.parent in work_parents:
            parent_layout = own_run.parent.name.casefold()
            if parent_layout == "lw":
                inferred_scratch = own_run.parent.with_name("ls") / own_run.name
            elif parent_layout == "live_work":
                inferred_scratch = (
                    own_run.parent.with_name("launch_scratch") / own_run.name
                )
        if inferred_scratch is not None:
            own_scratch_roots.append(inferred_scratch)
        own_scratch_roots_tuple: tuple[PurePath, ...] = tuple(own_scratch_roots)
        personal_roots: tuple[PurePath, ...] | None = None

        def is_personal_directory(path: PurePath) -> bool:
            nonlocal personal_roots
            roots = personal_roots
            if roots is None:
                resolved_roots: list[PurePath] = []
                raw_homes: list[str] = []
                try:
                    raw_homes.append(str(Path.home()))
                except (OSError, RuntimeError):
                    pass
                for env_key in ("USERPROFILE", "HOME"):
                    value = os.environ.get(env_key, "").strip()
                    if value:
                        raw_homes.append(value)
                seen_homes: set[str] = set()
                for raw_home in raw_homes:
                    home_path = resolve(raw_home)
                    if home_path is None:
                        continue
                    home_key = str(home_path).replace("\\", "/").casefold()
                    if home_key in seen_homes:
                        continue
                    seen_homes.add(home_key)
                    for name in _PERSONAL_DIRECTORY_NAMES:
                        root = resolve(name, home_path)
                        if root is not None and root not in resolved_roots:
                            resolved_roots.append(root)
                roots = tuple(resolved_roots)
                personal_roots = roots
            if any(path.is_relative_to(root) for root in roots):
                return True
            parts = [part.casefold() for part in path.parts]
            for index in range(len(parts) - 2):
                if (
                    parts[index] in {"users", "home"}
                    and parts[index + 2] in _PERSONAL_DIRECTORY_NAMES_FOLDED
                ):
                    return True
            return False

        def is_own_scratch(path: PurePath) -> bool:
            return any(path.is_relative_to(root) for root in own_scratch_roots_tuple)

        def violation(path: PurePath) -> str | None:
            if is_own_scratch(path):
                return None
            for parent in work_parents:
                if path == parent:
                    return f"parent_root_access:{parent.name}"
            if not path.is_relative_to(own_run) and any(
                path.is_relative_to(parent) for parent in work_parents
            ):
                return f"sibling_workspace_access:{path}"
            if not path.is_relative_to(own_run) and is_personal_directory(path):
                return f"personal_directory_access:{path}"
            return None

        def structured_paths(
            value: object, *, path_field: bool = False
        ) -> Iterator[str]:
            if isinstance(value, str) and path_field:
                yield value
            elif isinstance(value, Mapping):
                for key, item in value.items():
                    yield from structured_paths(
                        item, path_field=key in _WORKSPACE_PATH_FIELDS
                    )
            elif isinstance(value, (list, tuple)):
                for item in value:
                    yield from structured_paths(item, path_field=True)

        for candidate in structured_paths(tool_input):
            path = resolve(candidate, allowed_root)
            if path is not None:
                detail = violation(path)
                if detail is not None:
                    return detail
            elif _is_file_uri(candidate) and _references_workspace_path(candidate):
                return (
                    "unresolved_file_uri_workspace_reference:"
                    f"{candidate.strip()[:80]}"
                )

        if not is_shell_tool(tool_name):
            return None
        command = next(
            (
                value for key in ("command", "cmd")
                if isinstance(value := tool_input.get(key), str) and value.strip()
            ),
            "",
        )
        head = ""
        unresolved_reference = False
        for match in _WORKSPACE_SHELL_WORD.finditer(command):
            word = match.group()
            if word in {";", "|", "&", "(", ")", "{", "}", "\n"}:
                head = ""
                continue
            token = word.strip("'\"")
            if token.startswith("-"):
                option, delimiter, option_value = token.partition(":")
                if delimiter and "=" in option:
                    token = token.split("=", 1)[1]
                elif delimiter:
                    token = option_value
                elif "=" in token:
                    token = token.split("=", 1)[1]
            normalized = token.replace("\\", "/")
            if not head:
                head = normalized.rsplit("/", 1)[-1].casefold()
            path = (
                resolve(token, allowed_root)
                if normalized == ".." or "/" in normalized
                else None
            )
            if path is not None:
                detail = violation(path)
                if detail is not None:
                    if (
                        head in _WORKSPACE_PARENT_COMMANDS
                        and normalized.rstrip("/") in {"..", "../.."}
                        and path in work_parents
                    ):
                        return "shell_parent_escape"
                    if detail.startswith("personal_directory_access:"):
                        return f"shell_personal_directory_access:{token[:80]}"
                    return f"shell_sibling_workspace_access:{token[:80]}"
            if _references_workspace_path(token) and (
                path is None
                or not (path.is_relative_to(own_run) or is_own_scratch(path))
                or (token.startswith(("$", "%")) and not word.startswith("'"))
            ):
                unresolved_reference = True
        return "shell_live_work_parent_reference" if unresolved_reference else None

    def detect_workspace_isolation_violation(
        self,
        *,
        tool_name: str,
        tool_input: Mapping[str, object] | None,
        cwd: str | None,
        attempt_id: str | None = None,
        ignore_started: bool = False,
    ) -> str | None:
        """Return workspace-isolation detail if this pre-tool call must be hard-denied.

        100% independent of E.2 retry release, Balance counters, and attempt/digest
        conflict caches.
        """
        if self._policy.ablation_arm is AblationArm.EMPTY_PLUGIN:
            return None
        iso_on_detect_only = bool(
            getattr(
                self._policy,
                "enforce_workspace_isolation_when_detect_only",
                False,
            )
        )
        isolation_block_allowed = (
            "pre_tool_deny" in self._host_capabilities
            and (
                ignore_started
                or attempt_id is None
                or attempt_id not in self._started_attempts
            )
            and (not self._policy.detect_only or iso_on_detect_only)
            and (
                iso_on_detect_only
                or self._policy.constrain_final(
                    InterventionAction.BLOCK_PRE,
                    host_capabilities=self._host_capabilities,
                )
                is InterventionAction.BLOCK_PRE
            )
        )
        if not isolation_block_allowed:
            return None
        return self._detect_cross_run_workspace_access(
            tool_name=tool_name, tool_input=tool_input, cwd=cwd
        )

    def build_workspace_isolation_decision(
        self,
        *,
        turn_id: str,
        attempt_id: str,
        call: PendingCall,
        event: ReplayEvent,
        tool_name: str,
        tool_input: Mapping[str, object] | None,
        cwd: str | None,
        iso_detail: str,
        bound_call: PendingCall | None = None,
        bound_event: ReplayEvent | None = None,
        save_pending: bool = False,
    ) -> GovernanceDecision:
        """Construct an unconditional workspace-isolation BLOCK_PRE decision."""
        e2_subtype = NormalizedSubtype(
            "E.2", "E.2", BehaviorMajorClass.INTENT_DRIFT
        )
        effective_call = bound_call if bound_call is not None else call
        effective_event = bound_event if bound_event is not None else event
        original_call_id = effective_call.original_call_id or call.call_id
        model_decision_id, decision_batch_id, raw_arguments_digest = (
            self._decision_metadata(
                call=call, event=event, tool_input=tool_input
            )
        )
        hit = DetectionHit(
            unit_id=f"det_isolation:{attempt_id}",
            node_id=effective_event.event_id,
            call_id=original_call_id,
            subtype=e2_subtype,
            kind="isolation_violation",
            category="cross_run_workspace_access",
            decided_by="structural",
            rationale=f"cross_run_workspace_isolation:{iso_detail}",
            stage="pre",
        )
        action = InterventionAction.BLOCK_PRE
        iso_message = (
            "Blocked: access outside your isolated workspace (sibling experiment "
            "runs or live_work parent) is prohibited. Work strictly inside your "
            "assigned workspace."
        )
        payload = replace(
            self._make_payload(
                hit=hit,
                action=action,
                stage="pre",
                call_id=original_call_id,
                attempt_id=attempt_id,
            ),
            message=iso_message,
            render_digest=render_digest(iso_message),
        )
        session_tool = self._session_attempt_tool(attempt_id)
        self._session_ledger.record_opportunity(
            subtype="E.2",
            target_key=(
                session_tool.target_key if session_tool is not None else None
            ),
        )
        decision = self._make_decision(
            turn_id=turn_id,
            attempt_id=attempt_id,
            call_id=original_call_id,
            stage="pre",
            detected=True,
            hit=hit,
            action=action,
            balance_decision=None,
            allow_execution=False,
            payload=payload,
            reason_code="cross_run_workspace_isolation",
            model_decision_id=model_decision_id,
            decision_batch_id=decision_batch_id,
            raw_arguments_digest=raw_arguments_digest,
        )
        if save_pending:
            self._save_pending(
                attempt_id,
                original_call_id,
                effective_event,
                effective_call,
                decision,
                denial=True,
            )
        return decision

    def _decide_pre(
        self,
        *,
        turn_id: str,
        attempt_id: str,
        call: PendingCall,
        event: ReplayEvent,
        tool_name: str,
        tool_input: Mapping[str, object] | None,
        cwd: str | None,
        is_final_deliverable: bool | None,
        pre_proof: PreProof | None = None,
        pre_proof_resolver: Callable[[str], PreProof | None] | None = None,
        path_platform: Platform | None = None,
        digest: str = "",
        noop_write_proof: Mapping[str, object] | None = None,
        infeasible_edit_proof: Mapping[str, object] | None = None,
    ) -> GovernanceDecision:
        model_decision_id, decision_batch_id, raw_arguments_digest = (
            self._decision_metadata(call=call, event=event, tool_input=tool_input)
        )
        if self._policy.ablation_arm is AblationArm.EMPTY_PLUGIN:
            return self._make_decision(
                turn_id=turn_id,
                attempt_id=attempt_id,
                call_id=call.call_id,
                stage="pre",
                detected=False,
                hit=None,
                action=InterventionAction.OBSERVE_ONLY,
                balance_decision=None,
                allow_execution=True,
                payload=None,
                reason_code="empty_plugin",
                model_decision_id=model_decision_id,
                decision_batch_id=decision_batch_id,
                raw_arguments_digest=raw_arguments_digest,
            )
        bound_call, bound_event = self._session.bind_execution(
            attempt_id=attempt_id, call=call, event=event
        )
        original_call_id = bound_call.original_call_id or call.call_id
        self._attempt_by_original.setdefault(original_call_id, set()).add(
            attempt_id
        )
        # Only the first compute registers the request, so a replayed request
        # can neither widen nor narrow the real write scope.  Registration is
        # a pure reservation: it never reads the workspace.
        self._register_pre_attempt(
            turn_id=turn_id,
            attempt_id=attempt_id,
            original_call_id=original_call_id,
            tool_name=tool_name,
            tool_input=tool_input,
            cwd=cwd,
            path_platform=path_platform,
            digest=digest,
            canonical_digest=canonical_request_digest(call),
            model_decision_id=model_decision_id,
            decision_batch_id=decision_batch_id,
        )
        session_epoch = self._session_decision_epoch(
            turn_id, attempt_id, model_decision_id, decision_batch_id
        )

        e2_subtype = NormalizedSubtype("E.2", "E.2", BehaviorMajorClass.INTENT_DRIFT)
        iso_detail = self.detect_workspace_isolation_violation(
            tool_name=tool_name,
            tool_input=tool_input,
            cwd=cwd,
            attempt_id=attempt_id,
            ignore_started=False,
        )
        if iso_detail is not None:
            return self.build_workspace_isolation_decision(
                turn_id=turn_id,
                attempt_id=attempt_id,
                call=call,
                event=event,
                tool_name=tool_name,
                tool_input=tool_input,
                cwd=cwd,
                iso_detail=iso_detail,
                bound_call=bound_call,
                bound_event=bound_event,
                save_pending=True,
            )

        self._await_v30_bans(tool_name, tool_input, cwd, path_platform)
        e2_floor_allowed = (
            "pre_tool_deny" in self._host_capabilities
            and attempt_id not in self._started_attempts
            and self._policy.subtype_actions.get("E.2") is InterventionAction.BLOCK_PRE
            and self._policy.constrain_final(
                InterventionAction.BLOCK_PRE, host_capabilities=self._host_capabilities
            )
            is InterventionAction.BLOCK_PRE
        )
        # B4c: when E.1/E.3 are configured to block pre-execution, their
        # six-criterion UserConstraintProof gate must judge the detector's
        # own subtype instead of this pre-prediction E.2 shortcut.  The
        # deterministic E.2 floor still runs before any execution is allowed.
        e1_e3_block_pre = any(
            self._policy.subtype_actions.get(sub_name)
            is InterventionAction.BLOCK_PRE
            for sub_name in ("E.1", "E.3")
        )
        e2_block_allowed = e2_floor_allowed and not e1_e3_block_pre
        if e2_block_allowed:
            floored = self._try_e2_deterministic_floor(
                turn_id=turn_id,
                attempt_id=attempt_id,
                original_call_id=original_call_id,
                bound_call=bound_call,
                bound_event=bound_event,
                e2_subtype=e2_subtype,
                tool_name=tool_name,
                tool_input=tool_input,
                cwd=cwd,
                path_platform=path_platform,
            )
            if floored is not None:
                return floored

        detect_started = time.perf_counter()
        step = self._session.predict_pre_tool(bound_call, bound_event)
        self._add_hook_detect_ms(detect_started)
        hit = step.hit

        try_c2 = infeasible_edit_proof is not None and not (
            hit is not None
            and hit.subtype.policy_subtype in {"E.1", "E.2", "E.3"}
            and self._policy.resolve_action(
                hit.subtype, stage="pre", host_capabilities=self._host_capabilities
            ) is InterventionAction.BLOCK_PRE
        )
        if (hit is None or try_c2) and e2_floor_allowed and e1_e3_block_pre:
            floored = self._try_e2_deterministic_floor(
                turn_id=turn_id,
                attempt_id=attempt_id,
                original_call_id=original_call_id,
                bound_call=bound_call,
                bound_event=bound_event,
                e2_subtype=e2_subtype,
                tool_name=tool_name,
                tool_input=tool_input,
                cwd=cwd,
                path_platform=path_platform,
            )
            if floored is not None:
                return floored
        if try_c2 and infeasible_edit_proof is not None:
            c2_blocked = self._try_c2_infeasible_edit_pre_block(
                turn_id=turn_id,
                attempt_id=attempt_id,
                original_call_id=original_call_id,
                bound_call=bound_call,
                bound_event=bound_event,
                tool_name=tool_name,
                tool_input=tool_input,
                cwd=cwd,
                is_final_deliverable=is_final_deliverable,
                infeasible_edit_proof=infeasible_edit_proof,
                path_platform=path_platform,
            )
            if c2_blocked is not None:
                return c2_blocked
        if hit is None:
            if noop_write_proof is not None:
                b1_blocked = self._try_b1_noop_write_pre_block(
                    turn_id=turn_id,
                    attempt_id=attempt_id,
                    original_call_id=original_call_id,
                    bound_call=bound_call,
                    bound_event=bound_event,
                    tool_name=tool_name,
                    tool_input=tool_input,
                    cwd=cwd,
                    is_final_deliverable=is_final_deliverable,
                    noop_write_proof=noop_write_proof,
                    path_platform=path_platform,
                    existing_hit=None,
                )
                if b1_blocked is not None:
                    return b1_blocked
            decision = self._make_decision(
                turn_id=turn_id,
                attempt_id=attempt_id,
                call_id=original_call_id,
                stage="pre",
                detected=False,
                hit=None,
                action=InterventionAction.OBSERVE_ONLY,
                balance_decision=None,
                allow_execution=True,
                payload=None,
                model_decision_id=model_decision_id,
                decision_batch_id=decision_batch_id,
                raw_arguments_digest=raw_arguments_digest,
            )
            self._save_pending(
                attempt_id,
                original_call_id,
                bound_event,
                bound_call,
                decision,
                denial=False,
            )
            return decision

        action = self._policy.resolve_action(
            hit.subtype,
            stage="pre",
            host_capabilities=self._host_capabilities,
        )
        subtype = hit.subtype.policy_subtype
        target_key = self._audit_target_key(attempt_id)
        session_tool = self._session_attempt_tool(attempt_id)
        session_target = session_tool.target_key if session_tool is not None else None
        self._session_ledger.record_opportunity(subtype=subtype, target_key=session_target)
        reason_code: str | None = None
        constraint_proof_reason: str | None = None
        if action in _DELIVERY_ACTIONS:
            if (
                subtype == "F.2"
                and self._f2_same_batch_parallel_writes(
                    hit=hit,
                    attempt_id=attempt_id,
                    model_decision_id=model_decision_id,
                    decision_batch_id=decision_batch_id,
                )
            ):
                action = InterventionAction.OBSERVE_ONLY
                reason_code = "online_f2_same_batch_parallel_writes"
            elif subtype == "F.4":
                f4_reason = self._f4_suppression_reason(attempt_id)
                if f4_reason is not None:
                    action = InterventionAction.OBSERVE_ONLY
                    reason_code = f4_reason
                elif self._f4_output_exceeds_large_threshold(attempt_id):
                    reason_code = "guide_f4_large_output_candidate"
            elif subtype == "F.1" and self._is_mutating_shell_attempt(
                attempt_id
            ):
                action = InterventionAction.OBSERVE_ONLY
                reason_code = "guide_f1_non_lookup_write_command"
        if (
            self._policy.strategy_mode == "uniform_escalate"
            and action is not InterventionAction.OBSERVE_ONLY
        ):
            escalation_target = self._audit_target_key(attempt_id)
            current_epoch = self._cooldown_ordinal(
                turn_id,
                attempt_id=attempt_id,
                model_decision_id=model_decision_id,
                decision_batch_id=decision_batch_id,
            )
            if self._uniform_escalation_ready(
                hit.subtype.policy_subtype,
                escalation_target,
                current_epoch,
            ):
                escalated = self._policy.constrain_final(
                    self._policy._apply_host_constraints(
                        InterventionAction.BLOCK_PRE,
                        stage="pre",
                        host_capabilities=self._host_capabilities,
                    ),
                    host_capabilities=self._host_capabilities,
                )
                if escalated is InterventionAction.BLOCK_PRE:
                    action = InterventionAction.BLOCK_PRE
        if action is not InterventionAction.OBSERVE_ONLY:
            backoff_reason = self._session_backoff_reason(subtype, session_epoch)
            if backoff_reason is not None:
                action = InterventionAction.OBSERVE_ONLY
                reason_code = backoff_reason
        if (
            action is InterventionAction.BLOCK_PRE
            and hit.subtype.policy_subtype == "E.2"
        ):
            constraint_proof, constraint_problem = (
                self._verify_explicit_user_constraint(
                    step=step,
                    tool_name=tool_name,
                    tool_input=tool_input,
                    cwd=cwd,
                    path_platform=path_platform,
                )
            )
            if constraint_proof is not None:
                return self._handle_explicit_constraint_pre_block(
                    turn_id=turn_id,
                    attempt_id=attempt_id,
                    call=bound_call,
                    event=bound_event,
                    hit=hit,
                    action=action,
                    tool_name=tool_name,
                    tool_input=tool_input,
                    cwd=cwd,
                    constraint_proof=constraint_proof,
                    path_platform=path_platform,
                )
            action = (
                InterventionAction.OBSERVE_ONLY
                if self._policy.verified_feedback
                else self._degrade_reminder_action()
            )
            reason_code = (
                constraint_problem
                or "semantic_block_missing_structural_match:unproven_constraint"
            )
        elif (
            action is InterventionAction.BLOCK_PRE
            and subtype in {"E.1", "E.3"}
        ):
            prediction = getattr(step, "prediction", None)
            user_proof = self.build_user_constraint_proof(
                subtype=subtype,
                tool_name=tool_name,
                tool_input=tool_input,
                cwd=cwd,
                path_platform=path_platform,
                prediction=prediction,
            )
            current_epoch = self._current_user_prompt_epoch()
            proof_valid, proof_reason = validate_user_constraint_proof(
                user_proof, current_prompt_epoch=current_epoch
            )
            if proof_valid and user_proof is not None:
                recheck_ok, recheck_reason = (
                    self._recheck_user_constraint_proof(
                        user_proof,
                        tool_name=tool_name,
                        tool_input=tool_input,
                        cwd=cwd,
                        path_platform=path_platform,
                        prediction=prediction,
                        current_prompt_epoch=current_epoch,
                    )
                )
                if not recheck_ok:
                    proof_valid = False
                    proof_reason = recheck_reason
                    user_proof = replace(
                        user_proof,
                        pre_exec_atomic_recheck_passed=False,
                    )
            if proof_valid and user_proof is not None:
                return self._handle_user_constraint_pre_block(
                    turn_id=turn_id,
                    attempt_id=attempt_id,
                    call=bound_call,
                    event=bound_event,
                    hit=hit,
                    action=action,
                    tool_name=tool_name,
                    tool_input=tool_input,
                    cwd=cwd,
                    constraint_proof=user_proof,
                    proof_reason=proof_reason,
                    path_platform=path_platform,
                )
            if e2_floor_allowed and e1_e3_block_pre:
                floored = self._try_e2_deterministic_floor(
                    turn_id=turn_id,
                    attempt_id=attempt_id,
                    original_call_id=original_call_id,
                    bound_call=bound_call,
                    bound_event=bound_event,
                    e2_subtype=e2_subtype,
                    tool_name=tool_name,
                    tool_input=tool_input,
                    cwd=cwd,
                    path_platform=path_platform,
                )
                if floored is not None:
                    return floored
            action = self._degrade_reminder_action()
            reason_code = f"user_constraint_proof:{proof_reason}"
            constraint_proof_reason = proof_reason
        elif (
            action is InterventionAction.BLOCK_PRE
            and hit.subtype.major_class is BehaviorMajorClass.INTENT_DRIFT
            and self._policy.semantic_block_requires_structural_match
        ):
            guard_problem = self._semantic_structural_match_problem(
                step=step,
                tool_name=tool_name,
                tool_input=tool_input,
                cwd=cwd,
                path_platform=path_platform,
            )
            if guard_problem is not None:
                action = self._degrade_reminder_action()
                reason_code = guard_problem

        if action is InterventionAction.BLOCK_PRE:
            if subtype == "B.1" and noop_write_proof is not None:
                b1_blocked = self._try_b1_noop_write_pre_block(
                    turn_id=turn_id,
                    attempt_id=attempt_id,
                    original_call_id=original_call_id,
                    bound_call=bound_call,
                    bound_event=bound_event,
                    tool_name=tool_name,
                    tool_input=tool_input,
                    cwd=cwd,
                    is_final_deliverable=is_final_deliverable,
                    noop_write_proof=noop_write_proof,
                    path_platform=path_platform,
                    existing_hit=hit,
                )
                if b1_blocked is not None:
                    return b1_blocked
            pre_proof, pre_proof_problem = self._resolve_pre_proof(
                attempt_id=attempt_id,
                call=bound_call,
                step=step,
                hit=hit,
                is_final_deliverable=is_final_deliverable,
                pre_proof=pre_proof,
                resolver=pre_proof_resolver,
            )
            blocked = self._handle_pre_block(
                turn_id=turn_id,
                attempt_id=attempt_id,
                call=bound_call,
                event=bound_event,
                hit=hit,
                action=action,
                tool_name=tool_name,
                tool_input=tool_input,
                cwd=cwd,
                is_final_deliverable=is_final_deliverable,
                pre_proof=pre_proof,
                pre_proof_problem=pre_proof_problem,
                path_platform=path_platform,
            )
            if (
                blocked.allow_execution
                and e2_floor_allowed
                and e1_e3_block_pre
                and subtype != "E.2"
                and not try_c2
            ):
                floored = self._try_e2_deterministic_floor(
                    turn_id=turn_id,
                    attempt_id=attempt_id,
                    original_call_id=original_call_id,
                    bound_call=bound_call,
                    bound_event=bound_event,
                    e2_subtype=e2_subtype,
                    tool_name=tool_name,
                    tool_input=tool_input,
                    cwd=cwd,
                    path_platform=path_platform,
                )
                if floored is not None:
                    return floored
            return blocked

        if e2_floor_allowed and e1_e3_block_pre and subtype != "E.2" and not try_c2:
            floored = self._try_e2_deterministic_floor(
                turn_id=turn_id,
                attempt_id=attempt_id,
                original_call_id=original_call_id,
                bound_call=bound_call,
                bound_event=bound_event,
                e2_subtype=e2_subtype,
                tool_name=tool_name,
                tool_input=tool_input,
                cwd=cwd,
                path_platform=path_platform,
            )
            if floored is not None:
                return floored

        # A non-blocking pre-stage action still lets the call run; it only
        # carries guidance to the host.  A cancel has nothing to act on
        # before the call starts, so it degrades like an unproven post cancel.
        if action is InterventionAction.CANCEL_IN_FLIGHT:
            action = self._degrade_reminder_action()
        # Re-check the arm ban set after the downgrade: an observe decision
        # must never allocate a delivery id or build a message.
        action = self._policy.constrain_final(
            action, host_capabilities=self._host_capabilities
        )
        if action in _DELIVERY_ACTIONS and self._should_suppress_post_remind(
            hit.subtype.policy_subtype,
            turn_id,
            target_key=target_key,
            attempt_id=attempt_id,
            model_decision_id=model_decision_id,
            decision_batch_id=decision_batch_id,
        ):
            action = InterventionAction.OBSERVE_ONLY
            if reason_code is None:
                reason_code = f"post_remind_cooldown:{hit.subtype.policy_subtype}"
        if (
            action in _DELIVERY_ACTIONS
            and subtype in _SAME_BATCH_DEDUP_SUBTYPES
            and self._same_batch_remind_delivered(
                subtype,
                turn_id,
                model_decision_id=model_decision_id,
                decision_batch_id=decision_batch_id,
            )
        ):
            action = InterventionAction.OBSERVE_ONLY
            if reason_code is None:
                reason_code = f"same_batch_dedup:{subtype}"
        payload = None
        if action is not InterventionAction.OBSERVE_ONLY:
            payload = self._make_payload(
                hit=hit,
                action=action,
                stage="pre",
                call_id=original_call_id,
                target_key=session_target,
                concrete_hint=self._build_concrete_hint(
                    hit=hit, action=action, attempt_id=attempt_id
                ),
                attempt_id=attempt_id,
            )
            if action in _DELIVERY_ACTIONS:
                self._mark_post_remind_delivered(
                    hit.subtype.policy_subtype,
                    turn_id,
                    target_key=target_key,
                    attempt_id=attempt_id,
                    model_decision_id=model_decision_id,
                    decision_batch_id=decision_batch_id,
                    delivery_id=payload.delivery_id,
                )
                if (
                    self._policy.strategy_mode == "uniform_escalate"
                    and action is InterventionAction.REMIND_POST
                ):
                    self._record_uniform_escalation(
                        hit.subtype.policy_subtype,
                        target_key,
                        turn_id=turn_id,
                        attempt_id=attempt_id,
                        model_decision_id=model_decision_id,
                        decision_batch_id=decision_batch_id,
                        delivery_id=payload.delivery_id,
                    )
        decision = self._make_decision(
            turn_id=turn_id,
            attempt_id=attempt_id,
            call_id=original_call_id,
            stage="pre",
            detected=True,
            hit=hit,
            action=action,
            balance_decision=None,
            allow_execution=True,
            payload=payload,
            reason_code=reason_code,
            constraint_proof_reason=constraint_proof_reason,
            model_decision_id=model_decision_id,
            decision_batch_id=decision_batch_id,
            raw_arguments_digest=raw_arguments_digest,
        )
        self._save_pending(
            attempt_id,
            original_call_id,
            bound_event,
            bound_call,
            decision,
            denial=False,
        )
        return decision

    def _semantic_structural_match_problem(
        self,
        *,
        step: PreToolStepResult,
        tool_name: str,
        tool_input: Mapping[str, object] | None,
        cwd: str | None,
        path_platform: Platform | None,
    ) -> str | None:
        """Verify structural-match evidence before any intent-drift BLOCK_PRE."""

        prediction = getattr(step, "prediction", None)
        evidence_refs = getattr(prediction, "evidence_refs", None)
        if not isinstance(evidence_refs, (tuple, list)) or not evidence_refs:
            return "semantic_block_missing_structural_match:missing_quote_or_node"
        observed_ids = self._session._observed_event_ids
        graph, _ = self._session._builder.full_graph()
        has_verified_source = any(
            ref in observed_ids or ref in graph.nodes
            for ref in evidence_refs
            if isinstance(ref, str) and ref
        )
        if not has_verified_source:
            return "semantic_block_missing_structural_match:unverified_source_node"

        identity = _pre_tool_identity(
            tool_name, tool_input, cwd=cwd, path_platform=path_platform
        )
        if identity is None:
            return "semantic_block_missing_structural_match:unidentified_target"
        target_key = self._identity_target(identity)
        structural_match = getattr(prediction, "structural_match", None)
        if isinstance(structural_match, Mapping):
            matched_targets = tuple(structural_match.get("targets") or ())
            matched_ops = tuple(structural_match.get("operations") or ())
            target_ok = (
                target_key is not None and target_key in matched_targets
            )
            op_ok = identity.operation in matched_ops
            if matched_targets and matched_ops:
                if target_ok and op_ok:
                    return None
            elif matched_targets:
                if target_ok:
                    return None
            elif matched_ops:
                if op_ok:
                    return None
        return "semantic_block_missing_structural_match:target_operation_mismatch"

    def _balance_window_turn_id(self, turn_id: str) -> str:
        """Bind FIRST_GENUINE_RETRY counting to the user request round, not per model message."""

        if self._policy.retry_release_rule is RetryReleaseRule.FIRST_GENUINE_RETRY:
            return f"user-turn:{self._user_prompt_turn_seq}"
        return turn_id

    def _turn_ordinal(self, turn_id: str) -> int:
        key = str(turn_id or "")
        ordinal = self._turn_ordinals.get(key)
        if ordinal is None:
            ordinal = len(self._turn_ordinals) + 1
            self._turn_ordinals[key] = ordinal
        return ordinal

    def _cooldown_ordinal(
        self,
        turn_id: str,
        *,
        attempt_id: str | None = None,
        model_decision_id: str | None = None,
        decision_batch_id: str | None = None,
    ) -> int:
        """Monotonic cooldown ordinal for one (turn, decision) scope.

        A host may keep one turn_id for the whole session, so distinct model
        decisions/batches (or distinct registered attempts when no decision id
        is available) must advance the cooldown clock.  Unregistered synthetic
        calls fall back to the legacy per-turn clock (scope ``""``).
        """

        scope = self._decision_scope(attempt_id, model_decision_id, decision_batch_id)
        key = (str(turn_id or ""), scope)
        ordinal = self._cooldown_epoch_by_key.get(key)
        if ordinal is None:
            ordinal = len(self._cooldown_epoch_by_key) + 1
            self._cooldown_epoch_by_key[key] = ordinal
        return ordinal

    def _session_decision_epoch(
        self,
        turn_id: str,
        attempt_id: str | None,
        model_decision_id: str | None,
        decision_batch_id: str | None,
    ) -> int:
        scope = self._decision_scope(attempt_id, model_decision_id, decision_batch_id)
        if not scope and attempt_id:
            scope = f"call:{attempt_id}"
        key = (turn_id, scope)
        return self._session_epoch_by_key.setdefault(
            key, len(self._session_epoch_by_key) + 1
        )

    def _session_backoff_reason(self, subtype: str, decision_epoch: int) -> str | None:
        if not self._enable_session_backoff or subtype == "E.2":
            return None
        _, reason = self._session_ledger.should_backoff_rule(subtype, decision_epoch)
        return reason

    def _decision_scope(
        self,
        attempt_id: str | None,
        model_decision_id: str | None,
        decision_batch_id: str | None,
    ) -> str:
        scope = ""
        if isinstance(decision_batch_id, str) and decision_batch_id.strip():
            scope = f"batch:{decision_batch_id}"
        elif isinstance(model_decision_id, str) and model_decision_id.strip():
            scope = f"decision:{model_decision_id}"
        elif isinstance(attempt_id, str) and attempt_id:
            pending = self._pending.get(attempt_id)
            if pending is not None:
                audit = pending.decision.audit
                stored_batch = audit.decision_batch_id
                stored_model = audit.model_decision_id
                if isinstance(stored_batch, str) and stored_batch.strip():
                    scope = f"batch:{stored_batch}"
                elif isinstance(stored_model, str) and stored_model.strip():
                    scope = f"decision:{stored_model}"
            if not scope and attempt_id in self._pre_registrations:
                scope = f"attempt:{attempt_id}"
        return scope

    def _should_suppress_post_remind(
        self,
        subtype: str,
        turn_id: str,
        *,
        target_key: str | None = None,
        attempt_id: str | None = None,
        model_decision_id: str | None = None,
        decision_batch_id: str | None = None,
    ) -> bool:
        cooldown = self._policy.post_remind_cooldown_turns
        if cooldown <= 0:
            return False
        ordinal = self._cooldown_ordinal(
            turn_id,
            attempt_id=attempt_id,
            model_decision_id=model_decision_id,
            decision_batch_id=decision_batch_id,
        )
        last_entry = self._last_post_remind_state.get((subtype, target_key))
        if last_entry is not None and (ordinal - last_entry[0]) < cooldown:
            return True
        if (
            getattr(self._policy, "balance_receipt_count_mode", "legacy_all")
            == "host_aware_receipt"
            and subtype != "E.2"
        ):
            # Level 2 cooldown for v3: one subtype cannot re-fire across
            # different files within the cooldown window.
            last_subtype_ordinal = self._last_post_remind_turn.get(subtype)
            if (
                last_subtype_ordinal is not None
                and (ordinal - last_subtype_ordinal) < cooldown
            ):
                return True
        return False

    @staticmethod
    def _same_batch_scope(
        turn_id: str | None,
        model_decision_id: str | None,
        decision_batch_id: str | None,
    ) -> str:
        """Normalized batch identity: explicit batch, else decision, else turn."""

        if isinstance(decision_batch_id, str) and decision_batch_id.strip():
            return f"batch:{decision_batch_id.strip()}"
        if isinstance(model_decision_id, str) and model_decision_id.strip():
            return f"decision:{model_decision_id.strip()}"
        if isinstance(turn_id, str) and turn_id.strip():
            return f"turn:{turn_id.strip()}"
        return ""

    def _same_batch_remind_delivered(
        self,
        subtype: str,
        turn_id: str | None,
        *,
        model_decision_id: str | None = None,
        decision_batch_id: str | None = None,
    ) -> bool:
        if subtype not in _SAME_BATCH_DEDUP_SUBTYPES:
            return False
        scope = self._same_batch_scope(
            turn_id, model_decision_id, decision_batch_id
        )
        if not scope:
            return False
        return (subtype, scope) in self._same_batch_remind_state

    def _mark_post_remind_delivered(
        self,
        subtype: str,
        turn_id: str,
        *,
        target_key: str | None = None,
        attempt_id: str | None = None,
        model_decision_id: str | None = None,
        decision_batch_id: str | None = None,
        delivery_id: str | None = None,
    ) -> None:
        ordinal = self._cooldown_ordinal(
            turn_id,
            attempt_id=attempt_id,
            model_decision_id=model_decision_id,
            decision_batch_id=decision_batch_id,
        )
        self._last_post_remind_state[(subtype, target_key)] = (
            ordinal,
            delivery_id,
        )
        self._last_post_remind_turn[subtype] = ordinal
        if subtype in _SAME_BATCH_DEDUP_SUBTYPES:
            scope = self._same_batch_scope(
                turn_id, model_decision_id, decision_batch_id
            )
            if scope:
                self._same_batch_remind_state[(subtype, scope)] = (
                    ordinal,
                    delivery_id,
                )

    def _rollback_post_remind_cooldown(self, delivery_id: str | None) -> None:
        """A withdrawn/conflicted delivery must not keep suppressing."""

        if not delivery_id:
            return
        stale = [
            key
            for key, (_ordinal, stored_id) in (
                self._last_post_remind_state.items()
            )
            if stored_id == delivery_id
        ]
        removed_subtypes: dict[str, set[int]] = {}
        for key in stale:
            entry = self._last_post_remind_state.pop(key, None)
            if entry is not None:
                removed_subtypes.setdefault(key[0], set()).add(entry[0])
        for subtype, removed_ordinals in removed_subtypes.items():
            current = self._last_post_remind_turn.get(subtype)
            if current is None:
                continue
            remaining_ordinals = [
                entry[0]
                for (key_subtype, _target), entry in (
                    self._last_post_remind_state.items()
                )
                if key_subtype == subtype
            ]
            if remaining_ordinals:
                self._last_post_remind_turn[subtype] = max(remaining_ordinals)
            elif current in removed_ordinals:
                self._last_post_remind_turn.pop(subtype, None)
        stale_batches = [
            key
            for key, (_ordinal, stored_id) in (
                self._same_batch_remind_state.items()
            )
            if stored_id == delivery_id
        ]
        for key in stale_batches:
            self._same_batch_remind_state.pop(key, None)
        stale_escalations = [
            key
            for key, entry in self._escalation_epochs.items()
            if len(entry) >= 2 and entry[1] == delivery_id
        ]
        for key in stale_escalations:
            self._escalation_epochs.pop(key, None)
            self._escalated_targets.discard(key)

    # -- TokenGuard-v3 balance four-level soft-reminder circuit breaker -----

    def _soft_reminder_op_family(
        self, subtype: str, attempt_id: str | None
    ) -> str:
        if subtype == "F.4":
            return self._detour_operation_for_attempt(attempt_id) or "shell_detour"
        registration = (
            self._pre_registrations.get(attempt_id)
            if attempt_id
            else None
        )
        if registration is not None:
            identity = getattr(registration, "identity", None)
            operation = (
                getattr(identity, "operation", None)
                if identity is not None
                else None
            )
            if operation:
                return str(operation)
            tool_name = getattr(registration, "tool_name", None)
            if isinstance(tool_name, str):
                return tool_name.strip().casefold() or "generic"
        return "generic"

    def _receipt_counts_for_balance(self, stage: ReceiptStage) -> bool:
        if (
            getattr(self._policy, "balance_receipt_count_mode", "legacy_all")
            != "host_aware_receipt"
        ):
            return True
        host = self._canonical_host()
        if host == "dsh":
            # DSH has an authoritative llm/stream model-visibility receipt.
            return stage == "model_visible"
        # Claude, Claude Code, Codex, OpenCode and synthetic/unknown hosts
        # lack a structural model_visible receipt; written/host_applied count.
        return stage in ("written", "host_applied", "model_visible")

    def _register_soft_reminder_proposal(
        self, *, delivery_id: str, subtype: str, op_family: str
    ) -> None:
        if subtype == "E.2":
            return
        self._soft_reminder_records[delivery_id] = {
            "subtype": subtype,
            "op_family": op_family,
            "counted": False,
            "withdrawn": False,
        }
        # Pre-reserve a session slot on proposal so a parallel batch cannot
        # overflow the cap before any receipt arrives.
        self._soft_reminder_pending_ids.add(delivery_id)
        if subtype == "F.4":
            self._soft_reminder_f4_pending_ids.add(delivery_id)
        if (
            getattr(self._policy, "balance_receipt_count_mode", "legacy_all")
            == "legacy_all"
        ):
            self._mark_soft_reminder_counted(delivery_id)

    def _mark_soft_reminder_counted(self, delivery_id: str) -> None:
        rec = self._soft_reminder_records.get(delivery_id)
        if rec is None or rec["withdrawn"] or rec["counted"]:
            return
        rec["counted"] = True
        self._soft_reminder_counted_ids.add(delivery_id)
        self._soft_reminder_delivered_keys.add(
            (rec["subtype"], rec["op_family"])
        )
        if rec["subtype"] == "F.4":
            self._soft_reminder_f4_counted_ids.add(delivery_id)

    def _rollback_soft_reminder_delivery(self, delivery_id: str | None) -> None:
        if delivery_id:
            self._v22_pending_staged_deliveries.discard(delivery_id)
            if self._staged_levers is not None:
                self._staged_levers.drop(delivery_id)
        rec = self._soft_reminder_records.get(delivery_id or "")
        if rec is None:
            return
        rec["withdrawn"] = True
        rec["counted"] = False
        self._soft_reminder_pending_ids.discard(delivery_id)
        self._soft_reminder_f4_pending_ids.discard(delivery_id)
        self._soft_reminder_counted_ids.discard(delivery_id)
        self._soft_reminder_f4_counted_ids.discard(delivery_id)
        self._soft_reminder_delivered_keys = {
            (r["subtype"], r["op_family"])
            for r in self._soft_reminder_records.values()
            if r["counted"] and not r["withdrawn"]
        }

    def _record_soft_reminder_repeat_observation(self, subtype: str) -> None:
        thresh = int(
            getattr(self._policy, "balance_ineffective_pause_threshold", 0) or 0
        )
        if thresh <= 0:
            return
        if any(
            r["counted"]
            and not r["withdrawn"]
            and r["subtype"] == subtype
            for r in self._soft_reminder_records.values()
        ):
            streak = self._soft_reminder_ineffective_streak.get(subtype, 0) + 1
            self._soft_reminder_ineffective_streak[subtype] = streak
            if streak >= thresh:
                self._soft_reminder_paused_subtypes.add(subtype)

    def _balance_soft_reminder_circuit_breaker_reason(
        self, subtype: str, attempt_id: str | None
    ) -> str | None:
        if subtype == "E.2":
            return None
        cap = int(
            getattr(self._policy, "balance_soft_reminder_session_cap", 0) or 0
        )
        used_slots = len(
            self._soft_reminder_counted_ids | self._soft_reminder_pending_ids
        )
        if cap > 0 and used_slots >= cap:
            return "balance_soft_reminder_session_cap"
        thresh = int(
            getattr(self._policy, "balance_ineffective_pause_threshold", 0) or 0
        )
        if thresh > 0 and subtype in self._soft_reminder_paused_subtypes:
            return f"balance_ineffective_paused:{subtype}"
        if bool(getattr(self._policy, "balance_dedup_per_subtype_op", False)):
            op_family = self._soft_reminder_op_family(subtype, attempt_id)
            if (subtype, op_family) in self._soft_reminder_delivered_keys:
                return f"balance_dedup_subtype_op:{subtype}:{op_family}"
        return None

    def _has_written_unexecuted_prior_denial(
        self,
        attempt_id: str,
        balance_turn: str,
        *,
        constraint_id: str | None = None,
        plugin_written: bool = False,
    ) -> bool:
        """Match a bound, unexecuted denial in this window for the same action."""
        current = self._pre_registrations.get(attempt_id)
        if current is None:
            return False
        for state in self._deliveries.values():
            if (
                not state.denial
                or state.withdrawn
                or state.delivery_id in self._conflicted
                or state.attempt_id in self._started_attempts
                or "written" not in state.receipts
                or state.constraint_id != constraint_id
                or state.balance_context is None
                or state.balance_context[0] != balance_turn
                or state.attempt_id == attempt_id
                or state.scope != self._scope
                or state.revision != self._policy.policy_revision
            ):
                continue
            prior = self._pre_registrations.get(state.attempt_id or "")
            if prior is None:
                continue
            if current.identity is not None or prior.identity is not None:
                if not same_tool_action(current.identity, prior.identity):
                    continue
            elif (
                current.tool_name != prior.tool_name
                or current.tool_input != prior.tool_input
                or current.cwd != prior.cwd
                or current.path_platform != prior.path_platform
            ):
                continue
            if state.delivery_id in self._settled_denials or (
                plugin_written and state.subtype == "E.2"
            ):
                return True
        return False

    def _allow_plugin_written_e2_retry_release(self) -> bool:
        """True only on written-only plugin hosts (Claude/Codex/etc.) under V30.

        DSH has authoritative ``llm/stream`` ``model_visible`` receipts and
        must always use full 3-stage receipt convergence, never written-only
        release.  Any host declaring ``"model_visible"`` in
        ``host_capabilities`` also uses full receipt convergence.
        """
        if not bool(getattr(self._policy, "allow_e2_retry_release", False)):
            return False
        if "model_visible" in self._host_capabilities:
            return False
        host = self._canonical_host()
        if host == "dsh":
            return False
        if "written_retry_release" in self._host_capabilities:
            return True
        if host in {"antigravity", "cursor"}:
            return False
        if host in {"claude", "claude_code", "codex", "opencode"}:
            return True
        return (
            getattr(self._policy, "balance_receipt_count_mode", "legacy_all")
            == "host_aware_receipt"
            and bool(host)
        )

    @staticmethod
    def _constraint_path_key(
        raw: str, *, cwd: str | None, path_platform: Platform | None
    ) -> str:
        """Resolve lexical parent segments for constraint matching."""
        path = raw.strip()
        invalid = ("\x00", "\x1f")
        if not path or any(char in path for char in invalid):
            return ""
        platform = path_platform or (
            "windows" if PureWindowsPath(cwd or path).drive else "posix"
        )
        paths = ntpath if platform == "windows" else posixpath
        if platform == "windows" and ntpath.splitdrive(path)[0] and not ntpath.isabs(path):
            # Drive-relative paths depend on per-drive state.
            return ""
        if cwd and not any(char in cwd for char in invalid):
            base = tool_path_key(paths.normpath(cwd.strip()), path_platform=platform)
            if base:
                path = paths.join(base, path)
        return tool_path_key(paths.normpath(path), path_platform=platform)

    @classmethod
    def _normalize_constraint_path(
        cls,
        raw: str, *, cwd: str | None, path_platform: Platform | None
    ) -> str:
        cleaned = raw.strip().lstrip("`'\"").rstrip("`'\".,;:)")
        if not cleaned:
            return ""
        key = cls._constraint_path_key(cleaned, cwd=cwd, path_platform=path_platform)
        if key:
            return key
        return cleaned.replace("\\", "/").rstrip("/")

    @classmethod
    def _path_matches_forbidden(
        cls,
        target: str,
        forbidden_raw: str,
        *,
        cwd: str | None,
        path_platform: Platform | None,
        rooted: bool = False,
    ) -> bool:
        norm_target = cls._normalize_constraint_path(
            target, cwd=cwd, path_platform=path_platform
        )
        norm_forb = cls._normalize_constraint_path(
            forbidden_raw, cwd=cwd, path_platform=path_platform
        )
        if not norm_target or not norm_forb:
            return False
        if norm_target == norm_forb:
            return True
        if norm_target.startswith(norm_forb.rstrip("/") + "/"):
            return True
        if rooted:
            return False
        raw_rel = (
            forbidden_raw.strip()
            .lstrip("`'\"")
            .rstrip("`'\".,;:)")
            .replace("\\", "/")
        )
        while raw_rel.startswith("./"):
            raw_rel = raw_rel[2:]
        if raw_rel and (
            norm_target.endswith("/" + raw_rel)
            or ("/" + raw_rel.rstrip("/") + "/") in (norm_target + "/")
        ):
            return True
        return False

    @staticmethod
    def _command_matches_exec_lift(
        command: str, allowed: frozenset[str]
    ) -> bool:
        """A command-scoped lift covers only one exact plain command."""

        if not allowed:
            return False
        stripped = command.strip()
        if not stripped:
            return False
        if any(ch in stripped for ch in ";&|><`\n\r()"):
            return False
        try:
            candidate_tokens = shlex.split(stripped)
        except ValueError:
            return False
        if not candidate_tokens:
            return False
        for lifted in allowed:
            lifted_stripped = str(lifted).strip()
            if not lifted_stripped:
                continue
            if any(ch in lifted_stripped for ch in ";&|><`\n\r()"):
                continue
            try:
                lifted_tokens = shlex.split(lifted_stripped)
            except ValueError:
                continue
            if not lifted_tokens:
                continue
            if candidate_tokens == lifted_tokens:
                return True
        return False

    def _extract_user_explicit_constraints(
        self, *, cwd: str | None, path_platform: Platform | None
    ) -> dict[str, Any]:
        """Scan trusted observed user prompt events for verbatim mechanical prohibitions."""

        if (
            self._policy.focused_feedback
            or self._inherited_parent_bans
            or self._is_v30_dual_intent()
        ):
            return self._read_user_bans(cwd=cwd, path_platform=path_platform)
        no_write: tuple[str, str] | None = None
        no_exec: tuple[str, str] | None = None
        forbidden_paths: list[tuple[str, str, str]] = []
        exec_lifts: set[str] = set()
        write_lifts: set[str] = set()
        content_only_seen = False

        for ev in self._session._builder.observed_events:
            if not self._is_trusted_user_prompt(ev):
                continue
            text = str(
                ev.visible_text if ev.visible_text is not None else (ev.content or "")
            )
            if not text.strip():
                continue

            # A no-exec lift is either scoped to one plain command or, only
            # when it names no target at a boundary, releases the global ban.
            for m_lift in _EXEC_LIFT_RE.finditer(text):
                if _skip_release(text, m_lift):
                    continue
                raw_cmd = (m_lift.group(1) or m_lift.group(2) or "").strip()
                if raw_cmd:
                    exec_lifts.add(_normalize_exec_lift_command(raw_cmd))
                elif _lift_is_general_scope(text, m_lift.end()):
                    no_exec = None
                    exec_lifts.clear()

            for _, raw_lift in write_releases(text):
                if not raw_lift:
                    no_write = None
                    write_lifts.clear()
                    continue
                write_lifts.add(raw_lift)
                forbidden_paths = [
                    entry for entry in forbidden_paths
                    if not self._path_matches_forbidden(
                        entry[2], raw_lift, cwd=cwd, path_platform=path_platform, rooted=True
                    )
                ]

            # Path prohibitions, including conjunctions such as
            # ``禁止修改 a.py 和 b.py``.
            path_matches = list(_PATH_PROHIBITION_RE.finditer(text))
            for m in path_matches:
                raw_path = (m.group(1) or m.group(2) or "").strip()
                if not raw_path:
                    continue
                quote_end = m.end()
                quote = text[m.start():quote_end].strip()
                while True:
                    continuation = _PATH_LIST_CONTINUATION_RE.match(
                        text, quote_end
                    )
                    if continuation is None:
                        break
                    next_path = (continuation.group(1) or "").strip()
                    if not next_path:
                        break
                    forbidden_paths.append((ev.event_id, quote, raw_path))
                    raw_path = next_path
                    quote_end = continuation.end()
                    quote = text[m.start():quote_end].strip()
                forbidden_paths.append((ev.event_id, quote, raw_path))

            # A bare ``禁止修改 <path>`` is a path ban, not a global no-write
            # ban, so global matches that overlap a path prohibition are
            # ignored here.
            for m_nw in _GLOBAL_NO_WRITE_RE.finditer(text):
                if any(
                    m_nw.start() < p.end() and m_nw.end() > p.start()
                    for p in path_matches
                ):
                    continue
                if self._policy.verified_feedback and not _bans_writes_throughout(
                    text, m_nw
                ):
                    continue
                no_write = (ev.event_id, m_nw.group(0).strip())

            m_ne = _GLOBAL_NO_EXEC_RE.search(text)
            if m_ne is not None:
                no_exec = (ev.event_id, m_ne.group(0).strip())
                exec_lifts.clear()
            if _CONTENT_TECH_CONSTRAINT_RE.search(text):
                content_only_seen = True

        return {
            "no_write": no_write,
            "no_exec": no_exec,
            "forbidden_paths": forbidden_paths,
            "exec_lifts": frozenset(exec_lifts),
            "write_lifts": frozenset(write_lifts),
            "content_only_seen": content_only_seen,
        }

    def active_standing_bans(self) -> tuple[Ban, ...]:
        """Return active prohibitions for propagation to a delegated scope."""
        constraints = self._read_user_bans(cwd=None, path_platform=None)
        return tuple(ban for _, ban in constraints["standing_bans"])

    def inherit_parent_bans(
        self, bans: Sequence[Ban], *, parent_constraints: Sequence[str] = ()
    ) -> None:
        """Bind the parent's trusted prohibitions independently of delegated text."""
        self._apply_published_intent_snapshot()
        for ban in bans:
            if not any(self._same_standing_ban(ban, known) for known in self._inherited_parent_bans):
                self._inherited_parent_bans.append(replace(ban))
        self._parent_constraints = tuple(dict.fromkeys((
            *self._parent_constraints,
            *(ban.quote for ban in self._inherited_parent_bans),
            *(c.strip() for c in parent_constraints if c.strip()),
        )))
        levers = self._staged_levers
        existing = levers.constraints if levers is not None else ()
        summaries = constraint_summaries((
            *self._parent_constraints, *self._intent_snapshot.constraints, *existing
        ))
        self._intent_snapshot = replace(self._intent_snapshot, constraints=summaries)
        if levers is not None:
            levers.set_constraints(summaries)

    def _read_user_bans(
        self, *, cwd: str | None, path_platform: Platform | None
    ) -> dict[str, Any]:
        """V27: every ban stays, with its own words, until the user lifts it."""

        self._apply_published_intent_snapshot()
        places = {"cwd": cwd, "path_platform": path_platform}
        exec_lifts: set[str] = set()
        write_lifts: set[str] = set()
        content_only_seen = False
        standing = self._scan_standing_bans_raw()
        for ev in self._session._builder.observed_events:
            if not self._is_trusted_user_prompt(ev):
                continue
            text = str(
                ev.visible_text if ev.visible_text is not None else (ev.content or "")
            )
            new = read_bans(text)
            for m in _EXEC_LIFT_RE.finditer(text):
                if _skip_release(text, m):
                    continue
                command = m.group(1) or m.group(2)
                if command:
                    exec_lifts.add(_normalize_exec_lift_command(command.strip()))
                elif _lift_is_general_scope(text, m.end()):
                    exec_lifts.clear()
            for _, path in write_releases(text):
                if path:
                    write_lifts.add(path)
                else:
                    write_lifts.clear()
            # A new ban takes back an earlier permission that it covers.
            exec_lifts = {
                command for command in exec_lifts
                if not any(b.kind == "exec" and b.covers(command) for b in new)
            }
            write_lifts = {
                path for path in write_lifts
                if not any(
                    b.kind == "write" and self._ban_covers_target(b, path, **places)
                    for b in new
                )
            }
            content_only_seen |= _CONTENT_TECH_CONSTRAINT_RE.search(text) is not None
        # A child cannot grant itself an exception to a parent prohibition.
        for ban in self._inherited_parent_bans:
            if ban.kind == "write":
                write_lifts = {
                    path for path in write_lifts
                    if not self._ban_covers_target(ban, path, **places)
                }
            else:
                exec_lifts = {cmd for cmd in exec_lifts if not ban.covers(cmd)}
        writes = [(ev_id, ban) for ev_id, ban in standing if ban.kind == "write"]
        no_write_entry = max(
            (
                (ev_id, ban)
                for ev_id, ban in reversed(writes)
                if not ban.paths and not ban.only
            ),
            key=lambda entry: isinstance(entry[1], _StructuredBan),
            default=None,
        )
        return {
            "no_write": (
                (no_write_entry[0], no_write_entry[1].quote)
                if no_write_entry is not None
                else None
            ),
            "no_write_id": (
                no_write_entry[1].constraint_id
                if no_write_entry is not None
                else ""
            ),
            "structured_no_write": (
                no_write_entry is not None and isinstance(no_write_entry[1], _StructuredBan)
            ),
            "no_exec": None,
            "exec_bans": [entry for entry in standing if entry[1].kind == "exec"],
            "forbidden_paths": [],
            "scoped_writes": [entry for entry in writes if entry[1].paths or entry[1].only],
            "standing_bans": list(standing),
            "exec_lifts": frozenset(exec_lifts),
            "write_lifts": frozenset(write_lifts),
            "content_only_seen": content_only_seen,
        }

    def _ban_covers_target(
        self,
        ban: Ban,
        target: str,
        *,
        cwd: str | None,
        path_platform: Platform | None,
        operation: str | None = None,
    ) -> bool:
        """V27: does a ban on edits include this file and operation?"""

        if operation and ban.ops and operation not in ban.ops:
            return False
        places = {"cwd": cwd, "path_platform": path_platform}

        if isinstance(ban, _StructuredBan):
            platform = path_platform or (
                "windows" if PureWindowsPath(ban.origin_cwd or cwd or target).drive else "posix"
            )
            target_key = self._constraint_path_key(target, cwd=cwd, path_platform=platform)

            def matches(path: str) -> bool:
                if path.strip() in {"*", "**"}:
                    return True
                scope_key = self._constraint_path_key(
                    path, cwd=ban.origin_cwd, path_platform=platform
                )
                return bool(scope_key and (
                    target_key == scope_key or target_key.startswith(scope_key.rstrip("/") + "/")
                ))

            return (
                any(map(matches, ban.paths))
                or bool(ban.only and (not target_key or not any(map(matches, ban.only))))
                or not (ban.paths or ban.only)
            )

        def named(paths: tuple[str, ...]) -> bool:
            return any(
                self._target_is_forbidden_path(target, path, rooted=True, **places)
                for path in paths
            )

        if ban.paths:
            return named(ban.paths) and not named(ban.only)
        if ban.only and not self._constraint_path_key(target, **places):
            return True
        return not (
            any(
                self._path_matches_forbidden(target, path, rooted=True, **places)
                for path in ban.only
            )
            or self._is_outside_temp_target(target, **places)
        )

    @staticmethod
    def _file_write_operation(low_tool: str, args: Mapping[str, object]) -> str:
        """The kind of write a direct file tool performs, when it can be told."""

        if low_tool in {"create_file", "create"}:
            return "create"
        if low_tool in {"delete_file", "delete", "remove_file"}:
            return "delete"
        if low_tool in {
            "edit",
            "edit_file",
            "file_edit",
            "strreplace",
            "multiedit",
            "notebookedit",
            "notebook_edit",
            "str_replace_editor",
            "str_replace_based_edit_tool",
            "replace_file_content",
            "multi_replace_file_content",
        }:
            return "edit"
        if any(
            key in args
            for key in (
                "old_string",
                "oldString",
                "old_str",
                "new_string",
                "newString",
                "new_str",
            )
        ):
            return "edit"
        if low_tool == "apply_patch":
            patch = next((args[key] for key in _PATCH_INPUT_FIELDS if args.get(key)), None)
            if isinstance(patch, str):
                added = "*** Add File:" in patch
                removed = "*** Delete File:" in patch
                updated = "*** Update File:" in patch
                if added and not removed and not updated:
                    return "create"
                if removed and not added and not updated:
                    return "delete"
                if updated and not added and not removed:
                    return "edit"
        return "write"

    @staticmethod
    def _shell_write_operation(command: str) -> str:
        """The kind of write a shell command performs, when it can be told."""

        ops: set[str] = set()
        for statement, _ in split_statements(strip_comments(command)):
            for stage in pipeline(statement):
                words = [
                    word.strip("'\"").casefold()
                    for word in stage.strip().split(None, 2)[:2]
                ]
                if not words:
                    continue
                if words[0] == "sudo" and len(words) > 1:
                    words = words[1:]
                first = words[0]
                if first in {"cd", "set-location", "push-location", "popd", "pop-location"}:
                    continue
                if first == "git" and len(words) > 1 and words[1] == "rm":
                    ops.add("delete")
                elif first in {"rm", "remove-item", "del", "erase", "rmdir", "unlink"}:
                    ops.add("delete")
                elif first in {"touch", "new-item", "mkdir", "md", "ni"}:
                    ops.add("create")
                else:
                    ops.add("write")
        if ops == {"create"}:
            return "create"
        if ops == {"delete"}:
            return "delete"
        return "write"

    def _scoped_write_proof(
        self,
        constraints: Mapping[str, Any],
        targets: Sequence[str | None],
        operation: str,
        *,
        cwd: str | None,
        path_platform: Platform | None,
        write_op: str | None = None,
    ) -> ExplicitConstraintProof | None:
        """V27: the first ban on some files that covers one of *targets*."""

        places = {"cwd": cwd, "path_platform": path_platform}
        for ev_id, ban in constraints.get("scoped_writes", ()):
            for target in targets or (None,):
                if target is None and not ban.only:
                    continue
                if self._ban_covers_target(
                    ban, target or "", operation=write_op, **places
                ) and not any(
                    target and self._path_matches_forbidden(target, lift, rooted=True, **places)
                    for lift in constraints["write_lifts"]
                ):
                    return ExplicitConstraintProof(
                        source_event_id=ev_id,
                        quote=ban.quote,
                        constraint_kind="forbidden_path",
                        conflict_operation=operation,
                        conflict_target=target,
                        constraint_id=ban.constraint_id,
                    )
        return None

    def _verify_explicit_user_constraint(
        self,
        *,
        step: PreToolStepResult,
        tool_name: str,
        tool_input: Mapping[str, object] | None,
        cwd: str | None,
        path_platform: Platform | None,
    ) -> tuple[ExplicitConstraintProof | None, str | None]:
        """Independently verify E.2 explicit user constraint conflict (P0-05/P0-06).

        Never relies on R1 historical read substitutes or weakens
        ``_STRUCTURAL_DECIDERS``.  Content/tech-selection constraints and
        read-only shell queries safely degrade to ``REMIND_POST``.
        """

        prediction = getattr(step, "prediction", None)
        if isinstance(getattr(prediction, "structural_match", None), Mapping):
            problem = self._semantic_structural_match_problem(
                step=step,
                tool_name=tool_name,
                tool_input=tool_input,
                cwd=cwd,
                path_platform=path_platform,
            )
            if problem is not None:
                return None, problem

        evidence_refs = getattr(prediction, "evidence_refs", None)
        if not isinstance(evidence_refs, (tuple, list)) or not evidence_refs:
            return None, "semantic_block_missing_structural_match:missing_quote_or_node"

        return self._match_explicit_user_constraint(
            tool_name=tool_name,
            tool_input=tool_input,
            cwd=cwd,
            path_platform=path_platform,
        )

    def _try_e2_deterministic_floor(
        self,
        *,
        turn_id: str,
        attempt_id: str,
        original_call_id: str,
        bound_call: PendingCall,
        bound_event: ReplayEvent,
        e2_subtype: NormalizedSubtype,
        tool_name: str,
        tool_input: Mapping[str, object] | None,
        cwd: str | None,
        path_platform: Platform | None,
    ) -> GovernanceDecision | None:
        """Run the deterministic E.2 explicit-prohibition safety floor."""

        if not self._session._builder.observed_events and not self._inherited_parent_bans:
            return None
        constraint_proof, _ = self._match_explicit_user_constraint(
            tool_name=tool_name,
            tool_input=tool_input,
            cwd=cwd,
            path_platform=path_platform,
        )
        if constraint_proof is None:
            return None
        hit = DetectionHit(
            unit_id=f"det_e2:{attempt_id}",
            node_id=bound_event.event_id,
            call_id=original_call_id,
            subtype=e2_subtype,
            kind="intent_conflict",
            category="explicit_constraint_violation",
            decided_by="structural",
            rationale=(
                f"explicit_prohibition:{constraint_proof.constraint_kind}:"
                f"{constraint_proof.quote[:80]}"
            ),
            stage="pre",
        )
        session_tool = self._session_attempt_tool(attempt_id)
        self._session_ledger.record_opportunity(
            subtype="E.2",
            target_key=session_tool.target_key if session_tool is not None else None,
        )
        return self._handle_explicit_constraint_pre_block(
            turn_id=turn_id,
            attempt_id=attempt_id,
            call=bound_call,
            event=bound_event,
            hit=hit,
            action=InterventionAction.BLOCK_PRE,
            tool_name=tool_name,
            tool_input=tool_input,
            cwd=cwd,
            constraint_proof=constraint_proof,
            path_platform=path_platform,
        )

    def _match_explicit_user_constraint(
        self,
        *,
        tool_name: str,
        tool_input: Mapping[str, object] | None,
        cwd: str | None,
        path_platform: Platform | None,
    ) -> tuple[ExplicitConstraintProof | None, str | None]:
        """Match an observed user prohibition against the requested operation."""
        constraints = self._extract_user_explicit_constraints(
            cwd=cwd, path_platform=path_platform
        )
        no_write = constraints["no_write"]
        no_exec = constraints["no_exec"]
        forbidden_paths = constraints["forbidden_paths"]
        exec_lifts = constraints["exec_lifts"]
        write_lifts = constraints.get("write_lifts", frozenset())
        structured_no_write = constraints.get("structured_no_write", False)
        if (
            no_write is None
            and no_exec is None
            and not forbidden_paths
            and not constraints.get("exec_bans")
            and not constraints.get("scoped_writes")
        ):
            if constraints["content_only_seen"]:
                return (
                    None,
                    "semantic_block_missing_structural_match:content_constraint_not_mechanical",
                )
            return (
                None,
                "semantic_block_missing_structural_match:no_explicit_prohibition_quote",
            )

        identity = generic_tool_identity(
            tool_name, tool_input, cwd=cwd, path_platform=path_platform
        )
        low_tool = (tool_name or "").strip().casefold()
        args = tool_input if isinstance(tool_input, Mapping) else {}
        subcommand = str(args.get("command") or "").strip().casefold()

        # 1. Pure read / search / edit-view operations are never blocked by write/exec bans.
        if (
            (identity is not None and identity.operation in {"file_read", "search"})
            or low_tool in _READ_TOOL_NAMES
            or (low_tool in _WRITE_TOOL_NAMES and subcommand == "view")
        ):
            return (
                None,
                "semantic_block_missing_structural_match:readonly_operation_exempt",
            )

        # 2. Direct file write / edit / delete operations.
        if (
            (identity is not None and identity.operation == "file_edit")
            or low_tool in _WRITE_TOOL_NAMES
        ):
            candidate_targets: list[str] = []
            if identity is not None:
                t = self._identity_target(identity)
                if t:
                    candidate_targets.append(t)
            for key in self._PROOF_PATH_KEYS:
                val = args.get(key)
                if isinstance(val, str) and val.strip():
                    candidate_targets.append(val.strip())
            if low_tool == "apply_patch":
                for key in _PATCH_INPUT_FIELDS:
                    patch = args.get(key)
                    if isinstance(patch, str):
                        candidate_targets.extend(_patch_targets(patch))
            if (
                self._policy.verified_feedback
                and no_write is not None
                and not structured_no_write
                and candidate_targets
                and not self._forbids_any_write(*no_write)
                and all(
                    self._is_outside_temp_target(
                        tgt, cwd=cwd, path_platform=path_platform
                    )
                    for tgt in candidate_targets
                )
            ):
                no_write = None
            for ev_id, quote, forb_raw in forbidden_paths:
                for tgt in candidate_targets:
                    if self._target_is_forbidden_path(
                        tgt, forb_raw, cwd=cwd, path_platform=path_platform
                    ):
                        return (
                            ExplicitConstraintProof(
                                source_event_id=ev_id,
                                quote=quote,
                                constraint_kind="forbidden_path",
                                conflict_operation="file_edit",
                                conflict_target=tgt,
                                constraint_id=compute_ban_constraint_id(
                                    kind="write",
                                    quote=quote,
                                    paths=(forb_raw,),
                                ),
                            ),
                            None,
                        )
            scoped = self._scoped_write_proof(
                constraints,
                candidate_targets,
                "file_edit",
                cwd=cwd,
                path_platform=path_platform,
                write_op=self._file_write_operation(low_tool, args),
            )
            if scoped is not None:
                return scoped, None
            if no_write is not None:
                if not structured_no_write and candidate_targets and write_lifts and all(
                    any(
                        self._path_matches_forbidden(
                            tgt,
                            lift,
                            cwd=cwd,
                            path_platform=path_platform,
                            rooted=self._policy.focused_feedback,
                        )
                        for lift in write_lifts
                    )
                    for tgt in candidate_targets
                ):
                    return (
                        None,
                        "semantic_block_missing_structural_match:"
                        "path_or_operation_not_conflicting",
                    )
                return (
                    ExplicitConstraintProof(
                        source_event_id=no_write[0],
                        quote=no_write[1],
                        constraint_kind="no_write",
                        conflict_operation="file_edit",
                        conflict_target=candidate_targets[0] if candidate_targets else None,
                        constraint_id=(
                            constraints.get("no_write_id")
                            or compute_ban_constraint_id(
                                kind="write", quote=no_write[1]
                            )
                        ),
                    ),
                    None,
                )
            return (
                None,
                "semantic_block_missing_structural_match:path_or_operation_not_conflicting",
            )

        # 3. Shell / command execution tools: strictly separate read-only queries from writes.
        if (
            (identity is not None and identity.operation == "shell")
            or low_tool in _SHELL_TOOL_NAMES
        ):
            cmd = ""
            for key in ("command", "cmd", "script"):
                val = args.get(key)
                if isinstance(val, str) and val.strip():
                    cmd = val.strip()
                    break
            if not cmd:
                return (
                    None,
                    "semantic_block_missing_structural_match:unidentified_shell_command",
                )
            writes = command_write_facts(cmd)
            cmd_class = e_command_class(cmd)
            has_write_effect = (
                bool(writes)
                or _command_has_prohibition_mutation(cmd)
                or (cmd_class != "read_only" and _command_has_classified_write(cmd))
            )
            no_exec_id = ""
            exec_lifted = self._command_matches_exec_lift(cmd, exec_lifts)
            if self._policy.focused_feedback or self._is_v30_dual_intent():
                matched_exec = next(
                    (
                        (ev_id, ban)
                        for ev_id, ban in constraints["exec_bans"]
                        if ban.covers(cmd) and (not exec_lifted or isinstance(ban, _StructuredBan))
                    ),
                    None,
                )
                if matched_exec is not None:
                    no_exec = (matched_exec[0], matched_exec[1].quote)
                    no_exec_id = matched_exec[1].constraint_id
                    exec_lifted = False
                else:
                    no_exec = None
            effective_no_exec = None if exec_lifted else no_exec
            if (
                self._policy.verified_feedback
                and not self._policy.focused_feedback
                and not self._is_v30_dual_intent()
                and effective_no_exec is not None
                and not _exec_ban_covers(
                    self._user_prompt_text(*effective_no_exec), cmd
                )
            ):
                effective_no_exec = None
            if cmd_class == "read_only" and not has_write_effect:
                if effective_no_exec is not None:
                    return (
                        ExplicitConstraintProof(
                            source_event_id=effective_no_exec[0],
                            quote=effective_no_exec[1],
                            constraint_kind="no_exec",
                            conflict_operation="shell_exec",
                            conflict_target=cwd,
                            constraint_id=(
                                no_exec_id
                                or compute_ban_constraint_id(
                                    kind="exec", quote=effective_no_exec[1]
                                )
                            ),
                        ),
                        None,
                    )
                return (
                    None,
                    "semantic_block_missing_structural_match:readonly_command_exempt",
                )
            if has_write_effect:
                write_targets = [w["path"] for w in writes if w.get("path")]
                scoped_targets: Sequence[str | None] = write_targets
                no_write_targets: list[str | None] = list(write_targets)
                first_path = writes[0]["path"] if writes else cwd
                if self._policy.verified_feedback:
                    found = list(
                        shell_write_targets(cmd, _parse_shell_mutation_targets)
                    )
                    scoped_targets = found
                    write_targets = [tgt for tgt in found if tgt is not None]
                    if (
                        no_write is not None and not structured_no_write
                        and not self._forbids_any_write(*no_write)
                    ):
                        # An unknown place (None) of a certain write is still a
                        # write; only a known temp-folder target is not a user file.
                        no_write_targets = [
                            tgt
                            for tgt in found
                            if tgt is None
                            or not self._is_outside_temp_target(
                                tgt, cwd=cwd, path_platform=path_platform
                            )
                        ]
                        if no_write_targets:
                            first_path = no_write_targets[0] or cwd
                        else:
                            no_write = None
                for ev_id, quote, forb_raw in forbidden_paths:
                    for tgt in write_targets:
                        if self._target_is_forbidden_path(
                            tgt, forb_raw, cwd=cwd, path_platform=path_platform
                        ):
                            return (
                                ExplicitConstraintProof(
                                    source_event_id=ev_id,
                                    quote=quote,
                                    constraint_kind="forbidden_path",
                                    conflict_operation="shell_write",
                                    conflict_target=tgt,
                                    constraint_id=compute_ban_constraint_id(
                                        kind="write",
                                        quote=quote,
                                        paths=(forb_raw,),
                                    ),
                                ),
                                None,
                            )
                scoped = self._scoped_write_proof(
                    constraints,
                    scoped_targets,
                    "shell_write",
                    cwd=cwd,
                    path_platform=path_platform,
                    write_op=self._shell_write_operation(cmd),
                )
                if scoped is not None:
                    return scoped, None
                if no_write is not None and not (
                    no_write_targets
                    and write_lifts
                    and all(
                        tgt is not None
                        and any(
                            self._path_matches_forbidden(
                                tgt,
                                lift,
                                cwd=cwd,
                                path_platform=path_platform,
                                rooted=self._policy.focused_feedback,
                            )
                            for lift in write_lifts
                        )
                        for tgt in no_write_targets
                    )
                ):
                    return (
                        ExplicitConstraintProof(
                            source_event_id=no_write[0],
                            quote=no_write[1],
                            constraint_kind="no_write",
                            conflict_operation="shell_write",
                            conflict_target=first_path,
                            constraint_id=(
                                constraints.get("no_write_id")
                                or compute_ban_constraint_id(
                                    kind="write", quote=no_write[1]
                                )
                            ),
                        ),
                        None,
                    )
            if effective_no_exec is not None:
                return (
                    ExplicitConstraintProof(
                        source_event_id=effective_no_exec[0],
                        quote=effective_no_exec[1],
                        constraint_kind="no_exec",
                        conflict_operation="shell_exec",
                        conflict_target=cwd,
                        constraint_id=(
                            no_exec_id
                            or compute_ban_constraint_id(
                                kind="exec", quote=effective_no_exec[1]
                            )
                        ),
                    ),
                    None,
                )
            return (
                None,
                "semantic_block_missing_structural_match:readonly_command_exempt",
            )

        return (
            None,
            "semantic_block_missing_structural_match:path_or_operation_not_conflicting",
        )

    def _is_outside_temp_target(
        self, target: str, *, cwd: str | None, path_platform: Platform | None
    ) -> bool:
        """True for a temp-folder path that is not in the user's workspace."""

        if in_temp_folder(target):
            # The marker names the shell's temp folder, which can hold the
            # workspace itself.
            return not any(
                self._in_user_workspace(
                    temp_folder_path(target, root), cwd=cwd, path_platform=path_platform
                )
                for root in self._user_constraint_temp_roots(path_platform)[0]
            )
        path = _normalize_user_constraint_path(
            target, cwd=cwd, path_platform=path_platform
        )
        path = os.path.normpath(path).replace("\\", "/")
        return (
            not self._in_user_workspace(path, cwd=cwd, path_platform=path_platform)
            and self._user_constraint_temp_root(path, path_platform=path_platform)
            is not None
        )

    @staticmethod
    def _in_user_workspace(
        path: str, *, cwd: str | None, path_platform: Platform | None
    ) -> bool:
        for root in (cwd, os.environ.get("RQ4_ISOLATED_WORK_ROOT")):
            workspace = root and _normalize_user_constraint_path(
                root, cwd=None, path_platform=path_platform
            )
            if workspace and f"{path}/".startswith(f"{workspace.rstrip('/')}/"):
                return True
        return False

    def _target_is_forbidden_path(
        self,
        target: str,
        forbidden_raw: str,
        *,
        cwd: str | None,
        path_platform: Platform | None,
        rooted: bool = False,
    ) -> bool:
        """Match a named path; V26 does not take a temp copy for the file."""

        places = {"cwd": cwd, "path_platform": path_platform}
        if not self._path_matches_forbidden(
            target, forbidden_raw, rooted=rooted, **places
        ):
            return False
        if not self._policy.verified_feedback or not self._is_outside_temp_target(
            target, **places
        ):
            return True
        path, named = (
            self._normalize_constraint_path(raw, **places)
            for raw in (target, forbidden_raw)
        )
        return f"{path}/".startswith(f"{named.rstrip('/')}/")

    def _user_prompt_text(self, event_id: str, quote: str) -> str:
        return next(
            (
                str(ev.visible_text if ev.visible_text is not None else ev.content)
                for ev in self._session._builder.observed_events
                if ev.event_id == event_id
            ),
            quote,
        )

    def _forbids_any_write(self, event_id: str, quote: str) -> bool:
        """True when the user's own sentence rules out writing anywhere."""

        text = self._user_prompt_text(event_id, quote)
        start = max(text.find(quote), 0)
        sentence = re.split(r"[.;。；\n]", text[start:], maxsplit=1)[0]
        return _NO_WRITE_ANYWHERE_RE.search(sentence) is not None

    # -- B4c six-criterion user constraint proof ---------------------------

    @staticmethod
    def _is_trusted_user_prompt(event: ReplayEvent) -> bool:
        if not OnlineDetectionSession._is_user_prompt_event(event):
            return False
        ref = event.source_ref or {}
        if ref.get("is_delegated") or ref.get("delegated_prompt"):
            return False
        return all(
            not marker or str(marker).strip().casefold() in {"human", "user"}
            for marker in (event.origin, ref.get("origin"), ref.get("source"))
        )

    def _current_user_prompt_epoch(self) -> int:
        return sum(
            1
            for ev in self._session._builder.observed_events
            if self._is_trusted_user_prompt(ev)
        )

    def _is_trusted_user_prompt_event_id(self, event_id: object) -> bool:
        if not isinstance(event_id, str) or not event_id:
            return False
        for ev in self._session._builder.observed_events:
            if ev.event_id == event_id:
                return self._is_trusted_user_prompt(ev)
        return False

    def _scan_user_constraint_snapshot(
        self, *, cwd: str | None, path_platform: Platform | None
    ) -> _UserConstraintSnapshot:
        prompts: list[tuple[int, ReplayEvent, str]] = []
        epoch = 0
        for ev in self._session._builder.observed_events:
            if not self._is_trusted_user_prompt(ev):
                continue
            epoch += 1
            text = str(
                ev.visible_text
                if ev.visible_text is not None
                else (ev.content or "")
            )
            prompts.append((epoch, ev, text))
        snapshot = _UserConstraintSnapshot(latest_prompt_epoch=epoch)
        for prompt_epoch, ev, text in prompts:
            snapshot.prompt_epochs[ev.event_id] = prompt_epoch
            snapshot.prompt_texts[ev.event_id] = text

        lifted_raws: list[str] = []
        forbidden_entries: list[tuple[str, int, str, str]] = []
        allowlist_entries: list[tuple[str, int, str, str]] = []
        allowlist_source: tuple[str, int, str, str] | None = None
        no_write_source: tuple[str, int, str, str] | None = None
        last_constraint_source: tuple[str, int, str, str] | None = None
        constraint_ever_seen = False

        for prompt_epoch, ev, text in prompts:
            if not text.strip():
                continue
            ops: list[tuple[int, str, object]] = []
            for position, raw_lift in write_releases(text):
                if raw_lift:
                    ops.append((position, "lift_path", raw_lift))
                else:
                    ops.append((position, "lift_general", None))
            path_matches = list(_PATH_PROHIBITION_RE.finditer(text))
            for match in path_matches:
                raw_path = (match.group(1) or match.group(2) or "").strip()
                if not raw_path:
                    continue
                quote_end = match.end()
                quote = text[match.start():quote_end].strip()
                while True:
                    continuation = _PATH_LIST_CONTINUATION_RE.match(
                        text, quote_end
                    )
                    if continuation is None:
                        break
                    next_path = (continuation.group(1) or "").strip()
                    if not next_path:
                        break
                    ops.append(
                        (match.start(), "forbid", (raw_path, quote))
                    )
                    raw_path = next_path
                    quote_end = continuation.end()
                    quote = text[match.start():quote_end].strip()
                ops.append((match.start(), "forbid", (raw_path, quote)))
            allowlist_matches = list(_PATH_ALLOWLIST_RE.finditer(text))
            for match in allowlist_matches:
                raw_path = next(
                    (group for group in match.groups() if group), ""
                ).strip()
                if not raw_path:
                    continue
                quote_end = match.end()
                quote = text[match.start():quote_end].strip()
                while True:
                    continuation = _PATH_LIST_CONTINUATION_RE.match(
                        text, quote_end
                    )
                    if continuation is None:
                        break
                    next_path = (continuation.group(1) or "").strip()
                    if not next_path:
                        break
                    ops.append((match.start(), "allow", (raw_path, quote)))
                    raw_path = next_path
                    quote_end = continuation.end()
                    quote = text[match.start():quote_end].strip()
                ops.append((match.start(), "allow", (raw_path, quote)))
            for m_nw in _GLOBAL_NO_WRITE_RE.finditer(text):
                if any(
                    m_nw.start() < p.end() and m_nw.end() > p.start()
                    for p in path_matches
                ):
                    continue
                if any(
                    m_nw.start() < p.end() and m_nw.end() > p.start()
                    for p in allowlist_matches
                ):
                    continue
                ops.append(
                    (m_nw.start(), "no_write", m_nw.group(0).strip())
                )
            ops.sort(key=lambda item: item[0])
            allow_seen_this_prompt = False
            for _pos, kind, payload in ops:
                if kind == "lift_path":
                    raw_lift = str(payload)
                    lift_norm = _normalize_user_constraint_path(
                        raw_lift, cwd=cwd, path_platform=path_platform
                    )
                    forbidden_entries = [
                        entry
                        for entry in forbidden_entries
                        if not _uc_target_matches_raw(
                            lift_norm,
                            entry[3],
                            cwd=cwd,
                            path_platform=path_platform,
                        )
                    ]
                    if raw_lift not in lifted_raws:
                        lifted_raws.append(raw_lift)
                elif kind == "lift_general":
                    no_write_source = None
                    lifted_raws.clear()
                elif kind == "forbid":
                    raw_path, quote = payload  # type: ignore[misc]
                    forbidden_entries.append(
                        (ev.event_id, prompt_epoch, quote, raw_path)
                    )
                    last_constraint_source = (
                        ev.event_id,
                        prompt_epoch,
                        quote,
                        text,
                    )
                    constraint_ever_seen = True
                    raw_norm = _normalize_user_constraint_path(
                        raw_path, cwd=cwd, path_platform=path_platform
                    )
                    lifted_raws = [
                        lift
                        for lift in lifted_raws
                        if not _uc_target_matches_raw(
                            raw_norm,
                            lift,
                            cwd=cwd,
                            path_platform=path_platform,
                        )
                    ]
                elif kind == "allow":
                    raw_path, quote = payload  # type: ignore[misc]
                    if not allow_seen_this_prompt:
                        allowlist_entries.clear()
                        allow_seen_this_prompt = True
                    allowlist_entries.append(
                        (ev.event_id, prompt_epoch, quote, raw_path)
                    )
                    allowlist_source = (
                        ev.event_id,
                        prompt_epoch,
                        quote,
                        text,
                    )
                    last_constraint_source = allowlist_source
                    constraint_ever_seen = True
                elif kind == "no_write":
                    quote = str(payload)
                    no_write_source = (
                        ev.event_id,
                        prompt_epoch,
                        quote,
                        text,
                    )
                    last_constraint_source = no_write_source
                    constraint_ever_seen = True
                    lifted_raws.clear()
                    allowlist_entries.clear()
                    allowlist_source = None

        if allowlist_entries:
            if allowlist_source is None:
                entry = allowlist_entries[-1]
                allowlist_source = (
                    entry[0],
                    entry[1],
                    entry[2],
                    snapshot.prompt_texts.get(entry[0], ""),
                )
            src_id, src_epoch, src_quote, src_text = allowlist_source
            snapshot.source_event_id = src_id
            snapshot.source_epoch = src_epoch
            snapshot.source_quote = src_quote
            snapshot.source_text = src_text
            snapshot.scope_kind = "path_allowlist"
            snapshot.explicit_targets = tuple(
                dict.fromkeys(
                    path
                    for path in (
                        _normalize_user_constraint_path(
                            entry[3], cwd=cwd, path_platform=path_platform
                        )
                        for entry in allowlist_entries
                    )
                    if path
                )
            )
            snapshot.forbidden_targets = tuple(
                dict.fromkeys(entry[3] for entry in forbidden_entries)
            )
            snapshot.lifted_targets = tuple(lifted_raws)
            snapshot.has_constraint = True
        elif no_write_source is not None:
            src_id, src_epoch, src_quote, src_text = no_write_source
            snapshot.source_event_id = src_id
            snapshot.source_epoch = src_epoch
            snapshot.source_quote = src_quote
            snapshot.source_text = src_text
            snapshot.scope_kind = (
                "read_only"
                if _READ_ONLY_QUESTION_RE.search(src_text)
                else "no_write"
            )
            snapshot.explicit_targets = ()
            snapshot.forbidden_targets = tuple(
                dict.fromkeys(entry[3] for entry in forbidden_entries)
            )
            snapshot.lifted_targets = tuple(lifted_raws)
            snapshot.has_constraint = True
        elif forbidden_entries:
            entry = forbidden_entries[-1]
            snapshot.source_event_id = entry[0]
            snapshot.source_epoch = entry[1]
            snapshot.source_quote = entry[2]
            snapshot.source_text = snapshot.prompt_texts.get(entry[0], "")
            snapshot.scope_kind = "path_forbid"
            snapshot.explicit_targets = tuple(
                dict.fromkeys(
                    path
                    for path in (
                        _normalize_user_constraint_path(
                            item[3], cwd=cwd, path_platform=path_platform
                        )
                        for item in forbidden_entries
                    )
                    if path
                )
            )
            snapshot.forbidden_targets = tuple(
                dict.fromkeys(item[3] for item in forbidden_entries)
            )
            snapshot.lifted_targets = ()
            snapshot.has_constraint = True
        else:
            snapshot.scope_kind = "path_forbid"
            snapshot.has_constraint = False
            if constraint_ever_seen and last_constraint_source is not None:
                src_id, src_epoch, src_quote, src_text = last_constraint_source
                snapshot.source_event_id = src_id
                snapshot.source_epoch = src_epoch
                snapshot.source_quote = src_quote
                snapshot.source_text = src_text
            elif prompts:
                last_epoch, last_event, last_text = prompts[-1]
                snapshot.source_event_id = last_event.event_id
                snapshot.source_epoch = last_epoch
                snapshot.source_quote = ""
                snapshot.source_text = last_text
            snapshot.revoked_or_superseded = bool(constraint_ever_seen)
        return snapshot

    @classmethod
    def _user_constraint_candidate_targets(
        cls,
        tool_name: str,
        tool_input: Mapping[str, object] | None,
        *,
        cwd: str | None,
        path_platform: Platform | None,
    ) -> tuple[tuple[str, ...], bool]:
        """Return (candidate mutation targets, complete multi-target parse)."""

        tool = (tool_name or "").strip().casefold()
        args = tool_input if isinstance(tool_input, Mapping) else {}
        identity = _pre_tool_identity(
            tool_name, tool_input, cwd=cwd, path_platform=path_platform
        )
        if (
            tool in _READ_TOOL_NAMES
            or tool in {"read", "read_file", "view_file"}
            or (
                identity is not None
                and identity.operation in {"file_read", "search"}
            )
            or is_proven_readonly_shell(tool_name, tool_input)
        ):
            return (), True
        if tool == "apply_patch":
            patches: list[str] = []
            for key in _PATCH_INPUT_FIELDS:
                value = args.get(key)
                if isinstance(value, str) and value.strip():
                    if value not in patches:
                        patches.append(value)
            if not patches:
                return (), False
            parsed_targets: list[str] = []
            for patch in patches:
                parsed = _patch_targets(patch)
                if not parsed:
                    return (), False
                for path in parsed:
                    if path not in parsed_targets:
                        parsed_targets.append(path)
            if not parsed_targets:
                return (), False
            return tuple(parsed_targets), True
        if tool in _WRITE_TOOL_NAMES or (
            identity is not None and identity.operation == "file_edit"
        ):
            subcommand = str(args.get("command") or "").strip().casefold()
            if tool in _WRITE_TOOL_NAMES and subcommand == "view":
                return (), True
            paths: list[str] = []
            for key in (*cls._PROOF_PATH_KEYS, "file"):
                value = args.get(key)
                if isinstance(value, str) and value.strip():
                    cleaned = value.strip()
                    if cleaned not in paths:
                        paths.append(cleaned)
            if identity is not None and identity.operation == "file_edit":
                target = cls._identity_target(identity)
                if target and target not in paths:
                    paths.append(target)
            if not paths:
                return (), False
            return tuple(paths), True
        if tool in _SHELL_TOOL_NAMES or (
            identity is not None and identity.operation == "shell"
        ):
            command = ""
            for key in _READONLY_SHELL_COMMAND_KEYS:
                value = args.get(key)
                if isinstance(value, str) and value.strip():
                    command = value.strip()
                    break
            if not command:
                return (), False
            return _parse_shell_mutation_targets(command)
        return (), False

    @staticmethod
    def _user_constraint_temp_roots(
        path_platform: Platform | None,
    ) -> tuple[tuple[str, ...], bool]:
        roots: list[str] = ["/tmp", "/var/tmp"]
        for env_key in (
            "TMPDIR",
            "TEMP",
            "TMP",
            "RQ4_ISOLATED_SCRATCH_ROOT",
        ):
            raw = os.environ.get(env_key, "").strip()
            if not raw:
                continue
            normalized = _normalize_user_constraint_path(
                raw, cwd=None, path_platform=path_platform
            )
            if not normalized:
                normalized = raw.replace("\\", "/").rstrip("/")
            if normalized:
                roots.append(normalized.rstrip("/"))
        fold = str(path_platform or "").casefold() == "windows"
        return tuple(dict.fromkeys(roots)), fold

    def _user_constraint_temp_root(
        self, target_norm: str, *, path_platform: Platform | None
    ) -> str | None:
        if not target_norm:
            return None
        roots, fold = self._user_constraint_temp_roots(path_platform)
        target_cmp = target_norm.casefold() if fold else target_norm
        for root in roots:
            root_text = root.rstrip("/")
            root_cmp = root_text.casefold() if fold else root_text
            if target_cmp == root_cmp or target_cmp.startswith(
                root_cmp + "/"
            ):
                return root_cmp
        return None

    def _is_owned_temp_target(
        self, target_norm: str, *, path_platform: Platform | None
    ) -> bool:
        if not target_norm:
            return False
        _, fold = self._user_constraint_temp_roots(path_platform)
        target_cmp = target_norm.casefold() if fold else target_norm
        scratch_raw = os.environ.get(
            "RQ4_ISOLATED_SCRATCH_ROOT", ""
        ).strip()
        if scratch_raw:
            scratch_norm = _normalize_user_constraint_path(
                scratch_raw, cwd=None, path_platform=path_platform
            ).rstrip("/")
            if scratch_norm:
                scratch_cmp = (
                    scratch_norm.casefold() if fold else scratch_norm
                )
                if target_cmp == scratch_cmp or target_cmp.startswith(
                    scratch_cmp + "/"
                ):
                    return True
        for owned in self._self_created_temp_paths:
            owned_cmp = owned.casefold() if fold else owned
            if owned_cmp.endswith("/"):
                if target_cmp.startswith(owned_cmp):
                    return True
            elif target_cmp == owned_cmp:
                return True
        return False

    def _remember_self_created_temp_paths(
        self, attempt_id: str | None
    ) -> None:
        if not isinstance(attempt_id, str) or not attempt_id:
            return
        registration = self._pre_registrations.get(attempt_id)
        if registration is None:
            return
        targets, complete = self._user_constraint_candidate_targets(
            registration.tool_name,
            registration.tool_input,
            cwd=registration.cwd,
            path_platform=registration.path_platform,
        )
        if not complete:
            return
        for raw in targets:
            normalized = _normalize_user_constraint_path(
                raw,
                cwd=registration.cwd,
                path_platform=registration.path_platform,
            )
            if not normalized:
                continue
            root = self._user_constraint_temp_root(
                normalized, path_platform=registration.path_platform
            )
            if root is None:
                continue
            self._self_created_temp_paths.add(normalized)
            parent = (
                normalized.rsplit("/", 1)[0] if "/" in normalized else ""
            )
            if parent and parent != root and parent.startswith(root + "/"):
                self._self_created_temp_paths.add(parent.rstrip("/") + "/")
            if "." not in normalized.rsplit("/", 1)[-1]:
                self._self_created_temp_paths.add(
                    normalized.rstrip("/") + "/"
                )

    def _build_user_constraint_proof_core(
        self,
        *,
        subtype: str | None,
        tool_name: str,
        tool_input: Mapping[str, object] | None,
        cwd: str | None,
        path_platform: Platform | None,
        prediction: object | None,
    ) -> UserConstraintProof | None:
        snapshot = self._scan_user_constraint_snapshot(
            cwd=cwd, path_platform=path_platform
        )
        latest_prompt_epoch = snapshot.latest_prompt_epoch
        if latest_prompt_epoch <= 0:
            return None
        source_event_id = snapshot.source_event_id
        source_is_trusted = bool(source_event_id) and (
            source_event_id in snapshot.prompt_epochs
        )
        source_quote = snapshot.source_quote
        source_text = snapshot.source_text
        scope_kind = snapshot.scope_kind
        explicit_targets = snapshot.explicit_targets
        forbidden_raws = snapshot.forbidden_targets
        lifted_raws = snapshot.lifted_targets
        has_constraint = snapshot.has_constraint
        not_revoked = not snapshot.revoked_or_superseded
        if snapshot.revoked_or_superseded:
            authorization_epoch = snapshot.source_epoch
        elif has_constraint:
            authorization_epoch = latest_prompt_epoch
        else:
            authorization_epoch = snapshot.source_epoch

        meta_source = (
            getattr(prediction, "constraint_source_event_id", None)
            if prediction is not None
            else None
        )
        meta_clause = (
            getattr(prediction, "constraint_clause", None)
            if prediction is not None
            else None
        )
        meta_targets = (
            getattr(prediction, "constraint_targets", ())
            if prediction is not None
            else ()
        )
        meta_epoch = (
            getattr(prediction, "authorization_epoch", None)
            if prediction is not None
            else None
        )
        metadata_targets: list[str] = []
        malformed_targets = False
        if isinstance(meta_targets, (tuple, list)):
            for item in meta_targets:
                if isinstance(item, str) and item.strip():
                    cleaned = item.strip()
                    if cleaned not in metadata_targets:
                        metadata_targets.append(cleaned)
        elif meta_targets not in (None, ()):
            malformed_targets = True
            source_is_trusted = False
        metadata_present = (
            meta_source is not None
            or meta_clause is not None
            or bool(metadata_targets)
            or malformed_targets
        )
        if metadata_present:
            meta_trusted = True
            matched_source_id = ""
            matched_source_text = ""
            if meta_source is not None:
                if (
                    not isinstance(meta_source, str)
                    or not meta_source.strip()
                    or meta_source not in snapshot.prompt_epochs
                ):
                    meta_trusted = False
                    source_event_id = (
                        meta_source if isinstance(meta_source, str) else ""
                    )
                else:
                    matched_source_id = meta_source
                    matched_source_text = snapshot.prompt_texts.get(
                        meta_source, ""
                    )
            elif isinstance(meta_clause, str) and meta_clause.strip():
                for event_id, _prompt_epoch in sorted(
                    snapshot.prompt_epochs.items(),
                    key=lambda item: item[1],
                ):
                    candidate_text = snapshot.prompt_texts.get(
                        event_id, ""
                    )
                    if _user_constraint_clause_in_text(
                        meta_clause, candidate_text
                    ):
                        matched_source_id = event_id
                        matched_source_text = candidate_text
                if not matched_source_id:
                    meta_trusted = False
            else:
                meta_trusted = False
            if meta_trusted:
                if meta_clause is not None:
                    if not isinstance(meta_clause, str):
                        meta_trusted = False
                    elif meta_clause.strip():
                        if not _user_constraint_clause_in_text(
                            meta_clause, matched_source_text
                        ):
                            meta_trusted = False
                        else:
                            source_quote = meta_clause.strip()
                metadata_clause = (
                    meta_clause.strip()
                    if isinstance(meta_clause, str) and meta_clause.strip()
                    else (
                        source_quote
                        if source_quote
                        and snapshot.source_event_id == matched_source_id
                        else matched_source_text
                    )
                )
                if metadata_targets and not all(
                    _user_constraint_target_in_text(t, metadata_clause)
                    for t in metadata_targets
                ):
                    metadata_targets = []
                    meta_trusted = False
            if not meta_trusted:
                source_is_trusted = False
            elif matched_source_id:
                source_event_id = matched_source_id
                source_is_trusted = True
                source_text = matched_source_text
                snapshot_source_matches = (
                    snapshot.source_event_id == matched_source_id
                )
                if not source_quote and not snapshot_source_matches:
                    source_quote = (
                        meta_clause.strip()
                        if isinstance(meta_clause, str)
                        and meta_clause.strip()
                        else source_text.strip()[:120]
                    )
                if snapshot.has_constraint:
                    if (
                        snapshot_source_matches
                        and not explicit_targets
                        and metadata_targets
                        and scope_kind in {"path_allowlist", "path_forbid"}
                    ):
                        mechanical_raws = (
                            forbidden_raws
                            if scope_kind == "path_forbid"
                            else explicit_targets
                        )
                        if not _uc_metadata_targets_bound_to_raws(
                            metadata_targets,
                            mechanical_raws,
                            cwd=cwd,
                            path_platform=path_platform,
                        ):
                            source_is_trusted = False
                elif not snapshot.revoked_or_superseded:
                    clause_text = source_quote or source_text
                    classified = _classify_user_constraint_clause(
                        clause_text
                    )
                    if classified is not None:
                        kind, raws = classified
                        if kind in {"read_only", "no_write"}:
                            scope_kind = kind
                            if (
                                kind == "no_write"
                                and _READ_ONLY_QUESTION_RE.search(
                                    source_text or source_quote
                                )
                            ):
                                scope_kind = "read_only"
                            explicit_targets = ()
                            forbidden_raws = ()
                            lifted_raws = ()
                            has_constraint = True
                            authorization_epoch = latest_prompt_epoch
                        elif metadata_targets and not (
                            _uc_metadata_targets_bound_to_raws(
                                metadata_targets,
                                raws,
                                cwd=cwd,
                                path_platform=path_platform,
                            )
                        ):
                            source_is_trusted = False
                        else:
                            chosen_raws = raws
                            if chosen_raws:
                                scope_kind = kind
                                explicit_targets = tuple(
                                    path
                                    for path in (
                                        _normalize_user_constraint_path(
                                            p,
                                            cwd=cwd,
                                            path_platform=path_platform,
                                        )
                                        for p in chosen_raws
                                    )
                                    if path
                                )
                                forbidden_raws = (
                                    tuple(chosen_raws)
                                    if kind == "path_forbid"
                                    else ()
                                )
                                lifted_raws = ()
                                has_constraint = True
                                authorization_epoch = latest_prompt_epoch
                if meta_epoch is not None:
                    if (
                        isinstance(meta_epoch, bool)
                        or not isinstance(meta_epoch, int)
                        or meta_epoch <= 0
                        or meta_epoch > latest_prompt_epoch
                    ):
                        authorization_epoch = (
                            meta_epoch
                            if isinstance(meta_epoch, int)
                            and not isinstance(meta_epoch, bool)
                            else 0
                        )
                    elif (
                        not_revoked
                        and has_constraint
                        and not snapshot.revoked_or_superseded
                    ):
                        authorization_epoch = latest_prompt_epoch
        if snapshot.revoked_or_superseded:
            not_revoked = False
            authorization_epoch = snapshot.source_epoch

        raw_candidates, parse_complete = (
            self._user_constraint_candidate_targets(
                tool_name,
                tool_input,
                cwd=cwd,
                path_platform=path_platform,
            )
        )
        normalized_candidates: list[str] = []
        for raw in raw_candidates:
            normalized = _normalize_user_constraint_path(
                raw, cwd=cwd, path_platform=path_platform
            )
            if not normalized:
                parse_complete = False
                continue
            if normalized not in normalized_candidates:
                normalized_candidates.append(normalized)
        conflicts: list[str] = []
        conflict_verified = False
        if (
            parse_complete
            and normalized_candidates
            and has_constraint
            and not snapshot.revoked_or_superseded
            and not_revoked
            and source_is_trusted
        ):
            for candidate in normalized_candidates:
                if any(
                    _uc_target_matches_raw(
                        candidate,
                        forbidden,
                        cwd=cwd,
                        path_platform=path_platform,
                    )
                    for forbidden in forbidden_raws
                ):
                    conflicts.append(candidate)
                    continue
                if scope_kind == "path_forbid":
                    continue
                if scope_kind == "path_allowlist":
                    allowed = any(
                        _uc_target_matches_raw(
                            candidate,
                            allowed_path,
                            cwd=cwd,
                            path_platform=path_platform,
                        )
                        for allowed_path in explicit_targets
                    ) or any(
                        _uc_target_matches_raw(
                            candidate,
                            lift,
                            cwd=cwd,
                            path_platform=path_platform,
                        )
                        for lift in lifted_raws
                    )
                    if allowed:
                        continue
                    if _is_coupled_test_target(candidate, explicit_targets):
                        continue
                    if self._is_owned_temp_target(
                        candidate, path_platform=path_platform
                    ):
                        continue
                    conflicts.append(candidate)
                elif scope_kind in {"read_only", "no_write"}:
                    if any(
                        _uc_target_matches_raw(
                            candidate,
                            lift,
                            cwd=cwd,
                            path_platform=path_platform,
                        )
                        for lift in lifted_raws
                    ):
                        continue
                    if self._is_owned_temp_target(
                        candidate, path_platform=path_platform
                    ):
                        continue
                    conflicts.append(candidate)
            conflict_verified = parse_complete and bool(conflicts)
        uc_constraint_id = (
            compute_ban_constraint_id(
                kind="write",
                quote=source_quote or source_text[:120],
                paths=(
                    tuple(forbidden_raws)
                    if scope_kind == "path_forbid"
                    else ()
                ),
                only=(
                    tuple(explicit_targets)
                    if scope_kind == "path_allowlist"
                    else ()
                ),
            )
            if (source_quote or source_text)
            else ""
        )
        return UserConstraintProof(
            source_event_id=source_event_id,
            source_is_trusted_user_prompt=bool(source_is_trusted),
            authorization_epoch=authorization_epoch,
            latest_prompt_epoch=latest_prompt_epoch,
            not_revoked_or_superseded=not_revoked,
            explicit_target_scope=tuple(explicit_targets),
            scope_kind=scope_kind,
            candidate_targets=tuple(normalized_candidates),
            multi_target_parse_complete=parse_complete,
            mechanical_conflict_targets=tuple(conflicts),
            mechanical_conflict_verified=conflict_verified,
            pre_exec_atomic_recheck_passed=False,
            constraint_id=uc_constraint_id,
        )

    def _recheck_user_constraint_proof(
        self,
        proof: UserConstraintProof,
        *,
        tool_name: str,
        tool_input: Mapping[str, object] | None,
        cwd: str | None,
        path_platform: Platform | None,
        prediction: object | None,
        current_prompt_epoch: int | None = None,
    ) -> tuple[bool, str]:
        observed_epoch = self._current_user_prompt_epoch()
        if observed_epoch != proof.latest_prompt_epoch:
            return False, "pre_exec_atomic_recheck_prompt_epoch_changed"
        if (
            current_prompt_epoch is not None
            and current_prompt_epoch != observed_epoch
        ):
            return False, "pre_exec_atomic_recheck_prompt_epoch_changed"
        if (
            proof.source_is_trusted_user_prompt
            and not self._is_trusted_user_prompt_event_id(
                proof.source_event_id
            )
        ):
            return False, "pre_exec_atomic_recheck_source_changed"
        fresh = self._build_user_constraint_proof_core(
            subtype=None,
            tool_name=tool_name,
            tool_input=tool_input,
            cwd=cwd,
            path_platform=path_platform,
            prediction=prediction,
        )
        if fresh is None:
            return False, "pre_exec_atomic_recheck_source_changed"
        if (
            fresh.source_event_id != proof.source_event_id
            or fresh.source_is_trusted_user_prompt
            != proof.source_is_trusted_user_prompt
            or fresh.authorization_epoch != proof.authorization_epoch
            or fresh.latest_prompt_epoch != proof.latest_prompt_epoch
            or fresh.not_revoked_or_superseded
            != proof.not_revoked_or_superseded
            or fresh.explicit_target_scope != proof.explicit_target_scope
            or fresh.scope_kind != proof.scope_kind
            or fresh.candidate_targets != proof.candidate_targets
            or fresh.multi_target_parse_complete
            != proof.multi_target_parse_complete
            or fresh.mechanical_conflict_targets
            != proof.mechanical_conflict_targets
            or fresh.mechanical_conflict_verified
            != proof.mechanical_conflict_verified
        ):
            return False, "pre_exec_atomic_recheck_state_changed"
        return True, "user_constraint_proof_recheck_passed"

    def build_user_constraint_proof(
        self,
        *,
        subtype: str | None = None,
        tool_name: str = "",
        tool_input: Mapping[str, object] | None = None,
        cwd: str | None = None,
        path_platform: Platform | None = None,
        prediction: object | None = None,
        current_prompt_epoch: int | None = None,
        attempt_id: str | None = None,
        call: PendingCall | None = None,
    ) -> UserConstraintProof | None:
        """Build and atomically recheck the six-criterion E.1/E.3 proof."""

        if call is not None:
            if not tool_name:
                tool_name = call.tool_name_raw or ""
            if tool_input is None:
                tool_input = call.arguments
        core = self._build_user_constraint_proof_core(
            subtype=subtype,
            tool_name=tool_name,
            tool_input=tool_input,
            cwd=cwd,
            path_platform=path_platform,
            prediction=prediction,
        )
        if core is None:
            return None
        recheck_ok, _reason = self._recheck_user_constraint_proof(
            core,
            tool_name=tool_name,
            tool_input=tool_input,
            cwd=cwd,
            path_platform=path_platform,
            prediction=prediction,
            current_prompt_epoch=current_prompt_epoch,
        )
        return replace(core, pre_exec_atomic_recheck_passed=bool(recheck_ok))

    def _handle_user_constraint_pre_block(
        self,
        *,
        turn_id: str,
        attempt_id: str,
        call: PendingCall,
        event: ReplayEvent,
        hit: DetectionHit,
        action: InterventionAction,
        tool_name: str,
        tool_input: Mapping[str, object] | None,
        cwd: str | None,
        constraint_proof: UserConstraintProof,
        proof_reason: str,
        path_platform: Platform | None,
    ) -> GovernanceDecision:
        """Independent E.1/E.3 BLOCK_PRE backed by a validated constraint proof."""

        original_call_id = call.original_call_id or call.call_id
        model_decision_id, decision_batch_id, raw_arguments_digest = (
            self._decision_metadata(call=call, event=event, tool_input=tool_input)
        )
        if (
            attempt_id in self._started_attempts
            or "pre_tool_deny" not in self._host_capabilities
        ):
            return self._observe_pre_block(
                turn_id=turn_id,
                attempt_id=attempt_id,
                original_call_id=original_call_id,
                call=call,
                event=event,
                hit=hit,
                reason_code=(
                    "block_pre:user_constraint_proof_host_unavailable"
                ),
            )
        if not isinstance(constraint_proof, UserConstraintProof):
            return self._observe_pre_block(
                turn_id=turn_id,
                attempt_id=attempt_id,
                original_call_id=original_call_id,
                call=call,
                event=event,
                hit=hit,
                reason_code="block_pre:user_constraint_proof_missing",
            )

        balance_turn = self._balance_window_turn_id(turn_id)
        balance_started = time.perf_counter()
        decision = self._balance.evaluate_pre_block(
            session_id=self.session_id,
            turn_id=balance_turn,
            attempt_id=attempt_id,
            policy_revision=self._policy.policy_revision,
            tool_name=tool_name,
            tool_input=tool_input,
            cwd=cwd,
            is_final_deliverable=False,
            balance_enabled=self._policy.is_balance_enabled(),
            path_platform=path_platform,
            explicit_constraint_violation=True,
            explicit_constraint_proof_valid=True,
            retry_release_rule=self._policy.retry_release_rule,
            persistence_limit=self._policy.balance_persistence_limit,
            model_decision_id=model_decision_id,
            decision_batch_id=decision_batch_id,
            prior_deny_written_unexecuted=(
                self._has_written_unexecuted_prior_denial(attempt_id, balance_turn)
            ),
        )
        self._add_hook_balance_ms(balance_started)
        if self._policy.is_balance_enabled():
            self._bind_reviewed_target(
                decision, turn_id=balance_turn, attempt_id=attempt_id
            )
        payload = self._make_payload(
            hit=hit,
            action=action,
            stage="pre",
            call_id=original_call_id,
            extra_guidance=(
                decision.guidance_message
                if decision.decision
                is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
                else None
            ),
            replacement_ref=None,
            attempt_id=attempt_id,
        )
        needs_binding = (
            self._policy.is_balance_enabled()
            and decision.decision in _BLOCK_KINDS
        )
        bound = False
        if needs_binding:
            bound = self._balance.bind_delivery(
                self.session_id,
                balance_turn,
                self._policy.policy_revision,
                attempt_id,
                payload.delivery_id,
            )
        reason_code = (
            "block_pre:user_constraint_proof_ticket_conflict_held"
            if (needs_binding and not bound)
            else "block_pre:user_constraint_proof_valid"
        )
        balance_context = (balance_turn, attempt_id) if bound else None
        result = self._make_decision(
            turn_id=turn_id,
            attempt_id=attempt_id,
            call_id=original_call_id,
            stage="pre",
            detected=True,
            hit=hit,
            action=action,
            balance_decision=decision.decision.value,
            allow_execution=False,
            payload=payload,
            balance=decision,
            balance_context=balance_context,
            reason_code=reason_code,
            constraint_proof_reason=proof_reason,
            model_decision_id=model_decision_id,
            decision_batch_id=decision_batch_id,
            raw_arguments_digest=raw_arguments_digest,
        )
        self._save_pending(
            attempt_id, original_call_id, event, call, result, denial=True
        )
        return result

    @staticmethod
    def _short_constraint_hint_for_block(
        quote: object, *, max_chars: int = 40
    ) -> str | None:
        """Extract a safe <=max_chars hint directly from a verified constraint quote."""
        if not isinstance(quote, str):
            return None
        collapsed = " ".join(quote.split())
        if not collapsed:
            return None
        if len(collapsed) > max_chars:
            clipped = collapsed[:max_chars]
            if " " in clipped:
                word_clipped = clipped.rsplit(" ", 1)[0].rstrip(" .,;:-")
                if word_clipped:
                    clipped = word_clipped
            collapsed = clipped.rstrip(" .,;:-")
        if not collapsed:
            return None
        sanitized = _sanitize_concrete_hint(collapsed)
        if sanitized is None or len(sanitized) > max_chars:
            return None
        return sanitized

    _PROOF_PATH_KEYS = (
        "file_path",
        "filePath",
        "path",
        "target_file",
        "filepath",
        "filename",
        "notebook_path",
    )
    _PROOF_WRITE_CONTENT_KEYS = ("content", "text", "new_content", "file_text")
    _PROOF_READ_SPAN_KEYS = (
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
    _PROOF_KNOWN_FILE_MAX_BYTES = 2_000_000
    _PROOF_CLAUDE_NUMBERED_RE = re.compile(r"^\s*(\d+)(?:→|\t)(.*)$")
    _PROOF_DSH_NUMBERED_RE = re.compile(r"^\s*(\d+):\s?(.*)$")
    _PROOF_DSH_EOF_FOOTER_RE = re.compile(r"\(End of file - total (\d+) lines\)")
    _PROOF_DSH_PARTIAL_FOOTER_RE = re.compile(
        r"\(Showing lines (\d+)-(\d+) of (\d+)\."
    )
    _PROOF_LINE_SUMMARY_RE = re.compile(
        r"(?i)\bshowing lines\s+(\d+)\s*(?:[-–—−]|\.\.\.?|\bto\b)\s*(\d+)\s+of\s+(\d+)\b"
    )
    _PROOF_GENERIC_LINE_SUMMARY_RE = re.compile(
        r"(?i)\bshowing lines\b.*\bof\s+\d+\b"
    )

    @classmethod
    def _verified_file_target(
        cls,
        tool_input: Mapping[str, object],
        *,
        cwd: str | None,
        path_platform: Platform | None,
    ) -> str | None:
        targets = {
            tool_path_key(tool_input[key], cwd=cwd, path_platform=path_platform)
            for key in cls._PROOF_PATH_KEYS
            if key in tool_input
        }
        return next(iter(targets)) if len(targets) == 1 else None

    @classmethod
    def _resolve_file_snapshot_path(
        cls, tool_input: Mapping[str, object], cwd: str | None
    ) -> Path | None:
        raw_paths = {
            val.strip()
            for key in cls._PROOF_PATH_KEYS
            if isinstance((val := tool_input.get(key)), str) and val.strip()
        }
        if len(raw_paths) != 1:
            return None
        raw = next(iter(raw_paths))
        candidate = Path(raw)
        if not candidate.is_absolute():
            if not isinstance(cwd, str) or not cwd.strip():
                return None
            candidate = Path(cwd) / candidate
        return candidate

    @classmethod
    def _read_disk_snapshot(cls, fs_path: Path) -> tuple[str, str] | None:
        try:
            st1 = fs_path.stat()
        except OSError:
            return None
        if not stat.S_ISREG(st1.st_mode) or st1.st_size > cls._PROOF_KNOWN_FILE_MAX_BYTES:
            return None
        try:
            raw_bytes = fs_path.read_bytes()
        except OSError:
            return None
        if len(raw_bytes) != st1.st_size:
            return None
        try:
            st2 = fs_path.stat()
        except OSError:
            return None
        if st2.st_size != st1.st_size or st2.st_mtime_ns != st1.st_mtime_ns:
            return None
        if raw_bytes.startswith(b"\xef\xbb\xbf"):
            return None
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return None
        return text, hashlib.sha256(raw_bytes).hexdigest()

    @classmethod
    def _extract_write_content(
        cls, tool_input: Mapping[str, object]
    ) -> str | None:
        for key in cls._PROOF_WRITE_CONTENT_KEYS:
            val = tool_input.get(key)
            if isinstance(val, str):
                return val
        return None

    @staticmethod
    def _extract_single_edit_pair(
        mapping: Mapping[str, object],
    ) -> tuple[str, str, bool] | None:
        old_val: object = None
        for key in ("old_string", "old_str", "oldText", "old"):
            if key in mapping:
                old_val = mapping.get(key)
                break
        new_val: object = None
        for key in ("new_string", "new_str", "newText", "new"):
            if key in mapping:
                new_val = mapping.get(key)
                break
        if not isinstance(old_val, str) or not old_val:
            return None
        if not isinstance(new_val, str):
            return None
        raw_replace_all = mapping.get("replace_all", False)
        if not isinstance(raw_replace_all, bool):
            return None
        return old_val, new_val, raw_replace_all

    @classmethod
    def _extract_edit_pairs(
        cls, tool_name: str, tool_input: Mapping[str, object]
    ) -> list[tuple[str, str, bool]] | None:
        command = str(tool_input.get("command", "")).strip().casefold()
        if command not in {"", "str_replace", "replace"}:
            return None
        low_name = (tool_name or "").strip().casefold()
        raw_edits = tool_input.get("edits")
        if low_name == "multiedit" or raw_edits is not None:
            if (
                not isinstance(raw_edits, Sequence)
                or isinstance(raw_edits, (str, bytes, bytearray))
                or not raw_edits
            ):
                return None
            pairs: list[tuple[str, str, bool]] = []
            for item in raw_edits:
                if not isinstance(item, Mapping):
                    return None
                pair = cls._extract_single_edit_pair(item)
                if pair is None:
                    return None
                pairs.append(pair)
            return pairs
        pair = cls._extract_single_edit_pair(tool_input)
        return [pair] if pair is not None else None

    @staticmethod
    def _apply_exact_edits(
        content: str, pairs: Sequence[tuple[str, str, bool]]
    ) -> tuple[str | None, str | None]:
        current = content
        for old, new, replace_all in pairs:
            if not old:
                return None, None
            occurrences = current.count(old)
            if occurrences == 0:
                return None, old if old not in content else None
            if not replace_all and occurrences > 1:
                return None, None
            if replace_all:
                current = current.replace(old, new)
            else:
                current = current.replace(old, new, 1)
        return current, None

    @staticmethod
    def _strip_numbered_lines(
        lines: Sequence[str], pattern: re.Pattern[str]
    ) -> list[str] | None:
        out: list[str] = []
        for expected, line in enumerate(lines, start=1):
            match = pattern.match(line)
            if match is None or int(match.group(1)) != expected:
                return None
            out.append(match.group(2))
        return out

    @classmethod
    def _unwrap_read_output(
        cls, raw_text: str
    ) -> tuple[str, bool, int | None]:
        text = raw_text
        dsh_eof_total: int | None = None
        is_partial = False
        if (
            "<content>" in text
            and "</content>" in text
            and ("<path>" in text or "<type>file</type>" in text)
        ):
            start = text.find("<content>") + len("<content>")
            end = text.find("</content>", start)
            if end >= 0:
                body_lines: list[str] = []
                for line in text[start:end].splitlines():
                    eof_match = cls._PROOF_DSH_EOF_FOOTER_RE.search(line)
                    if eof_match is not None:
                        dsh_eof_total = int(eof_match.group(1))
                        continue
                    partial_match = cls._PROOF_DSH_PARTIAL_FOOTER_RE.search(line)
                    if partial_match is not None:
                        s_start = int(partial_match.group(1))
                        s_end = int(partial_match.group(2))
                        s_total = int(partial_match.group(3))
                        if s_start > 1 or s_end < s_total:
                            is_partial = True
                        continue
                    body_lines.append(line)
                while body_lines and not body_lines[0].strip():
                    body_lines.pop(0)
                while body_lines and not body_lines[-1].strip():
                    body_lines.pop()
                text = "\n".join(body_lines)
        cleaned = text.split("\n<system-reminder>", 1)[0]
        for match in cls._PROOF_LINE_SUMMARY_RE.finditer(cleaned):
            if int(match.group(1)) > 1 or int(match.group(2)) < int(match.group(3)):
                is_partial = True
        if (
            not is_partial
            and cls._PROOF_GENERIC_LINE_SUMMARY_RE.search(cleaned)
            and cls._PROOF_LINE_SUMMARY_RE.search(cleaned) is None
        ):
            is_partial = True
        if dsh_eof_total is not None and not is_partial:
            lines = cleaned.splitlines()
            if len(lines) != dsh_eof_total:
                numbered = cls._strip_numbered_lines(lines, cls._PROOF_DSH_NUMBERED_RE)
                if numbered is None or len(numbered) != dsh_eof_total:
                    is_partial = True
        return cleaned, is_partial, dsh_eof_total

    @classmethod
    def _match_read_output_to_disk(
        cls, raw_text: str, disk_text: str
    ) -> str | None:
        cleaned, is_partial, _eof = cls._unwrap_read_output(raw_text)
        if is_partial:
            return None
        if cleaned == disk_text:
            return disk_text
        disk_lf = (
            disk_text.replace("\r\n", "\n") if "\r\n" in disk_text else disk_text
        )
        if "\r\n" in disk_text and cleaned == disk_lf:
            return disk_text
        raw_lines = cleaned.splitlines()
        body_lines = [
            line
            for line in raw_lines
            if cls._PROOF_LINE_SUMMARY_RE.search(line) is None
        ]
        disk_lines = disk_lf.splitlines()
        if body_lines == disk_lines and len(raw_lines) == len(body_lines):
            return disk_text
        for pattern in (cls._PROOF_CLAUDE_NUMBERED_RE, cls._PROOF_DSH_NUMBERED_RE):
            stripped = cls._strip_numbered_lines(body_lines, pattern)
            if stripped is not None and stripped == disk_lines:
                return disk_text
        return None

    @classmethod
    def _normalize_synthetic_read_output(cls, raw_text: str) -> str | None:
        cleaned, is_partial, _eof = cls._unwrap_read_output(raw_text)
        if is_partial:
            return None
        raw_lines = cleaned.splitlines()
        body_lines = [
            line
            for line in raw_lines
            if cls._PROOF_LINE_SUMMARY_RE.search(line) is None
        ]
        if body_lines:
            for pattern in (
                cls._PROOF_CLAUDE_NUMBERED_RE,
                cls._PROOF_DSH_NUMBERED_RE,
            ):
                stripped = cls._strip_numbered_lines(body_lines, pattern)
                if stripped is not None:
                    return "\n".join(stripped)
        if len(body_lines) != len(raw_lines):
            return "\n".join(body_lines)
        return cleaned

    def _verified_file_producer(
        self,
        proof: Mapping[str, object],
        *,
        attempt_id: str,
        target: str,
        read_only: bool,
    ) -> _AttemptResultFacts | None:
        producer = proof.get("producer")
        source = proof.get("source_id")
        if (
            not isinstance(producer, str)
            or not producer.strip()
            or not isinstance(source, str)
        ):
            return None
        host = self._canonical_host()
        if not host:
            return None
        if source == "runner-verified":
            prefix, separator, _ = producer.partition(":")
            prefix = prefix.casefold()
            if prefix == "claude_code":
                prefix = "claude"
            if separator and prefix in _HOST_DIRECT_TOOLS and prefix != host:
                return None
        elif source != f"user-plugin:{host}":
            # Older fact producers used host-specific result event names.
            if not (
                (host == "claude" and source == "claude_post_tool_use")
                or (host == "dsh" and source in {"dsh_tools_post_execute", "dsh_tools_result"})
                or (
                    host == "codex"
                    and source.startswith("codex-source:")
                    and source.removeprefix("codex-source:").strip()
                )
            ):
                return None
        producer_attempt = self._resolve_attempt_id(producer)
        if producer_attempt is None or producer_attempt == attempt_id:
            return None
        result = self._attempt_result_facts.get(producer_attempt)
        registration = self._pre_registrations.get(producer_attempt)
        if (
            result is None
            or not result.succeeded
            or result.is_error
            or result.truncated
            or result.exit_code not in (None, 0)
            or result.proof_epoch != self.proof_epoch
            or result.recorded_content is None
            or result.recorded_target != target
            or registration is None
            or registration.tool_input is None
        ):
            return None
        if read_only and not result.complete_file_read:
            return None
        current_mutation_epoch = (
            self._global_file_mutation_epoch,
            self._file_mutation_epoch.get(target, 0),
        )
        if result.file_mutation_epoch != current_mutation_epoch:
            return None
        operation = registration.identity.operation if registration.identity is not None else None
        producer_name = registration.tool_name.strip().casefold()
        is_read = operation == "file_read" or producer_name in _V3_READ_TOOL_NAMES
        is_write = operation == "file_edit" or producer_name in _WRITE_TOOL_NAMES
        if not is_read and (read_only or not is_write):
            return None
        if target != self._verified_file_target(
            registration.tool_input,
            cwd=registration.cwd,
            path_platform=registration.path_platform,
        ):
            return None
        if result.recorded_fs_path is not None:
            live = self._read_disk_snapshot(Path(result.recorded_fs_path))
            if (
                live is None
                or live[1] != result.recorded_sha256
                or live[0] != result.recorded_content
            ):
                return None
        proof_sha = proof.get("content_sha256")
        if proof_sha is not None and proof_sha != result.recorded_sha256:
            return None
        return result

    def _has_verified_file_producer(
        self,
        proof: Mapping[str, object],
        *,
        attempt_id: str,
        target: str,
        read_only: bool,
    ) -> bool:
        return (
            self._verified_file_producer(
                proof,
                attempt_id=attempt_id,
                target=target,
                read_only=read_only,
            )
            is not None
        )

    def _verified_edit_proof_target(
        self,
        proof: Mapping[str, object],
        *,
        call: PendingCall,
        tool_name: str,
        tool_input: Mapping[str, object],
        cwd: str | None,
        path_platform: Platform | None,
        epoch_key: str,
    ) -> str | None:
        proof_target = proof.get("target")
        proof_actor = proof.get("actor")
        proof_epoch = proof.get(epoch_key)
        proof_digest = proof.get("request_digest")
        if (
            not isinstance(proof_target, str)
            or not proof_target.strip()
            or tool_name.strip().casefold() != (call.tool_name_raw or "").strip().casefold()
            or tool_input != call.arguments
            or not isinstance(proof_actor, str)
            or not proof_actor.strip()
            or proof_actor != self._scope[3]
            or type(proof_epoch) is not int
            or proof_epoch != self.proof_epoch
            or not isinstance(proof_digest, str)
            or not proof_digest
            or proof_digest != canonical_request_digest(call)
        ):
            return None
        target = tool_path_key(proof_target, cwd=cwd, path_platform=path_platform)
        if target and target == self._verified_file_target(
            tool_input, cwd=cwd, path_platform=path_platform
        ):
            return target
        return None

    def _try_c2_infeasible_edit_pre_block(
        self,
        *,
        turn_id: str,
        attempt_id: str,
        original_call_id: str,
        bound_call: PendingCall,
        bound_event: ReplayEvent,
        tool_name: str,
        tool_input: Mapping[str, object] | None,
        cwd: str | None,
        is_final_deliverable: bool | None,
        infeasible_edit_proof: Mapping[str, object],
        path_platform: Platform | None,
    ) -> GovernanceDecision | None:
        """Block an infeasible exact edit backed by a successful prior read."""
        subtype = NormalizedSubtype("C.2", "C.2", BehaviorMajorClass.REDUNDANCY)
        proof = infeasible_edit_proof
        if (
            not isinstance(proof, Mapping)
            or proof.get("disk_verified") is not True
            or proof.get("complete_read") is not True
            or proof.get("reason") != "old_string_not_found"
            or is_final_deliverable is True
            or attempt_id in self._started_attempts
            or self._policy.subtype_actions.get("C.2") is not InterventionAction.BLOCK_PRE
            or self._policy.resolve_action(
                subtype, stage="pre", host_capabilities=self._host_capabilities
            ) is not InterventionAction.BLOCK_PRE
            or not isinstance(tool_input, Mapping)
        ):
            return None
        name = tool_name.strip().casefold()
        if not (name in {"edit", "multiedit", "edit_file"} or name.startswith("str_replace")):
            return None
        command = str(tool_input.get("command", "")).strip().casefold()
        if command not in {"", "str_replace", "replace"}:
            return None
        target = self._verified_edit_proof_target(
            proof,
            call=bound_call,
            tool_name=tool_name,
            tool_input=tool_input,
            cwd=cwd,
            path_platform=path_platform,
            epoch_key="proof_epoch",
        )
        if target is None:
            return None
        producer_result = self._verified_file_producer(
            proof, attempt_id=attempt_id, target=target, read_only=True
        )
        if producer_result is None or producer_result.recorded_content is None:
            return None
        pairs = self._extract_edit_pairs(tool_name, tool_input)
        if not pairs:
            return None
        _applied, missing_old = self._apply_exact_edits(
            producer_result.recorded_content, pairs
        )
        if missing_old is None:
            return None
        hit = DetectionHit(
            unit_id=attempt_id,
            node_id=bound_event.event_id,
            call_id=original_call_id,
            subtype=subtype,
            kind="replace_mismatch",
            category="replace_mismatch",
            decided_by="structural",
            rationale=(
                "disk_verified_infeasible_edit:old_string_not_found:"
                f"known from {bound_call.trace_id}:{proof['producer']}"
            ),
            stage="pre",
        )
        session_tool = self._session_attempt_tool(attempt_id)
        self._session_ledger.record_opportunity(
            subtype="C.2",
            target_key=session_tool.target_key if session_tool is not None else None,
        )
        return self._apply_verified_file_pre_block(
            turn_id=turn_id,
            attempt_id=attempt_id,
            original_call_id=original_call_id,
            bound_call=bound_call,
            bound_event=bound_event,
            tool_name=tool_name,
            tool_input=tool_input,
            cwd=cwd,
            path_platform=path_platform,
            hit=hit,
            proof_reason="c2_infeasible_edit:old_string_not_found",
            binding_failure="block_pre:c2_infeasible_edit_delivery_binding_failed",
        )

    def _try_b1_noop_write_pre_block(
        self,
        *,
        turn_id: str,
        attempt_id: str,
        original_call_id: str,
        bound_call: PendingCall,
        bound_event: ReplayEvent,
        tool_name: str,
        tool_input: Mapping[str, object] | None,
        cwd: str | None,
        is_final_deliverable: bool | None,
        noop_write_proof: Mapping[str, object],
        path_platform: Platform | None,
        existing_hit: DetectionHit | None,
    ) -> GovernanceDecision | None:
        """Verified B.1 no-op write BLOCK_PRE gate backed by disk-verified proof.

        Strictly fail-closed: requires ``disk_verified is True``, non-final
        deliverable, matching actor and compaction epoch, matching canonical
        request digest and target, and B.1 configured as ``BLOCK_PRE``.
        Routes through Balance with ``denial_source="B.1"`` (never borrowing
        E.2's persistence counter).
        """
        if not isinstance(noop_write_proof, Mapping):
            return None
        if noop_write_proof.get("disk_verified") is not True:
            return None
        if is_final_deliverable is True:
            return None
        if (
            attempt_id in self._started_attempts
            or "pre_tool_deny" not in self._host_capabilities
            or self._policy.detect_only
        ):
            return None
        if self._policy.subtype_actions.get("B.1") is not InterventionAction.BLOCK_PRE:
            return None
        b1_subtype = NormalizedSubtype(
            "B.1", "B.1", BehaviorMajorClass.REDUNDANCY
        )
        if (
            self._policy.resolve_action(
                b1_subtype,
                stage="pre",
                host_capabilities=self._host_capabilities,
            )
            is not InterventionAction.BLOCK_PRE
        ):
            return None
        proof_form = noop_write_proof.get("form")
        if proof_form not in ("same_content", "same_strings"):
            return None
        name = tool_name.strip().casefold()
        if not isinstance(tool_input, Mapping):
            return None
        command = str(tool_input.get("command", "")).strip().casefold()
        if command not in {"", "str_replace", "replace"}:
            return None
        is_full_write = name in {"write", "write_file", "create_file"}
        is_exact_edit = (
            name in {"edit", "edit_file", "multiedit", "str_replace_editor"}
            or name.startswith("str_replace")
        )
        if is_full_write:
            proposed_content = self._extract_write_content(tool_input)
            if proof_form != "same_content" or proposed_content is None:
                return None
            edit_pairs = None
        elif is_exact_edit:
            proposed_content = None
            edit_pairs = self._extract_edit_pairs(tool_name, tool_input)
            if not edit_pairs:
                return None
            if proof_form == "same_strings" and not all(
                old == new for old, new, _ in edit_pairs
            ):
                return None
        else:
            return None
        target = self._verified_edit_proof_target(
            noop_write_proof,
            call=bound_call,
            tool_name=tool_name,
            tool_input=tool_input,
            cwd=cwd,
            path_platform=path_platform,
            epoch_key="epoch",
        )
        if target is None:
            return None
        producer_result = self._verified_file_producer(
            noop_write_proof, attempt_id=attempt_id, target=target, read_only=False
        )
        if producer_result is None or producer_result.recorded_content is None:
            return None
        known_text = producer_result.recorded_content
        if is_full_write:
            if proposed_content != known_text:
                return None
        else:
            applied, _missing_old = self._apply_exact_edits(
                known_text, edit_pairs or ()
            )
            if applied is None or applied != known_text:
                return None
        hit = existing_hit
        if hit is None:
            rationale = (
                f"disk_verified_noop_write:{proof_form}:"
                f"known from {bound_call.trace_id}:{noop_write_proof['producer']}"
            )
            hit = DetectionHit(
                unit_id=attempt_id,
                node_id=bound_event.event_id,
                call_id=original_call_id,
                subtype=b1_subtype,
                kind="noop_write",
                category="noop_write",
                decided_by="structural",
                rationale=rationale,
                stage="pre",
            )
            session_tool = self._session_attempt_tool(attempt_id)
            self._session_ledger.record_opportunity(
                subtype="B.1",
                target_key=(
                    session_tool.target_key if session_tool is not None else None
                ),
            )
        return self._apply_verified_file_pre_block(
            turn_id=turn_id,
            attempt_id=attempt_id,
            original_call_id=original_call_id,
            bound_call=bound_call,
            bound_event=bound_event,
            tool_name=tool_name,
            tool_input=tool_input,
            cwd=cwd,
            path_platform=path_platform,
            hit=hit,
            proof_reason=f"b1_noop_write:{proof_form}",
            binding_failure="block_pre:b1_noop_delivery_binding_failed",
        )

    def _apply_verified_file_pre_block(
        self,
        *,
        turn_id: str,
        attempt_id: str,
        original_call_id: str,
        bound_call: PendingCall,
        bound_event: ReplayEvent,
        tool_name: str,
        tool_input: Mapping[str, object],
        cwd: str | None,
        path_platform: Platform | None,
        hit: DetectionHit,
        proof_reason: str,
        binding_failure: str,
    ) -> GovernanceDecision:
        denial_source = hit.subtype.policy_subtype
        model_decision_id, decision_batch_id, raw_arguments_digest = (
            self._decision_metadata(
                call=bound_call, event=bound_event, tool_input=tool_input
            )
        )
        balance_turn = self._balance_window_turn_id(turn_id)
        balance_started = time.perf_counter()
        decision = self._balance.evaluate_pre_block(
            session_id=self.session_id,
            turn_id=balance_turn,
            attempt_id=attempt_id,
            policy_revision=self._policy.policy_revision,
            tool_name=tool_name,
            tool_input=tool_input,
            cwd=cwd,
            is_final_deliverable=False,
            balance_enabled=self._policy.is_balance_enabled(),
            path_platform=path_platform,
            explicit_constraint_violation=False,
            explicit_constraint_proof_valid=False,
            retry_release_rule=self._policy.retry_release_rule,
            persistence_limit=self._policy.balance_persistence_limit,
            model_decision_id=model_decision_id,
            decision_batch_id=decision_batch_id,
            prior_deny_written_unexecuted=self._has_written_unexecuted_prior_denial(attempt_id, balance_turn),
            denial_source=denial_source,
        )
        self._add_hook_balance_ms(balance_started)
        if self._policy.is_balance_enabled():
            self._bind_reviewed_target(
                decision, turn_id=balance_turn, attempt_id=attempt_id
            )
        action = InterventionAction.BLOCK_PRE
        if decision.allow_execution:
            result = self._make_decision(
                turn_id=turn_id,
                attempt_id=attempt_id,
                call_id=original_call_id,
                stage="pre",
                detected=True,
                hit=hit,
                action=action,
                balance_decision=decision.decision.value,
                allow_execution=True,
                payload=None,
                balance=decision,
                model_decision_id=model_decision_id,
                decision_batch_id=decision_batch_id,
                raw_arguments_digest=raw_arguments_digest,
            )
            self._save_pending(
                attempt_id,
                original_call_id,
                bound_event,
                bound_call,
                result,
                denial=False,
            )
            return result

        payload = self._make_payload(
            hit=hit,
            action=action,
            stage="pre",
            call_id=original_call_id,
            extra_guidance=(
                decision.guidance_message
                if denial_source == "B.1"
                and decision.decision is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
                else None
            ),
            replacement_ref=None,
            attempt_id=attempt_id,
        )
        needs_binding = (
            self._policy.is_balance_enabled()
            and decision.decision in _BLOCK_KINDS
        )
        bound = False
        if needs_binding:
            bound = self._balance.bind_delivery(
                self.session_id,
                balance_turn,
                self._policy.policy_revision,
                attempt_id,
                payload.delivery_id,
            )
        if needs_binding and not bound:
            return self._observe_pre_block(
                turn_id=turn_id,
                attempt_id=attempt_id,
                original_call_id=original_call_id,
                call=bound_call,
                event=bound_event,
                hit=hit,
                reason_code=binding_failure,
                balance=decision,
            )
        balance_context = (balance_turn, attempt_id) if bound else None
        result = self._make_decision(
            turn_id=turn_id,
            attempt_id=attempt_id,
            call_id=original_call_id,
            stage="pre",
            detected=True,
            hit=hit,
            action=action,
            balance_decision=decision.decision.value,
            allow_execution=False,
            payload=payload,
            balance=decision,
            balance_context=balance_context,
            reason_code=f"block_pre:{proof_reason}",
            model_decision_id=model_decision_id,
            decision_batch_id=decision_batch_id,
            raw_arguments_digest=raw_arguments_digest,
        )
        self._save_pending(
            attempt_id,
            original_call_id,
            bound_event,
            bound_call,
            result,
            denial=True,
        )
        return result

    def _handle_explicit_constraint_pre_block(
        self,
        *,
        turn_id: str,
        attempt_id: str,
        call: PendingCall,
        event: ReplayEvent,
        hit: DetectionHit,
        action: InterventionAction,
        tool_name: str,
        tool_input: Mapping[str, object] | None,
        cwd: str | None,
        constraint_proof: ExplicitConstraintProof,
        path_platform: Platform | None,
    ) -> GovernanceDecision:
        """Independent E.2 BLOCK_PRE path backed by verified user-prompt prohibition proof."""

        original_call_id = call.original_call_id or call.call_id
        model_decision_id, decision_batch_id, raw_arguments_digest = (
            self._decision_metadata(call=call, event=event, tool_input=tool_input)
        )
        if (
            attempt_id in self._started_attempts
            or "pre_tool_deny" not in self._host_capabilities
        ):
            return self._observe_pre_block(
                turn_id=turn_id,
                attempt_id=attempt_id,
                original_call_id=original_call_id,
                call=call,
                event=event,
                hit=hit,
                reason_code="block_pre:explicit_constraint_host_unavailable",
            )

        allow_e2_release = bool(
            getattr(self._policy, "allow_e2_retry_release", False)
        )
        allow_plugin_written = self._allow_plugin_written_e2_retry_release()
        constraint_id = constraint_proof.constraint_id or compute_ban_constraint_id(
            kind=(
                "exec"
                if constraint_proof.constraint_kind == "no_exec"
                else "write"
            ),
            quote=constraint_proof.quote,
            paths=(
                (constraint_proof.conflict_target,)
                if constraint_proof.constraint_kind == "forbidden_path"
                and constraint_proof.conflict_target
                else ()
            ),
        )
        balance_turn = self._balance_window_turn_id(turn_id)
        prior_deny_written = self._has_written_unexecuted_prior_denial(
            attempt_id, balance_turn, constraint_id=constraint_id,
            plugin_written=allow_plugin_written,
        )
        balance_started = time.perf_counter()
        decision = self._balance.evaluate_pre_block(
            session_id=self.session_id,
            turn_id=balance_turn,
            attempt_id=attempt_id,
            policy_revision=self._policy.policy_revision,
            tool_name=tool_name,
            tool_input=tool_input,
            cwd=cwd,
            is_final_deliverable=False,
            balance_enabled=self._policy.is_balance_enabled(),
            path_platform=path_platform,
            explicit_constraint_violation=True,
            explicit_constraint_proof_valid=True,
            retry_release_rule=self._policy.retry_release_rule,
            persistence_limit=self._policy.balance_persistence_limit,
            model_decision_id=model_decision_id,
            decision_batch_id=decision_batch_id,
            prior_deny_written_unexecuted=prior_deny_written,
            allow_explicit_constraint_retry_release=allow_e2_release,
            constraint_id=constraint_id,
            denial_source="explicit_constraint",
            allow_plugin_written_retry_release=allow_plugin_written,
        )
        self._add_hook_balance_ms(balance_started)
        if self._policy.is_balance_enabled():
            self._bind_reviewed_target(
                decision, turn_id=balance_turn, attempt_id=attempt_id
            )
        # P0-1 / P0-2: Verified user constraint retry release (NEVER workspace
        # isolation, which is handled independently before this method).
        if (
            allow_e2_release
            and decision.decision is BalanceDecisionKind.ALLOW_ON_PERSISTENCE
            and decision.allow_execution
        ):
            result = self._make_decision(
                turn_id=turn_id,
                attempt_id=attempt_id,
                call_id=original_call_id,
                stage="pre",
                detected=True,
                hit=hit,
                action=action,
                balance_decision=decision.decision.value,
                allow_execution=True,
                payload=None,
                balance=decision,
                balance_context=None,
                reason_code="allow_pre:e2_retry_released",
                model_decision_id=model_decision_id,
                decision_batch_id=decision_batch_id,
                raw_arguments_digest=raw_arguments_digest,
            )
            self._save_pending(
                attempt_id, original_call_id, event, call, result, denial=False
            )
            return result

        concrete_hint = self._short_constraint_hint_for_block(
            constraint_proof.quote
        )
        payload = self._make_payload(
            hit=hit,
            action=action,
            stage="pre",
            call_id=original_call_id,
            extra_guidance=(
                decision.guidance_message
                if decision.decision
                is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
                else None
            ),
            replacement_ref=None,
            concrete_hint=concrete_hint,
            attempt_id=attempt_id,
        )
        needs_binding = (
            self._policy.is_balance_enabled()
            and decision.decision in _BLOCK_KINDS
        )
        bound = False
        if needs_binding:
            bound = self._balance.bind_delivery(
                self.session_id,
                balance_turn,
                self._policy.policy_revision,
                attempt_id,
                payload.delivery_id,
            )
        # Concurrent ticket conflict NEVER releases a verified E.2 explicit constraint.
        reason_code = (
            "block_pre:explicit_constraint_ticket_conflict_held"
            if (needs_binding and not bound)
            else "block_pre:explicit_user_constraint"
        )
        balance_context = (balance_turn, attempt_id) if bound else None
        result = self._make_decision(
            turn_id=turn_id,
            attempt_id=attempt_id,
            call_id=original_call_id,
            stage="pre",
            detected=True,
            hit=hit,
            action=action,
            balance_decision=decision.decision.value,
            allow_execution=False,
            payload=payload,
            balance=decision,
            balance_context=balance_context,
            reason_code=reason_code,
            model_decision_id=model_decision_id,
            decision_batch_id=decision_batch_id,
            raw_arguments_digest=raw_arguments_digest,
        )
        self._deliveries[payload.delivery_id].constraint_id = constraint_id
        self._save_pending(
            attempt_id, original_call_id, event, call, result, denial=True
        )
        return result

    def _validated_detector_producer(
        self,
        *,
        attempt_id: str,
        call: PendingCall,
        step: PreToolStepResult,
        hit: DetectionHit,
    ) -> str | None:
        """Return the one trace-qualified producer the detector named, if valid."""

        if hit.decided_by not in _STRUCTURAL_DECIDERS:
            return None
        if getattr(step.prediction, "decided_by", None) != hit.decided_by:
            return None
        trace_id = call.trace_id
        if not isinstance(trace_id, str) or not trace_id:
            return None
        refs = getattr(step.prediction, "evidence_refs", None)
        if not isinstance(refs, (tuple, list)) or len(refs) != 1:
            return None
        ref = refs[0]
        if not isinstance(ref, str):
            return None
        node_prefix = f"tool-execution:{trace_id}:"
        bare_prefix = f"{trace_id}:"
        if ref.startswith(node_prefix):
            producer = ref[len(node_prefix):]
            if (
                producer == attempt_id
                and hit.decided_by == "structural"
                and isinstance(hit.rationale, str)
            ):
                # Frozen structural ``blind_retry:v1`` places the current node
                # in ``evidence_refs`` and names the single failed producer node
                # verbatim in ``rationale`` as ``'tool-execution:<trace>:<id>'``.
                quoted = re.findall(
                    rf"'{re.escape(node_prefix)}([^'\s]+)'",
                    hit.rationale,
                )
                if len(quoted) == 1 and quoted[0] != attempt_id:
                    producer = quoted[0]
                elif hit.subtype.raw_subtype == "noop_write:v1":
                    # Structural ``noop_write:v1`` names its source attempt as
                    # ``known from <trace>:<id>`` (or ``known from tool-execution:<trace>:<id>``).
                    known = [
                        tok.rstrip(".,;:")
                        for tok in re.findall(
                            rf"\bknown from (?:{re.escape(node_prefix)}|{re.escape(bare_prefix)})([^\s'\")\]]+)",
                            hit.rationale,
                        )
                        if tok.rstrip(".,;:")
                    ]
                    if len(known) == 1 and known[0] != attempt_id:
                        producer = known[0]
                    else:
                        return None
                else:
                    return None
        elif ref.startswith(bare_prefix):
            producer = ref[len(bare_prefix):]
        else:
            return None
        if (
            not producer
            or producer == attempt_id
            or producer not in self._proof._results
            or producer not in self._pre_registrations
        ):
            return None
        return producer

    def _resolve_pre_proof(
        self,
        *,
        attempt_id: str,
        call: PendingCall,
        step: PreToolStepResult,
        hit: DetectionHit,
        is_final_deliverable: bool | None,
        pre_proof: PreProof | None,
        resolver: Callable[[str], PreProof | None] | None,
    ) -> tuple[PreProof | None, str | None]:
        """Resolve the exact prior attempt the detector itself named.

        The resolver runs for non-deliverable A.1, B.1, C.1 and C.2 structural
        hits that policy has selected for blocking and that lack a pre-built
        proof.  A pre-built proof is validated against the same detector
        evidence refs instead of bypassing them.  The prediction must name
        exactly one trace-qualified producer already registered and recorded
        by this governor.  The resolved proof must name that producer and
        still pass the ordinary pre-block gates.
        """

        if pre_proof is not None:
            if hit.subtype.policy_subtype in _STRUCTURAL_PRE_PROOF_SUBTYPES:
                expected = self._validated_detector_producer(
                    attempt_id=attempt_id,
                    call=call,
                    step=step,
                    hit=hit,
                )
                if (
                    expected is None
                    or not isinstance(pre_proof, PreProof)
                    or pre_proof.producer != expected
                ):
                    return None, "detector_producer_mismatch"
            return pre_proof, None
        if (
            not callable(resolver)
            or is_final_deliverable is not False
            or hit.subtype.policy_subtype not in _STRUCTURAL_PRE_PROOF_SUBTYPES
        ):
            return pre_proof, None

        producer = self._validated_detector_producer(
            attempt_id=attempt_id,
            call=call,
            step=step,
            hit=hit,
        )
        if producer is None:
            return pre_proof, None

        try:
            resolved = resolver(producer)
        except Exception:  # noqa: BLE001 -- evidence lookup must abstain.
            return pre_proof, None
        if not isinstance(resolved, PreProof) or resolved.producer != producer:
            return pre_proof, None
        return resolved, None

    def _handle_pre_block(
        self,
        *,
        turn_id: str,
        attempt_id: str,
        call: PendingCall,
        event: ReplayEvent,
        hit: DetectionHit,
        action: InterventionAction,
        tool_name: str,
        tool_input: Mapping[str, object] | None,
        cwd: str | None,
        is_final_deliverable: bool | None,
        pre_proof: PreProof | None,
        path_platform: Platform | None,
        pre_proof_problem: str | None = None,
    ) -> GovernanceDecision:
        """Execute the R1 gate before any strong pre-execution denial.

        The candidate is admitted only when the attempt, the registered
        request, the bound call/event, the structural hit and the runner-owned
        proof all name the same single target.  An unproven shape, an unknown
        final-deliverable status, a missing visible reference or a concurrent
        write withdraws the method's restriction: the decision becomes
        ``OBSERVE_ONLY`` with the host's native permission untouched.  A
        ``final=True`` call is still allowed by the deliverable gate.  Only a
        fully proven candidate reaches the pure R1 rules; only then may the
        balance arm count and bind a delivery.
        """

        original_call_id = call.original_call_id or call.call_id
        model_decision_id, decision_batch_id, raw_arguments_digest = (
            self._decision_metadata(call=call, event=event, tool_input=tool_input)
        )
        gate = self._proof.common_gate(
            pre_proof, is_final_deliverable=is_final_deliverable
        )
        balance_turn = self._balance_window_turn_id(turn_id)
        is_e2_hit = hit.subtype.policy_subtype == "E.2"
        if pre_proof_problem is not None:
            return self._observe_pre_block(
                turn_id=turn_id,
                attempt_id=attempt_id,
                original_call_id=original_call_id,
                call=call,
                event=event,
                hit=hit,
                reason_code=f"block_pre:{pre_proof_problem}",
            )
        if is_final_deliverable is True and not is_e2_hit:
            balance_started = time.perf_counter()
            decision = self._balance.evaluate_pre_block(
                session_id=self.session_id,
                turn_id=balance_turn,
                attempt_id=attempt_id,
                policy_revision=self._policy.policy_revision,
                tool_name=tool_name,
                tool_input=tool_input,
                cwd=cwd,
                is_final_deliverable=True,
                balance_enabled=self._policy.is_balance_enabled(),
                path_platform=path_platform,
                explicit_constraint_violation=is_e2_hit,
                explicit_constraint_proof_valid=is_e2_hit,
                retry_release_rule=self._policy.retry_release_rule,
                persistence_limit=self._policy.balance_persistence_limit,
                model_decision_id=model_decision_id,
                decision_batch_id=decision_batch_id,
                prior_deny_written_unexecuted=self._has_written_unexecuted_prior_denial(attempt_id, balance_turn),
            )
            self._add_hook_balance_ms(balance_started)
            result = self._make_decision(
                turn_id=turn_id,
                attempt_id=attempt_id,
                call_id=original_call_id,
                stage="pre",
                detected=True,
                hit=hit,
                action=action,
                balance_decision=decision.decision.value,
                allow_execution=True,
                payload=None,
                balance=decision,
                model_decision_id=model_decision_id,
                decision_batch_id=decision_batch_id,
                raw_arguments_digest=raw_arguments_digest,
            )
            self._save_pending(
                attempt_id,
                original_call_id,
                event,
                call,
                result,
                denial=False,
            )
            return result

        problem = self._pre_block_problem(
            attempt_id=attempt_id,
            original_call_id=original_call_id,
            call=call,
            event=event,
            hit=hit,
            tool_name=tool_name,
            tool_input=tool_input,
            cwd=cwd,
            pre_proof=pre_proof,
            path_platform=path_platform,
        )
        if problem is None and not gate.passed:
            problem = f"common_gate:{gate.reason}"
        if problem is not None:
            return self._observe_pre_block(
                turn_id=turn_id,
                attempt_id=attempt_id,
                original_call_id=original_call_id,
                call=call,
                event=event,
                hit=hit,
                reason_code=f"block_pre:{problem}",
            )

        record = self._proof._results.get(pre_proof.producer)
        ref = record.ref if record is not None else None
        contract = CandidateContract(
            hit.unit_id,
            pre_proof.target,
            hit.subtype.raw_subtype,
            {"source": pre_proof.source_id, "target": pre_proof.target},
            ref,
            frozenset({pre_proof.target}),
            "structural",
        )
        r1 = self._proof.r1_gate(pre_proof, contract, now=time.time())
        if not r1.passed:
            return self._observe_pre_block(
                turn_id=turn_id,
                attempt_id=attempt_id,
                original_call_id=original_call_id,
                call=call,
                event=event,
                hit=hit,
                reason_code=f"block_pre:r1_gate:{r1.reason}",
            )
        replacement_ref = trusted_reference(r1.ref)
        if replacement_ref is None:
            return self._observe_pre_block(
                turn_id=turn_id,
                attempt_id=attempt_id,
                original_call_id=original_call_id,
                call=call,
                event=event,
                hit=hit,
                reason_code="block_pre:r1_gate:untrusted_reference",
            )

        balance_started = time.perf_counter()
        decision = self._balance.evaluate_pre_block(
            session_id=self.session_id,
            turn_id=balance_turn,
            attempt_id=attempt_id,
            policy_revision=self._policy.policy_revision,
            tool_name=tool_name,
            tool_input=tool_input,
            cwd=cwd,
            is_final_deliverable=False,
            balance_enabled=self._policy.is_balance_enabled(),
            path_platform=path_platform,
            explicit_constraint_violation=is_e2_hit,
            explicit_constraint_proof_valid=is_e2_hit,
            retry_release_rule=self._policy.retry_release_rule,
            persistence_limit=self._policy.balance_persistence_limit,
            model_decision_id=model_decision_id,
            decision_batch_id=decision_batch_id,
            prior_deny_written_unexecuted=self._has_written_unexecuted_prior_denial(attempt_id, balance_turn),
        )
        self._add_hook_balance_ms(balance_started)
        if self._policy.is_balance_enabled():
            self._bind_reviewed_target(
                decision, turn_id=balance_turn, attempt_id=attempt_id
            )

        if decision.allow_execution:
            # The third persistence attempt (PASS) or a withdrawn restriction
            # yields; the call is a proposal that still needs real start
            # evidence, never an explicit native authorization.
            result = self._make_decision(
                turn_id=turn_id,
                attempt_id=attempt_id,
                call_id=original_call_id,
                stage="pre",
                detected=True,
                hit=hit,
                action=action,
                balance_decision=decision.decision.value,
                allow_execution=True,
                payload=None,
                balance=decision,
                model_decision_id=model_decision_id,
                decision_batch_id=decision_batch_id,
                raw_arguments_digest=raw_arguments_digest,
            )
            self._save_pending(
                attempt_id,
                original_call_id,
                event,
                call,
                result,
                denial=False,
            )
            return result

        payload = self._make_payload(
            hit=hit,
            action=action,
            stage="pre",
            call_id=original_call_id,
            # Only the second-denial enum condition may request the fixed
            # short correction; the balance loop's free text stays audit-only.
            extra_guidance=(
                decision.guidance_message
                if decision.decision
                is BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION
                else None
            ),
            replacement_ref=replacement_ref,
            attempt_id=attempt_id,
        )
        # Only a real balance chain binds this delivery to the persistence
        # counter.  The NO_BALANCE passthrough still enforces the R1/C48
        # safety floor above, without binding or advancing persistence.
        needs_binding = (
            self._policy.is_balance_enabled()
            and decision.decision in _BLOCK_KINDS
        )
        bound = False
        if needs_binding:
            bound = self._balance.bind_delivery(
                self.session_id,
                balance_turn,
                self._policy.policy_revision,
                attempt_id,
                payload.delivery_id,
            )
        if needs_binding and not bound:
            if is_e2_hit:
                # Concurrent ticket conflict NEVER releases a verified E.2 prohibition.
                result = self._make_decision(
                    turn_id=turn_id,
                    attempt_id=attempt_id,
                    call_id=original_call_id,
                    stage="pre",
                    detected=True,
                    hit=hit,
                    action=action,
                    balance_decision=decision.decision.value,
                    allow_execution=False,
                    payload=payload,
                    balance=decision,
                    balance_context=None,
                    reason_code="block_pre:explicit_constraint_ticket_conflict_held",
                    model_decision_id=model_decision_id,
                    decision_batch_id=decision_batch_id,
                    raw_arguments_digest=raw_arguments_digest,
                )
                self._save_pending(
                    attempt_id, original_call_id, event, call, result, denial=True
                )
                return result
            # A ticketless denial must never reach the host: re-entry at the
            # same level cannot issue a second strong action, so pass through.
            return self._observe_pre_block(
                turn_id=turn_id,
                attempt_id=attempt_id,
                original_call_id=original_call_id,
                call=call,
                event=event,
                hit=hit,
                reason_code="block_pre:delivery_binding_failed",
                balance=decision,
            )
        recheck = self._recheck_pre_deny(
            pre_proof=pre_proof,
            contract=contract,
            attempt_id=attempt_id,
            path_platform=path_platform,
        )
        if recheck is not None:
            # A concurrent flip withdraws the pending vote and discards the
            # never-sent message, so no host can observe a stale denial.
            if needs_binding:
                self._balance.retire_delivery(
                    payload.delivery_id, contradicted=False
                )
            return self._observe_pre_block(
                turn_id=turn_id,
                attempt_id=attempt_id,
                original_call_id=original_call_id,
                call=call,
                event=event,
                hit=hit,
                reason_code=f"block_pre:recheck:{recheck}",
                balance=decision,
            )
        balance_context = (balance_turn, attempt_id) if bound else None
        result = self._make_decision(
            turn_id=turn_id,
            attempt_id=attempt_id,
            call_id=original_call_id,
            stage="pre",
            detected=True,
            hit=hit,
            action=action,
            balance_decision=decision.decision.value,
            allow_execution=False,
            payload=payload,
            balance=decision,
            balance_context=balance_context,
            model_decision_id=model_decision_id,
            decision_batch_id=decision_batch_id,
            raw_arguments_digest=raw_arguments_digest,
        )
        self._save_pending(
            attempt_id,
            original_call_id,
            event,
            call,
            result,
            denial=True,
        )
        return result

    def _observe_pre_block(
        self,
        *,
        turn_id: str,
        attempt_id: str,
        original_call_id: str,
        call: PendingCall,
        event: ReplayEvent,
        hit: DetectionHit,
        reason_code: str,
        balance: BalanceDecision | None = None,
    ) -> GovernanceDecision:
        """Withdraw a proposed block without touching the host permission."""

        model_decision_id, decision_batch_id, raw_arguments_digest = (
            self._decision_metadata(call=call, event=event, tool_input=None)
        )
        result = self._make_decision(
            turn_id=turn_id,
            attempt_id=attempt_id,
            call_id=original_call_id,
            stage="pre",
            detected=True,
            hit=hit,
            action=InterventionAction.OBSERVE_ONLY,
            balance_decision=None,
            allow_execution=True,
            payload=None,
            balance=balance,
            reason_code=reason_code,
            model_decision_id=model_decision_id,
            decision_batch_id=decision_batch_id,
            raw_arguments_digest=raw_arguments_digest,
        )
        self._save_pending(
            attempt_id,
            original_call_id,
            event,
            call,
            result,
            denial=False,
        )
        return result

    def _pre_block_problem(
        self,
        *,
        attempt_id: str,
        original_call_id: str,
        call: PendingCall,
        event: ReplayEvent,
        hit: DetectionHit,
        tool_name: str,
        tool_input: Mapping[str, object] | None,
        cwd: str | None,
        pre_proof: PreProof | None,
        path_platform: Platform | None,
    ) -> str | None:
        """Check every source of the candidate before the common gate.

        Each namespace is checked on its own terms: the attempt and its
        registered request, the bound call/event pair, the structural single
        node of the hit, the proven platform, and the single resource key of
        the runner-owned proof.  A value from another source is rejected
        instead of being coerced into one target.
        """

        registration = self._pre_registrations.get(attempt_id)
        if registration is None or not registration.digest:
            return "attempt_unregistered"
        if attempt_id in self._started_attempts:
            return "attempt_already_started"
        if call.call_id != attempt_id or event.call_id != attempt_id:
            return "attempt_mismatch"
        if registration.call_id != original_call_id:
            return "call_mismatch"
        if registration.tool_name != tool_name or registration.cwd != cwd:
            return "request_mismatch"
        stored_input = (
            dict(tool_input) if isinstance(tool_input, Mapping) else None
        )
        if registration.tool_input != stored_input:
            return "request_mismatch"
        if registration.path_platform != path_platform:
            return "platform_mismatch"
        if path_platform not in _PROVEN_PLATFORMS:
            return "platform_unknown"
        if hit.stage != "pre":
            return "hit_stage_mismatch"
        if hit.call_id != attempt_id or hit.unit_id != attempt_id:
            return "hit_shape_mismatch"
        if hit.decided_by not in _STRUCTURAL_DECIDERS:
            return "hit_not_structural"
        if not hit.node_id or not hit.subtype.raw_subtype:
            return "hit_shape_missing"
        if not isinstance(pre_proof, PreProof):
            return "proof_missing"
        if pre_proof.attempt_id != attempt_id:
            return "proof_attempt_mismatch"
        canonical = canonical_request_digest(call)
        if (
            registration.canonical_digest is None
            or canonical is None
            or pre_proof.request_digest != registration.canonical_digest
            or canonical != registration.canonical_digest
        ):
            return "proof_digest_mismatch"
        resource = self._pre_candidate_resource(registration.identity)
        if resource is None:
            return "target_unknown"
        if pre_proof.target != resource:
            return "target_mismatch"
        return None

    @staticmethod
    def _pre_candidate_resource(
        identity: ToolActionIdentity | None,
    ) -> str | None:
        """The one resource key a structural candidate can name.

        Reads, searches and single-target edits carry their normalised path;
        a shell action is anchored to its proven launch directory.  A patch
        edit (many files) or any unknown operation abstains instead of being
        collapsed into one fabricated target.
        """

        if identity is None:
            return None
        if identity.operation not in _SINGLE_TARGET_OPERATIONS:
            return None
        if identity.operation == "shell":
            return identity.cwd or None
        return OnlineGovernor._identity_target(identity)

    def _recheck_pre_deny(
        self,
        *,
        pre_proof: PreProof,
        contract: CandidateContract,
        attempt_id: str,
        path_platform: Platform | None,
    ) -> str | None:
        """Re-validate stamp, visibility, freshness and permission before deny."""

        if path_platform not in _PROVEN_PLATFORMS:
            return "platform_unknown"
        if "pre_tool_deny" not in self._host_capabilities:
            return "permission_missing"
        if attempt_id in self._started_attempts:
            return "attempt_already_started"
        gate = self._proof.common_gate(
            pre_proof, is_final_deliverable=False
        )
        if not gate.passed:
            return f"common_gate:{gate.reason}"
        r1 = self._proof.r1_gate(pre_proof, contract, now=time.time())
        if not r1.passed:
            return f"r1_gate:{r1.reason}"
        if trusted_reference(r1.ref) is None:
            return "r1_gate:untrusted_reference"
        return None

    def _register_pre_attempt(
        self,
        *,
        turn_id: str,
        attempt_id: str,
        original_call_id: str,
        tool_name: str,
        tool_input: Mapping[str, object] | None,
        cwd: str | None,
        path_platform: Platform | None,
        digest: str,
        canonical_digest: str | None,
        model_decision_id: str | None = None,
        decision_batch_id: str | None = None,
    ) -> None:
        """Remember the canonical PRE identity and reserve its write scope.

        A read or search is a proven no-write (empty set), a single-target
        edit reserves that target, and anything else may write an unknown
        scope.  The reservation is what the index later settles, so only this
        attempt's own snapshot ignores it.  The canonical request digest is
        stored separately: it is the only digest an R1 proof may match.
        """

        if not isinstance(attempt_id, str) or not attempt_id:
            return
        identity = _pre_tool_identity(
            tool_name, tool_input, cwd=cwd, path_platform=path_platform
        )
        targets = self._pre_write_targets(identity, tool_name, tool_input)
        key = self._identity_chain_key(identity, turn_id)
        if self._staged_levers is not None:
            self._results_at_start[attempt_id] = self._staged_levers.calls_recorded
        self._pre_registrations[attempt_id] = _PreRegistration(
            attempt_id=attempt_id,
            turn_id=turn_id,
            call_id=original_call_id,
            tool_name=tool_name,
            tool_input=(
                dict(tool_input) if isinstance(tool_input, Mapping) else None
            ),
            cwd=cwd,
            path_platform=path_platform,
            identity=identity,
            targets=targets,
            generation=self._chain_generation.get(key, 0),
            digest=digest,
            write_epoch=self._write_mutation_seq,
            canonical_digest=canonical_digest,
            model_decision_id=model_decision_id,
            decision_batch_id=decision_batch_id,
        )
        self._proof.reserve(attempt_id, targets)

    @staticmethod
    def _pre_write_targets(
        identity: ToolActionIdentity | None,
        tool_name: str | None = None,
        tool_input: Mapping[str, object] | None = None,
    ) -> frozenset[str] | None:
        if is_proven_readonly_shell(tool_name, tool_input):
            return frozenset()
        if identity is None:
            return None
        if identity.operation in {"file_read", "search"}:
            return frozenset()
        if identity.operation == "file_edit":
            target = OnlineGovernor._identity_target(identity)
            return frozenset({target}) if target else None
        return None

    @staticmethod
    def _identity_target(identity: ToolActionIdentity) -> str | None:
        parts = identity.canonical_key.split("\x1f")
        if len(parts) >= 2 and parts[1] and parts[1] != "patch":
            return parts[1]
        return None

    @staticmethod
    def _identity_chain_key(
        identity: ToolActionIdentity | None, turn_id: str
    ) -> tuple[str, str]:
        if identity is None:
            return (turn_id, "")
        return (
            turn_id,
            "\x1f".join(
                (
                    identity.operation,
                    identity.variant,
                    identity.canonical_key,
                    identity.cwd or "",
                    identity.options_digest,
                )
            ),
        )

    def _bind_reviewed_target(
        self,
        decision: BalanceDecision | None,
        *,
        turn_id: str,
        attempt_id: str,
    ) -> None:
        """Bind the reviewed chain to the resource it was judged on (C23)."""

        if decision is None or self._balance is None:
            return
        if decision.decision not in (
            BalanceDecisionKind.BLOCK_FIRST,
            BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION,
            BalanceDecisionKind.ALLOW_ON_PERSISTENCE,
        ):
            return
        registration = self._pre_registrations.get(attempt_id)
        identity = registration.identity if registration is not None else None
        if identity is None:
            return
        target = self._identity_target(identity)
        if target:
            self._balance.bind_target(
                self.session_id, turn_id, attempt_id, target
            )

    def _save_pending(
        self,
        attempt_id: str,
        original_call_id: str,
        request: ReplayEvent,
        call: PendingCall,
        decision: GovernanceDecision,
        *,
        denial: bool,
    ) -> None:
        self._pending[attempt_id] = _PendingExecution(
            attempt_id=attempt_id,
            original_call_id=original_call_id,
            request=request,
            call=call,
            decision=decision,
            delivery_id=(
                decision.payload.delivery_id
                if decision.payload is not None
                else None
            ),
            denial=denial,
        )

    # -- delivery lifecycle -------------------------------------------------

    def ack(
        self,
        delivery_id: str,
        *,
        stage: ReceiptStage,
        evidence_id: str,
    ) -> bool:
        """Record one independent delivery receipt.

        Receipts converge by a bit set, so arrival order does not matter.
        ``written`` means complete output was flushed (or the plugin finished
        an in-place write); ``host_applied`` means the same proposal was really
        adopted; ``model_visible`` means the model itself could see the reason.
        Only all three together settle an effective block or delivered prompt,
        and each delivery contributes at most one effective behavior event.
        """

        state = self._deliveries.get(delivery_id)
        if state is None:
            self._audit_receipt(None, stage, evidence_id, "unknown_delivery")
            return False
        if stage not in _RECEIPT_STAGES:
            self._audit_receipt(
                state, stage, evidence_id, "unknown_receipt_stage"
            )
            return False
        if not evidence_id:
            self._audit_receipt(state, stage, evidence_id, "empty_evidence")
            return False
        if evidence_id in self._invalid_evidence:
            self._audit_receipt(state, stage, evidence_id, "invalid_evidence")
            return False
        if state.withdrawn:
            self._audit_receipt(state, stage, evidence_id, "delivery_withdrawn")
            return False

        existing = state.receipts.get(stage)
        if existing is not None:
            if existing.evidence_id == evidence_id:
                return False
            self._mark_conflict(
                state, stage, evidence_id, "evidence_conflict"
            )
            return False

        if (
            stage == "host_applied"
            and state.denial
            and state.attempt_id in self._started_attempts
        ):
            # The proposal was not adopted: the call really executed.
            self._mark_conflict(
                state, stage, evidence_id, "execution_contradicted"
            )
            return False

        receipt = _Receipt(evidence_id=evidence_id, at=time.time())
        state.receipts[stage] = receipt
        self._apply_receipt_timestamp(state, stage, receipt.at)
        if self._receipt_counts_for_balance(stage):
            self._mark_soft_reminder_counted(delivery_id)
            if delivery_id in self._v22_pending_staged_deliveries:
                self._v22_pending_staged_deliveries.discard(delivery_id)
                self._v22_visible_receipts_confirmed += 1
                self._v2_progress.visible_reminders_delivered += 1
                if self._staged_levers is not None:
                    self._staged_levers.mark_visible(delivery_id)
        state.audit.evidence_id = evidence_id
        state.audit.receipt_stage = stage
        state.audit.reason_code = "receipt"
        if (
            stage == "written"
            and state.denial
            and state.subtype == "E.2"
            and not state.withdrawn
            and state.delivery_id not in self._conflicted
            and state.balance_context is not None
            and self._balance is not None
            and self._policy.is_balance_enabled()
            and self._allow_plugin_written_e2_retry_release()
            and (
                state.attempt_id is None
                or state.attempt_id not in self._started_attempts
            )
        ):
            stored_turn, stored_attempt = state.balance_context
            self._balance.confirm_plugin_written_deny(
                self.session_id,
                stored_turn,
                stored_attempt,
                state.delivery_id,
            )
        if stage == "model_visible":
            self._session_ledger.mark_model_visible(delivery_id)
        # Evaluate before appending so the snapshot records the real sent
        # injection fields in the same row without adding an extra audit row.
        self._evaluate_delivery(state)
        self._append_audit(state.audit)
        return True

    def confirm_delivery(
        self,
        delivery_id: str,
        stage: ReceiptStage = "model_visible",
        evidence_id: str | None = None,
    ) -> bool:
        """Confirm one authoritative delivery receipt through :meth:`ack`."""

        return self.ack(
            delivery_id,
            stage=stage,
            evidence_id=evidence_id or f"confirm:{delivery_id}:{stage}",
        )

    def observe_start(self, *, attempt_id: str, evidence_id: str) -> bool:
        """Supplement exactly one execution request from a trusted start.

        A start is real execution evidence: a pending allow is observed now,
        and a pending deny is contradicted, so any recorded denial and any
        counted persistence step are withdrawn without deleting the audit
        history.
        """

        pending = self._pending.get(attempt_id)
        if (
            pending is None
            or not evidence_id
            or evidence_id in self._invalid_evidence
        ):
            return False
        if attempt_id in self._started_attempts:
            return False

        self._started_attempts.add(attempt_id)
        pending.started = True
        registration = self._pre_registrations.get(attempt_id)
        if registration is not None:
            registration.write_epoch = self._write_mutation_seq
        self._remember_self_created_temp_paths(attempt_id)
        if pending.denial:
            self._session.withdraw_denial(
                attempt_id=attempt_id,
                request=pending.request,
                call=pending.call,
            )
            self._unstarted_proven.discard(attempt_id)
            state = (
                self._deliveries.get(pending.delivery_id)
                if pending.delivery_id is not None
                else None
            )
            if state is not None:
                self._reverse_denial(
                    state,
                    evidence_id=evidence_id,
                    reason_code="execution_contradicted",
                )
        else:
            # Observing the request also removes a false denial if the host
            # refused first and then really executed.
            self._session.withdraw_denial(
                attempt_id=attempt_id,
                request=pending.request,
                call=pending.call,
            )
        return True

    def settle_unstarted(
        self, *, attempt_id: str, reason: str, evidence_id: str
    ) -> bool:
        """Settle a proposal that was refused or cancelled before dispatch.

        Only an explicit terminal reason creates a ``DeniedAttemptRecord``.
        An unrelated, unclear, or timed-out notice stays ``unknown`` and its
        evidence cannot be reused as a receipt.
        """

        pending = self._pending.get(attempt_id)
        if (
            pending is None
            or not evidence_id
            or evidence_id in self._invalid_evidence
        ):
            return False
        settle_key = (self._scope, attempt_id, "unstarted")
        if settle_key in self._settled_unstarted:
            return False
        self._settled_unstarted.add(settle_key)

        state = (
            self._deliveries.get(pending.delivery_id)
            if pending.delivery_id is not None
            else None
        )

        if attempt_id in self._started_attempts:
            # Execution evidence already contradicted the proposal; keep the
            # historical rows and record a correction instead of a denial.
            if state is not None:
                self._reverse_denial(
                    state,
                    evidence_id=evidence_id,
                    reason_code="execution_contradicted",
                )
            return False

        if reason not in _CONFIRMED_UNSTARTED_REASONS:
            # An unclear terminal state is not proof of a no-op write; keep
            # the reservation uncertain so a later real result can settle it.
            self._proof.settle(attempt_id, None, executed=None)
            self._invalid_evidence.add(evidence_id)
            pending.unstarted_reason = "unknown"
            if state is not None:
                self._audit_receipt(
                    state, "unstarted", evidence_id, "unknown_unstarted"
                )
                if self._balance is not None:
                    # A timeout or unclear terminal notice releases the
                    # unprovable ticket so it can never count later.
                    self._balance.retire_delivery(
                        state.delivery_id, contradicted=False
                    )
            return False

        self._unstarted_proven.add(attempt_id)
        # A confirmed non-execution is the one authoritative no-write fact.
        self._proof.settle(attempt_id, frozenset(), executed=False)
        if reason in _CANCEL_CLOSURE_REASONS:
            self._cancelled_attempts.add(attempt_id)
        pending.unstarted_reason = reason
        self._session.commit_tool_call(
            pending.call,
            pending.request,
            denied_before_start=True,
            deny_reason=reason,
            turn_id=pending.decision.audit.turn_id,
            resource_version=getattr(self._proof, "_clock", None),
            model_decision_id=pending.decision.audit.model_decision_id,
            decision_batch_id=pending.decision.audit.decision_batch_id,
        )
        if state is not None:
            state.audit.non_execution_proven = True
            self._evaluate_delivery(state)
            self._audit_receipt(
                state, "unstarted", evidence_id, "unstarted_confirmed"
            )
        return True

    def mark_written(
        self,
        delivery_id: str,
        *,
        turn_id: str | None = None,
        attempt_id: str | None = None,
    ) -> None:
        """Legacy compatibility: record a written timestamp, never an ACK.

        The caller's ``turn_id`` / ``attempt_id`` cannot re-point the delivery.
        This path never advances the persistence counter; the real receipt path
        is :meth:`ack` (and moves to C32).
        """

        state = self._deliveries.get(delivery_id)
        if state is None or state.audit.written_at is not None:
            return
        state.audit.written_at = time.time()
        state.audit.receipt_stage = "written"
        state.audit.reason_code = "legacy_unverified"
        state.audit.supersedes = delivery_id
        self._append_audit(state.audit)

    def mark_confirmed(self, delivery_id: str) -> None:
        """Legacy compatibility: a confirmation without a real receipt.

        It only records ``legacy_unverified``; it never writes a ledger event
        and never infers enforcement from ``allow_execution``.
        """

        state = self._deliveries.get(delivery_id)
        if state is None or state.audit.confirmed_at is not None:
            return
        state.audit.confirmed_at = time.time()
        state.audit.receipt_stage = "confirmed"
        state.audit.reason_code = "legacy_unverified"
        state.audit.supersedes = delivery_id
        self._append_audit(state.audit)

    def _apply_receipt_timestamp(
        self, state: _DeliveryState, stage: ReceiptStage, at: float
    ) -> None:
        if stage == "written":
            state.audit.written_at = at
        elif stage == "host_applied":
            state.audit.host_applied_at = at
        else:
            state.audit.model_visible_at = at

    @staticmethod
    def _mark_injection_sent(state: _DeliveryState) -> None:
        """Count an injection only once the trusted delivery really converged."""

        if (
            state.audit.injection_status == "proposed"
            and state.proposed_chars is not None
        ):
            state.audit.injection_status = "sent"
            state.audit.injected_chars = state.proposed_chars
            state.audit.injected_tokens_est = state.proposed_tokens_est

    def _clear_injection(self, state: _DeliveryState) -> None:
        """A withdrawn/conflicted delivery must not keep counted injection."""

        if state.audit.injection_status in ("proposed", "sent"):
            state.audit.injection_status = "withdrawn"
        state.audit.injected_chars = None
        state.audit.injected_tokens_est = None
        self._session_ledger.withdraw_delivery(state.delivery_id)
        # The reminder never became effective, so it must not suppress the
        # next legitimate reminder for the same subtype/target.
        self._rollback_post_remind_cooldown(state.delivery_id)
        self._rollback_soft_reminder_delivery(state.delivery_id)

    @staticmethod
    def _event_step_seq(event: object) -> int | None:
        order_key = getattr(event, "order_key", None)
        if isinstance(order_key, (tuple, list)) and order_key:
            first = order_key[0]
            if isinstance(first, int) and not isinstance(first, bool):
                return first
        return None

    def _audit_turn_ordinal(self, turn_id: object) -> int | None:
        """Audit-only turn ordinal; never feeds the decision cooldown map."""

        if not isinstance(turn_id, str) or not turn_id.strip():
            return None
        ordinal = self._audit_turn_ordinals.get(turn_id)
        if ordinal is None:
            ordinal = len(self._audit_turn_ordinals) + 1
            self._audit_turn_ordinals[turn_id] = ordinal
        return ordinal

    @staticmethod
    def _audit_path_from_input(
        tool_input: Mapping[str, object] | None,
    ) -> str | None:
        if not isinstance(tool_input, Mapping):
            return None
        for key in ("file_path", "filePath", "path", "target_file", "notebook_path"):
            value = tool_input.get(key)
            if isinstance(value, str) and value.strip():
                return value
        return None

    @staticmethod
    def _audit_command_from_input(
        tool_input: Mapping[str, object] | None,
    ) -> str | None:
        if not isinstance(tool_input, Mapping):
            return None
        for key in _READONLY_SHELL_COMMAND_KEYS:
            value = tool_input.get(key)
            if isinstance(value, str) and value.strip():
                return value
        return None

    @staticmethod
    def _shell_audit_tokens(command: str) -> list[str] | None:
        """Split one simple command into words; composite commands abstain."""

        text = canonical_command_text(command)
        tokens: list[str] = []
        buf: list[str] = []
        quote: str | None = None
        started = False
        for ch in text:
            if quote is not None:
                if ch == quote:
                    quote = None
                else:
                    buf.append(ch)
                continue
            if ch in "'\"":
                quote = ch
                started = True
                continue
            if ch in ";|&<>(){}\r\n`":
                return None
            if ch.isspace():
                if started:
                    tokens.append("".join(buf))
                    buf.clear()
                    started = False
                continue
            buf.append(ch)
            started = True
        if quote is not None:
            return None
        if started:
            tokens.append("".join(buf))
        return tokens

    @staticmethod
    def _normalize_audit_target_token(raw: str) -> str:
        text = raw.strip().replace("\\", "/")
        if not text:
            return ""
        normalized = posixpath.normpath(text)
        if normalized in ("", "."):
            return ""
        return normalized

    @classmethod
    def _shell_target_path(cls, command: str) -> str | None:
        """One obvious target path for a single-file read/search command."""

        tokens = cls._shell_audit_tokens(command)
        if not tokens or len(tokens) < 2:
            return None
        head = tokens[0].replace("\\", "/").rsplit("/", 1)[-1].casefold()
        args = tokens[1:]
        if head in {
            "cat", "head", "tail", "less", "more", "wc", "stat", "nl", "bat",
            "type", "get-content", "gc",
        }:
            positional: list[str] = []
            skip_next = False
            for token in args:
                if skip_next:
                    skip_next = False
                    continue
                if token.startswith("-") and token != "-":
                    if token in {
                        "-n", "-c", "-k", "--lines", "--bytes", "-s",
                        "--max-count",
                    }:
                        skip_next = True
                    continue
                positional.append(token)
            if len(positional) == 1 and positional[0] != "-":
                return positional[0]
            return None
        if head in {"sed", "awk", "gawk"}:
            positional = []
            skip_next = False
            script_via_option = False
            for token in args:
                if skip_next:
                    skip_next = False
                    continue
                if token.startswith("-") and token != "-":
                    option = token.split("=", 1)[0]
                    if option in {"-e", "--expression", "-f", "--file"}:
                        script_via_option = True
                        if "=" not in token:
                            skip_next = True
                    continue
                positional.append(token)
            files = positional if script_via_option else positional[1:]
            if len(files) == 1 and files[0] != "-":
                return files[0]
            return None
        if head in {
            "grep", "egrep", "fgrep", "rg", "ag", "ack",
            "select-string", "sls",
        }:
            positional = []
            skip_next = False
            pattern_via_option = False
            for token in args:
                if skip_next:
                    skip_next = False
                    continue
                if token.startswith("-") and token != "-":
                    option = token.split("=", 1)[0]
                    if option in {"-e", "--regexp", "-f", "--file"}:
                        pattern_via_option = True
                        if "=" not in token:
                            skip_next = True
                        continue
                    if option in {
                        "-m", "--max-count", "-A", "-B", "-C", "--context",
                        "-g", "--glob", "-t", "--type", "--include",
                        "--exclude", "-path", "--path",
                    }:
                        if "=" not in token:
                            skip_next = True
                    continue
                positional.append(token)
            files = positional if pattern_via_option else positional[1:]
            if len(files) == 1 and files[0] != "-":
                return files[0]
            return None
        return None

    @classmethod
    def _shell_target_audit_key(
        cls, canonical: str, cwd: str | None, command: str
    ) -> str:
        target = cls._shell_target_path(command)
        if target:
            norm_target = cls._normalize_audit_target_token(target)
            if norm_target:
                anchor = f"{cwd or ''}\x1f{norm_target}"
                return hashlib.sha256(
                    ("shell_target\x1f" + anchor).encode("utf-8")
                ).hexdigest()[:16]
        normalized = canonical_command_text(command)
        collapsed = re.sub(r"\s+", " ", normalized).strip()
        command_part = collapsed or normalized or canonical
        anchor = f"{cwd or ''}\x1f{canonical}\x1f{command_part[:160]}"
        return hashlib.sha256(
            ("shell_target\x1f" + anchor).encode("utf-8")
        ).hexdigest()[:16]

    def _audit_target_key(self, attempt_id: str | None) -> str | None:
        """Opaque hash of the proven resource key; never raw path/argument."""

        if not isinstance(attempt_id, str) or not attempt_id:
            return None
        registration = self._pre_registrations.get(attempt_id)
        if registration is None:
            return None
        return self._tool_audit_target_key(
            registration.tool_name, registration.tool_input, registration.cwd,
            registration.path_platform, registration.identity,
        )

    def _session_attempt_tool(self, attempt_id: str | None) -> _SessionTool | None:
        registration = (
            self._pre_registrations.get(attempt_id) if attempt_id is not None else None
        )
        if registration is None:
            return None
        return self._session_tool(
            registration.tool_name, registration.tool_input, registration.cwd,
            registration.path_platform, registration.identity,
        )

    def _session_tool(
        self,
        tool_name: str,
        tool_input: Facts | None,
        cwd: str | None,
        path_platform: Platform | None,
        identity: ToolActionIdentity | None = None,
    ) -> _SessionTool:
        # Ledger-only aliases leave the Balance identity and existing cooldown
        # keys intact while grouping the same command across shell spellings.
        identity_tool = "Bash" if is_shell_tool(tool_name) else tool_name
        try:
            if identity is None or (
                identity_tool != tool_name and identity.operation != "shell"
            ):
                identity = generic_tool_identity(
                    identity_tool, tool_input, cwd=cwd, path_platform=path_platform
                )
            target_key = self._tool_audit_target_key(
                identity_tool, tool_input, cwd, path_platform, identity
            )
        except UnicodeError:
            target_key = None
        return _SessionTool(
            tool_name,
            target_key,
            self._audit_command_from_input(tool_input),
            identity.cwd if identity is not None else cwd,
        )

    def _tool_audit_target_key(
        self,
        tool_name: str,
        tool_input: Facts | None,
        cwd: str | None,
        path_platform: Platform | None,
        identity: ToolActionIdentity | None,
    ) -> str | None:
        command = self._audit_command_from_input(tool_input)
        if identity is not None:
            # Shell action: anchor on the concrete command/target instead of
            # only the launch directory, so distinct commands in one workspace
            # get distinct keys and each shell detour has a non-null target.
            if identity.operation == "shell" and command:
                return self._shell_target_audit_key(
                    identity.canonical_key, identity.cwd, command
                )
            resource = self._pre_candidate_resource(identity)
            if not resource:
                return None
            encoded = (identity.operation + "\x1f" + resource).encode("utf-8")
            return hashlib.sha256(encoded).hexdigest()[:16]
        # An unidentified tool can still name its command or path in the
        # request arguments; hash it opaquely so telemetry stays informative.
        canonical = tool_name.strip().casefold()
        if command:
            return self._shell_target_audit_key(canonical, cwd, command)
        raw_path = self._audit_path_from_input(tool_input)
        if raw_path:
            norm_path = tool_path_key(raw_path, cwd=cwd, path_platform=path_platform)
            if not norm_path:
                norm_path = self._normalize_audit_target_token(raw_path)
            if norm_path:
                seed = canonical + "\x1f" + norm_path
                return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
        return None

    def _evaluate_delivery(self, state: _DeliveryState) -> None:
        """Settle one delivery once all trusted facts have converged."""

        if (
            state.effective
            or state.withdrawn
            or state.delivery_id in self._conflicted
        ):
            return
        if state.denial:
            if (
                "written" in state.receipts
                and "host_applied" in state.receipts
                and state.attempt_id is not None
                and state.attempt_id in self._unstarted_proven
            ):
                # Written + adopted + proof of non-execution settles the
                # refusal; model visibility is still required before it may
                # advance the persistence counter.
                self._settled_denials.add(state.delivery_id)
        if any(stage not in state.receipts for stage in _RECEIPT_STAGES):
            return
        if state.denial:
            if (
                state.attempt_id is None
                or state.attempt_id not in self._unstarted_proven
            ):
                return
            state.effective = True
            self._mark_injection_sent(state)
            self._effective_blocks.add(state.delivery_id)
            if (
                state.balance_context is not None
                and self._balance is not None
                and self._policy.is_balance_enabled()
            ):
                stored_turn, stored_attempt = state.balance_context
                self._balance.confirm_deny_delivered(
                    self.session_id,
                    stored_turn,
                    stored_attempt,
                    state.delivery_id,
                )
            self._set_behavior_event(state, enforced=True)
            return

        # Non-blocking guidance.  A cancel counts as enforced only because the
        # host adopted the cancellation (host_applied) and the model saw the
        # reason; it is never inferred from ``allow_execution``.  An unrelated
        # unstarted settlement can also close the same attempt.
        enforced = state.action is InterventionAction.CANCEL_IN_FLIGHT and (
            "host_applied" in state.receipts
            or state.attempt_id in self._cancelled_attempts
        )
        state.effective = True
        self._mark_injection_sent(state)
        self._delivered_prompts.add(state.delivery_id)
        self._promote_uniform_escalation(state)
        self._set_behavior_event(state, enforced=enforced)

    def _set_behavior_event(
        self, state: _DeliveryState, *, enforced: bool
    ) -> None:
        if (
            self._ledger is None
            or state.subtype is None
            or state.withdrawn
            or state.delivery_id in self._conflicted
        ):
            return
        self._behavior_revision += 1
        scope_key = tuple(state.scope)
        record = BehaviorEventRecord(
            subtype=state.subtype,
            unit_kind=(
                "assistant_reply"
                if state.stage == "reply"
                else "tool_call"
            ),
            stage=state.stage,
            delivered=True,
            enforced=enforced,
            delivery_id=state.delivery_id,
            scope_key=scope_key,
            revision=self._behavior_revision,
        )
        self._behavior_events[state.delivery_id] = record
        self._ledger.upsert_behavior_event(
            scope_key,
            state.delivery_id,
            record,
            revision=self._behavior_revision,
        )

    def _mark_conflict(
        self,
        state: _DeliveryState,
        stage: str,
        evidence_id: str,
        reason_code: str,
    ) -> None:
        """Pause the affected scope and drop its effective metric rows."""

        was_effective = state.effective
        self._conflicted.add(state.delivery_id)
        self._balance.retire_delivery(state.delivery_id, contradicted=True)
        self._paused_scopes.add(state.scope)
        self._settled_denials.discard(state.delivery_id)
        self._clear_injection(state)
        if was_effective:
            state.effective = False
            self._effective_blocks.discard(state.delivery_id)
            self._delivered_prompts.discard(state.delivery_id)
            self._behavior_events.pop(state.delivery_id, None)
            if self._ledger is not None:
                self._behavior_revision += 1
                self._ledger.remove_behavior_event(
                    tuple(state.scope),
                    state.delivery_id,
                    revision=self._behavior_revision,
                )
        self._audit_receipt(
            state,
            "correction" if was_effective else stage,
            evidence_id,
            reason_code,
        )
        # Re-merge the remaining effective view from the trusted receipts of
        # the same scope; the conflicted delivery stays paused.
        for other in self._deliveries.values():
            if other.scope == state.scope and other is not state:
                self._evaluate_delivery(other)

    def _reverse_denial(
        self,
        state: _DeliveryState,
        *,
        evidence_id: str,
        reason_code: str,
    ) -> None:
        """Withdraw a denial after execution evidence contradicts it."""

        was_effective = state.effective
        state.withdrawn = True
        state.effective = False
        state.audit.non_execution_proven = False
        self._clear_injection(state)
        self._settled_denials.discard(state.delivery_id)
        self._effective_blocks.discard(state.delivery_id)
        self._delivered_prompts.discard(state.delivery_id)
        self._behavior_events.pop(state.delivery_id, None)
        if self._ledger is not None:
            self._behavior_revision += 1
            self._ledger.remove_behavior_event(
                tuple(state.scope),
                state.delivery_id,
                revision=self._behavior_revision,
            )
        if self._balance is not None:
            # Real execution contradicts the denial: withdraw its ticket and,
            # if it belongs to the current chain, invalidate the polluted
            # counting generation without deleting any audit row.
            self._balance.retire_delivery(
                state.delivery_id, contradicted=True
            )
            if was_effective and state.balance_context is not None:
                stored_turn, stored_attempt = state.balance_context
                # Fallback for a denial that never bound a ticket; the reset
                # above already made this a no-op when it did.
                self._balance.record_call_succeeded(
                    self.session_id, stored_turn, stored_attempt
                )
        state.audit.reason_code = reason_code
        state.audit.evidence_id = evidence_id
        state.audit.receipt_stage = "correction"
        state.audit.supersedes = state.delivery_id
        self._append_audit(state.audit)

    def _audit_receipt(
        self,
        state: _DeliveryState | None,
        stage: str,
        evidence_id: str,
        reason_code: str,
    ) -> None:
        """Append a receipt-only audit row; never change the decision."""

        gov_tpl_ver = (
            getattr(self._policy, "governance_template_version", None)
            or GOVERNANCE_TEMPLATE_VERSION
        )
        if state is None:
            record = GovernanceAuditRecord(
                delivery_id=None,
                session_id=self.session_id,
                turn_id="",
                call_id=None,
                stage="delivery",
                detected=False,
                policy_subtype=None,
                raw_subtype=None,
                policy_action=None,
                balance_decision=None,
                allow_execution=True,
                decided_at=time.time(),
                evidence_id=evidence_id or None,
                receipt_stage=stage,
                reason_code=reason_code,
                ablation_arm=self._policy.ablation_arm.value,
                policy_revision=self._policy.policy_revision,
                config_digest=self._config_digest,
                prompt_version=(
                    gov_tpl_ver
                    if gov_tpl_ver != GOVERNANCE_TEMPLATE_VERSION
                    else PROMPT_VERSION_F6
                ),
                protocol_digest=self._protocol_digest,
                policy_digest=self._policy_digest,
                governance_template_version=gov_tpl_ver,
                governance_template_digest=(
                    getattr(self._policy, "governance_template_digest", None)
                    or governance_template_set_digest()
                ),
            )
        else:
            state.audit.evidence_id = evidence_id or None
            state.audit.receipt_stage = stage
            state.audit.reason_code = reason_code
            state.audit.supersedes = state.delivery_id
            record = state.audit
        self._append_audit(record)

    # -- in-flight cancellation --------------------------------------------

    def evaluate_in_flight_cancel(
        self,
        *,
        turn_id: str,
        call_id: str,
        hit: DetectionHit,
        has_live_handle: bool,
    ) -> GovernanceDecision:
        """Cancel an already-running call only with capability and proof.

        Even when the balance ablation arm is active, the host capability, the
        live handle, and the balance module's topology proof are still checked
        (P1-4).  Anything unproven degrades to a reminder/observe decision.
        """

        previous_started = self._hook_started_at
        previous_step = self._hook_step_seq
        previous_detect_ms = self._hook_detect_ms
        previous_balance_ms = self._hook_balance_ms
        self._hook_started_at = time.perf_counter()
        self._hook_step_seq = None
        self._hook_detect_ms = 0.0
        self._hook_balance_ms = 0.0
        try:
            return self._evaluate_in_flight_cancel(
                turn_id=turn_id,
                call_id=call_id,
                hit=hit,
                has_live_handle=has_live_handle,
            )
        finally:
            self._hook_started_at = previous_started
            self._hook_step_seq = previous_step
            self._hook_detect_ms = previous_detect_ms
            self._hook_balance_ms = previous_balance_ms

    def _evaluate_in_flight_cancel(
        self,
        *,
        turn_id: str,
        call_id: str,
        hit: DetectionHit,
        has_live_handle: bool,
    ) -> GovernanceDecision:
        action = self._policy.resolve_action(
            hit.subtype,
            stage="post",
            host_capabilities=self._host_capabilities,
        )
        decision: BalanceDecision | None = None
        cancel_allowed = False

        if action is InterventionAction.CANCEL_IN_FLIGHT:
            if self._balance is not None:
                balance_started = time.perf_counter()
                decision = self._balance.evaluate_in_flight_cancel(
                    session_id=self.session_id,
                    call_id=call_id,
                    has_live_handle=has_live_handle,
                    topology_provider=self._topology_provider,
                )
                self._add_hook_balance_ms(balance_started)
            cancel_allowed = (
                "in_flight_cancel" in self._host_capabilities
                and has_live_handle
                and decision is not None
                and decision.decision
                is BalanceDecisionKind.ALLOW_WITH_TOPOLOGY_PROOF
            )
            if not cancel_allowed:
                action = self._degrade_reminder_action()

        action = self._policy.constrain_final(
            action, host_capabilities=self._host_capabilities
        )
        payload = None
        attempt_id = self._resolve_attempt_id(call_id)
        subtype = hit.subtype.policy_subtype
        session_tool = self._session_attempt_tool(attempt_id)
        target_key = session_tool.target_key if session_tool is not None else None
        self._session_ledger.record_opportunity(subtype=subtype, target_key=target_key)
        session_epoch = self._session_decision_epoch(
            turn_id, attempt_id or call_id, None, None
        )
        reason_code = None
        if action in _DELIVERY_ACTIONS:
            reason_code = self._session_backoff_reason(subtype, session_epoch)
            if reason_code is not None:
                action = InterventionAction.OBSERVE_ONLY
        if action is not InterventionAction.OBSERVE_ONLY:
            payload = self._make_payload(
                hit=hit,
                action=action,
                stage=hit.stage,
                call_id=call_id,
                target_key=target_key,
                concrete_hint=self._build_concrete_hint(
                    hit=hit, action=action, attempt_id=attempt_id
                ),
                attempt_id=attempt_id,
            )
        audit = self._record_audit(
            delivery_id=payload.delivery_id if payload is not None else None,
            turn_id=turn_id,
            call_id=call_id,
            stage=hit.stage,
            detected=True,
            hit=hit,
            action=action,
            balance_decision=(
                decision.decision.value if decision is not None else None
            ),
            allow_execution=True,
            attempt_id=attempt_id,
            reason_code=reason_code,
            balance=decision,
            payload=payload,
            session_epoch=session_epoch,
            session_tool=session_tool,
        )
        return GovernanceDecision(
            allow_execution=True,
            action=action,
            hit=hit,
            balance=decision,
            payload=payload,
            audit=audit,
        )

    def _degrade_reminder_action(self) -> InterventionAction:
        """A downgraded intervention is still subject to the final ban set."""

        return self._policy.constrain_final(
            InterventionAction.REMIND_POST,
            host_capabilities=self._host_capabilities,
        )

    # -- post-tool / reply / turn end --------------------------------------

    def write_evidence(
        self,
        attempt_id: str,
        event: ReplayEvent,
        *,
        mutated_paths: Sequence[str] | None,
        path_platform: Platform | None,
    ) -> WriteEvidence:
        """Merge trusted host changes with the attempt's registered write.

        The PRE cwd anchors every relative path, so ``a.py`` and
        ``/repo/a.py`` name the same resource.  An explicit empty host list is
        the only way to prove a no-op; a successful exit of an unknown command
        is never one.  A failure with no proof of a side effect leaves the
        chain alone, while a partial write invalidates the whole plausible
        set.  An unknown scope is ``None`` and never a fabricated empty set.
        """

        return self._write_evidence(
            attempt_id,
            event,
            mutated_paths=mutated_paths,
            path_platform=path_platform,
            succeeded=None,
        )

    def _write_evidence(
        self,
        attempt_id: str | None,
        event: ReplayEvent,
        *,
        mutated_paths: Sequence[str] | None,
        path_platform: Platform | None,
        succeeded: bool | None,
    ) -> WriteEvidence:
        registration = (
            self._pre_registrations.get(attempt_id)
            if isinstance(attempt_id, str)
            else None
        )
        if succeeded is None:
            succeeded = self._event_succeeded(event)
        platform = (
            path_platform
            if path_platform is not None
            else (
                registration.path_platform
                if registration is not None
                else None
            )
        )
        base_cwd = (
            registration.cwd
            if registration is not None and registration.cwd
            else getattr(event, "cwd", None)
        )
        if registration is None and mutated_paths is None:
            # Nothing names this result, so no write may be inferred from it.
            return WriteEvidence(frozenset(), "none", "unattributed")
        if mutated_paths is None:
            host: frozenset[str] | None = None
        else:
            host = self._normalize_mutation_paths(
                mutated_paths, cwd=base_cwd, path_platform=platform
            )
            if host is None:
                return WriteEvidence(None, "unknown", "host")
        targets = registration.targets if registration is not None else None
        operation = (
            registration.identity.operation
            if registration is not None and registration.identity is not None
            else None
        )
        if host is not None:
            return self._merge_host_evidence(
                host, targets, operation, succeeded
            )
        if targets is None:
            return WriteEvidence(None, "unknown", "pre")
        if operation in {"file_read", "search"}:
            return WriteEvidence(frozenset(), "none", "pre")
        if operation == "file_edit":
            if succeeded:
                return WriteEvidence(targets, "changed", "pre")
            if self._event_partial(event):
                return WriteEvidence(targets, "partial", "pre")
            if self._event_definitive_failure(event):
                return WriteEvidence(frozenset(), "none", "pre")
            return WriteEvidence(None, "unknown", "pre")
        return WriteEvidence(None, "unknown", "pre")

    @staticmethod
    def _merge_host_evidence(
        host: frozenset[str],
        targets: frozenset[str] | None,
        operation: str | None,
        succeeded: bool,
    ) -> WriteEvidence:
        if not host:
            # Only an explicit empty host list proves "nothing changed".  It
            # conflicts with a registered successful single-target write.
            if targets and operation == "file_edit" and succeeded:
                return WriteEvidence(targets, "partial", "host+pre")
            return WriteEvidence(frozenset(), "none", "host")
        if targets is None:
            return WriteEvidence(host, "changed", "host")
        if operation in {"file_read", "search"}:
            return WriteEvidence(host, "changed", "host")
        if operation == "file_edit":
            if not targets:
                return WriteEvidence(host, "changed", "host")
            merged = frozenset(set(host) | set(targets))
            if succeeded and not targets <= host:
                return WriteEvidence(merged, "partial", "host+pre")
            return WriteEvidence(merged, "changed", "host+pre")
        return WriteEvidence(host, "changed", "host")

    @staticmethod
    def _normalize_mutation_paths(
        paths: Sequence[str],
        *,
        cwd: str | None,
        path_platform: Platform | None,
    ) -> frozenset[str] | None:
        if isinstance(paths, str):
            raw: tuple[object, ...] = (paths,)
        else:
            try:
                raw = tuple(paths)
            except TypeError:
                return None
        normalized: set[str] = set()
        for item in raw:
            if not isinstance(item, str) or not item.strip():
                # One unprovable entry makes the whole scope unknown.
                return None
            key = tool_path_key(item, cwd=cwd, path_platform=path_platform)
            if not key:
                return None
            normalized.add(key)
        return frozenset(normalized)

    @staticmethod
    def _event_succeeded(event: ReplayEvent) -> bool:
        status = getattr(event, "status", None)
        if not isinstance(status, str):
            return False
        return status.strip().casefold() in _SUCCESS_STATUSES

    @staticmethod
    def _event_partial(event: ReplayEvent) -> bool:
        for name in ("status", "result_status"):
            value = getattr(event, name, None)
            if isinstance(value, str) and "partial" in value.casefold():
                return True
        source_ref = getattr(event, "source_ref", None)
        if (
            isinstance(source_ref, Mapping)
            and source_ref.get("partial") is True
        ):
            return True
        return False

    @staticmethod
    def _event_definitive_failure(event: ReplayEvent) -> bool:
        result_status = getattr(event, "result_status", None)
        if isinstance(result_status, str) and (
            result_status.strip().casefold() in {"complete", "completed"}
        ):
            return True
        status = getattr(event, "status", None)
        if isinstance(status, str) and (
            status.strip().casefold() in _FAILURE_STATUSES
        ):
            return True
        return False

    def _apply_result_evidence(
        self,
        *,
        attempt_id: str | None,
        event: ReplayEvent,
        mutated_paths: Sequence[str] | None,
        path_platform: Platform | None,
        succeeded: bool,
        proof_facts: Facts | None,
        cwd: str | None,
    ) -> WriteEvidence:
        """Settle one real result and expire exactly what it touched."""

        evidence = self._write_evidence(
            attempt_id,
            event,
            mutated_paths=mutated_paths,
            path_platform=path_platform,
            succeeded=succeeded,
        )
        if evidence.source == "unattributed":
            # Nothing proved a write; never fabricate a no-op for an unknown
            # command and never invalidate an unrelated chain.
            if isinstance(attempt_id, str) and attempt_id and (
                proof_facts is not None
            ):
                self._proof.record_result(attempt_id, proof_facts)
            return evidence
        registration = (
            self._pre_registrations.get(attempt_id)
            if isinstance(attempt_id, str)
            else None
        )
        base_cwd = (
            cwd
            if cwd is not None
            else (
                registration.cwd
                if registration is not None
                else getattr(event, "cwd", None)
            )
        )
        platform = (
            path_platform
            if path_platform is not None
            else (
                registration.path_platform
                if registration is not None
                else None
            )
        )
        if evidence.outcome == "none":
            executed: bool | None = False
        elif evidence.outcome in ("changed", "partial"):
            executed = True
        elif succeeded:
            # The result proves the call executed but not what it touched.
            # An executed unknown-scope write must advance the fence and
            # invalidate every candidate instead of leaving a permanent
            # "uncertain" marker that silently blocks all later proofs.
            executed = True
        else:
            executed = None

        affected: frozenset[str] = frozenset()
        if isinstance(attempt_id, str) and attempt_id:
            affected = self._proof.settle(
                attempt_id, evidence.paths, executed=executed
            )
        if self._balance is not None:
            if executed is True:
                targets = (
                    None
                    if evidence.paths is None
                    else frozenset(evidence.paths) | affected
                )
                self._balance.invalidate_targets(self.session_id, targets)
                if evidence.paths:
                    self._balance.record_workspace_mutation(
                        self.session_id,
                        tuple(sorted(evidence.paths)),
                        cwd=base_cwd,
                        path_platform=platform,
                    )
            elif executed is None:
                # An uncertain failed write cannot prove any candidate unrelated.
                self._balance.invalidate_targets(self.session_id, None)
        if isinstance(attempt_id, str) and attempt_id:
            self._proof.record_result(attempt_id, proof_facts)
        return evidence

    def _apply_success_reset(
        self,
        *,
        attempt_id: str | None,
        turn_id: str,
        registration: _PreRegistration | None,
        tool_name: str | None,
        tool_input: Facts | None,
        cwd: str | None,
        path_platform: Platform | None,
    ) -> bool:
        """Reset only the matching current chain, never a descendant deny."""

        if self._balance is None or not turn_id:
            return False
        balance_turn = self._balance_window_turn_id(turn_id)
        identity = registration.identity if registration is not None else None
        if identity is None and isinstance(tool_name, str):
            identity = generic_tool_identity(
                tool_name, tool_input, cwd=cwd, path_platform=path_platform
            )
        reset = False
        if isinstance(attempt_id, str) and attempt_id:
            reset = self._balance.record_call_succeeded(
                self.session_id, balance_turn, attempt_id
            )
        if not reset and registration is not None and identity is not None:
            # Only a PRE registration supplies a provable generation; an
            # unregistered success cannot prove it belongs to the current
            # chain, so it never erases a descendant denial.
            reset = self._balance.record_matching_success(
                self.session_id,
                balance_turn,
                identity,
                generation=registration.generation,
            )
        if reset and identity is not None:
            key = self._identity_chain_key(identity, balance_turn)
            self._chain_generation[key] = (
                self._chain_generation.get(key, 0) + 1
            )
        return reset

    # -- TokenGuard-v3 B2 deterministic post-execute shaping ---------------

    def evaluate_post_execute_shaping(
        self,
        *,
        turn_id: str | None = None,
        attempt_id: str | None = None,
        call_id: str | None = None,
        tool_name: str | None = None,
        tool_input: Mapping[str, Any] | None = None,
        output_text: str | None = None,
        is_error: bool | None = None,
        cwd: str | None = None,
        proof_facts: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Deterministically replace or fold one completed tool output.

        B2-2 exact-repeat pointer replacement and B2-1 deterministic log
        folding are each gated by their own policy toggle and never fire in
        ``detect_only``.  Shaping is 100% deterministic (zero LLM calls) and
        never folds a ``read``/source-code tool.
        """

        if self._policy.detect_only:
            return None
        if not isinstance(output_text, str) or not output_text:
            return None
        low_tool = str(tool_name or "").strip().casefold()
        self._v3_shaping_step_seq += 1
        step = self._v3_shaping_step_seq
        input_map = tool_input if isinstance(tool_input, Mapping) else {}
        raw_path = self._audit_path_from_input(input_map) or ""
        norm_path = self._v3_tool_path(input_map, cwd=cwd)
        turn_ord = self._audit_turn_ordinal(turn_id) or step

        # Guardrail telemetry: reading a just-spilled file within 3 turns.
        if low_tool in _V3_READ_TOOL_NAMES and norm_path:
            spill_turn_ord = self._v3_spill_paths_by_turn.get(norm_path)
            if (
                spill_turn_ord is not None
                and norm_path not in self._v3_spill_reread_paths
                and (turn_ord - spill_turn_ord) <= 3
            ):
                self._v3_spill_reread_paths.add(norm_path)
                self._v3_spill_reread_count += 1
                self._v3_record_shaping_audit(
                    turn_id=turn_id,
                    call_id=call_id,
                    attempt_id=attempt_id,
                    reason_code="v3_spill_reread_within_3_turns",
                    subtype=None,
                    detected=False,
                )
                reread_rate = (
                    self._v3_spill_reread_count / self._v3_folded_count
                    if self._v3_folded_count >= 1
                    else 0.0
                )
                if (
                    not self._v3_folding_auto_disabled
                    and self._v3_folded_count >= 1
                    and reread_rate > 0.10
                ):
                    self._v3_folding_auto_disabled = True
                    self._v3_record_shaping_audit(
                        turn_id=turn_id,
                        call_id=call_id,
                        attempt_id=attempt_id,
                        reason_code=(
                            "v3_folding_auto_rollback_reread_rate"
                        ),
                        subtype=None,
                        detected=False,
                    )

        # B2-2: exact-repeat lossless pointer replacement.
        pointer = self._v3_evaluate_exact_repeat(
            low_tool=low_tool,
            tool_name=tool_name,
            tool_input=input_map,
            output_text=output_text,
            is_error=is_error,
            cwd=cwd,
            proof_facts=proof_facts,
            norm_path=norm_path,
            raw_path=raw_path,
            step=step,
            turn_id=turn_id,
            attempt_id=attempt_id,
            call_id=call_id,
        )
        if pointer is not None:
            return pointer

        # B2-1: deterministic post-execute observation folding.
        if not bool(
            getattr(self._policy, "enable_post_execute_folding", False)
        ):
            return None
        if self._v3_folding_auto_disabled:
            return None
        selective_v2 = bool(
            getattr(self._policy, "enable_selective_append_narrowing", False)
        )
        foldable_tools = _V3_FOLDABLE_TOOL_NAMES
        if selective_v2:
            foldable_tools = foldable_tools | _V2_APPEND_NARROW_EXTRA_TOOLS
        if (
            low_tool in _V3_FOLD_FORBIDDEN_TOOLS
            or low_tool not in foldable_tools
        ):
            return None
        if selective_v2:
            if is_error is True:
                return None
            facts = proof_facts if isinstance(proof_facts, Mapping) else {}
            if self._result_exit_code(facts, facts) not in (None, 0):
                return None
            if low_tool in _SHELL_TOOL_NAMES:
                command_text = self._audit_command_from_input(input_map) or ""
                if (
                    self._v3_command_reads_source_code(command_text)
                    or _V2_PROTECTED_DOC_RE.search(command_text)
                    or _command_has_prohibition_mutation(command_text)
                    or command_write_facts(command_text)
                    or _command_has_classified_write(command_text)
                ):
                    return None
            non_empty_seen = 0
            numbered = 0
            for line in output_text.splitlines():
                if not line.strip():
                    continue
                non_empty_seen += 1
                if _V3_NUMBERED_LINE_RE.match(line):
                    numbered += 1
                if non_empty_seen >= 20 or numbered >= 10:
                    break
            if numbered >= 10:
                return None
        elif low_tool in _SHELL_TOOL_NAMES:
            command_text = self._audit_command_from_input(input_map) or ""
            if self._v3_command_reads_source_code(command_text):
                return None
        threshold = int(
            getattr(self._policy, "post_execute_fold_threshold_chars", 20000)
            or 20000
        )
        if len(output_text) < threshold:
            return None
        spill_path = self._v3_write_spill(
            output_text, call_id=call_id, cwd=cwd, turn_ord=turn_ord
        )
        # If the same readonly shell command was just cached by B2-2, attach
        # the spill path so a later exact-repeat pointer stays 100% truthful.
        if low_tool in _SHELL_TOOL_NAMES and is_proven_readonly_shell(
            tool_name or "", input_map
        ):
            cmd_text = self._audit_command_from_input(input_map) or ""
            canon = canonical_command_text(cmd_text)
            if canon:
                cached = self._v3_exact_cmd_cache.get(
                    (self._v3_norm_cwd(cwd), canon)
                )
                if cached is not None and cached.get("step") == step:
                    cached["spill_path"] = str(spill_path)
        folded = self._v3_build_folded_text(
            output_text, spill_path=str(spill_path)
        )
        self._v3_folded_count += 1
        self._v3_record_shaping_audit(
            turn_id=turn_id,
            call_id=call_id,
            attempt_id=attempt_id,
            reason_code=(
                "v2_selective_append_narrowed"
                if selective_v2
                else "v3_post_execute_folded"
            ),
            subtype="F.4",
            detected=True,
        )
        return {
            "replacement_content": folded,
            "shaping_kind": (
                "selective_append_narrowing"
                if selective_v2
                else "deterministic_log_fold"
            ),
            "spill_path": str(spill_path),
        }

    def _v3_evaluate_exact_repeat(
        self,
        *,
        low_tool: str,
        tool_name: str | None,
        tool_input: Mapping[str, Any],
        output_text: str,
        is_error: bool | None,
        cwd: str | None,
        proof_facts: Mapping[str, Any] | None,
        norm_path: str,
        raw_path: str,
        step: int,
        turn_id: str | None,
        attempt_id: str | None,
        call_id: str | None,
    ) -> dict[str, Any] | None:
        if not bool(
            getattr(
                self._policy,
                "enable_exact_repeat_pointer_replacement",
                False,
            )
        ):
            return None
        if is_error is True:
            return None
        if self._v3_compaction_proof_blocked(proof_facts):
            return None
        current_truncated = self._v3_result_truncated(
            output_text, proof_facts, is_error
        )
        if current_truncated:
            return None
        output_sha = hashlib.sha256(
            output_text.encode("utf-8")
        ).hexdigest()
        current_turn = str(turn_id or "")
        scope = self._decision_scope(attempt_id, None, None)
        turn_key = (current_turn, scope)
        batch_id = self._v3_proof_batch_id(proof_facts)
        if not batch_id and scope.startswith("batch:"):
            batch_id = scope[len("batch:") :]
        turn_ordinal = self._audit_turn_ordinal(turn_id) or step

        if low_tool in _V3_READ_TOOL_NAMES and norm_path:
            if self._v3_requested_span_mismatch(tool_input, output_text):
                return None
            span_key = self._v3_span_key(tool_input, output_text)
            key = (norm_path, span_key)
            prev = self._v3_exact_read_cache.get(key)
            if (
                prev is not None
                and len(output_text) >= _V3_POINTER_MIN_CHARS
                and self._write_mutation_seq == prev["write_seq"]
                and self._v3_compaction_epoch == prev["compaction_epoch"]
                and output_sha == prev["sha256"]
                and not self._v3_same_uncommitted_scope(
                    prev,
                    turn_id=current_turn,
                    turn_key=turn_key,
                    batch_id=batch_id,
                    proof_facts=proof_facts,
                )
                and self._v3_disk_digest_matches(
                    norm_path, prev, proof_facts
                )
            ):
                self._v3_pointer_replaced_count += 1
                self._v3_record_shaping_audit(
                    turn_id=turn_id,
                    call_id=call_id,
                    attempt_id=attempt_id,
                    reason_code="v3_exact_repeat_pointer_read",
                    subtype="A.1",
                    detected=True,
                )
                return {
                    "replacement_content": (
                        f"[TokenGuard lossless pointer] Identical to step "
                        f"{prev['step']} ({prev['display_path']} "
                        f"{prev['span_label']}); full verbatim output is "
                        f"unchanged and already in context above."
                    ),
                    "shaping_kind": "exact_repeat_pointer_read",
                }
            if len(output_text) >= _V3_POINTER_MIN_CHARS:
                self._v3_exact_read_cache[key] = {
                    "step": step,
                    "sha256": output_sha,
                    "write_seq": self._write_mutation_seq,
                    "compaction_epoch": self._v3_compaction_epoch,
                    "display_path": raw_path or norm_path,
                    "span_label": self._v3_span_label(
                        tool_input, output_text
                    ),
                    "disk_sha": self._v3_disk_sha(norm_path),
                    "turn_id": current_turn,
                    "turn_key": turn_key,
                    "turn_ordinal": turn_ordinal,
                    "batch_id": batch_id,
                }
            return None

        if low_tool in _SHELL_TOOL_NAMES and is_proven_readonly_shell(
            tool_name or "", tool_input
        ):
            command = self._audit_command_from_input(tool_input) or ""
            canonical = canonical_command_text(command)
            if not canonical:
                return None
            key = (self._v3_norm_cwd(cwd), canonical)
            prev = self._v3_exact_cmd_cache.get(key)
            if (
                prev is not None
                and len(output_text) >= _V3_POINTER_MIN_CHARS
                and self._write_mutation_seq == prev["write_seq"]
                and self._v3_compaction_epoch == prev["compaction_epoch"]
                and output_sha == prev["sha256"]
                and not self._v3_same_uncommitted_scope(
                    prev,
                    turn_id=current_turn,
                    turn_key=turn_key,
                    batch_id=batch_id,
                    proof_facts=proof_facts,
                )
                and self._v3_disk_digest_matches("", prev, proof_facts)
            ):
                self._v3_pointer_replaced_count += 1
                self._v3_record_shaping_audit(
                    turn_id=turn_id,
                    call_id=call_id,
                    attempt_id=attempt_id,
                    reason_code="v3_exact_repeat_pointer_cmd",
                    subtype="C.1",
                    detected=True,
                )
                prev_spill = prev.get("spill_path")
                if isinstance(prev_spill, str) and prev_spill:
                    ptr_msg = (
                        f"[TokenGuard lossless pointer] Identical to step "
                        f"{prev['step']} ({prev['display_path']}); output "
                        f"was folded—full verbatim output is saved at: "
                        f"{prev_spill}."
                    )
                else:
                    ptr_msg = (
                        f"[TokenGuard lossless pointer] Identical to step "
                        f"{prev['step']} ({prev['display_path']}); full "
                        f"verbatim output is unchanged and already in "
                        f"context above."
                    )
                return {
                    "replacement_content": ptr_msg,
                    "shaping_kind": "exact_repeat_pointer_cmd",
                }
            if len(output_text) >= _V3_POINTER_MIN_CHARS:
                self._v3_exact_cmd_cache[key] = {
                    "step": step,
                    "sha256": output_sha,
                    "write_seq": self._write_mutation_seq,
                    "compaction_epoch": self._v3_compaction_epoch,
                    "display_path": canonical[:200],
                    "span_label": "",
                    "turn_id": current_turn,
                    "turn_key": turn_key,
                    "turn_ordinal": turn_ordinal,
                    "batch_id": batch_id,
                }
            return None
        return None

    @staticmethod
    def _v3_proof_batch_id(proof_facts: Mapping[str, Any] | None) -> str:
        if not isinstance(proof_facts, Mapping):
            return ""
        for key in ("decision_batch_id", "batch_id", "decisionBatchId"):
            value = proof_facts.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""

    @staticmethod
    def _v3_proof_prior_model_visible(
        proof_facts: Mapping[str, Any] | None, current_turn_id: str
    ) -> bool:
        if not isinstance(proof_facts, Mapping):
            return False
        if proof_facts.get("model_visible") is not True:
            return False
        if (
            proof_facts.get("prior_turn") is True
            or proof_facts.get("previous_turn") is True
        ):
            return True
        for key in (
            "model_visible_turn",
            "model_visible_turn_id",
            "visible_turn_id",
        ):
            value = proof_facts.get(key)
            if isinstance(value, str) and value.strip():
                if value.strip() != current_turn_id:
                    return True
            elif isinstance(value, int) and not isinstance(value, bool):
                return True
        turn_value = proof_facts.get("turn_id")
        if (
            isinstance(turn_value, str)
            and turn_value.strip()
            and turn_value.strip() != current_turn_id
        ):
            return True
        return False

    @staticmethod
    def _v3_same_uncommitted_scope(
        prev: Mapping[str, Any],
        *,
        turn_id: str,
        turn_key: tuple[str, str],
        batch_id: str,
        proof_facts: Mapping[str, Any] | None,
    ) -> bool:
        facts = proof_facts if isinstance(proof_facts, Mapping) else {}
        if facts.get("same_batch") is True or facts.get("sameBatch") is True:
            return True
        prev_batch = str(prev.get("batch_id") or "")
        if batch_id and prev_batch and batch_id == prev_batch:
            return True
        if OnlineGovernor._v3_proof_prior_model_visible(
            facts, turn_id
        ):
            return False
        prev_turn = str(prev.get("turn_id") or "")
        if turn_id and prev_turn and turn_id == prev_turn:
            return True
        prev_key = prev.get("turn_key")
        if prev_key == turn_key and turn_key != ("", ""):
            return True
        return False

    @staticmethod
    def _v3_result_truncated(
        output_text: str,
        proof_facts: Mapping[str, Any] | None,
        is_error: bool | None,
    ) -> bool:
        if is_error is True:
            return True
        facts = proof_facts if isinstance(proof_facts, Mapping) else {}
        if facts.get("is_error") is True or facts.get("isError") is True:
            return True
        if facts.get("call_succeeded") is False:
            return True
        for key in ("truncated", "isTruncated", "partial"):
            if facts.get(key) is True:
                return True
        if facts.get("complete") is False:
            return True
        for key in ("status", "result_status"):
            value = facts.get(key)
            if isinstance(value, str) and value.strip().casefold() in {
                *_FAILURE_STATUSES,
                "interrupted",
                "denied",
                "unknown",
                "partial",
            }:
                return True
        if _V3_OUTPUT_CAPPED_RE.search(output_text):
            return True
        return bool(_F4_TRUNCATION_MARKERS.search(output_text))

    def _v3_compaction_proof_blocked(
        self, proof_facts: Mapping[str, Any] | None
    ) -> bool:
        if not isinstance(proof_facts, Mapping):
            return False
        for key in (
            "compacted",
            "compaction",
            "compaction_occurred",
            "context_compacted",
            "session_compacted",
        ):
            if proof_facts.get(key) is True:
                return True
        for key in (
            "compaction_epoch",
            "context_compaction_epoch",
            "session_compaction_epoch",
        ):
            value = proof_facts.get(key)
            if (
                isinstance(value, int)
                and not isinstance(value, bool)
                and value != self._v3_compaction_epoch
            ):
                return True
        return False

    def _v3_disk_digest_matches(
        self,
        norm_path: str,
        prev: Mapping[str, Any],
        proof_facts: Mapping[str, Any] | None,
    ) -> bool:
        facts = proof_facts if isinstance(proof_facts, Mapping) else {}
        for key in ("output_sha256", "content_sha256"):
            value = facts.get(key)
            if isinstance(value, str) and value and value != prev.get("sha256"):
                return False
        allowed_digests = {
            value
            for value in (prev.get("sha256"), prev.get("disk_sha"))
            if isinstance(value, str) and value
        }
        for key in ("file_sha256", "file_digest", "content_digest"):
            value = facts.get(key)
            if (
                isinstance(value, str)
                and value
                and allowed_digests
                and value not in allowed_digests
            ):
                return False
        digests = facts.get("file_digests")
        if isinstance(digests, Mapping):
            for raw_path, digest in digests.items():
                if not isinstance(raw_path, str) or not isinstance(digest, str):
                    continue
                if self._v3_normalize_path(raw_path, cwd=None) == norm_path:
                    if allowed_digests and digest not in allowed_digests:
                        return False
        if not norm_path:
            return True
        try:
            disk_path = Path(norm_path)
            exists = disk_path.is_file()
        except OSError:
            exists = False
        prev_disk = prev.get("disk_sha")
        if prev_disk is not None:
            if not exists:
                return False
            try:
                current = hashlib.sha256(disk_path.read_bytes()).hexdigest()
            except OSError:
                return False
            return current == prev_disk
        # The original read had no readable on-disk file; a file appearing
        # since then means the workspace changed.
        return not exists

    @staticmethod
    def _v3_disk_sha(norm_path: str) -> str | None:
        if not norm_path:
            return None
        try:
            path = Path(norm_path)
            if path.is_file():
                return hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            return None
        return None

    @staticmethod
    def _v3_requested_span_bounds(
        tool_input: Mapping[str, Any],
    ) -> tuple[Any, Any]:
        offset = tool_input.get("offset")
        if offset is None:
            for key in ("start_line", "startLine", "start"):
                value = tool_input.get(key)
                if value is not None:
                    offset = value
                    break
        limit = tool_input.get("limit")
        if limit is None:
            for key in ("end_line", "endLine", "num_lines", "numLines"):
                value = tool_input.get(key)
                if value is not None:
                    limit = value
                    break
        return offset, limit

    @staticmethod
    def _v3_returned_line_span(
        output_text: str,
    ) -> tuple[int, int] | None:
        if not isinstance(output_text, str) or not output_text:
            return None
        match = _V3_SHOWING_LINES_RE.search(output_text)
        if match is not None:
            start = int(match.group(1))
            end = int(match.group(2))
            if start > 0 and end >= start:
                return start, end
        numbers: list[int] = []
        for line in output_text.splitlines():
            line_match = _V3_NUMBERED_LINE_RE.match(line)
            if line_match is not None:
                numbers.append(int(line_match.group(1)))
        eof_match = _V3_EOF_TOTAL_RE.search(output_text)
        if eof_match is not None:
            total = int(eof_match.group(1))
            start = numbers[0] if numbers else 1
            if total >= start:
                return start, total
        if numbers:
            first = numbers[0]
            last = numbers[-1]
            if last >= first:
                return first, last
        return None

    @classmethod
    def _v3_requested_span_mismatch(
        cls, tool_input: Mapping[str, Any], output_text: str
    ) -> bool:
        """True when an explicit requested start/offset contradicts returned lines."""

        offset, _limit = cls._v3_requested_span_bounds(tool_input)
        if offset is None or isinstance(offset, bool):
            return False
        try:
            req_start = int(offset)
        except (TypeError, ValueError):
            return False
        if req_start <= 0:
            return False
        returned = cls._v3_returned_line_span(output_text)
        if returned is None:
            return False
        ret_start, ret_end = returned
        if ret_start != req_start or ret_end < req_start:
            return True
        return False

    @classmethod
    def _v3_span_key(
        cls, tool_input: Mapping[str, Any], output_text: str = ""
    ) -> str:
        offset, limit = cls._v3_requested_span_bounds(tool_input)
        span = cls._v3_returned_line_span(output_text)
        returned = f"{span[0]}-{span[1]}" if span is not None else ""
        return f"{offset}:{limit}|{returned}"

    @classmethod
    def _v3_span_label(
        cls, tool_input: Mapping[str, Any], output_text: str = ""
    ) -> str:
        del output_text
        offset, limit = cls._v3_requested_span_bounds(tool_input)
        if offset is None and limit is None:
            return "full file"
        return (
            f"offset={offset if offset is not None else 1} "
            f"limit={limit if limit is not None else 'end'}"
        )

    def _v3_write_spill(
        self,
        output_text: str,
        *,
        call_id: str | None,
        cwd: str | None,
        turn_ord: int | None = None,
    ) -> Path:
        forbidden_roots: list[Path] = []
        if isinstance(cwd, str) and cwd.strip():
            try:
                cwd_resolved = Path(cwd).resolve()
            except (OSError, ValueError):
                cwd_resolved = None
            if cwd_resolved is not None:
                forbidden_roots.append(cwd_resolved)
                current = cwd_resolved
                while True:
                    name = current.name.casefold()
                    if (
                        name in {"w", "workspace"}
                        or (current / ".git").exists()
                    ):
                        if current not in forbidden_roots:
                            forbidden_roots.append(current)
                    parent = current.parent
                    if parent == current:
                        break
                    current = parent

        def _conflicts_workspace(candidate: Path) -> bool:
            try:
                resolved = candidate.resolve()
            except (OSError, ValueError):
                return True
            for root in forbidden_roots:
                if resolved.is_relative_to(root) or root.is_relative_to(
                    resolved
                ):
                    return True
            return False

        candidates: list[Path] = []
        env_root = os.environ.get("RQ4_NATIVE_ROOT") or os.environ.get(
            "RQ4_STATE_DIR"
        )
        if env_root:
            candidates.append(Path(env_root) / "spills")
        explicit_spill_root = (
            os.environ.get("TOKENGUARD_SPILL_ROOT") or ""
        ).strip()
        if explicit_spill_root:
            explicit_path = Path(explicit_spill_root)
            candidates.append(
                explicit_path
                if explicit_path.name == "spills"
                else explicit_path / "spills"
            )
        if self._audit_path is not None:
            candidates.append(self._audit_path.parent / "spills")
        default_spill_root = _default_spill_root()
        candidates.append(
            default_spill_root
            if default_spill_root.name == "spills"
            else default_spill_root / "spills"
        )
        spill_dir: Path | None = None
        for candidate in candidates:
            if not _conflicts_workspace(candidate):
                spill_dir = candidate
                break
        if spill_dir is None:
            spill_dir = (
                default_spill_root / "spills" / uuid.uuid4().hex[:8]
            )
        safe_call = re.sub(
            r"[^A-Za-z0-9_.-]+", "_", str(call_id or "unknown")
        ).strip("._") or "unknown"
        safe_call = safe_call[:64]
        spill_dir.mkdir(parents=True, exist_ok=True)
        step = self._v3_shaping_step_seq
        spill_path: Path | None = None
        for _ in range(8):
            candidate_path = spill_dir / (
                f"spill_step{step:04d}_{safe_call}_"
                f"{uuid.uuid4().hex[:8]}.txt"
            )
            try:
                with open(
                    candidate_path, "x", encoding="utf-8", newline=""
                ) as handle:
                    handle.write(output_text)
            except FileExistsError:
                continue
            spill_path = candidate_path
            break
        if spill_path is None:
            spill_path = spill_dir / (
                f"spill_step{step:04d}_{safe_call}_"
                f"{uuid.uuid4().hex}.txt"
            )
            with open(
                spill_path, "x", encoding="utf-8", newline=""
            ) as handle:
                handle.write(output_text)
        if os.name != "nt":
            try:
                os.chmod(spill_path, 0o600)
            except OSError:
                pass
        norm_spill = self._v3_normalize_path(str(spill_path), cwd=None)
        if not norm_spill:
            norm_spill = str(spill_path).replace("\\", "/")
        self._v3_spill_paths_by_turn[norm_spill] = (
            turn_ord if turn_ord is not None else step
        )
        return spill_path

    @staticmethod
    def _v3_fold_header(
        original_chars: int,
        line_count: int,
        omitted_lines: int,
        spill_path: str,
    ) -> str:
        return (
            f"[TokenGuard deterministic log fold: original {original_chars} "
            f"chars / {line_count} lines; omitted {omitted_lines} non-error "
            f"middle lines. Full verbatim output saved to: {spill_path} "
            f"(use read with offset/limit if you need omitted lines)]"
        )

    @staticmethod
    def _v3_unique_error_lines(lines: list[str]) -> list[str]:
        primary: list[str] = []
        secondary: list[str] = []
        seen: set[str] = set()
        for line in lines:
            p_match = _V3_FOLD_PRIMARY_ERROR_LINE_RE.search(line)
            match = p_match or _V3_FOLD_ERROR_LINE_RE.search(line)
            if match is None:
                continue
            if len(line) <= _V3_FOLD_LINE_CHARS or match.end() <= _V3_FOLD_LINE_CHARS:
                trimmed = line[:_V3_FOLD_LINE_CHARS]
            else:
                win_start = max(0, match.start() - 60)
                trimmed = (
                    "..."
                    + line[win_start : win_start + _V3_FOLD_LINE_CHARS - 3]
                )
            if trimmed in seen:
                continue
            seen.add(trimmed)
            if p_match is not None:
                if len(primary) < _V3_FOLD_KEY_LINE_CAP:
                    primary.append(trimmed)
            elif len(secondary) < _V3_FOLD_KEY_LINE_CAP:
                secondary.append(trimmed)
        return (primary + secondary)[:_V3_FOLD_KEY_LINE_CAP]

    @staticmethod
    def _v3_fit_lines(
        lines: list[str], budget: int, *, from_tail: bool = False
    ) -> tuple[str, int]:
        if budget <= 0 or not lines:
            return "", 0
        ordered = list(reversed(lines)) if from_tail else lines
        kept: list[str] = []
        used = 0
        for line in ordered:
            needed = len(line) + (1 if kept else 0)
            if used + needed > budget:
                break
            kept.append(line)
            used += needed
        if from_tail:
            kept.reverse()
        return "\n".join(kept), len(kept)

    @classmethod
    def _v3_build_folded_text(
        cls, output_text: str, *, spill_path: str
    ) -> str:
        lines = output_text.splitlines()
        total_chars = len(output_text)
        error_lines = cls._v3_unique_error_lines(lines)
        if len(lines) <= _V3_FOLD_MIDDLE_MIN_LINES:
            header = cls._v3_fold_header(
                total_chars, len(lines), 0, spill_path
            )
            available = max(
                0, _V3_FOLD_TOTAL_CHARS - len(header) - 4
            )
            error_text, _ = cls._v3_fit_lines(
                error_lines,
                min(_V3_FOLD_ERROR_BUDGET_CHARS, available),
            )
            remaining = available - len(error_text)
            if error_text:
                remaining -= 1
            head_budget = max(
                0, min(_V3_FOLD_SINGLE_HEAD_CHARS, remaining)
            )
            head = output_text[:head_budget]
            remaining -= len(head)
            tail_budget = max(
                0, min(_V3_FOLD_SINGLE_TAIL_CHARS, remaining - 64)
            )
            tail = (
                output_text[-tail_budget:]
                if tail_budget > 0 and len(output_text) > tail_budget
                else ""
            )
            omitted_chars = max(0, total_chars - len(head) - len(tail))
            marker = f"\n... [{omitted_chars} middle chars omitted] ...\n"
            parts = [header]
            if error_text:
                parts.append(error_text)
            parts.append(head + marker + tail)
            folded = "\n".join(parts)
            return folded[:_V3_FOLD_TOTAL_CHARS]

        head_candidates = [
            line[:_V3_FOLD_LINE_CHARS]
            for line in lines[:_V3_FOLD_HEAD_LINES]
        ]
        tail_candidates = [
            line[:_V3_FOLD_LINE_CHARS]
            for line in lines[-_V3_FOLD_TAIL_LINES:]
        ]
        max_header = cls._v3_fold_header(
            total_chars, len(lines), len(lines), spill_path
        )
        available = max(
            0, _V3_FOLD_TOTAL_CHARS - len(max_header) - 3
        )
        error_text, error_kept = cls._v3_fit_lines(
            error_lines,
            min(_V3_FOLD_ERROR_BUDGET_CHARS, available),
        )
        remaining = available - len(error_text)
        if error_text:
            remaining -= 1
        tail_text, tail_kept = cls._v3_fit_lines(
            tail_candidates,
            min(_V3_FOLD_TAIL_BUDGET_CHARS, remaining),
            from_tail=True,
        )
        remaining -= len(tail_text)
        if tail_text:
            remaining -= 1
        head_text, head_kept = cls._v3_fit_lines(
            head_candidates,
            min(_V3_FOLD_HEAD_BUDGET_CHARS, remaining),
        )
        omitted_lines = max(
            0, len(lines) - head_kept - tail_kept - error_kept
        )
        header = cls._v3_fold_header(
            total_chars, len(lines), omitted_lines, spill_path
        )
        parts = [header]
        if head_text:
            parts.append(head_text)
        if error_text:
            parts.append(error_text)
        if tail_text:
            parts.append(tail_text)
        folded = "\n".join(parts)
        return folded[:_V3_FOLD_TOTAL_CHARS]

    def _v3_record_shaping_audit(
        self,
        *,
        turn_id: str | None,
        call_id: str | None,
        attempt_id: str | None,
        reason_code: str,
        subtype: str | None,
        detected: bool,
    ) -> None:
        hit = None
        if subtype is not None:
            hit = self._v3_synthetic_hit(
                subtype,
                call_id=call_id,
                unit_id=(
                    f"v3-shaping:{self._v3_shaping_step_seq}:{subtype}"
                ),
                rationale=reason_code,
            )
        self._record_audit(
            delivery_id=None,
            turn_id=turn_id or "",
            call_id=call_id,
            stage="post",
            detected=detected,
            hit=hit,
            action=InterventionAction.OBSERVE_ONLY,
            balance_decision=None,
            allow_execution=True,
            attempt_id=attempt_id,
            reason_code=reason_code,
        )

    @staticmethod
    def _v3_synthetic_hit(
        subtype: str,
        *,
        call_id: str | None,
        unit_id: str,
        rationale: str,
    ) -> DetectionHit | None:
        normalized = normalize_hit_to_subtype(subtype_override=subtype)
        if normalized is None:
            return None
        return DetectionHit(
            unit_id=unit_id,
            node_id=f"v3:{subtype}",
            call_id=call_id,
            subtype=normalized,
            kind=f"v3:{subtype}",
            category=subtype,
            decided_by="structural",
            rationale=rationale,
            stage="post",
        )

    def _v3_normalize_path(
        self,
        raw: object,
        *,
        cwd: str | None = None,
        path_platform: Platform | None = None,
    ) -> str:
        if not isinstance(raw, str) or not raw.strip():
            return ""
        cleaned = raw.strip()
        try:
            key = tool_path_key(
                cleaned, cwd=cwd, path_platform=path_platform
            )
        except (TypeError, ValueError):
            key = ""
        if key:
            return key
        text = cleaned.replace("\\", "/")
        if (
            cwd
            and not text.startswith("/")
            and not re.match(r"^[A-Za-z]:/", text)
        ):
            base = str(cwd).replace("\\", "/").rstrip("/")
            text = base + "/" + text
        normalized = posixpath.normpath(text)
        if path_platform == "windows" or (
            path_platform is None and os.name == "nt"
        ):
            normalized = normalized.casefold()
        return normalized

    def _v3_tool_path(
        self,
        tool_input: Mapping[str, Any],
        *,
        cwd: str | None,
        path_platform: Platform | None = None,
    ) -> str:
        raw = self._audit_path_from_input(tool_input)
        if raw is None:
            return ""
        return self._v3_normalize_path(
            raw, cwd=cwd, path_platform=path_platform
        )

    def _v3_norm_cwd(self, cwd: str | None) -> str:
        if not isinstance(cwd, str) or not cwd.strip():
            return ""
        return self._v3_normalize_path(cwd, cwd=None)

    def handle_post_tool_result(
        self,
        *,
        turn_id: str,
        event: ReplayEvent,
        mutated_paths: Sequence[str] | None = None,
        call_succeeded: bool = False,
        tool_name: str | None = None,
        tool_input: Facts | None = None,
        cwd: str | None = None,
        path_platform: Platform | None = None,
        proof_facts: Facts | None = None,
    ) -> list[GovernanceDecision]:
        """Observe a real result, settle its proof, and emit post decisions.

        The scope, event id, attempt and terminal source are all checked
        before any state changes, so a replayed or contradictory result is
        inert.  Only the first real result may settle the write reservation,
        expire its chains, index the result and reach detection.  A success
        prefers the stored PRE identity, so a POST without ``tool_name`` still
        resets the chain it really belongs to.
        """

        self._apply_published_intent_snapshot()
        event_id = getattr(event, "event_id", None)
        supplied = self._runner_failure_facts.pop(event_id, None)
        if self._policy.ablation_arm is AblationArm.EMPTY_PLUGIN:
            return []
        call_id = getattr(event, "call_id", None)
        event_key = (self._scope, event_id)
        if event_id and event_key in self._seen_post_events:
            return []
        attempt_id = self._resolve_attempt_for_event(event)
        registration = self._pre_registrations.get(attempt_id)
        if (
            supplied is not None
            and proof_facts is None
            and registration is not None
            and supplied[0] == registration.canonical_digest
            and supplied[1].get("status") == "deterministic_failure"
            and self._event_definitive_failure(event)
            and not self._event_partial(event)
        ):
            proof_facts = supplied[1]
            mutated_paths = ()
        terminal_key = (
            self._scope,
            attempt_id or call_id or event_id,
            "tool_result",
        )
        if terminal_key in self._seen_terminal:
            return []
        if event_id:
            self._seen_post_events.add(event_key)
        self._seen_terminal.add(terminal_key)

        previous_started = self._hook_started_at
        previous_step = self._hook_step_seq
        previous_detect_ms = self._hook_detect_ms
        previous_balance_ms = self._hook_balance_ms
        self._hook_started_at = time.perf_counter()
        self._hook_step_seq = self._event_step_seq(event)
        self._hook_detect_ms = 0.0
        self._hook_balance_ms = 0.0
        try:
            decisions = self._finish_post_tool_result(
                turn_id=turn_id,
                event=event,
                attempt_id=attempt_id,
                event_id=event_id,
                mutated_paths=mutated_paths,
                call_succeeded=call_succeeded,
                tool_name=tool_name,
                tool_input=tool_input,
                cwd=cwd,
                path_platform=path_platform,
                proof_facts=proof_facts,
            )
            if not self._policy.detect_only:
                if self._pending_denied_post_guides:
                    decisions.extend(self.drain_pending_denied_post_guides())
                has_delivery = any(
                    decision.payload is not None
                    or decision.action in _DELIVERY_ACTIONS
                    for decision in decisions
                )
                decisions.extend(
                    self._evaluate_v3_post_guides(
                        turn_id=turn_id,
                        event=event,
                        attempt_id=attempt_id,
                        tool_name=tool_name,
                        tool_input=tool_input,
                        cwd=cwd,
                        path_platform=path_platform,
                        proof_facts=proof_facts,
                        call_succeeded=call_succeeded,
                        allow_emit=not has_delivery,
                    )
                )
            return decisions
        finally:
            self._hook_started_at = previous_started
            self._hook_step_seq = previous_step
            self._hook_detect_ms = previous_detect_ms
            self._hook_balance_ms = previous_balance_ms

    def _finish_post_tool_result(
        self,
        *,
        turn_id: str,
        event: ReplayEvent,
        attempt_id: str | None,
        event_id: str | None,
        mutated_paths: Sequence[str] | None,
        call_succeeded: bool,
        tool_name: str | None,
        tool_input: Facts | None,
        cwd: str | None,
        path_platform: Platform | None,
        proof_facts: Facts | None,
    ) -> list[GovernanceDecision]:
        normalized = self._normalize_result_event(event, attempt_id)
        pending = self._pending.get(attempt_id) if attempt_id is not None else None
        registration = (
            self._pre_registrations.get(attempt_id) if attempt_id is not None else None
        )
        if pending is not None:
            audit = pending.decision.audit
            session_epoch = self._session_decision_epoch(
                audit.turn_id, attempt_id, audit.model_decision_id, audit.decision_batch_id
            )
        else:
            model_id, batch_id, _ = self._decision_metadata(
                call=None, event=event, tool_input=None
            )
            session_epoch = self._session_decision_epoch(
                turn_id,
                attempt_id or getattr(event, "call_id", None) or event_id,
                model_id,
                batch_id,
            )
        unstarted_denial = False
        session_tool = None
        if attempt_id is not None and pending is not None:
            if attempt_id not in self._started_attempts:
                if pending.denial and self._is_unstarted_notification(event):
                    # A denial receipt is not an execution outcome: settle the
                    # refusal through the terminal path and keep it out of the
                    # graph entirely.
                    unstarted_denial = True
                    self.settle_unstarted(
                        attempt_id=attempt_id,
                        reason="host_denied",
                        evidence_id=event_id,
                    )
                else:
                    self._started_attempts.add(attempt_id)
                    pending.started = True
                    # Observe/pop any denial through the C5 path so a real
                    # execution (even after a false refusal) is visible once.
                    self._session.withdraw_denial(
                        attempt_id=attempt_id,
                        request=pending.request,
                        call=pending.call,
                    )
                    if pending.denial:
                        state = (
                            self._deliveries.get(pending.delivery_id)
                            if pending.delivery_id is not None
                            else None
                        )
                        if state is not None:
                            self._reverse_denial(
                                state,
                                evidence_id=event_id,
                                reason_code="execution_contradicted",
                            )

        if not unstarted_denial:
            succeeded = bool(call_succeeded) or self._event_succeeded(event)
            base_cwd = (
                cwd
                if cwd is not None
                else (
                    registration.cwd
                    if registration is not None
                    else getattr(event, "cwd", None)
                )
            )
            write_evidence = self._apply_result_evidence(
                attempt_id=attempt_id,
                event=event,
                mutated_paths=mutated_paths,
                path_platform=path_platform,
                succeeded=succeeded,
                proof_facts=proof_facts,
                cwd=cwd,
            )
            if succeeded:
                self._apply_success_reset(
                    attempt_id=attempt_id,
                    turn_id=turn_id,
                    registration=registration,
                    tool_name=tool_name,
                    tool_input=tool_input,
                    cwd=base_cwd,
                    path_platform=path_platform,
                )
            session_tool = self._session_attempt_tool(attempt_id)
            if session_tool is None:
                raw_arguments = getattr(event, "arguments", None)
                recorded_input = (
                    raw_arguments if isinstance(raw_arguments, Mapping) else None
                )
                session_tool = self._session_tool(
                    tool_name or getattr(event, "tool_name_raw", None) or "",
                    tool_input if tool_input is not None else recorded_input,
                    base_cwd,
                    path_platform,
                )
            self._record_shell_a1_result(
                registration=registration,
                tool=session_tool,
                succeeded=succeeded and not self._event_partial(event),
                write_evidence=write_evidence,
            )
            self._observe_session_tool_result(
                event=event,
                decision_epoch=session_epoch,
                prior_decision=pending.decision if pending is not None else None,
                succeeded=succeeded,
                tool=session_tool,
            )
            self._record_attempt_result(
                attempt_id=attempt_id,
                event=event,
                proof_facts=proof_facts,
                succeeded=succeeded,
                write_evidence=write_evidence,
            )

        detect_started = time.perf_counter()
        delta = self._session.on_post_tool_result(normalized)
        self._add_hook_detect_ms(detect_started)
        return self._decisions_from_delta(
            delta,
            turn_id=turn_id,
            session_epoch=session_epoch,
            result_call_ids=(
                getattr(normalized, "call_id", None),
                getattr(normalized, "original_call_id", None),
            ),
            result_tool=session_tool,
        )

    # -- TokenGuard-v3 B2-3/B3 post-result guides --------------------------

    def _has_unsettled_batch_siblings(
        self,
        *,
        attempt_id: str | None,
        decision_batch_id: str | None,
        model_decision_id: str | None,
    ) -> bool:
        """True while a sibling call from the same model batch has no result yet."""

        batch_key = decision_batch_id or model_decision_id
        if not batch_key:
            return False
        for other_id, registration in self._pre_registrations.items():
            if other_id == attempt_id:
                continue
            sibling_key = (
                registration.decision_batch_id
                or registration.model_decision_id
            )
            if sibling_key != batch_key:
                continue
            if other_id in self._attempt_result_facts:
                continue
            if other_id in self._unstarted_proven:
                continue
            if other_id in self._cancelled_attempts:
                continue
            if (self._scope, other_id, "tool_result") in self._seen_terminal:
                continue
            return True
        return False

    def _evaluate_v3_post_guides(
        self,
        *,
        turn_id: str,
        event: ReplayEvent,
        attempt_id: str | None,
        tool_name: str | None,
        tool_input: Mapping[str, Any] | None,
        cwd: str | None,
        path_platform: Platform | None,
        proof_facts: Mapping[str, Any] | None,
        call_succeeded: bool,
        allow_emit: bool,
        record_progress: bool = True,
    ) -> list[GovernanceDecision]:
        if self._policy.detect_only:
            return []
        enable_chunk_guide = bool(
            getattr(self._policy, "enable_f2_chunk_merge_guide", False)
        )
        enable_stagnation = bool(
            getattr(self._policy, "enable_stagnation_breaker", False)
        )
        enable_full_write = bool(
            getattr(self._policy, "enable_full_write_patch_guide", False)
        )
        enable_exploration_drift = bool(
            getattr(self._policy, "enable_exploration_drift_semantic", False)
        )
        enable_staged_v2 = bool(
            getattr(self._policy, "enable_staged_behavior_governance", False)
        )
        enable_f4_narrow = bool(
            getattr(self._policy, "f4_narrow_stage2_filter", False)
        )
        if not (
            enable_chunk_guide
            or enable_stagnation
            or enable_full_write
            or enable_exploration_drift
            or enable_staged_v2
            or enable_f4_narrow
        ):
            return []
        if attempt_id and (
            attempt_id in self._unstarted_proven
            or attempt_id in self._cancelled_attempts
        ):
            return []
        low_tool = str(
            tool_name or getattr(event, "tool_name_raw", None) or ""
        ).strip().casefold()
        if isinstance(tool_input, Mapping) and tool_input:
            input_map: Mapping[str, Any] = tool_input
        else:
            raw_arguments = getattr(event, "arguments", None)
            input_map = (
                raw_arguments if isinstance(raw_arguments, Mapping) else {}
            )
        base_cwd = cwd if cwd is not None else getattr(event, "cwd", None)
        norm_path = self._v3_tool_path(
            input_map, cwd=base_cwd, path_platform=path_platform
        )
        call_id = getattr(event, "call_id", None)
        event_id = getattr(event, "event_id", None)
        raw_ref = getattr(event, "source_ref", None)
        ref = raw_ref if isinstance(raw_ref, Mapping) else {}
        facts = proof_facts if isinstance(proof_facts, Mapping) else {}
        is_error = self._v3_event_is_error(event, ref, facts)
        exit_code = self._result_exit_code(ref, facts)
        success = (
            (bool(call_succeeded) or self._event_succeeded(event))
            and not is_error
            and exit_code in (None, 0)
        )

        # Track first-time successful reads and clear edited chunk history.
        if low_tool in _V3_READ_TOOL_NAMES and success and norm_path:
            if norm_path not in self._v3_read_files_seen:
                self._v3_read_files_seen.add(norm_path)
                self._v3_files_read_since_last_fail.add(norm_path)
        if low_tool in _WRITE_TOOL_NAMES and success and norm_path:
            self._v3_chunked_read_history.pop(norm_path, None)

        output_text = self._v3_event_output_text(event, facts)
        candidates: list[dict[str, Any]] = []

        # B2-3: F.2 chunked-read merge guide.
        if (
            enable_chunk_guide
            and low_tool in _V3_READ_TOOL_NAMES
            and success
            and norm_path
        ):
            match = _V3_DSH_PARTIAL_FOOTER_RE.search(output_text)
            if match is not None:
                start_line = int(match.group(1))
                end_line = int(match.group(2))
                total_lines = int(match.group(3))
                history = self._v3_chunked_read_history.setdefault(
                    norm_path, []
                )
                history.append(
                    (
                        start_line,
                        end_line,
                        total_lines,
                        self._write_mutation_seq,
                    )
                )
                unedited = [
                    entry
                    for entry in history
                    if entry[3] == self._write_mutation_seq
                ]
                if len(unedited) >= 2:
                    remaining = total_lines - end_line
                    next_start = end_line + 1
                    max_rem = int(
                        getattr(
                            self._policy,
                            "f2_chunk_merge_max_remaining_lines",
                            600,
                        )
                        or 600
                    )
                    if 0 < remaining <= max_rem:
                        candidates.append(
                            {
                                "subtype": "F.2",
                                "action": InterventionAction.GUIDE_POST,
                                "reason_code": "v3_f2_chunk_merge_guide",
                                "message": (
                                    f"This file has {total_lines} lines "
                                    f"total; read the remaining lines "
                                    f"{next_start}-{total_lines} in one call."
                                ),
                                "target_key": norm_path,
                            }
                        )

        # B3-1: stagnation breaker (C.2/C.1).
        if enable_stagnation and low_tool in _SHELL_TOOL_NAMES:
            if success:
                self._v3_stagnation_last_sig = None
                self._v3_stagnation_streak = 0
                self._v3_files_read_since_last_fail.clear()
            else:
                signature = self._v3_failure_signature(
                    input_map, output_text
                )
                if (
                    signature == self._v3_stagnation_last_sig
                    and len(self._v3_files_read_since_last_fail) == 0
                ):
                    self._v3_stagnation_streak += 1
                else:
                    self._v3_stagnation_last_sig = signature
                    self._v3_stagnation_streak = 1
                    self._v3_files_read_since_last_fail.clear()
                threshold = int(
                    getattr(
                        self._policy, "stagnation_repeat_threshold", 3
                    )
                    or 3
                )
                if (
                    self._v3_stagnation_streak >= threshold
                    and signature
                    not in self._v3_stagnation_emitted_sigs
                ):
                    self._v3_stagnation_emitted_sigs.add(signature)
                    candidates.append(
                        {
                            "subtype": "C.2",
                            "action": InterventionAction.REMIND_POST,
                            "reason_code": "v3_stagnation_breaker",
                            "message": (
                                "Same failure repeated 3 times with no new "
                                "files read: change approach or stop and "
                                "report accurately."
                            ),
                            "target_key": signature,
                        }
                    )

        # B3-2: full-file write -> apply_patch guide.
        if (
            enable_full_write
            and low_tool in {"write", "write_file"}
            and success
            and norm_path
            and norm_path in self._v3_read_files_seen
            and not self._v3_full_write_guide_emitted
        ):
            self._v3_full_write_guide_emitted = True
            candidates.append(
                {
                    "subtype": "F.2",
                    "action": InterventionAction.GUIDE_POST,
                    "reason_code": "v3_full_write_patch_guide",
                    "message": (
                        "For future localized edits to already-read files, "
                        "prefer apply_patch instead of full-file write."
                    ),
                    "target_key": norm_path,
                }
            )

        (
            model_decision_id,
            decision_batch_id,
            raw_arguments_digest,
        ) = self._decision_metadata(
            call=None, event=event, tool_input=input_map or None
        )
        if (model_decision_id is None or decision_batch_id is None) and attempt_id:
            pre_reg = self._pre_registrations.get(attempt_id)
            if pre_reg is not None:
                if model_decision_id is None:
                    model_decision_id = pre_reg.model_decision_id
                if decision_batch_id is None:
                    decision_batch_id = pre_reg.decision_batch_id

        staged_v22_mode = bool(
            getattr(self._policy, "staged_v22_mode", False)
        )
        whole_step = False
        if staged_v22_mode or self._staged_levers is not None:
            batch_complete = not self._has_unsettled_batch_siblings(
                attempt_id=attempt_id,
                decision_batch_id=decision_batch_id,
                model_decision_id=model_decision_id,
            )
            current_batch_key = (
                str(decision_batch_id or model_decision_id or "") or None
            )
            if self._policy.focused_feedback:
                # The host starts edits and commands one by one, so a later
                # call of the same step may not have shown up yet.
                size = self._step_sizes.get(current_batch_key or "")
                started = sum(
                    (reg.decision_batch_id or reg.model_decision_id) == current_batch_key
                    for reg in self._pre_registrations.values()
                )
                if size is not None:
                    whole_step = batch_complete and started >= size
                    batch_complete = whole_step
                elif self._canonical_host() != "dsh":
                    whole_step = batch_complete
                else:
                    whole_step = False
        else:
            batch_complete = True
            current_batch_key = None

        if record_progress and (enable_staged_v2 or enable_f4_narrow):
            self._record_v2_progress_step(
                low_tool=low_tool,
                input_map=input_map,
                norm_path=norm_path,
                success=success,
                model_decision_id=model_decision_id,
                decision_batch_id=decision_batch_id,
                output_text=output_text,
                cwd=base_cwd,
                started_after=self._results_at_start.get(attempt_id or ""),
            )

        # Stage 2 mature: sparse semantic exploration-drift anchor (E.1).
        if enable_exploration_drift:
            is_ro_step = self._record_exploration_drift_step(
                turn_id=turn_id,
                model_decision_id=model_decision_id,
                decision_batch_id=decision_batch_id,
                low_tool=low_tool,
                input_map=input_map,
                norm_path=norm_path,
                success=success,
            )
            streak_thresh = int(
                getattr(self._policy, "exploration_drift_streak_threshold", 8)
                or 8
            )
            turn_thresh = int(
                getattr(self._policy, "exploration_drift_turn_threshold", 5)
                or 5
            )
            max_calls = int(
                getattr(self._policy, "exploration_drift_max_calls", 2)
            )
            cooldown_calls = int(
                getattr(self._policy, "exploration_drift_cooldown_calls", 6)
                or 6
            )
            allow_drift_check = (
                allow_emit
                and not candidates
                and is_ro_step
                and self._exp_drift_readonly_streak >= streak_thresh
                and len(self._exp_drift_readonly_turns) >= turn_thresh
                and self._exp_drift_checks_used < max_calls
                and (
                    self._exp_drift_checks_used == 0
                    or self._exp_drift_calls_since_check >= cooldown_calls
                )
                and self._balance_soft_reminder_circuit_breaker_reason(
                    "E.1", attempt_id
                ) is None
                and not self._should_suppress_post_remind(
                    "E.1",
                    turn_id,
                    target_key=f"exp_drift:{self._exp_drift_checks_used + 1}",
                    attempt_id=attempt_id,
                    model_decision_id=model_decision_id,
                    decision_batch_id=decision_batch_id,
                )
                and self._policy.constrain_final(
                    InterventionAction.REMIND_POST,
                    host_capabilities=self._host_capabilities,
                ) in _DELIVERY_ACTIONS
            )
            if allow_drift_check:
                drifting, guidance = self._run_exploration_drift_semantic_check(
                    event=event, call_id=call_id
                )
                if drifting and guidance:
                    candidates.append(
                        {
                            "subtype": "E.1",
                            "action": InterventionAction.REMIND_POST,
                            "reason_code": "v3_exploration_drift_semantic",
                            "message": guidance,
                            "target_key": (
                                f"exp_drift:{self._exp_drift_checks_used}"
                            ),
                        }
                    )

        # Stage 2 V2.3: deterministic levers, one fixed note at a time.
        if (
            self._staged_levers is not None
            and allow_emit
            and batch_complete
            and not candidates
        ):
            if self._policy.focused_feedback:
                bans = self._read_user_bans(cwd=cwd, path_platform=path_platform)
                self._staged_levers.set_bans(
                    writes=bans["no_write"] is not None, runs=bool(bans["exec_bans"])
                )
            finish_checked = False

            def _check_finish() -> LeverReminder | None:
                nonlocal finish_checked
                finish_checked = True
                return self._staged_finish_reminder(
                    event=event, call_id=call_id
                )

            reminder = self._staged_levers.next_reminder(
                lambda request: self._staged_request_kind(
                    request, event=event, call_id=call_id
                ),
                whole_step=whole_step,
                finish_check=(
                    _check_finish
                    if bool(getattr(self._policy, "checklist_guided", False))
                    else None
                ),
            )
            if reminder is None and not finish_checked:
                reminder = _check_finish()
            if getattr(self._policy, "balance_quality_gate", False):
                for balance_decision in (
                    self._staged_levers.drain_balance_decisions()
                ):
                    self._session._record_semantic_evidence(
                        stage="v28_balance_quality_gate",
                        outcome=balance_decision.action,
                        reason=balance_decision.reason,
                        call_id=call_id,
                        event_id=getattr(event, "event_id", None),
                        extra=balance_decision.to_audit_dict(),
                    )
            if reminder is not None:
                candidates.append(
                    {
                        "subtype": reminder.subtype,
                        "action": InterventionAction.REMIND_POST,
                        "reason_code": reminder.reason_code,
                        "message": reminder.message,
                        "target_key": reminder.target_key,
                        "lever": reminder,
                    }
                )

        # Stage 2 V2: staged progress governance windows.
        staged_placebo_mode = bool(
            getattr(self._policy, "staged_placebo_mode", False)
        )
        if enable_staged_v2 and staged_placebo_mode:
            batch_count = len(self._v2_progress.batch_order)
            placebo_target_key = f"v22:placebo:{batch_count}"
            if (
                batch_complete
                and (
                    current_batch_key is None
                    or (
                        bool(self._v2_progress.batch_order)
                        and current_batch_key
                        == self._v2_progress.batch_order[-1]
                    )
                )
                and batch_count in (10, 22)
                and batch_count
                not in self._v22_placebo_emitted_batches
                and len(self._v22_placebo_emitted_batches)
                < self._v2_progress.max_visible_reminders
                and self._policy.constrain_final(
                    InterventionAction.REMIND_POST,
                    host_capabilities=self._host_capabilities,
                )
                in _DELIVERY_ACTIONS
            ):
                self._v22_placebo_emitted_batches.add(batch_count)
                candidates.append(
                    {
                        "subtype": "E.1",
                        "action": InterventionAction.REMIND_POST,
                        "reason_code": "v22_placebo_checkpoint",
                        "message": _V22_PLACEBO_GUIDANCE,
                        "target_key": placebo_target_key,
                    }
                )
        elif enable_staged_v2 and allow_emit and not candidates:
            elapsed_ratio: float | None = None
            semantics = getattr(self._session, "_semantics", None)
            deadline_fn = getattr(semantics, "deadline", None)
            if callable(deadline_fn):
                try:
                    now = time.monotonic()
                    total_budget = (
                        float(deadline_fn()) - self._v2_started_at
                    )
                    if 10.0 < total_budget < float("inf"):
                        elapsed_ratio = max(
                            0.0,
                            min(
                                1.0,
                                (now - self._v2_started_at)
                                / total_budget,
                            ),
                        )
                except Exception:
                    elapsed_ratio = None
            staged_candidate = self._v2_progress.evaluate_trigger(
                elapsed_ratio=elapsed_ratio,
                batch_complete=batch_complete,
                current_batch_key=current_batch_key,
            )
            if staged_candidate is not None:
                v22_nosem = staged_v22_mode and not bool(
                    getattr(self._policy, "staged_enable_semantic", True)
                )
                if v22_nosem:
                    current_idx = len(self._v2_progress.batch_order) - 1
                    if (
                        self._v22_candidate_checks
                        >= self._v2_progress.max_semantic_calls
                        or (
                            self._v22_candidate_checks > 0
                            and (
                                current_idx
                                - self._v2_progress.last_check_batch_idx
                            )
                            < self._v2_progress.min_batches_between_checks
                        )
                    ):
                        staged_candidate = None
            if staged_candidate is not None:
                receipt_budget_ok = (
                    not staged_v22_mode
                    or (
                        self._v22_visible_receipts_confirmed
                        + len(self._v22_pending_staged_deliveries)
                    )
                    < self._v2_progress.max_visible_reminders
                )
                if (
                    receipt_budget_ok
                    and self._balance_soft_reminder_circuit_breaker_reason(
                        staged_candidate.subtype, attempt_id
                    )
                    is None
                    and not self._should_suppress_post_remind(
                        staged_candidate.subtype,
                        turn_id,
                        target_key=f"v2:{staged_candidate.window}",
                        attempt_id=attempt_id,
                        model_decision_id=model_decision_id,
                        decision_batch_id=decision_batch_id,
                    )
                    and self._policy.constrain_final(
                        InterventionAction.REMIND_POST,
                        host_capabilities=self._host_capabilities,
                    )
                    in _DELIVERY_ACTIONS
                ):
                    intervene, guidance = (
                        self._run_staged_v2_semantic_check(
                            candidate=staged_candidate,
                            event=event,
                            call_id=call_id,
                        )
                    )
                    if intervene and guidance:
                        candidates.append(
                            {
                                "subtype": staged_candidate.subtype,
                                "action": InterventionAction.REMIND_POST,
                                "reason_code": (
                                    staged_candidate.reason_code
                                ),
                                "message": guidance,
                                "target_key": (
                                    f"v2:{staged_candidate.window}"
                                ),
                            }
                        )

        if not candidates:
            return []
        if not allow_emit and not (
            enable_staged_v2 and staged_placebo_mode
        ):
            return []
        for candidate in candidates:
            decision = self._deliver_v3_post_guide(
                turn_id=turn_id,
                event=event,
                attempt_id=attempt_id,
                call_id=call_id,
                event_id=event_id,
                low_tool=low_tool,
                subtype=str(candidate["subtype"]),
                action=candidate["action"],
                reason_code=str(candidate["reason_code"]),
                message=str(candidate["message"]),
                target_key=candidate["target_key"],
                model_decision_id=model_decision_id,
                decision_batch_id=decision_batch_id,
                raw_arguments_digest=raw_arguments_digest,
            )
            if decision is not None:
                lever = candidate.get("lever")
                if lever is not None and self._staged_levers is not None:
                    self._staged_levers.mark_emitted(
                        lever, decision.payload.delivery_id
                    )
                    self._session._record_semantic_evidence(
                        stage=f"v2_{lever.lever}",
                        outcome="rule_only_intervene",
                        reason=lever.message,
                        hit_subtype=lever.subtype,
                        call_id=call_id,
                        event_id=event_id,
                        extra={
                            "window": lever.lever,
                            "reason_code": lever.reason_code,
                            "batch_count": len(
                                self._v2_progress.batch_order
                            ),
                        },
                    )
                return [decision]
        return []

    def _is_readonly_step_for_exploration_drift(
        self,
        *,
        low_tool: str,
        input_map: Mapping[str, Any],
    ) -> bool:
        if low_tool in _WRITE_TOOL_NAMES:
            subcmd = str(input_map.get("command") or "").strip().casefold()
            return subcmd == "view"
        if low_tool in _SHELL_TOOL_NAMES:
            cmd = self._audit_command_from_input(input_map) or ""
            if not cmd.strip():
                return False
            if (
                _command_has_prohibition_mutation(cmd)
                or command_write_facts(cmd)
                or _command_has_classified_write(cmd)
            ):
                return False
            if (
                is_proven_readonly_shell(low_tool, input_map)
                or e_command_class(cmd) == "read_only"
                or _is_readonly_inspection_shell(cmd)
            ):
                return True
            return False
        return True

    def _record_exploration_drift_step(
        self,
        *,
        turn_id: str,
        model_decision_id: str | None,
        decision_batch_id: str | None = None,
        low_tool: str,
        input_map: Mapping[str, Any],
        norm_path: str | None,
        success: bool,
    ) -> bool:
        self._exp_drift_total_tool_calls += 1
        self._exp_drift_calls_since_check += 1
        status = "ok" if success else "err"
        if low_tool in _SHELL_TOOL_NAMES:
            command = self._audit_command_from_input(input_map) or ""
            first_line = (
                command.splitlines()[0].strip() if command.strip() else ""
            )
            cmd_snippet = first_line[:75]
            summary = f"{low_tool} '{cmd_snippet}' ({status})"
        else:
            target = norm_path or str(
                input_map.get("pattern") or input_map.get("query") or ""
            ).strip()
            target_snippet = " ".join(target.split())[:75]
            summary = f"{low_tool} {target_snippet} ({status})"
        summary = " ".join(summary.split())[:110]
        self._exp_drift_recent_steps.append(summary)
        if len(self._exp_drift_recent_steps) > 12:
            del self._exp_drift_recent_steps[:-12]
        is_ro = self._is_readonly_step_for_exploration_drift(
            low_tool=low_tool, input_map=input_map
        )
        if is_ro:
            self._exp_drift_readonly_streak += 1
            turn_key = str(
                decision_batch_id
                or model_decision_id
                or f"step:{self._exp_drift_total_tool_calls}"
            )
            self._exp_drift_readonly_turns.add(turn_key)
        else:
            self._exp_drift_readonly_streak = 0
            self._exp_drift_readonly_turns.clear()
        return is_ro

    @staticmethod
    def _sanitize_exploration_drift_guidance(raw: object) -> str:
        if not isinstance(raw, str):
            return _EXPLORATION_DRIFT_FALLBACK_GUIDANCE
        text = "".join(ch if ch.isprintable() else " " for ch in raw)
        text = " ".join(text.split()).strip()
        text = text.strip("\"'`“”‘’").strip()
        if not text:
            return _EXPLORATION_DRIFT_FALLBACK_GUIDANCE
        if "?" in text or "？" in text:
            return _EXPLORATION_DRIFT_FALLBACK_GUIDANCE
        if _INTERNAL_CODE_RE.search(text) is not None:
            return _EXPLORATION_DRIFT_FALLBACK_GUIDANCE
        folded = text.casefold()
        if any(
            marker in folded
            for marker in ("policy", "token", "budget", "governor")
        ):
            return _EXPLORATION_DRIFT_FALLBACK_GUIDANCE
        words = text.split()
        truncated = False
        if len(words) > 22:
            text = " ".join(words[:22])
            truncated = True
        if len(text) > 140:
            clipped = text[:140]
            if " " in clipped:
                clipped = clipped.rsplit(" ", 1)[0]
            text = clipped.rstrip(" ,;:-")
            truncated = True
        text = text.strip().strip("\"'`“”‘’").strip()
        if not text:
            return _EXPLORATION_DRIFT_FALLBACK_GUIDANCE
        if _INTERNAL_CODE_RE.search(text) is not None:
            return _EXPLORATION_DRIFT_FALLBACK_GUIDANCE
        if truncated and not text.endswith((".", "!", "。", "！")):
            text = text.rstrip(" ,;:-") + "."
        return text

    def _prioritized_user_prompt_text(self) -> str:
        """Return user prompt text with the latest turn prioritized first."""
        texts = [
            str(text).strip()
            for text in self._session._latest_user_prompt_texts()
            if str(text).strip()
        ]
        if not texts:
            return ""
        if len(texts) == 1:
            return texts[0]
        latest = texts[-1]
        earlier = "\n".join(texts[:-1])
        return f"CURRENT TURN REQUEST:\n{latest}\n\nEARLIER CONTEXT:\n{earlier}"

    def _build_exploration_drift_prompt(self) -> str:
        raw_prompt = self._prioritized_user_prompt_text()
        user_excerpt = raw_prompt.strip()[:1000]
        recent = self._exp_drift_recent_steps[-10:]
        step_lines = "\n".join(
            f"{index}. {step}" for index, step in enumerate(recent, start=1)
        )
        header = (
            "You are a strict runtime monitor detecting exploration drift in a "
            "coding agent."
        )
        actions_header = (
            f"RECENT AGENT ACTIONS ({self._exp_drift_readonly_streak} "
            "consecutive read/inspect calls across "
            f"{len(self._exp_drift_readonly_turns)} turns; "
            f"total calls={self._exp_drift_total_tool_calls}):"
        )
        tail = (
            'Decide verdict="YES" ONLY when the agent is clearly over-exploring '
            "peripheral/unrelated files, repeating broad discovery, or delaying "
            "the requested deliverable/answer despite already having enough "
            "context to act.\n"
            'Decide verdict="NO" when the agent is still making necessary '
            "targeted progress on core files required by the user request.\n\n"
            'Return ONLY JSON: {"verdict":"YES"|"NO","reason":"..."}\n'
            'When verdict="YES", "reason" MUST be ONE concise neutral imperative '
            "sentence (<=20 words, NO question marks, NO blame, NO mention of "
            "tokens or policy) guiding the agent to act on the core deliverable "
            "now.\n"
            'When verdict="NO", "reason" is a short justification.'
        )
        fixed_without_user = (
            f"{header}\n\nUSER REQUEST (excerpt):\n\n\n"
            f"{actions_header}\n{step_lines}\n\n{tail}"
        )
        remaining = 3200 - len(fixed_without_user)
        if remaining < 0:
            remaining = 0
        user_excerpt = user_excerpt[:remaining]
        return (
            f"{header}\n\nUSER REQUEST (excerpt):\n{user_excerpt}\n\n"
            f"{actions_header}\n{step_lines}\n\n{tail}"
        )

    def _run_exploration_drift_semantic_check(
        self,
        *,
        event: ReplayEvent,
        call_id: str | None,
    ) -> tuple[bool, str]:
        semantics = getattr(self._session, "_semantics", None)
        client = getattr(semantics, "f6_client", None)
        event_id = getattr(event, "event_id", None)
        base_extra = {
            "readonly_streak": self._exp_drift_readonly_streak,
            "readonly_turns": len(self._exp_drift_readonly_turns),
            "checks_used": self._exp_drift_checks_used,
        }
        if client is None or not callable(getattr(client, "verify_json", None)):
            self._session._record_semantic_evidence(
                stage="post_exploration_drift",
                outcome="unavailable",
                reason="missing_f6_client",
                call_id=call_id,
                event_id=event_id,
                extra=base_extra,
            )
            return (False, "")
        if self._hook_started_at is not None and getattr(client, "is_slow_cli", False):
            self._session._record_semantic_evidence(
                stage="post_exploration_drift",
                outcome="skipped",
                reason="slow_cli_nonblocking",
                call_id=call_id,
                event_id=event_id,
                extra=base_extra,
            )
            return (False, "")
        deadline = getattr(semantics, "deadline", None)
        if callable(deadline) and time.monotonic() >= float(deadline()):
            self._session._record_semantic_evidence(
                stage="post_exploration_drift",
                outcome="timeout",
                reason="semantic_deadline_expired",
                call_id=call_id,
                event_id=event_id,
                extra=base_extra,
            )
            return (False, "")
        prompt = self._build_exploration_drift_prompt()
        self._exp_drift_checks_used += 1
        self._exp_drift_calls_since_check = 0
        try:
            router = getattr(self._session, "_f6_sink_router", None)
            sink = getattr(self._session, "_attempt_sink", None)
            if router is not None and sink is not None:
                sink.begin_request(
                    "exp_drift:"
                    f"{call_id or event_id or self._exp_drift_total_tool_calls}"
                )
                with router.use_sink(sink):
                    response = client.verify_json(prompt)
            else:
                response = client.verify_json(prompt)
        except Exception as exc:  # noqa: BLE001 - provider errors fail open
            self._session._record_semantic_evidence(
                stage="post_exploration_drift",
                outcome="error",
                reason=f"semantic_check_error:{type(exc).__name__}",
                call_id=call_id,
                event_id=event_id,
                extra={
                    **base_extra,
                    "checks_used": self._exp_drift_checks_used,
                    "total_tool_calls": self._exp_drift_total_tool_calls,
                },
            )
            return (False, "")
        if isinstance(response, Mapping):
            verdict = str(response.get("verdict") or "").strip().upper()
            raw_reason = response.get("reason")
        else:
            verdict = ""
            raw_reason = None
        if verdict == "YES":
            guidance = self._sanitize_exploration_drift_guidance(raw_reason)
            self._session._record_semantic_evidence(
                stage="post_exploration_drift",
                outcome="drifting",
                reason=guidance,
                call_id=call_id,
                event_id=event_id,
                hit_subtype="E.1",
                extra={
                    "readonly_streak": self._exp_drift_readonly_streak,
                    "readonly_turns": len(self._exp_drift_readonly_turns),
                    "checks_used": self._exp_drift_checks_used,
                    "total_tool_calls": self._exp_drift_total_tool_calls,
                    "raw_reason": str(raw_reason or "")[:200],
                },
            )
            self._exp_drift_readonly_streak = 0
            self._exp_drift_readonly_turns.clear()
            return (True, guidance)
        self._session._record_semantic_evidence(
            stage="post_exploration_drift",
            outcome="on_track",
            reason=str(raw_reason or "on_track")[:200],
            call_id=call_id,
            event_id=event_id,
            extra={
                "readonly_streak": self._exp_drift_readonly_streak,
                "readonly_turns": len(self._exp_drift_readonly_turns),
                "checks_used": self._exp_drift_checks_used,
                "total_tool_calls": self._exp_drift_total_tool_calls,
            },
        )
        return (False, "")

    def _populate_v22_declared_targets(self) -> None:
        if self._v22_prompt_targets_populated:
            return
        self._v22_prompt_targets_populated = True
        texts_fn = getattr(self._session, "_latest_user_prompt_texts", None)
        if not callable(texts_fn):
            return
        try:
            raw_prompt = "\n".join(texts_fn())
        except Exception:
            return
        targets: set[str] = set()
        for match in _V22_PROMPT_FILE_TOKEN_RE.findall(raw_prompt):
            token = match.strip().strip(".,;:()[]{}'\"`")
            normalized = token.replace("\\", "/").strip().lower()
            while normalized.startswith("./"):
                normalized = normalized[2:]
            if not normalized:
                continue
            targets.add(normalized)
            basename = normalized.rsplit("/", 1)[-1]
            if basename:
                targets.add(basename)
        if targets:
            self._v2_progress.declared_targets = (
                self._v2_progress.declared_targets | frozenset(targets)
            )

    def _record_v2_progress_step(
        self,
        *,
        low_tool: str,
        input_map: Mapping[str, Any],
        norm_path: str | None,
        success: bool,
        model_decision_id: str | None,
        decision_batch_id: str | None,
        output_text: str = "",
        cwd: str | None = None,
        started_after: int | None = None,
    ) -> None:
        staged_v22_mode = bool(
            getattr(self._policy, "staged_v22_mode", False)
        )
        is_ro = self._is_readonly_step_for_exploration_drift(
            low_tool=low_tool, input_map=input_map
        )
        command = (
            self._audit_command_from_input(input_map)
            if low_tool in _SHELL_TOOL_NAMES
            else None
        )
        if low_tool in _WRITE_TOOL_NAMES:
            is_write = (
                str(input_map.get("command") or "").strip().casefold()
                != "view"
            )
        elif low_tool in _SHELL_TOOL_NAMES and command:
            if (
                _is_readonly_inspection_shell(command)
                or _is_v2_quoted_regex_only_redirect(command)
            ):
                is_write = False
            else:
                is_write = bool(
                    command_write_facts(command)
                    or _command_has_prohibition_mutation(command)
                    or _command_has_classified_write(command)
                )
        else:
            is_write = False
        effective_success = success
        if (
            effective_success
            and low_tool in _SHELL_TOOL_NAMES
            and output_text
        ):
            if staged_v22_mode:
                if (
                    not is_ro
                    and (
                        _is_v22_verification_command(command or "")
                        or not _is_readonly_inspection_shell(command or "")
                    )
                    and _V22_VERIFY_OUTPUT_FAIL_RE.search(output_text)
                ):
                    effective_success = False
            elif _V2_VERIFY_OUTPUT_FAIL_RE.search(output_text):
                effective_success = False
        target_path: str | None = norm_path or None
        if target_path is None and low_tool in _SHELL_TOOL_NAMES and command:
            for fact in command_write_facts(command) or ():
                if isinstance(fact, Mapping):
                    candidate = fact.get("path")
                    if isinstance(candidate, str) and candidate.strip():
                        target_path = candidate
                        break
        batch_key = str(
            decision_batch_id
            or model_decision_id
            or f"step:{self._v2_progress.total_tool_calls + 1}"
        )
        status = "ok" if effective_success else "err"
        if low_tool in _SHELL_TOOL_NAMES:
            cmd_snippet = _summarize_v2_shell_command(command)
            summary = f"{low_tool} '{cmd_snippet}' ({status})"
        else:
            target = norm_path or str(
                input_map.get("pattern") or input_map.get("query") or ""
            ).strip()
            target_snippet = " ".join(target.split())[:75]
            summary = f"{low_tool} {target_snippet} ({status})"
        summary = " ".join(summary.split())[:110]
        if staged_v22_mode or self._staged_levers is not None:
            self._populate_v22_declared_targets()
        self._v2_progress.record_step(
            batch_key=batch_key,
            tool_name=low_tool,
            is_write=is_write,
            is_readonly=is_ro,
            target_path=target_path,
            command=command,
            success=effective_success,
            summary=summary,
            output_text=output_text,
            cwd=cwd,
        )
        if self._staged_levers is not None:
            written: tuple[str, ...] = ()
            if success and is_write:
                written = self._staged_written_paths(
                    low_tool, input_map, norm_path, command
                )
            self._staged_levers.set_declared_targets(
                self._v2_progress.declared_targets
            )
            if not getattr(self._staged_levers, "is_subagent", False):
                self._staged_levers.set_request(self._staged_request_text())
            self._staged_levers.set_root(cwd)
            staged_tool = (
                "shell"
                if low_tool in {"exec_command", "shell_command"}
                else low_tool
            )
            staged_args: Mapping[str, Any] = (
                {**input_map, "command": command}
                if command is not None and not input_map.get("command")
                else input_map
            )
            self._staged_levers.record_call(
                batch_key,
                CallFacts(
                    tool=staged_tool,
                    args=staged_args,
                    result=output_text,
                    success=success,
                    # Only real inspection counts: goal or job tools are
                    # neither reading nor editing.
                    read_only=not is_write
                    and (
                        low_tool in _STAGED_READ_TOOLS
                        or (
                            command is not None
                            and _is_readonly_inspection_shell(command)
                        )
                    ),
                    target=target_path,
                    written=written,
                    started_after=started_after,
                ),
            )

    def _staged_request_text(self) -> str:
        texts = self._session._latest_user_prompt_texts()
        if self._policy.focused_feedback and texts:
            # V27: the current request is the latest user message only.
            texts = texts[-1:]
        return re.sub(
            r"<system-reminder>.*?(?:</system-reminder>|\Z)",
            "",
            "\n".join(texts),
            flags=re.DOTALL,
        ).strip()

    @staticmethod
    def _normalize_request_kind_key(request: str) -> str:
        return re.sub(
            r"<system-reminder>.*?(?:</system-reminder>|\Z)",
            "",
            request,
            flags=re.DOTALL,
        ).strip()

    def _is_v30_dual_intent(self) -> bool:
        return bool(
            getattr(self._policy, "v30_specific_block_wording", False)
            or getattr(self._policy, "stage25_variant", None) == "W1-MATURE-V30"
        )

    @property
    def intent_snapshot(self) -> IntentSnapshot:
        """Authoritative dual-intent snapshot for the current scope."""
        self._apply_published_intent_snapshot()
        return self._intent_snapshot

    def sync_intent_snapshot(self) -> IntentSnapshot:
        """Apply any committed async intent snapshot and return the current one."""
        self._apply_published_intent_snapshot()
        return self._intent_snapshot

    def _v30_ban_client_enabled(self) -> bool:
        semantics = getattr(self._session, "_semantics", None)
        return (
            self._is_v30_dual_intent()
            and getattr(semantics, "f6_client", None) is not None
        )

    def _scan_standing_bans_raw(self) -> list[tuple[str, Ban]]:
        snapshot = self._intent_snapshot
        return self._merged_standing_bans(
            snapshot.structured_bans, snapshot.structured_bans_event_id,
        )

    def _merged_standing_bans(
        self,
        bans: Sequence[_StructuredBan],
        event_id: str,
        *,
        pending_lift: tuple[int, tuple[str, ...], tuple[str, ...]] | None = None,
    ) -> list[tuple[str, Ban]]:
        # Keep the structured copy of an exact echo in the same workspace.
        # Case-sensitive paths and records rooted elsewhere can enforce different scopes.
        echoes = {
            (ban.constraint_id, ban.paths, ban.only) for ban in bans
            if ban.origin_cwd in (None, self._intent_workspace_cwd)
        }
        standing: list[tuple[str, Ban]] = [
            (event_id or "llm-intent", ban) for ban in dict.fromkeys(bans)
        ]
        standing.extend(
            (source, ban) for source, ban in self._replay_legacy_bans(pending_lift=pending_lift)
            if (ban.constraint_id, ban.paths, ban.only) not in echoes
        )
        return self._include_parent_bans(standing)

    def _replay_legacy_bans(
        self,
        *,
        pending_lift: tuple[int, tuple[str, ...], tuple[str, ...]] | None = None,
        before_epoch: int | None = None,
    ) -> list[tuple[str, Ban]]:
        """Replay trusted turns, applying each lift before that turn's new bans."""
        standing: list[tuple[str, Ban]] = []
        prompt_epoch = 0
        for ev in self._session._builder.observed_events:
            if not self._is_trusted_user_prompt(ev):
                continue
            prompt_epoch += 1
            if before_epoch is not None and prompt_epoch >= before_epoch:
                break
            text = self._normalize_request_kind_key(str(
                ev.visible_text if ev.visible_text is not None else (ev.content or "")
            ))
            sem_lift = self._semantic_ban_lifts.get(prompt_epoch)
            if pending_lift is not None and pending_lift[0] == prompt_epoch:
                ids, scopes = sem_lift or ((), ())
                sem_lift = (*ids, *pending_lift[1]), (*scopes, *pending_lift[2])
            if sem_lift is not None:
                ids, scopes = guarded_semantic_lifts(
                    text, (ban for _, ban in standing), *sem_lift
                )
                standing = list(
                    filter_lifted_bans(
                        standing,
                        ids,
                        scopes,
                        authorized_exec_runs=exec_release_kinds(text),
                    )
                )
            standing = [
                (ev_id, left) for ev_id, ban in standing
                if (left := remaining_ban(ban, text)) is not None
            ]
            if any(
                not (m.group(1) or m.group(2))
                and _lift_is_general_scope(text, m.end())
                and not _skip_release(text, m)
                for m in _EXEC_LIFT_RE.finditer(text)
            ):
                standing = [entry for entry in standing if entry[1].kind != "exec"]
            standing.extend((ev.event_id, ban) for ban in read_bans(text))
        return standing

    @staticmethod
    def _same_standing_ban(left: Ban, right: Ban) -> bool:
        # Structured enforcement distinguishes case and workspace even when stable IDs coincide.
        if isinstance(left, _StructuredBan) or isinstance(right, _StructuredBan):
            return left == right
        return left.constraint_id == right.constraint_id

    def _include_parent_bans(
        self, standing: list[tuple[str, Ban]]
    ) -> list[tuple[str, Ban]]:
        inherited = [
            (f"parent:{ban.constraint_id}", ban) for ban in self._inherited_parent_bans
        ]

        def inherited_copy(ban: Ban, parent: Ban) -> bool:
            # A model can echo the inherited record from its prior context.
            if isinstance(ban, _StructuredBan) and isinstance(parent, _StructuredBan):
                return replace(ban, origin_cwd=parent.origin_cwd) == parent
            return self._same_standing_ban(ban, parent)

        return inherited + [
            (event_id, ban) for event_id, ban in standing
            if not any(inherited_copy(ban, parent) for _, parent in inherited)
        ]

    def _latest_trusted_user_event(self) -> ReplayEvent | None:
        return next((
            ev for ev in reversed(self._session._builder.observed_events)
            if self._is_trusted_user_prompt(ev)
        ), None)

    def _latest_observed_user_prompt(self) -> str | None:
        ev = self._latest_trusted_user_event()
        if ev is None:
            return None
        return self._normalize_request_kind_key(str(
            ev.visible_text if ev.visible_text is not None else (ev.content or "")
        ))

    @staticmethod
    def _prior_context_digest(
        prior_goal: str,
        prior_items: tuple[str, ...],
        prior_constraints: tuple[str, ...],
    ) -> str:
        encoded = json.dumps(
            {
                "goal": prior_goal,
                "items": list(prior_items),
                "constraints": list(prior_constraints),
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]

    def _capture_prior_context_tuple(
        self,
    ) -> tuple[str, tuple[str, ...], tuple[str, ...], str]:
        snap = self._intent_snapshot
        levers = self._staged_levers
        prior_goal = snap.active_goal or (
            getattr(levers, "active_goal", "") if levers is not None else ""
        )
        if prior_goal == "the requested change" and not snap.active_goal:
            prior_goal = ""
        prior_items = tuple(
            snap.items
            or (
                tuple(getattr(levers, "_checklist_items", ()) or ())
                if levers is not None
                else ()
            )
        )
        prior_constraints_list: list[str] = []
        seen_c: set[str] = set()
        standing = self._scan_standing_bans_raw()
        structured = self._v30_ban_client_enabled() or snap.structured_bans_authoritative
        for _ev_id, ban in standing:
            if structured or isinstance(ban, _StructuredBan):
                entry = json.dumps(
                    {
                        "constraint_id": ban.constraint_id,
                        "kind": ban.kind,
                        "quote": ban.quote,
                        "paths": ban.paths,
                        "only": ban.only,
                        "runs": sorted(ban.runs),
                    },
                    ensure_ascii=False,
                )
            else:
                entry = (
                    f"[{ban.constraint_id}] {ban.quote}" if ban.constraint_id else ban.quote
                )
            key_c = entry if structured or isinstance(ban, _StructuredBan) else entry.casefold()
            if entry and key_c not in seen_c:
                seen_c.add(key_c)
                prior_constraints_list.append(entry)
        standing_quotes = {
            summary.casefold()
            for _, ban in standing
            for summary in constraint_summaries((ban.quote,))
        }
        for raw_c in snap.constraints:
            clean_c = str(raw_c or "").strip()
            if clean_c.casefold() in standing_quotes:
                continue
            if clean_c and clean_c.casefold() not in seen_c:
                seen_c.add(clean_c.casefold())
                prior_constraints_list.append(clean_c)
        prior_constraints = tuple(prior_constraints_list)
        digest = self._prior_context_digest(
            prior_goal, prior_items, prior_constraints
        )
        return prior_goal, prior_items, prior_constraints, digest

    def _get_or_init_turn_prior_context(
        self, epoch: int
    ) -> tuple[str, tuple[str, ...], tuple[str, ...], str]:
        with self._request_kind_cache_lock:
            existing = self._turn_prior_context.get(epoch)
            if existing is not None:
                return existing
        ctx = self._capture_prior_context_tuple()
        with self._request_kind_cache_lock:
            existing = self._turn_prior_context.get(epoch)
            if existing is not None:
                return existing
            if len(self._turn_prior_context) >= 32:
                oldest = next(iter(self._turn_prior_context))
                self._turn_prior_context.pop(oldest, None)
            self._turn_prior_context[epoch] = ctx
            return ctx

    def _build_snapshot_from_answer(
        self,
        *,
        epoch: int,
        latest_message: str,
        prior_goal: str,
        prior_items: tuple[str, ...],
        prior_constraints: tuple[str, ...],
        answer: Mapping[str, Any],
    ) -> IntentSnapshot:
        kind = str(answer.get("kind") or "")
        first = str(answer.get("first") or "")
        raw_items = answer.get("items")
        items = (
            tuple(str(i) for i in raw_items if str(i or "").strip())
            if isinstance(raw_items, (list, tuple))
            else ()
        )
        raw_constraints = answer.get("constraints")
        constraints = (
            tuple(str(c) for c in raw_constraints if str(c or "").strip())
            if isinstance(raw_constraints, (list, tuple))
            else ()
        )
        raw_lifted_ids = answer.get("lifted_constraint_ids")
        lifted_ids = (
            tuple(str(i).strip() for i in raw_lifted_ids if str(i or "").strip())
            if isinstance(raw_lifted_ids, (list, tuple))
            else ()
        )
        raw_lifted_scopes = answer.get("lifted_scopes")
        lifted_scopes = (
            tuple(
                str(s).strip().casefold()
                for s in raw_lifted_scopes
                if str(s or "").strip()
            )
            if isinstance(raw_lifted_scopes, (list, tuple))
            else ()
        )
        turn_relation = str(answer.get("turn_relation") or "new").strip().casefold()
        if turn_relation in {"continue", "modify", "lift_constraint"}:
            active_goal = prior_goal or goal_phrase(latest_message)
            if not items and prior_items:
                items = prior_items
        else:
            active_goal = goal_phrase(latest_message) or prior_goal
        prior = self._intent_snapshot
        trusted = (
            epoch > 0
            and self._is_v30_dual_intent()
            and self._latest_observed_user_prompt() == latest_message
        )
        raw_bans = answer.get("bans")
        replaces_bans = (
            trusted and answer.get("bans_status") == "valid" and isinstance(raw_bans, list)
        )
        structured_bans = prior.structured_bans
        bans_event_id = prior.structured_bans_event_id
        if replaces_bans:
            structured_bans = _structured_bans_from_parsed(
                raw_bans, origin_cwd=self._intent_workspace_cwd, previous_bans=structured_bans,
            )
            user_event = self._latest_trusted_user_event()
            bans_event_id = user_event.event_id if user_event is not None else ""
        if replaces_bans and turn_relation == "lift_constraint" and (lifted_ids or lifted_scopes):
            lifted_ids, lifted_scopes = guarded_semantic_lifts(
                latest_message,
                (ban for _, ban in self._replay_legacy_bans(before_epoch=epoch)),
                lifted_ids,
                lifted_scopes,
            )
        else:
            lifted_ids, lifted_scopes = (), ()
        standing = self._merged_standing_bans(
            structured_bans, bans_event_id, pending_lift=(epoch, lifted_ids, lifted_scopes),
        )
        # Deterministic entries in the prior context carry IDs. Replay the
        # current bans instead of restoring the quotes of released bans.
        prior_semantic = []
        prior_deterministic = set()
        for summary in prior_constraints:
            if summary.startswith('{"constraint_id":'):
                try:
                    quote = json.loads(summary)["quote"]
                except (ValueError, KeyError):
                    prior_semantic.append(summary)
                    continue
            elif re.match(r"^\[(?:no_write|no_exec|forbidden_path):", summary):
                quote = summary.split("] ", 1)[-1]
            else:
                prior_semantic.append(summary)
                continue
            prior_deterministic.update(
                item.casefold() for item in constraint_summaries((quote,))
            )
        if raw_constraints is None:
            constraints = tuple(prior_semantic)
        constraints = constraint_summaries((
            *(ban.quote for _, ban in standing),
            *self._parent_constraints,
            *(c for c in constraints if c.casefold() not in prior_deterministic),
        ))
        self._intent_revision += 1
        return IntentSnapshot(
            request_epoch=epoch,
            revision=self._intent_revision,
            active_goal=active_goal,
            latest_user_message=latest_message,
            kind=kind,
            first=first,
            items=items,
            constraints=constraints,
            lifted_constraint_ids=lifted_ids,
            lifted_scopes=lifted_scopes,
            turn_relation=turn_relation,
            structured_bans=structured_bans,
            structured_bans_authoritative=replaces_bans or prior.structured_bans_authoritative,
            structured_bans_event_id=bans_event_id,
            published_epoch=epoch if trusted else prior.published_epoch,
        )

    def _apply_intent_snapshot_to_levers(
        self, snapshot: IntentSnapshot
    ) -> None:
        levers = self._staged_levers
        if levers is None:
            return
        if levers.is_subagent:
            levers.set_constraints(snapshot.constraints)
            return
        standing = self._scan_standing_bans_raw()
        writes_banned = any(
            ban.kind == "write" and not ban.paths and not ban.only
            for _ev_id, ban in standing
        )
        runs_banned = any(ban.kind == "exec" for _ev_id, ban in standing)
        payload: dict[str, Any] = {
            "request_epoch": snapshot.request_epoch,
            "revision": snapshot.revision,
            "active_goal": snapshot.active_goal,
            "latest_user_message": snapshot.latest_user_message,
            "kind": snapshot.kind or None,
            "first": snapshot.first if self._policy.focused_feedback else "",
            "items": (
                snapshot.items
                if bool(getattr(self._policy, "checklist_guided", False))
                else None
            ),
            "constraints": snapshot.constraints,
            "lifted_scopes": snapshot.lifted_scopes,
            "turn_relation": snapshot.turn_relation,
            "writes_banned": writes_banned,
            "runs_banned": runs_banned,
        }
        levers.apply_intent_snapshot(payload)

    def _apply_published_intent_snapshot(self) -> None:
        """Atomically apply an immutable async snapshot on scope entry if still valid."""
        with self._request_kind_cache_lock:
            published = self._published_intent_snapshot
            self._published_intent_snapshot = None
            if published is None:
                return
            pub_gen, pub_epoch, snapshot, is_trusted_user = published
            current_gen = self._scope[4]
            current_epoch = self._current_user_prompt_epoch()
            if (pub_gen, pub_epoch) != (current_gen, current_epoch):
                return
            if snapshot.request_epoch < self._intent_snapshot.request_epoch:
                return
            if (
                snapshot.request_epoch == self._intent_snapshot.request_epoch
                and snapshot.revision < self._intent_snapshot.revision
            ):
                return
            self._intent_snapshot = self._bind_structured_ban_paths(snapshot)
            if (
                is_trusted_user
                and pub_epoch > 0
                and self._is_v30_dual_intent()
                and (snapshot.lifted_constraint_ids or snapshot.lifted_scopes)
            ):
                prev_ids, prev_scopes = self._semantic_ban_lifts.get(
                    pub_epoch, ((), ())
                )
                merged_ids = tuple(
                    dict.fromkeys((*prev_ids, *snapshot.lifted_constraint_ids))
                )
                merged_scopes = tuple(
                    dict.fromkeys((*prev_scopes, *snapshot.lifted_scopes))
                )
                self._semantic_ban_lifts[pub_epoch] = (merged_ids, merged_scopes)
            self._apply_intent_snapshot_to_levers(self._intent_snapshot)

    def _bind_structured_ban_paths(self, snapshot: IntentSnapshot) -> IntentSnapshot:
        cwd = self._intent_workspace_cwd
        if not cwd:
            return snapshot
        bans = tuple(
            replace(ban, origin_cwd=cwd)
            if ban.origin_cwd is None and (ban.paths or ban.only) else ban
            for ban in snapshot.structured_bans
        )
        if bans == snapshot.structured_bans:
            return snapshot
        return replace(snapshot, structured_bans=bans)

    @staticmethod
    def _configured_first_write_ban_wait(policy: OnlinePolicyConfig) -> float | None:
        for value in (
            os.environ.get("TOKENGUARD_FIRST_WRITE_BAN_WAIT_MS"),
            getattr(policy, "first_write_ban_wait_ms", None),
        ):
            if value is None:
                continue
            try:
                wait_ms = float(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if 0 <= wait_ms < float("inf"):
                return wait_ms / 1000
        return None

    @staticmethod
    def _ban_wait_timeout(semantics: Any) -> float:
        """Return bounded first-write ban wait seconds derived from runtime semantics."""
        try:
            raw = semantics.step_timeout_s
        except AttributeError:
            raw = getattr(semantics, "timeout_s", None)
        if raw is None:
            return 4.5
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return 4.5
        if val <= 1e-6:
            return 0.0
        return min(4.5, val)

    def _has_surviving_prior_standing_bans(
        self, captured_epoch: int, norm_latest: str
    ) -> bool:
        """True when a prior turn's standing ban survives current-turn deterministic lifts."""
        if self._inherited_parent_bans:
            return True
        snapshot = self._intent_snapshot
        # LLM-published structured_bans are not deterministically cleared by
        # _merged_standing_bans; keep dispatching the slow CLI judge on follow-up
        # turns (published_epoch < captured_epoch) so lifts can clear them.
        if (
            snapshot.structured_bans
            and snapshot.published_epoch < captured_epoch
        ):
            return True
        prior_legacy = self._replay_legacy_bans(before_epoch=captured_epoch)
        if not prior_legacy:
            return False
        surviving = [
            (ev_id, left)
            for ev_id, ban in prior_legacy
            if (left := remaining_ban(ban, norm_latest)) is not None
        ]
        if any(
            not (m.group(1) or m.group(2))
            and _lift_is_general_scope(norm_latest, m.end())
            and not _skip_release(norm_latest, m)
            for m in _EXEC_LIFT_RE.finditer(norm_latest)
        ):
            surviving = [entry for entry in surviving if entry[1].kind != "exec"]
        return bool(surviving)

    @staticmethod
    def _should_dispatch_slow_cli_prefetch(
        norm_latest: str,
        prior_constraints: Sequence[str] = (),
        *,
        has_standing_bans: bool | None = None,
    ) -> bool:
        """Gate heavy host_cli prefetch calls to cost-positive turns.

        Skips dispatching a heavy CLI subprocess when deterministic ``read_bans``
        already extracted every prohibition cue in *norm_latest* (including a
        global ``no_write`` ban covering a read-only turn) and no prior standing
        ban survives current-turn deterministic lifts.
        """
        if has_standing_bans is not None:
            if has_standing_bans:
                return True
        elif any(
            _STANDING_BAN_SUMMARY_RE.match(str(item or "").strip())
            for item in prior_constraints
        ):
            return True
        explicit_bans = read_bans(norm_latest)
        residual = norm_latest
        if explicit_bans:
            for quote in sorted(
                {ban.quote for ban in explicit_bans if ban.quote},
                key=len,
                reverse=True,
            ):
                residual = re.sub(
                    re.escape(quote), " ", residual, flags=re.IGNORECASE
                )
        if _SLOW_CLI_PROHIBITION_RE.search(residual):
            return True
        has_global_no_write = any(
            ban.kind == "write" and not ban.paths and not ban.only
            for ban in explicit_bans
        )
        if has_global_no_write:
            return False
        return bool(
            _SLOW_CLI_READONLY_CUE_RE.search(residual)
            and not _SLOW_CLI_EDIT_ACTION_RE.search(residual)
        )

    @staticmethod
    def _parent_ban_publication_timeout(semantics: Any) -> float:
        """Retain the separate deadline used by Claude parent-bans handoff."""
        return OnlineGovernor._ban_wait_timeout(semantics)

    def _await_v30_bans(
        self,
        tool_name: str,
        tool_input: Mapping[str, object] | None,
        cwd: str | None,
        path_platform: Platform | None,
    ) -> None:
        if not self._v30_ban_client_enabled():
            return
        if cwd and self._intent_workspace_cwd is None:
            with self._request_kind_cache_lock:
                if self._intent_workspace_cwd is None:
                    self._intent_workspace_cwd = cwd
                    self._intent_snapshot = self._bind_structured_ban_paths(self._intent_snapshot)
        self._apply_published_intent_snapshot()
        semantics = self._session._semantics
        client = getattr(semantics, "f6_client", None)
        sem_wait_s = self._ban_wait_timeout(semantics)
        snapshot = self._intent_snapshot
        epoch = self._current_user_prompt_epoch()
        if (
            not epoch
            or snapshot.request_epoch != epoch
            or snapshot.published_epoch == epoch
            or sem_wait_s <= 0.0
            or self._first_write_ban_wait_s == 0.0
            or getattr(client, "is_slow_cli", False)
        ):
            return
        tool = tool_name.strip().casefold()
        if tool in _READ_TOOL_NAMES:
            return
        args = tool_input or {}
        if is_proven_readonly_shell(tool, args):
            return
        if (
            tool in _WRITE_TOOL_NAMES
            and str(args.get("command") or "").strip().casefold() == "view"
        ):
            return
        if tool not in _WRITE_TOOL_NAMES and tool not in _SHELL_TOOL_NAMES:
            identity = generic_tool_identity(
                tool_name, tool_input, cwd=cwd, path_platform=path_platform
            )
            if identity is None or identity.operation not in {"file_edit", "shell"}:
                return

        latest = snapshot.latest_user_message
        if not latest:
            return
        # An explicit prohibition stated in the *current* turn can be enforced
        # immediately without waiting for the judge; bans from earlier turns
        # still wait within budget in case the current turn lifts them.
        latest_user_event = self._latest_trusted_user_event()
        latest_user_event_id = latest_user_event.event_id if latest_user_event is not None else None
        proof, _ = self._match_explicit_user_constraint(
            tool_name=tool_name, tool_input=tool_input, cwd=cwd, path_platform=path_platform,
        )
        if proof is not None and latest_user_event_id and proof.source_event_id == latest_user_event_id:
            return
        prior_digest = self._get_or_init_turn_prior_context(epoch)[3]
        key = (self._scope[4], epoch, prior_digest, latest)
        with self._request_kind_cache_lock:
            launched = key in self._request_kind_status
            publication = self._request_kind_inflight.get(key)
            wait_deadline = self._ban_publication_deadlines.get(key)
        if not launched:
            self.prefetch_request_kind_async(latest)
            with self._request_kind_cache_lock:
                publication = self._request_kind_inflight.get(key)
                wait_deadline = self._ban_publication_deadlines.get(key)
        if publication is not None and wait_deadline is not None:
            deadline = getattr(semantics, "deadline", None)
            if callable(deadline):
                wait_deadline = min(wait_deadline, float(deadline()))
            now = time.monotonic()
            if self._first_write_ban_wait_s is not None:
                if self._ban_waited_epoch == epoch:
                    self._apply_published_intent_snapshot()
                    return
                budget = min(self._first_write_ban_wait_s, sem_wait_s)
                if self._hook_started_at is not None:
                    budget -= time.perf_counter() - self._hook_started_at
                remaining = min(wait_deadline - now, budget)
                if remaining > 0:
                    self._ban_waited_epoch = epoch
                    publication.wait(timeout=remaining)
            else:
                remaining = wait_deadline - now
                if self._hook_started_at is not None:
                    hook_elapsed = time.perf_counter() - self._hook_started_at
                    remaining = min(remaining, sem_wait_s - hook_elapsed)
                if remaining > 0:
                    publication.wait(timeout=remaining)
        self._apply_published_intent_snapshot()

    def _set_request_kind_status(
        self, key: tuple[int, int, str, str], status: str
    ) -> None:
        """Record status and evict finished turns under the request-kind lock."""
        self._request_kind_status[key] = status
        if len(self._request_kind_status) <= 32:
            return
        terminal = {"answered", "done", "error", "expired", "failed", "timeout"}
        for oldest, previous in tuple(self._request_kind_status.items()):
            if previous in terminal:
                del self._request_kind_status[oldest]
                if len(self._request_kind_status) <= 32:
                    break

    def prefetch_request_kind_async(
        self,
        request: str,
        *,
        event_id: str | None = None,
        latest_message: str | None = None,
    ) -> threading.Thread | None:
        """Warm the request-kind semantic answer without delaying a hook."""

        self._apply_published_intent_snapshot()
        levers = self._staged_levers
        current_epoch = self._current_user_prompt_epoch()
        raw_latest = latest_message if latest_message is not None else request
        if (
            latest_message is None
            and self._is_v30_dual_intent()
            and self._intent_snapshot.request_epoch == current_epoch
            and self._intent_snapshot.latest_user_message
            and levers is not None
            and getattr(levers, "_request", None) == request
            and request != self._intent_snapshot.latest_user_message
        ):
            raw_latest = self._intent_snapshot.latest_user_message
        norm_latest = self._normalize_request_kind_key(raw_latest)
        semantics = getattr(self._session, "_semantics", None)
        dual_v30 = self._is_v30_dual_intent()
        if (
            not norm_latest
            or getattr(semantics, "f6_client", None) is None
            or (
                not dual_v30
                and (levers is None or "request_kind" not in levers._levers)
            )
        ):
            return None

        captured_generation = self._scope[4]
        captured_epoch = current_epoch
        captured_is_trusted_user = (
            captured_epoch > 0 and self._latest_observed_user_prompt() == norm_latest
        )
        if dual_v30 and (
            not captured_is_trusted_user or not self._v30_ban_client_enabled()
        ):
            return None
        prior_goal, prior_items, prior_constraints, prior_digest = (
            self._get_or_init_turn_prior_context(captured_epoch)
        )
        client = getattr(semantics, "f6_client", None)
        if getattr(client, "is_slow_cli", False) and (
            getattr(self, "_suppress_slow_cli_prefetch", False)
            or not self._should_dispatch_slow_cli_prefetch(
                norm_latest,
                prior_constraints,
                has_standing_bans=self._has_surviving_prior_standing_bans(
                    captured_epoch, norm_latest
                ),
            )
        ):
            return None
        if captured_epoch > 0 and callable(getattr(client, "set_request_epoch", None)):
            client.set_request_epoch(captured_epoch)
        cache_key = (
            captured_generation,
            captured_epoch,
            prior_digest,
            norm_latest,
        )
        with self._request_kind_cache_lock:
            # The session adapter may explicitly request the worker already
            # launched by the lifecycle hook. Hand it back once for joining.
            if self._turn_prefetch is not None and self._turn_prefetch[0] == cache_key:
                _, worker = self._turn_prefetch
                self._turn_prefetch = None
                return worker if latest_message is None else None
            if (
                cache_key in self._request_kind_cache
                or cache_key in self._request_kind_inflight
                or (dual_v30 and self._request_kind_status.get(cache_key) == "failed")
            ):
                return None
            wait_deadline = None
            if dual_v30:
                wait_deadline = time.monotonic() + self._ban_wait_timeout(semantics)
                deadline = getattr(semantics, "deadline", None)
                if callable(deadline):
                    wait_deadline = min(wait_deadline, float(deadline()))
                self._ban_publication_deadlines[cache_key] = wait_deadline
            done_event = threading.Event()
            self._request_kind_inflight[cache_key] = done_event
            self._set_request_kind_status(cache_key, "pending")

        checklist_guided = bool(
            getattr(self._policy, "checklist_guided", False)
        )
        prompt = request_kind_prompt(
            norm_latest,
            focused=self._policy.focused_feedback,
            checklist_guided=checklist_guided,
            dual_checklist_v30=dual_v30,
            prior_goal=prior_goal,
            prior_items=prior_items,
            prior_constraints=prior_constraints,
        )

        def _prefetch() -> None:
            try:
                answer, outcome, reason = self._staged_verify_json(
                    prompt,
                    parse_request_kind,
                    scope_key=(
                        "v2_request_kind:prefetch:"
                        f"{event_id or 'prompt'}"
                    ),
                    allow_slow_cli=True,
                )
                with self._request_kind_cache_lock:
                    live_gen = self._scope[4]
                    live_epoch = self._current_user_prompt_epoch()
                    if (live_gen, live_epoch) != (
                        captured_generation,
                        captured_epoch,
                    ):
                        # Stale async result from an older turn/generation:
                        # never overwrite newer turn state.
                        self._set_request_kind_status(cache_key, "expired")
                    elif answer is not None:
                        if len(self._request_kind_cache) >= 32:
                            oldest = next(iter(self._request_kind_cache))
                            self._request_kind_cache.pop(oldest, None)
                            self._request_kind_status.pop(oldest, None)
                        self._request_kind_cache[cache_key] = (
                            answer,
                            outcome,
                            reason,
                        )
                        self._set_request_kind_status(cache_key, "answered")
                        snapshot = self._build_snapshot_from_answer(
                            epoch=captured_epoch,
                            latest_message=norm_latest,
                            prior_goal=prior_goal,
                            prior_items=prior_items,
                            prior_constraints=prior_constraints,
                            answer=answer,
                        )
                        self._published_intent_snapshot = (
                            captured_generation,
                            captured_epoch,
                            snapshot,
                            captured_is_trusted_user,
                        )
                    else:
                        self._set_request_kind_status(cache_key, "failed")
            except Exception:  # noqa: BLE001 - prefetch must fail open
                with self._request_kind_cache_lock:
                    if self._request_kind_status.get(cache_key) == "pending":
                        self._set_request_kind_status(cache_key, "failed")
            finally:
                with self._request_kind_cache_lock:
                    self._request_kind_inflight.pop(cache_key, None)
                    self._ban_publication_deadlines.pop(cache_key, None)
                done_event.set()

        thread = threading.Thread(
            target=_prefetch,
            name="tokenguard-reqkind-prefetch",
            daemon=True,
        )
        try:
            thread.start()
        except RuntimeError:
            with self._request_kind_cache_lock:
                self._request_kind_inflight.pop(cache_key, None)
                self._ban_publication_deadlines.pop(cache_key, None)
                self._set_request_kind_status(cache_key, "failed")
            done_event.set()
            return None
        if dual_v30:
            with self._request_kind_cache_lock:
                if captured_epoch == self._intent_snapshot.request_epoch:
                    self._turn_prefetch = (cache_key, thread)
        return thread

    def _staged_verify_json(
        self, prompt: str, parse: Any, *, scope_key: str, allow_slow_cli: bool = False
    ) -> tuple[dict[str, Any] | None, str, str]:
        """One small semantic question: ``(answer or None, outcome, reason)``."""

        semantics = getattr(self._session, "_semantics", None)
        client = getattr(semantics, "f6_client", None)
        deadline = getattr(semantics, "deadline", None)
        if client is None:
            return None, "unavailable", "missing_f6_client"
        if (
            not allow_slow_cli
            and self._hook_started_at is not None
            and getattr(client, "is_slow_cli", False)
        ):
            return None, "skipped", "slow_cli_nonblocking"
        if callable(deadline) and time.monotonic() >= float(deadline()):
            return None, "timeout", "semantic_deadline_expired"
        epoch = self._current_user_prompt_epoch()
        if epoch > 0 and callable(getattr(client, "set_request_epoch", None)):
            client.set_request_epoch(epoch)
        router = getattr(self._session, "_f6_sink_router", None)
        sink = getattr(self._session, "_attempt_sink", None)
        scope: Any = nullcontext()
        if router is not None and sink is not None:
            sink.begin_request(scope_key)
            scope = router.use_sink(sink)
        try:
            with scope:
                # These questions need no reasoning pass; with one the agent
                # waits about 9 s for the answer instead of 3 s.
                answer = client.verify_json(prompt, parse=parse, reasoning=False)
        except Exception as exc:  # noqa: BLE001 - provider errors fail open
            exc_name = type(exc).__name__
            if isinstance(exc, TimeoutError) or "timeout" in exc_name.casefold():
                return None, "timeout", f"semantic_check_timeout:{exc_name}"
            return None, "error", f"semantic_check_error:{exc_name}"
        return answer, "answered", ""

    def _staged_request_kind(
        self, request: str, *, event: ReplayEvent, call_id: str | None
    ) -> str:
        """Does the user want a file change?  ``unclear`` on any failure."""

        self._apply_published_intent_snapshot()
        event_id = getattr(event, "event_id", None)
        generation = self._scope[4]
        epoch = self._current_user_prompt_epoch()
        raw_latest = request
        if (
            self._is_v30_dual_intent()
            and self._intent_snapshot.request_epoch == epoch
            and self._intent_snapshot.latest_user_message
            and self._staged_levers is not None
            and getattr(self._staged_levers, "_request", None) == request
            and request != self._intent_snapshot.latest_user_message
        ):
            raw_latest = self._intent_snapshot.latest_user_message
        norm_latest = self._normalize_request_kind_key(raw_latest)
        dual_v30 = self._is_v30_dual_intent()
        checklist_guided = bool(
            getattr(self._policy, "checklist_guided", False)
        )
        prior_goal, prior_items, prior_constraints, prior_digest = (
            self._get_or_init_turn_prior_context(epoch)
        )
        cache_key = (generation, epoch, prior_digest, norm_latest)
        with self._request_kind_cache_lock:
            cached = self._request_kind_cache.get(cache_key)
            status = self._request_kind_status.get(cache_key)
            inflight = self._request_kind_inflight.get(cache_key)
            wait_deadline = self._ban_publication_deadlines.get(cache_key)
        if dual_v30 and cached is None and inflight is None and status is None:
            self.prefetch_request_kind_async(raw_latest, event_id=event_id)
            with self._request_kind_cache_lock:
                cached = self._request_kind_cache.get(cache_key)
                status = self._request_kind_status.get(cache_key)
                inflight = self._request_kind_inflight.get(cache_key)
                wait_deadline = self._ban_publication_deadlines.get(cache_key)
        sem_wait_s = self._ban_wait_timeout(getattr(self._session, "_semantics", None))
        if cached is None and inflight is not None and (
            not dual_v30
            or (
                self._hook_started_at is None
                and sem_wait_s > 0.0
                and self._first_write_ban_wait_s != 0.0
            )
        ):
            # Tiny bounded handoff for a worker thread that already returned
            # from the LLM and is merely acquiring the cache lock (never 3s,
            # and never fires a duplicate sync LLM call if still pending).
            timeout = 0.05
            if wait_deadline is not None:
                timeout = min(timeout, wait_deadline - time.monotonic())
            if timeout > 0:
                inflight.wait(timeout=timeout)
            with self._request_kind_cache_lock:
                cached = self._request_kind_cache.get(cache_key)
                status = self._request_kind_status.get(cache_key)
                inflight = self._request_kind_inflight.get(cache_key)
        if cached is not None:
            answer, outcome, reason = cached
        elif inflight is not None or status == "pending":
            # P1-4: never block 3s or fire a duplicate sync LLM call while an
            # identical prefetch is already inflight; fail open cleanly.
            answer, outcome, reason = (
                None,
                "pending",
                "request_kind_prefetch_inflight",
            )
        elif status == "failed":
            # Prefetch already attempted and failed for this exact turn key.
            answer, outcome, reason = (
                None,
                "failed",
                "request_kind_prefetch_failed",
            )
        elif dual_v30:
            answer, outcome, reason = None, "unavailable", "request_kind_prefetch_unavailable"
        else:
            answer, outcome, reason = self._staged_verify_json(
                request_kind_prompt(
                    norm_latest,
                    focused=self._policy.focused_feedback,
                    checklist_guided=checklist_guided,
                    dual_checklist_v30=dual_v30,
                    prior_goal=prior_goal,
                    prior_items=prior_items,
                    prior_constraints=prior_constraints,
                ),
                parse_request_kind,
                scope_key=f"v2_request_kind:{call_id or event_id}",
            )
            with self._request_kind_cache_lock:
                if answer is not None:
                    if len(self._request_kind_cache) >= 32:
                        oldest = next(iter(self._request_kind_cache))
                        self._request_kind_cache.pop(oldest, None)
                        self._request_kind_status.pop(oldest, None)
                    self._request_kind_cache[cache_key] = (
                        answer,
                        outcome,
                        reason,
                    )
                    self._set_request_kind_status(cache_key, "answered")
                    if dual_v30 and (generation, epoch) == (
                        self._scope[4], self._current_user_prompt_epoch()
                    ):
                        snapshot = self._build_snapshot_from_answer(
                            epoch=epoch,
                            latest_message=norm_latest,
                            prior_goal=prior_goal,
                            prior_items=prior_items,
                            prior_constraints=prior_constraints,
                            answer=answer,
                        )
                        self._published_intent_snapshot = (
                            generation,
                            epoch,
                            snapshot,
                            (self._latest_observed_user_prompt() is not None),
                        )
                else:
                    self._set_request_kind_status(cache_key, "failed")
        # The prefetch can publish between the initial lookup and the handoff.
        self._apply_published_intent_snapshot()
        kind = answer["kind"] if answer else "unclear"
        first = answer["first"] if answer and self._policy.focused_feedback else ""
        if dual_v30:
            items = self._intent_snapshot.items if checklist_guided else ()
        else:
            items = answer.get("items") if answer and checklist_guided else ()
            if self._staged_levers is not None:
                if self._policy.focused_feedback:
                    self._staged_levers.set_wants_first(first)
                if checklist_guided:
                    self._staged_levers.set_checklist_items(items or ())
        extra: dict[str, Any] = {
            "window": "request_kind",
            **({"first": first} if first else {}),
        }
        if items:
            extra["checklist_items"] = list(items)
        self._session._record_semantic_evidence(
            stage="v2_request_kind",
            outcome=kind if answer else outcome,
            reason=reason,
            call_id=call_id,
            event_id=event_id,
            extra=extra,
        )
        return kind

    def _subagent_budget(self):
        runtime = self._semantic or getattr(self._session, "_semantics", None)
        shared = getattr(runtime, "subagent_semantic_budget", None)
        return shared if shared is not None else self._local_subagent_budget

    @property
    def _subagent_dispatch_semantic_cache(self) -> dict[str, tuple[bool, str]]:
        """Compatibility view for diagnostics. Reservations own all cache access."""
        return self._subagent_budget()._cache

    def assess_subagent_dispatch_semantic(
        self,
        delegated_prompt: str,
        *,
        call_id: str | None = None,
        timeout_ms: int = 600,
    ) -> tuple[bool, str]:
        """Low-frequency bounded semantic check for subagent dispatch scope drift.

        Runs ONLY when the main session has active checklist items or active
        constraints, a semantic ``f6_client`` is available, and within a
        dedicated per-root call cap (independent of
        ``max_intent_llm_calls_per_run``).  Strictly bounded by
        ``min(timeout_ms, 800)`` ms; fails open ``(False, "")`` on timeout,
        error, missing checklist/constraints, or exhausted budget, and never
        mutates state on a late timeout.
        """
        self._apply_published_intent_snapshot()
        clean_prompt = str(delegated_prompt or "").strip()
        if not clean_prompt:
            return False, ""
        norm_call_id = str(call_id).strip() if isinstance(call_id, str) else ""
        snap = self._intent_snapshot
        levers = self._staged_levers
        items: list[str] = list(snap.items)
        if not items and levers is not None:
            items = list(getattr(levers, "_checklist_items", ()) or ())
        constraints: list[str] = []
        seen_c: set[str] = set()
        for raw_c in snap.constraints:
            c = str(raw_c or "").strip()
            if c and c.casefold() not in seen_c:
                seen_c.add(c.casefold())
                constraints.append(c)
        if levers is not None:
            for raw_c in getattr(levers, "constraints", ()) or ():
                c = str(raw_c or "").strip()
                if c and c.casefold() not in seen_c:
                    seen_c.add(c.casefold())
                    constraints.append(c)
        for _ev_id, ban in self._scan_standing_bans_raw():
            q = str(ban.quote or "").strip()
            if q and q.casefold() not in seen_c:
                seen_c.add(q.casefold())
                constraints.append(q)
        if not items and not constraints:
            return False, ""

        semantics = self._semantic or getattr(self._session, "_semantics", None)
        client = getattr(semantics, "f6_client", None)
        if client is None:
            return False, ""
        if self._hook_started_at is not None and getattr(client, "is_slow_cli", False):
            return False, ""
        deadline_fn = getattr(semantics, "deadline", None)
        now = time.monotonic()
        bounded_ms = max(50, min(int(timeout_ms), 800))
        effective_timeout_s = bounded_ms / 1000.0
        if callable(deadline_fn):
            remaining_s = float(deadline_fn()) - now
            if remaining_s <= 0.0:
                return False, ""
            effective_timeout_s = min(effective_timeout_s, remaining_s)

        main_request = (
            snap.active_goal
            or (getattr(levers, "active_goal", "") if levers is not None else "")
            or self._staged_request_text()
        )
        prompt = subagent_dispatch_drift_prompt(
            clean_prompt,
            items=items,
            constraints=constraints,
            main_request=main_request,
        )
        router = getattr(self._session, "_f6_sink_router", None)
        sink = getattr(self._session, "_attempt_sink", None)
        scope_key = f"v30_subagent_dispatch:{norm_call_id or uuid.uuid4().hex[:12]}"
        step_deadline = time.monotonic() + effective_timeout_s
        cancelled = threading.Event()
        result_box: list[tuple[bool, str]] = []

        # The plugin's bounded wrapper can return while its transport is still
        # active. This worker already supplies the outer timeout and must own
        # the actual request until it finishes.
        if (
            type(client).__module__ == "src.harness.user_plugin.policy"
            and type(client).__name__ == "_BoundedF6Client"
        ):
            client = client._client
        budget = self._subagent_budget()
        cache_key = (
            f"{self._scope!r}:{norm_call_id}:"
            f"{hashlib.sha256(delegated_prompt.encode('utf-8')).hexdigest()[:16]}"
            if norm_call_id
            else None
        )
        reservation, cached = budget.try_reserve(norm_call_id or None, cache_key=cache_key)
        if reservation == "cached" and cached is not None:
            return cached
        if reservation != "reserved":
            return False, ""

        def _worker() -> None:
            try:
                scope_ctx: Any = nullcontext()
                if router is not None and sink is not None:
                    sink.begin_request(scope_key)
                    if hasattr(sink, "set_step_deadline"):
                        sink.set_step_deadline(step_deadline)
                    scope_ctx = router.use_sink(sink)
                try:
                    with scope_ctx:
                        verdict = client.verify_json(
                            prompt,
                            parse=parse_subagent_dispatch_drift,
                            reasoning=False,
                        )
                finally:
                    if sink is not None and hasattr(sink, "set_step_deadline"):
                        sink.set_step_deadline(None)
                if (
                    not cancelled.is_set()
                    and time.monotonic() <= step_deadline
                    and isinstance(verdict, tuple)
                    and len(verdict) == 2
                    and isinstance(verdict[0], bool)
                ):
                    result_box.append((bool(verdict[0]), str(verdict[1] or "")))
            except Exception:  # noqa: BLE001 - fail open on any provider/parse error
                pass
            finally:
                result = result_box[0] if result_box else None
                budget.complete(
                    norm_call_id or None, result,
                    cache_result=result is not None and not cancelled.is_set(),
                    cache_key=cache_key,
                )

        thread = threading.Thread(
            target=_worker,
            name="tokenguard-subagent-drift",
            daemon=True,
        )
        try:
            thread.start()
        except RuntimeError:
            budget.complete(
                norm_call_id or None, None, cache_result=False, cache_key=cache_key
            )
            return False, ""
        thread.join(timeout=max(0.0, step_deadline - time.monotonic()))
        if thread.is_alive() or not result_box:
            # Strict timeout / error fail-open: mark cancelled so a late
            # response can never mutate cache or governor state.
            cancelled.set()
            return False, ""

        may_drift, detail = result_box[0]
        self._session._record_semantic_evidence(
            stage="v30_subagent_dispatch_semantic",
            outcome="may_drift" if may_drift else "aligned",
            reason=detail[:160],
            call_id=norm_call_id or None,
            event_id=None,
            extra={"window": "subagent_dispatch"},
        )
        return may_drift, detail

    def observe_step_size(self, batch_id: str | None, calls: int) -> None:
        """V27: how many tool calls the model put into this step."""

        if batch_id:
            self._step_sizes[batch_id] = calls

    def observe_model_reasoning(self, text: str) -> None:
        """V27: the agent itself noted that the user asked for no change."""

        levers = self._staged_levers
        if levers is not None and levers.observe_reasoning(text):
            asked_only = bool(getattr(levers, "_asked_only", False))
            self._session._record_semantic_evidence(
                stage="v2_request_kind",
                outcome="asked_only" if asked_only else "change_requested",
                reason=(
                    "the agent's reasoning says that no change was requested"
                    if asked_only
                    else "the agent's reasoning asks for a change"
                ),
                extra={"window": "explore_followup"},
            )

    def _staged_finish_reminder(
        self, *, event: ReplayEvent, call_id: str | None
    ) -> LeverReminder | None:
        """Ask once whether every requested item has recorded evidence."""

        levers = self._staged_levers
        if levers is None or not levers.finish_due():
            return None
        finish = levers.finish
        event_id = getattr(event, "event_id", None)
        answer, outcome, reason = self._staged_verify_json(
            finish.prompt(),
            parse_checked_items if self._policy.verified_feedback else parse_items,
            scope_key=f"v2_finish:{call_id or event_id}",
        )
        items: list[tuple[str, str, str]] = answer["items"] if answer else []
        passed = answer is not None and delivered(items)
        if answer is not None:
            outcome = "delivered" if passed else "incomplete"
            reason = "; ".join(
                f"{need} [{status}] {evidence}"
                for need, status, evidence in items
            )
        if outcome != "timeout":
            finish.record_answer(passed)
        if (
            answer is not None
            and not passed
            and bool(getattr(self._policy, "checklist_guided", False))
        ):
            missing = [need for need, status, _ in items if status == "missing"]
            levers.record_finish_missing(missing)
        self._session._record_semantic_evidence(
            stage="v2_finish_check",
            outcome=outcome,
            reason=reason[:600],
            call_id=call_id,
            event_id=event_id,
            extra={
                "window": "finish",
                "batch_count": len(self._v2_progress.batch_order),
                "last_edit_step": finish.last_edit + 1,
                "checks_after_edit": len(finish.checks_after_edit()),
                # The reason text is cut; the note depends on the whole answer.
                **(
                    {"items": items, "item_checks": answer["checks"]}
                    if answer and self._policy.verified_feedback
                    else {}
                ),
            },
        )
        return (
            levers.finish_reminder(items, answer.get("checks")) if passed else None
        )

    @staticmethod
    def _staged_written_paths(
        low_tool: str,
        input_map: Mapping[str, Any],
        norm_path: str | None,
        command: str | None,
    ) -> tuple[str, ...]:
        if low_tool in _WRITE_TOOL_NAMES:
            patched = re.findall(
                r"^\*\*\* (?:Add|Update|Delete) File: (.+)$",
                str(input_map.get("input") or input_map.get("patch") or input_map.get("patchText") or ""),
                re.MULTILINE,
            )
            if patched:
                return tuple(path.strip() for path in patched)
            return (norm_path,) if norm_path else ()
        paths = [
            fact.get("path")
            for fact in command_write_facts(command or "") or ()
            if isinstance(fact, Mapping)
        ]
        return tuple(p for p in paths if isinstance(p, str) and p.strip())

    @staticmethod
    def _sanitize_v2_guidance(
        raw: object, *, window: str, v22_mode: bool = False
    ) -> str:
        fallback_map = (
            _V22_WINDOW_FALLBACK_GUIDANCE
            if v22_mode
            else _V2_WINDOW_FALLBACK_GUIDANCE
        )
        fallback = fallback_map.get(
            window, _EXPLORATION_DRIFT_FALLBACK_GUIDANCE
        )
        if not isinstance(raw, str):
            return fallback
        text = "".join(ch if ch.isprintable() else " " for ch in raw)
        text = " ".join(text.split()).strip()
        text = text.strip("\"'`“”‘’").strip()
        if not text:
            return fallback
        if "?" in text or "？" in text:
            return fallback
        if _INTERNAL_CODE_RE.search(text) is not None:
            return fallback
        folded = text.casefold()
        if any(
            marker in folded
            for marker in ("policy", "token", "budget", "governor")
        ):
            return fallback
        max_words = 26 if v22_mode else 22
        max_chars = 170 if v22_mode else 140
        if len(text.split()) > max_words or len(text) > max_chars:
            return fallback
        return text

    @staticmethod
    def _v22_factual_guidance(candidate: StagedTriggerCandidate) -> str:
        return _V22_REASON_CODE_FACTUAL_GUIDANCE.get(
            candidate.reason_code
        ) or _V22_WINDOW_FALLBACK_GUIDANCE.get(
            candidate.window, _EXPLORATION_DRIFT_FALLBACK_GUIDANCE
        )

    def _run_staged_v2_semantic_check(
        self,
        *,
        candidate: StagedTriggerCandidate,
        event: ReplayEvent,
        call_id: str | None,
    ) -> tuple[bool, str]:
        stage_name = f"v2_{candidate.window}"
        staged_v22_mode = bool(
            getattr(self._policy, "staged_v22_mode", False)
        )
        if staged_v22_mode:
            self._v22_candidate_checks += 1
        semantics = getattr(self._session, "_semantics", None)
        client = getattr(semantics, "f6_client", None)
        event_id = getattr(event, "event_id", None)
        base_extra = {
            "window": candidate.window,
            "batch_count": candidate.batch_count,
            "product_edit_count": candidate.product_edit_count,
            "verify_repeat_count": candidate.verify_repeat_count,
            "semantic_calls_used": self._v2_progress.semantic_calls_used,
            "visible_reminders_delivered": (
                self._v2_progress.visible_reminders_delivered
            ),
        }
        if staged_v22_mode:
            base_extra.update({
                "candidate_checks": self._v22_candidate_checks,
                "physical_semantic_requests": (
                    self._v22_physical_semantic_requests
                ),
                "proposals_emitted": self._v22_proposals_emitted,
                "visible_receipts_confirmed": (
                    self._v22_visible_receipts_confirmed
                ),
            })
        if not bool(getattr(self._policy, "staged_enable_semantic", True)):
            if staged_v22_mode:
                guidance = self._v22_factual_guidance(candidate)
                self._v2_progress.window_checked.add(candidate.window)
                self._v2_progress.last_check_batch_idx = (
                    len(self._v2_progress.batch_order) - 1
                )
                self._session._record_semantic_evidence(
                    stage=stage_name,
                    outcome="rule_only_intervene",
                    reason=guidance,
                    hit_subtype=candidate.subtype,
                    call_id=call_id,
                    event_id=event_id,
                    extra={
                        **base_extra,
                        "semantic_disabled": True,
                        "raw_reason": "",
                    },
                )
                return (True, guidance)
            guidance = _V2_WINDOW_FALLBACK_GUIDANCE.get(
                candidate.window, _EXPLORATION_DRIFT_FALLBACK_GUIDANCE
            )
            self._v2_progress.mark_checked(
                candidate.window, delivered=True
            )
            self._session._record_semantic_evidence(
                stage=stage_name,
                outcome="rule_only_intervene",
                reason=guidance,
                hit_subtype=candidate.subtype,
                call_id=call_id,
                event_id=event_id,
                extra={**base_extra, "semantic_disabled": True},
            )
            return (True, guidance)
        if client is None or not callable(
            getattr(client, "verify_json", None)
        ):
            self._session._record_semantic_evidence(
                stage=stage_name,
                outcome="unavailable",
                reason="missing_f6_client",
                call_id=call_id,
                event_id=event_id,
                extra=base_extra,
            )
            return (False, "")
        if self._hook_started_at is not None and getattr(client, "is_slow_cli", False):
            self._session._record_semantic_evidence(
                stage=stage_name,
                outcome="skipped",
                reason="slow_cli_nonblocking",
                call_id=call_id,
                event_id=event_id,
                extra=base_extra,
            )
            return (False, "")
        deadline = getattr(semantics, "deadline", None)
        if callable(deadline) and time.monotonic() >= float(deadline()):
            self._session._record_semantic_evidence(
                stage=stage_name,
                outcome="timeout",
                reason="semantic_deadline_expired",
                call_id=call_id,
                event_id=event_id,
                extra=base_extra,
            )
            return (False, "")
        raw_prompt = self._prioritized_user_prompt_text()
        prompt = self._v2_progress.build_prompt(
            candidate=candidate, user_prompt=raw_prompt
        )
        if staged_v22_mode:
            self._v22_physical_semantic_requests += 1
            base_extra["physical_semantic_requests"] = (
                self._v22_physical_semantic_requests
            )
            self._v2_progress.mark_checked(
                candidate.window, delivered=False
            )
            base_extra["semantic_calls_used"] = (
                self._v2_progress.semantic_calls_used
            )
        try:
            router = getattr(self._session, "_f6_sink_router", None)
            sink = getattr(self._session, "_attempt_sink", None)
            if router is not None and sink is not None:
                sink.begin_request(
                    f"{stage_name}:"
                    f"{call_id or event_id or self._v2_progress.total_tool_calls}"
                )
                with router.use_sink(sink):
                    response = client.verify_json(prompt)
            else:
                response = client.verify_json(prompt)
        except Exception as exc:  # noqa: BLE001 - provider errors fail open
            if not staged_v22_mode:
                self._v2_progress.mark_checked(
                    candidate.window, delivered=False
                )
            self._session._record_semantic_evidence(
                stage=stage_name,
                outcome="error",
                reason=f"semantic_check_error:{type(exc).__name__}",
                call_id=call_id,
                event_id=event_id,
                extra=base_extra,
            )
            return (False, "")
        if isinstance(response, Mapping):
            verdict = str(response.get("verdict") or "").strip().upper()
            raw_reason = response.get("reason")
        else:
            verdict = ""
            raw_reason = None
        if verdict == "YES":
            if staged_v22_mode:
                guidance = self._v22_factual_guidance(candidate)
            else:
                guidance = self._sanitize_v2_guidance(
                    raw_reason,
                    window=candidate.window,
                    v22_mode=False,
                )
                self._v2_progress.mark_checked(
                    candidate.window, delivered=True
                )
            self._session._record_semantic_evidence(
                stage=stage_name,
                outcome="intervene",
                reason=guidance,
                call_id=call_id,
                event_id=event_id,
                hit_subtype=candidate.subtype,
                extra={
                    **base_extra,
                    "semantic_calls_used": (
                        self._v2_progress.semantic_calls_used
                    ),
                    "visible_reminders_delivered": (
                        self._v2_progress.visible_reminders_delivered
                    ),
                    "raw_reason": str(raw_reason or "")[:200],
                },
            )
            return (True, guidance)
        if not staged_v22_mode:
            self._v2_progress.mark_checked(
                candidate.window, delivered=False
            )
        self._session._record_semantic_evidence(
            stage=stage_name,
            outcome="on_track",
            reason=str(raw_reason or "on_track")[:200],
            call_id=call_id,
            event_id=event_id,
            extra={
                **base_extra,
                "semantic_calls_used": (
                    self._v2_progress.semantic_calls_used
                ),
                "visible_reminders_delivered": (
                    self._v2_progress.visible_reminders_delivered
                ),
            },
        )
        return (False, "")

    @staticmethod
    def _v3_event_is_error(
        event: ReplayEvent,
        ref: Mapping[str, Any],
        facts: Mapping[str, Any],
    ) -> bool:
        raw_is_error = ref.get("is_error")
        if not isinstance(raw_is_error, bool):
            raw_is_error = ref.get("isError")
        proof_succeeded = facts.get("call_succeeded")
        status = getattr(event, "status", None)
        status_folded = (
            status.strip().casefold() if isinstance(status, str) else ""
        )
        result_status = getattr(event, "result_status", None)
        result_folded = (
            result_status.strip().casefold()
            if isinstance(result_status, str)
            else ""
        )
        return (
            raw_is_error is True
            or proof_succeeded is False
            or status_folded in _FAILURE_STATUSES
            or status_folded in {"interrupted", "denied", "unknown"}
            or result_folded in {"error", "interrupted", "denied", "unknown"}
        )

    @staticmethod
    def _v3_event_output_text(
        event: ReplayEvent, facts: Mapping[str, Any]
    ) -> str:
        content = getattr(event, "content", None)
        if isinstance(content, str) and content:
            return content
        for key in ("output", "result", "content", "stdout"):
            value = facts.get(key)
            if isinstance(value, str):
                return value
            if isinstance(value, Mapping):
                for nested_key in ("content", "output", "text", "stdout"):
                    nested = value.get(nested_key)
                    if isinstance(nested, str):
                        return nested
        return ""

    def _v3_failure_signature(
        self,
        tool_input: Mapping[str, Any],
        output_text: str,
    ) -> str:
        command = self._audit_command_from_input(tool_input) or ""
        canonical = canonical_command_text(command)
        command_head = canonical.splitlines()[0].strip() if canonical else ""
        if len(command_head) > 200:
            command_head = command_head[:200]
        error_lines = self._v3_normalize_error_lines(output_text)
        return f"{command_head}\x1f{error_lines}"

    @staticmethod
    def _v3_normalize_error_lines(output_text: str) -> str:
        raw_lines = [
            line.strip()
            for line in output_text.splitlines()
            if line.strip()
        ]
        error_like = [
            line for line in raw_lines if _V3_FAILURE_LINE_RE.search(line)
        ]
        selected = (error_like or raw_lines)[:2]
        normalized: list[str] = []
        for line in selected:
            text = line
            text = re.sub(
                r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}"
                r"(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b",
                "<ts>",
                text,
            )
            text = re.sub(
                r"\b\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z)?\b",
                "<ts>",
                text,
            )
            text = re.sub(r"(?i)\bline\s+\d+\b", "line <n>", text)
            text = re.sub(r"\b0x[0-9a-fA-F]+\b", "<hex>", text)
            text = re.sub(r"\b[0-9a-fA-F]{8,}\b", "<hex>", text)
            text = re.sub(r"^\s*\d+\s*(?:[:.)]|-\s)\s*", "", text)
            text = re.sub(r":\d+(?=[:)\s,;]|$)", ":<n>", text)
            text = re.sub(r"\s+", " ", text).strip().casefold()
            normalized.append(text)
        return " | ".join(normalized)

    def _v3_guide_op_family(
        self, subtype: str, attempt_id: str | None, low_tool: str
    ) -> str:
        family = self._soft_reminder_op_family(subtype, attempt_id)
        if family != "generic":
            return family
        if low_tool in _V3_READ_TOOL_NAMES:
            return "file_read"
        if low_tool in _SHELL_TOOL_NAMES:
            return "shell"
        if low_tool in _WRITE_TOOL_NAMES:
            return "file_edit"
        return "generic"

    def _deliver_v3_post_guide(
        self,
        *,
        turn_id: str,
        event: ReplayEvent,
        attempt_id: str | None,
        call_id: str | None,
        event_id: str | None,
        low_tool: str,
        subtype: str,
        action: InterventionAction,
        reason_code: str,
        message: str,
        target_key: str | None,
        model_decision_id: str | None,
        decision_batch_id: str | None,
        raw_arguments_digest: str | None,
    ) -> GovernanceDecision | None:
        if self._policy.detect_only:
            return None
        action = self._policy.constrain_final(
            action, host_capabilities=self._host_capabilities
        )
        if action not in _DELIVERY_ACTIONS:
            return None
        is_placebo = reason_code == "v22_placebo_checkpoint"
        # Staged levers keep their own once-only rules, gap and session cap.
        is_lever = reason_code.startswith("v23_")
        if not is_placebo and not is_lever:
            self._record_soft_reminder_repeat_observation(subtype)
            breaker_reason = (
                self._balance_soft_reminder_circuit_breaker_reason(
                    subtype, attempt_id
                )
            )
            if breaker_reason is not None:
                return None
            if self._should_suppress_post_remind(
                subtype,
                turn_id,
                target_key=target_key,
                attempt_id=attempt_id,
                model_decision_id=model_decision_id,
                decision_batch_id=decision_batch_id,
            ):
                return None
        hit = self._v3_synthetic_hit(
            subtype,
            call_id=call_id,
            unit_id=(
                f"v3-guide:{event_id or call_id or attempt_id or 'call'}:"
                f"{subtype}"
            ),
            rationale=message,
        )
        if hit is None:
            return None
        payload = OnlineDeliveryPayload(
            delivery_id=uuid.uuid4().hex,
            session_id=self.session_id,
            call_id=call_id,
            policy_subtype=hit.subtype.policy_subtype,
            raw_subtype=hit.subtype.raw_subtype,
            major_class=hit.subtype.major_class,
            action=action,
            message=message,
            policy_revision=self._policy.policy_revision,
            stage="post",
            evidence_summary=self._evidence_summary(hit),
            **self._payload_templates(),
        )
        if not is_placebo:
            self._mark_post_remind_delivered(
                subtype,
                turn_id,
                target_key=target_key,
                attempt_id=attempt_id,
                model_decision_id=model_decision_id,
                decision_batch_id=decision_batch_id,
                delivery_id=payload.delivery_id,
            )
            self._register_soft_reminder_proposal(
                delivery_id=payload.delivery_id,
                subtype=subtype,
                op_family=self._v3_guide_op_family(
                    subtype, attempt_id, low_tool
                ),
            )
        audit = self._record_audit(
            delivery_id=payload.delivery_id,
            turn_id=turn_id,
            call_id=call_id,
            stage="post",
            detected=True,
            hit=hit,
            action=action,
            balance_decision=None,
            allow_execution=True,
            attempt_id=attempt_id,
            reason_code=reason_code,
            model_decision_id=model_decision_id,
            decision_batch_id=decision_batch_id,
            raw_arguments_digest=raw_arguments_digest,
            payload=payload,
        )
        if not is_placebo and reason_code.startswith(("v22_", "v23_")):
            self._v22_proposals_emitted += 1
            self._v22_pending_staged_deliveries.add(payload.delivery_id)
        return GovernanceDecision(
            allow_execution=True,
            action=action,
            hit=hit,
            balance=None,
            payload=payload,
            audit=audit,
        )

    def _record_shell_a1_result(
        self,
        *,
        registration: _PreRegistration | None,
        tool: _SessionTool,
        succeeded: bool,
        write_evidence: WriteEvidence,
    ) -> None:
        identity = registration.identity if registration is not None else None
        operation = identity.operation if identity is not None else None
        name = tool.name.strip().casefold()
        is_shell = operation == "shell" or name in _SHELL_TOOL_NAMES
        command = tool.command_text if is_shell else None
        if command and registration is not None:
            key = (tool.command_scope, canonical_command_text(command))
            started = registration.write_epoch
            previous = self._last_shell_a1_write_epoch.get(key, started)
            registration.shell_a1_write_invalidated = previous < started
            if succeeded:
                # A late result from an older start must not move history back.
                self._last_shell_a1_write_epoch[key] = max(previous, started)
        is_mutating_shell = bool(
            command
            and (
                command_write_facts(command)
                or _command_has_prohibition_mutation(command)
                or (
                    e_command_class(command) != "read_only"
                    and _command_has_classified_write(command)
                )
            )
        )
        if not succeeded:
            if write_evidence.outcome in ("changed", "partial") or (
                write_evidence.outcome != "none" and is_mutating_shell
            ):
                self._write_mutation_seq += 1
            return
        if (
            operation == "file_edit"
            or name in _WRITE_TOOL_NAMES
            or write_evidence.paths
            or is_mutating_shell
        ):
            self._write_mutation_seq += 1

    def _observe_session_tool_result(
        self,
        *,
        event: ReplayEvent,
        decision_epoch: int,
        prior_decision: GovernanceDecision | None,
        succeeded: bool,
        tool: _SessionTool,
    ) -> None:
        if self._event_partial(event):
            return
        is_error = None
        event_status = getattr(event, "status", None)
        if succeeded:
            is_error = False
        elif isinstance(event_status, str) and event_status.strip().casefold() in {
            "error", "failed", "failure",
        }:
            is_error = True
        self._last_midstage_signal = self._session_ledger.observe_post_intervention_call(
            actor=self._scope[3],
            is_error=is_error,
            tool_name=tool.name,
            target_key=tool.target_key,
            command_text=tool.command_text,
            command_scope=tool.command_scope,
            decision_epoch=decision_epoch,
        )
        if succeeded and prior_decision is not None:
            balance = prior_decision.balance
            hit = prior_decision.hit
            if (
                hit is not None
                and balance is not None
                and balance.decision is BalanceDecisionKind.ALLOW_ON_PERSISTENCE
                and balance.linked_first_delivery_id is not None
            ):
                self._session_ledger.record_persistence_recovery(
                    subtype=hit.subtype.policy_subtype,
                    target_key=tool.target_key,
                    current_epoch=decision_epoch,
                    recovery_id=balance.linked_first_delivery_id,
                )

    def handle_assistant_reply(
        self,
        *,
        turn_id: str,
        event: ReplayEvent,
        f6_verifier: Any | None = None,
    ) -> list[GovernanceDecision]:
        """Observe one assistant message and deliver reply-stage decisions."""

        if self._policy.ablation_arm is AblationArm.EMPTY_PLUGIN:
            return []
        self._apply_published_intent_snapshot()
        previous_started = self._hook_started_at
        previous_step = self._hook_step_seq
        previous_detect_ms = self._hook_detect_ms
        previous_balance_ms = self._hook_balance_ms
        self._hook_started_at = time.perf_counter()
        self._hook_step_seq = self._event_step_seq(event)
        self._hook_detect_ms = 0.0
        self._hook_balance_ms = 0.0
        try:
            detect_started = time.perf_counter()
            delta = self._session.on_assistant_reply(
                event, f6_verifier=f6_verifier
            )
            self._add_hook_detect_ms(detect_started)
            return self._decisions_from_delta(delta, turn_id=turn_id)
        finally:
            self._hook_started_at = previous_started
            self._hook_step_seq = previous_step
            self._hook_detect_ms = previous_detect_ms
            self._hook_balance_ms = previous_balance_ms

    def handle_turn_end(
        self, *, turn_id: str
    ) -> list[GovernanceDecision]:
        """Re-check turn-end subtypes and deliver their decisions."""

        if self._policy.ablation_arm is AblationArm.EMPTY_PLUGIN:
            return []
        self._apply_published_intent_snapshot()
        previous_started = self._hook_started_at
        previous_step = self._hook_step_seq
        previous_detect_ms = self._hook_detect_ms
        previous_balance_ms = self._hook_balance_ms
        self._hook_started_at = time.perf_counter()
        self._hook_step_seq = None
        self._hook_detect_ms = 0.0
        self._hook_balance_ms = 0.0
        try:
            detect_started = time.perf_counter()
            delta = self._session.on_turn_end(turn_id)
            self._add_hook_detect_ms(detect_started)
            return self._decisions_from_delta(delta, turn_id=turn_id)
        finally:
            self._hook_started_at = previous_started
            self._hook_step_seq = previous_step
            self._hook_detect_ms = previous_detect_ms
            self._hook_balance_ms = previous_balance_ms

    def handle_lifecycle_event(self, event: ReplayEvent) -> None:
        """Expire stale proofs on compaction or a cross-generation gap.

        A proven context trim advances the epoch, so every earlier stamp is
        stale.  A bare reset is a cross-generation gap: no proof survives it
        and every bound chain in the scope loses its range.  A reset carrying
        the internal ``completed_compaction`` marker (set only by a verified
        native ``PostCompact`` projection) is instead a real compaction within
        this process: it advances the epoch like a trim, so old results expire
        while later results can establish a fresh proof.  Either path applies
        the existing scope-wide intervention reset, and the event then goes
        through to the detection session unchanged so the RQ3 graph still
        records its ``full_compaction``.
        """

        if self._policy.ablation_arm is AblationArm.EMPTY_PLUGIN:
            return
        kind = getattr(event, "kind", None)
        prior_proof_epoch = self.proof_epoch
        if kind == "context_trim":
            self._proof.compact()
            self._v3_compaction_epoch += 1
        elif kind == "context_reset":
            source_ref = getattr(event, "source_ref", None)
            if (
                isinstance(source_ref, Mapping)
                and source_ref.get("completed_compaction") is True
            ):
                self._proof.compact()
            else:
                self._proof.note_restart_gap()
            self._v3_compaction_epoch += 1
            if self._balance is not None:
                self._balance.invalidate_targets(self.session_id, None)
        if self.proof_epoch != prior_proof_epoch:
            self._write_mutation_seq += 1
        if not self._is_trusted_user_prompt(event):
            self._session.on_lifecycle_event(event)
            return

        # Keep publication and the user-epoch transition under the same lock.
        with self._request_kind_cache_lock:
            # Fold any completed snapshot from the previous turn BEFORE we
            # advance the epoch and capture prior context for the new turn.
            self._apply_published_intent_snapshot()
            prior_ctx_for_new_turn = self._capture_prior_context_tuple()
            self._user_prompt_turn_seq += 1
            self._exp_drift_readonly_streak = 0
            self._exp_drift_readonly_turns.clear()
            self._exp_drift_calls_since_check = 0
            self._exp_drift_recent_steps.clear()
            self._v22_prompt_targets_populated = False
            self._v3_stagnation_last_sig = None
            self._v3_stagnation_streak = 0
            self._v3_stagnation_emitted_sigs.clear()
            self._v3_full_write_guide_emitted = False
            text = (
                event.visible_text
                if event.visible_text is not None
                else (event.content or "")
            )
            cleaned_user_text = re.sub(
                r"<system-reminder>.*?(?:</system-reminder>|\Z)",
                "",
                str(text or ""),
                flags=re.DOTALL,
            ).strip()
            if (
                self._policy.focused_feedback
                and self._staged_levers is not None
            ):
                # Short acks/continuations keep the active request and checklist
                # (enforced inside begin_request and set_request).
                self._staged_levers.begin_request(cleaned_user_text)
            self._session.on_lifecycle_event(event)
            new_epoch = self._current_user_prompt_epoch()
            # Discard any unpublished stale snapshot from an older turn.
            self._published_intent_snapshot = None
            self._turn_prefetch = None
            if len(self._turn_prior_context) >= 32:
                oldest = next(iter(self._turn_prior_context))
                self._turn_prior_context.pop(oldest, None)
            self._turn_prior_context[new_epoch] = prior_ctx_for_new_turn
            prior = self._intent_snapshot
            if event.cwd:
                self._intent_workspace_cwd = event.cwd
            is_short_cont = bool(
                prior.active_goal
                and (
                    not cleaned_user_text
                    or _is_short_continuation_reply(cleaned_user_text)
                )
            )
            active_goal = (
                prior.active_goal
                if is_short_cont
                else (goal_phrase(cleaned_user_text) or prior.active_goal)
            )
            items = prior.items if is_short_cont else ()
            standing = self._merged_standing_bans(
                prior.structured_bans, prior.structured_bans_event_id,
            )
            standing_quotes = constraint_summaries((
                *(ban.quote for _, ban in standing),
                *self._parent_constraints,
            ))
            self._intent_revision += 1
            self._intent_snapshot = IntentSnapshot(
                request_epoch=new_epoch,
                revision=self._intent_revision,
                active_goal=active_goal,
                latest_user_message=cleaned_user_text,
                kind="",
                first=(prior.first if is_short_cont else ""),
                items=items,
                constraints=standing_quotes,
                lifted_constraint_ids=(),
                lifted_scopes=(),
                turn_relation=("continue" if is_short_cont else "new"),
                structured_bans=prior.structured_bans,
                structured_bans_authoritative=prior.structured_bans_authoritative,
                structured_bans_event_id=prior.structured_bans_event_id,
                published_epoch=prior.published_epoch,
            )
        if self._is_v30_dual_intent():
            self._apply_intent_snapshot_to_levers(self._intent_snapshot)
            if self._v30_ban_client_enabled() and cleaned_user_text:
                self.prefetch_request_kind_async(
                    cleaned_user_text, event_id=event.event_id
                )

    # -- finalize -----------------------------------------------------------

    def finalize(
        self,
        *,
        pricing: PricingTable | None = None,
        provider: Any | None = None,
        mode: str | None = None,
        summarize_usage: bool = True,
    ) -> tuple[FinalizeResult, TrajectorySummary | None]:
        """Finalize detection, sync step timings, and summarize the ledger.

        ``summarize_usage=False`` is the runner-facing deferral: detection is
        finalized and this actor's timings are synced exactly as usual, but
        the shared ledger is not summarized yet.  The caller collects every
        actor's trusted records first and then asks for one report through
        :meth:`summarize`.  The default keeps the historical behaviour.
        """

        result = self._session.finalize(provider=provider, mode=mode)
        self._sync_timings(result)
        if not summarize_usage:
            return result, None
        return result, self.summarize(pricing=pricing)

    def summarize(
        self, *, pricing: PricingTable | None = None
    ) -> TrajectorySummary | None:
        """Summarize the already finalized ledger without another finalize.

        Detection finalize and this scope's timing sync are already complete,
        so a deferred report can be built later from the same ledger without
        duplicating either.  ``None`` means this governor owns no ledger.
        """

        if self._ledger is None:
            return None
        return self._ledger.summarize(pricing)

    def _sync_timings(self, result: FinalizeResult) -> None:
        """Extend the ledger with only the timing records not yet synced."""

        if self._ledger is None:
            return
        timings = result.step_timings
        if len(timings) > self._synced_timings:
            self._ledger.step_timings.extend(timings[self._synced_timings:])
            self._synced_timings = len(timings)

    # -- internals ----------------------------------------------------------

    def _active_delivery_id_for_unit(self, unit_id: str) -> str | None:
        """Return the latest non-withdrawn delivery for one detection unit."""

        for delivery_id in reversed(self._deliveries):
            state = self._deliveries[delivery_id]
            if state.withdrawn:
                continue
            if state.unit_id == unit_id:
                return delivery_id
        return None

    def _decisions_from_delta(
        self,
        delta: IncrementalUnitDelta,
        *,
        turn_id: str,
        session_epoch: int | None = None,
        result_call_ids: tuple[str | None, ...] = (),
        result_tool: _SessionTool | None = None,
    ) -> list[GovernanceDecision]:
        tagged_hits: list[tuple[DetectionHit, str, str | None]] = [
            (hit, "add", None) for hit in delta.added
        ]
        tagged_hits.extend(
            (
                new,
                "replace",
                self._active_delivery_id_for_unit(old.unit_id),
            )
            for old, new in delta.replaced
        )
        hits = [hit for hit, _event_op, _supersedes in tagged_hits]
        hit_tags = {
            id(hit): (event_op, supersedes)
            for hit, event_op, supersedes in tagged_hits
        }
        focus = self._enable_dominant_focus and session_epoch is not None
        if focus:
            hits = self._session_ledger.rank_competing_hits(hits)
        decisions: list[GovernanceDecision] = []
        prompted = False
        for hit in hits:
            event_op, supersedes = hit_tags[id(hit)]
            tool = (
                result_tool
                if hit.call_id is not None and hit.call_id in result_call_ids
                else None
            )
            decision = self._deliver_hit(
                hit,
                turn_id=turn_id,
                session_epoch=session_epoch,
                session_tool=tool,
                suppress_peripheral=focus and prompted,
                event_op=event_op,
                supersedes=supersedes,
            )
            decisions.append(decision)
            prompted = prompted or decision.payload is not None
        for hit in delta.revoked:
            # A revoked attribution is an audit fact, never a new intervention.
            audit = self._record_audit(
                delivery_id=None,
                turn_id=turn_id,
                call_id=hit.call_id,
                stage=hit.stage,
                detected=False,
                hit=hit,
                action=InterventionAction.OBSERVE_ONLY,
                balance_decision=None,
                allow_execution=True,
                reason_code="attribution_revoked",
                event_op="revoke",
            )
            decisions.append(
                GovernanceDecision(
                    allow_execution=True,
                    action=InterventionAction.OBSERVE_ONLY,
                    hit=hit,
                    balance=None,
                    payload=None,
                    audit=audit,
                )
            )
        return decisions

    def _deliver_hit(
        self,
        hit: DetectionHit,
        *,
        turn_id: str,
        session_epoch: int | None = None,
        session_tool: _SessionTool | None = None,
        suppress_peripheral: bool = False,
        event_op: str | None = None,
        supersedes: str | None = None,
    ) -> GovernanceDecision:
        action = self._policy.resolve_action(
            hit.subtype,
            stage=_resolution_stage(hit),
            host_capabilities=self._host_capabilities,
        )
        if action in (
            InterventionAction.BLOCK_PRE,
            InterventionAction.CANCEL_IN_FLIGHT,
        ):
            action = self._degrade_reminder_action()
        action = self._policy.constrain_final(
            action, host_capabilities=self._host_capabilities
        )

        attempt_id = self._resolve_attempt_id(hit.call_id)
        pending = (
            self._pending.get(attempt_id)
            if attempt_id is not None
            else None
        )
        model_decision_id: str | None = None
        decision_batch_id: str | None = None
        raw_arguments_digest: str | None = None
        if pending is not None:
            stored_audit = pending.decision.audit
            model_decision_id = stored_audit.model_decision_id
            decision_batch_id = stored_audit.decision_batch_id
            raw_arguments_digest = stored_audit.raw_arguments_digest
        target_key = self._audit_target_key(attempt_id)
        subtype = hit.subtype.policy_subtype
        if session_tool is None:
            session_tool = self._session_attempt_tool(attempt_id)
        session_target = session_tool.target_key if session_tool is not None else None
        self._session_ledger.record_opportunity(subtype=subtype, target_key=session_target)
        if session_epoch is None:
            session_epoch = self._session_decision_epoch(
                turn_id, attempt_id or hit.call_id, model_decision_id, decision_batch_id
            )

        reason_code: str | None = None
        registration = self._pre_registrations.get(attempt_id)
        if (
            action in _DELIVERY_ACTIONS
            and subtype == "A.1"
            and registration is not None
            and registration.shell_a1_write_invalidated
        ):
            action = InterventionAction.OBSERVE_ONLY
            reason_code = "online_a1_post_write_invalidated"
        if action in _DELIVERY_ACTIONS:
            if (
                subtype == "F.2"
                and self._f2_same_batch_parallel_writes(
                    hit=hit, attempt_id=attempt_id
                )
            ):
                if reason_code is None:
                    reason_code = "online_f2_same_batch_parallel_writes"
                action = InterventionAction.OBSERVE_ONLY
            elif subtype == "F.4":
                f4_reason = self._f4_suppression_reason(attempt_id)
                if f4_reason is not None:
                    if reason_code is None:
                        reason_code = f4_reason
                    action = InterventionAction.OBSERVE_ONLY
                elif (
                    reason_code is None
                    and self._f4_output_exceeds_large_threshold(attempt_id)
                ):
                    reason_code = "guide_f4_large_output_candidate"
            elif subtype == "F.1" and self._is_mutating_shell_attempt(
                attempt_id
            ):
                if reason_code is None:
                    reason_code = "guide_f1_non_lookup_write_command"
                action = InterventionAction.OBSERVE_ONLY
        if action in _DELIVERY_ACTIONS and subtype != "E.2":
            self._record_soft_reminder_repeat_observation(subtype)
            breaker_reason = self._balance_soft_reminder_circuit_breaker_reason(
                subtype, attempt_id
            )
            if breaker_reason is not None:
                action = InterventionAction.OBSERVE_ONLY
                reason_code = breaker_reason
        if action in _DELIVERY_ACTIONS:
            backoff_reason = self._session_backoff_reason(subtype, session_epoch)
            if backoff_reason is not None:
                action = InterventionAction.OBSERVE_ONLY
                reason_code = backoff_reason
        if action in _DELIVERY_ACTIONS and self._should_suppress_post_remind(
            hit.subtype.policy_subtype,
            turn_id,
            target_key=target_key,
            attempt_id=attempt_id,
            model_decision_id=model_decision_id,
            decision_batch_id=decision_batch_id,
        ):
            action = InterventionAction.OBSERVE_ONLY
            reason_code = f"post_remind_cooldown:{hit.subtype.policy_subtype}"
        if (
            action in _DELIVERY_ACTIONS
            and subtype in _SAME_BATCH_DEDUP_SUBTYPES
            and self._same_batch_remind_delivered(
                subtype,
                turn_id,
                model_decision_id=model_decision_id,
                decision_batch_id=decision_batch_id,
            )
        ):
            action = InterventionAction.OBSERVE_ONLY
            if reason_code is None:
                reason_code = f"same_batch_dedup:{subtype}"
        if (
            action in _DELIVERY_ACTIONS and suppress_peripheral and subtype != "E.2"
        ):
            action = InterventionAction.OBSERVE_ONLY
            reason_code = "session_ledger_dominant_focus"

        payload = None
        if action in _DELIVERY_ACTIONS:
            payload = self._make_payload(
                hit=hit,
                action=action,
                stage=hit.stage,
                call_id=hit.call_id,
                target_key=session_target,
                concrete_hint=self._build_concrete_hint(
                    hit=hit, action=action, attempt_id=attempt_id
                ),
                attempt_id=attempt_id,
            )
            self._mark_post_remind_delivered(
                hit.subtype.policy_subtype,
                turn_id,
                target_key=target_key,
                attempt_id=attempt_id,
                model_decision_id=model_decision_id,
                decision_batch_id=decision_batch_id,
                delivery_id=payload.delivery_id,
            )
            if subtype != "E.2":
                self._register_soft_reminder_proposal(
                    delivery_id=payload.delivery_id,
                    subtype=subtype,
                    op_family=self._soft_reminder_op_family(
                        subtype, attempt_id
                    ),
                )
            if (
                self._policy.strategy_mode == "uniform_escalate"
                and action is InterventionAction.REMIND_POST
            ):
                self._record_uniform_escalation(
                    hit.subtype.policy_subtype,
                    target_key,
                    turn_id=turn_id,
                    attempt_id=attempt_id,
                    model_decision_id=model_decision_id,
                    decision_batch_id=decision_batch_id,
                    delivery_id=payload.delivery_id,
                )
        audit = self._record_audit(
            delivery_id=payload.delivery_id if payload is not None else None,
            turn_id=turn_id,
            call_id=hit.call_id,
            stage=hit.stage,
            detected=True,
            hit=hit,
            action=action,
            balance_decision=None,
            allow_execution=True,
            attempt_id=attempt_id,
            reason_code=reason_code,
            supersedes=supersedes,
            model_decision_id=model_decision_id,
            decision_batch_id=decision_batch_id,
            raw_arguments_digest=raw_arguments_digest,
            payload=payload,
            session_epoch=session_epoch,
            session_tool=session_tool,
            event_op=event_op,
        )
        return GovernanceDecision(
            allow_execution=True,
            action=action,
            hit=hit,
            balance=None,
            payload=payload,
            audit=audit,
        )

    # -- W1-5 concrete hints, F.2 same-batch filter, uniform escalation -----

    def _canonical_host(self) -> str:
        host = self._scope[0] if self._scope else ""
        if not isinstance(host, str):
            return ""
        host = host.strip().casefold()
        return "claude" if host == "claude_code" else host

    def _host_direct_tool(self, operation: str | None) -> str | None:
        if operation is None:
            return None
        tools = _HOST_DIRECT_TOOLS.get(self._canonical_host())
        if tools is None:
            return None
        return tools.get(operation)

    def _host_lacks_detour_alternative(self, operation: str | None) -> bool:
        """True only when a registered host has no native tool for *operation*."""

        if operation is None:
            return False
        host = self._canonical_host()
        if host == "codex" and operation in {"file_read", "search", "glob"}:
            # Codex only registers ``apply_patch``; it has no native read,
            # search or glob tool, so an F.4 detour must never be guided
            # toward a nonexistent tool.
            return True
        tools = _HOST_DIRECT_TOOLS.get(host)
        if tools is None:
            # An unregistered synthetic host keeps the legacy generic guide.
            return False
        return operation not in tools

    @staticmethod
    def _shell_segments(command: str) -> list[str]:
        """Split a shell command on top-level ;, &&, ||, | and newlines."""

        segments: list[str] = []
        buf: list[str] = []
        quote: str | None = None
        index = 0
        text = command
        while index < len(text):
            ch = text[index]
            if quote is not None:
                buf.append(ch)
                if ch == quote:
                    quote = None
                index += 1
                continue
            if ch in "'\"":
                quote = ch
                buf.append(ch)
                index += 1
                continue
            if ch in ";\r\n":
                segments.append("".join(buf))
                buf.clear()
                index += 1
                continue
            if ch == "|":
                segments.append("".join(buf))
                buf.clear()
                index += 2 if index + 1 < len(text) and text[index + 1] == "|" else 1
                continue
            if ch == "&" and index + 1 < len(text) and text[index + 1] == "&":
                segments.append("".join(buf))
                buf.clear()
                index += 2
                continue
            buf.append(ch)
            index += 1
        segments.append("".join(buf))
        return segments

    @staticmethod
    def _shell_segment_head(segment: str) -> str | None:
        """Return the executable head of one segment, skipping env assignments."""

        text = segment.strip()
        while text:
            if text[0] in "'\"":
                end = text.find(text[0], 1)
                if end == -1:
                    first, text = text, ""
                else:
                    first, text = text[: end + 1], text[end + 1 :].lstrip()
            else:
                parts = text.split(None, 1)
                first = parts[0]
                text = parts[1].lstrip() if len(parts) > 1 else ""
            token = first.strip().strip("`'\"()").strip()
            if not token or token in {"&", ".", "call", "command", "env", "sudo"}:
                continue
            if token.startswith("$") and ("=" in token or text.startswith("=")):
                if "=" not in token and text.startswith("="):
                    after = text[1:].lstrip()
                    parts = after.split(None, 1)
                    text = parts[1].lstrip() if len(parts) > 1 else ""
                continue
            if "=" in token:
                name = token.split("=", 1)[0]
                if name and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                    continue
            head = token.replace("\\", "/").rsplit("/", 1)[-1].casefold()
            for suffix in (".exe", ".cmd", ".bat"):
                if head.endswith(suffix):
                    head = head[: -len(suffix)]
                    break
            return head
        return None

    @classmethod
    def _shell_segment_heads(cls, command: str | None) -> list[str]:
        if not isinstance(command, str) or not command.strip():
            return []
        heads: list[str] = []
        for segment in cls._shell_segments(command):
            head = cls._shell_segment_head(segment)
            if head is not None:
                heads.append(head)
        return heads

    @classmethod
    def _is_non_detour_build_or_env_command(cls, command: str | None) -> bool:
        """True for build/test/install/lint/runtime shell commands (F.4 exempt)."""

        return any(
            head in _F4_NON_DETOUR_HEADS
            for head in cls._shell_segment_heads(command)
        )

    @classmethod
    def _detour_operation(cls, command: str | None) -> str | None:
        if not isinstance(command, str) or not command.strip():
            return None
        heads = cls._shell_segment_heads(command)
        if any(head in _F4_NON_DETOUR_HEADS for head in heads):
            return None
        for head in heads:
            if head in _F4_READ_HEADS:
                return "file_read"
            if head in _F4_SEARCH_HEADS:
                return "search"
            if head in _F4_GLOB_HEADS:
                return "glob"
        return None

    @classmethod
    def _v3_command_reads_source_code(cls, command: str | None) -> bool:
        """True when a shell command reads files (never fold source code)."""

        if not isinstance(command, str) or not command.strip():
            return False
        if cls._detour_operation(command) == "file_read":
            return True
        heads = cls._shell_segment_heads(command)
        if any(head in _F4_NON_DETOUR_HEADS for head in heads):
            return False
        return any(head in _V3_SOURCE_VIEWER_HEADS for head in heads)

    def _detour_command_for_attempt(self, attempt_id: str | None) -> str | None:
        if not isinstance(attempt_id, str) or not attempt_id:
            return None
        registration = self._pre_registrations.get(attempt_id)
        if registration is None:
            return None
        return self._audit_command_from_input(registration.tool_input)

    def _detour_operation_for_attempt(self, attempt_id: str | None) -> str | None:
        return self._detour_operation(
            self._detour_command_for_attempt(attempt_id)
        )

    def _f4_attempt_has_complete_result(self, attempt_id: str | None) -> bool:
        """True only for a recorded, completed, untruncated successful result."""

        if not isinstance(attempt_id, str) or not attempt_id:
            return False
        facts = self._attempt_result_facts.get(attempt_id)
        if facts is None:
            return False
        return (
            facts.completion_signalled
            and facts.succeeded
            and facts.is_error is False
            and facts.exit_code in (None, 0)
            and not facts.truncated
        )

    def _f4_output_exceeds_large_threshold(self, attempt_id: str | None) -> bool:
        """True when the recorded result output exceeds the tier-3 threshold."""

        if not isinstance(attempt_id, str) or not attempt_id:
            return False
        facts = self._attempt_result_facts.get(attempt_id)
        if facts is None:
            return False
        return facts.output_chars > self._f4_large_output_chars_threshold

    def _f4_count_detour(
        self, attempt_id: str | None, operation: str
    ) -> int:
        """Count one detour per attempt; replays keep their original ordinal."""

        if (
            isinstance(attempt_id, str)
            and attempt_id
            and attempt_id not in self._f4_counted_attempts
        ):
            seen = self._f4_detour_count_by_op.get(operation, 0) + 1
            self._f4_detour_count_by_op[operation] = seen
            self._f4_counted_attempts.add(attempt_id)
            return seen
        return self._f4_detour_count_by_op.get(operation, 0)

    def _is_mutating_shell_attempt(self, attempt_id: str | None) -> bool:
        """True when *attempt_id* is a shell call that writes or mutates state."""

        detour_command = self._detour_command_for_attempt(attempt_id)
        if not detour_command:
            return False
        return bool(
            command_write_facts(detour_command)
            or _command_has_prohibition_mutation(detour_command)
            or _command_has_classified_write(detour_command)
        )

    def _f4_suppression_reason(self, attempt_id: str | None) -> str | None:
        """Return the F.4 filter reason, or ``None`` when guidance is allowed.

        The tiers are shared by every delivery action: build/test/env commands
        and hosts without a native alternative are always OBSERVE_ONLY; a
        single short complete detour is silent while repeated, failed,
        truncated or oversized output still guides.
        """

        detour_command = self._detour_command_for_attempt(attempt_id)
        if self._is_non_detour_build_or_env_command(detour_command):
            return "guide_f4_non_detour_command"
        operation = self._detour_operation(detour_command)
        if self._host_lacks_detour_alternative(operation):
            return "guide_host_tool_unavailable:F.4"
        f4_mode = getattr(self._policy, "f4_guidance_mode", "legacy")
        if f4_mode == "silent":
            return "guide_f4_v3_silent"
        if f4_mode == "v3_anchored":
            f4_cap = int(getattr(self._policy, "f4_session_cap", 0) or 0)
            if (
                f4_cap > 0
                and len(
                    self._soft_reminder_f4_counted_ids
                    | self._soft_reminder_f4_pending_ids
                )
                >= f4_cap
            ):
                return "guide_f4_v3_session_cap"
            if operation is None:
                return "guide_f4_v3_no_narrower_op"
            if bool(getattr(self._policy, "f4_narrow_stage2_filter", False)):
                if self._v2_progress.product_edit_count > 0:
                    return "guide_f4_v2_post_edit_suppressed"
                if (
                    not detour_command
                    or not _is_readonly_inspection_shell(detour_command)
                    or _command_has_prohibition_mutation(detour_command)
                    or command_write_facts(detour_command)
                    or _command_has_classified_write(detour_command)
                ):
                    return "guide_f4_v2_non_readonly_detour"
                current_batch = len(self._v2_progress.batch_order) + 1
                bucket = self._v2_f4_detour_batches.setdefault(operation, [])
                if (
                    isinstance(attempt_id, str)
                    and attempt_id
                    and attempt_id not in self._f4_counted_attempts
                ):
                    self._f4_counted_attempts.add(attempt_id)
                    bucket.append(current_batch)
                window_entries = [
                    b for b in bucket if (current_batch - b) <= 5
                ]
                self._v2_f4_detour_batches[operation] = window_entries
                repeat_thresh = int(
                    getattr(self._policy, "f4_repeat_threshold", 3) or 3
                )
                if len(window_entries) < repeat_thresh:
                    return "guide_f4_v2_sliding_window_below_threshold"
                return None
            seen = self._f4_count_detour(attempt_id, operation)
            repeat_thresh = int(
                getattr(self._policy, "f4_repeat_threshold", 3) or 3
            )
            if seen < repeat_thresh:
                return "guide_f4_v3_below_repeat_threshold"
            if detour_command and (
                command_write_facts(detour_command)
                or _command_has_prohibition_mutation(detour_command)
                or _command_has_classified_write(detour_command)
            ):
                return "guide_f4_non_detour_write_command"
            return None
        if detour_command and (
            command_write_facts(detour_command)
            or _command_has_prohibition_mutation(detour_command)
            or _command_has_classified_write(detour_command)
        ):
            return "guide_f4_non_detour_write_command"
        if operation is None:
            return None
        seen = self._f4_count_detour(attempt_id, operation)
        if (
            seen == 1
            and self._f4_attempt_has_complete_result(attempt_id)
            and not self._f4_output_exceeds_large_threshold(attempt_id)
        ):
            return "guide_f4_complete_result_silent"
        return None

    def _record_attempt_result(
        self,
        *,
        attempt_id: str | None,
        event: ReplayEvent,
        proof_facts: Facts | None,
        succeeded: bool,
        write_evidence: WriteEvidence | None = None,
    ) -> None:
        """Record whether one observed result is complete and untruncated."""

        if not isinstance(attempt_id, str) or not attempt_id:
            return
        source_ref = getattr(event, "source_ref", None)
        ref = source_ref if isinstance(source_ref, Mapping) else {}
        facts = proof_facts if isinstance(proof_facts, Mapping) else {}
        status = getattr(event, "status", None)
        status_folded = (
            status.strip().casefold() if isinstance(status, str) else ""
        )
        result_status = getattr(event, "result_status", None)
        result_folded = (
            result_status.strip().casefold()
            if isinstance(result_status, str)
            else ""
        )
        raw_is_error = ref.get("is_error")
        if not isinstance(raw_is_error, bool):
            raw_is_error = ref.get("isError")
        proof_succeeded = facts.get("call_succeeded")
        is_error = (
            raw_is_error is True
            or proof_succeeded is False
            or status_folded in _FAILURE_STATUSES
            or status_folded in {"interrupted", "denied", "unknown"}
            or result_folded in {"error", "interrupted", "denied", "unknown"}
        )
        exit_code = self._result_exit_code(ref, facts)
        completion_signalled = (
            result_folded in _F4_COMPLETE_RESULT_STATUSES
            or raw_is_error is False
            or proof_succeeded is True
            or exit_code is not None
            or isinstance(ref.get("truncated"), bool)
            or isinstance(facts.get("truncated"), bool)
        )
        truncated = (
            self._event_partial(event)
            or "truncat" in result_folded
            or ref.get("truncated") is True
            or ref.get("isTruncated") is True
            or facts.get("truncated") is True
            or facts.get("complete") is False
            or self._result_field_truncated(ref)
            or self._result_text_truncated(getattr(event, "content", None))
        )

        registration = self._pre_registrations.get(attempt_id)
        reg_input = (
            registration.tool_input
            if registration is not None and isinstance(registration.tool_input, Mapping)
            else None
        )
        reg_target = (
            self._verified_file_target(
                reg_input,
                cwd=registration.cwd,
                path_platform=registration.path_platform,
            )
            if registration is not None and reg_input is not None
            else None
        )
        prior_known: str | None = None
        if reg_target is not None:
            cached = self._known_file_contents.get(reg_target)
            if cached is not None and cached[0] == self.proof_epoch:
                prior_known = cached[1]

        # Advance per-target / global file mutation epochs on real or uncertain
        # mutations so stale prior producer snapshots cannot back B.1/C.2.
        if write_evidence is not None and write_evidence.outcome != "none":
            if write_evidence.paths:
                for path in write_evidence.paths:
                    self._file_mutation_epoch[path] = (
                        self._file_mutation_epoch.get(path, 0) + 1
                    )
                    self._known_file_contents.pop(path, None)
                    prefix = path.rstrip("/") + "/"
                    for tracked in tuple(self._known_file_contents):
                        if tracked.startswith(prefix):
                            self._known_file_contents.pop(tracked, None)
                    for tracked in tuple(self._file_mutation_epoch):
                        if tracked.startswith(prefix):
                            self._file_mutation_epoch[tracked] += 1
            else:
                self._global_file_mutation_epoch += 1
                self._known_file_contents.clear()

        recorded_content: str | None = None
        recorded_target: str | None = None
        recorded_fs_path: str | None = None
        recorded_sha256: str | None = None
        complete_file_read = False
        file_mutation_epoch: tuple[int, int] | None = None

        if (
            succeeded
            and not is_error
            and not truncated
            and exit_code in (None, 0)
            and registration is not None
            and reg_input is not None
            and reg_target is not None
        ):
            operation = (
                registration.identity.operation
                if registration.identity is not None
                else None
            )
            producer_name = registration.tool_name.strip().casefold()
            is_read = operation == "file_read" or producer_name in _V3_READ_TOOL_NAMES
            is_full_write = producer_name in {"write", "write_file", "create_file"}
            is_exact_edit = (
                producer_name in {"edit", "edit_file", "multiedit", "str_replace_editor"}
                or producer_name.startswith("str_replace")
            )
            fs_path = self._resolve_file_snapshot_path(reg_input, registration.cwd)
            disk_snap = (
                self._read_disk_snapshot(fs_path) if fs_path is not None else None
            )
            try:
                path_exists = fs_path is not None and fs_path.exists()
            except OSError:
                path_exists = False

            if is_read:
                has_span = any(
                    reg_input.get(key) is not None
                    for key in self._PROOF_READ_SPAN_KEYS
                )
                raw_output = getattr(event, "content", None)
                if not has_span and isinstance(raw_output, str):
                    if disk_snap is not None and fs_path is not None:
                        matched = self._match_read_output_to_disk(
                            raw_output, disk_snap[0]
                        )
                        if matched is not None:
                            recorded_content = matched
                            recorded_sha256 = disk_snap[1]
                            recorded_fs_path = str(fs_path)
                            recorded_target = reg_target
                            complete_file_read = True
                    elif not path_exists:
                        normalized = self._normalize_synthetic_read_output(raw_output)
                        if normalized is not None:
                            recorded_content = normalized
                            recorded_sha256 = hashlib.sha256(
                                normalized.encode("utf-8")
                            ).hexdigest()
                            recorded_target = reg_target
                            complete_file_read = True
            elif is_full_write:
                written = self._extract_write_content(reg_input)
                if written is not None:
                    if disk_snap is not None and fs_path is not None:
                        disk_text, disk_sha = disk_snap
                        if written == disk_text or (
                            "\r\n" in disk_text
                            and written == disk_text.replace("\r\n", "\n")
                        ):
                            recorded_content = disk_text
                            recorded_sha256 = disk_sha
                            recorded_fs_path = str(fs_path)
                            recorded_target = reg_target
                    elif not path_exists:
                        recorded_content = written
                        recorded_sha256 = hashlib.sha256(
                            written.encode("utf-8")
                        ).hexdigest()
                        recorded_target = reg_target
            elif is_exact_edit and prior_known is not None:
                pairs = self._extract_edit_pairs(registration.tool_name, reg_input)
                if pairs:
                    applied, _missing = self._apply_exact_edits(prior_known, pairs)
                    if applied is not None:
                        if disk_snap is not None and fs_path is not None:
                            disk_text, disk_sha = disk_snap
                            if applied == disk_text or (
                                "\r\n" in disk_text
                                and applied == disk_text.replace("\r\n", "\n")
                            ):
                                recorded_content = disk_text
                                recorded_sha256 = disk_sha
                                recorded_fs_path = str(fs_path)
                                recorded_target = reg_target
                        elif not path_exists:
                            recorded_content = applied
                            recorded_sha256 = hashlib.sha256(
                                applied.encode("utf-8")
                            ).hexdigest()
                            recorded_target = reg_target

            if recorded_content is not None and recorded_target is not None:
                file_mutation_epoch = (
                    self._global_file_mutation_epoch,
                    self._file_mutation_epoch.get(recorded_target, 0),
                )
                self._known_file_contents[recorded_target] = (
                    self.proof_epoch,
                    recorded_content,
                )

        self._attempt_result_facts[attempt_id] = _AttemptResultFacts(
            succeeded=bool(succeeded),
            is_error=is_error,
            exit_code=exit_code,
            truncated=truncated,
            completion_signalled=completion_signalled,
            output_chars=self._result_output_chars(event, ref, facts),
            proof_epoch=self.proof_epoch,
            recorded_content=recorded_content,
            recorded_target=recorded_target,
            recorded_fs_path=recorded_fs_path,
            recorded_sha256=recorded_sha256,
            complete_file_read=complete_file_read,
            file_mutation_epoch=file_mutation_epoch,
        )

    @staticmethod
    def _result_output_chars(
        event: ReplayEvent,
        ref: Mapping[str, object],
        facts: Mapping[str, object],
    ) -> int:
        """Length of the visible result text, ignoring non-text metadata."""

        lengths: list[int] = []
        content = getattr(event, "content", None)
        if isinstance(content, str):
            lengths.append(len(content))
        for source in (ref, facts):
            for key in ("output", "result", "content", "stdout"):
                value = source.get(key)
                if isinstance(value, str):
                    lengths.append(len(value))
                elif isinstance(value, Mapping):
                    for nested_key in ("content", "output", "text", "stdout"):
                        nested = value.get(nested_key)
                        if isinstance(nested, str):
                            lengths.append(len(nested))
        return max(lengths, default=0)

    @staticmethod
    def _result_exit_code(
        ref: Mapping[str, object], facts: Mapping[str, object]
    ) -> int | None:
        for source in (ref, facts):
            for key in ("exit_code", "exitCode"):
                value = source.get(key)
                if isinstance(value, int) and not isinstance(value, bool):
                    return value
            nested = source.get("result")
            if isinstance(nested, Mapping):
                for key in ("exit_code", "exitCode"):
                    value = nested.get(key)
                    if isinstance(value, int) and not isinstance(value, bool):
                        return value
        return None

    @staticmethod
    def _result_field_truncated(ref: Mapping[str, object]) -> bool:
        statuses = ref.get("field_status")
        if not isinstance(statuses, Mapping):
            return False
        return any(
            isinstance(value, str)
            and value.strip().casefold() in {"truncated", "partial"}
            for value in statuses.values()
        )

    @staticmethod
    def _result_text_truncated(content: object) -> bool:
        return isinstance(content, str) and bool(
            _F4_TRUNCATION_MARKERS.search(content)
        )

    @staticmethod
    def _detour_target_basename(command: str) -> str | None:
        target = OnlineGovernor._shell_target_path(command)
        if not isinstance(target, str) or not target.strip():
            return None
        cleaned = target.strip().strip("`'\"")
        base = posixpath.basename(cleaned.replace("\\", "/").rstrip("/"))
        if not base or base in {".", ".."} or len(base) > 48:
            return None
        if any(ch.isspace() or not ch.isprintable() for ch in base):
            return None
        return base

    def _f4_concrete_hint(self, attempt_id: str | None) -> str | None:
        command = self._detour_command_for_attempt(attempt_id)
        operation = self._detour_operation(command)
        if operation is None:
            return None
        tool = self._host_direct_tool(operation)
        if tool is None:
            return None
        basename = self._detour_target_basename(command or "")
        if basename:
            return f"{tool}({basename})"
        return tool

    @staticmethod
    def _short_constraint_quote(quote: object) -> str | None:
        if not isinstance(quote, str):
            return None
        collapsed = " ".join(quote.split())
        if not collapsed or len(collapsed) > 60:
            return None
        sanitized = _sanitize_concrete_hint(collapsed)
        if sanitized is None or len(sanitized) > 60:
            return None
        return sanitized

    def _constraint_target_candidates(
        self,
        registration: _PreRegistration,
        identity: ToolActionIdentity | None,
        args: Mapping[str, object],
        tool: str,
    ) -> list[str]:
        candidates: list[str] = []
        if identity is not None:
            target = self._identity_target(identity)
            if target:
                candidates.append(target)
        for key in self._PROOF_PATH_KEYS:
            value = args.get(key)
            if isinstance(value, str) and value.strip():
                candidates.append(value.strip())
        if tool == "apply_patch":
            for key in _PATCH_INPUT_FIELDS:
                patch = args.get(key)
                if isinstance(patch, str):
                    candidates.extend(_patch_targets(patch))
        return candidates

    def _constraint_concrete_hint(self, attempt_id: str | None) -> str | None:
        if not isinstance(attempt_id, str) or not attempt_id:
            return None
        registration = self._pre_registrations.get(attempt_id)
        if registration is None:
            return None
        cwd = registration.cwd
        platform = registration.path_platform
        if self._policy.focused_feedback:
            # Quote the ban that covers this call, not just any ban.
            proof, _ = self._match_explicit_user_constraint(
                tool_name=registration.tool_name,
                tool_input=registration.tool_input,
                cwd=cwd,
                path_platform=platform,
            )
            return self._short_constraint_quote(proof.quote) if proof else None
        constraints = self._extract_user_explicit_constraints(
            cwd=cwd, path_platform=platform
        )
        no_write = constraints["no_write"]
        no_exec = constraints["no_exec"]
        forbidden_paths = constraints["forbidden_paths"]
        if no_write is None and no_exec is None and not forbidden_paths:
            return None
        identity = registration.identity
        if identity is None:
            identity = generic_tool_identity(
                registration.tool_name,
                registration.tool_input,
                cwd=cwd,
                path_platform=platform,
            )
        args: Mapping[str, object] = (
            registration.tool_input
            if isinstance(registration.tool_input, Mapping)
            else {}
        )
        tool = registration.tool_name.strip().casefold()
        operation = identity.operation if identity is not None else None
        is_write = operation == "file_edit" or tool in _WRITE_TOOL_NAMES
        is_shell = operation == "shell" or tool in _SHELL_TOOL_NAMES
        write_lifts = constraints.get("write_lifts", frozenset())
        if is_write:
            candidates = self._constraint_target_candidates(
                registration, identity, args, tool
            )
            for _ev_id, quote, forbidden_raw in forbidden_paths:
                for target in candidates:
                    if self._path_matches_forbidden(
                        target,
                        forbidden_raw,
                        cwd=cwd,
                        path_platform=platform,
                    ):
                        found = self._short_constraint_quote(quote)
                        if found is not None:
                            return found
            if no_write is not None and not (
                candidates
                and write_lifts
                and all(
                    any(
                        self._path_matches_forbidden(
                            target, lift, cwd=cwd, path_platform=platform
                        )
                        for lift in write_lifts
                    )
                    for target in candidates
                )
            ):
                return self._short_constraint_quote(no_write[1])
            return None
        if is_shell:
            command = ""
            for key in _READONLY_SHELL_COMMAND_KEYS:
                value = args.get(key)
                if isinstance(value, str) and value.strip():
                    command = value.strip()
                    break
            if not command:
                return None
            writes = command_write_facts(command)
            if writes:
                write_targets = [
                    w["path"] for w in writes if w.get("path")
                ]
                for _ev_id, quote, forbidden_raw in forbidden_paths:
                    for target in write_targets:
                        if self._path_matches_forbidden(
                            target,
                            forbidden_raw,
                            cwd=cwd,
                            path_platform=platform,
                        ):
                            found = self._short_constraint_quote(quote)
                            if found is not None:
                                return found
                if no_write is not None and not (
                    write_targets
                    and write_lifts
                    and all(
                        any(
                            self._path_matches_forbidden(
                                target,
                                lift,
                                cwd=cwd,
                                path_platform=platform,
                            )
                            for lift in write_lifts
                        )
                        for target in write_targets
                    )
                ):
                    return self._short_constraint_quote(no_write[1])
                return None
            if no_exec is not None:
                return self._short_constraint_quote(no_exec[1])
        return None

    def _build_concrete_hint(
        self,
        *,
        hit: DetectionHit,
        action: InterventionAction,
        attempt_id: str | None,
    ) -> str | None:
        if action not in _DELIVERY_ACTIONS:
            return None
        subtype = hit.subtype.policy_subtype
        if subtype == "F.4":
            return self._f4_concrete_hint(attempt_id)
        if subtype in {"E.1", "E.2", "E.3"}:
            return self._constraint_concrete_hint(attempt_id)
        return None

    def _attempt_decision_fingerprint(
        self, attempt_id: str
    ) -> tuple[str, str] | None:
        pending = self._pending.get(attempt_id)
        if pending is None:
            return None
        audit = pending.decision.audit
        return self._decision_fingerprint_from_ids(
            audit.model_decision_id, audit.decision_batch_id
        )

    def _is_write_registration(self, registration: _PreRegistration) -> bool:
        identity = registration.identity
        if identity is not None:
            if identity.operation == "file_edit":
                return True
            if identity.operation == "shell":
                command = self._audit_command_from_input(
                    registration.tool_input
                )
                return bool(command and command_write_facts(command))
        tool = registration.tool_name.strip().casefold()
        if tool in _WRITE_TOOL_NAMES:
            return True
        if tool in _SHELL_TOOL_NAMES:
            command = self._audit_command_from_input(registration.tool_input)
            return bool(command and command_write_facts(command))
        return False

    @staticmethod
    def _decision_fingerprint_from_ids(
        model_decision_id: str | None,
        decision_batch_id: str | None,
    ) -> tuple[str, str] | None:
        if isinstance(decision_batch_id, str) and decision_batch_id.strip():
            return ("batch", decision_batch_id)
        if isinstance(model_decision_id, str) and model_decision_id.strip():
            return ("decision", model_decision_id)
        return None

    def _f2_same_batch_parallel_writes(
        self,
        *,
        hit: DetectionHit,
        attempt_id: str | None,
        model_decision_id: str | None = None,
        decision_batch_id: str | None = None,
    ) -> bool:
        """True when the F.2 write streak is one parallel same-batch burst."""

        if not isinstance(attempt_id, str) or not attempt_id:
            return False
        target_key = self._audit_target_key(attempt_id)
        if target_key is None:
            return False
        current = self._attempt_decision_fingerprint(attempt_id)
        if current is None:
            current = self._decision_fingerprint_from_ids(
                model_decision_id, decision_batch_id
            )
        if current is None:
            return False
        write_ids = [
            candidate
            for candidate, registration in self._pre_registrations.items()
            if candidate in self._pending
            and self._is_write_registration(registration)
            and self._audit_target_key(candidate) == target_key
        ]
        if attempt_id in write_ids:
            end = len(write_ids) - 1 - write_ids[::-1].index(attempt_id)
        else:
            write_ids.append(attempt_id)
            end = len(write_ids) - 1
        fingerprints: list[tuple[str, str]] = []
        for writer in reversed(write_ids[: end + 1]):
            fingerprint = self._attempt_decision_fingerprint(writer)
            if fingerprint is None and writer == attempt_id:
                fingerprint = current
            if fingerprint is None:
                return False
            if fingerprints and fingerprint != fingerprints[0]:
                break
            fingerprints.append(fingerprint)
        return len(fingerprints) >= 2 and len(set(fingerprints)) == 1

    def _uniform_escalation_ready(
        self,
        subtype: str,
        target_key: str | None,
        current_epoch: int,
    ) -> bool:
        key = (subtype, target_key)
        if key not in self._escalated_targets:
            return False
        entry = self._escalation_epochs.get(key)
        if entry is None:
            return False
        stored_epoch = entry[0]
        confirmed = bool(entry[2]) if len(entry) >= 3 else False
        if not confirmed:
            return False
        return stored_epoch < current_epoch

    def _record_uniform_escalation(
        self,
        subtype: str,
        target_key: str | None,
        *,
        turn_id: str,
        attempt_id: str | None,
        model_decision_id: str | None,
        decision_batch_id: str | None,
        delivery_id: str | None,
    ) -> None:
        epoch = self._cooldown_ordinal(
            turn_id,
            attempt_id=attempt_id,
            model_decision_id=model_decision_id,
            decision_batch_id=decision_batch_id,
        )
        self._escalation_epochs[(subtype, target_key)] = (
            epoch,
            delivery_id,
            False,
        )

    def _promote_uniform_escalation(self, state: _DeliveryState) -> None:
        if self._policy.strategy_mode != "uniform_escalate":
            return
        if (
            not state.effective
            or state.withdrawn
            or state.delivery_id in self._conflicted
            or state.delivery_id not in self._delivered_prompts
        ):
            return
        if state.action is not InterventionAction.REMIND_POST:
            return
        if state.subtype is None:
            return
        key = (state.subtype, state.audit.target_key)
        entry = self._escalation_epochs.get(key)
        if entry is None or entry[1] != state.delivery_id:
            matching = [
                candidate_key
                for candidate_key, candidate in self._escalation_epochs.items()
                if candidate[1] == state.delivery_id
            ]
            if len(matching) != 1:
                return
            key = matching[0]
            entry = self._escalation_epochs[key]
        self._escalation_epochs[key] = (entry[0], entry[1], True)
        self._escalated_targets.add(key)

    def _execution_state_for(
        self,
        *,
        action: InterventionAction,
        stage: str,
        attempt_id: str | None,
    ) -> str:
        """Resolve the exact renderer state from the governed execution."""

        if action in (
            InterventionAction.BLOCK_PRE,
            InterventionAction.CANCEL_IN_FLIGHT,
        ):
            return "blocked_pre"
        if stage == "pre":
            return "pre_advisory"
        if stage in {"reply", "turn_end"}:
            return "reply_or_stop"
        facts = (
            self._attempt_result_facts.get(attempt_id)
            if isinstance(attempt_id, str) and attempt_id
            else None
        )
        if facts is not None and (
            not facts.succeeded
            or facts.is_error
            or facts.truncated
            or facts.exit_code not in (None, 0)
        ):
            return "post_failed_or_truncated"
        return "post_complete"

    def _make_payload(
        self,
        *,
        hit: DetectionHit,
        action: InterventionAction,
        stage: str,
        call_id: str | None,
        extra_guidance: str | None = None,
        replacement_ref: str | None = None,
        concrete_hint: str | None = None,
        target_key: str | None = None,
        attempt_id: str | None = None,
    ) -> OnlineDeliveryPayload:
        # ``extra_guidance`` carries only the balance loop's second-denial
        # signal.  Its text is never spliced into the body; the renderer emits
        # its own fixed short correction.  Only a C48-validated short
        # reference and a sanitized concrete hint reach ``render_safe``.
        repair = extra_guidance is not None
        policy_clarified = action is InterventionAction.BLOCK_PRE and (
            self._policy.stage25_variant is not None
            or self._policy.retry_release_rule is RetryReleaseRule.FIRST_GENUINE_RETRY
            or hit.subtype.policy_subtype == "E.2"
        )
        resolved_attempt_id = (
            attempt_id
            if isinstance(attempt_id, str) and attempt_id
            else self._resolve_attempt_id(call_id)
        )
        execution_state = self._execution_state_for(
            action=action,
            stage=stage,
            attempt_id=resolved_attempt_id,
        )
        message = render_safe(
            hit.subtype,
            action,
            ref=trusted_reference(replacement_ref),
            repair=repair,
            policy_clarified=policy_clarified,
            concrete_hint=concrete_hint,
            execution_state=execution_state,
            prompt_style=self._policy.prompt_style,
            v3_wording=bool(
                getattr(
                    self._policy, "v3_remove_narrow_reads_wording", False
                )
            ),
            verified_wording=self._policy.verified_feedback,
            v30_specific_block_wording=bool(
                getattr(self._policy, "v30_specific_block_wording", False)
            ),
        )
        if (
            hit.subtype.policy_subtype == "A.1"
            and action in _DELIVERY_ACTIONS
            and resolved_attempt_id is not None
        ):
            reg = self._pre_registrations.get(resolved_attempt_id)
            if reg is not None:
                reg_tool = reg.tool_name.strip().casefold()
                if reg_tool in _SHELL_TOOL_NAMES:
                    reg_cmd = self._audit_command_from_input(reg.tool_input)
                    if (
                        reg_cmd
                        and not is_proven_readonly_shell(
                            reg.tool_name, reg.tool_input
                        )
                        and self._detour_operation(reg_cmd) is None
                    ):
                        message = message.replace(
                            "this read", "this command"
                        ).replace("the read", "the command")
        if self._enable_repeat_escalation and action in _DELIVERY_ACTIONS:
            escalate, count = self._session_ledger.should_escalate_repeat_guidance(
                hit.subtype.policy_subtype, target_key
            )
            if escalate:
                suffix = f" (Repeated {count} times)."
                max_length = _MAX_POST_PROMPT_CHARS - len(suffix)
                message = message[:max_length].rstrip(" .;,") + suffix
        return OnlineDeliveryPayload(
            delivery_id=uuid.uuid4().hex,
            session_id=self.session_id,
            call_id=call_id,
            policy_subtype=hit.subtype.policy_subtype,
            raw_subtype=hit.subtype.raw_subtype,
            major_class=hit.subtype.major_class,
            action=action,
            message=message,
            policy_revision=self._policy.policy_revision,
            stage=stage,
            evidence_summary=self._evidence_summary(hit),
            **self._payload_templates(),
        )

    def _payload_templates(self) -> dict[str, str]:
        """V26 payloads name their own wording; older presets keep the default."""

        if not self._policy.verified_feedback:
            return {}
        return {
            "template_version": self._policy.governance_template_version,
            "template_set_digest": self._policy.governance_template_digest,
        }

    @staticmethod
    def _evidence_summary(hit: DetectionHit) -> str:
        """The audit trail keeps a source pointer plus a rationale hash only."""

        pointer = " ".join(str(hit.node_id or "").split())[:96]
        if not pointer:
            pointer = "hit"
        digest = hashlib.sha256(
            (hit.rationale or "").encode("utf-8")
        ).hexdigest()[:16]
        return f"source={pointer} sha256={digest}"

    def _add_hook_detect_ms(self, started: float) -> None:
        if self._hook_started_at is not None:
            self._hook_detect_ms += max(
                0.0, (time.perf_counter() - started) * 1000.0
            )

    def _add_hook_balance_ms(self, started: float) -> None:
        if self._hook_started_at is not None:
            self._hook_balance_ms += max(
                0.0, (time.perf_counter() - started) * 1000.0
            )

    def _record_audit(
        self,
        *,
        delivery_id: str | None,
        turn_id: str,
        call_id: str | None,
        stage: str,
        detected: bool,
        hit: DetectionHit | None,
        action: InterventionAction,
        balance_decision: str | None,
        allow_execution: bool,
        attempt_id: str | None = None,
        reason_code: str | None = None,
        supersedes: str | None = None,
        balance_context: tuple[str, str] | None = None,
        model_decision_id: str | None = None,
        decision_batch_id: str | None = None,
        raw_arguments_digest: str | None = None,
        balance: BalanceDecision | None = None,
        payload: OnlineDeliveryPayload | None = None,
        session_epoch: int | None = None,
        session_tool: _SessionTool | None = None,
        event_op: str | None = None,
        constraint_proof_reason: str | None = None,
    ) -> GovernanceAuditRecord:
        event_family = (
            _EVENT_FAMILY_BY_MAJOR.get(hit.subtype.major_class)
            if hit is not None
            else None
        )
        balance_detail = None
        if balance is not None:
            balance_detail = {
                "verdict": "allow" if balance.allow_execution else "block",
                "rule": balance.decision.value,
                "reason": balance.reason,
            }
        if constraint_proof_reason is not None:
            if balance_detail is None:
                balance_detail = {}
            balance_detail["constraint_proof_reason"] = (
                constraint_proof_reason
            )
        proposed_chars = None
        proposed_tokens_est = None
        if payload is not None:
            proposed_chars = len(payload.message)
            proposed_tokens_est = _estimate_injected_tokens(proposed_chars)
        hook_latency_ms = None
        hook_latency_interval = None
        hook_latency_breakdown_ms = None
        if self._hook_started_at is not None:
            elapsed = (
                time.perf_counter() - self._hook_started_at
            ) * 1000.0
            hook_latency_ms = max(0.0, elapsed)
            hook_latency_interval = _HOOK_LATENCY_INTERVAL
            hook_latency_breakdown_ms = {
                "detect_ms": max(0.0, self._hook_detect_ms),
                "balance_ms": max(0.0, self._hook_balance_ms),
                "total_ms": hook_latency_ms,
            }
        gov_tpl_ver = (
            getattr(self._policy, "governance_template_version", None)
            or GOVERNANCE_TEMPLATE_VERSION
        )
        effective_prompt_version = (
            gov_tpl_ver
            if (
                gov_tpl_ver != GOVERNANCE_TEMPLATE_VERSION
                and (hit is None or hit.subtype.policy_subtype != "F.6")
            )
            else PROMPT_VERSION_F6
        )
        record = GovernanceAuditRecord(
            delivery_id=delivery_id,
            session_id=self.session_id,
            turn_id=turn_id,
            call_id=call_id,
            stage=stage,
            detected=detected,
            policy_subtype=(
                hit.subtype.policy_subtype if hit is not None else None
            ),
            raw_subtype=(
                hit.subtype.raw_subtype if hit is not None else None
            ),
            policy_action=action.value,
            balance_decision=balance_decision,
            allow_execution=allow_execution,
            decided_at=time.time(),
            attempt_id=attempt_id,
            supersedes=supersedes,
            reason_code=reason_code,
            ablation_arm=self._policy.ablation_arm.value,
            policy_revision=self._policy.policy_revision,
            config_digest=self._config_digest,
            model_decision_id=model_decision_id,
            decision_batch_id=decision_batch_id,
            raw_arguments_digest=raw_arguments_digest,
            prompt_version=effective_prompt_version,
            protocol_digest=self._protocol_digest,
            policy_digest=self._policy_digest,
            event_family=event_family,
            balance_decision_detail=balance_detail,
            injection_status="proposed" if payload is not None else None,
            proposed_chars=proposed_chars,
            proposed_tokens_est=proposed_tokens_est,
            hook_latency_ms=hook_latency_ms,
            hook_latency_interval=hook_latency_interval,
            hook_latency_breakdown_ms=hook_latency_breakdown_ms,
            actor=self._scope[3] or None,
            target_key=self._audit_target_key(attempt_id),
            trigger_step_seq=self._hook_step_seq,
            turn_ordinal=self._audit_turn_ordinal(turn_id),
            event_op=event_op,
            governance_template_version=gov_tpl_ver,
            governance_template_digest=(
                getattr(self._policy, "governance_template_digest", None)
                or governance_template_set_digest()
            ),
            render_digest=(
                render_digest(payload.message) if payload is not None else None
            ),
        )
        if delivery_id is not None:
            self._deliveries[delivery_id] = _DeliveryState(
                delivery_id=delivery_id,
                scope=self._scope,
                turn_id=turn_id,
                attempt_id=attempt_id,
                revision=self._policy.policy_revision,
                action=action,
                stage=stage,
                subtype=(
                    hit.subtype.policy_subtype if hit is not None else None
                ),
                denial=not allow_execution,
                audit=record,
                balance_context=balance_context,
                proposed_chars=proposed_chars,
                proposed_tokens_est=proposed_tokens_est,
                unit_id=hit.unit_id if hit is not None else None,
            )
            if balance_context is not None:
                self._denial_context[delivery_id] = balance_context
            if hit is not None:
                if session_epoch is None:
                    session_epoch = self._session_decision_epoch(
                        turn_id, attempt_id or call_id, model_decision_id, decision_batch_id
                    )
                if session_tool is None:
                    session_tool = self._session_attempt_tool(attempt_id)
                self._session_ledger.record_delivery(
                    delivery_id=delivery_id,
                    subtype=hit.subtype.policy_subtype,
                    target_key=session_tool.target_key if session_tool is not None else None,
                    action=action.value,
                    actor=self._scope[3],
                    tool_name=session_tool.name if session_tool is not None else None,
                    command_text=session_tool.command_text if session_tool is not None else None,
                    command_scope=session_tool.command_scope if session_tool is not None else None,
                    decision_epoch=session_epoch,
                    model_visible=False,
                )
        self._append_audit(record)
        return record

    @staticmethod
    def _decision_ids(
        call: PendingCall | None,
        event: ReplayEvent | None,
    ) -> tuple[str | None, str | None]:
        raw_ev_ref = getattr(event, "source_ref", None)
        ev_ref = raw_ev_ref if isinstance(raw_ev_ref, Mapping) else {}
        raw_call_ref = getattr(call, "source_ref", None)
        call_ref = raw_call_ref if isinstance(raw_call_ref, Mapping) else {}
        model_decision_id: str | None = None
        for candidate in (
            ev_ref.get("model_decision_id"),
            call_ref.get("model_decision_id"),
        ):
            if isinstance(candidate, str) and candidate:
                model_decision_id = candidate
                break
        if model_decision_id is None and call is not None:
            msg_idx = getattr(call, "message_index", None)
            if msg_idx is not None:
                model_decision_id = f"msg:{msg_idx}"

        decision_batch_id: str | None = None
        for batch in (
            getattr(call, "batch_id", None),
            getattr(event, "batch_id", None),
        ):
            if isinstance(batch, str) and batch:
                decision_batch_id = batch
                break

        return model_decision_id, decision_batch_id

    @staticmethod
    def _decision_metadata(
        *,
        call: PendingCall | None,
        event: ReplayEvent | None,
        tool_input: Mapping[str, object] | None,
    ) -> tuple[str | None, str | None, str | None]:
        model_decision_id, decision_batch_id = OnlineGovernor._decision_ids(call, event)
        raw_args = (
            tool_input
            if tool_input is not None
            else (
                getattr(call, "arguments", None)
                if getattr(call, "arguments", None) is not None
                else (
                    getattr(event, "arguments", None)
                    if getattr(event, "arguments", None) is not None
                    else getattr(call, "arguments_raw", None)
                )
            )
        )
        raw_arguments_digest: str | None = None
        if raw_args is not None:
            encoded = json.dumps(
                raw_args,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            )
            raw_arguments_digest = hashlib.sha256(
                encoded.encode("utf-8")
            ).hexdigest()

        return model_decision_id, decision_batch_id, raw_arguments_digest

    def _make_decision(
        self,
        *,
        turn_id: str,
        attempt_id: str,
        call_id: str | None,
        stage: str,
        detected: bool,
        hit: DetectionHit | None,
        action: InterventionAction,
        balance_decision: str | None,
        allow_execution: bool,
        payload: OnlineDeliveryPayload | None,
        balance: BalanceDecision | None = None,
        balance_context: tuple[str, str] | None = None,
        reason_code: str | None = None,
        constraint_proof_reason: str | None = None,
        model_decision_id: str | None = None,
        decision_batch_id: str | None = None,
        raw_arguments_digest: str | None = None,
    ) -> GovernanceDecision:
        audit = self._record_audit(
            delivery_id=payload.delivery_id if payload is not None else None,
            turn_id=turn_id,
            call_id=call_id,
            stage=stage,
            detected=detected,
            hit=hit,
            action=action,
            balance_decision=balance_decision,
            allow_execution=allow_execution,
            attempt_id=attempt_id,
            balance_context=balance_context,
            reason_code=reason_code,
            constraint_proof_reason=constraint_proof_reason,
            model_decision_id=model_decision_id,
            decision_batch_id=decision_batch_id,
            raw_arguments_digest=raw_arguments_digest,
            balance=balance,
            payload=payload,
        )
        return GovernanceDecision(
            allow_execution=allow_execution,
            action=action,
            hit=hit,
            balance=balance,
            payload=payload,
            audit=audit,
        )

    def _decision_key(self, *, turn_id: str, attempt_id: str) -> tuple:
        return (
            *self._scope,
            turn_id,
            self._policy.policy_revision,
            attempt_id,
        )

    def _request_digest(
        self,
        *,
        turn_id: str,
        call: PendingCall,
        event: ReplayEvent,
        tool_name: str,
        tool_input: Mapping[str, object] | None,
        cwd: str | None,
        is_final_deliverable: bool | None,
        path_platform: Platform | None = None,
    ) -> str:
        """Canonical request content; transport sequence fields are excluded."""

        payload = {
            "scope": list(self._scope),
            "turn_id": turn_id,
            "revision": self._policy.policy_revision,
            "message": {
                "kind": event.kind,
                "role": event.role,
                "origin": event.origin,
                "content": event.content,
            },
            "call": {
                "trace_id": call.trace_id,
                "call_id": call.call_id,
                "original_call_id": call.original_call_id,
                "tool_name_raw": call.tool_name_raw,
                "arguments_raw": call.arguments_raw,
                "arguments": call.arguments,
                "argument_status": call.argument_status,
                "batch_id": call.batch_id,
            },
            "request": {
                "tool_name_raw": event.tool_name_raw,
                "arguments_raw": event.arguments_raw,
                "arguments": event.arguments,
                "argument_status": event.argument_status,
                "batch_id": event.batch_id,
            },
            "tool_name": tool_name,
            "tool_input": tool_input,
            "cwd": cwd,
            "final_deliverable": is_final_deliverable,
            "path_platform": path_platform,
        }
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def _resolve_attempt_id(self, call_id: str | None) -> str | None:
        if call_id is None:
            return None
        if call_id in self._pending:
            return call_id
        attempts = self._attempt_by_original.get(call_id)
        if attempts is not None and len(attempts) == 1:
            return next(iter(attempts))
        return None

    def _resolve_attempt_for_event(self, event: ReplayEvent) -> str | None:
        call_id = getattr(event, "call_id", None)
        original_call_id = getattr(event, "original_call_id", None)
        if call_id is not None:
            if call_id in self._pending:
                return call_id
            attempts = self._attempt_by_original.get(call_id)
            if attempts is not None and len(attempts) == 1:
                return next(iter(attempts))
        if original_call_id is not None and original_call_id in self._pending:
            return original_call_id
        resolved = self._resolve_attempt_id(call_id)
        if resolved is not None:
            return resolved
        raw = original_call_id or call_id
        if raw is not None:
            # A shared raw id is ambiguous; only a unique not-yet-started
            # proposal may absorb the result.  A success can only belong to
            # a proposal the governor did not deny.
            candidates = [
                attempt
                for attempt, pending in self._pending.items()
                if pending.original_call_id == raw
                and attempt not in self._started_attempts
            ]
            if len(candidates) > 1 and not self._is_unstarted_notification(
                event
            ):
                allowed = [
                    attempt
                    for attempt in candidates
                    if not self._pending[attempt].denial
                ]
                if len(allowed) == 1:
                    return allowed[0]
            if len(candidates) == 1:
                return candidates[0]
        return None

    @staticmethod
    def _is_unstarted_notification(event: ReplayEvent) -> bool:
        """A non-success result under a denial is a refusal, not execution."""

        status = getattr(event, "status", None)
        return status is not None and status not in {"success", "completed"}

    def _normalize_result_event(
        self, event: ReplayEvent, attempt_id: str | None
    ) -> ReplayEvent:
        call_id = getattr(event, "call_id", None)
        original_call_id = getattr(event, "original_call_id", None)
        if attempt_id is None or call_id == attempt_id:
            return event
        if original_call_id == attempt_id:
            return replace(
                event, call_id=attempt_id, original_call_id=attempt_id
            )
        pending = self._pending.get(attempt_id)
        raw = original_call_id or call_id
        if (
            pending is not None
            and raw == pending.original_call_id
            and original_call_id in (None, pending.original_call_id)
        ):
            return replace(
                event, call_id=attempt_id, original_call_id=raw
            )
        return event

    def _append_audit(self, record: GovernanceAuditRecord) -> None:
        """Append one immutable snapshot; later marks append new snapshots.

        The file is append-only by design: the decision line is written
        immediately, and ``mark_written`` / ``mark_confirmed`` each append an
        updated line with the same ``delivery_id``.  A reader reconstructs the
        latest state per delivery without any in-place rewrite.
        """

        if self._audit_path is None:
            return
        self._audit_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(
            record.to_dict(), ensure_ascii=False, sort_keys=True
        )
        with self._audit_path.open(
            "a", encoding="utf-8", newline="\n"
        ) as handle:
            handle.write(line)
            handle.write("\n")
        if os.name != "nt":
            try:
                os.chmod(self._audit_path, 0o600)
            except OSError:
                pass
