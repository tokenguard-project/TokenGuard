"""Unified online detection session over one ordered trace.

The offline detector answers two questions at two different times: a
request-time prediction for each tool call and an after-completion judgment
over the whole graph.  An online host needs the same decisions *as events
arrive*, without a second replay state and without letting a denied call leak
into the persistent graph.

This module keeps exactly one :class:`DirectAgentGraphBuilder` per session and
drives the existing detector layers over it:

* ``predict_pre_tool`` projects a pending call on the observed prefix and calls
  ``RQ1Detector.predict``; it never observes the call itself.
* ``commit_tool_call`` / ``on_post_tool_result`` / ``on_assistant_reply`` /
  ``on_lifecycle_event`` observe real events exactly once.  A call denied
  before it started is recorded but never observed, so its denied receipt can
  neither fake a failed execution nor invalidate later read evidence.
* Post-tool and turn-end detection is incremental and deliberately
  non-monotonic: a unit reported as F.2 can later be re-attributed to B.1, and
  an F.3 candidate can be revoked once a second dispatch appears in the turn.
  Callers receive those deltas instead of a repeated full snapshot.

The session performs no I/O of its own.  Any model access goes through the
``RQ1Detector`` / ``f6_verifier`` supplied by the caller and is gated by the
ablation policy before the first request is made.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import json
import posixpath
import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from src.engine.balance.live_repeat_command import classify_command_side_effect
from src.engine.detection.redundancy.chain import extract_chain
from src.engine.detection.redundancy.completion_detection import (
    CompletionJudgment,
    judge_completed_graph,
)
from src.engine.detection.redundancy.e_scope import e_scope_class
from src.engine.detection.redundancy.ineff_rules import (
    INEFF_DETECTOR_ORDER,
    compute_ineff_verdicts,
)
from src.engine.detection.redundancy.ineff_semantic_verifier import (
    PROMPT_VERSION_F6,
    SemanticResult,
    make_candidate_verifier,
    verify_reply,
)
from src.engine.detection.redundancy.intent import (
    _checklist_key,
    _checklist_messages,
    _record_entry_list,
    _records_key,
    build_intent_model,
)
from src.engine.detection.redundancy.judge import (
    IntentJudge,
    RedundancyVerdict,
    online_diagnostic_scope,
)
from src.engine.detection.redundancy.kinds import (
    INTENT_BEYOND,
    INTENT_REPLY_ONLY,
    INTENT_VIOLATION,
)
from src.engine.detection.redundancy.online_decision_cache import (
    CachedOnlineDecision,
    OnlineDecisionCache,
    OnlineDecisionCacheKey,
)
from src.engine.detection.redundancy.online_policy import (
    ACTIVE_SUBTYPES,
    AblationArm,
    BehaviorMajorClass,
    NormalizedSubtype,
    OnlinePolicyConfig,
    _is_excluded_token,
    normalize_hit_to_subtype,
)
from src.engine.detection.redundancy.pipeline import (
    PreparedCandidate,
    resolve_prepared_candidates,
)
from src.engine.detection.redundancy.provider_runtime import (
    DetectorPrediction,
    _RecordingProvider,
)
from src.engine.detection.redundancy.recall import Candidate
from src.engine.detection.redundancy.request_detection import (
    RQ1_POST_DETECTORS,
    RQ1Detector,
)
from src.engine.detection.redundancy.structural_facts import (
    DETECTOR_ORDER,
    compute_structural_facts,
)
from src.engine.modeling.graph.direct_agent import (
    DirectAgentGraphBuilder,
    DirectGraphContext,
)
from src.engine.modeling.graph.edges import CausalGraph
from src.engine.modeling.graph.queries import GraphIndex
from src.engine.modeling.metrics.rq4_accounting import StepTimingRecord
from src.engine.modeling.observation.records import PendingCall, ReplayEvent
from src.engine.semantics.shell_effects import command_write_facts
from src.engine.semantics.shell_words import online_parse_cache

if TYPE_CHECKING:
    from src.engine.detection.redundancy.online_runtime import SemanticRuntime

Stage = Literal["pre", "post", "reply", "turn_end", "finalize"]

# Post-tool recomputation owns every graph fact it can produce.  E (intent
# drift) is not in this set: it is a reply-time judgment, never a tool-result
# fact.  A.2 and F.5 are offline-only types, so no policy switch may bring
# them online.
_POST_SCOPE_SUBTYPES = frozenset({
    "A.1", "B.1", "C.1", "C.2", "D.1", "F.1", "F.2", "F.4",
})
# The two excluded producers are never scheduled: ``enable_f5_online`` is a
# deprecated compatibility knob and reuse_missed/A.2 was never online.
_EXCLUDED_ONLINE_DETECTORS = frozenset({"reuse_missed", "ask_findable"})
_POST_INEFF_DETECTORS = ("detour", "overfetch", "oversplit")
# Finalize keeps the full detector order minus the excluded producers.
_INEFF_ACTIVE_DETECTORS = tuple(
    name for name in INEFF_DETECTOR_ORDER if name not in _EXCLUDED_ONLINE_DETECTORS
)
_TURN_END_SCOPE_SUBTYPES = frozenset({"F.3"})
_REPLY_SCOPE_SUBTYPES = frozenset({"F.6"})
# The three intent-drift codes stay separate.  A reply-time E judgment is a
# model observation, like F.6, but the two columns are recorded independently.
_REPLY_INTENT_SCOPE_SUBTYPES = frozenset({"E.1", "E.2", "E.3"})
_E_KINDS = frozenset({INTENT_BEYOND, INTENT_VIOLATION, INTENT_REPLY_ONLY})
_DETECTOR_PRIORITY = {name: index for index, name in enumerate(DETECTOR_ORDER)}
# Versioned kind -> the DETECTOR_ORDER producer that emits it.  Only registered
# versions appear here: an unknown version such as ``blind_retry:v2`` must not
# inherit a producer by stripping its suffix.  Kinds without a producer rank
# last instead of guessing one.
_DETECTOR_PRODUCER_BY_KIND = {
    "repetition_read:v1": "repetition_read",
    "blind_retry:v1": "blind_retry",
    "idle_loop:v1": "idle_loop",
    "zero_info_undo:v1": "zero_info_undo",
    "verification_gap:v1": "verification_gap",
    "zero_info_repeat:v1": "zero_info_repeat",
    "web_repeat:v1": "web_repeat",
    "contract_violation:v1": "contract_violation",
    "contract_violation_stale:v1": "contract_violation",
    "contract_violation_same_premise:v1": "contract_violation",
    "replace_mismatch:v1": "replace_mismatch",
    "noop_write:v1": "noop_write",
    "poll_repeat:v1": "poll_repeat",
    "search_seen:v1": "search_seen",
    "reply_repeat:v1": "reply_repeat",
    "reply_repeat:v2": "reply_repeat",
    "reply_repeat:v3": "reply_conditions",
    "subagent_task_repeat:v1": "subagent_task_repeat",
    "create_existing:v1": "create_existing",
    "known_premise:v1": "known_premise",
    "overfetch:v1": "overfetch",
    "oversplit:v1": "oversplit",
    "subagent_overdispatch:v1": "subagent_overdispatch",
    "detour:v1": "detour",
    "unverified_claim:v1": "unverified_claim",
}

# Online-only intent-gating classifier.  These read/meta/internal tools and
# PowerShell read-only commands never mutate the workspace, so the semantic
# intent check is not worth a physical LLM call on them.  The offline E-scope
# detector is deliberately left untouched.
_ONLINE_NON_MUTATING_TOOLS: frozenset[str] = frozenset({
    "read", "read_file", "read_image", "view", "view_file",
    "glob", "grep", "grep_search", "find_files", "find_by_name",
    "ls", "list_dir",
    "todo_write", "todowrite", "todo_read", "todoread",
    "create_goal", "get_goal", "update_goal", "update_plan",
    "manage_todo_list", "task_list",
    "job_output", "job_kill", "job_status", "task_output",
})
_ONLINE_SHELL_TOOLS: frozenset[str] = frozenset({
    "bash", "workspacebash", "shell", "sh", "zsh", "pwsh", "powershell",
    "cmd", "cmd.exe", "command", "terminal", "exec", "exec_command",
    "execute_command", "local_shell", "local_shell_call", "run_command",
    "run_in_terminal", "run_shell_command", "run_terminal_cmd",
    "run_terminal_command_v2", "shell_command",
})
_PWSH_READONLY_CMDLETS: frozenset[str] = frozenset({
    "get-childitem", "gci", "dir", "ls",
    "get-content", "gc", "cat", "type",
    "select-string", "sls", "findstr", "rg", "fd",
    "test-path", "resolve-path",
    "get-item", "gi", "get-itemproperty",
    "get-location", "pwd", "gl",
    "get-psdrive", "get-date", "convertfrom-json", "convertto-json",
    "out-null", "get-variable", "get-alias", "get-module",
    "get-netipaddress", "get-timezone", "test-json", "select-xml",
    "import-csv", "import-clixml", "format-wide", "fw",
    "select-object", "select",
    "where-object", "where", "where.exe",
    "measure-object", "measure",
    "format-table", "ft", "format-list", "fl", "out-string",
    "sort-object", "sort", "head", "tail", "wc", "stat", "file",
    "uniq", "tr", "cut", "basename", "dirname", "realpath", "readlink",
    "env", "printenv", "uname", "hostname", "whoami", "id",
    "df", "du", "free",
    "which", "echo", "write-output",
    "write-host", "get-process", "get-command", "gcm",
    "split-path", "join-path", "get-filehash", "compare-object",
    "group-object", "get-itempropertyvalue", "get-job",
    "get-computerinfo", "get-ciminstance", "get-wmiobject",
    "foreach-object", "%",
})
_ONLINE_WEB_REQUEST_HEADS: frozenset[str] = frozenset({
    "invoke-webrequest", "iwr", "invoke-restmethod", "irm",
})
_ONLINE_SELECT_OBJECT_HEADS: frozenset[str] = frozenset({
    "select-object", "select",
})
_ONLINE_WRITE_SCOPE_TOOLS: frozenset[str] = frozenset({
    "write", "edit", "apply_patch", "write_file", "edit_file",
    "create_file", "str_replace",
})
_ONLINE_CD_HEADS: frozenset[str] = frozenset({
    "cd", "chdir", "set-location", "sl", "push-location", "pushd",
})
_ONLINE_REUSABLE_BUILD_HEADS: frozenset[str] = frozenset({
    "npm", "npx", "pnpm", "yarn", "bun", "cargo", "zig", "make",
    "cmake", "tsc", "eslint", "vitest", "jest", "pytest", "go",
    "dotnet", "mvn", "gradle", "uv",
})
_ONLINE_PYTHON_HEADS = frozenset({"python", "python3", "py"})
_ONLINE_ENVIRONMENT_RUNNERS = _ONLINE_PYTHON_HEADS | {"uv"}
_ONLINE_REUSABLE_PYTHON_MODULES = frozenset({"pytest", "ruff", "mypy", "flake8"})
_ONLINE_PYTHON_VERSION_MODULES = _ONLINE_REUSABLE_PYTHON_MODULES | {
    "pip", "coverage", "black",
}
_ONLINE_REUSABLE_UV_TOOLS = frozenset({"pytest", "ruff", "pre-commit", "mypy"})
_ONLINE_PATCH_FILE_RE = re.compile(
    r"^\*\*\*\s*(Update|Add|Delete)\s+File\s*:\s*(.*?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_ONLINE_PATCH_MOVE_RE = re.compile(
    r"^\*\*\*\s*Move\s+to\s*:", re.IGNORECASE | re.MULTILINE
)
# Deterministic zero-cost user-prompt profiling and path-scope extraction for
# the ``scoped_zero_cost`` pre-intent gate.
_SCOPED_PROMPT_GLOBAL_READONLY_RE = re.compile(
    r"\bread[- ]?only\b"
    r"|\bno\s+(?:edits?|modifications?|file\s+changes?|code\s+changes?|writes?)\b"
    r"|\b(?:do\s+not|don't|never)\s+(?:modify|edit|change|write|alter|touch)"
    r"\s+(?:any\s+files?|files?|code|anything|the\s+repo)\b"
    r"|\b(?:do\s+not|don't|never)\s+(?:modify|edit|change|write)\s*[.!?;]*$"
    r"|\bjust\s+(?:explain|answer|tell\s+me|describe|summarize|check)\b"
    r"|\bonly\s+(?:explain|answer|read|inspect)\b"
    r"|\bwithout\s+(?:making\s+changes|modifying|editing)\b"
    r"|(?:不要|别|禁止|切勿)(?:修改|改|写|编辑)(?:任何)?(?:文件|代码)"
    r"|(?:不要|别|禁止|切勿)(?:修改|改|写|编辑)\s*[。！；!.]*$"
    r"|仅(?:回答|解释|分析|查看|阅读)"
    r"|只(?:问|读|看|解释|回答)",
    re.IGNORECASE,
)
_SCOPED_PROMPT_READONLY_CUE_RE = re.compile(
    r"\b(?:do\s+not|don't|never)\s+(?:modify|edit|change|write|alter|touch)\b"
    r"|(?:不要|别|禁止|切勿)(?:修改|改|写|动|编辑)"
    r"|先不要(?:改|修改|写)",
    re.IGNORECASE,
)
_SCOPED_PROMPT_QUESTION_START_RE = re.compile(
    r"^\s*(?:what|why|how|where|which|can\s+you\s+explain|explain|describe)\b",
    re.IGNORECASE,
)
_SCOPED_PROMPT_MUTATION_VERB_RE = re.compile(
    r"\b(?:fix|implement|update|add|refactor|create|write|edit|patch|delete"
    r"|remove|build|deploy|migrate|install|configure|generate|produce|save"
    r"|output)\b"
    r"|(?:实现|修复|修改|编写|创建|更新|重构|生成|保存|写入|删除|配置|部署)",
    re.IGNORECASE,
)
_SCOPED_PROMPT_FILE_TOKEN_RE = re.compile(r"[\w./\\:-]+\.[A-Za-z0-9]{1,10}")
_SCOPED_PROMPT_PATH_TOKEN_RE = re.compile(
    r"(?:[A-Za-z]:)?[/\\]?(?:[\w.-]+[/\\])+[\w.-]+"
)
_SCOPED_TOOL_INPUT_PATH_KEYS: tuple[str, ...] = (
    "file_path", "filePath", "path", "target_file", "filepath",
    "filename", "directory", "dir", "cwd", "pattern",
)
_ONLINE_BENIGN_REDIRECT_RE = re.compile(
    r"(?:^|\s)(?:2>&1|(?:1|2)?>\s*(?:\$null|/dev/null|nul))(?=\s|[|;&})]|$)",
    re.IGNORECASE,
)
_ONLINE_TRAILING_PWSH_STDERR_REDIRECT_RE = re.compile(
    r"[ \t]+(?:2>&1|2>[ \t]*\$null)\Z", re.IGNORECASE
)
_ONLINE_ENV_ASSIGN_RE = re.compile(
    r"^\$env:[A-Za-z_][A-Za-z0-9_]*\s*=\s*"
    r"(?:'[^']*'|\"[^\"]*\"|[A-Za-z0-9_.:/\\-]+)$"
)
_ONLINE_PYTHON_LAUNCH_ENV_RE = re.compile(
    r"\$env:(?:PATH|PATHEXT|PYTHONPATH|PYTHONHOME|PYTHONSTARTUP|PYTHONUSERBASE|"
    r"PYTHONPYCACHEPREFIX|__PYVENV_LAUNCHER__|PY_PYTHON\d*|LD_PRELOAD|"
    r"LD_LIBRARY_PATH|DYLD_INSERT_LIBRARIES|DYLD_LIBRARY_PATH)\s*=",
    re.IGNORECASE,
)
_ONLINE_VERSION_PROBE_TOOLS: frozenset[str] = frozenset({
    "node", "npm", "python", "python3", "py", "git",
    "cargo", "rustc", "go", "dotnet", "tsc", "pytest",
    "zig", "uv", "dejenv", "pnpm", "yarn", "bun", "gcc", "g++",
    "clang", "make", "cmake", "java", "javac", "ruby", "php",
    "npx", "pip", "pip3", "poetry", "gh",
    "google-chrome", "msedge", "chrome",
    "pwsh", "powershell", "bash", "sh",
})
_ONLINE_VERSION_PROBE_ARGS: frozenset[str] = frozenset({
    "--version", "-v", "version",
})
_ONLINE_FOREACH_OBJECT_BLOCK_RE = re.compile(
    r"\S+\s+(?:-Process\s+)?\{[^{}]*\}", re.IGNORECASE
)
_ONLINE_SCRIPTBLOCK_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "invoke-expression", "iex", "start-process",
    "::write", ".delete(", ".create(", ".move",
    "set-", "add-", "new-", "remove-", "clear-",
    "rename-", "copy-", "move-", "out-file",
    "git ", "python ", "node ", "npm ", "pip ",
)
_ONLINE_SCRIPTBLOCK_CALL_OPERATOR_RE = re.compile(r"(?:^|\s)&(?=\s|$)")
_ONLINE_IF_TEST_PATH_RE = re.compile(
    r"^if\s*\(\s*Test-Path\s+[^();|&]+\)\s*\{([^{}]+)\}"
    r"(?:\s*else\s*\{([^{}]+)\})?$",
    re.IGNORECASE,
)
_ONLINE_PWSH_VALUE = (
    r"(?:'[^']*'|\"[^\"]*\"|[-+]?\d+(?:\.\d+)?|\$true|\$false|\$null)"
)
_ONLINE_PWSH_SIMPLE_ARG = (
    r"(?:'[^']*'|\"[^\"]*\"|[-+]?\d+(?:\.\d+)?|\$true|\$false|\$null"
    r"|\[(?:Environment\+)?SpecialFolder\]::[A-Za-z_][A-Za-z0-9_]*)"
)
_ONLINE_PWSH_VAR_REF = (
    r"\$(?:env:[A-Za-z_][A-Za-z0-9_]*|"
    r"(?:[A-Za-z_][A-Za-z0-9_]*:)?[A-Za-z_][A-Za-z0-9_]*)"
)
_ONLINE_PWSH_DOTTED_VAR = (
    _ONLINE_PWSH_VAR_REF + r"(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
)
_ONLINE_PWSH_LOCAL_VAR = r"\$[A-Za-z_][A-Za-z0-9_]*"
_ONLINE_PWSH_NUMBER_OR_PROPERTY = (
    r"(?:[-+]?\d+|" + _ONLINE_PWSH_LOCAL_VAR + r"(?:\.[A-Za-z_][A-Za-z0-9_]*)*)"
)
_ONLINE_PWSH_ARITHMETIC = (
    _ONLINE_PWSH_NUMBER_OR_PROPERTY
    + r"(?:\s*[+*/%-]\s*" + _ONLINE_PWSH_NUMBER_OR_PROPERTY + r")*"
)
_ONLINE_PWSH_RANGE_END = (
    r"(?:" + _ONLINE_PWSH_NUMBER_OR_PROPERTY
    + r"|\(\s*" + _ONLINE_PWSH_ARITHMETIC + r"\s*\))"
)
_ONLINE_PWSH_RANGE_RE = re.compile(
    _ONLINE_PWSH_RANGE_END + r"\s*\.\.\s*" + _ONLINE_PWSH_RANGE_END,
    re.IGNORECASE,
)
_ONLINE_PWSH_INDEX_EXPR = (
    r"(?:" + _ONLINE_PWSH_RANGE_END + r"\s*\.\.\s*" + _ONLINE_PWSH_RANGE_END
    + r"|" + _ONLINE_PWSH_ARITHMETIC + r")"
)
_ONLINE_PWSH_INDEXED_VAR = (
    _ONLINE_PWSH_DOTTED_VAR
    + r"\[\s*" + _ONLINE_PWSH_INDEX_EXPR + r"\s*\]"
    + r"(?:\.[A-Za-z_][A-Za-z0-9_]*)*"
)
_ONLINE_PWSH_METHOD_CHAIN = (
    r"(?:\.[A-Za-z_][A-Za-z0-9_]*"
    r"(?:\(\s*(?:" + _ONLINE_PWSH_SIMPLE_ARG
    + r"(?:\s*,\s*" + _ONLINE_PWSH_SIMPLE_ARG + r")*)?\s*\))?)*"
)
_ONLINE_PWSH_ASSIGN_RE = re.compile(
    r"^(?:" + _ONLINE_PWSH_LOCAL_VAR + r"\s*\+="
    r"|\$(?!env:)(?:[A-Za-z_][A-Za-z0-9_]*:)?[A-Za-z_][A-Za-z0-9_]*\s*=)"
    r"\s*(.+)$",
    re.IGNORECASE,
)
_ONLINE_PWSH_EXPR_RE = re.compile(
    r"^(?:"
    + _ONLINE_PWSH_VALUE
    + r"|@\(\s*(?:" + _ONLINE_PWSH_VALUE
    + r"(?:\s*,\s*" + _ONLINE_PWSH_VALUE + r")*\s*)?\)"
    + r"|" + _ONLINE_PWSH_DOTTED_VAR
    + r"|\[Environment\]::GetFolderPath\s*\(\s*(?:"
    + _ONLINE_PWSH_SIMPLE_ARG
    + r"(?:\s*,\s*" + _ONLINE_PWSH_SIMPLE_ARG + r")?)?\s*\)"
    + _ONLINE_PWSH_METHOD_CHAIN
    + r"|\(Get-Date(?:\s+-(?:Format|UFormat)\s+"
    + _ONLINE_PWSH_SIMPLE_ARG + r")*\s*\)" + _ONLINE_PWSH_METHOD_CHAIN
    + r")$",
    re.IGNORECASE,
)
_ONLINE_PWSH_STRING_OP_RE = re.compile(
    r"^(?:"
    + _ONLINE_PWSH_INDEXED_VAR
    + r"|"
    + _ONLINE_PWSH_DOTTED_VAR
    + r"|"
    + _ONLINE_PWSH_VALUE
    + r")"
    r"(?:\s+-(?:split|join|replace)\s+"
    r"(?:'[^']*'|\"[^\"]*\"|\$[A-Za-z_][A-Za-z0-9_:]*))+$",
    re.IGNORECASE,
)
_ONLINE_IF_VAR_RE = re.compile(
    r"^if\s*\(\s*" + _ONLINE_PWSH_DOTTED_VAR + r"\s*\)\s*\{([^{}]+)\}"
    r"(?:\s*else\s*\{([^{}]+)\})?$",
    re.IGNORECASE,
)
_ONLINE_FOREACH_HEAD_RE = re.compile(r"^foreach\s*\(", re.IGNORECASE)
_ONLINE_FOR_HEAD_RE = re.compile(r"^for\s*\(", re.IGNORECASE)
_ONLINE_FOR_HEADER_RE = re.compile(
    r"\s*(?P<var>" + _ONLINE_PWSH_LOCAL_VAR + r")\s*=\s*"
    + _ONLINE_PWSH_ARITHMETIC
    + r"\s*;\s*(?P=var)\s+-(?:lt|le|gt|ge|ne|eq)\s+"
    + _ONLINE_PWSH_ARITHMETIC
    + r"\s*;\s*(?:(?:\+\+|--)(?P=var)|(?P=var)\s*"
    r"(?:\+\+|--|[+-]=\s*" + _ONLINE_PWSH_ARITHMETIC
    + r"|=\s*" + _ONLINE_PWSH_ARITHMETIC + r"))\s*",
    re.IGNORECASE,
)
_ONLINE_FOREACH_HEADER_RE = re.compile(
    r"^\s*\$(?:\{[A-Za-z_][A-Za-z0-9_:]*\}|[A-Za-z_][A-Za-z0-9_:]*)"
    r"\s+in\s+([\s\S]+?)\s*$",
    re.IGNORECASE,
)
_ONLINE_TRY_HEAD_RE = re.compile(r"^try\s*\{", re.IGNORECASE)
_ONLINE_CATCH_HEAD_RE = re.compile(r"^catch\s*\{", re.IGNORECASE)
_ONLINE_PWSH_PROPERTY_CHAIN_RE = re.compile(
    r"(?:\.[A-Za-z_][A-Za-z0-9_]*)+"
)
_ONLINE_PWSH_ARRAY_ITEM = (
    r"(?:'[^']*'|\"[^\"]*\"|[-+]?\d+(?:\.\d+)?|\$true|\$false|\$null|"
    + _ONLINE_PWSH_DOTTED_VAR
    + r")"
)
_ONLINE_PWSH_ARRAY_LITERAL_RE = re.compile(
    r"^"
    + _ONLINE_PWSH_ARRAY_ITEM
    + r"(?:\s*,\s*"
    + _ONLINE_PWSH_ARRAY_ITEM
    + r")+$",
    re.IGNORECASE,
)
_ONLINE_PWSH_CAST_RE = re.compile(
    r"\[(?:datetime|int|string)\]\s*(?:"
    + _ONLINE_PWSH_ARRAY_ITEM + r"|" + _ONLINE_PWSH_INDEXED_VAR + r")",
    re.IGNORECASE,
)
_ONLINE_PWSH_REGEX_MATCHES_RE = re.compile(
    r"\[regex\]::Matches\s*\(\s*" + _ONLINE_PWSH_ARRAY_ITEM
    + r"\s*,\s*" + _ONLINE_PWSH_ARRAY_ITEM
    + r"\s*\)(?:\.[A-Za-z_][A-Za-z0-9_]*)*",
    re.IGNORECASE,
)
_ONLINE_PWSH_COMPARE_RE = re.compile(
    _ONLINE_PWSH_DOTTED_VAR
    + r"\s+-(?:eq|ne|lt|le|gt|ge|(?:not)?(?:like|match|contains|in))\s+"
    + _ONLINE_PWSH_ARRAY_ITEM,
    re.IGNORECASE,
)
_ONLINE_PWSH_INTERP_EXPR_RE = re.compile(
    r"^(?:" + _ONLINE_PWSH_DOTTED_VAR + r"|" + _ONLINE_PWSH_INDEXED_VAR + r")"
    + r"(?:\s+-(?:join|split|replace)\s+"
    r"(?:'[^']*'|\"[^\"]*\"|\$[A-Za-z_][A-Za-z0-9_:]*))*$",
    re.IGNORECASE,
)
_ONLINE_INLINE_PROBE_RE = re.compile(
    r"^(?P<head>\S+)\s+(?P<flag>-c|-e)\s+(?P<rest>[\s\S]+)$",
    re.IGNORECASE,
)
_ONLINE_PYTHON_HERE_STRING_PIPE_RE = re.compile(
    r"[ \t]*\|[ \t]*(?:python|python3|py)(?:\.exe)?"
    r"(?:[ \t]+-B)*[ \t]+-[ \t]*(?=$|[;\n|])",
    re.IGNORECASE,
)
_ONLINE_PWSH_IF_IS_TYPE_RE = re.compile(
    r"^" + _ONLINE_PWSH_DOTTED_VAR
    + r"\s+-(?:is|isnot)\s+\[[A-Za-z_][A-Za-z0-9_.]*(?:\[\])?\]$",
    re.IGNORECASE,
)
_ONLINE_PWSH_MATH_ROUND_RE = re.compile(
    r"^\[math\]::Round\s*\(\s*" + _ONLINE_PWSH_ARITHMETIC
    + r"(?:\s*,\s*" + _ONLINE_PWSH_ARITHMETIC + r")?\s*\)$",
    re.IGNORECASE,
)
_ONLINE_WSL_READONLY_ARGS: frozenset[tuple[str, ...]] = frozenset({
    ("--status",),
    ("-l",),
    ("-l", "-v"),
    ("--list",),
    ("--list", "--verbose"),
    ("--version",),
})
_ONLINE_DOCKER_READONLY_SUBCOMMANDS: frozenset[str] = frozenset({
    "version", "info",
})
_ONLINE_INLINE_UNSAFE_RE = re.compile(
    r"write_text|write_bytes|writeFile|appendFile|createWriteStream"
    r"|\.write\s*\(|\.writelines\s*\("
    r"|open\s*\((?:[^()'\"]|'[^']*'|\"[^\"]*\")*"
    r"(?:,\s*|\bmode\s*=\s*)['\"][rbtUwx+a]*[wax+][rbtUwx+a]*['\"]\s*[,)]"
    r"|os\.(?:remove|unlink|rmdir|removedirs|mkdir|makedirs|rename|replace"
    r"|chmod|chown|truncate|system|popen|exec|spawn|symlink|link|putenv)"
    r"|pathlib.*\.unlink"
    r"|shutil\.(?:rmtree|copy|copy2|copytree|move|make_archive|chown)"
    r"|subprocess|child_process"
    r"|\b(?P<dynamic_exec>exec|eval|compile|__import__)\s*\("
    r"|\b(?:urllib|requests|httpx|aiohttp|socket|http\.client|ftplib"
    r"|smtplib|sqlite3|pickle|ctypes|cffi)\b"
    r"|\bimportlib\s*\.\s*(?:import_module|reload)\b"
    r"|\b(?:import_module|reload)\s*\("
    r"|\b(?:rmSync|rmdirSync|mkdirSync|renameSync|copyFileSync"
    r"|unlinkSync|chmodSync|truncateSync|fs\.rm|fs\.mkdir|fs\.unlink"
    r"|fs\.rename|fs\.copyFile|fs\.promises|XMLHttpRequest|WebSocket"
    r"|net\.connect|http\.request|https\.request)\b"
    r"|\bfetch\s*\("
    r"|tempfile\.(?:mkdtemp|mkstemp|NamedTemporaryFile|TemporaryDirectory)"
    r"|\.to_csv\s*\(|\.to_json\s*\([^)]*['\"]|\.to_excel\s*\("
    r"|\.to_parquet\s*\(|\.save\s*\(|\.dump\s*\(",
    re.IGNORECASE | re.DOTALL,
)
_ONLINE_PYTHON_READONLY_MODULES: frozenset[str] = frozenset({
    "sys", "os", "os.path", "pathlib", "json", "re", "collections",
    "statistics", "math", "itertools", "functools", "datetime", "csv",
    "ast", "typing", "importlib", "importlib.util", "pypdf", "pypdf2",
    "fitz", "pdfplumber", "hashlib", "base64", "difflib", "glob",
    "fnmatch", "textwrap", "unicodedata", "yaml", "tomllib", "xml",
    "html", "zipfile", "tarfile", "gzip", "io", "string", "pprint",
    "operator", "dataclasses", "enum", "time", "platform", "struct",
    "decimal", "fractions", "bisect", "heapq", "copy", "sqlite3",
})
_ONLINE_PYTHON_FORBIDDEN_ATTRS: frozenset[str] = frozenset({
    "system", "popen", "spawn", "spawnl", "spawnv", "execv", "execl",
    "remove", "unlink", "rmdir", "removedirs", "mkdir", "makedirs",
    "rename", "renames", "replace", "chmod", "chown", "truncate",
    "write", "write_text", "write_bytes", "writelines", "touch",
    "symlink_to", "hardlink_to", "link", "symlink", "rmtree",
    "copy", "copy2", "copyfile", "copytree", "move", "Popen",
    "check_call", "check_output", "urlopen", "urlretrieve", "putenv",
    "unsetenv", "kill", "killpg", "fork", "dump", "extract",
    "extractall", "commit", "executescript", "exec", "eval",
    "compile", "__import__", "import_module", "reload", "load_module",
})
_ONLINE_PYTHON_FORBIDDEN_CALLS: frozenset[str] = frozenset({
    "eval", "exec", "compile", "__import__", "breakpoint", "input",
})
_ONLINE_PYTHON_FORBIDDEN_NAMES: frozenset[str] = frozenset({
    "__builtins__", "__import__", "__loader__", "__spec__",
})
_ONLINE_PYTHON_OS_SAFE_ATTRS: frozenset[str] = frozenset({
    "path", "listdir", "walk", "scandir", "stat", "lstat", "getcwd",
    "environ", "getenv", "sep", "altsep", "linesep", "cpu_count",
    "name", "curdir", "pardir", "extsep", "fspath",
})
_ONLINE_PYTHON_OS_PATH_SAFE_ATTRS: frozenset[str] = frozenset({
    "join", "exists", "isfile", "isdir", "islink", "lexists",
    "basename", "dirname", "normpath", "normcase", "abspath",
    "realpath", "relpath", "split", "splitext", "splitdrive",
    "getsize", "getmtime", "getatime", "getctime", "samefile",
    "commonpath", "commonprefix", "expanduser", "expandvars",
    "sep", "altsep", "curdir", "pardir", "extsep",
})
_ONLINE_PYTHON_READ_ONLY_OPEN_MODES: frozenset[str] = frozenset({
    "r", "rb", "rt", "tr", "br", "U", "rU",
})
_ONLINE_WRITE_CMDLETS: frozenset[str] = frozenset({
    "set-content", "add-content", "out-file", "tee-object",
    "new-item", "remove-item", "move-item", "copy-item", "rename-item",
    "clear-content",
})
_ONLINE_WRITE_ALIAS_PATTERN = re.compile(
    r"(?:^|[|;&\s])(?:ni|rm|del|mv|cp|sc|ac)(?=\s|$)",
    re.IGNORECASE,
)
_ONLINE_WRITE_EXEC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:^|[|;&\s])sed(?:\.exe)?\b[^|;&]*"
        r"(?:\s-[A-Za-z]*i[A-Za-z]*(?=\s|$)|--in-place\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bgit(?:\.exe)?\b[^|;&]*\s"
        r"(?:commit|push|checkout|reset|clean|apply|add|stash)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:python|python3|py)(?:\.exe)?\s+-c\b", re.IGNORECASE),
    re.compile(r"\bnode(?:\.exe)?\s+-e\b", re.IGNORECASE),
    re.compile(r"\bnpm(?:\.cmd|\.exe)?\s+install\b", re.IGNORECASE),
    re.compile(r"\bpip3?(?:\.exe)?\s+install\b", re.IGNORECASE),
)
_ONLINE_GIT_READONLY_SUBCOMMANDS: frozenset[str] = frozenset({
    "status", "diff", "log", "show", "branch", "rev-parse",
    "ls-files", "grep", "describe", "blame",
    "tag", "reflog", "fsck", "shortlog", "cat-file", "show-ref",
    "for-each-ref", "count-objects", "diff-tree", "diff-files",
    "diff-index",
})
_ONLINE_GIT_TAG_WRITE_OPTIONS: frozenset[str] = frozenset({
    "-d", "-D", "-f", "-a", "-s", "-m", "-u", "-F", "-e",
    "--delete", "--force", "--annotate", "--sign", "--message",
    "--file", "--local-user", "--edit", "--cleanup",
})
_ONLINE_GIT_OPTIONS_WITH_VALUES: frozenset[str] = frozenset({
    "-C", "-c", "--config-env", "--exec-path", "--git-dir",
    "--namespace", "--super-prefix", "--work-tree",
})
_ONLINE_GIT_BRANCH_WRITE_OPTIONS: frozenset[str] = frozenset({
    "-d", "-D", "-m", "-M", "-c", "-C", "-u", "-f",
    "--delete", "--move", "--copy", "--force",
    "--set-upstream-to", "--unset-upstream",
})
_ONLINE_GIT_CONFIG_READ_ACTIONS = frozenset({"--list", "--get", "--get-all"})
_ONLINE_GIT_CONFIG_READ_OPTIONS = frozenset({
    "--show-origin", "--show-scope", "--system", "--global", "--local",
    "--worktree", "--includes", "--no-includes", "--null", "-z",
})
_ONLINE_GIT_LS_FILES_FLAGS = frozenset({
    "--cached", "--deleted", "--modified", "--others", "--ignored", "--stage",
    "--unmerged", "--killed", "--directory", "--no-empty-directory",
    "--exclude-standard", "--full-name", "--error-unmatch", "--debug",
    "--deduplicate", "--recurse-submodules", "--resolve-undo", "--sparse",
    "--eol", "--abbrev",
})
_ONLINE_GIT_LS_FILES_VALUE_OPTIONS = frozenset({
    "--exclude", "--exclude-from", "--exclude-per-directory", "--with-tree", "--format",
})


def _online_unquoted_shell_text(command: str) -> str | None:
    """Blank quoted spans; return ``None`` when quotes are unbalanced."""

    out: list[str] = []
    quote = ""
    for ch in command:
        if quote:
            out.append(" ")
            if ch == quote:
                quote = ""
            continue
        if ch in "'\"":
            quote = ch
            out.append(" ")
            continue
        out.append(ch)
    if quote:
        return None
    return "".join(out)


def _online_strip_segment_prefix(segment: str) -> str:
    """Strip leading PowerShell call-operator / dot-source prefixes."""

    text = segment.strip()
    while text:
        if text.startswith("&") and (len(text) == 1 or text[1].isspace()):
            text = text[1:].lstrip()
            continue
        if text.startswith(".") and (len(text) == 1 or text[1].isspace()):
            text = text[1:].lstrip()
            continue
        break
    return text


def _online_shell_head(segment: str) -> str | None:
    text = _online_strip_segment_prefix(segment)
    if not text:
        return None
    first = text.split(None, 1)[0].strip("'\"")
    head = first.replace("\\", "/").rsplit("/", 1)[-1].casefold()
    if head.endswith(".exe"):
        head = head[:-4]
    return head or None


def _split_online_shell_segments(command: str) -> list[str] | None:
    """Split pipelines/chains on ``|``/``;``/``&&``/``||`` respecting quotes.

    Braces and parentheses are tracked so an ``if (...) { ... }`` or
    ``ForEach-Object { ... }`` block stays one segment even when its body
    contains ``|`` or ``;``.
    """

    segments: list[str] = []
    buf: list[str] = []
    quote = ""
    brace_depth = 0
    paren_depth = 0
    index = 0
    length = len(command)
    while index < length:
        ch = command[index]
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
        if ch == "{":
            brace_depth += 1
            buf.append(ch)
            index += 1
            continue
        if ch == "}":
            brace_depth -= 1
            if brace_depth < 0:
                return None
            buf.append(ch)
            index += 1
            continue
        if ch == "(":
            paren_depth += 1
            buf.append(ch)
            index += 1
            continue
        if ch == ")":
            paren_depth -= 1
            if paren_depth < 0:
                return None
            buf.append(ch)
            index += 1
            continue
        if brace_depth or paren_depth:
            buf.append(ch)
            index += 1
            continue
        if ch == ";":
            segments.append("".join(buf))
            buf.clear()
            index += 1
            continue
        if ch == "\n":
            piece = "".join(buf)
            buf.clear()
            index += 1
            if piece.strip():
                segments.append(piece)
            continue
        if ch == "|":
            segments.append("".join(buf))
            buf.clear()
            if index + 1 < length and command[index + 1] == "|":
                index += 2
            else:
                index += 1
            continue
        if ch == "&":
            if index + 1 < length and command[index + 1] == "&":
                segments.append("".join(buf))
                buf.clear()
                index += 2
                continue
            # A single ``&`` is only tolerated as a leading call operator.
            if not "".join(buf).strip():
                buf.append(ch)
                index += 1
                continue
            return None
        buf.append(ch)
        index += 1
    if quote or brace_depth or paren_depth:
        return None
    tail = "".join(buf)
    if tail.strip() or "\n" not in command:
        segments.append(tail)
    return segments


def _online_search_command_unsafe(head: str, segment: str) -> bool:
    """Reject read-listed search programs invoked with execution/write flags."""

    tokens = segment.split()[1:]
    if head == "rg":
        for token in tokens:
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
                return True
    if head == "fd":
        for token in tokens:
            low = token.casefold()
            if (
                low in {"-x", "-X", "--exec", "--exec-batch"}
                or low.startswith("--exec=")
            ):
                return True
    if head == "sort":
        for token in tokens:
            low = token.casefold()
            if (
                low in {"-o", "--output"}
                or (low.startswith("-o") and len(low) > 2)
                or low.startswith("--output=")
            ):
                return True
    return False


def _is_online_git_readonly_segment(segment: str) -> bool:
    text = _online_strip_segment_prefix(segment)
    words = _online_shell_tokens(text)
    if not words:
        return False
    index = 1
    while index < len(words):
        word = words[index]
        if word == "--":
            index += 1
            continue
        if word in _ONLINE_GIT_OPTIONS_WITH_VALUES:
            index += 2
            continue
        if (
            word.startswith("--config-env=")
            or word.startswith("--exec-path=")
            or word.startswith("--git-dir=")
            or word.startswith("--namespace=")
            or word.startswith("--super-prefix=")
            or word.startswith("--work-tree=")
            or (word.startswith("-C") and word != "-C")
            or (word.startswith("-c") and word != "-c")
        ):
            index += 1
            continue
        if word.startswith("-"):
            index += 1
            continue
        break
    if index >= len(words):
        return False
    sub = (
        words[index]
        .strip("'\"")
        .replace("\\", "/")
        .rsplit("/", 1)[-1]
        .casefold()
    )
    if sub.endswith(".exe"):
        sub = sub[:-4]
    args = words[index + 1:]
    if sub in {"config", "ls-files"}:
        # Configuration overrides can supply a pager or other executable.
        if any(
            arg == "-c" or arg.startswith(("-c", "--config-env", "--exec-path"))
            for arg in words[1:index]
        ):
            return False
    if sub == "config":
        actions = [arg for arg in args if arg in _ONLINE_GIT_CONFIG_READ_ACTIONS]
        if len(actions) > 1 or (not actions and "--show-origin" not in args):
            return False
        positional = [
            arg for arg in args
            if arg not in _ONLINE_GIT_CONFIG_READ_ACTIONS
            and arg not in _ONLINE_GIT_CONFIG_READ_OPTIONS
        ]
        return (
            len(positional) == (0 if actions == ["--list"] else 1)
            and all(not arg.startswith("-") for arg in positional)
        )
    if sub == "ls-files":
        options = iter(args)
        for arg in options:
            if arg == "--":
                break
            flag, equals, _value = arg.partition("=")
            if flag in _ONLINE_GIT_LS_FILES_VALUE_OPTIONS or flag in {"-x", "-X"}:
                if not equals and not next(options, None):
                    return False
                continue
            if arg.startswith("-") and not (
                arg in _ONLINE_GIT_LS_FILES_FLAGS
                or re.fullmatch(r"-[tvfsmcodikuz]+", arg)
                or re.fullmatch(r"--abbrev=\d+", arg)
            ):
                return False
        return True
    if sub not in _ONLINE_GIT_READONLY_SUBCOMMANDS:
        return classify_command_side_effect(segment) is False
    if any(arg == "--output" or arg.startswith("--output=") for arg in args):
        return False
    if sub == "branch":
        if any(
            arg.split("=", 1)[0] in _ONLINE_GIT_BRANCH_WRITE_OPTIONS
            for arg in args
        ):
            return False
        if any(not arg.startswith("-") for arg in args):
            return False
    if sub == "tag":
        value_prefixes = (
            "--list=", "--sort=", "--format=", "--contains=",
            "--no-contains=", "--merged=", "--no-merged=", "--points-at=",
            "--color=", "--no-color=",
        )
        index = 0
        while index < len(args):
            arg = args[index]
            key = arg.split("=", 1)[0]
            if key in _ONLINE_GIT_TAG_WRITE_OPTIONS:
                return False
            if (
                arg.startswith("-")
                and not arg.startswith("--")
                and len(arg) > 1
                and arg[1] in "dfasmuFe"
            ):
                return False
            if re.fullmatch(r"-n\d+", arg) is not None:
                index += 1
                continue
            if arg in {"-l", "--list"}:
                if index + 1 < len(args) and not args[index + 1].startswith("-"):
                    index += 2
                else:
                    index += 1
                continue
            if arg in {"--contains", "--no-contains", "--merged", "--no-merged"}:
                if index + 1 < len(args) and not args[index + 1].startswith("-"):
                    index += 2
                else:
                    index += 1
                continue
            if arg in {"--points-at", "--sort", "--format"}:
                if index + 1 >= len(args) or args[index + 1].startswith("-"):
                    return False
                index += 2
                continue
            if arg in {"-n", "--color", "--no-color"} or arg.startswith(
                value_prefixes
            ):
                index += 1
                continue
            return False
    if sub == "reflog":
        if any(
            arg.lstrip("-").casefold() in {"expire", "delete", "drop"}
            for arg in args
        ):
            return False
    if sub == "fsck" and "--lost-found" in args:
        return False
    return True


def _online_scriptblock_body_is_readonly(inner: str) -> bool:
    """Whether the body of a filter/projection scriptblock is read-only."""

    unquoted = _online_unquoted_shell_text(inner)
    if unquoted is None:
        return False
    unquoted = _ONLINE_BENIGN_REDIRECT_RE.sub(" ", unquoted)
    if ">" in unquoted:
        return False
    folded = unquoted.casefold()
    if any(cmdlet in folded for cmdlet in _ONLINE_WRITE_CMDLETS):
        return False
    if _ONLINE_WRITE_ALIAS_PATTERN.search(unquoted) is not None:
        return False
    if any(
        pattern.search(unquoted) is not None
        for pattern in _ONLINE_WRITE_EXEC_PATTERNS
    ):
        return False
    if _ONLINE_SCRIPTBLOCK_CALL_OPERATOR_RE.search(unquoted) is not None:
        return False
    if any(token in folded for token in _ONLINE_SCRIPTBLOCK_FORBIDDEN_TOKENS):
        return False
    return True


def _online_if_condition_is_readonly(condition: str, *, _depth: int) -> bool:
    """Prove an ``if`` condition only reads variables or paths."""

    text = condition.strip()
    if not text:
        return False
    if re.fullmatch(_ONLINE_PWSH_DOTTED_VAR, text, re.IGNORECASE) is not None:
        return True
    if _ONLINE_PWSH_IF_IS_TYPE_RE.fullmatch(text) is not None:
        return True
    if _ONLINE_PWSH_COMPARE_RE.fullmatch(text) is not None:
        return True
    negated = re.match(r"^-not\b", text, re.IGNORECASE)
    if negated is not None:
        rest = text[negated.end():].strip()
        if (
            rest.startswith("(")
            and _online_matching_delimiter(rest, 0, "(", ")") == len(rest) - 1
        ):
            inner = rest[1:-1].strip()
            return bool(inner) and _is_online_readonly_shell_command(
                inner, _depth=_depth + 1
            )
        return False
    if _online_shell_head(text) == "test-path":
        return _is_online_readonly_shell_command(text, _depth=_depth + 1)
    return False


def _online_parse_if_segment(
    segment: str, *, _depth: int
) -> list[str] | None:
    """Extract the branch bodies of a read-only-guarded ``if``."""

    text = segment.strip()
    head = re.match(r"^if\s*(?=\()", text, re.IGNORECASE)
    if head is None:
        return None
    open_index = head.end()
    close_index = _online_matching_delimiter(text, open_index, "(", ")")
    if close_index < 0:
        return None
    condition = text[open_index + 1:close_index]
    if not _online_if_condition_is_readonly(condition, _depth=_depth):
        return None
    cursor = close_index + 1
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    if cursor >= len(text) or text[cursor] != "{":
        return None
    brace_end = _online_matching_delimiter(text, cursor, "{", "}")
    if brace_end < 0:
        return None
    bodies = [text[cursor + 1:brace_end]]
    cursor = brace_end + 1
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    if cursor < len(text):
        else_match = re.match(r"else\s*(?=\{)", text[cursor:], re.IGNORECASE)
        if else_match is None:
            return None
        cursor += else_match.end()
        else_end = _online_matching_delimiter(text, cursor, "{", "}")
        if else_end < 0:
            return None
        bodies.append(text[cursor + 1:else_end])
        cursor = else_end + 1
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor != len(text):
            return None
    return bodies


def _online_matching_delimiter(
    text: str, start: int, open_ch: str, close_ch: str
) -> int:
    """Index of the delimiter closing ``text[start]``, or ``-1``."""

    depth = 0
    quote = ""
    for index in range(start, len(text)):
        ch = text[index]
        if quote:
            if ch == quote:
                quote = ""
            continue
        if ch in "'\"":
            quote = ch
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return index
    return -1


def _online_parse_loop_segment(
    segment: str, head_re: re.Pattern[str]
) -> tuple[str, str] | None:
    """Extract the parenthesized header and braced loop body."""

    text = segment.strip()
    head = head_re.match(text)
    if head is None:
        return None
    open_index = head.end() - 1
    close_index = _online_matching_delimiter(text, open_index, "(", ")")
    if close_index < 0:
        return None
    rest = text[close_index + 1:].lstrip()
    if not rest.startswith("{"):
        return None
    brace_start = len(text) - len(rest)
    brace_end = _online_matching_delimiter(text, brace_start, "{", "}")
    if brace_end < 0 or text[brace_end + 1:].strip():
        return None
    return text[open_index + 1:close_index], text[brace_start + 1:brace_end]


def _online_shell_tokens(text: str) -> list[str]:
    """Split one simple segment into quote-stripped words."""

    tokens: list[str] = []
    buf: list[str] = []
    quote = ""
    for ch in text:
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
                tokens.append("".join(buf))
                buf = []
            continue
        buf.append(ch)
    if quote:
        return []
    if buf:
        tokens.append("".join(buf))
    return tokens


def _online_pwsh_interp_expr_is_safe(inner: str, *, _depth: int) -> bool:
    """Whether an interpolated ``$(...)`` expression only reads state."""

    text = inner.strip()
    if not text:
        return False
    if _ONLINE_PWSH_INTERP_EXPR_RE.fullmatch(text) is not None:
        return True
    if _ONLINE_PWSH_MATH_ROUND_RE.fullmatch(text) is not None:
        return True
    if _online_shell_head(text) == "test-path":
        return _is_online_readonly_shell_command(text, _depth=_depth + 1)
    return False


def _online_pwsh_subexpressions_are_safe(cmd: str, *, _depth: int = 0) -> bool:
    """Allow ``$(...)`` only inside double quotes with a safe dotted expression."""

    index = 0
    length = len(cmd)
    quote = ""
    while index < length:
        ch = cmd[index]
        if quote == "'":
            if ch == "'":
                quote = ""
            elif ch == "$" and index + 1 < length and cmd[index + 1] == "(":
                return False
            index += 1
            continue
        if quote == '"':
            if ch == '"':
                quote = ""
                index += 1
                continue
            if ch == "$" and index + 1 < length and cmd[index + 1] == "(":
                close = _online_matching_delimiter(cmd, index + 1, "(", ")")
                if close < 0:
                    return False
                inner = cmd[index + 2:close].strip()
                if not _online_pwsh_interp_expr_is_safe(inner, _depth=_depth):
                    return False
                index = close + 1
                continue
            index += 1
            continue
        if ch in "'\"":
            quote = ch
            index += 1
            continue
        if ch == "$" and index + 1 < length and cmd[index + 1] == "(":
            return False
        index += 1
    return quote == ""


def _online_pwsh_parenthesized_property_is_readonly(
    text: str, *, _depth: int
) -> bool:
    """Prove ``( <read-only command> ).Property`` cannot mutate state."""

    if not text.startswith("("):
        return False
    close = _online_matching_delimiter(text, 0, "(", ")")
    if close <= 0:
        return False
    suffix = text[close + 1:]
    if _ONLINE_PWSH_PROPERTY_CHAIN_RE.fullmatch(suffix) is None:
        return False
    inner = text[1:close].strip()
    if not inner:
        return False
    return _is_online_readonly_shell_command(inner, _depth=_depth + 1)


def _online_pwsh_grouped_arguments_are_readonly(
    segment: str, unquoted: str, *, _depth: int
) -> bool:
    index = 0
    while index < len(unquoted):
        char = unquoted[index]
        if char == "{":
            end = _online_matching_delimiter(segment, index, "{", "}")
            if end < 0:
                return False
            if index == 0 or unquoted[index - 1] != "@":
                body = segment[index + 1:end].strip()
                if not (
                    _ONLINE_PWSH_COMPARE_RE.fullmatch(body)
                    or _is_online_readonly_shell_command(body, _depth=_depth + 1)
                ):
                    return False
            index = end
        elif char == "(":
            end = _online_matching_delimiter(segment, index, "(", ")")
            if end < 0:
                return False
            inner = segment[index + 1:end].strip()
            if not _is_online_readonly_shell_command(inner, _depth=_depth + 1):
                return False
            index = end
        index += 1
    return True


def _online_parse_try_catch_segment(segment: str) -> list[str] | None:
    """Extract the bodies of a ``try { ... } catch { ... }`` segment."""

    text = segment.strip()
    head = _ONLINE_TRY_HEAD_RE.match(text)
    if head is None:
        return None
    brace_start = head.end() - 1
    brace_end = _online_matching_delimiter(text, brace_start, "{", "}")
    if brace_end < 0:
        return None
    rest = text[brace_end + 1:].lstrip()
    catch = _ONLINE_CATCH_HEAD_RE.match(rest)
    if catch is None:
        return None
    catch_start = catch.end() - 1
    catch_end = _online_matching_delimiter(rest, catch_start, "{", "}")
    if catch_end < 0 or rest[catch_end + 1:].strip():
        return None
    return [
        text[brace_start + 1:brace_end],
        rest[catch_start + 1:catch_end],
    ]


def _online_pwsh_array_subexpression_is_readonly(
    text: str, *, _depth: int
) -> bool:
    """Allow ``@(<read-only expression or pipeline>)`` as a segment start."""

    if not text.startswith("@("):
        return False
    close = _online_matching_delimiter(text, 1, "(", ")")
    if close <= 1:
        return False
    suffix = text[close + 1:]
    if suffix and _ONLINE_PWSH_PROPERTY_CHAIN_RE.fullmatch(suffix) is None:
        return False
    inner = text[2:close].strip()
    if not inner:
        return False
    return _is_online_readonly_shell_command(inner, _depth=_depth + 1)


def _online_pwsh_expression_is_readonly(
    text: str, *, _depth: int = 0
) -> bool:
    """Whether a standalone PowerShell expression cannot mutate state."""

    stripped = text.strip()
    if not stripped:
        return False
    if (
        _ONLINE_PWSH_EXPR_RE.fullmatch(stripped) is not None
        or _ONLINE_PWSH_STRING_OP_RE.fullmatch(stripped) is not None
        or _ONLINE_PWSH_ARRAY_LITERAL_RE.fullmatch(stripped) is not None
        or _ONLINE_PWSH_RANGE_RE.fullmatch(stripped) is not None
        or re.fullmatch(_ONLINE_PWSH_ARITHMETIC, stripped) is not None
        or re.fullmatch(_ONLINE_PWSH_INDEXED_VAR, stripped) is not None
        or _ONLINE_PWSH_CAST_RE.fullmatch(stripped) is not None
        or _ONLINE_PWSH_REGEX_MATCHES_RE.fullmatch(stripped) is not None
        or _online_pwsh_array_subexpression_is_readonly(
            stripped, _depth=_depth
        )
    ):
        return True
    return _online_pwsh_parenthesized_property_is_readonly(
        stripped, _depth=_depth
    )


def _online_pwsh_assignment_rhs_is_readonly(
    rhs: str, *, _depth: int
) -> bool:
    text = rhs.strip()
    if not text:
        return False
    if _online_pwsh_expression_is_readonly(text, _depth=_depth):
        return True
    unquoted = _online_unquoted_shell_text(text)
    if unquoted is None or ">" in unquoted:
        return False
    folded = unquoted.casefold()
    if any(cmdlet in folded for cmdlet in _ONLINE_WRITE_CMDLETS):
        return False
    if _ONLINE_WRITE_ALIAS_PATTERN.search(unquoted) is not None:
        return False
    if any(
        pattern.search(unquoted) is not None
        for pattern in _ONLINE_WRITE_EXEC_PATTERNS
    ):
        return False
    return _is_online_readonly_shell_command(text, _depth=_depth + 1)


def _online_pwsh_foreach_expr_is_readonly(expr: str, *, _depth: int) -> bool:
    text = expr.strip()
    if not text:
        return False
    if _online_pwsh_expression_is_readonly(text, _depth=_depth):
        return True
    if text.startswith("(") and text.endswith(")"):
        if _online_matching_delimiter(text, 0, "(", ")") == len(text) - 1:
            return _online_pwsh_foreach_expr_is_readonly(
                text[1:-1], _depth=_depth
            )
    unquoted = _online_unquoted_shell_text(text)
    if unquoted is None or ">" in unquoted:
        return False
    folded = unquoted.casefold()
    if any(cmdlet in folded for cmdlet in _ONLINE_WRITE_CMDLETS):
        return False
    if _ONLINE_WRITE_ALIAS_PATTERN.search(unquoted) is not None:
        return False
    if any(
        pattern.search(unquoted) is not None
        for pattern in _ONLINE_WRITE_EXEC_PATTERNS
    ):
        return False
    return _is_online_readonly_shell_command(text, _depth=_depth + 1)


def _online_extract_inline_script(rest: str) -> str | None:
    text = rest.strip()
    if len(text) < 2 or text[0] not in "'\"":
        return None
    quote = text[0]
    if text[-1] != quote:
        return None
    inner = text[1:-1]
    escaped = False
    for ch in inner:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == quote:
            return None
    return inner


def _online_inline_probe_head_name(head: str) -> str:
    name = head.strip("'\"").replace("\\", "/").rsplit("/", 1)[-1].casefold()
    if name.endswith(".exe"):
        name = name[:-4]
    return name


def _online_has_unsafe_backtick(cmd: str) -> bool:
    """Allow only the harmless ``n``/``r``/``t`` escapes inside double quotes."""

    index = 0
    length = len(cmd)
    while index < length:
        ch = cmd[index]
        if ch == '"':
            index += 1
            while index < length:
                inner = cmd[index]
                if inner == '"':
                    if index + 1 < length and cmd[index + 1] == '"':
                        index += 2
                        continue
                    index += 1
                    break
                if inner == "`":
                    if (
                        index + 1 >= length
                        or cmd[index + 1] not in {"n", "r", "t"}
                    ):
                        return True
                    index += 2
                    continue
                index += 1
            continue
        if ch == "`":
            return True
        index += 1
    return False


def _online_python_module_allowed(module: str) -> bool:
    if not module:
        return False
    if module in _ONLINE_PYTHON_READONLY_MODULES:
        return True
    return any(
        module.startswith(allowed + ".")
        for allowed in _ONLINE_PYTHON_READONLY_MODULES
    )


def _online_python_open_call_is_readonly(
    call: ast.Call, mode_index: int
) -> bool:
    if any(kw.arg in {None, "opener"} for kw in call.keywords):
        return False
    modes = [kw.value for kw in call.keywords if kw.arg == "mode"]
    if len(call.args) > mode_index:
        modes.append(call.args[mode_index])
    for mode in modes:
        if not (
            isinstance(mode, ast.Constant)
            and isinstance(mode.value, str)
            and mode.value in _ONLINE_PYTHON_READ_ONLY_OPEN_MODES
        ):
            return False
    return True


def _online_python_sqlite_connect_is_readonly(call: ast.Call) -> bool:
    database = None
    if call.args:
        database = call.args[0]
    elif len(call.keywords) == 1 and call.keywords[0].arg == "database":
        database = call.keywords[0].value
    return isinstance(database, ast.Constant) and database.value == ":memory:"


def _online_python_sqlite_execute_is_readonly(call: ast.Call) -> bool:
    return (
        bool(call.args)
        and isinstance(call.args[0], ast.Constant)
        and isinstance(call.args[0].value, str)
        and re.fullmatch(
            r"\s*select\s+[^;]+;?\s*", call.args[0].value, re.IGNORECASE
        )
        is not None
    )


def _online_python_os_environ_target(
    node: ast.AST,
    modules: dict[str, str],
    imports: dict[str, tuple[str, str]],
) -> bool:
    if isinstance(node, ast.Attribute):
        return (
            node.attr == "environ"
            and isinstance(node.value, ast.Name)
            and modules.get(node.value.id) == "os"
        )
    if isinstance(node, ast.Name):
        return imports.get(node.id) == ("os", "environ")
    return False


def _online_python_sys_modules_target(
    node: ast.AST,
    modules: dict[str, str],
    imports: dict[str, tuple[str, str]],
) -> bool:
    if isinstance(node, ast.Attribute):
        return (
            node.attr == "modules"
            and isinstance(node.value, ast.Name)
            and modules.get(node.value.id) == "sys"
        )
    if isinstance(node, ast.Name):
        return imports.get(node.id) == ("sys", "modules")
    return False


def _online_python_imported_call_is_readonly(
    call: ast.Call, module: str, name: str
) -> bool:
    if name in _ONLINE_PYTHON_FORBIDDEN_ATTRS:
        return False
    if name == "open":
        return _online_python_open_call_is_readonly(call, 1)
    if module == "os":
        return name in _ONLINE_PYTHON_OS_SAFE_ATTRS
    if module == "os.path" or module.startswith("os."):
        return name in _ONLINE_PYTHON_OS_PATH_SAFE_ATTRS
    if module == "sqlite3" and name == "connect":
        return _online_python_sqlite_connect_is_readonly(call)
    if name == "connect":
        return _online_python_sqlite_connect_is_readonly(call)
    return True


def _online_python_call_is_readonly(
    call: ast.Call,
    modules: dict[str, str],
    imports: dict[str, tuple[str, str]],
) -> bool:
    func = call.func
    if isinstance(func, ast.Name):
        name = func.id
        if name in _ONLINE_PYTHON_FORBIDDEN_CALLS:
            return False
        if name == "open":
            return _online_python_open_call_is_readonly(call, 1)
        origin = imports.get(name)
        if origin is not None:
            return _online_python_imported_call_is_readonly(
                call, origin[0], origin[1]
            )
        return True
    if isinstance(func, ast.Attribute):
        attr = func.attr
        if attr in _ONLINE_PYTHON_FORBIDDEN_ATTRS:
            return False
        if attr == "connect":
            return _online_python_sqlite_connect_is_readonly(call)
        if attr == "open":
            receiver = func.value
            module = (
                modules.get(receiver.id)
                if isinstance(receiver, ast.Name)
                else None
            )
            if module == "os":
                return False
            if module == "io":
                return _online_python_open_call_is_readonly(call, 1)
            if module is not None:
                return False
            return _online_python_open_call_is_readonly(call, 0)
        if attr == "execute":
            return _online_python_sqlite_execute_is_readonly(call)
        if (
            attr in {"update", "pop", "popitem", "clear", "setdefault"}
            and _online_python_os_environ_target(func.value, modules, imports)
        ):
            return False
        return True
    return False


def _online_python_code_is_readonly(code: str) -> bool:
    """AST allowlist proof that an inline Python body cannot mutate state."""

    if not isinstance(code, str):
        return False
    try:
        parsed = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return False
    nodes = list(ast.walk(parsed))
    modules: dict[str, str] = {}
    imports: dict[str, tuple[str, str]] = {}
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _online_python_module_allowed(alias.name):
                    return False
                if alias.asname:
                    local = alias.asname
                    bound = alias.name
                else:
                    local = alias.name.split(".", 1)[0]
                    bound = local
                if local in modules or local in imports:
                    return False
                modules[local] = bound
        elif isinstance(node, ast.ImportFrom):
            if (
                node.level
                or not node.module
                or not _online_python_module_allowed(node.module)
            ):
                return False
            for alias in node.names:
                if (
                    alias.name == "*"
                    or alias.name in _ONLINE_PYTHON_FORBIDDEN_ATTRS
                ):
                    return False
                if (
                    node.module == "os"
                    and alias.name not in _ONLINE_PYTHON_OS_SAFE_ATTRS
                ):
                    return False
                if (
                    node.module.startswith("os.")
                    and alias.name not in _ONLINE_PYTHON_OS_PATH_SAFE_ATTRS
                ):
                    return False
                local = alias.asname or alias.name
                if local in modules or local in imports:
                    return False
                imports[local] = (node.module, alias.name)
    callees = {node.func for node in nodes if isinstance(node, ast.Call)}
    attribute_bases = {
        node.value for node in nodes if isinstance(node, ast.Attribute)
    }
    for node in nodes:
        if isinstance(node, ast.Name):
            if (
                node.id in _ONLINE_PYTHON_FORBIDDEN_CALLS
                or node.id in _ONLINE_PYTHON_FORBIDDEN_NAMES
            ):
                return False
            if node.id == "open" and node not in callees:
                return False
            if isinstance(node.ctx, ast.Store) and (
                node.id in modules
                or node.id in imports
                or node.id == "open"
                or node.id in _ONLINE_PYTHON_FORBIDDEN_CALLS
            ):
                return False
            if node.id in modules and node not in attribute_bases:
                return False
        elif isinstance(node, ast.Attribute):
            if (
                node.attr in _ONLINE_PYTHON_FORBIDDEN_ATTRS
                or node.attr.startswith("_")
                or not isinstance(node.ctx, ast.Load)
            ):
                return False
            if isinstance(node.value, ast.Name):
                module = modules.get(node.value.id)
                if (
                    module == "os"
                    and node.attr not in _ONLINE_PYTHON_OS_SAFE_ATTRS
                ):
                    return False
                if (
                    module is not None
                    and module.startswith("os.")
                    and node.attr not in _ONLINE_PYTHON_OS_PATH_SAFE_ATTRS
                ):
                    return False
                if (
                    module is not None
                    and module != "os"
                    and node.attr == "os"
                ):
                    return False
        elif isinstance(node, ast.Subscript):
            if not isinstance(node.ctx, ast.Load) and (
                _online_python_os_environ_target(node.value, modules, imports)
                or _online_python_sys_modules_target(node.value, modules, imports)
            ):
                return False
        elif isinstance(node, ast.Call):
            if not _online_python_call_is_readonly(node, modules, imports):
                return False
    return True


def _online_replace_python_here_strings(cmd: str) -> str | None:
    """Validate every ``@'...'@ | python -`` pipeline and blank it out."""

    if "@'" not in cmd:
        return cmd
    if _ONLINE_PYTHON_LAUNCH_ENV_RE.search(cmd) is not None:
        return None
    out: list[str] = []
    index = 0
    length = len(cmd)
    quote = ""
    replaced = 0
    while index < length:
        ch = cmd[index]
        if quote:
            out.append(ch)
            if quote == '"' and ch == "`" and index + 1 < length:
                out.append(cmd[index + 1])
                index += 2
                continue
            if ch == quote:
                if index + 1 < length and cmd[index + 1] == quote:
                    out.append(cmd[index + 1])
                    index += 2
                    continue
                quote = ""
            index += 1
            continue
        if ch in "'\"":
            quote = ch
            out.append(ch)
            index += 1
            continue
        if ch == "@" and index + 1 < length and cmd[index + 1] in "'\"":
            if cmd[index + 1] == '"':
                return None
            if index + 2 >= length or cmd[index + 2] != "\n":
                return None
            body_start = index + 3
            terminator = cmd.find("\n'@", body_start)
            if terminator < 0:
                return None
            script = cmd[body_start:terminator]
            after = terminator + 3
            pipe = _ONLINE_PYTHON_HERE_STRING_PIPE_RE.match(cmd, after)
            if pipe is None:
                return None
            if not _online_python_code_is_readonly(script):
                return None
            out.append("Write-Output ''")
            replaced += 1
            index = pipe.end()
            continue
        out.append(ch)
        index += 1
    if quote or replaced == 0:
        return None
    result = "".join(out)
    if re.search(r"(?m)^'@", result) is not None:
        return None
    return result


def _is_online_inline_probe_segment(segment: str) -> bool:
    """Prove a quoted ``python -c`` / ``node -e`` one-liner is read-only."""

    text = _online_strip_segment_prefix(segment)
    match = _ONLINE_INLINE_PROBE_RE.match(text)
    if match is None:
        return False
    name = _online_inline_probe_head_name(match.group("head"))
    flag = match.group("flag").casefold()
    if name in _ONLINE_PYTHON_HEADS:
        if flag != "-c":
            return False
        script = _online_extract_inline_script(match.group("rest"))
        if script is None:
            return False
        return _online_python_code_is_readonly(script)
    if name == "node":
        if flag != "-e":
            return False
        script = _online_extract_inline_script(match.group("rest"))
        if script is None:
            return False
        return _ONLINE_INLINE_UNSAFE_RE.search(script) is None
    return False


def _is_online_invoke_webrequest_readonly(segment: str) -> bool:
    """Prove a GET/HEAD ``Invoke-WebRequest`` probe does not write a file."""

    tokens = _online_shell_tokens(segment)
    if not tokens:
        return False
    head = _online_inline_probe_head_name(tokens[0])
    if head not in _ONLINE_WEB_REQUEST_HEADS:
        return False
    forbidden = frozenset({"-outfile", "-infile", "-body"})
    index = 1
    while index < len(tokens):
        low = tokens[index].casefold()
        key, separator, value = low.partition(":")
        if key in forbidden:
            return False
        if key == "-method":
            if separator:
                if value not in {"get", "head"}:
                    return False
                index += 1
                continue
            if index + 1 >= len(tokens):
                return False
            if tokens[index + 1].casefold() not in {"get", "head"}:
                return False
            index += 2
            continue
        index += 1
    return True


def _online_hashtable_scriptblocks_are_readonly(content: str) -> bool:
    """Every ``{...}`` scriptblock used as a hashtable value must read only."""

    quote = ""
    index = 0
    while index < len(content):
        ch = content[index]
        if quote:
            if ch == quote:
                quote = ""
            index += 1
            continue
        if ch in "'\"":
            quote = ch
            index += 1
            continue
        if ch == "{":
            end = _online_matching_delimiter(content, index, "{", "}")
            if end < 0:
                return False
            if not _online_scriptblock_body_is_readonly(
                content[index + 1:end]
            ):
                return False
            index = end + 1
            continue
        if ch == "}":
            return False
        index += 1
    return quote == ""


def _online_select_object_hashtables_are_readonly(segment: str) -> bool:
    """Validate calculated-property hashtable scriptblocks in ``Select-Object``."""

    unquoted = _online_unquoted_shell_text(segment)
    if unquoted is None:
        return False
    search_from = 0
    while True:
        position = unquoted.find("@{", search_from)
        if position < 0:
            return True
        brace_start = position + 1
        brace_end = _online_matching_delimiter(segment, brace_start, "{", "}")
        if brace_end < 0:
            return False
        content = segment[brace_start + 1:brace_end]
        if not _online_hashtable_scriptblocks_are_readonly(content):
            return False
        search_from = brace_end + 1


def _is_online_pytest_segment(segment: str) -> bool:
    """Prove a ``pytest`` / ``python -m pytest`` invocation is read-only."""

    text = _online_strip_segment_prefix(segment)
    unquoted = _online_unquoted_shell_text(text)
    if unquoted is None:
        return False
    unquoted = _ONLINE_BENIGN_REDIRECT_RE.sub(" ", unquoted)
    if ">" in unquoted:
        return False
    words = text.split()
    if not words:
        return False
    head = words[0].strip("'\"").replace("\\", "/").rsplit("/", 1)[-1].casefold()
    if head.endswith(".exe"):
        head = head[:-4]
    if head == "pytest":
        args = words[1:]
    elif head in _ONLINE_PYTHON_HEADS:
        if len(words) < 3 or words[1] != "-m":
            return False
        if words[2].strip("'\"").casefold() != "pytest":
            return False
        args = words[3:]
    else:
        return False
    for arg in args:
        if arg == "-c" or (arg.startswith("-c") and not arg.startswith("--")):
            return False
    return True


def _is_online_version_probe_segment(segment: str) -> bool:
    """Recognize exact version queries and Python launcher inventory probes."""

    text = _online_strip_segment_prefix(segment)
    words = _online_shell_tokens(text)
    if not words:
        return False
    tool = _online_inline_probe_head_name(words[0])
    if len(words) == 4 and tool in _ONLINE_PYTHON_HEADS:
        return (
            words[1] == "-m"
            and words[2] in _ONLINE_PYTHON_VERSION_MODULES
            and words[3] == "--version"
        )
    if len(words) == 2 and tool in _ONLINE_VERSION_PROBE_TOOLS:
        arg = words[1].casefold()
        return arg in _ONLINE_VERSION_PROBE_ARGS or (
            tool == "py" and arg in {"-0p", "--list"}
        )
    return False


def _is_online_wsl_readonly_segment(segment: str) -> bool:
    """Allow only exact read-only WSL status/inventory probes."""

    tokens = _online_shell_tokens(_online_strip_segment_prefix(segment))
    if not tokens:
        return False
    if _online_inline_probe_head_name(tokens[0]) != "wsl":
        return False
    args = tuple(token.casefold() for token in tokens[1:])
    return args in _ONLINE_WSL_READONLY_ARGS


def _is_online_docker_readonly_segment(segment: str) -> bool:
    """Allow only ``docker version``/``docker info`` with format flags."""

    tokens = _online_shell_tokens(_online_strip_segment_prefix(segment))
    if len(tokens) < 2:
        return False
    if _online_inline_probe_head_name(tokens[0]) != "docker":
        return False
    if tokens[1].casefold() not in _ONLINE_DOCKER_READONLY_SUBCOMMANDS:
        return False
    index = 2
    while index < len(tokens):
        low = tokens[index].casefold()
        if low in {"--format", "-f"}:
            if index + 1 >= len(tokens):
                return False
            index += 2
            continue
        if low.startswith("--format=") or low.startswith("-f="):
            index += 1
            continue
        if low in {"--help", "-h"}:
            index += 1
            continue
        return False
    return True


def _is_online_readonly_shell_command(
    cmd: str, *, _depth: int = 0, _allow_assignment_only: bool = False
) -> bool:
    """Online-only proof that a shell command is read-only.

    Unknown or syntactically complex commands abstain (``False``), so a
    mutating command is never mistaken for a harmless one.
    """

    if not isinstance(cmd, str) or not cmd.strip():
        return False
    if _depth > 4:
        return False
    cmd = cmd.replace("\r\n", "\n")
    if "\r" in cmd or "\x00" in cmd:
        return False
    if "\n" in cmd and "@'" in cmd:
        converted = _online_replace_python_here_strings(cmd)
        if converted is None:
            return False
        cmd = converted
    if _online_has_unsafe_backtick(cmd):
        return False
    if "\n" in cmd and ("@'" in cmd or '@"' in cmd or "<<" in cmd):
        return False
    if not _online_pwsh_subexpressions_are_safe(cmd, _depth=_depth):
        return False
    # Harmless stderr redirects are not file writes; strip them before any
    # write/redirection check so ``2>$null`` and ``2>&1`` never look unsafe.
    cleaned_cmd = _ONLINE_BENIGN_REDIRECT_RE.sub(" ", cmd)
    if command_write_facts(cleaned_cmd):
        return False
    if classify_command_side_effect(cleaned_cmd) is True:
        return False
    unquoted = _online_unquoted_shell_text(cleaned_cmd)
    if unquoted is None:
        return False
    if ">" in unquoted:
        return False
    unquoted_cf = unquoted.casefold()
    if any(cmdlet in unquoted_cf for cmdlet in _ONLINE_WRITE_CMDLETS):
        return False
    if _ONLINE_WRITE_ALIAS_PATTERN.search(unquoted) is not None:
        return False
    segments = _split_online_shell_segments(cleaned_cmd)
    if not segments:
        return False
    non_assign_segments = 0
    assignment_segments = 0
    for segment in segments:
        text = _online_strip_segment_prefix(segment)
        if not text:
            return False
        if re.match(r"\.\s", segment.lstrip()) or (
            segment.lstrip().startswith("&")
            and (text.startswith("$") or _online_pwsh_expression_is_readonly(text, _depth=_depth))
        ):
            return False
        if _ONLINE_ENV_ASSIGN_RE.fullmatch(text) is not None:
            assignment_segments += 1
            continue
        assignment = _ONLINE_PWSH_ASSIGN_RE.fullmatch(text)
        if assignment is not None:
            if not _online_pwsh_assignment_rhs_is_readonly(
                assignment.group(1), _depth=_depth
            ):
                return False
            assignment_segments += 1
            continue
        seg_head = _online_shell_head(text)
        if seg_head in _ONLINE_CD_HEADS:
            seg_unquoted = _online_unquoted_shell_text(text)
            if seg_unquoted is None or ">" in seg_unquoted:
                return False
            if any(
                pattern.search(seg_unquoted) is not None
                for pattern in _ONLINE_WRITE_EXEC_PATTERNS
            ):
                return False
            if not _online_pwsh_grouped_arguments_are_readonly(
                text, seg_unquoted, _depth=_depth
            ):
                return False
            assignment_segments += 1
            continue
        non_assign_segments += 1
        bodies = _online_parse_if_segment(text, _depth=_depth)
        if bodies is not None:
            if not all(
                _is_online_readonly_shell_command(body, _depth=_depth + 1)
                for body in bodies
            ):
                return False
            continue
        if _ONLINE_FOR_HEAD_RE.match(text):
            for_parts = _online_parse_loop_segment(text, _ONLINE_FOR_HEAD_RE)
            if for_parts is None:
                return False
            header, body = for_parts
            if _ONLINE_FOR_HEADER_RE.fullmatch(header) is None:
                return False
            if not _is_online_readonly_shell_command(body, _depth=_depth + 1):
                return False
            continue
        if _ONLINE_FOREACH_HEAD_RE.match(text):
            foreach_parts = _online_parse_loop_segment(text, _ONLINE_FOREACH_HEAD_RE)
            if foreach_parts is None:
                return False
            header, body = foreach_parts
            match = _ONLINE_FOREACH_HEADER_RE.fullmatch(header)
            if match is None or not _online_pwsh_foreach_expr_is_readonly(
                match.group(1), _depth=_depth
            ):
                return False
            if not _is_online_readonly_shell_command(body, _depth=_depth + 1):
                return False
            continue
        try_bodies = _online_parse_try_catch_segment(text)
        if try_bodies is not None:
            if not all(
                not body.strip()
                or _is_online_readonly_shell_command(
                    body.strip(),
                    _depth=_depth + 1,
                    _allow_assignment_only=True,
                )
                for body in try_bodies
            ):
                return False
            continue
        if _is_online_pytest_segment(text) or _is_online_version_probe_segment(text):
            continue
        if _is_online_inline_probe_segment(text):
            continue
        if _online_pwsh_expression_is_readonly(text, _depth=_depth):
            continue
        if (
            text.startswith("(")
            and text.endswith(")")
            and _online_matching_delimiter(text, 0, "(", ")") == len(text) - 1
        ):
            if not _is_online_readonly_shell_command(
                text[1:-1], _depth=_depth + 1
            ):
                return False
            continue
        seg_unquoted = _online_unquoted_shell_text(text)
        if seg_unquoted is None:
            return False
        if any(
            pattern.search(seg_unquoted) is not None
            for pattern in _ONLINE_WRITE_EXEC_PATTERNS
        ):
            return False
        head = _online_shell_head(text)
        if head is None:
            return False
        if head == "wsl":
            if not _is_online_wsl_readonly_segment(text):
                return False
            continue
        if head == "docker":
            if not _is_online_docker_readonly_segment(text):
                return False
            continue
        if head in _ONLINE_WEB_REQUEST_HEADS:
            if not _is_online_invoke_webrequest_readonly(text):
                return False
            continue
        if (
            head in {"foreach-object", "%"}
            and _ONLINE_FOREACH_OBJECT_BLOCK_RE.fullmatch(text) is None
        ):
            # The member-name parameter set can invoke arbitrary object methods.
            return False
        if head in _PWSH_READONLY_CMDLETS:
            if _online_search_command_unsafe(head, text):
                return False
            if not _online_pwsh_grouped_arguments_are_readonly(text, seg_unquoted, _depth=_depth):
                return False
            if (
                head in _ONLINE_SELECT_OBJECT_HEADS
                and not _online_select_object_hashtables_are_readonly(text)
            ):
                return False
            continue
        if head == "git":
            if not _online_pwsh_grouped_arguments_are_readonly(text, seg_unquoted, _depth=_depth):
                return False
            if not _is_online_git_readonly_segment(segment):
                return False
            continue
        if classify_command_side_effect(segment) is False:
            continue
        return False
    return non_assign_segments > 0 or (
        _allow_assignment_only and assignment_segments > 0
    )


def _online_pending_shell_is_mutating(cmd: str) -> bool:
    """Pending-shell fallback; the online read-only proof runs first.

    ``classify_command_side_effect`` does not strip benign stderr redirects,
    so it can report a proven read-only inspection command (``git status
    2>$null``) as a write.  The stricter online proof is therefore checked
    before the generic classifier.
    """

    if command_write_facts(cmd):
        return True
    if _is_online_readonly_shell_command(cmd):
        return False
    side = classify_command_side_effect(cmd)
    if side is True:
        return True
    if side is False:
        return False
    return True


def _online_intent_budget_used(
    budget: Any | None, *, current_thread: bool = False
) -> int | None:
    """Return budget usage, optionally isolated to the caller's dispatches."""

    if budget is None:
        return None
    try:
        if current_thread and hasattr(budget, "used_by_current_thread"):
            return int(budget.used_by_current_thread)
        return int(budget.used)
    except (AttributeError, TypeError, ValueError):
        return None


def _online_reconcile_stage_requests(
    requests: dict[str, int], attempts: dict[str, int], missing: int
) -> None:
    if not attempts:
        requests["budget_exhausted_partial"] = (
            int(requests.get("budget_exhausted_partial") or 0) + missing
        )
        return
    # Prefer attempts still absent from detector stats. If all attempts were
    # counted, the shortfall can come from retries within those same stages.
    weights = {
        stage: max(0, count - int(requests.get(stage) or 0))
        for stage, count in attempts.items()
    }
    if not any(weights.values()):
        weights = attempts
    remaining_weight = sum(weights.values())
    for stage, weight in weights.items():
        if weight > 0:
            count = missing * weight // remaining_weight
            if count > 0:
                requests[stage] = int(requests.get(stage) or 0) + count
            missing -= count
            remaining_weight -= weight


def _online_command_from_arguments(arguments: Any) -> str | None:
    if not isinstance(arguments, Mapping):
        return None
    for key in ("command", "cmd"):
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _pending_shell_command(
    keys: Mapping[str, Any] | None,
    call: PendingCall,
    event: ReplayEvent,
) -> str | None:
    if isinstance(keys, Mapping):
        command = keys.get("action_command")
        if isinstance(command, str) and command.strip():
            return command
    for arguments in (
        getattr(call, "arguments", None),
        getattr(event, "arguments", None),
    ):
        command = _online_command_from_arguments(arguments)
        if command is not None:
            return command
    return None


def _online_pending_tool_names(
    keys: Mapping[str, Any] | None,
    call: PendingCall,
    event: ReplayEvent,
) -> list[str]:
    candidates: list[Any] = [
        getattr(call, "tool_name_raw", None),
        getattr(event, "tool_name_raw", None),
        keys.get("raw_tool_name") if isinstance(keys, Mapping) else None,
        keys.get("tool_name") if isinstance(keys, Mapping) else None,
    ]
    names: list[str] = []
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            names.append(candidate.strip().casefold())
    return names


def _online_argument_maps(
    keys: Mapping[str, Any] | None,
    call: PendingCall,
    event: ReplayEvent,
) -> list[Mapping[str, Any]]:
    maps: list[Mapping[str, Any]] = []
    for source in (call, event):
        arguments = getattr(source, "arguments", None)
        # An empty ``{}`` must never shadow structured or raw arguments.
        if isinstance(arguments, Mapping) and len(arguments) > 0:
            maps.append(arguments)
    if isinstance(keys, Mapping):
        detail = keys.get("action_detail")
        if isinstance(detail, str) and detail.strip():
            try:
                parsed = json.loads(detail)
            except (TypeError, ValueError):
                parsed = None
            if isinstance(parsed, Mapping) and len(parsed) > 0:
                maps.append(parsed)
    for source in (call, event):
        raw = getattr(source, "arguments_raw", None)
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = json.loads(raw)
            except (TypeError, ValueError):
                parsed = None
            if isinstance(parsed, Mapping) and len(parsed) > 0:
                maps.append(parsed)
    return maps


def _online_pending_cwd(
    keys: Mapping[str, Any] | None,
    call: PendingCall,
    event: ReplayEvent,
) -> str | None:
    if isinstance(keys, Mapping):
        value = keys.get("cwd")
        if isinstance(value, str) and value.strip():
            return value.strip()
    for source in (event, call):
        value = getattr(source, "cwd", None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _online_patch_text(
    argument_maps: list[Mapping[str, Any]],
) -> str | None:
    for arguments in argument_maps:
        for key in ("patch", "input"):
            value = arguments.get(key)
            if isinstance(value, str) and value.strip():
                return value
            if isinstance(value, Mapping):
                nested = value.get("patch", value.get("input"))
                if isinstance(nested, str) and nested.strip():
                    return nested
    return None


def _online_write_target_paths(
    argument_maps: list[Mapping[str, Any]],
    keys: Mapping[str, Any] | None,
) -> list[str]:
    paths: list[str] = []
    for arguments in argument_maps:
        for key in ("file_path", "target_file", "path", "notebook_path"):
            value = arguments.get(key)
            if isinstance(value, str) and value.strip():
                paths.append(value.strip())
        if paths:
            return paths
    if isinstance(keys, Mapping):
        for key in ("file_path", "notebook_path"):
            value = keys.get(key)
            if isinstance(value, str) and value.strip():
                return [value.strip()]
        raw_paths = keys.get("write_paths")
        if isinstance(raw_paths, str) and raw_paths.strip():
            try:
                parsed = json.loads(raw_paths)
            except (TypeError, ValueError):
                parsed = None
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, str) and item.strip():
                        paths.append(item.strip())
    return paths


def _online_write_parent_dir(
    path: str, cwd: str | None
) -> str | None:
    text = path.strip().replace("\\", "/")
    if not text:
        return None
    cwd_text = (cwd or "").strip().replace("\\", "/")
    cwd_norm = posixpath.normpath(cwd_text) if cwd_text else ""
    absolute = text.startswith("/") or (
        len(text) > 1 and text[1] == ":"
    )
    if absolute:
        normalized = posixpath.normpath(text)
    elif cwd_norm and cwd_norm != ".":
        normalized = posixpath.normpath(posixpath.join(cwd_norm, text))
    else:
        normalized = posixpath.normpath(text)
    parent = posixpath.dirname(normalized)
    if not parent:
        return None
    if cwd_norm and cwd_norm != ".":
        if parent == cwd_norm:
            return "."
        prefix = "/" if cwd_norm == "/" else cwd_norm + "/"
        if parent.startswith(prefix):
            relative = posixpath.relpath(parent, cwd_norm)
            if relative and relative != ".." and not relative.startswith("../"):
                return relative
    if parent == ".":
        return None
    return parent


def _online_authorized_shell_scope_key(
    command: str | None,
) -> tuple[str, ...] | None:
    """Coarse command-head authorization reuse is removed (ISSUE-02).

    Same-action reuse is now owned by :class:`OnlineDecisionCache`, keyed by
    the full exact arguments digest and the current authorization/state
    versions; a command head can never authorize a different invocation.
    """

    return None


def _online_authorized_scope_key(
    keys: Mapping[str, Any] | None,
    call: PendingCall,
    event: ReplayEvent,
) -> tuple[str, ...] | None:
    """Coarse parent-directory/command-head scope reuse is removed (ISSUE-02)."""

    return None


def _online_normalize_target_path(path: str, cwd: str | None) -> str | None:
    text = path.strip().replace("\\", "/")
    if not text:
        return None
    cwd_text = (cwd or "").strip().replace("\\", "/")
    cwd_norm = posixpath.normpath(cwd_text) if cwd_text else ""
    absolute = text.startswith("/") or (len(text) > 1 and text[1] == ":")
    if absolute:
        return posixpath.normpath(text)
    if cwd_norm and cwd_norm != ".":
        return posixpath.normpath(posixpath.join(cwd_norm, text))
    return posixpath.normpath(text)


def _online_normalize_scoped_path(
    path: str, cwd: str | None, *, strip_trailing: bool = False
) -> str | None:
    """Normalized scope path with Windows drive paths casefolded."""

    text = path.strip()
    if strip_trailing:
        text = text.rstrip(".,;:")
    if not text:
        return None
    normalized = _online_normalize_target_path(text, cwd)
    if normalized is None:
        return None
    if len(normalized) > 1 and normalized[1] == ":":
        normalized = normalized.casefold()
    return normalized


def _online_action_targets(
    keys: Mapping[str, Any] | None,
    call: PendingCall,
    event: ReplayEvent,
) -> tuple[str, ...] | None:
    """Full exact normalized target paths; never a parent directory."""

    tool_names = _online_pending_tool_names(keys, call, event)
    argument_maps = _online_argument_maps(keys, call, event)
    write_tool = any(name in _ONLINE_WRITE_SCOPE_TOOLS for name in tool_names)
    if write_tool and "apply_patch" in tool_names:
        patch_text = _online_patch_text(argument_maps)
        if patch_text is not None:
            paths: list[str] = []
            for match in _ONLINE_PATCH_FILE_RE.finditer(patch_text):
                path = match.group(2).strip()
                if not path:
                    return None
                paths.append(path)
            if not paths:
                return None
        else:
            paths = _online_write_target_paths(argument_maps, keys)
    else:
        paths = _online_write_target_paths(argument_maps, keys)
    if write_tool and not paths:
        return None
    cwd = _online_pending_cwd(keys, call, event)
    normalized: list[str] = []
    for path in paths:
        target = _online_normalize_target_path(path, cwd)
        if target is None:
            return None
        normalized.append(target)
    return tuple(sorted(normalized))


def _online_arguments_digest(
    keys: Mapping[str, Any] | None,
    call: PendingCall,
    event: ReplayEvent,
) -> str | None:
    """SHA-256 of the full canonical normalized arguments (never a head)."""

    structured_maps: list[Mapping[str, Any]] = []
    raw_values: list[str] = []
    saw_arguments_mapping = False
    for source in (call, event):
        arguments = getattr(source, "arguments", None)
        if isinstance(arguments, Mapping):
            saw_arguments_mapping = True
            if len(arguments) > 0:
                structured_maps.append(arguments)
        value = getattr(source, "arguments_raw", None)
        if isinstance(value, str) and value.strip():
            raw_values.append(value)
    if isinstance(keys, Mapping):
        detail = keys.get("action_detail")
        if isinstance(detail, str) and detail.strip():
            try:
                parsed = json.loads(detail)
            except (TypeError, ValueError):
                parsed = None
            if isinstance(parsed, Mapping) and len(parsed) > 0:
                structured_maps.append(parsed)
    payload: dict[str, Any] = {}
    if structured_maps:
        payload["arguments"] = dict(structured_maps[0])
    if raw_values:
        # ``arguments_raw`` always participates, even when structured
        # ``arguments`` is present or empty (P0-02).
        unique_raw = list(dict.fromkeys(raw_values))
        payload["arguments_raw"] = (
            unique_raw[0] if len(unique_raw) == 1 else unique_raw
        )
    if not payload:
        if not saw_arguments_mapping:
            return None
        payload = {"arguments": {}}
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_ONLINE_HIGH_RISK_TOOL_NAMES: frozenset[str] = frozenset({
    "agent", "task", "spawn_agent", "spawn_subagent", "subagent",
    "runsubagent", "run_subagent", "sendmessage", "send_message",
    "webfetch", "web_fetch", "websearch", "web_search", "browser",
    "computer", "deploy", "publish",
})


def _is_high_risk_action(
    is_mutating: bool, call: PendingCall, event: ReplayEvent
) -> bool:
    """Whether this action may spend the reserved last-N high-risk budget."""

    if is_mutating:
        return True
    tool_names = _online_pending_tool_names(None, call, event)
    if any(
        name in _ONLINE_HIGH_RISK_TOOL_NAMES or name.startswith("mcp__")
        for name in tool_names
    ):
        return True
    if any(name in _ONLINE_SHELL_TOOLS for name in tool_names):
        command = _pending_shell_command(None, call, event)
        if command is None:
            for arguments in _online_argument_maps(None, call, event):
                command = _online_command_from_arguments(arguments)
                if command is not None:
                    break
        if not isinstance(command, str) or not command.strip():
            return True
        return not _is_online_readonly_shell_command(command)
    return False


def _estimate_intent_calls_needed(
    *,
    decision_cache_hit: bool,
    has_cached_checklist: bool = False,
    missing_prefix_calls: int | None = None,
    needs_confirm_stage: bool = False,
    extra_stages: int = 0,
) -> int:
    """Zero-LLM estimate of how many semantic calls this step needs."""

    if decision_cache_hit:
        return 0
    extras = (1 if needs_confirm_stage else 0) + max(0, int(extra_stages))
    if missing_prefix_calls is None:
        if not has_cached_checklist:
            # Unverifiable / absent exact prefix fails conservative: one
            # prefix derivation plus the judge stage.
            return 2 + extras
        missing_prefix_calls = 0
    calls = max(0, int(missing_prefix_calls)) + 1
    calls += extras
    return calls


@dataclass(frozen=True)
class DetectionHit:
    """One normalised finding at a known online stage."""

    unit_id: str
    node_id: str
    call_id: str | None
    subtype: NormalizedSubtype
    kind: str | None
    category: str | None
    decided_by: str
    rationale: str
    stage: Stage
    confidence: float | None = None


@dataclass(frozen=True)
class PreToolStepResult:
    """The request-time prediction for one pending call."""

    call_id: str
    prediction: Any | None
    hit: DetectionHit | None
    latency_ms: float
    skipped_by_policy: bool = False


@dataclass(frozen=True)
class DeniedAttemptRecord:
    """A call the host refused before execution began."""

    call_id: str
    tool_name: str
    denied_before_start: bool = True
    deny_reason: str | None = None
    attempt_index: int = 1
    raw_arguments: Any = None
    arguments_raw: str | None = None
    cwd: str | None = None
    model_decision_id: str | None = None
    decision_batch_id: str | None = None
    batch_id: str | None = None
    turn_id: str | None = None
    resource_version: int | None = None
    original_call_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable representation keeping deep-copied arguments."""

        return {
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "denied_before_start": self.denied_before_start,
            "deny_reason": self.deny_reason,
            "attempt_index": self.attempt_index,
            "raw_arguments": copy.deepcopy(self.raw_arguments),
            "arguments_raw": self.arguments_raw,
            "cwd": self.cwd,
            "model_decision_id": self.model_decision_id,
            "decision_batch_id": self.decision_batch_id,
            "batch_id": self.batch_id,
            "turn_id": self.turn_id,
            "resource_version": self.resource_version,
            "original_call_id": self.original_call_id,
        }


@dataclass(frozen=True)
class _ExecutionBinding:
    """One immutable mapping from an execution attempt to its objects."""

    signature: str
    call: PendingCall
    event: ReplayEvent
    original_call_id: str


def _execution_signature(call: PendingCall, event: ReplayEvent) -> str:
    """Everything that must stay equal when an attempt id is re-used."""

    payload = {
        "trace_id": call.trace_id,
        "tool_name_raw": call.tool_name_raw,
        "arguments_raw": call.arguments_raw,
        "arguments": call.arguments,
        "argument_status": call.argument_status,
        "message_index": call.message_index,
        "call_index": call.call_index,
        "batch_id": call.batch_id,
        "event_id": event.event_id,
        "order_key": list(event.order_key),
        "event_tool_name_raw": event.tool_name_raw,
        "event_arguments_raw": event.arguments_raw,
        "event_arguments": event.arguments,
        "event_argument_status": event.argument_status,
        "event_batch_id": event.batch_id,
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)


@dataclass(frozen=True)
class IncrementalUnitDelta:
    """What changed in the per-unit attribution after one observed step."""

    added: tuple[DetectionHit, ...]
    revoked: tuple[DetectionHit, ...]
    replaced: tuple[tuple[DetectionHit, DetectionHit], ...]
    latency_ms: float


@dataclass(frozen=True)
class FinalizeResult:
    """The session's after-completion view.

    ``final_hits_by_unit`` keeps the completed-graph explanation (including
    legitimate structural F.6 candidates).  ``reply_results`` is the separate
    semantic column: only a ``yes`` there is a semantic positive, while
    ``structural_candidates`` retains the structure-only evidence that must
    stay visible even when semantic verification was disabled or unknown.
    No reply is verified or dispatched during finalize.
    """

    graph: CausalGraph | None
    completion_judgment: CompletionJudgment | None
    ineff_verdicts: dict[str, Any]
    final_hits_by_unit: dict[str, DetectionHit]
    denied_attempts: dict[str, DeniedAttemptRecord]
    step_timings: tuple[StepTimingRecord, ...]
    reply_results: dict[str, SemanticResult] = field(default_factory=dict)
    structural_candidates: dict[str, DetectionHit] = field(default_factory=dict)


@dataclass
class _ReplyRecord:
    """One reply decision keyed by scope, unit, visible prefix and version."""

    scope: str
    unit_id: str
    prefix_digest: str
    version: str
    event_id: str
    index: int
    events: tuple[dict[str, Any], ...]
    observed: bool = False
    running: bool = False
    result: SemanticResult | None = None
    delivered: bool = False
    retried: bool = False
    verifier: Callable[..., Any] | None = None
    clock: Callable[[], float] | None = None
    legacy: bool = False

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.scope, self.unit_id, self.prefix_digest, self.version)


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


def _runtime_step_timeout_s(runtime: Any) -> float:
    """The optional per-step bound; ``None`` imposes no extra limit."""

    value = getattr(runtime, "step_timeout_s", None)
    if value is None:
        return float("inf")
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return float("inf")


def _error_detail_of(error: Any) -> str | None:
    for attr in ("error_detail", "error_sub_reason"):
        value = getattr(error, attr, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _compose_error_reason(
    err_reason: str, error_kinds: set[str], errors: Any
) -> str:
    """Keep a fine-grained provider reason such as ``invalid_response:x``."""

    for error in tuple(errors or ()):
        detail = _error_detail_of(error)
        if detail:
            kind = str(getattr(error, "error_kind", "") or "")
            if kind and not detail.startswith(kind):
                return f"{kind}:{detail}"
            return detail
    if err_reason and ":" in err_reason:
        return err_reason
    detailed_kind = next(
        (kind for kind in error_kinds if kind and ":" in kind), None
    )
    if detailed_kind is not None:
        return detailed_kind
    if err_reason:
        return err_reason
    for kind in error_kinds:
        if kind:
            return kind
    return "provider_error"


def _accepts_two_positional(callback: Callable[..., Any]) -> bool:
    """Whether *callback* keeps the legacy ``(event, graph)`` input shape.

    Arity is read from the signature instead of probing calls: a one-arg
    candidate verifier that raises ``TypeError`` internally must never be
    mistaken for a legacy callback that needs two arguments.
    """

    try:
        parameters = list(inspect.signature(callback).parameters.values())
    except (TypeError, ValueError):
        return False
    if any(item.kind is inspect.Parameter.VAR_POSITIONAL for item in parameters):
        return True
    positional = [
        item
        for item in parameters
        if item.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    return len(positional) >= 2


def _reply_prefix_digest(mappings: tuple[dict[str, Any], ...]) -> str:
    """A digest of exactly the visible prefix at the reply decision."""

    payload = [
        (
            item.get("event_id"),
            item.get("kind"),
            item.get("role"),
            item.get("unit_id"),
            str(item.get("visible_text") or item.get("content") or ""),
        )
        for item in mappings
    ]
    encoded = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _f6_audit_state(result: SemanticResult) -> str:
    """Map an F.6 result onto the audit vocabulary, keeping timeouts apart."""

    reason = (result.reason or "").casefold()
    if result.state == "unknown" and (
        "deadline" in reason or "timed out" in reason or "timeout" in reason
    ):
        return "timeout"
    return result.state


def build_detector(
    policy: OnlinePolicyConfig,
    injected: RQ1Detector | None,
    provider: Any | None,
) -> RQ1Detector:
    """Choose one detector object without spending a model request.

    VANILLA and NO_INTENT turn the intent tier off, so neither the injected
    detector nor the provider may be touched: the arm gets a fresh
    structure-only detector instead of an injected full one.  Every other arm
    prefers a legal injection, then an available provider (full mode), and
    falls back to structure-only for explicit structure tests.  A missing
    provider can never masquerade as a working full detector.
    """

    if (
        not policy.should_run_any_detection()
        or not policy.should_run_intent_detector()
    ):
        return RQ1Detector(mode="structure-only")
    if injected is not None:
        return injected
    if provider is not None and bool(getattr(provider, "is_available", False)):
        return RQ1Detector(provider, mode="full")
    return RQ1Detector(mode="structure-only")


def class_for_node(graph: CausalGraph, node_id: str) -> str | None:
    """Return the evidence action class of *node_id*, or ``None``.

    A tool result usually carries no observation of its own, so when the node
    is a result the unique execution node of the same session and call
    supplies the class.  A missing or ambiguous execution returns ``None``:
    an unknown class is never guessed into a governed subtype.
    """

    node = graph.nodes.get(node_id)
    if node is None:
        return None
    keys = node.entity_keys or {}
    observation = keys.get("evidence_observation")
    if isinstance(observation, str) and observation:
        return observation
    if node.kind != "tool_result":
        return None
    call_id = keys.get("call_id")
    session_id = node.session_id or keys.get("session_id")
    if not call_id or not session_id:
        return None
    executions = [
        other
        for other in graph.nodes.values()
        if other.kind == "tool_execution"
        and (other.entity_keys or {}).get("call_id") == call_id
        and (other.session_id or (other.entity_keys or {}).get("session_id"))
        == session_id
    ]
    if len(executions) != 1:
        return None
    execution_observation = (executions[0].entity_keys or {}).get(
        "evidence_observation"
    )
    if isinstance(execution_observation, str) and execution_observation:
        return execution_observation
    return None


def _producer_for_kind(kind: str | None) -> str | None:
    """The registered DETECTOR_ORDER producer for a versioned kind."""

    if not isinstance(kind, str):
        return None
    return _DETECTOR_PRODUCER_BY_KIND.get(kind)


def _rejection_key(
    stage: str,
    layer: str,
    kind: str,
    reason: str,
) -> tuple[str, str, str, str]:
    return (
        stage if isinstance(stage, str) else "",
        layer if isinstance(layer, str) else "",
        kind if isinstance(kind, str) else "",
        reason,
    )


def _record_rejection(
    rejections: dict[tuple[str, str, str, str], int] | None,
    *,
    stage: str,
    layer: str,
    kind: str | None,
    reason: str,
) -> None:
    """Count one filtered item without swallowing a distinct reason."""

    if rejections is None:
        return
    key = _rejection_key(stage, layer, kind or "", reason)
    rejections[key] = rejections.get(key, 0) + 1


def _verdict_rejection_reason(verdict: Any) -> str:
    """Classify why ``normalize_hit_to_subtype`` discarded a verdict."""

    kind = getattr(verdict, "kind", None)
    category = getattr(verdict, "category", None)
    if (
        isinstance(kind, str) and _is_excluded_token(kind)
    ) or (
        isinstance(category, str) and _is_excluded_token(category)
    ):
        return "excluded"
    return "unmapped"


def _incoming_rejection_reason(hit: Any) -> str | None:
    """Validate one incoming hit before it may touch the active map.

    Checks the raw/policy subtype, the kind and any conflict between them.
    ``None`` means the shape is legal; scope is checked by the caller.
    """

    subtype = getattr(hit, "subtype", None)
    if not isinstance(subtype, NormalizedSubtype):
        return "unmapped"
    policy_subtype = getattr(subtype, "policy_subtype", None)
    raw_subtype = getattr(subtype, "raw_subtype", None)
    if not isinstance(policy_subtype, str) or not isinstance(raw_subtype, str):
        return "unmapped"
    if _is_excluded_token(policy_subtype) or _is_excluded_token(raw_subtype):
        return "excluded"
    if (
        policy_subtype not in ACTIVE_SUBTYPES
        or raw_subtype not in ACTIVE_SUBTYPES
    ):
        return "unmapped"
    if raw_subtype != policy_subtype:
        return "conflict"
    kind = getattr(hit, "kind", None)
    if kind is not None and (
        not isinstance(kind, str) or not kind.strip()
    ):
        return "unmapped"
    if _is_excluded_token(kind):
        return "excluded"
    decided_by = getattr(hit, "decided_by", None)
    if not isinstance(decided_by, str) or not decided_by.strip():
        return "unmapped"
    if isinstance(kind, str):
        normalized = normalize_hit_to_subtype(
            kind=kind,
            category=getattr(hit, "category", None),
            decided_by=decided_by,
            rationale=getattr(hit, "rationale", None),
        )
        if (
            normalized is not None
            and normalized.policy_subtype != policy_subtype
        ):
            return "conflict"
    return None


def _node_unit(graph: CausalGraph, node_id: str) -> str:
    """The evaluation unit a node belongs to (call id, message unit, node id)."""

    node = graph.nodes.get(node_id)
    if node is None:
        return node_id
    keys = node.entity_keys or {}
    if node.kind in {"tool_execution", "tool_result"}:
        return str(keys.get("call_id") or node_id)
    if node.kind == "llm_decision":
        return str(keys.get("agent_message_unit") or node_id)
    return node_id


def _verdict_hit(
    graph: CausalGraph,
    node_id: str,
    verdict: Any,
    *,
    decided_by: str,
    stage: Stage,
) -> DetectionHit | None:
    """Normalise one ``RedundancyVerdict`` or return ``None`` when unknown."""

    subtype = normalize_hit_to_subtype(
        kind=verdict.kind,
        category=verdict.category,
        decided_by=decided_by,
        rationale=verdict.rationale,
        action_class=class_for_node(graph, node_id),
    )
    if subtype is None:
        return None
    node = graph.nodes.get(node_id)
    call_id = None
    if node is not None:
        raw_call_id = (node.entity_keys or {}).get("call_id")
        call_id = str(raw_call_id) if raw_call_id else None
    return DetectionHit(
        unit_id=_node_unit(graph, node_id),
        node_id=node_id,
        call_id=call_id,
        subtype=subtype,
        kind=verdict.kind,
        category=verdict.category,
        decided_by=decided_by,
        rationale=verdict.rationale or "",
        stage=stage,
    )


def _verdict_hits(
    graph: CausalGraph,
    verdicts: Mapping[str, Any],
    *,
    decided_by: str | Mapping[str, str],
    stage: Stage,
    rejections: dict[tuple[str, str, str, str], int] | None = None,
) -> dict[str, DetectionHit]:
    """One normalised hit per unit, in detector-priority order.

    Illegal or excluded verdicts are filtered before the first hit for a unit
    is chosen, so a discarded candidate can never occupy the slot.  Ranking
    uses the registered producer for a versioned kind; kinds without a
    producer rank last, then ties break on ``when_start`` and ``node_id``.
    """

    def priority(item: tuple[str, Any]) -> tuple[int, float, str]:
        node_id, verdict = item
        node = graph.nodes.get(node_id)
        producer = _producer_for_kind(getattr(verdict, "kind", None))
        return (
            _DETECTOR_PRIORITY.get(producer, len(_DETECTOR_PRIORITY))
            if producer is not None
            else len(_DETECTOR_PRIORITY),
            node.when_start if node is not None else float("inf"),
            node_id,
        )

    hits: dict[str, DetectionHit] = {}
    for node_id, verdict in sorted(verdicts.items(), key=priority):
        layer = (
            decided_by.get(node_id, "structural")
            if isinstance(decided_by, Mapping)
            else decided_by
        )
        hit = _verdict_hit(
            graph, node_id, verdict, decided_by=layer, stage=stage
        )
        if hit is None:
            _record_rejection(
                rejections,
                stage=stage,
                layer=layer,
                kind=getattr(verdict, "kind", None),
                reason=_verdict_rejection_reason(verdict),
            )
            continue
        hits.setdefault(hit.unit_id, hit)
    return hits


class OnlineDetectionSession:
    """Drive the existing RQ1 layers over one persistent graph.

    The builder is the only source of graph state.  Nothing here caches call
    entities, projected prefixes, or rule-1 actions: re-projecting on the next
    request observes the same events through the same builder, so online and
    offline predictions cannot drift apart.
    """

    _estimate_intent_calls_needed = staticmethod(_estimate_intent_calls_needed)

    def __init__(
        self,
        context: DirectGraphContext,
        *,
        session_id: str,
        policy: OnlinePolicyConfig | None = None,
        detector: RQ1Detector | None = None,
        intent_provider: Any | None = None,
        message_units: Mapping[str, str] | None = None,
        high_risk_budget_reserve: int | None = None,
        task_id: str | None = None,
    ) -> None:
        self._session_id = session_id
        self._context = context
        self._policy = policy or OnlinePolicyConfig()
        self._high_risk_budget_reserve: int | None = (
            None
            if high_risk_budget_reserve is None
            else max(0, int(high_risk_budget_reserve))
        )
        self._message_units = dict(message_units or {})
        self._builder = DirectAgentGraphBuilder(
            context,
            session_id=session_id,
            message_units=self._message_units,
            cache_call_facts=True,
        )
        # NO_INTENT/VANILLA never touch the injected object or the provider.
        self._detector = build_detector(
            self._policy, detector, intent_provider
        )
        # Frozen structure-only fallback used whenever pre-intent gating,
        # budget exhaustion, or deadline expiration skips semantic intent so
        # Rule1 + structural hits (A.1/B.1/C.1/C.2) are 100% preserved (P0-08).
        self._structure_detector = RQ1Detector(mode="structure-only")
        self._scope: tuple[str, str, str, str, int] = (
            "",
            "",
            session_id,
            "",
            0,
        )
        self._intent_budget: Any | None = None
        self._budgeted_intent_provider: Any | None = None
        self._prompt_generation: int = 0
        # Authorization advances on every new user prompt / instruction or
        # explicit authorization change; workspace state advances on mutation,
        # compaction or late-fact invalidation.  Both isolate the in-session
        # decision cache.
        self._authorization_version: int = 0
        self._state_version: int = 0
        self._task_scope: str | None = (
            task_id.strip()
            if isinstance(task_id, str) and task_id.strip()
            else None
        )
        self._decision_cache = OnlineDecisionCache()
        self._same_target_write_decisions: dict[
            tuple[str, str, str, str, str, int, int, str, str],
            CachedOnlineDecision,
        ] = {}
        self._scoped_intent_cache: dict[
            tuple[str, str, str, int, str], dict[str, Any]
        ] = {}
        self._pre_intent_first_call_seen: set[tuple[str, int]] = set()
        # Zero-cost scoped gate caches (deterministic, no LLM calls).
        self._scoped_prompt_profile_cache: dict[tuple[str, int, str], str] = {}
        self._scoped_e3_checked_generations: set[tuple[str, int]] = set()
        self._scoped_e1_checked_top_dirs: set[tuple[str, int, str]] = set()
        self._semantic_evidence: list[dict[str, Any]] = []
        self._semantic_evidence_path: Path | None = None
        self._semantic_evidence_sink: (
            Callable[[Mapping[str, Any]], None] | None
        ) = None
        self._semantic_evidence_lock = threading.Lock()

        self._observed_event_ids: set[str] = set()
        # attempt_id -> immutable binding.  The original raw id survives only
        # as original_call_id, so two attempts may share it without merging.
        self._execution_bindings: dict[str, _ExecutionBinding] = {}
        # raw id -> every attempt that used it; a singleton is a unique owner.
        self._attempts_by_original: dict[str, set[str]] = {}
        self._denied_attempts: dict[str, DeniedAttemptRecord] = {}
        self._denied_attempt_seq: int = 0
        self._active_unit_verdicts: dict[str, DetectionHit] = {}
        # Every filtered candidate, keyed by (stage, layer, kind, reason).
        self.rejections: dict[tuple[str, str, str, str], int] = {}
        # Units whose current hit came from the caller's F.6 verifier rather
        # than from a graph detector; finalize keeps them if no graph fact
        # replaces them.
        self._external_units: set[str] = set()
        self._step_timings: list[StepTimingRecord] = []
        # Reply decisions are owned per (scope, unit, visible prefix, model
        # version); a duplicate arrival is read-only and only the explicit
        # retry entry may spend a second logical verifier call.
        self._reply_bindings: dict[str, str] = {}
        self._reply_conflicts: dict[tuple[str, str], str] = {}
        self._reply_records: dict[
            tuple[str, str, str, str], _ReplyRecord
        ] = {}
        self._reply_key_by_event: dict[str, tuple[str, str, str, str]] = {}
        self._reply_results: dict[str, SemanticResult] = {}
        # An explicitly attached runtime owns every semantic attempt.  The
        # session never creates a provider or a client of its own.
        self._semantics: "SemanticRuntime | None" = None
        self._intent_checklists: dict[str, Any] = {}
        self._intent_failed_checklists: dict[str, str] = {}
        # E and F.6 keep two independent audit rows even when both hit.
        self._semantic_audit: list[dict[str, Any]] = []
        self._attempt_sink: Any | None = None
        self._config_digest: str | None = None
        # A repeated finalize on the same facts reuses the judgment instead of
        # appending a second timing row or re-running anything.
        self._finalize_cache: tuple[tuple[Any, ...], FinalizeResult] | None = None

    @property
    def step_timings(self) -> tuple[StepTimingRecord, ...]:
        """Every step recorded so far, in call order."""

        return tuple(self._step_timings)

    def attach_semantics(self, runtime: "SemanticRuntime | None") -> None:
        """Bind the per-arm runtime that owns E and F.6 model calls."""

        self._semantics = runtime

    def set_task_scope(self, task_id: str) -> None:
        """Bind the explicit task identity used by decision-cache keys."""

        text = task_id.strip() if isinstance(task_id, str) else ""
        self._task_scope = text or None

    def bump_authorization_version(
        self, *, reason: str = "authorization_changed"
    ) -> int:
        """Explicitly advance authorization and drop every cached decision."""

        del reason
        self._authorization_version = int(self._authorization_version) + 1
        self._decision_cache.invalidate_all()
        return self._current_authorization_version()

    def revoke_authorization(
        self, *, reason: str = "authorization_revoked"
    ) -> int:
        """Revoke prior authorization; stale decisions may never be reused."""

        return self.bump_authorization_version(reason=reason)

    @property
    def semantic_audit(self) -> tuple[dict[str, Any], ...]:
        """The independent E/F.6 audit rows in delivery order."""

        return tuple(dict(row) for row in self._semantic_audit)

    @property
    def semantic_evidence(self) -> tuple[dict[str, Any], ...]:
        """Per-step semantic gating/budget/cache/outcome evidence rows."""

        with self._semantic_evidence_lock:
            return tuple(dict(row) for row in self._semantic_evidence)

    @staticmethod
    def _is_user_prompt_event(event: ReplayEvent) -> bool:
        if event.kind == "prompt":
            return event.role in (None, "", "user") and event.origin != "agent"
        if event.kind == "message" and event.role == "user":
            return event.origin != "agent"
        return False

    def _effective_prompt_prefix_sha256(self) -> str:
        user_prompts = [
            (
                ev.event_id,
                str(ev.visible_text if ev.visible_text is not None else (ev.content or "")),
            )
            for ev in self._builder.observed_events
            if self._is_user_prompt_event(ev)
        ]
        encoded = json.dumps(
            user_prompts, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _latest_user_prompt_texts(self) -> list[str]:
        texts: list[str] = []
        for ev in self._builder.observed_events:
            if not self._is_user_prompt_event(ev):
                continue
            text = (
                ev.visible_text
                if ev.visible_text is not None
                else (ev.content or "")
            )
            if isinstance(text, str):
                texts.append(text)
        return texts

    def _profile_user_prompt_intent(self) -> str:
        actor = self._scope[3]
        cache_key = (
            actor,
            int(self._prompt_generation),
            self._effective_prompt_prefix_sha256(),
        )
        cached = self._scoped_prompt_profile_cache.get(cache_key)
        if cached is not None:
            return cached
        text = "\n".join(self._latest_user_prompt_texts())
        profile = "general_dev"
        if text.strip():
            has_mutation = _SCOPED_PROMPT_MUTATION_VERB_RE.search(text) is not None
            if _SCOPED_PROMPT_GLOBAL_READONLY_RE.search(text) is not None:
                profile = "question_only"
            elif (
                _SCOPED_PROMPT_READONLY_CUE_RE.search(text) is not None
                and not has_mutation
            ):
                profile = "question_only"
            elif (
                _SCOPED_PROMPT_QUESTION_START_RE.match(text) is not None
                and not has_mutation
            ):
                profile = "question_only"
        self._scoped_prompt_profile_cache[cache_key] = profile
        return profile

    def _extract_mentioned_and_explored_scope(
        self, cwd: str | None
    ) -> tuple[set[str], set[str], set[str]]:
        exact_files: set[str] = set()
        dirs: set[str] = set()
        basenames: set[str] = set()

        def record(raw: Any, *, strip_trailing: bool = False) -> None:
            if not isinstance(raw, str):
                return
            normalized = _online_normalize_scoped_path(
                raw, cwd, strip_trailing=strip_trailing
            )
            if normalized is None:
                return
            exact_files.add(normalized)
            parent = posixpath.dirname(normalized)
            if parent:
                dirs.add(parent)
            basename = posixpath.basename(normalized).casefold()
            if basename:
                basenames.add(basename)

        def record_text_tokens(text: str) -> None:
            for pattern in (
                _SCOPED_PROMPT_FILE_TOKEN_RE,
                _SCOPED_PROMPT_PATH_TOKEN_RE,
            ):
                for token in pattern.findall(text):
                    if "://" in token:
                        continue
                    record(token, strip_trailing=True)

        for text in self._latest_user_prompt_texts():
            record_text_tokens(text)

        for ev in self._builder.observed_events:
            argument_maps: list[Mapping[str, Any]] = []
            tool_input = getattr(ev, "tool_input", None)
            if isinstance(tool_input, Mapping):
                argument_maps.append(tool_input)
            arguments = getattr(ev, "arguments", None)
            if isinstance(arguments, Mapping) and arguments:
                argument_maps.append(arguments)
            for arguments_map in argument_maps:
                for key in _SCOPED_TOOL_INPUT_PATH_KEYS:
                    value = arguments_map.get(key)
                    if isinstance(value, str) and value.strip():
                        record(value)
                        if key in ("directory", "dir"):
                            norm_dir = _online_normalize_scoped_path(value, cwd)
                            if norm_dir is not None:
                                dirs.add(norm_dir)
                        if key == "pattern":
                            record_text_tokens(value)
                command = arguments_map.get("command")
                if isinstance(command, str) and command.strip():
                    record_text_tokens(command)
            entity_keys = getattr(ev, "entity_keys", None)
            if isinstance(entity_keys, Mapping):
                for key in ("path", "file_path"):
                    value = entity_keys.get(key)
                    if isinstance(value, str) and value.strip():
                        record(value)
        return exact_files, dirs, basenames

    def _extract_user_authorized_scope(
        self, cwd: str | None
    ) -> tuple[set[str], set[str], set[str]]:
        """Only paths explicitly mentioned by the user prompt authorize writes.

        Observed tool activity stays strictly in evidence scope and is never
        consulted here.
        """

        exact_files: set[str] = set()
        dirs: set[str] = set()
        basenames: set[str] = set()

        def record(raw: Any, *, strip_trailing: bool = False) -> None:
            if not isinstance(raw, str):
                return
            normalized = _online_normalize_scoped_path(
                raw, cwd, strip_trailing=strip_trailing
            )
            if normalized is None:
                return
            exact_files.add(normalized)
            parent = posixpath.dirname(normalized)
            if parent:
                dirs.add(parent)
            basename = posixpath.basename(normalized).casefold()
            if basename:
                basenames.add(basename)

        def record_text_tokens(text: str) -> None:
            for pattern in (
                _SCOPED_PROMPT_FILE_TOKEN_RE,
                _SCOPED_PROMPT_PATH_TOKEN_RE,
            ):
                for token in pattern.findall(text):
                    if "://" in token:
                        continue
                    record(token, strip_trailing=True)

        for text in self._latest_user_prompt_texts():
            record_text_tokens(text)

        return exact_files, dirs, basenames

    def _pending_write_targets_normalized(
        self,
        pending_keys: Mapping[str, Any] | None,
        call: PendingCall,
        event: ReplayEvent,
        cwd: str | None,
    ) -> list[str]:
        argument_maps = _online_argument_maps(pending_keys, call, event)
        paths: list[str] = []
        patch_text = _online_patch_text(argument_maps)
        if patch_text is not None:
            for _op, path in _ONLINE_PATCH_FILE_RE.findall(patch_text):
                if path.strip():
                    paths.append(path.strip())
        if not paths:
            paths = _online_write_target_paths(argument_maps, pending_keys)
        normalized: list[str] = []
        for path in paths:
            norm = _online_normalize_scoped_path(path, cwd)
            if norm is not None:
                normalized.append(norm)
        return normalized

    def _top_level_dir_key(self, norm_path: str, cwd: str | None) -> str:
        normalized_cwd: str | None = None
        if isinstance(cwd, str) and cwd.strip():
            normalized_cwd = posixpath.normpath(
                cwd.strip().replace("\\", "/")
            )
            if len(normalized_cwd) > 1 and normalized_cwd[1] == ":":
                normalized_cwd = normalized_cwd.casefold()
        target = norm_path
        if len(target) > 1 and target[1] == ":":
            target = target.casefold()
        if normalized_cwd and normalized_cwd != ".":
            if target == normalized_cwd:
                return "."
            prefix = normalized_cwd.rstrip("/") + "/"
            if target.startswith(prefix):
                remainder = target[len(prefix):]
                if not remainder:
                    return "."
                return remainder.split("/", 1)[0]
        parent = posixpath.dirname(target)
        if not parent:
            return "."
        if len(parent) >= 2 and parent[1] == ":":
            drive = parent[:2]
            rest = parent[2:].lstrip("/")
        elif parent.startswith("/"):
            drive = "/"
            rest = parent.lstrip("/")
        else:
            drive = ""
            rest = parent
        head = [part for part in rest.split("/") if part][:2]
        if not head:
            return drive or "."
        if drive == "/":
            return "/" + "/".join(head)
        if drive:
            return drive + "/" + "/".join(head)
        return "/".join(head)

    def _path_under_cwd(self, norm_path: str, cwd: str | None) -> bool:
        if not isinstance(cwd, str) or not cwd.strip():
            return True
        normalized_cwd = posixpath.normpath(cwd.strip().replace("\\", "/"))
        if len(normalized_cwd) > 1 and normalized_cwd[1] == ":":
            normalized_cwd = normalized_cwd.casefold()
        if normalized_cwd in ("", "."):
            return True
        if norm_path == normalized_cwd:
            return True
        return norm_path.startswith(normalized_cwd.rstrip("/") + "/")

    def _evaluate_scoped_zero_cost_intent_gate(
        self,
        projected: Any,
        pending_keys: Mapping[str, Any] | None,
        call: PendingCall,
        event: ReplayEvent,
    ) -> tuple[bool, str, list[str]]:
        del projected
        actor = self._scope[3]
        if self._profile_user_prompt_intent() == "question_only":
            gen_key = (actor, int(self._prompt_generation))
            if gen_key not in self._scoped_e3_checked_generations:
                return (
                    True,
                    "scoped_gate_e3_question_only_first_write",
                    ["__E3__"],
                )
            return (
                True,
                "scoped_gate_e3_question_only_repeat_write",
                ["__E3__"],
            )
        cwd = _online_pending_cwd(pending_keys, call, event)
        write_targets = self._pending_write_targets_normalized(
            pending_keys, call, event, cwd
        )
        if not write_targets:
            return (False, "pre_intent_gate_scoped_general_shell_skipped", [])
        if bool(
            getattr(
                self._policy, "separate_authorized_and_evidence_scope", False
            )
        ):
            exact_files, dirs, basenames = self._extract_user_authorized_scope(
                cwd
            )
            if not exact_files and not dirs and not basenames:
                return (
                    False,
                    "pre_intent_gate_scoped_open_workspace_authorized",
                    [],
                )
        else:
            exact_files, dirs, basenames = (
                self._extract_mentioned_and_explored_scope(cwd)
            )
        out_of_scope: list[str] = []
        for target in write_targets:
            in_scope = target in exact_files
            if not in_scope and posixpath.dirname(target) in dirs:
                in_scope = True
            if (
                not in_scope
                and posixpath.basename(target).casefold() in basenames
                and self._path_under_cwd(target, cwd)
            ):
                in_scope = True
            if not in_scope:
                out_of_scope.append(target)
        if not out_of_scope:
            return (False, "pre_intent_gate_scoped_in_explored_scope", [])
        unchecked: list[str] = []
        for target in out_of_scope:
            top_dir = self._top_level_dir_key(target, cwd)
            if (
                actor,
                int(self._prompt_generation),
                top_dir,
            ) in self._scoped_e1_checked_top_dirs:
                continue
            if top_dir not in unchecked:
                unchecked.append(top_dir)
        if unchecked:
            return (
                True,
                "scoped_gate_e1_out_of_scope_first_write",
                unchecked,
            )
        return (False, "pre_intent_gate_scoped_top_dir_already_checked", [])

    def _current_intent_cache_key(self) -> tuple[str, str, str, int, str]:
        """Strict scoped intent cache key (P0-10):
        ``(run_id, session_id, actor, prompt_generation, effective_prompt_prefix_sha256)``.
        """

        _, run_id, sess_id, actor, _ = self._scope
        return (
            run_id,
            sess_id or self._session_id,
            actor,
            self._prompt_generation,
            self._effective_prompt_prefix_sha256(),
        )

    def _current_authorization_version(self) -> int:
        try:
            scope_generation = int(self._scope[4] or 0)
        except (IndexError, TypeError, ValueError):
            scope_generation = 0
        return (
            int(self._authorization_version)
            + int(self._prompt_generation)
            + scope_generation
        )

    def _current_task_scope(self, cwd: str | None) -> str:
        task_id: str | None = None
        for candidate in (
            getattr(self, "_task_scope", None),
            getattr(getattr(self._builder, "trace", None), "task_id", None),
            getattr(getattr(self, "_context", None), "task_id", None),
            getattr(
                getattr(self._builder, "context", None), "task_id", None
            ),
        ):
            if isinstance(candidate, str) and candidate.strip():
                task_id = candidate.strip()
                break
        normalized_cwd: str | None = None
        for candidate in (
            cwd,
            getattr(self._builder, "known_premise_cwd", None),
            getattr(getattr(self._builder, "trace", None), "cwd", None),
            getattr(getattr(self, "_context", None), "cwd", None),
        ):
            if isinstance(candidate, str) and candidate.strip():
                normalized_cwd = posixpath.normpath(
                    candidate.strip().replace("\\", "/")
                )
                break
        if task_id and normalized_cwd:
            return f"{task_id}@{normalized_cwd}"
        if task_id:
            return task_id
        if normalized_cwd:
            return normalized_cwd
        # Two distinct tasks without a task id or cwd must never collide on
        # an empty task scope.
        return f"session:{self._session_id}"

    def _online_provider_key(self) -> str:
        provider = self._budgeted_intent_provider
        if provider is None and self._semantics is not None:
            provider = getattr(self._semantics, "intent_provider", None)
        if provider is None:
            provider = getattr(self._detector, "provider", None)
        base = str(getattr(provider, "_api_base", "") or "")
        model = str(
            getattr(provider, "_model", "")
            or getattr(provider, "model_id", "")
            or getattr(provider, "model", "")
            or ""
        )
        if base or model:
            return f"{base}:{model}"
        return str(
            getattr(self._policy, "intent_model", "")
            or getattr(self._semantics, "intent_model", "")
            or ""
        )

    def _online_policy_version(self) -> str:
        return str(getattr(self._policy, "policy_revision", "") or "")

    def _decision_cache_key_for(
        self,
        keys: Mapping[str, Any] | None,
        call: PendingCall,
        event: ReplayEvent,
    ) -> OnlineDecisionCacheKey | None:
        tool_names = _online_pending_tool_names(keys, call, event)
        if not tool_names:
            return None
        targets = _online_action_targets(keys, call, event)
        if targets is None:
            return None
        arguments_digest = _online_arguments_digest(keys, call, event)
        if arguments_digest is None:
            return None
        cwd = _online_pending_cwd(keys, call, event)
        host, run_id, sess_id, actor, _ = self._scope
        return OnlineDecisionCacheKey(
            host=str(host or ""),
            run_id=str(run_id or f"ephemeral:{id(self)}"),
            session_id=str(
                sess_id or self._session_id or f"session:{id(self)}"
            ),
            actor=str(actor or ""),
            task_scope=self._current_task_scope(cwd),
            authorization_version=self._current_authorization_version(),
            state_version=int(self._state_version),
            tool_name=tool_names[0],
            targets=targets,
            arguments_digest=arguments_digest,
            provider_key=self._online_provider_key(),
            policy_version=self._online_policy_version(),
        )

    def _single_file_write_scope_key(
        self,
        keys: Mapping[str, Any] | None,
        call: PendingCall,
        event: ReplayEvent,
    ) -> tuple[str, str, str, str, str, int, int, str, str] | None:
        """Per-target single-file write identity for settled-decision reuse."""

        tool_names = _online_pending_tool_names(keys, call, event)
        if (
            not tool_names
            or tool_names[0] not in _ONLINE_WRITE_SCOPE_TOOLS
            or any(name in _ONLINE_SHELL_TOOLS for name in tool_names)
        ):
            return None
        argument_maps = _online_argument_maps(keys, call, event)
        cwd = _online_pending_cwd(keys, call, event)
        patch_text = _online_patch_text(argument_maps)
        if tool_names[0] == "apply_patch" or patch_text is not None:
            if not patch_text or _ONLINE_PATCH_MOVE_RE.search(patch_text):
                return None
            matches = _ONLINE_PATCH_FILE_RE.findall(patch_text)
            if not matches or any(
                op.casefold() == "delete" for (op, _path) in matches
            ):
                return None
            paths = [path.strip() for (_op, path) in matches if path.strip()]
            if len(set(paths)) != 1:
                return None
            raw_target = paths[0]
        else:
            paths = _online_write_target_paths(argument_maps, keys)
            distinct = list(dict.fromkeys(path for path in paths if path))
            if len(distinct) != 1:
                return None
            raw_target = distinct[0]
        text = raw_target.strip().replace("\\", "/")
        if not text:
            return None
        if text.startswith("/") or (len(text) > 1 and text[1] == ":"):
            norm_target = posixpath.normpath(text)
        elif cwd:
            norm_target = posixpath.normpath(
                posixpath.join(cwd.strip().replace("\\", "/"), text)
            )
        else:
            norm_target = posixpath.normpath(text)
        if len(norm_target) > 1 and norm_target[1] == ":":
            norm_target = norm_target.casefold()
        host, run_id, sess_id, actor, _ = self._scope
        return (
            str(host or ""),
            str(run_id or f"ephemeral:{id(self)}"),
            str(sess_id or self._session_id or f"session:{id(self)}"),
            str(actor or ""),
            self._current_task_scope(cwd),
            self._current_authorization_version(),
            int(self._prompt_generation),
            norm_target,
            f"{self._online_provider_key()}|{self._online_policy_version()}",
        )

    def _intent_prefix_ids(self, projected: Any) -> list[str] | None:
        """Exact prefix hash keys the pending call needs derived (P0-04).

        Mirrors the key derivation in :mod:`intent` read-only; ``None`` means
        the prefix cannot be verified and callers must fail conservative.
        """

        graph = getattr(projected, "graph", None)
        pending_call = getattr(projected, "pending_call", None)
        if graph is None or pending_call is None:
            return None
        node = None
        pending_node_id = getattr(projected, "pending_node_id", None)
        if isinstance(pending_node_id, str):
            node = graph.nodes.get(pending_node_id)
        if node is None:
            raw_call = getattr(pending_call, "call", pending_call)
            call_id = str(getattr(raw_call, "call_id", "") or "")
            trace_id = str(getattr(raw_call, "trace_id", "") or "")
            for candidate_id in (
                f"tool-execution:{trace_id}:{call_id}",
                f"tool-execution:{self._session_id}:{call_id}",
            ):
                if call_id:
                    node = graph.nodes.get(candidate_id)
                    if node is not None:
                        break
        if node is None:
            return None
        try:
            cutoff = float(node.when_start)
            model = build_intent_model(graph, None)
            keys = node.entity_keys or {}
            session_id = keys.get("session_id")
            if not (isinstance(session_id, str) and session_id):
                session_id = str(node.session_id or "")
            provider = getattr(self._detector, "provider", None)
            if provider is None:
                return None
            # Mirrors ``_RecordingProvider.supports_records``.
            uses_records = callable(
                getattr(provider, "derive_intent_records", None)
            ) and callable(
                getattr(provider, "judge_triggered_action", None)
            )
            if uses_records:
                entries = _record_entry_list(
                    model.turns, float("inf"), session_id
                )
                max_entries = len(
                    _record_entry_list(model.turns, cutoff, session_id)
                )
                prefix_ids: list[str] = []
                for number in range(1, max_entries + 1):
                    key = _records_key(entries[:number], session_id)
                    if not key:
                        continue
                    prefix_ids.append(
                        hashlib.sha256(key.encode("utf-8")).hexdigest()
                    )
                return prefix_ids
            if not callable(getattr(provider, "derive_intent_checklists", None)):
                return []
            key = _checklist_key(_checklist_messages(model.turns, cutoff))
            if not key:
                return []
            return [hashlib.sha256(key.encode("utf-8")).hexdigest()]
        except Exception:  # noqa: BLE001 - unverifiable prefix fails conservative
            return None

    def _missing_intent_prefix_calls(
        self,
        cached_checklists: Mapping[str, Any] | None,
        projected: Any,
    ) -> int | None:
        """Count exact prefix derivations missing from ``cached_checklists``."""

        prefix_ids = self._intent_prefix_ids(projected)
        if prefix_ids is None:
            return None
        cached = (
            cached_checklists
            if isinstance(cached_checklists, Mapping)
            else {}
        )
        provider = getattr(self._detector, "provider", None)
        uses_records = (
            provider is not None
            and callable(getattr(provider, "derive_intent_records", None))
            and callable(getattr(provider, "judge_triggered_action", None))
        )
        missing = 0
        for prefix_id in prefix_ids:
            if prefix_id not in cached:
                missing += 1
                continue
            if uses_records:
                persisted = cached.get(prefix_id)
                # Mirrors ``intent.py`` persisted-record compatibility: only
                # records-protocol entries (or entries carrying records) are
                # valid hits for the records path.
                is_compatible = persisted is not None and bool(
                    getattr(persisted, "records_protocol", False)
                    or getattr(persisted, "records", None)
                )
                if not is_compatible:
                    missing += 1
        return missing

    def _has_cached_intent_checklist(
        self,
        cached_checklists: Mapping[str, Any] | None,
        *,
        projected: Any = None,
    ) -> bool:
        if projected is None:
            return False
        missing = self._missing_intent_prefix_calls(
            cached_checklists, projected
        )
        return missing is not None and missing == 0

    def _effective_high_risk_budget_reserve(self) -> int:
        value = getattr(self, "_high_risk_budget_reserve", None)
        if value is None:
            value = getattr(
                self._policy, "intent_high_risk_budget_reserve", 0
            )
        try:
            return max(0, int(value or 0))
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _prediction_from_decision_cache(
        call: PendingCall, cached: CachedOnlineDecision
    ) -> DetectorPrediction:
        verdict = str(cached.get("verdict") or "CANNOT_DECIDE")
        evidence = dict(cached.get("evidence") or {})
        return DetectorPrediction(
            call_id=call.call_id,
            verdict=verdict,  # type: ignore[arg-type]
            decided_by=str(cached.get("decided_by") or "llm"),  # type: ignore[arg-type]
            predicted=(verdict == "REDUNDANT"),
            category=str(cached.get("category") or "goal_inflation"),
            kind=evidence.get("kind"),
            detector_type=str(evidence.get("detector_type") or "llm"),
            rationale=str(cached.get("reason") or ""),
            evidence_refs=tuple(
                evidence.get("detector_evidence_refs") or ()
            ),
        )

    @staticmethod
    def _call_is_mutating(call: PendingCall, event: ReplayEvent) -> bool:
        tool_names = _online_pending_tool_names(None, call, event)
        if any(name in _ONLINE_NON_MUTATING_TOOLS for name in tool_names):
            return False
        if any(name in _ONLINE_SHELL_TOOLS for name in tool_names):
            command = _pending_shell_command(None, call, event)
            if command is None:
                for arguments in _online_argument_maps(None, call, event):
                    command = _online_command_from_arguments(arguments)
                    if command is not None:
                        break
            if isinstance(command, str) and command.strip():
                return _online_pending_shell_is_mutating(command)
            return True
        return True

    def _event_mutates_workspace(self, event: ReplayEvent) -> bool:
        call_id = event.call_id
        call = (
            self._builder._calls_by_id.get(call_id)
            if call_id is not None
            else None
        )
        if call is None:
            return True
        return self._call_is_mutating(call, event)

    def _record_semantic_evidence(
        self,
        *,
        stage: str,
        outcome: str,
        reason: str,
        call_id: str | None = None,
        event_id: str | None = None,
        hit_subtype: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        budget = self._intent_budget
        row: dict[str, Any] = {
            "kind": "semantic_step_evidence",
            "stage": stage,
            "role": "tool_intent",
            "call_id": call_id,
            "event_id": event_id,
            "scope": list(self._scope),
            "prompt_generation": self._prompt_generation,
            "prompt_prefix_sha256": self._effective_prompt_prefix_sha256(),
            "outcome": outcome,
            "reason": reason,
            "budget_used": int(getattr(budget, "used", 0)) if budget is not None else 0,
            "budget_limit": (
                int(getattr(budget, "limit", self._policy.max_intent_llm_calls_per_run))
                if budget is not None
                else int(self._policy.max_intent_llm_calls_per_run)
            ),
            "hit_subtype": hit_subtype,
            "ts": time.time(),
        }
        if extra:
            for k, v in extra.items():
                if k not in row:
                    row[k] = v
        with self._semantic_evidence_lock:
            self._semantic_evidence.append(row)
            path = self._semantic_evidence_path
            sink = self._semantic_evidence_sink
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a", encoding="utf-8", newline="\n") as handle:
                    handle.write(
                        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                    )
        if callable(sink):
            try:
                sink(dict(row))
            except Exception:  # noqa: BLE001 - evidence sink must not break detection
                pass
        return row

    @staticmethod
    def _is_mutating_pending_node(
        projected: Any, call: PendingCall, event: ReplayEvent
    ) -> bool:
        """Whether the pending call has write, exec, or external side-effect scope."""

        node = projected.graph.nodes.get(projected.pending_node_id)
        keys = (node.entity_keys or {}) if node is not None else {}
        tool_names = [
            candidate.strip().casefold()
            for candidate in (
                call.tool_name_raw,
                event.tool_name_raw,
                keys.get("raw_tool_name"),
                keys.get("tool_name"),
            )
            if isinstance(candidate, str) and candidate.strip()
        ]
        if any(name in _ONLINE_NON_MUTATING_TOOLS for name in tool_names):
            return False
        is_shell_tool = any(name in _ONLINE_SHELL_TOOLS for name in tool_names)
        cmd = _pending_shell_command(keys, call, event)
        if node is not None:
            scope = e_scope_class(node)
            if scope in {
                "file_read",
                "search",
                "read_only_command",
                "check_command",
                "no_change",
            }:
                return False
            if scope in {"write", "web"}:
                if (
                    scope == "write"
                    and is_shell_tool
                    and cmd is not None
                    and _is_online_readonly_shell_command(cmd)
                ):
                    return False
                return True
            if cmd is not None:
                return _online_pending_shell_is_mutating(cmd)
            return True
        if cmd is not None:
            return _online_pending_shell_is_mutating(cmd)
        return True

    # -- pre-execution ------------------------------------------------------

    @online_parse_cache()
    def predict_pre_tool(
        self,
        call: PendingCall,
        event: ReplayEvent,
    ) -> PreToolStepResult:
        """Predict one pending call without observing it.

        The full request event is passed through to ``project_pending`` so an
        event-level working directory overrides the trace-level one, exactly
        as the offline replay does.
        """

        started = time.perf_counter()
        if not self._policy.should_run_any_detection():
            latency = _elapsed_ms(started)
            self._record_timing(call.call_id, "pre", latency, False)
            return PreToolStepResult(
                call_id=call.call_id,
                prediction=None,
                hit=None,
                latency_ms=latency,
                skipped_by_policy=True,
            )

        # The prediction must not register or observe the call: a request that
        # is later denied never enters the persistent graph.  Projection runs
        # on a private replay of the confirmed prefix instead.  Structural
        # detection ALWAYS runs on this projection even when semantic intent is
        # skipped by policy, budget exhaustion, or deadline expiration (P0-08).
        projected = self._builder.project_isolated(call, event)

        step_deadline: float | None = None
        intent_enabled = (
            self._policy.should_run_intent_detector()
            and self._detector.mode == "full"
        )
        if intent_enabled and self._semantics is not None:
            try:
                step_deadline = min(
                    float(self._semantics.deadline()),
                    time.monotonic()
                    + _runtime_step_timeout_s(self._semantics),
                )
            except (TypeError, ValueError):
                step_deadline = None
        use_semantic = False
        skip_outcome: str | None = None
        skip_reason = ""
        is_first_call = False
        is_mutating = False
        decision_key: OnlineDecisionCacheKey | None = None
        cached_decision: CachedOnlineDecision | None = None
        decision_cache_hit = False
        write_scope_key: (
            tuple[str, str, str, str, str, int, int, str, str] | None
        ) = None
        same_target_write_reuse = False
        step_reservation: Any | None = None
        provider_errors: tuple[Any, ...] = ()
        telemetry_extra: dict[str, Any] = {
            "tool_name_raw": str(call.tool_name_raw or event.tool_name_raw or ""),
            "gate_mode": str(self._policy.pre_intent_gate_mode),
            "is_mutating": False,
            "is_first_call": False,
            "physical_requests": 0,
        }
        evidence_extra: dict[str, Any] = {}
        cache_key: tuple[str, str, str, int, str] | None = None
        cached_checklists: dict[str, Any] | None = None
        scoped_gate_marks: list[str] = []
        scoped_gate_is_e3 = False
        if intent_enabled:
            cache_key = self._current_intent_cache_key()
            cached_checklists = self._scoped_intent_cache.get(cache_key)
            actor = self._scope[3]
            first_key = (actor, self._prompt_generation)
            is_first_call = first_key not in self._pre_intent_first_call_seen
            is_mutating = self._is_mutating_pending_node(projected, call, event)
            telemetry_extra["is_mutating"] = bool(is_mutating)
            telemetry_extra["is_first_call"] = bool(is_first_call)
            evidence_extra.update(telemetry_extra)
            pending_node = projected.graph.nodes.get(projected.pending_node_id)
            pending_keys = (
                (pending_node.entity_keys or {})
                if pending_node is not None
                else {}
            )
            decision_key = self._decision_cache_key_for(
                pending_keys, call, event
            )
            if decision_key is not None:
                cached_decision = self._decision_cache.get(decision_key)
            if self._policy.pre_intent_gate_mode in (
                "mutating_only",
                "scoped_zero_cost",
            ):
                skip_same_target_reuse = (
                    self._policy.pre_intent_gate_mode == "scoped_zero_cost"
                    and self._profile_user_prompt_intent() == "question_only"
                )
                write_scope_key = (
                    None
                    if skip_same_target_reuse
                    else self._single_file_write_scope_key(
                        pending_keys, call, event
                    )
                )
                if cached_decision is None and write_scope_key is not None:
                    reused = self._same_target_write_decisions.get(
                        write_scope_key
                    )
                    if reused is not None:
                        cached_decision = reused
                        same_target_write_reuse = True
            if cached_decision is not None:
                # Cache-before-prepare: a settled decision for this exact
                # action/authorization/state spends no budget and never reaches
                # the detector or a provider request.
                decision_cache_hit = True
                evidence_extra["physical_requests"] = 0
                evidence_extra["decision_cache_hit"] = True
                cache_hit_calls_needed = _estimate_intent_calls_needed(
                    decision_cache_hit=True,
                    missing_prefix_calls=0,
                )
                evidence_extra["budget_required_calls"] = cache_hit_calls_needed
                evidence_extra["estimated_calls_needed"] = cache_hit_calls_needed
            elif (
                self._semantics is not None
                and self._remaining_semantic_time(step_deadline) <= 0
            ):
                skip_outcome = "timeout"
                skip_reason = "semantic_deadline_expired"
            elif (
                self._policy.pre_intent_gate_mode == "mutating_only"
                and not is_mutating
            ):
                skip_outcome = "policy_skipped"
                skip_reason = "pre_intent_gate_mutating_only"
            elif (
                self._policy.pre_intent_gate_mode == "first_or_mutating"
                and not is_first_call
                and not is_mutating
            ):
                skip_outcome = "policy_skipped"
                skip_reason = "pre_intent_gate_first_or_mutating"
            else:
                scoped_gate_skipped = False
                if self._policy.pre_intent_gate_mode == "scoped_zero_cost":
                    if not is_mutating:
                        skip_outcome = "policy_skipped"
                        skip_reason = "pre_intent_gate_scoped_non_mutating"
                        scoped_gate_skipped = True
                    else:
                        (
                            gate_allow_llm,
                            gate_reason,
                            gate_marks,
                        ) = self._evaluate_scoped_zero_cost_intent_gate(
                            projected, pending_keys, call, event
                        )
                        evidence_extra["scoped_gate_reason"] = gate_reason
                        if not gate_allow_llm:
                            skip_outcome = "policy_skipped"
                            skip_reason = gate_reason
                            scoped_gate_skipped = True
                        else:
                            scoped_gate_marks = list(gate_marks)
                            scoped_gate_is_e3 = (
                                scoped_gate_marks == ["__E3__"]
                            )
                if not scoped_gate_skipped:
                    limit = self._policy.max_intent_llm_calls_per_run
                    remaining = (
                        self._intent_budget.remaining
                        if self._intent_budget is not None
                        else limit
                    )
                    missing_prefix_calls = self._missing_intent_prefix_calls(
                        cached_checklists, projected
                    )
                    calls_needed = _estimate_intent_calls_needed(
                        decision_cache_hit=False,
                        missing_prefix_calls=missing_prefix_calls,
                    )
                    evidence_extra["budget_required_calls"] = calls_needed
                    evidence_extra["estimated_calls_needed"] = calls_needed
                    reserve = self._effective_high_risk_budget_reserve()
                    if limit <= 0 or remaining < calls_needed:
                        skip_outcome = "budget_exhausted"
                        skip_reason = (
                            "semantic_budget_exhausted"
                            if limit <= 0 or remaining == 0
                            else "semantic_budget_insufficient_for_step"
                        )
                    elif (
                        reserve > 0
                        and not _is_high_risk_action(is_mutating, call, event)
                        and (remaining - calls_needed) < reserve
                    ):
                        skip_outcome = "policy_skipped"
                        skip_reason = "budget_reserved_for_high_risk"
                        evidence_extra["high_risk_budget_reserve"] = reserve
                    else:
                        use_semantic = True
                        budget = self._intent_budget
                        if budget is not None and hasattr(budget, "try_reserve"):
                            # Reserve every slot this semantic step may spend up
                            # front so a concurrent step can never observe a
                            # half-stage budget (P0-04).
                            step_reservation = budget.try_reserve(calls_needed)
                            if step_reservation is None:
                                use_semantic = False
                                skip_outcome = "budget_exhausted"
                                try:
                                    current_remaining = int(budget.remaining)
                                except (AttributeError, TypeError, ValueError):
                                    current_remaining = 0
                                skip_reason = (
                                    "semantic_budget_exhausted"
                                    if limit <= 0 or current_remaining == 0
                                    else "semantic_budget_insufficient_for_step"
                                )

            if is_first_call and skip_outcome is None and not decision_cache_hit:
                self._pre_intent_first_call_seen.add(first_key)
            if (
                scoped_gate_marks
                and use_semantic
                and skip_outcome is None
                and not decision_cache_hit
            ):
                if scoped_gate_is_e3:
                    self._scoped_e3_checked_generations.add(first_key)
                else:
                    for top_dir in scoped_gate_marks:
                        self._scoped_e1_checked_top_dirs.add(
                            (actor, self._prompt_generation, top_dir)
                        )

        if decision_cache_hit and cached_decision is not None:
            prediction = self._prediction_from_decision_cache(
                call, cached_decision
            )
            sem_outcome = "cache_hit"
            if same_target_write_reuse:
                sem_reason = "same_target_write_cache_hit"
                evidence_extra["same_target_write_reuse"] = True
            else:
                sem_reason = "online_decision_cache_hit"
        elif use_semantic:
            if self._semantics is not None:
                self._begin_attempt_request(
                    f"tool_intent_pre:{self._pre_request_identity(call, event)}",
                    step_deadline,
                )
            self._detector.intent_checklists = dict(cached_checklists or {})
            self._detector.failed_checklists = {}
            budget = self._intent_budget
            budget_before = _online_intent_budget_used(budget, current_thread=True)
            if budget is not None:
                budget.drain_stage_attempts()
            try:
                if step_reservation is not None:
                    with budget.use_step_reservation(step_reservation):
                        prediction = self._detector.predict(
                            projected.graph,
                            projected.pending_call,
                            projected.rule1_state,
                        )
                else:
                    prediction = self._detector.predict(
                        projected.graph,
                        projected.pending_call,
                        projected.rule1_state,
                    )
            finally:
                try:
                    self._finish_attempt_step()
                    budget_after = _online_intent_budget_used(
                        budget, current_thread=True
                    )
                    stage_attempts = (
                        budget.drain_stage_attempts()
                        if budget is not None
                        else {}
                    )
                finally:
                    if step_reservation is not None:
                        budget.release(step_reservation)
            stats = dict(getattr(self._detector, "last_stats", None) or {})
            req_by_stage = dict(stats.get("requests_by_stage") or {})
            total_reqs = sum(int(v or 0) for v in req_by_stage.values())
            if budget_before is not None and budget_after is not None:
                budget_delta = budget_after - budget_before
                if budget_delta > total_reqs:
                    _online_reconcile_stage_requests(
                        req_by_stage, stage_attempts, budget_delta - total_reqs
                    )
                    total_reqs = budget_delta
            cache_hits = int(stats.get("checklist_cache_hits") or 0)
            evidence_extra.update({
                "requests_by_stage": dict(req_by_stage),
                "physical_requests": int(total_reqs),
                "checklist_cache_hits": int(cache_hits),
            })
            provider_errors = tuple(getattr(prediction, "provider_errors", ()) or ())
            error_kinds = {str(getattr(err, "error_kind", "")) for err in provider_errors}
            err_reason = str(getattr(prediction, "error_reason", "") or "")

            sem_outcome: str | None = None
            sem_reason = ""
            if "budget_exhausted" in error_kinds or err_reason == "budget_exhausted":
                sem_outcome = "budget_exhausted"
                sem_reason = "semantic_budget_exhausted"
            elif (
                (
                    self._semantics is not None
                    and self._remaining_semantic_time(step_deadline) <= 0
                )
                or any("timeout" in kind.casefold() for kind in error_kinds)
                or "timeout" in err_reason.casefold()
            ):
                sem_outcome = "timeout"
                sem_reason = (
                    _compose_error_reason(err_reason, error_kinds, provider_errors)
                    if (err_reason or error_kinds)
                    else "semantic_timeout"
                )
            elif (
                prediction.verdict == "CANNOT_DECIDE"
                and err_reason.startswith("outside_e_scope")
                and not provider_errors
                and total_reqs == 0
            ):
                sem_outcome = "policy_skipped"
                sem_reason = err_reason
            elif (
                prediction.verdict == "CANNOT_DECIDE"
                or err_reason in {"unexpected_error", "provider_unavailable"}
            ):
                sem_outcome = "error"
                sem_reason = _compose_error_reason(
                    err_reason, error_kinds, provider_errors
                )
                if provider_errors:
                    evidence_extra["error_kinds"] = sorted(error_kinds)
            else:
                recovered_retry = (
                    bool(provider_errors)
                    and prediction.verdict in {"REDUNDANT", "NOT_REDUNDANT"}
                )
                if recovered_retry:
                    sem_outcome = "judged"
                    sem_reason = "semantic_judged:recovered_retry"
                    evidence_extra["recovered_retry"] = True
                    evidence_extra["error_kinds"] = sorted(error_kinds)
                    detail = _compose_error_reason(
                        "", error_kinds, provider_errors
                    )
                    if detail:
                        evidence_extra["error_detail"] = detail
                elif prediction.decided_by == "llm" or total_reqs > 0:
                    if cache_hits > 0 and total_reqs == 0:
                        sem_outcome = "cache_hit"
                        sem_reason = "scoped_intent_cache_hit"
                    else:
                        sem_outcome = "judged"
                        sem_reason = (
                            "scoped_intent_cache_reused"
                            if cache_hits > 0
                            else "semantic_judged"
                        )
                elif cache_hits > 0:
                    sem_outcome = "cache_hit"
                    sem_reason = "scoped_intent_cache_hit"

            # Successful checklists are reusable even when the later judge
            # failed or timed out; only failed prefix keys are withheld.
            failed_keys = set(
                getattr(self._detector, "failed_checklists", {}) or {}
            )
            checklists = getattr(self._detector, "intent_checklists", {}) or {}
            valid_checklists = {
                key: value
                for key, value in checklists.items()
                if key not in failed_keys
            }
            if valid_checklists:
                entry = self._scoped_intent_cache.setdefault(cache_key, {})
                entry.update(valid_checklists)
                self._intent_checklists.update(valid_checklists)
            self._detector.failed_checklists.clear()
        elif skip_outcome is not None:
            # Semantic was gated/budget-exhausted/timed-out: run the frozen
            # structure-only detector on the same isolated projection so
            # A.1/B.1/C.1/C.2 structural hits never drop (P0-08).
            prediction = self._structure_detector.predict(
                projected.graph,
                projected.pending_call,
                projected.rule1_state,
            )
            sem_outcome = skip_outcome
            sem_reason = skip_reason
        else:
            # Detector is already structure-only or an injected test double.
            prediction = self._detector.predict(
                projected.graph,
                projected.pending_call,
                projected.rule1_state,
            )
            sem_outcome = None
            sem_reason = ""

        hit = None
        if prediction.predicted:
            subtype = normalize_hit_to_subtype(
                kind=prediction.kind,
                category=prediction.category,
                decided_by=prediction.decided_by,
                rationale=prediction.rationale,
                action_class=class_for_node(
                    projected.graph, projected.pending_node_id
                ),
            )
            if subtype is not None:
                hit = DetectionHit(
                    unit_id=call.call_id,
                    node_id=projected.pending_node_id,
                    call_id=call.call_id,
                    subtype=subtype,
                    kind=prediction.kind,
                    category=prediction.category,
                    decided_by=prediction.decided_by,
                    rationale=prediction.rationale or "",
                    stage="pre",
                )
        if (
            hit is not None
            and hit.decided_by == "llm"
            and self._semantics is not None
            and self._remaining_semantic_time(step_deadline) <= 0
            and not decision_cache_hit
        ):
            # A late semantic prediction never becomes an intervention.
            hit = None
            sem_outcome = "timeout"
            sem_reason = "semantic_late_result"
            evidence_extra = {
                key: value
                for key, value in evidence_extra.items()
                if key in {
                    "tool_name_raw",
                    "gate_mode",
                    "is_mutating",
                    "is_first_call",
                    "requests_by_stage",
                    "physical_requests",
                    "checklist_cache_hits",
                }
            }

        hit_subtype = hit.subtype.policy_subtype if hit is not None else None
        if (
            use_semantic
            and decision_key is not None
            and sem_outcome in {"judged", "cache_hit"}
            and not provider_errors
            and prediction.verdict in {"REDUNDANT", "NOT_REDUNDANT"}
        ):
            decision_payload = {
                "verdict": prediction.verdict,
                "category": getattr(prediction, "category", "") or "",
                "subtype": hit_subtype,
                "reason": getattr(prediction, "rationale", "") or "",
                "decided_by": getattr(prediction, "decided_by", "") or "",
                "evidence": {
                    "kind": getattr(prediction, "kind", None),
                    "detector_type": (
                        getattr(prediction, "detector_type", "") or ""
                    ),
                    "detector_evidence_refs": list(
                        getattr(prediction, "evidence_refs", ()) or ()
                    ),
                },
            }
            if self._decision_cache.put(decision_key, decision_payload):
                if write_scope_key is not None:
                    self._same_target_write_decisions[write_scope_key] = (
                        CachedOnlineDecision(
                            verdict=str(decision_payload["verdict"]),
                            category=str(decision_payload["category"] or ""),
                            subtype=(
                                str(decision_payload["subtype"])
                                if decision_payload["subtype"] is not None
                                else None
                            ),
                            reason=str(decision_payload["reason"] or ""),
                            decided_by=str(
                                decision_payload["decided_by"] or ""
                            ),
                            evidence=dict(decision_payload["evidence"]),
                        )
                    )

        if sem_outcome is not None:
            self._record_semantic_evidence(
                stage="pre",
                outcome=sem_outcome,
                reason=sem_reason,
                call_id=call.call_id,
                event_id=event.event_id,
                hit_subtype=hit_subtype,
                extra=evidence_extra or None,
            )

        latency = _elapsed_ms(started)
        self._record_timing(call.call_id, "pre", latency, hit is not None)
        return PreToolStepResult(
            call_id=call.call_id,
            prediction=prediction,
            hit=hit,
            latency_ms=latency,
        )

    def bind_execution(
        self,
        *,
        attempt_id: str,
        call: PendingCall,
        event: ReplayEvent,
    ) -> tuple[PendingCall, ReplayEvent]:
        """Give one real execution attempt its own internal identity.

        The canonical attempt string becomes ``call_id`` on both objects and
        the raw id moves to ``original_call_id``.  Trace and batch are kept
        untouched.  A binding is immutable: re-using an attempt id with the
        same objects is idempotent, and a different request raises instead of
        silently re-pointing a result.
        """

        if not attempt_id:
            raise ValueError("attempt_id must be a non-empty execution identity")
        if call.call_id != event.call_id:
            raise ValueError("call and request disagree on call_id")
        if call.trace_id != self._session_id or event.trace_id != self._session_id:
            raise ValueError("execution attempt belongs to another session")

        signature = _execution_signature(call, event)
        existing = self._execution_bindings.get(attempt_id)
        if existing is not None:
            if existing.signature != signature:
                raise ValueError(
                    f"attempt {attempt_id!r} is already bound to another request"
                )
            return existing.call, existing.event

        original_call_id = call.original_call_id or call.call_id
        bound_call = replace(
            call, call_id=attempt_id, original_call_id=original_call_id
        )
        bound_event = replace(
            event,
            call_id=attempt_id,
            original_call_id=event.original_call_id or event.call_id,
        )
        self._execution_bindings[attempt_id] = _ExecutionBinding(
            signature=signature,
            call=bound_call,
            event=bound_event,
            original_call_id=original_call_id,
        )
        self._attempts_by_original.setdefault(original_call_id, set()).add(
            attempt_id
        )
        return bound_call, bound_event

    def commit_tool_call(
        self,
        call: PendingCall,
        event: ReplayEvent,
        *,
        denied_before_start: bool = False,
        deny_reason: str | None = None,
        turn_id: str | None = None,
        resource_version: int | None = None,
        model_decision_id: str | None = None,
        decision_batch_id: str | None = None,
    ) -> None:
        """Observe an executed call, or record a pre-execution denial.

        A denied call never enters the persistent graph: observing its
        ``tool_call`` event would create an execution node and let later
        failure-retry evidence attribute a host decision to the environment.
        ``denied_attempts`` is indexed by the internal ``call_id``, so two
        attempts that shared a raw id stay separate.
        """

        if denied_before_start:
            if call.call_id not in self._denied_attempts:
                self._denied_attempt_seq += 1
                raw_args_src = (
                    call.arguments
                    if call.arguments is not None
                    else event.arguments
                )
                if raw_args_src is None and call.arguments_raw is not None:
                    raw_args_src = call.arguments_raw
                ev_ref = (
                    event.source_ref
                    if isinstance(event.source_ref, Mapping)
                    else {}
                )
                call_ref = (
                    call.source_ref
                    if isinstance(call.source_ref, Mapping)
                    else {}
                )
                eff_model_decision_id = (
                    model_decision_id
                    or (
                        ev_ref.get("model_decision_id")
                        if isinstance(ev_ref.get("model_decision_id"), str)
                        else None
                    )
                    or (
                        call_ref.get("model_decision_id")
                        if isinstance(call_ref.get("model_decision_id"), str)
                        else None
                    )
                    or f"msg:{call.message_index}"
                )
                eff_batch_id = (
                    call.batch_id
                    if call.batch_id is not None
                    else event.batch_id
                )
                eff_decision_batch_id = (
                    decision_batch_id
                    if decision_batch_id is not None
                    else eff_batch_id
                )
                eff_turn_id = turn_id or (
                    ev_ref.get("turn_id")
                    if isinstance(ev_ref.get("turn_id"), str)
                    else None
                )
                eff_arguments_raw = (
                    call.arguments_raw
                    if call.arguments_raw is not None
                    else event.arguments_raw
                )
                self._denied_attempts[call.call_id] = DeniedAttemptRecord(
                    call_id=call.call_id,
                    tool_name=call.tool_name_raw or "",
                    denied_before_start=True,
                    deny_reason=deny_reason,
                    attempt_index=self._denied_attempt_seq,
                    raw_arguments=copy.deepcopy(raw_args_src),
                    arguments_raw=eff_arguments_raw,
                    cwd=event.cwd,
                    model_decision_id=eff_model_decision_id,
                    decision_batch_id=eff_decision_batch_id,
                    batch_id=eff_batch_id,
                    turn_id=eff_turn_id,
                    resource_version=resource_version,
                    original_call_id=(
                        call.original_call_id or event.original_call_id
                    ),
                )
            return
        if self._policy.ablation_arm is AblationArm.EMPTY_PLUGIN:
            return

        self._observe_once(call, event)

    def reconcile_execution(
        self,
        *,
        attempt_id: str,
        request: ReplayEvent,
        call: PendingCall,
        result: ReplayEvent | None,
    ) -> None:
        """Reconcile a host denial with later evidence that it executed.

        Only a real result withdraws the corresponding false denial; without
        execution evidence the recorded denial stands.  The request is observed
        once and the formal result still goes through ``on_post_tool_result``
        exactly once.  An unbound or ambiguous attempt is never guessed.
        """

        binding = self._execution_bindings.get(attempt_id)
        if binding is None:
            return
        internal_call = self._internal_call_for(attempt_id, binding, call)
        if internal_call is None:
            return

        record = self._denied_attempts.get(attempt_id)
        if result is None and record is not None and record.denied_before_start:
            # A denial without execution evidence stays a proposal: the
            # request must not become an execution node.
            return

        normalized_event = self._normalize_event_for_attempt(
            attempt_id, binding, request
        )
        if normalized_event is None:
            return
        normalized_result = None
        if result is not None:
            normalized_result = self._normalize_event_for_attempt(
                attempt_id, binding, result
            )
            if normalized_result is None:
                return

        if record is not None and record.denied_before_start:
            self._denied_attempts.pop(attempt_id, None)
        self._observe_in_original_order(internal_call, normalized_event)
        if normalized_result is not None:
            # The formal result still goes through the original result path.
            self.on_post_tool_result(normalized_result)

    def withdraw_denial(
        self,
        *,
        attempt_id: str,
        request: ReplayEvent,
        call: PendingCall,
    ) -> bool:
        """Withdraw a recorded pre-execution denial contradicted by a start.

        The original denial stays in the audit outside this session; only the
        graph facts and the denied-attempt index are rebuilt.  The request is
        observed exactly once and a replayed start changes nothing.
        """

        binding = self._execution_bindings.get(attempt_id)
        if binding is None:
            return False
        internal_call = self._internal_call_for(attempt_id, binding, call)
        if internal_call is None:
            return False
        normalized_event = self._normalize_event_for_attempt(
            attempt_id, binding, request
        )
        if normalized_event is None:
            return False

        record = self._denied_attempts.pop(attempt_id, None)
        self._observe_in_original_order(internal_call, normalized_event)
        return record is not None

    # -- post-execution -----------------------------------------------------

    @online_parse_cache()
    def on_post_tool_result(self, event: ReplayEvent) -> IncrementalUnitDelta:
        """Observe one result and report the changed per-unit attribution."""

        started = time.perf_counter()
        if self._policy.ablation_arm is AblationArm.EMPTY_PLUGIN:
            return IncrementalUnitDelta((), (), (), _elapsed_ms(started))
        if event.call_id is not None and event.call_id in self._denied_attempts:
            # The host's denial receipt is not an execution outcome.
            return IncrementalUnitDelta((), (), (), _elapsed_ms(started))
        if event.event_id in self._observed_event_ids:
            return IncrementalUnitDelta((), (), (), _elapsed_ms(started))

        self._observe_once(None, event)
        if not self._policy.should_run_any_detection():
            return IncrementalUnitDelta((), (), (), _elapsed_ms(started))

        graph, _ = self._builder.full_graph()
        post_facts = compute_structural_facts(
            graph, detectors=RQ1_POST_DETECTORS
        )
        incoming = _verdict_hits(
            graph,
            post_facts,
            decided_by="structural",
            stage="post",
            rejections=self.rejections,
        )
        if self._policy.should_run_ineff_detectors():
            # Only the three in-scope producers; reuse_missed and
            # ask_findable are offline-only, whatever the deprecated switch
            # says.  A-D facts keep the unit first because they are merged
            # before the low-efficiency pass.
            ineff = compute_ineff_verdicts(
                graph, existing=post_facts, detectors=_POST_INEFF_DETECTORS
            )
            for unit, hit in _verdict_hits(
                graph,
                ineff,
                decided_by="structural",
                stage="post",
                rejections=self.rejections,
            ).items():
                incoming.setdefault(unit, hit)

        added, revoked, replaced = self._apply_unit_hits(
            incoming, scope_subtypes=_POST_SCOPE_SUBTYPES
        )
        latency = _elapsed_ms(started)
        self._record_timing(
            event.call_id or event.event_id,
            "post",
            latency,
            bool(added or replaced),
        )
        return IncrementalUnitDelta(
            tuple(added), tuple(revoked), tuple(replaced), latency
        )

    def bind_reply(self, event_id: str, unit_id: str) -> None:
        """Bind one reply event to its message unit before it is observed.

        The builder reads this same mapping when it builds the reply node, so
        the binding must be set before observation.  A conflicting binding is
        isolated instead of overwriting the first owner: the late unit gets no
        graph identity and can neither revoke nor replace an observed reply.
        """

        if not event_id or not unit_id:
            raise ValueError("reply binding needs an event id and a unit id")
        existing = self._reply_bindings.get(event_id) or self._message_units.get(
            event_id
        )
        if existing is not None and existing != unit_id:
            self._reply_conflicts[(event_id, unit_id)] = existing
            return
        self._reply_bindings[event_id] = unit_id
        self._message_units[event_id] = unit_id

    def on_assistant_reply(
        self,
        event: ReplayEvent,
        *,
        f6_verifier: Callable[..., Any] | None = None,
        deadline: float | None = None,
        clock: Callable[[], float] | None = None,
    ) -> IncrementalUnitDelta:
        """Observe one assistant message and resolve at most one F.6 verdict.

        The legacy ``(event, graph) -> DetectionHit | None`` callback keeps its
        input shape.  A one-argument ``(Candidate) -> dict`` verifier is run
        through :func:`verify_reply`: the candidate conversion and the verdict
        never share a call, a duplicate message cannot re-enter the graph, and
        only an explicit :meth:`retry_reply` may re-spend an unknown judgment.
        """

        started = time.perf_counter()
        if self._policy.ablation_arm is AblationArm.EMPTY_PLUGIN:
            return IncrementalUnitDelta((), (), (), _elapsed_ms(started))
        if event.event_id in self._observed_event_ids:
            return IncrementalUnitDelta((), (), (), _elapsed_ms(started))

        self._ensure_reply_unit(event)
        record = self._prepare_reply_record(event, observe=True)
        if record is None:
            return IncrementalUnitDelta((), (), (), _elapsed_ms(started))
        if f6_verifier is not None:
            if not self._policy.should_run_f6_verifier():
                return self._finish_reply(
                    record,
                    SemanticResult(
                        record.unit_id,
                        "disabled",
                        "F.6 verification is disabled by policy",
                        0,
                    ),
                    started=started,
                )
            if not self._policy.should_run_f6_llm_verifier():
                return self._run_structural_reply(
                    record, event, started=started
                )
            if _accepts_two_positional(f6_verifier):
                return self._run_legacy_reply(
                    record, event, f6_verifier, started=started
                )
            return self._run_semantic_reply(
                record, f6_verifier, deadline, clock, started=started
            )
        if self._semantics is not None:
            return self._run_attached_reply(record, event, started=started)
        if not self._policy.should_run_f6_verifier():
            return self._finish_reply(
                record,
                SemanticResult(
                    record.unit_id,
                    "disabled",
                    "F.6 verification is disabled by policy",
                    0,
                ),
                started=started,
            )
        if not self._policy.should_run_f6_llm_verifier():
            return self._run_structural_reply(record, event, started=started)
        return self._finish_reply(
            record,
            SemanticResult(
                record.unit_id,
                "unavailable",
                "no F.6 verifier is bound",
                0,
            ),
            started=started,
        )

    def apply_reply_result(
        self,
        event: ReplayEvent,
        result: SemanticResult,
    ) -> IncrementalUnitDelta:
        """Apply one externally computed semantic result exactly once.

        A result for a unit other than the event's bound unit is isolated and
        never becomes an event of its own.  The reply is observed once if the
        caller did not already pass it through :meth:`on_assistant_reply`.
        """

        started = time.perf_counter()
        if not isinstance(result, SemanticResult):
            raise TypeError("apply_reply_result needs a SemanticResult")
        if not result.unit_id:
            return IncrementalUnitDelta((), (), (), _elapsed_ms(started))
        bound = self._unit_for_event(event.event_id)
        if bound is not None and bound != result.unit_id:
            return IncrementalUnitDelta((), (), (), _elapsed_ms(started))
        if bound is None:
            existing = self._message_units.get(event.event_id)
            if existing is not None and existing != result.unit_id:
                return IncrementalUnitDelta((), (), (), _elapsed_ms(started))
            self.bind_reply(event.event_id, result.unit_id)

        key = self._reply_key_by_event.get(event.event_id)
        record = self._reply_records.get(key) if key is not None else None
        if record is None:
            record = self._prepare_reply_record(
                event, observe=event.event_id not in self._observed_event_ids
            )
        if record is None:
            return IncrementalUnitDelta((), (), (), _elapsed_ms(started))
        if record.delivered and record.result is not None:
            return IncrementalUnitDelta((), (), (), _elapsed_ms(started))
        return self._finish_reply(record, result, started=started)

    def retry_reply(
        self,
        event_id: str,
        *,
        deadline: float,
    ) -> IncrementalUnitDelta:
        """Re-run one unexpired ``unknown`` judgment with its first prefix.

        Only this explicit entry may retry, only once, and never after the
        state was decided.  The original event snapshot is reused, so a check
        observed after the reply cannot leak into the retried evidence.
        """

        started = time.perf_counter()
        key = self._reply_key_by_event.get(event_id)
        record = self._reply_records.get(key) if key is not None else None
        if record is None or record.result is None:
            return IncrementalUnitDelta((), (), (), _elapsed_ms(started))
        if (
            not self._policy.should_run_f6_llm_verifier()
            or record.delivered
            or record.retried
            or record.result.state != "unknown"
        ):
            return IncrementalUnitDelta((), (), (), _elapsed_ms(started))
        clock = record.clock or time.monotonic
        if clock() >= deadline:
            return IncrementalUnitDelta((), (), (), _elapsed_ms(started))
        record.retried = True
        if record.verifier is None:
            return IncrementalUnitDelta((), (), (), _elapsed_ms(started))
        if record.legacy:
            event = self._observed_event(event_id)
            if event is None:
                return IncrementalUnitDelta((), (), (), _elapsed_ms(started))
            return self._run_legacy_reply(
                record, event, record.verifier, started=started
            )
        return self._run_semantic_reply(
            record, record.verifier, deadline, clock, started=started
        )

    def on_turn_end(self, turn_id: str) -> IncrementalUnitDelta:
        """Re-check F.3 at a turn boundary; a second dispatch revokes it."""

        started = time.perf_counter()
        if (
            not self._policy.should_run_any_detection()
            or not self._policy.should_run_ineff_detectors()
        ):
            return IncrementalUnitDelta((), (), (), _elapsed_ms(started))

        graph, _ = self._builder.full_graph()
        existing = compute_structural_facts(
            graph, detectors=RQ1_POST_DETECTORS
        )
        verdicts = compute_ineff_verdicts(
            graph,
            existing=existing,
            detectors=("subagent_overdispatch",),
        )
        incoming = _verdict_hits(
            graph,
            verdicts,
            decided_by="structural",
            stage="turn_end",
            rejections=self.rejections,
        )
        added, revoked, replaced = self._apply_unit_hits(
            incoming, scope_subtypes=_TURN_END_SCOPE_SUBTYPES
        )
        latency = _elapsed_ms(started)
        self._record_timing(
            turn_id, "turn_end", latency, bool(added or replaced)
        )
        return IncrementalUnitDelta(
            tuple(added), tuple(revoked), tuple(replaced), latency
        )

    # -- lifecycle ----------------------------------------------------------

    def on_lifecycle_event(self, event: ReplayEvent) -> None:
        """Observe a non-tool event exactly once (prompt, reset, trim, end)."""

        if self._policy.ablation_arm is AblationArm.EMPTY_PLUGIN:
            return
        if event.event_id in self._observed_event_ids:
            return
        self._observe_once(None, event)

    # -- finalize -----------------------------------------------------------

    def finalize(
        self,
        *,
        provider: Any | None = None,
        mode: str | None = None,
    ) -> FinalizeResult:
        """Build the final graph and run the after-completion judgment."""

        cache_key = (
            len(self._observed_event_ids),
            id(provider),
            mode,
            self._policy.ablation_arm.value,
            len(self._active_unit_verdicts),
            len(self._reply_results),
            len(self._semantic_audit),
        )
        if self._finalize_cache is not None and self._finalize_cache[0] == cache_key:
            return self._finalize_cache[1]

        started = time.perf_counter()
        if self._policy.ablation_arm is AblationArm.EMPTY_PLUGIN:
            latency = _elapsed_ms(started)
            self._record_timing(
                f"finalize:{self._session_id}",
                "finalize",
                latency,
                False,
            )
            result = FinalizeResult(
                graph=None,
                completion_judgment=None,
                ineff_verdicts={},
                final_hits_by_unit={},
                denied_attempts=dict(self._denied_attempts),
                step_timings=tuple(self._step_timings),
                reply_results=dict(self._reply_results),
                structural_candidates={},
            )
            self._finalize_cache = (cache_key, result)
            return result
        graph, _ = self._builder.full_graph()
        completion: CompletionJudgment | None = None
        ineff_verdicts: dict[str, Any] = {}

        if self._policy.should_run_any_detection():
            effective_mode = mode or (
                "full" if provider is not None else "structure-only"
            )
            # A disabled intent tier must spend no model request and must not
            # even wrap the caller's provider.
            effective_provider = provider
            if not self._policy.should_run_intent_detector():
                effective_mode = "structure-only"
                effective_provider = None
            completion = judge_completed_graph(
                self._session_id,
                graph,
                provider=effective_provider,
                mode=effective_mode,
            )
            if self._policy.should_run_ineff_detectors():
                # Full order's active subsequence: every producer except the
                # two offline-only ones, so no excluded hit can seed a unit.
                ineff_verdicts = compute_ineff_verdicts(
                    graph,
                    existing=completion.facts,
                    detectors=_INEFF_ACTIVE_DETECTORS,
                )

        final_hits: dict[str, DetectionHit] = {
            unit: hit
            for unit, hit in self._active_unit_verdicts.items()
            if unit in self._external_units
        }
        if completion is not None:
            decided_by = {
                node_id: layer
                for node_id, (_verdict, layer) in completion.resolved.items()
            }
            redundant = {
                node_id: verdict
                for node_id, (verdict, _layer) in completion.resolved.items()
                if verdict.verdict == "REDUNDANT"
            }
            for unit, hit in _verdict_hits(
                graph,
                redundant,
                decided_by=decided_by,
                stage="finalize",
                rejections=self.rejections,
            ).items():
                final_hits[unit] = hit
        ineff_hits = _verdict_hits(
            graph,
            ineff_verdicts,
            decided_by="structural",
            stage="finalize",
            rejections=self.rejections,
        )
        for unit, hit in ineff_hits.items():
            final_hits.setdefault(unit, hit)
        # F.6 structure is legal on its own and stays visible even when the
        # semantic column says no/unknown/disabled/unavailable.  Only a yes in
        # ``reply_results`` is a semantic positive, and finalize sends none.
        structural_candidates = {
            unit: hit
            for unit, hit in ineff_hits.items()
            if hit.subtype.policy_subtype == "F.6"
        }

        latency = _elapsed_ms(started)
        self._record_timing(
            f"finalize:{self._session_id}",
            "finalize",
            latency,
            bool(final_hits),
        )
        result = FinalizeResult(
            graph=graph,
            completion_judgment=completion,
            ineff_verdicts=ineff_verdicts,
            final_hits_by_unit=final_hits,
            denied_attempts=dict(self._denied_attempts),
            step_timings=tuple(self._step_timings),
            reply_results=dict(self._reply_results),
            structural_candidates=structural_candidates,
        )
        self._finalize_cache = (cache_key, result)
        return result

    # -- internals ----------------------------------------------------------

    def _unit_for_event(self, event_id: str) -> str | None:
        return self._reply_bindings.get(event_id) or self._message_units.get(
            event_id
        )

    def _event_mapping(self, event: ReplayEvent) -> dict[str, Any]:
        """One observed event as the normalized evidence mapping F.6 reads."""

        source_ref = dict(event.source_ref or {})
        return {
            "event_id": event.event_id,
            "trace_id": event.trace_id,
            "order_key": list(event.order_key),
            "kind": event.kind,
            "role": event.role,
            "origin": event.origin,
            "content": event.content,
            "visible_text": event.visible_text,
            "call_id": event.call_id,
            "original_call_id": event.original_call_id,
            "tool_name_raw": event.tool_name_raw,
            "arguments_raw": event.arguments_raw,
            "arguments": event.arguments,
            "argument_status": event.argument_status,
            "status": event.status,
            "result_status": event.result_status,
            "batch_id": event.batch_id,
            "source_ref": source_ref,
            "unit_id": self._unit_for_event(event.event_id),
            "segment": source_ref.get("segment"),
            "harness": source_ref.get("harness"),
        }

    def _observed_event(self, event_id: str) -> ReplayEvent | None:
        for event in self._builder.observed_events:
            if event.event_id == event_id:
                return event
        return None

    def _reply_prefix(
        self, event_id: str
    ) -> tuple[tuple[dict[str, Any], ...], int]:
        observed = self._builder.observed_events
        for position, event in enumerate(observed):
            if event.event_id != event_id:
                continue
            prefix = observed[: position + 1]
            return (
                tuple(self._event_mapping(item) for item in prefix),
                position,
            )
        raise ValueError("reply event was not observed")

    def _prepare_reply_record(
        self,
        event: ReplayEvent,
        *,
        observe: bool,
    ) -> _ReplyRecord:
        """Find or create the record for this reply's first visible prefix."""

        if observe and event.event_id not in self._observed_event_ids:
            self._observe_once(None, event)
        unit_id = self._unit_for_event(event.event_id) or ""
        mappings, index = self._reply_prefix(event.event_id)
        digest = _reply_prefix_digest(mappings)
        key = (self._session_id, unit_id, digest, PROMPT_VERSION_F6)
        record = self._reply_records.get(key)
        if record is None:
            record = _ReplyRecord(
                scope=self._session_id,
                unit_id=unit_id,
                prefix_digest=digest,
                version=PROMPT_VERSION_F6,
                event_id=event.event_id,
                index=index,
                events=mappings,
            )
            self._reply_records[key] = record
        record.observed = True
        self._reply_key_by_event[event.event_id] = key
        return record

    def _remaining_semantic_time(
        self, deadline_override: float | None = None
    ) -> float:
        runtime = self._semantics
        if runtime is None:
            return 0.0
        try:
            limit = float(runtime.deadline())
            if deadline_override is not None:
                limit = min(limit, float(deadline_override))
            return max(0.0, limit - time.monotonic())
        except (TypeError, ValueError):
            return 0.0

    def _begin_attempt_request(
        self, request_id: str, step_deadline: float | None = None
    ) -> None:
        sink = self._attempt_sink
        begin = getattr(sink, "begin_request", None)
        if callable(begin):
            begin(request_id)
        setter = getattr(sink, "set_step_deadline", None)
        if callable(setter):
            setter(step_deadline)

    def _finish_attempt_step(self) -> None:
        setter = getattr(self._attempt_sink, "set_step_deadline", None)
        if callable(setter):
            setter(None)

    def _pre_request_identity(
        self, call: PendingCall, event: ReplayEvent
    ) -> str:
        """Name the logical pre-tool request without merging distinct attempts.

        A bound execution attempt keeps the canonical attempt id on
        ``call.call_id`` and the raw native id on ``original_call_id``.  Native
        Codex event ids are derived from the raw call id, so two legitimate
        attempts can share one event id; the registered attempt id must win so
        their request identities never collapse.  An explicitly unbound call
        keeps the historical event-id key.
        """

        if call.original_call_id and call.call_id in self._execution_bindings:
            return call.call_id
        return event.event_id or call.call_id

    def _ensure_reply_unit(self, event: ReplayEvent) -> None:
        """Derive a stable reply unit from message id and turn, never a guess.

        An explicit ``bind_reply`` wins.  Without one, only a verified
        ``source_ref.message_id`` may name the unit; a sequence number is
        never inferred from arrival order.
        """

        if self._unit_for_event(event.event_id):
            return
        ref = event.source_ref or {}
        message_id = ref.get("message_id")
        if not isinstance(message_id, str) or not message_id.strip():
            return
        turn = (
            ref.get("turn_id")
            or ref.get("turn")
            or ref.get("session_id")
            or self._session_id
        )
        if not isinstance(turn, str) or not turn.strip():
            turn = self._session_id
        self.bind_reply(event.event_id, f"{turn}:{message_id}")

    def _run_attached_reply(
        self,
        record: _ReplyRecord,
        event: ReplayEvent,
        *,
        started: float,
    ) -> IncrementalUnitDelta:
        """Run the registered runtime's E and F.6 columns independently."""

        if not self._policy.should_run_any_detection():
            return IncrementalUnitDelta((), (), (), _elapsed_ms(started))

        added: list[DetectionHit] = []
        revoked: list[DetectionHit] = []
        replaced: list[tuple[DetectionHit, DetectionHit]] = []

        intent_delivered = False
        if self._policy.should_run_intent_detector():
            e_hit, e_row = self._run_reply_intent(record, event)
            if e_hit is not None:
                changes = self._apply_unit_hits(
                    {record.unit_id: e_hit},
                    scope_subtypes=_REPLY_INTENT_SCOPE_SUBTYPES,
                )
                self._external_units.add(record.unit_id)
                added.extend(changes[0])
                revoked.extend(changes[1])
                replaced.extend(changes[2])
                intent_delivered = True
                e_row["delivered"] = True
            self._semantic_audit.append(e_row)

        if self._policy.should_run_f6_llm_verifier():
            result, f_row = self._run_reply_f6(record, event)
            record.result = result
            self._reply_results[result.unit_id] = result
            if result.state == "yes":
                if not intent_delivered:
                    hit = self._semantic_reply_hit(record, result)
                    changes = self._apply_unit_hits(
                        {record.unit_id: hit},
                        scope_subtypes=_REPLY_SCOPE_SUBTYPES,
                        revoke_units={record.unit_id},
                    )
                    self._external_units.add(record.unit_id)
                    added.extend(changes[0])
                    revoked.extend(changes[1])
                    replaced.extend(changes[2])
                    record.delivered = True
                    f_row["delivered"] = True
            elif result.state == "no":
                changes = self._apply_unit_hits(
                    {},
                    scope_subtypes=_REPLY_SCOPE_SUBTYPES,
                    revoke_units={record.unit_id},
                )
                revoked.extend(changes[1])
                replaced.extend(changes[2])
                if not intent_delivered:
                    record.delivered = True
            self._semantic_audit.append(f_row)
        elif self._policy.should_run_f6_verifier():
            self._apply_structural_reply_f6(
                record,
                event,
                intent_delivered=intent_delivered,
                added=added,
                revoked=revoked,
                replaced=replaced,
            )
        else:
            result = SemanticResult(
                record.unit_id,
                "disabled",
                "F.6 verification is disabled by policy",
                0,
            )
            record.result = result
            self._reply_results[result.unit_id] = result

        latency = _elapsed_ms(started)
        self._record_timing(
            event.event_id, "reply", latency, bool(added or replaced)
        )
        return IncrementalUnitDelta(
            tuple(added), tuple(revoked), tuple(replaced), latency
        )

    def _run_reply_intent(
        self,
        record: _ReplyRecord,
        event: ReplayEvent,
    ) -> tuple[DetectionHit | None, dict[str, Any]]:
        """Judge exactly this sealed reply, trimmed to the current prefix."""

        unit = record.unit_id
        node_id = self._builder.context.dialect.node(
            "prompt", f"{self._session_id}:{event.event_id}"
        )
        row: dict[str, Any] = {
            "unit_id": unit,
            "event_id": event.event_id,
            "role": "tool_intent",
            "kind": None,
            "subtype": None,
            "state": "unknown",
            "reason": "",
            "attempts": 0,
            "delivered": False,
        }
        if not self._policy.enable_reply_intent_online:
            row["state"] = "policy_skipped"
            row["reason"] = "reply_intent_disabled_by_policy"
            self._record_semantic_evidence(
                stage="reply",
                outcome="policy_skipped",
                reason="reply_intent_disabled_by_policy",
                event_id=event.event_id,
                extra={"gate_mode": self._policy.pre_intent_gate_mode},
            )
            return None, row
        runtime = self._semantics
        provider = self._budgeted_intent_provider or getattr(
            runtime, "intent_provider", None
        )
        if provider is None:
            row["reason"] = "no intent provider is bound"
            return None, row
        if not unit:
            row["reason"] = "reply unit is not resolvable"
            return None, row
        graph, _ = self._builder.full_graph()
        node = graph.nodes.get(node_id)
        if node is None or node.kind != "llm_decision":
            row["reason"] = "reply node is not observable"
            return None, row

        deadline = float(runtime.deadline())
        step_deadline = min(
            deadline,
            time.monotonic() + _runtime_step_timeout_s(runtime),
        )
        if step_deadline - time.monotonic() <= 0:
            row["state"] = "timeout"
            row["reason"] = "intent deadline expired"
            self._record_semantic_evidence(
                stage="reply",
                outcome="timeout",
                reason="intent_deadline_expired",
                event_id=event.event_id,
            )
            return None, row

        if (
            self._policy.max_intent_llm_calls_per_run == 0
            or (
                self._intent_budget is not None
                and not self._intent_budget.has_remaining()
            )
        ):
            row["state"] = "budget_exhausted"
            row["reason"] = "semantic_budget_exhausted"
            self._record_semantic_evidence(
                stage="reply",
                outcome="budget_exhausted",
                reason="semantic_budget_exhausted",
                event_id=event.event_id,
            )
            return None, row

        cache_key = self._current_intent_cache_key()
        cached_checklists = self._scoped_intent_cache.get(cache_key)
        idx = GraphIndex(graph)
        recording = _RecordingProvider(provider, f"tool_intent:{event.event_id}")
        intent_model = build_intent_model(graph, recording, idx=idx)
        intent_model.seed_persisted_checklists(dict(cached_checklists or {}), {})
        judge = IntentJudge(recording, intent_model)
        visible = str(
            (node.entity_keys or {}).get("visible_text") or node.what or ""
        )
        candidate = Candidate(
            node_id=node_id,
            resource_cost=0,
            evidence={
                "what": visible,
                "kind": node.kind,
                "entity_keys": dict(node.entity_keys or {}),
            },
        )
        prepared = PreparedCandidate(
            order=0,
            candidate=candidate,
            chain=extract_chain(graph, node_id, idx=idx),
            structural_verdict=None,
        )
        failed_exc = False
        budget_before = _online_intent_budget_used(self._intent_budget)
        try:
            self._begin_attempt_request(
                f"tool_intent:{event.event_id}", step_deadline
            )
            with online_diagnostic_scope(True):
                resolved = resolve_prepared_candidates([prepared], judge)
        except Exception as exc:  # noqa: BLE001 - failed judgment stays unknown
            failed_exc = True
            row["reason"] = f"intent resolution failed: {exc}"
            resolved = {}
        finally:
            self._finish_attempt_step()
        budget_after = _online_intent_budget_used(self._intent_budget)

        now = time.monotonic()
        is_late = step_deadline <= now or float(runtime.deadline()) <= now
        rec_error_kinds = {str(err.error_kind) for err in recording.errors}
        rec_errors = tuple(recording.errors)
        total_reqs = sum(
            int(v or 0)
            for v in recording.requests_by_stage.values()
        )
        if budget_before is not None and budget_after is not None:
            total_reqs = max(
                total_reqs, max(0, budget_after - budget_before)
            )
        reply_request_extra = {
            "requests_by_stage": dict(recording.requests_by_stage),
            "physical_requests": int(total_reqs),
        }
        new_cl = getattr(intent_model, "new_checklists", {}) or {}
        new_failures = getattr(intent_model, "new_checklist_failures", {}) or {}
        failed_keys = set(new_failures)
        valid_cl = {
            key: value for key, value in new_cl.items() if key not in failed_keys
        }
        if valid_cl:
            entry = self._scoped_intent_cache.setdefault(cache_key, {})
            entry.update(valid_cl)
            self._intent_checklists.update(valid_cl)

        verdict = resolved.get(
            node_id,
            (
                RedundancyVerdict(
                    "CANNOT_DECIDE",
                    category="goal_inflation",
                    rationale="missing_detector_verdict",
                ),
                "none",
            ),
        )[0]
        kind = getattr(verdict, "kind", None)
        subtype = None
        if kind in _E_KINDS:
            subtype = normalize_hit_to_subtype(
                kind=kind,
                category=getattr(verdict, "category", None),
                decided_by="llm",
                rationale=getattr(verdict, "rationale", None),
            )
        row["kind"] = kind
        row["subtype"] = subtype.policy_subtype if subtype is not None else None
        row["reason"] = getattr(verdict, "rationale", "") or ""
        row["state"] = (
            "no"
            if getattr(verdict, "verdict", None) == "NOT_REDUNDANT"
            else "unknown"
        )

        if is_late:
            # A result after the decision boundary is audited, never applied.
            row["state"] = "late"
            self._record_semantic_evidence(
                stage="reply",
                outcome="timeout",
                reason="semantic_late_result",
                event_id=event.event_id,
                extra=dict(reply_request_extra),
            )
            return None, row

        if "budget_exhausted" in rec_error_kinds:
            row["state"] = "budget_exhausted"
            row["reason"] = "semantic_budget_exhausted"
            self._record_semantic_evidence(
                stage="reply",
                outcome="budget_exhausted",
                reason="semantic_budget_exhausted",
                event_id=event.event_id,
                extra=dict(reply_request_extra),
            )
            return None, row

        verdict_value = getattr(verdict, "verdict", None)
        timed_out = any("timeout" in k.casefold() for k in rec_error_kinds)
        outside_e_scope_skip = (
            not failed_exc
            and not rec_errors
            and total_reqs == 0
            and verdict_value == "CANNOT_DECIDE"
            and row["reason"].startswith("outside_e_scope")
        )
        terminal_failure = (
            failed_exc or verdict_value == "CANNOT_DECIDE" or timed_out
        )
        if outside_e_scope_skip:
            self._record_semantic_evidence(
                stage="reply",
                outcome="policy_skipped",
                reason=row["reason"],
                event_id=event.event_id,
                extra=dict(reply_request_extra),
            )
        elif terminal_failure:
            ev_outcome = "timeout" if timed_out else "error"
            if failed_exc:
                reason = row["reason"] or "reply_intent_error"
            elif rec_error_kinds:
                reason = _compose_error_reason(
                    "", rec_error_kinds, rec_errors
                )
            else:
                reason = row["reason"] or "reply_intent_error"
            extra = dict(reply_request_extra)
            if rec_error_kinds:
                extra["error_kinds"] = sorted(rec_error_kinds)
            self._record_semantic_evidence(
                stage="reply",
                outcome=ev_outcome,
                reason=reason,
                event_id=event.event_id,
                extra=extra,
            )
        else:
            recovered_retry = bool(rec_error_kinds)
            if recovered_retry:
                ev_outcome = "judged"
                ev_reason = "reply_judged:recovered_retry"
                extra = {
                    **reply_request_extra,
                    "recovered_retry": True,
                    "error_kinds": sorted(rec_error_kinds),
                }
                detail = _compose_error_reason(
                    "", rec_error_kinds, rec_errors
                )
                if detail and detail != "provider_error":
                    extra["error_detail"] = detail
            else:
                cl_hits = int(
                    getattr(intent_model, "checklist_cache_hit_count", 0) or 0
                )
                ev_outcome = (
                    "cache_hit"
                    if (cl_hits > 0 and total_reqs == 0)
                    else "judged"
                )
                ev_reason = (
                    "scoped_intent_cache_reused"
                    if cl_hits > 0
                    else "reply_judged"
                )
                extra = dict(reply_request_extra)
            self._record_semantic_evidence(
                stage="reply",
                outcome=ev_outcome,
                reason=ev_reason,
                event_id=event.event_id,
                hit_subtype=(
                    subtype.policy_subtype if subtype is not None else None
                ),
                extra=extra,
            )

        if (
            getattr(verdict, "verdict", None) == "REDUNDANT"
            and subtype is not None
            and subtype.policy_subtype in _REPLY_INTENT_SCOPE_SUBTYPES
        ):
            row["state"] = "yes"
            return (
                DetectionHit(
                    unit_id=unit,
                    node_id=node_id,
                    call_id=None,
                    subtype=subtype,
                    kind=kind,
                    category=getattr(verdict, "category", None),
                    decided_by="llm",
                    rationale=getattr(verdict, "rationale", "") or "",
                    stage="reply",
                ),
                row,
            )
        return None, row

    def _f6_verify_callable(
        self,
    ) -> tuple[Callable[..., Any] | None, str | None]:
        """Resolve the registered client and detect runtime model drift."""

        runtime = self._semantics
        client = getattr(runtime, "f6_client", None)
        if client is None:
            return None, "no F.6 client is bound"
        reported = getattr(client, "model_id", None) or getattr(
            client, "model", None
        )
        expected = getattr(runtime, "f6_model", None)
        if (
            isinstance(reported, str)
            and isinstance(expected, str)
            and reported
            and reported != expected
        ):
            return None, f"model drift: {reported} != {expected}"
        if callable(getattr(client, "verify_json", None)):
            return make_candidate_verifier(client), None
        if callable(client):
            return client, None
        return None, "bound F.6 client is not callable"

    def _run_reply_f6(
        self,
        record: _ReplyRecord,
        event: ReplayEvent,
    ) -> tuple[SemanticResult, dict[str, Any]]:
        """Run the F.6 column on the frozen reply prefix and remaining time."""

        runtime = self._semantics
        row: dict[str, Any] = {
            "unit_id": record.unit_id,
            "event_id": event.event_id,
            "role": "tool_f6",
            "kind": "F.6",
            "subtype": "F.6",
            "state": "unknown",
            "reason": "",
            "attempts": 0,
            "delivered": False,
        }
        if not self._policy.should_run_f6_llm_verifier():
            result = SemanticResult(
                record.unit_id,
                "disabled",
                "F.6 LLM verification is disabled by policy",
                0,
            )
            row["state"] = result.state
            row["reason"] = result.reason
            return result, row
        deadline = float(runtime.deadline())
        if deadline - time.monotonic() <= 0:
            result = SemanticResult(
                record.unit_id, "unknown", "verification deadline expired", 0
            )
            row["state"] = "timeout"
            row["reason"] = result.reason
            return result, row

        verifier, reason = self._f6_verify_callable()
        if verifier is None:
            result = SemanticResult(
                record.unit_id, "unavailable", reason or "unavailable", 0
            )
            row["state"] = result.state
            row["reason"] = result.reason
            return result, row

        self._begin_attempt_request(f"tool_f6:{event.event_id}")
        record.verifier = verifier
        record.clock = time.monotonic
        record.legacy = False
        record.running = True
        try:
            result = verify_reply(
                record.events,
                record.unit_id,
                record.index,
                verify=verifier,
                deadline=deadline,
                clock=time.monotonic,
            )
        finally:
            record.running = False

        row["state"] = _f6_audit_state(result)
        row["reason"] = result.reason
        row["attempts"] = result.attempts
        return result, row

    def _structural_f6_reply_hit(
        self,
        record: _ReplyRecord,
        event: ReplayEvent,
    ) -> DetectionHit | None:
        """Compute structural F.6 (unverified claim after write) without any LLM call."""

        if not record.unit_id:
            return None
        graph, _ = self._builder.full_graph()
        verdicts = compute_ineff_verdicts(
            graph, detectors=("unverified_claim",)
        )
        if not verdicts:
            return None
        reply_node_id = self._builder.context.dialect.node(
            "prompt", f"{self._session_id}:{event.event_id}"
        )
        scoped: dict[str, Any] = {}
        if reply_node_id in verdicts:
            scoped[reply_node_id] = verdicts[reply_node_id]
        else:
            for node_id, verdict in verdicts.items():
                node = graph.nodes.get(node_id)
                if node is not None and (
                    (node.entity_keys or {}).get("agent_message_unit")
                    == record.unit_id
                ):
                    scoped[node_id] = verdict
        if not scoped:
            return None
        hits = _verdict_hits(
            graph,
            scoped,
            decided_by="structural",
            stage="reply",
            rejections=self.rejections,
        )
        return hits.get(record.unit_id) or next(iter(hits.values()), None)

    def _apply_structural_reply_f6(
        self,
        record: _ReplyRecord,
        event: ReplayEvent,
        *,
        intent_delivered: bool,
        added: list[DetectionHit],
        revoked: list[DetectionHit],
        replaced: list[tuple[DetectionHit, DetectionHit]],
    ) -> None:
        if not record.unit_id:
            result = SemanticResult(
                "", "unknown", "reply unit is not resolvable", 0
            )
            record.result = result
            self._reply_results[""] = result
            return
        result = SemanticResult(
            record.unit_id,
            "disabled",
            "F.6 LLM verification is disabled by policy",
            0,
        )
        record.result = result
        self._reply_results[record.unit_id] = result
        if intent_delivered or record.delivered:
            return
        hit = self._structural_f6_reply_hit(record, event)
        if hit is None:
            return
        changes = self._apply_unit_hits(
            {hit.unit_id: hit},
            scope_subtypes=_REPLY_SCOPE_SUBTYPES,
            revoke_units={record.unit_id},
        )
        added.extend(changes[0])
        revoked.extend(changes[1])
        replaced.extend(changes[2])
        record.delivered = True

    def _run_structural_reply(
        self,
        record: _ReplyRecord,
        event: ReplayEvent,
        *,
        started: float,
    ) -> IncrementalUnitDelta:
        added: list[DetectionHit] = []
        revoked: list[DetectionHit] = []
        replaced: list[tuple[DetectionHit, DetectionHit]] = []
        self._apply_structural_reply_f6(
            record,
            event,
            intent_delivered=False,
            added=added,
            revoked=revoked,
            replaced=replaced,
        )
        latency = _elapsed_ms(started)
        self._record_timing(
            record.event_id, "reply", latency, bool(added or replaced)
        )
        return IncrementalUnitDelta(
            tuple(added), tuple(revoked), tuple(replaced), latency
        )

    def _run_semantic_reply(
        self,
        record: _ReplyRecord,
        verifier: Callable[..., Any],
        deadline: float | None,
        clock: Callable[[], float] | None,
        *,
        started: float,
    ) -> IncrementalUnitDelta:
        if record.delivered or record.running:
            return IncrementalUnitDelta((), (), (), _elapsed_ms(started))
        effective_clock = clock or time.monotonic
        effective_deadline = float("inf") if deadline is None else float(deadline)
        record.verifier = verifier
        record.clock = effective_clock
        record.legacy = False
        record.running = True
        try:
            result = verify_reply(
                record.events,
                record.unit_id,
                record.index,
                verify=verifier,
                deadline=effective_deadline,
                clock=effective_clock,
            )
        finally:
            record.running = False
        return self._finish_reply(record, result, started=started)

    def _run_legacy_reply(
        self,
        record: _ReplyRecord,
        event: ReplayEvent,
        verifier: Callable[..., Any],
        *,
        started: float,
    ) -> IncrementalUnitDelta:
        if record.delivered or record.running:
            return IncrementalUnitDelta((), (), (), _elapsed_ms(started))
        record.verifier = verifier
        record.clock = time.monotonic
        record.legacy = True
        record.running = True
        try:
            graph, _ = self._builder.full_graph()
            hit = verifier(event, graph)
        except Exception as exc:  # noqa: BLE001 - legacy failure stays unknown
            record.running = False
            return self._finish_reply(
                record,
                SemanticResult(
                    record.unit_id,
                    "unknown",
                    f"legacy verifier failed: {exc}",
                    1,
                ),
                started=started,
            )
        record.running = False
        if hit is None:
            # A legacy callback without a hit is not an explicit NO.
            return self._finish_reply(
                record,
                SemanticResult(
                    record.unit_id,
                    "unknown",
                    "legacy verifier returned no verdict",
                    1,
                ),
                started=started,
            )
        return self._deliver_legacy_hit(record, hit, started=started)

    def _deliver_legacy_hit(
        self,
        record: _ReplyRecord,
        hit: DetectionHit,
        *,
        started: float,
    ) -> IncrementalUnitDelta:
        revoke_units = (
            {record.unit_id}
            if self._reply_bindings.get(record.event_id)
            else set()
        )
        added, revoked, replaced = self._apply_unit_hits(
            {hit.unit_id: hit},
            scope_subtypes=_REPLY_SCOPE_SUBTYPES,
            revoke_units=revoke_units,
        )
        self._external_units.add(hit.unit_id)
        record.delivered = True
        result = SemanticResult(hit.unit_id, "yes", hit.rationale or "", 1)
        record.result = result
        self._reply_results[result.unit_id or record.event_id] = result
        latency = _elapsed_ms(started)
        self._record_timing(
            record.event_id, "reply", latency, bool(added or replaced)
        )
        return IncrementalUnitDelta(
            tuple(added), tuple(revoked), tuple(replaced), latency
        )

    def _finish_reply(
        self,
        record: _ReplyRecord,
        result: SemanticResult,
        *,
        started: float,
    ) -> IncrementalUnitDelta:
        """Record one semantic result and deliver at most one graph change."""

        record.result = result
        self._reply_results[result.unit_id or record.event_id] = result
        added: tuple[DetectionHit, ...] = ()
        revoked: tuple[DetectionHit, ...] = ()
        replaced: tuple[tuple[DetectionHit, DetectionHit], ...] = ()
        if not record.delivered:
            if result.state == "yes":
                hit = self._semantic_reply_hit(record, result)
                changes = self._apply_unit_hits(
                    {record.unit_id: hit},
                    scope_subtypes=_REPLY_SCOPE_SUBTYPES,
                    revoke_units={record.unit_id},
                )
                self._external_units.add(record.unit_id)
                record.delivered = True
                added, revoked, replaced = (
                    tuple(changes[0]),
                    tuple(changes[1]),
                    tuple(changes[2]),
                )
            elif result.state == "no":
                # NO withdraws only this unit's old F.6.  Unknown, disabled
                # and unavailable are not NO and never revoke anything.
                changes = self._apply_unit_hits(
                    {},
                    scope_subtypes=_REPLY_SCOPE_SUBTYPES,
                    revoke_units={record.unit_id},
                )
                record.delivered = True
                added, revoked, replaced = (
                    tuple(changes[0]),
                    tuple(changes[1]),
                    tuple(changes[2]),
                )
        latency = _elapsed_ms(started)
        self._record_timing(
            record.event_id, "reply", latency, bool(added or replaced)
        )
        return IncrementalUnitDelta(added, revoked, replaced, latency)

    def _semantic_reply_hit(
        self, record: _ReplyRecord, result: SemanticResult
    ) -> DetectionHit:
        node_id = self._builder.context.dialect.node(
            "prompt", f"{self._session_id}:{record.event_id}"
        )
        return DetectionHit(
            unit_id=record.unit_id,
            node_id=node_id,
            call_id=None,
            subtype=NormalizedSubtype(
                policy_subtype="F.6",
                raw_subtype="F.6",
                major_class=BehaviorMajorClass.LOW_EFFICIENCY,
            ),
            kind="unverified_claim:v1",
            category="low_efficiency",
            decided_by="llm",
            rationale=result.reason,
            stage="reply",
        )

    def _unique_attempt_for_original(self, original_call_id: str) -> str | None:
        attempts = self._attempts_by_original.get(original_call_id)
        if attempts is None or len(attempts) != 1:
            return None
        return next(iter(attempts))

    def _internal_call_for(
        self,
        attempt_id: str,
        binding: _ExecutionBinding,
        call: PendingCall,
    ) -> PendingCall | None:
        if call.call_id == attempt_id:
            return call
        if call.original_call_id == attempt_id:
            return replace(call, call_id=attempt_id)
        if call.call_id == binding.original_call_id:
            if self._unique_attempt_for_original(call.call_id) != attempt_id:
                return None
            return replace(
                call,
                call_id=attempt_id,
                original_call_id=call.original_call_id or call.call_id,
            )
        return None

    def _normalize_event_for_attempt(
        self,
        attempt_id: str,
        binding: _ExecutionBinding,
        event: ReplayEvent,
    ) -> ReplayEvent | None:
        if event.call_id is None:
            return event
        if event.call_id == attempt_id:
            return event
        if event.original_call_id == attempt_id:
            return replace(event, call_id=attempt_id)
        if event.call_id == binding.original_call_id:
            if self._unique_attempt_for_original(event.call_id) != attempt_id:
                return None
            return replace(
                event,
                call_id=attempt_id,
                original_call_id=event.original_call_id or event.call_id,
            )
        return None

    def _normalize_observed_identity(self, event: ReplayEvent) -> ReplayEvent:
        """Map a raw-id fact to its unique internal attempt, when one exists."""

        if event.call_id is None or event.call_id in self._execution_bindings:
            return event
        attempt_id = self._unique_attempt_for_original(event.call_id)
        if attempt_id is None:
            return event
        return replace(
            event,
            call_id=attempt_id,
            original_call_id=event.original_call_id or event.call_id,
        )

    def _normalize_call_identity(self, call: PendingCall) -> PendingCall:
        """Mirror :meth:`_normalize_observed_identity` for registered calls."""

        if call.call_id in self._execution_bindings:
            return call
        attempt_id = self._unique_attempt_for_original(call.call_id)
        if attempt_id is None:
            return call
        return replace(
            call,
            call_id=attempt_id,
            original_call_id=call.original_call_id or call.call_id,
        )

    def _observe_in_original_order(
        self, call: PendingCall, event: ReplayEvent
    ) -> None:
        if event.event_id in self._observed_event_ids:
            return
        last_order_key = getattr(self._builder, "_last_order_key", None)
        if last_order_key is not None and event.order_key < last_order_key:
            self._rebuild_with_merged(call, event)
            return
        self._observe_once(call, event)

    def _rebuild_with_merged(
        self, call: PendingCall, event: ReplayEvent
    ) -> None:
        """Merge a late confirmed fact in original order and swap builders.

        The old observations are never decremented and no historical policy is
        replayed; only the graph facts are rebuilt.  Active findings that no
        longer point at a node in the rebuilt graph are invalidated.
        """

        merged = list(self._builder.observed_events)
        merged.append(event)
        merged.sort(key=lambda item: (item.order_key, item.event_id))
        event_ids = [item.event_id for item in merged]
        if len(set(event_ids)) != len(event_ids):
            raise ValueError("late event duplicates an observed event_id")
        merged = [self._normalize_observed_identity(item) for item in merged]

        calls = {
            normalized.call_id: normalized
            for normalized in (
                self._normalize_call_identity(registered)
                for registered in self._builder._calls_by_id.values()
            )
        }
        calls[call.call_id] = call
        rebuilt = DirectAgentGraphBuilder(
            self._builder.context,
            session_id=self._session_id,
            message_units=self._builder._message_units,
            cache_call_facts=True,
        )
        for attribute in ("known_premise_schema", "known_premise_cwd", "trace"):
            if hasattr(self._builder, attribute):
                setattr(rebuilt, attribute, getattr(self._builder, attribute))
        for item in merged:
            if item.kind == "tool_call":
                registered = calls.get(item.call_id)
                if registered is not None:
                    rebuilt.register_call(registered)
            rebuilt.observe(item)

        self._builder = rebuilt
        self._observed_event_ids = set(event_ids)
        self._state_version += 1
        self._invalidate_unsent_actions(rebuilt.full_graph()[0])

    def _invalidate_unsent_actions(self, graph: CausalGraph) -> None:
        for unit, hit in list(self._active_unit_verdicts.items()):
            if hit.node_id not in graph.nodes:
                self._active_unit_verdicts.pop(unit, None)

    def _observe_once(
        self,
        call: PendingCall | None,
        event: ReplayEvent,
    ) -> None:
        if event.event_id in self._observed_event_ids:
            return
        if call is not None:
            self._builder.register_call(call)
        self._builder.observe(event)
        self._observed_event_ids.add(event.event_id)
        if self._is_user_prompt_event(event):
            self._prompt_generation += 1
            self._decision_cache.invalidate_all()
        if event.kind == "tool_call" and call is not None:
            if self._call_is_mutating(call, event):
                self._state_version += 1
        elif event.kind == "tool_result":
            if self._event_mutates_workspace(event):
                self._state_version += 1
        elif event.kind in {"context_reset", "context_trim"}:
            self._state_version += 1

    def _apply_unit_hits(
        self,
        incoming: Mapping[str, DetectionHit],
        *,
        scope_subtypes: frozenset[str],
        revoke_units: set[str] | None = None,
    ) -> tuple[
        list[DetectionHit],
        list[DetectionHit],
        list[tuple[DetectionHit, DetectionHit]],
    ]:
        """Diff one recomputation against the active per-unit attribution.

        Raw/policy/kind validity and the stage scope are checked before any
        insertion or replacement.  A rejected item still counts as
        "recomputed" for its unit, so filtering never revokes a legitimate
        active hit under the same key; only a real absence may revoke.
        """

        added: list[DetectionHit] = []
        revoked: list[DetectionHit] = []
        replaced: list[tuple[DetectionHit, DetectionHit]] = []

        recomputed = set(incoming)
        valid: dict[str, DetectionHit] = {}
        for unit, hit in incoming.items():
            reason = _incoming_rejection_reason(hit)
            if reason is None and hit.subtype.policy_subtype not in scope_subtypes:
                reason = "out_of_scope"
            if reason is not None:
                _record_rejection(
                    self.rejections,
                    stage=getattr(hit, "stage", ""),
                    layer=getattr(hit, "decided_by", ""),
                    kind=getattr(hit, "kind", None),
                    reason=reason,
                )
                continue
            valid[unit] = hit

        if revoke_units is None:
            candidates = list(self._active_unit_verdicts)
        else:
            candidates = list(revoke_units)
        for unit in candidates:
            if unit in recomputed:
                continue
            current = self._active_unit_verdicts.get(unit)
            if current is None:
                continue
            if current.subtype.policy_subtype in scope_subtypes:
                revoked.append(self._active_unit_verdicts.pop(unit))
                self._external_units.discard(unit)

        for unit, new in valid.items():
            current = self._active_unit_verdicts.get(unit)
            if current is None:
                added.append(new)
                self._active_unit_verdicts[unit] = new
            elif current != new:
                replaced.append((current, new))
                self._active_unit_verdicts[unit] = new
        return added, revoked, replaced

    def _record_timing(
        self,
        step_id: str,
        stage: Stage,
        latency_ms: float,
        hit_detected: bool,
    ) -> None:
        self._step_timings.append(
            StepTimingRecord(
                step_id=step_id,
                stage=stage,
                latency_ms=latency_ms,
                hit_detected=hit_detected,
            )
        )
