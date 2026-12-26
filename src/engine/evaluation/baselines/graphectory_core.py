"""Host-neutral Graphectory runtime detector.

The module classifies each :class:`StepEvent` into a coarse workflow stage and
intervenes on two patterns only:

* ``oscillation`` -- a sliding window keeps alternating between the same two
  stages with the same operation signatures (``EDIT -> TEST -> EDIT -> TEST``);
  the current step is blocked *and* pruned from later context.
* ``stagnation`` -- a run of explore-only steps never reaches an edit or a
  test; the step is kept but the model receives a guiding message.

``plan_violation`` is intentionally absent: a single task has no external plan
to violate, so the controller never emits that pattern.

Shell write detection delegates to
:func:`src.engine.semantics.shell_effects.command_write_facts` instead of
re-implementing a shell parser.  That reuses the repository's literal-write
facts, so ``sed -n '1,20p' file`` and ``pytest -q 2>&1`` are not mistaken for
edits while ``sed -i`` and ``echo x > file`` are.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Literal

from src.engine.evaluation.baselines.step_event import StepEvent
from src.engine.semantics.shell_effects import command_write_facts


class GraphectoryStage(str, Enum):
    """Coarse workflow stage of one step."""

    EXPLORE = "explore"
    EDIT = "edit"
    TEST = "test"
    OTHER = "other"


_READ_TOOL_NAMES = frozenset(
    {
        "read",
        "read_file",
        "readfile",
        "read_many_files",
        "grep",
        "grep_search",
        "glob",
        "search",
        "search_files",
    }
)

_EDIT_TOOL_NAMES = frozenset(
    {
        "edit",
        "write",
        "apply_patch",
        "applypatch",
        "multi_edit",
        "multiedit",
    }
)

_SHELL_TOOL_NAMES = frozenset(
    {
        "bash",
        "exec_command",
        "shell",
        "run_command",
    }
)

_TEST_HEADS = frozenset({"pytest", "py.test", "unittest", "jest", "vitest"})

_TEST_SUBCOMMANDS: dict[str, frozenset[str]] = {
    "npm": frozenset({"test", "t"}),
    "cargo": frozenset({"test"}),
    "go": frozenset({"test"}),
    "npx": frozenset({"jest", "vitest"}),
    "pnpm": frozenset({"test", "t"}),
    "yarn": frozenset({"test", "t"}),
    "bun": frozenset({"test", "t"}),
}

_PYTHON_HEADS = frozenset({"python", "python3", "py", "uv"})

_READ_ONLY_HEADS = frozenset(
    {
        "ls",
        "dir",
        "cat",
        "head",
        "tail",
        "grep",
        "rg",
        "find",
        "wc",
        "stat",
        "file",
        "du",
        "df",
        "pwd",
        "sed",
        "awk",
        "diff",
        "jq",
        "basename",
        "dirname",
        "realpath",
        "readlink",
        "which",
        "type",
        "env",
        "date",
        "sort",
        "uniq",
        "cut",
        "od",
        "xxd",
        "hexdump",
        "strings",
        "tree",
        "echo",
        "printf",
        "true",
        "cd",
    }
)

_READ_ONLY_GIT_SUBCOMMANDS = frozenset(
    {
        "status",
        "diff",
        "log",
        "show",
        "grep",
        "rev-parse",
        "ls-files",
        "ls-tree",
        "describe",
        "shortlog",
        "whatchanged",
        "branch",
        "version",
    }
)

# Prefix words that may precede the real command head in a shell segment.
_COMMAND_PREFIXES = frozenset(
    {"sudo", "command", "time", "nohup", "exec", "builtin"}
)

_ENV_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_SEGMENT_SPLIT = re.compile(r"\s*(?:&&|\|\||;|\||\n|\r)\s*")
_COMMAND_INPUT_KEYS = ("command", "cmd", "script")


def _tool_name(event: StepEvent) -> str:
    """Normalized tool name, tolerating namespaces such as ``ns.Read``."""
    name = (event.tool_name or "").strip().casefold()
    return name.rsplit(".", 1)[-1]


def _command_text(event: StepEvent) -> str:
    """Best-effort shell command string from a tool input mapping."""
    tool_input = event.tool_input or {}
    for key in _COMMAND_INPUT_KEYS:
        value = tool_input.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _segments(command: str) -> list[list[str]]:
    """Split a shell command into simple segments and their words."""
    segments: list[list[str]] = []
    for chunk in _SEGMENT_SPLIT.split(command):
        words = [word for word in chunk.strip().split() if word]
        if words:
            segments.append(words)
    return segments


def _strip_prefixes(words: list[str]) -> list[str]:
    """Drop leading env assignments and harmless command prefixes."""
    index = 0
    while index < len(words):
        word = words[index]
        if _ENV_ASSIGNMENT.match(word) or word.casefold() in _COMMAND_PREFIXES:
            index += 1
            continue
        break
    return words[index:]


def _head_name(word: str) -> str:
    """Executable basename in a host-independent, case-insensitive form."""
    cleaned = word.strip().strip("'\"").replace("\\", "/")
    return cleaned.rsplit("/", 1)[-1].removesuffix(".exe").casefold()


def _positionals(words: list[str]) -> list[str]:
    return [word for word in words if not word.startswith("-")]


def _is_test_command(command: str) -> bool:
    """True when any simple segment invokes a known test runner."""
    for words in _segments(command):
        stripped = _strip_prefixes(words)
        if not stripped:
            continue
        head = _head_name(stripped[0])
        tail = [word.casefold() for word in stripped[1:]]
        positionals = _positionals(tail)
        if head in _TEST_HEADS:
            return True
        if head in _PYTHON_HEADS:
            if any(word in {"pytest", "unittest"} for word in tail):
                return True
            if "-m" in tail:
                index = tail.index("-m")
                if index + 1 < len(tail) and tail[index + 1] in {
                    "pytest",
                    "unittest",
                }:
                    return True
        allowed = _TEST_SUBCOMMANDS.get(head)
        if allowed:
            if positionals and positionals[0] in allowed:
                return True
            if (
                len(positionals) >= 2
                and positionals[0] == "run"
                and positionals[1] in allowed
            ):
                return True
    return False


def _is_read_only_command(command: str) -> bool:
    """True when every simple segment is a known read-only viewer."""
    segments = _segments(command)
    if not segments:
        return False
    for words in segments:
        stripped = _strip_prefixes(words)
        if not stripped:
            continue
        head = _head_name(stripped[0])
        tail = [word.casefold() for word in stripped[1:]]
        if head == "git":
            positionals = _positionals(tail)
            if not positionals or positionals[0] not in _READ_ONLY_GIT_SUBCOMMANDS:
                return False
        elif head not in _READ_ONLY_HEADS:
            return False
    return True


def classify_step_stage(event: StepEvent) -> GraphectoryStage:
    """Classify one step using tool name first and shell facts second.

    For shell tools the write facts win over the test/read heuristics: a
    command that literally writes a file is an ``EDIT`` even when it also
    contains a test runner, and a read-only redirect such as ``2>&1`` is not
    a write at all.
    """
    name = _tool_name(event)
    if name in _READ_TOOL_NAMES:
        return GraphectoryStage.EXPLORE
    if name in _EDIT_TOOL_NAMES:
        return GraphectoryStage.EDIT
    if name in _SHELL_TOOL_NAMES:
        command = _command_text(event)
        if not command.strip():
            return GraphectoryStage.OTHER
        if command_write_facts(command):
            return GraphectoryStage.EDIT
        if _is_test_command(command):
            return GraphectoryStage.TEST
        if _is_read_only_command(command):
            return GraphectoryStage.EXPLORE
    return GraphectoryStage.OTHER


@dataclass(frozen=True)
class GraphectoryDecision:
    """What the controller decided for the current step.

    ``block_current_step`` and ``prune_from_context`` are deliberately
    separate: a host may support one without the other, and a decision that
    blocks the live call is not evidence that earlier steps left the context.
    """

    pattern: Literal["none", "oscillation", "stagnation"]
    action: Literal["allow", "block_and_prune_step", "keep_and_guide"]
    block_current_step: bool
    prune_from_context: bool
    guidance_message: str | None
    stage: GraphectoryStage


_PATH_INPUT_KEYS = ("file_path", "path", "file", "filename", "target")
_PATCH_FILE_LINE = re.compile(
    r"^\*\*\* (?:Add|Update|Delete) File: (.+?)\s*$", re.MULTILINE
)
_PATCH_MOVE_LINE = re.compile(r"^\*\*\* Move to: (.+?)\s*$", re.MULTILINE)
_DRIVE_PREFIX = re.compile(r"^[A-Za-z]:/")


@dataclass(frozen=True)
class _StepRecord:
    stage: GraphectoryStage
    # ``None`` marks an unknowable identity.  Unknown records are never treated
    # as equal to one another and never enter the oscillation window.
    signature: (
        tuple[GraphectoryStage, str, str, tuple[str, ...], str] | None
    )


def _normalize_separators(value: str) -> str:
    return value.strip().replace("\\", "/")


def _is_absolute_path(path: str) -> bool:
    return path.startswith("/") or bool(_DRIVE_PREFIX.match(path))


def _normalize_lexical(path: str) -> str:
    """Lexically collapse ``.``/``..`` while keeping case and spelling."""
    drive = ""
    rest = path
    match = _DRIVE_PREFIX.match(path)
    if match:
        drive = path[:2]
        rest = path[2:]
    parts: list[str] = []
    for part in rest.split("/"):
        if part in {"", "."}:
            continue
        if part == "..":
            if parts:
                parts.pop()
            continue
        parts.append(part)
    prefix = drive + "/" if drive else "/"
    return prefix + "/".join(parts)


def _resolve_path(raw: str, cwd: str) -> str | None:
    """Lexically resolve one path without touching the filesystem.

    Absolute paths are usable on their own.  Relative paths need an absolute
    working directory; otherwise the identity is unknown and ``None``.
    """
    path = _normalize_separators(raw)
    if not path:
        return None
    if _is_absolute_path(path):
        return _normalize_lexical(path)
    cwd_path = _normalize_separators(cwd)
    if not _is_absolute_path(cwd_path):
        return None
    base = _normalize_lexical(cwd_path).rstrip("/")
    return _normalize_lexical(f"{base}/{path}")


def _canonical_input(value: object) -> object:
    """JSON-canonicalizable projection preserving case and parameter values."""
    if isinstance(value, Mapping):
        result: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("tool input keys must be strings")
            result[key] = _canonical_input(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_canonical_input(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"non-serializable tool input value: {type(value)!r}")


def _input_digest(event: StepEvent) -> str | None:
    """SHA-256 over the normalized tool input, or ``None`` when unserializable."""
    try:
        canonical = _canonical_input(event.tool_input or {})
        blob = json.dumps(
            canonical,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _collect_targets(event: StepEvent, name: str) -> list[str] | None:
    """Lexical target paths from explicit keys, patch headers and shell facts."""
    tool_input = event.tool_input or {}
    targets: list[str] = []
    for key in _PATH_INPUT_KEYS:
        value = tool_input.get(key)
        if isinstance(value, str) and value.strip():
            targets.append(value)
    patch = tool_input.get("patch")
    if patch is not None:
        if not isinstance(patch, str):
            # A structurally broken patch cannot yield a reliable identity.
            return None
        for match in _PATCH_FILE_LINE.finditer(patch):
            path = match.group(1).strip()
            if path:
                targets.append(path)
        for match in _PATCH_MOVE_LINE.finditer(patch):
            path = match.group(1).strip()
            if path:
                targets.append(path)
    if name in _SHELL_TOOL_NAMES:
        for fact in command_write_facts(_command_text(event)):
            path = fact.get("path")
            if isinstance(path, str) and path.strip():
                targets.append(path)
    return targets


def _signature(event: StepEvent, stage: GraphectoryStage) -> _StepRecord:
    """Operation identity used to tell progress from a repeated loop.

    The identity combines the stage, normalized tool name, effective working
    directory, the sorted set of full lexically-resolved paths and the SHA-256
    of the normalized tool input.  Unknown identities (no reliable target, an
    unserializable input or a broken patch) become ``signature=None`` so they
    are never collapsed into an empty-string match.
    """
    name = _tool_name(event)
    cwd = _normalize_separators(event.cwd or "")
    digest = _input_digest(event)
    if digest is None:
        return _StepRecord(stage=stage, signature=None)

    raw_targets = _collect_targets(event, name)
    if raw_targets is None:
        return _StepRecord(stage=stage, signature=None)

    resolved: set[str] = set()
    for raw in raw_targets:
        resolved_path = _resolve_path(raw, cwd)
        if resolved_path is None:
            return _StepRecord(stage=stage, signature=None)
        resolved.add(resolved_path)

    # Test steps are identified by their full command and cwd, so an empty
    # target set is still a reliable identity for them.
    if not resolved and stage is not GraphectoryStage.TEST:
        return _StepRecord(stage=stage, signature=None)

    signature = (stage, name, cwd, tuple(sorted(resolved)), digest)
    return _StepRecord(stage=stage, signature=signature)


class GraphectoryController:
    """Stateful runtime detector over a stream of :class:`StepEvent`.

    ``plan_violation_enabled`` defaults to ``False`` and the controller never
    emits ``plan_violation``: a single task has no external plan to enforce.
    The attribute is kept explicit so callers can see the capability is
    intentionally switched off rather than forgotten.

    Only steps that the host actually executed may advance the history.  Use
    :meth:`preview` to obtain a decision and a record, then :meth:`commit` the
    record with a stable per-call key after execution.  Blocked steps and
    unknown identities must not be committed.  ``on_step`` is the replay
    compatibility entry point and applies the same rule to ``ok``/``error``
    steps.
    """

    def __init__(
        self,
        *,
        oscillation_threshold: int = 3,
        stagnation_threshold: int = 4,
        plan_violation_enabled: bool = False,
    ) -> None:
        self.oscillation_threshold = max(2, int(oscillation_threshold))
        self.stagnation_threshold = max(1, int(stagnation_threshold))
        self.plan_violation_enabled = bool(plan_violation_enabled)
        self._window_size = max(
            self.oscillation_threshold * 2,
            self.stagnation_threshold,
        )
        self._history: list[_StepRecord] = []
        self._committed: dict[str, _StepRecord] = {}
        self._local_sequence = 0

    def reset(self) -> None:
        """Forget the current session history and deduplication index."""
        self._history.clear()
        self._committed.clear()
        self._local_sequence = 0

    def preview(
        self, event: StepEvent
    ) -> tuple[GraphectoryDecision, _StepRecord]:
        """Decide on ``event`` without committing it to the history.

        The decision is computed over a copy of the committed tail window plus
        the candidate record, so a blocked step never pollutes later decisions.
        """
        stage = classify_step_stage(event)
        record = _signature(event, stage)
        window = self._history[-self._window_size:] + [record]

        if self._is_oscillating(window):
            return (
                GraphectoryDecision(
                    pattern="oscillation",
                    action="block_and_prune_step",
                    block_current_step=True,
                    prune_from_context=True,
                    guidance_message=(
                        f"检测到 {stage.value} 阶段重复相同的操作且无进展，"
                        "已拦截当前步骤并建议从上下文移除该步。"
                    ),
                    stage=stage,
                ),
                record,
            )

        run = self._stagnation_run(window)
        if run >= self.stagnation_threshold:
            return (
                GraphectoryDecision(
                    pattern="stagnation",
                    action="keep_and_guide",
                    block_current_step=False,
                    prune_from_context=False,
                    guidance_message=(
                        f"已连续 {run} 步只做探索，尚未修改文件或运行测试。"
                        "请基于已收集的信息开始编辑，或先运行测试验证当前假设。"
                    ),
                    stage=stage,
                ),
                record,
            )

        return (
            GraphectoryDecision(
                pattern="none",
                action="allow",
                block_current_step=False,
                prune_from_context=False,
                guidance_message=None,
                stage=stage,
            ),
            record,
        )

    def commit(self, call_id: str, record: _StepRecord) -> None:
        """Append one executed step, tolerating a repeated delivery.

        ``call_id`` is a session-scoped message+call composite supplied by the
        caller.  Re-committing the same key with the same record is a no-op; a
        different record under an existing key is a conflict.  Unknown
        identities are never committed, and blocked steps are never executed so
        callers must not commit them.
        """
        if record.signature is None:
            return
        if call_id in self._committed:
            if self._committed[call_id] == record:
                return
            raise ValueError(
                f"call_id {call_id!r} already committed with a different record"
            )
        self._committed[call_id] = record
        self._history.append(record)
        if len(self._history) > self._window_size:
            del self._history[: -self._window_size]

    def on_step(self, event: StepEvent) -> GraphectoryDecision:
        """Replay one already-executed step and return its intervention.

        The record is committed only when the decision does not block it and
        the step finished with ``ok`` or ``error`` (a post-execution error still
        happened).  Denied or pending steps never advance the history.  When the
        event carries no ``call_id`` a local sequence number is used.
        """
        decision, record = self.preview(event)
        if (
            not decision.block_current_step
            and event.status in {"ok", "error"}
        ):
            self.commit(self._compat_call_id(event), record)
        return decision

    def _compat_call_id(self, event: StepEvent) -> str:
        if event.call_id:
            return f"{event.message_id}:{event.call_id}"
        self._local_sequence += 1
        return f"local:{self._local_sequence}"

    def _is_oscillating(self, window: Sequence[_StepRecord]) -> bool:
        threshold = self.oscillation_threshold
        if len(window) < threshold:
            return False
        tail = list(window[-threshold:])
        # An unknown identity makes the whole oscillation window unreliable.
        if any(record.signature is None for record in tail):
            return False
        # Same operation repeated with no progress.  Restrict this to edit and
        # test steps so a run of identical reads stays a stagnation signal.
        if len({record.signature for record in tail}) == 1:
            return tail[-1].stage in {
                GraphectoryStage.EDIT,
                GraphectoryStage.TEST,
            }
        stages = [record.stage for record in tail]
        if len(set(stages)) != 2:
            return False
        if any(stages[index] == stages[index - 1]
               for index in range(1, len(stages))):
            return False
        if not set(stages) & {GraphectoryStage.EDIT, GraphectoryStage.TEST}:
            return False
        # No progress: the alternating window reuses at most one signature per
        # stage.  Distinct targets mean the model is moving forward.
        if len({record.signature for record in tail}) > 2:
            return False
        return True

    def _stagnation_run(self, window: Sequence[_StepRecord]) -> int:
        run = 0
        for record in reversed(window):
            if record.stage is not GraphectoryStage.EXPLORE:
                break
            run += 1
        return run
