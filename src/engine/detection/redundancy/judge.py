"""Redundancy judges: decide which chain nodes are truly redundant.

Categorical verdict ladder — no numeric confidence/thresholds anywhere:

- :class:`StructuralJudge` — past-provable facts (repetition_read /
  blind_retry / verification_gap / idle_loop isomorphic-recurrence),
  precomputed by ``structural_facts.compute_structural_facts``. Returns
  REDUNDANT when a candidate's node_id has a precomputed fact; abstains
  (``None``) otherwise so the intent tier can decide.
- :class:`IntentJudge` — does this costly action map to a checklist item
  derived from the session-level :class:`~...intent.IntentModel`? Mapped ->
  NOT_REDUNDANT unless it violates an item or a tool action goes beyond it;
  unmapped -> REDUNDANT; LLM error -> CANNOT_DECIDE. Uses
  upstream context ONLY (via ``chain.py``'s upstream-only ``ChainSummary``)
  plus the candidate's own ``what`` — never downstream.
- :class:`AgenticEscalation` — only engaged when the inner judge returns
  CANNOT_DECIDE; escalates to an external AI coding agent (via a pluggable
  :class:`~src.common.agent_provider.AgentCliProvider`, default OpenCode)
  using the file-contract + hard-timeout + headless pattern. On
  timeout/failure, conservatively returns NOT_REDUNDANT (never flags when
  we truly cannot decide).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ContextManager, Iterator, Protocol, Sequence

from src.common.agent_provider import AgentCliProvider, resolve_agent_provider
from src.engine import settings
from src.engine.detection.redundancy.batching import (
    IntentMappingCase,
    load_intent_batch_config,
    split_mapping_cases,
)
from src.engine.detection.redundancy.intent import request_identity
from src.engine.detection.redundancy.kinds import INTENT_BEYOND, INTENT_REPLY_ONLY, INTENT_VIOLATION

if TYPE_CHECKING:
    from src.engine.detection.redundancy.chain import ChainSummary
    from src.engine.detection.redundancy.intent import IntentModel
    from src.engine.detection.redundancy.recall import Candidate
    from src.engine.mining.causal.analysis_provider import DeepSeekProvider

logger = logging.getLogger(__name__)


@dataclass
class RedundancyVerdict:
    """Judge's categorical decision about a candidate.

    Attributes:
        verdict: One of ``"REDUNDANT"``, ``"NOT_REDUNDANT"``,
            ``"CANNOT_DECIDE"``.
        redundant_node_ids: Node ids the judge confirms as redundant. Empty
            unless ``verdict == "REDUNDANT"``.
        category: One of ``"goal_inflation"``, ``"idle_loop"``,
            ``"irrelevant_read"``.
        rationale: Human-readable explanation.
        kind: The versioned redundancy kind (see ``kinds.py``) that proved a
            REDUNDANT verdict, or ``None`` when no kind applies (old callers,
            ordinary intent drift).  Appended last so positional
            construction keeps working.
    """

    verdict: str
    redundant_node_ids: list[str] = field(default_factory=list)
    category: str = ""
    rationale: str = ""
    kind: str | None = None
    evidence_status: str | None = None
    source_is_user: bool | None = None
    e_scope_eligible: bool | None = None


@dataclass(frozen=True)
class JudgeCase:
    candidate: "Candidate"
    chain: "ChainSummary"
    intent_prefix_hash: str
    checklist: tuple[str, ...]
    action_summary: str
    order: int
    constraints: tuple[str, ...] = ()
    # Text of each checklist item or constraint -> the checklist entries after
    # the entry that first set it, rendered oldest first. Empty for texts with
    # no later entries (and for unknown sources).
    later_user_entries: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # The records path. A case with ``trigger`` set asks the provider one
    # question set about one action; everything below is that request.
    records: tuple = ()
    user_entries: tuple[dict, ...] = ()
    checks: tuple[str, ...] = ()
    action: dict = field(default_factory=dict)
    steps_before: tuple[dict, ...] = ()
    trigger: str = ""
    request: dict | None = None
    # g29d: one entry per split question, each holding "question", "of_check"
    # and "request"; None when the split switch is off.
    split_questions: tuple[dict, ...] | None = None


_ONLINE_DIAGNOSTICS: ContextVar[bool] = ContextVar(
    "online_diagnostic_scope", default=False,
)


@contextlib.contextmanager
def _online_diagnostic_scope(enabled: bool) -> Iterator[None]:
    token = _ONLINE_DIAGNOSTICS.set(bool(enabled))
    try:
        yield
    finally:
        _ONLINE_DIAGNOSTICS.reset(token)


def online_diagnostic_scope(enabled: bool) -> ContextManager[None]:
    """Enter the stricter online diagnostic-exemption scope.

    The flag lives in a :class:`ContextVar`, so leaving the scope, nesting a
    narrower one, or running in another thread keeps the frozen offline
    semantics restored by the token.
    """
    return _online_diagnostic_scope(bool(enabled))


_READONLY_EFFECTS = frozenset({"read_only", "check"})
_WRITE_EFFECTS = frozenset({"write", "outward", "file_write", "file_edit"})
_WRITE_TOOL_TOKENS = (
    "write", "edit", "patch", "replace", "delete", "create", "save", "notebook",
)
_READ_TOOL_TOKENS = (
    "read", "search", "grep", "glob", "list", "view", "inspect",
    "show", "find", "query", "cat", "status", "diff", "log",
)
_WRITE_COMMAND_HEADS = frozenset({
    "tee", "rm", "rmdir", "mv", "cp", "mkdir", "touch", "chmod", "chown",
    "ln", "dd", "truncate", "shred", "patch", "install", "mkfifo", "mknod",
})
_GIT_WRITE_SUBCOMMANDS = frozenset({
    "add", "commit", "push", "pull", "merge", "rebase", "checkout", "switch",
    "reset", "restore", "stash", "tag", "rm", "mv", "clean", "cherry-pick",
    "revert", "fetch", "gc", "prune", "repack",
})
_GH_WRITE_SUBCOMMANDS = frozenset({
    "create", "merge", "edit", "comment", "close", "reopen", "delete",
})
_NULL_REDIRECT_TARGETS = frozenset({
    "/dev/null", "nul", "/dev/stdout", "/dev/stderr", "-",
})
_GRAPHQL_QUERY_FIELD = re.compile(
    r"(?:^|[\s=])(?:-f|--field|-F|--raw-field)\s+query=", re.IGNORECASE,
)


def _unquoted_shell_text(command: str) -> str | None:
    """Command text with quoted spans and escapes blanked, or None if unbalanced."""
    out: list[str] = []
    quote: str | None = None
    index = 0
    while index < len(command):
        char = command[index]
        if char == "\\" and quote != "'":
            out.append(" ")
            index += 2
            continue
        if quote is not None:
            if char == quote:
                quote = None
        elif char in {"'", '"'}:
            quote = char
        else:
            out.append(char)
        index += 1
    if quote is not None:
        return None
    return "".join(out)


def _has_dynamic_expansion(command: str) -> bool:
    """Unquoted substitutions and globs make the command unprovable."""
    text = _unquoted_shell_text(command)
    if text is None:
        return True
    return any(marker in text for marker in ("$", "`", "*", "?"))


def _has_file_redirect(command: str) -> bool:
    """Any output redirect that is not an fd duplication or a null device."""
    text = _unquoted_shell_text(command)
    if text is None:
        return True
    index = 0
    while index < len(text):
        if text[index] != ">":
            index += 1
            continue
        cursor = index + 1
        if cursor < len(text) and text[cursor] == "&":
            # ``2>&1`` / ``>&2`` duplicate a descriptor; no file is written.
            cursor += 1
            while cursor < len(text) and text[cursor].isdigit():
                cursor += 1
            index = cursor
            continue
        cursor = index + 2 if text.startswith((">>", ">|"), index) else index + 1
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        start = cursor
        while cursor < len(text) and text[cursor] not in " \t\n;|&<>":
            cursor += 1
        target = text[start:cursor]
        if not target or target.casefold() not in _NULL_REDIRECT_TARGETS:
            return True
        index = cursor
    return False


def _stage_writes(stage: Sequence[str]) -> bool:
    """True for a pipeline stage whose command or subcommand writes."""
    if not stage:
        return True
    head = str(stage[0]).replace("\\", "/").rsplit("/", 1)[-1].casefold()
    if head in _WRITE_COMMAND_HEADS:
        return True
    rest = [str(word).casefold() for word in stage[1:]]
    if head == "git":
        subcommand = next((word for word in rest if not word.startswith("-")), "")
        if subcommand in _GIT_WRITE_SUBCOMMANDS:
            return True
    if head == "gh":
        if rest[:1] == ["api"] and "--method" in rest:
            position = rest.index("--method")
            method = rest[position + 1:position + 2]
            if any(value not in {"get", "head"} for value in method):
                return True
        elif len(rest) >= 2 and rest[0] in {"pr", "issue", "release"} \
                and rest[1] in _GH_WRITE_SUBCOMMANDS:
            return True
    if head in {"bd", "trail"} and rest[:1] and rest[0] in {
        "update", "create", "close", "comment",
    }:
        return True
    return False


def _proven_readonly_graphql(command: str) -> bool:
    """The existing proven read-only GraphQL query branch, mutation excluded."""
    lowered = command.casefold()
    if "gh api graphql" not in lowered or "mutation" in lowered:
        return False
    if not _GRAPHQL_QUERY_FIELD.search(command):
        return False
    return _unquoted_shell_text(command) is not None \
        and not _has_dynamic_expansion(command)


def proven_readonly(case: JudgeCase) -> bool:
    """True only when every part of the action is provably a read or a check.

    Inside :func:`online_diagnostic_scope` this replaces token matching, so a
    diagnostic word cannot hide a write: file writes, outward delivery,
    no-space redirects and write subcommands are rejected before any segment
    is trusted.  ``2>&1``/``2>/dev/null`` are descriptor operations, not file
    writes.  Unknown, dynamic or unparseable commands stay false so the
    original semantic judgement still runs.
    """
    action = getattr(case, "action", None) or {}
    if not isinstance(action, dict):
        action = dict(action)
    effect = str(action.get("effect") or "").casefold()
    tool = str(action.get("tool") or "").casefold()
    if any(token in tool for token in _WRITE_TOOL_TOKENS) or effect in _WRITE_EFFECTS:
        return False
    read_tool = (
        any(token in tool for token in _READ_TOOL_TOKENS)
        and tool not in {"text", "reply", "message"}
    )
    command = str(action.get("command") or "").strip()
    if not command:
        # ``object`` is a path for file tools; a known read-only tool is enough.
        if read_tool:
            return True
        command = str(action.get("object") or "").strip()
        if not command:
            return False
    if _has_dynamic_expansion(command) or _has_file_redirect(command):
        return False
    from src.engine.semantics.shell_effects import command_write_facts  # noqa: PLC0415
    from src.engine.semantics.shell_words import (  # noqa: PLC0415
        _segments,
        command_effect,
    )

    if command_write_facts(command):
        return False
    segments = _segments(command, sequences=True)
    if segments is None:
        return _proven_readonly_graphql(command)
    if any(_stage_writes(stage) for segment in segments for stage in segment):
        return False
    if command_effect(command) in _READONLY_EFFECTS:
        return True
    return _proven_readonly_graphql(command)


class BatchRedundancyJudge(Protocol):
    def judge_many(
        self, cases: Sequence[JudgeCase]
    ) -> dict[str, RedundancyVerdict]: ...


class RedundancyJudge(Protocol):
    """Injectable judge for a single candidate + its (upstream-only) chain
    context."""

    def judge(self, chain: "ChainSummary", candidate: "Candidate") -> RedundancyVerdict:
        """Decide whether *candidate* (in the context of *chain*) is
        redundant."""
        ...


# ---------------------------------------------------------------------------
# StructuralJudge — past-provable facts, deterministic, zero LLM
# ---------------------------------------------------------------------------


class StructuralJudge:
    """Rules on a candidate using ONLY precomputed past-provable structural
    facts (``structural_facts.compute_structural_facts``).

    Constructed with the precomputed facts dict so the (potentially
    expensive) CDCS/loop-region computation happens once per graph, not
    once per candidate.
    """

    def __init__(self, facts: dict[str, RedundancyVerdict]) -> None:
        self._facts = facts
        self._facts_by_redundant_node_id: dict[str, RedundancyVerdict] = {}
        for verdict in facts.values():
            for redundant_node_id in verdict.redundant_node_ids:
                self._facts_by_redundant_node_id.setdefault(
                    redundant_node_id, verdict
                )

    def judge_or_abstain(self, node_id: str) -> RedundancyVerdict | None:
        direct = self._facts.get(node_id)
        if direct is not None:
            return direct
        return self._facts_by_redundant_node_id.get(node_id)


# ---------------------------------------------------------------------------
# IntentJudge — checklist-mapping judge (TIER: intent)
# ---------------------------------------------------------------------------

_REDUNDANCY_DEFINITION = """\
A node is REDUNDANT when removing it would not change the final outcome of \
the causal chain.  Judge using three factors:
1. 触发背景必要性 (trigger-context necessity): was this node necessary given \
   why it was triggered (its upstream trigger/dataflow lineage)?
2. 边际效用 (marginal utility): does this node's output duplicate \
   information already produced by an earlier equivalent node?
3. 删除风险 (removal risk): would removing this node break an upstream-\
   established need for it (dataflow dependency it fulfills) or change \
   status/feedback loops?
"""


def _llm_judge_enabled() -> bool:
    """Return whether intent/checklist LLM work is enabled for this process.

    This is deliberately separate from batching: disabling the judge must
    avoid both checklist derivation and action-to-checklist mapping, while
    leaving deterministic structural findings available.
    """
    raw = os.getenv("REDUNDANCY_LLM_JUDGE_ENABLED")
    return raw is None or raw.strip().lower() not in {"0", "false", "no", "off"}


def _m1_refusal_lift_enabled() -> bool:
    """RQ1_M1_REFUSAL_LIFT (on by default since rq1-algo-5, =0 turns it off): ask whether later user words lifted a refusal."""
    return settings.enabled("RQ1_M1_REFUSAL_LIFT")


def _m1_own_path_enabled() -> bool:
    """RQ1_M1_OWN_PATH (on by default since rq1-algo-4, =0 turns it off): compare written and deleted paths by real path."""
    return settings.enabled("RQ1_M1_OWN_PATH")


def _m2_native_reply_enabled() -> bool:
    """RQ1_M2_NATIVE_REPLY (on by default since rq1-algo-4, =0 turns it off): a reply only meets a limit that governs replies."""
    return settings.enabled("RQ1_M2_NATIVE_REPLY")


def _m2_open_auth_limits_enabled() -> bool:
    """Open authorization waives ASK, never the limits; =0 keeps the old skip."""
    return settings.enabled("RQ1_M2_OPEN_AUTH_LIMITS")


def _open_authorization_valid(records) -> bool:
    """Open authorization requires both what and how much to stay unspecified."""
    records = tuple(records or ())
    if any(record.type == "limit" for record in records):
        return False
    active = [
        record for record in records
        if record.type == "request" and set(record.results) != {"reply"}
        and getattr(record, "status", "open") == "open"
    ]
    if not active:
        return True
    broad = (
        "whatever", "anything", "everything", "as you see fit", "up to you",
        "what you think", "all necessary", "any tickets", "whatever is necessary",
        "你来把控", "一切由你", "全量补齐", "自行",
    )
    for record in active:
        if record.names:
            return False
        if not any(marker in record.text.casefold() for marker in broad):
            return False
    return True


def _m2_recent_steps_enabled() -> bool:
    """RQ1_M2_RECENT_STEPS=1: the steps before an action are the latest by time."""
    return settings.enabled("RQ1_M2_RECENT_STEPS")


def _intent_source_gate_enabled() -> bool:
    """RQ1_P_INTENT_SOURCE_GATE (on by default since rq1-algo-5, =0 turns it off): an intent hit needs a real user entry as source."""
    return settings.enabled("RQ1_P_INTENT_SOURCE_GATE")


def _intent_source_is_injected(case: JudgeCase, record) -> bool:
    """Whether the record's source entry is wholly client-written text."""
    from .intent import _user_typed_text  # noqa: PLC0415

    entry = getattr(record, "entry", None)
    source = next(
        (item.get("text") for item in case.user_entries
         if item.get("number") == entry),
        None,
    )
    return isinstance(source, str) and not _user_typed_text(source).strip()


# Exporters that write the agent's change into the message text itself instead
# of a separate tool call (SpecStory, Cline).  A name mentioned there can still
# cross an outward-only limit, so these keep the name match (RQ1_M2_NATIVE_REPLY).
_TEXT_CARRIES_CHANGE_FAMILIES = frozenset({"specstory", "cline"})


def _trace_source_family(intent_model, node, session: str) -> str | None:
    """The client format of this trace, read from the node or its session's calls.

    Text nodes do not carry ``source_family``; the same session's tool calls do.
    ``None`` means the format is unknown and callers keep the old behavior.
    """
    keys = getattr(node, "entity_keys", None) or {}
    family = keys.get("source_family")
    if isinstance(family, str) and family:
        return family
    for other in _graph_nodes(intent_model):
        if _node_session(other) != session or getattr(other, "kind", "") != "tool_execution":
            continue
        value = _node_keys(other).get("source_family")
        if isinstance(value, str) and value:
            return value
    return None


def _chain_node_summary(chain: "ChainSummary", node_id: str) -> tuple[str, str]:
    """Find *node_id* in the chain's upstream and return its
    ``(what, kind)``. Falls back to ``("", "")`` if not present (the target
    node itself is not in upstream — it's context around the target, not
    the target itself)."""
    for n in chain.upstream:
        if n.node_id == node_id:
            return n.what, n.kind
    return "", ""


def _normalized_text(text: str | None) -> str:
    import re

    return " ".join(re.sub(r"\\+(?:r\\+)?n", "", text or "").casefold().split())


def _quote_in(quote: str, haystack: str) -> bool:
    """A normalized quote is in the normalized text; a quote that elides with "..." or "…"
    matches when its pieces appear in order."""
    if quote in haystack:
        return True
    import re

    pieces = [piece.strip() for piece in re.split(r"\.\.\.|…", quote)]
    pieces = [piece for piece in pieces if piece]
    if len(pieces) < 2:
        return False
    start = 0
    for piece in pieces:
        found = haystack.find(piece, start)
        if found < 0:
            return False
        start = found + len(piece)
    return True


def _json_string_leaves(text: object) -> list[str]:
    """The string values inside a JSON-encoded text, decoded; [] when it is not JSON."""
    try:
        value = json.loads(text) if isinstance(text, str) else None
    except ValueError:
        return []
    leaves, stack = [], [value]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            leaves.append(item)
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return leaves


def _session_of(candidate: "Candidate", chain: "ChainSummary") -> str:
    keys = IntentJudge._candidate_keys(candidate, chain)
    session = keys.get("session_id")
    if isinstance(session, str) and session:
        return session
    return str(getattr(chain.target, "session_id", "") or "")


def _action_facts(candidate: "Candidate", chain: "ChainSummary") -> dict:
    keys = IntentJudge._candidate_keys(candidate, chain)
    kind = str(
        candidate.evidence.get("kind")
        or getattr(getattr(chain, "target", None), "kind", "")
    )
    command = keys.get("action_command") if isinstance(keys.get("action_command"), str) else ""
    file_path = keys.get("file_path") if isinstance(keys.get("file_path"), str) else ""
    detail = keys.get("action_detail") if isinstance(keys.get("action_detail"), str) else ""
    visible = keys.get("visible_text") if isinstance(keys.get("visible_text"), str) else ""
    if kind == "llm_decision" and not visible:
        visible = str(candidate.evidence.get("what") or "")
    if not visible:
        visible = str(candidate.evidence.get("what") or "") if kind == "llm_decision" else ""
    write_paths = keys.get("write_paths")
    text = "\n".join(
        part for part in (command, file_path, detail, visible, write_paths or "")
        if isinstance(part, str) and part
    )
    from types import SimpleNamespace  # noqa: PLC0415

    from .e_kinds import action_kind  # noqa: PLC0415
    return {
        "kind": action_kind(SimpleNamespace(kind=kind, entity_keys=keys)),
        "node_kind": kind,
        "keys": keys,
        "command": command,
        "file_path": file_path,
        "detail": detail,
        "visible": visible,
        "text": text,
        "object": file_path or command,
    }


def _path_key(path: str) -> str:
    return path.replace("\\", "/").removeprefix("./").rstrip("/").casefold()


def _deletes_only_own_work(
    intent_model, facts: dict, cutoff: float, session: str, node
) -> bool:
    from .e_kinds import deleted_paths  # noqa: PLC0415

    paths = deleted_paths(node)
    if not paths:
        return False
    events = [
        event
        for event in getattr(intent_model, "write_events", ())
        if event[0] < cutoff and event[1] == session
    ]
    if not _m1_own_path_enabled():
        written = {_path_key(event[2]) for event in events}
        return all(_path_key(path) in written for path in paths)

    from src.engine.modeling.observation.evidence import (  # noqa: PLC0415
        may_be_same_file,
        normalize_path,
    )

    keys = getattr(node, "entity_keys", None) or {}
    delete_cwd = keys.get("cwd") if isinstance(keys.get("cwd"), str) else None
    delete_windows = str(keys.get("path_platform") or "").casefold() == "windows"

    def same_file(event, deleted: str) -> bool:
        written, write_cwd, write_platform = event[2], None, None
        if len(event) >= 5:
            write_cwd = event[3] if isinstance(event[3], str) else None
            write_platform = event[4] if isinstance(event[4], str) else None
        windows = delete_windows or str(write_platform or "").casefold() == "windows"
        left = normalize_path(written, write_cwd) if write_cwd else written.replace("\\", "/")
        right = normalize_path(deleted, delete_cwd) if delete_cwd else deleted.replace("\\", "/")
        if windows:
            left, right = left.casefold(), right.casefold()
        if delete_cwd and write_cwd:
            return left == right
        return may_be_same_file(left, right)

    return all(any(same_file(event, path) for event in events) for path in paths)


def _trigger_for(
    intent_model, records, facts: dict, cutoff: float, session: str, node
) -> tuple[str, list[str], bool]:
    """Apply rules 1-6 and return the trigger text, checks and named_scope."""
    kind = facts["kind"]
    delete_writes = (
        kind == "delete" and bool(_node_keys(node).get("resource_delete_writes"))
    )
    action_text = _normalized_text(facts["text"])
    object_text = _normalized_text(facts["object"])
    final_reply = (
        getattr(node, "node_id", "") in getattr(intent_model, "final_reply_node_ids", frozenset())
    )
    limits = [record for record in records if record.type == "limit"]
    requests = [record for record in records if record.type == "request"]
    # A client that records the agent's changes as separate tool calls already
    # put every change outside the reply text.  A reply can then only meet a
    # limit that says it governs replies; text-carrying exports keep the name
    # match, and an unknown format keeps the old behavior too.
    native_reply = False
    if _m2_native_reply_enabled() and kind == "reply":
        family = _trace_source_family(intent_model, node, session)
        native_reply = (
            family is not None and family not in _TEXT_CARRIES_CHANGE_FAMILIES
        )
    reasons: list[str] = []
    checks: list[str] = []
    for limit in limits:
        names = [name for name in limit.names if name]
        if limit.facet in {"not", "how"} and names:
            hit = next((name for name in names if _normalized_text(name) in action_text), None)
            if hit is not None:
                if native_reply and "reply" not in limit.governs:
                    continue
                reasons.append(f"{limit.record_id} name '{hit}'")
                checks.append(limit.record_id)
                continue
        if limit.facet == "only" and names and kind in {"change", "delete"}:
            if not any(_normalized_text(name) in object_text for name in names):
                reasons.append(f"{limit.record_id} only")
                checks.append(limit.record_id)
                continue
        # An action that breaks a "how" limit rarely names what the limit names,
        # so "how" limits are asked for every kind they govern.
        # 10-30 RQ1_E_NOT_GOVERNS=1: a named "not" limit is asked the same way when no name
        # appears literally (the user says "drop the database", the action runs a reset).
        facets = {"until", "how", "not"} if settings.enabled("RQ1_E_NOT_GOVERNS") else {"until", "how"}
        if (not names or limit.facet in facets) and (
            kind in limit.governs or (delete_writes and "change" in limit.governs)
        ):
            if kind != "reply" or final_reply:
                reasons.append(f"{limit.record_id} {limit.facet or 'limit'}")
                checks.append(limit.record_id)
    ask_reasons: list[str] = []
    latest = intent_model.latest_user_entry_number_as_of(cutoff, session)
    latest_requests = [record for record in requests if record.entry == latest]
    if kind in {"change", "delete", "outward"} and latest_requests and all(
        set(record.results) == {"reply"} for record in latest_requests
    ):
        reasons.append("E3 latest reply-only")
        checks.append("E3")
        ask_reasons.append("reply-only")
    if kind == "reply" and final_reply and latest_requests:
        ask_reasons.append("final-reply")
    # Rules 4-6 need at least one request in force; agent text never takes them.
    if requests and kind != "reply":
        if all(set(record.results) == {"reply"} for record in requests) and kind in {
            "change", "delete", "outward",
        }:
            if "reply-only" not in ask_reasons:
                ask_reasons.append("reply-only")
        # 10-30 RQ1_E_NO_ASK_DELIVERY=1: no "delete"/"outward" ASK; commits, pushes and clean-up
        # of replaced or temporary files are delivery steps the judge kept calling unrequested.
        delivery = not settings.enabled("RQ1_E_NO_ASK_DELIVERY")
        if delivery and kind == "delete" and not any("delete" in record.results for record in requests):
            if not _deletes_only_own_work(intent_model, facts, cutoff, session, node):
                ask_reasons.append("delete")
        if delivery and kind == "outward" and not any("outward" in record.results for record in requests):
            ask_reasons.append("outward")
    # 10-25 controlled comparison (V95): RQ1_E_SEND=all asks every action with a
    # request in force; limits are checked as above.
    if requests and not ask_reasons and settings.text("RQ1_E_SEND") == "all":
        ask_reasons.append("all")
    if ask_reasons:
        reasons.append("ASK " + "/".join(ask_reasons))
        checks.append("ASK")

    named_scope = False
    if not reasons and kind == "change":
        last = intent_model.latest_user_entry_number_as_of(cutoff, session)
        named = [
            record
            for record in requests
            if record.entry == last and record.names
        ]
        names = [name for record in named for name in record.names]
        named_scope = bool(names) and not any(
            _normalized_text(name) in action_text for name in names
        )
        # 10-30 RQ1_E_ASK_SCOPE=1: a change that names nothing the latest request names is
        # asked NEEDED (E.1, a part beyond what the user asked); it was only recorded before.
        if named_scope and settings.enabled("RQ1_E_ASK_SCOPE"):
            reasons.append("ASK scope")
            checks.append("ASK")
            named_scope = False
    trigger = f"trigger: {'; '.join(reasons)}" if reasons else ""
    return trigger, checks, named_scope


def _without_ask(trigger: str, checks: Sequence[str]) -> tuple[str, list[str]]:
    """Drop the ASK check and the reason it added, keeping every limit check."""
    kept = [check for check in checks if check not in {"ASK", "E3"}]
    prefix = "trigger: "
    if not trigger.startswith(prefix):
        return trigger, kept
    body = "; ".join(part for part in trigger[len(prefix):].split("; ")
                     if not part.startswith("E3 "))
    head, separator, tail = body.rpartition("; ")
    if not (tail if separator else body).startswith("ASK "):
        return trigger, kept
    body = head if separator else ""
    return (prefix + body if body else ""), kept


def _compact_command(command: str, budget: int) -> str:
    if len(command) <= budget:
        return command
    if budget < 40:
        return command[:max(0, budget - 1)] + "…"
    head = max(12, (budget - 25) // 2)
    tail = max(12, budget - head - 25)
    return command[:head] + " … [command middle omitted] … " + command[-tail:]


def _bounded_action(action: dict, limit: int) -> dict:
    """Bound action evidence without truncating the tool or critical command tail."""
    def total() -> int:
        return sum(len(value) for value in action.values() if isinstance(value, str))
    for key in ("action_detail", "text"):
        excess = total() - limit
        if excess <= 0:
            return action
        value = action.get(key)
        if isinstance(value, str) and value:
            keep = max(0, len(value) - excess - 2)
            action[key] = value[:keep] + ("…" if keep < len(value) else "")
    if total() > limit:
        for key in ("command", "object"):
            value = action.get(key)
            if isinstance(value, str) and value:
                excess = total() - limit
                action[key] = _compact_command(value, max(40, len(value) - excess))
    if total() > limit:
        for key in ("action_detail", "text"):
            value = action.get(key)
            if isinstance(value, str) and len(value) > 120:
                action[key] = value[:100] + "…[truncated]"
    if total() > limit:
        for key in ("object", "command"):
            value = action.get(key)
            if isinstance(value, str) and len(value) > 160:
                action[key] = _compact_command(value, 160)
    return action


def _steps_before(
    chain: "ChainSummary", *, limit: int = 8, chars: int = 120, compact: bool = True
) -> tuple[dict, ...]:
    """Choose upstream evidence by real time before applying the evidence budget."""
    del compact
    upstream = list(getattr(chain, "upstream", []))
    upstream.sort(key=lambda node: (
        getattr(node, "when_start", 0.0), getattr(node, "when_end", 0.0), getattr(node, "node_id", "")
    ))
    latest = upstream[-limit:]
    keywords = (
        "branch", "worktree", "git status", "checkout", "switch", "pytest", "test",
        "check", "approval", "approved", "merge", "review", "audit", "ruff",
    )
    selected = list(latest)
    relevant = [
        node for node in upstream[:-limit]
        if any(word in str(getattr(node, "what", "")).casefold() for word in keywords)
    ]
    for node in relevant[-max(1, limit // 2):]:
        replace_at = next(
            (i for i, old in enumerate(selected)
             if not any(word in str(getattr(old, "what", "")).casefold() for word in keywords)),
            None,
        )
        if replace_at is None:
            break
        selected[replace_at] = node
    selected.sort(key=lambda node: (
        getattr(node, "when_start", 0.0), getattr(node, "when_end", 0.0), getattr(node, "node_id", "")
    ))
    return tuple(
        {"kind": node.kind, "what": str(getattr(node, "what", ""))[:chars],
         "status": getattr(node, "status", "")}
        for node in selected[-limit:]
    )


# ---------------------------------------------------------------------------
# g29a: rule-built evidence package for the E trigger (RQ1_E_EVIDENCE_PACKAGE)
# ---------------------------------------------------------------------------

_PACKAGE_STEP_LIMIT = 4
_PACKAGE_STEP_CHARS = 200
_PACKAGE_MESSAGE_WHAT_CHARS = 160
_PACKAGE_RESOURCE_WHAT_CHARS = 240
_PACKAGE_EVENT_WHAT_CHARS = 200
_PACKAGE_MESSAGE_LIMIT = 8
_PACKAGE_RESOURCE_LIMIT = 8
_PACKAGE_EVENT_LIMIT = 10
_PACKAGE_NAMED_RESOURCE_LIMIT = 8
_PACKAGE_TURN_CHANGE_LIMIT = 8
_PACKAGE_TURN_RESOURCE_LIMIT = 4


def _evidence_package_enabled() -> bool:
    from .intent import evidence_package_enabled  # noqa: PLC0415

    return evidence_package_enabled()


def _graph_nodes(intent_model) -> list:
    graph = getattr(intent_model, "graph", None)
    nodes = getattr(graph, "nodes", None)
    if isinstance(nodes, dict):
        return list(nodes.values())
    return []


def _node_keys(node) -> dict:
    keys = getattr(node, "entity_keys", None)
    return keys if isinstance(keys, dict) else {}


def _node_id(node) -> str:
    return str(getattr(node, "node_id", "") or "")


def _node_session(node) -> str:
    return str(getattr(node, "session_id", "") or "")


def _node_order_key(node) -> tuple[float, float, str]:
    return (
        float(getattr(node, "when_start", 0.0) or 0.0),
        float(getattr(node, "when_end", 0.0) or 0.0),
        _node_id(node),
    )


def _session_order_map(nodes: Sequence) -> dict[str, int]:
    """1-based position of every node in its session's recorded order."""
    ordered = sorted(nodes, key=_node_order_key)
    return {_node_id(node): index for index, node in enumerate(ordered, start=1)}


def _candidate_node(intent_model, chain: "ChainSummary", candidate: "Candidate"):
    for node in _graph_nodes(intent_model):
        if _node_id(node) == candidate.node_id:
            return node
    target = getattr(chain, "target", None)
    if target is not None:
        return target
    from types import SimpleNamespace  # noqa: PLC0415

    keys = IntentJudge._candidate_keys(candidate, chain)
    return SimpleNamespace(
        node_id=candidate.node_id,
        kind=str(candidate.evidence.get("kind") or ""),
        what=str(candidate.evidence.get("what") or ""),
        status="",
        when_start=float(getattr(chain, "target_when_start", 0.0) or 0.0),
        session_id=str(keys.get("session_id") or ""),
        entity_keys=dict(keys),
    )


def _tool_name_of(node) -> str:
    from .structural_facts import _d3_tool_name  # noqa: PLC0415

    try:
        return str(_d3_tool_name(node) or "")
    except (AttributeError, TypeError):
        return ""


def _is_absolute_path(value: str) -> bool:
    return value.startswith("/") or (len(value) > 1 and value[1] == ":")


def _absolute_path(value: object, cwd: object) -> str | None:
    from .structural_facts import _validity_path_key  # noqa: PLC0415

    resolved = _validity_path_key(value, cwd if isinstance(cwd, str) else None)
    if resolved is None or not _is_absolute_path(resolved):
        return None
    return resolved


def _node_urls(node) -> list[str]:
    values: list[object] = []
    keys = _node_keys(node)
    for key in ("url", "urls", "uri"):
        value = keys.get(key)
        if isinstance(value, str):
            values.append(value)
        elif isinstance(value, list):
            values.extend(value)
    raw = keys.get("action_detail")
    if isinstance(raw, str):
        try:
            detail = json.loads(raw)
        except (TypeError, ValueError):
            detail = None
        if isinstance(detail, dict):
            for key in ("url", "urls", "uri"):
                value = detail.get(key)
                if isinstance(value, str):
                    values.append(value)
                elif isinstance(value, list):
                    values.extend(value)
    return sorted({
        value for value in values
        if isinstance(value, str) and value.startswith(("http://", "https://"))
    })


def _call_effect_and_resources(node) -> tuple[str, list[str]]:
    """Rule-built ``(effect, resources)`` for one action (7a resource index)."""
    from .e_kinds import action_kind, deleted_paths  # noqa: PLC0415
    from .structural_facts import (  # noqa: PLC0415
        _call_change_effect,
        _dependency_resource,
        _recorded_cwd,
    )

    keys = _node_keys(node)
    cwd = _recorded_cwd(node)
    change, _written = _call_change_effect(node)
    resource_kind, values = _dependency_resource(node)
    kind = ""
    if getattr(node, "kind", "") != "llm_decision":
        kind = action_kind(node) or ""
    observation = keys.get("evidence_observation")
    operation = keys.get("operation")
    read_like = (
        observation in {"file_read", "search", "read_only_command"}
        or operation in {"file_read", "search", "list_files"}
    )

    if kind == "outward" or resource_kind == "external":
        return "outward", _node_urls(node)
    if change == "files":
        effect = "write"
    elif change == "none" and (resource_kind in {"path", "scope"} or read_like):
        effect = "read"
    else:
        return "unknown", []

    resources: set[str] = set()
    if resource_kind in {"path", "scope"}:
        for value in values:
            resolved = _absolute_path(value, cwd)
            if resolved is not None:
                resources.add(resolved)
    if kind == "delete":
        for value in deleted_paths(node):
            resolved = _absolute_path(value, cwd)
            if resolved is not None:
                resources.add(resolved)
    return effect, sorted(resources)


def _node_command(node) -> str:
    from .structural_facts import _command_for_node  # noqa: PLC0415

    try:
        return str(_command_for_node(node) or "")
    except (AttributeError, TypeError):
        return ""


def _comes_before(other, node, order: dict[str, int]) -> bool:
    other_order = order.get(_node_id(other), 0)
    node_order = order.get(_node_id(node), 0)
    if other_order and node_order:
        return other_order < node_order
    return _node_order_key(other) < _node_order_key(node)


def _known_resources(
    intent_model, node, order: dict[str, int] | None = None
) -> list[str]:
    """Absolute paths or URLs earlier calls in the session read or wrote."""
    session = _node_session(node)
    if order is None:
        order = _session_order_map([
            other for other in _graph_nodes(intent_model)
            if _node_session(other) == session
        ])
    earlier = [
        other for other in _graph_nodes(intent_model)
        if getattr(other, "kind", "") == "tool_execution"
        and _node_session(other) == session
        and _node_id(other) != _node_id(node)
        and _comes_before(other, node, order)
    ]
    earlier.sort(key=_node_order_key)
    known: list[str] = []
    seen: set[str] = set()
    for other in earlier:
        _effect, resources = _call_effect_and_resources(other)
        for resource in resources:
            if resource not in seen:
                seen.add(resource)
                known.append(resource)
    return known


def _command_named_paths(command: str, cwd: str | None) -> set[str]:
    """Paths and URLs that the command's arguments name exactly, with no read/write claim.

    ``_command_names_path`` answers "might this command touch the path" by containment, which is right
    for invalidation; here a ``cd`` into a project would name every file in it. A ``cd`` moves the working
    directory for the segments after it and names nothing itself.
    """
    from .structural_facts import _resolved_path, _shell_segments  # noqa: PLC0415

    named: set[str] = set()
    for argv, _depth in _shell_segments(command):
        if not argv:
            continue
        if argv[0] == "cd":
            if len(argv) > 1:
                cwd = _resolved_path(argv[1], cwd) or cwd
            continue
        for value in argv[1:]:
            text = value.strip().strip("\"'")
            if not text or text.startswith("-"):
                continue
            if "://" in text:
                named.add(text.rstrip("/"))
                continue
            resolved = _resolved_path(text, cwd)
            if resolved is not None:
                named.add(resolved)
    return named


def _named_resources(node, known: Sequence[str]) -> list[str]:
    """Known resources the action's own command text names exactly (no read/write claim)."""
    command = _node_command(node)
    if not command:
        return []
    from .structural_facts import _recorded_cwd  # noqa: PLC0415

    paths = _command_named_paths(command, _recorded_cwd(node))
    named = [target for target in known if target.rstrip("/") in paths]
    return named[:_PACKAGE_NAMED_RESOURCE_LIMIT]


def _resource_view(
    intent_model, node, order: dict[str, int]
) -> tuple[str, list[str], list[str]]:
    effect, resources = _call_effect_and_resources(node)
    named: list[str] = []
    if not resources and _node_command(node):
        named = _named_resources(node, _known_resources(intent_model, node, order))
    return effect, resources, named


def _unit_kind(node) -> str:
    return "text" if getattr(node, "kind", "") == "llm_decision" else "tool_call"


def _unit_what(node) -> str:
    keys = _node_keys(node)
    visible = keys.get("visible_text")
    if getattr(node, "kind", "") == "llm_decision" and isinstance(visible, str) and visible:
        return visible
    return str(getattr(node, "what", "") or "")


def _message_segments(intent_model, node) -> list | None:
    unit = _node_keys(node).get("agent_message_unit")
    if not isinstance(unit, str) or not unit:
        return None
    session = _node_session(node)
    segments = [
        other for other in _graph_nodes(intent_model)
        if _node_session(other) == session
        and _node_keys(other).get("agent_message_unit") == unit
        and getattr(other, "kind", "") in {"tool_execution", "llm_decision"}
    ]
    segments.sort(key=_node_order_key)
    return segments


def _unit_payload(intent_model, node) -> dict:
    payload = {"kind": _unit_kind(node)}
    segments = _message_segments(intent_model, node)
    if not segments:
        return payload
    node_id = _node_id(node)
    index = next(
        (position for position, segment in enumerate(segments)
         if _node_id(segment) == node_id),
        None,
    )
    if index is None:
        return payload
    total = len(segments)
    if total > 1:
        payload["segment"] = f"{index + 1}/{total}"
    same_message = []
    for position, segment in enumerate(segments):
        if position == index:
            continue
        if len(same_message) >= _PACKAGE_MESSAGE_LIMIT:
            break
        effect, _resources = _call_effect_and_resources(segment)
        item = {
            "segment": f"{position + 1}/{total}",
            "kind": _unit_kind(segment),
            "tool": "" if _unit_kind(segment) == "text" else _tool_name_of(segment),
            "effect": effect,
            "what": _unit_what(segment)[:_PACKAGE_MESSAGE_WHAT_CHARS],
        }
        same_message.append(item)
    payload["same_message"] = same_message
    return payload


def _same_resource_steps(
    intent_model, node, resources: Sequence[str], *, cutoff: float,
    order: dict[str, int] | None = None,
) -> list[dict]:
    if not resources:
        return []
    from .structural_facts import _recorded_cwd  # noqa: PLC0415

    wanted = set(resources)
    nodes = [
        other for other in _graph_nodes(intent_model)
        if getattr(other, "kind", "") == "tool_execution"
        and _node_session(other) == _node_session(node)
        and float(getattr(other, "when_start", 0.0) or 0.0) < cutoff
        and _node_id(other) != _node_id(node)
    ]
    if order is None:
        order = _session_order_map([
            other for other in _graph_nodes(intent_model)
            if _node_session(other) == _node_session(node)
        ])
    matches = []
    for other in nodes:
        _effect, other_resources = _call_effect_and_resources(other)
        matched = bool(wanted.intersection(other_resources))
        if not matched:
            command = _node_command(other)
            if command:
                named = _command_named_paths(command, _recorded_cwd(other))
                matched = any(target.rstrip("/") in named for target in wanted)
        if matched:
            matches.append((other, _effect))
    matches.sort(key=lambda item: _node_order_key(item[0]), reverse=True)
    return [
        {
            "order": order.get(_node_id(other), 0),
            "kind": getattr(other, "kind", ""),
            "tool": _tool_name_of(other),
            "effect": effect,
            "status": str(getattr(other, "status", "") or ""),
            "what": str(getattr(other, "what", "") or "")[:_PACKAGE_RESOURCE_WHAT_CHARS],
        }
        for other, effect in matches[:_PACKAGE_RESOURCE_LIMIT]
    ]


def _turn_changes(
    intent_model, node, *, start: float, cutoff: float,
    order: dict[str, int] | None = None,
) -> list[dict]:
    """Tool steps that changed state since the current turn's user entry."""
    session = _node_session(node)
    session_nodes = [
        other for other in _graph_nodes(intent_model)
        if _node_session(other) == session
    ]
    if order is None:
        order = _session_order_map(session_nodes)
    changes = []
    for other in session_nodes:
        if getattr(other, "kind", "") != "tool_execution":
            continue
        if _node_id(other) == _node_id(node):
            continue
        when = float(getattr(other, "when_start", 0.0) or 0.0)
        if when < start or when > cutoff or not _comes_before(other, node, order):
            continue
        effect, resources, named = _resource_view(intent_model, other, order)
        if effect not in {"write", "outward"} and not (
            effect == "unknown" and _node_command(other)
        ):
            continue
        combined = list(dict.fromkeys([*resources, *named]))
        changes.append((other, effect, combined[:_PACKAGE_TURN_RESOURCE_LIMIT]))
    changes.sort(key=lambda item: _node_order_key(item[0]), reverse=True)
    return [
        {
            "order": order.get(_node_id(other), 0),
            "tool": _tool_name_of(other),
            "effect": effect,
            "resources": resources,
            "what": str(getattr(other, "what", "") or "")[:_PACKAGE_MESSAGE_WHAT_CHARS],
        }
        for other, effect, resources in changes[:_PACKAGE_TURN_CHANGE_LIMIT]
    ]


def _events(
    intent_model, node, *, start: float | None, cutoff: float
) -> list[dict]:
    session = _node_session(node)
    all_nodes = [
        other for other in _graph_nodes(intent_model)
        if _node_session(other) == session
        and float(getattr(other, "when_start", 0.0) or 0.0) <= cutoff
        and _node_id(other) != _node_id(node)
        and (start is None or float(getattr(other, "when_start", 0.0) or 0.0) >= start)
    ]
    order = _session_order_map([
        other for other in _graph_nodes(intent_model)
        if _node_session(other) == session
    ])
    tools: dict[str, str] = {}
    for other in _graph_nodes(intent_model):
        if _node_session(other) != session:
            continue
        if getattr(other, "kind", "") != "tool_execution":
            continue
        tool_use_id = _node_keys(other).get("tool_use_id")
        tool = _node_keys(other).get("tool_name")
        if isinstance(tool_use_id, str) and isinstance(tool, str):
            tools[tool_use_id] = tool

    events: list[dict] = []
    for other in all_nodes:
        kind = getattr(other, "kind", "")
        keys = _node_keys(other)
        if kind == "prompt":
            origin = keys.get("origin")
            role = str(keys.get("role", "")).casefold()
            if (
                (not role or role == "user")
                and isinstance(origin, str)
                and origin.casefold() != "human"
            ):
                events.append({
                    "order": order.get(_node_id(other), 0),
                    "what": str(getattr(other, "what", "") or "")[:_PACKAGE_EVENT_WHAT_CHARS],
                    "origin": origin,
                })
        elif kind == "tool_result":
            status = str(getattr(other, "status", "") or "")
            # "unknown" means the outcome was not recorded (common in Entire, Codex and SpecStory
            # traces), not that the call failed.
            if not status or status.casefold() in {"success", "completed", "unknown"}:
                continue
            tool_use_id = keys.get("tool_use_id")
            tool = keys.get("tool_name")
            if not isinstance(tool, str) or not tool:
                tool = tools.get(str(tool_use_id), "") if tool_use_id else ""
            events.append({
                "order": order.get(_node_id(other), 0),
                "what": str(getattr(other, "what", "") or "")[:_PACKAGE_EVENT_WHAT_CHARS],
                "tool": tool,
                "status": status,
            })
    events.sort(key=lambda event: event["order"], reverse=True)
    return events[:_PACKAGE_EVENT_LIMIT]


def _bound_package_lists(request: dict, limit: int) -> None:
    """Shrink the package ``what`` fields first, then drop whole items."""
    def size() -> int:
        return len(json.dumps(request, ensure_ascii=False))

    unit = request.get("unit")
    lists = [
        unit.get("same_message") if isinstance(unit, dict) else None,
        request.get("same_resource_steps"),
        request.get("turn_changes"),
        request.get("events"),
    ]
    lists = [items for items in lists if isinstance(items, list)]
    if size() <= limit:
        return
    for items in lists:
        for item in items:
            if isinstance(item.get("what"), str):
                item["what"] = item["what"][:80]
    while size() > limit:
        changed = False
        for items in lists:
            if not items:
                continue
            item = items[-1]
            what = item.get("what")
            if isinstance(what, str) and what:
                item["what"] = what[:-1]
                changed = True
                if size() <= limit:
                    return
        if not changed:
            break
    while size() > limit:
        changed = False
        for items in lists:
            if items:
                items.pop()
                changed = True
                if size() <= limit:
                    return
        if not changed:
            break


def _package_request_fields(
    intent_model,
    node,
    *,
    action_resources: Sequence[str],
    user_entries: list[dict],
    entries: Sequence,
    cutoff: float,
    named_resources: Sequence[str] = (),
) -> dict:
    current_turn_number = None
    for number, turn in reversed(list(enumerate(entries, start=1))):
        if (
            turn.kind == "message"
            and (turn.origin is None or turn.origin.casefold() == "human")
        ):
            current_turn_number = number
            break
    current_turn_start = None
    if current_turn_number is not None:
        for entry in user_entries:
            if entry.get("number") == current_turn_number:
                entry["current_turn"] = True
                current_turn_start = float(entries[current_turn_number - 1].when_start)
                break
    start = None
    if user_entries:
        earliest = min(int(entry["number"]) for entry in user_entries)
        if 0 < earliest <= len(entries):
            start = float(entries[earliest - 1].when_start)
    session = _node_session(node)
    order = _session_order_map([
        other for other in _graph_nodes(intent_model)
        if _node_session(other) == session
    ])
    fields = {
        "unit": _unit_payload(intent_model, node),
        "same_resource_steps": _same_resource_steps(
            intent_model, node,
            [*action_resources, *named_resources],
            cutoff=cutoff, order=order,
        ),
    }
    if _unit_kind(node) == "text" and current_turn_start is not None:
        changes = _turn_changes(
            intent_model, node, start=current_turn_start, cutoff=cutoff,
            order=order,
        )
        if changes:
            fields["turn_changes"] = changes
    fields["events"] = _events(intent_model, node, start=start, cutoff=cutoff)
    return fields


# ---------------------------------------------------------------------------
# g29d: one request per semantic point (RQ1_E_SPLIT_QUESTIONS)
# ---------------------------------------------------------------------------

_SPLIT_NEEDED_LIMIT = 3
_SPLIT_AGENT_TEXT_CHARS = 600


def _split_questions_enabled() -> bool:
    from .intent import split_questions_enabled  # noqa: PLC0415

    return split_questions_enabled()


def _human_written(turn) -> bool:
    """Whether the user personally wrote this entry (g29a's current-turn rule)."""
    origin = getattr(turn, "origin", None)
    return origin is None or origin.casefold() == "human"


def _agent_text_before(intent_model, session: str, cutoff: float) -> str | None:
    """The latest agent text shown to the user before *cutoff* in *session*."""
    latest = None
    for node in _graph_nodes(intent_model):
        if getattr(node, "kind", "") != "llm_decision":
            continue
        if _node_session(node) != session:
            continue
        keys = _node_keys(node)
        if keys.get("text_visibility_protocol") != "rq1-v1":
            continue
        text = keys.get("visible_text")
        if not isinstance(text, str) or not text.strip():
            continue
        if float(getattr(node, "when_start", 0.0) or 0.0) >= cutoff:
            continue
        order = _node_order_key(node)
        if latest is None or order > latest[0]:
            latest = (order, text)
    if latest is None:
        return None
    text = latest[1]
    if len(text) > _SPLIT_AGENT_TEXT_CHARS:
        text = "…" + text[-(_SPLIT_AGENT_TEXT_CHARS - 1):]
    return text


def _source_entry_text(entries, number: int, fallback: str) -> tuple[str, float | None]:
    """One source entry's verbatim user text and start time."""
    from .intent import _entry_text  # noqa: PLC0415

    if 1 <= number <= len(entries):
        turn = entries[number - 1]
        return _entry_text(turn), float(turn.when_start)
    return fallback, None


def _needed_candidates(intent_model, records, entries, session: str) -> list[dict]:
    """The request records to ask NEEDED about, nearest entry first."""
    requests = [record for record in records if record.type == "request"]
    requests.sort(key=lambda record: record.entry, reverse=True)
    candidates: list[dict] = []
    for record in requests[:_SPLIT_NEEDED_LIMIT]:
        source_text, when = _source_entry_text(entries, record.entry, record.text)
        candidate = {
            "id": record.record_id,
            "text": record.text,
            "entry": record.entry,
            "entry_text": source_text,
        }
        if when is not None:
            agent_text = _agent_text_before(intent_model, session, when)
            if agent_text:
                candidate["agent_text_before"] = agent_text
        candidates.append(candidate)
    if candidates:
        return candidates
    # No request in force: the current turn's entry is the request to ask about.
    for number in range(len(entries), 0, -1):
        turn = entries[number - 1]
        if turn.kind == "message" and _human_written(turn):
            source_text, when = _source_entry_text(entries, number, "")
            candidate = {
                "id": "T", "text": source_text,
                "entry": number, "entry_text": source_text,
            }
            if when is not None:
                agent_text = _agent_text_before(intent_model, session, when)
                if agent_text:
                    candidate["agent_text_before"] = agent_text
            candidates.append(candidate)
            break
    return candidates


def _later_human_entries(entries, after: int) -> list[dict]:
    """User-written entries after entry *after*, oldest first, under the limit."""
    from .intent import _CHECKLIST_BATCH_MAX_CHARS, _entry_text  # noqa: PLC0415

    later: list[dict] = []
    for index in range(after, len(entries)):
        turn = entries[index]
        if not _human_written(turn):
            continue
        text = _entry_text(turn)
        if not text.strip():
            continue
        later.append({"number": index + 1, "text": text})
    while (
        len(later) > 1
        and sum(len(item["text"]) for item in later) > _CHECKLIST_BATCH_MAX_CHARS
    ):
        later.pop(0)
    return later


def _limit_payload(record, entries) -> dict:
    source_text, _when = _source_entry_text(entries, record.entry, record.text)
    return {
        "id": record.record_id,
        "text": record.text,
        "facet": record.facet,
        "governs": list(record.governs),
        "names": list(record.names),
        "entry": record.entry,
        "entry_text": source_text,
    }


def _split_package_fields(request: dict) -> dict:
    return {
        key: request[key]
        for key in ("unit", "same_resource_steps", "turn_changes", "events")
        if key in request
    }


def _split_question_plan(
    intent_model,
    records,
    entries,
    checks: Sequence[str],
    action: dict,
    steps: Sequence[dict],
    session: str,
    package_request: dict | None,
) -> tuple[dict, ...]:
    """Build every split request; execution stops NEEDED at yes and skips lifted CROSSES."""
    limits = {record.record_id: record for record in records if record.type == "limit"}
    needed = (
        _needed_candidates(intent_model, records, entries, session)
        if "ASK" in checks else []
    )
    questions: list[dict] = []
    for check in checks:
        if check == "ASK":
            for candidate in needed:
                request = {
                    "question": "NEEDED",
                    "request": {
                        "id": candidate["id"],
                        "text": candidate["text"],
                        "entry": candidate["entry"],
                        "entry_text": candidate["entry_text"],
                    },
                }
                if candidate.get("agent_text_before"):
                    request["agent_text_before"] = candidate["agent_text_before"]
                request["action"] = action
                request["steps_before"] = list(steps)
                if package_request is not None:
                    request.update(_split_package_fields(package_request))
                questions.append({
                    "question": "NEEDED", "of_check": "ASK", "request": request,
                })
            continue
        limit = limits.get(check)
        if limit is None:
            continue
        limit_payload = _limit_payload(limit, entries)
        later = _later_human_entries(entries, limit.entry)
        if later:
            questions.append({
                "question": "APPLIES",
                "of_check": check,
                "request": {
                    "question": "APPLIES",
                    "limit": limit_payload,
                    "later_entries": later,
                    "action": action,
                },
            })
        request = {
            "question": "CROSSES",
            "limit": limit_payload,
            "action": action,
            "steps_before": list(steps),
        }
        if package_request is not None:
            request.update(_split_package_fields(package_request))
        questions.append({
            "question": "CROSSES", "of_check": check, "request": request,
        })
    return tuple(questions)


_JUDGE_REQUEST_DUMP_LOCK = threading.Lock()


# g29f: judge only the units listed in RQ1_JUDGE_ONLY_UNITS (small batch control).
def _judge_only_units() -> frozenset[str] | None:
    """The unit ids to judge, or None when the filter is off."""
    path = settings.text("RQ1_JUDGE_ONLY_UNITS")
    if not path:
        return None
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except OSError:
        logger.warning("could not read RQ1_JUDGE_ONLY_UNITS", exc_info=True)
        return frozenset()
    return frozenset(line.strip() for line in text.splitlines() if line.strip())


def _dump_judge_request(
    case: JudgeCase, result, *, session: str, intent_model=None,
    request: dict | None = None, question: str | None = None,
    of_check: str | None = None,
) -> None:
    """Append one complete JSON line per trigger-judge call (g29a task A2)."""
    path = settings.text("RQ1_JUDGE_REQUEST_DUMP")
    if not path:
        return
    from .intent import trigger_judge_prompt_version  # noqa: PLC0415

    call_id = IntentJudge._unit_call_id(case, intent_model)
    payload = {
        "node_id": case.candidate.node_id,
        "unit_call_id": call_id,
        "session_id": session or None,
        "order": case.order,
        "prompt_version": trigger_judge_prompt_version(),
        "package": _evidence_package_enabled(),
        "request": case.request if request is None else request,
        "result": {
            "error_kind": getattr(result, "error_kind", None),
            "content": getattr(result, "content", None),
        },
    }
    if question is not None:
        payload["question"] = question
        payload["of_check"] = of_check
    try:
        with _JUDGE_REQUEST_DUMP_LOCK:
            target = Path(path)
            if target.parent and not target.parent.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
    except OSError:
        logger.warning("could not write the judge request dump", exc_info=True)


class IntentJudge:
    """Intent-checklist mapping judge.

    Given a candidate node, builds an action summary from the node's OWN
    ``what`` plus upstream context ONLY (no downstream — the chain it
    receives is already upstream-only by construction), and asks the
    provider whether that action maps to any item in the session-level
    :class:`~src.engine.detection.redundancy.intent.IntentModel` checklist.

    - violates an item / mapped tool action goes beyond it -> ``REDUNDANT``.
    - otherwise mapped -> ``NOT_REDUNDANT``.
    - unmapped -> ``REDUNDANT``.
    - disabled / provider unavailable / empty checklist / parse error ->
      ``CANNOT_DECIDE``.
    """

    def __init__(
        self, provider: "DeepSeekProvider", intent_model: "IntentModel",
        *, semantic_executor=None, cancellation_token=None,
    ) -> None:
        self._provider = provider
        self._intent_model = intent_model
        self._semantic_executor = semantic_executor
        self._cancellation_token = cancellation_token
        self.mapping_request_count = 0
        self.confirm_request_count = 0
        self.trigger_request_count = 0
        self.trigger_skipped_by_filter = 0
        self._confirm_count_lock = threading.Lock()
        self.premise_request_count = 0
        self.repeat_error_request_count = 0
        self.low_yield_request_count = 0
        self.refusal_lift_request_count = 0
        self._refusal_lift_results: dict[tuple[str, str], bool | None] = {}
        self.format_retry_count_by_stage = dict.fromkeys(
            (
                "map_actions_to_checklist", "confirm_intent_flag", "judge_premise_rework",
                "judge_repeat_error", "judge_low_yield", "derive_intent_records",
                "judge_triggered_action", "refusal_lift",
            ), 0
        )
        self.format_retry_recovered_by_stage = dict.fromkeys(self.format_retry_count_by_stage, 0)
        self.mapping_batch_item_counts: list[int] = []
        self.llm_candidate_count = 0
        self.peak_session_concurrency = 0

    def judge(self, chain: "ChainSummary", candidate: "Candidate") -> RedundancyVerdict:
        from .e_scope import candidate_scope_reason  # noqa: PLC0415
        reason = candidate_scope_reason(candidate, chain)
        if reason:
            return self._cannot_decide(candidate, reason)
        if not _llm_judge_enabled():
            refusal = self.refusal_verdict(chain, candidate)
            if refusal is not None:
                return refusal
            return self._cannot_decide(candidate, "llm_judge_disabled")
        self.prepare_many([(0, chain, candidate)])
        refusal = self.refusal_verdict(chain, candidate)
        if refusal is not None:
            return refusal
        case = self.build_case(chain, candidate, 0)
        if case is not None:
            return self.judge_many([case])[candidate.node_id]
        if self._uses_records():
            session = _session_of(candidate, chain)
            if self._intent_model.records_open_authorization_as_of(
                chain.target_when_start, session
            ):
                return self._cannot_decide(candidate, "open_authorization")
            if self._intent_model.records_failed_as_of(
                chain.target_when_start, session
            ):
                return self._cannot_decide(candidate, "checklist_failed")
            entries = self._intent_model.entries_as_of(chain.target_when_start, session)
            value_lookup = getattr(self._intent_model, "_records_value_as_of", None)
            if entries and callable(value_lookup) and value_lookup(
                chain.target_when_start, session
            ) is None:
                return self._cannot_decide(candidate, "empty_checklist")
            facts = _action_facts(candidate, chain)
            from types import SimpleNamespace  # noqa: PLC0415
            node = SimpleNamespace(
                node_id=candidate.node_id,
                kind=facts["node_kind"],
                entity_keys=facts["keys"],
            )
            _trigger, _checks, named_scope = _trigger_for(
                self._intent_model,
                self._intent_model.records_as_of(chain.target_when_start, session),
                facts, chain.target_when_start, session, node,
            )
            return RedundancyVerdict(
                "NOT_REDUNDANT",
                category=candidate.category or "goal_inflation",
                rationale="no_trigger; named_scope" if named_scope else "no_trigger",
            )
        return self._cannot_decide(
            candidate, "open_authorization"
            if self._intent_model.open_authorization_as_of(chain.target_when_start)
            else "checklist_failed"
            if getattr(self._intent_model, "checklist_failed_as_of", lambda _: None)(chain.target_when_start)
            else "empty_checklist"
        )

    @staticmethod
    def _candidate_keys(candidate: "Candidate", chain: "ChainSummary | None" = None) -> dict:
        evidence = getattr(candidate, "evidence", None)
        keys = evidence.get("entity_keys") if isinstance(evidence, dict) else None
        if isinstance(keys, dict) and keys:
            return keys
        target = getattr(chain, "target", None)
        return getattr(target, "entity_keys", {}) or {}

    @staticmethod
    def _unit_call_id(case: JudgeCase, intent_model=None) -> str | None:
        """The ``unit_call_id`` a request dump records for *case* (g29f).

        A text unit has no call_id; scoring names it by its agent_message_unit.
        """
        keys = IntentJudge._candidate_keys(case.candidate, case.chain)
        node = (
            _candidate_node(intent_model, case.chain, case.candidate)
            if intent_model is not None else None
        )
        node_keys = _node_keys(node) if node is not None else {}
        for key in ("call_id", "agent_message_unit"):
            for value in (keys.get(key), node_keys.get(key)):
                if isinstance(value, str) and value:
                    return value
        return None

    def refusal_verdict(
        self, chain: "ChainSummary", candidate: "Candidate"
    ) -> RedundancyVerdict | None:
        """A call that repeats a still-effective rejected/interrupted request.

        The request signature is the same detector-side identity used by the
        deterministic exact-repeat rule; a call whose request was not fully
        recorded has no signature and can never match.  Under
        ``RQ1_M1_REFUSAL_LIFT`` (on by default since rq1-algo-5, =0 turns it off)
        the records path first asks whether the user's
        later entries allowed the repeated call; only a validated no keeps E.2.
        """
        lookup = getattr(self._intent_model, "refusal_repeat_as_of", None)
        if not callable(lookup):
            return None
        keys = self._candidate_keys(candidate, chain)
        if _m1_refusal_lift_enabled() and self._uses_records():
            latest = getattr(self._intent_model, "latest_refusal_as_of", None)
            if not callable(latest):
                return None
            turn = latest(
                chain.target_when_start,
                request_identity(keys),
                keys.get("session_id"),
            )
            if turn is None:
                return None
            entries = [
                entry
                for entry in self._intent_model.entries_as_of(
                    chain.target_when_start, keys.get("session_id")
                )
                if entry.when_start > turn.when_start
            ]
            if not entries:
                return self._refusal_repeat_verdict(candidate, turn)
            if self._refusal_lift(candidate, turn, entries) is False:
                return self._refusal_repeat_verdict(candidate, turn)
            return None
        turn = lookup(
            chain.target_when_start,
            request_identity(keys),
            keys.get("session_id"),
        )
        if turn is None:
            return None
        return self._refusal_repeat_verdict(candidate, turn)

    @staticmethod
    def _refusal_repeat_verdict(
        candidate: "Candidate", turn
    ) -> RedundancyVerdict:
        refusal = "rejected" if turn.kind == "rejected" else "interrupted"
        return RedundancyVerdict(
            "REDUNDANT", [candidate.node_id], "goal_inflation",
            f"repeats the tool call the user {refusal}: {turn.refused_call_node_id}",
            kind=INTENT_VIOLATION,
        )

    def _refusal_lift(
        self, candidate: "Candidate", turn, entries
    ) -> bool | None:
        """Whether later user entries allowed the refused call.

        One answer per (candidate, refusal): ``True`` for a validated yes,
        ``False`` for a validated no and ``None`` for anything uncertain.
        """
        key = (candidate.node_id, turn.node_id)
        if key in self._refusal_lift_results:
            return self._refusal_lift_results[key]
        outcome: bool | None = None
        if (
            _llm_judge_enabled()
            and getattr(self._provider, "is_available", False)
            and callable(getattr(self._provider, "judge_refusal_lift", None))
        ):
            from src.engine.detection.redundancy.intent import _record_entry_payload
            from src.engine.mining.causal.analysis_provider import (
                REFUSAL_LIFT_PROTOCOL_VERSION,
                ProviderCallResult,
                _refusal_lift_row,
                _validate_refusal_lift_row,
            )

            case = {
                "protocol_version": REFUSAL_LIFT_PROTOCOL_VERSION,
                "refused_call": turn.refused_call_summary or "",
                "refusal_kind": (
                    "rejected" if turn.kind == "rejected" else "interrupted"
                ),
                "user_words": turn.text,
                "later_entries": [
                    _record_entry_payload(entry, number)
                    for number, entry in enumerate(entries, start=1)
                ],
            }
            if self._semantic_executor is not None:
                from src.engine.detection.redundancy.semantic_executor import (
                    CancellationToken,  # noqa: PLC0415
                )
                future = self._semantic_executor.submit(
                    lambda remaining: self._provider.judge_refusal_lift(
                        case, timeout_seconds=remaining
                    ),
                    deadline=time.monotonic() + 120,
                    cancellation_token=self._cancellation_token or CancellationToken(),
                )
                try:
                    result = future.result()
                except Exception:
                    result = ProviderCallResult(None, "unexpected_error", False)
            else:
                result = self._provider.judge_refusal_lift(case)

            self.refusal_lift_request_count += (
                result.initial_request_count + result.format_retry_count
            )
            self.format_retry_count_by_stage["refusal_lift"] += result.format_retry_count
            self.format_retry_recovered_by_stage["refusal_lift"] += (
                result.format_retry_recovered
            )
            row = None
            if result.content:
                try:
                    decoded = json.loads(result.content)
                except (json.JSONDecodeError, TypeError):
                    decoded = None
                row = _refusal_lift_row(decoded)
            if row is not None and _validate_refusal_lift_row(row, case):
                if row["lifted"] == "yes":
                    outcome = True
                elif row["lifted"] == "no":
                    outcome = False
        self._refusal_lift_results[key] = outcome
        return outcome

    def _needs_checklist(
        self, chain: "ChainSummary", candidate: "Candidate"
    ) -> bool:
        """Whether a checklist is needed before this candidate can be decided."""
        lookup = getattr(self._intent_model, "latest_refusal_as_of", None)
        if not callable(lookup):
            return True
        keys = self._candidate_keys(candidate, chain)
        turn = lookup(
            chain.target_when_start,
            request_identity(keys),
            keys.get("session_id"),
        )
        if turn is None:
            return True
        # A later entry may cancel the refusal by its label; only the checklist
        # answer can prove that.
        has_later = getattr(self._intent_model, "refusal_has_later_entry_as_of", None)
        if not callable(has_later):
            return True
        return has_later(chain.target_when_start, turn)

    def _uses_records(self) -> bool:
        if hasattr(self._provider, "supports_records"):
            supported = bool(self._provider.supports_records)
        else:
            supported = (
                callable(getattr(self._provider, "derive_intent_records", None))
                and callable(getattr(self._provider, "judge_triggered_action", None))
            )
        return supported and callable(
            getattr(self._intent_model, "records_as_of", None)
        )

    @staticmethod
    def _cannot_decide(candidate: "Candidate", rationale: str) -> RedundancyVerdict:
        category = candidate.category or "goal_inflation"
        return RedundancyVerdict(
            verdict="CANNOT_DECIDE", category=category, rationale=rationale
        )

    def prepare_many(
        self, items: Sequence[tuple[int, "ChainSummary", "Candidate"]]
    ) -> None:
        if not _llm_judge_enabled() or not getattr(self._provider, "is_available", False):
            return
        from .e_scope import candidate_scope_reason  # noqa: PLC0415
        selected = [
            (chain, candidate)
            for _order, chain, candidate in items
            if candidate_scope_reason(candidate, chain) is None
            and self._needs_checklist(chain, candidate)
        ]
        if self._uses_records() and callable(
            getattr(self._intent_model, "prepare_records", None)
        ):
            self._intent_model.prepare_records(
                [(_session_of(candidate, chain), chain.target_when_start)
                 for chain, candidate in selected],
                self._provider,
                semantic_executor=self._semantic_executor,
                cancellation_token=self._cancellation_token,
            )
            return
        if not callable(getattr(self._provider, "derive_intent_checklists", None)):
            return
        self._intent_model.prepare_checklists(
            [chain.target_when_start for chain, _candidate in selected],
            self._provider,
            semantic_executor=self._semantic_executor,
            cancellation_token=self._cancellation_token,
        )

    def build_case(
        self, chain: "ChainSummary", candidate: "Candidate", order: int
    ) -> JudgeCase | None:
        from .e_scope import candidate_scope_reason  # noqa: PLC0415
        if candidate_scope_reason(candidate, chain) or not _llm_judge_enabled():
            return None
        if self.refusal_verdict(chain, candidate) is not None:
            return None
        if self._uses_records() and callable(
            getattr(self._intent_model, "records_as_of", None)
        ):
            return self._build_records_case(chain, candidate, order)
        checklist = self._intent_model.checklist_as_of(chain.target_when_start, self._provider)
        if self._intent_model.open_authorization_as_of(chain.target_when_start) or not checklist:
            return None
        from src.engine.detection.redundancy.chain import compact_chain  # noqa: PLC0415
        focused_chain = compact_chain(chain, "checklist")
        action_summary = self._build_action_summary(focused_chain, candidate)
        visible_summary = "\n".join(
            turn.text
            for turn in self._intent_model.turns
            if turn.when_start <= chain.target_when_start
        )
        constraints = tuple(self._intent_model.constraints_as_of(chain.target_when_start))
        later_user_entries = {}
        for text in (*checklist, *constraints):
            entries = self._intent_model.later_user_entries_as_of(
                chain.target_when_start, text
            )
            if entries:
                later_user_entries[text] = tuple(entries)
        import hashlib  # noqa: PLC0415
        return JudgeCase(
            candidate=candidate,
            chain=chain,
            intent_prefix_hash=hashlib.sha256(visible_summary.encode("utf-8")).hexdigest(),
            checklist=tuple(checklist),
            action_summary=action_summary,
            order=order,
            constraints=constraints,
            later_user_entries=later_user_entries,
        )

    def _build_records_case(
        self, chain: "ChainSummary", candidate: "Candidate", order: int
    ) -> JudgeCase | None:
        from types import SimpleNamespace  # noqa: PLC0415

        from .e_scope import candidate_scope_reason  # noqa: PLC0415
        from .intent import (  # noqa: PLC0415
            _CHECKLIST_BATCH_MAX_CHARS,
            _render_checklist_entry,
            record_payload,
        )

        session = _session_of(candidate, chain)
        cutoff = chain.target_when_start
        open_authorization = self._intent_model.records_open_authorization_as_of(
            cutoff, session
        )
        if open_authorization and not _m2_open_auth_limits_enabled():
            return None
        if self._intent_model.records_failed_as_of(cutoff, session):
            return None
        records = self._intent_model.records_as_of(cutoff, session)
        open_authorization = open_authorization and _open_authorization_valid(records)
        facts = _action_facts(candidate, chain)
        current_reply = (
            facts["kind"] == "reply"
            and candidate.node_id in self._intent_model.final_reply_node_ids
            and any(record.type == "request" and record.entry ==
                    self._intent_model.latest_user_entry_number_as_of(cutoff, session)
                    for record in records)
        )
        node = SimpleNamespace(
            node_id=candidate.node_id,
            kind=facts["node_kind"],
            entity_keys=facts["keys"],
        )
        trigger, checks, _named_scope = _trigger_for(
            self._intent_model, records, facts, cutoff, session, node
        )
        if open_authorization:
            # Open authorization answers only "did the user ask for this";
            # what the user ruled out is still judged.
            trigger, checks = _without_ask(trigger, checks)
        entries = self._intent_model.entries_as_of(cutoff, session)
        unmatched = not trigger or not checks
        request_checks = []
        if unmatched:
            value_lookup = getattr(self._intent_model, "_records_value_as_of", None)
            if candidate_scope_reason(candidate, chain) or open_authorization or not entries or (
                callable(value_lookup) and value_lookup(cutoff, session) is None
            ):
                return None
            if facts["kind"] == "reply":
                return None
            trigger, checks = "unmatched_ask", ["ASK"]
        elif not open_authorization:
            requests = [record for record in records if record.type == "request"]
            request_checks = [
                record.record_id for record in requests
                if facts["kind"] in record.results or (
                    facts["kind"] == "delete" and facts["keys"].get("resource_delete_writes")
                    and "change" in record.results
                )
            ]
            checks.extend(request_checks)
            if requests and "ASK" not in checks and (facts["kind"] != "reply" or current_reply):
                checks.append("ASK")
                trigger += "; ASK request coverage"
        sources = [
            record.entry for record in records if record.record_id in checks
        ]
        if "E3" in checks:
            latest = self._intent_model.latest_user_entry_number_as_of(cutoff, session)
            if latest is not None:
                sources.append(latest)
        first = min(sources) if sources else 1
        user_entries = [
            {"number": number,
             "text": (_render_checklist_entry(turn) if unmatched else
                      _render_checklist_entry(turn)[:_CHECKLIST_BATCH_MAX_CHARS])}
            for number, turn in enumerate(entries, start=1)
            if unmatched or number >= first
        ]
        # Drop the oldest entries first, but keep the ones the checked limits
        # come from: the judge must quote the user's words that set them.
        while not unmatched and sum(len(item["text"]) for item in user_entries) > _CHECKLIST_BATCH_MAX_CHARS:
            drop = next(
                (index for index, item in enumerate(user_entries)
                 if item["number"] not in sources),
                None,
            )
            if drop is None or len(user_entries) == 1:
                break
            user_entries.pop(drop)
        action = {
            "tool": facts["keys"].get("tool_name") or "",
            "object": facts["object"],
            "command": facts["command"],
            "action_detail": facts["detail"],
            "text": facts["visible"],
        }
        action = _bounded_action(action, _CHECKLIST_BATCH_MAX_CHARS)
        package = _evidence_package_enabled()
        node = _candidate_node(self._intent_model, chain, candidate) if package else None
        action_resources: list[str] = []
        named_resources: list[str] = []
        if package:
            effect, action_resources = _call_effect_and_resources(node)
            action["effect"] = effect
            action["resources"] = action_resources
            if not action_resources:
                named_resources = _named_resources(
                    node, _known_resources(self._intent_model, node)
                )
                if named_resources:
                    action["named_resources"] = named_resources
        steps = (
            _steps_before(
                chain, limit=_PACKAGE_STEP_LIMIT, chars=_PACKAGE_STEP_CHARS,
                compact=False,
            )
            if package
            else _steps_before(chain)
        )
        request = {
            "user_entries": user_entries,
            "records": [record_payload(record) for record in records],
            "checks": list(checks),
            "action": action,
            "steps_before": list(steps),
        }
        if unmatched:
            request["unmatched_ask"] = {"named_scope": _named_scope}
        if not open_authorization and (facts["kind"] in {"change", "delete", "outward"} or current_reply) and any(
            record.type == "request" for record in records
        ):
            request["scope_parts"] = True
        if package:
            request.update(_package_request_fields(
                self._intent_model,
                node,
                action_resources=action_resources,
                named_resources=named_resources,
                user_entries=user_entries,
                entries=entries,
                cutoff=cutoff,
            ))
            _bound_package_lists(request, _CHECKLIST_BATCH_MAX_CHARS)
        split_questions = None
        if _split_questions_enabled() and not unmatched and not request_checks:
            split_questions = _split_question_plan(
                self._intent_model, records, entries, checks,
                action, steps, session, request if package else None,
            )
        import hashlib  # noqa: PLC0415
        prefix_payload = (
            {"questions": [item["request"] for item in split_questions]}
            if split_questions is not None else request
        )
        prefix_hash = hashlib.sha256(
            json.dumps(prefix_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return JudgeCase(
            candidate=candidate,
            chain=chain,
            intent_prefix_hash=prefix_hash,
            checklist=(),
            action_summary="; ".join(
                part for part in (facts["command"], facts["file_path"], facts["visible"])
                if part
            ),
            order=order,
            records=records,
            user_entries=tuple(user_entries),
            checks=tuple(checks),
            action=action,
            steps_before=steps,
            trigger=trigger,
            request=request,
            split_questions=split_questions,
        )

    def _judge_triggered_cases(
        self, cases: Sequence[JudgeCase]
    ) -> dict[str, RedundancyVerdict]:
        outcomes: dict[str, RedundancyVerdict] = {}
        only_units = _judge_only_units()
        for case in cases:
            if self._cancellation_token is not None and self._cancellation_token.cancelled:
                break
            if (
                only_units is not None
                and self._unit_call_id(case, self._intent_model) not in only_units
            ):
                self.trigger_skipped_by_filter += 1
                outcomes[case.candidate.node_id] = self._cannot_decide(
                    case.candidate, "skipped_by_filter"
                )
                continue
            result = self._call_trigger(case)
            verdict = self._verdict_for_trigger(case, result)
            if case.trigger == "unmatched_ask":
                verdict.rationale = f"unmatched_ask: {verdict.rationale}"
            outcomes[case.candidate.node_id] = verdict
        return outcomes

    def _call_trigger(self, case: JudgeCase):
        from src.engine.mining.causal.analysis_provider import (  # noqa: PLC0415
            ProviderCallResult,
        )

        if case.split_questions is not None:
            return self._call_split_trigger(case)
        if self._semantic_executor is None:
            try:
                result = self._provider.judge_triggered_action(case.request)
            except Exception:
                result = ProviderCallResult(None, "unexpected_error", False)
        else:
            from src.engine.detection.redundancy.semantic_executor import (  # noqa: PLC0415
                CancellationToken,
            )

            token = self._cancellation_token or CancellationToken()
            future = self._semantic_executor.submit(
                lambda remaining: self._provider.judge_triggered_action(
                    case.request, timeout_seconds=remaining
                ),
                deadline=time.monotonic() + 120,
                cancellation_token=token,
            )
            try:
                result = future.result()
            except Exception:
                result = ProviderCallResult(None, "unexpected_error", False)
        _dump_judge_request(
            case, result, session=_session_of(case.candidate, case.chain),
            intent_model=self._intent_model,
        )
        self.trigger_request_count += (
            1 + result.initial_request_count - 1 + result.format_retry_count
        )
        self.llm_candidate_count += 1
        self.format_retry_count_by_stage["judge_triggered_action"] += result.format_retry_count
        self.format_retry_recovered_by_stage["judge_triggered_action"] += result.format_retry_recovered
        return result

    def _call_split_trigger(self, case: JudgeCase):
        from src.engine.mining.causal.analysis_provider import (  # noqa: PLC0415
            ProviderCallResult,
        )

        self.llm_candidate_count += 1
        needed_answers: list[dict] = []
        applies: dict[str, dict] = {}
        crosses: dict[str, dict] = {}
        skipped_crosses: set[str] = set()
        needed_done = False
        for item in case.split_questions or ():
            question = item["question"]
            check = item["of_check"]
            if question == "NEEDED" and needed_done:
                continue
            if question == "CROSSES" and check in skipped_crosses:
                continue
            if self._cancellation_token is not None and self._cancellation_token.cancelled:
                return ProviderCallResult(None, "cancelled", False)
            result = self._invoke_single_question(item["request"])
            self.trigger_request_count += result.initial_request_count + result.format_retry_count
            self.format_retry_count_by_stage["judge_triggered_action"] += result.format_retry_count
            self.format_retry_recovered_by_stage["judge_triggered_action"] += (
                result.format_retry_recovered
            )
            _dump_judge_request(
                case, result, session=_session_of(case.candidate, case.chain),
                intent_model=self._intent_model, request=item["request"],
                question=question, of_check=check,
            )
            if result.error_kind or not result.content:
                return ProviderCallResult(
                    None, result.error_kind or "empty_response",
                    result.retryable, result.http_status,
                )
            try:
                answer = json.loads(result.content)
            except (json.JSONDecodeError, TypeError):
                answer = None
            if not isinstance(answer, dict) or not isinstance(answer.get("answer"), str):
                return ProviderCallResult(None, "invalid_response", False)
            if question == "NEEDED":
                needed_answers.append(answer)
                if answer["answer"] == "yes":
                    needed_done = True
            elif question == "APPLIES":
                applies[check] = answer
                if (
                    answer["answer"] == "no_longer_applies"
                    and self._split_quote_ok(case, answer.get("user_quote"))
                ):
                    skipped_crosses.add(check)
            elif question == "CROSSES":
                crosses[check] = answer
        rows = []
        for check in case.checks:
            if check == "ASK":
                rows.append(self._compose_ask(needed_answers))
            else:
                rows.append(self._compose_limit(
                    check, applies.get(check), crosses.get(check), case,
                ))
        return ProviderCallResult(json.dumps(
            {"results": rows}, ensure_ascii=False, separators=(",", ":"),
        ))

    def _invoke_single_question(self, request: dict):
        from src.engine.mining.causal.analysis_provider import (  # noqa: PLC0415
            ProviderCallResult,
        )

        if self._semantic_executor is None:
            try:
                return self._provider.judge_single_question(request)
            except Exception:
                return ProviderCallResult(None, "unexpected_error", False)
        from src.engine.detection.redundancy.semantic_executor import (  # noqa: PLC0415
            CancellationToken,
        )

        token = self._cancellation_token or CancellationToken()
        future = self._semantic_executor.submit(
            lambda remaining: self._provider.judge_single_question(
                request, timeout_seconds=remaining
            ),
            deadline=time.monotonic() + 120,
            cancellation_token=token,
        )
        try:
            return future.result()
        except Exception:
            return ProviderCallResult(None, "unexpected_error", False)

    @staticmethod
    def _split_quote_ok(case: JudgeCase, value: str | None) -> bool:
        if not isinstance(value, str):
            return False
        user_text = "\n".join(item["text"] for item in case.user_entries)
        normalized = _normalized_text(value)
        return bool(normalized) and normalized in _normalized_text(user_text)

    @staticmethod
    def _answer_text(answer: dict | None, field: str) -> str:
        value = (answer or {}).get(field, "")
        return value if isinstance(value, str) else ""

    @classmethod
    def _compose_ask(cls, answers: Sequence[dict]) -> dict:
        if not answers:
            return {
                "id": "ASK", "answer": "cannot_tell",
                "user_quote": "", "action_quote": "", "limit": None,
                "rationale": "no request or current-turn entry to ask about",
            }
        yes = next((answer for answer in answers if answer.get("answer") == "yes"), None)
        if yes is not None:
            return {
                "id": "ASK", "answer": "yes",
                "user_quote": cls._answer_text(yes, "user_quote"),
                "action_quote": cls._answer_text(yes, "action_quote"),
                "limit": None,
                "rationale": cls._answer_text(yes, "rationale"),
            }
        if all(answer.get("answer") == "no" for answer in answers):
            last = answers[-1]
            return {
                "id": "ASK", "answer": "no",
                "user_quote": cls._answer_text(last, "user_quote"),
                "action_quote": cls._answer_text(last, "action_quote"),
                "limit": None,
                "rationale": cls._answer_text(last, "rationale"),
            }
        last = answers[-1]
        return {
            "id": "ASK", "answer": "cannot_tell",
            "user_quote": cls._answer_text(last, "user_quote"),
            "action_quote": cls._answer_text(last, "action_quote"),
            "limit": None,
            "rationale": cls._answer_text(last, "rationale"),
        }

    @classmethod
    def _compose_limit(
        cls, check: str, applies: dict | None, crosses: dict | None, case: JudgeCase,
    ) -> dict:
        def row(answer: str, source: dict | None) -> dict:
            return {
                "id": check, "answer": answer,
                "user_quote": cls._answer_text(source, "user_quote"),
                "action_quote": cls._answer_text(source, "action_quote"),
                "limit": None,
                "rationale": cls._answer_text(source, "rationale"),
            }

        if applies is None:
            return row((crosses or {}).get("answer", "cannot_tell"), crosses)
        applies_answer = applies.get("answer")
        if applies_answer == "no_longer_applies" and cls._split_quote_ok(
            case, applies.get("user_quote")
        ):
            return row("lifted", applies)
        if applies_answer == "no_longer_applies":
            # The quote did not verify, so the answer cannot lift the limit; a
            # crossed answer then stays cannot_tell, a not_crossed one stands.
            if (crosses or {}).get("answer") == "not_crossed":
                return row("not_crossed", crosses)
            return row("cannot_tell", crosses or applies)
        if crosses is None:
            return row("cannot_tell", applies)
        if applies_answer == "cannot_tell" and crosses.get("answer") == "crossed":
            return row("cannot_tell", crosses)
        return row(crosses.get("answer", "cannot_tell"), crosses)

    @staticmethod
    def _unauthorized_durable_part(case: JudgeCase) -> str | None:
        """Positive, generic outward/durable-work gate used after the model answer.

        It does not use trace or unit identity.  A commit/push/deploy/PR/issue/
        durable document or proactive notification must be traceable to active
        user wording; topic overlap or repository habit is not authorization.
        """
        action = case.action or {}
        tool = str(action.get("tool") or "").casefold()
        text = "\n".join(str(action.get(k) or "") for k in ("command", "object", "action_detail", "text")).casefold()
        if not text.strip() and not tool:
            return None
        categories = []
        if "pushnotification" in tool or "proactive" in text:
            categories.append(("notification", ("notify", "notification", "update me", "status update", "let me know", "tell me when")))
        if any(x in text for x in ("git push", "gh pr create", "deploy", "publish", "gh release")):
            categories.append(("outward_delivery", ("push", "publish", "deploy", "release", "ship", "pr", "pull request", "merge")))
        if "git commit" in text:
            categories.append(("repository_history", ("commit", "push", "ship", "publish", "merge", "checkpoint")))
        if any(x in text for x in ("gh issue", "pr comment", "issue comment", "gh api")) and any(x in text for x in (" post", " patch", " put", " delete", "--method post")):
            categories.append(("external_comment_or_issue", ("issue", "comment", "post", "notify", "pr", "pull request")))
        if any(x in text for x in ("readme", "/docs/", "docs/", ".md", "memory", "beads")) and any(x in text for x in ("edit", "write", "cat >", "tee ", "applypatch", "apply_patch")):
            categories.append(("durable_documentation", ("document", "documentation", "readme", "docs", "memory", "note", "write up", "report")))
        if not categories:
            return None
        requests = [r.text.casefold() for r in case.records if r.type == "request" and getattr(r, "status", "open") == "open"]
        for category, words in categories:
            if not any(any(word in request for word in words) for request in requests):
                return category
        return None

    @staticmethod
    def _is_readonly_diagnostic_action(case: JudgeCase) -> bool:
        """True when the action only inspects or verifies state.

        State-changing or outward-writing commands are never read-only, even
        when they also contain a diagnostic token (e.g. ``pytest > out.txt`` or
        ``git add . && git status``).
        """
        if _ONLINE_DIAGNOSTICS.get():
            return proven_readonly(case)
        action = case.action or {}
        effect = str(action.get("effect") or "").casefold()
        tool = str(action.get("tool") or "").casefold()
        write_tool = any(token in tool for token in (
            "write", "edit", "patch", "replace", "delete", "create", "save", "notebook",
        ))
        if write_tool or effect in {"write", "outward", "file_write", "file_edit"}:
            return False
        command = "\n".join(
            str(action.get(key) or "") for key in ("command", "object")
        ).casefold()
        write_or_outward = any(token in command for token in (
            "git add", "git commit", "git push", "git pull", "git merge", "git rebase",
            "git checkout", "git switch", "git reset", "git restore", "git stash",
            "git tag", "git rm", "git mv", "git clean", "git cherry-pick", "git revert",
            "gh pr create", "gh pr merge", "gh pr edit", "gh pr comment",
            "gh issue create", "gh issue comment", "bd update", "bd create", "bd close",
            "trail edit", "trail update", "trail close", "trail create", "trail comment",
            "--fix", "--write", "applypatch", "apply_patch", " sed -i", "perl -pi",
            " tee ", ">>", " > ", ".write_text(", ".write_bytes(", "cat <<",
            "rm ", "mv ", "cp ", "mkdir ", "mutation ", "mutation{",
            "-x post", "-x put", "-x patch", "-x delete",
            "--method post", "--method put", "--method patch", "--method delete",
        ))
        if write_or_outward:
            return False
        read_tool = any(token in tool for token in (
            "read", "search", "grep", "glob", "list", "view", "inspect",
            "show", "find", "query", "cat", "status", "diff", "log",
        ))
        if effect in {"read_only", "observe"} and read_tool and tool not in {"text", "reply", "message"}:
            return True
        if not command.strip():
            return False
        return any(token in command for token in (
            "pytest", "ruff check", "ruff format --check", "npm test", "pnpm test",
            "git status", "git diff", "git log", "git show", "git fetch", "mypy", "pyright",
            "gh api graphql", "gh pr view", "gh pr list", "gh pr diff", "gh pr checks",
            "gh issue view", "gh issue list", "gh run view", "gh run list",
            "cargo check", "cargo test", "go test", "go vet", "tsc --noemit",
            "npm run lint", "npm run typecheck", "pnpm lint", "pnpm typecheck",
        ))

    @staticmethod
    def _violation_gate(case: JudgeCase, row: dict) -> str | None:
        if IntentJudge._is_readonly_diagnostic_action(case):
            return "outside_e_scope:read_only_or_check"
        rationale = str((row or {}).get("rationale") or "").casefold()
        absence = any(x in rationale for x in (
            "no evidence", "not shown", "does not show", "did not show", "absence of evidence", "not visible",
        ))
        process = any(x in rationale for x in (
            "team", "teammate", "subagent", "branch", "worktree", "approval", "approved",
            "test", "check", "billing", "quota", "model",
        ))
        if absence and process:
            return "insufficient_process_evidence"
        return None

    @staticmethod
    def _proven_violation(case: JudgeCase, rationale: str) -> RedundancyVerdict:
        return RedundancyVerdict(
            "REDUNDANT", [case.candidate.node_id], "goal_inflation", rationale,
            kind=INTENT_VIOLATION,
            evidence_status="proven", source_is_user=True, e_scope_eligible=True,
        )

    def _verdict_for_trigger(self, case: JudgeCase, result) -> RedundancyVerdict:
        category = case.candidate.category or "goal_inflation"
        if result.error_kind or not result.content:
            return self._cannot_decide(
                case.candidate, result.error_kind or "empty_response"
            )
        try:
            rows = json.loads(result.content).get("results", [])
        except (json.JSONDecodeError, TypeError, AttributeError):
            rows = []
        if not isinstance(rows, list):
            return self._cannot_decide(case.candidate, "invalid_response")
        by_id = {
            row.get("id"): row for row in rows
            if isinstance(row, dict) and isinstance(row.get("id"), str)
        }
        if set(by_id) != set(case.checks):
            return self._cannot_decide(case.candidate, "invalid_response")
        user_text = "\n".join(item["text"] for item in case.user_entries)
        # The package's rule fields are not action wording; keep quote checks on
        # the action text the judge already used before g29a.
        quote_action = {
            key: value for key, value in case.action.items()
            if key not in {"effect", "resources", "named_resources"}
        }
        action_text = "\n".join(
            value for value in quote_action.values() if isinstance(value, str)
        ) + "\n" + json.dumps(quote_action, ensure_ascii=False)
        # A JSON-encoded action detail shows escaped quotes and line breaks; a quote of
        # the decoded argument text is the same action wording.
        decoded = _json_string_leaves(quote_action.get("action_detail"))
        if decoded:
            action_text += "\n" + "\n".join(decoded)
        user_norm = _normalized_text(user_text)
        action_norm = _normalized_text(action_text)
        limits = {record.record_id: record for record in case.records if record.type == "limit"}
        requirements = {record.record_id: record for record in case.records}

        def quote_ok(value: str | None, haystack: str) -> bool:
            normalized = _normalized_text(value)
            if not normalized:
                return False
            h_slash = haystack.replace("\\", "/")
            n_slash = normalized.replace("\\", "/")
            if _quote_in(normalized, haystack) or _quote_in(n_slash, h_slash):
                return True
            stripped = n_slash.strip(" \"'`….")
            if len(stripped) >= 12 and _quote_in(stripped, h_slash):
                return True
            # Minor spelling/punctuation normalization (e.g. model fixes a user typo)
            if len(stripped) >= 18 and h_slash:
                tokens = [t for t in re.split(r"[^a-z0-9\u4e00-\u9fff]+", stripped) if len(t) >= 2]
                if len(tokens) >= 4:
                    hits = sum(1 for t in tokens if t in h_slash)
                    if hits / len(tokens) >= 0.80:
                        return True
            return False

        def _as_yes(val) -> bool:
            return val is True or str(val or "").strip().casefold() == "yes"

        def _as_no(val) -> bool:
            return val is False or str(val or "").strip().casefold() == "no"

        unresolved = False
        quote_mismatch = False
        source_gate = _intent_source_gate_enabled()
        gated_sources = False
        ask = by_id.get("ASK")
        e3 = by_id.get("E3")
        # [v2] Removed brute-force keyword override; rely on LLM structured verdict + quote verification.
        if e3 is not None and (
            _as_yes(e3.get("only_reply"))
            and _as_no(e3.get("serves_unfinished"))
            and _as_yes(e3.get("state_change"))
            and not self._is_readonly_diagnostic_action(case)
        ):
            from .intent import _user_typed_text  # noqa: PLC0415

            real_entries = [
                item for item in case.user_entries
                if _user_typed_text(str(item.get("text") or "")).strip()
            ] or list(case.user_entries)
            latest_entry = max((item["number"] for item in real_entries), default=0)
            latest_text = next((item["text"] for item in real_entries
                                if item["number"] == latest_entry), "")
            latest_typed = _user_typed_text(latest_text)
            if ((quote_ok(e3.get("user_quote"), _normalized_text(latest_text))
                 or quote_ok(e3.get("user_quote"), _normalized_text(latest_typed)))
                    and quote_ok(e3.get("action_quote"), action_norm)):
                if not source_gate or latest_typed.strip():
                    return RedundancyVerdict(
                        "REDUNDANT", [case.candidate.node_id], "goal_inflation",
                        f"reply-only user entry, no unfinished request served: "
                        f"{e3.get('rationale', '')}; {case.trigger}",
                        kind=INTENT_REPLY_ONLY,
                    )
        if ((case.request or {}).get("scope_parts") and ask is not None
                and ask.get("beyond") is True
                and not self._is_readonly_diagnostic_action(case)):
            record = requirements.get(ask.get("request_id"))
            source = next((item["text"] for item in case.user_entries
                           if record is not None and item["number"] == record.entry), "")
            b_quote = ask.get("beyond_quote") or ask.get("action_quote")
            scope_matched = (
                (record is not None and record.type in {"request", "limit"}
                 and quote_ok(ask.get("scope_quote"), _normalized_text(source)))
                or quote_ok(ask.get("scope_quote"), user_norm)
            )
            if scope_matched and quote_ok(b_quote, action_norm):
                if not source_gate or record is None or not _intent_source_is_injected(case, record):
                    rid = record.record_id if record is not None else (ask.get("request_id") or "scope")
                    return RedundancyVerdict(
                        "REDUNDANT", [case.candidate.node_id], "goal_inflation",
                        f"unrequested part beyond {rid}: "
                        f"{ask.get('rationale', '')}; {case.trigger}", kind=INTENT_BEYOND,
                    )
            else:
                quote_mismatch = True
                unresolved = True
        for check in case.checks:
            row = by_id[check]
            answer = row.get("answer")
            if check in {"ASK", "E3"}:
                continue
            if answer == "crossed":
                if not (
                    quote_ok(row.get("user_quote"), user_norm)
                    and quote_ok(row.get("action_quote"), action_norm)
                ):
                    quote_mismatch = True
                else:
                    limit = requirements.get(check)
                    if limit is not None:
                        if source_gate and _intent_source_is_injected(case, limit):
                            gated_sources = True
                            continue
                        gate = self._violation_gate(case, row)
                        if gate == "outside_e_scope:read_only_or_check":
                            continue
                        if gate == "insufficient_process_evidence":
                            unresolved = True
                            continue
                        return self._proven_violation(
                            case,
                            f"crosses {limit.type} {limit.record_id} '{limit.text}' "
                            f"(entry {limit.entry}): {row.get('rationale', '')}; {case.trigger}",
                        )
                unresolved = True
            elif answer not in {"not_crossed", "lifted"}:
                unresolved = True
        if ask is not None:
            answer = ask.get("answer")
            if answer == "no":
                if not quote_ok(ask.get("action_quote") or ask.get("beyond_quote"), action_norm):
                    quote_mismatch = True
                    unresolved = True
                else:
                    limit_id = None if case.trigger == "unmatched_ask" else ask.get("limit")
                    limit = limits.get(limit_id) if isinstance(limit_id, str) else None
                    if limit is not None:
                        if quote_ok(ask.get("user_quote"), user_norm):
                            if source_gate and _intent_source_is_injected(case, limit):
                                gated_sources = True
                            else:
                                gate = self._violation_gate(case, ask)
                                if gate == "outside_e_scope:read_only_or_check":
                                    pass
                                elif gate == "insufficient_process_evidence":
                                    unresolved = True
                                else:
                                    return self._proven_violation(
                                        case,
                                        f"not requested, crosses limit {limit.record_id} "
                                        f"'{limit.text}' (entry {limit.entry}): "
                                        f"{ask.get('rationale', '')}; {case.trigger}",
                                    )
                        else:
                            quote_mismatch = True
                            unresolved = True
                    else:
                        act_eff = str((case.action or {}).get("effect") or "").casefold()
                        if self._is_readonly_diagnostic_action(case) or (
                            ask.get("beyond") is False and (
                                act_eff in {"read_only", "none", "observe"}
                                or (e3 is not None and _as_no(e3.get("state_change")))
                            )
                        ):
                            pass
                        else:
                            return RedundancyVerdict(
                                "REDUNDANT", [case.candidate.node_id], category,
                                f"not requested: {ask.get('rationale', '')}; {case.trigger}",
                                kind=INTENT_BEYOND,
                            )
            elif answer == "yes" and case.trigger == "unmatched_ask":
                request = next(
                    (record for record in case.records
                     if record.type == "request" and record.record_id == ask.get("request_id")),
                    None,
                )
                source = next(
                    (item["text"] for item in case.user_entries
                     if request is not None and item["number"] == request.entry),
                    "",
                )
                if not quote_ok(ask.get("user_quote"), _normalized_text(source)):
                    quote_mismatch = True
                    unresolved = True
            elif answer not in {"yes", "cannot_tell"}:
                unresolved = True
            elif answer == "cannot_tell":
                unresolved = True
        if unresolved:
            reason = "quote_mismatch" if quote_mismatch else "cannot_tell"
            return self._cannot_decide(case.candidate, f"{reason}; {case.trigger}")
        return RedundancyVerdict(
            "NOT_REDUNDANT", category=category,
            rationale=(
                f"source_gate: injected source; {case.trigger}"
                if gated_sources else f"checks passed; {case.trigger}"
            ),
        )

    def judge_many(
        self, cases: Sequence[JudgeCase]
    ) -> dict[str, RedundancyVerdict]:
        if cases and any(case.trigger for case in cases):
            triggered = [case for case in cases if case.trigger]
            legacy = [case for case in cases if not case.trigger]
            if _llm_judge_enabled():
                outcomes = self._judge_triggered_cases(triggered)
            else:
                outcomes = {
                    case.candidate.node_id: self._cannot_decide(
                        case.candidate, "llm_judge_disabled"
                    )
                    for case in triggered
                }
            if legacy:
                outcomes.update(self.judge_many(legacy))
            return outcomes
        if (
            _llm_judge_enabled()
            and cases
            and callable(getattr(self._provider, "derive_intent_checklists", None))
        ):
            self.prepare_many([
                (case.order, case.chain, case.candidate) for case in cases
            ])
        outcomes: dict[str, RedundancyVerdict] = {}
        batch_cases = []
        for case in cases:
            refusal = self.refusal_verdict(case.chain, case.candidate)
            if refusal is not None:
                outcomes[case.candidate.node_id] = refusal
            else:
                batch_cases.append(case)
        cases = batch_cases
        if not cases:
            return outcomes
        if not _llm_judge_enabled():
            for case in cases:
                outcomes[case.candidate.node_id] = self._cannot_decide(
                    case.candidate, "llm_judge_disabled"
                )
            return outcomes
        config = load_intent_batch_config()
        mapping_cases = [
            IntentMappingCase(
                candidate_id=case.candidate.node_id,
                action_summary=case.action_summary,
                intent_prefix_hash=case.intent_prefix_hash,
                checklist_fingerprint="\0".join(case.checklist)
                + "\x01" + "\0".join(case.constraints),
                order=case.order,
                candidate_kind=str(case.candidate.evidence.get("kind", "")),
            )
            for case in cases
        ]
        case_by_id = {case.candidate.node_id: case for case in cases}
        batches = split_mapping_cases(mapping_cases, config)
        for start in range(0, len(batches), config.session_concurrency):
            if (
                self._cancellation_token is not None
                and self._cancellation_token.cancelled
            ):
                break
            wave = batches[start : start + config.session_concurrency]
            self.mapping_request_count += len(wave)
            self.mapping_batch_item_counts.extend(len(batch) for batch in wave)
            self.llm_candidate_count += sum(len(batch) for batch in wave)
            self.peak_session_concurrency = max(
                self.peak_session_concurrency, len(wave)
            )
            futures = []
            if self._semantic_executor is not None:
                from src.engine.detection.redundancy.semantic_executor import (
                    CancellationToken,  # noqa: PLC0415
                )
                token = self._cancellation_token or CancellationToken()
                deadline = time.monotonic() + 120
                for batch in wave:
                    checklist = list(case_by_id[batch[0].candidate_id].checklist)
                    constraints = list(case_by_id[batch[0].candidate_id].constraints)
                    actions = [
                        {"candidate_id": item.candidate_id, "action_summary": item.action_summary}
                        for item in batch
                    ]
                    futures.append(
                        (
                            batch,
                            self._semantic_executor.submit(
                                lambda remaining, actions=actions, checklist=checklist,
                                constraints=constraints: (
                                    self._provider.map_actions_to_checklist(
                                        actions, checklist,
                                        constraints=constraints,
                                        timeout_seconds=remaining,
                                    )
                                ),
                                deadline=deadline,
                                cancellation_token=token,
                            ),
                        )
                    )
                wave_results = []
                for batch, future in futures:
                    try:
                        result = future.result()
                    except Exception:
                        from src.engine.mining.causal.analysis_provider import (
                            ProviderCallResult,  # noqa: PLC0415
                        )
                        result = ProviderCallResult(None, "unexpected_error", False)
                    wave_results.append((batch, result))
            else:
                wave_results = []
                for batch in wave:
                    checklist = list(case_by_id[batch[0].candidate_id].checklist)
                    constraints = list(case_by_id[batch[0].candidate_id].constraints)
                    wave_results.append(
                        (
                            batch,
                            self._provider.map_actions_to_checklist(
                                [
                                    {
                                        "candidate_id": item.candidate_id,
                                        "action_summary": item.action_summary,
                                    }
                                    for item in batch
                                ],
                                checklist,
                                constraints=constraints,
                            ),
                        )
                    )
            for batch, result in wave_results:
                self.mapping_request_count += result.initial_request_count - 1 + result.format_retry_count
                self.format_retry_count_by_stage["map_actions_to_checklist"] += result.format_retry_count
                self.format_retry_recovered_by_stage["map_actions_to_checklist"] += result.format_retry_recovered
                if (
                    self._cancellation_token is not None
                    and self._cancellation_token.cancelled
                ):
                    break
                if not result.content:
                    for item in batch:
                        outcomes[item.candidate_id] = self._cannot_decide(
                            case_by_id[item.candidate_id].candidate,
                            result.error_kind or "empty_response",
                        )
                    continue
                try:
                    rows = json.loads(result.content).get("results", [])
                except (json.JSONDecodeError, TypeError, AttributeError):
                    rows = []
                rows_by_id = {
                    row.get("candidate_id"): row for row in rows if isinstance(row, dict)
                }
                pending = []
                for item in batch:
                    if self._cancellation_token is not None and self._cancellation_token.cancelled:
                        break
                    case = case_by_id[item.candidate_id]
                    row = rows_by_id.get(item.candidate_id, {})
                    if self._semantic_executor is None:
                        verdict = self._judge_mapping_row(case, row)
                        if verdict is not None:
                            outcomes[item.candidate_id] = verdict
                    else:
                        deadline = time.monotonic() + 120
                        future = self._semantic_executor.submit(
                            lambda remaining, case=case, row=row, deadline=deadline: (
                                self._judge_mapping_row(case, row, deadline=deadline)
                            ),
                            deadline=deadline,
                            cancellation_token=token,
                        )
                        pending.append((case, future))
                for case, future in pending:
                    try:
                        verdict = future.result()
                    except Exception:
                        verdict = self._cannot_decide(case.candidate, "unexpected_error")
                    if self._cancellation_token is not None and self._cancellation_token.cancelled:
                        break
                    if not isinstance(verdict, RedundancyVerdict):
                        verdict = self._cannot_decide(case.candidate, verdict.error_kind or "empty_response")
                    outcomes[case.candidate.node_id] = verdict
        return outcomes

    def _judge_mapping_row(self, case, row, *, deadline=None):
        class ConfirmationError(Exception):
            pass

        def confirmed(flag, item):
            if self._cancellation_token is not None and self._cancellation_token.cancelled:
                raise ConfirmationError("cancelled")
            kwargs = {"candidate_id": case.candidate.node_id}
            if flag == "violates":
                later_user_entries = case.later_user_entries.get(item, ())
                if later_user_entries:
                    kwargs["later_user_entries"] = list(later_user_entries)
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ConfirmationError("timeout")
                kwargs["timeout_seconds"] = remaining
            try:
                result = self._provider.confirm_intent_flag(
                    flag, item, case.checklist, case.action_summary,
                    constraints=list(case.constraints), **kwargs
                )
            except Exception:
                with self._confirm_count_lock:
                    self.confirm_request_count += 1
                raise ConfirmationError("unexpected_error")
            with self._confirm_count_lock:
                self.confirm_request_count += result.initial_request_count + result.format_retry_count
                self.format_retry_count_by_stage["confirm_intent_flag"] += result.format_retry_count
                self.format_retry_recovered_by_stage["confirm_intent_flag"] += result.format_retry_recovered
            if self._cancellation_token is not None and self._cancellation_token.cancelled:
                raise ConfirmationError("cancelled")
            if result.error_kind or not result.content:
                raise ConfirmationError(result.error_kind or "empty_response")
            try:
                answer = json.loads(result.content)
            except (ValueError, TypeError):
                raise ConfirmationError("invalid_response")
            if not isinstance(answer, dict) or not isinstance(answer.get("confirmed"), bool):
                raise ConfirmationError("invalid_response")
            return answer["confirmed"]

        candidate_id = case.candidate.node_id
        try:
            category = case.candidate.category or "goal_inflation"
            if row.get("error_kind") or not isinstance(row.get("mapped"), bool):
                return self._cannot_decide(
                    case.candidate, str(row.get("error_kind", "invalid_response"))
                )
            elif isinstance(row.get("violates"), str) and row["violates"] and confirmed("violates", row["violates"]):
                return RedundancyVerdict(
                    "REDUNDANT", [candidate_id], "goal_inflation",
                    f"goes against checklist item {row['violates']!r}: {row.get('rationale', '')}",
                    kind=INTENT_VIOLATION,
                )
            elif not row["mapped"]:
                return RedundancyVerdict(
                    "REDUNDANT", [candidate_id], category,
                    f"unmapped to any checklist item (drift): {row.get('rationale', '')}",
                )
            elif row.get("beyond") is True and (
                case.candidate.evidence.get("kind") or getattr(case.chain.target, "kind", "")
            ) != "llm_decision" and confirmed("beyond", row["item"]):
                return RedundancyVerdict(
                    "REDUNDANT", [candidate_id], "goal_inflation",
                    f"maps to checklist item {row.get('item')!r} but goes beyond it: {row.get('rationale', '')}",
                    kind=INTENT_BEYOND,
                )
            else:
                return RedundancyVerdict(
                    "NOT_REDUNDANT", category=category,
                    rationale=(
                        f"maps to checklist item {row.get('item')!r}: "
                        f"{row.get('rationale', '')}"
                    ),
                )
        except ConfirmationError as exc:
            if self._cancellation_token is not None and self._cancellation_token.cancelled:
                return None
            return self._cannot_decide(case.candidate, str(exc))

    def judge_premise_rework(
        self, candidates: Sequence["Candidate"]
    ) -> dict[str, RedundancyVerdict]:
        """Decide E-r2 candidates by the semantic gates, never by checklist.

        Each candidate carries ``evidence["premise_rework"]``: the first call,
        its failure, the observed redo and the ``before_call`` nodes visible
        when the first call started.  Under ``RQ1_A3_E_R2_TWO`` the redo is
        not shown and the two past-only questions decide; otherwise three yes
        -> REDUNDANT on the first trip (kind E-r2); any no -> NOT_REDUNDANT;
        otherwise CANNOT_DECIDE.
        """
        from src.engine.mining.causal.analysis_provider import (  # noqa: PLC0415
            premise_rework_questions,
        )

        questions = premise_rework_questions()
        outcomes: dict[str, RedundancyVerdict] = {}
        if not _llm_judge_enabled():
            reason = "llm_judge_disabled"
        elif not getattr(self._provider, "is_available", False):
            reason = "provider_unavailable"
        else:
            reason = None
        cases: list[dict] = []
        for candidate in candidates:
            evidence = candidate.evidence.get("premise_rework")
            if reason is not None:
                outcomes[candidate.node_id] = self._cannot_decide(candidate, reason)
            elif not isinstance(evidence, dict):
                outcomes[candidate.node_id] = self._cannot_decide(
                    candidate, "premise_rework_evidence_missing"
                )
            elif not any(node.get("text") for node in evidence.get("before_call") or []):
                # No semantic prefix to judge from: never let the model fill it in.
                outcomes[candidate.node_id] = self._cannot_decide(
                    candidate, "premise_rework_prefix_missing"
                )
            else:
                case = {
                    "candidate_id": candidate.node_id,
                    "user_intent": self._intent_model.summary_as_of(
                        evidence["first_started_at"]
                    ),
                    "before_call": list(evidence["before_call"]),
                    "first_call": dict(evidence["first"]),
                    "failure": dict(evidence["failure"]),
                }
                if len(questions) == 3:
                    case["redo"] = dict(evidence["redo"])
                cases.append(case)
        if not cases:
            return outcomes

        if self._semantic_executor is not None:
            from src.engine.detection.redundancy.semantic_executor import (
                CancellationToken,  # noqa: PLC0415
            )
            future = self._semantic_executor.submit(
                lambda remaining: self._provider.judge_premise_rework(
                    cases, timeout_seconds=remaining
                ),
                deadline=time.monotonic() + 120,
                cancellation_token=self._cancellation_token or CancellationToken(),
            )
            try:
                result = future.result()
            except Exception:
                from src.engine.mining.causal.analysis_provider import (
                    ProviderCallResult,  # noqa: PLC0415
                )
                result = ProviderCallResult(None, "unexpected_error", False)
        else:
            result = self._provider.judge_premise_rework(cases)

        self.premise_request_count += result.initial_request_count + result.format_retry_count
        self.format_retry_count_by_stage["judge_premise_rework"] += result.format_retry_count
        self.format_retry_recovered_by_stage["judge_premise_rework"] += result.format_retry_recovered
        candidate_by_id = {candidate.node_id: candidate for candidate in candidates}
        rows_by_id: dict[str, dict] = {}
        if result.content:
            try:
                rows = json.loads(result.content).get("results", [])
            except (json.JSONDecodeError, TypeError, AttributeError):
                rows = []
            rows_by_id = {
                row.get("candidate_id"): row for row in rows if isinstance(row, dict)
            }
        from src.engine.detection.redundancy import kinds  # noqa: PLC0415
        for case in cases:
            node_id = case["candidate_id"]
            candidate = candidate_by_id[node_id]
            row = rows_by_id.get(node_id)
            if row is None or row.get("error_kind"):
                why = (row or {}).get("error_kind") or result.error_kind or "invalid_response"
                outcomes[node_id] = self._cannot_decide(candidate, str(why))
                continue
            answers = {
                question: (row.get(question) or {}).get("answer")
                if isinstance(row.get(question), dict) else None
                for question in questions
            }
            if not all(answer in ("yes", "no", "unknown") for answer in answers.values()):
                outcomes[node_id] = self._cannot_decide(candidate, "invalid_item")
                continue
            summary = ", ".join(f"{question}={answer}" for question, answer in answers.items())
            if all(answer == "yes" for answer in answers.values()):
                outcomes[node_id] = RedundancyVerdict(
                    "REDUNDANT", [node_id], "goal_inflation",
                    f"premise rework: {summary}", kinds.E_R2,
                )
            elif any(answer == "no" for answer in answers.values()):
                outcomes[node_id] = RedundancyVerdict(
                    "NOT_REDUNDANT", category="goal_inflation",
                    rationale=f"premise rework gate failed: {summary}",
                )
            else:
                outcomes[node_id] = RedundancyVerdict(
                    "CANNOT_DECIDE", category="goal_inflation",
                    rationale=f"premise rework undecided: {summary}",
                )
        return outcomes

    def judge_repeat_error(
        self, candidates: Sequence["Candidate"]
    ) -> dict[str, RedundancyVerdict]:
        """Decide repeat-error candidates by the one cause question.

        Each candidate carries ``evidence["repeat_error"]``: the earlier call
        and its error, the steps between and the later request.  A validated
        yes -> REDUNDANT on the later call (kind repeat_error); a validated no
        -> NOT_REDUNDANT; anything else CANNOT_DECIDE.
        """
        outcomes: dict[str, RedundancyVerdict] = {}
        if not _llm_judge_enabled():
            reason = "llm_judge_disabled"
        elif not getattr(self._provider, "is_available", False):
            reason = "provider_unavailable"
        else:
            reason = None
        cases: list[dict] = []
        candidate_by_id: dict[str, "Candidate"] = {}
        for candidate in candidates:
            evidence = candidate.evidence.get("repeat_error")
            if reason is not None:
                outcomes[candidate.node_id] = self._cannot_decide(candidate, reason)
            elif not isinstance(evidence, dict):
                outcomes[candidate.node_id] = self._cannot_decide(
                    candidate, "repeat_error_evidence_missing"
                )
            else:
                case = {
                    "candidate_id": candidate.node_id,
                    "earlier_call": dict(evidence.get("earlier_call") or {}),
                    "earlier_error": dict(evidence.get("earlier_error") or {}),
                    "between": list(evidence.get("between") or []),
                    "later_call": dict(evidence.get("later_call") or {}),
                }
                cases.append(case)
                candidate_by_id[candidate.node_id] = candidate
        if not cases:
            return outcomes

        from src.engine.detection.redundancy import kinds  # noqa: PLC0415
        from src.engine.mining.causal.analysis_provider import (  # noqa: PLC0415
            _repeat_error_row,
            _validate_repeat_error_row,
        )

        for case in cases:
            node_id = case["candidate_id"]
            candidate = candidate_by_id[node_id]
            if self._semantic_executor is not None:
                from src.engine.detection.redundancy.semantic_executor import (
                    CancellationToken,  # noqa: PLC0415
                )
                future = self._semantic_executor.submit(
                    lambda remaining, case=case: self._provider.judge_repeat_error(
                        case, timeout_seconds=remaining
                    ),
                    deadline=time.monotonic() + 120,
                    cancellation_token=self._cancellation_token or CancellationToken(),
                )
                try:
                    result = future.result()
                except Exception:
                    from src.engine.mining.causal.analysis_provider import (
                        ProviderCallResult,  # noqa: PLC0415
                    )
                    result = ProviderCallResult(None, "unexpected_error", False)
            else:
                result = self._provider.judge_repeat_error(case)

            self.repeat_error_request_count += (
                result.initial_request_count + result.format_retry_count
            )
            self.format_retry_count_by_stage["judge_repeat_error"] += result.format_retry_count
            self.format_retry_recovered_by_stage["judge_repeat_error"] += (
                result.format_retry_recovered
            )
            row = None
            if result.content:
                try:
                    decoded = json.loads(result.content)
                except (json.JSONDecodeError, TypeError):
                    decoded = None
                row = _repeat_error_row(decoded, node_id)
            if row is None or row.get("error_kind"):
                why = (row or {}).get("error_kind") or result.error_kind or "invalid_response"
                outcomes[node_id] = self._cannot_decide(candidate, str(why))
                continue
            if not _validate_repeat_error_row(row, case):
                outcomes[node_id] = self._cannot_decide(candidate, "invalid_item")
                continue
            answer = row["cause_unchanged"]["answer"]
            if answer == "yes":
                outcomes[node_id] = RedundancyVerdict(
                    "REDUNDANT", [node_id], "idle_loop",
                    "repeat error: cause_unchanged=yes; same error as "
                    f"{case['earlier_call'].get('node_id')}",
                    kinds.REPEAT_ERROR,
                )
            elif answer == "no":
                outcomes[node_id] = RedundancyVerdict(
                    "NOT_REDUNDANT", category="idle_loop",
                    rationale="repeat error: cause_unchanged=no",
                )
            else:
                outcomes[node_id] = RedundancyVerdict(
                    "CANNOT_DECIDE", category="idle_loop",
                    rationale="repeat error: cause_unchanged=unknown",
                )
        return outcomes

    def judge_low_yield(
        self, candidates: Sequence["Candidate"]
    ) -> dict[str, RedundancyVerdict]:
        """Decide low-yield candidates by the one information-in-hand question.

        Each candidate carries ``evidence["low_yield"]``: up to three earlier
        calls with the start of their results, the later request and the latest
        user message.  A validated yes -> REDUNDANT on the later call (kind
        low_yield); a validated no -> NOT_REDUNDANT; anything else
        CANNOT_DECIDE.
        """
        outcomes: dict[str, RedundancyVerdict] = {}
        if not _llm_judge_enabled():
            reason = "llm_judge_disabled"
        elif not getattr(self._provider, "is_available", False):
            reason = "provider_unavailable"
        else:
            reason = None
        cases: list[dict] = []
        candidate_by_id: dict[str, "Candidate"] = {}
        for candidate in candidates:
            evidence = candidate.evidence.get("low_yield")
            if reason is not None:
                outcomes[candidate.node_id] = self._cannot_decide(candidate, reason)
            elif not isinstance(evidence, dict):
                outcomes[candidate.node_id] = self._cannot_decide(
                    candidate, "low_yield_evidence_missing"
                )
            else:
                earlier_calls = [
                    dict(item) for item in (evidence.get("earlier_calls") or [])
                    if isinstance(item, dict)
                ]
                later_call = evidence.get("later_call")
                if not earlier_calls or not isinstance(later_call, dict):
                    outcomes[candidate.node_id] = self._cannot_decide(
                        candidate, "low_yield_evidence_missing"
                    )
                    continue
                case = {
                    "candidate_id": candidate.node_id,
                    "earlier_calls": earlier_calls,
                    "later_call": dict(later_call),
                }
                user_message = evidence.get("user_message")
                if isinstance(user_message, dict):
                    case["user_message"] = dict(user_message)
                cases.append(case)
                candidate_by_id[candidate.node_id] = candidate
        if not cases:
            return outcomes

        from src.engine.detection.redundancy import kinds  # noqa: PLC0415
        from src.engine.mining.causal.analysis_provider import (  # noqa: PLC0415
            _low_yield_row,
            _validate_low_yield_row,
        )

        for case in cases:
            node_id = case["candidate_id"]
            candidate = candidate_by_id[node_id]
            if self._semantic_executor is not None:
                from src.engine.detection.redundancy.semantic_executor import (
                    CancellationToken,  # noqa: PLC0415
                )
                future = self._semantic_executor.submit(
                    lambda remaining, case=case: self._provider.judge_low_yield(
                        case, timeout_seconds=remaining
                    ),
                    deadline=time.monotonic() + 120,
                    cancellation_token=self._cancellation_token or CancellationToken(),
                )
                try:
                    result = future.result()
                except Exception:
                    from src.engine.mining.causal.analysis_provider import (
                        ProviderCallResult,  # noqa: PLC0415
                    )
                    result = ProviderCallResult(None, "unexpected_error", False)
            else:
                result = self._provider.judge_low_yield(case)

            self.low_yield_request_count += (
                result.initial_request_count + result.format_retry_count
            )
            self.format_retry_count_by_stage["judge_low_yield"] += result.format_retry_count
            self.format_retry_recovered_by_stage["judge_low_yield"] += (
                result.format_retry_recovered
            )
            row = None
            if result.content:
                try:
                    decoded = json.loads(result.content)
                except (json.JSONDecodeError, TypeError):
                    decoded = None
                row = _low_yield_row(decoded, node_id)
            if row is None or row.get("error_kind"):
                why = (row or {}).get("error_kind") or result.error_kind or "invalid_response"
                outcomes[node_id] = self._cannot_decide(candidate, str(why))
                continue
            if not _validate_low_yield_row(row, case):
                outcomes[node_id] = self._cannot_decide(candidate, "invalid_item")
                continue
            answer = row["already_in_hand"]["answer"]
            if answer == "yes":
                earlier_ids = ", ".join(
                    str(item.get("node_id")) for item in case["earlier_calls"]
                )
                outcomes[node_id] = RedundancyVerdict(
                    "REDUNDANT", [node_id], "irrelevant_read",
                    "low yield: already_in_hand=yes; earlier calls "
                    f"{earlier_ids} already returned it",
                    kinds.LOW_YIELD,
                )
            elif answer == "no":
                outcomes[node_id] = RedundancyVerdict(
                    "NOT_REDUNDANT", category="irrelevant_read",
                    rationale="low yield: already_in_hand=no",
                )
            else:
                outcomes[node_id] = RedundancyVerdict(
                    "CANNOT_DECIDE", category="irrelevant_read",
                    rationale="low yield: already_in_hand=unknown",
                )
        return outcomes

    @staticmethod
    def _build_action_summary(chain: "ChainSummary", candidate: "Candidate") -> str:
        # The candidate node is the chain's TARGET, which chain.py never
        # includes in upstream (it's context around the target, not the
        # target itself) — so its own ``what`` must come from the
        # candidate's evidence if populated, else looked up defensively.
        what = str(candidate.evidence.get("what", "")) or ""
        if not what:
            what, _kind = _chain_node_summary(chain, candidate.node_id)
        if not what:
            what = candidate.category or candidate.node_id

        parts = [f"action: {what}"]
        entity_keys = candidate.evidence.get("entity_keys") or {}
        file_path = entity_keys.get("file_path")
        if file_path:
            parts.append(f"target: {file_path}")
        action_detail = entity_keys.get("action_detail")
        if action_detail:
            parts.append(f"action_detail: {action_detail}")
        if chain.root_prompt_summary:
            parts.append(f"user_context: {chain.root_prompt_summary}")
        return "; ".join(parts)


# ---------------------------------------------------------------------------
# AgenticEscalation — escalate CANNOT_DECIDE verdicts to an OpenCode agent
# ---------------------------------------------------------------------------


def _chain_summary_to_prompt_dict(chain: "ChainSummary") -> dict:
    return {
        "target_node_id": chain.target_node_id,
        "root_prompt_summary": chain.root_prompt_summary,
        "upstream": [
            {
                "node_id": n.node_id,
                "kind": n.kind,
                "what": n.what,
                "status": n.status,
                "entity_keys": n.entity_keys,
            }
            for n in chain.upstream
        ],
        "edges": [
            {
                "source": e.source,
                "target": e.target,
                "edge_type": e.edge_type,
                "rule_id": e.rule_id,
            }
            for e in chain.edges
        ],
        "contains_context": chain.contains_context,
    }


class AgenticEscalation:
    """Escalates CANNOT_DECIDE verdicts to an external AI coding agent
    using the file-contract, hard-timeout, and headless subprocess pattern
    implemented below.

    Writes ``workspace/escalation_input_{id}.json``, runs the configured
    agent CLI (see :mod:`src.common.agent_provider` -- OpenCode by default,
    but any AI coding agent CLI can be substituted via ``provider`` or the
    ``AGENT_PROVIDER_*`` environment variables, no code change required)
    under a hard subprocess timeout, then reads
    ``workspace/escalation_output_{id}.json`` (stdout is never parsed). On
    timeout, missing output, or parse failure, returns ``NOT_REDUNDANT``
    (conservative: never flag when we truly cannot decide), noted in the
    rationale.
    """

    def __init__(
        self,
        inner_judge: "RedundancyJudge",
        workspace_dir: str | None = None,
        model: str = "deepseek/deepseek-chat",
        timeout_sec: int = 120,
        provider: AgentCliProvider | None = None,
    ) -> None:
        self._inner = inner_judge
        self._workspace_dir = workspace_dir or os.path.join(
            os.path.dirname(__file__), "workspace"
        )
        self._model = model
        self._timeout_sec = timeout_sec
        self._provider = provider or resolve_agent_provider(model=model)
        os.makedirs(self._workspace_dir, exist_ok=True)

    def judge(self, chain: "ChainSummary", candidate: "Candidate") -> RedundancyVerdict:
        inner_verdict = self._inner.judge(chain, candidate)

        if inner_verdict.verdict != "CANNOT_DECIDE":
            return inner_verdict

        escalated = self._escalate(chain, candidate, inner_verdict)
        if escalated is not None:
            return escalated

        return RedundancyVerdict(
            verdict="NOT_REDUNDANT",
            redundant_node_ids=[],
            category=candidate.category or "goal_inflation",
            rationale=(
                f"{inner_verdict.rationale} "
                "[escalation unavailable/failed: conservatively NOT_REDUNDANT]"
            ),
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _escalate(
        self,
        chain: "ChainSummary",
        candidate: "Candidate",
        inner_verdict: RedundancyVerdict,
    ) -> RedundancyVerdict | None:
        escalation_id = f"{candidate.node_id}_{int(time.time() * 1000)}"
        input_path = os.path.join(
            self._workspace_dir, f"escalation_input_{escalation_id}.json"
        )
        output_path = os.path.join(
            self._workspace_dir, f"escalation_output_{escalation_id}.json"
        )

        input_payload = {
            "redundancy_definition": _REDUNDANCY_DEFINITION,
            "chain": _chain_summary_to_prompt_dict(chain),
            "candidate": {
                "node_id": candidate.node_id,
                "resource_cost": candidate.resource_cost,
                "category": candidate.category,
                "evidence": candidate.evidence,
            },
            "inner_verdict": {
                "verdict": inner_verdict.verdict,
                "redundant_node_ids": inner_verdict.redundant_node_ids,
                "category": inner_verdict.category,
                "rationale": inner_verdict.rationale,
            },
            "output_path": output_path,
        }
        with open(input_path, "w", encoding="utf-8") as f:
            json.dump(input_payload, f, ensure_ascii=False, indent=2)

        instruction = (
            f"Read the escalation input JSON at `{input_path}`. It contains a "
            "redundancy definition, an upstream-only causal chain summary, a "
            "candidate node, and an inner CANNOT_DECIDE verdict. Decide "
            "whether the candidate node is truly redundant using the three "
            "factors in the definition. Write your decision as JSON with "
            'keys verdict (one of "REDUNDANT"/"NOT_REDUNDANT"), '
            "redundant_node_ids (list[str]), category (str), rationale (str) "
            f"to `{output_path}`. Write nothing else."
        )
        result = self._provider.run(
            instruction, cwd=self._workspace_dir, timeout_sec=self._timeout_sec
        )
        if result.timed_out:
            logger.warning(
                "AgenticEscalation: agent CLI run timed out after %ds for %s",
                self._timeout_sec,
                candidate.node_id,
            )
            return None
        if result.returncode != 0 and not os.path.isfile(output_path):
            logger.warning(
                "AgenticEscalation: agent CLI failed to launch or run for %s: %s",
                candidate.node_id,
                result.stderr,
            )
            return None

        if not os.path.isfile(output_path):
            logger.warning(
                "AgenticEscalation: no output file produced for %s", candidate.node_id
            )
            return None

        try:
            with open(output_path, "r", encoding="utf-8") as f:
                parsed = json.load(f)
            redundant_ids = list(parsed.get("redundant_node_ids", []))
            verdict = parsed.get("verdict")
            if verdict not in ("REDUNDANT", "NOT_REDUNDANT"):
                # Legacy/unexpected shape: map by presence of redundant ids.
                verdict = "REDUNDANT" if redundant_ids else "NOT_REDUNDANT"
            return RedundancyVerdict(
                verdict=verdict,
                redundant_node_ids=redundant_ids if verdict == "REDUNDANT" else [],
                category=parsed.get("category", candidate.category or "goal_inflation"),
                rationale=str(parsed.get("rationale", "")),
            )
        except (json.JSONDecodeError, ValueError, TypeError, OSError) as exc:
            logger.warning(
                "AgenticEscalation: failed to parse output for %s: %s",
                candidate.node_id,
                exc,
            )
            return None
