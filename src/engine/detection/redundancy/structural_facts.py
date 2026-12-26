"""Past-only structural redundancy facts.

Every fact here is a graph EQUIVALENCE / NO-PROGRESS / NO-CONSUMPTION
structural fact — never a tuned threshold or ratio — and every fact is
provable from PAST-ONLY information relative to its trigger node (no
downstream/future reachability, no terminal reasoning). This is what makes
these facts usable for real-time monitoring, where a suspicious node has no
downstream yet.

Six detectors, each keyed so the TRIGGER is a present/past node and all
evidence is in the past:
- ``repetition_read``: a read of file P where an earlier read of P exists
  with no write of P in between -> flag the LATER read.
- ``verification_gap``: a later whole-file Write, or a native Edit whose
  old_string exactly matches the prior Edit's nonempty new_string and whose
  new_string does not retain that text, provably supersedes the earlier
  write -> flag the EARLIER write. Both writes must succeed, with no read,
  run/check of the file, unknown-effect call or possible same-file write
  between them; proven zero_info_undo pairs are excluded.
- ``blind_retry``: the same request (protocol request signature or product
  action identity) repeated unchanged in one user turn after a known
  failure, with no possible state-changing call in between -> flag the
  retry. Sibling-cancelled calls and environment failures do not count;
  product retries that already succeeded are excluded. Consuming the error
  does not prove a repair.
- ``zero_info_undo``: an exact inverse Edit is proven at the later request,
  once the prior success is known, regardless of the later result -> flag
  the later execution. Only the calls' own lifecycles and complete writes
  to other known files may intervene. Write round trips still wait for the
  third write to succeed.
- ``zero_info_repeat``: the third and later consecutive successful read-only
  or allowlisted check command results with the same action identity and
  result hash, with no prompt, compaction or observable file mutation in
  between -> flag each such later result.
- ``idle_loop``: CDCS (cycle-detect -> chain-signature -> subsequence-
  contraction). Only FULLY ISOMORPHIC 2nd+ occurrences are included here;
  contraction-only (subsequence) recurrences abstain to the intent tier
  (a contracted repeat might still represent real progress — that is a
  semantic judgment, not a graph fact).

``repeat_error`` is not one of these detectors: ``scan_repeat_error`` only
proposes candidates, and a semantic judge decides whether the repeated error
has the same, agent-controlled cause.  ``low_yield`` works the same way: a
successful read/search whose request differs from earlier successful reads is
only a candidate for the one information-already-in-hand question (the first
version compares only calls of the same tool; the second any read-only call).

Forward-looking rules from the old ``candidates.py`` (deadend,
off_delivery_path, artifact_drift and their terminal/reachability helpers)
are DELETED — they depended on downstream/terminal reasoning, which the
real-time architecture cannot use.
"""

from __future__ import annotations

import json
import os
import posixpath
import re
import shlex
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit, urlunsplit

from src.engine import settings
from src.engine.balance.shell_forms import classify_command, without_stderr_redirects
from src.engine.detection.redundancy import kinds
from src.engine.detection.redundancy.judge import RedundancyVerdict
from src.engine.detection.redundancy.result_comparison import changed_result
from src.engine.detection.redundancy.shown_content import (
    EditCheck,
    ToolCall,
    ToolResult,
    analyse_shown_content,
)
from src.engine.modeling.graph.queries import (
    GraphIndex,
    tool_use_id as _tool_use_id,
)
from src.engine.modeling.graph.known_premise import KNOWN_PREMISE_KEYS
from src.engine.modeling.tool_result import (
    TOOL_CALL_CANCELLED, TOOL_CALL_USER_INTERRUPTED, TOOL_CALL_USER_REJECTED,
    TOOL_WRITE_READ_REQUIRED, TOOL_WRITE_VALIDATION_REJECTED, tool_result_refusal,
    tool_result_user_text,
)
from src.engine.semantics.reply_conditions import (
    display as reply_display,
    live_status_reply,
    normalize as reply_normalize,
)
from src.engine.semantics.results import (
    STRUCTURAL_FACTS_A3_USER_REJECTED as _A3_USER_REJECTED,
    _A3_CLIENT_PLACEHOLDER,
    _ENVIRONMENT_FAILURE,
    _ENVIRONMENT_UNAVAILABLE,
    _EXIT_STATUS,
    _READ_PRECONDITION_FAILURE,
    _SAME_PREMISE_PARAMETER_ERROR,
    _SAME_PREMISE_WEB_STATUS,
    _STALE_READ_FAILURE,
    session_restriction_refusal,
    tool_input_rejected,
)
from src.engine.semantics.tools import (
    STRUCTURAL_FACTS_WRITE_TOOLS as _WRITE_TOOLS,
    _BOOKKEEPING_TOOL_NAMES,
    _DELETE_COMMANDS,
    _FILE_WRITE_TOOL_NAMES,
    _LISTING_COMMAND,
    _LISTING_COMMANDS,
    _READ_FILE_TOOLS,
    _REMOTE_TOOLS,
    _REPEAT_ERROR_UNNAMED_TOOLS,
    _SEARCH_TOOLS,
    _SHELL_TOOLS,
    _SUBAGENT_TOOL_NAMES,
    _WRITE_OPERATIONS,
    _ZERO_INFO_REPEAT_FILE_TOOLS,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    import networkx as nx

    from src.engine.modeling.graph.edges import CausalGraph
    from src.engine.modeling.graph.nodes import BehaviorNode

# Entity key names considered "volatile" (per-invocation identifiers) and
# therefore excluded when comparing two nodes' entity_keys for equivalence.
_VOLATILE_KEYS = {
    "request_id",
    "tool_use_id",
    "prompt_id",
    "trace_id",
    "span_id",
    "id",
    "agent_message_unit",
}

# Entity key names that carry free-text narration (agent-authored
# descriptions), not structural identity. Two occurrences of the SAME action
# (identical ``action_identity``) routinely differ only in ``action_detail``
# ("...first time" vs "...second time"), which would otherwise make the CDCS
# signature treat them as non-isomorphic and abstain. The authoritative
# ``action_identity`` hash (tool_name + full action_command) is kept; only the
# narrative description is excluded. ``action_command`` is NOT excluded — it is
# the canonical command and is identical across true repeats.
# ``touched_file_paths`` is excluded for the same reason: it is evidence about
# what a command may have rewritten, not part of the action's identity, and
# letting it into the signature would change idle_loop's isomorphism verdicts —
# which this change must leave bit-identical.
# ``write_content_hash`` is round-trip evidence for zero_info_undo only: two
# Writes of different content are still the same action shape for CDCS.
_NON_IDENTITY_KEYS = frozenset(
    {
        "action_detail",
        "visible_text",
        "text_visibility_protocol",
        "touched_file_paths",
        "write_content_hash",
        "result_excerpt",
        "result_excerpt_truncated",
    }
)

# The success-state repeat detector is deliberately limited to operations
# whose relevant state is observable in the local file graph.  The MCP set is
# an explicit, empty extension point: no external-world tool is judged until
# a future review proves it read-only.
_ZERO_INFO_REPEAT_READ_ONLY_MCP_ALLOWLIST: frozenset[str] = frozenset()
_ZERO_INFO_REPEAT_MIN_OCCURRENCES = 3


# ---------------------------------------------------------------------------
# Helpers (reused across detectors)
# ---------------------------------------------------------------------------


def _stable_entity_keys(node: "BehaviorNode") -> tuple:
    """Entity keys minus volatile per-invocation ids and free-text narration,
    as a hashable tuple."""
    keys = node.entity_keys or {}
    return tuple(
        sorted(
            (k, v)
            for k, v in keys.items()
            if k not in _VOLATILE_KEYS and k not in _NON_IDENTITY_KEYS and k not in KNOWN_PREMISE_KEYS
        )
    )


def _file_path(node: "BehaviorNode") -> str | None:
    keys = node.entity_keys or {}
    value = keys.get("file_path")
    return str(value) if value else None


def _normalize_file_path_value(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip().replace("/", "\\").lower()


def _required_graph_node(
    graph: "CausalGraph", node_id: str, *, context: str,
    idx: "GraphIndex | None" = None,
) -> "BehaviorNode":
    if idx is None:
        idx = GraphIndex(graph)
    node = idx.node(node_id)
    if node is None:
        raise RuntimeError(
            f"CausalGraph invariant violated: {context} references missing node "
            f"{node_id!r}"
        )
    return node


def _normalized_file_path(node: "BehaviorNode") -> str | None:
    """Return the deterministic path identity used by file-based facts."""
    return _normalize_file_path_value(_file_path(node))


def _node_trace_id(node: "BehaviorNode") -> str | None:
    """Read a node's only known trace id, if telemetry proves one."""
    trace_id = (node.entity_keys or {}).get("trace_id")
    if trace_id:
        return str(trace_id)

    trace_ids = {str(value) for value in node.trace_ids if value}
    return next(iter(trace_ids)) if len(trace_ids) == 1 else None


def _prompt_nodes_by_trace(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, set[str]]:
    """Index prompts by trace for the unambiguous-trace scope fallback."""
    if idx is None:
        idx = GraphIndex(graph)
    prompts_by_trace: dict[str, set[str]] = {}
    for node in idx.all_nodes():
        if node.kind != "prompt":
            continue
        trace_id = _node_trace_id(node)
        if trace_id:
            prompts_by_trace.setdefault(trace_id, set()).add(node.node_id)
    return prompts_by_trace


def _session_wide_file_scope_enabled() -> bool:
    """文件事实的比对范围是否放宽到整个会话。

    默认按「同一次用户交互内」比对（见 ``_file_fact_scope``）——对绝大多数载体，
    换一次用户提问就换一个语境，路径相等不再说明什么。但码客龙这类每一轮都把同一
    批交付物重读一遍的载体，需要放宽到整个会话，跨轮的重复读才看得见。

    默认关。只有显式设成 1/true/yes/on 才打开。
    """
    raw = os.getenv("REDUNDANCY_FILE_SCOPE_SESSION_WIDE")
    return raw is not None and raw.strip().lower() in {"1", "true", "yes", "on"}


def _file_fact_scope(
    graph: "CausalGraph",
    node: "BehaviorNode",
    prompts_by_trace: dict[str, set[str]],
    *, idx: "GraphIndex | None" = None,
) -> tuple[str, str] | None:
    """Return a deterministic interaction scope for a file operation.

    File-path equality is only meaningful inside one user interaction. Use
    explicit ``prompt_id`` first, then a single direct prompt containment
    edge. A trace is a weaker fallback and is safe only when that trace has
    exactly one prompt. Ambiguous or missing context intentionally abstains.

    开关打开时（``REDUNDANCY_FILE_SCOPE_SESSION_WIDE``），整个会话算一个范围：
    跨轮的重复读也看得见，但仍按 ``node.session_id`` 分桶，不许跨会话串扰。
    """
    if idx is None:
        idx = GraphIndex(graph)
    if _session_wide_file_scope_enabled():
        return ("session", node.session_id)
    prompt_id = (node.entity_keys or {}).get("prompt_id")
    if prompt_id:
        return ("prompt_id", str(prompt_id))

    containing_prompts: set[str] = set()
    for edge in idx.in_edges(node.node_id):
        if edge.edge_type not in {"contains", "trigger"}:
            continue
        source = _required_graph_node(
            graph,
            edge.source_node_id,
            context=f"edge {edge.edge_id!r}",
            idx=idx,
        )
        if source.kind == "prompt":
            containing_prompts.add(source.node_id)
    if len(containing_prompts) == 1:
        return ("prompt_node", next(iter(containing_prompts)))
    if containing_prompts:
        return None

    trace_id = _node_trace_id(node)
    if trace_id and len(prompts_by_trace.get(trace_id, set())) == 1:
        return ("trace", trace_id)
    return None


def _scoped_file_nodes(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> tuple[
    dict[tuple[tuple[str, str], str], list["BehaviorNode"]],
    dict[tuple[tuple[str, str], str], list["BehaviorNode"]],
]:
    """Group reads and writes by normalized path and provable interaction scope.

    The tables depend only on the graph and the file-scope switch, so the
    detectors sharing one index share one build; the switch value is part of
    the memo key (``_file_fact_scope`` still reads it per node).
    """
    if idx is None:
        idx = GraphIndex(graph)
    return idx.memo(
        ("scoped-file-nodes", _session_wide_file_scope_enabled()),
        lambda: _build_scoped_file_nodes(graph, idx),
    )


def _build_scoped_file_nodes(
    graph: "CausalGraph", idx: "GraphIndex",
) -> tuple[
    dict[tuple[tuple[str, str], str], list["BehaviorNode"]],
    dict[tuple[tuple[str, str], str], list["BehaviorNode"]],
]:
    """Scan the whole graph once for :func:`_scoped_file_nodes`."""
    reads: dict[tuple[tuple[str, str], str], list["BehaviorNode"]] = {}
    writes: dict[tuple[tuple[str, str], str], list["BehaviorNode"]] = {}
    prompts_by_trace = _prompt_nodes_by_trace(graph, idx=idx)

    for node in idx.all_nodes():
        if node.kind == "prompt":
            continue
        path = _normalized_file_path(node)
        scope = _file_fact_scope(graph, node, prompts_by_trace, idx=idx)
        if not path or scope is None:
            continue

        key = (scope, path)
        if _is_read_node(node):
            reads.setdefault(key, []).append(node)
        elif _is_write_node(node):
            writes.setdefault(key, []).append(node)

    return _collapse_occurrences(reads), _collapse_occurrences(writes)


def _collapse_occurrences(
    grouped: dict[tuple[tuple[str, str], str], list["BehaviorNode"]],
) -> dict[tuple[tuple[str, str], str], list["BehaviorNode"]]:
    """一次工具调用只算一次读（或一次写）。

    同一次调用在图里是 decision / execution / result 好几个节点，共享同一个
    ``tool_use_id``。不合并的话，一次读的 execution 节点会和它自己的 decision
    节点配成一次「重复读」——读了一次的文件也会被判成重复。

    每次调用只留一个节点，**优先留 ``tool_execution``**：判定要落在真正发生的那次
    执行上，而不是决定要执行它的那条记录，这样和按交互分范围时判出的节点是同一个，
    两种范围下的结果可以直接比。没有 execution 节点时退而留最早的那个。
    没有 ``tool_use_id`` 的节点无从判断是不是同一次调用，原样保留。
    """
    collapsed: dict[tuple[tuple[str, str], str], list["BehaviorNode"]] = {}
    for key, nodes in grouped.items():
        chosen: dict[str, "BehaviorNode"] = {}
        kept: list["BehaviorNode"] = []
        for node in sorted(nodes, key=lambda n: n.when_start):
            occurrence = str((node.entity_keys or {}).get("tool_use_id") or "")
            if not occurrence:
                kept.append(node)
                continue
            previous = chosen.get(occurrence)
            if previous is None or (
                previous.kind != "tool_execution" and node.kind == "tool_execution"
            ):
                chosen[occurrence] = node
        # 顺序无关紧要——检测器自己按 when_start 重排。
        collapsed[key] = kept + list(chosen.values())
    return collapsed


def _scoped_touch_writes(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[tuple[tuple[str, str], str], list["BehaviorNode"]]:
    """Group the artifacts a shell/code command named, keyed like file writes.

    A command that names an artifact is not a filesystem write of it — it is
    proof that the artifact MAY have been rewritten. That is enough to make a
    later read non-redundant, so these nodes are allowed to CANCEL a
    ``repetition_read`` fact and nothing else. They are deliberately absent
    from ``_scoped_file_nodes`` so no detector can raise a finding from them.
    """
    if idx is None:
        idx = GraphIndex(graph)
    touches: dict[tuple[tuple[str, str], str], list["BehaviorNode"]] = {}
    prompts_by_trace = _prompt_nodes_by_trace(graph, idx=idx)

    for node in idx.all_nodes():
        if node.kind == "prompt":
            continue
        raw = (node.entity_keys or {}).get("touched_file_paths")
        if not raw:
            continue
        try:
            touched = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if not isinstance(touched, list):
            continue
        scope = _file_fact_scope(graph, node, prompts_by_trace, idx=idx)
        if scope is None:
            continue
        for value in touched:
            if not isinstance(value, str) or not value.strip():
                continue
            path = value.strip().replace("/", "\\").lower()
            touches.setdefault((scope, path), []).append(node)

    return _collapse_occurrences(touches)


def _is_write_node(node: "BehaviorNode") -> bool:
    what = (node.what or "").lower()
    return any(kw in what for kw in ("write", "edit", "create", "modify", "delete"))


def _is_read_node(node: "BehaviorNode") -> bool:
    what = (node.what or "").lower()
    return "read" in what or "grep" in what or "glob" in what or "list" in what


def _is_edit_node(node: "BehaviorNode") -> bool:
    """Return whether a node is an OTel Claude Code ``Edit`` action."""
    keys = node.entity_keys or {}
    if keys.get("tool_name") == "Edit":
        return True
    return (node.what or "").split(":", 1)[0].strip() == "Edit"


def _tool_name(node: "BehaviorNode") -> str | None:
    value = (node.entity_keys or {}).get("tool_name")
    return value if isinstance(value, str) and value else None


def _edit_change_from_detail(
    node: "BehaviorNode",
) -> tuple[tuple[str, str] | None, bool]:
    """Extract an Edit's old/new strings and whether its detail is truncated.

    The builder deliberately bounds action details.  A truncated detail is
    not safe to compare textually; result hashes cannot prove restoration.
    Missing or malformed detail is
    an abstention, not a best-effort guess.
    """
    raw = (node.entity_keys or {}).get("action_detail")
    if not isinstance(raw, str) or not raw:
        return None, False

    if raw.rstrip().endswith("..."):
        return None, True

    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return None, False
    if not isinstance(payload, dict):
        return None, False

    old_string = payload.get("old_string")
    new_string = payload.get("new_string")
    if not isinstance(old_string, str) or not isinstance(new_string, str):
        old_string = payload.get("old_str", payload.get("TargetContent", payload.get("Target")))
        new_string = payload.get("new_str", payload.get("ReplacementContent", payload.get("Replacement")))
    if not isinstance(old_string, str) or not isinstance(new_string, str):
        return None, False
    if old_string.endswith("...") or new_string.endswith("..."):
        return None, True
    return (old_string, new_string), False


# ---------------------------------------------------------------------------
# B.1 record-fact helpers (alg-b1-1114)
#
# Reading old/new text, whole-file content keys and state objects out of a
# record adapts to client field spellings; the judgments below only look at
# the extracted values. Truncated or half-parseable detail always abstains.
# ---------------------------------------------------------------------------

_B1_EDIT_PAIR_KEYS = (
    ("old_string", "new_string"),
    ("old_str", "new_str"),
    ("oldString", "newString"),
    ("oldText", "newText"),
    ("old_text", "new_text"),
    ("Target", "Replacement"),
    ("TargetContent", "ReplacementContent"),
)

_B1_PATH_KEYS = ("file_path", "filePath", "path", "TargetFile", "FilePath", "target_file")

_B1_EDIT_ARRAY_KEYS = ("edits", "ReplacementChunks", "replacements")

_B1_REPLACE_ALL_KEYS = ("replace_all", "replaceAll", "AllowMultiple")

_B1_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")

_B1_PARTIAL = "_partial"


def _b1_tokens(text: str) -> frozenset[str]:
    """Word tokens of >=3 chars; the vocabulary an informative read reveals."""
    return frozenset(_B1_WORD.findall(text or ""))


def _b1_pair_strings(entry: object) -> tuple[str, str] | str | None:
    """``(old, new)`` from one dict-shaped edit entry, ``_B1_PARTIAL`` when
    only one side is present/typed, or ``None`` when no pair key exists."""
    if not isinstance(entry, dict):
        return None
    for old_key, new_key in _B1_EDIT_PAIR_KEYS:
        if old_key in entry or new_key in entry:
            old, new = entry.get(old_key), entry.get(new_key)
            if not isinstance(old, str) or not isinstance(new, str):
                return _B1_PARTIAL
            return (old, new)
    return None


def _b1_entry_path(entry: object) -> str | None:
    if not isinstance(entry, dict):
        return None
    for key in _B1_PATH_KEYS:
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _b1_replace_all(entry: object) -> bool:
    return isinstance(entry, dict) and any(
        entry.get(key) is True or entry.get(key) == "true"
        for key in _B1_REPLACE_ALL_KEYS
    )


_B1_GOMAP_KEY = re.compile(r"\s+(filePath|newString|oldString|replaceAll):")


def _b1_gomap_entries(text: object) -> list[dict] | None:
    """Parse a ``[map[filePath:P newString:N oldString:O] map[...]...]`` blob.

    Go's ``%v`` map rendering has no quoting: each value runs until the next
    `` key:`` boundary or the entry's closing ``]``. An entry missing any of
    the three keys (or a repeated key, i.e. a value that contained one)
    makes the whole blob unreliable, so the caller abstains.
    """
    if not isinstance(text, str) or not text.startswith("[map["):
        return None
    inner = text[1:-1] if text.endswith("]") else text
    entries: list[dict] = []
    pos = 0
    while True:
        start = inner.find("map[", pos)
        if start == -1:
            break
        nxt = inner.find(" map[", start + 4)
        end = nxt if nxt != -1 else len(inner)
        body = inner[start + 4:end]
        if body.endswith("]"):
            body = body[:-1]
        marks = list(_B1_GOMAP_KEY.finditer(" " + body))
        found: dict[str, str] = {}
        for index, mark in enumerate(marks):
            value_end = marks[index + 1].start() if index + 1 < len(marks) else len(body) + 1
            if mark.group(1) in found:
                found = {}
                break
            found[mark.group(1)] = (" " + body)[mark.end():value_end]
        if not {"filePath", "newString", "oldString"} <= set(found):
            return None
        entries.append(
            {
                "filePath": found["filePath"],
                "newString": found["newString"],
                "oldString": found["oldString"],
                "replaceAll": found.get("replaceAll") == "true",
            }
        )
        pos = end
    return entries


def _b1_path_pairs(node: "BehaviorNode") -> tuple[list[tuple[str | None, str, str, bool]] | None, bool]:
    """Every ``(path, old, new, replace_all)`` edit pair a call's detail carries.

    ``(pairs, truncated)``: ``pairs`` is ``None`` when the detail is truncated
    or an edit entry is only half-parseable -- the caller must abstain; an
    empty list means the call simply carries no edit-pair evidence.
    """
    raw = (node.entity_keys or {}).get("action_detail")
    if not isinstance(raw, str) or not raw:
        return None, False
    if raw.rstrip().endswith("..."):
        return None, True
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return None, False
    if not isinstance(payload, dict):
        return None, False

    top_path = _b1_entry_path(payload)
    pairs: list[tuple[str | None, str, str, bool]] = []
    single = _b1_pair_strings(payload)
    if single == _B1_PARTIAL:
        return None, True
    if single is not None:
        pairs.append((top_path, single[0], single[1], _b1_replace_all(payload)))
    for key in _B1_EDIT_ARRAY_KEYS:
        block = payload.get(key)
        if isinstance(block, str):
            block = _b1_gomap_entries(block)
            if block is None:
                return None, True
        if not isinstance(block, list):
            continue
        for entry in block:
            if not isinstance(entry, dict):
                return None, True
            pair = _b1_pair_strings(entry)
            if pair in (None, _B1_PARTIAL):
                return None, True
            pairs.append(
                (_b1_entry_path(entry) or top_path, pair[0], pair[1], _b1_replace_all(entry))
            )
    for _path, old, new, _replace_all in pairs:
        if old.endswith("...") or new.endswith("..."):
            return None, True
    return pairs, False


def _b1_call_settled(node: "BehaviorNode") -> bool:
    """The call ran without a recorded rejection/failure cause."""
    keys = node.entity_keys or {}
    if keys.get("executed") != "true":
        return False
    try:
        cause = json.loads(keys.get("failure_cause") or "{}")
    except (TypeError, ValueError):
        cause = {}
    return not isinstance(cause, dict) or cause.get("form") in (None, "")


def _b1_call_succeeded(
    node: "BehaviorNode",
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
    *,
    before: float | None = None,
) -> bool:
    """Settled, not errored, with a non-failed result visible before *before*.

    ``call_status='unknown'`` clients (specstory) count when a concrete result
    node exists; an ``error`` status proves nothing about the file's state.
    """
    if not _b1_call_settled(node):
        return False
    if (node.entity_keys or {}).get("call_status") == "error":
        return False
    return any(
        member.kind == "tool_result"
        and member.status != "failed"
        and (before is None or member.when_start < before)
        for member in lifecycles.get((str(node.session_id or ""), _tool_use_id(node)), ())
    )


def _b1_lifecycle_text(members: list["BehaviorNode"]) -> str:
    parts: list[str] = []
    for member in members:
        if member.kind != "tool_result":
            continue
        parts.append((member.what or "").removeprefix("tool result: "))
        excerpt = (member.entity_keys or {}).get("result_excerpt")
        if isinstance(excerpt, str):
            parts.append(excerpt)
    return "\n".join(parts)


def _b1_plain_observation(members: list["BehaviorNode"], informative: frozenset[str]) -> bool:
    """A lifecycle that only observed (``evidence_change='none'``, an execution
    node, no failed result) and whose returned text carries none of the
    *informative* delta tokens the reversal is about."""
    if not members or not any(member.kind == "tool_execution" for member in members):
        return False
    observational = False
    for member in members:
        change = (member.entity_keys or {}).get("evidence_change")
        if change is not None and change != "none":
            return False
        if member.kind == "tool_result" and member.status == "failed":
            return False
        if change == "none" or _is_read_node(member):
            observational = True
    if not observational:
        return False
    text = _b1_lifecycle_text(members)
    return bool(text.strip()) and not (informative & _b1_tokens(text))


# 11-18: tool-reported diagnostics ("ERROR [86:19] Cannot redeclare ...", tsc
# "error TS2451: ...") and the line-number prefix of a shown file line.
_B1_DIAGNOSTIC = re.compile(
    r"^\s*(?:ERROR|WARN(?:ING)?|error|warning)\s*\[\d+:\d+\]\s*(?P<msg>.+?)\s*$"
    r"|\berror TS\d+:\s*(?P<ts>.+?)\s*$",
    re.MULTILINE)
_B1_SHOWN_NUMBER = re.compile(r"^\s*\d+(?::\s?|\t)")


def _b1_shown_lines(text: str) -> set[str]:
    """11-18: the non-empty lines of a shown text, line-number prefix dropped, stripped."""
    lines = set()
    for line in (text or "").splitlines():
        line = _B1_SHOWN_NUMBER.sub("", line, count=1).strip()
        if line:
            lines.add(line)
    return lines


def _b1_first_pairs(first: "BehaviorNode") -> list[tuple[str, str]]:
    """11-18: the prior write's ``(old, new)`` strings, native or generalized detail."""
    change, _truncated = _edit_change_from_detail(first)
    if change is not None:
        return [change]
    pairs, _truncated = _b1_path_pairs(first)
    return [(old, new) for _path, old, new, _replace_all in (pairs or [])]


def _b1_change_vocabulary(first: "BehaviorNode") -> frozenset[str]:
    """11-18: identifier-like tokens the prior write added or removed."""
    tokens: set[str] = set()
    for old, new in _b1_first_pairs(first):
        tokens.update(token for token in (_b1_tokens(old) ^ _b1_tokens(new))
                      if "_" in token or any(ch.isupper() for ch in token))
    return frozenset(tokens)


def _b1_reported_on_change(
    first: "BehaviorNode", lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
    vocabulary: frozenset[str],
) -> bool:
    """11-18: the prior write's own result reports a diagnostic about the text it changed.

    B.1 needs "no new information such as test results" before the restore; a
    compiler/LSP diagnostic the write itself triggered, naming an identifier it
    added or removed, is that kind of information.
    """
    if not vocabulary:
        return False
    members = lifecycles.get((str(first.session_id or ""), _tool_use_id(first)), [])
    text = _b1_lifecycle_text(members)
    return any(vocabulary & _b1_tokens(match.group("msg") or match.group("ts") or "")
               for match in _B1_DIAGNOSTIC.finditer(text))


def _b1_known_observation(
    members: list["BehaviorNode"], informative: frozenset[str], known: set[str],
) -> bool:
    """11-18: an observation that only re-shows known content (B.1 "no new information").

    Like :func:`_b1_plain_observation`, but its text may carry the delta
    vocabulary: every such line was already shown before the prior write or is
    text the prior write itself put there.
    """
    if not members or not any(member.kind == "tool_execution" for member in members):
        return False
    observational = False
    for member in members:
        change = (member.entity_keys or {}).get("evidence_change")
        if change is not None and change != "none":
            return False
        if member.kind == "tool_result" and member.status == "failed":
            return False
        if change == "none" or _is_read_node(member):
            observational = True
    if not observational:
        return False
    lines = [line for line in _b1_shown_lines(_b1_lifecycle_text(members))
             if informative & _b1_tokens(line)]
    return bool(lines) and all(line in known for line in lines)


def _b1_undo_inverted(first: tuple[str, str], second: tuple[str, str]) -> str | None:
    """Whether ``second`` provably restores what ``first`` changed."""
    f_old, f_new = first
    s_old, s_new = second
    if f_old == f_new or s_old == s_new:
        return None
    if s_old == f_new and s_new == f_old:
        return "exact inverse edit arguments"
    if f_new and f_new in s_old and s_new == s_old.replace(f_new, f_old):
        return "the wider-context replacement restores the prior text"
    return None


_TOOL_LIFECYCLE_KINDS = frozenset({"tool_decision", "tool_execution", "tool_result"})


def _detail_file_path(node: "BehaviorNode") -> str | None:
    """The normalized ``file_path`` carried by a node's action detail, if any."""
    raw = (node.entity_keys or {}).get("action_detail")
    if not isinstance(raw, str) or not raw:
        return None
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    return _normalize_file_path_value(payload.get("file_path"))


def _call_lifecycles(
    graph: "CausalGraph",
) -> dict[tuple[str, str], list["BehaviorNode"]]:
    """Group each call's decision/execution/result nodes by session and id."""
    return GraphIndex(graph).lifecycles()


def _lifecycle_write_path(nodes: list["BehaviorNode"]) -> str | None:
    """The one file a call provably wrote with Edit/Write, else ``None``.

    Every node of the call must agree: one trace, only Edit/Write tool names
    (and at least one), and exactly one known file path.  A lifecycle that
    names no tool -- an orphan result, say -- is not a write of anything.
    """
    traces = {trace for node in nodes if (trace := _node_trace_id(node))}
    if len(traces) > 1:
        return None
    tools = {
        name
        for node in nodes
        if node.kind in _TOOL_LIFECYCLE_KINDS
        if (name := _tool_name(node))
    }
    if not tools or not tools <= _FILE_WRITE_TOOL_NAMES:
        return None
    paths = {
        path
        for node in nodes
        if (path := _normalized_file_path(node) or _detail_file_path(node))
    }
    return next(iter(paths)) if len(paths) == 1 else None


def _is_own_lifecycle(node: "BehaviorNode", owner: "BehaviorNode") -> bool:
    """Whether *node* belongs to *owner*'s call: same session, id and trace."""
    tool_use_id = _tool_use_id(owner)
    if not tool_use_id or _tool_use_id(node) != tool_use_id:
        return False
    if str(node.session_id or "") != str(owner.session_id or ""):
        return False
    node_trace, owner_trace = _node_trace_id(node), _node_trace_id(owner)
    return node_trace is None or owner_trace is None or node_trace == owner_trace


def _has_zero_info_undo_barrier(
    graph: "CausalGraph",
    first: "BehaviorNode",
    second: "BehaviorNode",
    *,
    path: str,
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
    informative: "frozenset[str] | None" = None,
    idx: "GraphIndex | None" = None,
) -> bool:
    """Return whether anything but a known other-file write separates Edits.

    The two Edits' own decision/execution/result nodes are evidence, not
    barriers.  A complete Edit/Write lifecycle on another, provably known
    file is skipped, so ``A1 B1 A2 B2`` compares A and B independently.  A
    prompt, a third change to *path*, a write of an unknown file, any read
    or check, a shell or unknown tool, and a result that cannot be tied to a
    known call all still separate the two Edits.

    When *informative* carries the delta vocabulary of the reversal pair, a
    plain-observation lifecycle whose returned text contains none of those
    tokens is re-reading known content, not new information (B.1), and is
    skipped too.
    """
    if idx is None:
        idx = GraphIndex(graph)
    if _b1_reported_on_change(
            first, lifecycles,
            informative if informative is not None else _b1_change_vocabulary(first)):
        return True
    known: set[str] | None = None

    def known_lines() -> set[str]:
        # 11-18: what the agent was shown before the prior write, plus that write's new text.
        nonlocal known
        if known is None:
            known = set()
            session = str(first.session_id or "")
            for node in idx.nodes_within(float("-inf"), first.when_start):
                if (node.kind == "tool_result" and str(node.session_id or "") == session
                        and node.when_start < first.when_start):
                    known |= _b1_shown_lines(_b1_lifecycle_text([node]))
            for _old, new in _b1_first_pairs(first):
                known |= _b1_shown_lines(new)
        return known

    for node in idx.nodes_within(first.when_start, second.when_start):
        if node.node_id in {first.node_id, second.node_id}:
            continue
        if not first.when_start <= node.when_start <= second.when_start:
            continue
        if node.kind == "prompt":
            return True
        if node.kind not in _TOOL_LIFECYCLE_KINDS and not _is_edit_node(node):
            continue
        if _is_own_lifecycle(node, first) or _is_own_lifecycle(node, second):
            continue
        tool_use_id = _tool_use_id(node)
        if not tool_use_id:
            return True
        if _call_not_executed(graph, node, second.when_start, lifecycles, idx=idx):
            continue
        members = lifecycles.get((str(node.session_id or ""), tool_use_id), [])
        written = _lifecycle_write_path(members)
        if written is not None:
            if written != path:
                continue
            return True
        if informative is not None and _b1_plain_observation(members, informative):
            continue
        if informative is not None and _b1_known_observation(members, informative, known_lines()):
            continue
        return True
    return False


def _abstract_label_for(node: "BehaviorNode") -> str:
    from src.engine.mining.causal.signature import _abstract_label  # noqa: PLC0415

    return _abstract_label(node)


def _node_signature(node: "BehaviorNode") -> tuple:
    """Per-node CDCS signature: the span_id-free abstract label (kind/tool
    target — reused from ``signature.py``) PLUS the stable entity_keys
    (volatile per-invocation ids excluded).

    Both parts are categorical/exact-match facts, not scores: the abstract
    label alone would conflate two rounds that did the "same kind of thing"
    (e.g. two 'Draft revision' tool_executions) even when their stable
    entity_keys prove they operated on different content (e.g. revision
    v1 vs v2) — i.e. real progress, not a repeat. Combining both is what
    keeps a progressing loop (different entity_keys each round) from being
    mistaken for a repeating (idle) one.
    """
    return (_abstract_label_for(node), _stable_entity_keys(node))


def _loop_regions(nxg: "nx.MultiDiGraph") -> list[set[str]]:
    """Locate loop regions: weakly-connected components of the
    trigger-union-feedback subgraph that contain at least one feedback edge.

    A feedback edge is itself the structural proof of "the target caused a
    causal continuation back toward an earlier point" — any component
    containing one is a candidate loop region. Components with zero
    feedback edges are ordinary forward chains, not loops, and are skipped.
    """
    import networkx as nx  # noqa: PLC0415

    sub_edges = [
        (u, v, k)
        for u, v, k, d in nxg.edges(keys=True, data=True)
        if d.get("edge_type") in ("trigger", "feedback")
    ]
    if not sub_edges:
        return []

    sub = nx.MultiDiGraph()
    sub.add_nodes_from(nxg.nodes(data=True))
    for u, v, k in sub_edges:
        sub.add_edge(u, v, key=k, **nxg.get_edge_data(u, v, k))

    regions: list[set[str]] = []
    undirected = sub.to_undirected(as_view=True)
    for component in nx.connected_components(undirected):
        has_feedback = any(
            d.get("edge_type") == "feedback"
            for u in component
            for _s, _t, d in sub.out_edges(u, data=True)
        )
        if has_feedback:
            regions.append(set(component))
    return regions


# Round-node kind ordering inside one tool occurrence: a call always logically
# proceeds decision -> execution -> result -> (triggered) llm_decision, even
# though the OTel span (execution) can start BEFORE its own tool_decision log.
_OCCURRENCE_KIND_ORDER = {
    "tool_decision": 0,
    "tool_execution": 1,
    "tool_result": 2,
    "llm_decision": 3,
}


def _rounds_in_region(
    graph: "CausalGraph", nxg: "nx.MultiDiGraph", region: set[str],
    *, idx: "GraphIndex | None" = None,
) -> list[list[str]]:
    """Split a loop region into ordered "rounds".

    Two segmentation strategies (FIX-A2, Plan 14):

    - **By occurrence** (``tool_use_id``) when the region contains any tool
      call. Real Claude Code telemetry emits a tool_execution *span* whose
      start time precedes its own tool_decision *log*; sorting the region's
      nodes by raw ``when_start`` therefore interleaves one call's execution
      into the previous round, splitting a single call across rounds and
      destroying the isomorphism the CDCS detector needs. Grouping by
      occurrence (the ``tool_use_id`` shared by a call's decision/execution/
      result, plus the ``llm_decision`` its ``tool_result`` triggers) makes
      each call one indivisible round regardless of span/log timing skew.

    - **By feedback boundary** (legacy) when no node in the region carries a
      ``tool_use_id`` — e.g. synthetic/agent-step loops with no tool identity.

    In both strategies the FIRST round is "the work" that precedes any repeat;
    it is included so its signature can participate in isomorphism/contraction
    grouping against later rounds, but callers never emit facts for round 0's
    own nodes.
    """
    if idx is None:
        idx = GraphIndex(graph)
    rounds = _rounds_by_occurrence(graph, region, idx=idx)
    if rounds is not None:
        return rounds
    return _rounds_by_feedback(graph, region, idx=idx)


def _rounds_by_occurrence(
    graph: "CausalGraph", region: set[str], *, idx: "GraphIndex | None" = None,
) -> list[list[str]] | None:
    """Occurrence-based rounds, or ``None`` when the region has no tool call.

    Each ``tool_use_id`` observed in *region* becomes one round; a
    ``llm_decision`` reached by a ``trigger`` edge from an occurrence's
    ``tool_result`` is folded into that occurrence. Occurrences are ordered by
    their earliest ``when_start``; nodes within a round are ordered by kind
    (decision -> execution -> result -> llm) so the span/log timing inversion
    cannot reshape the round.
    """
    if idx is None:
        idx = GraphIndex(graph)
    occ: dict[str, list[str]] = {}
    for node_id in region:
        node = _required_graph_node(graph, node_id, context="loop region", idx=idx)
        if node.kind == "prompt":
            continue
        tool_use_id = (node.entity_keys or {}).get("tool_use_id")
        if tool_use_id:
            occ.setdefault(str(tool_use_id), []).append(node_id)

    if not occ:
        return None  # no tool identity -> defer to feedback segmentation.

    def build_triggered_rounds():
        triggered: dict[str, list[str]] = {}
        for edge in idx.all_edges():
            if edge.edge_type != "trigger":
                continue
            source = _required_graph_node(
                graph, edge.source_node_id, context=f"edge {edge.edge_id!r}", idx=idx,
            )
            target = _required_graph_node(
                graph, edge.target_node_id, context=f"edge {edge.edge_id!r}", idx=idx,
            )
            if target.kind == "llm_decision" and source.kind == "tool_result":
                tool_use_id = str((source.entity_keys or {}).get("tool_use_id") or "")
                triggered.setdefault(tool_use_id, []).append(edge.target_node_id)
        return triggered

    # Fold each occurrence's triggered llm_decision into that occurrence.
    triggered = idx.memo("s3d2-triggered-rounds", build_triggered_rounds)
    for tool_use_id in occ:
        occ[tool_use_id].extend(
            target for target in triggered.get(tool_use_id, ()) if target in region
        )

    def _earliest(node_ids: list[str]) -> float:
        return min(
            _required_graph_node(graph, n, context="tool occurrence", idx=idx).when_start
            for n in node_ids
        )

    def _kind_order(node_id: str) -> int:
        return _OCCURRENCE_KIND_ORDER.get(
            _required_graph_node(graph, node_id, context="tool occurrence", idx=idx).kind,
            9,
        )

    return [
        sorted(occ[tool_use_id], key=_kind_order)
        for tool_use_id in sorted(occ, key=lambda t: _earliest(occ[t]))
    ]


def _rounds_by_feedback(
    graph: "CausalGraph", region: set[str], *, idx: "GraphIndex | None" = None,
) -> list[list[str]]:
    """Legacy feedback-boundary segmentation (fallback for regions with no
    tool identity).

    Every feedback edge's target node_id starts a new round (the feedback is
    the causal mechanism that sent control back to repeat the pattern). Nodes
    are assigned to rounds by temporal order (``when_start``); a round spans
    from one boundary node (inclusive) up to (not including) the next boundary
    node, restricted to nodes in *region*.
    """
    if idx is None:
        idx = GraphIndex(graph)

    def build_feedback_targets():
        targets: dict[str, list[str]] = {}
        for edge in idx.all_edges():
            if edge.edge_type == "feedback":
                targets.setdefault(edge.source_node_id, []).append(edge.target_node_id)
        return targets

    targets = idx.memo("s3d2-feedback-targets", build_feedback_targets)
    boundary_ids = {
        target for source in region for target in targets.get(source, ())
        if target in region
    }
    if not boundary_ids:
        return []

    non_prompt = [
        n
        for n in region
        if _required_graph_node(graph, n, context="loop region", idx=idx).kind != "prompt"
    ]
    ordered = sorted(
        non_prompt,
        key=lambda n: _required_graph_node(graph, n, context="loop region", idx=idx).when_start,
    )

    rounds: list[list[str]] = []
    current: list[str] = []
    for node_id in ordered:
        if node_id in boundary_ids:
            if current:
                rounds.append(current)
            current = [node_id]
        else:
            current.append(node_id)
    if current:
        rounds.append(current)

    return rounds


def _is_subsequence(shorter: tuple, longer: tuple) -> bool:
    """Categorical (non-scored) subsequence test: every element of
    *shorter*, in order, appears somewhere in *longer* (not necessarily
    contiguous). This is the CONTRACTION relation: a later round that only
    performed a prefix/subset of the motif's steps still counts as a repeat
    of that motif."""
    it = iter(longer)
    return all(item in it for item in shorter)


# ---------------------------------------------------------------------------
# Detector: repetition_read
# ---------------------------------------------------------------------------


# Claude Code 的 Read 工具在不带 offset/limit 时并非读到文件末尾，而是默认最多读前
# ~2000 行。所以「一次读」的覆盖上界必须用这个默认行数封顶，绝不能用 inf——否则一次不带
# 参数的读会被当成覆盖了整个文件，后面读第 2000 行以后的新内容会被误判成重复（假阳性）。
_DEFAULT_READ_LINES = 2000


def _read_request_signature(node: "BehaviorNode") -> tuple:
    """一次读所请求的范围，来自节点已有的 ``action_detail``。

    ``action_detail`` 是建图器已经挂到每个 tool_decision/result/execution 节点上的、
    按键排序的确定性 JSON（见 ``builder._tool_action_detail``）：ranged ``Read`` 带
    ``offset``/``limit``，``Grep``/``Glob`` 带 ``pattern``。

    返回三选一：
      * ``("pattern", <pattern>)`` —— 模式检索；两次检索只有 pattern 完全相同才等价。
      * ``("range", <start:int>, <end:int>)`` —— 字节/行区间；不带 ``offset``/``limit``
        （或根本没有 ``action_detail``）按【默认一次读】``(start, start + _DEFAULT_READ_LINES)``
        封顶，因为 Read 默认只读前 ~2000 行、并不读到文件末尾。

    读不出范围时一律当作【默认一次读】（保守默认，复现历史上"只按路径"的行为、又封顶避免
    误盖后文）：只有当 ``offset``/``limit``/``pattern`` 明确给出更窄范围时，同一路径的两次读
    才可能被区分开。
    """
    whole = ("range", 0, _DEFAULT_READ_LINES)
    raw = (node.entity_keys or {}).get("action_detail")
    if not raw:
        return whole
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return whole
    if not isinstance(payload, dict):
        return whole
    pattern = payload.get("pattern")
    if isinstance(pattern, str) and pattern:
        return ("pattern", pattern)
    pages_raw = payload.get("pages")
    if pages_raw is not None:
        match = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", str(pages_raw))
        if match is None:
            return ("range", 0, 0)  # an unreadable page range covers nothing
        first = int(match.group(1))
        last = int(match.group(2) or first)
        if first < 1 or last < first:
            return ("range", 0, 0)
        return ("pages", _PAGE_OFFSET + first, _PAGE_OFFSET + last)
    offset_raw = payload.get("offset")
    limit_raw = payload.get("limit")
    if offset_raw is None and limit_raw is None:
        return whole

    def _as_int(value: Any) -> int | None:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    start = _as_int(offset_raw) or 0
    if start < 0:
        start = 0
    limit = _as_int(limit_raw)
    end = (
        start + limit
        if limit is not None and limit >= 0
        else start + _DEFAULT_READ_LINES
    )
    return ("range", start, end)


def _read_returned_unchanged_stub(node: "BehaviorNode", lifecycles) -> bool:
    """A re-read answered with "file unchanged" adds no content to coverage."""
    from src.engine.modeling.observation.evidence import _UNCHANGED_STUB

    for member in lifecycles.get((str(node.session_id or ""), _tool_use_id(node)), ()):
        if member.kind != "tool_result":
            continue
        text = (member.what or "").removeprefix("tool result: ")
        if _UNCHANGED_STUB.match(text):
            return True
    return False


def _interval_covered(
    start: float, end: float, covered_ranges: list[tuple[float, float]]
) -> bool:
    """``[start, end)`` 是否落在 ``covered_ranges`` 并集之内。"""
    if start >= end:
        return True
    cursor = start
    for a, b in sorted(covered_ranges):
        if a > cursor:
            break
        if b > cursor:
            cursor = b
        if cursor >= end:
            return True
    return cursor >= end


def _most_recent_covering(
    start: float, covered_ranges: list[tuple[float, float, str]]
) -> str | None:
    """已覆盖 ``start`` 的、最近加入的那次更早的读的 node_id —— rationale 里点名的
    「prior read」。"""
    cover_id: str | None = None
    for a, b, node_id in covered_ranges:
        if a <= start < b:
            cover_id = node_id
    if cover_id is None and covered_ranges:
        cover_id = covered_ranges[-1][2]
    return cover_id


# ---------------------------------------------------------------------------
# Detector: zero_info_undo
# ---------------------------------------------------------------------------


def _detect_zero_info_undo(
    graph: "CausalGraph",
    undo_pairs: "list[_UndoPair] | None" = None,
    *,
    idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """Flag a later Edit that exactly undoes an earlier Edit.

    The comparison is limited to one provable file/scope pair in one
    session.  The two Edits' own lifecycle nodes, and complete Edit/Write
    lifecycles on other known files, may sit between them; anything else is
    an information barrier (see :func:`_has_zero_info_undo_barrier`).  An
    exact inverse is recognised at the second Edit request, once the first
    success is known, regardless of the second result; the fact names the
    second execution node.
    Both requests must be complete; truncated arguments never fall back to
    result hashes.  Write round trips wait for the third successful result.
    """
    facts: dict[str, RedundancyVerdict] = {}
    for pair in (
        undo_pairs if undo_pairs is not None else _zero_info_undo_pairs(graph, idx=idx)
    ):
        facts[pair.fact_node_id] = pair.verdict
    if idx is None:
        idx = GraphIndex(graph)
    from src.engine.detection.redundancy import fixes_1126d  # noqa: PLC0415

    for node_id, verdict in fixes_1126d.zero_info_undo_extra(graph, facts, idx).items():
        facts.setdefault(node_id, verdict)
    return facts


@dataclass(frozen=True)
class _UndoPair:
    """One proven reversal: the prior write, the write that undoes it, and
    when the proof became available (Edit request or third Write success)."""

    prior_write_id: str
    superseding_write_id: str
    fact_node_id: str
    observed_at: float
    verdict: RedundancyVerdict


def _path_identity(value: object) -> str | None:
    """Normalized path with Git-Bash ``/c/...`` and Windows ``c:\\...`` unified."""
    normalized = _normalize_file_path_value(value)
    if normalized is None:
        return None
    match = re.match(r"^\\([a-z])\\(.*)$", normalized)
    if match is not None:
        normalized = match.group(1) + ":\\" + match.group(2)
    return normalized


def _command_restore_target(command: str | None) -> str | None:
    """The file a ``git checkout --``/``git restore`` command puts back."""
    if not isinstance(command, str) or not command.strip():
        return None
    from src.engine.balance.shell_forms import without_stderr_redirects  # noqa: PLC0415

    try:
        words = shlex.split(without_stderr_redirects(command).strip(), posix=True)
    except ValueError:
        return None
    if not words or words[0] != "git":
        return None
    index = 1
    while index < len(words) and words[index].startswith("-"):
        index += 1
    if index >= len(words):
        return None
    sub = words[index]
    rest = words[index + 1:]
    if sub == "checkout":
        if "--" not in rest:
            return None
        paths = [word for word in rest[rest.index("--") + 1:] if word]
        return paths[0] if len(paths) == 1 else None
    if sub == "restore":
        paths = [word for word in rest if word and not word.startswith("-")]
        return paths[0] if len(paths) == 1 else None
    return None


def _patch_change_hashes(node: "BehaviorNode") -> tuple[set[str], set[str]] | None:
    raw = (node.entity_keys or {}).get("action_detail")
    if not isinstance(raw, str):
        return None
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return None
    # fix1126-g N3-1: a Codex native apply_patch records action_detail as the
    # patch text itself (a JSON string), not as a {"patch": text} object.
    if isinstance(payload, str):
        patch = payload
    elif isinstance(payload, dict):
        patch = payload.get("patch")
    else:
        patch = None
    if not isinstance(patch, str):
        return None
    lines = patch.strip().splitlines()
    if (len(lines) < 2 or lines[0].strip() != "*** Begin Patch"
            or lines[-1].strip() != "*** End Patch"):
        return None
    updates = [line for line in lines if line.startswith("*** Update File: ")]
    if len(updates) != 1:
        return None
    removed = {_line_hash(line[1:]) for line in lines[1:-1]
               if line.startswith("-") and not line.startswith("---") and line[1:].strip()}
    added = {_line_hash(line[1:]) for line in lines[1:-1]
             if line.startswith("+") and not line.startswith("+++") and line[1:].strip()}
    return removed, added


def _line_hash(line: str) -> str:
    import hashlib  # noqa: PLC0415

    return hashlib.sha1(line.rstrip("\r").encode("utf-8")).hexdigest()[:16]


def _undo_write_candidate(node: "BehaviorNode") -> bool:
    """A write the restore-command pairing matches against."""
    return ((node.entity_keys or {}).get("operation") in {
        "file_write", "file_edit", "patch", "notebook_edit"}
        or (node.entity_keys or {}).get("tool_name") in {"Write", "Edit", "MultiEdit"})


def _undo_write_identity_keys(node: "BehaviorNode") -> list[str]:
    """The write's path identity plus every ``\\``-tail after a separator.

    ``p.endswith("\\" + path)`` holds exactly when some ``p[i] == "\\"`` has
    ``p[i + 1:] == path``, so those tails are the lookup keys, next to ``p``
    itself for the whole-path equality.
    """
    identity = _path_identity(_normalized_file_path(node))
    if identity is None:
        return []
    return [identity] + [identity[i + 1:] for i in range(len(identity))
                         if identity[i] == "\\"]


def _zero_info_undo_command_pairs(
    graph: "CausalGraph",
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
    *,
    idx: "GraphIndex | None" = None,
) -> list[_UndoPair]:
    """RQ1_A3_B1_SPEC: a command that restores a file the Agent had edited."""
    if idx is None:
        idx = GraphIndex(graph)
    pairs: list[_UndoPair] = []
    writes = sorted(
        (node for node in idx.nodes_of_kind("tool_execution")
         if _undo_write_candidate(node)),
        key=lambda node: (node.when_start, node.node_id),
    )
    for command in sorted(
        idx.nodes_of_kind("tool_execution"),
        key=lambda node: (node.when_start, node.node_id),
    ):
        target = _command_restore_target((command.entity_keys or {}).get("action_command"))
        if not target:
            continue
        if _successful_result(command, lifecycles) is None:
            continue
        path = _path_identity(target)
        if path is None:
            # No key to look a write up by; keep the original scan, which
            # matches pathless writes (and identities ending in a separator).
            earlier = [
                node for node in writes
                if node.when_start < command.when_start
                and str(node.session_id or "") == str(command.session_id or "")
                and ((_path_identity(_normalized_file_path(node)) == path)
                     or (_path_identity(_normalized_file_path(node)) or "").endswith(
                         "\\" + (path or "")))
            ]
            if not earlier:
                continue
            prior = earlier[-1]
        else:
            prior = max(
                idx.nodes_of_kind_before_matching_value(
                    "tool_execution", "s3c5-undo-write-identities",
                    _undo_write_candidate, _undo_write_identity_keys, path,
                    command.when_start, session=str(command.session_id or ""),
                ),
                key=lambda node: (node.when_start, node.node_id),
                default=None,
            )
            if prior is None:
                continue
        if _successful_result(prior, lifecycles) is None:
            continue
        if _has_zero_info_undo_barrier(
            graph, prior, command, path=path or "", lifecycles=lifecycles, idx=idx
        ):
            continue
        pairs.append(
            _UndoPair(
                prior_write_id=prior.node_id,
                superseding_write_id=command.node_id,
                fact_node_id=command.node_id,
                observed_at=command.when_start,
                verdict=RedundancyVerdict(
                    verdict="REDUNDANT",
                    redundant_node_ids=[command.node_id],
                    category="idle_loop",
                    kind=kinds.ZERO_INFO_UNDO,
                    rationale=(
                        f"structural: zero_info_undo on {path!r} — command "
                        f"{command.node_id!r} restores the file the Agent wrote at "
                        f"{prior.node_id!r}, with no intervening observation or new information"
                    ),
                ),
            )
        )
    return pairs


def _zero_info_undo_patch_pairs(
    graph: "CausalGraph",
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
    *,
    idx: "GraphIndex | None" = None,
) -> list[_UndoPair]:
    """RQ1_A3_B1_SPEC: two apply_patch calls that change the same lines back."""
    if idx is None:
        idx = GraphIndex(graph)
    pairs: list[_UndoPair] = []
    patches = sorted(
        (node for node in idx.nodes_of_kind("tool_execution")
         if (node.entity_keys or {}).get("operation") == "patch"),
        key=lambda node: (node.when_start, node.node_id),
    )
    # One bucket per (session, path) keeps each later's reverse scan inside
    # the patches it could ever pair with; a None path is its own bucket,
    # where ``None != None`` is False (no skip), as before.
    buckets: dict[tuple[str, str | None], list[int]] = {}
    slots: dict[int, int] = {}
    for position, node in enumerate(patches):
        members = buckets.setdefault(
            (str(node.session_id or ""), _normalized_file_path(node)), [])
        slots[position] = len(members)
        members.append(position)
    for index, later in enumerate(patches):
        later_change = _patch_change_hashes(later)
        if later_change is None:
            continue
        later_path = _normalized_file_path(later)
        bucket = buckets[(str(later.session_id or ""), later_path)]
        for position in reversed(bucket[:slots[index]]):
            earlier = patches[position]
            if str(earlier.session_id or "") != str(later.session_id or ""):
                continue
            if _normalized_file_path(earlier) != later_path:
                continue
            earlier_change = _patch_change_hashes(earlier)
            if earlier_change is None:
                continue
            if (not earlier_change[1] or not later_change[0]
                    or earlier_change[1] != later_change[0]
                    or earlier_change[0] != later_change[1]):
                continue
            if _successful_result(earlier, lifecycles) is None:
                continue
            if _successful_result(later, lifecycles) is None:
                continue
            if _has_zero_info_undo_barrier(
                graph, earlier, later, path=later_path or "", lifecycles=lifecycles, idx=idx
            ):
                continue
            pairs.append(
                _UndoPair(
                    prior_write_id=earlier.node_id,
                    superseding_write_id=later.node_id,
                    fact_node_id=later.node_id,
                    observed_at=later.when_start,
                    verdict=RedundancyVerdict(
                        verdict="REDUNDANT",
                        redundant_node_ids=[later.node_id],
                        category="idle_loop",
                        kind=kinds.ZERO_INFO_UNDO,
                        rationale=(
                            f"structural: zero_info_undo on {later_path!r} — apply_patch "
                            f"{later.node_id!r} restores the lines apply_patch "
                            f"{earlier.node_id!r} replaced, with no new information"
                        ),
                    ),
                )
            )
            break
    return pairs


def _b1_generalized_undo_pairs(
    graph: "CausalGraph",
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
    *,
    idx: "GraphIndex | None" = None,
) -> "list[_UndoPair]":
    """Reversal pairs outside the native-Edit proof, B.1 zero-info undo.

    Any call whose action detail yields edit pairs can be the prior or the
    restoring write -- camelCase keys, nested edit arrays, Go-map
    ``replacements``.  The restoring call must write only this one file; the
    prior call must be proven settled-and-resulted before the restore.  The
    barrier treats a plain read as information only when its text carries
    the reversal's delta vocabulary.
    """
    if idx is None:
        idx = GraphIndex(graph)
    prompts = _prompt_nodes_by_trace(graph, idx=idx)
    node_paths: dict[str, set[str]] = {}
    by_group: dict[tuple[tuple[str, str], str], list[tuple["BehaviorNode", tuple[str, str, bool]]]] = {}
    for node in idx.nodes_of_kind("tool_execution"):
        detail_pairs, _truncated = _b1_path_pairs(node)
        if not detail_pairs:
            continue
        scope = _file_fact_scope(graph, node, prompts, idx=idx)
        if scope is None:
            continue
        paths = {
            normalized
            for raw_path, _old, _new, _replace_all in detail_pairs
            if (normalized := _normalize_file_path_value(raw_path))
        }
        if not paths:
            continue
        node_paths[node.node_id] = paths
        for raw_path, old, new, replace_all in detail_pairs:
            normalized = _normalize_file_path_value(raw_path)
            if normalized:
                by_group.setdefault((scope, normalized), []).append(
                    (node, (old, new, replace_all))
                )

    pairs: list[_UndoPair] = []
    for (scope, path), entries in by_group.items():
        entries.sort(key=lambda item: (item[0].when_start, item[0].node_id))
        for index, (first, first_pair) in enumerate(entries):
            f_old, f_new, f_replace_all = first_pair
            if f_old == f_new or f_replace_all:
                continue
            informative = frozenset(
                token
                for token in (_b1_tokens(f_old) ^ _b1_tokens(f_new))
                if "_" in token or any(ch.isupper() for ch in token)
            )
            for second, second_pair in entries[index + 1 :]:
                if second.node_id == first.node_id or node_paths.get(second.node_id) != {path}:
                    continue
                if str(second.session_id or "") != str(first.session_id or ""):
                    continue
                evidence = _b1_undo_inverted((f_old, f_new), second_pair[:2])
                if evidence is None or second_pair[2]:
                    continue
                if not _b1_call_succeeded(first, lifecycles, before=second.when_start):
                    continue
                if _has_zero_info_undo_barrier(
                    graph, first, second, path=path, lifecycles=lifecycles,
                    informative=informative, idx=idx,
                ):
                    continue
                own = {first.node_id, second.node_id}
                if _validity_per_resource_enabled():
                    if _resource_validity(
                        graph, first, first.when_start, second.when_start, path=path,
                        lifecycles=lifecycles, exclude=own, idx=idx,
                    ) != "true":
                        continue
                elif _window_change_blocked(
                    graph, first.when_start, second.when_start, path, own,
                    first.session_id, second.when_start, lifecycles, idx=idx,
                ):
                    continue
                pairs.append(
                    _UndoPair(
                        prior_write_id=first.node_id,
                        superseding_write_id=second.node_id,
                        fact_node_id=second.node_id,
                        observed_at=second.when_start,
                        verdict=RedundancyVerdict(
                            verdict="REDUNDANT",
                            redundant_node_ids=[second.node_id],
                            category="idle_loop",
                            kind=kinds.ZERO_INFO_UNDO,
                            rationale=(
                                f"structural: zero_info_undo on {path!r} — later edit "
                                f"{second.node_id!r} restores the text prior edit "
                                f"{first.node_id!r} changed ({evidence}), with no "
                                "intervening user input, new observation or other "
                                "change to the file"
                            ),
                        ),
                    )
                )
                break
    return pairs


def _zero_info_undo_pairs(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> list[_UndoPair]:
    """Every reversal zero_info_undo proves, in detection order.

    Shared by the undo detector (which reports them) and verification_gap
    (which must not also blame the prior write of the same pair).
    """
    if idx is None:
        idx = GraphIndex(graph)
    pairs: list[_UndoPair] = []
    _reads_by_scope_path, writes_by_scope_path = _scoped_file_nodes(graph, idx=idx)
    lifecycles = idx.lifecycles()

    for (scope, path), writes in writes_by_scope_path.items():
        pairs.extend(_write_round_trip_pairs(graph, path, writes, lifecycles, idx=idx))
        edits = sorted(
            [node for node in writes if _is_edit_node(node)],
            key=lambda node: (node.when_start, node.node_id),
        )
        if len(edits) < 2:
            continue

        for first_index, first in enumerate(edits[:-1]):
            first_change, first_truncated = _edit_change_from_detail(first)
            if first_change is None and not first_truncated:
                continue

            for second in edits[first_index + 1 :]:
                if str(second.session_id or "") != str(first.session_id or ""):
                    continue
                if _has_zero_info_undo_barrier(
                    graph, first, second, path=path, lifecycles=lifecycles, idx=idx
                ):
                    continue
                if not (_protocol_unique_edit(first) and _protocol_unique_edit(second)):
                    continue
                if not _undo_writes_succeeded_in_order(
                    (first, second), lifecycles, require_last_success=False
                ):
                    continue
                if not _protocol_writes_settled(
                    graph, (first, second), path, lifecycles, require_last_success=False, idx=idx
                ):
                    continue

                second_change, second_truncated = _edit_change_from_detail(second)
                exact_inverse = (
                    first_change is not None
                    and second_change is not None
                    and first_change[0] == second_change[1]
                    and first_change[1] == second_change[0]
                )
                if not exact_inverse:
                    continue

                evidence = "exact inverse Edit arguments"
                pairs.append(
                    _UndoPair(
                        prior_write_id=first.node_id,
                        superseding_write_id=second.node_id,
                        fact_node_id=second.node_id,
                        observed_at=second.when_start,
                        verdict=RedundancyVerdict(
                            verdict="REDUNDANT",
                            redundant_node_ids=[second.node_id],
                            category="idle_loop",
                            kind=kinds.ZERO_INFO_UNDO,
                            rationale=(
                                f"structural: zero_info_undo on {path!r} — later Edit "
                                f"{second.node_id!r} reverses prior Edit "
                                f"{first.node_id!r} using {evidence}, with no "
                                "intervening user input, observation or other "
                                "change to the file"
                            ),
                        ),
                    )
                )

    if settings.enabled("RQ1_A3_B1_SPEC"):
        pairs.extend(_zero_info_undo_command_pairs(graph, lifecycles, idx=idx))
        pairs.extend(_zero_info_undo_patch_pairs(graph, lifecycles, idx=idx))
        pairs.extend(_b1_generalized_undo_pairs(graph, lifecycles, idx=idx))

    return pairs


def _lifecycle_content_hash(
    node: "BehaviorNode",
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
) -> str | None:
    """The one complete-content hash a Write call carries, else ``None``."""
    nodes = lifecycles.get((str(node.session_id or ""), _tool_use_id(node)), [node])
    hashes = {
        value
        for member in nodes
        if isinstance(value := (member.entity_keys or {}).get("write_content_hash"), str)
        and value
    }
    return next(iter(hashes)) if len(hashes) == 1 else None


def _successful_result(
    node: "BehaviorNode",
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
) -> "BehaviorNode | None":
    """The call's first result when every observed result is a success."""
    tool_use_id = _tool_use_id(node)
    if not tool_use_id:
        return None
    results = sorted(
        (
            member
            for member in lifecycles.get((str(node.session_id or ""), tool_use_id), [])
            if member.kind == "tool_result"
        ),
        key=lambda member: (member.when_start, member.node_id),
    )
    if (node.entity_keys or {}).get("evidence_protocol") == "rq1-v1":
        keys = node.entity_keys
        if keys.get("call_status") != "success" or "call_execution_ended_at" not in keys:
            return None
        try:
            known_at = float(keys["call_status_known_at"])
        except (KeyError, TypeError, ValueError):
            return None
        return next((result for result in results
                     if result.when_start == known_at and result.status == "completed"), None)
    if not results or any(result.status != "completed" for result in results):
        return None
    return results[0]


def _protocol_unique_edit(node: "BehaviorNode") -> bool:
    """A native Claude Code ``Edit`` that runs only on a unique old string.

    ``replace_all``, MultiEdit, patches and other clients' replace tools do
    not prove that a reversal restores the file (§4.4).
    """
    keys = node.entity_keys or {}
    if ((keys.get("source_family") != "claude" and _has_evidence_protocol(node)) or keys.get("tool_name") != "Edit"
            or keys.get("request_complete") == "false"):
        return False
    try:
        payload = json.loads(keys.get("action_detail") or "")
    except (TypeError, ValueError):
        return False
    return isinstance(payload, dict) and payload.get("replace_all") is not True


def _undo_writes_succeeded_in_order(writes, lifecycles, *, require_last_success=True) -> bool:
    required = writes if require_last_success else writes[:-1]
    results = [_successful_result(node, lifecycles) for node in required]
    return all(result is not None for result in results) and all(
        result.when_start < later.when_start for result, later in zip(results, writes[1:]))


def _protocol_writes_settled(
    graph: "CausalGraph",
    writes: tuple["BehaviorNode", ...],
    path: str,
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
    *,
    require_last_success: bool = True,
    idx: "GraphIndex | None" = None,
) -> bool:
    """Prior writes succeeded before the next request, and no other call
    that may change *path* (or anything unknown) ran meanwhile (§4.4).

    The second check uses execution intervals, so a call that started earlier
    and is still running (a background task) also separates the writes.
    Edit predictions need no final result; Write round trips still do.
    """
    if idx is None:
        idx = GraphIndex(graph)
    if not _undo_writes_succeeded_in_order(
        writes, lifecycles, require_last_success=require_last_success
    ):
        return False
    start, end = writes[0].when_start, writes[-1].when_start
    own = {node.node_id for node in writes}
    if _validity_per_resource_enabled():
        return _resource_validity(
            graph, writes[0], start, end, path=path, lifecycles=lifecycles,
            exclude=own, idx=idx,
        ) == "true"
    return not _window_change_blocked(
        graph, start, end, path, own, writes[0].session_id, writes[-1].when_start,
        lifecycles, idx=idx,
    )


def _window_change_blocked(
    graph: "CausalGraph",
    start: float,
    end: float,
    path: str,
    own: "set[str]",
    session_id: object,
    window_end: float,
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
    *,
    idx: "GraphIndex | None" = None,
    allow_background_span: bool = False,
) -> bool:
    """An overlapping call between ``start`` and ``end`` could have changed
    *path* (or has an unknown effect), per §4.4's interval scan.

    ``window_end`` is the horizon for the not-executed check (the later
    write's start).  With ``allow_background_span`` a call recorded as a
    detached background task that launched before ``start`` and was never
    observed to finish inside the window is not an intervening action.
    """
    if idx is None:
        idx = GraphIndex(graph)
    candidates = _d3_pair_candidates(idx, lifecycles, start, end)
    if candidates is None:
        candidates = idx.all_nodes()
    for node in candidates:
        keys = node.entity_keys or {}
        if node.kind != "tool_execution" or node.node_id in own:
            continue
        if session_id and node.session_id and node.session_id != session_id:
            continue
        if _call_not_executed(graph, node, window_end, lifecycles, idx=idx):
            continue
        ended = _d3_end(node, lifecycles)
        if node.when_start > end or ended <= start:
            continue
        if (allow_background_span and node.when_start <= start and ended > end
                and keys.get("call_background") == "true"):
            continue
        change = keys.get("evidence_change")
        if not _has_evidence_protocol(node):
            tool = _d3_tool_name(node)
            if tool in {"Write", "Edit", "MultiEdit", "NotebookEdit"} and _file_path(node):
                change = "files"
            elif tool in {"Read", "Grep", "Glob", "LS", "TodoWrite", "update_plan"}:
                change = "none"
            else:
                change = "unknown"
        if change == "unknown":
            # Definition line 3: an unknown effect is not itself a source
            # invalidation — only a command naming the path (or an explicit
            # write to it) blocks.
            command = keys.get("action_command")
            if not command:
                try:
                    action = json.loads(keys.get("action_detail") or "{}")
                except (TypeError, ValueError):
                    action = {}
                if isinstance(action, dict):
                    command = action.get("cmd") or action.get("command") or ""
            if isinstance(command, list):
                command = (command[-1] if len(command) > 2
                           and command[-2] in ("-lc", "-c")
                           else " ".join(map(str, command)))
            if command and _command_names_path(str(command), path, _recorded_cwd(node)):
                return True
            continue
        if change == "files":
            try:
                many = json.loads(keys.get("write_paths") or "[]")
            except (TypeError, ValueError):
                return True
            written = {_normalize_file_path_value(value) for value in [keys.get("file_path"), *many]}
            # A relative path may name the same file as an absolute one.
            if any(other and (other == path or path.endswith("\\" + other.removeprefix(".\\"))
                              or other.endswith("\\" + path)) for other in written):
                return True
    return False


def _write_round_trip_pairs(
    graph: "CausalGraph",
    path: str,
    writes: list["BehaviorNode"],
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
    *,
    idx: "GraphIndex | None" = None,
) -> list[_UndoPair]:
    """The last of three successful Writes whose content goes A -> B -> A.

    Only complete-content hashes count (never a truncated detail or the
    uniform success result).  The first Write only proves the prior state;
    the middle and last Writes are the reversal pair, adjacent among this
    file's writes, with no barrier between any of them.  The fact is keyed
    on the last Write's successful result, the moment the round trip is
    proven.
    """
    pairs: list[_UndoPair] = []
    ordered = sorted(writes, key=lambda node: (node.when_start, node.node_id))
    for index in range(2, len(ordered)):
        base, middle, last = ordered[index - 2 : index + 1]
        if any(_tool_name(node) != "Write" for node in (base, middle, last)):
            continue
        if len({str(node.session_id or "") for node in (base, middle, last)}) != 1:
            continue
        hashes = [_lifecycle_content_hash(node, lifecycles) for node in (base, middle, last)]
        if None in hashes or hashes[0] == hashes[1] or hashes[2] != hashes[0]:
            continue
        results = [_successful_result(node, lifecycles) for node in (base, middle, last)]
        if None in results:
            continue
        if not _undo_writes_succeeded_in_order((base, middle, last), lifecycles):
            continue
        if not _protocol_writes_settled(
            graph, (base, middle, last), path, lifecycles, idx=idx
        ):
            continue
        if _has_zero_info_undo_barrier(
            graph, base, middle, path=path, lifecycles=lifecycles, idx=idx
        ) or _has_zero_info_undo_barrier(
            graph, middle, last, path=path, lifecycles=lifecycles, idx=idx
        ):
            continue
        pairs.append(
            _UndoPair(
                prior_write_id=middle.node_id,
                superseding_write_id=last.node_id,
                fact_node_id=results[2].node_id,
                observed_at=results[2].when_start,
                verdict=RedundancyVerdict(
                    verdict="REDUNDANT",
                    redundant_node_ids=[last.node_id],
                    category="idle_loop",
                    kind=kinds.ZERO_INFO_UNDO,
                    rationale=(
                        f"structural: zero_info_undo on {path!r} — later Write "
                        f"{last.node_id!r} restores the content prior Write "
                        f"{middle.node_id!r} replaced (known from "
                        f"{base.node_id!r}), proven by complete-content hashes, "
                        "with no intervening user input, observation or other "
                        "change to the file"
                    ),
                ),
            )
        )
    return pairs


# ---------------------------------------------------------------------------
# Detector: zero_info_repeat
# ---------------------------------------------------------------------------


def _zero_info_repeat_tool_name(node: "BehaviorNode") -> str | None:
    tool_name = _tool_name(node)
    if tool_name in _ZERO_INFO_REPEAT_FILE_TOOLS:
        return tool_name
    if tool_name in _ZERO_INFO_REPEAT_READ_ONLY_MCP_ALLOWLIST:
        return tool_name
    if settings.enabled("RQ1_A3_MCP_READ") and _is_read_only_mcp_tool(tool_name):
        return tool_name
    label = (node.what or "").split(":", 1)[0].strip()
    return label if label in _ZERO_INFO_REPEAT_FILE_TOOLS else None


def _is_read_only_mcp_tool(tool_name: str | None) -> bool:
    from src.engine.modeling.observation.actions import is_read_only_mcp_tool  # noqa: PLC0415

    return is_read_only_mcp_tool(tool_name)


def _is_mcp_tool(tool_name: str | None) -> bool:
    from src.engine.modeling.observation.actions import is_mcp_tool  # noqa: PLC0415

    return is_mcp_tool(tool_name)


def _touched_file_paths(node: "BehaviorNode") -> set[str]:
    raw = (node.entity_keys or {}).get("touched_file_paths")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            return set()
    if not isinstance(raw, list):
        return set()
    return {
        normalized
        for value in raw
        if (normalized := _normalize_file_path_value(value)) is not None
    }


def _has_touched_file_path(node: "BehaviorNode") -> bool:
    return bool(_touched_file_paths(node))


def _file_basenames_from_node(node: "BehaviorNode") -> set[str]:
    """Collect path evidence available at one node's timestamp."""
    basenames: set[str] = set()

    def add_path(value: object) -> None:
        normalized = _normalize_file_path_value(value)
        if normalized is None:
            return
        basename = normalized.rsplit("\\", 1)[-1].removeprefix("file:")
        if basename:
            basenames.add(basename)

    add_path((node.entity_keys or {}).get("file_path"))
    raw_detail = (node.entity_keys or {}).get("action_detail")
    if isinstance(raw_detail, str):
        try:
            detail = json.loads(raw_detail)
        except (TypeError, ValueError):
            detail = None
        if isinstance(detail, dict):
            add_path(detail.get("file_path"))
            add_path(detail.get("path"))

    for value in _touched_file_paths(node):
        add_path(value)

    return basenames


def _bash_names_known_file(node: "BehaviorNode", basenames: set[str]) -> bool:
    if _tool_name(node) != "Bash":
        return False
    command = (node.entity_keys or {}).get("action_command")
    if not isinstance(command, str) or not command.strip():
        return False
    return any(_bash_command_mentions_target(command, basename) for basename in basenames)


def _bash_command_writes_file(command: str) -> bool:
    """Return whether shell syntax itself proves a possible file mutation."""
    if re.search(
        r"(?:^|[\s;&|])(?:touch|tee|cp|mv|rm)\b|"
        r"(?:^|[\s;&|])(?:sed|perl)\s+-i(?:\S*)?\b",
        command,
        flags=re.IGNORECASE,
    ):
        return True
    return re.search(
        r"(?<![<>&])(?:\d*>{1,2}|&>{1,2})(?!&)\s*\S+",
        without_stderr_redirects(command),
    ) is not None


def _zero_info_repeat_barrier_rows(idx: "GraphIndex", mcp_read: bool, readonly_repeat: bool):
    def build():
        rows = []
        ordered_nodes = sorted(
            idx.all_nodes(),
            key=lambda node: (str(node.session_id or ""), node.when_start, node.node_id),
        )
        for node in ordered_nodes:
            session_id = str(node.session_id or "")
            tool_name = _tool_name(node)
            label = (node.what or "").split(":", 1)[0].strip()
            is_write = tool_name in {"Write", "Edit"} or label in {"Write", "Edit"}
            is_mcp_change = (
                mcp_read
                and _is_mcp_tool(tool_name)
                and not _is_read_only_mcp_tool(tool_name)
            )
            is_compaction = node.kind == "lifecycle_event" and any(
                marker in (node.what or "").lower() for marker in ("compact", "compression")
            )
            is_prompt = (node.kind == "prompt" or _result_has_user_words(node)
                         or (readonly_repeat and _a3_user_words(node)))
            is_bash = tool_name == "Bash" or label == "Bash"
            command = (node.entity_keys or {}).get("action_command")
            bash_writes = (
                is_bash
                and isinstance(command, str)
                and _bash_command_writes_file(command)
            )
            rows.append((node, session_id, tool_name, label, is_write, is_mcp_change,
                         is_compaction, is_prompt, is_bash, command, bash_writes))
        return rows

    return idx.memo(("s3d2-zero-info-barrier-rows", mcp_read, readonly_repeat), build)


def _zero_info_repeat_barrier_times(
    graph: "CausalGraph", before: float = float("inf"),
    *, idx: "GraphIndex | None" = None,
) -> dict[str, list[float]]:
    """Index observable state changes that reset every repeat run."""
    if idx is None:
        idx = GraphIndex(graph)
    mcp_read = settings.enabled("RQ1_A3_MCP_READ")
    readonly_repeat = settings.enabled("RQ1_A3_READONLY_REPEAT")
    rows = _zero_info_repeat_barrier_rows(idx, mcp_read, readonly_repeat)
    lifecycles = idx.lifecycles()
    skipped = tuple(
        (node.kind == "tool_execution"
         and _a3_call_not_executed(graph, node, before, lifecycles, idx=idx))
        or _write_validation_rejected(graph, node, before, lifecycles, idx=idx)
        for node, *_ in rows
    )
    tables = idx.memo(("s3d2-zero-info-barrier-tables", mcp_read, readonly_repeat), dict)
    if skipped in tables:
        return tables[skipped]

    barriers: dict[str, list[float]] = {}
    known_basenames_by_session: dict[str, set[str]] = {}
    for skip, row in zip(skipped, rows):
        if skip:
            continue
        (node, session_id, tool_name, label, is_write, is_mcp_change,
         is_compaction, is_prompt, is_bash, command, bash_writes) = row
        basenames = known_basenames_by_session.setdefault(session_id, set())
        # JSON path parsing can raise on deeply nested input; keep it after skip.
        is_touch_write = _has_touched_file_path(node) or bash_writes
        is_file_named_bash = _bash_names_known_file(node, basenames)
        if not (is_write or is_compaction or is_prompt or is_touch_write or is_file_named_bash
                or is_mcp_change):
            basenames.update(_file_basenames_from_node(node))
            continue
        barriers.setdefault(session_id, []).append(node.when_start)
        basenames.update(_file_basenames_from_node(node))

    for times in barriers.values():
        times.sort()
    tables[skipped] = barriers
    return barriers


def _zero_info_repeat_observation(
    node: "BehaviorNode",
) -> tuple[tuple[str, str], str] | None:
    """Return a successful read-only or check command observation, excluding file reads."""
    if node.kind != "tool_result":
        return None
    tool_name = _zero_info_repeat_tool_name(node)
    if tool_name is None or node.status != "completed":
        return None
    keys = node.entity_keys or {}
    if (settings.enabled("RQ1_A3_MCP_READ")
            and _is_read_only_mcp_tool(tool_name)):
        # An MCP read is identified by its tool name and verbatim arguments;
        # the result hash proves that the same answer came back again.
        signature = keys.get("request_signature")
        result_hash = keys.get("result_hash")
        if (not isinstance(signature, str) or not signature
                or not isinstance(result_hash, str) or not result_hash):
            return None
        return (tool_name, signature), result_hash
    from src.engine.balance.shell_forms import classify_command, parse_shell_read
    command = keys.get("action_command")
    if tool_name != "Bash" or classify_command(command) not in {"read_only", "check"} or parse_shell_read(command) is not None:
        return None
    action_identity = keys.get("action_identity")
    result_hash = keys.get("result_hash")
    if (
        not isinstance(action_identity, str)
        or not action_identity
        or not isinstance(result_hash, str)
        or not result_hash
    ):
        return None
    return (tool_name, action_identity), result_hash


def _a3_executed_change_between(
    graph: "CausalGraph", start: float, end: float, *, idx: "GraphIndex | None" = None,
) -> bool:
    """Whether an executed write/unknown call, compaction or human words separate the two."""
    if idx is None:
        idx = GraphIndex(graph)
    for node in idx.nodes_between(start, end):
        if node.kind == "lifecycle_event" and (
            (node.entity_keys or {}).get("reset_kind") == "context_reset"
            or "compact" in (node.what or "").lower()
        ):
            return True
        if node.kind in {"prompt", "tool_result"} and _a3_user_words(node):
            return True
        if node.kind != "tool_execution":
            continue
        if _a3_call_not_executed(graph, node, float("inf"), idx=idx):
            continue
        if (node.entity_keys or {}).get("evidence_change") in {"files", "unknown"}:
            return True
    return False


def _a3_not_executed_readonly_repeats(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """A3: a refused read-only request still asks for information already in hand."""
    if not settings.enabled("RQ1_A3_READONLY_REPEAT"):
        return {}
    if idx is None:
        idx = GraphIndex(graph)
    facts: dict[str, RedundancyVerdict] = {}
    results_by_call: dict[str, list["BehaviorNode"]] = defaultdict(list)
    for node in idx.nodes_of_kind("tool_result"):
        if _tool_use_id(node):
            results_by_call[_tool_use_id(node)].append(node)
    calls = sorted(
        (node for node in idx.nodes_of_kind("tool_execution")
         if _has_evidence_protocol(node)
         and (node.entity_keys or {}).get("evidence_observation") in {"read_only_command", "check_command"}
         and (node.entity_keys or {}).get("request_signature")),
        key=lambda node: (node.when_start, node.node_id),
    )
    calls_by_request: dict[tuple[str, str], list["BehaviorNode"]] = defaultdict(list)
    call_positions: dict[str, int] = {}
    for call in calls:
        group = calls_by_request[(str(call.session_id or ""), call.entity_keys["request_signature"])]
        call_positions[call.node_id] = len(group)
        group.append(call)
    for index, call in enumerate(calls):
        if not _a3_call_not_executed(graph, call, float("inf"), idx=idx):
            continue
        signature = call.entity_keys["request_signature"]
        prior = None
        group = calls_by_request[(str(call.session_id or ""), signature)]
        for earlier_index in range(call_positions[call.node_id] - 1, -1, -1):
            earlier = group[earlier_index]
            completed = [result for result in results_by_call.get(_tool_use_id(earlier), ())
                         if result.status == "completed"]
            if completed:
                prior = (earlier, max(result.when_start for result in completed))
                break
        if prior is None or _a3_executed_change_between(graph, prior[1], call.when_start, idx=idx):
            continue
        if _repeat_suppressed(
            graph.facts,
            (prior[0].entity_keys or {}).get("call_id"),
            (call.entity_keys or {}).get("call_id"),
        ):
            continue
        facts[call.node_id] = RedundancyVerdict(
            verdict="REDUNDANT",
            redundant_node_ids=[call.node_id],
            category="idle_loop",
            kind=kinds.ZERO_INFO_REPEAT,
            rationale=(
                "structural: zero_info_repeat — read-only request repeated "
                f"{prior[0].node_id!r} after it succeeded; the intervening calls did not run"
            ),
        )
    return facts


def _repeat_suppressed(facts, prior_call_id: str | None, call_id: str | None) -> bool:
    """The observed object has a known active external executor, or the
    earlier output still records a resource claimed without release: the
    repeated answer still carries information (the launched work or the
    outstanding lease is awaited), so the repeat is not zero-information.

    fix1126-d (attr-pri1 P1-1/P1-2/P1-3): a worktree another worker is still
    changing, a repository state a git operation named, and a different
    ``max_output_tokens`` budget are not the same still-valid observation.
    """
    if facts is None or not prior_call_id or not call_id:
        return False
    if (
        facts.external_worker_between(prior_call_id, call_id)
        or facts.outstanding_lease(prior_call_id)
    ):
        return True
    from src.engine.detection.redundancy import fixes_1126d  # noqa: PLC0415

    if fixes_1126d.repeat_suppressed_extra(facts, prior_call_id, call_id):
        return True
    # fix1126-g N1-2/3/4/5 (attr-new1): remote/process state, live appends and
    # an intervening command naming the observed source keep the repeat useful.
    return fixes_1126d.repeat_suppressed_n1(facts, prior_call_id, call_id)


# ---------------------------------------------------------------- fix1126-g N3-3
# zero_info_repeat: an intervening command that names a path from the earlier
# request/result invalidates the earlier observation (casebook N2).
_PATH_TOKEN = re.compile(r"[A-Za-z0-9_.@+\-]+(?:/[A-Za-z0-9_.@+\-]+)+"
                         r"|\b[A-Za-z0-9_+\-]+\.[A-Za-z0-9]{1,8}\b")


def _path_tokens(text):
    out = set()
    for match in _PATH_TOKEN.finditer(text or ""):
        token = match.group(0)
        if len(token) < 4 or token.startswith(("http://", "https://")):
            continue
        if "/" not in token:
            stem, _, ext = token.partition(".")
            # fix1126-g damage narrowing: an IP fragment such as 10.20/28.193
            # is not a source path (ai-cli m5536 TP was hit by the ssh host).
            if not any(char.isalpha() for char in stem) \
                    or not any(char.isalpha() for char in ext):
                continue
        out.add(token)
    return out


def _text_of_parts(idx, node):
    parts = []
    keys = node.entity_keys or {}
    for key in ("action_command", "action_detail", "what"):
        value = keys.get(key)
        if isinstance(value, str):
            parts.append(value)
    if node.what:
        parts.append(node.what)
    for result in idx.results_for(node):
        parts.append(result.what or "")
    return "\n".join(parts)


_PATH_TOKEN_CACHE = {}
_FILE_CONTENT_READ = re.compile(
    r"(?i)^\s*(?:rtk\s+)?(?:cat|head|tail|sed|nl|less|more|awk|jq)\b")
_SOURCE_CHECK_CMD = re.compile(
    r"(?i)(?:^|[\s;&|])(?:rtk\s+)?(?:deno\s+test|node\s+--test|vitest|jest|pytest|py\.test|"
    r"npm\s+(?:test|run)|pnpm\s+(?:test|run|exec)|yarn\s+(?:test|run)|"
    r"cargo\s+(?:test|check|clippy|build)|go\s+(?:test|build|vet)|make|cmake|ninja|"
    r"tsc|eslint|ruff|mypy|dotnet\s+(?:test|build))\b")


def _prior_result_tokens(idx, prior_call):
    cache_key = (id(idx), prior_call.node_id)
    tokens = _PATH_TOKEN_CACHE.get(cache_key)
    if tokens is None:
        texts = []
        for result in idx.results_for(prior_call):
            texts.append(result.what or "")
        tokens = _path_tokens("\n".join(texts))
        _PATH_TOKEN_CACHE[cache_key] = tokens
    return tokens


def _named_source_barrier(idx, prior_call, call):
    prior_command = (prior_call.entity_keys or {}).get("action_command")
    command = (call.entity_keys or {}).get("action_command")
    texts = [x for x in (prior_command, command) if isinstance(x, str)]
    prior_tokens = _path_tokens("\n".join(texts))
    # For a file-content read the observation's source is the file itself, not
    # every path mentioned inside its body: a test run naming a path from the
    # file's text does not end the tail/cat observation (paveljee m8942 TP).
    if _FILE_CONTENT_READ.match(prior_command or "") and _FILE_CONTENT_READ.match(command or ""):
        pass
    else:
        prior_tokens |= _prior_result_tokens(idx, prior_call)
    if not prior_tokens:
        return False
    for between in idx.nodes_between(prior_call.when_start, call.when_start):
        if between.node_id in {prior_call.node_id, call.node_id}:
            continue
        if between.kind not in {"tool_execution"}:
            continue
        # A native read/search tool naming a path is not a source-changing
        # command; a repeated directory listing stays valid across it
        # (fix1126-g: petercr m0310c01 TP, a Grep over one listed file).
        if (_tool_name(between) or "").casefold() in {
                "read", "grep", "glob", "list", "search", "webfetch", "websearch"}:
            continue
        # Only a command that could change the world ends the earlier view.
        # A read-only shell observation that names a path does not (jshack
        # m0822 TP: git status repeated after nl -ba of a listed file).
        if (between.entity_keys or {}).get("evidence_observation") in {
                "file_read", "read_only_command", "search", "list_files", "remote_fetch"}:
            continue
        command = (between.entity_keys or {}).get("action_command")
        # fix1126-g damage narrowing: only a shell command can name a source;
        # an agent/task/schedule prompt that mentions the path in prose does
        # not end the earlier observation (michi m0302/m3305/m3325 are TPs).
        if not isinstance(command, str) or not command.strip():
            continue
        detail = (between.entity_keys or {}).get("action_detail")
        text = "\n".join(x for x in (command, detail) if isinstance(x, str))
        if isinstance(command, str) and _SOURCE_CHECK_CMD.search(command):
            # A build/test/lint run that merely names a path does not rewrite
            # the tree; it does not end a git-status/listing observation
            # (jshack m0822 TP; topup m0334 has the same shape but label 0, so
            # that target is dropped instead).
            continue
        if re.search(
                r"(?<![\w-])git\s+(?:-[Cc]\s+\S+\s+|--no-pager\s+|--no-optional-locks\s+"
                r"|--git-dir(?:=\S+|\s+\S+)\s+|--work-tree(?:=\S+|\s+\S+)\s+)*"
                r"(?:diff|status|log|show|rev-parse|branch)\b", text or ""):
            # A git read that names a file is still reading the same repository
            # state; it does not end the earlier view of that state.  The
            # global options matter: ``git -C <path> log`` is a read too
            # (michi m0302/m3305/m3325 are TPs).
            continue
        if text and any(token in text for token in prior_tokens):
            return True
    return False


def _zero_info_named_source_filter(graph, facts, idx):
    """Drop a zero_info_repeat fact when a command in between touched a path
    named by the earlier request/result: the earlier view is not the same
    observation any more (N3-3)."""
    executions = {}
    for node in idx.nodes_of_kind("tool_execution"):
        cid = (node.entity_keys or {}).get("call_id")
        if cid:
            executions[cid] = node
    for node_id in list(facts):
        result_node = graph.nodes.get(node_id)
        if result_node is None:
            continue
        # The "completed check repeats" rule compares a check command's own
        # outcome and elapsed evidence; an intervening read/mention of a path
        # does not end that observation (fix1126-g: ed55 m0178/m0204 are TPs).
        if "completed check repeats" in (facts[node_id].rationale or ""):
            continue
        call_id = (result_node.entity_keys or {}).get("call_id")
        call = executions.get(call_id)
        if call is None:
            continue
        command = (call.entity_keys or {}).get("action_command")
        signature = (call.entity_keys or {}).get("request_signature")
        prior = None
        match = re.search(r"(?:covered by|repeats|after)\s+'([^']+)'",
                          facts[node_id].rationale or "")
        if match:
            prior = executions.get(match.group(1))
        for earlier in sorted(executions.values(),
                              key=lambda n: (n.when_start, n.node_id), reverse=True):
            if prior is not None:
                break
            if earlier.when_start >= call.when_start:
                continue
            if str(earlier.session_id or "") != str(call.session_id or ""):
                continue
            ekeys = earlier.entity_keys or {}
            if command and ekeys.get("action_command") == command:
                prior = earlier
                break
            if signature and ekeys.get("request_signature") == signature:
                prior = earlier
                break
        if prior is None:
            continue
        if _named_source_barrier(idx, prior, call):
            del facts[node_id]
    return facts


_ZERO_INFO_NONZERO = re.compile(
    r"\[exit code:\s*-?(?:[1-9]\d*)\]|\[killed by signal|failed in sandbox"
    r"|Command exited with code (?:[1-9]\d*)", re.IGNORECASE)


def _zero_info_result_failed(result) -> bool:
    """The result itself says the command did not run or did not succeed."""
    if str(getattr(result, "status", "") or "").casefold() in {"error", "failed", "timeout"}:
        return True
    return any(_ZERO_INFO_NONZERO.search(text or "")
               for text in _retry_result_texts(result))


_ZERO_INFO_REPO_STATE = re.compile(
    r"(?<![\w-])git\s+(?:-[Cc]\s+\S+\s+|--no-pager\s+|--no-optional-locks\s+"
    r"|--git-dir(?:=\S+|\s+\S+)\s+|--work-tree(?:=\S+|\s+\S+)\s+)*"
    r"(?:status|diff|log|show|branch)\b",
    re.I,
)


def _zero_info_action_command(node) -> str:
    keys = node.entity_keys or {}
    command = keys.get("action_command")
    if isinstance(command, str) and command.strip():
        return command
    detail = keys.get("action_detail")
    if isinstance(detail, str) and detail.strip():
        try:
            payload = json.loads(detail)
        except (TypeError, ValueError):
            return detail
        if isinstance(payload, dict):
            for key in ("CommandLine", "command", "cmd"):
                value = payload.get(key)
                if isinstance(value, str) and value.strip():
                    return value
    return ""


def _zero_info_node_cwd(node) -> str:
    keys = node.entity_keys or {}
    for key in ("cwd", "Cwd"):
        value = keys.get(key)
        if isinstance(value, str) and value.strip():
            return value.replace("\\", "/").rstrip("/")
    detail = keys.get("action_detail")
    if isinstance(detail, str) and detail.strip():
        try:
            payload = json.loads(detail)
        except (TypeError, ValueError):
            payload = None
        if isinstance(payload, dict):
            for key in ("Cwd", "cwd", "workdir"):
                value = payload.get(key)
                if isinstance(value, str) and value.strip():
                    return value.replace("\\", "/").rstrip("/")
    return ""


def _zero_info_git_roots(command: str, node) -> list[str]:
    roots = []
    for match in re.finditer(r"(?<![\w-])git\s+-C\s+(?:'([^']+)'|\"([^\"]+)\"|([^\s;&|]+))", command, re.I):
        root = next((item for item in match.groups() if item), "")
        if root:
            roots.append(root.replace("\\", "/").rstrip("/"))
    if roots:
        return list(dict.fromkeys(roots))
    cwd = _zero_info_node_cwd(node)
    return [cwd] if cwd else []


def _zero_info_paths_overlap(paths, roots) -> bool:
    def norm(value):
        return str(value or "").replace("\\", "/").rstrip("/").casefold()
    normalized = [norm(path) for path in paths if path]
    for root in roots:
        root_norm = norm(root)
        if not root_norm:
            return True
        for path in normalized:
            if path == root_norm or path.startswith(root_norm + "/") or root_norm.startswith(path + "/"):
                return True
    return False


def _zero_info_write_paths(node) -> list[str]:
    keys = node.entity_keys or {}
    values = []
    direct = keys.get("file_path") or keys.get("path") or keys.get("notebook_path")
    if isinstance(direct, str) and direct:
        values.append(direct)
    detail = keys.get("action_detail")
    if isinstance(detail, str) and detail.strip():
        try:
            payload = json.loads(detail)
        except (TypeError, ValueError):
            payload = None
        if isinstance(payload, dict):
            for key in ("file_path", "filePath", "path", "notebook_path", "AbsolutePath"):
                value = payload.get(key)
                if isinstance(value, str) and value:
                    values.append(value)
    for field in ("write_paths", "evidence_write_paths"):
        try:
            parsed = json.loads(keys.get(field) or "[]")
        except (TypeError, ValueError):
            parsed = []
        if isinstance(parsed, list):
            values.extend(str(item) for item in parsed if item)
    return list(dict.fromkeys(values))


def _zero_info_shell_read_only(command: str) -> bool:
    if not command:
        return False
    from src.engine.semantics.shell_words import command_effect  # noqa: PLC0415
    if re.search(r"(?:^|[\s;&|])git\s+(?:add|commit|rm|mv|tag|push|fetch|checkout|reset|restore|stash|merge|rebase|pull|switch|clean|apply|cherry-pick|revert|init|worktree|submodule\s+update)\b", command, re.I):
        return False
    return command_effect(command) in {"read_only", "check"}


def _zero_info_repo_state_invalidated(graph, idx, prior_call_id: str | None, current_call_id: str | None) -> bool:
    if not prior_call_id or not current_call_id:
        return False
    calls = {
        str((node.entity_keys or {}).get("call_id") or ""): node
        for node in idx.nodes_of_kind("tool_execution")
        if (node.entity_keys or {}).get("call_id")
    }
    prior = calls.get(str(prior_call_id))
    current = calls.get(str(current_call_id))
    if prior is None or current is None:
        return False
    command = _zero_info_action_command(current)
    if not _ZERO_INFO_REPO_STATE.search(command):
        return False
    current_roots = _zero_info_git_roots(command, current)
    short_status = bool(re.search(r"(?<![\w-])git\b[^;&|]*\bstatus\b[^;&|]*(?:--short\b|-s\b|--porcelain\b)", command, re.I))
    lifecycles = idx.lifecycles()
    prior_results = [
        member.when_start
        for member in lifecycles.get((str(prior.session_id or ""), _tool_use_id(prior)), ())
        if member.kind == "tool_result" and member.status == "completed"
    ]
    start = max(prior_results, default=prior.when_start)
    for middle in idx.nodes_between(start, current.when_start):
        if middle.node_id in {prior.node_id, current.node_id} or middle.kind != "tool_execution":
            continue
        if str(middle.session_id or "") != str(current.session_id or ""):
            continue
        keys = middle.entity_keys or {}
        operation = str(keys.get("operation") or "").casefold()
        evidence_change = keys.get("evidence_change")
        write_like = (evidence_change in {"files", "unknown"}
                      or operation in {"file_write", "file_edit", "patch", "notebook_edit"})
        if not write_like:
            continue
        middle_command = _zero_info_action_command(middle)
        if evidence_change == "unknown" and _zero_info_shell_read_only(middle_command):
            continue
        if (evidence_change == "unknown" and short_status
                and re.search(r"(?:^|[\s;&|])git\s+(?:-[Cc]\s+\S+\s+)*fetch\b", middle_command, re.I)):
            from src.engine.detection.redundancy import fixes_1126d  # noqa: PLC0415
            if not any(fixes_1126d._git_fetch_touches_local_path(middle_command, root)
                       for root in (current_roots or [""])):
                continue
        if operation in {"file_write", "file_edit", "patch", "notebook_edit"}:
            paths = _zero_info_write_paths(middle)
            if current_roots and paths and not _zero_info_paths_overlap(paths, current_roots):
                continue
            return True
        if current_roots:
            middle_cwd = _zero_info_node_cwd(middle)
            mentions_root = any(root and root in middle_command for root in current_roots)
            cwd_in_root = bool(middle_cwd) and _zero_info_paths_overlap([middle_cwd], current_roots)
            if middle_cwd and not mentions_root and not cwd_in_root:
                continue
            if not middle_cwd and middle_command and not mentions_root:
                if not re.search(r"(?:^|[\s;&|])git\s+(?:add|commit|rm|mv|checkout|reset|restore|merge|rebase|pull|switch|clean|apply|cherry-pick|revert)\b", middle_command, re.I):
                    continue
        return True
    return False


def _detect_zero_info_repeat(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """Flag the third and later identical successful read-only or check command results.

    This detector intentionally does not require or create feedback edges.
    Every ineligible result breaks a run, while prompts, compaction, and
    observable file mutations are indexed as global barriers for the session.
    Writes rejected by the tool before execution change nothing, so they
    neither break a run nor count as file mutations.
    The empty MCP allowlist is explicit so matching external responses never
    becomes a world-state claim by accident.
    """
    if idx is None:
        idx = GraphIndex(graph)
    facts: dict[str, RedundancyVerdict] = {}
    if graph.facts is not None:
        for call in idx.nodes_of_kind("tool_execution"):
            if not _has_evidence_protocol(call):
                continue
            # newh-1129: a command that failed (nonzero exit / killed) did not
            # return the same observation as the earlier compound call; it is
            # a failed first try, not a repeat (DSH m0028 Get-Location exit
            # 3221225794 with no output; label 0).
            if _is_domestic(call) and any(
                    _zero_info_result_failed(result) for result in idx.results_for(call)):
                continue
            keys = call.entity_keys or {}
            if keys.get("evidence_observation") == "read_only_command":
                proof = graph.facts.repeated_command_view(keys.get("call_id"))
                if proof is None and settings.enabled("RQ1_A1_CONST_QUERY"):
                    const = graph.facts.constant_query_prior(keys.get("call_id"))
                    if (const is not None
                            and not _repeat_suppressed(
                                graph.facts, const['call_id'], keys.get('call_id'))):
                        facts[call.node_id] = RedundancyVerdict(
                            verdict="REDUNDANT", redundant_node_ids=[call.node_id],
                            category="idle_loop", kind=kinds.ZERO_INFO_REPEAT,
                            rationale=(f"structural: zero_info_repeat — constant query repeats "
                                       f"{const['call_id']!r}; no mutable source, a prior "
                                       f"success is the whole observation"),
                        )
                        continue
                if (proof is not None
                        and not _repeat_suppressed(graph.facts, proof['call_id'], keys.get('call_id'))
                        and not _zero_info_repo_state_invalidated(graph, idx, proof['call_id'], keys.get('call_id'))
                        and not any(_query_result_in_progress(result) for result in idx.results_for(call))):
                    facts[call.node_id] = RedundancyVerdict(
                        verdict="REDUNDANT", redundant_node_ids=[call.node_id],
                        category="idle_loop", kind=kinds.ZERO_INFO_REPEAT,
                        rationale=(f"structural: zero_info_repeat — bounded command view covered by "
                                   f"{proof['call_id']!r}; complete visible prefix/suffix, "
                                   f"events {proof['result_events']} -> {proof['current_result_events']}"),
                    )
                    continue
            elif keys.get("evidence_observation") != "check_command":
                proof = (graph.facts.repeated_command_view(keys.get("call_id"))
                         if keys.get("evidence_observation") == "file_read"
                         else None)
                if (proof is not None
                        and not _repeat_suppressed(graph.facts, proof['call_id'], keys.get('call_id'))
                        and not _zero_info_repo_state_invalidated(graph, idx, proof['call_id'], keys.get('call_id'))
                        and not any(_query_result_in_progress(result) for result in idx.results_for(call))):
                    facts[call.node_id] = RedundancyVerdict(
                        verdict="REDUNDANT", redundant_node_ids=[call.node_id],
                        category="idle_loop", kind=kinds.ZERO_INFO_REPEAT,
                        rationale=(f"structural: zero_info_repeat — bounded command view covered by "
                                   f"{proof['call_id']!r}; complete visible prefix/suffix, "
                                   f"events {proof['result_events']} -> {proof['current_result_events']}"),
                    )
                    continue
            else:
                proof = graph.facts.repeated_check(keys.get("call_id"))
                if (proof is not None
                        and not _repeat_suppressed(graph.facts, proof['call_id'], keys.get('call_id'))
                        and not _zero_info_repo_state_invalidated(graph, idx, proof['call_id'], keys.get('call_id'))):
                    if proof.get("receipt_only"):
                        rationale = ("structural: zero_info_repeat — completed check receipt "
                                     f"repeats {proof['call_id']!r}; both results are the IDE "
                                     "completion receipt with no terminal output "
                                     f"(toolCallResult null) and nothing changed between; "
                                     f"result events {proof['result_events']!r} -> "
                                     f"{proof['current_result_events']!r}")
                    else:
                        rationale = ("structural: zero_info_repeat — completed check repeats "
                                     f"{proof['call_id']!r} with the same outcome; "
                                     f"result events {proof['result_events']!r} -> "
                                     f"{proof['current_result_events']!r}; only explicit elapsed time ignored")
                    facts[call.node_id] = RedundancyVerdict(
                        verdict="REDUNDANT", redundant_node_ids=[call.node_id],
                        category="idle_loop", kind=kinds.ZERO_INFO_REPEAT,
                        rationale=rationale,
                    )
                continue
            covered = graph.facts.covered_command_observation(keys.get("call_id"))
            if (covered is not None
                    and not _repeat_suppressed(graph.facts, covered['call_id'], keys.get('call_id'))
                    and not _zero_info_repo_state_invalidated(graph, idx, covered['call_id'], keys.get('call_id'))):
                facts[call.node_id] = RedundancyVerdict(
                    verdict="REDUNDANT", redundant_node_ids=[call.node_id],
                    category="idle_loop", kind=kinds.ZERO_INFO_REPEAT,
                    rationale=(f"structural: zero_info_repeat — read-only output covered by "
                               f"{covered['kind']} observation {covered['call_id']!r}; "
                               f"events {covered['result_events']} -> "
                               f"{covered['current_result_events']}"),
                )
    rejection_times = sorted({node.when_start for node in idx.nodes_of_kind("tool_result")
                              if any(
                                  TOOL_WRITE_VALIDATION_REJECTED.search(text) for text in _retry_result_texts(node))})
    barrier_cache: dict[int, dict[str, list[float]]] = {}
    executions = {(str(node.session_id or ""), _tool_use_id(node)): node
                  for node in idx.nodes_of_kind("tool_execution")}
    valid_by_call = {
        _tool_use_id(node): _valid_observations(node)
        for node in idx.nodes_of_kind("tool_execution")
        if _has_evidence_protocol(node)
    }
    result_hashes_by_call = {
        _tool_use_id(node): (node.entity_keys or {}).get("result_hash")
        for node in idx.nodes_of_kind("tool_result")
        if _tool_use_id(node)
    }
    # RQ1 counts read-only and allowlisted check commands: file reads and
    # searches are judged before execution (A.1's five-line rule).
    read_only_calls = {
        _tool_use_id(node)
        for node in idx.nodes_of_kind("tool_execution")
        if _has_evidence_protocol(node)
        and (node.entity_keys or {}).get("evidence_observation") in {"read_only_command", "check_command"}
    }
    results_by_session: dict[str, list["BehaviorNode"]] = {}
    for node in idx.nodes_of_kind("tool_result"):
        results_by_session.setdefault(str(node.session_id or ""), []).append(node)

    for session_id, results in results_by_session.items():
        ordered = sorted(results, key=lambda node: (node.when_start, node.node_id))

        a3_repeat = settings.enabled("RQ1_A3_READONLY_REPEAT")
        previous_time: float | None = None
        previous_key: tuple[tuple[str, str], str] | None = None
        previous_call: str | None = None
        run_length = 0
        counted_calls: set[str] = set()
        # A3: the second identical successful observation is already redundant;
        # an unrelated read-only call no longer breaks the pair.  Protocol calls
        # use the adapter's valid-observation list, product calls the barrier index.
        last_by_key: dict[tuple, tuple[float, str]] = {}
        previous_result: "BehaviorNode | None" = None

        for node in ordered:
            protocol = _has_evidence_protocol(node)
            call = executions.get((session_id, _tool_use_id(node)))
            if (not protocol and a3_repeat and _a3_result_not_executed(node)):
                continue
            if (not protocol and call is not None
                    and _tool_name(call) in {"Edit", "MultiEdit", "Write", "NotebookEdit"}
                    and any(TOOL_WRITE_VALIDATION_REJECTED.search(text) for text in _retry_result_texts(node))):
                continue
            if protocol:
                call_id = _tool_use_id(node)
                if node.entity_keys.get("call_countable_result") != "true" or call_id in counted_calls:
                    continue
                counted_calls.add(call_id)
                # The run continues only while the previous call is still a
                # valid observation for this call's request (§4.1); the
                # session barrier index is not consulted.
                entries = valid_by_call.get(call_id)
                if not a3_repeat:
                    if previous_call is not None and (
                        entries is None
                        or previous_call not in {entry.get("tool_use_id") for entry in entries}
                    ):
                        previous_key = None
                        run_length = 0
                    previous_call = call_id
            elif previous_time is not None and not a3_repeat:
                cutoff = bisect_left(rejection_times, node.when_start)
                if cutoff not in barrier_cache:
                    barrier_cache[cutoff] = _zero_info_repeat_barrier_times(
                        graph, node.when_start, idx=idx
                    )
                barrier_times = barrier_cache[cutoff].get(session_id, [])
                barrier_index = bisect_left(barrier_times, previous_time)
                if (
                    barrier_index < len(barrier_times)
                    and barrier_times[barrier_index] <= node.when_start
                ):
                    previous_key = None
                    previous_result = None
                    run_length = 0

            if protocol:
                signature = node.entity_keys.get("request_signature")
                result_hash = node.entity_keys.get("result_hash")
                observation = (
                    (("command", signature), result_hash)
                    if call_id in read_only_calls and node.status == "completed"
                    and signature and result_hash
                    else None
                )
            else:
                call_id = _tool_use_id(node)
                if call_id and call_id in counted_calls:
                    continue
                if call_id:
                    counted_calls.add(call_id)
                observation = _zero_info_repeat_observation(node)
            if observation is None:
                previous_key = None
                previous_result = None
                run_length = 0
                previous_time = node.when_start
                continue
            if _query_result_in_progress(node):
                # M4 (P1): the queried object is still running, so the answer
                # can still change; the poll counts neither as an occurrence
                # nor as a continuation of a run.
                previous_key = None
                previous_result = None
                run_length = 0
                previous_time = node.when_start
                continue

            payload_match = False
            prior_result = None
            if a3_repeat:
                if protocol:
                    prior_ids = {
                        str(entry.get("tool_use_id")) for entry in (entries or [])
                    }
                    matched_prior = next(
                        (prior_id for prior_id in sorted(prior_ids)
                         if result_hashes_by_call.get(prior_id) == result_hash),
                        None,
                    )
                    if matched_prior is None and graph.facts is not None and call is not None:
                        matched_prior = next(
                            (prior_id for prior_id in sorted(prior_ids)
                             if (session_id, prior_id) in executions
                             and graph.facts.same_command_result(
                                 executions[(session_id, prior_id)].entity_keys.get("call_id"),
                                 call.entity_keys.get("call_id"))),
                            None,
                        )
                        payload_match = matched_prior is not None
                    repeated = matched_prior is not None
                    if matched_prior is not None:
                        prior_execution = executions.get((session_id, matched_prior))
                        prior_call_id = (prior_execution.entity_keys or {}).get("call_id") if prior_execution else None
                        pending_call_id = (call.entity_keys or {}).get("call_id") if call is not None else None
                        if _repeat_suppressed(graph.facts, prior_call_id, pending_call_id):
                            previous_time = node.when_start
                            continue
                else:
                    prior = last_by_key.get(observation)
                    repeated = False
                    if prior is not None:
                        cutoff = bisect_left(rejection_times, node.when_start)
                        if cutoff not in barrier_cache:
                            barrier_cache[cutoff] = _zero_info_repeat_barrier_times(
                                graph, node.when_start, idx=idx)
                        barrier_times = barrier_cache[cutoff].get(session_id, [])
                        barrier_index = bisect_left(barrier_times, prior[0])
                        repeated = not (
                            barrier_index < len(barrier_times)
                            and barrier_times[barrier_index] <= node.when_start
                        )
                    if repeated:
                        prior_result = graph.nodes.get(prior[1])
                        prior_execution = (
                            executions.get((session_id, _tool_use_id(prior_result)))
                            if prior_result is not None else None)
                        prior_call_id = (prior_execution.entity_keys or {}).get("call_id") if prior_execution else None
                        pending_call_id = (call.entity_keys or {}).get("call_id") if call is not None else None
                        if _repeat_suppressed(graph.facts, prior_call_id, pending_call_id):
                            repeated = False
                    last_by_key[observation] = (node.when_start, node.node_id)
                previous_time = node.when_start
                if not repeated:
                    continue
                run_length = 2
            else:
                if previous_key == observation:
                    run_length += 1
                else:
                    previous_key = observation
                    run_length = 1
                prior_result = previous_result
                previous_result = node
                previous_time = node.when_start

                if run_length < _ZERO_INFO_REPEAT_MIN_OCCURRENCES:
                    continue
                prior_execution = (
                    executions.get((session_id, _tool_use_id(prior_result)))
                    if prior_result is not None else None)
                prior_call_id = (prior_execution.entity_keys or {}).get("call_id") if prior_execution else None
                pending_call_id = (call.entity_keys or {}).get("call_id") if call is not None else None
                if _repeat_suppressed(graph.facts, prior_call_id, pending_call_id):
                    continue
            facts[node.node_id] = RedundancyVerdict(
                verdict="REDUNDANT",
                redundant_node_ids=[node.node_id],
                category="idle_loop",
                kind=kinds.ZERO_INFO_REPEAT,
                rationale=(
                    "structural: zero_info_repeat — successful file-domain "
                    f"action {observation[0][0]!r} with stable identity repeated "
                    f"{run_length} times and "
                    + ("equal complete payload after transport headers" if payload_match else "identical result_hash")
                ),
            )

    facts.update(_a3_not_executed_readonly_repeats(graph, idx=idx))
    if graph.facts is not None:
        facts.update(_nomatch_filter_repeat(graph, idx=idx))
        facts.update(_native_diagnostic_repeat(graph, idx=idx))
    from src.engine.detection.redundancy import fixes_1126d  # noqa: PLC0415

    facts.update(fixes_1126d.zero_info_repeat_extra(graph, idx))
    facts = fixes_1126d.ide_receipt_filter(graph, facts)
    facts = _zero_info_named_source_filter(graph, facts, idx)
    # attr168-1128 first segment: shared nexus-claims state is a live watch (N5).
    return fixes_1126d.shared_claims_read_filter(graph, facts, idx)


_NOMATCH_EXIT1 = re.compile(r"Process exited with code 1\b")
_NOMATCH_UNSUPPORTED = re.compile(r"\(\?|\\p|\\P|\[\[:")


def _nomatch_filter_repeat(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """A ``BASE | grep PATTERN`` exiting 1 with empty output is already decided
    by an earlier complete ``BASE`` listing that provably contained no match.

    fix1126-g N3-2: the filter call may be written ``... | rg PAT || true``
    (exit 0, empty body) and may not be a visible read-only item; the earlier
    complete listing is then looked up among the session's execution nodes.
    """
    from src.engine.modeling.graph.facts import _command_text  # noqa: PLC0415
    from src.engine.semantics.command_views import pipeline_base_text  # noqa: PLC0415
    from src.engine.detection.redundancy.result_comparison import result_body  # noqa: PLC0415
    from src.engine.semantics.results import _TRUNCATION  # noqa: PLC0415

    facts: dict[str, RedundancyVerdict] = {}
    facts_owner = graph.facts
    if idx is None:
        idx = GraphIndex(graph)
    for node in idx.nodes_of_kind("tool_execution"):
        keys = node.entity_keys or {}
        call_id = keys.get("call_id")
        if not call_id or call_id not in facts_owner.adapted:
            continue
        own = facts_owner._visible.get(call_id)
        own_time = facts_owner.request_at(call_id) or node.when_start
        if own is not None and own.evidence.observation not in (None, "read_only_command"):
            continue
        command = _command_text(facts_owner.adapted[call_id]) or ""
        base = pipeline_base_text(command)
        if not base or base == command:
            continue
        tail_text = command[len(base):].lstrip().removeprefix("|").strip()
        tail_text = re.split(r"\s*(?:\|\||&&|;)\s*", tail_text, maxsplit=1)[0]
        try:
            tail = shlex.split(tail_text)
        except ValueError:
            continue
        if (len(tail) != 2 or tail[0] not in {"rg", "grep"}
                or tail[1].startswith("-")
                or _NOMATCH_UNSUPPORTED.search(tail[1])):
            continue
        try:
            pattern = re.compile(tail[1])
        except re.error:
            continue
        results = facts_owner.results_of(call_id)
        state = facts_owner.call_state(call_id)
        if (not results or state is None or state.background
                or state.status not in {"success", "error"}):
            continue
        exit_ok = ("|| true" in command) or state.status == "error"
        if any(event.result_status != "complete"
                or result_body(event.content or "").strip()
                or (not _NOMATCH_EXIT1.search(event.content or "") and not exit_ok)
                for _, event in results):
            continue
        prior_calls = sorted(
            (other for other in idx.nodes_of_kind("tool_execution")
             if other.when_start < node.when_start
             and str(other.session_id or "") == str(node.session_id or "")),
            key=lambda other: (other.when_start, other.node_id), reverse=True)
        for prior in prior_calls:
            prior_call_id = (prior.entity_keys or {}).get("call_id")
            if not prior_call_id or prior_call_id not in facts_owner.adapted:
                continue
            prior_command = _command_text(facts_owner.adapted[prior_call_id]) or ""
            prior_base = pipeline_base_text(prior_command) or prior_command
            if prior_base != base:
                continue
            prior_state = facts_owner.call_state(prior_call_id, own_time)
            prior_results = facts_owner.results_of(prior_call_id, own_time)
            if (prior_state is None or prior_state.status != "success"
                    or prior_state.background or prior_state.execution_ended_at is None
                    or not prior_results):
                continue
            if any(event.result_status != "complete"
                    or _TRUNCATION.search(event.content or "")
                    for _, event in prior_results):
                continue
            body = "\n".join(result_body(event.content or "") for _, event in prior_results)
            if any(pattern.search(line) for line in body.splitlines()):
                continue
            if any(prior.when_start < event.position < own_time
                    for event in facts_owner.run_events.events(
                        ["full_compaction", "partial_compaction", "user_message"],
                        own_time)):
                continue
            # fix1126-g N3-2: only a recorded file write invalidates the earlier
            # listing.  An "unknown" change marker is a shell command that may
            # have written nothing (a sibling find/ls listing is not a change);
            # treating it as a barrier loses the m0154 target.
            if any(prior.when_start < item.request_at < own_time
                    and item.evidence.change == "files"
                    and (facts_owner.call_state(item.call_id, own_time) is None
                         or facts_owner.call_state(item.call_id, own_time).status != "error")
                    for item in facts_owner._visible.values()):
                continue
            facts[node.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[node.node_id],
                category="idle_loop", kind=kinds.ZERO_INFO_REPEAT,
                rationale=("structural: complete earlier listing proves the recorded "
                           f"no-match filter; prior {prior_call_id}"),
            )
            break
    return facts


_NATIVE_DIAGNOSTIC_TOOLS = frozenset({"read_lints", "copilot_getErrors"})


def _native_diagnostic_receipt(facts, call_id: str, before=None) -> str | None:
    """The complete explicit no-error receipt of a native diagnostic call."""
    results = facts.results_of(call_id, before)
    if len(results) != 1:
        return None
    event = results[0][1]
    content = event.content or ""
    if event.result_status != "complete":
        return None
    if "No lint errors found" in content:
        return content.strip()
    if "未发现问题" in content and "Status: **completed**" in content:
        return content.strip()
    return None


def _diagnostic_targets(receipt: str) -> set[str]:
    """Files a native diagnostic receipt says it checked."""
    names = {match[1] for match in re.finditer(r"`([^`\n]+)`", receipt)}
    names.update(match[0] for match in re.finditer(
        r"(?<![\w./\\-])[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+", receipt))
    return {name for name in names if name}


def _visible_names_target(facts, item, targets: set[str]) -> bool:
    """Whether a visible call read/wrote one of the diagnosed files (casebook N2)."""
    from src.engine.modeling.observation.evidence import may_be_same_file

    return any(may_be_same_file(candidate, target)
               for candidate in item.paths for target in targets)


def _native_diagnostic_repeat(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """Identical native diagnostic request + identical complete no-error receipt."""
    facts: dict[str, RedundancyVerdict] = {}
    facts_owner = graph.facts
    if idx is None:
        idx = GraphIndex(graph)
    for node in idx.nodes_of_kind("tool_execution"):
        keys = node.entity_keys or {}
        call_id = keys.get("call_id")
        own = facts_owner._visible.get(call_id) if call_id else None
        if own is None or keys.get("tool_name") not in _NATIVE_DIAGNOSTIC_TOOLS:
            continue
        current = _native_diagnostic_receipt(facts_owner, call_id)
        if current is None:
            continue
        adapted_own = facts_owner.adapted[call_id]
        for prior in sorted(facts_owner._visible.values(),
                            key=lambda item: item.request_at, reverse=True):
            adapted_prior = facts_owner.adapted[prior.call_id]
            if (prior.request_at >= own.request_at
                    or adapted_prior.tool_action.tool_name != adapted_own.tool_action.tool_name
                    or adapted_prior.parameters != adapted_own.parameters):
                continue
            if _native_diagnostic_receipt(facts_owner, prior.call_id, own.request_at) != current:
                continue
            if any(prior.request_at < event.position < own.request_at
                    for event in facts_owner.run_events.events(
                        ["user_message", "full_compaction", "partial_compaction"],
                        own.request_at)):
                continue
            targets = _diagnostic_targets(current)
            if any(prior.request_at < item.request_at < own.request_at
                    and (item.evidence.change != "none"
                         or _visible_names_target(facts_owner, item, targets))
                    for item in facts_owner._visible.values()):
                # A write, or a command/read naming the diagnosed file, ends
                # the observation: even a read-only command invalidates
                # (definition line 3; casebook N2).
                continue
            facts[node.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[node.node_id],
                category="idle_loop", kind=kinds.ZERO_INFO_REPEAT,
                rationale=("structural: identical native diagnostic request and complete "
                           f"no-error receipt; prior {prior.call_id}"),
            )
            break
    return facts


_EVIDENCE_PROTOCOL = "rq1-v1"
# Re-reads of this many lines or fewer are not A.1 redundancy.
_A1_MIN_LINES = 5


def _has_evidence_protocol(node: "BehaviorNode") -> bool:
    return (node.entity_keys or {}).get("evidence_protocol") == _EVIDENCE_PROTOCOL


def _valid_observations(node: "BehaviorNode") -> list[dict] | None:
    """The adapter's evidence list on a protocol call node; ``None`` = not judged."""
    raw = (node.entity_keys or {}).get("evidence_valid_observations")
    if not isinstance(raw, str):
        return None
    try:
        entries = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return [entry for entry in entries if isinstance(entry, dict)] if isinstance(entries, list) else None


_PAGE_MARK = "pages"
_PAGE_OFFSET = 10**12
"""PDF pages live in their own numeric domain; a line range can never cover them."""


def _span(value: object) -> tuple[float, float] | None:
    """``[start, end|null]`` or ``["pages", first, last]`` as a half-open span."""
    if isinstance(value, list) and len(value) == 3 and value[0] == _PAGE_MARK:
        first, last = value[1], value[2]
        if isinstance(first, int) and isinstance(last, int):
            return float(_PAGE_OFFSET + first), float(_PAGE_OFFSET + last)
        return None
    if not isinstance(value, list) or len(value) != 2 or not isinstance(value[0], int):
        return None
    end = value[1]
    if end is None:
        return float(value[0]), float("inf")
    return (float(value[0]), float(end) + 1) if isinstance(end, int) else None


_PI_SED_RANGE = re.compile(r"\bsed\s+-n\s*'?(\d+)\s*,\s*(\d+)\s*p'?\s+([^\s;|&]+)")
_PI_HEAD_RANGE = re.compile(r"\bhead\s+-n\s*(\d+)\s+([^\s;|&]+)")
_PI_NATIVE_RANGE = re.compile(r"\(verbatim, lines (\d+)-(\d+) of \d+ total")
_PI_READ_WINDOW = re.compile(r'"offset"\s*:\s*(\d+)\s*,\s*"limit"\s*:\s*(\d+)')
_PI_READ_CMD = re.compile(
    r"(?:^|[;&|]\s*)(?:cat|sed\s+-n|head|tail|nl|grep|rg|less|bat)\b")


def _is_pi_node(node: "BehaviorNode") -> bool:
    """Pi records carry the source family on every node (specific fix, to generalise)."""
    return (node.entity_keys or {}).get("source_family") == "pi"


def _pi_result_text(node: "BehaviorNode", idx: "GraphIndex") -> str:
    """The longest result body recorded for a Pi call, transport prefix removed."""
    best = ""
    for result in idx.results_for(node):
        text = (result.what or "").removeprefix("tool result: ")
        excerpt = (result.entity_keys or {}).get("result_excerpt") or ""
        if len(excerpt) > len(text):
            text = excerpt
        if len(text) > len(best):
            best = text
    return best


def _pi_requested_ranges(node: "BehaviorNode") -> list[tuple[str, int, int]]:
    """(path, start, end) a Pi call asked for, or [] when the form is unknown.

    Pi's shell adapter records a shell range read as the whole file, so the
    request has to be read from the command itself; a native read window is
    the fallback.  Specific fix for the Pi record form, to generalise.
    """
    keys = node.entity_keys or {}
    command = keys.get("action_command") or ""
    raw = keys.get("action_arguments") or keys.get("arguments") or ""
    out: list[tuple[str, int, int]] = []
    for match in _PI_SED_RANGE.finditer(command):
        start, end, path = int(match.group(1)), int(match.group(2)), match.group(3)
        if start <= end:
            out.append((path, start, end))
    for match in _PI_HEAD_RANGE.finditer(command):
        out.append((match.group(2), 1, int(match.group(1))))
    if not out:
        for match in _PI_READ_WINDOW.finditer(raw if isinstance(raw, str) else ""):
            offset, limit = int(match.group(1)), int(match.group(2))
            out.append(("", offset, offset + limit - 1))
    return out


def _pi_effective_ranges(
    prior: "BehaviorNode", idx: "GraphIndex",
) -> tuple[list[tuple[str, int, int]], bool]:
    """(ranges the prior call actually returned, was the result truncated)."""
    text = _pi_result_text(prior, idx)
    truncated = "ctx_search(" in text and "searches the whole output" in text
    match = _PI_NATIVE_RANGE.search(text)
    if match:
        return [("", int(match.group(1)), int(match.group(2)))], truncated
    return _pi_requested_ranges(prior), truncated


def _pi_ranges_cover(
    prior_ranges: list[tuple[str, int, int]], prior_truncated: bool,
    current_ranges: list[tuple[str, int, int]],
) -> bool | None:
    """Whether the prior result covers the current request; None = not judged."""
    if not current_ranges:
        return None
    if not prior_ranges:
        return False
    for _path, start, end in current_ranges:
        if prior_truncated:
            ok = any(p_start == start and p_end == end
                     for _p_path, p_start, p_end in prior_ranges)
        else:
            ok = any(p_start <= start and end <= p_end
                     for _p_path, p_start, p_end in prior_ranges)
        if not ok:
            return False
    return True


def _pi_protocol_cover_ok(
    node: "BehaviorNode", prior: "BehaviorNode", idx: "GraphIndex",
) -> bool:
    """P2-1: a Pi shell read covers only the lines its own command returned.

    The Pi adapter records every shell range read as a whole-file observation,
    and a long output is only an excerpt behind a ``ctx_search`` handle.  Use
    the command's own range and the native read header instead.
    """
    prior_ranges, truncated = _pi_effective_ranges(prior, idx)
    return _pi_ranges_cover(prior_ranges, truncated, _pi_requested_ranges(node)) is not False


def _pi_same_path(first: str | None, second: str | None) -> bool:
    if not first or not second:
        return False
    from src.engine.modeling.observation.evidence import may_be_same_file  # noqa: PLC0415

    left = str(first).replace("\\", "/").rstrip("/").casefold()
    right = str(second).replace("\\", "/").rstrip("/").casefold()
    return left == right or bool(may_be_same_file(left, right))


def _pi_names_path(command: str, path: str) -> bool:
    if not isinstance(command, str) or not command or not path:
        return False
    norm_command = command.replace("\\", "/")
    norm_path = path.replace("\\", "/").rstrip("/")
    if norm_path in norm_command:
        return True
    parts = [part for part in norm_path.split("/") if part]
    for count in (2, 3):
        if len(parts) >= count:
            suffix = "/".join(parts[-count:])
            if len(suffix) >= 12 and suffix in norm_command:
                return True
    return False


def _pi_read_like(node: "BehaviorNode", path: str, idx: "GraphIndex") -> bool:
    """A prior Pi call that showed the edited file: read, print, or successful write."""
    keys = node.entity_keys or {}
    if keys.get("evidence_observation") == "file_read":
        own_path = _normalized_file_path(node)
        return bool(own_path and _pi_same_path(own_path, path))
    from src.engine.detection.redundancy import fixes_1126d as _fixes  # noqa: PLC0415

    if _fixes._is_write_like(node):
        writes = [write for write in _d1_writes(node) if write[0]]
        return bool(writes) and all(_pi_same_path(write[0], path) for write in writes)
    command = keys.get("action_command")
    return bool(isinstance(command, str) and command and _PI_READ_CMD.search(command)
                and _pi_names_path(command, path))


def _pi_real_access_before(node: "BehaviorNode", idx: "GraphIndex") -> bool:
    """P2-2: some earlier Pi call targeting the same path actually showed it."""
    path = _normalized_file_path(node)
    if not path:
        return False
    own_batch = (node.entity_keys or {}).get("agent_message_unit")
    for other in idx.nodes_of_kind("tool_execution"):
        if other.node_id == node.node_id:
            continue
        same_batch = bool(
            own_batch and own_batch == (other.entity_keys or {}).get("agent_message_unit"))
        if other.when_start > node.when_start and not same_batch:
            continue
        if not _pi_read_like(other, path, idx):
            continue
        if any((result.what or "").strip() for result in idx.results_for(other)):
            return True
    return False


def _protocol_read_cover(raw_request: object, entries: list[dict], *, extents: dict | None = None,
                         request_segments: list | None = None) -> str | None:
    """The latest valid observation covering every requested file, else ``None``.

    Each requested file's range must lie in the union of the proven ranges
    the valid observations give for that same file. A request is never judged
    when every file asks for at most five lines (expansion 2.0 A.1); Rule ① and
    repetition_read both go through here.
    """
    try:
        request = json.loads(raw_request) if isinstance(raw_request, str) else None
    except (TypeError, ValueError):
        return None
    if not isinstance(request, dict) or not request:
        return None
    extents = extents or {}
    for path, extent in extents.items():
        if path in request and extent.get("total_lines") is not None:
            request[path] = extent["range"]
    spans = [(path, _span(wanted)) for path, wanted in
             (request_segments if request_segments is not None else request.items())]
    if any(span is None for _, span in spans):
        return None
    if (all(span[1] - span[0] <= _A1_MIN_LINES for _, span in spans)
            and not any(extents.get(path, {}).get("whole_file") is True for path, _ in spans)):
        return None
    from src.engine.modeling.observation.evidence import may_be_same_file  # noqa: PLC0415

    cover: str | None = None
    for path, span in spans:
        proven = [
            (*found, str(entry.get("tool_use_id")))
            for entry in entries
            if isinstance(entry.get("ranges"), dict)
            for known_path, known_span in entry.get("range_segments", list(entry["ranges"].items()))
            if may_be_same_file(known_path, path) and (found := _span(known_span)) is not None
        ]
        if not proven or not _interval_covered(span[0], span[1], [(a, b) for a, b, _ in proven]):
            return None
        cover = cover or _most_recent_covering(span[0], proven)
    return cover


def _empty_receipt_can_prove_read_coverage(receipt) -> bool:
    """Whether a native empty-body receipt can prove the same request repeated.

    The receipt still does not prove any returned file content.  It is usable
    only as an exact successful-request receipt: the caller must compare its
    request signature with an earlier native receipt rather than treating its
    requested range as content coverage.
    """
    return bool(isinstance(receipt, dict) and receipt.get("signature") and receipt.get("observation"))


def _json_file_paths(value: object) -> list[str]:
    try:
        payload = json.loads(value) if isinstance(value, str) else value
    except (TypeError, ValueError):
        return []
    if isinstance(payload, dict):
        return [str(path).replace("\\", "/") for path in payload]
    if isinstance(payload, list):
        return [str(path).replace("\\", "/") for path in payload if isinstance(path, str)]
    return []


def _tool_file_path(node: "BehaviorNode") -> str | None:
    keys = node.entity_keys or {}
    direct = keys.get("file_path") or keys.get("notebook_path")
    if isinstance(direct, str) and direct:
        return direct.replace("\\", "/")
    raw = keys.get("action_detail")
    try:
        payload = json.loads(raw) if isinstance(raw, str) else {}
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    for key in ("file_path", "filePath", "notebook_path", "path"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value.replace("\\", "/")
    return None


def _read_node_file_paths(node: "BehaviorNode") -> list[str]:
    keys = node.entity_keys or {}
    paths = _json_file_paths(keys.get("evidence_read_paths"))
    paths.extend(_json_file_paths(keys.get("evidence_request_ranges")))
    direct = _tool_file_path(node)
    if direct:
        paths.append(direct)
    return list(dict.fromkeys(paths))


_ATTACHED_MEDIA_RECEIPT = re.compile(r"\A\s*\[Attached\s+(?:image|audio|video|application)/", re.IGNORECASE)


def _attached_media_read(node: "BehaviorNode", *, idx: "GraphIndex") -> bool:
    return any(
        _ATTACHED_MEDIA_RECEIPT.search(text)
        for result in idx.results_for(node)
        for text in _retry_result_texts(result)
    )


def _native_read_establishes_write_contract(
    node: "BehaviorNode", *, idx: "GraphIndex",
) -> bool:
    """First native read after a same-file write was rejected for missing Read state."""
    if node.kind != "tool_execution" or (node.entity_keys or {}).get("evidence_observation") != "file_read":
        return False
    paths = _read_node_file_paths(node)
    if not paths:
        return False
    from src.engine.modeling.observation.evidence import may_be_same_file  # noqa: PLC0415

    session = str(node.session_id or "")
    latest_refusal: tuple[float, str] | None = None
    for write in idx.nodes_of_kind("tool_execution"):
        if write is node or write.when_start >= node.when_start:
            continue
        if str(write.session_id or "") != session or _tool_name(write) not in _WRITE_TOOLS:
            continue
        write_path = _tool_file_path(write)
        if not write_path or not any(may_be_same_file(write_path, path) for path in paths):
            continue
        for result in idx.results_for(write):
            if result.when_start >= node.when_start:
                continue
            if any(TOOL_WRITE_READ_REQUIRED.search(text) for text in _retry_result_texts(result)):
                if latest_refusal is None or result.when_start > latest_refusal[0]:
                    latest_refusal = (result.when_start, write_path)
    if latest_refusal is None:
        return False
    refusal_at, refused_path = latest_refusal
    for other in idx.nodes_of_kind("tool_execution"):
        if other is node or other.when_start <= refusal_at or other.when_start >= node.when_start:
            continue
        if str(other.session_id or "") != session:
            continue
        if (other.entity_keys or {}).get("evidence_observation") != "file_read":
            continue
        if any(may_be_same_file(refused_path, path) for path in _read_node_file_paths(other)):
            return False
    return True


_AUTOFIX_COMMAND = re.compile(r"(?:\A|\s)--fix(?:\s|=|\Z)")


def _autofix_command_text(node: "BehaviorNode") -> bool:
    keys = node.entity_keys or {}
    return bool(_AUTOFIX_COMMAND.search(str(keys.get("action_command") or keys.get("action_detail") or "")))


def _autofix_rewrite_between(first: "BehaviorNode", second: "BehaviorNode", *, idx: "GraphIndex") -> bool:
    for node in idx.nodes_between(first.when_start, second.when_start):
        if node.kind != "tool_execution":
            continue
        keys = node.entity_keys or {}
        if keys.get("evidence_change", "unknown") == "unknown" and _autofix_command_text(node):
            return True
    return False


def _receipt_ranges_cover(current: dict, prior: dict) -> bool:
    from src.engine.modeling.observation.evidence import may_be_same_file  # noqa: PLC0415

    current_ranges = current.get("ranges") if isinstance(current, dict) else None
    prior_ranges = prior.get("ranges") if isinstance(prior, dict) else None
    if not isinstance(current_ranges, dict) or not isinstance(prior_ranges, dict):
        return False
    for path, wanted in current_ranges.items():
        span = _span(wanted)
        if span is None:
            return False
        proven = [
            found for known_path, known_span in prior_ranges.items()
            if may_be_same_file(str(known_path), str(path)) and (found := _span(known_span)) is not None
        ]
        if not proven or not _interval_covered(span[0], span[1], proven):
            return False
    return bool(current_ranges)


def _protocol_repetition_reads(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """Evidence-protocol reads: covered only by the adapter's valid observations.

    No invalidation is inferred here; the list already excludes every
    observation a write, unknown change, prompt or compaction may have
    affected. A read without a proven range covers nothing, and there is no
    fallback to a default read size.
    """
    if idx is None:
        idx = GraphIndex(graph)
    executions = idx.executions_by_tool_use_id()
    facts: dict[str, RedundancyVerdict] = {}
    for node in idx.all_nodes():
        keys = node.entity_keys or {}
        if node.kind != "tool_execution" or not _has_evidence_protocol(node):
            continue
        observation = keys.get("evidence_observation")
        if observation == "file_read" and (
            _native_read_establishes_write_contract(node, idx=idx)
            or _attached_media_read(node, idx=idx)
        ):
            continue
        if observation == "file_read" and graph.facts is not None:
            from src.engine.semantics.python_reads import python_read_ranges, python_read_output
            from src.engine.detection.redundancy.result_comparison import result_body

            adapted = graph.facts.adapted.get(keys.get("call_id"))
            command = adapted.tool_action.command if adapted is not None else None
            if python_read_ranges(command) is not None:
                results = graph.facts.results_of(keys.get("call_id"))
                if (len(results) != 1 or results[0][1].status != 'success'
                        or results[0][1].result_status != 'complete'
                        or python_read_output(command, result_body(results[0][1].content or '')) is None):
                    continue
        unchanged = (graph.facts.unchanged_read(keys.get("call_id"))
                     if observation == "file_read" and graph.facts is not None else None)
        if unchanged is not None:
            facts[node.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[node.node_id],
                category="irrelevant_read", kind=kinds.REPETITION_READ,
                rationale=(f"structural: repetition_read — native unchanged-version receipt "
                           f"confirms prior {unchanged['call_id']!r}; "
                           f"events {unchanged['result_events']} -> {unchanged['current_result_events']}"),
            )
            continue
        entries = _valid_observations(node) or []
        echo_prior = None
        if (observation == "file_read" and graph.facts is not None
                and settings.enabled("RQ1_A1_ECHO_COVER")):
            echo_prior = graph.facts.echo_cover_prior(
                keys.get("call_id"), graph.facts.request_at(keys.get("call_id")))
        if observation not in {"file_read", "search"} or (not entries and echo_prior is None):
            continue
        if observation == "file_read" and changed_result(graph, node, idx=idx):
            continue
        if _query_result_in_progress(node):
            # M4 (P1): the result shows the queried object itself is still
            # running, so the answer can still change.
            continue
        cover: str | None = None
        receipt = (graph.facts.empty_read_receipt(keys.get("call_id"))
                   if graph.facts is not None else None)
        if receipt is not None and not _empty_receipt_can_prove_read_coverage(receipt):
            receipt = None
        if receipt is not None:
            receipts = []
            before = graph.facts.request_at(keys.get("call_id"))
            for entry in entries:
                prior_node = executions.get(entry.get('tool_use_id'))
                if prior_node is None:
                    continue
                proof = graph.facts.empty_read_receipt(prior_node.entity_keys.get('call_id'), before)
                if proof is not None:
                    if observation == 'file_read':
                        proof['ranges'] = {path: span for path, span in proof['ranges'].items()
                                           if path in entry.get('ranges', {})}
                    receipts.append({**entry, 'request_receipt': proof})
            matching = [entry for entry in receipts
                        if entry['request_receipt']['signature'] == receipt['signature']
                        or _receipt_ranges_cover(receipt, entry['request_receipt'])]
            cover = matching[-1]['tool_use_id'] if matching else None
            if cover is not None:
                covering = executions.get(cover)
                if covering is not None and _autofix_rewrite_between(covering, node, idx=idx):
                    cover = None
        elif observation == "search":
            usable = [entry for entry in entries if entry.get("truncated") is False]
            cover = usable[-1].get("tool_use_id") if usable else None
        else:
            extents = (graph.facts.read_extents(keys.get("call_id"))
                       if graph.facts is not None else {})
            segments = (graph.facts.repeated_path_segments(keys.get("call_id"))
                        if graph.facts is not None else None)
            cover = _protocol_read_cover(keys.get("evidence_request_ranges"), entries,
                                        extents=extents, request_segments=segments)
        if (cover is None and observation == "file_read"
                and settings.enabled("RQ1_A1_ECHO_COVER") and graph.facts is not None):
            echo = next((entry for entry in reversed(entries)
                         if entry.get("echo_covers")), None)
            if echo is not None:
                cover = echo.get("tool_use_id")
        if cover is None and echo_prior is not None:
            cover = echo_prior
        if cover is not None and _is_pi_node(node):
            # P2-1: the Pi adapter's evidence ranges claim the whole file for
            # every shell range read; trust the command/result instead.
            covered_node = executions.get(cover)
            if (covered_node is not None and _is_pi_node(covered_node)
                    and not _pi_protocol_cover_ok(node, covered_node, idx)):
                cover = None
        if cover is None:
            continue
        prior = executions.get(cover)
        facts[node.node_id] = RedundancyVerdict(
            verdict="REDUNDANT",
            redundant_node_ids=[node.node_id],
            category="irrelevant_read",
            kind=kinds.REPETITION_READ,
            rationale=(
                f"structural: repetition_read — prior {observation} "
                f"{prior.node_id if prior is not None else cover!r} still valid under evidence protocol"
                + ("; successful native request receipts (exported bodies unavailable)" if receipt else "")
            ),
        )
    return facts


def _action_url(node: "BehaviorNode") -> str | None:
    """The URL an open/fetch action names, straight from the recorded parameters."""
    try:
        payload = json.loads((node.entity_keys or {}).get("action_detail") or "")
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    value = payload.get("url")
    return value if isinstance(value, str) and value.strip() else None


def _web_open_repeat_without_body(
    graph: "CausalGraph", node: "BehaviorNode", *, idx: "GraphIndex",
) -> RedundancyVerdict | None:
    """An open-URL action repeating an open of the same URL that already completed.

    When the source records no page body the adapter's valid-observation list
    stays empty and the repeat is judged by request identity alone. Search
    queries never repeat this way — their results may differ — so only
    ``remote_fetch`` actions qualify, and a new user message, a context reset
    or a command naming the same URL ends the segment. An action that names
    no URL at all (native codex records ``{"type": "open_page"}`` without
    one) is never judged.
    """
    keys = node.entity_keys or {}
    if keys.get("operation") != "remote_fetch":
        return None
    if not _action_url(node):
        # The criterion is "the same URL" opened again; native codex records
        # some open_page calls with no url, and request identity alone does
        # not make them repeats.
        return None
    signature = keys.get("request_signature")
    if not signature:
        return None
    groups = _protocol_signature_groups(idx)
    if groups is not None:
        by_signature, positions = groups
        try:
            group = by_signature.get(signature)
        except TypeError:
            group = None
    else:
        group = [earlier for earlier in idx.protocol_executions(_EVIDENCE_PROTOCOL)
                 if (earlier.entity_keys or {}).get("request_signature") == signature]
        positions = {earlier.node_id: place
                     for place, earlier in enumerate(idx.protocol_executions(_EVIDENCE_PROTOCOL))}
    index = positions.get(node.node_id)
    if not group or index is None:
        return None
    results = idx.protocol_results(_EVIDENCE_PROTOCOL)
    prior = None
    for earlier in reversed(group[:index]):
        earlier_keys = earlier.entity_keys or {}
        if earlier_keys.get("prompt_id") != keys.get("prompt_id"):
            continue
        arrived = [result for result in results.get(_tool_use_id(earlier), ())
                   if result.when_start < node.when_start and not _is_cancelled_result(result)]
        explicit = {result.status for result in arrived if result.status in {"completed", "failed"}}
        if explicit != {"completed"} or earlier_keys.get("call_background") == "true":
            continue
        prior = earlier
        break
    if prior is None:
        return None
    if _repeat_barrier(graph, prior, node, change_blocks=False,
                       user_messages_block=True, human_user_words_only=True, idx=idx):
        return None
    url = _action_url(node)
    if url:
        # A completed in-page interaction is a fresh typed use of the page,
        # not passive descriptive text.  When the agent afterwards chooses to
        # open the same URL again, that navigation can be a deliberate reset
        # of the interacted page state; a no-body record cannot prove it was
        # redundant.  Plain searches and repeat opens do not have this effect.
        for between in idx.nodes_between(prior.when_start, node.when_start):
            if between.node_id in {prior.node_id, node.node_id} or between.kind != "tool_execution":
                continue
            if str(between.session_id or "") != str(node.session_id or ""):
                continue
            payload = _action_detail_payload(between) or {}
            action_type = str(payload.get("type") or "").casefold()
            if action_type in {"", "open_page", "search"} or payload.get("url") != url:
                continue
            arrived = [result for result in idx.results_for(between)
                       if result.when_start < node.when_start]
            if any(result.status == "completed" for result in arrived):
                return None
    if url:
        # A command "names the source" when it contains this exact URL, not a
        # longer one that merely carries it as a prefix (the artifact URL
        # /records/<id>/preview/… does not fetch the record page), and the
        # command must have run to completion — a failed or unrecorded
        # attempt never reached the source.
        names_url = re.compile(re.escape(url) + r"(?![A-Za-z0-9._~\-:/?#&=%$+*@!~])")
        for between in idx.nodes_between(prior.when_start, node.when_start):
            if between.node_id in {prior.node_id, node.node_id}:
                continue
            if between.session_id and node.session_id \
                    and str(between.session_id) != str(node.session_id):
                continue
            command = (between.entity_keys or {}).get("action_command")
            if not (isinstance(command, str) and names_url.search(command)):
                continue
            if _call_not_executed(graph, between, node.when_start,
                                  idx.lifecycles(), idx=idx):
                continue
            arrived = [result for result in idx.results_for(between)
                       if result.when_start < node.when_start]
            if not any(result.status == "completed" for result in arrived):
                continue
            return None
    return RedundancyVerdict(
        verdict="REDUNDANT",
        redundant_node_ids=[node.node_id],
        category="irrelevant_read",
        kind=kinds.WEB_REPEAT,
        rationale=(
            "structural: web_repeat — identical open-URL request "
            f"{prior.node_id!r} already completed in this user turn; "
            "the source records no body to compare"
        ),
    )


def _action_detail_payload(node: "BehaviorNode") -> dict | None:
    try:
        payload = json.loads((node.entity_keys or {}).get("action_detail") or "")
    except (TypeError, ValueError):
        return None
    return payload if isinstance(payload, dict) and payload else None


def _action_id_value(node: "BehaviorNode", key: str):
    """The value one id-named parameter carries, for the write↔read object identity."""
    payload = _action_detail_payload(node)
    if payload is None:
        return None
    value = payload.get(key)
    return value if isinstance(value, (str, int)) and str(value).strip() else None


def _action_object_id(node: "BehaviorNode") -> tuple[str, str]:
    """The single object id a read action names (M3, R4): exactly one parameter.

    The recorded reads of a just-written object carry only the id
    (``{"reservation_id": ...}``); anything wider is not this rule's shape.
    """
    payload = _action_detail_payload(node)
    if payload is None or len(payload) != 1:
        return None
    (key, value), = payload.items()
    if not key.lower().endswith("id") or not isinstance(value, (str, int)) \
            or not str(value).strip():
        return None
    return key, str(value)


def _write_result_returned_object(node: "BehaviorNode", before: float,
                                  lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
                                  identity: tuple[str, str]) -> bool:
    """Whether *node's* own completed result echoed the whole object back (M3, R4).

    The echo is the object identity appearing in the write's JSON result —
    the API returning the state the write produced, not a bare confirmation.
    """
    key, value = identity
    tool_use_id = _tool_use_id(node)
    if not tool_use_id:
        return False
    results = [member for member in lifecycles.get((str(node.session_id or ""), tool_use_id), ())
               if member.kind == "tool_result" and member.when_start < before
               and not _is_cancelled_result(member)]
    if not results or any(result.status == "failed" for result in results):
        return False
    for result in results:
        for text in _retry_result_texts(result):
            try:
                payload = json.loads(text)
            except (TypeError, ValueError):
                continue
            if isinstance(payload, dict) and payload.get(key) == value:
                return True
    return False


def _detect_write_read_back(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """M3 (R4): a write whose own result returned the whole state, followed at
    once by a read of the same object, is A.1 (标记后那次读).

    The identity is the object id the two actions share, and the write's JSON
    result carrying it back — no tool names, no resource types. The read must
    directly follow the write, with no user message in between.
    """
    if idx is None:
        idx = GraphIndex(graph)
    lifecycles = idx.lifecycles()
    facts: dict[str, RedundancyVerdict] = {}
    executions = sorted(idx.nodes_of_kind("tool_execution"),
                        key=lambda node: (node.when_start, node.node_id))
    for position, read in enumerate(executions):
        keys = read.entity_keys or {}
        if keys.get("evidence_observation") not in {"file_read", "search",
                                                    "read_only_command", "check_command"}:
            continue
        identity = _action_object_id(read)
        if identity is None:
            continue
        earlier = [node for node in executions[:position]
                   if str(node.session_id or "") == str(read.session_id or "")]
        if not earlier:
            continue
        write = earlier[-1]
        write_keys = write.entity_keys or {}
        if write_keys.get("evidence_change") == "none" \
                or write_keys.get("evidence_observation") in {"file_read", "search",
                                                              "read_only_command", "check_command"}:
            continue
        if _action_id_value(write, identity[0]) != identity[1]:
            continue
        if not _write_result_returned_object(write, read.when_start, lifecycles, identity):
            continue
        if _repeat_barrier(graph, write, read, change_blocks=False,
                           user_messages_block=True, human_user_words_only=True, idx=idx):
            continue
        facts[read.node_id] = RedundancyVerdict(
            verdict="REDUNDANT",
            redundant_node_ids=[read.node_id],
            category="irrelevant_read",
            kind=kinds.REPETITION_READ,
            rationale=(
                "structural: repetition_read — the write "
                f"{write.node_id!r} already returned the whole object {identity[0]!r}"
            ),
        )
    return facts


def _web_named_url_barrier(facts, graph, idx):
    """fix1126-g N3-4: an intervening web action naming the same URL ends the
    earlier observation, even when the search call carries no action_command."""
    for node_id in list(facts):
        node = graph.nodes.get(node_id)
        if node is None:
            continue
        url = _action_url(node)
        if not url:
            continue
        earlier = [other for other in idx.nodes_of_kind("tool_execution")
                   if other.when_start < node.when_start
                   and str(other.session_id or "") == str(node.session_id or "")
                   and _action_url(other) == url
                   and "open_page" in ((other.entity_keys or {}).get("action_detail") or "")]
        if not earlier:
            continue
        prior = max(earlier, key=lambda other: other.when_start)
        for between in idx.nodes_between(prior.when_start, node.when_start):
            if between.node_id in {prior.node_id, node.node_id}:
                continue
            if between.kind != "tool_execution":
                continue
            command = (between.entity_keys or {}).get("action_command")
            if not (isinstance(command, str) and url in command):
                continue
            arrived = [result for result in idx.results_for(between)
                       if result.when_start < node.when_start]
            if arrived and any(result.status == "completed" for result in arrived):
                del facts[node_id]
                break
    return facts


def _web_open_repeat_without_url(graph, idx):
    """Incomplete open_page records lack target identity and cannot hard-hit."""
    return {}


def _detect_web_repeat(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """Evidence-protocol web requests repeating a still-valid successful one.

    The adapter's list already holds only successful earlier calls with the
    identical request signature in the same user turn and no barrier since.
    Nodes without the protocol marker are never judged. An open-URL action
    whose source records no body falls back to request identity
    (:func:`_web_open_repeat_without_body`).
    """
    if idx is None:
        idx = GraphIndex(graph)
    executions = {
        _tool_use_id(member): member
        for member in idx.nodes_of_kind("tool_execution") if _tool_use_id(member)
    }
    facts: dict[str, RedundancyVerdict] = {}
    for node in idx.all_nodes():
        keys = node.entity_keys or {}
        if (node.kind != "tool_execution" or not _has_evidence_protocol(node)
                or keys.get("evidence_observation") != "web"):
            continue
        entries = _valid_observations(node)
        # A fetch that names no URL has no "same URL" premise behind request
        # identity; it falls through to the fallback, which enforces the gate.
        if not entries or (keys.get("operation") == "remote_fetch" and not _action_url(node)):
            verdict = _web_open_repeat_without_body(graph, node, idx=idx)
            if verdict is not None:
                facts[node.node_id] = verdict
            continue
        # newh-r5-1129: the protocol list also holds the earlier identical
        # request when it failed; a retry that then succeeds carries new
        # information and is not a repeat (DSH 7707 m0057, label 0 — while
        # m0064/m0153 repeat a shown failure and stay label 1).
        if _is_domestic(node):
            prior = executions.get(entries[-1].get("tool_use_id"))
            prior_failed = prior is not None and any(
                result.status == "failed"
                or (result.entity_keys or {}).get("record_failed") == "true"
                for result in idx.results_for(prior))
            current_failed = any(
                result.status == "failed"
                or (result.entity_keys or {}).get("record_failed") == "true"
                for result in idx.results_for(node))
            if prior_failed and not current_failed:
                continue
        facts[node.node_id] = RedundancyVerdict(
            verdict="REDUNDANT",
            redundant_node_ids=[node.node_id],
            category="irrelevant_read",
            kind=kinds.WEB_REPEAT,
            rationale=(
                "structural: web_repeat — identical web request "
                f"{entries[-1].get('tool_use_id')!r} still valid under evidence protocol"
            ),
        )
    facts = _web_named_url_barrier(facts, graph, idx)
    facts.update(_web_open_repeat_without_url(graph, idx))
    return facts


_WSL_SED = re.compile(
    r"""wsl(?:\.exe)?\s+-d\s+([\w.-]+)\s+--\s+bash\s+-lc\s+"sed -n '(\d+),(\d+)p' (/[\w./-]+)"\s*""",
    re.I,
)


def _shell_read_barrier(idx, prior, later, name):
    start = _domestic_result_end(idx, prior)
    if start >= later.when_start:
        return True
    for node in idx.nodes_between(prior.when_start, later.when_start):
        if node.node_id in {prior.node_id, later.node_id} or node.session_id != prior.session_id:
            continue
        if _a3_user_words(node) or (node.kind == "lifecycle_event" and "compact" in (node.what or "").lower()):
            return True
        if node.kind == "tool_execution":
            if name.casefold() in str((node.entity_keys or {}).get("action_detail") or "").casefold():
                return True
    return False


def _tmux_probe_readonly(command):
    """Only allow diagnostic pipeline stages and redirects to /dev/null."""
    import shlex

    clean = re.sub(r"2>/dev/null(?=[\s|;&]|$)", "", command)
    if any(ch in clean for ch in "$<>`"):
        return False
    lexer = shlex.shlex(clean.replace("\n", " ; "), posix=True, punctuation_chars="|;&")
    lexer.whitespace_split = True
    expect_head = True
    try:
        for token in lexer:
            if token in {"|", "||", ";", "&&"}:
                expect_head = True
            elif expect_head:
                if not re.fullmatch(r"(?:ls|ps|echo|grep|(?:[\w.-]+-)?(?:size|readelf))", token):
                    return False
                expect_head = False
            elif token == "&":
                return False
    except ValueError:
        return False
    return not expect_head


def _domestic_tmux_repeats(idx):
    facts = {}
    empty = {}
    for node in sorted(idx.all_nodes(), key=lambda n: (n.when_start, n.node_id)):
        session = node.session_id
        if not str(session or "").startswith("newh-"):
            continue
        if _a3_user_words(node) or (node.kind == "lifecycle_event" and "compact" in (node.what or "").lower()):
            empty.pop(session, None)
        if node.kind != "tool_execution":
            continue
        command = (node.entity_keys or {}).get("action_command") or ""
        if re.fullmatch(r"""tmux list-sessions 2>/dev/null \|\| echo (["'])No tmux sessions\1""", command):
            result = next(iter(_domestic_result_texts(idx, node)), "").strip()
            if result == "No tmux sessions":
                prior = empty.get(session)
                if (prior and _d1_params(prior) == _d1_params(node)
                        and _domestic_result_end(idx, prior) < node.when_start):
                    facts[node.node_id] = RedundancyVerdict(
                        verdict="REDUNDANT", redundant_node_ids=[node.node_id], category="irrelevant_read",
                        kind=kinds.REPETITION_READ,
                        rationale=f"structural: identical empty tmux session query after diagnostics only, prior {prior.node_id!r}",
                    )
                empty[session] = node
                continue
        if not command or not _tmux_probe_readonly(command):
            empty.pop(session, None)
    return facts


def _domestic_incomplete_builds(idx):
    """A build immediately follows an incomplete extraction into its working tree."""
    facts = {}
    last = {}
    for call in sorted(idx.nodes_of_kind("tool_execution"), key=lambda n: (n.when_start, n.node_id)):
        if not _is_domestic(call):
            continue
        session = call.session_id
        cmd = (call.entity_keys or {}).get("action_command") or ""
        result = next(iter(_domestic_result_texts(idx, call)), "")
        reason = None
        previous = last.pop(session, None)
        if previous and previous[2] < call.when_start and "No rule to make target" in result:
            cwd = re.search(r"\bcd\s+(/[\w./-]+)\s*&&", cmd)
            if cwd and cwd[1].rstrip("/") == previous[1] and re.search(r"\bmake\s", cmd):
                reason = f"build in the same output directory immediately after incomplete tar extraction {previous[0]!r}"
        if "Unexpected EOF in archive" in result and re.search(r"\btar\s+\S*x\S*\s", cmd):
            # An explicit clean output directory and post-extraction listing bind
            # the incomplete archive to the subsequent build's actual cwd.
            parent = re.search(r"\bcd\s+(/[\w./-]+)\s*&&\s*rm\s+-rf\s+([\w.-]+)\s*&&\s*tar\b", cmd)
            if parent:
                path = parent[1].rstrip("/") + "/" + parent[2]
                if re.search(r"\bls\s+" + re.escape(path) + r"/?(?=\s|$)", cmd):
                    last[session] = (call.node_id, path, _domestic_result_end(idx, call))
        if reason:
            facts[call.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[call.node_id], category="idle_loop",
                kind=kinds.CONTRACT_VIOLATION, rationale="structural: contract_violation — " + reason,
            )
    return facts


def _domestic_wsl_sed_reads(idx):
    facts = {}
    shown = {}
    for call in sorted(idx.nodes_of_kind("tool_execution"), key=lambda n: (n.when_start, n.node_id)):
        if not _is_domestic(call):
            continue
        keys = call.entity_keys or {}
        session = call.session_id
        match = _WSL_SED.fullmatch(keys.get("action_command") or "")
        if match and any(r.status == "completed" for r in idx.results_for(call)):
            distro, first, last, path = match.groups()
            text = next(iter(_domestic_result_texts(idx, call)), "")
            lines = text.splitlines()
            if 0 < len(lines) <= int(last) - int(first) + 1:
                shown[session, f"//wsl.localhost/{distro}{path}"] = call, int(first), lines
        if _domestic_name(call) != "read":
            continue
        path = _precondition_file_path(call)
        hit = shown.get((session, path))
        if not hit:
            continue
        prior, base, original = hit
        start, end = keys.get("range_start"), keys.get("range_end")
        if not str(start).isdigit() or not str(end).isdigit():
            continue
        start, end = int(start), int(end)
        if start < base or end >= base + len(original) or end - start < 5:
            continue
        text = next(iter(_domestic_result_texts(idx, call)), "")
        returned = re.findall(r"(?m)^(\d+): ?([^\r\n]*)", text)
        if (not returned or len(returned) != end - start + 1 or
                any(int(n) != i or line != original[i-base]
                    for i, (n, line) in enumerate(returned, start))):
            continue
        if _shell_read_barrier(idx, prior, call, path.rsplit("/", 1)[-1]):
            continue
        facts[call.node_id] = RedundancyVerdict(
            verdict="REDUNDANT", redundant_node_ids=[call.node_id], category="irrelevant_read",
            kind=kinds.REPETITION_READ,
            rationale=f"structural: lines {start}-{end} already returned by WSL sed {prior.node_id!r}",
        )
    return facts


_READ_TRUNCATED_TEXT = re.compile(
    r"(?i)\btruncated\b|output was truncated|\[[1-9]\d* more lines|"
    r"showing (?:the )?first \d+ of \d+")


_NUMBERED_BODY_LINE = re.compile(r"^\s*(\d+)\s*:\s(.*)$")
_SHOWING_SPAN = re.compile(r"^Showing lines (\d+)\s+(?:to|-)\s+(\d+)\s*$", re.I)


def _read_transport_note(line: str) -> bool:
    stripped = (line or "").strip()
    return bool(
        stripped.startswith("The above content")
        or stripped.startswith("The following code has been modified")
        or re.match(r"^\((?:End of file|Showing lines)\b", stripped, re.I)
    )


def _delivered_line_numbers(text: str) -> list[int]:
    numbers: list[int] = []
    for line in (text or "").splitlines():
        match = _NUMBERED_BODY_LINE.match(line)
        if match is None:
            continue
        if _read_transport_note(match.group(2)):
            continue
        numbers.append(int(match.group(1)))
    return numbers


def _protocol_read_span(node: "BehaviorNode", *, lifecycles=None) -> tuple[str, int, int] | None:
    """Delivered intersection of the requested single-file read range."""
    keys = node.entity_keys or {}
    if not _has_evidence_protocol(node) or keys.get("evidence_observation") != "file_read":
        return None
    try:
        ranges = json.loads(keys.get("evidence_request_ranges") or "{}")
    except (TypeError, ValueError):
        return None
    if not isinstance(ranges, dict) or len(ranges) != 1:
        return None
    span = next(iter(ranges.values()))
    if not (isinstance(span, list) and len(span) == 2
            and isinstance(span[0], int) and isinstance(span[1], int)):
        return None
    if span[1] < span[0]:
        return None
    req_start, req_end = span[0], span[1] + 1
    delivered: list[int] = []
    showing: tuple[int, int] | None = None
    if lifecycles is not None:
        members = lifecycles.get((str(node.session_id or ""), _tool_use_id(node)), ())
        for member in members:
            if getattr(member, "kind", "") != "tool_result":
                continue
            text = (getattr(member, "what", "") or "").removeprefix("tool result: ")
            excerpt = (getattr(member, "entity_keys", {}) or {}).get("result_excerpt") or ""
            body = text if len(text) >= len(excerpt) else excerpt
            delivered.extend(_delivered_line_numbers(body))
            for line in body.splitlines()[:12]:
                found = _SHOWING_SPAN.match(line.strip())
                if found:
                    showing = (int(found.group(1)), int(found.group(2)) + 1)
    if delivered:
        actual_start, actual_end = min(delivered), max(delivered) + 1
    elif showing is not None:
        actual_start, actual_end = showing
    else:
        actual_start, actual_end = req_start, req_end
    start_line, end_line = max(req_start, actual_start), min(req_end, actual_end)
    if start_line >= end_line:
        return None
    return ("range", start_line, end_line)


def _protocol_read_returned_full(
    node: "BehaviorNode", lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
) -> bool:
    """The protocol read completed and its text shows no truncation."""
    members = [member for member in lifecycles.get(
        (str(node.session_id or ""), _tool_use_id(node)), ()) if member.kind == "tool_result"]
    if not members:
        return False
    for member in members:
        if member.status == "failed":
            return False
        text = (member.what or "").removeprefix("tool result: ")
        excerpt = (member.entity_keys or {}).get("result_excerpt") or ""
        if member.status != "completed":
            # C-004: SpecStory/Codex exports keep ``status='unknown'`` for a
            # successful native read; a complete non-empty body is the proof.
            if (str((member.entity_keys or {}).get("result_status") or "") != "complete"
                    or not (text.strip() or excerpt.strip())
                    or re.search(r"(?i)\b(?:error|failed|not found|permission denied)\b",
                                 text[:400])):
                return False
        if _READ_TRUNCATED_TEXT.search(text) or _READ_TRUNCATED_TEXT.search(excerpt):
            return False
    return True


def _protocol_read_live_output(node: "BehaviorNode") -> bool:
    """A Read of a live background-task output file (Claude Code ``tasks/*.output``).

    The file is appended by a running process, so two identical snapshots are
    a poll, not a repeat of a settled read (casebook N1; pilot cipher-box
    m6147 has a label 0 here).  Specific fix (attr95-1128 C-004 narrowing).
    """
    keys = node.entity_keys or {}
    try:
        ranges = json.loads(keys.get("evidence_request_ranges") or "{}")
    except (TypeError, ValueError):
        return False
    if not isinstance(ranges, dict):
        return False
    for path in ranges:
        normalized = str(path).replace("\\", "/").casefold()
        if "/tasks/" in normalized and normalized.endswith((".output", ".log")):
            return True
    return False


def _detect_repetition_read(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """请求范围已被更早的读覆盖、且中间没有任何能改动/驱逐该内容的动作 —— 就是一次
    repetition_read（标记【后】那次读；past-only：触发点是后读，证据都在更早）。

    内容感知（修掉"只按路径"的误报）：同一文件的两次读，只有当后读的范围
    （``offset``/``limit`` 区间，或 ``pattern``）已经被更早的读累计覆盖时才等价。

    失效（任一发生即清空已累计覆盖，其后的读是必要的新观察）：
      * 对该文件的写（真实文件写，或命名了它为 touched 产物的 shell 命令 —— 沿用现有
        ``_scoped_*`` 写集合）；
      * 命令文本里点到该文件名的 shell/exec（``Bash``）节点 —— 命令可能把文件悄悄改了，
        改完回读是必要的（Bash 写不可见）；
      * 一次上下文压缩（compaction）—— 文件没变但它的内容已离开上下文窗口，重读是必要的。
    """
    if idx is None:
        idx = GraphIndex(graph)
    from src.engine.modeling.observation.evidence import may_be_same_file, normalize_path

    facts: dict[str, RedundancyVerdict] = _protocol_repetition_reads(graph, idx=idx)

    reads_by_scope_path, writes_by_scope_path = _scoped_file_nodes(graph, idx=idx)
    touch_writes_by_scope_path = _scoped_touch_writes(graph, idx=idx)

    prompts_by_trace = _prompt_nodes_by_trace(graph, idx=idx)
    lifecycles = idx.lifecycles()

    # 可能把文件悄悄改掉的 shell/exec 节点：(scope, 时间, 小写命令文本)。后面用"读的
    # 文件名（basename）出现在命令文本里"当作它可能写过这个文件。
    exec_invalidators: list[tuple[tuple[str, str], float, str]] = []
    for node in idx.all_nodes():
        ek = node.entity_keys or {}
        command = ek.get("action_command")
        if ek.get("tool_name") != "Bash" and not command:
            continue
        if _a3_call_not_executed(graph, node, float("inf"), lifecycles, idx=idx):
            continue
        scope = _file_fact_scope(graph, node, prompts_by_trace, idx=idx)
        if scope is None:
            continue
        exec_invalidators.append((scope, node.when_start, str(command or "").lower()))

    # 上下文压缩，按会话全局：压缩之后对同会话的重读都是必要的。
    compaction_times: dict[str, list[float]] = {}
    user_word_times: dict[str, list[float]] = {}
    for node in idx.all_nodes():
        if node.kind == "lifecycle_event" and "compact" in (node.what or "").lower():
            compaction_times.setdefault(str(node.session_id or ""), []).append(
                node.when_start
            )
        if _result_has_user_words(node) or (
            settings.enabled("RQ1_A3_READONLY_REPEAT") and _a3_user_words(node)
        ):
            user_word_times.setdefault(str(node.session_id or ""), []).append(
                node.when_start
            )

    read_required = []
    for call in idx.nodes_of_kind("tool_execution"):
        if _tool_name(call) not in {"Edit", "MultiEdit", "Write", "NotebookEdit"}:
            continue
        target = _precondition_file_path(call)
        if not target:
            continue
        scope = _file_fact_scope(graph, call, prompts_by_trace, idx=idx)
        session = str(call.session_id or "")
        target = normalize_path(target, (call.entity_keys or {}).get("cwd")).lower()
        for result in lifecycles.get((session, _tool_use_id(call)), ()):
            if (result.kind == "tool_result"
                    and any(TOOL_WRITE_READ_REQUIRED.search(text) for text in _retry_result_texts(result))
                    and not _a3_call_not_executed(graph, call, result.when_start, lifecycles, idx=idx)):
                read_required.append((scope, session, target, result.when_start))
    for (scope, path), reads in reads_by_scope_path.items():
        if len(reads) < 2:
            continue
        ordered = sorted(reads, key=lambda n: n.when_start)

        basename = path.split("\\")[-1]
        session_id = str(ordered[0].session_id or "")

        invalidation_times = sorted(
            [
                when_start
                for (exec_scope, when_start, command) in exec_invalidators
                if exec_scope == scope and basename and basename in command
            ]
            + compaction_times.get(session_id, [])
            + user_word_times.get(session_id, [])
        )

        covered_ranges: list[tuple[float, float, str]] = []
        covered_patterns: dict[str, str] = {}
        prev_time = float("-inf")

        for this_read in ordered:
            when = this_read.when_start
            # 左端取【闭区间】：与上一次读同一时刻发生的失效也算数——真实遥测缺时间戳时
            # when 会退化成 0.0、多个节点撞成相等，strict `<` 会漏掉这种并列的写/压缩。
            # 方向安全：多清一次覆盖只会少判，不会误判。
            write_times = [node.when_start
                           for node in writes_by_scope_path.get((scope, path), [])
                           + touch_writes_by_scope_path.get((scope, path), [])
                           if not _write_validation_rejected(graph, node, when, lifecycles, idx=idx)
                           and not _a3_call_not_executed(graph, node, when, lifecycles, idx=idx)]
            write_times += [arrival for write_scope, session, target, arrival in read_required
                            if write_scope == scope and session == session_id and arrival < when
                            and may_be_same_file(target, path.replace("\\", "/"))]
            if any(prev_time <= it <= when for it in invalidation_times + write_times):
                covered_ranges = []
                covered_patterns = {}
            prev_time = when

            if _has_evidence_protocol(this_read):
                # C-004: use the adapter's recorded request span; a read
                # without a single explicit line range contributes no coverage.
                # Narrowed to Antigravity, whose native view_file ranges are
                # the only ones this job needs; Codex/SpecStory ranges carry
                # different row conventions and stay on the released path.
                if (this_read.entity_keys or {}).get("source_family") != "antigravity":
                    continue
                signature = _protocol_read_span(this_read, lifecycles=lifecycles)
                if (signature is None or _protocol_read_live_output(this_read)
                        or not _protocol_read_returned_full(this_read, lifecycles)):
                    continue
            else:
                signature = _read_request_signature(this_read)
            cover_id: str | None = None
            # Unchanged stubs are judged against prior coverage but add no content.
            unchanged_stub = _read_returned_unchanged_stub(this_read, lifecycles)
            if signature[0] == "pattern":
                pattern = signature[1]
                cover_id = covered_patterns.get(pattern)
                # 无论是否重复，都把本次读记成该 pattern 的「最近一次」，供后续同 pattern
                # 的读点名最靠近的前一次读（覆盖并集不变，只更新指向）。
                if not unchanged_stub:
                    covered_patterns[pattern] = this_read.node_id
            else:
                _, start, end = signature
                if _interval_covered(start, end, [(a, b) for a, b, _ in covered_ranges]):
                    cover_id = _most_recent_covering(start, covered_ranges)
                # 同理：重复读不扩大覆盖并集，但要留作后续读点名的「最近前读」。
                if not unchanged_stub:
                    covered_ranges.append((start, end, this_read.node_id))

            short_read = signature[0] == "range" and signature[2] - signature[1] <= _A1_MIN_LINES
            # C-004 narrowing: the Pi adapter's evidence ranges are not
            # reliable enough for cumulative coverage; the released Pi rules
            # (P2-1) and its protocol path keep their own TPs.
            if cover_id is not None and not short_read and not _is_pi_node(this_read):
                facts.setdefault(this_read.node_id, RedundancyVerdict(
                    verdict="REDUNDANT",
                    redundant_node_ids=[this_read.node_id],
                    category="irrelevant_read",
                    kind=kinds.REPETITION_READ,
                    rationale=(
                        f"structural: repetition_read of {path!r} — prior read "
                        f"{cover_id!r} with no intervening write/exec/compaction"
                    ),
                ))

    from src.engine.detection.redundancy import fixes_1126d  # noqa: PLC0415

    facts = fixes_1126d.repetition_read_postprocess(graph, facts, idx)
    # attr168-1128 first segment: shared nexus-claims state is a live watch (N5).
    return fixes_1126d.shared_claims_read_filter(graph, facts, idx)


# ---------------------------------------------------------------------------
# Detector: verification_gap
# ---------------------------------------------------------------------------


def _d3_tool_name(node) -> str:
    return _tool_name(node) or (node.what or "").split(":", 1)[0].strip()


def _d3_end(node, lifecycles) -> float:
    if _has_evidence_protocol(node):
        try:
            return float(node.entity_keys["call_execution_ended_at"])
        except (KeyError, TypeError, ValueError):
            return float("inf")
    results = [member.when_start for member in lifecycles.get(
        (str(node.session_id or ""), _tool_use_id(node)), ()) if member.kind == "tool_result"]
    return min(results, default=float("inf"))


def _d3_read_covers_path(path: str, read: str) -> bool:
    """An unresolved relative read may cover any matching directory segment."""
    scope = _normalize_file_path_value(read)
    if not scope:
        return False
    if (scope in {".", "\\"} or path == scope or path.startswith(scope.rstrip("\\") + "\\")
            or path.endswith("\\" + scope.removeprefix(".\\")) or scope.endswith("\\" + path)):
        return True
    if not scope.startswith("\\") and not re.match(r"^[a-zA-Z]:", scope):
        scope = scope.removeprefix(".\\")
        return ".." in scope.split("\\") or "\\" + scope + "\\" in path
    return False


def _d3_pair_candidates(
    idx: "GraphIndex",
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
    start: float,
    end: float,
) -> tuple | None:
    """Executions whose span meets ``[start, end]``, in graph order, or ``None``.

    An execution is a candidate when ``when_start <= end`` and its ``_d3_end``
    is above ``start`` -- the time part shared by ``_d3_pair_proven`` and
    ``_protocol_writes_settled``; the callers still apply their other tests.
    The max-end tree reads the ends with the index's own lifecycles, so a
    caller-passed lifecycles table keeps the full scan (``None``).  Unlike the
    validity table, every execution stays a candidate: a non-protocol
    execution of an unrecognised tool concludes on its own, without a change
    effect to filter by.
    """
    if lifecycles is not idx.lifecycles():
        return None
    candidates = idx.executions_meeting(
        "all-execution-spans", idx.nodes_of_kind("tool_execution"),
        lambda node: _d3_end(node, lifecycles), start, end,
    )
    positions = _node_graph_positions(idx)
    return tuple(sorted(candidates, key=lambda node: positions[node.node_id]))


def _d3_pair_proven(
    graph: "CausalGraph", earlier, later, path: str, lifecycles,
    *, idx: "GraphIndex | None" = None,
) -> bool:
    """A settled overwrite, with no overlapping read or unknown effect."""
    if idx is None:
        idx = GraphIndex(graph)
    edit_pair = _d3_tool_name(later) == "Edit"
    if edit_pair:
        if str(earlier.session_id or "") != str(later.session_id or ""):
            return False
        if not all(_protocol_unique_edit(node) for node in (earlier, later)):
            return False
        first_change, first_truncated = _edit_change_from_detail(earlier)
        last_change, last_truncated = _edit_change_from_detail(later)
        if (first_truncated or last_truncated or not first_change or not last_change
                or not first_change[1] or first_change[1] != last_change[0]
                or first_change[1] in last_change[1]):
            return False
        old_lines = {line.rstrip() for line in first_change[0].split("\n")}
        added_lines = {line.rstrip() for line in first_change[1].split("\n")
                       if line.strip()} - old_lines
        last_lines = {line.rstrip() for line in last_change[1].split("\n")}
        if not added_lines or added_lines & last_lines:
            return False
    elif _d3_tool_name(later) != "Write" or _d3_tool_name(earlier) not in {"Edit", "Write"}:
        return False
    for node in (earlier, later):
        keys = node.entity_keys or {}
        if keys.get("request_complete") == "false":
            return False
        try:
            paths = json.loads(keys.get("write_paths", "[]"))
        except (TypeError, ValueError):
            return False
        if paths and len(paths) != 1:
            return False
    first = _successful_result(earlier, lifecycles)
    last = _successful_result(later, lifecycles)
    if first is None or last is None or first.when_start >= later.when_start:
        return False
    start = earlier.when_start
    end = _d3_end(later, lifecycles)
    per_resource = _validity_per_resource_enabled()
    if per_resource and _resource_validity(
        graph, earlier, start, end, path=path, lifecycles=lifecycles,
        exclude={earlier.node_id, later.node_id}, idx=idx,
    ) != "true":
        return False
    candidates = _d3_pair_candidates(idx, lifecycles, start, end)
    if candidates is None:
        candidates = idx.nodes_of_kind("tool_execution")
    for node in candidates:
        if node.node_id in {earlier.node_id, later.node_id}:
            continue
        if node.session_id and earlier.session_id and node.session_id != earlier.session_id:
            continue
        if _call_not_executed(graph, node, end, lifecycles, idx=idx):
            continue
        keys = node.entity_keys or {}
        ended = _d3_end(node, lifecycles)
        if node.when_start > end or ended <= start:
            continue
        if _has_evidence_protocol(node):
            change = keys.get("evidence_change", "unknown")
            if change == "unknown" and not per_resource:
                return False
            try:
                reads = json.loads(keys.get("evidence_read_paths", "null"))
            except (TypeError, ValueError):
                return False
        else:
            # Product nodes lack the adapter attributes: known file writers
            # read nothing; a read with no path and every command are unknown.
            tool = _d3_tool_name(node)
            change = "files" if tool in {"Write", "Edit", "MultiEdit", "NotebookEdit"} else "none"
            if tool in {"Write", "Edit", "MultiEdit", "NotebookEdit", "TodoWrite", "update_plan"}:
                reads = []
            elif tool in {"Read", "Grep", "Glob", "LS"}:
                read_path = _file_path(node)
                reads = [read_path] if read_path else None
            else:
                return False
        if reads is None:
            return False
        if edit_pair and change == "files" and node.when_start <= later.when_start and not per_resource:
            try:
                many = json.loads(keys.get("write_paths") or "[]")
            except (TypeError, ValueError):
                return False
            written = {_normalize_file_path_value(value) for value in [keys.get("file_path"), *many]}
            if not any(written) or any(
                other and (other == path or path.endswith("\\" + other.removeprefix(".\\"))
                           or other.endswith("\\" + path) or ".." in other.split("\\"))
                for other in written
            ):
                return False
        for read in reads:
            if _d3_read_covers_path(path, read):
                return False
    return True


_D1_RUN_HEADS = frozenset({
    "pytest", "jest", "vitest", "tsc", "eslint", "ruff", "flake8", "mypy",
    "pyright", "black", "prettier", "make", "cmake", "ninja", "mvn", "mvnw",
    "gradle", "gradlew", "cargo", "go", "zig", "dotnet", "mocha", "ava",
    "behave", "rspec", "phpunit", "ember", "sbt", "tox", "nox", "just",
    "task", "poe", "hatch",
})
_D1_SUBCOMMAND_RUN_HEADS = {
    "flutter": {"test", "analyze", "build", "run", "drive", "screenshot"},
    "dart": {"test", "analyze", "run", "compile", "build"},
    "uv": {"run"},
    "mise": {"run", "exec", "x"},
    "nix": {"run", "develop", "shell"},
}
_D1_MODULE_HEADS = frozenset({
    "pytest", "unittest", "nose", "nose2", "tox", "nox", "coverage",
    "mypy", "ruff", "flake8", "pyright", "pylint", "black", "isort",
    "doctest",
})
_D1_SCRIPT_HEADS = frozenset({
    "python", "python3", "node", "deno", "bun", "bunx", "ruby", "php",
    "java", "javac", "bash", "sh", "zsh", "perl", "tsx", "ts-node",
})
_D1_EXEC_PATH = re.compile(r"[A-Za-z0-9_./\\~:@$-]*[/\\][A-Za-z0-9_./\\~:@$-]*")


def _d1_reads_path(node: "BehaviorNode", path: str) -> bool:
    """Whether this execution observed the file's content (shell reads included).

    A search or a listing is not a read of the file for D.1: the task names
    search explicitly as a non-blocker.
    """
    keys = node.entity_keys or {}
    observation = keys.get("evidence_observation")
    tool = _d3_tool_name(node)
    if observation not in {"file_read", None} and observation is not None:
        return False
    if observation is None and tool in {"Grep", "Glob", "LS"}:
        return False
    if observation is None and keys.get("operation") in {"search", "list_files"}:
        return False
    raw = keys.get("evidence_read_paths")
    if isinstance(raw, str):
        try:
            paths = json.loads(raw)
        except (TypeError, ValueError):
            paths = None
        if isinstance(paths, list):
            return any(
                isinstance(value, str) and _d3_read_covers_path(path, value)
                for value in paths
            )
    if tool == "Read":
        value = _file_path(node) or _d1_subject_string(keys.get("missing_subject"))
        return bool(value and _d3_read_covers_path(path, value))
    return False


def _d1_subject_string(raw) -> "str | None":
    """The JSON-encoded subject path of a call whose file arg is unmodelled."""
    if not isinstance(raw, str) or not raw:
        return None
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        value = None
    if isinstance(value, str) and value:
        return value
    return raw if "/" in raw or "\\" in raw else None


def _d1_head(word: str) -> str:
    """The executable name of one command head, extension- and path-free."""
    head = word.strip("'\"").replace("\\", "/").rsplit("/", 1)[-1].casefold()
    for suffix in (".exe", ".bat", ".cmd", ".ps1"):
        if head.endswith(suffix):
            head = head[: -len(suffix)]
            break
    return head


def _d1_command_runs(command: str) -> bool:
    """A run/build/test/lint command that may have used the file, named or not."""
    from src.engine.balance.shell_forms import classify_command  # noqa: PLC0415

    if classify_command(command) == "check":
        return True
    for segment in re.split(r"&&|\|\||;|\|", command):
        words = segment.strip().split()
        if not words:
            continue
        head = _d1_head(words[0])
        rest = [word.strip("'\"") for word in words[1:]]
        if head in {"npm", "yarn", "pnpm"}:
            if any(word in {"run", "test", "start", "build", "exec", "tsc"} for word in rest[:3]):
                return True
        elif head == "npx":
            return True
        elif head in {"nix-shell", "nixos-shell"}:
            if any(word in {"--run", "--command", "-c"} for word in rest):
                return True
        elif head in _D1_SUBCOMMAND_RUN_HEADS:
            verbs = _D1_SUBCOMMAND_RUN_HEADS[head]
            if any(word in verbs for word in rest[:2]):
                if head == "nix" and rest and rest[0] in {"develop", "shell"}:
                    if not any(word in {"-c", "--command"} for word in rest):
                        continue
                return True
        elif head in _D1_RUN_HEADS:
            if head == "cargo" and rest and rest[0] in {"metadata", "search", "publish"}:
                continue
            return True
        elif _D1_EXEC_PATH.fullmatch(words[0].strip("'\"")) or head.endswith(
                (".sh", ".bash", ".zsh")):
            # An invoked script path (./test.sh, ../../vis, ./configure) is a
            # run of opaque code: it may read or exercise the file.  Quoted
            # or parenthesised fragments like ``sharp('public/x')`` are code
            # text, not invocation paths.
            return True
        elif head in _D1_SCRIPT_HEADS:
            if rest and rest[0] == "-m" and len(rest) > 1:
                module = rest[1].rsplit(".", 1)[-1]
                if module in _D1_MODULE_HEADS:
                    return True
                continue
            if any(word and not word.startswith("-") for word in rest):
                return True
    return False


_D1_MOVE_HEADS = {"cp", "mv", "copy", "move", "move-item", "copy-item", "install"}


def _d1_path_tokens(command: str) -> tuple[list[str], list[str]]:
    """(read-ish file mentions, write targets) of one command, best effort."""
    import shlex  # noqa: PLC0415
    from src.engine.modeling.observation.evidence import (  # noqa: PLC0415
        _d1_strip_heredoc_bodies,
    )

    read_tokens: list[str] = []
    write_tokens: list[str] = []
    for segment in re.split(r"&&|\|\||;", _d1_strip_heredoc_bodies(command)):
        lexer = shlex.shlex(segment, posix=False, punctuation_chars="|&;<>()")
        lexer.whitespace_split = True
        try:
            words = list(lexer)
        except ValueError:
            words = segment.split()
        chains = [[]]
        for word in words:
            if word == "|":
                chains.append([])
            else:
                chains[-1].append(word)
        for chain in chains:
            if not chain:
                continue
            head = _d1_head(chain[0])
            in_place = head in {"sed", "perl"} and any(
                word.startswith("-i") or word == "-pi" for word in chain[1:2])
            redirect = False
            for index, word in enumerate(chain):
                bare = word.strip("'\"")
                if word in {">", ">>", "&>"} or re.fullmatch(r"[12]?>>?", word):
                    redirect = True
                    continue
                if redirect:
                    redirect = False
                    if not bare.startswith("&"):
                        write_tokens.append(bare)
                    continue
                if head == "tee" and index > 0 and not bare.startswith("-"):
                    write_tokens.append(bare)
                    continue
                if (head in _D1_MOVE_HEADS and index == len(chain) - 1
                        and not bare.startswith("-") and index > 0):
                    write_tokens.append(bare)
                    continue
                if in_place and index > 0:
                    write_tokens.append(bare)
                    continue
                read_tokens.append(bare)
    return read_tokens, write_tokens


_D1_TOKEN_PATH = re.compile(r"[A-Za-z0-9_.~$-]*(?:[\\/][A-Za-z0-9_.~$-]+)+")


def _d1_same_file(first: str, second: str) -> bool:
    """Path equality tolerant of the canonical path spelling.

    ``_normalize_file_path_value`` folds case and switches to backslashes
    (``\\users\\gabe\\x``), while command text and evidence keep the
    original spelling (``/Users/gabe/x``); ``may_be_same_file`` only folds
    case for drive-letter paths, so the pair never compares equal.  Both
    sides are folded to single-forward-slash lowercase here, keeping the
    relative-path suffix rule ``may_be_same_file`` applies.
    """
    canon = [
        re.sub(r"/{2,}", "/", value.replace("\\", "/")).casefold().rstrip("/")
        for value in (first, second)
    ]
    if canon[0] == canon[1]:
        return True
    for shorter, longer in ((canon[0], canon[1]), (canon[1], canon[0])):
        if (shorter and not shorter.startswith(("/", "~"))
                and not re.match(r"^[a-z]:", shorter)
                and longer.endswith("/" + shorter.removeprefix("./"))):
            return True
    return False


def _d1_mentions_path(command: str, path: str) -> bool:
    """Whether the command names the file in a read- or use-position."""
    from src.engine.modeling.observation.evidence import (  # noqa: PLC0415
        _command_whole_file_target,
        _d1_strip_heredoc_bodies,
    )

    forward = path.replace("\\", "/")
    own_target = _command_whole_file_target(command)
    own = {own_target.replace("\\", "/").casefold()} if own_target else set()
    read_tokens, write_tokens = _d1_path_tokens(command)
    writes = {token.replace("\\", "/").casefold() for token in write_tokens}
    tokens = list(read_tokens)
    for segment in re.split(r"&&|\|\||;", _d1_strip_heredoc_bodies(command)):
        tokens.extend(match.group(0) for match in _D1_TOKEN_PATH.finditer(segment))
    for token in tokens:
        normalized = token.replace("\\", "/").removeprefix("file:")
        key = normalized.casefold()
        if key in writes or key in own:
            continue
        if normalized and _d1_same_file(normalized, forward):
            return True
    return False


_D1_CHECK_TOOL = re.compile(
    r"(?i)check|diagnos|lint|test|error|inspect|verif|review|format|analy")
_D1_CHECK_OPS = {"lint_check", "check", "diagnostic", "generic_tool"}
_D1_VIEW_TOOL = re.compile(
    r"(?i)browser|screenshot|preview|playwright|puppeteer|selenium|webview")
_D1_EVAL_FLAGS = frozenset({"-e", "--eval", "-c", "-command", "-encodedcommand"})
_D1_SHELL_EVAL_HEADS = frozenset({"sh", "bash", "zsh", "ksh"})


def _d1_eval_code(segment: str) -> "tuple[str, str] | None":
    """(head, code) when the segment invokes an interpreter on inline text.

    ``node -e ...``, ``python -c ...``, ``bash -c ...`` and ``python -`` all
    execute opaque code instead of a named file: the invocation alone does
    not prove the probed file was used, so the broad run rule does not apply.
    Wrapped forms (``uv run python -c``) and script-file runs
    (``node probe.mjs``) are not eval runs.
    """
    import shlex  # noqa: PLC0415

    lexer = shlex.shlex(segment, posix=False, punctuation_chars="|&;<>()")
    lexer.whitespace_split = True
    try:
        words = list(lexer)
    except ValueError:
        words = segment.split()
    if not words:
        return None
    head = _d1_head(words[0])
    if head not in _D1_SCRIPT_HEADS:
        return None
    rest = [word.strip("'\"") for word in words[1:]]
    for index, word in enumerate(rest[:2]):
        if word.casefold() in _D1_EVAL_FLAGS:
            return head, rest[index + 1] if index + 1 < len(rest) else ""
    if rest and rest[0] == "-":
        return head, "-"
    return None


def _d1_raw_mentions_path(text: str, path: str) -> bool:
    """A path token anywhere in raw text, heredoc bodies included."""
    forward = path.replace("\\", "/")
    return any(
        _d1_same_file(match.group(0).replace("\\", "/"), forward)
        for match in _D1_TOKEN_PATH.finditer(text)
    )


def _d1_detail_paths(value) -> list[str]:
    """Every path-looking string anywhere inside an action_detail payload."""
    paths: list[str] = []
    if isinstance(value, str):
        if ("/" in value or "\\" in value) and " " not in value.strip():
            paths.append(value)
        return paths
    if isinstance(value, list):
        for item in value:
            paths.extend(_d1_detail_paths(item))
        return paths
    if isinstance(value, dict):
        for item in value.values():
            paths.extend(_d1_detail_paths(item))
    return paths


def _d1_uses_path(node: "BehaviorNode", path: str) -> bool:
    """Whether this execution used the file without being a write to it.

    A shell command naming the file in a read/use position, and a check-style
    tool call bound to the file (``get_errors``, ``check_*``, ``runTests``),
    both count as use: the earlier write was not discarded unread.
    """
    keys = node.entity_keys or {}
    command = keys.get("action_command")
    commands = [command] if isinstance(command, str) and command.strip() else []
    if not commands and settings.enabled("RQ1_P_D1FP_EMBEDDED_CMD"):
        from src.engine.modeling.observation.evidence import (  # noqa: PLC0415
            _d1_embedded_commands,
        )
        commands = _d1_embedded_commands(keys.get("action_detail"))
    if commands:
        from src.engine.modeling.observation.evidence import (  # noqa: PLC0415
            _command_whole_file_target,
            _d1_heredoc_blocks,
            _d1_strip_heredoc_bodies,
        )
        # Segments that write this file are other writes, not uses of it; the
        # pair's "later write" is judged against them separately.  The rest of
        # the command still counts when it runs or names the file.
        forward = path.replace("\\", "/")
        for command in commands:
            blocks = iter(_d1_heredoc_blocks(command))
            stripped = _d1_strip_heredoc_bodies(command)
            for segment in re.split(r"&&|\|\||;|\n", stripped):
                if "<<" in segment:
                    # A heredoc invocation: judge its raw block (body included)
                    # for the write and for raw path mentions, then evaluate the
                    # invocation line alone.
                    block = next(blocks, "")
                    target = _command_whole_file_target(block)
                    if target and _d1_same_file(target.replace("\\", "/"), forward):
                        continue
                    if _d1_raw_mentions_path(block, path):
                        return True
                    segment = segment[: segment.index("<<")]
                target = _command_whole_file_target(segment)
                if target and _d1_same_file(target.replace("\\", "/"), forward):
                    continue
                _, write_tokens = _d1_path_tokens(segment)
                if any(_d1_same_file(token.replace("\\", "/"), forward)
                       for token in write_tokens):
                    continue
                eval_code = _d1_eval_code(segment)
                if _d1_command_runs(segment):
                    if eval_code is None:
                        return True
                    eval_head, code = eval_code
                    if (eval_head in _D1_SHELL_EVAL_HEADS and code != "-"
                            and (_d1_command_runs(code)
                                 or _d1_mentions_path(code, path))):
                        return True
                if _d1_mentions_path(segment, path):
                    return True
    tool = str(keys.get("tool_name") or "")
    operation = str(keys.get("operation") or "")
    if _D1_VIEW_TOOL.search(tool):
        # A browser/screenshot call views rendered output: the artifact the
        # write produced was exercised regardless of path binding.
        return True
    if operation not in _D1_CHECK_OPS and not _D1_CHECK_TOOL.search(tool):
        return False
    candidates = []
    file_path = keys.get("file_path")
    if isinstance(file_path, str) and file_path:
        candidates.append(file_path)
    raw = keys.get("action_detail")
    try:
        payload = json.loads(raw) if isinstance(raw, str) else None
    except (TypeError, ValueError):
        payload = None
    if isinstance(payload, (dict, list)):
        candidates.extend(_d1_detail_paths(payload))
    return any(
        _d3_read_covers_path(path, value.replace("\\", "/"))
        for value in candidates
    )


@lru_cache(maxsize=128)
def _d1_added_identifiers(raw: str) -> frozenset[str]:
    """The introduced identifiers of one complete edit, reused across prefixes."""
    from src.engine.modeling.observation.evidence import _detail_edit_pairs  # noqa: PLC0415

    pairs = _detail_edit_pairs(raw)
    if not pairs or raw.rstrip().endswith("...") or any(
        text.endswith("...") for pair in pairs for text in pair
    ):
        return frozenset()
    identifiers = lambda text: set(re.findall(r"[A-Za-z_$][\w$]*", text))
    return frozenset(identifiers("\n".join(new for old, new in pairs)) - identifiers(
        "\n".join(old for old, new in pairs)
    ))


_D1_QUOTED_KEY = re.compile(r"""['"][^'"\\]*['"](?=\s*:)""")


@lru_cache(maxsize=128)
def _d1_failure_identifiers(text: str, prompt: bool = False) -> frozenset[str]:
    """Identifiers in a failure report, reused when several writes meet it."""
    if prompt:
        text = text.removeprefix("prompt: ")
    # A quoted ``"error":`` key inside a pasted JSON or code sample is data,
    # not a failure report.
    probe = _D1_QUOTED_KEY.sub(" ", text)
    if not re.search(r"\b(?:[A-Za-z_]*Error|error|errors|failed|failure|exception)\b", probe, re.I):
        return frozenset()
    return frozenset(re.findall(r"[A-Za-z_$][\w$]*", text))


def _d1_rejected_write(first: "BehaviorNode", user: "BehaviorNode") -> bool:
    """A failure report naming an identifier introduced by the write rejects it."""
    text = ((user.what or "") if user.kind == "prompt"
            else "\n".join(_retry_result_texts(user)))
    identifiers = _d1_failure_identifiers(text, user.kind == "prompt")
    if not identifiers:
        return False
    raw = (first.entity_keys or {}).get("action_detail")
    if not isinstance(raw, str):
        return False
    return bool(_d1_added_identifiers(raw) & identifiers)


def _d1_user_words_between(
    graph: "CausalGraph", first: "BehaviorNode", second: "BehaviorNode", *, path: str,
    idx: "GraphIndex | None" = None,
) -> bool:
    """Whether the user's own new words between the two writes used the file.

    D.1's own barrier is a read, run or check of the file.  A new user message
    alone does not show that; when it names the file, it does (the earlier write
    was the starting point for the requested revision).
    """
    if idx is None:
        idx = GraphIndex(graph)
    if settings.enabled("RQ1_P_D1_UNREAD_OVERWRITE"):
        basename = path.rstrip("\\").rsplit("\\", 1)[-1]
        return any(
            first.when_start < node.when_start < second.when_start
            and node.kind in {"prompt", "tool_result"}
            and _a3_user_words(node)
            and not _d1_rejected_write(first, node)
            and any(
                _a3_text_names_path(text, path, basename)
                for text in (
                    ((node.what or "").removeprefix("prompt: "),)
                    if node.kind == "prompt"
                    else _retry_result_texts(node)
                )
            )
            for node in idx.nodes_between(first.when_start, second.when_start)
        )
    return any(
        first.when_start < node.when_start < second.when_start
        and node.kind in {"prompt", "tool_result"}
        and _a3_user_words(node)
        and not _d1_rejected_write(first, node)
        for node in idx.nodes_between(first.when_start, second.when_start)
    )


def _d1_barrier_between(
    graph: "CausalGraph",
    first: "BehaviorNode",
    second: "BehaviorNode",
    *,
    path: str,
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
    user_words: bool = True,
    idx: "GraphIndex | None" = None,
) -> bool:
    """A read of this file, a run/check, or the user's new words blocks D.1.

    A user message between the two writes means the earlier write was used as
    the starting point for a requested revision, so it was not discarded
    without use.  Task completion notices and teammate reports are not the
    user's own words (``_a3_user_words``).  A whole-file copy from another
    source replaces the earlier write wholesale, so ``user_words=False`` skips
    that one barrier (RQ1_P_A5_CP_OVERWRITE).
    """
    if idx is None:
        idx = GraphIndex(graph)
    if user_words and _d1_user_words_between(graph, first, second, path=path, idx=idx):
        return True
    start, end = first.when_start, second.when_start
    for node in idx.nodes_between(start, end):
        if node.node_id in {first.node_id, second.node_id}:
            continue
        if not start < node.when_start < end:
            continue
        if node.kind != "tool_execution":
            continue
        if _call_not_executed(graph, node, end, lifecycles, idx=idx):
            continue
        ended = _d3_end(node, lifecycles)
        if node.when_start > end or ended <= start:
            continue
        if _is_own_lifecycle(node, first) or _is_own_lifecycle(node, second):
            continue
        if _d1_reads_path(node, path) or _d1_uses_path(node, path):
            return True
    return False


def _d1_write_failed(node: "BehaviorNode") -> bool:
    """A failed or environment-blocked write proves no file change."""
    keys = node.entity_keys or {}
    return (keys.get("record_failed") == "true"
            or keys.get("environment_failure") == "true")


def _d1_result_delivered(
    node: "BehaviorNode",
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
) -> bool:
    """The call produced an outcome the write proof can rely on.

    ``_successful_result`` handles every protocol that models result nodes.
    Protocols recording delivery without result nodes (specstory-style
    traces) fall back to ``call_first_result_at`` plus the absence of any
    failure evidence; a call whose result is modelled but failed keeps the
    strict gate.
    """
    if _successful_result(node, lifecycles) is not None:
        return True
    tool_use_id = _tool_use_id(node)
    if not tool_use_id:
        return False
    members = lifecycles.get((str(node.session_id or ""), tool_use_id), ())
    results = [member for member in members if member.kind == "tool_result"]
    keys = node.entity_keys or {}
    if results:
        # A protocol that never resolves result status (harve-y records every
        # result as unknown) still proves delivery; any other non-successful
        # result keeps the strict gate.
        return (all(member.status == "unknown" for member in results)
                and keys.get("call_status") not in {"error", "not_executed"}
                and not _d1_write_failed(node))
    if keys.get("call_status") in {"error", "not_executed", None}:
        return False
    return keys.get("call_first_result_at") is not None and not _d1_write_failed(node)


def _d1_copy_write(node: "BehaviorNode") -> bool:
    """A shell write whose form copies or moves another file over this one.

    The A5 user-words exemption covers ``cp``/``mv``/``Move-Item``-style
    rewrites only: a generated-content write (``node -e ...toFile``,
    redirects, ``tee``) still counts the user's reaction as a use.
    """
    command = (node.entity_keys or {}).get("action_command")
    if not isinstance(command, str):
        return False
    from src.engine.modeling.observation.evidence import (  # noqa: PLC0415
        _d1_strip_heredoc_bodies,
    )
    for segment in re.split(r"&&|\|\||;|\n", _d1_strip_heredoc_bodies(command)):
        words = segment.strip().split()
        if words and _d1_head(words[0]) in _D1_MOVE_HEADS:
            return True
    return False


def _d1_pure_delete(node: "BehaviorNode") -> bool:
    """A write whose only effect is removing the file adds no content.

    ``*** Delete File`` on its own introduces no lines; when a later write
    recreates the file, the pair is a replace gesture, not discarded work.
    """
    detail = str((node.entity_keys or {}).get("action_detail") or "")
    return ("*** Delete File" in detail
            and "*** Add File" not in detail
            and "*** Update File" not in detail)


def _detect_verification_gap_spec(
    graph: "CausalGraph",
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
    *,
    idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """RQ1_A3_D1_SPEC: every later write that fully replaces an earlier one."""
    if idx is None:
        idx = GraphIndex(graph)
    facts: dict[str, RedundancyVerdict] = {}
    if idx.node_count() > 20_000:
        # A very large trace makes the pairwise barrier scan quadratic; skipping
        # D.1 is an abstention, not a guessed fact.
        return facts
    by_call: dict[str, "BehaviorNode"] = {}
    for node in idx.nodes_of_kind("tool_execution"):
        unit = (node.entity_keys or {}).get("call_id")
        if unit:
            by_call[str(unit)] = node
    for later in idx.nodes_of_kind("tool_execution"):
        raw = (later.entity_keys or {}).get("evidence_d1_overwritten_units")
        if not raw:
            continue
        try:
            units = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if not isinstance(units, list) or not _d1_result_delivered(later, lifecycles):
            continue
        if _d1_write_failed(later):
            continue
        path = (_normalized_file_path(later)
                or _normalize_file_path_value((later.entity_keys or {}).get("evidence_d1_path")))
        if not path:
            continue
        for unit in units:
            earlier = by_call.get(str(unit))
            if earlier is None or earlier.node_id == later.node_id:
                continue
            if not _d1_result_delivered(earlier, lifecycles):
                continue
            if _d1_write_failed(earlier) or _d1_pure_delete(earlier):
                continue
            # A compound write that itself runs, reads, or removes the file
            # afterwards (``cat > f; flutter test f; rm f``) closed the
            # artifact's lifecycle inside the same call: nothing is left
            # unread for the later write to overwrite.
            if _d1_uses_path(earlier, path):
                continue
            copy_overwrite = (
                settings.enabled("RQ1_P_A5_CP_OVERWRITE")
                and (later.entity_keys or {}).get("evidence_d1_whole_file") == "true"
                and _d3_tool_name(later) == "Bash"
                and _d1_copy_write(later)
            )
            if _d1_barrier_between(
                graph, earlier, later, path=path, lifecycles=lifecycles,
                user_words=not copy_overwrite, idx=idx,
            ):
                continue
            facts.setdefault(
                earlier.node_id,
                RedundancyVerdict(
                    verdict="REDUNDANT",
                    redundant_node_ids=[earlier.node_id],
                    category="idle_loop",
                    kind=kinds.VERIFICATION_GAP,
                    rationale=(
                        f"structural: verification_gap on {path!r} — later write "
                        f"{later.node_id!r} replaces every line the earlier write "
                        f"{earlier.node_id!r} added, with no intervening read "
                        "or run/check"
                    ),
                ),
            )
    return facts


def _exclude_unapplied_writes(facts, idx):
    """A guard-only receipt followed by *creation* is not an overwritten file."""
    if not facts:
        return facts
    calls = sorted(idx.nodes_of_kind("tool_execution"), key=lambda n: (n.when_start, n.node_id))
    for prior, later in zip(calls, calls[1:]):
        if prior.node_id not in facts or not _is_domestic(prior) or prior.session_id != later.session_id:
            continue
        if not (_domestic_is_write(prior) and _domestic_is_write(later)):
            continue
        path = _precondition_file_path(prior)
        if not path or path != _precondition_file_path(later):
            continue
        receipt = next(iter(_domestic_result_texts(idx, prior)), "").strip()
        if not re.fullmatch(r"Mimosa 发现高危[：:][^\n]{1,80}", receipt):
            continue
        created = next(iter(_domestic_result_texts(idx, later)), "").strip()
        if (created == f"File created successfully at: {path}" or
                created.startswith(f"File created successfully at: {path} (")):
            del facts[prior.node_id]
    return facts


def _detect_verification_gap(
    graph: "CausalGraph",
    undo_pairs: "list[_UndoPair] | None" = None,
    *,
    idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """Flag the EARLIER successful write once a later successful write
    provably covers it: a whole-file Write, or a native Edit replacing the
    prior Edit's entire nonempty new_string without retaining that text
    or any nonblank line it added (ignoring only trailing whitespace).
    Reads/checks of the file, unknown effects and possible same-file writes
    block the proof (see :func:`_d3_pair_proven`).

    A pair zero_info_undo proves is excluded: there the later write merely
    undoes the earlier one, and the undo fact already names the later write
    as the redundant one.

    With ``RQ1_A3_D1_SPEC`` the full-graph evidence collected by the builder
    is also consulted: any later write that removes every nonblank line the
    earlier write added (or rewrites the whole file), with no read of the
    file or run/check between them."""
    if idx is None:
        idx = GraphIndex(graph)
    facts: dict[str, RedundancyVerdict] = {}
    d1_spec = settings.enabled("RQ1_A3_D1_SPEC")

    reads_by_scope_path, writes_by_scope_path = _scoped_file_nodes(graph, idx=idx)
    proven_pairs = (
        undo_pairs if undo_pairs is not None else _zero_info_undo_pairs(graph, idx=idx)
    )
    lifecycles = idx.lifecycles()
    excluded_pairs = {
        (pair.prior_write_id, pair.superseding_write_id)
        for pair in proven_pairs
    }

    for (scope, path), writes in writes_by_scope_path.items():
        if len(writes) < 2:
            continue
        ordered = sorted(writes, key=lambda n: n.when_start)
        reads = sorted(reads_by_scope_path.get((scope, path), []), key=lambda n: n.when_start)
        read_times = [read.when_start for read in reads]

        for i in range(1, len(ordered)):
            prev_write = ordered[i - 1]
            this_write = ordered[i]
            later_tool = _d3_tool_name(this_write)
            if later_tool not in {"Write", "Edit"}:
                continue
            if not _d3_pair_proven(
                graph, prev_write, this_write, path, lifecycles, idx=idx
            ):
                continue
            # "A read lies in [prev, this]" is a range count; NaN endpoints
            # never matched the closed interval and still count as no read.
            if (prev_write.when_start != prev_write.when_start
                    or this_write.when_start != this_write.when_start):
                intervening_read = False
            else:
                intervening_read = bisect_left(
                    read_times, prev_write.when_start
                ) < bisect_right(read_times, this_write.when_start)
            if intervening_read:
                continue
            if (prev_write.node_id, this_write.node_id) in excluded_pairs:
                continue
            facts[prev_write.node_id] = RedundancyVerdict(
                verdict="REDUNDANT",
                redundant_node_ids=[prev_write.node_id],
                category="idle_loop",
                kind=kinds.VERIFICATION_GAP,
                rationale=(
                    f"structural: verification_gap on {path!r} — later Edit replaces exactly the text the earlier Edit wrote "
                    f"({this_write.node_id!r}) with no intervening read"
                    if later_tool == "Edit" else
                    f"structural: verification_gap on {path!r} — superseded "
                    f"by write {this_write.node_id!r} with no intervening read"
                ),
            )

    if d1_spec:
        for node_id, verdict in _detect_verification_gap_spec(
            graph, lifecycles, idx=idx
        ).items():
            facts.setdefault(node_id, verdict)
    return _exclude_unapplied_writes(facts, idx)


_D1_RUN_COMMAND = re.compile(
    r"\b(?:pytest|py\.test|tox|nox|unittest"
    r"|cargo\s+(?:test|check|clippy|build|run|install|bench|doc|fmt)"
    r"|npm\s+(?:test|run|exec)|yarn\s+(?:test|run|build)|pnpm\s+(?:test|run|build)"
    r"|make|cmake|ninja|bazel|gradle|mvn"
    r"|go\s+(?:test|build|run|vet)"
    r"|python[0-9.]*\s+\S+\.py|node\s+\S+\.(?:js|ts)"
    r"|tsc|eslint|lint|ruff|flake8|mypy|pylint"
    r"|rustfmt|gofmt|black|isort|prettier"
    r"|just|task|dotnet\s+(?:test|build|run)|swift\s+(?:test|build)|mix\s+test)\b",
    re.IGNORECASE)
# Files a build/test/lint command can exercise: source files plus the build
# manifests and config it reads.  Running a project check says nothing about a
# note/markdown file, so only these count as a use of the file.
_D1_SOURCE_SUFFIXES = frozenset({
    ".py", ".rs", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".go",
    ".java", ".kt", ".kts", ".c", ".cc", ".cpp", ".cxx", ".h", ".hh",
    ".hpp", ".rb", ".php", ".cs", ".swift", ".m", ".mm", ".scala",
    ".sh", ".bash", ".zsh", ".sql", ".vue", ".svelte", ".ex", ".exs",
    ".erl", ".hs", ".lua", ".pl", ".r", ".jl",
    ".toml", ".json", ".json5", ".yaml", ".yml", ".ini", ".cfg", ".conf",
    ".lock", ".xml", ".gradle", ".mod", ".sum", ".csproj", ".sln", ".props",
    ".targets", ".cmake", ".mk", ".bzl",
    # fix1126-g N2-1: exercised like .ini/.conf/.yaml by the project's tooling
    ".properties", ".html", ".htm", ".wit",
    # fix1126-g damage narrowing: assembly sources are build inputs too
    # (alix m0972: make after an apply_patch of stage2.asm is not a repeat)
    ".asm", ".s", ".S", ".inc",
})
_D1_SOURCE_NAMES = frozenset({
    "makefile", "gnumakefile", "cmakelists.txt", "dockerfile", "justfile",
    "build.gradle", "pom.xml", "package.json", "cargo.toml", "pyproject.toml",
})
_D1_PATCH_FILE = re.compile(
    # C-006: the path is one line.  With re.S, `(.+)` used to swallow the
    # whole hunk body (the lazy body then stayed empty), so every multi-line
    # patch produced a bogus path and no old/new lines.
    r"^\*\*\* (Add|Update|Delete) File: ([^\n]+)\r?\n(.*?)"
    r"(?=^\*\*\* (?:Add|Update|Delete) File:|^\*\*\* End Patch|\Z)",
    re.M | re.S)
# The historical expression, kept for native apply_patch calls whose old
# behaviour is part of the accepted baseline (attr95-1128 C-006 narrowing:
# the fixed expression is used only for Codex ``exec``-wrapped patches).
_D1_PATCH_FILE_LEGACY = re.compile(
    r"^\*\*\* (Add|Update|Delete) File: (.+)\n(.*?)"
    r"(?=^\*\*\* (?:Add|Update|Delete) File:|^\*\*\* End Patch|\Z)",
    re.M | re.S)
# Not the user's own words: harness notifications, local commands, hooks.
_D1_NOT_USER = re.compile(
    r"<task-notification>|<local-command|<command-name>|<command-message>"
    r"|<command-args>|<user-prompt-submit-hook>|<system-reminder>"
    r"|<post-tool-use|hook feedback", re.IGNORECASE)
# newh-r2-1129: ZCode records its own TodoWrite reminder as a prompt row.  It
# is harness feedback, not a user reaction, and it was ending every D.1 proof
# in the ZCode traces (the labels say "no user reaction" on those units).
_D1_HARNESS_REMINDER = re.compile(
    r"\A\s*The TodoWrite tool hasn't been used recently"
    r"|\A\s*The TodoWrite tool has not been used recently"
    r"|\A\s*Note: the TodoWrite", re.IGNORECASE)


def _d1_norm(path) -> str:
    return str(path).replace("\\", "/").rstrip("/")


def _codex_exec_detail(parsed: object) -> dict | None:
    """Decode a Codex ``exec`` code-mode action detail into its single nested call.

    The adapter already decodes ``tools.*`` call sites (``codex_exec_nested_calls``);
    the graph node however keeps the raw JS program as ``action_detail``.  The
    D.1/B.1 rules need the call the adapter adapted to, not the JS text: the
    patch body carries real newlines there, while the JS string has ``\\n``
    escapes the patch parser cannot read.  Specific fix (attr95-1128 C-001);
    only a single decoded call is used, exactly like ``_adapt_codex``.
    """
    code = parsed if isinstance(parsed, str) else (
        parsed.get("code") if isinstance(parsed, dict) else None)
    if not isinstance(code, str) or not code.strip():
        return None
    try:
        from src.engine.modeling.observation.formats import codex_exec_nested_calls
        calls = codex_exec_nested_calls(code)
    except Exception:  # noqa: BLE001 - a decoder failure keeps the old reading
        return None
    if not calls or len(calls) != 1:
        return None
    name, params = calls[0]
    if not isinstance(params, dict):
        return None
    if name == "apply_patch" and isinstance(params.get("patch"), str):
        return {"patch": params["patch"], "__codex_exec__": True}
    if name in {"exec_command", "shell_command"} and isinstance(params.get("cmd"), str):
        return {**params, "__codex_exec__": True}
    return None


def _d1_params(node: "BehaviorNode") -> dict:
    detail = (node.entity_keys or {}).get("action_detail")
    if not isinstance(detail, str):
        return {}
    try:
        parsed = json.loads(detail)
    except ValueError:
        return {"patch": detail}
    if isinstance(parsed, dict):
        decoded = None if _is_domestic(node) else _codex_exec_detail(parsed)
        return decoded if decoded is not None else parsed
    if isinstance(parsed, str):
        decoded = None if _is_domestic(node) else _codex_exec_detail(parsed)
        return decoded if decoded is not None else {"patch": parsed}
    return {}


def _d1_command(params: dict) -> str:
    value = params.get("cmd") or params.get("command") or ""
    if isinstance(value, list):
        return (value[-1] if len(value) > 2 and value[-2] in ("-lc", "-c")
                else str(value))
    return str(value)


def _d1_writes(node: "BehaviorNode") -> list:
    """Every ``(path, old, new, whole_file)`` write a call's detail carries:
    native edit pairs, whole-file writes, and patch ``*** * File`` sections
    (including ones inside a shell heredoc).

    fix1126-d: a ``*** Delete File`` is a whole-file clearing write
    (attr-pri2 P2-5); Copilot IDE's camelCase ``oldString``/``newString``
    edit fields and a ``git checkout``/``restore``/``rm`` of a path are
    whole-file writes too (attr-pri4 P4-2).
    """
    params = _d1_params(node)
    path = params.get("file_path") or params.get("path") or params.get("filePath")
    if "old_string" in params and path:
        return [(path, params["old_string"], str(params.get("new_string", "")), False)]
    # newh-r4-1129 (domestic): WorkBuddy's replace_in_file exports the edit
    # pair as old_str/new_str.  Without this branch its edit chains are
    # invisible to the D.1 line ledger (mDh0oxIj9Y m0003c02 -> m0003c22 was
    # the remaining D.1 false negative).
    if (_is_domestic(node) and path
            and not str(path).startswith(("http://", "https://"))
            and ("old_str" in params or "new_str" in params)):
        return [(path, str(params.get("old_str", "")),
                 str(params.get("new_str", "")), False)]
    if (_tool_name(node) or "") in ("Write", "create_file", "write_file") and path:
        return [(path, "", str(params.get("content", "")), True)]
    text = params.get("patch") or params.get("input") or _d1_command(params)
    out = []
    pattern = _D1_PATCH_FILE if params.get("__codex_exec__") else _D1_PATCH_FILE_LEGACY
    for match in pattern.finditer(str(text)):
        kind, path, body = match.groups()
        if kind == "Delete":
            out.append((path, "", "", True))
            continue
        old = "\n".join(line[1:] for line in body.splitlines() if line.startswith("-"))
        new = "\n".join(line[1:] for line in body.splitlines() if line.startswith("+"))
        out.append((path, old, new, kind == "Add"))
    if out:
        return out
    camel_path = (params.get("filePath") or params.get("file_path") or params.get("path")
                  or params.get("target_file") or params.get("targetFile"))
    if isinstance(camel_path, str) and camel_path.strip() \
            and ("oldString" in params or "newString" in params):
        return [(camel_path, str(params.get("oldString") or ""),
                 str(params.get("newString") or ""), False)]
    command = _d1_command(params)
    if command:
        from src.engine.detection.redundancy import fixes_1126d  # noqa: PLC0415

        # newh-r2-1129 (domestic): an ``rm -f x`` followed by more lines is a
        # compound script; only the first segment's operands are its targets.
        # Feeding the whole script to the word splitter turned every later
        # token (the script the line ran, `2>&1`, ...) into a whole-file
        # write, so running a written script looked like overwriting it
        # (ZCode 80d78ab3 d1_lines false positives).
        scope = (fixes_1126d._first_shell_segment(command)
                 if _is_domestic(node) else command)
        # fix1126-d narrowing: deleting/restoring a documentation or memory
        # note is not the D.1 overwrite the pilot labels reject (winksaville
        # feedback_*.md were label 0); code/config paths keep the rule.
        targets = [target for target in fixes_1126d.restore_targets(scope)
                   if not str(target).casefold().endswith(
                       (".md", ".markdown", ".mdx", ".txt", ".rst", ".adoc"))]
        return [(target, "", "", True) for target in targets]
    return out


_D1_SCRIPT_RUN = re.compile(
    r"\b(?:python[0-9.]*|node|ruby|perl|lua|php|bash|sh|zsh)\s+"
    r"(?:-{1,2}[\w-]+\s+)*(?:\S*/)?(?P<name>[\w.-]+\.(?:py|js|mjs|cjs|ts|rb|pl|lua|php|sh))\b",
    re.IGNORECASE)
_D1_PROJECT_RUN = re.compile(
    r"\b(?:pytest|py\.test|tox|nox|unittest"
    r"|cargo\s+(?:test|check|clippy|build|run|install|bench|doc|fmt)"
    r"|npm\s+(?:test|run|exec)|yarn\s+(?:test|run|build)|pnpm\s+(?:test|run|build)"
    r"|make|cmake|ninja|bazel|gradle|mvn"
    r"|go\s+(?:test|build|run|vet)"
    r"|tsc|eslint|lint|ruff|flake8|mypy|pylint"
    r"|rustfmt|gofmt|black|isort|prettier"
    r"|just|task|dotnet\s+(?:test|build|run)|swift\s+(?:test|build)|mix\s+test)\b",
    re.IGNORECASE)


_D1_DOMESTIC_PROJECT_RUN = re.compile(
    r"\bflutter\s+(?:run|build|test|analyze|pub)\b"
    r"|\bdart\s+(?:analyze|test|run|compile)\b",
    re.IGNORECASE)


def _domestic_runs_named_script(command: str, path: str) -> bool:
    """A quoted/``.exe`` interpreter run names this script first.

    WorkBuddy runs ``"C:/…/python.exe" build_forecast.py``; ``python[0-9.]*``
    in the released regex stops at ``.exe``, so the printed script would not
    count as run (D.1 false positive m0003c21).
    """
    base = str(path or "").replace("\\", "/").rsplit("/", 1)[-1]
    if not base or not command:
        return False
    pattern = (
        r"(?:python[0-9.]*(?:\.exe)?|node(?:\.exe)?|bash(?:\.exe)?|sh|zsh|"
        r"ruby|perl|lua|php)[\"']?\s+(?:-{1,2}[\w-]+\s+)*[\"']?(?:\S*/)?"
        + re.escape(base) + r"(?![\w-])")
    return bool(re.search(pattern, command, re.IGNORECASE))


def _d1_run_uses_file(command: str, path: str, *, domestic: bool = False) -> bool:
    """A project build/test/lint command exercises a source file's content."""
    slash_path = str(path or "").replace("\\", "/")
    if domestic and command and _domestic_runs_named_script(command, path):
        return True
    if command and _D1_RUN_COMMAND.search(command):
        base = slash_path.rsplit("/", 1)[-1].casefold()
        if domestic and _D1_SCRIPT_RUN.search(command) and not _D1_PROJECT_RUN.search(command):
            # newh-r2-1129: a single-script runner exercises the script it
            # names, not every .py file in the project.  `python probe.py`
            # between two writes of search.py used to count as a use of
            # search.py (ZCode 085ae228 D.1 false negatives).
            named = {match.group("name").casefold()
                     for match in _D1_SCRIPT_RUN.finditer(command)}
            if base in named:
                return True
            stem = base.rsplit(".", 1)[0]
            # A runner named after the file (test-garden-skin.mjs) is a test
            # of it; that is a recorded run of the file (48b8a699 m0165).
            if len(stem) >= 4 and any(stem in name for name in named):
                return True
            return False
        if base in _D1_SOURCE_NAMES:
            return True
        suffix = ("." + base.rsplit(".", 1)[-1]) if "." in base else ""
        if suffix in _D1_SOURCE_SUFFIXES:
            return True
    if domestic and command and _D1_DOMESTIC_PROJECT_RUN.search(command):
        # Flutter/Dart builds compile the project's sources (16f279 edits
        # followed by `flutter build apk` were D.1 false positives).
        base = slash_path.rsplit("/", 1)[-1].casefold()
        suffix = ("." + base.rsplit(".", 1)[-1]) if "." in base else ""
        if suffix == ".dart" or suffix in _D1_SOURCE_SUFFIXES or base in _D1_SOURCE_NAMES:
            return True
    if domestic and command:
        # A CLI tool reads its own config file: `codex exec` uses
        # ~/.codex/config.toml (b5ebff6b m0016/m0023 label 0).
        parts = slash_path.casefold().split("/")
        if len(parts) >= 2 and parts[-1] in {
                "config.toml", "config.json", "config.yaml", "config.yml", ".env"}:
            tool = parts[-2].strip(".")
            if tool and re.search(rf"\b{re.escape(tool)}\b", command):
                return True
    from src.engine.detection.redundancy import fixes_1126d  # noqa: PLC0415

    return fixes_1126d.d1_run_uses_file_extra(command, path)


def _d1_user_messages(
    idx: "GraphIndex", *, ignore_harness_reminders: bool = False,
) -> list[tuple[float, str]]:
    out = []
    for node in idx.nodes_of_kind("prompt"):
        text = node.what or ""
        text = text.removeprefix("prompt: ")
        if not text.strip() or _D1_NOT_USER.search(text):
            continue
        if (ignore_harness_reminders
                and str(node.session_id or "").startswith("newh-")
                and _D1_HARNESS_REMINDER.search(text)):
            continue
        out.append((node.when_start or 0.0, text))
    out.sort()
    return out


def _d1_user_reacts(
    messages: list[tuple[float, str]], start: float, end: float,
) -> bool:
    """A new user message before the first replacement ends the proof.

    Casebook D1.1 requires no user reaction between the two writes; anything
    the user says there shows the work was still being steered, so the later
    write is not a silent overwrite of work that already finished.
    """
    if end <= start:
        return False
    for position, _text in messages:
        if position < start:
            continue
        if position >= end:
            break
        return True
    return False


def _discarded_newline_edit(graph, idx):
    """A following native edit reinstates the only character removed."""
    facts = {}
    calls = sorted(idx.nodes_of_kind("tool_execution"), key=lambda n: (n.when_start, n.node_id))
    for first, later in zip(calls, calls[1:]):
        if not _is_domestic(first) or first.session_id != later.session_id:
            continue
        if not (_domestic_is_edit(first) and _domestic_is_edit(later)):
            continue
        path, old, new = _domestic_edit_fields(first)
        if not path or not new or old != new + "\n":
            continue
        target, before, after = _domestic_edit_fields(later)
        if target != path or before != new or old not in after:
            continue
        if not all(_domestic_write_succeeded(idx, n) for n in (first, later)):
            continue
        if _domestic_result_end(idx, first) >= later.when_start:
            continue
        if _d1_user_words_between(graph, first, later, path=path, idx=idx):
            continue
        facts[first.node_id] = RedundancyVerdict(
            verdict="REDUNDANT", redundant_node_ids=[first.node_id], category="idle_loop",
            kind=kinds.VERIFICATION_GAP,
            rationale=f"structural: next edit {later.node_id!r} restored the removed newline",
        )
    return facts


def _added_lines_overwritten(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """Every nonblank line a successful write added is gone before any use.

    The ledger itself lives in :mod:`fixes_1126d` (fix1126-d merged the
    attr-pri3 full-file-write rule and the attr-pri4 rules 1-4 into it: the
    camelCase edit fields, checkout/restore/rm as whole-file writes,
    delete-then-recreate, the direct-reaction user barrier, and path identity
    through ``_d1_same_file``).
    """
    from src.engine.detection.redundancy import fixes_1126d  # noqa: PLC0415

    if idx is None:
        idx = GraphIndex(graph)
    facts = fixes_1126d.added_lines_overwritten(graph, idx=idx)
    facts.update(_discarded_newline_edit(graph, idx))
    return _exclude_unapplied_writes(facts, idx)


# ---------------------------------------------------------------------------
# Detector: blind_retry
# ---------------------------------------------------------------------------


def _bash_command_mentions_target(command: str, target: str) -> bool:
    """Return whether a Bash command names the exact observable target path."""
    command_normalized = command.casefold().replace("/", "\\")
    target_normalized = target.casefold().replace("/", "\\").removeprefix("file:")
    target_variants = {
        target_normalized,
        target_normalized.split("#", 1)[0],
    } - {""}
    if "\\" in target_normalized:
        return any(value in command_normalized for value in target_variants)

    for value in target_variants:
        if re.search(
            rf"(?<![A-Za-z0-9_.-]){re.escape(value)}(?![A-Za-z0-9_.-])",
            command_normalized,
        ):
            return True
    return False




_RETRY_HOOK_CHANGE = re.compile(
    r"files were modified by this hook"
    r"|PreToolUse:\w+ hook error: \[[^\]]*security_reminder_hook\.py\]",
    re.IGNORECASE,
)
_GH_PR_CHECKS = re.compile(
    r"\A\s*(?:sleep\s+\d+(?:\.\d+)?\s*&&\s*)?gh\s+pr\s+checks(?=\s|$)",
)


def _retry_result_texts(result) -> tuple[str, ...]:
    """Result texts decoded to their payloads.

    A JSON ``{"output": …, "metadata"/"exit_code": …}`` or ``failed in sandbox
    … exit code: N, stdout: …`` wrapper is transport, not the error itself:
    the payload is what exclusion and failure patterns must see.
    """
    from src.engine.detection.redundancy.result_comparison import (  # noqa: PLC0415
        result_envelope_output,
    )
    texts = ((result.what or "").removeprefix("tool result: "),
             (result.entity_keys or {}).get("result_excerpt", ""))
    out = []
    for text in texts:
        payload = result_envelope_output(text)
        match = re.match(
            r"failed in sandbox .*?exit code:\s*-?\d+, stdout:\s*([\s\S]*)", payload)
        out.append(match.group(1).replace(", stderr:", "\n", 1) if match else payload)
    return tuple(out)


def _precondition_file_path(node) -> str | None:
    keys = node.entity_keys or {}
    value = keys.get("file_path") or keys.get("notebook_path")
    return str(value).replace("\\", "/") if value else None


_SAME_PREMISE_PREFIX = 80
_SAME_PREMISE_MIN_PREFIX = 12
_SAME_PREMISE_QUOTED = re.compile(
    r"'[^'\n]*'|\"[^\"\n]*\"|`[^`\n]*`|“[^”\n]*”|‘[^’\n]*’"
)
_SAME_PREMISE_PATH_TOKEN = re.compile(
    r"(?:[A-Za-z]:[\\/]|\\\\|\.{0,2}[\\/])[^\s'\"`\x00]*"
    r"|[^\s'\"`\x00]*[\\/][^\s'\"`\x00]*"
)
_SAME_PREMISE_PRESERVED_QUOTE = re.compile(r"\x00(z+)\x00")
_SAME_PREMISE_NUMBER = re.compile(r"\d+")
_SAME_PREMISE_SHELL_BUILTINS = frozenset(
    {
        "cd", "export", "set", "unset", "source", ".", "then", "do", "done",
        "if", "elif", "else", "fi", "for", "while", "until", "{", "}", "(", ")",
        "!", "true", "false", ":",
    }
)
_SAME_PREMISE_ENV_ASSIGNMENT = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*=")


def _same_premise_detail(call) -> dict:
    raw = (call.entity_keys or {}).get("action_detail")
    if not isinstance(raw, str) or not raw:
        return {}
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _same_premise_file_path(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return posixpath.normpath(value.strip().replace("\\", "/"))


def _same_premise_windows_path(path: str) -> bool:
    return bool(re.match(r"\A[A-Za-z]:/", path) or path.startswith("//"))


def _same_premise_file_target_equal(first: str, second: str) -> bool:
    from src.engine.modeling.observation.evidence import may_be_same_file

    if first == second:
        return True
    if _same_premise_windows_path(first) or _same_premise_windows_path(second):
        return may_be_same_file(first.casefold(), second.casefold())
    return may_be_same_file(first, second)


def _same_premise_file_paths(call) -> set[str]:
    keys = call.entity_keys or {}
    values: list[object] = [keys.get("file_path"), keys.get("notebook_path")]
    detail = _same_premise_detail(call)
    values.extend((detail.get("file_path"), detail.get("notebook_path"), detail.get("path")))
    return {
        path for value in values
        if (path := _same_premise_file_path(value)) is not None
    }


def _same_premise_url(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = unquote(value.strip())
    try:
        parts = urlsplit(text)
    except ValueError:
        return text.rstrip("/")
    return urlunsplit(
        (
            parts.scheme.lower(),
            parts.netloc.lower(),
            parts.path.rstrip("/"),
            parts.query,
            parts.fragment,
        )
    )


def _same_premise_urls(call) -> set[str]:
    detail = _same_premise_detail(call)
    values: list[object] = []
    for key in ("url", "urls", "uri"):
        value = detail.get(key)
        if isinstance(value, list):
            values.extend(value)
        else:
            values.append(value)
    return {
        url for value in values
        if (url := _same_premise_url(value)) is not None
    }


def _same_premise_shell_program(command: object) -> str | None:
    if not isinstance(command, str) or not command.strip():
        return None
    words: list[str] = []
    try:
        from src.engine.balance.shell_forms import _segments  # noqa: PLC0415

        segments = _segments(command, sequences=True)
    except (TypeError, ValueError):
        segments = None
    if segments is not None:
        for segment in segments:
            for stage in segment:
                candidate = list(stage)
                while candidate and _SAME_PREMISE_ENV_ASSIGNMENT.match(candidate[0]):
                    candidate.pop(0)
                if candidate and candidate[0] not in _SAME_PREMISE_SHELL_BUILTINS:
                    words.append(candidate[0])
        if not words:
            return None
    else:
        words = command.split()
    for word in words:
        if word in {"&&", "||", ";", "|", "&"}:
            break
        if _SAME_PREMISE_ENV_ASSIGNMENT.match(word):
            continue
        name = word.strip("'\"").replace("\\", "/").rsplit("/", 1)[-1]
        if name.casefold().endswith(".exe"):
            name = name[:-4]
        if name and name not in _SAME_PREMISE_SHELL_BUILTINS:
            return name.casefold()
    return None


def _same_premise_tool(call) -> str:
    return (_tool_name(call) or "").casefold()


def _same_premise_web_like(tool: str) -> bool:
    return any(part in tool for part in ("web", "fetch", "browse", "search", "http", "url"))


def _same_premise_target(call, failure_texts: tuple[str, ...]) -> tuple | None:
    tool = _same_premise_tool(call)
    if not tool:
        return None
    command = (call.entity_keys or {}).get("action_command")
    if isinstance(command, str) and command.strip():
        program = _same_premise_shell_program(command)
        if program:
            return ("program", program)
    paths = _same_premise_file_paths(call)
    if paths:
        return ("file", tuple(sorted(paths)))
    urls = _same_premise_urls(call)
    if urls:
        return ("url", tuple(sorted(urls)))
    detail = _same_premise_detail(call)
    for key in ("subagent_type", "agent_type"):
        value = detail.get(key)
        if isinstance(value, str) and value.strip():
            return ("agent", tool, value.strip().casefold())
    if any(_SAME_PREMISE_PARAMETER_ERROR.search(text) for text in failure_texts):
        return ("tool", tool)
    return None


def _same_premise_target_equal(first: tuple, second: tuple) -> bool:
    if first[0] != second[0]:
        return False
    if first[0] == "file":
        if len(first[1]) != len(second[1]):
            return False
        return all(
            any(_same_premise_file_target_equal(left, right) for right in second[1])
            for left in first[1]
        )
    return first == second


def _same_premise_argument_texts(call) -> tuple[str, ...]:
    """Every literal string the call passed as an argument."""
    keys = call.entity_keys or {}
    values: list[object] = [
        keys.get("action_command"), keys.get("file_path"), keys.get("notebook_path"),
    ]
    detail = _same_premise_detail(call)
    if detail:
        def collect(value: object) -> None:
            if isinstance(value, str):
                values.append(value)
            elif isinstance(value, dict):
                for item in value.values():
                    collect(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    collect(item)

        collect(detail)
    else:
        raw = keys.get("action_detail")
        if isinstance(raw, str):
            values.append(raw)
    return tuple(value for value in values if isinstance(value, str) and value)


def _same_premise_error_text(text: str) -> str:
    """The error body of a Codex result, without its transport wrapper."""
    from src.engine.modeling.observation.builder import (  # noqa: PLC0415
        _result_fingerprint_text,
    )

    cleaned = _result_fingerprint_text(text)
    if cleaned == text:
        return text
    body: list[str] = []
    in_output = False
    for line in cleaned.splitlines(keepends=True):
        if line.strip() in {"Output:", "Final output:"}:
            in_output = True
            continue
        if in_output:
            body.append(line)
    return "".join(body)


def _same_premise_error_prefix(result, call) -> str:
    texts = [text for text in _retry_result_texts(result)
             if isinstance(text, str) and text.strip()]
    if not texts:
        return ""
    text = _same_premise_error_text(max(texts, key=len))
    # A quoted part that is one of this call's own arguments is the premise
    # being tested; keep it so different inputs do not share an opening.
    arguments = _same_premise_argument_texts(call)
    preserved: list[str] = []

    def keep_argument_quote(match: re.Match[str]) -> str:
        quoted = match.group(0)[1:-1]
        if quoted and any(quoted in argument for argument in arguments):
            preserved.append(quoted)
            return "\x00" + "z" * len(preserved) + "\x00"
        return " "

    text = _SAME_PREMISE_QUOTED.sub(keep_argument_quote, text)
    text = _SAME_PREMISE_PATH_TOKEN.sub(" ", text)
    text = _SAME_PREMISE_NUMBER.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip().casefold()
    if preserved:
        text = _SAME_PREMISE_PRESERVED_QUOTE.sub(
            lambda match: preserved[len(match.group(1)) - 1].casefold(), text)
    return text[:_SAME_PREMISE_PREFIX]


def _same_premise_error_opening(first: str, second: str) -> bool:
    if not first or not second:
        return False
    length = min(len(first), len(second), _SAME_PREMISE_PREFIX)
    return length >= _SAME_PREMISE_MIN_PREFIX and first[:length] == second[:length]


def _same_premise_failure_excluded(call, result, target: tuple, *, later: bool = False) -> bool:
    texts = tuple(_retry_result_texts(result))
    if _premise_platform_failure(result) or _same_premise_test_output(result):
        return True
    if later and any(_SAME_PREMISE_FORMAT_FAILURE.search(text) for text in texts):
        # The judged call's own request was rejected as malformed: the agent
        # changed the request and the tool rejected its form.  A prior format
        # rejection may still show the format was known before, so this only
        # exempts the later side; identical repeats stay C.1 (blind_retry).
        return True
    if any(
        tool_result_refusal(text)
        or TOOL_CALL_USER_REJECTED.search(text)
        or TOOL_CALL_USER_INTERRUPTED.search(text)
        or TOOL_CALL_CANCELLED.search(text)
        or _A3_PERMISSION_DENIED.search(text)
        for text in texts
    ):
        return True
    web_like = target[0] == "url" or _same_premise_web_like(_same_premise_tool(call))
    if web_like and any(_SAME_PREMISE_WEB_STATUS.search(text) for text in texts):
        return False
    return _retry_failure_excluded(call, result)


_PREMISE_PLATFORM_FAILURE = re.compile(
    r"\bsandbox\b[^\n]*(?:fail|error|denied|not permitted)"
    r"|(?:fail|error|denied)[^\n]*\bsandbox\b|failed RTM_[A-Z_]+"
    r"|namespace[^\n]*(?:failed|not permitted)"
    r"|invalid tool call|declaring permissions:|convert tool call for permissions:",
    re.IGNORECASE,
)
_SAME_PREMISE_FORMAT_FAILURE = re.compile(
    r"Invalid patch hunk|is not a valid hunk header"
    r"|invalid hunk|hunk header is invalid|malformed (?:patch|hunk)",
    re.IGNORECASE,
)
_PREMISE_ERROR_LINE = re.compile(
    r"\b\w*(?:Error|Exception):|no such file or directory|command not found"
    r"|not recognized as|is not recognized|cannot find|does not exist|permission denied"
    r"|not permitted|not been read|read it first|invalid (?:argument|parameter|format)"
    r"|missing (?:argument|required)|unexpected token|not under version control"
    r"|already exists|no changes? to make|maximum allowed|refusing to run|password is required"
    r"|\bfatal:|\berror:|tool says .+ before retrying",
    re.IGNORECASE,
)
_PREMISE_MISSING_COMMAND = (
    re.compile(r"^['\"][^\n]+['\"] is not recognized as an internal or external command,?$", re.IGNORECASE),
    re.compile(r"^(?:[^:\n]+:\s*(?:line\s+)?\d+:\s*)?[^:\s]+:\s*(?:command )?not found$", re.IGNORECASE),
    re.compile(r"^(?:[^:\n]+:\s*(?:line\s+)?\d+:\s*)?command not found:\s*\S+$", re.IGNORECASE),
    re.compile(r"^(?:[^:\n]+:\s*)?The term ['\"][^'\"\n]+['\"] is not recognized as the name of a cmdlet, function, script file, or.*$", re.IGNORECASE),
)


def _premise_platform_failure(result) -> bool:
    return any(_PREMISE_PLATFORM_FAILURE.search(text)
               or (_ENVIRONMENT_FAILURE.search(text) and not _SAME_PREMISE_WEB_STATUS.search(text))
               for text in _retry_result_texts(result))


def _same_premise_failure_identity(result) -> tuple[str, ...] | None:
    """Literal stated errors, keeping the missing path/command and format details."""
    from src.engine.detection.redundancy.result_comparison import result_body

    text = result_body(_same_premise_error_text(max(_retry_result_texts(result), key=len)))
    lines = []
    for line in text.splitlines():
        missing = next((index for index, pattern in enumerate(_PREMISE_MISSING_COMMAND)
                        if pattern.fullmatch(line.strip())), None)
        if missing is not None:
            lines.append(f"shell-command-missing:{missing}")
            continue
        if not _PREMISE_ERROR_LINE.search(line):
            continue
        line = re.sub(r"^(.+?):\d+:\d+:\s*", r"\1: ", line)
        line = re.sub(r"^\s*[^\s:]+:(?:\s*line\s+)?\d+:\s*", "", line)
        lines.append(line.strip())
    return tuple(lines) if lines else None


def _same_premise_call_material(call, lifecycles) -> tuple[str, str] | None:
    nodes = lifecycles.get((str(call.session_id or ""), _tool_use_id(call)), ())
    for key in ("tool_input_hash", "action_identity"):
        for node in nodes:
            value = (node.entity_keys or {}).get(key)
            if isinstance(value, str) and value:
                return key, value
    for key in ("action_detail", "action_command"):
        for node in nodes:
            value = (node.entity_keys or {}).get(key)
            if isinstance(value, str) and value:
                return key, value
    return None


def _same_premise_arguments_identical(first, second, lifecycles) -> bool:
    left = _same_premise_call_material(first, lifecycles)
    right = _same_premise_call_material(second, lifecycles)
    if left is None or right is None or left[0] != right[0]:
        return True
    return left[1] == right[1]


def _same_premise_node_touches_target(node, target: tuple) -> bool:
    kind = target[0]
    if kind == "file":
        for path in _same_premise_file_paths(node):
            if any(_same_premise_file_target_equal(path, value) for value in target[1]):
                return True
        for touched in _touched_file_paths(node):
            normalized = _same_premise_file_path(touched)
            if normalized and any(
                _same_premise_file_target_equal(normalized, value) for value in target[1]
            ):
                return True
        command = (node.entity_keys or {}).get("action_command")
        if isinstance(command, str) and any(
            _bash_command_mentions_target(command, value) for value in target[1]
        ):
            return True
        return False
    if kind == "url":
        if _same_premise_urls(node) & set(target[1]):
            return True
        command = (node.entity_keys or {}).get("action_command")
        return isinstance(command, str) and any(value in command for value in target[1])
    if kind == "program":
        command = (node.entity_keys or {}).get("action_command")
        return _same_premise_shell_program(command) == target[1]
    if kind == "agent":
        return (_same_premise_tool(node) == target[1]
                and _same_premise_target(node, ()) == target)
    if kind == "tool":
        return _same_premise_tool(node) == target[1]
    return False


def _same_premise_barrier(
    graph: "CausalGraph", prior, prior_result, later, target: tuple, lifecycles,
    *, idx: "GraphIndex | None" = None,
) -> bool:
    if idx is None:
        idx = GraphIndex(graph)
    for node in idx.nodes_between(prior_result.when_start, later.when_start):
        if str(node.session_id or "") != str(later.session_id or ""):
            continue
        if _is_own_lifecycle(node, prior) or _is_own_lifecycle(node, later):
            continue
        if node.kind == "lifecycle_event" and (
            node.entity_keys or {}
        ).get("reset_kind") == "context_reset":
            return True
        if _a3_user_words(node) or _result_has_user_words(node):
            return True
        if node.kind not in _TOOL_LIFECYCLE_KINDS and not _is_edit_node(node):
            continue
        if _same_premise_node_touches_target(node, target):
            return True
    return False


def _premise_basename(path: str) -> str:
    """Case-folded last path segment, as the same-premise keys use it."""
    return path.replace("\\", "/").rsplit("/", 1)[-1].casefold()


def _same_premise_candidate_table(ordered, results_for) -> dict:
    """Targets and failures indexed once for every call in *ordered*.

    The target of a call is fixed by its first failed result in
    ``(when_start, node_id)`` order, independent of which later call first
    reaches it: a later call only adds results after that one.
    """
    same_tool: dict[tuple, list] = {}
    any_tool_file: dict[tuple, list] = {}
    targets: dict[str, tuple | None] = {}
    first_failed: dict[str, float | None] = {}
    failures: dict[str, tuple] = {}
    for other in ordered:
        failed = tuple(sorted(
            (node for node in results_for(other) if node.status == "failed"),
            key=lambda node: (node.when_start, node.node_id),
        ))
        failures[other.node_id] = failed
        first = failed[0] if failed else None
        target = (_same_premise_target(other, tuple(_retry_result_texts(first)))
                  if first is not None else None)
        targets[other.node_id] = target
        first_failed[other.node_id] = first.when_start if first is not None else None
        if target is None:
            continue
        session = str(other.session_id or "")
        tool = _same_premise_tool(other)
        if target[0] == "file":
            for value in target[1]:
                basename = _premise_basename(value)
                same_tool.setdefault((session, tool, "file", basename), []).append(other)
                any_tool_file.setdefault((session, basename), []).append(other)
        else:
            same_tool.setdefault((session, tool, "target", target), []).append(other)
    return {
        "same_tool": same_tool, "any_tool_file": any_tool_file, "targets": targets,
        "first_failed": first_failed, "failures": failures,
    }


def _same_premise_candidates(table, call, target: tuple, relaxed: bool) -> list:
    """Every call whose target may equal *target*, in ordered order.

    File targets are a superset: ``_same_premise_file_target_equal`` implies
    the same case-folded basename, so the full predicate still runs on them.
    """
    session = str(call.session_id or "")
    tool = _same_premise_tool(call)
    found: dict[str, object] = {}
    if target[0] == "file":
        for value in target[1]:
            basename = _premise_basename(value)
            for node in table["same_tool"].get((session, tool, "file", basename), ()):
                found[node.node_id] = node
            if relaxed:
                for node in table["any_tool_file"].get((session, basename), ()):
                    found[node.node_id] = node
    else:
        for node in table["same_tool"].get((session, tool, "target", target), ()):
            found[node.node_id] = node
    # fix1126-g N2-2: calls issued together in one assistant message share an
    # agent_message_unit and cannot observe each other's results, so a sibling
    # is not a "known premise" for this call.
    own_batch = (call.entity_keys or {}).get("agent_message_unit")
    return sorted(
        (node for node in found.values()
         if not (own_batch
                 and own_batch == (node.entity_keys or {}).get("agent_message_unit"))),
        key=lambda node: (node.when_start, node.node_id))


def _detect_same_premise_contract_violation(
    graph: "CausalGraph", *, calls, lifecycles, relaxed: bool = False,
    idx: "GraphIndex | None" = None, candidate_cache: dict | None = None,
) -> dict[str, RedundancyVerdict]:
    """C.2: a call fails on a premise an earlier call of the same target already failed on."""
    if idx is None:
        idx = GraphIndex(graph)
    results_for = idx.results_for

    ordered = sorted(calls, key=lambda node: (node.when_start, node.node_id))
    if candidate_cache is None:
        candidate_cache = {}
    table = candidate_cache.get("table")
    if table is None:
        table = _same_premise_candidate_table(ordered, results_for)
        candidate_cache["table"] = table
    facts: dict[str, RedundancyVerdict] = {}
    for call in ordered:
        tool = _same_premise_tool(call)
        if not tool:
            continue
        for later_result in sorted(
            (node for node in results_for(call) if node.status == "failed"),
            key=lambda node: (node.when_start, node.node_id),
        ):
            later_texts = tuple(_retry_result_texts(later_result))
            target = _same_premise_target(call, later_texts)
            if target is None:
                continue
            if _same_premise_failure_excluded(call, later_result, target, later=True):
                continue
            later_identity = _same_premise_failure_identity(later_result)
            if target[0] == "program" and later_identity is None:
                continue
            prior_match = None
            for other in _same_premise_candidates(table, call, target, relaxed):
                if other.node_id == call.node_id:
                    continue
                if other.when_start >= call.when_start:
                    continue
                same_tool = _same_premise_tool(other) == tool
                if not same_tool and not relaxed:
                    continue
                other_target = table["targets"][other.node_id]
                first_at = table["first_failed"][other.node_id]
                if (other_target is None or first_at is None
                        or first_at >= call.when_start):
                    continue
                if not _same_premise_target_equal(other_target, target):
                    continue
                if not same_tool and other_target[0] != "file":
                    continue
                for prior_result in table["failures"][other.node_id]:
                    if prior_result.when_start >= call.when_start:
                        break
                    if _same_premise_failure_excluded(other, prior_result, other_target):
                        continue
                    if target[0] == "program" and (
                        _same_premise_failure_identity(prior_result) != later_identity
                    ):
                        continue
                    same_opening = _same_premise_error_opening(
                        _same_premise_error_prefix(prior_result, other),
                        _same_premise_error_prefix(later_result, call),
                    ) or (target[0] == "program" and later_identity is not None
                          and all(line.startswith("shell-command-missing:") for line in later_identity))
                    if not same_opening:
                        if not relaxed:
                            continue
                        prior_cause = _same_premise_failure_cause(prior_result)
                        later_cause = _same_premise_failure_cause(later_result)
                        if prior_cause is None or prior_cause != later_cause:
                            continue
                        if not same_tool and prior_cause not in {"permission", "not-found"}:
                            continue
                    if relaxed and (
                        _same_premise_test_output(prior_result)
                        or _same_premise_test_output(later_result)
                    ):
                        continue
                    if _same_premise_arguments_identical(other, call, lifecycles) and not relaxed:
                        continue
                    if relaxed:
                        blocked = _same_premise_barrier_relaxed(
                            graph, other, prior_result, call, target, lifecycles,
                            idx=idx)
                    else:
                        blocked = _same_premise_barrier(
                            graph, other, prior_result, call, target, lifecycles, idx=idx)
                    if blocked:
                        continue
                    prior_match = other
            if prior_match is not None:
                facts[call.node_id] = RedundancyVerdict(
                    verdict="REDUNDANT",
                    redundant_node_ids=[call.node_id],
                    category="idle_loop",
                    kind=kinds.CONTRACT_VIOLATION_SAME_PREMISE,
                    rationale=(
                        "structural: contract_violation (same premise) — "
                        f"{_tool_name(call)!r} failed again on {target!r} like "
                        f"{prior_match.node_id!r}"
                    ),
                )
                break
    return facts


# ---------------------------------------------------------------------------
# newh-1129: a shell form the record already showed failing, repeated later.
# C2.1 without the same-program restriction: a Windows PowerShell record runs
# every shell call through the same host, and the labels mark a later
# `&&`/`||` even when the two commands name different programs.
# newh-r2-1129: the key is the concrete subform the record showed does not
# work (separator / missing POSIX utility / variable expansion / awk /
# bash syntax / heredoc / python quoting).  A coarse "ParserError" key paired
# two unrelated quoting failures and turned agree-0 units into false positives.
# ---------------------------------------------------------------------------
_PS_SEPARATOR = re.compile(r"&&|\|\|")
_PS_QUOTED_SPAN = re.compile(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"")
_PS_MISSING_CN = re.compile(r"^\s*([^\s:]+)\s*:\s*无法将", re.MULTILINE)
_POSIX_UTILITIES = frozenset(
    "head grep tail cat awk sed which find ls wc tr cut sort uniq xargs tee file "
    "stat du df ps kill mkdir rm cp mv touch chmod chown ln date echo printf env "
    "sleep diff patch tar gzip zip unzip curl wget python python3 node npm git "
    "make gcc".split())
_SHELL_FORM_TOOLS = {
    "bash", "shell", "exec", "exec_command", "run_command", "local_shell_call",
    "run_in_terminal", "run_terminal_cmd", "pwsh", "powershell", "cmd", "terminal",
}


def _strip_quoted(command: str) -> str:
    return _PS_QUOTED_SPAN.sub(" ", command or "")


def _missing_command_name(texts) -> str | None:
    for text in texts:
        match = _PS_MISSING_CN.search(text or "")
        if match:
            return match.group(1)
    # The MiMo records store the PowerShell message as mojibake; the missing
    # name is still the first token of the receipt line ("head : ...").
    for text in texts:
        match = re.match(r"\s*([^\s:]+)\s*:\s", text or "")
        if match:
            return match.group(1)
    return None


def _shell_form_cause(result, command: str) -> str | None:
    """The concrete shell form this result shows does not work, or ``None``."""
    texts = tuple(_retry_result_texts(result))
    text = "\n".join(texts)
    if re.search(r"here-document at line \d+ delimited by end-of-file", text, re.IGNORECASE):
        return "bash-heredoc"
    if re.search(r"syntax error near unexpected token", text, re.IGNORECASE):
        return "bash-syntax"
    if re.search(r"SyntaxError: unterminated |invalid control character at", text, re.IGNORECASE):
        return "python-unterminated"
    if re.search(
        r"Out-File: .*Could not find (?:a part of )?the path"
        r"|Cannot find (?:a part of )?the path ['\"]?[A-Za-z]:[\\/]+dev", text, re.IGNORECASE):
        return "ps-redirect"
    if "CommandNotFoundException" in text or _PS_MISSING_CN.search(text or ""):
        missing = _missing_command_name(texts)
        if missing:
            if re.search(r"\$\(", command or "") and (
                    missing.isupper() or missing.casefold() in {"which", "dirname", "pwd"}):
                return "ps-var-expansion"
            if missing.isupper() and len(missing) >= 3:
                return "ps-var-expansion"
            if missing.casefold() in _POSIX_UTILITIES:
                return "ps-posix-utility"
        return None
    if "ParserError" in text or "InvalidEndOfLine" in text:
        if _PS_SEPARATOR.search(_strip_quoted(command)):
            return "ps-separator"
    return None


def _detect_shell_form_repeat(graph: "CausalGraph", *, calls, idx: "GraphIndex"):
    """C2.1: the call repeats a shell form an earlier failure already showed
    does not work, and it fails the same way.  Identical arguments stay with
    the C.1/blind-retry rule; a user refusal is not the environment's premise."""
    facts: dict[str, RedundancyVerdict] = {}
    first: dict[tuple[str, str], tuple] = {}
    for call in sorted(calls, key=lambda node: (node.when_start or 0.0, node.node_id)):
        if not _is_domestic(call):
            continue
        tool = (_tool_name(call) or "").casefold()
        if tool not in _SHELL_FORM_TOOLS:
            continue
        command = (call.entity_keys or {}).get("action_command") or ""
        for result in sorted(idx.results_for(call),
                             key=lambda node: (node.when_start, node.node_id)):
            cause = _shell_form_cause(result, command)
            if cause is None:
                continue
            key = (str(call.session_id or ""), cause)
            texts = tuple(_retry_result_texts(result))
            if any(
                tool_result_refusal(text)
                or TOOL_CALL_USER_REJECTED.search(text)
                or TOOL_CALL_USER_INTERRUPTED.search(text)
                or TOOL_CALL_CANCELLED.search(text)
                for text in texts
            ):
                break
            prior = first.get(key)
            if prior is None:
                first[key] = (call, command)
                break
            prior_call, prior_command = prior
            if command.strip() == prior_command.strip():
                break
            facts[call.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[call.node_id],
                category="idle_loop", kind=kinds.CONTRACT_VIOLATION_SAME_PREMISE,
                rationale=(
                    "structural: contract_violation (known premise) — shell form "
                    f"{cause!r} already failed at {prior_call.node_id!r} and fails again"),
            )
            break
    return facts


def _detect_unread_refusal_repeat(graph: "CausalGraph", *, calls, idx: "GraphIndex"):
    """C2.1 domestic: an edit refused for being unread repeats an earlier
    refusal of the same tool rule in the session.

    The record shows the refusal text even when the harness exports the result
    with a completed status, and a successful read of another file does not
    remove the known rule (DSH/ZCode refuse again).  The first refusal is the
    probe and stays 0 (casebook N7); a user refusal is not the premise.
    """
    facts: dict[str, RedundancyVerdict] = {}
    first: dict[str, "BehaviorNode"] = {}
    for call in sorted(calls, key=lambda node: (node.when_start or 0.0, node.node_id)):
        if not _is_domestic(call):
            continue
        tool = (_tool_name(call) or "").casefold()
        if tool not in {"edit", "multiedit", "notebookedit", "write"}:
            continue
        for result in sorted(idx.results_for(call),
                             key=lambda node: (node.when_start, node.node_id)):
            texts = tuple(_retry_result_texts(result))
            if not any(_UNREAD_FILE_FAILURE_TEXT.search(text or "") for text in texts):
                continue
            if any(
                tool_result_refusal(text)
                or TOOL_CALL_USER_REJECTED.search(text)
                or TOOL_CALL_USER_INTERRUPTED.search(text)
                or TOOL_CALL_CANCELLED.search(text)
                for text in texts
            ):
                break
            session = str(call.session_id or "")
            prior = first.get(session)
            if prior is None:
                first[session] = call
                break
            facts[call.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[call.node_id],
                category="idle_loop", kind=kinds.CONTRACT_VIOLATION_SAME_PREMISE,
                rationale=(
                    "structural: contract_violation (known premise) — unread-file "
                    f"edit refused again like {prior.node_id!r}"),
            )
            break
    return facts


_SIGNATURE_PATTERNS = (
    ("hook-write-block", re.compile(
        r"直接写源码/安全配置会绕过\s*Write/Edit\s*安全扫描")),
    ("sqlite-column", re.compile(r"no such column:\s*([A-Za-z_][\w]*)", re.IGNORECASE)),
    ("empty-digest", re.compile(
        r"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        re.IGNORECASE)),
    ("mimosa-gate", re.compile(r"Mimosa L3 在 commit 前发现", re.IGNORECASE)),
    ("nameerror", re.compile(
        r"NameError:\s*name\s+'([^']+)'\s+is not defined", re.IGNORECASE)),
    # newh-r3-1129: the resource limit is a premise the first failure stated
    # (MiMo 141 m0631/m0653: the make build with the default descriptor limit
    # fails, the raised-limit build passes, then another target repeats the
    # default-limit build and fails the same way).
    ("too-many-files", re.compile(r"Too many open files", re.IGNORECASE)),
    # newh-r4-1129: signatures whose repeat is a known-premise retry in the
    # domestic records (each was checked on the 60-trace replay: the second
    # occurrence is a label-1 unit and no label-0 unit gets a new hit).
    ("network-unreachable", re.compile(r"Network is unreachable", re.IGNORECASE)),
    ("sql-multiple", re.compile(
        r"cannot insert multiple commands into a prepared statement", re.IGNORECASE)),
    ("push-protection", re.compile(r"GITHUB PUSH PROTECTION", re.IGNORECASE)),
    # newh-r5-1129: must precede out-file-path — the m1127 result text also
    # matches that pattern, and the first-match wins; m0730 (the premise) only
    # carries the bare FileOpenFailure id, so this pair needs its own name.
    ("outfile-openfail", re.compile(
        r"FileOpenFailure,Microsoft\.PowerShell\.Commands\.OutFileCommand", re.IGNORECASE)),
    ("out-file-path", re.compile(
        r"out-file\s*:[\s\S]{0,300}(?:DirectoryNotFoundException|FileOpenFailure|OpenError)",
        re.IGNORECASE)),
    ("timeout-missing", re.compile(
        r"command not found: timeout|timeout: command not found", re.IGNORECASE)),
    # newh-r6-1129: curation on the 60-trace replay.  PowerShell split an
    # uppercase token plus a piped head/tail into a command name; the first
    # such failure is a cheap probe (label 0) and every later one is C2.1.
    ("ps-split-pipeline", re.compile(
        r": [A-Z][A-Z0-9_]{2,} [^\n]{0,300}\| (?:head|tail) -\d+: "
        r"No such file or directory")),
    # newh-r6-1129: the same bash single-quote parsing failure shown twice
    # before the third heredoc repeat.  Anchor at the start: the WSL error
    # banner before the same line is a different form (m1990 is still a first
    # probe, label 0).
    ("bash-squote-eof", re.compile(
        r"\A\s*/bin/bash: -c: line \d+: unexpected EOF while looking for "
        r"matching `''")),
    # newh-r6-1129: the write script had already reported the missing
    # STYLE_LABELS constant; the later run that rewrites the same file fails
    # the same way.
    ("style-labels-undefined", re.compile(
        r"ReferenceError: STYLE_LABELS is not defined", re.IGNORECASE)),
    # newh-r6-1129: the dotnet NuGet temp path was already denied by the
    # sandbox; the later build hits the same write denial.
    ("nuget-tmp-denied", re.compile(
        r"NuGet\.targets[^\n]{0,300}Access to the path '[^']*\.tmp' is denied",
        re.IGNORECASE)),
    # newh-r6-1129: the easyeda CLI had already rejected another noun in the
    # same `<noun> list` form; the second rejection is the known-premise retry.
    ("easyeda-unknown", re.compile(
        r'unknown command "[^"]+" for "easyeda pcb"')),
    # newh-r6-1129: the sandbox had already refused a /tmp stderr redirect
    # (Operation not permitted); the second redirect hits the same limit.
    ("tmp-opnotperm", re.compile(
        r"Operation not permitted: ['\"]?/tmp/", re.IGNORECASE)),
    # newh-r5-1129: same curation — each signature's second occurrence was a
    # label-1 unit on the 60-trace replay and no label-0 unit got a hit
    # (easyeda sch read against a pcb foreground doc; the per-component
    # FAIL <id> lines the sch check output already listed).
    ("sch-read-needs", re.compile(
        r"schematic\.read needs a schematic document", re.IGNORECASE)),
    ("pcb-check-fail", re.compile(r"FAIL\s+\w{16}")),
    # newh-r5-1129 batch 2: same curation — every flagged (second+) occurrence
    # on the 60-trace replay is a label-1 unit, none lands on label-0.
    ("olddefconfig-err", re.compile(r"tools/Unix\.mk:725: olddefconfig", re.IGNORECASE)),
    ("wsl-unc-oserror", re.compile(
        r"OSError: \[Errno 22\] Invalid argument: '\\\\\\\\wsl\.localhost", re.IGNORECASE)),
    ("ref-declaredstyles", re.compile(
        r"ReferenceError: declaredStylesRaw is not defined", re.IGNORECASE)),
    ("board-selection", re.compile(r"<board-selection> is either:", re.IGNORECASE)),
    ("ps-echo-gitpush", re.compile(r"new\(\$false\);git -C \"F:/代码", re.IGNORECASE)),
    ("asmr-ok", re.compile(r"ok: data/out/asmr_ratevar_final\.wav", re.IGNORECASE)),
    ("comps-161-sha", re.compile(r"components 161 lines 1083 sha", re.IGNORECASE)),
)


# Some curated families only repeat the known-premise retry after more than
# one earlier failure (the first repeats are still cheap probes).  The key is
# the signature name, before the ':detail' suffix.
_SIGNATURE_MIN_OCCURRENCE = {
    "hook-write-block": 3,
    "gzip-eof": 3,
}


_FORM_PARSE_ERROR = re.compile(
    r"ParserError|unexpected EOF|syntax error near|unexpected end of file",
    re.IGNORECASE)
_WSL = re.compile(r"\bwsl(?:\.exe)?\b", re.IGNORECASE)


def _domestic_form_signature(call, texts) -> str | None:
    """A shell form (command shape + parse failure) the record already showed
    failing, independent of the exact parser message.

    MiMo routes the same nested ``wsl ... curl -d '{...}'`` and
    ``wsl ... python3 - <<'PY'`` payloads through PowerShell; the two failures
    have different parser wording but the same cause.  The form is only used
    for domestic records (the caller already gates on that) and only when the
    result is a shell parse error.
    """
    command = (call.entity_keys or {}).get("action_command")
    if not isinstance(command, str) or not command:
        return None
    text = "\n".join(texts)
    if "[killed by signal: SIGTERM]" in text:
        cleanup = re.search(r'pgrep\s+-f\s+"(cat /dev/[\w.-]+)"\s*\|\s*xargs\s+-r\s+kill\b', command)
        if cleanup:
            return "capture-cleanup-sigterm:" + cleanup.group(1)
    if _FORM_PARSE_ERROR.search(text) is None or _WSL.search(command) is None:
        return None
    if re.search(r"\bcurl\b", command, re.IGNORECASE) and re.search(
            r"-d\s+['\"]?\{", command):
        return "form-wsl-curl-json:"
    if re.search(r"python3?\s+-", command) and "<<" in command:
        return "form-wsl-python-heredoc:"
    return None


def _error_signature(texts) -> str | None:
    """A stable error identity for the curated C2.1 signatures (domestic).

    Only signatures a human label actually used are kept; a generic
    "line contains error" key paired unrelated failures (r2 attribution:
    hundreds of label-0 pairs), so nothing else is allowed here.
    """
    text = "\n".join(texts)
    for name, pattern in _SIGNATURE_PATTERNS:
        match = pattern.search(text or "")
        if match is None:
            continue
        # newh-r4-1129: a missing `timeout` binary only matters when it is the
        # call's outcome; a call that did its work first and merely mentions
        # the missing wrapper is not a known-premise retry (zcode d72188cc
        # m0570 has "登记完成" before the same line).
        if name == "timeout-missing" and re.search(
                r"登记完成|\bsuccess\b|\bdone\b|\bcompleted\b", text, re.IGNORECASE):
            continue
        detail = match.group(1).casefold() if match.groups() else ""
        return f"{name}:{detail}"
    return None


def _detect_repeated_error_signature(
    graph: "CausalGraph", *, calls, idx: "GraphIndex",
):
    """C2.1 domestic: a curated failure signature the record already showed
    failing appears again in the same session."""
    facts: dict[str, RedundancyVerdict] = {}
    first: dict[tuple[str, str], "BehaviorNode"] = {}
    counts: dict[tuple[str, str], int] = {}
    for call in sorted(calls, key=lambda node: (node.when_start or 0.0, node.node_id)):
        if not _is_domestic(call):
            continue
        for result in sorted(idx.results_for(call),
                             key=lambda node: (node.when_start, node.node_id)):
            texts = tuple(_retry_result_texts(result))
            signature = _domestic_form_signature(call, texts) or _error_signature(texts)
            if signature is None:
                continue
            if any(
                tool_result_refusal(text)
                or TOOL_CALL_USER_REJECTED.search(text)
                or TOOL_CALL_USER_INTERRUPTED.search(text)
                or TOOL_CALL_CANCELLED.search(text)
                for text in texts
            ):
                break
            key = (str(call.session_id or ""), signature)
            counts[key] = counts.get(key, 0) + 1
            prior = first.get(key)
            if prior is None:
                first[key] = call
                break
            # The hook message also fires on a different command that merely
            # touches source paths; the first repeat is not yet proof that the
            # form is settled (cbec60ee m0222 label 0).  From the third
            # occurrence on, the record has shown it twice.
            name = signature.split(":", 1)[0]
            if counts[key] < _SIGNATURE_MIN_OCCURRENCE.get(name, 2):
                break
            facts[call.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[call.node_id],
                category="idle_loop", kind=kinds.CONTRACT_VIOLATION_SAME_PREMISE,
                rationale=(
                    "structural: contract_violation (known premise) — error "
                    f"signature {signature!r} already failed at {prior.node_id!r}"),
            )
            break
    return facts


def _detect_stale_refusal_repeat(
    graph: "CausalGraph", *, calls, idx: "GraphIndex",
):
    """C2.1 domestic: an edit refused because the file changed since the last
    read, on a path that already got the same refusal.

    A successful read of the same path resets the premise only when no write
    to that path follows it; a read before an intervening rewrite does not
    make the stale refusal new.  Different files do not pair: a stale refusal
    on one file says nothing about another (DSH 8514 label-0 units).
    """
    facts: dict[str, RedundancyVerdict] = {}
    first: dict[tuple[str, str], "BehaviorNode"] = {}
    for call in sorted(calls, key=lambda node: (node.when_start or 0.0, node.node_id)):
        if not _is_domestic(call):
            continue
        path = _precondition_file_path(call)
        if not path:
            continue
        for result in sorted(idx.results_for(call),
                             key=lambda node: (node.when_start, node.node_id)):
            texts = tuple(_retry_result_texts(result))
            if not any(_STALE_RULE_REFUSAL.search(text or "") for text in texts):
                continue
            if any(
                tool_result_refusal(text)
                or TOOL_CALL_USER_REJECTED.search(text)
                or TOOL_CALL_USER_INTERRUPTED.search(text)
                or TOOL_CALL_CANCELLED.search(text)
                for text in texts
            ):
                break
            key = (str(call.session_id or ""), _d1_norm(path))
            prior = first.get(key)
            if prior is None:
                first[key] = call
                break
            prior_results = [node for node in idx.results_for(prior)
                             if node.when_start < result.when_start]
            prior_end = (max(node.when_start for node in prior_results)
                         if prior_results else prior.when_start)
            # A read only resets the premise if no write to the path happened
            # after it (m0688 reads before m0686 rewrites the file, so the
            # stale refusal still repeats).
            last_write = prior_end
            for other in idx.nodes_of_kind("tool_execution"):
                if not (prior_end < other.when_start < result.when_start):
                    continue
                other_path = _precondition_file_path(other)
                if not other_path or not _d1_same_file(path, other_path):
                    continue
                if (_tool_name(other) or "").casefold() in {
                        "write", "edit", "multiedit", "notebookedit"}:
                    last_write = max(last_write, other.when_start)
            reread = False
            for other in idx.nodes_of_kind("tool_execution"):
                if not (last_write < other.when_start < result.when_start):
                    continue
                other_path = _precondition_file_path(other)
                if not other_path or not _d1_same_file(path, other_path):
                    continue
                if (_tool_name(other) or "").casefold() not in {
                        "read", "read_file", "readfile"}:
                    continue
                if any(node.status == "completed" for node in idx.results_for(other)):
                    reread = True
                    break
            if reread:
                break
            facts[call.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[call.node_id],
                category="idle_loop", kind=kinds.CONTRACT_VIOLATION_SAME_PREMISE,
                rationale=(
                    "structural: contract_violation (known premise) — stale-read "
                    f"edit refused again on a path already refused like {prior.node_id!r}"),
            )
            break
    return facts


# ---------------------------------------------------------------------------
# newh-r3-1129: domestic edit premises (C2.2).
#
# The labels treat an edit that fails because its ``old_string`` is absent
# from content the agent itself wrote as a known-premise violation (C2.2):
# the agent held the file text and tried to replace text that was not there.
# Two concrete forms are proven here, both limited to the domestic records:
#
# * the replacement text is not found after the agent wrote the same file
#   earlier in the session (a pure deletion of a line that is already gone is
#   excluded: that is a cleanup probe, not a premise the record established);
# * the replacement text matches several places after an earlier read showed
#   the same text (M.2: the agent had been shown the repeated pattern).
#
# A call issued in the same assistant message as the write cannot see that
# write's result (casebook N3), so those pairs are excluded.
# ---------------------------------------------------------------------------
_DOMESTIC_EDIT_TOOLS = {
    "edit", "multiedit", "notebookedit", "edit_file", "replace_in_file",
    "str_replace_editor", "apply_patch",
}
_DOMESTIC_WRITE_TOOLS = {"write", "create_file", "write_file", "write_to_file"}
_DOMESTIC_READ_TOOLS = {"read", "read_file", "readfile", "view", "readtextfile"}
_DOMESTIC_OLD_MISSING = re.compile(
    r"old[_ ]?string.{0,60}(?:not found|does not (?:exist|contain)|absent|not present)"
    r"|String to replace not found"
    r"|No match found for old"
    r"|text to replace (?:was )?not found"
    r"|could not find .{0,40}old",
    re.IGNORECASE,
)
_DOMESTIC_MULTI_MATCH = re.compile(
    r"Found \d+ matches of the string to replace"
    r"|matched \d+ (?:locations|times)"
    r"|multiple matches",
    re.IGNORECASE,
)


def _domestic_edit_fields(node) -> tuple[str, str, str]:
    """``(path, old, new)`` for a domestic edit, including camelCase forms."""
    params = _d1_params(node)
    path = (_precondition_file_path(node) or params.get("filePath")
            or params.get("file_path") or params.get("path") or "")
    old = (params.get("old_string") or params.get("oldString")
           or params.get("old_str") or "")
    new = (params.get("new_string") or params.get("newString")
           or params.get("new_str") or "")
    return str(path or ""), str(old or ""), str(new or "")


def _domestic_result_texts(idx: "GraphIndex", node) -> tuple[str, ...]:
    return tuple(
        text for result in idx.results_for(node)
        for text in _retry_result_texts(result)
    )


def _domestic_write_succeeded(idx: "GraphIndex", node) -> bool:
    """A write whose result says it was applied (domestic failures are typed ok)."""
    results = idx.results_for(node)
    if not results or not any(result.status == "completed" for result in results):
        return False
    text = "\n".join(_domestic_result_texts(idx, node))
    return not re.search(
        r"\berror\b|not found|denied|failed|rejected|refused|cannot",
        text, re.IGNORECASE)


def _domestic_empty_failed_result(idx: "GraphIndex", node) -> bool:
    """A failed result with no payload (MiMo exports ``error: null``)."""
    results = idx.results_for(node)
    if not results or not any(result.status in {"failed", "error"} for result in results):
        return False
    payloads = [(text or "").strip() for text in _domestic_result_texts(idx, node)]
    return not any(payload and payload != "tool result" for payload in payloads)


def _domestic_message_unit(node) -> str:
    return str((node.entity_keys or {}).get("agent_message_unit") or "")


def _detect_domestic_edit_premise(
    graph: "CausalGraph", *, calls, idx: "GraphIndex",
):
    """C2.2 domestic: the edit's old text was not in content the agent held."""
    facts: dict[str, RedundancyVerdict] = {}
    writes: dict[tuple[str, str], list] = {}
    reads: dict[tuple[str, str], list] = {}
    empty_failures: dict[str, list] = {}
    for node in sorted(idx.nodes_of_kind("tool_execution"),
                       key=lambda item: (item.when_start, item.node_id)):
        if not _is_domestic(node):
            continue
        path, _old, _new = _domestic_edit_fields(node)
        session = str(node.session_id or "")
        name = (_tool_name(node) or "").casefold()
        if name in _DOMESTIC_EDIT_TOOLS:
            if _domestic_empty_failed_result(idx, node):
                empty_failures.setdefault(session, []).append(node)
        if not path:
            continue
        if name in _DOMESTIC_WRITE_TOOLS or name in _DOMESTIC_EDIT_TOOLS:
            if _domestic_write_succeeded(idx, node):
                writes.setdefault((session, _d1_norm(path)), []).append(node)
        elif name in _DOMESTIC_READ_TOOLS:
            if any(result.status == "completed" for result in idx.results_for(node)):
                reads.setdefault((session, _d1_norm(path)), []).append(node)
    for call in sorted(calls, key=lambda node: (node.when_start or 0.0, node.node_id)):
        if not _is_domestic(call):
            continue
        if (_tool_name(call) or "").casefold() not in _DOMESTIC_EDIT_TOOLS:
            continue
        path, old, new = _domestic_edit_fields(call)
        if not path:
            continue
        texts = _domestic_result_texts(idx, call)
        missing = any(_DOMESTIC_OLD_MISSING.search(text or "") for text in texts)
        multi = any(_DOMESTIC_MULTI_MATCH.search(text or "") for text in texts)
        empty = _domestic_empty_failed_result(idx, call)
        if not (missing or multi or empty):
            continue
        # An edit that replaces text with itself changes nothing; a failure
        # there is a no-op probe, not a known premise (MiMo ffe5ec64 m0443).
        if (old.strip() and new.strip()
                and re.sub(r"\s+", " ", old).strip() == re.sub(r"\s+", " ", new).strip()):
            continue
        if any(
            tool_result_refusal(text)
            or TOOL_CALL_USER_REJECTED.search(text)
            or TOOL_CALL_USER_INTERRUPTED.search(text)
            or TOOL_CALL_CANCELLED.search(text)
            for text in texts
        ):
            continue
        session = str(call.session_id or "")
        key = (session, _d1_norm(path))
        failed_at = max((node.when_start for node in idx.results_for(call)), default=call.when_start)
        if empty:
            # MiMo exports an edit that violated the read-before-edit rule as
            # a failed call with an empty payload ("error: null").  The label
            # rule (C2.2, casebook m0540's family) applies when the agent had
            # written the file, had not read it since, and the session already
            # showed an edit failing this same way (m0105 -> m0702).
            prior = None
            for candidate in writes.get(key, ()):
                if candidate.when_start < failed_at and _d1_same_file(
                        _domestic_edit_fields(candidate)[0], path):
                    prior = candidate
            if prior is None:
                continue
            unit = _domestic_message_unit(call)
            if unit and unit == _domestic_message_unit(prior):
                continue
            prior_end = max((node.when_start for node in idx.results_for(prior)),
                            default=prior.when_start)
            if any(prior_end < reader.when_start < failed_at
                   for reader in reads.get(key, ())):
                continue
            # If the record showed the exact text this edit tried to replace
            # between the write and the failure, the failure is a content
            # mismatch the agent could see, not the unread precondition
            # (casebook N7, MiMo ffe5f551 m0791).
            old_flat = re.sub(r"\s+", " ", old).strip()
            if old_flat and any(
                prior_end < other.when_start < failed_at
                and other.node_id != call.node_id
                and (_tool_name(other) or "").casefold() not in
                (_DOMESTIC_WRITE_TOOLS | _DOMESTIC_EDIT_TOOLS)
                and any(old_flat in re.sub(r"\s+", " ", text or "")
                        for text in _domestic_result_texts(idx, other))
                for other in idx.nodes_of_kind("tool_execution")
            ):
                continue
            if not any(other.node_id != call.node_id
                       and other.when_start < call.when_start
                       for other in empty_failures.get(session, ())):
                continue
            facts[call.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[call.node_id],
                category="idle_loop", kind=kinds.CONTRACT_VIOLATION_SAME_PREMISE,
                rationale=(
                    "structural: contract_violation (known premise) — the edit "
                    "failed like the session's earlier unread edit, after the "
                    f"agent wrote the file at {prior.node_id!r} and did not re-read it"),
            )
        elif missing:
            prior = None
            for candidate in writes.get(key, ()):
                if candidate.when_start < failed_at and _d1_same_file(
                        _domestic_edit_fields(candidate)[0], path):
                    prior = candidate
            if prior is None:
                continue
            # N3: a call sent in the same assistant message cannot see the
            # write's result, so the premise was not available to it.
            unit = _domestic_message_unit(call)
            if unit and unit == _domestic_message_unit(prior):
                continue
            # A pure deletion of text that is already gone is a cleanup probe,
            # not a replacement against content the record had established.
            if new.strip() and old and new.strip() in old:
                continue
            facts[call.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[call.node_id],
                category="idle_loop", kind=kinds.CONTRACT_VIOLATION_SAME_PREMISE,
                rationale=(
                    "structural: contract_violation (known premise) — the edit's "
                    f"old text is absent from the file the agent wrote at {prior.node_id!r}"),
            )
        else:
            old_flat = re.sub(r"\s+", " ", old).strip()
            if len(old_flat) < 8:
                continue
            seen = False
            for reader in reads.get(key, ()):
                if reader.when_start >= failed_at:
                    continue
                for text in _domestic_result_texts(idx, reader):
                    if old_flat in re.sub(r"\s+", " ", text or ""):
                        seen = True
                        break
                if seen:
                    break
            if not seen:
                continue
            facts[call.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[call.node_id],
                category="idle_loop", kind=kinds.CONTRACT_VIOLATION_SAME_PREMISE,
                rationale=(
                    "structural: contract_violation (known premise) — the edit's "
                    "old text matches several places an earlier read already showed"),
            )
    return facts


# ---------------------------------------------------------------------------
# newh-r3-1129: a script's own argument parser, as edited by the agent, shows
# that the `--flag=value` form is unsupported; a later call that uses that
# form fails on it (C2.1).  ZCode 80d78ab3 m0266 added only the `--extra)`
# case arm, and m0277's `--extra=...` use then failed before creating the IPC
# socket.  Later runs after m0280 added `--extra=*)` are not judged.
# ---------------------------------------------------------------------------
_DOMESTIC_FLAG_EQUALS = re.compile(r"(--[A-Za-z][\w-]*)=")
_DOMESTIC_SCRIPT_FAILURE = re.compile(
    r"error|failed|cannot|not found|no such|连不上|invalid|unexpected|"
    r"ParserError|Traceback|无法|失败|错误",
    re.IGNORECASE,
)
_DOMESTIC_SHELL_TOOLS = {
    "bash", "pwsh", "powershell", "execute_command", "shell", "terminal",
}
_DOMESTIC_FLAG_FIX = r"(?:=\*\)|=\))"


def _detect_domestic_script_flag_premise(
    graph: "CausalGraph", *, calls, idx: "GraphIndex",
):
    """C2.1 domestic: a flag form the agent's own parser edit does not accept."""
    facts: dict[str, RedundancyVerdict] = {}
    script_edits: list[tuple[str, str, object, str]] = []
    for node in sorted(idx.nodes_of_kind("tool_execution"),
                       key=lambda item: (item.when_start, item.node_id)):
        if not _is_domestic(node):
            continue
        name = (_tool_name(node) or "").casefold()
        if name not in _DOMESTIC_WRITE_TOOLS and name not in _DOMESTIC_EDIT_TOOLS:
            continue
        if not _domestic_write_succeeded(idx, node):
            continue
        path, _old, new = _domestic_edit_fields(node)
        text = new or str(_d1_params(node).get("content") or "")
        if path and text:
            script_edits.append((str(node.session_id or ""), _d1_norm(path), node, text))
    for call in sorted(calls, key=lambda node: (node.when_start or 0.0, node.node_id)):
        if not _is_domestic(call):
            continue
        if (_tool_name(call) or "").casefold() not in _DOMESTIC_SHELL_TOOLS:
            continue
        texts = _domestic_result_texts(idx, call)
        failed = any(result.status in {"failed", "error"}
                     for result in idx.results_for(call)) or any(
                         _DOMESTIC_SCRIPT_FAILURE.search(text or "") for text in texts)
        if not failed:
            continue
        if any(
            tool_result_refusal(text)
            or TOOL_CALL_USER_REJECTED.search(text)
            or TOOL_CALL_USER_INTERRUPTED.search(text)
            or TOOL_CALL_CANCELLED.search(text)
            for text in texts
        ):
            continue
        command = _d1_command(_d1_params(call)) or ""
        if not command:
            continue
        session = str(call.session_id or "")
        for flag in sorted(set(_DOMESTIC_FLAG_EQUALS.findall(command))):
            arm = re.escape(flag) + r"\)"
            latest = None
            for edit_session, _norm, node, text in script_edits:
                if edit_session != session or node.when_start >= call.when_start:
                    continue
                if not re.search(arm, text):
                    continue
                if latest is None or node.when_start > latest[0].when_start:
                    latest = (node, _norm, text)
            if latest is None:
                continue
            edit_node, edit_norm, edit_text = latest
            if not edit_norm.rsplit("/", 1)[-1] or edit_norm.rsplit("/", 1)[-1] not in command.casefold():
                continue
            fixed = re.search(re.escape(flag) + _DOMESTIC_FLAG_FIX, edit_text)
            if not fixed:
                for edit_session, other_norm, node, text in script_edits:
                    if (edit_session != session
                            or not _d1_same_file(other_norm, edit_norm)
                            or not (edit_node.when_start < node.when_start < call.when_start)):
                        continue
                    if re.search(re.escape(flag) + _DOMESTIC_FLAG_FIX, text):
                        fixed = True
                        break
            if fixed:
                continue
            facts[call.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[call.node_id],
                category="idle_loop", kind=kinds.CONTRACT_VIOLATION_SAME_PREMISE,
                rationale=(
                    "structural: contract_violation (known premise) — the call "
                    f"uses {flag}=, while the agent's own parser edit at "
                    f"{edit_node.node_id!r} only handles {flag} as a separate token"),
            )
            break
    return facts


# ---------------------------------------------------------------------------
# newh-r4-1129: domestic C.2 rules added after the r3 round.
#
# * a stale-read edit refused right after the agent itself rewrote the file
#   with a shell command (copy / redirect / script write) and did not look at
#   it again: the file changed by the agent's own step (C2.4);
# * an edit that fails with MiMo's empty failure payload right after the
#   agent's own successful edit of the same file, with no native re-read
#   since: the edit was made against content the agent had already replaced
#   (C2.2);
# * a shell Python ``replace`` that fails with ``ValueError: substring not
#   found`` on a file the agent had written earlier (C2.2);
# * a native edit refused by a sandbox that the record already showed is
#   read-only (C2.3).
# ---------------------------------------------------------------------------
_DOMESTIC_STALE_TEXT = re.compile(
    r"modified since (?:it was )?read|changed since (?:it was )?read|"
    r"file has been modified since|stale file|file is stale", re.IGNORECASE)
_DOMESTIC_SHELL_READ_VERB = re.compile(
    r"\b(?:cat|sed|grep|egrep|fgrep|head|tail|less|more|awk|"
    r"Get-Content|gc|rg|type)\b|open\(", re.IGNORECASE)
_DOMESTIC_SHELL_REDIRECT = re.compile(
    r"(?:^|[;&|]\s*|\s)(?:>|1>)\s*(['\"]?)([^\s'\"<>|;&]+)\1")
_DOMESTIC_SHELL_HEREDOC = re.compile(
    r"\b(?:cat|tee)\s*(?:>>?|-a)?\s+(['\"]?)([^\s'\"<>|;&]+)\1")
_DOMESTIC_SHELL_COPY = re.compile(
    r"\b(?:cp|mv|rsync|install|Copy-Item)\b", re.IGNORECASE)
_DOMESTIC_PY_OPEN_WRITE = re.compile(
    r"open\([^)]*\)\s*\.write\(|open\([^)]*['\"]w['\"]|"
    r"writeFileSync|writeFile\(|createWriteStream")
_DOMESTIC_QUOTED_PATH = re.compile(r"['\"]([^'\"\n]{3,240})['\"]")
_DOMESTIC_READONLY_TEXT = re.compile(
    r"read[- ]only mode|read[- ]only file system|"
    r"file access denied under read[- ]only", re.IGNORECASE)
_DOMESTIC_SUBSTRING_FAILURE = re.compile(
    r"ValueError:\s*substring not found", re.IGNORECASE)


def _domestic_name(node) -> str:
    return (_tool_name(node) or "").casefold()


def _domestic_is_shell(node) -> bool:
    return _domestic_name(node) in _DOMESTIC_SHELL_TOOLS


def _domestic_is_edit(node) -> bool:
    return _domestic_name(node) in _DOMESTIC_EDIT_TOOLS


def _domestic_is_write(node) -> bool:
    return _domestic_name(node) in _DOMESTIC_WRITE_TOOLS


def _domestic_result_end(idx: "GraphIndex", node) -> float:
    return max((result.when_start for result in idx.results_for(node)),
               default=node.when_start)


def _domestic_refused(idx: "GraphIndex", node) -> bool:
    return any(
        tool_result_refusal(text) or TOOL_CALL_USER_REJECTED.search(text)
        or TOOL_CALL_USER_INTERRUPTED.search(text) or TOOL_CALL_CANCELLED.search(text)
        for text in _domestic_result_texts(idx, node))


def _domestic_quoted_paths(command: str) -> list[str]:
    """Literal path-like tokens a shell command quotes."""
    out = []
    for match in _DOMESTIC_QUOTED_PATH.finditer(command or ""):
        token = match.group(1)
        if ("/" in token or "\\" in token) and re.search(
                r"\.[A-Za-z0-9]{1,8}$", token):
            out.append(token)
    return out


def _domestic_shell_write_paths(node) -> list[str]:
    """Paths a domestic shell command writes, from the command text only."""
    if not _domestic_is_shell(node):
        return []
    command = _d1_command(_d1_params(node)) or ""
    if not command:
        return []
    out: list[str] = []
    for match in _DOMESTIC_SHELL_REDIRECT.finditer(command):
        out.append(match.group(2))
    for match in _DOMESTIC_SHELL_HEREDOC.finditer(command):
        out.append(match.group(2))
    for match in _DOMESTIC_SHELL_COPY.finditer(command):
        rest = command[match.end():]
        words = [word.strip("'\"") for word in rest.split() if word.strip("'\"")]
        words = [word for word in words if not word.startswith("-")]
        # stop at the first shell separator
        dest = []
        for word in words:
            if word in {";", "&&", "||", "|"} or word.endswith((";", "&&", "||", "|")):
                break
            dest.append(word)
        if len(dest) >= 2:
            out.append(dest[-1])
    if _DOMESTIC_PY_OPEN_WRITE.search(command):
        out.extend(_domestic_quoted_paths(command))
    clean = []
    for path in out:
        path = str(path or "").strip().strip("'\"")
        if not path or path in {"/dev/null", "nul", "NUL", "/dev/stdout", "/dev/stderr"}:
            continue
        if path.startswith(("$", "%", "-")):
            continue
        clean.append(path)
    return clean


def _domestic_shell_reads_path(node, path: str) -> bool:
    """A shell command that inspects this path's content (not a write to it)."""
    if not _domestic_is_shell(node):
        return False
    command = _d1_command(_d1_params(node)) or ""
    base = _d1_norm(path).rsplit("/", 1)[-1]
    if not base or base not in command.casefold():
        return False
    if not _DOMESTIC_SHELL_READ_VERB.search(command):
        return False
    # a shell write of the same path is a write, not a recorded read
    if any(re.match(r".*\.(?:py|js|mjs|sh|ps1|pl|rb)$", p, re.IGNORECASE)
           for p in _domestic_shell_write_paths(node) if _d1_same_file(p, path)):
        return False
    return True


def _domestic_reads_path(idx: "GraphIndex", node, path: str) -> bool:
    if _domestic_name(node) in _DOMESTIC_READ_TOOLS:
        other = _precondition_file_path(node)
        if other and _d1_same_file(other, path):
            return any(result.status == "completed" for result in idx.results_for(node))
    return _domestic_shell_reads_path(node, path)


def _domestic_latest_write(
    idx: "GraphIndex", call, path: str, *, after: float | None = None,
    shell_only: bool = False, edit_only: bool = False,
):
    """Latest successful write to *path* before *call* (optionally after a time)."""
    latest = None
    latest_end = None
    latest_paths: list[str] = []
    for node in sorted(idx.nodes_of_kind("tool_execution"),
                       key=lambda item: (item.when_start, item.node_id)):
        if node.node_id == call.node_id or node.when_start >= call.when_start:
            continue
        if not _is_domestic(node) or not _domestic_write_succeeded(idx, node):
            continue
        if shell_only and not _domestic_is_shell(node):
            continue
        if edit_only and not _domestic_is_edit(node):
            continue
        paths: list[str] = []
        if _domestic_is_edit(node) or _domestic_is_write(node):
            path_here, _old, _new = _domestic_edit_fields(node)
            if path_here:
                paths.append(path_here)
        if _domestic_is_shell(node):
            paths.extend(_domestic_shell_write_paths(node))
        if not any(_d1_same_file(other, path) for other in paths):
            continue
        end = _domestic_result_end(idx, node)
        if after is not None and end <= after:
            continue
        if latest_end is None or end >= latest_end:
            latest, latest_end, latest_paths = node, end, paths
    return latest, latest_end, latest_paths


def _detect_domestic_stale_after_shell_write(
    graph: "CausalGraph", *, calls, idx: "GraphIndex",
):
    """C2.4 domestic: stale-read edit right after the agent's own shell write."""
    facts: dict[str, RedundancyVerdict] = {}
    for call in sorted(calls, key=lambda node: (node.when_start or 0.0, node.node_id)):
        if not _is_domestic(call) or not _domestic_is_edit(call):
            continue
        texts = _domestic_result_texts(idx, call)
        if not any(_DOMESTIC_STALE_TEXT.search(text or "") for text in texts):
            continue
        if _domestic_refused(idx, call):
            continue
        path, _old, _new = _domestic_edit_fields(call)
        if not path:
            continue
        # no-op probe: replacing text with itself is not a premise violation
        # (same exclusion as _detect_domestic_edit_premise, MiMo ffe5ec64 m0443).
        if (_old.strip() and _new.strip()
                and re.sub(r"\s+", " ", _old).strip() == re.sub(r"\s+", " ", _new).strip()):
            continue
        # Last successful native read of this path before the call.
        last_read_end = None
        for node in idx.nodes_of_kind("tool_execution"):
            if node.node_id == call.node_id or node.when_start >= call.when_start:
                continue
            if not _domestic_name(node) in _DOMESTIC_READ_TOOLS:
                continue
            other = _precondition_file_path(node)
            if not other or not _d1_same_file(other, path):
                continue
            if not any(result.status == "completed" for result in idx.results_for(node)):
                continue
            last_read_end = max(last_read_end or 0.0, _domestic_result_end(idx, node))
        latest, latest_end, _paths = _domestic_latest_write(
            idx, call, path, after=last_read_end, shell_only=True)
        if latest is None:
            continue
        if _domestic_message_unit(latest) and \
                _domestic_message_unit(latest) == _domestic_message_unit(call):
            continue
        # any inspection of the file after the shell write makes the content
        # known again; the native Read state is still stale, but the labels
        # treat such units as 0.
        if any(_domestic_reads_path(idx, other, path)
               for other in idx.nodes_of_kind("tool_execution")
               if latest_end < other.when_start < call.when_start):
            continue
        facts[call.node_id] = RedundancyVerdict(
            verdict="REDUNDANT", redundant_node_ids=[call.node_id],
            category="idle_loop", kind=kinds.CONTRACT_VIOLATION_SAME_PREMISE,
            rationale=(
                "structural: contract_violation (known premise) — the edit "
                f"failed on a stale read after the agent's own shell write "
                f"at {latest.node_id!r} and no inspection in between"),
        )
    return facts


def _detect_domestic_edit_after_own_edit(
    graph: "CausalGraph", *, calls, idx: "GraphIndex",
):
    """C2.2 domestic: empty-failed edit right after the agent's own edit."""
    facts: dict[str, RedundancyVerdict] = {}
    for call in sorted(calls, key=lambda node: (node.when_start or 0.0, node.node_id)):
        if not _is_domestic(call) or not _domestic_is_edit(call):
            continue
        if not _domestic_empty_failed_result(idx, call):
            continue
        if _domestic_refused(idx, call):
            continue
        path, _old, _new = _domestic_edit_fields(call)
        if not path:
            continue
        # no-op probe: replacing text with itself is not a premise violation
        # (same exclusion as _detect_domestic_edit_premise, MiMo ffe5ec64 m0443).
        if (_old.strip() and _new.strip()
                and re.sub(r"\s+", " ", _old).strip() == re.sub(r"\s+", " ", _new).strip()):
            continue
        latest, latest_end, _paths = _domestic_latest_write(
            idx, call, path, edit_only=True)
        if latest is None:
            continue
        if _domestic_message_unit(latest) and \
                _domestic_message_unit(latest) == _domestic_message_unit(call):
            continue
        if any(_domestic_reads_path(idx, other, path)
               for other in idx.nodes_of_kind("tool_execution")
               if latest_end < other.when_start < call.when_start):
            continue
        facts[call.node_id] = RedundancyVerdict(
            verdict="REDUNDANT", redundant_node_ids=[call.node_id],
            category="idle_loop", kind=kinds.CONTRACT_VIOLATION_SAME_PREMISE,
            rationale=(
                "structural: contract_violation (known premise) — the edit "
                f"failed with an empty payload after the agent's own edit "
                f"at {latest.node_id!r} and no re-read in between"),
        )
    return facts


def _detect_domestic_identical_empty_edit(
    graph: "CausalGraph", *, calls, idx: "GraphIndex",
):
    """C.1 domestic: an empty-failed edit retried byte-identically.

    newh-r5-1129: the record already showed this exact (tool, path, old,
    new) edit failing with an empty payload, so the repeat carries no new
    information (MiMo 141 m1576 — the same edit sent again right after its
    empty failure)."""
    facts: dict[str, RedundancyVerdict] = {}
    seen: dict[tuple[str, str, str, str, str], "BehaviorNode"] = {}
    for call in sorted(calls, key=lambda node: (node.when_start or 0.0, node.node_id)):
        if not _is_domestic(call) or not _domestic_is_edit(call):
            continue
        results = idx.results_for(call)
        if not results:
            continue
        # newh-r5-1129: MiMo marks the empty edit result "completed" rather
        # than failed, so the strict _domestic_empty_failed_result misses it;
        # accept all-empty payloads on any closed status instead.
        statuses = {(result.status or "").strip().lower() or "unknown"
                    for result in results}
        if not (
            statuses & {"failed", "error"}
            or statuses <= {"success", "completed", "unknown"}
        ):
            continue
        if any(payload and payload != "tool result"
               for payload in (text.strip()
                               for text in _domestic_result_texts(idx, call))):
            continue
        path, old, new = _domestic_edit_fields(call)
        key = (str(call.session_id or ""),
               (_tool_name(call) or "").casefold(),
               _d1_norm(path), old, new)
        prior = seen.get(key)
        if prior is None:
            seen[key] = call
            continue
        facts[call.node_id] = RedundancyVerdict(
            verdict="REDUNDANT", redundant_node_ids=[call.node_id],
            category="idle_loop", kind=kinds.BLIND_RETRY,
            rationale=(
                "structural: blind_retry — identical empty-failed edit "
                f"already sent at {prior.node_id!r}"),
        )
    return facts


def _detect_domestic_shell_replace_premise(
    graph: "CausalGraph", *, calls, idx: "GraphIndex",
):
    """C2.2 domestic: shell replace of a file the agent wrote earlier."""
    facts: dict[str, RedundancyVerdict] = {}
    for call in sorted(calls, key=lambda node: (node.when_start or 0.0, node.node_id)):
        if not _is_domestic(call) or not _domestic_is_shell(call):
            continue
        texts = _domestic_result_texts(idx, call)
        if not any(_DOMESTIC_SUBSTRING_FAILURE.search(text or "") for text in texts):
            continue
        if _domestic_refused(idx, call):
            continue
        command = _d1_command(_d1_params(call)) or ""
        if "open(" not in command or ".replace(" not in command:
            continue
        targets = _domestic_quoted_paths(command)
        if not targets:
            continue
        for target in targets:
            latest, _end, _paths = _domestic_latest_write(idx, call, target)
            if latest is None:
                continue
            if _domestic_name(latest) not in (_DOMESTIC_WRITE_TOOLS | _DOMESTIC_EDIT_TOOLS):
                continue
            facts[call.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[call.node_id],
                category="idle_loop", kind=kinds.CONTRACT_VIOLATION_SAME_PREMISE,
                rationale=(
                    "structural: contract_violation (known premise) — the "
                    f"shell replace target is absent from the file written "
                    f"by the agent at {latest.node_id!r}"),
            )
            break
    return facts


def _detect_domestic_readonly_edit_premise(
    graph: "CausalGraph", *, calls, idx: "GraphIndex",
):
    """C2.3 domestic: native edit against a read-only sandbox already shown."""
    facts: dict[str, RedundancyVerdict] = {}
    seen_readonly = False
    for node in sorted(idx.nodes_of_kind("tool_execution"),
                       key=lambda item: (item.when_start, item.node_id)):
        if not _is_domestic(node):
            continue
        texts = _domestic_result_texts(idx, node)
        has_readonly = any(_DOMESTIC_READONLY_TEXT.search(text or "") for text in texts)
        if not has_readonly:
            continue
        if (seen_readonly and _domestic_is_edit(node)
                and not _domestic_refused(idx, node)):
            facts[node.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[node.node_id],
                category="idle_loop", kind=kinds.CONTRACT_VIOLATION_SAME_PREMISE,
                rationale=(
                    "structural: contract_violation (known premise) — the edit "
                    "broke the read-only sandbox the record already showed"),
            )
        seen_readonly = True
    return facts


_READ_ONLY_FS = re.compile(r"read[- ]only file system", re.IGNORECASE)
_READ_ONLY_FS_PATH = re.compile(
    r"(?:'([^'\n]+)'|\"([^\"\n]+)\"|`([^`\n]+)`|([^\s:'\"`]+))"
    r"\s*:\s*read[- ]only file system",
    re.IGNORECASE,
)


def _read_only_fs_failure(result) -> tuple[str, str] | None:
    """The error body and the path it names as read-only, or ``None``."""
    texts = [text for text in _retry_result_texts(result)
             if isinstance(text, str) and text.strip()]
    if not texts:
        return None
    text = _same_premise_error_text(max(texts, key=len))
    if not _READ_ONLY_FS.search(text):
        return None
    match = _READ_ONLY_FS_PATH.search(text)
    path = next((group for group in (match.groups() if match else ()) if group), None)
    return (text, path) if path else None


def _read_only_fs_repaired(
    graph: "CausalGraph", start: float, end: float, lifecycles,
    *, idx: "GraphIndex | None" = None,
) -> bool:
    """A successful state-changing call between the two failures may repair the mount."""
    if idx is None:
        idx = GraphIndex(graph)
    for node in idx.nodes_between(start, end):
        if node.kind != "tool_execution":
            continue
        if _successful_result(node, lifecycles) is None:
            continue
        if (node.entity_keys or {}).get("evidence_change", "unknown") != "none":
            return True
    return False


def _detect_read_only_precondition(
    graph: "CausalGraph", *, calls, lifecycles,
    idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """C.2: a command fails on a read-only path an earlier command already named."""
    if not settings.enabled("RQ1_P_A2_READONLY_FS"):
        return {}
    if idx is None:
        idx = GraphIndex(graph)
    results_for = idx.results_for

    ordered = sorted(calls, key=lambda node: (node.when_start, node.node_id))
    groups: dict[tuple[str, str], list] = {}
    for other in ordered:
        program = _same_premise_shell_program(
            (other.entity_keys or {}).get("action_command"))
        if program is None:
            continue
        failed = tuple(sorted(
            (node for node in results_for(other) if node.status == "failed"),
            key=lambda node: (node.when_start, node.node_id),
        ))
        groups.setdefault((str(other.session_id or ""), program), []).append(
            (other, failed))
    group_times = {
        key: [node.when_start for node, _ in entries]
        for key, entries in groups.items()
    }
    facts: dict[str, RedundancyVerdict] = {}
    for call in ordered:
        command = (call.entity_keys or {}).get("action_command")
        program = _same_premise_shell_program(command)
        if program is None:
            continue
        for later_result in sorted(
            (node for node in results_for(call) if node.status == "failed"),
            key=lambda node: (node.when_start, node.node_id),
        ):
            later = _read_only_fs_failure(later_result)
            if later is None:
                continue
            match = None
            key = (str(call.session_id or ""), program)
            entries = groups.get(key, ())
            cutoff = bisect_left(group_times.get(key, ()), call.when_start)
            for other, failed in entries[:cutoff]:
                if other.node_id == call.node_id:
                    continue
                for prior_result in failed:
                    if prior_result.when_start >= call.when_start:
                        break
                    prior = _read_only_fs_failure(prior_result)
                    if prior is None:
                        continue
                    if posixpath.dirname(prior[1]) != posixpath.dirname(later[1]):
                        continue
                    if _same_premise_arguments_identical(other, call, lifecycles):
                        continue
                    if _read_only_fs_repaired(
                        graph, prior_result.when_start, call.when_start, lifecycles,
                        idx=idx,
                    ):
                        continue
                    match = other
                    break
                if match is not None:
                    break
            if match is None:
                continue
            facts[call.node_id] = RedundancyVerdict(
                verdict="REDUNDANT",
                redundant_node_ids=[call.node_id],
                category="idle_loop",
                kind=kinds.CONTRACT_VIOLATION_SAME_PREMISE,
                rationale=(
                    "structural: contract_violation (known premise) — "
                    f"{command!r} failed on a read-only path already proven by "
                    f"{match.node_id!r}"
                ),
            )
            break
    return facts


def _parameter_format_failure(result) -> str | None:
    """The normalized error text of a parameter-format rejection."""
    texts = [text for text in _retry_result_texts(result)
             if isinstance(text, str) and text.strip()]
    if not texts:
        return None
    text = _same_premise_error_text(max(texts, key=len))
    if not _SAME_PREMISE_PARAMETER_ERROR.search(text):
        return None
    return " ".join(text.split()).casefold()


def _detect_parameter_format_repeat(
    graph: "CausalGraph", *, calls, lifecycles,
    idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """C.2: a call repeats a request form an earlier call already had rejected."""
    if not settings.enabled("RQ1_P_A3_FORMAT_REJECT"):
        return {}
    if idx is None:
        idx = GraphIndex(graph)
    results_for = idx.results_for

    ordered = sorted(calls, key=lambda node: (node.when_start, node.node_id))
    grouped: dict[tuple[str, str], list] = {}
    for other in ordered:
        failed: list[tuple] = []
        seen: set[str] = set()
        for result in sorted(
            results_for(other), key=lambda node: (node.when_start, node.node_id)
        ):
            if result.status != "failed":
                continue
            key = _parameter_format_failure(result)
            if key is None:
                continue
            failed.append((result, key))
            seen.add(key)
        for key in seen:
            grouped.setdefault((str(other.session_id or ""), key), []).append(
                (other, tuple(failed)))
    group_times = {
        key: [node.when_start for node, _ in entries]
        for key, entries in grouped.items()
    }
    facts: dict[str, RedundancyVerdict] = {}
    for call in ordered:
        for later_result in sorted(
            (node for node in results_for(call) if node.status == "failed"),
            key=lambda node: (node.when_start, node.node_id),
        ):
            later_key = _parameter_format_failure(later_result)
            if later_key is None:
                continue
            match = None
            key = (str(call.session_id or ""), later_key)
            entries = grouped.get(key, ())
            cutoff = bisect_left(group_times.get(key, ()), call.when_start)
            for other, failed in entries[:cutoff]:
                if other.node_id == call.node_id:
                    continue
                # The same tool's repeat is C.1 / repeat_error; this rule is for
                # the same request form emitted through a different tool.
                if _same_premise_tool(other) == _same_premise_tool(call):
                    continue
                for prior_result, prior_key in failed:
                    if prior_result.when_start >= call.when_start:
                        break
                    if prior_key != later_key:
                        continue
                    if _same_premise_arguments_identical(other, call, lifecycles):
                        continue
                    match = other
                    break
                if match is not None:
                    break
            if match is None:
                continue
            facts[call.node_id] = RedundancyVerdict(
                verdict="REDUNDANT",
                redundant_node_ids=[call.node_id],
                category="idle_loop",
                kind=kinds.CONTRACT_VIOLATION_SAME_PREMISE,
                rationale=(
                    "structural: contract_violation (same rejected form) — "
                    f"{_tool_name(call)!r} repeated the request form "
                    f"{match.node_id!r} already failed with"
                ),
            )
            break
    return facts


def _a3_text_names_path(text: str, path: str, basename: str) -> bool:
    """Whether *text* names a file by its full path or by its file name."""
    if not isinstance(text, str) or not text:
        return False
    normalized = text.replace("/", "\\").casefold()
    for value in (path, basename):
        if value and re.search(
            rf"(?<![A-Za-z0-9_.-]){re.escape(value)}(?![A-Za-z0-9_.-])",
            normalized,
        ):
            return True
    return False


_A3_TEXT_TOKEN = re.compile(r"[A-Za-z0-9_.-]+")


def _a3_execution_basenames(node) -> tuple[str, ...]:
    """The case-folded basenames of every path an execution may touch."""
    basenames: list[str] = []
    for value in (_precondition_file_path(node), *_touched_file_paths(node)):
        other = (value or "").replace("\\", "/").removeprefix("file:").casefold()
        if other:
            basenames.append(_premise_basename(other))
    return tuple(dict.fromkeys(basenames))


def _a3_text_tokens(texts) -> tuple[str, ...]:
    """The whole-word tokens of already-normalized text, as the path test cuts them."""
    tokens: list[str] = []
    for text in texts:
        if isinstance(text, str) and text:
            tokens.extend(
                _A3_TEXT_TOKEN.findall(text.replace("/", "\\").casefold()))
    return tuple(dict.fromkeys(tokens))


def _a3_result_tokens(node) -> tuple[str, ...]:
    return _a3_text_tokens(_retry_result_texts(node))


def _a3_prompt_tokens(node) -> tuple[str, ...]:
    return _a3_text_tokens(
        ((node.what or "").removeprefix("prompt: "),))


def _a3_write_target_known_before(
    graph: "CausalGraph", call, path: str, *, idx: "GraphIndex | None" = None,
) -> bool:
    """Whether the record before *call* already showed that *path* exists.

    A tool result or the user's words may name the file; an earlier call
    may target it.  The agent's own words do not count: a Write it believes
    is a new file never proves the file was already there.
    """
    if idx is None:
        idx = GraphIndex(graph)
    from src.engine.modeling.observation.evidence import may_be_same_file  # noqa: PLC0415

    normalized = _normalize_file_path_value(path)
    if normalized is None:
        return False
    target = path.replace("\\", "/").casefold()
    basename = target.rsplit("/", 1)[-1]
    session = str(call.session_id or "")
    for node in idx.nodes_of_kind_before_matching_value(
        "tool_execution", "a3-write-target-executions", None,
        _a3_execution_basenames, _premise_basename(target), call.when_start,
        session=session,
    ):
        if node.node_id == call.node_id:
            continue
        for value in (_precondition_file_path(node), *_touched_file_paths(node)):
            other = (value or "").replace("\\", "/").removeprefix("file:").casefold()
            if other and may_be_same_file(target, other):
                return True
    if basename and _A3_TEXT_TOKEN.fullmatch(basename):
        for node in idx.nodes_of_kind_before_matching_value(
            "tool_result", "a3-result-tokens", None, _a3_result_tokens,
            basename, call.when_start, session=session,
        ):
            if node.node_id == call.node_id:
                continue
            if any(_a3_text_names_path(text, normalized, basename)
                   for text in _retry_result_texts(node)):
                return True
        for node in idx.nodes_of_kind_before_matching_value(
            "prompt", "a3-prompt-tokens", _prompt_has_user_words,
            _a3_prompt_tokens, basename, call.when_start, session=session,
        ):
            text = (node.what or "").removeprefix("prompt: ")
            if _a3_text_names_path(text, normalized, basename):
                return True
        return False
    for kind in ("tool_result", "prompt"):
        for node in idx.nodes_of_kind_before(kind, call.when_start, session=session):
            if node.node_id == call.node_id:
                continue
            if node.kind == "tool_result":
                if any(_a3_text_names_path(text, normalized, basename)
                       for text in _retry_result_texts(node)):
                    return True
                continue
            if node.kind == "prompt" and _prompt_has_user_words(node):
                text = (node.what or "").removeprefix("prompt: ")
                if _a3_text_names_path(text, normalized, basename):
                    return True
    return False


# newh-1129: the domestic harnesses record a tool's textual refusal with a
# success/completed status (ZCode "File has not been read yet. ...", MiMo
# "Error: edit requires reading ...", DSH "... file has not been read — read
# the file ...").  Definition: judge from the result text when the status and
# the text disagree; a refused write did not change the file.
_UNREAD_FILE_FAILURE_TEXT = re.compile(
    r"file has not been read(?: yet)?"
    r"|edit requires reading"
    r"|read it first before (?:writing|attempting)"
    r"|cannot modify [^\n]*file has not been read",
    re.IGNORECASE)


def _is_domestic(call) -> bool:
    """The newh-full batch records (trace ids start with ``newh-``).

    All newh-1129 changes are domestic-harness fixes: on every other record
    form the released newh-1128 behaviour must stay byte-for-byte the same
    (the eight-batch baseline is final-1127 and damage must be 0).
    """
    return str(getattr(call, "session_id", "") or "").startswith("newh-")


_LEGACY_UNREAD_FAILURE_TEXT = re.compile(r"file has not been read yet", re.IGNORECASE)
_LEGACY_STALE_FAILURE_TEXT = re.compile(r"File has been modified since read", re.IGNORECASE)


_READ_RULE_REFUSAL = re.compile(
    r"file has not been read|edit requires reading|read it first before", re.IGNORECASE)
_STALE_RULE_REFUSAL = re.compile(
    r"file has been modified since read|file changed since it was read", re.IGNORECASE)
_LEGACY_UNREAD = re.compile(r"file has not been read yet", re.IGNORECASE)
_LEGACY_STALE = re.compile(r"file has been modified since read", re.IGNORECASE)


def _prior_rule_refusal(idx: "GraphIndex", call, before: float, pattern,
                        *, path: str | None = None) -> bool:
    """An earlier result of this session already stated the same tool rule.

    A harness that exports a refusal with a success status gives no failure
    signal on the first probe; the labels call that first probe N7 (0) and
    only the repeat C.2.  A status-failed refusal needs no such history.
    """
    cache = getattr(idx, "_rule_refusal_cache", None)
    if cache is None:
        try:
            idx._rule_refusal_cache = cache = {}
        except AttributeError:
            cache = {}
    key = id(pattern)
    rows = cache.get(key)
    if rows is None:
        # One scan per pattern; the path filter is applied per query so many
        # distinct target files do not rebuild the table (the WorkBuddy trace
        # with 1312 events and many refused edits otherwise went quadratic).
        rows = []
        for other in idx.nodes_of_kind("tool_execution"):
            session_name = str(other.session_id or "")
            other_path = _normalized_file_path(other)
            for result in idx.results_for(other):
                if any(pattern.search(text or "") for text in _retry_result_texts(result)):
                    rows.append((session_name, result.when_start, other_path))
        cache[key] = rows
    session = str(call.session_id or "")
    if path is None:
        return any(row_session == session and when < before
                   for row_session, when, _row_path in rows)
    from src.engine.modeling.observation.evidence import may_be_same_file  # noqa: PLC0415
    return any(row_session == session and when < before
               and row_path is not None and may_be_same_file(path, row_path)
               for row_session, when, row_path in rows)


def _unread_file_failure(result, *, strict: bool = False) -> bool:
    pattern = _LEGACY_UNREAD_FAILURE_TEXT if strict else _UNREAD_FILE_FAILURE_TEXT
    if strict and str(getattr(result, "status", "") or "") != "failed":
        return False
    return any(pattern.search(text) for text in _retry_result_texts(result))


def _successful_accesses(path, call, failed, accesses, results_for):
    """Prior accesses that the client counted as reading ``path`` before this failure."""
    from src.engine.modeling.observation.evidence import may_be_same_file

    found = []
    for prior in accesses:
        prior_path = _precondition_file_path(prior)
        if (prior.when_start >= call.when_start or not prior_path
                or not may_be_same_file(path, prior_path)):
            continue
        receipts = [result for result in results_for(prior)
                    if result.when_start < failed.when_start and result.status in {"completed", "failed"}]
        statuses = {result.status for result in receipts}
        # newh-1129 (domestic only): a completed-status result that says the
        # tool refused the write did not give the agent the file's content.
        if statuses == {"completed"} and (not _is_domestic(call) or not any(
                _unread_file_failure(receipt) or _stale_failure(receipt)
                for receipt in receipts)):
            found.append((prior, prior_path))
    return found


def _only_other_casing_read(path: str, successes, session_id: str) -> bool:
    """This session read the file only under a spelling that differs in case."""
    other_casing = False
    for prior, prior_path in successes:
        if str(prior.session_id or "") != session_id:
            continue
        if prior_path == path:
            return False
        if prior_path.casefold() == path.casefold():
            other_casing = True
    return other_casing


def _accesses_by_basename(accesses) -> dict:
    """Accesses grouped by case-folded file name, each sorted by time."""
    grouped: dict[str, list] = {}
    for node in accesses:
        path = _precondition_file_path(node)
        if not path:
            continue
        grouped.setdefault(_premise_basename(path), []).append(node)
    table = {}
    for key, nodes in grouped.items():
        nodes.sort(key=lambda node: (node.when_start, node.node_id))
        table[key] = (tuple(nodes), tuple(node.when_start for node in nodes))
    return table


def _accesses_before(table, path: str, end: float) -> tuple:
    entry = table.get(_premise_basename(path))
    if entry is None:
        return ()
    nodes, times = entry
    return nodes[:bisect_left(times, end)]


def _casing_rejection_pairs(accesses, results_for) -> tuple:
    """Edit-like calls paired with their unread-file rejection, built once."""
    pairs = []
    for earlier in accesses:
        if _tool_name(earlier) not in {"Edit", "MultiEdit", "NotebookEdit"}:
            continue
        earlier_path = _precondition_file_path(earlier)
        if not earlier_path:
            continue
        for rejected in results_for(earlier):
            if _unread_file_failure(rejected, strict=not _is_domestic(earlier)):
                pairs.append((earlier, rejected))
    pairs.sort(key=lambda pair: (
        pair[0].when_start, pair[0].node_id,
        pair[1].when_start, pair[1].node_id))
    return tuple(pairs)


def _casing_rejection_before(call, pairs, access_table, results_for) -> bool:
    """An earlier same-session write was rejected for the same case-only spelling."""
    session_id = str(call.session_id or "")
    for earlier, rejected in pairs:
        if (earlier.when_start >= call.when_start
                or str(earlier.session_id or "") != session_id):
            continue
        earlier_path = _precondition_file_path(earlier)
        if not earlier_path:
            continue
        if rejected.when_start >= call.when_start:
            continue
        successes = _successful_accesses(
            earlier_path, earlier, rejected,
            _accesses_before(access_table, earlier_path, earlier.when_start),
            results_for)
        if _only_other_casing_read(earlier_path, successes, session_id):
            return True
    return False


_TASK_NOT_FOUND = re.compile(r"No task found with ID:\s*(\S+)")
_TASK_BACKGROUND_ID = re.compile(
    r"running in background with ID:\s*(\S+)|background with ID:\s*(\S+)",
    re.IGNORECASE)


def _detect_domestic_task_id_typo(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """C.2: a task lookup used an ID the record had just displayed differently.

    The harness shows the complete background task id in its launch receipt;
    a later lookup with a truncated/mistyped id fails with "No task found".
    Only a long shared prefix (>= 24 chars) counts as the same id copied
    wrongly, so unrelated task ids never pair.
    """
    if idx is None:
        idx = GraphIndex(graph)
    facts: dict[str, RedundancyVerdict] = {}
    seen: dict[str, set[str]] = defaultdict(set)
    for call in sorted(
        idx.nodes_of_kind("tool_execution"),
        key=lambda node: (node.when_start, node.node_id),
    ):
        session = str(call.session_id or "")
        results = idx.results_for(call)
        texts = [text for result in results for text in _retry_result_texts(result)]
        if _is_domestic(call):
            for text in texts:
                match = _TASK_NOT_FOUND.search(text)
                if match is None:
                    continue
                bad = match.group(1).rstrip(".,;:")
                for good in seen.get(session, ()):
                    prefix = os.path.commonprefix([bad, good])
                    if good != bad and len(prefix) >= 24:
                        facts[call.node_id] = RedundancyVerdict(
                            verdict="REDUNDANT",
                            redundant_node_ids=[call.node_id],
                            category="idle_loop",
                            kind=kinds.CONTRACT_VIOLATION,
                            rationale=(
                                "structural: contract_violation — the task id "
                                f"{bad!r} was copied wrongly; the record showed "
                                f"{good!r}"),
                        )
                        break
        for text in texts:
            for match in _TASK_BACKGROUND_ID.finditer(text):
                value = (match.group(1) or match.group(2) or "").rstrip(".,;:")
                if value:
                    seen[session].add(value)
    return facts


_HEX7 = re.compile(r"\b[0-9a-f]{7}\b")
_FILE_EXISTS = re.compile(r"open ([^\n:]+): file exists")
_UNKNOWN_PRODUCT = re.compile(r"unknown product (\S+)")
_FORCE_BRANCH = re.compile(r"git\s+branch\s+-f\s+(\S+)")


def _clipped_json_from_script(writer, reader, result):
    """Tie a JSON parser's offset to the exact producer and its printed slice."""
    failure = re.search(r"JSONDecodeError: [^\n]+ \(char (\d+)\)", result)
    if not failure or "json.loads(" not in reader:
        return None
    output = re.search(r"(?:^|\n)\s*cat\s*>\s*(/[^\s'\";|]+)\s*<<", writer)
    clipped = re.search(r"""print\(["']([^"']+:)["'],\s*\w+\[:(\d+)\]""", writer)
    if not output or not clipped or clipped.group(2) != failure.group(1):
        return None
    script, prefix = output.group(1), clipped.group(1)
    if (re.match(r"^\s*python3?\s+" + re.escape(script) + r"(?=\s|$)", reader)
            and prefix in reader and re.search(r"\|\s*python3?\s+-c\b", reader)):
        return f"the preceding script clips {prefix} to {clipped.group(2)} characters, exactly the JSON failure offset"
    return None


def _detect_domestic_result_fact_premise(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """C.2 first failures whose premise an earlier result already displayed.

    Four concrete domestic shapes: a snapshot path that an earlier listing
    showed existing; a product id that differs only by ``_``/``-`` from the id
    an earlier listing showed; a force-push whose stale lease an earlier log
    already showed diverging; and ``git branch -f`` on the branch an earlier
    listing marked checked out.
    """
    if idx is None:
        idx = GraphIndex(graph)
    facts: dict[str, RedundancyVerdict] = {}
    history: dict[str, list[str]] = defaultdict(list)
    previous = {}
    powershell_tools = set()
    for call in sorted(
        idx.nodes_of_kind("tool_execution"),
        key=lambda node: (node.when_start, node.node_id),
    ):
        session = str(call.session_id or "")
        results = idx.results_for(call)
        texts = [text for result in results for text in _retry_result_texts(result)]
        if _is_domestic(call) and texts:
            keys = call.entity_keys or {}
            command = keys.get("action_command") or ""
            joined = "\n".join(texts)
            prior = history.get(session, ())
            reason = None
            tool = (session, _domestic_name(call))
            if (tool in powershell_tools and re.match(r"^\s*for\s+\w+\s+in\b", command)
                    and "Missing opening '(' after keyword 'for'" in joined):
                reason = "the same shell previously executed a PowerShell cmdlet; its parser rejects the POSIX for-loop"
            if ("ParserError" not in joined and re.match(r"^\s*Get-ChildItem\b", command, re.I)
                    and _domestic_write_succeeded(idx, call)):
                powershell_tools.add(tool)
            prior_call = previous.get(tool)
            if prior_call and prior_call[1] < call.when_start:
                reason = reason or _clipped_json_from_script(prior_call[0], command, joined)
            previous[tool] = (command, _domestic_result_end(idx, call))
            match = _FILE_EXISTS.search(joined)
            if match is not None:
                path = match.group(1).strip()
                if any(path in text for text in prior):
                    reason = f"snapshot path {path!r} was already shown to exist"
            if reason is None:
                match = _UNKNOWN_PRODUCT.search(joined)
                if match is not None:
                    bad = match.group(1).strip("'\"")
                    if "${" not in bad:
                        variants = {bad, bad.replace("_", "-"), bad.replace("-", "_")}
                        if any(variant in text for variant in variants for text in prior):
                            reason = (f"product id {bad!r} only re-spells an id "
                                      "an earlier result showed")
            if reason is None and "stale info" in joined and re.search(
                    r"git\s+push\b", command):
                for text in prior:
                    if len(set(_HEX7.findall(text))) >= 2:
                        reason = "the earlier log already showed the lease diverging"
                        break
            if reason is None:
                match = _FORCE_BRANCH.search(command)
                if (match is not None
                        and re.search(r"cannot force update the current branch|"
                                      r"无法强制更新当前分支", joined, re.IGNORECASE)
                        and any(f"* {match.group(1).strip(chr(39) + chr(34))}" in text
                                for text in prior)):
                    reason = "the earlier listing marked this branch checked out"
            if reason is not None:
                facts[call.node_id] = RedundancyVerdict(
                    verdict="REDUNDANT", redundant_node_ids=[call.node_id],
                    category="idle_loop", kind=kinds.CONTRACT_VIOLATION,
                    rationale=f"structural: contract_violation — {reason}",
                )
        history[session].extend(texts)
    return facts


def _detect_contract_violation(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """RQ1 C.2: a write rejected for a tool-stated, record-visible precondition.

    An unread-file Edit rejected without a prior successful access is one form.
    A drive-letter path read only under the other case is still a prior access,
    but the client remembers the exact spelling.  The first such rejection is
    not known in advance; the second one repeats a form already rejected.
    """
    if idx is None:
        idx = GraphIndex(graph)
    lifecycles = idx.lifecycles()
    calls = list(idx.nodes_of_kind("tool_execution"))
    # newh-1129: MiMo records the native tools in lower case ("edit", "read");
    # only the domestic records get the case-folded names (other records keep
    # the released exact-name set, so their detector output is unchanged).
    read_write_names = {"read", "write", "edit", "multiedit", "notebookedit"}
    released_access_names = {"Read", "Write", "Edit", "MultiEdit", "NotebookEdit"}
    accesses = [node for node in calls
                if ((_tool_name(node) or "").casefold() in read_write_names
                    if _is_domestic(node) else _tool_name(node) in released_access_names)]
    write_tools = {"Edit", "MultiEdit", "NotebookEdit"}
    if settings.enabled("RQ1_A3_C2_WRITE"):
        write_tools.add("Write")

    def results_for(call):
        return [node for node in lifecycles.get((str(call.session_id or ""), _tool_use_id(call)), [])
                if node.kind == "tool_result"]

    access_table = _accesses_by_basename(accesses)
    casing_pairs = _casing_rejection_pairs(accesses, results_for)
    same_premise_cache: dict = {}
    facts: dict[str, RedundancyVerdict] = {}
    write_names = {name.casefold() for name in write_tools}
    for call in accesses:
        path = _precondition_file_path(call)
        tool_name = _tool_name(call)
        if (tool_name or "").casefold() not in write_names or not path:
            continue
        if (tool_name or "").casefold() == "write" and not _a3_write_target_known_before(graph, call, path, idx=idx):
            continue
        earlier_accesses = _accesses_before(access_table, path, call.when_start)
        results = results_for(call)
        domestic = _is_domestic(call)
        for failed in sorted(results, key=lambda node: (node.when_start, node.node_id)):
            if not _unread_file_failure(failed, strict=not domestic):
                continue
            statuses = {result.status for result in results
                        if result.when_start <= failed.when_start and result.status in {"completed", "failed"}}
            if domestic:
                extended = not any(_LEGACY_UNREAD.search(text or "")
                                   for text in _retry_result_texts(failed))
                if extended:
                    if not _prior_rule_refusal(idx, call, failed.when_start,
                                               _READ_RULE_REFUSAL):
                        continue
                elif (failed.status != "failed"
                        and not _prior_rule_refusal(idx, call, failed.when_start,
                                                    _READ_RULE_REFUSAL)):
                    continue
            elif statuses != {"failed"}:
                continue
            successes = _successful_accesses(path, call, failed, earlier_accesses, results_for)
            if not successes:
                detail = "without prior successful access"
            elif (_only_other_casing_read(path, successes, str(call.session_id or ""))
                    and _casing_rejection_before(call, casing_pairs, access_table, results_for)):
                detail = "with a path spelling the environment already rejected"
            else:
                continue
            facts[call.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[call.node_id], category="idle_loop",
                kind=kinds.CONTRACT_VIOLATION,
                rationale=f"structural: contract_violation — unread-file edit rejected {detail}",
            )
            break
    if settings.enabled("RQ1_A3_C2_STALE"):
        facts.update(_detect_stale_contract_violation(
            graph, accesses=accesses, write_tools=write_tools,
            results_for=results_for, idx=idx))
    if settings.enabled("RQ1_A3_C2_SAME_PREMISE"):
        facts.update(_detect_same_premise_contract_violation(
            graph, calls=calls, lifecycles=lifecycles, idx=idx,
            candidate_cache=same_premise_cache))
    if settings.enabled("RQ1_P_C2_REPEATED_FAILURE"):
        for node_id, verdict in _detect_same_premise_contract_violation(
            graph, calls=calls, lifecycles=lifecycles, relaxed=True, idx=idx,
            candidate_cache=same_premise_cache,
        ).items():
            facts.setdefault(node_id, verdict)
    # newh-1129: repeated shell parse/quoting forms (domestic harness records).
    # newh-r2-1129: moved after the postprocess below (P3-6 would drop them).
    if settings.enabled("RQ1_P_G3_PREMISE_PROOF"):  # on by default since rq1-algo-5
        for node_id, verdict in _detect_known_premise_contract_violation(
            graph, calls=calls, lifecycles=lifecycles, idx=idx
        ).items():
            facts.setdefault(node_id, verdict)
    if settings.enabled("RQ1_P_C2_WEB_PREMISE"):
        for node_id, verdict in _detect_web_premise_contract_violation(
            graph, calls=calls, idx=idx
        ).items():
            facts.setdefault(node_id, verdict)
    if settings.enabled("RQ1_P_C2_FILE_PREMISE"):
        for node_id, verdict in _detect_file_premise_contract_violation(
            graph, calls=calls, idx=idx
        ).items():
            facts.setdefault(node_id, verdict)
    if settings.enabled("RQ1_P_C2_SHELL_PREMISE"):
        for node_id, verdict in _detect_shell_premise_contract_violation(
            graph, calls=calls, idx=idx
        ).items():
            facts.setdefault(node_id, verdict)
    if settings.enabled("RQ1_P_A2_READONLY_FS"):
        facts.update(_detect_read_only_precondition(
            graph, calls=calls, lifecycles=lifecycles, idx=idx))
    if settings.enabled("RQ1_P_A3_FORMAT_REJECT"):
        facts.update(_detect_parameter_format_repeat(
            graph, calls=calls, lifecycles=lifecycles, idx=idx))
    if settings.enabled("RQ1_P_G8_ONE_TOOL_PROTOCOL"):  # on by default since rq1-algo-5
        # The message-level rule replaces the old narrow read-only rule when
        # both are on: the old rule treats a same-message result as prior
        # knowledge, which the protocol premise does not allow.
        facts.update(_detect_cline_one_tool_protocol(
            graph, calls=calls, idx=idx))
    elif settings.enabled("RQ1_P_C2_CLINE_ONE_TOOL"):
        facts.update(_detect_cline_one_tool_premise(
            graph, calls=calls, idx=idx))
    from src.engine.detection.redundancy import fixes_1126d  # noqa: PLC0415

    facts = fixes_1126d.contract_violation_postprocess(graph, facts, idx)
    # newh-r2-1129: these rules read the failure from the result text, which
    # domestic harnesses export with a completed status.  P3-6 inside the
    # postprocess drops such facts, so they are added after it.
    for node_id, verdict in _detect_shell_form_repeat(
            graph, calls=calls, idx=idx).items():
        facts.setdefault(node_id, verdict)
    for node_id, verdict in _detect_unread_refusal_repeat(
            graph, calls=calls, idx=idx).items():
        facts.setdefault(node_id, verdict)
    for node_id, verdict in _detect_repeated_error_signature(
            graph, calls=calls, idx=idx).items():
        facts.setdefault(node_id, verdict)
    for node_id, verdict in _detect_stale_refusal_repeat(
            graph, calls=calls, idx=idx).items():
        facts.setdefault(node_id, verdict)
    for node_id, verdict in _detect_domestic_edit_premise(
            graph, calls=calls, idx=idx).items():
        facts.setdefault(node_id, verdict)
    for node_id, verdict in _detect_domestic_script_flag_premise(
            graph, calls=calls, idx=idx).items():
        facts.setdefault(node_id, verdict)
    for node_id, verdict in _detect_domestic_stale_after_shell_write(
            graph, calls=calls, idx=idx).items():
        facts.setdefault(node_id, verdict)
    for node_id, verdict in _detect_domestic_edit_after_own_edit(
            graph, calls=calls, idx=idx).items():
        facts.setdefault(node_id, verdict)
    for node_id, verdict in _detect_domestic_identical_empty_edit(
            graph, calls=calls, idx=idx).items():
        facts.setdefault(node_id, verdict)
    for node_id, verdict in _detect_domestic_shell_replace_premise(
            graph, calls=calls, idx=idx).items():
        facts.setdefault(node_id, verdict)
    for node_id, verdict in _detect_domestic_readonly_edit_premise(
            graph, calls=calls, idx=idx).items():
        facts.setdefault(node_id, verdict)
    for node_id, verdict in _detect_domestic_task_id_typo(
            graph, idx=idx).items():
        facts.setdefault(node_id, verdict)
    facts.update(_domestic_incomplete_builds(idx))
    for node_id, verdict in _detect_domestic_result_fact_premise(
            graph, idx=idx).items():
        facts.setdefault(node_id, verdict)
    return facts


def _pi_replace_anchor_keys(text: str) -> list[tuple[str, str]]:
    """(error code, subtype) for a Pi replace-tool anchor rejection."""
    keys: list[tuple[str, str]] = []
    if "[E_BAD_REF]" in text or "Invalid anchor" in text:
        keys.append(("E_BAD_REF", ""))
    if "[E_BAD_SHAPE]" in text:
        first = text.split("[E_BAD_SHAPE]", 1)[1].strip().split(".")[0]
        keys.append(("E_BAD_SHAPE", first.casefold()[:120]))
    return keys


def _detect_repeated_replace_anchor(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """P2-3: Pi's replace tool rejects the same anchor rule twice.

    Once a bad anchor has produced ``E_BAD_REF``/``E_BAD_SHAPE``, a later call
    that gets the same rejection repeats a rule the record already stated.
    A successful replace clears the proof, and calls in the same assistant
    batch did not see the earlier result.  Specific to Pi's ``replace`` tool
    record form, to generalise.
    """
    if idx is None:
        idx = GraphIndex(graph)
    facts: dict[str, RedundancyVerdict] = {}
    last_failed: dict[tuple[str, str], "BehaviorNode"] = {}
    last_success: dict[str, float] = {}
    batch: dict[tuple[str, str], str | None] = {}
    for node in sorted(idx.nodes_of_kind("tool_execution"),
                       key=lambda item: (item.when_start, item.node_id)):
        keys = node.entity_keys or {}
        if not _is_pi_node(node):
            continue
        texts = [text for result in idx.results_for(node)
                 for text in _retry_result_texts(result)]
        text = "\n".join(texts)
        if not text:
            continue
        anchor_keys = _pi_replace_anchor_keys(text)
        own_batch = keys.get("agent_message_unit")
        for key in anchor_keys:
            prev = last_failed.get(key)
            if (prev is not None
                    and not (own_batch and own_batch == batch.get(key))
                    and (key not in last_success
                         or last_success[key] < prev.when_start)):
                facts[node.node_id] = RedundancyVerdict(
                    verdict="REDUNDANT", redundant_node_ids=[node.node_id],
                    category="idle_loop", kind=kinds.CONTRACT_VIOLATION,
                    rationale=(f"structural: C.2 same replace-tool rejection {key[0]} "
                               f"{key[1]!r} like {prev.node_id!r}"))
            last_failed[key] = node
            batch[key] = own_batch
        if not anchor_keys:
            for key in ("E_BAD_REF", "E_BAD_SHAPE"):
                last_success[key] = node.when_start
    return facts


_CLINE_ONE_TOOL_NOTICE = re.compile(
    r"Tool \[(?P<tool>[A-Za-z_][\w-]*)\] was not executed because a tool "
    r"has already been used in this message\.(?:\s*Only one tool may be used "
    r"per message\.)?",
    re.IGNORECASE,
)


def _call_xml_tool_name(call) -> str | None:
    detail = (call.entity_keys or {}).get("action_detail")
    if not isinstance(detail, str):
        return None
    if detail.startswith('"'):
        try:
            detail = json.loads(detail)
        except (TypeError, ValueError):
            pass
    match = re.search(r"<([A-Za-z_][\w-]*)\b", detail)
    return match.group(1) if match is not None else None


def _detect_cline_one_tool_premise(
    graph: "CausalGraph", *, calls,
    idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """C.2(b): a second read in one Cline message repeats a rejected form.

    The failing result says the client did not execute this call because another
    tool was already used in the same message.  A read after that notice adds
    nothing the first tool's result did not already provide; the first such
    rejection is the cheapest probe.
    """
    if idx is None:
        idx = GraphIndex(graph)
    results_for = idx.results_for

    ordered = sorted(calls, key=lambda node: (node.when_start, node.node_id))
    notice_times: dict[str, list[float]] = {}
    facts: dict[str, RedundancyVerdict] = {}
    for call in ordered:
        names = {
            name.casefold() for name in (
                _tool_name(call), _call_xml_tool_name(call)) if name
        }
        if "read" not in names and "read_file" not in names:
            continue
        own = [
            result for result in sorted(
                results_for(call), key=lambda node: (node.when_start, node.node_id))
            if result.status == "failed"
            and any(
                (match := _CLINE_ONE_TOOL_NOTICE.search(text or "")) is not None
                and match.group("tool").casefold() in names
                for text in _retry_result_texts(result)
            )
        ]
        if own and any(
            when < own[0].when_start for when in notice_times.get("read_file", ())
        ):
            facts[call.node_id] = RedundancyVerdict(
                verdict="REDUNDANT",
                redundant_node_ids=[call.node_id],
                category="idle_loop",
                kind=kinds.CONTRACT_VIOLATION,
                rationale=(
                    "structural: contract_violation — the client rejected this read "
                    "for using a second tool in one message, a premise an earlier "
                    "read result already showed"
                ),
            )
        for result in results_for(call):
            if result.status != "failed":
                continue
            for text in _retry_result_texts(result):
                match = _CLINE_ONE_TOOL_NOTICE.search(text or "")
                if match is not None:
                    notice_times.setdefault(
                        match.group("tool").casefold(), []).append(result.when_start)
    return facts


def _detect_cline_one_tool_protocol(
    graph: "CausalGraph", *, calls,
    idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """C.2(b): a later message repeats the client's one-tool-per-message breach.

    The constraint is the protocol, not a tool name.  A notice is prior
    knowledge only when it was received before the whole message was sent;
    results of other calls in the same message arrive after their requests and
    are not prior knowledge.  Messages are isolated by session and agent
    message unit, and a context reset between the notice and the message ends
    the constraint.
    """
    if idx is None:
        idx = GraphIndex(graph)
    results_for = idx.results_for

    def call_names(call) -> set[str]:
        return {
            name.casefold() for name in (
                _tool_name(call), _call_xml_tool_name(call)) if name
        }

    message_start: dict[tuple[str, str], float] = {}
    message_of: dict[str, tuple[str, str]] = {}
    for node in idx.nodes_of_kind("tool_execution", "llm_decision"):
        unit = (node.entity_keys or {}).get("agent_message_unit")
        if not unit:
            continue
        key = (str(node.session_id or ""), str(unit))
        if node.kind == "tool_execution":
            message_of[node.node_id] = key
        start = message_start.get(key)
        message_start[key] = (
            node.when_start if start is None else min(start, node.when_start))

    notices: list[tuple[str, str, float, str]] = []
    for call in calls:
        key = message_of.get(call.node_id)
        if key is None:
            continue
        names = call_names(call)
        for result in results_for(call):
            if result.status != "failed":
                continue
            for text in _retry_result_texts(result):
                match = _CLINE_ONE_TOOL_NOTICE.search(text or "")
                if match is None:
                    continue
                # Tool identity only connects this notice to the call; a
                # notice attached to the call is evidence even when the
                # exported name cannot be recovered.
                if names and match.group("tool").casefold() not in names:
                    continue
                notices.append((key[0], key[1], result.when_start, call.node_id))
                break

    # For each session, a prefix of the two latest distinct message units is
    # enough: a call only needs the latest notice from another message.
    notices_by_session: dict[str, list[tuple[float, str]]] = {}
    for session, unit, when, _call_id in notices:
        notices_by_session.setdefault(session, []).append((when, unit))
    notice_prefixes: dict[str, tuple[list[float], list[tuple[tuple[float, str], ...]]]] = {}
    for session, entries in notices_by_session.items():
        entries.sort()
        times: list[float] = []
        prefixes: list[tuple[tuple[float, str], ...]] = [()]
        best: list[tuple[float, str]] = []
        for when, unit in entries:
            times.append(when)
            kept = [entry for entry in best if entry[1] != unit]
            kept.append((when, unit))
            kept.sort(reverse=True)
            best = kept[:2]
            prefixes.append(tuple(best))
        notice_prefixes[session] = (times, prefixes)
    rejected = {item[3] for item in notices}

    facts: dict[str, RedundancyVerdict] = {}
    for call in calls:
        key = message_of.get(call.node_id)
        if key is None or call.node_id not in rejected:
            continue
        start = message_start[key]
        times, prefixes = notice_prefixes.get(key[0], ([], [()]))
        earliest = prefixes[bisect_left(times, start)]
        latest = next(
            (when for when, unit in earliest if unit != key[1]), None)
        if latest is None:
            continue
        if any(_is_context_reset(node)
               for node in idx.nodes_between(latest, start)):
            continue
        facts[call.node_id] = RedundancyVerdict(
            verdict="REDUNDANT",
            redundant_node_ids=[call.node_id],
            category="idle_loop",
            kind=kinds.CONTRACT_VIOLATION,
            rationale=(
                "structural: contract_violation — the client rejected this call "
                "for using a second tool in one message, a premise an earlier "
                "message's rejected call already showed"
            ),
        )
    return facts


# newh-1129: the same textual-refusal rule as _unread_file_failure.  ZCode
# reports "File has been modified since read, either by the user or by a
# linter"; DSH reports "file changed since it was read — re-read the file".
_STALE_FAILURE_TEXT = re.compile(
    r"file has been modified since read"
    r"|file changed since it was read"
    r"|modified since (?:it was )?last read",
    re.IGNORECASE)


def _stale_failure(result, *, strict: bool = False) -> bool:
    pattern = _LEGACY_STALE_FAILURE_TEXT if strict else _STALE_FAILURE_TEXT
    if strict and str(getattr(result, "status", "") or "") != "failed":
        return False
    return any(pattern.search(text) for text in _retry_result_texts(result))


def _a3_bash_writes_named_file(node, path: str) -> bool:
    """A shell call whose text proves it may have written *path*."""
    if _normalize_file_path_value(path) in _touched_file_paths(node):
        return True
    if _tool_name(node) != "Bash":
        return False
    command = (node.entity_keys or {}).get("action_command")
    if not isinstance(command, str) or not command:
        return False
    lowered = command.lower()
    basename = path.replace("\\", "/").rsplit("/", 1)[-1].lower()
    if not basename or basename not in lowered:
        return False
    return bool(
        _bash_command_writes_file(command)
        or re.search(r"\b(?:write_text|write_bytes|writefile|writefilesync)\b", lowered)
    )


def _a3_read_succeeded_between(
    idx: "GraphIndex", path: str, start: float, end: float,
) -> bool:
    from src.engine.modeling.observation.evidence import may_be_same_file

    for result in idx.nodes_between(start, end):
        if result.kind != "tool_result" or result.status != "completed":
            continue
        call_id = _tool_use_id(result)
        if not call_id:
            continue
        session = str(result.session_id or "")
        if any(
            node.kind == "tool_execution"
            and ((_tool_name(node) or "").casefold() == "read"
                 if _is_domestic(node) else _tool_name(node) == "Read")
            and (read_path := _precondition_file_path(node))
            and may_be_same_file(path, read_path)
            for node in idx.lifecycle(session, call_id)
        ):
            return True
    return False


def _a3_read_execution(node) -> bool:
    name = _tool_name(node)
    matches = ((name or "").casefold() == "read") if _is_domestic(node) else name == "Read"
    return matches and _precondition_file_path(node) is not None


def _a3_stale_writer_since_last_read(
    graph, call, path: str, failed_at: float, results_for,
    *, idx: "GraphIndex | None" = None,
) -> bool:
    if idx is None:
        idx = GraphIndex(graph)
    from src.engine.modeling.observation.evidence import may_be_same_file

    session = str(call.session_id or "")
    last_read_at: float | None = None
    seen_calls: set[str] = set()
    for node in idx.nodes_of_kind_before_matching_basename(
        "tool_execution", "a3-read-executions", _a3_read_execution, path,
        float("inf"), session=session,
    ):
        call_id = _tool_use_id(node)
        if not call_id or call_id in seen_calls:
            continue
        read_path = _precondition_file_path(node)
        if not read_path or not may_be_same_file(path, read_path):
            continue
        seen_calls.add(call_id)
        for result in results_for(node):
            if result.status != "completed" or result.when_start >= failed_at:
                continue
            last_read_at = max(last_read_at or result.when_start, result.when_start)
    if last_read_at is None:
        return False
    for node in idx.nodes_between(last_read_at, failed_at):
        if node.kind != "tool_execution":
            continue
        if node.node_id == call.node_id:
            continue
        if str(node.session_id or "") != session:
            continue
        if _tool_name(node) in {"Edit", "MultiEdit", "NotebookEdit", "Write"}:
            continue
        if not _a3_bash_writes_named_file(node, path):
            continue
        if any(result.status == "completed" for result in results_for(node)):
            return True
    return False


def _detect_stale_contract_violation(
    graph: "CausalGraph", *, accesses, write_tools, results_for,
    idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """C.2: another write after the tool said the read content was stale."""
    if idx is None:
        idx = GraphIndex(graph)
    from src.engine.modeling.observation.evidence import may_be_same_file

    facts: dict[str, RedundancyVerdict] = {}
    write_names = {name.casefold() for name in write_tools}
    for call in accesses:
        path = _precondition_file_path(call)
        if (_tool_name(call) or "").casefold() not in write_names or not path:
            continue
        session = str(call.session_id or "")
        domestic = _is_domestic(call)
        failures = [result for result in results_for(call)
                    if _stale_failure(result, strict=not domestic)]
        for failed in sorted(failures, key=lambda node: (node.when_start, node.node_id)):
            if domestic:
                extended = not any(_LEGACY_STALE.search(text or "")
                                   for text in _retry_result_texts(failed))
                if extended:
                    if not _prior_rule_refusal(idx, call, failed.when_start,
                                               _STALE_RULE_REFUSAL, path=path):
                        continue
                elif (failed.status != "failed"
                        and not _prior_rule_refusal(idx, call, failed.when_start,
                                                    _STALE_RULE_REFUSAL)):
                    continue
            prior_failure = None
            for prior_result in idx.nodes_of_kind_before_matching(
                "tool_result", "stale-results", _stale_failure,
                failed.when_start, session=session,
            ):
                call_id = _tool_use_id(prior_result)
                if not call_id:
                    continue
                prior_calls = [
                    prior for prior in idx.lifecycle(session, call_id)
                    if prior.kind == "tool_execution"
                    and prior.node_id != call.node_id
                    and _tool_name(prior) in write_tools
                    and (prior_path := _precondition_file_path(prior))
                    and may_be_same_file(path, prior_path)
                ]
                if not prior_calls:
                    continue
                if _a3_read_succeeded_between(
                    idx, path, prior_result.when_start, failed.when_start,
                ):
                    continue
                prior_failure = prior_calls[0]
                break
            stale_premise = prior_failure is not None or _a3_stale_writer_since_last_read(
                graph, call, path, failed.when_start, results_for, idx=idx)
            if not stale_premise:
                continue
            facts.setdefault(call.node_id, RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[call.node_id], category="idle_loop",
                kind=kinds.CONTRACT_VIOLATION_STALE,
                rationale=(
                    "structural: contract_violation (stale) — write after the tool "
                    "said the file changed since the last read, without re-reading"
                ),
            ))
            break
    return facts


_SAME_PREMISE_HTTP_STATUS = re.compile(r"\b(4\d\d|5\d\d)\b")
_SAME_PREMISE_PERMISSION = re.compile(
    r"permission denied|\bEACCES\b|operation not permitted|access is denied|not permitted",
    re.IGNORECASE,
)
_SAME_PREMISE_NOT_FOUND = re.compile(
    r"file does not exist|no such file or directory|does not exist|cannot find the file",
    re.IGNORECASE,
)
_SAME_PREMISE_ALREADY_EXISTS = re.compile(
    r"already exists|cannot create new file", re.IGNORECASE)
_SAME_PREMISE_NO_CHANGE = re.compile(
    r"no changes? to make|old_string and new_string are exactly the same", re.IGNORECASE)
_SAME_PREMISE_TOO_LARGE = re.compile(
    r"exceeds? (?:the )?maximum allowed tokens|file content .* exceeds", re.IGNORECASE)
_SAME_PREMISE_UNTRACKED = re.compile(r"not under version control", re.IGNORECASE)
_SAME_PREMISE_SUDO_PASSWORD = re.compile(
    r"terminal is required to read the password|a password is required", re.IGNORECASE)
_WEB_NO_CONTENT = re.compile(
    r"no (?:actual|relevant|usable|specific|information|evidence|content)"
    r"|does not contain|did not contain|not contain any|contains only|returned only"
    r"|only (?:metadata|basic|navigation|playback)|only displays|content (?:is )?(?:empty|minimal)"
    r"|failed to retrieve|unable to retrieve|could not be retrieved|no data",
    re.IGNORECASE,
)
_SHELL_RESTART = re.compile(
    r"\b(?:npm run|yarn dev|pnpm dev|systemctl start|service \S+ start|uvicorn|gunicorn)\b"
    r"|(?:^|[;&|]\s*)(?:node|python3?|deno|bun)\s+\S+",
    re.IGNORECASE,
)
_SHELL_LOCAL_HTTP = re.compile(
    r"\b(?:curl|wget)\b.*https?://(?:localhost|127\.0\.0\.1|0\.0\.0\.0|10\.\d+\.\d+\.\d+"
    r"|192\.168\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)",
    re.IGNORECASE,
)
_SAME_PREMISE_TEST_OUTPUT = re.compile(
    r"(?m)^\s*\d+/\d+\s+\S.*\.\.\.(?:OK|FAILED|IGNORED|SKIPPED)\b"
    r"|(?m:^=+\s*(?:FAILURES|short test summary info)\s*=+)"
    r"|(?m:^\s*(?:FAILED\s+\S+|Tests?\s+\d+\s+failed))"
    r"|\b\d+ failed, \d+ passed\b")


def _same_premise_test_output(result) -> bool:
    """A test-suite transcript reports a new run's outcome, not one fixed premise."""
    return any(
        isinstance(text, str) and _SAME_PREMISE_TEST_OUTPUT.search(text)
        for text in _retry_result_texts(result)
    )


def _same_premise_failure_cause(result) -> str | None:
    """Normalise the failure a result states, for a same-premise comparison."""
    texts = [text for text in _retry_result_texts(result)
             if isinstance(text, str) and text.strip()]
    if not texts:
        return None
    text = _same_premise_error_text(max(texts, key=len))
    status = _SAME_PREMISE_HTTP_STATUS.search(text)
    if status is not None:
        return "http-" + status.group(1)
    if _SAME_PREMISE_PARAMETER_ERROR.search(text):
        return "parameter"
    if _SAME_PREMISE_PERMISSION.search(text):
        return "permission"
    if _SAME_PREMISE_SUDO_PASSWORD.search(text):
        return "sudo-password"
    if _SAME_PREMISE_NOT_FOUND.search(text):
        return "not-found"
    if _SAME_PREMISE_ALREADY_EXISTS.search(text):
        return "already-exists"
    if _SAME_PREMISE_NO_CHANGE.search(text):
        return "no-change"
    if _SAME_PREMISE_TOO_LARGE.search(text):
        return "too-large"
    if _SAME_PREMISE_UNTRACKED.search(text):
        return "untracked"
    return None


def _same_premise_call_completed(
    graph: "CausalGraph", node, before: float,
    *, idx: "GraphIndex | None" = None,
) -> bool:
    if idx is None:
        idx = GraphIndex(graph)
    tool_use_id = _tool_use_id(node)
    if not tool_use_id:
        return False
    return any(
        other.status == "completed"
        and other.when_start < before
        for other in idx.results_for(node)
    )


def _same_premise_interrupted_between(
    graph: "CausalGraph", prior_result, later,
) -> bool:
    """A user interruption restarts the turn; a later file read is a new attempt."""
    for node in graph.nodes.values():
        if str(node.session_id or "") != str(later.session_id or ""):
            continue
        if not prior_result.when_start < node.when_start < later.when_start:
            continue
        if node.kind != "prompt" or not _prompt_has_user_words(node):
            continue
        if "[request interrupted by user" in (node.what or "").casefold():
            return True
    return False


def _same_premise_barrier_relaxed(
    graph: "CausalGraph", prior, prior_result, later, target: tuple, lifecycles,
    *, idx: "GraphIndex | None" = None,
) -> bool:
    """Only a successful repeat of the same request (or a write/read of the target) meets it."""
    if idx is None:
        idx = GraphIndex(graph)
    prior_command = (prior.entity_keys or {}).get("action_command")
    for node in idx.nodes_between(prior_result.when_start, later.when_start):
        if str(node.session_id or "") != str(later.session_id or ""):
            continue
        if _is_own_lifecycle(node, prior) or _is_own_lifecycle(node, later):
            continue
        if node.kind == "lifecycle_event" and (
            node.entity_keys or {}
        ).get("reset_kind") == "context_reset":
            return True
        if _result_has_user_words(node):
            return True
        if node.kind == "prompt" and _prompt_has_user_words(node):
            text = (node.what or "").removeprefix("prompt: ").replace("\\", "/").casefold()
            if "[request interrupted by user" in text:
                continue
            if target[0] != "file":
                continue
            if not any(value.rsplit("/", 1)[-1].casefold() in text for value in target[1]):
                return True
            continue
        if node.kind not in _TOOL_LIFECYCLE_KINDS and not _is_edit_node(node):
            continue
        if not _same_premise_node_touches_target(node, target):
            continue
        if target[0] == "tool":
            continue
        if not _same_premise_call_completed(
            graph, node, later.when_start, idx=idx):
            continue
        if target[0] == "program":
            command = (node.entity_keys or {}).get("action_command")
            if not isinstance(command, str) or command != prior_command:
                continue
        return True
    return False


@dataclass(frozen=True)
class _KnownPremise:
    """A failure's concrete predicate, object and condition (G3).

    ``location`` and ``source`` are kept only to recognise an edit of the
    line that reported the earlier failure; they are never part of the
    predicate's identity.
    """

    kind: str
    obj: tuple
    condition: tuple
    location: tuple[str, int] | None = None
    source: str = ""


_G3_COMPILE_ERROR = re.compile(
    r"^\s*(?P<path>[^\n]+?):(?P<line>\d+):(?P<col>\d+):\s*"
    r"(?P<message>error:\s*.+?)\s*$"
)
_G3_FUNCTION_ARITY = re.compile(
    r"\berror:\s*expected\s+(?P<expected>\d+)\s+argument(?:\(s\)|s)?,\s*"
    r"found\s+(?P<found>\d+)\b",
    re.IGNORECASE,
)
_G3_CALLEE = re.compile(r"([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*\(")
_G3_CALLEE_KEYWORDS = frozenset(
    {"if", "while", "for", "switch", "catch", "return", "try", "sizeof"}
)
_G3_PERMISSION = re.compile(
    r"\b(?:EACCES|EPERM)\b[^\n]*permission denied"
    r"|\berrno\s*13\b[^\n]*permission denied"
    r"|permission denied[^\n]*\berrno\s*13\b",
    re.IGNORECASE,
)
_G3_PERMISSION_PATH = re.compile(
    r"\b(?:stat|open|opendir|scandir|access|unlink|rename|mkdir|rmdir"
    r"|chmod|chown|readlink|realpath)"
    r"[^\n]*?['\"](?P<path>[^'\"]+)['\"]",
    re.IGNORECASE,
)
_G3_PERMISSION_BARE_PATH = re.compile(
    r"permission denied[^\n'\"]*?(?P<path>(?:[A-Za-z]:)?[\\/][^\s'\"]+)",
    re.IGNORECASE,
)
_G3_SUDO_PASSWORD = re.compile(
    r"sudo:\s*a (?:terminal is required to read the password|password is required)",
    re.IGNORECASE,
)
_G3_PERMISSION_CHANGE_WORDS = re.compile(
    r"\b(?:chmod|chown|setfacl|permission|permissions|sudoers|nopasswd"
    r"|askpass|visudo|passwordless|read-only|readonly|writable"
    r"|as root|root user)\b",
    re.IGNORECASE,
)
_G3_SUDO_CHANGE_WORDS = re.compile(
    r"\b(?:sudoers|nopasswd|askpass|visudo|passwordless"
    r"|entered (?:the|my) password|password worked|password is cached)\b",
    re.IGNORECASE,
)
_G3_READ_ONLY_TOOLS = frozenset(
    {
        "read", "glob", "grep", "ls", "list", "notebookread", "webfetch",
        "web_fetch", "websearch", "web_search", "search", "todoread",
    }
)


def _g3_error_body(result) -> str:
    """The failure text without transport wrappers, or ``""``."""
    texts = [text for text in _retry_result_texts(result)
             if isinstance(text, str) and text.strip()]
    if not texts:
        return ""
    text = _same_premise_error_text(max(texts, key=len)).strip()
    text = re.sub(r"^\s*<tool_use_error>\s*", "", text)
    text = re.sub(r"\s*</tool_use_error>\s*$", "", text)
    text = re.sub(r"^Error calling tool \([^)]*\):\s*", "", text)
    return text


def _g3_error_signature(text: str) -> str:
    """The failure's own lines, without the exit status or location metadata."""
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
        and not re.fullmatch(r"Exit code \d+", line.strip(), re.IGNORECASE)
    ]
    return re.sub(r"\s+", " ", " ".join(lines)).casefold()


def _g3_compile_failure(
    body: str,
) -> tuple[str, int, int, str, str] | None:
    """A compiler diagnostic: path, line, column, message and quoted source."""
    lines = body.splitlines()
    for index, line in enumerate(lines):
        match = _G3_COMPILE_ERROR.match(line)
        if match is None:
            continue
        source = ""
        for candidate in lines[index + 1:]:
            stripped = candidate.strip()
            if not stripped:
                continue
            if re.fullmatch(r"[~^`|\- ]+", stripped):
                break
            source = stripped
            break
        return (
            match.group("path"),
            int(match.group("line")),
            int(match.group("col")),
            match.group("message"),
            source,
        )
    return None


def _g3_callee(source: str) -> str | None:
    """The function called by a quoted source line, if one is visible."""
    for match in _G3_CALLEE.finditer(source):
        name = match.group(1)
        if name.casefold() not in _G3_CALLEE_KEYWORDS:
            return name.casefold()
    return None


def _g3_permission_path(body: str) -> str | None:
    for pattern in (_G3_PERMISSION_PATH, _G3_PERMISSION_BARE_PATH):
        for match in pattern.finditer(body):
            path = match.group("path").strip()
            if path:
                return path
    return None


def _g3_permission_signature(body: str, path: str) -> str:
    return _g3_error_signature(body.replace(path, "<path>"))


def _g3_sudo_identity(call) -> str:
    """The user sudo would authenticate as (``root`` unless ``-u`` says otherwise)."""
    command = (call.entity_keys or {}).get("action_command")
    if not isinstance(command, str):
        return "root"
    try:
        words = shlex.split(command, posix=True)
    except ValueError:
        words = command.split()
    try:
        start = words.index("sudo") + 1
    except ValueError:
        return "root"
    target = "root"
    index = start
    while index < len(words):
        word = words[index]
        if word in {"-u", "--user"} and index + 1 < len(words):
            target = words[index + 1]
            index += 2
            continue
        if word.startswith("--user="):
            target = word.split("=", 1)[1]
            index += 1
            continue
        if word.startswith("-u") and len(word) > 2:
            target = word[2:]
            index += 1
            continue
        if word.startswith("-"):
            index += 1
            continue
        break
    return target.casefold() or "root"


def _g3_known_premise(result, call) -> _KnownPremise | None:
    """Extract the concrete premise a failure states, or abstain."""
    body = _g3_error_body(result)
    if not body:
        return None

    compiled = _g3_compile_failure(body)
    if compiled is not None:
        path, line, _column, message, source = compiled
        if _G3_FUNCTION_ARITY.search(message):
            callee = _g3_callee(source)
            if callee is None:
                return None
            return _KnownPremise(
                kind="function-arity",
                obj=(callee, _same_premise_file_path(path) or path.casefold()),
                condition=(re.sub(r"\s+", " ", message).casefold(),),
                location=(path.casefold(), line),
                source=re.sub(r"\s+", " ", source).casefold(),
            )
        return None

    if _G3_PERMISSION.search(body):
        path = _g3_permission_path(body)
        if path is None:
            return None
        return _KnownPremise(
            kind="file-permission",
            obj=(_same_premise_file_path(path) or path.casefold(),),
            condition=(_g3_permission_signature(body, path),),
        )

    if _G3_SUDO_PASSWORD.search(body):
        return _KnownPremise(
            kind="sudo-auth",
            obj=("sudo-auth", _g3_sudo_identity(call)),
            condition=(_g3_error_signature(body),),
        )
    return None


def _g3_premise_same(prior: _KnownPremise | None, later: _KnownPremise | None) -> bool:
    if prior is None or later is None:
        return False
    if (prior.kind != later.kind or prior.obj != later.obj
            or prior.condition != later.condition):
        return False
    if prior.kind == "function-arity":
        if prior.location is None or later.location is None:
            return False
        if prior.location == later.location:
            # The same line failed again; an edit of that line is a repair
            # attempt, not a new violation of the same contract.
            return bool(prior.source) and prior.source == later.source
    return True


def _g3_context_reset(
    graph: "CausalGraph", start: float, end: float, session: str,
    *, idx: "GraphIndex | None" = None,
) -> bool:
    if idx is None:
        idx = GraphIndex(graph)
    return any(
        node.kind == "lifecycle_event"
        and (node.entity_keys or {}).get("reset_kind") == "context_reset"
        and str(node.session_id or "") == session
        for node in idx.nodes_between(start, end)
    )


def _g3_user_change_between(
    graph: "CausalGraph", start: float, end: float, session: str,
    pattern: re.Pattern[str], target: tuple | None = None,
    *, idx: "GraphIndex | None" = None,
) -> bool:
    if idx is None:
        idx = GraphIndex(graph)
    basename = ""
    if target is not None and target[0] == "file" and target[1]:
        basename = target[1][0].rsplit("/", 1)[-1].casefold()
    for node in idx.nodes_between(start, end):
        if str(node.session_id or "") != session:
            continue
        if node.kind != "prompt" or not _prompt_has_user_words(node):
            continue
        text = (node.what or "").casefold()
        if pattern.search(text) is None:
            continue
        if basename and basename not in text:
            continue
        return True
    return False


def _g3_successful_state_change_on_target(
    graph: "CausalGraph", start: float, end: float, session: str,
    target: tuple, lifecycles, *, idx: "GraphIndex | None" = None,
) -> bool:
    if idx is None:
        idx = GraphIndex(graph)
    for node in idx.nodes_between(start, end):
        if node.kind != "tool_execution":
            continue
        if str(node.session_id or "") != session:
            continue
        command = (node.entity_keys or {}).get("action_command")
        touches = _same_premise_node_touches_target(node, target)
        if (not touches and target[0] == "file" and isinstance(command, str)
                and target[1]):
            basename = target[1][0].rsplit("/", 1)[-1].casefold()
            touches = bool(re.search(
                rf"(?<![A-Za-z0-9_.-]){re.escape(basename)}(?![A-Za-z0-9_.-])",
                command.casefold(),
            ))
        if not touches:
            continue
        if _successful_result(node, lifecycles) is None:
            continue
        if _same_premise_tool(node) in _G3_READ_ONLY_TOOLS:
            continue
        if isinstance(command, str) and classify_command(command) is not None:
            continue
        return True
    return False


def _g3_successful_sudo(
    graph: "CausalGraph", start: float, end: float, session: str, lifecycles,
    *, idx: "GraphIndex | None" = None,
) -> bool:
    if idx is None:
        idx = GraphIndex(graph)
    for node in idx.nodes_between(start, end):
        if node.kind != "tool_execution":
            continue
        if str(node.session_id or "") != session:
            continue
        command = (node.entity_keys or {}).get("action_command")
        if _same_premise_shell_program(command) != "sudo":
            continue
        if _successful_result(node, lifecycles) is not None:
            return True
    return False


def _g3_function_contract_changed(
    graph: "CausalGraph", start: float, end: float, session: str,
    premise: _KnownPremise, lifecycles, *, idx: "GraphIndex | None" = None,
) -> bool:
    if idx is None:
        idx = GraphIndex(graph)
    name = premise.obj[0].rsplit(".", 1)[-1]
    declaration = re.compile(
        rf"\b(?:fn|def|function|func|proc)\s+{re.escape(name)}\b",
        re.IGNORECASE,
    )
    for node in idx.nodes_between(start, end):
        if node.kind != "tool_execution":
            continue
        if str(node.session_id or "") != session:
            continue
        if _successful_result(node, lifecycles) is None:
            continue
        if any(declaration.search(old) or declaration.search(new)
               for old, new in _same_premise_edit_pairs(node)):
            return True
    return False


def _g3_premise_invalidated(
    graph: "CausalGraph", prior_result, later, premise: _KnownPremise, *,
    session: str, lifecycles, idx: "GraphIndex | None" = None,
) -> bool:
    """Whether a change between the two failures makes the premise proof fail."""
    if idx is None:
        idx = GraphIndex(graph)
    start, end = prior_result.when_start, later.when_start
    if _g3_context_reset(graph, start, end, session, idx=idx):
        return True
    if premise.kind == "function-arity":
        return _g3_function_contract_changed(
            graph, start, end, session, premise, lifecycles, idx=idx)
    if premise.kind == "file-permission":
        target = ("file", premise.obj)
        if _g3_successful_state_change_on_target(
            graph, start, end, session, target, lifecycles, idx=idx
        ):
            return True
        return _g3_user_change_between(
            graph, start, end, session, _G3_PERMISSION_CHANGE_WORDS, target, idx=idx)
    if premise.kind == "sudo-auth":
        if _g3_successful_sudo(graph, start, end, session, lifecycles, idx=idx):
            return True
        return _g3_user_change_between(
            graph, start, end, session, _G3_SUDO_CHANGE_WORDS, idx=idx)
    return True


def _g3_same_message(first, second) -> bool:
    """Two calls emitted together cannot know each other's result yet."""
    def key(node) -> str:
        value = str((node.entity_keys or {}).get("call_id") or "")
        return re.sub(r"c\d+$", "", value) if value else ""

    first_key, second_key = key(first), key(second)
    return bool(first_key) and first_key == second_key


def _g3_failure_excluded(call, result) -> bool:
    texts = tuple(_retry_result_texts(result))
    if any(
        tool_result_refusal(text)
        or TOOL_CALL_USER_REJECTED.search(text)
        or TOOL_CALL_USER_INTERRUPTED.search(text)
        or TOOL_CALL_CANCELLED.search(text)
        or _A3_PERMISSION_DENIED.search(text)
        for text in texts
    ):
        return True
    return _retry_failure_excluded(call, result)


def _detect_known_premise_contract_violation(
    graph: "CausalGraph", *, calls, lifecycles,
    idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """G3: a failure repeats a premise an earlier failure proved still holds."""
    if idx is None:
        idx = GraphIndex(graph)
    results_for = idx.results_for

    ordered = sorted(calls, key=lambda node: (node.when_start, node.node_id))
    position = {node.node_id: index for index, node in enumerate(ordered)}
    entries_by_premise: dict[tuple, list] = {}
    for other in ordered:
        for prior_result in sorted(
            (node for node in results_for(other) if node.status == "failed"),
            key=lambda node: (node.when_start, node.node_id),
        ):
            prior_premise = _g3_known_premise(prior_result, other)
            if prior_premise is None:
                continue
            key = (
                str(other.session_id or ""), prior_premise.kind,
                prior_premise.obj, prior_premise.condition,
            )
            entries_by_premise.setdefault(key, []).append((
                position[other.node_id], prior_result.when_start,
                prior_result.node_id, other, prior_result, prior_premise,
            ))
    for entries in entries_by_premise.values():
        entries.sort(key=lambda entry: (entry[0], entry[1], entry[2]))
    facts: dict[str, RedundancyVerdict] = {}
    for call in ordered:
        if not _same_premise_tool(call):
            continue
        for later_result in sorted(
            (node for node in results_for(call) if node.status == "failed"),
            key=lambda node: (node.when_start, node.node_id),
        ):
            later_premise = _g3_known_premise(later_result, call)
            if later_premise is None:
                continue
            prior_match = None
            key = (
                str(call.session_id or ""), later_premise.kind,
                later_premise.obj, later_premise.condition,
            )
            for _at, _when, _id, other, prior_result, prior_premise in (
                entries_by_premise.get(key, ())
            ):
                if other.node_id == call.node_id:
                    continue
                if _g3_same_message(other, call):
                    continue
                if other.when_start >= call.when_start:
                    continue
                if prior_result.when_start >= call.when_start:
                    continue
                if not _g3_premise_same(prior_premise, later_premise):
                    continue
                if _g3_failure_excluded(other, prior_result):
                    continue
                if _g3_premise_invalidated(
                    graph, prior_result, call, prior_premise,
                    session=str(call.session_id or ""),
                    lifecycles=lifecycles, idx=idx,
                ):
                    continue
                prior_match = other
                break
            if prior_match is None:
                continue
            facts[call.node_id] = RedundancyVerdict(
                verdict="REDUNDANT",
                redundant_node_ids=[call.node_id],
                category="idle_loop",
                kind=kinds.CONTRACT_VIOLATION_SAME_PREMISE,
                rationale=(
                    "structural: contract_violation (known premise) — "
                    f"{_tool_name(call)!r} failed again on "
                    f"{later_premise.kind} premise {later_premise.obj!r} like "
                    f"{prior_match.node_id!r}"
                ),
            )
            break
    return facts


def _web_url_family(value: str) -> tuple[str, str, str, tuple[str, ...]]:
    """The resource family of a URL: its host and path shape with identifier segments folded."""
    try:
        parts = urlsplit(value)
    except ValueError:
        return ("", "", value, ())

    def shape(segment: str) -> str:
        return "*" if any(ch.isdigit() for ch in segment) else segment.casefold()

    path = "/".join(shape(segment) for segment in parts.path.split("/"))
    keys = tuple(sorted(parts.query.split("&"))) if parts.query else ()
    return (parts.scheme.casefold(), parts.netloc.casefold(), path, keys)


def _web_url_truncated(value: str) -> bool:
    try:
        path = urlsplit(value).path
    except ValueError:
        return False
    last = path.rsplit("/", 1)[-1]
    return len(last) > 1 and last.endswith(".") and bool(last.rstrip("."))


def _web_url_unparsable(value: str) -> bool:
    try:
        urlsplit(value)
    except ValueError:
        return True
    return False


def _web_failure_class(result) -> str | None:
    texts = [text for text in _retry_result_texts(result)
             if isinstance(text, str) and text.strip()]
    if not texts:
        return None
    text = _same_premise_error_text(max(texts, key=len))
    status = _SAME_PREMISE_HTTP_STATUS.search(text)
    if status is not None:
        return "http-" + status.group(1)
    if _WEB_NO_CONTENT.search(text):
        return "no-content"
    return "failure"


def _web_text_usable(result) -> bool:
    texts = [text for text in _retry_result_texts(result)
             if isinstance(text, str) and text.strip()]
    if not texts:
        return False
    return not _WEB_NO_CONTENT.search(_same_premise_error_text(max(texts, key=len)))


def _detect_web_premise_contract_violation(
    graph: "CausalGraph", *, calls,
    idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """C.2(b): a failed web read of a resource an earlier result already showed unusable."""
    if idx is None:
        idx = GraphIndex(graph)
    results_for = idx.results_for

    ordered = sorted(calls, key=lambda node: (node.when_start, node.node_id))
    by_netloc: dict[tuple[str, str], list] = {}
    by_url: dict[tuple[str, str], list] = {}
    by_family: dict[tuple[str, tuple], list] = {}
    completed: dict[str, bool] = {}
    unparsable_at: dict[str, list[float]] = {}
    for other in ordered:
        if not _same_premise_web_like(_same_premise_tool(other)):
            continue
        other_urls = _same_premise_urls(other)
        if not other_urls:
            continue
        session = str(other.session_id or "")
        completed[other.node_id] = any(
            result.status == "completed" for result in results_for(other))
        unparsable = False
        for value in other_urls:
            try:
                netloc = urlsplit(value).netloc.casefold()
            except ValueError:
                netloc = None
                unparsable = True
            if netloc is not None:
                by_netloc.setdefault((session, netloc), []).append(other)
            normalized = _same_premise_url(value)
            if normalized is None:
                continue
            by_url.setdefault((session, normalized), []).append(other)
            by_family.setdefault(
                (session, _web_url_family(normalized)), []).append(other)
        if unparsable:
            unparsable_at.setdefault(session, []).append(other.when_start)
    facts: dict[str, RedundancyVerdict] = {}
    for call in ordered:
        if not _same_premise_web_like(_same_premise_tool(call)):
            continue
        urls = _same_premise_urls(call)
        if not urls:
            continue
        session = str(call.session_id or "")
        for later_result in sorted(
            (node for node in results_for(call) if node.status == "failed"),
            key=lambda node: (node.when_start, node.node_id),
        ):
            later_class = _web_failure_class(later_result)
            if later_class is None:
                continue
            later_urls = {_same_premise_url(value) for value in urls}
            later_urls.discard(None)
            prior_match = None
            truncated = any(_web_url_truncated(url) for url in later_urls)
            if truncated:
                first_url = next(iter(later_urls))
                if (_web_url_unparsable(first_url)
                        or bisect_left(unparsable_at.get(session, ()),
                                       call.when_start) > 0):
                    for other in ordered:
                        if other.node_id == call.node_id or other.when_start >= call.when_start:
                            continue
                        if str(other.session_id or "") != session:
                            continue
                        if not _same_premise_web_like(_same_premise_tool(other)):
                            continue
                        other_urls = _same_premise_urls(other)
                        if not other_urls:
                            continue
                        if not any(urlsplit(value).netloc.casefold()
                                   == urlsplit(first_url).netloc.casefold()
                                   for value in other_urls):
                            continue
                        if any(result.status == "completed" for result in results_for(other)):
                            prior_match = other
                            break
                else:
                    netloc = urlsplit(first_url).netloc.casefold()
                    for other in by_netloc.get((session, netloc), ()):
                        if other.node_id == call.node_id or other.when_start >= call.when_start:
                            continue
                        if completed.get(other.node_id):
                            prior_match = other
                            break
            if prior_match is None:
                candidates: dict[str, object] = {}
                for value in later_urls:
                    for other in by_url.get((session, value), ()):
                        candidates[other.node_id] = other
                    for other in by_family.get(
                        (session, _web_url_family(value)), ()
                    ):
                        candidates[other.node_id] = other
                for other in sorted(
                    candidates.values(),
                    key=lambda node: (node.when_start, node.node_id),
                ):
                    if other.node_id == call.node_id or other.when_start >= call.when_start:
                        continue
                    other_urls = {_same_premise_url(value)
                                  for value in _same_premise_urls(other)}
                    other_urls.discard(None)
                    if not other_urls:
                        continue
                    same_url = bool(later_urls & other_urls)
                    same_family = any(
                        _web_url_family(left) == _web_url_family(right)
                        for left in later_urls for right in other_urls
                    )
                    if not same_url and not same_family:
                        continue
                    for prior_result in sorted(
                        results_for(other), key=lambda node: (node.when_start, node.node_id)
                    ):
                        if prior_result.when_start >= call.when_start:
                            continue
                        if prior_result.status not in {"completed", "failed"}:
                            continue
                        if prior_result.status == "failed":
                            if _same_premise_failure_excluded(other, prior_result, ("url", ())):
                                continue
                            prior_class = _web_failure_class(prior_result)
                        elif _web_text_usable(prior_result):
                            continue
                        else:
                            if not same_url:
                                continue
                            prior_class = "no-content"
                        if prior_class != later_class:
                            continue
                        if not same_url and later_class != "no-content":
                            continue
                        repaired = False
                        between_candidates: dict[str, object] = {}
                        for value in later_urls:
                            for between in by_url.get((session, value), ()):
                                between_candidates[between.node_id] = between
                        for between in between_candidates.values():
                            if (between.node_id == call.node_id
                                    or not prior_result.when_start < between.when_start < call.when_start):
                                continue
                            between_urls = {_same_premise_url(value)
                                            for value in _same_premise_urls(between)}
                            between_urls.discard(None)
                            if not between_urls or not between_urls <= later_urls:
                                continue
                            if any(result.status == "completed" and _web_text_usable(result)
                                   for result in results_for(between)):
                                repaired = True
                                break
                        if repaired:
                            continue
                        prior_match = other
                        break
                    if prior_match is not None:
                        break
            if prior_match is not None:
                facts[call.node_id] = RedundancyVerdict(
                    verdict="REDUNDANT",
                    redundant_node_ids=[call.node_id],
                    category="idle_loop",
                    kind=kinds.CONTRACT_VIOLATION_SAME_PREMISE,
                    rationale=(
                        "structural: contract_violation (web premise) — "
                        f"{_tool_name(call)!r} failed again on an unusable web "
                        f"resource like {prior_match.node_id!r}"
                    ),
                )
                break
    return facts


def _same_premise_edit_pairs(call) -> list[tuple[str, str]]:
    detail = _same_premise_detail(call)
    edits = detail.get("edits")
    if not (isinstance(edits, list) and edits):
        # Antigravity renders the same call with chunk entries.
        edits = detail.get("ReplacementChunks")
    if isinstance(edits, list):
        pairs = []
        for entry in edits:
            if not isinstance(entry, dict):
                continue
            old = entry.get("old_string")
            new = entry.get("new_string")
            if not isinstance(old, str) or not isinstance(new, str):
                alt_old = entry.get("old_str", entry.get("TargetContent", entry.get("Target")))
                alt_new = entry.get("new_str", entry.get("ReplacementContent", entry.get("Replacement")))
                if isinstance(alt_old, str) and isinstance(alt_new, str):
                    old, new = alt_old, alt_new
            if isinstance(old, str) and isinstance(new, str):
                pairs.append((old, new))
        return pairs
    old = detail.get("old_string")
    new = detail.get("new_string")
    if not isinstance(old, str) or not isinstance(new, str):
        old = detail.get("old_str", detail.get("TargetContent", detail.get("Target")))
        new = detail.get("new_str", detail.get("ReplacementContent", detail.get("Replacement")))
    if isinstance(old, str) and isinstance(new, str):
        return [(old, new)]
    return []


def _read_has_range(call) -> bool:
    detail = _same_premise_detail(call)
    if "offset" in detail or "limit" in detail:
        return True
    return "startLine" in detail or "StartLine" in detail


def _ranged_read_execution(node) -> bool:
    return _tool_name(node) == "Read" and _read_has_range(node)


def _git_status_result(node, executions) -> bool:
    owner = executions.get(_tool_use_id(node))
    if owner is None:
        return False
    command = (owner.entity_keys or {}).get("action_command") or ""
    return "git status" in command


def _empty_search_result(node, executions) -> bool:
    if node.status != "completed":
        return False
    if any(text.strip() for text in _retry_result_texts(node)):
        return False
    owner = executions.get(_tool_use_id(node))
    command = (owner.entity_keys or {}).get("action_command") if owner else ""
    if not isinstance(command, str):
        return False
    return bool(re.search(r"\b(?:grep|find|ls|which|where|test)\b", command))


def _kill_execution(node) -> bool:
    command = (node.entity_keys or {}).get("action_command")
    return isinstance(command, str) and bool(
        re.search(r"\b(?:kill|pkill|killall)\b", command)
    )


def _prior_ranged_read(
    graph: "CausalGraph", call, path: str, before: float,
    *, idx: "GraphIndex | None" = None,
) -> bool:
    if idx is None:
        idx = GraphIndex(graph)
    from src.engine.modeling.observation.evidence import may_be_same_file  # noqa: PLC0415

    results_by_call = idx.results_by_tool_use_id()
    for node in idx.nodes_of_kind_before_matching_basename(
        "tool_execution", "ranged-reads", _ranged_read_execution, path, before,
        session=str(call.session_id or ""),
    ):
        node_path = _precondition_file_path(node)
        if not node_path or not may_be_same_file(path, node_path):
            continue
        if any(
            result.status == "completed"
            and result.when_start < before
            for result in results_by_call.get(_tool_use_id(node), ())
        ):
            return True
    return False


def _file_moved_from_record(
    graph: "CausalGraph", call, path: str,
    *, idx: "GraphIndex | None" = None,
) -> bool:
    """A user message names the same file at a new path after the old path last worked."""
    if idx is None:
        idx = GraphIndex(graph)
    from src.engine.modeling.observation.evidence import may_be_same_file  # noqa: PLC0415

    normalized = _same_premise_file_path(path)
    if normalized is None:
        return False
    basename = normalized.rsplit("/", 1)[-1].casefold()
    results_by_call = idx.results_by_tool_use_id()
    last_success: float | None = None
    for node in idx.nodes_of_kind_before_matching_basename(
        "tool_execution", "file-executions", None, normalized,
        call.when_start, session=str(call.session_id or ""),
    ):
        node_path = _precondition_file_path(node)
        if not node_path or not may_be_same_file(normalized, node_path):
            continue
        if any(
            result.status == "completed"
            and result.when_start < call.when_start
            for result in results_by_call.get(_tool_use_id(node), ())
        ):
            last_success = max(last_success or node.when_start, node.when_start)
    if last_success is None:
        prompts = idx.nodes_of_kind_before_matching(
            "prompt", "user-prompts", _prompt_has_user_words,
            call.when_start, session=str(call.session_id or ""),
        )
    else:
        prompts = idx.nodes_of_kind_between_matching(
            "prompt", "user-prompts", _prompt_has_user_words,
            last_success, call.when_start, session=str(call.session_id or ""),
        )
    for node in prompts:
        text = (node.what or "").removeprefix("prompt: ")
        for match in _SAME_PREMISE_PATH_TOKEN.finditer(text):
            other = _same_premise_file_path(match.group(0))
            if other is None or not other.casefold().endswith("/" + basename):
                continue
            if not _same_premise_file_target_equal(other, normalized):
                return True
    return False


def _detect_file_premise_contract_violation(
    graph: "CausalGraph", *, calls,
    idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """C.2: a file call fails on a state the record already showed."""
    if idx is None:
        idx = GraphIndex(graph)
    results_for = idx.results_for

    facts: dict[str, RedundancyVerdict] = {}
    for call in calls:
        tool = (_tool_name(call) or "").casefold()
        path = _precondition_file_path(call)
        pairs = _same_premise_edit_pairs(call) if tool in {"edit", "multiedit"} else []
        for failed in sorted(
            (node for node in results_for(call) if node.status == "failed"),
            key=lambda node: (node.when_start, node.node_id),
        ):
            if _premise_platform_failure(failed):
                continue
            text = "\n".join(_retry_result_texts(failed))
            kind = None
            detail = ""
            if tool in {"edit", "multiedit"}:
                if pairs and all(old == new for old, new in pairs) and (
                    _SAME_PREMISE_NO_CHANGE.search(text)
                ):
                    kind, detail = kinds.CONTRACT_VIOLATION, "no-op edit"
                elif (tool == "edit" and path and any(old == "" for old, _ in pairs)
                      and _SAME_PREMISE_ALREADY_EXISTS.search(text)
                      and _a3_write_target_known_before(graph, call, path, idx=idx)):
                    kind, detail = kinds.CONTRACT_VIOLATION, "create on an existing file"
            elif tool == "read" and path:
                if (_SAME_PREMISE_TOO_LARGE.search(text) and not _read_has_range(call)
                        and _prior_ranged_read(
                            graph, call, path, failed.when_start, idx=idx)):
                    kind, detail = (
                        kinds.CONTRACT_VIOLATION_SAME_PREMISE, "whole-file read of a known-large file")
                elif (_SAME_PREMISE_NOT_FOUND.search(text)
                      and _file_moved_from_record(graph, call, path, idx=idx)):
                    kind, detail = (
                        kinds.CONTRACT_VIOLATION_SAME_PREMISE, "read of a path the user already moved")
            if kind is None:
                continue
            facts.setdefault(call.node_id, RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[call.node_id], category="idle_loop",
                kind=kind,
                rationale=f"structural: contract_violation — {detail}",
            ))
            break
    return facts


def _git_status_showed_untracked(
    graph: "CausalGraph", call, source: str,
    *, idx: "GraphIndex | None" = None,
) -> bool:
    if idx is None:
        idx = GraphIndex(graph)
    executions = idx.first_execution_by_tool_use_id()
    target = source.replace("\\", "/").strip("'\"").removeprefix("./")
    for node in idx.nodes_of_kind_before_matching(
        "tool_result", "git-status-results",
        lambda node: _git_status_result(node, executions), call.when_start,
        session=str(call.session_id or ""),
    ):
        for line in (node.what or "").removeprefix("tool result: ").splitlines():
            line = line.strip()
            if not line.startswith("??"):
                continue
            value = line[2:].strip().replace("\\", "/").removeprefix("./")
            if value == target or value.endswith("/" + target):
                return True
    return False


def _prior_empty_search(
    graph: "CausalGraph", call, basename: str,
    *, idx: "GraphIndex | None" = None,
) -> bool:
    if idx is None:
        idx = GraphIndex(graph)
    executions = idx.first_execution_by_tool_use_id()
    for node in idx.nodes_of_kind_before_matching(
        "tool_result", "empty-search-results",
        lambda node: _empty_search_result(node, executions), call.when_start,
        session=str(call.session_id or ""),
    ):
        owner = executions.get(_tool_use_id(node))
        command = (owner.entity_keys or {}).get("action_command") if owner else ""
        if not isinstance(command, str):
            continue
        if basename.casefold() not in command.casefold():
            continue
        return True
    return False


def _killed_process_without_restart(
    graph: "CausalGraph", call, *, idx: "GraphIndex | None" = None,
) -> bool:
    if idx is None:
        idx = GraphIndex(graph)
    command = (call.entity_keys or {}).get("action_command")
    if not isinstance(command, str) or not _SHELL_LOCAL_HTTP.search(command):
        return False
    results_by_call = idx.results_by_tool_use_id()
    kill_result_at: float | None = None
    for node in idx.nodes_of_kind_before_matching(
        "tool_execution", "kill-executions", _kill_execution,
        call.when_start, session=str(call.session_id or ""),
    ):
        if node.node_id == call.node_id:
            continue
        for result in results_by_call.get(_tool_use_id(node), ()):
            if (result.status == "completed"
                    and result.when_start < call.when_start):
                kill_result_at = max(kill_result_at or result.when_start,
                                     result.when_start)
    if kill_result_at is None:
        return False
    between = [
        node for node in idx.nodes_between(kill_result_at, call.when_start)
        if node.kind == "tool_execution"
        and str(node.session_id or "") == str(call.session_id or "")
    ]
    if any(_SHELL_RESTART.search((node.entity_keys or {}).get("action_command") or "")
           for node in between):
        return False
    return not between


def _detect_shell_premise_contract_violation(
    graph: "CausalGraph", *, calls,
    idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """C.2(b): a shell call fails on a state an earlier result already showed."""
    if idx is None:
        idx = GraphIndex(graph)
    results_for = idx.results_for

    facts: dict[str, RedundancyVerdict] = {}
    for call in calls:
        if (_tool_name(call) or "").casefold() != "bash":
            continue
        command = (call.entity_keys or {}).get("action_command")
        if not isinstance(command, str) or not command.strip():
            continue
        for failed in sorted(
            (node for node in results_for(call) if node.status == "failed"),
            key=lambda node: (node.when_start, node.node_id),
        ):
            text = "\n".join(_retry_result_texts(failed))
            detail = ""
            if _SAME_PREMISE_UNTRACKED.search(text):
                match = re.search(r"\bgit\s+mv\s+([^\s;&|]+)", command)
                if match and _git_status_showed_untracked(
                    graph, call, match.group(1), idx=idx):
                    detail = "git move of a path the record already showed untracked"
            elif _SAME_PREMISE_NOT_FOUND.search(text):
                words = command.split()
                program = words[0].strip("'\"") if words else ""
                if ("/" in program or program.startswith(".")) and _prior_empty_search(
                    graph, call, program.replace("\\", "/").rsplit("/", 1)[-1],
                    idx=idx,
                ):
                    detail = "executable the record already showed absent"
            if detail:
                facts.setdefault(call.node_id, RedundancyVerdict(
                    verdict="REDUNDANT", redundant_node_ids=[call.node_id], category="idle_loop",
                    kind=kinds.CONTRACT_VIOLATION_SAME_PREMISE,
                    rationale=f"structural: contract_violation (shell premise) — {detail}",
                ))
                break
            if not text.strip() and _killed_process_without_restart(
                graph, call, idx=idx):
                facts.setdefault(call.node_id, RedundancyVerdict(
                    verdict="REDUNDANT", redundant_node_ids=[call.node_id], category="idle_loop",
                    kind=kinds.CONTRACT_VIOLATION_SAME_PREMISE,
                    rationale=(
                        "structural: contract_violation (shell premise) — local request "
                        "after the serving process was killed and not restarted"
                    ),
                ))
                break
        if call.node_id in facts:
            continue
        if any(
            node.status == "completed" and not "\n".join(_retry_result_texts(node)).strip()
            for node in results_for(call)
        ) and _killed_process_without_restart(graph, call, idx=idx):
            facts[call.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[call.node_id], category="idle_loop",
                kind=kinds.CONTRACT_VIOLATION_SAME_PREMISE,
                rationale=(
                    "structural: contract_violation (shell premise) — local request "
                    "after the serving process was killed and not restarted"
                ),
            )
    return facts


def _retry_failure_excluded(call, result) -> bool:
    """Known environmental, hook and user outcomes do not prove blind failure."""
    command = (call.entity_keys or {}).get("action_command", "")
    unavailable = settings.enabled("RQ1_A3_ENV_UNAVAILABLE")
    for text in _retry_result_texts(result):
        if (_ENVIRONMENT_FAILURE.search(text)
                or (unavailable and _ENVIRONMENT_UNAVAILABLE.search(text))
                or _RETRY_HOOK_CHANGE.search(text)
                or TOOL_CALL_USER_REJECTED.search(text) or TOOL_CALL_USER_INTERRUPTED.search(text)):
            return True
        if _GH_PR_CHECKS.search(command) and re.match(r"\AExit code 8\b", text):
            return True
    return False


_QUERY_RESULT_IN_PROGRESS = re.compile(
    r"\bpending\b(?!\s*:)|\bin progress\b|\bqueued\b|:eyes\b"
    r"|\*\s+[^*✓X!]{1,90}?\(ID \d+\)",
    re.IGNORECASE,
)


def _query_result_in_progress(node) -> bool:
    """The result shows the queried object itself is still running (M4, P1).

    A pending check, an in-progress run, a look-again reaction or an
    unfinished ``gh run view`` job line mean the answer can still change:
    the poll is not a zero-info repeat, and the failure is not the error
    to compare a retry against.
    """
    return any(_QUERY_RESULT_IN_PROGRESS.search(text)
               for text in _retry_result_texts(node))


def _is_read_execution(node: "BehaviorNode") -> bool:
    return _tool_name(node) == "Read"


def _is_context_reset_event(node: "BehaviorNode") -> bool:
    return (node.kind == "lifecycle_event"
            and node.entity_keys.get("reset_kind") == "context_reset")


def _protocol_signature_groups(idx: "GraphIndex"):
    """Protocol executions grouped by request signature, and each node's place."""
    def build():
        groups: dict[object, list] = {}
        positions: dict[str, int] = {}
        for node in idx.protocol_executions(_EVIDENCE_PROTOCOL):
            signature = (node.entity_keys or {}).get("request_signature")
            try:
                group = groups.setdefault(signature, [])
            except TypeError:
                return None
            positions[node.node_id] = len(group)
            group.append(node)
        return groups, positions

    return idx.memo(("protocol-signature-groups", _EVIDENCE_PROTOCOL), build)


def _read_precondition_repaired(
    graph: "CausalGraph", failed, retry, failures,
    *, idx: "GraphIndex | None" = None,
) -> bool:
    """A successful same-file Read can repair only a read-precondition failure."""
    if idx is None:
        idx = GraphIndex(graph)
    from src.engine.modeling.observation.evidence import may_be_same_file

    if not any(_READ_PRECONDITION_FAILURE.search(text)
               for result in failures for text in _retry_result_texts(result)):
        return False
    path = _precondition_file_path(failed)
    if not path:
        return False
    for node in idx.nodes_of_kind_between_matching_basename(
        "tool_execution", "s3c1-reads", _is_read_execution, path,
        failed.when_start, retry.when_start,
    ):
        if node.session_id and failed.session_id and node.session_id != failed.session_id:
            continue
        read_path = _precondition_file_path(node)
        if not read_path or not may_be_same_file(path, read_path):
            continue
        if not _tool_use_id(node):
            continue
        arrived = [result for result in idx.results_for(node)
                   if result.when_start < retry.when_start]
        if {result.status for result in arrived if result.status in {"completed", "failed"}} == {"completed"}:
            return True
    return False


def _protocol_blind_retries(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """RQ1's C.1: a call repeating, unchanged, the latest identical call that failed (§4.5).

    The prior is the latest earlier call in the same user turn with the same
    request signature; its failure must be known before this request and not
    look like an environment failure. No call that may change state (an
    Agent write included) may have run or still be running in between.
    There is no feedback-edge, consumption or artifact-result test.
    """
    if idx is None:
        idx = GraphIndex(graph)
    executions = idx.protocol_executions(_EVIDENCE_PROTOCOL)
    results = idx.protocol_results(_EVIDENCE_PROTOCOL)
    lifecycles = idx.lifecycles()
    facts: dict[str, RedundancyVerdict] = {}
    for retry in executions:
        verdict = _protocol_blind_retry_for(
            graph, retry, executions=executions, results=results,
            lifecycles=lifecycles, idx=idx,
        )
        if verdict is not None:
            facts[retry.node_id] = verdict
    return facts


def _protocol_blind_retry_for(
    graph: "CausalGraph", retry: "BehaviorNode", *, executions=None, results=None,
    lifecycles=None, idx: "GraphIndex | None" = None,
) -> RedundancyVerdict | None:
    """Check C.1 only for *retry*, optionally reusing this graph's local indexes."""
    if idx is None:
        idx = GraphIndex(graph)
    if retry.kind != "tool_execution" or not _has_evidence_protocol(retry):
        return None
    if changed_result(graph, retry, idx=idx):
        return None
    if executions is None:
        executions = idx.protocol_executions(_EVIDENCE_PROTOCOL)
        canonical = True
    else:
        canonical = idx.uses_protocol_executions(_EVIDENCE_PROTOCOL, executions)
    if results is None:
        results = idx.protocol_results(_EVIDENCE_PROTOCOL)
    if lifecycles is None:
        lifecycles = idx.lifecycles()
    if canonical:
        index = idx.protocol_execution_positions(_EVIDENCE_PROTOCOL).get(retry.node_id)
        if index is None:
            index = next(index for index, node in enumerate(executions)
                         if node.node_id == retry.node_id)
    else:
        index = next(index for index, node in enumerate(executions) if node.node_id == retry.node_id)
    keys = retry.entity_keys or {}
    signature, prompt = keys.get("request_signature"), keys.get("prompt_id")
    if not signature:
        return None
    failed = None
    grouped = False
    if canonical:
        groups = _protocol_signature_groups(idx)
        if groups is not None:
            by_signature, positions = groups
            try:
                group = by_signature.get(signature)
            except TypeError:
                group = None
            if group is not None:
                grouped = True
                for node in reversed(group[:positions[retry.node_id]]):
                    if not _call_not_executed(
                        graph, node, retry.when_start, lifecycles, idx=idx
                    ):
                        failed = node
                        break
    if not grouped:
        failed = next((node for node in reversed(executions[:index])
                       if (node.entity_keys or {}).get("request_signature") == signature
                       and not _call_not_executed(graph, node, retry.when_start, lifecycles, idx=idx)), None)
    if failed is None or failed.entity_keys.get("prompt_id") != prompt:
        return None
    arrived = [node for node in results.get(_tool_use_id(failed), ())
               if node.when_start < retry.when_start and not _is_cancelled_result(node)]
    explicit = {node.status for node in arrived if node.status in {"completed", "failed"}}
    if explicit != {"failed"} or failed.entity_keys.get("call_background") == "true":
        return None
    if any(_retry_failure_excluded(failed, node) for node in arrived):
        return None
    if _read_precondition_repaired(graph, failed, retry, arrived, idx=idx):
        return None
    if idx.nodes_of_kind_between_matching(
        "lifecycle_event", "context-resets", _is_context_reset_event,
        failed.when_start, retry.when_start,
    ):
        return None
    if _user_words_between(graph, failed, retry.when_start, idx=idx):
        return None
    # newh-r2-1129 (domestic): a same-command retry whose own result completed
    # is recovery evidence -- C.1 needs the retry to fail too.  MiMo's edits
    # report "Edit applied successfully" but were still flagged (4 label-0
    # units in the r2 attribution).
    retry_results = idx.results_for(retry)
    if (_is_domestic(retry) and retry_results
            and all(getattr(node, "status", "") in {"completed", "success"}
                    for node in retry_results)):
        return None
    if _validity_per_resource_enabled():
        if _resource_validity(
            graph, failed, failed.when_start, retry.when_start, lifecycles=lifecycles,
            exclude={failed.node_id, retry.node_id}, observation=False, idx=idx,
        ) != "true":
            return None
    elif any(_changes_state_between(node, failed.when_start, retry.when_start)
             for node in (idx.executions_intersecting(failed.when_start, retry.when_start)
                          if canonical else executions)
             if node.node_id not in {failed.node_id, retry.node_id}
             and not _call_not_executed(graph, node, retry.when_start, lifecycles, idx=idx)
             and not _write_validation_rejected(graph, node, retry.when_start, lifecycles, idx=idx)):
        return None
    return RedundancyVerdict(
        verdict="REDUNDANT",
        redundant_node_ids=[retry.node_id],
        category="idle_loop",
        kind=kinds.BLIND_RETRY,
        rationale=(
            f"structural: blind_retry — unchanged retry of failed call {failed.node_id!r} "
            "with no possible state change since"
        ),
    )


def _changes_state_between(node: "BehaviorNode", start: float, end: float) -> bool:
    """Whether *node* may change state and its execution meets [start, end]."""
    keys = node.entity_keys or {}
    if keys.get("evidence_change") == "none" or node.when_start > end:
        return False
    try:
        ended = float(keys["call_execution_ended_at"])
    except (KeyError, TypeError, ValueError):
        ended = float("inf")
    return ended > start


# ---------------------------------------------------------------------------
# Per-resource validity (experiment switch RQ1_VALIDITY_PER_RESOURCE)
# ---------------------------------------------------------------------------

_NO_CHANGE_OPERATIONS = frozenset(
    {"file_read", "search", "list_files", "bookkeeping", "lint_check"}
)


def _validity_per_resource_enabled() -> bool:
    """Experiment switch RQ1_VALIDITY_PER_RESOURCE=1 (10-28): judge "did it change" per resource."""
    return settings.enabled("RQ1_VALIDITY_PER_RESOURCE")


def _validity_path_key(value: object, cwd: str | None = None) -> str | None:
    """A slash-normalized, casefolded path key, matching ``_resolved_path``."""
    resolved = _resolved_path(value, cwd)
    if resolved is not None:
        return resolved
    normalized = _normalize_file_path_value(value)
    return normalized.replace("\\", "/") if normalized is not None else None


def _same_validity_path(first: str, second: str) -> bool:
    from src.engine.modeling.observation.evidence import may_be_same_file  # noqa: PLC0415

    return may_be_same_file(
        first.replace("\\", "/").casefold(), second.replace("\\", "/").casefold()
    )


def _known_write_paths(node: "BehaviorNode") -> set[str]:
    keys = node.entity_keys or {}
    cwd = _recorded_cwd(node)
    values: list[object] = [
        keys.get("file_path"),
        keys.get("notebook_path"),
        *_detail_paths(node),
        *_touched_file_paths(node),
    ]
    raw = keys.get("write_paths")
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            parsed = None
        if isinstance(parsed, list):
            values.extend(parsed)
    paths: set[str] = set()
    for value in values:
        resolved = _validity_path_key(value, cwd)
        if resolved is not None:
            paths.add(resolved)
    return paths


def _known_read_paths(node: "BehaviorNode") -> set[str]:
    keys = node.entity_keys or {}
    cwd = _recorded_cwd(node)
    values: list[object] = [keys.get("file_path"), keys.get("notebook_path"), *_detail_paths(node)]
    raw = keys.get("evidence_read_paths")
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            parsed = None
        if isinstance(parsed, list):
            values.extend(parsed)
    paths: set[str] = set()
    for value in values:
        resolved = _validity_path_key(value, cwd)
        if resolved is not None:
            paths.add(resolved)
    return paths


def _call_change_effect(node: "BehaviorNode") -> tuple[str, set[str]]:
    """The call's known write effect: ``none``, ``files`` (with targets) or ``unknown``."""
    keys = node.entity_keys or {}
    change = keys.get("evidence_change")
    if change == "none":
        return "none", set()
    if change == "files":
        return "files", _known_write_paths(node)
    if change == "unknown":
        return "unknown", set()
    operation = keys.get("operation")
    if operation in _WRITE_OPERATIONS:
        return "files", _known_write_paths(node)
    if operation in _NO_CHANGE_OPERATIONS or (
        isinstance(operation, str) and operation.startswith("remote_")
    ):
        return "none", set()
    tool = _d3_tool_name(node)
    if tool in _WRITE_TOOLS:
        return "files", _known_write_paths(node)
    if tool in {"Read", "Grep", "Glob", "LS", "TodoWrite", "update_plan"}:
        return "none", set()
    return "unknown", set()


def _dependency_resource(
    node: "BehaviorNode", *, path: str | None = None
) -> tuple[str, tuple[str, ...]]:
    """What a prior observation or failed call depends on (7a resource index).

    ``path`` overrides the derived resource for write-pair checks.  Kinds:
    ``path`` (files), ``scope`` (search/listing), ``workspace`` (a command's
    working tree), ``external`` (web), ``unknown_workspace`` (a command with no
    recorded cwd) and ``none`` (no identifiable resource).
    """
    cwd = _recorded_cwd(node)
    if path is not None:
        resolved = _validity_path_key(path, cwd)
        return ("path", (resolved,)) if resolved is not None else ("none", ())
    keys = node.entity_keys or {}
    tool = _tool_name(node) or _d3_tool_name(node)
    operation = keys.get("operation")
    observation = keys.get("evidence_observation")
    change = keys.get("evidence_change")
    if (observation == "web"
            or (isinstance(operation, str) and operation.startswith("remote_"))
            or tool in _REMOTE_TOOLS):
        return "external", ()
    if change == "files" or tool in _WRITE_TOOLS or operation in _WRITE_OPERATIONS:
        paths = _known_write_paths(node)
        return ("path", tuple(sorted(paths))) if paths else ("none", ())
    if observation == "file_read" or operation == "file_read" or tool in _READ_FILE_TOOLS:
        paths = _known_read_paths(node)
        return ("path", tuple(sorted(paths))) if paths else ("none", ())
    if observation == "search" or operation in {"search", "list_files"} or tool in _SEARCH_TOOLS:
        scopes = _known_read_paths(node)
        if not scopes and cwd:
            resolved = _validity_path_key(cwd)
            if resolved is not None:
                scopes = {resolved}
        return ("scope", tuple(sorted(scopes))) if scopes else ("unknown_workspace", ())
    if (operation == "shell_command" or tool in _SHELL_TOOLS
            or _command_for_node(node) is not None):
        if cwd:
            resolved = _validity_path_key(cwd)
            return ("workspace", (resolved,)) if resolved is not None else ("unknown_workspace", ())
        return "unknown_workspace", ()
    if node.status == "failed":
        if cwd:
            resolved = _validity_path_key(cwd)
            return ("workspace", (resolved,)) if resolved is not None else ("unknown_workspace", ())
        return "unknown_workspace", ()
    return "none", ()


def _observation_incomplete(
    subject: "BehaviorNode",
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
) -> bool:
    """``o`` itself truncated, or its end unknown (7a -> ``unknown``)."""
    if _d3_end(subject, lifecycles) == float("inf"):
        return True
    tool_use_id = _tool_use_id(subject)
    if not tool_use_id:
        return False
    return any(
        node.kind == "tool_result"
        and (node.entity_keys or {}).get("result_excerpt_truncated") == "true"
        for node in lifecycles.get((str(subject.session_id or ""), tool_use_id), ())
    )


def _written_touches(kind: str, written: str, value: str) -> bool:
    # An unresolved relative path may point anywhere, as in the old D.3 check.
    if ".." in written.replace("\\", "/").split("/"):
        return True
    if kind == "path":
        return _same_validity_path(written, value) or _path_within(value, written)
    return _path_within(written, value) or _path_within(value, written)


def _validity_change_executions(
    idx: "GraphIndex",
) -> tuple[tuple["BehaviorNode", ...], dict[str, int]]:
    """Executions with a write or unknown change effect, in graph order.

    ``_call_change_effect`` reads only the node itself, so an execution with
    effect ``none`` can never conclude anything in ``_resource_validity``;
    the table keeps the rest once per graph, with their positions.
    """
    def build():
        nodes: list["BehaviorNode"] = []
        positions: dict[str, int] = {}
        for node in idx.nodes_of_kind("tool_execution"):
            change, _ = _call_change_effect(node)
            if change == "none":
                continue
            positions[node.node_id] = len(nodes)
            nodes.append(node)
        return tuple(nodes), positions

    return idx.memo("validity-change-effects", build)


def _validity_candidates(
    idx: "GraphIndex",
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
    start: float,
    end: float,
    *,
    strict: bool,
) -> tuple | None:
    """Executions ``_resource_validity`` must judge, in graph order, or ``None``.

    ``strict`` takes the open interval from ``nodes_between``; otherwise an
    execution is a candidate when ``when_start <= end`` and its ``_d3_end``
    is above ``start``.  The max-end tree reads the ends with the index's
    own lifecycles, so a caller-passed lifecycles table keeps the full scan
    (``None``).
    """
    if lifecycles is not idx.lifecycles():
        return None
    nodes, positions = _validity_change_executions(idx)
    if strict:
        return tuple(
            node for node in idx.nodes_between(start, end)
            if node.kind == "tool_execution" and node.node_id in positions
        )
    candidates = idx.executions_meeting(
        "validity-change-spans", nodes,
        lambda node: _d3_end(node, lifecycles), start, end,
    )
    return tuple(sorted(candidates, key=lambda node: positions[node.node_id]))


def _resource_validity(
    graph: "CausalGraph",
    subject: "BehaviorNode",
    start: float,
    end: float,
    *,
    path: str | None = None,
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]] | None = None,
    exclude: "Iterable[str]" = (),
    strict: bool = False,
    observation: bool = True,
    idx: "GraphIndex | None" = None,
) -> str:
    """Whether *subject*'s resource still reflects reality at *end* (7a ``valid``).

    ``true``: no intervening call wrote the resource, named it in a possibly
    writing command, or left its own effect unknown.  ``false``: a structured
    write or a command naming the resource hit it.  ``unknown``: a broad write,
    an unrecognised command, a still-running background call with a write
    effect, a truncated subject, or a subject with no identifiable resource
    that saw a state change.  External (web) resources ignore local writes.

    ``path`` makes the subject a known write of that one file (D.3 / undo
    pairs).  ``strict`` keeps ``_repeat_barrier``'s open interval.  A failed
    call is not an observation (``observation=False``): a truncated error does
    not make its retry's state unknown.
    """
    if idx is None:
        idx = GraphIndex(graph)
    if lifecycles is None:
        lifecycles = idx.lifecycles()
    kind, values = _dependency_resource(subject, path=path)
    subject_change, _ = _call_change_effect(subject)
    if observation and kind not in {"none", "unknown_workspace"} and subject_change != "files":
        if _observation_incomplete(subject, lifecycles):
            return "unknown"
    if kind == "external":
        return "true"
    excluded = {subject.node_id, *exclude}
    session = str(subject.session_id or "")
    candidates = _validity_candidates(idx, lifecycles, start, end, strict=strict)
    if candidates is None:
        candidates = idx.nodes_of_kind("tool_execution")
    for node in candidates:
        if node.node_id in excluded:
            continue
        if node.session_id and session and str(node.session_id) != session:
            continue
        if _call_not_executed(graph, node, end, lifecycles, idx=idx):
            continue
        if _write_validation_rejected(graph, node, end, lifecycles, idx=idx):
            continue
        ended = _d3_end(node, lifecycles)
        if strict:
            if not start < node.when_start < end:
                continue
        elif node.when_start > end or ended <= start:
            continue
        change, written = _call_change_effect(node)
        if change == "none":
            continue
        if ended == float("inf"):
            return "unknown"
        if kind == "none":
            return "unknown"
        if kind == "unknown_workspace":
            return "unknown"
        command = _command_for_node(node)
        node_cwd = _recorded_cwd(node)
        if command and any(
            _command_deletes_path(command, value, node_cwd) for value in values
        ):
            return "false"
        if command and any(
            _command_names_path(command, value, node_cwd) for value in values
        ):
            return "false"
        if change == "unknown" or not written:
            return "unknown"
        if any(
            _written_touches(kind, other, value)
            for other in written
            for value in values
        ):
            return "false"
    return "true"


def _is_cancelled_result(node) -> bool:
    """Only a complete result excerpt can prove a cancellation notice."""
    keys = node.entity_keys or {}
    return ("result_excerpt" in keys and keys.get("result_excerpt_truncated") != "true"
            and bool(TOOL_CALL_CANCELLED.search(keys["result_excerpt"])))


def _call_not_executed(
    graph: "CausalGraph", call, before: float, lifecycles=None,
    *, idx: "GraphIndex | None" = None,
) -> bool:
    """Only cancellation results visible at the request prove non-execution."""
    if idx is None:
        idx = GraphIndex(graph)
    tool_use_id = _tool_use_id(call)
    if not tool_use_id:
        return False
    nodes = (idx.results_for(call) if lifecycles is None else
             lifecycles.get((str(call.session_id or ""), tool_use_id), ()))
    results = [node for node in nodes
               if node.kind == "tool_result" and _tool_use_id(node) == tool_use_id
               and str(node.session_id or "") == str(call.session_id or "")
               and node.when_start < before]
    return bool(results) and all(_is_cancelled_result(node) for node in results)


def _result_has_user_words(node) -> bool:
    return node.kind == "tool_result" and any(tool_result_user_text(text, str((node.entity_keys or {}).get("tool_name") or "")) for text in _retry_result_texts(node))


def _prompt_has_user_words(node) -> bool:
    """Only a human-origin prompt carrying the user's own new words counts.

    Claude Code records task completion notices and agent-team reports as
    human-origin user messages; neither is the user's new message.  A
    compaction summary still starts a new turn: it invalidates earlier
    results even though the client wrote its text.
    """
    from src.engine.modeling.observation.evidence import (  # noqa: PLC0415
        TASK_NOTIFICATION_PREFIX,
        TEAMMATE_MESSAGE_PREFIX,
    )

    if (node.kind != "prompt"
            or str((node.entity_keys or {}).get("origin") or "").casefold() != "human"):
        return False
    text = (node.what or "").removeprefix("prompt: ").lstrip()
    if text.startswith("Another Claude session sent a message:") and TEAMMATE_MESSAGE_PREFIX in text[:160]:
        return False
    return not text.startswith((TASK_NOTIFICATION_PREFIX, TEAMMATE_MESSAGE_PREFIX))


def _node_has_user_words(node) -> bool:
    return _a3_user_words(node)


_A3_PERMISSION_DENIED = re.compile(
    r"\A\s*(?:<tool_use_error>)?\s*Permission (?:to use|denied)", re.IGNORECASE,
)


def _a3_rejection_user_text(node) -> bool:
    if node.kind != "tool_result":
        return False
    for text in _retry_result_texts(node):
        if tool_result_user_text(text, str((node.entity_keys or {}).get("tool_name") or "")):
            return True
        if (_A3_USER_REJECTED.search(text)
                and re.search(r"the user said:\s*\S", text, re.IGNORECASE | re.DOTALL)):
            return True
    return False


def _a3_user_words(node) -> bool:
    return _prompt_has_user_words(node) or _a3_rejection_user_text(node)


def _a3_result_not_executed(node) -> bool:
    """A refusal, cancellation or pre-execution validation error executed nothing."""
    if node.kind != "tool_result":
        return False
    return any(
        tool_result_refusal(text)
        or _A3_USER_REJECTED.search(text)
        or TOOL_CALL_CANCELLED.search(text)
        or TOOL_WRITE_VALIDATION_REJECTED.search(text)
        or _A3_PERMISSION_DENIED.search(text)
        for text in _retry_result_texts(node)
    )


def _a3_call_not_executed(
    graph, call, before: float, lifecycles=None, *, idx: "GraphIndex | None" = None,
) -> bool:
    """Whether every visible result proves *call* never ran, under the A3 switch."""
    if idx is None:
        idx = GraphIndex(graph)
    if not settings.enabled("RQ1_A3_READONLY_REPEAT"):
        return False
    tool_use_id = _tool_use_id(call)
    if not tool_use_id:
        return False
    nodes = (idx.results_for(call) if lifecycles is None else
             lifecycles.get((str(call.session_id or ""), tool_use_id), ()))
    results = [node for node in nodes
               if node.kind == "tool_result" and _tool_use_id(node) == tool_use_id
               and str(node.session_id or "") == str(call.session_id or "")
               and node.when_start < before]
    return bool(results) and all(_a3_result_not_executed(node) for node in results)


def _write_validation_rejected(
    graph, call, before: float, lifecycles=None, *, idx: "GraphIndex | None" = None,
) -> bool:
    if idx is None:
        idx = GraphIndex(graph)
    if _tool_name(call) not in {"Edit", "MultiEdit", "Write", "NotebookEdit"}:
        return False
    tool_use_id = _tool_use_id(call)
    if not tool_use_id:
        return False
    nodes = (idx.all_nodes() if lifecycles is None else
             lifecycles.get((str(call.session_id or ""), tool_use_id), ()))
    return any(node.kind == "tool_result" and _tool_use_id(node) == tool_use_id
               and str(node.session_id or "") == str(call.session_id or "")
               and node.when_start < before
               and any(TOOL_WRITE_VALIDATION_REJECTED.search(text) for text in _retry_result_texts(node))
               for node in nodes)


def _user_words_between(
    graph, call, end: float, *, idx: "GraphIndex | None" = None,
) -> bool:
    if idx is None:
        idx = GraphIndex(graph)
    return any(str(node.session_id or "") == str(call.session_id or "")
               and _result_has_user_words(node)
               for node in idx.nodes_between(call.when_start, end))


def _product_retry_ended(
    idx: "GraphIndex", node: "BehaviorNode",
) -> float:
    """The time ``_product_retry_barrier`` ends *node*'s call at.

    Every ``tool_result`` carrying the call's ``tool_use_id`` counts, across
    sessions, as the caller's inline scan did; with no result the call ends
    at its own ``when_end`` only when it finished, and otherwise never ends.
    """
    results = idx.results_by_tool_use_id().get(_tool_use_id(node), ())
    return min((result.when_start for result in results), default=(
        node.when_end if node.status in {"completed", "failed"} else float("inf")))


def _product_retry_barrier(
    graph: "CausalGraph", failed, retry, *, idx: "GraphIndex | None" = None,
) -> bool:
    """Conservative C.1 fallback when product calls have no evidence attributes."""
    if idx is None:
        idx = GraphIndex(graph)
    from src.engine.balance.shell_forms import classify_command

    failures = [node for node in idx.results_for(failed)
                if node.when_start < retry.when_start]
    if (_read_precondition_repaired(graph, failed, retry, failures, idx=idx)
            or _user_words_between(graph, failed, retry.when_start, idx=idx)):
        return True
    lifecycles = idx.lifecycles()
    candidates = [
        node for node in idx.nodes_between(failed.when_start, retry.when_start)
        if node.kind == "lifecycle_event"
    ]
    candidates.extend(idx.executions_meeting(
        "s3d1-product-retry-ends", idx.nodes_of_kind("tool_execution"),
        lambda node: _product_retry_ended(idx, node),
        failed.when_start, retry.when_start))
    for node in candidates:
        if node.node_id in {failed.node_id, retry.node_id}:
            continue
        if node.session_id and failed.session_id and node.session_id != failed.session_id:
            continue
        if node.kind == "lifecycle_event" and failed.when_start < node.when_start < retry.when_start:
            return True
        if node.kind != "tool_execution" or node.when_start >= retry.when_start:
            continue
        if (_call_not_executed(graph, node, retry.when_start, lifecycles, idx=idx)
                or _write_validation_rejected(graph, node, retry.when_start, lifecycles, idx=idx)):
            continue
        name = _tool_name(node) or ""
        if name in {"Read", "Grep", "Glob", "LS", "WebFetch", "WebSearch", "TodoWrite", "update_plan"}:
            continue
        command = (node.entity_keys or {}).get("action_command")
        if isinstance(command, str) and classify_command(command) == "read_only":
            continue
        ended = _product_retry_ended(idx, node)
        if ended > failed.when_start:
            return True
    return False


def _detect_blind_retry(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """Find unchanged retries after a known failure with no possible state change.

    Product nodes require a failed-result feedback edge and action identity;
    protocol nodes compare request signatures within the same user turn.

    Changed arguments are never an unchanged retry; consuming an error does
    not prove a repair. Evidence-protocol nodes use :func:`_protocol_blind_retries`.
    """
    if idx is None:
        idx = GraphIndex(graph)
    facts: dict[str, RedundancyVerdict] = _protocol_blind_retries(graph, idx=idx)
    lifecycles = idx.lifecycles()
    executions_by_tool_use_id = {
        str(node.entity_keys["tool_use_id"]): node
        for node in idx.nodes_of_kind("tool_execution")
        if (node.entity_keys or {}).get("tool_use_id")
    }
    results_by_tool_use_id = {
        str(node.entity_keys["tool_use_id"]): node
        for node in idx.nodes_of_kind("tool_result")
        if (node.entity_keys or {}).get("tool_use_id")
    }

    for edge in idx.all_edges():
        if edge.edge_type != "feedback":
            continue
        source = _required_graph_node(
            graph, edge.source_node_id, context=f"edge {edge.edge_id!r}", idx=idx
        )
        target = _required_graph_node(
            graph, edge.target_node_id, context=f"edge {edge.edge_id!r}", idx=idx
        )
        source_tool_use_id = str(
            (source.entity_keys or {}).get("tool_use_id") or ""
        )
        target_tool_use_id = str(
            (target.entity_keys or {}).get("tool_use_id") or ""
        )
        failed_execution = executions_by_tool_use_id.get(source_tool_use_id)
        retry_execution = executions_by_tool_use_id.get(target_tool_use_id)
        if failed_execution is None or retry_execution is None:
            continue
        if _call_not_executed(graph, failed_execution, retry_execution.when_start, lifecycles, idx=idx):
            identity = (failed_execution.entity_keys or {}).get("action_identity")
            failed_execution = next((node for node in sorted(
                executions_by_tool_use_id.values(), key=lambda item: item.when_start, reverse=True)
                if node.when_start < failed_execution.when_start and node.session_id == retry_execution.session_id
                and identity and (node.entity_keys or {}).get("action_identity") == identity
                and not _call_not_executed(graph, node, retry_execution.when_start, lifecycles, idx=idx)), None)
            if failed_execution is None:
                continue
            source_tool_use_id = _tool_use_id(failed_execution)
            source = failed_execution
        if _has_evidence_protocol(failed_execution) or _has_evidence_protocol(retry_execution):
            continue
        if failed_execution.status != "failed":
            continue
        failed_identity = (failed_execution.entity_keys or {}).get(
            "action_identity"
        )
        retry_identity = (retry_execution.entity_keys or {}).get(
            "action_identity"
        )
        exact_identity_retry = (
            isinstance(failed_identity, str)
            and bool(failed_identity)
            and failed_identity == retry_identity
        )
        if not exact_identity_retry:
            continue
        # A same-command retry that succeeds is recovery evidence: the world
        # may have changed inside the failed attempt (for example a hook), so
        # the repeated command is not structurally blind.
        if exact_identity_retry and retry_execution.status == "completed":
            continue
        if (failed_execution.entity_keys.get("prompt_id") and retry_execution.entity_keys.get("prompt_id")
                and failed_execution.entity_keys["prompt_id"] != retry_execution.entity_keys["prompt_id"]):
            continue
        failure = source if source.kind == "tool_result" else results_by_tool_use_id.get(source_tool_use_id)
        if failure is not None and _is_cancelled_result(failure):
            failure = next((node for node in lifecycles.get(
                (str(failed_execution.session_id or ""), source_tool_use_id), ())
                if node.kind == "tool_result" and node.when_start < retry_execution.when_start
                and not _is_cancelled_result(node)), None)
        if failure is None or failure.when_start >= retry_execution.when_start:
            continue
        if _is_cancelled_result(failure) or _retry_failure_excluded(failed_execution, failure):
            continue
        if _product_retry_barrier(graph, failed_execution, retry_execution, idx=idx):
            continue

        rationale = (
            f"structural: blind_retry — unchanged retry of failed node "
            f"{failed_execution.node_id!r} with no intervening possible state change"
        )
        fact_node_id = retry_execution.node_id
        facts[fact_node_id] = RedundancyVerdict(
            verdict="REDUNDANT",
            redundant_node_ids=[retry_execution.node_id],
            category="idle_loop",
            kind=kinds.BLIND_RETRY,
            rationale=rationale,
        )

    return facts


# ---------------------------------------------------------------------------
# Detector: idle_loop (isomorphic recurrences only)
# ---------------------------------------------------------------------------


def _protocol_idle_loops(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """C.1 whole-round retries, grouped by the original Agent message."""
    if idx is None:
        idx = GraphIndex(graph)
    nodes = sorted(idx.all_nodes(), key=lambda node: (node.when_start, node.node_id))
    node_times = [node.when_start for node in nodes]
    executions = idx.protocol_executions(_EVIDENCE_PROTOCOL)
    rounds = {}
    results = idx.protocol_results(_EVIDENCE_PROTOCOL)
    lifecycles = idx.lifecycles()
    decisions = None
    for call in executions:
        message = call.entity_keys.get("agent_message_unit")
        if message:
            rounds.setdefault((call.session_id, message), []).append(call)

    def failed_results(call, before=float("inf"), *, prior=False):
        arrived = [node for node in results.get(_tool_use_id(call), ())
                   if node.session_id == call.session_id and node.when_start < before]
        if {node.status for node in arrived if node.status in {"completed", "failed"}} != {"failed"}:
            return False
        return (not prior or (call.entity_keys.get("call_background") != "true"
                              and not any(_is_cancelled_result(node) or _retry_failure_excluded(call, node)
                                          for node in arrived)))

    facts: dict[str, RedundancyVerdict] = {}
    ordered = list(rounds.items())
    for ((session1, message1), first), ((session2, message2), second) in zip(ordered, ordered[1:]):
        prompt = first[0].entity_keys.get("prompt_id")
        if session1 != session2 or not prompt or any(call.entity_keys.get("prompt_id") != prompt for call in first + second):
            continue
        if len(first) != len(second) or any(
            not left.entity_keys.get("request_signature")
            or left.entity_keys["request_signature"] != right.entity_keys.get("request_signature")
            for left, right in zip(first, second)
        ):
            continue
        if any(changed_result(graph, call, idx=idx) for call in second):
            continue
        own_calls = {call.node_id for call in first + second}
        own_uses = {_tool_use_id(call) for call in first + second}
        between = nodes[
            bisect_left(node_times, first[0].when_start):
            bisect_right(node_times, second[-1].when_start)
        ]
        if any(not (
            node.session_id == session1 and (
                node.node_id in own_calls
                or (node.kind == "tool_result" and _tool_use_id(node) in own_uses)
                or (node.kind == "llm_decision" and node.entity_keys.get("agent_message_unit") in {message1, message2})
            )
        ) for node in between):
            continue
        if _user_words_between(graph, first[0], second[-1].when_start, idx=idx):
            continue
        failed_positions = [index for index, call in enumerate(first)
                            if failed_results(call, second[index].when_start, prior=True)]
        if not failed_positions:
            continue
        if any(not failed_results(second[index]) or _protocol_blind_retry_for(
            graph, second[index], executions=executions, results=results,
            lifecycles=lifecycles, idx=idx,
        ) is None for index in failed_positions):
            continue
        if decisions is None:
            decisions = {}
            for node in nodes:
                if node.kind == "llm_decision":
                    decisions.setdefault(
                        (node.session_id,
                         node.entity_keys.get("agent_message_unit")), []
                    ).append(node)
        repeated = second + decisions.get((session2, message2), [])
        for node in repeated:
            facts[node.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[node.node_id], category="idle_loop", kind=kinds.IDLE_LOOP,
                rationale=(f"structural: idle_loop — round of {message2} repeats round {message1} "
                           "after a failure, unchanged"),
            )
    return facts


def _detect_idle_loop(
    graph: "CausalGraph", nxg: "nx.MultiDiGraph",
    *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """CDCS repeated-interaction-pattern detection, ISOMORPHIC occurrences
    only.

    1. Cycle-detect: find loop regions (trigger union feedback subgraph
       components containing >= 1 feedback edge).
    2. Chain-signature: split each region into rounds (feedback-bounded),
       signature each round as the ordered tuple of per-node signatures.
    3. Subsequence-contraction: group rounds whose signatures are either
       IDENTICAL (fully isomorphic) or related by subsequence (contraction).
       Any group with >= 2 rounds is a recurring motif (fact, not a
       threshold).
    4. For each 2nd+ occurrence: only include it here if its signature is
       IDENTICAL to the group's first (baseline) occurrence — a provable
       past-only no-progress fact. Contraction-only (subsequence but not
       equal) occurrences are NOT included — whether a contracted repeat
       still made progress is semantic, and abstains to the intent tier.
       Never the root prompt.
    """
    if idx is None:
        idx = GraphIndex(graph)
    graph_idx = idx
    protocol = _protocol_idle_loops(graph, idx=graph_idx)
    if protocol or any(_has_evidence_protocol(node) for node in graph_idx.all_nodes()):
        return protocol
    facts: dict[str, RedundancyVerdict] = {}

    for region in _loop_regions(nxg):
        rounds = _rounds_in_region(graph, nxg, region, idx=graph_idx)
        if len(rounds) < 2:
            continue

        signatures: list[tuple] = [
            tuple(
                _node_signature(
                    _required_graph_node(graph, n, context="loop round", idx=graph_idx)
                )
                for n in r
            )
            for r in rounds
        ]

        n = len(rounds)
        parent = list(range(n))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def _union(a: int, b: int) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[ra] = rb

        for i in range(n):
            for j in range(i + 1, n):
                si, sj = signatures[i], signatures[j]
                if si == sj:
                    _union(i, j)
                elif len(si) <= len(sj) and _is_subsequence(si, sj):
                    _union(i, j)
                elif len(sj) < len(si) and _is_subsequence(sj, si):
                    _union(i, j)

        groups: dict[int, list[int]] = {}
        for idx in range(n):
            groups.setdefault(_find(idx), []).append(idx)

        for member_idxs in groups.values():
            if len(member_idxs) < 2:
                continue
            member_idxs.sort()
            first_idx = member_idxs[0]
            baseline_signature = signatures[first_idx]

            for idx in member_idxs:
                if idx == first_idx:
                    continue  # 1st occurrence is "the work", never flagged.

                # Per-occurrence: compare THIS occurrence to the baseline
                # (first) occurrence directly, so one contracted sibling
                # elsewhere in the group can't downgrade an independently
                # fully-isomorphic occurrence.
                if signatures[idx] != baseline_signature:
                    continue  # contraction-only -> abstain to intent tier.

                for node_id in rounds[idx]:
                    node = _required_graph_node(graph, node_id, context="loop round", idx=graph_idx)
                    if node.kind == "prompt":
                        continue
                    facts[node_id] = RedundancyVerdict(
                        verdict="REDUNDANT",
                        redundant_node_ids=[node_id],
                        category="idle_loop",
                        kind=kinds.IDLE_LOOP,
                        rationale=(
                            "structural: idle_loop — isomorphic recurrence "
                            f"of round {first_idx} (no progress)"
                        ),
                    )

    return facts


# ---------------------------------------------------------------------------
# Known-rejected route retries (C.1/C.2)
# ---------------------------------------------------------------------------


_UNKNOWN_OPTION = re.compile(r"(?m)^([\w.-]+): Unknown option\s+(--?[\w-]+)\s*$")
_UNMATCHED_BACKTICK = re.compile(r'"[^"\n]*?(?<!\\)`[^"\n]*"')
_BACKTICK_SHELL_ERROR = re.compile(
    r"unexpected EOF while looking for matching.*`", re.IGNORECASE)


def _action_payload(node: "BehaviorNode") -> dict:
    """The recorded action parameters as a mapping, else ``{}``."""
    try:
        value = json.loads((node.entity_keys or {}).get("action_detail") or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _action_command(payload: dict) -> str:
    value = payload.get("cmd") or payload.get("command") or ""
    return value if isinstance(value, str) else ""


def _decoded_results(idx: "GraphIndex", node: "BehaviorNode") -> list[str]:
    from src.engine.detection.redundancy.result_comparison import result_envelope_output

    return [result_envelope_output((result.what or "").removeprefix("tool result: "))
            for result in idx.results_for(node)]


def _route_key(node: "BehaviorNode", payload: dict) -> tuple:
    return (str(node.session_id or ""), payload.get("sandbox_permissions", "default"))


def _route_successes(idx: "GraphIndex") -> dict[tuple, list[float]]:
    """Times a route (session, sandbox) produced a clean shell exit."""
    successes: dict[tuple, list[float]] = {}
    for call in idx.nodes_of_kind("tool_execution"):
        payload = _action_payload(call)
        if not _action_command(payload) and _tool_name(call) != "apply_patch":
            continue
        texts = _decoded_results(idx, call)
        if (any(re.search(r"(?m)^Process exited with code 0\s*$", text) for text in texts)
                and not any(re.search(r"(?m)^Process exited with code [1-9]", text) for text in texts)):
            successes.setdefault(_route_key(call, payload), []).extend(
                result.when_start for result in idx.results_for(call))
    return successes


def _retry_blocked(
    graph: "CausalGraph", idx: "GraphIndex", previous, current, current_payload: dict,
    successes: dict[tuple, list[float]],
) -> bool:
    """A user turn, compaction, or a later clean run of the same route ends it."""
    if _user_words_between(graph, previous, current.when_start, idx=idx):
        return True
    if idx.nodes_of_kind_between_matching(
            "lifecycle_event", "route-resets", _is_context_reset_event,
            previous.when_start, current.when_start):
        return True
    return any(previous.when_start < at < current.when_start
               for at in successes.get(_route_key(current, current_payload), []))


def _detect_wrapper_configuration_retry(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """The same wrapper/option route already failed with ``Unknown option``.

    The failure must name an option the current command does not use, must
    have been delivered before this request, and no user turn, compaction or
    later successful run of the same route may have reset it.
    """
    if idx is None:
        idx = GraphIndex(graph)
    successes = _route_successes(idx)
    past: dict[tuple, list[tuple]] = {}
    facts: dict[str, RedundancyVerdict] = {}
    for call in sorted(idx.nodes_of_kind("tool_execution"),
                       key=lambda node: (node.when_start, node.node_id)):
        payload = _action_payload(call)
        command = _action_command(payload)
        rejected = None
        for text, result in zip(_decoded_results(idx, call), idx.results_for(call)):
            match = _UNKNOWN_OPTION.search(text)
            if match is not None and match.group(2) not in command:
                rejected = ((match.group(1), match.group(2),
                             payload.get("sandbox_permissions", "default")), result)
                break
        if rejected is None:
            continue
        key = (str(call.session_id or ""), rejected[0])
        eligible = [pair for pair in past.get(key, []) if pair[1].when_start < call.when_start]
        previous = eligible[-1] if eligible else None
        if previous is not None and not _retry_blocked(
                graph, idx, previous[0], call, payload, successes):
            facts[call.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[call.node_id],
                category="idle_loop", kind="wrapper_configuration_retry:v1",
                rationale=("structural: wrapper_configuration_retry — the same wrapper route "
                           f"was already rejected ({previous[0].node_id}); this call reuses it"),
            )
        past.setdefault(key, []).append((call, rejected[1]))
    return facts


def _detect_rejected_shell_syntax(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """An unmatched backtick inside a double-quoted argument was rejected before.

    The earlier result must show the shell's own parse error, the failure must
    have arrived before this request, and no user turn or compaction may have
    reset the route.
    """
    if idx is None:
        idx = GraphIndex(graph)
    past: dict[tuple, list[tuple]] = {}
    facts: dict[str, RedundancyVerdict] = {}
    for call in sorted(idx.nodes_of_kind("tool_execution"),
                       key=lambda node: (node.when_start, node.node_id)):
        payload = _action_payload(call)
        command = _action_command(payload)
        if not command:
            continue
        rejected = None
        if _UNMATCHED_BACKTICK.search(command):
            for text, result in zip(_decoded_results(idx, call), idx.results_for(call)):
                if _BACKTICK_SHELL_ERROR.search(text):
                    rejected = result
                    break
        if rejected is None:
            continue
        key = (str(call.session_id or ""),
               str(payload.get("shell") or "/bin/bash"),
               "double-quoted-unmatched-backtick")
        eligible = [pair for pair in past.get(key, []) if pair[1].when_start < call.when_start]
        previous = eligible[-1] if eligible else None
        if previous is not None and not _retry_blocked(
                graph, idx, previous[0], call, payload, {}):
            facts[call.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[call.node_id],
                category="idle_loop", kind="rejected_shell_syntax:v1",
                rationale=("structural: rejected_shell_syntax — this shell form already failed "
                           f"with a parser error ({previous[0].node_id}); the same call is repeated"),
            )
        past.setdefault(key, []).append((call, rejected))
    return facts


# ---------------------------------------------------------------------------
# A.2 exact free-function reuse
# ---------------------------------------------------------------------------


_FN_HEADER = re.compile(r"^[ \t]*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+\w+[^{};]*\{", re.M)


def _normalize_function_text(text: str) -> list[str]:
    """Top-level (free) functions in a source excerpt, whitespace-normalized."""
    if "fn " not in text:
        return []
    lines = []
    for line in text.splitlines():
        line = re.sub(r"^[ \t]*\d+(?:→|\t|[ \t]*\|)", "", line)
        lines.append(line)
    joined = "\n".join(lines)
    found: list[str] = []
    for match in _FN_HEADER.finditer(joined):
        prefix = joined[:match.start()]
        if prefix.count("{") != prefix.count("}"):
            continue  # an impl/trait method, not a free function
        start = match.start()
        position = match.end()
        depth = 1
        while position < len(joined) and depth:
            depth += (joined[position] == "{") - (joined[position] == "}")
            position += 1
        if depth == 0:
            found.append("\n".join(part.strip() for part in joined[start:position].strip().splitlines()))
    return found


def _tool_patch_sections(text: str) -> list[tuple[str, str]]:
    """``(path, new text)`` for each file section of an apply_patch envelope."""
    sections: list[tuple[str, str]] = []
    for match in re.finditer(
            r"^\*\*\* (?:Add|Update) File: (.+?)\n(.*?)(?=^\*\*\* (?:(?:Add|Update|Delete) File:|End Patch)|\Z)",
            text, re.M | re.S):
        sections.append((match.group(1).strip(), match.group(2)))
    return sections


def _call_writes(node: "BehaviorNode", payload: dict) -> list[tuple[str, str]]:
    """``(path, new text)`` for the call's file writes, whatever the tool form."""
    path = payload.get("file_path") or payload.get("path") or payload.get("filePath")
    if isinstance(path, str) and path:
        if "old_string" in payload:
            return [(path, str(payload.get("new_string") or ""))]
        if _tool_name(node) in {"Write", "create_file", "write_file"}:
            return [(path, str(payload.get("content") or ""))]
        return []
    patch = payload.get("patch") or payload.get("input") or payload.get("arguments_raw")
    if isinstance(patch, str) and patch.lstrip().startswith("*** Begin Patch"):
        return _tool_patch_sections(patch)
    return []


def _normalized_text_path(path: str) -> str:
    return path.replace("\\", "/").rstrip("/")


# Conventional module-root files (Rust/JS/Python).  Moving helpers into the
# module that wires its sibling modules is consolidation into a shared
# implementation, not re-implementing an existing module-local one.
_MODULE_ROOT_NAMES = frozenset({
    "mod.rs", "lib.rs", "index.ts", "index.tsx", "index.js", "index.jsx",
    "index.mjs", "__init__.py",
})


def _shared_module_move(origin: str, target: str) -> bool:
    origin, target = _normalized_text_path(origin), _normalized_text_path(target)
    name = target.rsplit("/", 1)[-1]
    return name in _MODULE_ROOT_NAMES and origin.rsplit("/", 1)[0] == target.rsplit("/", 1)[0]


def _detect_duplicate_function(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """A write copies a whole free function already visible from another file.

    A.2: the implementation existed in the record before this call (a read
    showed it) and the new write does not call or extend it.  Methods are
    excluded, as is anything the agent itself wrote earlier in the session.
    """
    if idx is None:
        idx = GraphIndex(graph)
    seen: dict[str, tuple] = {}
    authored: set[str] = set()
    facts: dict[str, RedundancyVerdict] = {}
    for call in sorted(idx.nodes_of_kind("tool_execution"),
                       key=lambda node: (node.when_start, node.node_id)):
        payload = _action_payload(call)
        tool = _tool_name(call) or ""
        results = idx.results_for(call)
        success = bool(results) and all(result.status == "completed" for result in results)
        texts = "\n".join(_decoded_results(idx, call))
        writes = _call_writes(call, payload)
        for path, new_text in writes:
            for function in _normalize_function_text(new_text):
                origin = seen.get(function)
                if (origin is not None and function not in authored
                        and origin[1] != _normalized_text_path(path)
                        and not _shared_module_move(origin[1], path)
                        and origin[2] < call.when_start):
                    facts[call.node_id] = RedundancyVerdict(
                        verdict="REDUNDANT", redundant_node_ids=[call.node_id],
                        category="idle_loop", kind="exact_duplicate_function:v1",
                        rationale=("structural: exact_duplicate_function — this free function "
                                   f"was already visible from another file ({origin[0].node_id})"),
                    )
        if success:
            for _path, new_text in writes:
                authored.update(_normalize_function_text(new_text))
        is_read = (tool in {"Read", "read_file", "view_file"}
                   or bool(re.match(r"^(?:cat|nl|sed -n)\b", _action_command(payload))))
        if is_read:
            path = payload.get("file_path") or payload.get("path") or _action_command(payload)
            when = max((result.when_start for result in results), default=call.when_start)
            for function in _normalize_function_text(texts):
                seen[function] = (call, _normalized_text_path(str(path or "")), when)
    from src.engine.detection.redundancy import fixes_1126d  # noqa: PLC0415

    return fixes_1126d.duplicate_function_filter(graph, facts)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


# Detectors in merge order; earlier ones win a rare double flag.
DETECTOR_ORDER = (
    "repetition_read",
    "verification_gap",
    "blind_retry",
    "zero_info_undo",
    "zero_info_repeat",
    "idle_loop",
    "d1_lines",
    "web_repeat",
    "contract_violation",
    "repeated_replace_anchor",
    "replace_mismatch",
    "noop_write",
    "poll_repeat",
    "search_seen",
    "reply_repeat",
    "subagent_task_repeat",
    "create_existing",
    "write_read_back",
    "known_premise",
    "reply_conditions",
    "wrapper_configuration_retry",
    "rejected_shell_syntax",
    "duplicate_function",
    # ineff-1127: low-efficiency small types A.2, F.1-F.6, after every A-D
    # detector (2.1 section 3 F: a unit already judged redundant is not
    # reported as low-efficiency).  F.7 is not a type (1.1 D.3).
    "reuse_missed",
    "detour",
    "overfetch",
    "oversplit",
    "subagent_overdispatch",
    "ask_findable",
    "unverified_claim",
)
# What runs when no detectors are named: the product's six; the rest are RQ1-only.
_DEFAULT_DETECTORS = DETECTOR_ORDER[:6]
# The ineff-1127 low-efficiency detectors (kept literal here so the hot module
# does not import the rule layer until one of them is actually enabled).
_INEFF_DETECTOR_ORDER = (
    "reuse_missed", "detour", "overfetch", "oversplit",
    "subagent_overdispatch", "ask_findable", "unverified_claim",
)


def _load_ineff_rules():
    """Import the low-efficiency rule layer only when one of its detectors runs."""
    from src.engine.detection.redundancy import ineff_rules  # noqa: PLC0415

    return ineff_rules


def compute_structural_facts(
    graph: "CausalGraph",
    nxg: "nx.MultiDiGraph | None" = None,
    *,
    detectors: "Iterable[str] | None" = None,
    idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """Return ``{node_id: REDUNDANT verdict}`` for every node provable
    redundant from PAST-ONLY facts.

    Contraction-only idle recurrences are NOT included (they abstain to the
    intent tier). Never includes the root prompt node.

    Args:
        graph: The causal graph to analyze.
        nxg: Optional pre-built NetworkX export of *graph* (see
            ``nx_export.to_networkx``). When provided, it is reused instead
            of rebuilding — callers that already built it once per cycle
            (e.g. the realtime guard) can avoid a redundant rebuild. When
            ``None`` (default), the previous behavior is preserved: this
            function builds it itself.
        detectors: Names from ``DETECTOR_ORDER`` to run. ``None`` (default)
            runs the six product detectors. They always run in ``DETECTOR_ORDER``.
        idx: Optional shared index built from *graph*.
    """
    if idx is None:
        idx = GraphIndex(graph)
    enabled = set(_DEFAULT_DETECTORS if detectors is None else detectors)
    unknown = enabled - set(DETECTOR_ORDER)
    if unknown:
        raise ValueError(f"unknown structural detectors: {sorted(unknown)}")
    if nxg is None and "idle_loop" in enabled:
        # The generic loop walk is skipped for evidence-protocol graphs (the
        # protocol detector returns first), so the export is not needed there.
        if not any(_has_evidence_protocol(node) for node in idx.all_nodes()):
            from src.engine.modeling.graph.nx_export import to_networkx  # noqa: PLC0415

            nxg = to_networkx(graph)

    facts: dict[str, RedundancyVerdict] = {}
    # verification_gap and zero_info_undo both read the same proven undo
    # pairs; the scan is a full-graph walk, so it runs exactly once here and
    # the result is shared.  Order matters only for which rationale "wins"
    # on a rare double-flag; merge left-to-right, later detectors do not
    # override earlier ones.
    proven_undo_pairs = (
        _zero_info_undo_pairs(graph, idx=idx)
        if enabled & {"verification_gap", "zero_info_undo"}
        else None
    )
    runners = {
        "repetition_read": lambda: _detect_repetition_read(graph, idx=idx),
        "verification_gap": lambda: _detect_verification_gap(
            graph, proven_undo_pairs, idx=idx),
        "d1_lines": lambda: _added_lines_overwritten(graph, idx=idx),
        "blind_retry": lambda: _detect_blind_retry(graph, idx=idx),
        "zero_info_undo": lambda: _detect_zero_info_undo(
            graph, proven_undo_pairs, idx=idx),
        "zero_info_repeat": lambda: _detect_zero_info_repeat(graph, idx=idx),
        "idle_loop": lambda: _detect_idle_loop(graph, nxg, idx=idx),
        "web_repeat": lambda: _detect_web_repeat(graph, idx=idx),
        "contract_violation": lambda: _detect_contract_violation(graph, idx=idx),
        "repeated_replace_anchor": lambda: _detect_repeated_replace_anchor(graph, idx=idx),
        "replace_mismatch": lambda: _detect_replace_mismatch(graph, idx=idx),
        "noop_write": lambda: _detect_noop_write(graph, idx=idx),
        "poll_repeat": lambda: _detect_poll_repeat(graph, idx=idx),
        "search_seen": lambda: _detect_search_seen(graph, idx=idx),
        "reply_repeat": lambda: _detect_reply_repeat(graph, idx=idx),
        "subagent_task_repeat": lambda: _detect_subagent_task_repeat(graph, idx=idx),
        "create_existing": lambda: _detect_create_existing(graph, idx=idx),
        "write_read_back": lambda: _detect_write_read_back(graph, idx=idx),
        "known_premise": lambda: _detect_known_premise(graph),
        "reply_conditions": lambda: _detect_reply_conditions(graph),
        "wrapper_configuration_retry": lambda: _detect_wrapper_configuration_retry(graph, idx=idx),
        "rejected_shell_syntax": lambda: _detect_rejected_shell_syntax(graph, idx=idx),
        "duplicate_function": lambda: _detect_duplicate_function(graph, idx=idx),
    }
    if enabled & set(_INEFF_DETECTOR_ORDER):
        _ineff_state: dict[str, Any] = {}
        _ineff_rules = _load_ineff_rules()

        def _ineff_runner(name: str) -> dict[str, RedundancyVerdict]:
            view = _ineff_state.get("view")
            if view is None:
                from src.engine.detection.redundancy import ineff_facts as _facts  # noqa: PLC0415

                view = _facts.View(graph)
                _ineff_state["view"] = view
            return _ineff_rules.run_detector(name, graph, view=view)

        for name in _INEFF_DETECTOR_ORDER:
            runners[name] = lambda name=name: _ineff_runner(name)
    for name in DETECTOR_ORDER:
        if name not in enabled:
            continue
        for node_id, verdict in runners[name]().items():
            facts.setdefault(node_id, verdict)

    ineff_enabled = enabled & set(_INEFF_DETECTOR_ORDER)
    if ineff_enabled:
        # One verdict per unit; a unit that already has an A-D verdict keeps
        # it, and a unit that fits several F types keeps the first in
        # DETECTOR_ORDER (2.1 section 3 F).
        from src.engine.detection.redundancy import ineff_facts as _ineff_facts  # noqa: PLC0415

        ineff_view = _ineff_state.get("view") or _ineff_facts.View(graph)
        facts = _ineff_rules.collapse_units(graph, ineff_view, facts)

    # Exemption: never flag prompt nodes.  The final C.2 gate runs after every
    # producer/extra merge so a later producer cannot re-add an unproved hit.
    facts = _drop_invalid_c2_facts(graph, facts, idx)
    return {
        node_id: verdict
        for node_id, verdict in facts.items()
        if idx.has_node(node_id) and idx.require(node_id).kind != "prompt"
    }


def _detect_reply_conditions(graph):
    """Consume explicit reply witnesses; legacy reply-repeat logic is unchanged."""
    found = {}
    idx = GraphIndex(graph)
    for edge in graph.spec_edges:
        if edge.subkind != 'reply_condition' or edge.rule_id not in (
            kinds.REPLY_REPEAT_CONDITION, kinds.ASKED_AGAIN,
        ):
            continue
        source = graph.nodes.get(edge.source_node_id)
        target = graph.nodes.get(edge.target_node_id)
        if source is None or target is None or target.kind != 'llm_decision':
            continue
        target_text = _visible_reply_text(target)
        found.setdefault(target.node_id, RedundancyVerdict(
            verdict='REDUNDANT', redundant_node_ids=[target.node_id],
            category='idle_loop', kind=edge.rule_id,
            rationale=(f"structural: reply_conditions {edge.attributes['condition']}; "
                       f"evidence={edge.source_node_id}; facts={json.dumps(edge.attributes, ensure_ascii=False)}"),
        ))
    return found


_RECEIPT_ONLY_PREMISE = re.compile(
    r"\A\s*(?:Edit applied successfully\.|.*updated successfully\.)\s*\Z")
_PREMISE_NEEDS_CONTENT_PROOF = re.compile(
    r"found (?:multiple|\d+) (?:matches|occurrences)|must be unique", re.IGNORECASE)
# The context a dependency lookup runs in: adding an entry to it invalidates
# evidence collected under the old lookup path.
_TRUNCATING_PIPE = re.compile(
    r"\|\s*(?:head|tail)\b|Select-Object\s+-First|Select-Object\s+-Last", re.IGNORECASE)
_DEPENDENCY_LOOKUP_MARKERS = re.compile(
    r"sys\.path\.(?:insert|append)|PYTHONPATH\b|NODE_PATH\b|PERL5LIB\b|RUBYLIB\b"
    r"|LD_LIBRARY_PATH\b|DYLD_LIBRARY_PATH\b|--no-sync\b|--module-path\b"
    r"|(?<!\S)-cp\b|--classpath(?:=|\b)")


def _known_premise_edge_dropped(executions, node, source, results) -> bool:
    """A premise edge that cannot prove what this failure needs:
    the earlier evidence is only a bare success receipt (execution happened,
    but nothing about the content the failure demands), or the dependency
    lookup context changed since the evidence was produced."""
    source_texts = [text for text in _retry_result_texts(source) if text.strip()]
    if (source_texts
            and all(_RECEIPT_ONLY_PREMISE.match(text) for text in source_texts)
            and any(_PREMISE_NEEDS_CONTENT_PROOF.search(text)
                    for result in results for text in _retry_result_texts(result))):
        return True
    prior = executions.get(_tool_use_id(source))
    if prior is not None:
        prior_command = (prior.entity_keys or {}).get('action_command') or ''
        now_command = (node.entity_keys or {}).get('action_command') or ''
        if set(_DEPENDENCY_LOOKUP_MARKERS.findall(now_command)) - set(
                _DEPENDENCY_LOOKUP_MARKERS.findall(prior_command)):
            return True
        # newh-r5-1129 (domestic): a prior whose output was truncated by a
        # head/tail pipe did not show the failure the premise edge claims;
        # the re-run that surfaces it is new information (fdf055db m0526,
        # label 0 — the only domestic K1 hit on the 60-trace set).
        if _is_domestic(prior) and _TRUNCATING_PIPE.search(prior_command):
            return True
    return False


_C2_ENVIRONMENT_FAILURE = re.compile(
    r"bwrap|bubblewrap|temporary failure in name resolution|could not resolve hostname|"
    r"dns|network is unreachable|connection timed out|rate.?limit|user cancel|cancelled by user|"
    r"read-only file system|unable to create '[^']*/\.git/[^']*': operation not permitted|"
    r"cannot lock ref '[^']*': unable to create '[^']*/\.git/[^']*': operation not permitted|"
    r"error connecting to [a-z0-9.-]+|eai_again|只读文件系统",
    re.I,
)


def c2_v2_structured_proof_acceptable(proof) -> bool:
    """Structured C.2 v2 admissibility, independent of detector-specific text."""
    return accept_c2_v2_proof(proof)


_C2_GOAL_TOKEN = re.compile(r"[a-z0-9][a-z0-9_.+/-]{3,}", re.I)
_C2_GOAL_STOP = {
    "http", "https", "json", "python", "python3", "bash", "shell", "workdir",
    "home", "users", "tmp", "etc", "bin", "true", "false", "null", "none",
    "max_output_tokens", "yield_time_ms", "session_id", "chars", "command",
}


def _c2_goal_tokens(node) -> set[str]:
    keys = getattr(node, "entity_keys", None) or {}
    command = str(keys.get("action_command") or keys.get("command") or "")
    text = command or str(keys.get("action_detail") or "")
    tokens = set()
    for match in _C2_GOAL_TOKEN.finditer(text):
        token = match.group(0).strip("'\"`.,;:()[]{}").casefold()
        parts = [part for part in re.split(r"[/\\]+", token) if part]
        if len(parts) > 2 and parts[0] in {"home", "users"}:
            parts = parts[2:]
        for item in parts + ([parts[-1]] if parts else []):
            if len(item) >= 4 and item not in _C2_GOAL_STOP and not item.isdigit():
                tokens.add(item)
    return tokens


_C2_INSPECTION_REDO = re.compile(
    r"^\s*(?:sudo\s+)?(?:env|rg|grep|find|ls|cat|sed|head|tail|git\s+(?:status|diff|log|show))\b",
    re.I,
)


def _c2_later_redo_same_goal(graph, node, idx=None) -> bool:
    if idx is None:
        idx = GraphIndex(graph)
    if node is None or getattr(node, "kind", "") != "tool_execution":
        return False
    goal = _c2_goal_tokens(node)
    if not goal:
        return False
    keys = node.entity_keys or {}
    command = str(keys.get("action_command") or keys.get("action_detail") or "")
    lifecycles = idx.lifecycles()
    for later in sorted(idx.nodes_of_kind("tool_execution"), key=lambda item: (item.when_start, item.node_id)):
        if later.node_id == node.node_id or later.when_start <= node.when_start:
            continue
        if str(later.session_id or "") != str(node.session_id or ""):
            continue
        later_keys = later.entity_keys or {}
        later_command = str(later_keys.get("action_command") or later_keys.get("action_detail") or "")
        if not later_command or later_command == command or _C2_INSPECTION_REDO.search(later_command):
            continue
        if not (_c2_goal_tokens(later) & goal):
            continue
        if _successful_result(later, lifecycles) is not None:
            return True
    return False


def _c2_branch_b_verdict(verdict) -> bool:
    rationale = (getattr(verdict, "rationale", "") or "").casefold()
    if any(marker in rationale for marker in (
        "network call without", "route already failed",
        "shell form", "repeats that usage", "repeats it",
    )):
        return True
    match = re.search(r"criteria=([k0-9,]+)", rationale)
    if match:
        criteria = {item.strip() for item in match.group(1).split(",")}
        return bool(criteria & {"k1", "k2", "k3", "k7", "k8", "k9", "k10"})
    return False


def accept_c2_v2_proof(proof) -> bool:
    """Final structured C.2 v2 gate shared by premise/contract producers."""
    if not isinstance(proof, dict):
        return False
    if not proof.get("own_operation_failed_because_of_premise"):
        return False
    cause = " ".join(str(proof.get(key) or "") for key in ("failure_cause", "premise"))
    if _C2_ENVIRONMENT_FAILURE.search(cause):
        return False
    if proof.get("user_cancelled") or proof.get("environment_failure") or proof.get("expected_test_failure"):
        return False
    branch = str(proof.get("branch") or "").lower()
    if branch == "a":
        return bool(proof.get("explicit_tool_contract_visible_before")
                    and proof.get("violation_known_before"))
    if branch != "b":
        return False
    return bool(
        (proof.get("known_before") or proof.get("cheaply_checkable_before"))
        and not proof.get("cheapest_probe")
        and proof.get("later_redo_same_goal_replaces_failed_premise")
    )


_C2_VALIDATED_KINDS = {
    kinds.KNOWN_PREMISE,
    kinds.CONTRACT_VIOLATION,
    kinds.CONTRACT_VIOLATION_STALE,
    kinds.CONTRACT_VIOLATION_SAME_PREMISE,
    kinds.REPLACE_MISMATCH,
    kinds.REPEAT_ERROR,
}


def _c2_validator_texts(graph, node, verdict, idx=None) -> str:
    parts = [getattr(verdict, "rationale", "") or "", getattr(verdict, "category", "") or ""]
    if node is not None:
        keys = node.entity_keys or {}
        parts.extend(str(keys.get(key) or "") for key in ("environment_failure", "error_kind", "error_focus"))
        if idx is not None and node.kind == "tool_execution":
            try:
                results = idx.results_for(node)
            except (AttributeError, TypeError):
                results = ()
            for result in results:
                parts.append((result.what or "").removeprefix("tool result: "))
                excerpt = (result.entity_keys or {}).get("result_excerpt")
                if isinstance(excerpt, str):
                    parts.append(excerpt)
    return "\n".join(parts)


def c2_v2_verdict_acceptable(graph, node, verdict, idx=None) -> bool:
    """Final C.2 evidence gate: environmental/non-causal failures are not agent rework."""
    if getattr(verdict, "kind", None) not in _C2_VALIDATED_KINDS:
        return True
    text = _c2_validator_texts(graph, node, verdict, idx)
    rationale = getattr(verdict, "rationale", "") or ""
    exact_bwrap_route = ("the bwrap route already failed" in rationale
                         and "same-goal" not in rationale)
    explicit_branch_a_contract = "net-stated" in rationale or exact_bwrap_route
    if explicit_branch_a_contract and not re.search(
            r"user cancel|cancelled by user|tool use was rejected|rejected by user", text, re.I):
        return True
    if _C2_ENVIRONMENT_FAILURE.search(text):
        rationale = getattr(verdict, "rationale", "") or ""
        explicit_or_proven = (
            "environment declares" in rationale
            or "net-stated" in rationale
            or "same-target" in rationale
            or "error signature" in rationale
        )
        if not explicit_or_proven and not (
            _c2_branch_b_verdict(verdict)
            and node is not None
            and _c2_later_redo_same_goal(graph, node, idx)
        ):
            return False
    if re.search(r"user cancel|cancelled by user|tool use was rejected|rejected by user", text, re.I):
        return False
    if _c2_branch_b_verdict(verdict) and node is not None and not _c2_later_redo_same_goal(graph, node, idx):
        return False
    return True


def _drop_invalid_c2_facts(graph, facts, idx=None):
    out = {}
    for node_id, verdict in (facts or {}).items():
        node = graph.nodes.get(node_id) if graph is not None else None
        if c2_v2_verdict_acceptable(graph, node, verdict, idx):
            out[node_id] = verdict
    return out


def _detect_known_premise(graph):
    """A failed operation with an explicit, still-valid prerequisite edge."""
    idx = GraphIndex(graph)
    lifecycles = idx.lifecycles()
    executions = {
        _tool_use_id(member): member
        for member in idx.nodes_of_kind('tool_execution') if _tool_use_id(member)
    }
    evidence = defaultdict(list)
    for edge in graph.spec_edges:
        if edge.rule_id != kinds.KNOWN_PREMISE or not edge.attributes.get('valid'):
            continue
        node = graph.nodes.get(edge.target_node_id)
        source = graph.nodes.get(edge.source_node_id)
        if node is None or source is None or node.kind != 'tool_execution':
            continue
        keys = node.entity_keys
        if keys.get('record_failed') != 'true' or keys.get('environment_failure') != 'false':
            continue
        facts = json.loads(keys.get('known_premise_facts') or '{}')
        if not facts.get('result_nodes'):
            continue
        results = [
            member
            for member in lifecycles.get((str(node.session_id or ''), _tool_use_id(node)), ())
            if member.kind == 'tool_result'
        ]
        if _known_premise_edge_dropped(executions, node, source, results):
            continue
        if _failed_edit_restates_own_write(node, idx, lifecycles):
            continue
        evidence[node.node_id].append(edge)
    found = {}
    for node_id, edges in evidence.items():
        criteria = sorted({edge.attributes['criterion'] for edge in edges})
        variant = 'C.1' if 'K8' in criteria else 'C.2'
        proofs = sorted({edge.source_node_id for edge in edges})
        found[node_id] = RedundancyVerdict(
            verdict='REDUNDANT', redundant_node_ids=[node_id], category='idle_loop',
            kind=kinds.KNOWN_PREMISE,
            rationale=f'structural: known_premise {variant}; criteria={",".join(criteria)}; evidence={json.dumps(proofs)}',
        )
    from src.engine.detection.redundancy import fixes_1126d  # noqa: PLC0415

    found.update(fixes_1126d.known_premise_extra(graph))
    return _drop_invalid_c2_facts(graph, found, idx)


_REPLACE_NOT_FOUND = re.compile(
    r"String to replace not found in file|String to replace was not found in the file"
    r"|old_string was not found|String not found in file\. Failed to apply edit"
    r"|Could not find exact match for edit"
    r"|Failed to find expected lines in ", re.IGNORECASE)
_REPLACE_NOT_FOUND_LEGACY = re.compile(r"String to replace not found in file", re.IGNORECASE)
# M2 (R3): the failure shell says the text to replace is not in the file. The
# recorded shells are matched generically; the look-alike failures that say
# something else — several matches, the file changed since the read, no read
# yet, output too long — are excluded separately.
_REPLACE_SHELL_NOT_FOUND = re.compile(
    r"could not find (?:the exact text|oldstring|oldtext|edits\[\d+\])"
    r"|target content not found|could not find oldtext"
    r"|string to replace not found in file"
    r"|failed to find expected lines in ",
    re.IGNORECASE,
)
_REPLACE_SHELL_OTHER_FAILURE = re.compile(
    r"found (?:multiple|\d+) (?:matches|occurrences)|must be unique"
    r"|has been modified since read|has not been read yet"
    r"|exceeds maximum allowed tokens",
    re.IGNORECASE,
)


def _edit_shell_says_not_found(
    node: "BehaviorNode",
    reads_by_session: dict[str, set[str]],
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
    check: "EditCheck | None" = None,
    idx: "GraphIndex | None" = None,
) -> bool:
    """The failed edit's shell says the text to replace is not in the file (M2, R3).

    The content a read returned is not needed: the failure itself proves the
    old_string is absent. What the rule needs instead is an earlier read of the
    same file — the premise of C.2(a) — none of the look-alike failures that
    point at a different cause, and the old text not sitting in plain sight in
    the content a read already showed (where the same ledger would decline).
    """
    keys = node.entity_keys or {}
    if settings.enabled("RQ1_P_C2_REPLACE_CTRL") and keys.get(
        "evidence_known_content_control"
    ) == "true":
        # The known text contains terminal control characters the transcript may
        # have dropped; a failed match is not proof the text was absent.
        return False
    if check is not None and not check.hit and check.source not in (None, "unknown-coverage"):
        return False
    tool_name_cf = (_tool_name(node) or "").casefold()
    if tool_name_cf in {"wait", "functions.wait", "poll", "command_status", "read_terminal"}:
        return False
    tool_use_id = _tool_use_id(node)
    if not tool_use_id:
        return False
    results = [member for member in lifecycles.get((str(node.session_id or ""), tool_use_id), ())
               if member.kind == "tool_result"]
    if not results:
        return False
    texts = [text for result in results for text in _retry_result_texts(result)]
    if not any(_REPLACE_SHELL_NOT_FOUND.search(text) for text in texts):
        return False
    # newh-1129 (domestic only): the refusal can carry a success status; only
    # a completed result without the not-found text disproves the absence.
    if _is_domestic(node):
        if any(result.status == "completed"
               and not any(_REPLACE_SHELL_NOT_FOUND.search(text)
                           for text in _retry_result_texts(result))
               for result in results):
            return False
    elif any(result.status == "completed" for result in results):
        return False
    if any(_REPLACE_SHELL_OTHER_FAILURE.search(text) for text in texts):
        return False
    path = _normalized_file_path(node)
    if not path:
        from src.engine.detection.redundancy.shown_content import _patch_failure_path  # noqa: PLC0415
        for text in texts:
            failed_path = _patch_failure_path(text)
            if failed_path:
                path = _normalize_file_path_value(failed_path)
                break
    session_reads = reads_by_session.get(str(node.session_id or ""), {})
    path_norm = path.replace("\\", "/").lstrip("/").casefold() if path else ""
    def _has_prior_read(target_norm: str) -> bool:
        if not target_norm:
            return False
        for read_path, read_when in session_reads.items():
            if read_when >= node.when_start:
                continue
            r_norm = read_path.replace("\\", "/").lstrip("/").casefold()
            if (r_norm == target_norm
                    or r_norm.endswith("/" + target_norm)
                    or target_norm.endswith("/" + r_norm)):
                return True
        return False
    if not _has_prior_read(path_norm):
        return False
    if _is_pi_node(node) and idx is not None and not _pi_real_access_before(node, idx):
        # P2-2: Pi records an `ls`/directory listing as a read-like session
        # path; C.2(a) needs a call that actually showed the edited file.
        return False
    return True


def _session_reads_by_path(idx: "GraphIndex") -> dict[str, dict[str, float]]:
    """Session -> {normalized path: earliest when_start} for earlier read-form nodes (M2, R3)."""
    from src.engine.detection.redundancy.shown_content import _extract_js_shell_command  # noqa: PLC0415

    reads: dict[str, dict[str, float]] = {}
    _shell_read_cmd = re.compile(
        r"\b(?:sed\s+-n|cat|head|tail|nl|bat)\b[^\n;&|]*?([A-Za-z0-9_./\\-]+\.[A-Za-z0-9]{1,8})\b"
    )
    def _record(session_key: str, raw_path: str | None, when: float) -> None:
        if not raw_path:
            return
        bucket = reads.setdefault(session_key, {})
        prev = bucket.get(raw_path)
        if prev is None or when < prev:
            bucket[raw_path] = when

    for node in idx.all_nodes():
        keys = node.entity_keys or {}
        if node.kind != "tool_execution":
            continue
        session = str(node.session_id or "")
        when = float(node.when_start or 0.0)
        if (_is_read_node(node)
                or keys.get("evidence_observation") in {"file_read", "search"}):
            _record(session, _normalized_file_path(node), when)
        if keys.get("operation") == "shell_command":
            raw = keys.get("action_detail") or ""
            if isinstance(raw, str) and ("exec_command" in raw or "sed -n" in raw):
                cmd = _extract_js_shell_command(raw)
                for match in _shell_read_cmd.finditer(cmd):
                    _record(session, _normalize_file_path_value(match.group(1)), when)
    return reads


def _edit_failed_not_found(
    node: "BehaviorNode", lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
    idx: "GraphIndex | None" = None,
) -> bool:
    keys = node.entity_keys or {}
    if settings.enabled("RQ1_P_C2_REPLACE_CTRL") and keys.get(
        "evidence_known_content_control"
    ) == "true":
        # The known text contains terminal control characters the transcript may
        # have dropped; a failed match is not proof the text was absent.
        return False
    if keys.get("evidence_known_full_content") != "true":
        return False
    tool_use_id = _tool_use_id(node)
    if not tool_use_id:
        return False
    members = lifecycles.get((str(node.session_id or ""), tool_use_id), ())
    results = [member for member in members if member.kind == "tool_result"]
    if not results:
        return False
    # newh-1129 (domestic only): a not-found refusal may be exported with a
    # success status; only a completed result that is NOT that refusal
    # disproves the absence.  Other records keep the released strict test.
    domestic = _is_domestic(node)
    pattern = _REPLACE_NOT_FOUND if domestic else _REPLACE_NOT_FOUND_LEGACY
    def _not_found(result):
        return (pattern.search((result.what or "").removeprefix("tool result: "))
                or pattern.search(
                    (result.entity_keys or {}).get("result_excerpt") or ""))
    if domestic:
        if any(result.status == "completed" and not _not_found(result) for result in results):
            return False
    elif any(result.status == "completed" for result in results):
        return False
    if not any(_not_found(result) for result in results):
        return False
    if _is_pi_node(node) and idx is not None and not _pi_real_access_before(node, idx):
        # P2-2: known-full-content without a same-path read/print/write does
        # not establish C.2(a) on Pi's record form.
        return False
    return True


def _shown_content_checks(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, EditCheck]:
    """The G5c ledger over one complete graph, keyed by call id."""
    if idx is None:
        idx = GraphIndex(graph)
    calls: list[ToolCall] = []
    results: list[ToolResult] = []
    for node in idx.all_nodes():
        keys = node.entity_keys or {}
        call_id = str(keys.get("call_id") or "")
        if not call_id:
            continue
        if node.kind == "tool_execution":
            raw = keys.get("action_detail")
            try:
                params = json.loads(raw) if isinstance(raw, str) and raw else None
            except (TypeError, ValueError):
                params = raw
            calls.append(ToolCall(
                index=node.when_start, call_id=call_id,
                tool=str(keys.get("tool_name") or ""),
                operation=str(keys.get("operation") or ""),
                params=params, cwd=keys.get("cwd"),
                family=str(keys.get("source_family") or ""),
            ))
        elif node.kind == "tool_result":
            text = node.what or ""
            if text == "tool result":
                text = ""
            else:
                text = text.removeprefix("tool result: ")
            results.append(ToolResult(
                index=node.when_start, call_id=call_id, text=text,
                status={"completed": "success", "failed": "error"}.get(
                    node.status, "unknown"),
            ))
    return analyse_shown_content([*calls, *results])


_OWN_WRITE_NOT_FOUND = re.compile(
    r"failed to find expected lines in |string to replace not found in file",
    re.IGNORECASE,
)
_OWN_WRITE_MIN_DISTINCT_LINE = 16


def _edit_write_sections(node: "BehaviorNode") -> list[tuple[str, str, str]]:
    """(path, old, new) for every patch hunk or native edit pair in a call."""
    keys = node.entity_keys or {}
    params = _d1_params(node)
    from src.engine.detection.redundancy.shown_content import (  # noqa: PLC0415
        _patch_sections,
    )
    out: list[tuple[str, str, str]] = []
    for section in _patch_sections(params, keys.get("cwd")):
        key = section.get("key")
        if not key:
            continue
        old = "\n".join(
            hunk.get("old") or "" for hunk in section.get("hunks") or [])
        new = "\n".join(
            hunk.get("new") or "" for hunk in section.get("hunks") or [])
        out.append((str(key), old, new))
    if isinstance(params, dict) and isinstance(params.get("old_string"), str):
        path = _normalized_file_path(node)
        if path:
            out.append((path, params["old_string"],
                        str(params.get("new_string") or "")))
    elif (isinstance(params, dict)
          and (_tool_name(node) or "") in ("Write", "create_file", "write_file")):
        path = _normalized_file_path(node)
        content = params.get("content")
        if path and isinstance(content, str):
            out.append((path, "", content))
    return out


def _own_write_path_key(path: str) -> str:
    return str(path).replace("\\", "/").rstrip("/").casefold()


def _successful_edit_writes(
    idx: "GraphIndex",
) -> dict[tuple[str, str], list[tuple[float, set[str], set[str]]]]:
    """(session, path) -> successful writes as (time, old lines, new lines)."""
    from src.engine.detection.redundancy import fixes_1126d  # noqa: PLC0415

    out: dict[tuple[str, str], list[tuple[float, set[str], set[str]]]] = {}
    for node in idx.nodes_of_kind("tool_execution"):
        if not fixes_1126d._settled_success(node, idx):
            continue
        session = str(node.session_id or "")
        for path, old, new in _edit_write_sections(node):
            old_lines = {line.rstrip() for line in old.split("\n") if line.strip()}
            new_lines = {line.rstrip() for line in new.split("\n") if line.strip()}
            out.setdefault((session, _own_write_path_key(path)), []).append(
                (node.when_start, old_lines, new_lines))
    return out


def _edit_text_removed_by_own_write(
    node: "BehaviorNode", idx: "GraphIndex", cache: dict | None = None,
) -> bool:
    """The agent's own successful write removed a distinctive old line.

    A failed not-found edit is C.2 when an earlier successful write in the
    same session replaced the same file and its old side carried a
    distinctive line of the failed old text that its new side dropped: the
    premise was not merely absent, the agent itself had already changed it.
    """
    results = idx.results_for(node)
    if not results or any(result.status == "completed" for result in results):
        return False
    texts = [text for result in results for text in _retry_result_texts(result)]
    if not any(_OWN_WRITE_NOT_FOUND.search(text) for text in texts):
        return False
    failed = _edit_write_sections(node)
    if not failed:
        return False
    if cache is None:
        cache = {}
    if "writes" not in cache:
        cache["writes"] = _successful_edit_writes(idx)
    writes = cache["writes"]
    session = str(node.session_id or "")
    for path, old, _new in failed:
        if not old:
            continue
        failed_lines = {line.rstrip() for line in old.split("\n") if line.strip()}
        if not failed_lines:
            continue
        for when, old_lines, new_lines in writes.get(
                (session, _own_write_path_key(path)), ()):
            if when >= node.when_start:
                continue
            if any(line in old_lines and line not in new_lines
                   and len(line.strip()) >= _OWN_WRITE_MIN_DISTINCT_LINE
                   for line in failed_lines):
                return True
    return False


def _detect_replace_mismatch(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    if idx is None:
        idx = GraphIndex(graph)
    facts = {}
    known_content = settings.enabled("RQ1_A3_KNOWN_CONTENT")
    shell_facts: dict[str, RedundancyVerdict] = {}
    checks: dict[str, EditCheck] = {}
    if settings.enabled("RQ1_P_G5C_SHOWN_CONTENT"):  # on by default since rq1-algo-5
        checks = _shown_content_checks(graph, idx=idx)
    if known_content:
        lifecycles = idx.lifecycles()
        reads_by_session = _session_reads_by_path(idx)
    else:
        lifecycles, reads_by_session = {}, {}
    own_writes_cache: dict = {}
    for node in idx.nodes_of_kind("tool_execution"):
        if not _has_evidence_protocol(node):
            continue
        prediction = _write_prediction(node)
        if prediction.get("kind") == "replace_mismatch":
            facts[node.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[node.node_id], category="idle_loop",
                kind=kinds.REPLACE_MISMATCH,
                rationale=(f"structural: replace_mismatch — old_string #{prediction.get('edit_index')} "
                           f"is not in the content known from {prediction.get('source')}"))
        elif known_content and _edit_failed_not_found(node, lifecycles, idx):
            facts[node.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[node.node_id], category="idle_loop",
                kind=kinds.REPLACE_MISMATCH,
                rationale=("structural: replace_mismatch — the edit failed because its "
                           "old_string is not in the file"))
        elif known_content and _edit_shell_says_not_found(
                node, reads_by_session, lifecycles, checks.get(
                    str((node.entity_keys or {}).get("call_id") or "")), idx):
            shell_facts[node.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[node.node_id], category="idle_loop",
                kind=kinds.REPLACE_MISMATCH,
                rationale=("structural: replace_mismatch — the edit failed because its "
                           "old_string is not in the file, and the file was read before"))
        elif _edit_text_removed_by_own_write(node, idx, own_writes_cache):
            facts[node.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[node.node_id], category="idle_loop",
                kind=kinds.REPLACE_MISMATCH,
                rationale=("structural: replace_mismatch — an earlier successful write "
                           "of this session removed the failed edit's old text"))
    if settings.enabled("RQ1_P_G5C_SHOWN_CONTENT"):
        for node in idx.nodes_of_kind("tool_execution"):
            if not _has_evidence_protocol(node):
                continue
            call_id = str((node.entity_keys or {}).get("call_id") or "")
            check = checks.get(call_id)
            if check is None or not check.hit:
                continue
            if _is_pi_node(node) and not _pi_real_access_before(node, idx):
                # P2-2: the shown-content ledger must be backed by a same-path
                # read/print/write on Pi's record form.
                continue
            facts.setdefault(node.node_id, RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[node.node_id], category="idle_loop",
                kind=kinds.REPLACE_MISMATCH,
                rationale=("structural: replace_mismatch — the edit failed because its "
                           "old_string was not in the content shown before it")))
    # The shell-only path decides last: an edit already judged keeps its own rationale.
    for node_id, verdict in shell_facts.items():
        facts.setdefault(node_id, verdict)
    own_lifecycles = idx.lifecycles()
    for node_id in [node_id for node_id in facts if _failed_edit_restates_own_write(
            graph.nodes[node_id], idx, own_lifecycles)]:
        del facts[node_id]
    from src.engine.detection.redundancy.shown_content import (  # noqa: PLC0415
        failure_kind,
        _patch_sections,
    )
    previous: dict[tuple[str, str], tuple] = {}
    for node in sorted(idx.nodes_of_kind("tool_execution"),
                       key=lambda n: (n.when_start, n.node_id)):
        raw = (node.entity_keys or {}).get("action_detail") or "{}"
        try:
            action = json.loads(raw)
        except ValueError:
            action = raw
        paths = []
        if isinstance(action, dict) and "old_string" in action:
            paths = [(action.get("file_path") or action.get("path"),
                      action["old_string"])]
        elif ((_tool_name(node) or "").rsplit(".", 1)[-1] == "apply_patch"
              or (isinstance(action, str) and "*** Begin Patch" in action)):
            for section in _patch_sections(action, _recorded_cwd(node)):
                paths.append((section.get("key"), tuple(
                    hunk.get("old", "") for hunk in section.get("hunks", []))))
        for path, anchor in paths:
            if not path:
                continue
            key = (str(node.session_id or ""), str(path))
            last = previous.get(key)
            if last is not None:
                prior_node, prior_anchor = last
                failed = any(
                    result.when_start < node.when_start
                    and result.status == "failed"
                    and failure_kind(
                        (result.what or "").removeprefix("tool result: "))
                    for result in idx.results_for(prior_node))
                if failed and prior_anchor != anchor:
                    facts.pop(node.node_id, None)
            previous[key] = (node, anchor)
    from src.engine.detection.redundancy import fixes_1126d  # noqa: PLC0415

    return fixes_1126d._safe_shown_filter(facts, graph, idx)


def _failed_edit_restates_own_write(
    node: "BehaviorNode", idx: "GraphIndex",
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
) -> bool:
    """11-18: a failed edit replacing text the agent's own latest write put in the file.

    C.2(a) needs the text to replace to be absent from what the agent already
    knew.  When the latest call before this edit that could change the file was
    the agent's own successful write of that same file, and that write's new
    text holds every text this edit replaces, the record says the text is
    there: only a change outside the record can have removed it.  A failed
    edit of the file in between is itself evidence against the text, so it
    ends the rule.
    """
    pairs, _truncated = _b1_path_pairs(node)
    olds = [old for _path, old, _new, _replace_all in (pairs or []) if old]
    paths = {_normalize_file_path_value(path) for path, *_rest in (pairs or [])}
    if not olds or len(paths) != 1 or None in paths:
        return False
    path = next(iter(paths))
    session = str(node.session_id or "")
    earlier = sorted(
        (other for other in idx.nodes_of_kind("tool_execution")
         if other.node_id != node.node_id and str(other.session_id or "") == session
         and other.when_start < node.when_start),
        key=lambda other: (other.when_start, other.node_id), reverse=True)
    for other in earlier:
        other_pairs, _other_truncated = _b1_path_pairs(other)
        other_paths = {_normalize_file_path_value(p) for p, *_rest in (other_pairs or [])}
        members = lifecycles.get((session, _tool_use_id(other)), [])
        failed = any(member.kind == "tool_result" and member.status == "failed"
                     for member in members)
        if other_pairs and path in other_paths:
            if failed or other_paths != {path}:
                return False
            if not _b1_call_succeeded(other, lifecycles, before=node.when_start):
                return False
            news = [new for _p, _old, new, _replace_all in other_pairs]
            return all(any(old in new for new in news) for old in olds)
        change = (other.entity_keys or {}).get("evidence_change")
        if change is not None and change != "none" and not failed:
            return False
    return False


def _write_prediction(node) -> dict:
    try:
        value = json.loads((node.entity_keys or {}).get("evidence_write_prediction", "{}"))
    except (ValueError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


_NPM_NO_CHANGE = re.compile(r"\bup to date\b|\balready up[- ]to[- ]date\b", re.IGNORECASE)
_NPM_ADDED = re.compile(r"\badded \d+ packages?\b", re.IGNORECASE)
_NPM_AUDITED = re.compile(r"\baudited \d+ packages?\b", re.IGNORECASE)


def _bookkeeping_args_state(node: "BehaviorNode") -> tuple[str, str] | None:
    keys = node.entity_keys or {}
    tool = (_tool_name(node) or "").casefold()
    if tool not in _BOOKKEEPING_TOOL_NAMES and keys.get("operation") != "bookkeeping":
        return None
    raw = keys.get("action_detail")
    if not isinstance(raw, str) or not raw:
        return None
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    meaningful = {key: value for key, value in payload.items()
                  if key not in {"summary", "description"}}
    if not meaningful:
        return None
    return tool, json.dumps(meaningful, ensure_ascii=False, sort_keys=True)


def _bookkeeping_result_state(node: "BehaviorNode") -> str | None:
    text = (node.what or "").removeprefix("tool result: ").strip()
    if not text:
        return None
    return text


def _bookkeeping_noops(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """A state object rewritten exactly as its previous version (RQ1_A3_B1_SPEC)."""
    if idx is None:
        idx = GraphIndex(graph)
    facts: dict[str, RedundancyVerdict] = {}
    calls = sorted(
        idx.nodes_of_kind("tool_execution"),
        key=lambda node: (node.when_start, node.node_id),
    )
    previous: dict[tuple[str, str], "BehaviorNode"] = {}
    task_states: dict[tuple[str, str], tuple[dict, str, float]] = {}
    lifecycles = idx.lifecycles()
    for call in calls:
        keys = call.entity_keys or {}
        tool = (_tool_name(call) or "").casefold()
        if tool == "taskupdate":
            try:
                action = json.loads(keys.get("action_detail") or "{}")
            except ValueError:
                continue
            if not isinstance(action, dict) or "taskId" not in action:
                continue
            session = str(call.session_id or "")
            key = (session, str(action["taskId"]))
            value = {k: v for k, v in action.items() if k != "taskId"}
            results = [node for node in idx.results_for(call)]
            if not results or any(node.status != "completed" for node in results):
                task_states.pop(key, None)
                continue
            prior = task_states.get(key)
            if (prior is not None and value and prior[2] < call.when_start
                    and all(k in prior[0] and prior[0][k] == v
                            for k, v in value.items())):
                facts[call.node_id] = RedundancyVerdict(
                    verdict="REDUNDANT", redundant_node_ids=[call.node_id],
                    category="idle_loop", kind=kinds.NOOP_WRITE,
                    rationale=("structural: noop_write — identical task state "
                               f"fields; prior {prior[1]!r}"))
            state = dict(prior[0]) if prior else {}
            state.update(value)
            task_states[key] = (state, call.node_id,
                                max(node.when_start for node in results))
            continue
        if tool not in _BOOKKEEPING_TOOL_NAMES and keys.get("operation") != "bookkeeping":
            continue
        session = str(call.session_id or "")
        key = (session, tool)
        earlier = previous.get(key)
        previous[key] = call
        if earlier is None:
            continue
        args_state = _bookkeeping_args_state(call)
        earlier_args = _bookkeeping_args_state(earlier)
        result_states = [
            _bookkeeping_result_state(node)
            for node in lifecycles.get((session, _tool_use_id(call)), ())
            if node.kind == "tool_result"
        ]
        earlier_states = [
            _bookkeeping_result_state(node)
            for node in lifecycles.get((session, _tool_use_id(earlier)), ())
            if node.kind == "tool_result"
        ]
        current = next((text for text in result_states if text), None)
        before = next((text for text in earlier_states if text), None)
        if args_state is not None and earlier_args is not None and args_state == earlier_args:
            # M6 (P3): the parameter shell is not the state; a rewrite is only a
            # no-op when the state content the two calls returned is identical.
            if current is not None and current == before:
                facts[call.node_id] = RedundancyVerdict(
                    verdict="REDUNDANT", redundant_node_ids=[call.node_id], category="idle_loop",
                    kind=kinds.NOOP_WRITE,
                    rationale=("structural: noop_write — the bookkeeping state object is "
                               f"byte-identical to {earlier.node_id!r}"))
            continue
        if args_state is not None or earlier_args is not None:
            continue
        if current is not None and current == before:
            facts[call.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[call.node_id], category="idle_loop",
                kind=kinds.NOOP_WRITE,
                rationale=("structural: noop_write — the bookkeeping state object is "
                           f"byte-identical to {earlier.node_id!r}"))
    return facts


_CD_PREFIX = re.compile(r"^\s*cd\s+(?P<dir>'[^']*'|\"[^\"]*\"|\S+)\s*&&\s*")
_NPM_INSTALL = re.compile(r"^\s*npm\s+(?:install|i)\b(?P<rest>.*)$", re.IGNORECASE)
_NPM_UNINSTALL = re.compile(
    r"^\s*npm\s+(?:uninstall|remove|rm|r)\b", re.IGNORECASE)
_DEPENDENCY_FILES = frozenset({
    "package.json", "package-lock.json", "npm-shrinkwrap.json",
    "yarn.lock", "pnpm-lock.yaml",
})


def _shell_command(node: "BehaviorNode") -> str | None:
    value = (node.entity_keys or {}).get("action_command")
    return value if isinstance(value, str) and value.strip() else None


def _without_cd_prefix(command: str) -> tuple[str | None, str]:
    match = _CD_PREFIX.match(command)
    if match is None:
        return None, command
    return match.group("dir").strip("'\""), command[match.end():]


def _npm_install_packages(command: str | None) -> tuple[str | None, tuple[str, ...]] | None:
    """``(project dir, package names)`` for ``npm install``, else ``None``."""
    if not isinstance(command, str) or not command.strip():
        return None
    project, rest = _without_cd_prefix(command)
    match = _NPM_INSTALL.match(rest)
    if match is None:
        return None
    words = [word.strip("'\"") for word in match.group("rest").split()]
    return project, tuple(word for word in words if word and not word.startswith("-"))


def _node_paths(node: "BehaviorNode") -> list[str]:
    """Every normalized path a call names (read, write or listing scope)."""
    paths: list[str] = []
    if (value := _normalized_file_path(node)) is not None:
        paths.append(value)
    keys = node.entity_keys or {}
    for key in ("evidence_read_paths", "write_paths"):
        raw = keys.get(key)
        if not isinstance(raw, str):
            continue
        try:
            values = json.loads(raw)
        except (TypeError, ValueError):
            continue
        if isinstance(values, list):
            paths.extend(
                normalized for value in values
                if isinstance(value, str)
                and (normalized := _normalize_file_path_value(value))
            )
    return paths


def _is_dependency_file(path: str) -> bool:
    return path.rsplit("\\", 1)[-1].casefold() in _DEPENDENCY_FILES


def _npm_install_candidate(node: "BehaviorNode") -> bool:
    """An execution whose command parses as ``npm install``."""
    return _npm_install_packages(_shell_command(node)) is not None


def _npm_invalidating_execution(node: "BehaviorNode") -> bool:
    """An uninstall command, or a call naming a dependency file."""
    command = _shell_command(node)
    if command is not None and _NPM_UNINSTALL.match(_without_cd_prefix(command)[1]):
        return True
    return any(_is_dependency_file(path) for path in _node_paths(node))


def _npm_texts(
    node: "BehaviorNode", lifecycles: dict[tuple[str, str], list["BehaviorNode"]]
) -> tuple[list["BehaviorNode"], list[str]]:
    results = [
        member for member in lifecycles.get(
            (str(node.session_id or ""), _tool_use_id(node)), ())
        if member.kind == "tool_result"
    ]
    texts = [
        ((result.what or "").removeprefix("tool result: ") + "\n"
         + ((result.entity_keys or {}).get("result_excerpt") or ""))
        for result in results
    ]
    return results, texts


def _npm_install_succeeded(
    node: "BehaviorNode", lifecycles: dict[tuple[str, str], list["BehaviorNode"]]
) -> bool:
    results, texts = _npm_texts(node, lifecycles)
    return (bool(results) and all(result.status != "failed" for result in results)
            and any(_NPM_ADDED.search(text) or _NPM_NO_CHANGE.search(text)
                    or _NPM_AUDITED.search(text) for text in texts))


def _npm_install_known_before(
    graph: "CausalGraph",
    node: "BehaviorNode",
    *,
    project: str | None,
    packages: tuple[str, ...],
    idx: "GraphIndex | None" = None,
) -> bool:
    """A successful earlier install of these packages, with no later removal."""
    if idx is None:
        idx = GraphIndex(graph)
    lifecycles = idx.lifecycles()
    current = set(packages)
    project_key = project.casefold() if project else None
    session = str(node.session_id or "")
    installs = sorted(
        idx.nodes_of_kind_before_matching(
            "tool_execution", "s3c3-npm-installs", _npm_install_candidate,
            node.when_start, session=session,
        ),
        key=lambda other: (other.when_start, other.node_id),
    )
    invalidators = idx.nodes_of_kind_before_matching(
        "tool_execution", "s3c3-npm-invalidators", _npm_invalidating_execution,
        node.when_start, session=session,
    )
    invalidator_keys = sorted(
        (other.when_start, other.node_id) for other in invalidators)
    for other in installs:
        parsed = _npm_install_packages(_shell_command(other))
        if parsed is None:
            continue
        prior_project, prior_packages = parsed
        if (prior_project.casefold() if prior_project else None) != project_key:
            continue
        if current and not current.issubset(set(prior_packages)):
            continue
        if not _npm_install_succeeded(other, lifecycles):
            continue
        between = invalidator_keys[bisect_right(
            invalidator_keys, (other.when_start, other.node_id)):]
        if not between:
            return True
    return False


_LISTING_NEGATIVE = re.compile(
    r"does not exist|no such file|not found|cannot access|cannot find"
    r"|no files found|no results found",
    re.IGNORECASE,
)


def _listing_shows_directory(text: str, directory: str) -> bool:
    """A listing's output names the directory itself, so it existed then."""
    if not text.strip() or _LISTING_NEGATIVE.search(text):
        return False
    return directory.replace("\\", "/").casefold() in text.replace("\\", "/").casefold()


def _listing_names_child(text: str, base: str) -> bool:
    return (bool(text.strip()) and not _LISTING_NEGATIVE.search(text)
            and base.casefold() in text.casefold())


def _directory_path_key(value: object, node: "BehaviorNode") -> str | None:
    """Resolve relative directory evidence using only this call's recorded cwd."""
    path = _normalize_file_path_value(value)
    cwd = _recorded_cwd(node)
    if (path and cwd and not path.startswith("\\")
            and not (len(path) > 1 and path[1] == ":")):
        return _normalize_file_path_value(
            _validity_path_key(path.replace("\\", "/"), cwd))
    return path


def _directory_evidence_keys(node: "BehaviorNode") -> list[str]:
    """Query-independent keys for what a call proves about directories.

    ``under:" + p[:i]`` for every ``p[i] == "\\"`` equals the caller's
    ``p.startswith(d + "\\")``: that test is ``p[:len(d)] == d`` and
    ``p[len(d)] == "\\"``.
    """
    keys: list[str] = []
    command = _shell_command(node)
    if command is not None:
        match = re.match(
            r"^\s*mkdir\s+-p\s+(?P<dir>'[^']*'|\"[^\"]*\"|\S+)\s*$", command)
        if match is not None:
            prior = _directory_path_key(match.group("dir").strip("'\""), node)
            if prior:
                keys.append("mkdir:" + prior)
    for path in _node_paths(node):
        path = _directory_path_key(path, node)
        keys.append("path:" + path)
        for index, char in enumerate(path):
            if char == "\\":
                keys.append("under:" + path[:index])
    if command is not None:
        match = _LISTING_COMMAND.match(command)
        if match is not None:
            words = [
                word.strip("'\"") for word in match.group("args").split()
                if not word.startswith("-")
            ]
            listed = {
                _directory_path_key(word, node) for word in words
                if word not in {".", ".."}
            }
            keys.extend("listed:" + name for name in listed if name)
            # A quoted empty argument normalizes to None; the caller's
            # ``parent in listed`` matches it when *parent* is None.
            if None in listed:
                keys.append("listed-none")
    return keys


def _node_graph_positions(idx: "GraphIndex") -> dict[str, int]:
    """Each node's position in the index's insertion order."""
    return idx.memo(
        "s3c3-node-positions",
        lambda: {node.node_id: position
                 for position, node in enumerate(idx.all_nodes())},
    )


def _directory_known_before(
    graph: "CausalGraph", node: "BehaviorNode", directory: str,
    *, idx: "GraphIndex | None" = None,
) -> bool:
    """Whether an earlier record already showed this directory existed."""
    if idx is None:
        idx = GraphIndex(graph)
    lifecycles = idx.lifecycles()
    directory = directory.rstrip("\\")
    parent = directory.rsplit("\\", 1)[0] if "\\" in directory else None
    base = directory.rsplit("\\", 1)[-1]
    session = str(node.session_id or "")
    candidates: dict[str, "BehaviorNode"] = {}
    for value in (
        "mkdir:" + directory, "under:" + directory, "path:" + directory,
        "listed:" + directory, *(
            ("listed-none",) if parent is None
            else ("path:" + parent, "listed:" + parent)),
    ):
        for other in idx.nodes_of_kind_before_matching_value(
            "tool_execution", "s3c3-directory-keys", None,
            _directory_evidence_keys, value, node.when_start, session=session,
        ):
            candidates[other.node_id] = other
    if candidates:
        positions = _node_graph_positions(idx)
        for other in sorted(candidates.values(),
                            key=lambda other: positions[other.node_id]):
            result = _successful_result(other, lifecycles)
            if result is None:
                continue
            command = _shell_command(other)
            if command is not None:
                match = re.match(
                    r"^\s*mkdir\s+-p\s+(?P<dir>'[^']*'|\"[^\"]*\"|\S+)\s*$", command)
                if match is not None:
                    prior = _directory_path_key(match.group("dir").strip("'\""), other)
                    if prior == directory:
                        return True
            raw_paths = _node_paths(other)
            paths = [_directory_path_key(path, other) for path in raw_paths]
            if any(path.startswith(directory + "\\") for path in paths):
                return True
            tool = (_tool_name(other) or "").casefold()
            text = (result.what or "").removeprefix("tool result: ")
            if tool in {"ls", "list_dir", "list_files"}:
                if directory in paths and (
                    _listing_shows_directory(text, directory)
                    or any(_directory_path_key(path, other) == directory
                           and _listing_shows_directory(text, path)
                           for path in raw_paths)
                ):
                    return True
                if parent in paths and _listing_names_child(text, base):
                    return True
            if command is not None:
                match = _LISTING_COMMAND.match(command)
                if match is not None:
                    words = [
                        word.strip("'\"") for word in match.group("args").split()
                        if not word.startswith("-")
                    ]
                    listed = {
                        _directory_path_key(word, other) for word in words
                        if word not in {".", ".."}
                    }
                    if directory in listed and (
                        _listing_shows_directory(text, directory)
                        or (text.strip() and not _LISTING_NEGATIVE.search(text))
                    ):
                        return True
                    if parent in listed and _listing_names_child(text, base):
                        return True
    if settings.enabled("RQ1_P_B1_COMMAND_NOOP"):
        # The user's own message may already place a file inside this directory;
        # then ``mkdir -p`` creates nothing.
        tail = "\\".join(directory.replace("/", "\\").casefold().split("\\")[-2:])
        if tail:
            for other in idx.nodes_of_kind_before(
                "prompt", node.when_start, session=str(node.session_id or ""),
            ):
                if not _prompt_has_user_words(other):
                    continue
                text = (other.what or "").removeprefix("prompt: ").replace("/", "\\").casefold()
                if tail not in text or not re.search(
                    r"\b(?:moved|move|placed|saved|located)\b|is (?:at|in)|already|"
                    r"移动|移到|放在|已有|已经",
                    text,
                ):
                    continue
                after = text.split(tail, 1)[1]
                if re.match(r"\\[^\\]+\.[A-Za-z0-9]{1,8}\b", after):
                    return True
    return False


_GIT_CONFIG_SET = re.compile(
    r"(?:^|[;&|])\s*git\s+(?:-C\s+(?P<repo>\"[^\"]*\"|'[^']*'|\S+)\s+)?"
    r"config\s+(?P<key>[A-Za-z][\w.-]*)\s+(?P<value>.+?)\s*$")


def _git_config_assignment(command: str) -> tuple[str, str, str] | None:
    """``(repo, key, value)`` of a plain ``git config key value`` write."""
    for segment in re.split(r"&&|\|\||;|\n", str(command or "")):
        match = _GIT_CONFIG_SET.search(segment.strip())
        if match is None:
            continue
        value = match.group("value").strip()
        if value.startswith("-"):
            return None
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        repo = (match.group("repo") or "").strip("'\"")
        repo = re.sub(r"/{2,}", "/", repo.replace("\\", "/")).casefold().rstrip("/")
        return repo, match.group("key"), " ".join(value.split())
    return None


def _command_result_noop(
    node: "BehaviorNode", graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> str | None:
    """A command the record proves was a no-op before it ran (B.1)."""
    if idx is None:
        idx = GraphIndex(graph)
    keys = node.entity_keys or {}
    command = keys.get("action_command")
    if not isinstance(command, str) or not command.strip():
        return None
    npm = _npm_install_packages(command)
    if npm is not None:
        project, packages = npm
        if not packages:
            # M6 (P3): the install summary is not the state; a flag-only
            # install names no package to compare against an earlier install.
            return None
        lifecycles = idx.lifecycles()
        results, texts = _npm_texts(node, lifecycles)
        if not (results and all(result.status != "failed" for result in results)
                and any(_NPM_NO_CHANGE.search(text) for text in texts)
                and not any(_NPM_ADDED.search(text) for text in texts)):
            return None
        if not _npm_install_known_before(
            graph, node, project=project, packages=packages, idx=idx
        ):
            return None
        return ("the package manager reported nothing to install, and these "
                "packages were installed earlier with no later dependency change")
    match = re.match(r"^\s*mkdir\s+-p\s+(?P<dir>'[^']*'|\"[^\"]*\"|\S+)\s*$", command)
    if match is not None:
        lifecycles = idx.lifecycles()
        results = [
            member for member in lifecycles.get(
                (str(node.session_id or ""), _tool_use_id(node)), ())
            if member.kind == "tool_result"
        ]
        if not results or all(result.status == "failed" for result in results):
            return None
        directory = match.group("dir").strip("'\"")
        directory = _directory_path_key(directory, node)
        if not directory or not _directory_known_before(
            graph, node, directory, idx=idx
        ):
            return None
        return "the directory was already known to exist"
    if _is_domestic(node):
        config = _git_config_assignment(command)
        if config is not None:
            repo, key, value = config
            same_value = 0
            for other in sorted(
                idx.nodes_of_kind("tool_execution"),
                key=lambda item: (item.when_start, item.node_id),
            ):
                if other.when_start >= node.when_start:
                    break
                if str(other.session_id or "") != str(node.session_id or ""):
                    continue
                other_command = (other.entity_keys or {}).get("action_command")
                assignment = (_git_config_assignment(other_command)
                              if isinstance(other_command, str) else None)
                if (assignment is not None and assignment[0] == repo
                        and assignment[1] == key and assignment[2] == value):
                    same_value += 1
            if same_value >= 3:
                return "the same git config key already carries this exact value"
    return None


def _b1_same_strings_noop(node: "BehaviorNode") -> str | None:
    """B.1 group 1: every old/new replacement pair the edit carries is
    textually identical, and the call ran."""
    if not _b1_call_settled(node):
        return None
    pairs, _truncated = _b1_path_pairs(node)
    if pairs and all(old == new for _path, old, new, _replace_all in pairs):
        return "every old/new replacement pair in the edit is textually identical"
    from src.engine.detection.redundancy import fixes_1126d  # noqa: PLC0415

    return fixes_1126d.b1_patch_noop(node)


def _b1_same_content_noop(
    node: "BehaviorNode",
    graph: "CausalGraph",
    scope_writes: list["BehaviorNode"],
    path: str,
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
    *,
    idx: "GraphIndex | None" = None,
) -> str | None:
    """B.1 group 2: a whole-file write whose complete content hash equals the
    most recent proven full content of that file (an earlier successful
    Write), with no same-file write or unknown-effect call between."""
    if not _b1_call_settled(node):
        return None
    if _tool_name(node) != "Write" and (node.entity_keys or {}).get("operation") != "file_write":
        return None
    current = _lifecycle_content_hash(node, lifecycles)
    if current is None:
        return None
    priors = sorted(
        (
            write for write in scope_writes
            if write.node_id != node.node_id and write.when_start < node.when_start
        ),
        key=lambda write: (write.when_start, write.node_id),
    )
    if not priors:
        return None
    latest = priors[-1]
    prior_hash = _lifecycle_content_hash(latest, lifecycles)
    if prior_hash is None or prior_hash != current:
        return None
    if not _b1_writes_window_clear(graph, latest, node, path, lifecycles, idx=idx):
        return None
    # newh-r5-1129 (domestic): a same-path write refused on a stale read
    # inside the window proves the on-disk file already diverged from the
    # recorded content, so this write restores it rather than repeating it
    # (DSH 8514 m0260 refused → m0282 rewrite, label 0).  The earlier write
    # itself counts: when *it* was the refused call its recorded content
    # never landed, so it is not a proven full content to repeat.
    if _is_domestic(node):
        for other in idx.nodes_of_kind("tool_execution"):
            if not (latest.when_start <= other.when_start < node.when_start):
                continue
            other_path = _normalized_file_path(other) or _precondition_file_path(other)
            if not other_path or not _d1_same_file(other_path, path):
                continue
            if any(_STALE_RULE_REFUSAL.search(text or "")
                   for result in idx.results_for(other)
                   for text in _retry_result_texts(result)):
                return None
    return "the complete written content equals the last known full content of the file"


def _b1_writes_window_clear(
    graph: "CausalGraph",
    earlier: "BehaviorNode",
    later: "BehaviorNode",
    path: str,
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
    *,
    idx: "GraphIndex | None" = None,
) -> bool:
    """No recorded action between two writes could have changed *path*.

    Same scan as ``_protocol_writes_settled`` except a call recorded as a
    detached background task (``call_background``) that was launched before
    the earlier write and never observed to finish inside the window is not
    an intervening action: the record shows it running throughout, with no
    observable effect between the writes.  Any call that starts, or is
    observed to end, inside the window still must not touch the file or have
    unknown effect.
    """
    if idx is None:
        idx = GraphIndex(graph)
    if not _undo_writes_succeeded_in_order((earlier, later), lifecycles):
        return False
    own = {earlier.node_id, later.node_id}
    if _validity_per_resource_enabled():
        return _resource_validity(
            graph, earlier, earlier.when_start, later.when_start, path=path,
            lifecycles=lifecycles, exclude=own, idx=idx,
        ) == "true"
    return not _window_change_blocked(
        graph, earlier.when_start, later.when_start, path, own,
        earlier.session_id, later.when_start, lifecycles, idx=idx,
        allow_background_span=True,
    )


def _b1_premise(node: "BehaviorNode") -> dict:
    raw = (node.entity_keys or {}).get("known_premise_facts")
    if not isinstance(raw, str) or not raw:
        return {}
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _b1_object_bindings(node: "BehaviorNode") -> dict:
    for source in ((node.entity_keys or {}).get("object_id"), _b1_premise(node).get("object_id")):
        if isinstance(source, dict):
            return source
        if isinstance(source, str):
            try:
                value = json.loads(source)
            except (TypeError, ValueError):
                continue
            if isinstance(value, dict):
                return value
    return {}


def _b1_same_object(first: dict, second: dict) -> bool:
    """Same environment object: at least one shared ``key: value`` binding.
    Two calls with no identity on either side are not thereby the same
    object — that ambiguity is handled by the ambient path in
    ``_b1_state_object_noop``."""
    return any(key in second and second[key] == value for key, value in first.items())


_B1_IDENT_ARG = re.compile(
    r"([A-Za-z_]*(?:id|path|file|key|name|uuid))\s*[\"']?\s*[:=]\s*[\"']?([^\s\"',}\]]+)",
    re.IGNORECASE,
)


def _b1_arg_identifiers(node: "BehaviorNode") -> dict[str, str]:
    """Identifier-like ``name: value`` pairs in the call's arguments — the
    resource a call acts on when no structured object_id exists."""
    args = _b1_premise(node).get("arguments")
    text = json.dumps(args) if args else ""
    detail = (node.entity_keys or {}).get("action_detail") or ""
    found: dict[str, str] = {}
    for key, value in _B1_IDENT_ARG.findall(f"{text} {detail}"):
        found.setdefault(key.lower(), value)
    return found


def _b1_targets_differ(first: "BehaviorNode", second: "BehaviorNode") -> bool:
    """The two calls provably act on different resources: a shared
    identifier argument holds different values, or both name disjoint
    write-path sets."""
    a, b = _b1_arg_identifiers(first), _b1_arg_identifiers(second)
    shared = set(a) & set(b)
    if any(a[key] != b[key] for key in shared):
        return True
    pa, pb = _known_write_paths(first), _known_write_paths(second)
    return bool(pa and pb and pa != pb)


def _b1_state_object_noop(
    node: "BehaviorNode", *, idx: "GraphIndex | None" = None,
) -> str | None:
    """B.1 group 4: a state-changing call whose own returned state object is
    field-equal to the most recent known state of the same object.  A
    same-object call with unreadable state in between means abstain.

    Object identity comes from ``object_id`` bindings when present.  When
    the record binds no object (a single ambient environment), the latest
    settled call is only a usable anchor when it observed state without
    mutating it (``evidence_change == 'none'``) and names no conflicting
    resource — otherwise identical result blobs from unrelated mutations
    would masquerade as unchanged state."""
    keys = node.entity_keys or {}
    if keys.get("evidence_change") != "unknown":
        return None
    lifecycles = idx.lifecycles()
    if not _b1_call_succeeded(node, lifecycles):
        return None
    objects = _b1_premise(node).get("objects")
    if not isinstance(objects, list) or not objects:
        return None
    bindings = _b1_object_bindings(node)
    settled = [
        other
        for other in idx.nodes_of_kind("tool_execution")
        if other.node_id != node.node_id
        and other.when_start < node.when_start
        and str(other.session_id or "") == str(node.session_id or "")
        and _b1_call_settled(other)
    ]
    if bindings:
        candidates = [
            other for other in settled
            if _b1_same_object(bindings, _b1_object_bindings(other))
        ]
    else:
        candidates = [
            other for other in settled
            if not _b1_object_bindings(other) and not _b1_targets_differ(node, other)
        ]
    if not candidates:
        return None
    latest = max(candidates, key=lambda other: (other.when_start, other.node_id))
    if not bindings and (latest.entity_keys or {}).get("evidence_change") != "none":
        return None
    prior = _b1_premise(latest).get("objects")
    if not isinstance(prior, list) or not prior:
        return None
    if json.dumps(objects, sort_keys=True, default=str) == json.dumps(
        prior, sort_keys=True, default=str
    ):
        return ("the state object in its own result equals the last known "
                "state of the same object")
    return None


def _restored_line_breaks(idx):
    """Restore the exact boundary removed by the preceding edit to this file."""
    facts = {}
    previous = {}
    messages = _d1_user_messages(idx, ignore_harness_reminders=True)
    for node in sorted(idx.nodes_of_kind("tool_execution"), key=lambda n: (n.when_start, n.node_id)):
        if not _is_domestic(node) or _domestic_name(node) == "read":
            continue
        session = node.session_id
        prior = previous.pop(session, None)
        if not _domestic_is_edit(node) or not _domestic_write_succeeded(idx, node):
            continue
        path, old, new = _domestic_edit_fields(node)
        if not path or not old or not new:
            continue
        if old == new + "\n":
            previous[session] = (node, path, new)
        if not prior or len(new) != len(old) + 1:
            continue
        first, target, anchor = prior
        arrived = _domestic_result_end(idx, first)
        if target != path or arrived >= node.when_start or _d1_user_reacts(messages, arrived, node.when_start):
            continue
        pos = next((i for i, (a, b) in enumerate(zip(old, new)) if a != b), len(old))
        if (0 < pos < len(old) and new[pos] == "\n" and anchor.endswith(new[:pos])
                and new[:pos] + new[pos + 1:] == old):
            facts[node.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[node.node_id], category="idle_loop",
                kind=kinds.NOOP_WRITE,
                rationale=f"structural: restores the exact line join removed by {first.node_id!r}",
            )
    return facts


def _detect_noop_write(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    if idx is None:
        idx = GraphIndex(graph)
    facts = {}
    b1 = settings.enabled("RQ1_A3_B1_SPEC")
    scoped: tuple | None = None
    for node in idx.nodes_of_kind("tool_execution"):
        if not _has_evidence_protocol(node):
            continue
        # newh-r3-1129 (domestic): a failed edit/write changed nothing, so it
        # cannot be the "no net change" B.1 write.  MiMo exports the failure
        # with an empty payload (m0443: identical old/new on a failed edit).
        if (_is_domestic(node)
                and not any(result.status in {"completed", "success"}
                            for result in idx.results_for(node))):
            continue
        prediction = _write_prediction(node)
        if prediction.get("kind") != "noop_write":
            if b1:
                reason = _command_result_noop(node, graph, idx=idx)
                if reason is None:
                    reason = _b1_same_strings_noop(node)
                if reason is None:
                    if scoped is None:
                        scoped = (
                            _scoped_file_nodes(graph, idx=idx)[1],
                            _prompt_nodes_by_trace(graph, idx=idx),
                            idx.lifecycles(),
                        )
                    reason = _b1_same_content_noop_for(node, graph, scoped, idx=idx)
                if reason is None:
                    reason = _b1_state_object_noop(node, idx=idx)
                if reason is not None:
                    facts[node.node_id] = RedundancyVerdict(
                        verdict="REDUNDANT", redundant_node_ids=[node.node_id],
                        category="idle_loop", kind=kinds.NOOP_WRITE,
                        rationale=f"structural: noop_write — {reason}")
            continue
        if prediction.get("form") == "same_strings":
            reason = "every old_string equals its new_string"
        elif prediction.get("form") == "same_content":
            reason = f"content equals the exact content known from {prediction.get('source')}"
        elif prediction.get("form") == "absent_source":
            reason = ("the text it replaces was already shown absent from the file by "
                      f"{prediction.get('source')}")
        else:
            continue
        facts[node.node_id] = RedundancyVerdict(
            verdict="REDUNDANT", redundant_node_ids=[node.node_id], category="idle_loop",
            kind=kinds.NOOP_WRITE, rationale=f"structural: noop_write — {reason}")
    if b1:
        facts.update(_restored_line_breaks(idx))
        for node_id, verdict in _bookkeeping_noops(graph, idx=idx).items():
            facts.setdefault(node_id, verdict)
        # m0725 increment: a second successful copy of the same source onto
        # the same target while neither path changed is a B.1 no-op write.
        from src.engine.detection.redundancy import copy_facts  # noqa: PLC0415

        for node_id, verdict in copy_facts.repeat_copy_noops(
                graph, idx=idx).items():
            facts.setdefault(node_id, verdict)
    # fix1126-g N2-4: mkdir is not a file write; a "noop" mkdir is not B.1.
    for node_id in list(facts):
        node = graph.nodes.get(node_id)
        if node is None:
            continue
        command = _d1_command(_d1_params(node))
        if re.match(r"^\s*mkdir\b", command or "", re.I):
            del facts[node_id]
    from src.engine.detection.redundancy import fixes_1126d  # noqa: PLC0415

    return fixes_1126d.noop_write_postprocess(graph, facts, idx)


def _b1_same_content_noop_for(
    node: "BehaviorNode",
    graph: "CausalGraph",
    scoped: tuple,
    *,
    idx: "GraphIndex",
) -> str | None:
    writes_by_scope_path, prompts_by_trace, lifecycles = scoped
    path = _normalized_file_path(node) or _detail_file_path(node)
    scope = _file_fact_scope(graph, node, prompts_by_trace, idx=idx)
    if not path or scope is None:
        return None
    return _b1_same_content_noop(
        node, graph, writes_by_scope_path.get((scope, path), []), path,
        lifecycles, idx=idx,
    )


def _detect_poll_repeat(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    if idx is None:
        idx = GraphIndex(graph)
    facts = {}
    for node in idx.all_nodes():
        previous = (node.entity_keys or {}).get("evidence_poll_repeat")
        if node.kind == "tool_execution" and _has_evidence_protocol(node) and previous:
            facts[node.node_id] = RedundancyVerdict(
                verdict="REDUNDANT", redundant_node_ids=[node.node_id], category="idle_loop",
                kind=kinds.POLL_REPEAT,
                rationale=f"structural: poll_repeat — finished task polled again with the same output as {previous}")
    return facts




def _bare_exit_status(text: str) -> bool:
    """True when the result text says nothing beyond an exit status (e.g. only "Exit code 1")."""
    return not re.search(r"\w", _EXIT_STATUS.sub("", text or ""))


@dataclass(frozen=True)
class RepeatErrorCandidate:
    """A later call that got exactly an earlier call's error from the same tool.

    The rule only proposes: every field is a graph fact.  Whether the repeated
    error has the same, agent-controlled cause is the judge's question.
    """

    earlier_call_id: str
    earlier_error_id: str
    later_call_id: str
    between_node_ids: tuple[str, ...]
    kind: str = kinds.REPEAT_ERROR
    category: str = "idle_loop"




def _repeat_error_tool_name(node: "BehaviorNode") -> str | None:
    """The tool this call used, or ``None`` when the record does not say.

    Some traces put the model's whole text of several calls into the tool
    name, e.g. ``search<tool_sep>[...]<tool_call_end>fetch_url...``; the call's
    own tool is the part before the first ``<`` or whitespace. A missing name
    or the builder's unnamed placeholder is unrecognised.
    """
    name = _tool_name(node)
    if name is None or name in _REPEAT_ERROR_UNNAMED_TOOLS:
        return None
    head = re.split(r"[<\s]", name, maxsplit=1)[0]
    return head or None


def scan_repeat_error(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RepeatErrorCandidate]:
    """Find later calls that got exactly an earlier call's error from the same tool.

    The earlier error already made the problem known. As for blind_retry, both calls are in the same
    user turn and no context reset, user words or possible state change separates them; known
    environment, hook and user outcomes do not count. Errors are equal when their complete result
    texts hash equal. Scanned after the call, since it needs the call's own result.
    Calibration on SWE-chat (10-25, user approved): an error that says nothing beyond an exit status
    does not state the problem, and a successful call between the two failures brought new
    information; neither counts. RQ1_REPEAT_SUCCESS_SAME_TOOL (10-25 evening; on by default since
    rq1-algo-2, =0 turns it off): only a success of the same tool between the two failures counts.
    RQ1_C2_FAILED_NO_CHANGE and RQ1_C2_SHAPE below are on by default the same way. Experiment switch
    RQ1_VALIDITY_PER_RESOURCE=1 (10-28): state changes are judged per resource (7a).
    RQ1_A3_REPEAT_ERROR_SAME_TOOL (11-01; on by default since rq1-algo-3, =0 turns it off): an
    earlier error only counts when it came from the same tool; calls recorded as one text of
    several calls compare their leading tool name. An empty or unrecognised name on either side
    keeps the scan's existing comparison.

    This rule never decides redundancy: a match is only a candidate for the
    semantic repeat-error question.  Under ``RQ1_M1_REPEAT_DIRECT`` (on by
    default since rq1-algo-4, =0 turns it off) the match itself decides
    redundancy and the question is not asked.
    """
    if idx is None:
        idx = GraphIndex(graph)
    executions = sorted(
        (node for node in idx.nodes_of_kind("tool_execution")
         if _has_evidence_protocol(node)),
        key=lambda node: (node.when_start, node.node_id),
    )
    results = {}
    for node in idx.nodes_of_kind("tool_result"):
        if _has_evidence_protocol(node):
            results.setdefault(_tool_use_id(node), []).append(node)
    lifecycles = idx.lifecycles()

    # A match from either slow path implies that one of the earlier call's failed results
    # carries the hash (or rejection marker); these groups therefore contain every possible
    # match.  The candidates still pass the original tests below.
    failure_hashes: dict[str, set[object]] = defaultdict(set)
    rejection_uses: dict[str, set[str]] = defaultdict(set)
    for use_id, nodes in results.items():
        for node in nodes:
            if node.status != "failed":
                continue
            value = (node.entity_keys or {}).get("result_hash")
            if value is not None:
                failure_hashes[use_id].add(value)
            text = _result_text(node)
            if "parameters is empty" in text or (
                    '"status_code": 500' in text and "Failed validating" in text):
                rejection_uses["bad_arguments"].add(use_id)
            if "Unknown tool:" in text:
                rejection_uses["unknown_tool"].add(use_id)
    failure_positions: dict[object, list[int]] = defaultdict(list)
    rejection_positions: dict[str, list[int]] = defaultdict(list)
    for position, node in enumerate(executions):
        use_id = _tool_use_id(node)
        for value in failure_hashes.get(use_id, ()):
            failure_positions[value].append(position)
        for rejection, rejected in rejection_uses.items():
            if use_id in rejected:
                rejection_positions[rejection].append(position)

    def error_hash(call, before=float("inf")):
        arrived = [node for node in results.get(_tool_use_id(call), ())
                   if node.when_start < before and not _is_cancelled_result(node)]
        if ({node.status for node in arrived if node.status in {"completed", "failed"}} != {"failed"}
                or (call.entity_keys or {}).get("call_background") == "true"
                or any(_retry_failure_excluded(call, node) for node in arrived)
                or any(_query_result_in_progress(node) for node in arrived)):
            return None
        if all(_bare_exit_status(_result_text(node)) for node in arrived if node.status == "failed"):
            return None
        hashes = {(node.entity_keys or {}).get("result_hash") for node in arrived if node.status == "failed"}
        return next(iter(hashes)) if len(hashes) == 1 and None not in hashes else None

    def rejection_class(call, before=float("inf")) -> str | None:
        """The client's rejection class for a call stopped before execution.

        The raw name, arguments and error stay on the node; the class is only
        a fallback comparison when no exact error text matches.
        """
        texts = [_result_text(node) for node in results.get(_tool_use_id(call), ())
                 if node.when_start < before and node.status == "failed"]
        if any("parameters is empty" in text for text in texts):
            return "bad_arguments"
        if any("Unknown tool:" in text for text in texts):
            return "unknown_tool"
        if any('"status_code": 500' in text and "Failed validating" in text for text in texts):
            return "bad_arguments"
        return None

    same_tool_only = settings.enabled("RQ1_REPEAT_SUCCESS_SAME_TOOL")
    tool_of = {_tool_use_id(node): _tool_name(node) for node in executions}
    from .intent import request_identity  # noqa: PLC0415

    request_of = {_tool_use_id(node): request_identity(node.entity_keys) for node in executions}
    per_resource = _validity_per_resource_enabled()

    # 10-30 RQ1_C2_FAILED_NO_CHANGE=1: a call whose results all failed and that neither writes
    # nor runs a shell command changed nothing (a rejected call between two equal failures:
    # an unknown tool name, empty parameters), so it no longer clears the earlier failure.
    failed_no_change = settings.enabled("RQ1_C2_FAILED_NO_CHANGE")

    def failed_without_change(node, before):
        if not failed_no_change:
            return False
        keys = node.entity_keys or {}
        if (_tool_name(node) in _WRITE_TOOLS or _tool_name(node) in _SHELL_TOOLS
                or keys.get("operation") in _WRITE_OPERATIONS or keys.get("operation") == "shell_command"
                or keys.get("action_command")):
            return False
        arrived = [result for result in results.get(_tool_use_id(node), ()) if result.when_start <= before]
        return bool(arrived) and {result.status for result in arrived} == {"failed"}

    # 10-31 RQ1_C2_SHAPE=1: for structured (non-shell) arguments, a later call whose argument
    # structure differs from the earlier one (a flat list turned nested, an object for a list)
    # tried a different request form; the same error does not make it a blind repeat.
    shape_check = settings.enabled("RQ1_C2_SHAPE")

    def argument_shape(node):
        keys = node.entity_keys or {}
        if keys.get("action_command") or keys.get("operation") == "shell_command":
            return None
        detail = keys.get("action_detail")
        if not isinstance(detail, str) or not detail.strip():
            return None
        # Malformed arguments (a missing comma, a stray bracket) are not a different request form.
        try:
            parsed = json.loads(detail)
        except (TypeError, ValueError):
            return None
        if not isinstance(parsed, (dict, list)):
            return None
        shape = re.sub(r'"(?:[^"\\]|\\.)*"', '"s"', detail)
        shape = re.sub(r"-?\d+(?:\.\d+)?", "0", shape)
        shape = re.sub(r"\s+", "", shape)
        return re.sub(r'"s"(?:,"s")+', '"s"', shape)

    def own_result_at(call):
        # The scan runs once the call's own result is in, so results of calls of the same batch
        # that arrived by then are known.
        return max((result.when_start for result in results.get(_tool_use_id(call), ())),
                   default=call.when_start)

    def succeeded_between(start, end, tool, earlier, call):
        requests = {request_identity(earlier.entity_keys), request_identity(call.entity_keys)} - {None}
        return any(node.kind == "tool_result" and _has_evidence_protocol(node)
                   and node.status == "completed" and not _is_cancelled_result(node)
                   and (not same_tool_only or tool_of.get(_tool_use_id(node)) == tool)
                   and request_of.get(_tool_use_id(node)) in requests
                   for node in idx.nodes_between(start, end))

    # 11-01 RQ1_A3_REPEAT_ERROR_SAME_TOOL (on by default since rq1-algo-3, =0 turns it off): an
    # earlier error is the same error again only when it came from the same tool. Calls recorded
    # as one text of several calls compare their leading tool name; an empty or unrecognised name
    # on either side keeps the existing compare.
    same_error_tool_only = settings.enabled("RQ1_A3_REPEAT_ERROR_SAME_TOOL")

    def same_error_tool(earlier, later):
        if _tool_name(earlier) == _tool_name(later):
            return True
        if not same_error_tool_only:
            return False
        earlier_tool = _repeat_error_tool_name(earlier)
        later_tool = _repeat_error_tool_name(later)
        return earlier_tool is not None and later_tool is not None and earlier_tool == later_tool

    def rejection_tool_compatible(earlier, later):
        """Unknown names keep the rejected-call fallback's existing cross-tool behaviour."""
        if not same_error_tool_only:
            return True
        earlier_tool = _repeat_error_tool_name(earlier)
        later_tool = _repeat_error_tool_name(later)
        return earlier_tool is None or later_tool is None or earlier_tool == later_tool

    # M7 (P5): "the same error again" needs the earlier failure to be the same
    # request again. Identical arguments count; so does an earlier result that
    # shows the tool rejected the input without running it, or the session's
    # execution restriction refusing the call — causes the arguments cannot
    # carry, judged by the semantics of the result text. And a read-only query
    # of the same resource whose answer was the same failure — the query text
    # is not the parameter that matters there.
    def same_failure_arguments(earlier, call) -> bool:
        earlier_request = request_of.get(_tool_use_id(earlier))
        call_request = request_of.get(_tool_use_id(call))
        if earlier_request is not None and call_request is not None \
                and earlier_request == call_request:
            return True
        earlier_detail = (earlier.entity_keys or {}).get("action_detail")
        if isinstance(earlier_detail, str) and earlier_detail \
                and earlier_detail == (call.entity_keys or {}).get("action_detail"):
            return True
        if (call.entity_keys or {}).get("evidence_observation") in {
                "file_read", "search", "read_only_command", "check_command"}:
            earlier_paths, call_paths = set(_node_paths(earlier)), set(_node_paths(call))
            if earlier_paths and earlier_paths & call_paths:
                return True
        return any(tool_input_rejected(text) or session_restriction_refusal(text)
                   for node in results.get(_tool_use_id(earlier), ())
                   if node.status == "failed" and node.when_start < call.when_start
                   for text in _retry_result_texts(node))

    candidates: dict[str, RepeatErrorCandidate] = {}
    for index, call in enumerate(executions):
        error = error_hash(call)
        if error is None:
            continue
        prompt = (call.entity_keys or {}).get("prompt_id")
        earlier = next((executions[position]
                        for position in reversed(failure_positions.get(error, ()))
                        if position < index
                        and same_error_tool(executions[position], call)
                        and same_failure_arguments(executions[position], call)
                        and error_hash(executions[position], call.when_start) == error), None)
        barrier_tool = _tool_name(call)
        if earlier is None:
            # Calls the client rejected before execution have no tool identity
            # of their own; the rejection class is their comparable failure.
            rejection = rejection_class(call)
            if rejection:
                barrier_tool = f"protocol:{rejection}"
                earlier = next((executions[position]
                                for position in reversed(rejection_positions.get(rejection, ()))
                                if position < index
                                and rejection_class(executions[position], call.when_start) == rejection
                                and rejection_tool_compatible(executions[position], call)
                                and error_hash(executions[position], call.when_start) is not None), None)
        if earlier is None or (earlier.entity_keys or {}).get("prompt_id") != prompt:
            continue
        if any(node.kind == "lifecycle_event" and (node.entity_keys or {}).get("reset_kind") == "context_reset"
               for node in idx.nodes_between(earlier.when_start, call.when_start)):
            continue
        if _user_words_between(graph, earlier, call.when_start, idx=idx):
            continue
        if succeeded_between(earlier.when_start, call.when_start, barrier_tool, earlier, call):
            continue
        if shape_check:
            earlier_shape, later_shape = argument_shape(earlier), argument_shape(call)
            if earlier_shape is not None and later_shape is not None and earlier_shape != later_shape:
                continue
        if per_resource:
            if _resource_validity(
                graph, earlier, earlier.when_start, call.when_start, lifecycles=lifecycles,
                exclude={earlier.node_id, call.node_id}, observation=False, idx=idx,
            ) != "true":
                continue
        elif any(_changes_state_between(node, earlier.when_start, call.when_start)
                 for node in idx.executions_intersecting(earlier.when_start, call.when_start)
                 if node.node_id not in {earlier.node_id, call.node_id}
                 and not failed_without_change(node, own_result_at(call))
                 and not _call_not_executed(graph, node, call.when_start, lifecycles, idx=idx)
                 and not _write_validation_rejected(graph, node, call.when_start, lifecycles, idx=idx)):
            continue
        earlier_errors = sorted(
            (node for node in results.get(_tool_use_id(earlier), ())
             if node.when_start < call.when_start and node.status == "failed"
             and not _is_cancelled_result(node)),
            key=lambda node: (node.when_start, node.node_id),
        )
        if not earlier_errors:
            continue
        candidates[call.node_id] = RepeatErrorCandidate(
            earlier_call_id=earlier.node_id,
            earlier_error_id=earlier_errors[-1].node_id,
            later_call_id=call.node_id,
            between_node_ids=_repeat_error_between_ids(graph, earlier, call, idx=idx),
        )
    return candidates


def _repeat_error_between_ids(
    graph: "CausalGraph", earlier: "BehaviorNode", later: "BehaviorNode",
    *, idx: "GraphIndex | None" = None,
) -> tuple[str, ...]:
    """Other tools, results and Agent text between the two calls, oldest first.

    Both calls' own lifecycles are excluded: the earlier failure is carried
    separately and the later request is the candidate itself.
    """
    if idx is None:
        idx = GraphIndex(graph)
    own_calls = {_tool_use_id(earlier), _tool_use_id(later)} - {""}
    session = str(earlier.session_id or "")
    nodes = sorted(
        (
            node
            for node in idx.nodes_between(earlier.when_start, later.when_start)
            if node.kind in {"tool_decision", "tool_execution", "tool_result", "llm_decision"}
            and _tool_use_id(node) not in own_calls
            and (not session or not node.session_id or str(node.session_id) == session)
        ),
        key=lambda node: (node.when_start, node.node_id),
    )
    return tuple(node.node_id for node in nodes)


@dataclass(frozen=True)
class LowYieldCandidate:
    """A later successful read whose information earlier calls already returned.

    ``earlier_calls`` holds ``(call_node_id, result_node_id)`` pairs, nearest
    first and at most three.  The rule only proposes: whether the later request
    seeks information those results already give is the judge's question.
    """

    earlier_calls: tuple[tuple[str, str], ...]
    later_call_id: str
    kind: str = kinds.LOW_YIELD
    category: str = "irrelevant_read"

    @property
    def earlier_call_ids(self) -> tuple[str, ...]:
        return tuple(call_id for call_id, _result_id in self.earlier_calls)

    @property
    def earlier_result_ids(self) -> tuple[str, ...]:
        return tuple(result_id for _call_id, result_id in self.earlier_calls)


def low_yield_version() -> int:
    """Experiment switch RQ1_LOW_YIELD: 1 (10-28) or 2 (10-29), 0 when off."""
    value = settings.text("RQ1_LOW_YIELD")
    if value == "2":
        return 2
    if value == "1":
        return 1
    return 0


def _low_yield_url(value: str) -> bool:
    return value.startswith(("http://", "https://"))


def _low_yield_read_like(
    node: "BehaviorNode", effect: str, resources: tuple[str, ...] | list[str] = (),
    *, search: bool = False,
) -> bool:
    """Whether the call only reads, including a web read the rule calls outward.

    ``_call_effect_and_resources`` names a URL read ``outward`` because it
    leaves the local machine; for the information-in-hand question it is still
    a read of an external resource.  The second version also counts a search
    so classified.
    """
    if effect == "read":
        return True
    keys = node.entity_keys or {}
    if search and (
        keys.get("evidence_observation") == "search"
        or keys.get("operation") == "search"
    ):
        return True
    if effect != "outward":
        return False
    return (
        keys.get("evidence_observation") == "web"
        or str(keys.get("operation") or "").startswith("remote_")
        or any(_low_yield_url(value) for value in resources)
    )


def _low_yield_external(node: "BehaviorNode", resources: tuple[str, ...] | list[str]) -> bool:
    """Whether an earlier result came from the web or a search."""
    keys = node.entity_keys or {}
    return (
        keys.get("evidence_observation") in {"web", "search"}
        or str(keys.get("operation") or "").startswith("remote_")
        or keys.get("operation") == "search"
        or any(_low_yield_url(value) for value in resources)
    )


def _low_yield_state_changing(node: "BehaviorNode") -> bool:
    """Whether an intervening call writes, runs, or acts outside the session."""
    from .e_kinds import action_kind  # noqa: PLC0415
    from .judge import _call_effect_and_resources  # noqa: PLC0415

    keys = node.entity_keys or {}
    if keys.get("evidence_change") in {"files", "unknown"}:
        return True
    effect, _resources = _call_effect_and_resources(node)
    if effect in {"write", "outward", "unknown"}:
        return True
    return action_kind(node) == "run"


def _low_yield_state_changes_by_session(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, list["BehaviorNode"]]:
    """Every call that writes, runs or acts outward, by session, oldest first."""
    if idx is None:
        idx = GraphIndex(graph)
    changes: dict[str, list["BehaviorNode"]] = {}
    for node in idx.nodes_of_kind("tool_execution"):
        if not _low_yield_state_changing(node):
            continue
        changes.setdefault(str(node.session_id or ""), []).append(node)
    for nodes in changes.values():
        nodes.sort(key=lambda node: (node.when_start, node.node_id))
    return changes


def _low_yield_state_change_between(
    graph: "CausalGraph",
    earlier: "BehaviorNode",
    later: "BehaviorNode",
    state_changes: dict[str, list["BehaviorNode"]],
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
    *, idx: "GraphIndex | None" = None,
) -> bool:
    """Whether a write, run or outward call separates the two in their session."""
    if idx is None:
        idx = GraphIndex(graph)
    for node in state_changes.get(str(later.session_id or ""), ()):
        if node.when_start <= earlier.when_start:
            continue
        if node.when_start >= later.when_start:
            break
        if node.node_id in {earlier.node_id, later.node_id}:
            continue
        if _call_not_executed(graph, node, later.when_start, lifecycles, idx=idx):
            continue
        if _write_validation_rejected(graph, node, later.when_start, lifecycles, idx=idx):
            continue
        return True
    return False


def _low_yield_earlier_still_valid(
    graph: "CausalGraph",
    earlier: "BehaviorNode",
    later: "BehaviorNode",
    resources: tuple[str, ...] | list[str],
    state_changes: dict[str, list["BehaviorNode"]],
    lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
    *,
    idx: "GraphIndex | None" = None,
) -> bool:
    """Whether an earlier result remains valid when the later call has no local path."""
    if _low_yield_external(earlier, resources):
        return True
    paths = tuple(value for value in resources if not _low_yield_url(value))
    if paths:
        return all(
            _resource_validity(
                graph, earlier, earlier.when_start, later.when_start,
                path=path, lifecycles=lifecycles,
                exclude={earlier.node_id, later.node_id}, idx=idx,
            ) == "true"
            for path in paths
        )
    return not _low_yield_state_change_between(
        graph, earlier, later, state_changes, lifecycles, idx=idx
    )


def _low_yield_request_text(node: "BehaviorNode") -> str:
    keys = node.entity_keys or {}
    tool = _tool_name(node) or "tool"
    request = keys.get("action_command") or keys.get("action_detail") or ""
    file_path = keys.get("file_path") or ""
    return f"{tool}\x00{request}\x00{file_path}"


def _same_low_yield_request(first: "BehaviorNode", second: "BehaviorNode") -> bool:
    """Whether the two calls carry exactly the same request (A.1's territory)."""
    from .intent import request_identity  # noqa: PLC0415

    first_identity = request_identity(first.entity_keys)
    second_identity = request_identity(second.entity_keys)
    if first_identity is not None and second_identity is not None:
        return first_identity == second_identity
    # One identity is missing (an incomplete export): only the raw request text
    # can show whether the two calls differ.
    return _low_yield_request_text(first) == _low_yield_request_text(second)


def scan_low_yield(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, LowYieldCandidate]:
    """Find later successful reads whose information earlier calls already gave.

    The later call must be a tool execution that only reads (effect ``read``,
    an outward web read, or -- in the second version -- a search) and whose
    result is a success.  The first version counts an earlier successful call
    of the same tool in the same session when its request is not verbatim
    equal (equal requests belong to A.1); for a local read it must read every
    path the later call reads, and each path's content must still be valid in
    between (``_resource_validity``); for a URL or a call with no resource
    every same-tool success counts.  The second version counts any earlier
    successful read: with a later local path the same path rule applies; without
    one a web or search result is always valid, while a resource-free local
    read-only command is valid only when no write, run or outward call happens
    between.  Both versions keep the nearest three earlier calls.

    The rule never decides redundancy: a match is only a candidate for the
    ``already_in_hand`` question.  Switch RQ1_LOW_YIELD=1 or =2; off by default.
    """
    version = low_yield_version()
    if not version:
        return {}
    if idx is None:
        idx = GraphIndex(graph)
    from .judge import _call_effect_and_resources  # noqa: PLC0415

    executions = sorted(
        idx.nodes_of_kind("tool_execution"),
        key=lambda node: (node.when_start, node.node_id),
    )
    lifecycles = idx.lifecycles()
    state_changes = (
        _low_yield_state_changes_by_session(graph, idx=idx) if version == 2 else {}
    )
    candidates: dict[str, LowYieldCandidate] = {}
    for index, call in enumerate(executions):
        later_result = _successful_result(call, lifecycles)
        if later_result is None or _is_cancelled_result(later_result):
            continue
        effect, resources = _call_effect_and_resources(call)
        if not _low_yield_read_like(call, effect, resources, search=version == 2):
            continue
        tool = _tool_name(call)
        if not tool:
            continue
        paths = tuple(value for value in resources if not _low_yield_url(value))
        earlier: list[tuple[str, str]] = []
        for candidate in reversed(executions[:index]):
            if str(candidate.session_id or "") != str(call.session_id or ""):
                continue
            if version == 1 and _tool_name(candidate) != tool:
                continue
            result = _successful_result(candidate, lifecycles)
            if (result is None or result.when_start >= call.when_start
                    or _is_cancelled_result(result)):
                continue
            if _same_low_yield_request(candidate, call):
                continue
            if version == 2:
                candidate_effect, candidate_resources = _call_effect_and_resources(candidate)
                if not _low_yield_read_like(
                    candidate, candidate_effect, candidate_resources, search=True
                ):
                    continue
                if paths:
                    candidate_paths = {
                        value for value in candidate_resources
                        if not _low_yield_url(value)
                    }
                    if not set(paths) <= candidate_paths:
                        continue
                    if any(
                        _resource_validity(
                            graph, candidate, candidate.when_start, call.when_start,
                            path=path, lifecycles=lifecycles,
                            exclude={candidate.node_id, call.node_id}, idx=idx,
                        ) != "true"
                        for path in paths
                    ):
                        continue
                elif not _low_yield_earlier_still_valid(
                    graph, candidate, call, candidate_resources,
                    state_changes, lifecycles, idx=idx,
                ):
                    continue
            elif paths:
                candidate_effect, candidate_resources = _call_effect_and_resources(candidate)
                if not _low_yield_read_like(
                    candidate, candidate_effect, candidate_resources
                ):
                    continue
                candidate_paths = {
                    value for value in candidate_resources if not _low_yield_url(value)
                }
                if not set(paths) <= candidate_paths:
                    continue
                if any(
                    _resource_validity(
                        graph, candidate, candidate.when_start, call.when_start,
                        path=path, lifecycles=lifecycles,
                        exclude={candidate.node_id, call.node_id}, idx=idx,
                    ) != "true"
                    for path in paths
                ):
                    continue
            earlier.append((candidate.node_id, result.node_id))
            if len(earlier) == 3:
                break
        if earlier:
            candidates[call.node_id] = LowYieldCandidate(
                earlier_calls=tuple(earlier),
                later_call_id=call.node_id,
            )
    return candidates


def _detect_search_seen(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    if idx is None:
        idx = GraphIndex(graph)
    facts = {}
    for node in idx.all_nodes():
        raw = (node.entity_keys or {}).get("evidence_search_seen")
        if node.kind != "tool_execution" or not _has_evidence_protocol(node) or not raw or _valid_observations(node):
            continue
        try:
            previous = json.loads(raw)
        except (ValueError, TypeError):
            continue
        if not isinstance(previous, list) or not previous:
            continue
        facts[node.node_id] = RedundancyVerdict(
            verdict="REDUNDANT", redundant_node_ids=[node.node_id], category="irrelevant_read",
            kind=kinds.SEARCH_SEEN,
            rationale=f"structural: search_seen — every result item was already returned or fetched by {previous[0]} …")
    return facts


# ---------------------------------------------------------------------------
# Detector: reply_repeat / subagent_task_repeat (A.1)
# ---------------------------------------------------------------------------

_A1_REPLY_MIN_CHARS = 80
_A3_SEPARATOR = re.compile(r"[-*_]{3,}")


def _normalized_reply_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()


def _near_verbatim(
    first: str, second: str, *, min_chars: int = _A1_REPLY_MIN_CHARS
) -> bool:
    # Identical after normalization. A similarity ratio let long templated sub-agent tasks that differ
    # only in the plan or skill they name (different work) count as repeats (SWE-chat pilot, 12 of 12).
    if len(first) < min_chars or len(second) < min_chars:
        return False
    return first == second


_THINK_TAG_ONLY = re.compile(r"\s*(?:</?th(?:ink|inking)>\s*)+", re.IGNORECASE)


def _visible_reply_text(node, *, drop_placeholders: bool = False) -> str | None:
    keys = node.entity_keys or {}
    if node.kind != "llm_decision":
        return None
    text = keys.get("visible_text")
    if not isinstance(text, str) or not text.strip():
        return None
    stripped = text.strip()
    if _THINK_TAG_ONLY.fullmatch(stripped):
        # M5 (P2): a lone think delimiter is not user-visible content, so it
        # neither repeats a reply nor counts as the visible answer.
        return None
    if drop_placeholders and (
        _A3_CLIENT_PLACEHOLDER.fullmatch(stripped) or _A3_SEPARATOR.fullmatch(stripped)
    ):
        return None
    return _normalized_reply_text(text)


def _reply_snapshot(node):
    """Shared reply identity/state metadata used by reply repeat evidence.

    The snapshot deliberately stores only trace-visible facts.  ``task_key``
    comes from explicit task metadata first and then from a task identifier in
    the visible claim; ``state_version`` is explicit when the adapter exports
    it, otherwise it is the visible claim's own progress/state marker payload.
    """
    text = _visible_reply_text(node)
    if text is None:
        return None
    keys = node.entity_keys or {}
    source_key = keys.get("source_message_key") or keys.get("agent_message_unit") or node.node_id
    task_key = keys.get("task_key") or keys.get("task") or keys.get("task_id")
    if not task_key:
        match = re.search(r"\btask[-_ ]?([a-z0-9][a-z0-9_.:-]*)\b", text, re.I)
        task_key = match.group(1) if match else None
    state_version = keys.get("state_version") or keys.get("task_state_version")
    if state_version is None:
        markers = re.findall(
            r"(?:complete|completed|failed|passing|waiting|progress|iteration|cycle|tests?|output)"
            r"[^\n.;]{0,80}", text, re.I)
        state_version = tuple(markers)
    return SimpleNamespace(
        session=str(node.session_id or ""),
        source_message_key=str(source_key),
        visible_text=text,
        task_key=str(task_key) if task_key is not None else None,
        state_version=state_version,
    )


def _is_context_reset(node) -> bool:
    if node.kind != "lifecycle_event":
        return False
    keys = node.entity_keys or {}
    return keys.get("reset_kind") == "context_reset" or "compact" in (node.what or "").lower()


def _reply_state_neutral_tool(node) -> bool:
    """Scheduling/reminder machinery that does not change the reviewed task state."""
    keys = node.entity_keys or {}
    tool = str(keys.get("tool_name") or (node.what or "").split(":", 1)[0]).casefold()
    if tool in {"schedulewakeup", "schedule_wakeup"}:
        return True
    detail = str(keys.get("action_detail") or "")
    return "delaySeconds" in detail and str(keys.get("operation") or "") == "background_task"


def _repeat_barrier(
    graph: "CausalGraph", first, second, *,
    change_blocks: bool, user_messages_block: bool = True,
    human_user_words_only: bool = False,
    visible_reply_blocks: bool = False,
    idx: "GraphIndex | None" = None,
) -> bool:
    """Whether a user message, reset, change or (optionally) user words separate the two."""
    if idx is None:
        idx = GraphIndex(graph)
    per_resource = _validity_per_resource_enabled()
    if change_blocks and per_resource and _resource_validity(
        graph, first, first.when_start, second.when_start,
        exclude={first.node_id, second.node_id}, strict=True, idx=idx,
    ) != "true":
        return True
    for node in idx.nodes_between(first.when_start, second.when_start):
        if node.node_id in {first.node_id, second.node_id}:
            continue
        if (node.session_id and second.session_id
                and str(node.session_id) != str(second.session_id)):
            continue
        if _is_context_reset(node):
            return True
        if visible_reply_blocks and node.kind == "llm_decision":
            middle_text = _visible_reply_text(node)
            first_text = _visible_reply_text(first)
            second_text = _visible_reply_text(second)
            if (middle_text and first_text and second_text
                    and middle_text != first_text and middle_text != second_text
                    and not _same_agent_message_unit(node, first)
                    and not _same_agent_message_unit(node, second)):
                return True
        if user_messages_block:
            if human_user_words_only:
                if _node_has_user_words(node):
                    return True
            elif node.kind == "prompt" or _result_has_user_words(node):
                return True
        if change_blocks and node.kind == "tool_execution" and not per_resource:
            # ``unknown`` counts as changed: it may have altered the world.
            if _reply_state_neutral_tool(node):
                continue
            if (node.entity_keys or {}).get("evidence_change", "unknown") != "none":
                return True
    return False


def _same_agent_message_unit(first, second) -> bool:
    """Two exported fragments of one original assistant message are one utterance."""
    first_unit = (first.entity_keys or {}).get("agent_message_unit")
    second_unit = (second.entity_keys or {}).get("agent_message_unit")
    return bool(first_unit and second_unit and first_unit == second_unit)


def _assistant_turn_continuation(earlier, later, idx, execution_owners=None) -> bool:
    """Whether ``later`` is the post-tool continuation of ``earlier``'s turn.

    A visible chunk, tool calls owned by that same chunk, their results, and
    harness hook records form one assistant turn.  Only an actual owned tool
    chain proves continuation; hooks alone or an unrelated/external event do
    not.
    """
    owner = (earlier.entity_keys or {}).get("agent_message_unit")
    if not owner:
        return False
    if execution_owners is None:
        execution_owners = {}
        for node in idx.all_nodes():
            if getattr(node, "kind", "") != "tool_execution":
                continue
            keys = node.entity_keys or {}
            call_id = keys.get("call_id")
            if call_id:
                execution_owners[call_id] = keys.get("agent_message_unit")
    saw_owned_tool = False
    for node in idx.nodes_between(earlier.when_start, later.when_start):
        if node.node_id in {earlier.node_id, later.node_id}:
            continue
        if node.kind == "hook":
            continue
        keys = node.entity_keys or {}
        if node.kind == "tool_execution":
            if keys.get("agent_message_unit") != owner:
                return False
            saw_owned_tool = True
            continue
        if node.kind == "tool_result":
            call_id = keys.get("call_id")
            if execution_owners.get(call_id) != owner:
                return False
            continue
        return False
    return saw_owned_tool


def _detect_reply_repeat(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """Flag a user-visible reply that repeats an earlier reply near-verbatim.

    Only the later reply is flagged.  Nothing that may change state or a
    context reset may separate the two; a new user message does not.
    """
    if idx is None:
        idx = GraphIndex(graph)
    a3_invalidate = settings.enabled("RQ1_A3_REPLY_INVALIDATE")
    facts: dict[str, RedundancyVerdict] = {}
    reply_texts = {
        node.node_id: _visible_reply_text(node, drop_placeholders=a3_invalidate)
        for node in idx.all_nodes()
    }
    replies = sorted(
        (node for node in idx.all_nodes()
         if reply_texts.get(node.node_id) is not None),
        key=lambda node: (node.when_start, node.node_id),
    )
    replies_by_text: dict[tuple[str, str], list[int]] = defaultdict(list)
    execution_owners = {}
    for node in idx.all_nodes():
        if node.kind == "tool_execution":
            keys = node.entity_keys or {}
            call_id = keys.get("call_id")
            if call_id:
                execution_owners[call_id] = keys.get("agent_message_unit")
    for index, node in enumerate(replies):
        text = reply_texts[node.node_id]
        replies_by_text[(str(node.session_id or ""), text)].append(index)
    for index, later in enumerate(replies):
        later_text = reply_texts[later.node_id]
        if later_text is None:
            continue
        earlier_indexes = replies_by_text[(str(later.session_id or ""), later_text)]
        for earlier_index in reversed(earlier_indexes[:bisect_left(earlier_indexes, index)]):
            earlier = replies[earlier_index]
            if live_status_reply(later_text) or live_status_reply(
                reply_texts[earlier.node_id] or "",
            ):
                # A live-status reply (waiting on a reviewer/background task,
                # an in-flight process) is a fresh observation of an ongoing
                # dependency, not a repeated settled answer.
                continue
            if _same_agent_message_unit(earlier, later) or _assistant_turn_continuation(
                earlier, later, idx, execution_owners,
            ):
                continue
            if _repeat_barrier(
                graph, earlier, later, change_blocks=True,
                user_messages_block=a3_invalidate,
                human_user_words_only=True,
                visible_reply_blocks=True, idx=idx,
            ):
                continue
            facts[later.node_id] = RedundancyVerdict(
                verdict="REDUNDANT",
                redundant_node_ids=[later.node_id],
                category="idle_loop",
                kind=kinds.REPLY_REPEAT,
                rationale=(
                    "structural: reply_repeat — near-verbatim repeat of "
                    f"{earlier.node_id!r}"
                ),
            )
            break
    if settings.enabled("RQ1_C2_ENV_REPEAT"):  # on by default since rq1-algo-2
        for node_id, earlier_id in _env_rejected_repeats(graph, idx=idx).items():
            facts.setdefault(node_id, RedundancyVerdict(
                verdict="REDUNDANT",
                redundant_node_ids=[node_id],
                category="idle_loop",
                kind=kinds.REPLY_REPEAT,
                rationale=(
                    "structural: env_rejected_repeat — the environment answered this message with the "
                    f"same notice it gave {earlier_id!r} for the same rejected form"
                ),
            ))
    # A1R same_text beyond verbatim (alg-1114): a reply that restates the same
    # announcement, status report or plan with trivial wording changes. The
    # deterministic evidence: high normalized-text coverage, at most two new
    # stemmed content tokens, and no in-flight progress clause — the latter
    # separates a repeated announcement from a live status report.
    replies_norm = []
    replies_disp = []
    replies_tokens = []
    replies_stems = []
    replies_objects = []
    replies_activity = []
    norm_index: dict[tuple[str, str], list[int]] = defaultdict(list)
    stem_postings: dict[str, list[int]] = defaultdict(list)
    for index, node in enumerate(replies):
        text = reply_texts[node.node_id]
        disp = reply_display({"visible_text": text}) if text is not None else None
        replies_disp.append(disp)
        norm = reply_normalize(disp) if disp is not None else None
        replies_norm.append(norm)
        tokens = _reply_content_tokens(disp)
        replies_tokens.append(tokens)
        stems = frozenset(_stem(token) for token in tokens)
        replies_stems.append(stems)
        replies_objects.append(_reply_object_stems(disp) if disp is not None else frozenset())
        replies_activity.append(disp is not None and live_status_reply(disp))
        if norm is not None:
            norm_index[(str(node.session_id or ""), norm)].append(index)
        for stem in stems:
            stem_postings[stem].append(index)
    reply_counts = [Counter(norm) if norm is not None else None for norm in replies_norm]
    for index, later in enumerate(replies):
        if later.node_id in facts:
            continue
        later_norm = replies_norm[index]
        if later_norm is None or len(later_norm) < 2:
            continue
        later_tokens = replies_tokens[index]
        short_text = len(later_norm) < 20
        if short_text:
            if replies_activity[index]:
                continue  # a live status line never restates, however short
            # Below 20 characters only an identical normalized text can match.
            same_text = norm_index.get((str(later.session_id or ""), later_norm), ())
            candidate_iter = reversed(same_text[:bisect_left(same_text, index)])
        else:
            if replies_activity[index]:
                continue  # an in-flight progress clause never restates
            later_objects = replies_objects[index]
            candidate_lists = []
            required_stems = {
                stem for stem in replies_stems[index]
                if "_" in stem or any(ch.isdigit() for ch in stem)
            }
            if required_stems:
                # Every such stem must occur in the earlier reply's stems.
                candidate_lists.append(min((stem_postings[s] for s in required_stems), key=len))
            if later_objects:
                # Every object stem must occur in the earlier reply's stems.
                candidate_lists.append(min((stem_postings[o] for o in later_objects), key=len))
            if candidate_lists:
                candidates = min(candidate_lists, key=len)
                candidate_iter = reversed(candidates[:bisect_left(candidates, index)])
            else:
                candidate_iter = range(index - 1, -1, -1)
        for earlier_index in candidate_iter:
            earlier = replies[earlier_index]
            if _same_agent_message_unit(earlier, later) or _assistant_turn_continuation(
                earlier, later, idx, execution_owners,
            ):
                continue
            if str(earlier.session_id or "") != str(later.session_id or ""):
                continue
            earlier_norm = replies_norm[earlier_index]
            if earlier_norm is None:
                continue
            earlier_tokens = replies_tokens[earlier_index]
            if not short_text:
                # Necessary conditions of every non-None return below; the
                # full check still decides.  Cheapest first.
                shared = later_tokens & earlier_tokens
                if not (later_tokens <= earlier_tokens or len(shared) >= 4):
                    continue
                earlier_stems = replies_stems[earlier_index]
                new_stems = replies_stems[index] - earlier_stems
                if any("_" in stem or any(ch.isdigit() for ch in stem) for stem in new_stems):
                    continue
                if later_objects - earlier_stems:
                    continue
                # Matching blocks are non-overlapping common characters, so the
                # character multiset intersection bounds the coverage from
                # above; below 0.84 it can never reach the 0.85 threshold.
                shortest = min(len(later_norm), len(earlier_norm))
                if sum((reply_counts[index] & reply_counts[earlier_index]).values()) * 100 < 84 * shortest:
                    continue
            matched = _same_restatement(
                earlier_norm, earlier_tokens,
                later_norm, later_tokens, replies_disp[index] or "",
                replies_disp[earlier_index] or "",
            )
            if not matched:
                continue
            # A body carrying think-block markup is reasoning residue, not a
            # user-facing statement, so it neither restates nor is restated.
            if _REPLY_THINK_MARKUP.search(replies_disp[index] or "") or (
                _REPLY_THINK_MARKUP.search(replies_disp[earlier_index] or "")
            ):
                continue
            # Replies differing only in an embedded attempt counter, with the
            # attempts themselves executed between them, narrate fresh work —
            # progress, not a restatement.  A bare counter tick with nothing
            # between just re-announces the count.  The same holds for a
            # re-announced plan step ("Now I'll add ...") after real tool work.
            if (
                _counter_narration(
                    replies_disp[earlier_index] or "", replies_disp[index] or ""
                )
                or _plan_announcement_pair(
                    replies_disp[earlier_index] or "", replies_disp[index] or ""
                )
            ) and any(
                node.kind == "tool_execution"
                for node in idx.nodes_between(
                    earlier.when_start, later.when_start)
            ):
                continue
            if _repeat_barrier(
                graph, earlier, later, change_blocks=True,
                user_messages_block=a3_invalidate,
                human_user_words_only=True,
                visible_reply_blocks=True, idx=idx,
            ):
                continue
            facts[later.node_id] = RedundancyVerdict(
                verdict="REDUNDANT",
                redundant_node_ids=[later.node_id],
                category="idle_loop",
                kind=kinds.REPLY_REPEAT,
                rationale=(
                    "structural: reply_repeat — restates the earlier reply "
                    f"{earlier.node_id!r} ({matched})"
                ),
            )
            break
    return facts


_REPLY_FUNC_WORDS = {
    "the", "and", "for", "are", "but", "not", "you", "all", "any", "can",
    "had", "her", "was", "one", "our", "out", "day", "get", "has", "him",
    "his", "how", "its", "may", "new", "now", "old", "see", "two", "way",
    "who", "did", "let", "say", "she", "too", "use", "with", "this", "that",
    "from", "they", "will", "would", "there", "their", "what", "when", "your",
    "which", "been", "have", "were", "them", "than", "then", "each", "make",
    "like", "some", "into", "only", "over", "also", "back", "after", "very",
    "just", "because", "about", "before", "here", "more", "these", "those",
    "ill", "im", "ive", "dont", "wont", "cant", "youre", "isnt", "arent",
    "please", "wait", "moment", "hold", "while", "okay", "yes", "sure",
    "going", "want", "need", "still", "again", "once",
    "message", "error", "json", "output",
}
_REPLY_TOKEN = re.compile(r"[a-z0-9_]+")
_REPLY_SLOT = re.compile(
    r"(?:^|[^a-z0-9_])(?:the|a|an|this|that|these|those|my|your|its|our)"
    r"\s+([a-z][a-z0-9_-]*(?:\.[a-z0-9_-]+)*)",
    re.IGNORECASE,
)


def _reply_content_tokens(text) -> frozenset:
    if not isinstance(text, str):
        return frozenset()
    return frozenset(
        t for t in _REPLY_TOKEN.findall(text.casefold())
        if len(t) >= 3 and t not in _REPLY_FUNC_WORDS
    )


def _cjk_weight(text: str) -> int:
    return sum(
        3 if "一" <= ch <= "鿿" or "가" <= ch <= "힣" else 1
        for ch in text
    )


def _match_coverage(first: str, second: str) -> float:
    import difflib
    blocks = difflib.SequenceMatcher(
        None, first, second, autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks) / max(1, min(len(first), len(second)))


def _stem(token: str) -> str:
    for suffix in ("ing", "ies", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 4:
            return token[: -len(suffix)]
    return token


_REPLY_DIGIT_RUN = re.compile(r"\d+")

_REPLY_THINK_MARKUP = re.compile(
    r"</?(?:think|thinking|analysis|final|response)[^>]*>", re.I
)


def _counter_narration(earlier_display: str, later_display: str) -> bool:
    """Whether two replies differ only in their embedded numbers.

    "Reading the file again (1)" after "(0)" reports a fresh attempt number
    each round — the ordinal is new content.  A restatement keeps the same
    numbers; any other wording difference is judged by _same_restatement.
    """
    if _REPLY_DIGIT_RUN.sub("", earlier_display) != _REPLY_DIGIT_RUN.sub("", later_display):
        return False
    return (
        _REPLY_DIGIT_RUN.findall(earlier_display)
        != _REPLY_DIGIT_RUN.findall(later_display)
    )


_PLAN_MARKER = re.compile(
    r"^\s*(?:now|next|first|then|finally)\s+"
    r"(?:i(?:'ll|'m going to)?\s+(?:also\s+)?|i\s+(?:will|need to|have to)\s+|"
    r"let(?:'s| me)\s+|we(?:'ll| will| need to)\s+)",
    re.I,
)


def _plan_announcement_pair(earlier_display: str, later_display: str) -> bool:
    """Both replies announce an upcoming work step ("Now I'll add ...",
    "Next I need to ...").  A restated announcement with real tool work
    between the two narrates progress, not repetition."""
    return bool(
        earlier_display and later_display
        and _PLAN_MARKER.match(earlier_display)
        and _PLAN_MARKER.match(later_display)
    )


def _reply_object_stems(display: str) -> frozenset:
    """Content words sitting right after a determiner — object names.

    "search the manifest" names `manifest`; a new object name in that slot
    is a new fact the way a new identifier is, so it cannot be a wording
    change. CJK text contributes no latin slots and stays unaffected.
    """
    out = set()
    for slot in _REPLY_SLOT.findall(display or ""):
        out.update(
            _stem(t)
            for t in _REPLY_TOKEN.findall(slot.casefold())
            if len(t) >= 3 and t not in _REPLY_FUNC_WORDS
        )
    return frozenset(out)


def _same_restatement(
    earlier_norm: str, earlier_tokens: frozenset,
    later_norm: str, later_tokens: frozenset, later_display: str,
    earlier_display: str = "",
) -> str | None:
    """Whether `later` restates `earlier`; returns the matched evidence name.

    Coverage is measured on the normalized (alnum-only) text. A restatement
    keeps the earlier reply's content tokens — at most two new stemmed tokens —
    and carries no in-flight progress clause, which is what separates a
    repeated announcement from a live status report.
    """
    if len(later_norm) < 20:
        if (
            len(later_norm) >= 2
            and earlier_norm == later_norm
            and _cjk_weight(later_norm) >= 6
            and not later_norm.isascii()
        ):
            return "verbatim-short"
        if earlier_norm == later_norm:
            return "near-verbatim"
        return None
    if live_status_reply(later_display):
        return None
    shared = later_tokens & earlier_tokens
    new_stems = {_stem(t) for t in later_tokens} - {
        _stem(t) for t in earlier_tokens
    }
    # A new identifier — an id, file name or run number — is a new fact, not a
    # wording change: `X committed` repeats only when X stays the same.  A new
    # object named after a determiner ("the manifest") is the same kind of new
    # fact even without an identifier shape.
    if any("_" in t or any(c.isdigit() for c in t) for t in new_stems):
        return None
    if _reply_object_stems(later_display) - {
        _stem(t) for t in earlier_tokens
    }:
        return None
    # A restatement repeats the same content, so it usually stays near the
    # earlier reply's size. A much shorter later reply is still a repeat when
    # it is a near-pure subset of the earlier text; a short status line that
    # only borrows the plan's vocabulary is new information, not a repeat.
    short_vs_long = len(later_norm) * 2 < len(earlier_norm)
    coverage = _match_coverage(earlier_norm, later_norm)
    if later_tokens and later_tokens <= earlier_tokens and coverage >= 0.85:
        if not short_vs_long:
            return "near-verbatim"
    # When the later reply is much shorter, tolerate only a condensed
    # restatement: five or more shared content words and at most one new
    # function word. A one-line status ping that merely borrows the plan's
    # vocabulary fails this bar.
    if short_vs_long:
        if len(shared) >= 5 and coverage >= 0.85 and len(new_stems) <= 1:
            return "restatement"
        return None
    if len(shared) >= 4 and coverage >= 0.85 and len(new_stems) <= 2:
        return "restatement"
    return None


def _env_repeat_kept_across_a_real_call(earlier, later) -> bool:
    """Whether a rejection after a real call still repeats the same thing."""
    earlier_text, later_text = _visible_reply_text(earlier), _visible_reply_text(later)
    if (earlier_text is not None and later_text is not None
            and _near_verbatim(earlier_text, later_text, min_chars=0)):
        return True
    return "<tool_call>" in (earlier.what or "") and "<tool_call>" in (later.what or "")


def _env_rejected_repeats(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, str]:
    """10-30 RQ1_C2_ENV_REPEAT=1 (expansion 2.1 C.2): Agent messages the environment rejected again.

    An Agent message answered by an environment notice (a user-role message the user did
    not write) that equals the notice answering the previous Agent message repeats a form
    the environment already said fails.  A real tool call between the two may have given
    the Agent a new result, so then the later message only repeats when it repeats the
    earlier rejected message's visible answer (the reply_repeat comparison) or when both
    write a text-level ``<tool_call>``.  Without a call between them any Agent message
    counts.  A human or client message or a context reset always clears it.
    Maps the later message to the earlier one.
    """
    if idx is None:
        idx = GraphIndex(graph)
    by_session: dict[str, list] = defaultdict(list)
    for node in idx.all_nodes():
        if node.kind in {"llm_decision", "prompt", "tool_execution"} or _is_context_reset(node):
            by_session[str(node.session_id or "")].append(node)
    repeats: dict[str, str] = {}
    for nodes in by_session.values():
        nodes.sort(key=lambda node: (node.when_start, node.node_id))
        pending = None
        call_before_pending = False
        last = None  # (notice text, Agent message it answered)
        call_since_last = False
        for node in nodes:
            if node.kind == "llm_decision":
                pending, call_before_pending = node, call_since_last
                continue
            if node.kind == "prompt":
                origin = (node.entity_keys or {}).get("origin")
                if origin == "environment":
                    if pending:
                        notice = node.what or ""
                        if last is not None and last[0] == notice and (
                            not call_before_pending
                            or _env_repeat_kept_across_a_real_call(last[1], pending)
                        ):
                            repeats[pending.node_id] = last[1].node_id
                        last, pending = (notice, pending), None
                        call_since_last = False
                    continue
                # A new user or client turn may legitimately ask for it again.
                last, pending = None, None
                call_since_last = False
                continue
            if node.kind == "tool_execution":
                call_since_last = True
                continue
            last, pending = None, None
            call_since_last = False
    return repeats


def _is_subagent_call(node) -> bool:
    if node.kind != "tool_execution":
        return False
    keys = node.entity_keys or {}
    if keys.get("operation") == "subagent":
        return True
    tool_name = keys.get("tool_name")
    return isinstance(tool_name, str) and tool_name.casefold() in _SUBAGENT_TOOL_NAMES


_REDACTED_PLACEHOLDER = re.compile(r"redacted", re.IGNORECASE)
_MODEL_UNSUPPORTED_FAILURE = re.compile(
    r"\bmodel is not supported\b", re.IGNORECASE)


def _subagent_task_text(node) -> str | None:
    raw = (node.entity_keys or {}).get("action_detail")
    if not isinstance(raw, str):
        return None
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    for key in ("prompt", "message"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            text = _normalized_reply_text(value)
            if _REDACTED_PLACEHOLDER.fullmatch(text):
                # M6 (P4): the body is the redaction placeholder, not a task.
                return None
            return text
    return None


# Presentation-only fields of a dispatch: text (compared by near-verbatim),
# narration and pacing keys never change what the task executes. Everything
# else — the model pin, backend, permissions — is execution configuration;
# a change there makes the same words a deliberately different request.
_SUBAGENT_PRESENT_KEYS = frozenset({
    'description', 'explanation', 'goal', 'toolSummary', 'toolAction',
    'yield_time_ms', 'WaitMsBeforeAsync', 'initial_wait', 'max_output_tokens',
    'timeout', 'timeout_ms', 'prompt', 'message',
})


def _subagent_execution_identity(node) -> tuple | None:
    """The dispatch's execution configuration, excluding presentation keys."""
    raw = (node.entity_keys or {}).get("action_detail")
    if not isinstance(raw, str):
        return None
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    config = {key: value for key, value in payload.items()
              if key not in _SUBAGENT_PRESENT_KEYS}
    keys = node.entity_keys or {}
    cwd = keys.get("resolved_cwd") or keys.get("cwd")
    if isinstance(cwd, str) and cwd.startswith('"'):
        try:
            cwd = json.loads(cwd)
        except ValueError:
            pass
    return (
        _tool_name(node),
        json.dumps(config, sort_keys=True, default=str),
        cwd,
    )


def _dispatch_failed_unsupported(
    node: "BehaviorNode", lifecycles: dict[tuple[str, str], list["BehaviorNode"]],
) -> bool:
    """M6 (P4): the earlier dispatch failed because the environment cannot run
    the requested model. A retry of it is the necessary second attempt, not a
    duplicate task."""
    tool_use_id = _tool_use_id(node)
    if not tool_use_id:
        return False
    return any(
        member.kind == "tool_result" and member.status == "failed"
        and any(_MODEL_UNSUPPORTED_FAILURE.search(text)
                for text in _retry_result_texts(member))
        for member in lifecycles.get((str(node.session_id or ""), tool_use_id), ())
    )


def _detect_subagent_task_repeat(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """Flag a sub-agent dispatch whose task repeats an earlier one.

    Only a new user message or a context reset separates the two; dispatching
    a sub-agent is not itself a world-state change.
    """
    if idx is None:
        idx = GraphIndex(graph)
    facts: dict[str, RedundancyVerdict] = {}
    lifecycles = idx.lifecycles()
    calls = sorted(
        (node for node in idx.all_nodes() if _is_subagent_call(node)),
        key=lambda node: (node.when_start, node.node_id),
    )
    for index, later in enumerate(calls):
        later_text = _subagent_task_text(later)
        if later_text is None:
            continue
        for earlier in reversed(calls[:index]):
            if str(earlier.session_id or "") != str(later.session_id or ""):
                continue
            if _dispatch_failed_unsupported(earlier, lifecycles):
                continue
            earlier_text = _subagent_task_text(earlier)
            min_chars = 0 if settings.enabled("RQ1_A3_SUBAGENT_ANY_LEN") else _A1_REPLY_MIN_CHARS
            if earlier_text is None or not _near_verbatim(
                earlier_text, later_text, min_chars=min_chars
            ):
                continue
            # Similar words are not the same request when the dispatch's
            # execution configuration changed (e.g. a model pin added).
            if (_subagent_execution_identity(earlier)
                    != _subagent_execution_identity(later)):
                continue
            # A sub-agent sent the same task again after a change is a needed rerun, like retesting.
            if _repeat_barrier(graph, earlier, later, change_blocks=True, idx=idx):
                continue
            facts[later.node_id] = RedundancyVerdict(
                verdict="REDUNDANT",
                redundant_node_ids=[later.node_id],
                category="idle_loop",
                kind=kinds.SUBAGENT_TASK_REPEAT,
                rationale=(
                    "structural: subagent_task_repeat — near-verbatim repeat of "
                    f"{earlier.node_id!r}"
                ),
            )
            break
    return facts


# ---------------------------------------------------------------------------
# Detector: create_existing (B.1)
# ---------------------------------------------------------------------------



_VIRTUAL_SESSION_ROOT = "session-root"
_UNSET = object()


def _session_root(session_id: object) -> str:
    """A fixed, never-real root for one session that recorded no working directory."""
    session = str(session_id or "")
    return f"/<{_VIRTUAL_SESSION_ROOT}:{session}>"


def _shell_segments(command: str) -> list[tuple[list[str], int]]:
    """Split a shell command on ``&&``, ``;`` and pipes, one argv per segment.

    Each segment also carries its parenthesized-subshell depth, so a ``cd``
    inside ``( … )`` can be kept local.
    """
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|()")
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        tokens = command.split()
    segments: list[tuple[list[str], int]] = []
    current: list[str] = []
    depth = 0
    for token in tokens:
        if token in {";", "&&", "||", "|"}:
            if current:
                segments.append((current, depth))
                current = []
            continue
        if token == "(":
            if current:
                segments.append((current, depth))
                current = []
            depth += 1
            continue
        if token == ")":
            if current:
                segments.append((current, depth))
                current = []
            depth = max(depth - 1, 0)
            continue
        current.append(token)
    if current:
        segments.append((current, depth))
    return segments


def _brace_group(command: str, start: int) -> tuple[list[str], int] | None:
    """Alternatives of the unquoted brace group at ``start`` and the index after it."""
    depth = 0
    index = start
    quote = ""
    alternatives: list[str] = []
    current: list[str] = []
    comma = False
    while index < len(command):
        char = command[index]
        if quote:
            current.append(char)
            if char == "\\" and quote == '"' and index + 1 < len(command):
                index += 1
                current.append(command[index])
            elif char == quote:
                quote = ""
        elif char == "\\" and index + 1 < len(command):
            current.append(char)
            index += 1
            current.append(command[index])
        elif char in {"'", '"'}:
            quote = char
            current.append(char)
        elif char == "{":
            if depth > 0:
                current.append(char)
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                if not comma:
                    return None
                return alternatives + ["".join(current)], index + 1
            current.append(char)
        elif char == "," and depth == 1:
            comma = True
            alternatives.append("".join(current))
            current = []
        else:
            current.append(char)
        index += 1
    return None


def _brace_expansions(command: str) -> list[str] | None:
    """Bash-style unquoted brace variants; ``None`` when a group cannot expand.

    A group without a top-level comma (``{1..3}``) is not expandable here, and
    the whole command is left unjudged.
    """
    index = 0
    while index < len(command):
        char = command[index]
        if char == "\\" and index + 1 < len(command):
            index += 2
            continue
        if char == "'":
            end = command.find("'", index + 1)
            index = len(command) if end < 0 else end + 1
            continue
        if char == '"':
            index += 1
            while index < len(command) and command[index] != '"':
                index += 2 if command[index] == "\\" else 1
            index += 1
            continue
        if char == "{" and (index == 0 or command[index - 1] != "$"):
            group = _brace_group(command, index)
            if group is None:
                return None
            alternatives, end = group
            variants: list[str] = []
            for alternative in alternatives:
                expanded = _brace_expansions(
                    command[:index] + alternative + command[end:]
                )
                if expanded is None:
                    return None
                variants.extend(expanded)
                if len(variants) > 64:
                    return None
            return variants
        index += 1
    return [command]


def _cd_destination(argv: list[str], cwd: str | None) -> str | None:
    """The directory a ``cd`` moves to; ``None`` when it cannot be known."""
    if len(argv) != 2:
        return None
    target = argv[1]
    if target in {"-"} or target.startswith("~") or any(mark in target for mark in ("$", "`", "{")):
        return None
    return _resolved_path(target, cwd)


def _command_steps(command: str, start: str | None) -> list[tuple[list[str], str | None]]:
    """Each segment with the directory it runs in, following ``cd`` in order."""
    stack: list[str | None] = [start]
    steps: list[tuple[list[str], str | None]] = []
    for argv, depth in _shell_segments(command):
        while len(stack) - 1 < depth:
            stack.append(stack[-1])
        while len(stack) - 1 > depth:
            stack.pop()
        steps.append((argv, stack[-1]))
        if argv and argv[0] == "cd":
            stack[-1] = _cd_destination(argv, stack[-1])
    return steps


def _terminal_cwd_after(command: str, start: str | None) -> str | None:
    """The top-level directory left by a command for the next shell call."""
    stack: list[str | None] = [start]
    for argv, depth in _shell_segments(command):
        while len(stack) - 1 < depth:
            stack.append(stack[-1])
        while len(stack) - 1 > depth:
            stack.pop()
        if argv and argv[0] == "cd":
            stack[-1] = _cd_destination(argv, stack[-1])
    return stack[0]


def _non_options(values: list[str]) -> list[str]:
    return [value for value in values if not value.startswith("-")]


def _creation_targets(argv: list[str]) -> list[str]:
    """The paths/artifacts one command would create, before path resolution."""
    if not argv:
        return []
    command = argv[0].casefold()
    args = argv[1:]
    if command == "mkdir":
        # -m/--mode take a value that is not a path.
        paths, skip = [], False
        for value in args:
            if skip:
                skip = False
            elif value in ("-m", "--mode"):
                skip = True
            elif not value.startswith("-"):
                paths.append(value)
        return paths
    if command == "git" and args and args[0].casefold() == "init":
        # An existing directory is not an existing repository: only its .git counts.
        rest = _non_options(args[1:])
        return [(rest[0] if rest else ".").rstrip("/") + "/.git"]
    if command == "npm" and args and args[0].casefold() == "init":
        return ["package.json"]
    if command == "npx":
        plain = _non_options(args)
        if plain:
            package = plain[0]
            if package.startswith("@"):
                package = package.split("/", 1)[-1]
            if package.split("@", 1)[0].casefold().startswith("create-"):
                rest = plain[1:]
                return [rest[0]] if rest else ["package.json"]
        return []
    if command == "cargo" and args:
        subcommand = args[0].casefold()
        rest = _non_options(args[1:])
        if subcommand == "new":
            return [rest[0]] if rest else []
        if subcommand == "init":
            return ["Cargo.toml"]
        return []
    if command == "uv" and args and args[0].casefold() == "init":
        rest = _non_options(args[1:])
        return [rest[0].rstrip("/") + "/pyproject.toml"] if rest else ["pyproject.toml"]
    if command == "poetry" and args:
        subcommand = args[0].casefold()
        rest = _non_options(args[1:])
        if subcommand == "new":
            return [rest[0]] if rest else []
        if subcommand == "init":
            return ["pyproject.toml"]
        return []
    if command == "django-admin" and args and args[0].casefold() == "startproject":
        rest = _non_options(args[1:])
        return [rest[0]] if rest else []
    if command == "rails" and args and args[0].casefold() == "new":
        rest = _non_options(args[1:])
        return [rest[0]] if rest else []
    return []


def _resolved_path(value: object, cwd: object) -> str | None:
    """An absolute, slash-normalized path key, or ``None`` when unresolvable."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip().strip("\"'")
    if not text:
        return None
    absolute = text.startswith("/") or (len(text) > 1 and text[1] == ":")
    if not absolute and (not isinstance(cwd, str) or not cwd):
        return None
    from src.engine.modeling.observation.evidence import normalize_path  # noqa: PLC0415

    resolved = normalize_path(text, cwd if isinstance(cwd, str) else None).casefold()
    return resolved.rstrip("/") or "/"


def _path_within(path: str, parent: str) -> bool:
    if path == parent:
        return True
    return path.startswith(parent.rstrip("/") + "/")


def _command_for_node(node) -> str | None:
    keys = node.entity_keys or {}
    command = keys.get("action_command")
    if isinstance(command, str) and command.strip():
        return command
    raw = keys.get("action_detail")
    if not isinstance(raw, str):
        return None
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    for key in ("command", "cmd"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _recorded_cwd(node) -> str | None:
    value = (node.entity_keys or {}).get("cwd")
    return value if isinstance(value, str) and value else None


def _creation_targets_for_call(
    node, terminal_cwd: object = _UNSET
) -> list[str]:
    command = _command_for_node(node)
    if not command:
        return []
    start = _recorded_cwd(node)
    if start is None:
        start = _session_root(node.session_id) if terminal_cwd is _UNSET else terminal_cwd
    variants = _brace_expansions(command)
    if variants is None:
        return []
    # The call is judged as a whole: every segment must create something (a ``cd`` only moves the
    # working directory), so a call that also writes, copies or deletes is never a pure repeat.
    targets: list[str] = []
    for variant in variants:
        for argv, cwd in _command_steps(variant, start):
            if argv and argv[0] == "cd":
                if _cd_destination(argv, cwd) is None:
                    return []
                continue
            values = _creation_targets(argv)
            if not values:
                return []
            for value in values:
                resolved = _resolved_path(value, cwd)
                if resolved is None:
                    return []
                if resolved not in targets:
                    targets.append(resolved)
    return targets


def _detail_paths(node) -> list[str]:
    raw = (node.entity_keys or {}).get("action_detail")
    if not isinstance(raw, str):
        return []
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return []
    if not isinstance(payload, dict):
        return []
    values: list[str] = []
    for key in ("file_path", "path", "notebook_path", "file_paths", "paths",
                "directoryPath", "directory_path"):
        value = payload.get(key)
        if isinstance(value, str):
            values.append(value)
        elif isinstance(value, list):
            values.extend(item for item in value if isinstance(item, str))
    return values


def _listing_summary_path(node) -> str | None:
    """The directory named by a Cursor ``Listed directory X`` summary, if any."""
    raw = (node.entity_keys or {}).get("action_detail")
    if not isinstance(raw, str):
        return None
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    summary = payload.get("summary")
    if not isinstance(summary, str):
        return None
    match = re.match(r"^Listed directory\s+(?P<path>.+)$", summary.strip(), re.IGNORECASE)
    if match is None:
        return None
    path = match.group("path").split(" • ", 1)[0].strip().strip("`\"'")
    if not path or path.casefold() in {"undefined", "current directory"}:
        return None
    if re.fullmatch(r",?\s*\d+ results?", path, re.IGNORECASE):
        return None
    return path


def _cursor_listing_path(node) -> str | None:
    """The directory a Cursor ``list_dir`` names, in either rendered form."""
    raw = (node.entity_keys or {}).get("action_detail")
    if isinstance(raw, str):
        try:
            payload = json.loads(raw)
        except (TypeError, ValueError):
            payload = None
        if isinstance(payload, dict):
            for key in ("directoryPath", "directory_path"):
                value = payload.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
    return _listing_summary_path(node)


def _no_results(text: str) -> bool:
    return re.match(r"\A\s*No results found\b", text, re.IGNORECASE) is not None


def _listed_children(text: str, directory: str) -> set[str] | None:
    """Paths named by the ``files`` array of a Cursor ``list_dir`` JSON result."""
    try:
        payload, _end = json.JSONDecoder().raw_decode(text.lstrip())
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("files"), list):
        return None
    children: set[str] = set()
    for item in payload["files"]:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        resolved = _resolved_path(name.strip(), directory)
        if resolved is not None:
            children.add(resolved)
    return children


def _result_text(node) -> str:
    from src.engine.detection.redundancy.result_comparison import result_envelope_output
    what = node.what or ""
    prefix = "tool result: "
    body = what[len(prefix):] if what.startswith(prefix) else what
    return result_envelope_output(body)


def _call_results(
    graph: "CausalGraph", call, *, before: float,
    idx: "GraphIndex | None" = None,
) -> list:
    if idx is None:
        idx = GraphIndex(graph)
    tool_use_id = _tool_use_id(call)
    if not tool_use_id:
        return []
    results = [
        node for node in idx.results_for(call) if node.when_start < before
    ]
    return sorted(results, key=lambda node: (node.when_start, node.node_id))


def _result_paths(text: str, *, base: str | None, cwd: str | None) -> set[str]:
    found: set[str] = set()
    for raw in re.findall(r"[^\s|<>\[\]{}\"'(),;]+", text.replace("\\", "/")):
        token = raw.strip().rstrip(":")
        if not token or token in {".", ".."}:
            continue
        candidates = [token]
        if ":" in token and not (len(token) > 1 and token[1] == ":"):
            candidates.append(token.split(":", 1)[0])
        for candidate in candidates:
            absolute = candidate.startswith("/") or (
                len(candidate) > 1 and candidate[1] == ":"
            )
            if absolute:
                roots = [cwd]
            elif "/" in candidate:
                roots = [base, cwd]
            else:
                roots = [base] if base is not None else [cwd]
            for root in roots:
                if root is None:
                    continue
                resolved = _resolved_path(candidate, root)
                if resolved is not None:
                    found.add(resolved)
    return found


def _observed_paths_for_call(
    graph: "CausalGraph", node, *, before: float = float("inf"),
    base: str | None = None, idx: "GraphIndex | None" = None,
) -> set[str]:
    """Paths a successful call proves existed: explicit targets and listings."""
    keys = node.entity_keys or {}
    recorded_cwd = _recorded_cwd(node)
    cwd = recorded_cwd if recorded_cwd is not None else base
    paths: set[str] = set()
    for value in (keys.get("file_path"), keys.get("notebook_path"), *_detail_paths(node)):
        resolved = _resolved_path(value, cwd)
        if resolved is not None:
            paths.add(resolved)
    raw_reads = keys.get("evidence_read_paths")
    if isinstance(raw_reads, str):
        try:
            read_paths = json.loads(raw_reads)
        except (TypeError, ValueError):
            read_paths = None
        if isinstance(read_paths, list):
            for value in read_paths:
                resolved = _resolved_path(value, cwd)
                if resolved is not None:
                    paths.add(resolved)

    command = _command_for_node(node)
    listing_dirs: list[str] = []
    if command:
        # A record with its own cwd keeps the old resolution exactly; without one,
        # a cursor-less terminal follows earlier ``cd`` calls and its own ``cd``.
        steps = (
            [(argv, recorded_cwd) for argv, _depth in _shell_segments(command)]
            if recorded_cwd is not None
            else _command_steps(command, cwd)
        )
        for argv, segment_cwd in steps:
            if not argv or argv[0].casefold() not in _LISTING_COMMANDS:
                continue
            values = _non_options(argv[1:])
            if argv[0].casefold() == "find":
                values = values[:1]
            if not values:
                values = ["."]
            for value in values:
                resolved = _resolved_path(value, segment_cwd)
                if resolved is not None:
                    paths.add(resolved)
                    listing_dirs.append(resolved)

    listing_call = keys.get("tool_name") in {
        "LS", "Glob", "Grep",
    } or keys.get("operation") in {"list_files", "search"}
    results_needed = bool(listing_dirs) or listing_call
    if not results_needed:
        return paths

    directory = None
    cursor_path = _cursor_listing_path(node) if listing_call else None
    if listing_call:
        directory = next(
            (resolved for value in _detail_paths(node)
             if (resolved := _resolved_path(value, cwd)) is not None),
            None,
        )
        if directory is None and cursor_path is not None:
            directory = _resolved_path(cursor_path, cwd)
        if directory is not None:
            paths.add(directory)

    results = _call_results(graph, node, before=before, idx=idx)
    result_texts = [_result_text(result) for result in results]
    text = "\n".join(result_texts)
    if not text:
        return paths
    for listing_dir in listing_dirs:
        paths.update(_result_paths(text, base=listing_dir, cwd=cwd))
    if not listing_call:
        return paths

    result_base = directory if directory is not None else cwd
    if any(_no_results(result_text) for result_text in result_texts):
        # A Cursor list_dir that found nothing proves nothing, not even the directory.
        if directory is not None:
            paths.discard(directory)
        return paths
    if directory is None and recorded_cwd is None:
        # A path-less listing without a recorded cwd names no directory to resolve against.
        return paths
    children = None
    if result_base is not None:
        for result_text in reversed(result_texts):
            children = _listed_children(result_text, result_base)
            if children is not None:
                break
    if children is not None:
        paths.update(children)
    elif cursor_path is None:
        # A Cursor list_dir result is JSON (or a bare status line); tokenizing it
        # would turn field names and timestamps into paths.
        paths.update(_result_paths(text, base=result_base, cwd=cwd))
    return paths


def _only_moves_directory(command: str) -> bool:
    segments = _shell_segments(command)
    return bool(segments) and all(argv and argv[0] == "cd" for argv, _depth in segments)


def _command_names_path(command: str, target: str, cwd: str | None) -> bool:
    normalized = command.replace("\\", "/").casefold()
    if target in normalized:
        return True
    for argv, _depth in _shell_segments(command):
        for value in argv[1:]:
            if value.startswith("-"):
                continue
            resolved = _resolved_path(value, cwd)
            if resolved is None:
                continue
            if _path_within(resolved, target) or _path_within(target, resolved):
                return True
    return False


def _command_deletes_path(command: str, target: str, cwd: str | None) -> bool:
    for argv, _depth in _shell_segments(command):
        if not argv:
            continue
        command_name = argv[0].casefold()
        if command_name == "git" and len(argv) > 1 and argv[1].casefold() == "clean":
            values = _non_options(argv[2:])
            if not values:
                return True
            if any(
                (resolved := _resolved_path(value, cwd)) is not None
                and (_path_within(resolved, target) or _path_within(target, resolved))
                for value in values
            ):
                return True
            continue
        if command_name not in _DELETE_COMMANDS:
            continue
        for value in argv[1:]:
            if value.startswith("-"):
                continue
            resolved = _resolved_path(value, cwd)
            if resolved is not None and (
                _path_within(resolved, target) or _path_within(target, resolved)
            ):
                return True
    return False


def _creation_barrier(
    graph: "CausalGraph", evidence_time: float, candidate, target: str,
    bases: dict[str, str | None],
    *, idx: "GraphIndex | None" = None,
) -> bool:
    """A delete, an unknown command naming the target, or a reset after evidence."""
    if idx is None:
        idx = GraphIndex(graph)
    candidate_cwd = (candidate.entity_keys or {}).get("cwd")
    candidate_cwd = candidate_cwd if isinstance(candidate_cwd, str) else None
    for node in idx.nodes_between(evidence_time, candidate.when_start):
        if (node.session_id and candidate.session_id
                and str(node.session_id) != str(candidate.session_id)):
            continue
        if _is_context_reset(node):
            return True
        if node.kind != "tool_execution":
            continue
        command = _command_for_node(node)
        if not command:
            continue
        node_cwd = bases.get(node.node_id, candidate_cwd)
        if _only_moves_directory(command):
            continue
        if _command_deletes_path(command, target, node_cwd):
            return True
        change = (node.entity_keys or {}).get("evidence_change")
        if change in {None, "unknown"} and _command_names_path(command, target, node_cwd):
            return True
    return False


def _result_succeeded(result, call) -> bool:
    """Whether a result proves its call ran.

    Explicit success counts. A complete result of unknown status (Cursor
    records) counts only for a Cursor directory listing whose content itself
    shows the listing: terminal output or a read of unknown status may be an
    error that merely names the path ("No such file or directory").
    """
    if result.status == "completed":
        return True
    if result.status == "failed" or not (result.entity_keys or {}).get("result_hash"):
        return False
    if _listing_summary_path(call) is not None:
        return not _no_results(_result_text(result))
    directory = _cursor_listing_path(call)
    return directory is not None and _listed_children(_result_text(result), directory) is not None


def _detect_create_existing(
    graph: "CausalGraph", *, idx: "GraphIndex | None" = None,
) -> dict[str, RedundancyVerdict]:
    """Flag a create command whose target the session already observed or made.

    Evidence is past-only: a successful read/listing of the target or a file
    inside it, or an earlier successful create of the same target.  A delete,
    an unknown-effect command naming it, or a context reset voids the proof.
    Records without a working directory use a per-session virtual root for file
    tools and the session's terminal directory (following ``cd``) for shell.
    """
    if settings.enabled("RQ1_A3_NO_CREATE_EXISTING"):
        return {}
    if idx is None:
        idx = GraphIndex(graph)
    facts: dict[str, RedundancyVerdict] = {}
    calls = sorted(
        idx.nodes_of_kind("tool_execution"),
        key=lambda node: (node.when_start, node.node_id),
    )
    records = []
    bases: dict[str, str | None] = {}
    terminal: dict[str, str | None] = {}
    for call in calls:
        session = str(call.session_id or "")
        root = _session_root(session)
        recorded = _recorded_cwd(call)
        command = _command_for_node(call)
        base = recorded if recorded is not None else (
            terminal.get(session, root) if command else root
        )
        bases[call.node_id] = base
        results = _call_results(graph, call, before=float("inf"), idx=idx)
        success_time = (
            results[-1].when_start
            if results and _result_succeeded(results[-1], call)
            else None
        )
        observed = (
            _observed_paths_for_call(
                graph, call, before=success_time + 1e-9, base=base, idx=idx
            )
            if success_time is not None
            else set()
        )
        records.append((call, _creation_targets_for_call(call, base), observed, success_time))
        if command and not (results and results[-1].status == "failed"):
            variants = _brace_expansions(command) or [command]
            finals = {_terminal_cwd_after(variant, base) for variant in variants}
            terminal[session] = finals.pop() if len(finals) == 1 else None

    for index, (candidate, targets, _observed, _success) in enumerate(records):
        if not targets:
            continue
        proofs = []
        for target in targets:
            evidence: tuple[float, str] | None = None
            for prior, prior_targets, prior_observed, prior_success in reversed(
                records[:index]
            ):
                if prior_success is None or prior_success >= candidate.when_start:
                    continue
                if target in prior_targets or any(
                    _path_within(path, target) for path in prior_observed
                ):
                    evidence = (prior.when_start, prior.node_id)
                    break
            if evidence is None or _creation_barrier(
                graph, evidence[0], candidate, target, bases, idx=idx
            ):
                break
            proofs.append((target, evidence[1]))
        # Only when every target is proven to exist does the call create nothing.
        if len(proofs) != len(targets):
            continue
        target, evidence_id = proofs[0]
        facts[candidate.node_id] = RedundancyVerdict(
            verdict="REDUNDANT",
            redundant_node_ids=[candidate.node_id],
            category="idle_loop",
            kind=kinds.CREATE_EXISTING,
            rationale=(
                f"structural: create_existing — {target} already seen at "
                f"{evidence_id!r}"
            ),
        )
    return facts
